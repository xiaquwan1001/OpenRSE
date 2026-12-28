"""Checkpoint completed steps; never silently replay an interrupted side effect."""

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable
from openrse.runtime.llm import ApiRequestError
from openrse.runtime.submission import DelegatedTaskError
import re
import sys


class InterruptedStepError(RuntimeError):
    pass


RETRYABLE_RESEARCH_STEPS = frozenset({
    "retrieve_knowledge", "generate_proposals", "build_plan", "analyze_result", "distill_experience",
})


def _transient_diagnostic(value):
    """Recognize transport failures even when a child's final status is a call limit."""
    if not isinstance(value, dict):
        return False
    if (value.get("http_status") in {408, 500, 502, 503, 504}
            or value.get("category") in {"connection", "timeout"}):
        return True
    return any(_transient_diagnostic(value.get(key)) for key in (
        "api_diagnostic", "agent_diagnostic", "interruption_diagnostic", "handoff",
        "reasoning_handoff", "diagnosis", "last_provider_error"))


def _run_action(store, round_id, name, action):
    for attempt in range(3):
        try:
            return action()
        except Exception as exc:
            diagnostic = getattr(exc, "diagnostic", {})
            retryable = (name in RETRYABLE_RESEARCH_STEPS and _transient_diagnostic(diagnostic))
            retryable = retryable or (name == "run_training" and getattr(exc, "resumable_check", False))
            if not retryable or attempt == 2:
                raise
            # Providers remain charged to the original ledger. Training reentry
            # verifies its committed artifacts before reusing the completed job.
            delay = 10 * (attempt + 1)
            store.add_event("step_provider_retry", {"round_id": round_id, "step": name,
                "attempt": attempt + 1, "delay_seconds": delay, "error_type": type(exc).__name__})
            time.sleep(delay)


def json_data(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps(json_data(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def step(store, round_id: str, name: str, action: Callable, *, method: dict | None = None,
         scope_id: str | None = None, input_sha256: str | None = None):
    key = f"step:{scope_id or round_id}:{name}"
    details = {"method": method, "scope_id": scope_id or round_id}
    if input_sha256 is not None:
        details["inputs_sha256"] = input_sha256
    saved = store.get(key)
    if saved:
        if saved.get("method") != method:
            raise InterruptedStepError(f"Step {round_id}/{name} method changed; use a new run.")
        recorded = saved.get("inputs_sha256")
        if input_sha256 is not None and recorded is not None and recorded != input_sha256:
            raise InterruptedStepError(f"Step {round_id}/{name} inputs changed; use a new run.")
        if saved["status"] == "success":
            emit_progress(round_id, name, "cached")
            return saved["output"]
        experiment_dir = store.run_dir / "rounds" / round_id
        root_scope, marker, attempt = (scope_id or round_id).rpartition("::attempt-")
        has_attempt = bool(marker and attempt.isdecimal())
        experiment_scope = root_scope if has_attempt else scope_id
        if experiment_scope and experiment_scope != round_id:
            experiment_dir = experiment_dir / "experiments" / experiment_scope.partition(":")[2]
        if has_attempt:
            experiment_dir = experiment_dir / "attempts" / attempt
        command_dir = {"run_training":"training","evaluate":"validation"}.get(name)
        # Only this implementation writes interrupted for a nonterminal training
        # interruption. The durable command receipt below still owns reattachment.
        resumable_checks = name == "run_training" and saved["status"] == "interrupted"
        resumable_reasoning = name in RETRYABLE_RESEARCH_STEPS and _transient_diagnostic(saved)
        resumable_command = ((saved["status"] == "running" or resumable_checks) and command_dir
                             and (experiment_dir / command_dir / "receipt.json").is_file())
        if not resumable_reasoning and not resumable_command:
            raise InterruptedStepError(f"Step {round_id}/{name} is {saved['status']}; inspect the run before retrying.")
    identity = {"method": method}
    if input_sha256 is not None:
        identity["inputs_sha256"] = input_sha256
    store.checkpoint(key, {"status": "running", **identity}, round_id, name, details)
    started = time.monotonic()
    emit_progress(round_id, name, "running")
    try:
        value = json_data(_run_action(store, round_id, name, action))
        store.checkpoint(key, {"status": "success", "output": value, **identity}, round_id, name, details)
        emit_progress(round_id, name, "success", time.monotonic() - started)
        return value
    except BaseException as exc:
        # Do not persist provider errors: arbitrary exception messages can contain credentials.
        failure = {"error_type": type(exc).__name__}
        if isinstance(exc, ApiRequestError):
            failure["api_diagnostic"] = exc.diagnostic
        if isinstance(exc, DelegatedTaskError):
            failure["agent_diagnostic"] = exc.diagnostic
        if getattr(exc, "resumable_check", False):
            failure["interruption_diagnostic"] = getattr(exc, "diagnostic", {})
        resumable = (name == "run_training" and
                     (isinstance(exc, KeyboardInterrupt) or getattr(exc, "resumable_check", False)))
        resumable = resumable or (name in RETRYABLE_RESEARCH_STEPS and _transient_diagnostic(failure))
        status = "interrupted" if resumable else "failed"
        store.checkpoint(key, {"status": status, **identity, **failure}, round_id, name, details | failure)
        emit_progress(round_id, name, "failed", time.monotonic() - started)
        raise


def emit_progress(round_id: str, step: str, status: str, elapsed_seconds: float | None = None) -> None:
    def label(value: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_.:-]", "_", str(value))[:80]

    message = f"[OpenRSE] round={label(round_id)} step={label(step)} status={label(status)}"
    if elapsed_seconds is not None:
        message += f" elapsed={max(0, elapsed_seconds):.2f}s"
    print(message, file=sys.stderr, flush=True)
