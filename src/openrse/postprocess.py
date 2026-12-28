"""Explicitly recover interpretation and evolution of a previously measured formal trial."""

import json
from pathlib import Path

from openrse.methods import build_registry
from openrse.config import archived_config, check_model
from openrse.contracts import (
    ArtifactBundle,
    EvolutionUpdate,
    ExecutionAttempt,
    ExperimentPlan,
    ExperimentResult,
    ResearchContext,
)
from openrse.evolution.flow import EvolutionModule
from openrse.evolution.interfaces import DistillInput, EvidenceInput, UpdateInput
from openrse.execution.flow import ExecutionModule, _artifact_files, _file_hashes, _location
from openrse.execution.interfaces import AnalysisInput
from openrse.methods import MethodServices
from openrse.runtime.agent_runner import MiniAgentRunner
from openrse.runtime.workspace import runtime_manifest
from openrse.runtime.llm import JsonReasoner
from openrse.store import RunStore
from openrse.tasks import get_adapter
from openrse.runtime.workspace import file_digest, source_digest
from openrse.workflow import write_json


class PostprocessAgentRunner(MiniAgentRunner):
    """Resolve the original run's images only when a delegated source reasoner actually runs."""

    def run(self, request):
        if not request.isolated:
            store = self.ledger.store
            if store.get("local_runtime"):
                from openrse.runtime.isolation import execution_scope

                if request.role != "reasoner":
                    raise ValueError("Postprocessing can delegate only interpretation or distillation")
                with execution_scope(store, archived_config(store.get("config")).scenario):
                    return super().run(request)
            return super().run(request)
        if request.role != "reasoner":
            raise ValueError("Postprocessing can delegate only interpretation or distillation")
        from openrse.runtime.isolation import image_scope

        store=self.ledger.store
        if not store.get("isolation_images"):
            raise ValueError("Missing image identities for the original source run")
        with image_scope(store):
            return super().run(request)


def interrupted_measurement(store, state, config, execution, rid, exp):
    keys = {int(k.rsplit(":", 1)[1]): v for k, v in state.items() if k.startswith(f"measurement:{exp}:")}
    if not keys:
        return None
    n = max(keys)
    measured = keys[n]
    plan = ExperimentPlan.model_validate(state["execution_plan:" + exp])
    ctx = ResearchContext.model_validate(state[f"round:{rid}:context"])
    root, scope = _location(plan, ctx)
    attempt_path = root if n == 1 else root / "attempts" / str(n)
    stage_scope = scope if n == 1 else scope + f"::attempt-{n}"
    # Only recover a committed measurement after interpretation entry. An interrupted
    # required observer has not yet accepted this attempt.
    if not store.get(f"step:{stage_scope}:analyze_result"):
        raise ValueError(f"{exp} has an incomplete pre-interpretation check; resume execution first")
    if measured != json.loads((attempt_path / "measurement.json").read_text(encoding="utf-8")):
        raise ValueError("Frozen measurement and on-disk receipt disagree")
    files = _artifact_files(attempt_path / "artifacts")
    history = [ExecutionAttempt.model_validate(state[f"execution_attempt:{exp}:{i}"]) for i in range(1, n)]
    observed = []
    for check in config.scenario.behavior_checks:
        directory = attempt_path / "observers" / check.name
        receipt = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
        packet = json.loads((directory / "input.json").read_text(encoding="utf-8"))
        if (
            receipt.get("sha256") != file_digest(directory / "observer.py")
            or receipt["sha256"] != check.sha256
            or file_digest(directory / "input.json") != receipt["input_sha256"]
            or packet["measurement"] != measured
            or packet["goal"] != config.scenario.goal
            or packet["experiment_id"] != exp
            or packet["attempt"] != n
            or (check.required and receipt.get("passed") is not True)
        ):
            raise ValueError("Interrupted measurement lacks validated behavior evidence")
        observed.append(receipt)
    record = ExecutionAttempt(
        number=n,
        stage="analyze_result",
        outcome="measured",
        code_version=measured["candidate"],
        workspace=attempt_path / "workspace",
        evidence={
            "artifact_hashes": measured["hashes"],
            "behavior_checks": observed,
            "settlement": "recovered after interruption",
        },
    )
    result = ExperimentResult(
        experiment_id=exp,
        round_id=rid,
        kind="formal",
        status="success",
        protocol_id=plan.protocol_id,
        disposition="measured",
        checks_passed=True,
        analysis_status="unavailable",
        stage="analyze_result",
        code_version=measured["candidate"],
        evaluated_code_version=measured["candidate"],
        parent_code_version=measured["parent"],
        attempts=[*history, record],
        metrics=measured["metrics"],
        artifacts=ArtifactBundle(workspace=record.workspace, files=files, hashes=_file_hashes(files)),
    )
    raw = result.model_dump(mode="json")
    execution._cached(raw, plan, root / "workspace", root / "artifacts", scope)
    if execution.services.adapter.read_evaluation(attempt_path / "artifacts") != result.metrics:
        raise ValueError("Independent scores differ from interrupted measurement")
    if not ctx.champion or source_digest(ctx.champion.artifacts.workspace) != result.parent_code_version:
        raise ValueError("Source of the interrupted measurement parent changed")
    with store.connection:
        store._set("result:" + exp, raw)
        store._set(f"execution_attempt:{exp}:{n}", record.model_dump(mode="json"))
        store._event("measurement_settled_after_interrupt", {"experiment": exp, "attempt": n})
    write_json(root / "result.json", raw)
    write_json(attempt_path / "attempt.json", record)
    return raw


def _postprocess_complete(results):
    return bool(results) and all(
        result["status"] in {"completed", "already_complete"} for result in results
    )


def restore_controller_after_postprocess(orchestrator, store):
    """Archive the old export exactly once before normal resume runs remaining rounds."""
    pending = store.get("postprocess_continuation")
    if store.get("status") != "postprocess_ready" or pending is None:
        return
    old = orchestrator.run_dir / "final"
    archived = Path(pending["prior_export"])
    if old.is_dir():
        orchestrator._verify_export()
        if archived.exists():
            raise ValueError("Previous export already archived with different controller state")
        archived.parent.mkdir(parents=True, exist_ok=True)
        old.rename(archived)
    elif not archived.is_dir():
        raise ValueError("Missing original research export during recovery")
    if json.loads((archived / "summary.json").read_text(encoding="utf-8")) != pending["summary"]:
        raise ValueError("Prior research export summary changed")
    active_summary = store.get("summary")
    if active_summary is not None and active_summary != pending["summary"]:
        raise ValueError("Active controller summary disagrees with postprocess continuation")
    prior_archives = list(store.get("archived_summaries") or [])
    if pending not in prior_archives:
        prior_archives.append(pending)
    with store.connection:
        store._set("archived_summaries", prior_archives)
        store._set("summary", None)
        store._set("export_reason", None)
        store._set("status", "running")
        store._event("postprocess_continuation", pending)


def postprocess(config, directory, *, registry=None):
    from contextlib import ExitStack
    from openrse.runtime.budget import budget_session
    registry = registry or build_registry()
    adapter = get_adapter(config.scenario.adapter)
    if not (directory / "state.sqlite").is_file():
        raise ValueError("Postprocessing requires an existing study")
    with RunStore(directory) as store, store.locked(), ExitStack() as stack:
        saved = store.get("config")
        if not saved or not store.get("budget") or archived_config(saved) != config:
            raise ValueError("Postprocessing requires the original research configuration and budget")
        if registry.selected(config) != store.get("methods"):
            raise ValueError("Postprocessing method versions differ from the original run")
        manifest = store.get("runtime_manifest", {})
        if (
            not manifest.get("source_sha256")
            or manifest["source_sha256"] != runtime_manifest()["source_sha256"]
        ):
            raise ValueError("Postprocessing needs the original framework source fingerprint")
        adapter.inspect(config.scenario)
        ledger = stack.enter_context(budget_session(store, config.budget))
        check_model(config)
        reasoner, runner = JsonReasoner(config.model, ledger), PostprocessAgentRunner(config.model, ledger)
        services = MethodServices(
            config=config, store=store, reasoner=reasoner, runner=runner, adapter=adapter
        )
        execution, evolution = ExecutionModule(services, registry), EvolutionModule(services, registry)
        state = store.snapshot()["state"]
        results = []
        for rid in range(1, config.budget.max_rounds + 1):
            round_id = f"{rid:03d}"
            exp = state.get(f"round:{round_id}:active_plan", f"exp-{round_id}")
            raw = state.get("result:" + exp)
            if not raw:
                raw = interrupted_measurement(store, state, config, execution, round_id, exp)
                if not raw:
                    continue
            if raw.get("kind") != "formal" or raw.get("disposition") != "measured":
                continue
            plan = ExperimentPlan.model_validate(state["execution_plan:" + exp])
            ctx = ResearchContext.model_validate(state[f"round:{round_id}:context"])
            location, scope = _location(plan, ctx)
            workspace = location / "workspace"
            validated = execution._cached(raw, plan, workspace, location / "artifacts", scope)
            if (
                not validated.attempts
                or not ctx.champion
                or source_digest(ctx.champion.artifacts.workspace) != validated.parent_code_version
            ):
                raise ValueError("Independent measurement lacks its verified parent source")
            result = validated
            attempt = result.attempts[-1]
            artifacts = result.artifacts.workspace.parent / "artifacts"
            if adapter.read_evaluation(artifacts) != result.metrics:
                raise ValueError("Independent scores differ from archived measurement")
            measured = store.get(f"measurement:{exp}:{attempt.number}")
            if measured != json.loads((artifacts.parent / "measurement.json").read_text(encoding="utf-8")):
                raise ValueError("Archived measurement differs from journal")
            report_key = "postprocess:" + exp
            archived = store.get(report_key)
            if archived and archived.get("status") == "completed":
                if archived["measurement"] != measured:
                    raise ValueError("Postprocessing record belongs to another measurement")
                write_json(directory / "postprocess" / f"{exp}.json", archived)
                results.append(archived)
                continue
            original_scope = scope if attempt.number == 1 else f"{scope}::attempt-{attempt.number}"
            pending_evolution = not store.get(f"round:{round_id}:complete")
            if result.analysis_status == "complete" and not pending_evolution:
                results.append({"experiment": exp, "status": "already_complete"})
                continue

            # A fresh scope permits explicit retries of settled failures. Preserve the old receipt
            # and reuse the exact successful supplemental step across crashes and repeated commands.
            def recover(step, request, original_scope, reuse=True):
                key = f"step:{original_scope}:{step.name}"
                original = store.get(key)
                if original and original["method"] != step.identity:
                    raise ValueError("Postprocessing step changed implementation")
                published = step.name == "apply_update" and store.get("capability_publication:" + exp)
                if published:

                    if (
                        published["source"] != result.code_version
                        or published["method"] != step.identity
                        or any(file_digest(Path(p)) != h for p, h in published["hashes"].items())
                    ):
                        raise ValueError("Source or files differ from the published update")
                    return (
                        step.output_adapter.validate_python(published["output"]),
                        "capability_publication:" + exp,
                    )
                if reuse and original and original["status"] == "success":
                    return step.run(request, scope_id=original_scope), key
                index = 1
                while True:
                    suffix = f"{scope}:postprocess-{index}"
                    candidate_key = f"step:{suffix}:{step.name}"
                    candidate = store.get(candidate_key)
                    if not candidate or candidate.get("status") == "success":
                        break
                    index += 1
                if not candidate:
                    unresolved = [
                        v
                        for k, v in store.snapshot()["state"].items()
                        if k.startswith("call:")
                        and v.get("status") == "unknown"
                        and v.get("round") == round_id
                        and v.get("step") == step.name
                    ]
                    if unresolved:
                        raise ValueError(
                            f"Unresolved provider call for {exp}/{step.name}; automatic replay refused"
                        )
                    ledger.check()
                return step.run(request, scope_id=suffix), candidate_key

            refs = {}
            if result.analysis_status != "complete":
                analysis, refs["analyze_result"] = recover(
                    execution.analysis,
                    AnalysisInput(ctx, plan, result.metrics, artifacts, attempt.evidence),
                    original_scope,
                )
                result = result.model_copy(update={"analysis": analysis, "analysis_status": "complete"})
            if pending_evolution:
                # A revised interpretation invalidates earlier unpublished distillation inputs.
                reuse = result.analysis == validated.analysis
                evidence, refs["select_evidence"] = recover(
                    evolution.select_evidence, EvidenceInput(ctx, result), round_id, reuse
                )
                experience, refs["distill_experience"] = recover(
                    evolution.distill_experience, DistillInput(ctx, evidence), round_id, reuse
                )
                receipt, refs["apply_update"] = recover(
                    evolution.apply_update, UpdateInput(ctx, result, evidence, experience), round_id, reuse
                )
                update = EvolutionUpdate(
                    update_id=f"evolve-{exp}",
                    source_experiment=exp,
                    before_version=ctx.memory_version,
                    after_version=receipt.after_version,
                    memory_ids=receipt.memory_ids,
                    updates=receipt.updates,
                )
                write_json(directory / "rounds" / round_id / "evolution.json", update)
            final_raw = result.model_dump(mode="json")
            execution._cached(final_raw, plan, workspace, location / "artifacts", scope)
            if pending_evolution and not store.get("summary"):
                from openrse.orchestrator import ResearchOrchestrator

                ResearchOrchestrator(config, directory)._record_trial(store, ctx, plan, result)
                store.update_champion(
                    raw, config.scenario.direction, config.scenario.metric, config.scenario.protocol_id
                )
            record = {
                "experiment": exp,
                "status": "completed",
                "measurement": measured,
                "steps": refs,
                "analysis": result.analysis.model_dump(mode="json") if result.analysis else None,
                "budget": ledger.snapshot(),
            }
            with store.connection:
                store._set("result:" + exp, final_raw)
                store._set(report_key, record)
                store._event("postprocess_completed", {"experiment": exp, "steps": refs})
                if pending_evolution:
                    store._set(f"round:{round_id}:complete", True)
                observation = store.get(f"round:{round_id}:observation")
                if observation and observation["experiment_id"] == exp:
                    store._set(
                        f"round:{round_id}:observation",
                        {
                            **observation,
                            "analysis": record["analysis"],
                            "evidence": [*observation["evidence"], report_key],
                        },
                    )
            write_json(location / "result.json", final_raw)
            write_json(directory / "postprocess" / f"{exp}.json", record)
            results.append(record)
        previous = store.get("summary") or {}
        failed_experiments = {
            state.get(f"round:{i:03d}:active_plan", f"exp-{i:03d}")
            for i in range(1, config.budget.max_rounds + 1)
            if state.get(f"round:{i:03d}:evolution_error")
        }
        recovered_failed = [
            r for r in results
            if r["status"] == "completed" and r.get("experiment") in failed_experiments
        ]
        if (
            previous.get("stop_reason") == "evolution_failed"
            and store.get("status") == "partial"
            and (
                (any(r["status"] == "completed" for r in results)
                 and any(not store.get(f"round:{i:03d}:complete") for i in range(1, config.budget.max_rounds + 1)))
                or bool(recovered_failed)
            )
        ):
            archived = (
                directory
                / "postprocess"
                / "exports"
                / f"before-round-{max(int(r['experiment'].split('-')[1]) for r in (recovered_failed or results)):03d}"
            )
            with store.connection:
                store._set("postprocess_continuation", {"prior_export": str(archived), "summary": previous})
                store._set("status", "postprocess_ready")
        summary = {
            "run_dir": str(directory),
            "postprocessed": results,
            "budget": ledger.snapshot(),
            "complete": _postprocess_complete(results),
        }
        write_json(directory / "postprocess" / "summary.json", summary)
        return summary
