"""Process leases and durable training/validation command receipts."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from openrse.contracts import CommandSpec
from openrse.runtime.budget import BudgetExceeded, BudgetLedger
from openrse.runtime.isolation import image_environment, local_runtime


class LeaseBusy(RuntimeError):
    pass


@contextmanager
def lease(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                if handle.seek(0, 2) == 0:
                    handle.write(b"x")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise LeaseBusy("Resource lease is occupied") from exc
        yield


def device_path(name):
    import hashlib

    return (
        Path(tempfile.gettempdir()) / "openrse-leases" / hashlib.sha256(name.encode()).hexdigest()
    )


class InterruptedJobError(RuntimeError):
    """An existing job needs reconciliation before its command may run again."""


@dataclass(frozen=True)
class CommandOutcome:
    returncode: int
    log_path: Path
    timed_out: bool


def _outcome(receipt: dict, log_path: Path) -> CommandOutcome:
    timed_out = receipt["status"] == "timed_out"
    if timed_out and receipt.get("timeout_reason") == "run_deadline":
        raise BudgetExceeded("Run wall-time budget exhausted during command")
    return CommandOutcome(receipt["returncode"], log_path, timed_out)


def _read_receipt(path):
    for attempt in range(10):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            # Windows may deny a read while the supervisor replaces this file.
            if attempt == 9:
                raise
            time.sleep(0.025)


def _save(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(6):
        try:
            os.replace(temporary,path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.02)


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        # The group leader may already have exited while a child ignored TERM.
        # Always finish the group, rather than using only the leader's status.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=10, creationflags=subprocess.CREATE_NO_WINDOW, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
    else:
        process.kill()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


class LocalJobRunner:
    def __init__(self, ledger: BudgetLedger, secret_names=(), device=None):
        self.device = device
        self.secret_names = {"OPENRSE_API_KEY", "OPENRSE_API_BASE", *secret_names}
        self.ledger = ledger

    def run(self, command: CommandSpec, output_dir: Path, *, supervised: bool = False) -> CommandOutcome:
        directory = Path(output_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        receipt_path, log_path = directory / "receipt.json", directory / "command.log"
        identity = {"argv": command.argv, "cwd": str(command.cwd.resolve())}
        frozen_images = image_environment()
        host = local_runtime()
        if frozen_images:
            identity["images"] = frozen_images
        elif host:
            identity.update(executor="local", local_runtime=host)
        fingerprint = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if receipt_path.exists():
            try:
                receipt = _read_receipt(receipt_path)
            except (OSError, ValueError) as exc:
                raise InterruptedJobError("Unreadable job receipt; reconcile the existing job") from exc
            if receipt.get("fingerprint") != fingerprint:
                raise InterruptedJobError("Output directory belongs to a different command")
            if receipt.get("owner_token") and receipt.get("status") in {"starting","running","interrupted"}:
                return self._join(receipt_path, receipt["owner_token"])
            if receipt.get("status") not in {"success", "failed", "timed_out"}:
                raise InterruptedJobError("Existing job has not completed; reconcile it before retrying")
            if not log_path.is_file():
                raise InterruptedJobError("Completed job is missing its log")
            return _outcome(receipt, log_path)

        cancel_path = getattr(self.ledger, "cancel_path", self.ledger.store.run_dir / "cancel.requested")
        if cancel_path.exists() or (self.ledger.store.run_dir / "cancel.requested").exists():
            raise BudgetExceeded("Run cancellation requested before command start")
        if self.ledger.max_cost is not None and self.ledger.snapshot()["known_cost"] >= self.ledger.max_cost:
            raise BudgetExceeded("Run cost budget exhausted before command start")
        remaining = self.ledger.remaining_seconds()
        if remaining <= 0:
            raise BudgetExceeded("Run wall-time budget exhausted before command start")
        timeout = min(command.timeout_seconds, remaining)
        receipt = {**identity, "fingerprint": fingerprint, "status": "starting",
                   "started_at": time.time(), "timeout_seconds": timeout, "pid": None,
                   "timeout_reason": "run_deadline" if remaining <= command.timeout_seconds else "command_limit"}
        durable = supervised or directory.name in {"training", "validation"}
        if durable:
            receipt.update(owner_token=uuid.uuid4().hex, device=self.device,
                           cancel_path=str(cancel_path), cancel_paths=list(dict.fromkeys([
                               str(cancel_path), str(self.ledger.store.run_dir / "cancel.requested")])))
        # Exclusive creation is the submission boundary, even if two callers race.
        try:
            with receipt_path.open("x", encoding="utf-8") as handle:
                json.dump(receipt, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError as exc:
            raise InterruptedJobError("A command is already being submitted in this directory") from exc

        private = self.secret_names | {"OPENRSE_EXECUTOR", "OPENRSE_LOCAL_RUNTIME", "OPENRSE_DEVICE",
                                      "OPENRSE_FROZEN_AGENT_IMAGE", "OPENRSE_FROZEN_RESEARCH_IMAGE"}
        env = {k:v for k,v in os.environ.items() if k not in private}
        env.update(frozen_images)
        if self.device:
            env["OPENRSE_DEVICE"] = self.device
        if host:
            env.update(OPENRSE_EXECUTOR="local", OPENRSE_LOCAL_RUNTIME=json.dumps(host))
        elif frozen_images:
            env["OPENRSE_EXECUTOR"] = "docker"
        if durable:
            worker = subprocess.Popen([sys.executable, "-m", "openrse.runtime.supervisor", str(receipt_path),
                receipt["owner_token"]], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=env, start_new_session=os.name=="posix",
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            try:
                return self._join(receipt_path, receipt["owner_token"], worker)
            finally:
                if worker.poll() is not None:
                    worker.wait()
        process = None
        timed_out = False
        started = time.monotonic()
        try:
            with log_path.open("wb") as log:
                try:
                    process = subprocess.Popen(
                        command.argv, cwd=command.cwd,
                        env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, shell=False,
                        start_new_session=os.name == "posix",
                        creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
                        if os.name == "nt" else 0,
                    )
                except OSError as exc:
                    log.write(f"Command could not start: {type(exc).__name__}\n".encode())
                    receipt.update(status="failed", returncode=-1, error_type=type(exc).__name__)
                else:
                    receipt.update(status="running", pid=process.pid)
                    _save(receipt_path, receipt)
                    try:
                        until = time.monotonic() + timeout
                        while process.poll() is None:
                            if cancel_path.exists() or (self.ledger.store.run_dir / "cancel.requested").exists():
                                raise BudgetExceeded("Run cancellation requested")
                            left = until - time.monotonic()
                            if left <= 0:
                                raise subprocess.TimeoutExpired(command.argv, timeout)
                            try:
                                process.wait(timeout=min(0.25, left))
                            except subprocess.TimeoutExpired:
                                continue
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        _terminate(process)
                    receipt.update(
                        status="timed_out" if timed_out else ("success" if process.returncode == 0 else "failed"),
                        returncode=process.returncode,
                    )
        except BaseException:
            if process is not None:
                _terminate(process)
            receipt.update(status="interrupted", finished_at=time.time(), elapsed_seconds=time.monotonic() - started)
            _save(receipt_path, receipt)
            raise
        receipt.update(finished_at=time.time(), elapsed_seconds=time.monotonic() - started)
        _save(receipt_path, receipt)
        return _outcome(receipt, log_path)

    def _join(self, path, token, worker=None):
        while True:
            value = _read_receipt(path)
            if value.get("owner_token") != token:
                raise InterruptedJobError("Supervisor identity changed")
            status = value["status"]
            if status in {"success","failed","timed_out"}:
                return _outcome(value, path.parent / "command.log")
            if status=="interrupted":
                raise BudgetExceeded("Run cancellation requested")
            if worker is not None and worker.poll() is not None:
                if _read_receipt(path)["status"] != status:
                    continue
                raise InterruptedJobError("Supervisor exited without terminal receipt")
            if time.time()-value.get("heartbeat",value["started_at"]) > 5:
                try:
                    with lease(path.parent/(token+".lock")):
                        if _read_receipt(path)["status"] == status:
                            raise InterruptedJobError("Unowned job receipt; reconciliation required")
                except LeaseBusy:
                    pass
            time.sleep(0.15)
