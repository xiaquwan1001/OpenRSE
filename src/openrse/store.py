"""Small SQLite-backed research state store, independent of model messages."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
import json
import math
import os
import sqlite3
import tempfile
import time
from openrse.contracts import MemoryRecord, validate_protocol_id


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


class RunStore:
    """Persist control state and evidence; large artifacts live beside this database.

    A controller must hold ``locked()`` for its entire run. Readers opened with
    ``create=False`` use SQLite read-only mode and never acquire that write lock.
    """

    def __init__(self, run_dir: Path, create: bool = True):
        self.run_dir = Path(run_dir).resolve()
        self.read_only = not create
        self._lock_file = None
        if create:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "state.sqlite"
        if create:
            self.connection = sqlite3.connect(self.path, timeout=5)
            self.connection.execute("PRAGMA journal_mode=WAL")
            version = self.connection.execute("PRAGMA user_version").fetchone()[0]
            if version > 1:
                raise ValueError("Unsupported run database version")
            self.connection.execute("PRAGMA user_version=1")
            with self.connection:
                self.connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS state (
                        key TEXT PRIMARY KEY, value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS events (
                        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL, kind TEXT NOT NULL, details TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS memory_updates (
                        update_id TEXT PRIMARY KEY, version INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS memories (
                        memory_id TEXT PRIMARY KEY, update_id TEXT NOT NULL,
                        record TEXT NOT NULL
                    );
                    """
                )
        else:
            self.connection = sqlite3.connect(
                self.path.as_uri() + "?mode=ro", uri=True, timeout=5
            )
        self.connection.row_factory = sqlite3.Row

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _writeable(self) -> None:
        if self.read_only:
            raise RuntimeError("This RunStore is read-only")

    def get(self, key: str, default: Any = None) -> Any:
        row = self.connection.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def _set(self, key: str, value: Any) -> None:
        self.connection.execute(
            "INSERT INTO state(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, _json(value)),
        )

    def set(self, key: str, value: Any) -> None:
        self._writeable()
        with self.connection:
            self._set(key, value)

    def handoff_plan(self, round_id: str, experiment_id: str, plan: dict) -> None:
        """Commit the active experiment and its immutable plan together."""
        from openrse.contracts import ExperimentPlan

        self._writeable()
        active_key, plan_key = f"round:{round_id}:active_plan", f"execution_plan:{experiment_id}"
        with self.connection:
            original = self.get(plan_key)
            if self.get(active_key, experiment_id) != experiment_id or (
                original is not None and ExperimentPlan.model_validate(original).model_dump(mode="json") != plan
            ):
                raise ValueError("Round already has a different plan handoff.")
            if original is None:
                self._set(plan_key, plan)
            self._set(active_key, experiment_id)

    def finish_run(self, summary: dict[str, Any]) -> None:
        self._writeable()
        with self.connection:
            self._set("summary", summary)
            self._set("status", summary["controller_status"])

    def put_once(self, key: str, value: Any) -> bool:
        self._writeable()
        with self.connection:
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO state(key,value) VALUES (?,?)", (key, _json(value))
            )
            return cursor.rowcount == 1

    def _event(self, kind: str, details: dict[str, Any]) -> None:
        self.connection.execute(
            "INSERT INTO events(timestamp,kind,details) VALUES (?,?,?)",
            (time.time(), kind, _json(details)),
        )

    def add_event(self, kind: str, details: dict[str, Any]) -> None:
        self._writeable()
        with self.connection:
            self._event(kind, details)

    def checkpoint(self, key, value, round_id, name, details):
        self._writeable()
        with self.connection:
            self._set(key, value)
            self._event("step", {"round_id": round_id, "step": name,
                                 "status": value["status"], "details": details})

    def record_step(
        self, round_id: str, step: str, status: str, details: dict[str, Any] | None = None
    ) -> None:
        self.add_event(
            "step", {"round_id": round_id, "step": step, "status": status, "details": details or {}}
        )

    def events(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT * FROM events ORDER BY sequence").fetchall()
        return [
            {"sequence": row["sequence"], "timestamp": row["timestamp"],
             "kind": row["kind"], "details": json.loads(row["details"])}
            for row in rows
        ]

    def apply_memory(self, update_id: str, records: list[dict[str, Any]]) -> bool:
        """Apply an evolution update once, atomically with its version and records.

        Reapplying the same update is a no-op. A conflicting memory ID in a new
        update is an error; the entire new update is rolled back.
        """
        self._writeable()
        if not update_id:
            raise ValueError("update_id must not be empty")
        records = list(records)
        if not records:
            # An empty import/update must not advance memory_version or journal a phantom update.
            return False
        with self.connection:
            if self.connection.execute(
                "SELECT 1 FROM memory_updates WHERE update_id=?", (update_id,)
            ).fetchone():
                return False
            version = self.get("memory_version", 0) + 1
            self.connection.execute(
                "INSERT INTO memory_updates(update_id,version) VALUES (?,?)", (update_id, version)
            )
            for index, record in enumerate(records):
                memory_id = record.get("memory_id") or f"{update_id}:{index}"
                stored = dict(record, memory_id=memory_id)
                self.connection.execute(
                    "INSERT INTO memories(memory_id,update_id,record) VALUES (?,?,?)",
                    (memory_id, update_id, _json(stored)),
                )
            self._set("memory_version", version)
            self._event("memory_updated", {"update_id": update_id, "version": version,
                                           "record_count": len(records)})
        return True

    def memories(self) -> list[dict[str, Any]]:
        rows = self.connection.execute("SELECT record FROM memories ORDER BY rowid").fetchall()
        return [json.loads(row["record"]) for row in rows]

    def capability_hashes(self) -> dict[str, str]:
        """Expected sha256 for every published or inherited capability artifact."""
        hashes = {}
        for (value,) in self.connection.execute(
                "SELECT value FROM state WHERE key LIKE 'capability_publication:%'"):
            publication = json.loads(value)
            for key, digest in (publication.get("hashes") or {}).items():
                hashes[str(Path(key).resolve())] = digest
        lineage = self.get("continuation") or {}
        for relative, digest in (lineage.get("capability_hashes") or {}).items():
            hashes[str((self.run_dir / relative).resolve())] = digest
        return hashes

    def verify_capability_artifact(self, path):
        """Reject capability files changed after their recorded publication."""
        path = Path(path)
        expected = self.capability_hashes().get(str(path.resolve()))
        if expected is None:
            return
        from openrse.runtime.workspace import file_digest
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Published capability artifact changed: {path}")

    def update_champion(
        self, result: dict[str, Any], direction: str, metric: str, protocol_id: str, *, min_gain: float = 0.0
    ) -> bool:
        """Promote only successful, checked and comparable measured candidates."""
        self._writeable()
        if direction not in {"minimize", "maximize", "min", "max"}:
            raise ValueError("Metric direction must be minimize or maximize")
        if isinstance(min_gain, bool) or not isinstance(min_gain, (int, float)) or not math.isfinite(min_gain) or min_gain < 0:
            raise ValueError("Promotion margin must be finite and nonnegative")
        if (result.get("status") != "success" or result.get("checks_passed") is not True
                or result.get("kind") not in {"baseline", "formal"}
                or result.get("protocol_id") != protocol_id
                or result.get("disposition") != "measured"):
            return False
        code_version = result.get("code_version")
        if (not isinstance(code_version, str) or not code_version
                or result.get("evaluated_code_version") != code_version):
            return False
        value = result.get("metrics", {}).get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False
        with self.connection:
            previous = self.get("champion")
            if previous is not None:
                if previous.get("protocol_id") != protocol_id:
                    return False
                old = previous.get("metrics", {}).get(metric)
                if (isinstance(old, bool) or not isinstance(old, (int, float))
                        or not math.isfinite(old)):
                    raise ValueError("Stored Champion has an invalid primary metric")
                if min_gain == 0:
                    better = value < old if direction in {"minimize", "min"} else value > old
                else:
                    gain = old - value if direction in {"minimize", "min"} else value - old
                    better = gain > min_gain
                if not better:
                    return False
            self._set("champion", result)
            self._event("champion_updated", {"experiment_id": result.get("experiment_id"),
                                             "metric": metric, "value": value})
        return True

    def snapshot(self) -> dict[str, Any]:
        state = {row["key"]: json.loads(row["value"])
                 for row in self.connection.execute("SELECT key,value FROM state ORDER BY key")}
        return {"state": state, "events": self.events(), "memories": self.memories()}

    @contextmanager
    def stage_updates(self):
        """Publish every updater's state in one commit. Provider billing stays on the live store."""
        self._writeable()
        with tempfile.TemporaryDirectory(dir=self.run_dir, prefix=".update-") as directory:
            with RunStore(Path(directory)) as staged:
                self.connection.backup(staged.connection)
                staged.run_dir, staged.path = self.run_dir, self.path
                db = staged.connection
                db.executescript("""
                    CREATE TEMP TABLE changed_keys(key TEXT PRIMARY KEY);
                    CREATE TEMP TRIGGER track_insert AFTER INSERT ON state
                    BEGIN INSERT OR IGNORE INTO changed_keys VALUES(NEW.key); END;
                    CREATE TEMP TRIGGER track_update AFTER UPDATE ON state
                    BEGIN REPLACE INTO changed_keys VALUES(NEW.key); END;
                """)
                append_tables = {"events": "timestamp,kind,details",
                                 "memories": "memory_id,update_id,record",
                                 "memory_updates": "update_id,version"}
                before = {name: db.execute(f"SELECT COALESCE(MAX(rowid),0) FROM {name}").fetchone()[0]
                          for name in append_tables}
                yield staged
                with self.connection:
                    rows = db.execute("SELECT state.key,state.value FROM state JOIN changed_keys USING(key)")
                    self.connection.executemany("INSERT INTO state VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", rows)
                    for table, columns in append_tables.items():
                        rows = db.execute(f"SELECT {columns} FROM {table} WHERE rowid>? ORDER BY rowid",
                                          (before[table],))
                        placeholders = ",".join("?" for _ in columns.split(","))
                        self.connection.executemany(f"INSERT INTO {table}({columns}) VALUES({placeholders})", rows)

    @contextmanager
    def locked(self) -> Iterator[RunStore]:
        """Acquire an OS-backed exclusive controller lock without stale-file guessing."""
        self._writeable()
        if self._lock_file is not None:
            raise RuntimeError("The run is already locked by this controller")
        handle = (self.run_dir / ".lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError("Another controller is already running in this run directory") from exc
        self._lock_file = handle
        try:
            yield self
        finally:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_file = None
                handle.close()

    run_lock = locked


def read_memory(path, task, protocol):
    try:
        with RunStore(path, create=False) as source:
            config = source.get("config")
            prior = config.get("scenario") if isinstance(config, dict) else None
            if not isinstance(prior, dict):
                raise ValueError("memory_source journal lacks its task configuration")
            if source.get("status") != "completed" or prior.get("task_id") != task:
                raise ValueError("memory_source must be a completed run for the same task")
            validate_protocol_id(prior.get("protocol_id"), protocol, "memory_source")
            records = [MemoryRecord.model_validate(row) for row in source.memories()]
    except (sqlite3.Error, OSError) as exc:
        raise ValueError(f"Unreadable memory_source journal: {path}") from exc
    return prior["protocol_id"], [record for record in records if record.task_id == task and record.status != "retracted"]
