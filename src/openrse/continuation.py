"""Create an independent research budget from a verified, finalized parent run."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from openrse.config import archived_config, load_archived_config, save_config
from openrse.contracts import ArtifactBundle, BudgetConfig, CapabilityUpdate, ExperimentResult, MemoryRecord
from openrse.execution.steps import validate_required_artifacts
from openrse.orchestrator import ResearchOrchestrator
from openrse.store import RunStore
from openrse.tasks import get_adapter
from openrse.tasks.autorse.provenance import strict_files
from openrse.runtime.workspace import copy_workspace, file_digest, source_digest
from openrse.runtime.jobs import device_path, lease
from openrse.workflow import write_json


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _copy_capabilities(store, parent, stage, dest):
    """Relocate only capability files whose publication recorded their hashes."""
    publications = [json.loads(value) for (value,) in store.connection.execute(
        "SELECT value FROM state WHERE key LIKE 'capability_publication:%'")]
    inherited = store.get("continuation", {})
    copied, hashes = {}, {}
    for target, raw in store.get("capabilities", {}).items():
        update = CapabilityUpdate.model_validate(raw)
        if update.target != target:
            raise ValueError("Parent capability name differs from its declaration")
        files = {}
        for key, source in update.artifacts.items():
            source = source.resolve()
            if not source.is_relative_to(parent) or not source.is_file():
                raise ValueError("Parent capability file must belong to its run")
            digest = file_digest(source)
            verified = any(raw in pub["output"]["updates"] and pub["hashes"].get(str(source)) == digest
                           for pub in publications)
            if not verified and not (
                inherited.get("capability_versions", {}).get(target) == _digest(raw)
                and inherited.get("capability_hashes", {}).get(source.relative_to(parent).as_posix()) == digest
            ):
                raise ValueError("Parent capability does not match its published receipt")
            relative = Path("inheritance", "capabilities") / source.relative_to(parent)
            path = stage / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
            if file_digest(path) != digest:
                raise ValueError("Parent capability changed during continuation setup")
            files[key] = str(dest / relative)
            hashes[relative.as_posix()] = digest
        copied[target] = {**raw, "artifacts": files}
    return copied, hashes


def prepare_continuation(parent, destination, budget_updates):
    parent, dest = Path(parent).resolve(), Path(destination).resolve()
    if dest == parent or parent in dest.parents or dest in parent.parents:
        raise ValueError("Continuation requires a separate run directory outside the parent")
    if not budget_updates or not set(budget_updates) <= BudgetConfig.model_fields.keys():
        raise ValueError("Specify the new research budget")
    if not (parent / "state.sqlite").is_file():
        raise ValueError("Parent research journal is missing")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with lease(device_path("continuation:" + os.path.normcase(str(dest)))), RunStore(parent, create=False) as old:
        if dest.exists():
            raise ValueError("Continuation directory already exists. Use resume for an existing run.")
        old.connection.execute("BEGIN")
        config = load_archived_config(parent / "config.resolved.yaml")
        if archived_config(old.get("config")) != config:
            raise ValueError("Parent configuration differs from the journal")
        controller = ResearchOrchestrator(config, parent)
        summary = controller.archived_summary(old)
        if summary is None:
            raise ValueError("Continuation requires a finalized parent with a verified champion")
        winner = ExperimentResult.model_validate(old.get("champion"))
        if old.get("continuation") and winner.experiment_id == "baseline":
            inherited_baseline(old, config)
        exported = ExperimentResult.model_validate_json((parent / "final/candidate.json").read_bytes())
        if (winner != exported or old.get("result:" + winner.experiment_id) != old.get("champion")
                or winner.status != "success" or not winner.checks_passed or winner.kind == "probe"
                or winner.protocol_id != config.scenario.protocol_id
                or winner.metrics != summary["metrics"] or config.scenario.metric not in winner.metrics
                or set(winner.artifacts.hashes) != set(winner.artifacts.files)):
            raise ValueError("Parent champion, measurement, protocol or final export disagree")
        adapter = get_adapter(config.scenario.adapter)
        if adapter.inspect(config.scenario).get("ready") is False:
            raise ValueError("Parent task protocol is unavailable")
        config.budget = BudgetConfig.model_validate(config.budget.model_dump() | budget_updates)
        final = parent / "final"
        strict_files(final)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".continuation-") as tmp:
            stage = Path(tmp) / "run"
            base = Path("rounds/000")
            source = stage / base / "workspace"
            artifacts = stage / base / "artifacts"
            artifacts.mkdir(parents=True)
            copy_workspace(final / "source", source)
            if source_digest(source) != winner.code_version:
                raise ValueError("Copied parent source differs from measured code")
            files = {}
            for name, original in winner.artifacts.files.items():
                relative = controller._artifact_relative(winner, original)
                path = artifacts / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(final / relative, path)
                if file_digest(path) != winner.artifacts.hashes[name]:
                    raise ValueError("Copied parent artifact differs from the measurement")
                files[name] = dest / base / "artifacts" / relative
            validate_required_artifacts(adapter, artifacts)
            if config.scenario.source_mode == "source" and config.scenario.task_manifest:
                protocol = json.loads((artifacts / "protocol.json").read_text(encoding="utf-8"))
                loaded = protocol.get("inference_source_sha256", protocol.get("candidate_source_sha256"))
                if loaded != winner.code_version or protocol.get("executor", "docker") != config.scenario.executor:
                    raise ValueError("The source measurement has a different candidate or executor")
                if config.scenario.executor == "local":
                    if not old.get("local_runtime") or protocol.get("local_runtime") != old.get("local_runtime"):
                        raise ValueError("Source measurement came from a different local environment")
                    from openrse.runtime.isolation import local_runtime_identity

                    if local_runtime_identity(config.scenario.python) != old.get("local_runtime"):
                        raise ValueError("The local environment differs from the parent measurement")
                else:
                    images = old.get("isolation_images") or {}
                    if not images.get("research") or protocol.get("image_id", images["research"]) != images["research"]:
                        raise ValueError("Source measurement lacks the original research image")
            if adapter.read_evaluation(artifacts) != winner.metrics:
                raise ValueError("Independent scoring disagrees with the parent champion")
            baseline = ExperimentResult(experiment_id="baseline", round_id="000", kind="baseline",
                protocol_id=winner.protocol_id, status="success", checks_passed=True, disposition="measured",
                metrics=winner.metrics,
                artifacts=ArtifactBundle(workspace=dest / base / "workspace", files=files, hashes=winner.artifacts.hashes),
                code_version=winner.code_version, evaluated_code_version=winner.code_version)
            capabilities, hashes = _copy_capabilities(old, parent, stage, dest)
            parents = old.get("continuation") or {}
            lineage = {"parent_run": str(parent), "parent_champion": winner.experiment_id,
                "parent_round": winner.round_id, "parent_candidate_sha256": file_digest(final / "candidate.json"),
                "parent_summary_sha256": file_digest(final / "summary.json"), "parent_config_sha256": file_digest(parent / "config.resolved.yaml"),
                "parent_code_version": winner.code_version, "protocol_id": winner.protocol_id,
                "parent_budget": summary["budget"], "new_budget": config.budget.model_dump(),
                "baseline_origin": "inherited_verified_measurement", "baseline_sha256": _digest(baseline.model_dump(mode="json")),
                "capability_hashes": hashes, "capability_versions": {k: _digest(v) for k,v in capabilities.items()},
                "parent_runtime": old.get("runtime_manifest"), "images": old.get("isolation_images"),
                "executor": config.scenario.executor, "local_runtime": old.get("local_runtime")}
            lineage["measurement_origin"] = (parents.get("measurement_origin")
                if parents and winner.experiment_id == "baseline" else None) or {
                    "run": str(parent), "experiment": winner.experiment_id,
                    "candidate_sha256": lineage["parent_candidate_sha256"]}
            memories = []
            for raw in old.memories():
                record = MemoryRecord.model_validate(raw)
                if record.task_id == config.scenario.task_id and record.status != "retracted":
                    prefix = lineage["parent_candidate_sha256"][:16] + ":"
                    memories.append(record.model_dump() | {"memory_id": prefix + record.memory_id,
                        "source_experiment": prefix + record.source_experiment,
                        "evidence": [str(parent) + "#" + evidence for evidence in record.evidence]})
            with RunStore(stage) as new, new.locked():
                new.set("config", config.model_dump(mode="json"))
                new.set("run_mode", "research")
                new.set("status", "initialized")
                new.set("continuation", lineage)
                if lineage["images"]:
                    new.set("isolation_images", lineage["images"])
                if lineage["local_runtime"]:
                    new.set("local_runtime", lineage["local_runtime"])
                if memories:
                    new.apply_memory("continuation:" + str(parent), memories)
                if capabilities:
                    new.set("capabilities", capabilities)
                if "selection_statistics" in capabilities:
                    stats = json.loads((stage / Path(capabilities["selection_statistics"]["artifacts"]["report"])
                                        .relative_to(dest)).read_text(encoding="utf-8"))
                    if stats["groups"] != old.get("action_statistics") or sorted(map(_digest, stats["observations"].values())) != sorted(
                            map(_digest, old.get("selection_statistics", {}).values())):
                        raise ValueError("Parent policy statistics disagree with the published report")
                    new.set("action_statistics", stats["groups"])
                    new.set("selection_statistics", {str(parent) + "#" + key: row for key, row in stats["observations"].items()})
                if old.get("imported_memory") is not None:
                    new.set("imported_memory", old.get("imported_memory"))
                new.set("result:baseline", baseline.model_dump(mode="json"))
                new.update_champion(baseline.model_dump(mode="json"), config.scenario.direction, config.scenario.metric, winner.protocol_id)
                new.add_event("continuation_initialized", {"parent_run": str(parent), "parent_champion": winner.experiment_id})
            save_config(config, stage / "config.resolved.yaml")
            write_json(stage / "continuation.json", lineage)
            write_json(stage / base / "result.json", baseline)
            stage.rename(dest)
    return config


def inherited_baseline(store, config):
    """Verify the local inherited snapshot before resuming a linked run."""
    lineage = store.get("continuation")
    if not lineage:
        return None
    if json.loads((store.run_dir / "continuation.json").read_text(encoding="utf-8")) != lineage:
        raise ValueError("Continuation lineage differs from its journal")
    raw = store.get("result:baseline")
    if _digest(raw) != lineage["baseline_sha256"] or config.scenario.protocol_id != lineage["protocol_id"]:
        raise ValueError("Inherited measurement or protocol changed")
    if (lineage.get("executor", config.scenario.executor) != config.scenario.executor
            or lineage.get("images") != store.get("isolation_images")
            or lineage.get("local_runtime") != store.get("local_runtime")):
        raise ValueError("Inherited measurement execution environment changed")
    baseline = ExperimentResult.model_validate(raw)
    if (source_digest(baseline.artifacts.workspace) != baseline.code_version or
            any(file_digest(path) != baseline.artifacts.hashes[key] for key, path in baseline.artifacts.files.items()) or
            any(file_digest(store.run_dir / path) != value for path,value in lineage["capability_hashes"].items())):
        raise ValueError("Inherited champion or capability files changed")
    return baseline
