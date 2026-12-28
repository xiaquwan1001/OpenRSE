"""Trusted source supervisor and its stage-local worker entrypoint."""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import subprocess

from .provenance import file_hash, input_fingerprint
from .source import changed_lines, workspace_tools
from .worker import supplementary_hashes, verify_loaded


class CandidateFailure(ValueError):
    """The guest ran and the candidate failed its execution or evidence checks."""


def isolation():
    path = Path(__file__).resolve().parents[2] / "runtime/isolation.py"
    spec = importlib.util.spec_from_file_location("_openrse_isolation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def child(spec, train, evaluate, stage, kind):
    import numpy as np
    from .loaded import LoadedSource

    base = Path(os.environ["OPENRSE_CANDIDATE_ROOT"])
    data = Path(os.environ["OPENRSE_INPUT"])
    out = base.parent / "result"
    out.mkdir()
    cfg = json.loads((base / "model.json").read_text())
    if stage == "train":
        result = train(base, data, out, cfg, kind) or {}
        (out / "measurements.json").write_text(json.dumps(result))
        return
    if stage != "evaluate":
        raise ValueError(f"Unknown isolated stage: {stage}")
    # Stage receives exclusively previously sealed weights and fitted preprocessing.
    weights = Path(os.environ["OPENRSE_WEIGHTS"])
    shutil.copytree(weights, out, dirs_exist_ok=True)
    receipt = Path(os.environ["OPENRSE_LOAD_RECEIPT"])
    watcher = LoadedSource(base, json.loads(os.environ["OPENRSE_LINES"]))
    watcher.start()
    sys.path.insert(0, str(base))
    predictions, _ = evaluate(base, data, out, cfg)
    np.savez(out / "validation.npz", **predictions)
    if spec.TASK not in ("intsr", "onetrans", "rankmixer"):
        watcher.save(receipt)


def copy_weights(source, dest):
    for name in ["checkpoint.pt", "rec.pt", "preprocessing"]:
        path = source / name
        if path.is_dir():
            shutil.copytree(path, dest / name)
        elif path.is_file():
            shutil.copyfile(path, dest / name)
    if not (dest / "checkpoint.pt").is_file():
        raise ValueError("Missing checkpoint")


def canonical_predictions(task, raw, target, truth):
    import numpy as np

    if task != "intsr":
        shutil.copyfile(raw, target)
        return
    with np.load(raw, allow_pickle=False) as pred:
        candidates = pred["candidates"]
        canonical = truth["candidates"]
        if (
            not np.array_equal(pred["ids"], truth["ids"])
            or not np.array_equal(pred["groups"], truth["groups"])
            or candidates.shape != canonical.shape
            or not np.array_equal(candidates, np.sort(canonical, axis=1))
        ):
            raise ValueError(
                "IntSR returned a different blinded candidate pool or row identity"
            )
        order = np.argsort(
            np.argsort(canonical, axis=1, kind="stable"), axis=1, kind="stable"
        )
        scores = np.take_along_axis(pred["scores"], order, axis=1)
        np.savez(
            target,
            ids=truth["ids"],
            candidates=canonical,
            groups=truth["groups"],
            scores=scores,
        )


def local_runtime_record():
    runtime = json.loads(os.environ.get("OPENRSE_LOCAL_RUNTIME", "null"))
    if (not isinstance(runtime, dict) or not runtime.get("python")
            or Path(runtime["python"]) != Path(sys.executable)):
        raise ValueError("Missing local runtime identity or worker interpreter differs")
    return {"executor": "local", "local_runtime": runtime}


def container_child(runner, task_worker, source, scratch, projection, weights, stage, kind, env):
    runtime = Path(__file__).parent
    task = task_worker.parent.name
    mounts = [
        *(runner.Mount(runtime / name, "/runner/autorse/" + name) for name in (
            "worker.py", "loaded.py", "sampling.py", "isolated_worker.py",
            "settings.py", "provenance.py", "source.py", "execution.py", "execution_support.py",
        )),
        *(runner.Mount(task_worker.with_name(name), f"/runner/{task}/{name}")
          for name in ("worker.py", "spec.py")),
        runner.Mount(scratch, "/trial", True),
        runner.Mount(source, "/trial/base"),
        runner.Mount(projection, "/input"),
    ]
    if weights is not None:
        mounts.append(runner.Mount(weights, "/weights"))
    run = runner.run_isolated(
        ["python", "-I", f"/runner/{task}/worker.py", "isolated-child", stage, kind],
        mounts, cwd="/trial", gpu=True, device=os.environ.get("OPENRSE_DEVICE"),
        env={**env, "OPENRSE_INPUT": "/input", "OPENRSE_WEIGHTS": "/weights",
             "OPENRSE_CANDIDATE_ROOT": "/trial/base", "OPENRSE_LOAD_RECEIPT": "/trial/loaded.json"},
    )
    return {"image_id": run.image_id}


def local_child(task_worker, source, scratch, projection, weights, stage, kind, env):
    # Task code writes intermediates next to its source directory. Keep those in the attempt.
    tools = workspace_tools()
    base = tools.copy_workspace(source, scratch / "base")
    # Rank, launch evidence and import paths belong to this attempt, not the caller's shell.
    inherited = {k: v for k, v in os.environ.items() if not k.startswith("OPENRSE_") and k not in (
        "LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "PYTHONHOME", "PYTHONPATH",
    )}
    child_env = {**inherited, **env, "OPENRSE_EXECUTOR": "local", "OPENRSE_INPUT": str(projection),
                 "PYTHONDONTWRITEBYTECODE": "1", "OPENRSE_CANDIDATE_ROOT": str(base),
                 "OPENRSE_LOAD_RECEIPT": str(scratch / "loaded.json")}
    device = os.environ.get("OPENRSE_DEVICE")
    if device:
        child_env["CUDA_VISIBLE_DEVICES"] = str(isolation().gpu_device(device))
    if weights is not None:
        child_env["OPENRSE_WEIGHTS"] = str(weights)
    subprocess.run([sys.executable, "-I", "-B", str(task_worker), "isolated-child", stage, kind],
                   cwd=scratch, env=child_env, check=True)
    if tools.source_digest(base) != tools.source_digest(source):
        raise CandidateFailure("Candidate changed the stage's source snapshot")


def supervise(spec, stage, manifest, source, out, kind, cfg):
    from .views import build_view
    from .truth import truth
    import numpy as np

    version = manifest.get("source_protocol")
    if version != "autorse-isolated-v3" and not (
            version == "autorse-isolated-v4" and spec.TASK in ("rankmixer", "onetrans")):
        raise ValueError(
            "Historical source protocol requires a fresh isolated baseline"
        )
    if stage not in ("train", "evaluate"):
        raise ValueError(f"Unknown source stage: {stage}")
    executor = os.environ.get("OPENRSE_EXECUTOR", "docker")
    if executor == "local":
        provenance = local_runtime_record()
    elif executor == "docker":
        runner = isolation()
        runner.resolve_image(runner.research_image())
    else:
        raise ValueError(f"Unknown source executor: {executor}")
    tools = workspace_tools()
    task = spec.TASK
    effective_protocol = manifest["protocol_id"]
    if os.environ.get("OPENRSE_EXECUTION"):
        from .execution import execution_protocol_id
        execution_request = json.loads(os.environ["OPENRSE_EXECUTION"])
        effective_protocol = execution_protocol_id(effective_protocol, execution_request.get("formal_execution"))
        if execution_request.get("protocol_id") != effective_protocol:
            raise ValueError("Execution request differs from the formal training protocol")
    reference = Path(manifest["prepared_source"])
    data = Path(manifest["input"])
    if (
        tools.source_digest(reference) != manifest["prepared_sha256"]
        or input_fingerprint(data) != manifest["data_sha256"]
    ):
        raise ValueError("Prepared source/data changed")
    snapshot = tools.source_digest(source)
    if stage == "evaluate":
        training = json.loads((out / "training.json").read_text())
        if (training.get("executor", "docker") != executor
                or (executor == "local" and training.get("local_runtime") != provenance["local_runtime"])):
            raise ValueError("Prediction used a different runtime from training")
        if (
            training["trained_source_sha256"] != snapshot
            or training["checkpoint"] != file_hash(out / "checkpoint.pt")
            or training["supplementary_hashes"] != supplementary_hashes(out)
        ):
            raise ValueError("Candidate or checkpoint differs from training")
    with tempfile.TemporaryDirectory(prefix=f"{stage}-", dir=out.parent) as directory:
        temp = Path(directory)
        scratch = temp / "scratch"
        scratch.mkdir()
        projection = temp / "input"
        build_view(task, data, projection, training=stage == "train")
        view_sha256 = input_fingerprint(projection)
        worker = Path(spec.__file__).resolve().with_name("worker.py")
        weights = None
        if stage == "evaluate":
            weights = temp / "weights"
            weights.mkdir()
            copy_weights(out, weights)
        env = dict(
            OPENRSE_KIND=kind,
            OPENRSE_STAGE=stage,
            OPENRSE_SOURCE_PROTOCOL=version,
            OPENRSE_LINES=json.dumps(changed_lines(reference, source)),
        )
        if os.environ.get("OPENRSE_EXECUTION"):
            env["OPENRSE_EXECUTION"] = os.environ["OPENRSE_EXECUTION"]
            env["OPENRSE_EXECUTION_TASK"] = task
        if stage == "train" and task in ("rankmixer", "onetrans"):
            from .sampling import training_input_path
            env["OPENRSE_SAMPLING_TASK"] = task
            env["OPENRSE_TRAIN_INPUT_PATH"] = training_input_path(reference, task) or ""
        try:
            if executor == "local":
                local_child(worker, source, scratch, projection, weights, stage, kind, env)
                if input_fingerprint(projection) != view_sha256:
                    raise CandidateFailure("Candidate changed the stage's input projection")
            else:
                (scratch / "base").mkdir()
                provenance = container_child(runner, worker, source, scratch, projection, weights, stage, kind, env)
        except subprocess.CalledProcessError as exc:
            if executor == "docker" and exc.returncode in (124, 126, 127, 137):
                raise
            raise CandidateFailure(f"{task} {stage} exited {exc.returncode}") from exc
        if tools.source_digest(source) != snapshot:
            raise ValueError("Source changed during isolated job")
        try:
            loaded = json.loads((scratch / "loaded.json").read_text())
            verify_loaded(loaded, source, task)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise CandidateFailure(f"Invalid candidate load evidence: {exc}") from exc
        result = scratch / "result"
        if stage == "evaluate" and any(training.get(key) != value for key, value in provenance.items()):
            raise ValueError("Prediction used a different runtime from training")
        provenance = {**loaded, **provenance, "source_protocol": manifest["source_protocol"],
                      "view_sha256": view_sha256}
        if stage == "train":
            if os.environ.get("OPENRSE_EXECUTION"):
                from .execution import validate_execution_receipt
                validate_execution_receipt(json.loads(os.environ["OPENRSE_EXECUTION"]), loaded.get("execution", {}),
                                           task=task, candidate_argv=loaded.get("candidate_argv"))
            if not loaded.get("optimizer_steps") or not loaded.get(
                "parameter_update_observed"
            ):
                raise CandidateFailure("Training produced no observed optimizer update")
            if task in ("rankmixer", "onetrans"):
                from .sampling import validate_training_order
                try:
                    if not isinstance(provenance.get("sampling"), dict):
                        raise ValueError("Missing order observation")
                    if provenance["sampling"].get("reference_training_input_path_sha256") != env["OPENRSE_TRAIN_INPUT_PATH"]:
                        raise ValueError("Reference training input path changed")
                    provenance["sampling"].update(view_sha256=view_sha256, source_sha256=snapshot)
                    validate_training_order(provenance, task, version, view_sha256, snapshot)
                except ValueError as exc:
                    raise CandidateFailure(f"Invalid training-order evidence: {exc}") from exc
            metrics = json.loads((result / "measurements.json").read_text())
            copy_weights(result, out)
            receipt = dict(
                kind=kind,
                settings=cfg,
                observed=metrics.get("observed", {}),
                steps=metrics.get("steps"),
                trained_source_sha256=snapshot,
                checkpoint=file_hash(out / "checkpoint.pt"),
                supplementary_hashes=supplementary_hashes(out),
                **provenance,
            )
            (out / "training.json").write_text(json.dumps(receipt), encoding="utf-8")
        else:
            if (
                file_hash(result / "checkpoint.pt") != training["checkpoint"]
                or supplementary_hashes(result) != training["supplementary_hashes"]
            ):
                raise ValueError(
                    "Prediction used a different runtime, checkpoint or preprocessor"
                )
            observed_truth = truth(task, data)
            try:
                canonical_predictions(
                    task,
                    result / "validation.npz",
                    out / "validation.npz",
                    observed_truth,
                )
                with np.load(out / "validation.npz", allow_pickle=False) as pred:
                    if not np.array_equal(pred["ids"], observed_truth["ids"]):
                        raise ValueError(
                            "Prediction sample identities differ from the frozen protocol"
                        )
            except (ValueError, KeyError, FileNotFoundError, IndexError) as exc:
                raise CandidateFailure(
                    f"Invalid output from candidate inference: {exc}"
                ) from exc
            np.savez(out / "truth.npz", **observed_truth)
            receipt = dict(
                protocol=effective_protocol,
                kind=kind,
                checkpoint=training["checkpoint"],
                predictions=file_hash(out / "validation.npz"),
                truth=file_hash(out / "truth.npz"),
                inference_source_sha256=snapshot,
                supplementary_hashes=training["supplementary_hashes"],
                **provenance,
            )
            (out / "protocol.json").write_text(json.dumps(receipt), encoding="utf-8")
