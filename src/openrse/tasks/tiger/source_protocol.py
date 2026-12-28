"""Run editable TIGER source in separate training/inference processes and score its predictions."""

import argparse
import json
import hashlib
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from openrse.tasks.autorse.loaded import LoadedSource
from openrse.tasks.autorse.source import changed_lines
from openrse.tasks.autorse.execution import execution_protocol_id, read_request, validate_execution_receipt
from openrse.tasks.tiger.protocol import (
    RANK_AGGREGATION,
    evaluate,
    file_hash,
    input_fingerprint,
    load_manifest,
    protocol_id,
    rank_metrics,
    write_json,
)
from openrse.runtime.workspace import copy_workspace, source_digest


class InvalidCandidate(ValueError):
    """The trusted supervisor observed a candidate failure or invalid candidate output."""


def validate_training_epochs(records, default_epochs, execution=None):
    """Only an explicit training limit may shorten the pinned epoch schedule."""
    spec = execution.get("execution", {}) if execution else {}
    bounded = any(spec.get(key) is not None for key in ("max_optimizer_steps", "max_epochs"))
    limit = spec.get("max_epochs", default_epochs)
    try:
        actual = [row["epoch"] for row in records]
        valid = (bool(records) and actual == list(range(len(records)))
                 and all(type(value) is int for value in actual)
                 and (len(records) <= limit if bounded else len(records) == default_epochs)
                 and all(type(row["train_loss"]) in (float, int) and math.isfinite(row["train_loss"])
                         for row in records))
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed TIGER epoch and loss record") from exc
    if not valid:
        raise ValueError("TIGER epochs differ from the pinned schedule or explicit training limit")


def dataset_view(data, directory, *, training):
    """Expose the public features and histories, withholding all formal targets."""
    import numpy as np

    view = directory / "input"
    view.mkdir()
    for name in (
        "catalog.npy",
        "item_embeddings.npy",
        "item_popularity.npy",
        "item_semantic_ids.npy",
        "metadata.json",
    ):
        shutil.copyfile(data / name, view / name)
    history = view / "train_sequences"
    shutil.copytree(data / history.name, history)
    validation = view / "validation"
    validation.mkdir()
    if not training:
        shutil.copyfile(data / "validation/user_ids.npy", validation / "user_ids.npy")
        return view
    # Chronological inner selection split: every tenth eligible user's last training event.
    users = np.load(history / "user_ids.npy")
    offsets = np.load(history / "offsets.npy")
    items = np.load(history / "items.npy")
    lengths = np.diff(offsets)
    rows = np.flatnonzero(lengths >= 3)[::10]
    if len(rows) == 0:
        raise ValueError("TIGER retraining needs histories with at least three interactions.")
    ends = offsets[rows + 1] - 1
    keep = np.ones(len(items), dtype=bool)
    keep[ends] = False
    np.save(validation / "user_ids.npy", users[rows])
    np.save(validation / "target_items.npy", items[ends])
    timestamps = np.load(history / "timestamps.npy")
    np.save(validation / "target_timestamps.npy", timestamps[ends])
    np.save(history / "timestamps.npy", timestamps[keep])
    np.save(history / "items.npy", items[keep])
    lengths[rows] -= 1
    np.save(history / "offsets.npy", np.r_[0, np.cumsum(lengths)].astype(offsets.dtype))
    pop = np.load(view / "item_popularity.npy")
    np.save(view / "item_popularity.npy", np.bincount(items[keep], minlength=len(pop)).astype(pop.dtype))
    for path, fields in (
        (history / "metadata.json", {"interactions": int(keep.sum())}),
        (view / "metadata.json", {"train_interactions": int(keep.sum()), "validation_queries": len(rows)}),
    ):
        write_json(path, {**json.loads(path.read_text()), **fields})
    return view


def run_trainer(source, output, recipe):
    """Record actual optimizer steps and observe a parameter update during candidate training."""
    import torch
    import torch.optim.optimizer as optimizer_hooks

    steps = 0
    updated = False
    reference = None
    budget = None
    execution = recipe.get("execution_request")
    if execution:
        helper_root = Path(__file__).resolve().parents[1] / "autorse"
        sys.path.insert(0, str(helper_root))
        from execution_support import install_budget, launch_arguments
        budget = install_budget(execution, "tiger")
        os.environ.update(OPENRSE_EXECUTION=json.dumps(execution), OPENRSE_EXECUTION_TASK="tiger",
                          OPENRSE_CANDIDATE_ROOT=str(source))
        from torch.utils.data import DataLoader
        original_loader_init = DataLoader.__init__
        def observed_init(self, dataset, *args, **kwargs):
            budget.observe_users(dataset)
            return original_loader_init(self, dataset, *args, **kwargs)
        DataLoader.__init__ = observed_init

    def before(optimizer, args, kwargs):
        nonlocal reference
        if not updated:
            for group in optimizer.param_groups:
                tensor = next((p for p in group["params"] if p.grad is not None), None)
                if tensor is not None:
                    reference = (tensor, tensor.detach().clone())
                    break

    def after(optimizer, args, kwargs):
        nonlocal steps, reference, updated
        steps += 1
        if budget:
            budget.calls += 1
        if reference is not None:
            tensor, initial = reference
            updated = not torch.equal(tensor.detach(), initial)
            reference = None

    pre = optimizer_hooks.register_optimizer_step_pre_hook(before)
    post = optimizer_hooks.register_optimizer_step_post_hook(after)
    sys.path.insert(0, str(source))
    sys.argv = [
        str(source / "train.py"),
        "--epochs",
        str(recipe["epochs"]),
        "--seed",
        str(recipe["seed"]),
        "--checkpoint",
        str(output / "checkpoint.pt"),
        "--num-workers",
        "0",
        "--batch-size",
        str(recipe["train_batch_size"]),
        "--infer-batch-size",
        str(recipe["inference_batch_size"]),
        "--beam-size",
        "30",
    ]
    invocation = list(sys.argv)
    instrumented = None
    if execution:
        script, arguments = launch_arguments(source / "train.py", sys.argv[1:])
        sys.argv = [str(script), *arguments]
        invocation = list(sys.argv)
        if script == source / "train.py":
            from openrse.tasks.autorse.execution_source import prepare_execution
            instrumented = prepare_execution("tiger", source, write=False)
    try:
        if instrumented:
            exec(compile(instrumented, sys.argv[0], "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
        else:
            runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        pre.remove()
        post.remove()
        if execution:
            DataLoader.__init__ = original_loader_init
    if not updated:
        raise ValueError("TIGER candidate training produced no observed optimizer parameter update.")
    measurement = {"steps": budget.steps if budget else steps, "optimizer_step_calls": steps,
                   "parameter_update_observed": updated, "candidate_argv": invocation}
    if budget:
        measurement["execution"] = budget.summary()
        validate_execution_receipt(execution, measurement["execution"])
        if instrumented:
            measurement["budget_instrumentation"] = {"original_sha256": file_hash(source / "train.py"),
                    "executed_sha256": hashlib.sha256(instrumented.encode()).hexdigest(),
                    "transform": "trusted training budget iterators"}
    write_json(output / "optimizer.json", measurement)


def rescore(data, predictions, *, aggregation=RANK_AGGREGATION, max_users=None):
    import numpy as np

    users = np.load(data / "validation/user_ids.npy")
    labels = np.load(data / "validation/target_items.npy")
    if max_users is not None:
        users, labels = users[:max_users], labels[:max_users]
    with np.load(predictions, allow_pickle=False) as archive:
        top = archive["top_items"]
        if (
            not np.array_equal(archive["user_ids"], users)
            or top.shape != (len(users), 10)
            or top.dtype.kind not in "iu"
        ):
            raise ValueError("TIGER validation predictions do not match official users and top-10.")
    store = data / "train_sequences"
    indices = np.load(store / "user_ids.npy")
    rows = np.searchsorted(indices, users)
    if (rows >= len(indices)).any() or not np.array_equal(indices[rows], users):
        raise ValueError("TIGER validation users missing from histories.")
    offsets = np.load(store / "offsets.npy")
    items = np.load(store / "items.npy")
    catalog_size = len(np.load(data / "item_semantic_ids.npy", mmap_mode="r"))
    if (
        len(users) == 0
        or top.min() < 1
        or top.max() >= catalog_size
        or (np.diff(np.sort(top), axis=1) == 0).any()
    ):
        raise ValueError("TIGER predictions include duplicate or out-of-catalog items.")
    if any(set(pred).intersection(items[offsets[r] : offsets[r + 1]]) for r, pred in zip(rows, top)):
        raise ValueError("TIGER predictions include seen items.")
    lengths = np.diff(offsets)[rows]
    short = lengths <= np.median(lengths)
    return (rank_metrics(top, labels, aggregation=aggregation),
            rank_metrics(top[short], labels[short], aggregation=aggregation)["ndcg_at_10"])


def calibration_parameters(path):
    """Validate the candidate-to-supervisor JSON boundary before publishing a result."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise ValueError("expected a regular JSON file up to 1 MiB")
        parameters = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parameters, dict):
            raise ValueError("expected a JSON object")
        json.dumps(parameters, allow_nan=False)
    except (ValueError, OSError, RecursionError) as exc:
        raise InvalidCandidate(f"Invalid TIGER calibration parameters: {exc}") from exc
    return parameters


def stage_calibration_for_prediction(output, receipt, private, *, parameters=None):
    """Prepare the read-only input for one isolated prediction (including a control)."""
    artifact = output / "calibration.json"
    record = receipt.get("calibration")
    if record is not None:
        if not artifact.is_file() or artifact.is_symlink() or file_hash(artifact) != record["sha256"]:
            raise ValueError("Frozen TIGER calibration differs from its training receipt.")
        if parameters is None:
            shutil.copyfile(artifact, private / "calibration.json")
    elif artifact.exists():
        raise ValueError("TIGER calibration file has no training receipt.")
    if parameters is not None:
        write_json(private / "calibration.json", parameters)


CHILD_STAGES = {"stage": "train-child", "evaluate": "predict-child", "calibrate": "calibrate-child"}


def _launch_local_child(stage, source, view, scratch, recipe):
    private = scratch.parent
    candidate = copy_workspace(source, private / "candidate")
    local_view = private / "input"
    if local_view != view:
        # A preflight has its own temporary directory and working files.
        shutil.copytree(view, local_view)
    (private / "working").mkdir()
    local_recipe = dict(recipe, input=str(local_view))
    if stage == "calibrate":
        local_recipe["checkpoint"] = str(private / "fixed.pt")
    conf = private / "recipe.json"
    write_json(conf, local_recipe)
    env = os.environ.copy()
    env["TIGER_DATA_DIR"] = str(private)
    env.pop("TIGER_CALIBRATION_FILE", None)
    calibration = private / "calibration.json"
    if stage == "evaluate" and calibration.is_file():
        env["TIGER_CALIBRATION_FILE"] = str(calibration)
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
               "--stage", CHILD_STAGES[stage], "--source", str(candidate),
               "--output", str(scratch), "--manifest", str(conf)]
    # The job supervisor owns the deadline and terminates this entire process tree.
    result = subprocess.run(command, cwd=candidate, env=env)
    if result.returncode:
        raise InvalidCandidate(f"TIGER candidate {stage} exited {result.returncode}; inspect the task log")
    if source_digest(candidate) != source_digest(source):
        raise InvalidCandidate(f"TIGER candidate {stage} modified its staged source")


def launch_child(stage, source, view, scratch, recipe):
    if os.environ.get("OPENRSE_EXECUTOR") == "local":
        return _launch_local_child(stage, source, view, scratch, recipe)
    from openrse.runtime.isolation import Mount, run_isolated

    private = scratch.parent
    runtime = private / "runtime"
    trusted = Path(__file__).resolve().parents[2]
    for relative in (
        "tasks/tiger/source_protocol.py",
        "tasks/tiger/protocol.py",
        "tasks/autorse/loaded.py",
        "tasks/autorse/source.py",
        "tasks/autorse/execution.py",
        "tasks/autorse/execution_source.py",
        "tasks/autorse/execution_support.py",
        "tasks/autorse/provenance.py",
        "runtime/workspace.py",
    ):
        target = runtime / "openrse" / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(trusted / relative, target)
        for package in target.parents:
            if package == runtime:
                break
            (package / "__init__.py").touch(exist_ok=True)
    # The child receives only the blind data view, read-only candidate and standalone bridge.
    work = private / "working"
    work.mkdir()
    conf = private / "recipe.json"
    write_json(conf, recipe)
    mounts = [
        Mount(runtime, "/runtime"),
        Mount(view, "/data/input"),
        Mount(source, "/source"),
        Mount(scratch, "/job", True),
        Mount(work, "/data/working", True),
        Mount(conf, "/recipe.json"),
    ]
    env = {"TIGER_DATA_DIR": "/data", "PYTHONDONTWRITEBYTECODE": "1"}
    if stage == "calibrate":
        mounts.append(Mount(private / "fixed.pt", "/fixed.pt"))
    if stage == "evaluate" and (private / "calibration.json").is_file():
        mounts.append(Mount(private / "calibration.json", "/calibration.json"))
        env["TIGER_CALIBRATION_FILE"] = "/calibration.json"
    # The trusted outer Python waits for the child. A candidate's sys.exit(125)
    # therefore cannot masquerade as a Docker startup error on the host.
    bridge = "import subprocess,sys; child=subprocess.run(sys.argv[1:]); sys.exit(65 if child.returncode else 0)"
    argv = ["python", "-I", "-c", bridge, "python", "-I", "-B",
            "/runtime/openrse/tasks/tiger/source_protocol.py", "--stage",
            CHILD_STAGES[stage], "--source", "/source",
            "--output", "/job", "--manifest", "/recipe.json"]
    try:
        result = run_isolated(argv, mounts, cwd="/source", gpu=True,
                              device=os.environ.get("OPENRSE_DEVICE"), env=env)
    except subprocess.CalledProcessError as exc:
        if exc.returncode==65:
            raise InvalidCandidate(f"TIGER candidate {stage} process failed; inspect the isolated job log") from exc
        raise RuntimeError(f"TIGER isolated supervisor ended with exit {exc.returncode}") from exc
    if result.stdout:
        print(result.stdout, flush=True)
    result.check_returncode()


def run(stage, mode, manifest, source, output, baseline, kind=None, *, parent_control=None, parent_control_requirement=None, execution=None):
    data = Path(manifest["input"])
    if input_fingerprint(data) != manifest["data_sha256"]:
        raise ValueError("TIGER public data changed.")
    if source_digest(baseline) != manifest["source_sha256"]:
        raise ValueError("Pinned TIGER baseline source changed.")
    source_hash = source_digest(source)
    identity = {
        "protocol_id": execution_protocol_id(protocol_id(manifest, mode), execution.get("formal_execution")) if execution else protocol_id(manifest, mode),
        "training_mode": mode,
        "candidate_source_sha256": source_hash,
        "data_sha256": manifest["data_sha256"],
    }
    executor = os.environ.get("OPENRSE_EXECUTOR", "docker")
    if executor == "local":
        runtime = json.loads(os.environ.get("OPENRSE_LOCAL_RUNTIME", "null"))
        if not isinstance(runtime, dict) or not runtime:
            raise ValueError("Missing local TIGER task runtime")
        identity.update(executor="local", local_runtime=runtime)
    elif executor != "docker":
        raise ValueError(f"Unknown TIGER task executor: {executor}")
    receipt_path = output / "protocol.json"
    if stage=="evaluate":
        staged=json.loads(receipt_path.read_text(encoding="utf-8"))
        if staged.get("executor", "docker") != executor:
            raise ValueError("TIGER inference executor differs from training")
        if kind is not None and staged.get("kind")!=kind:
            raise ValueError("TIGER inference purpose differs from training")
        kind=staged.get("kind")
        if kind not in {"formal","baseline","probe"}:
            raise ValueError("TIGER training receipt lacks its experiment purpose")
    identity["kind"]=kind or "formal"
    limit = execution["execution"].get("max_evaluation_users") if execution else None
    if execution:
        if execution["protocol_id"] != identity["protocol_id"] or execution["kind"] != identity["kind"]:
            raise ValueError("TIGER execution request identity differs from this experiment")
        if limit is not None and identity["kind"] != "probe":
            raise ValueError("Only a probe may reduce evaluation users")
        identity["execution_sha256"] = execution["sha256"]
    needs_preflight = identity["kind"] == "formal" and mode == "fixed_checkpoint"
    if needs_preflight:
        from openrse.tasks.tiger import preflight
        if stage == "stage":
            identity.update(decoding_preflight_version=preflight.VERSION, parent_control_requirement=parent_control_requirement)
    weights = output / "checkpoint.pt"
    started = time.monotonic()
    if stage == "stage" and mode == "fixed_checkpoint":
        shutil.copyfile(manifest["checkpoint"], weights)
        if file_hash(weights) != manifest["checkpoint_sha256"]:
            raise ValueError("TIGER frozen checkpoint mismatch.")
        if not (source / "calibrate.py").is_file():
            (output / "calibration.json").unlink(missing_ok=True)
            write_json(receipt_path, {**identity, "checkpoint_sha256": manifest["checkpoint_sha256"]})
            return
        stage = "calibrate"
    if stage == "evaluate":
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            any(receipt.get(k) != v for k, v in identity.items())
            or file_hash(weights) != receipt["checkpoint_sha256"]
        ):
            raise ValueError("Source or checkpoint differs from staged training receipt.")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        private = Path(temp)
        view = dataset_view(data, private, training=stage in ("stage", "calibrate"))
        if stage == "evaluate" and limit is not None:
            import numpy as np
            path = view / "validation/user_ids.npy"
            np.save(path, np.load(path)[:limit])
        projected_hash = input_fingerprint(view)
        recipe = {
            key: manifest[key] for key in ("epochs", "seed", "train_batch_size", "inference_batch_size")
        }
        recipe["changed_lines"] = changed_lines(baseline, source)
        if execution:
            recipe["execution_request"] = execution
        scratch = private / "output"
        scratch.mkdir()
        if stage == "calibrate":
            recipe.update(input="/data/input", checkpoint="/fixed.pt")
            shutil.copyfile(weights, private / "fixed.pt")
        if stage == "evaluate":
            stage_calibration_for_prediction(output, receipt, private)
            recipe.update(
                input="/data/input",
                data_sha256=projected_hash,
                checkpoint_sha256=receipt["checkpoint_sha256"],
            )
            shutil.copyfile(weights, scratch / "checkpoint.pt")
            preflight_evidence = {}
            if needs_preflight:
                import numpy as np

                requirement = preflight.control_requirement(parent_control)
                if "decoding_preflight_version" in receipt and (
                        receipt["decoding_preflight_version"] != preflight.VERSION
                        or "parent_control_requirement" not in receipt or requirement != receipt["parent_control_requirement"]):
                    raise ValueError("TIGER decoding preflight requirement differs from the training plan.")
                preflight.check_decoding(source, view, weights, recipe, receipt, output, parent_control)
                parent_sha256 = parent_control["sha256"] if parent_control is not None else None
                digest = preflight.verify_receipt(output, receipt, requirement, parent_sha256,
                                                  np.load(view / "validation/user_ids.npy", allow_pickle=False))
                preflight_evidence = {"decoding_preflight_version": preflight.VERSION, "decoding_preflight_sha256": digest,
                                      "parent_control_requirement": requirement, "parent_predictions_sha256": parent_sha256}
        launch_child(stage, source, view, scratch, recipe)
        if (
            input_fingerprint(view) != projected_hash
            or input_fingerprint(data) != identity["data_sha256"]
            or source_digest(source) != source_hash
        ):
            raise ValueError("Candidate modified data or source during execution.")
        loaded = json.loads((scratch / "loaded.json").read_text())
        entry = {"stage": (execution["execution"].get("entrypoint") or "train.py") if execution else "train.py",
                 "calibrate": "calibrate.py", "evaluate": "evaluate.py"}[stage]
        if entry not in loaded["loaded"]:
            raise InvalidCandidate(f"TIGER candidate entry was not loaded: {entry}")
        for name, digest in loaded["loaded"].items():
            path = (source / name).resolve()
            if not path.is_relative_to(source.resolve()) or file_hash(path) != digest:
                raise ValueError(f"Loaded TIGER source differs from candidate: {name}")
        if stage == "calibrate":
            if file_hash(private / "fixed.pt") != manifest["checkpoint_sha256"] or file_hash(weights) != manifest["checkpoint_sha256"]:
                raise ValueError("TIGER checkpoint changed during calibration.")
            parameters = calibration_parameters(scratch / "calibration.json")
            artifact = output / "calibration.json"
            write_json(artifact, parameters)
            write_json(receipt_path, {
                **identity, "checkpoint_sha256": manifest["checkpoint_sha256"],
                "calibration": {"sha256": file_hash(artifact), "training_data_sha256": projected_hash,
                                "seconds": time.monotonic() - started, "seed": recipe["seed"]},
                "training_loaded": loaded,
            })
        elif stage == "stage":
            if not (scratch / "checkpoint.pt").is_file() or not (private / "working/experiment_log.jsonl").is_file():
                raise InvalidCandidate("TIGER candidate did not produce a checkpoint and epoch records.")
            digest = file_hash(scratch / "checkpoint.pt")
            if digest == manifest.get("checkpoint_sha256"):
                raise InvalidCandidate("Retraining returned the pre-existing fixed checkpoint.")
            evidence = json.loads((scratch / "optimizer.json").read_text(encoding="utf-8"))
            try:
                records = [json.loads(line) for line in (private/"working/experiment_log.jsonl").read_text().splitlines()]
                validate_training_epochs(records, recipe["epochs"], execution)
            except (ValueError, KeyError, TypeError) as exc:
                raise InvalidCandidate("Malformed TIGER epoch and loss record") from exc
            (scratch / "checkpoint.pt").replace(weights)
            write_json(
                receipt_path,
                {
                    **identity,
                    "checkpoint_sha256": digest,
                    "optimizer": evidence,
                    "epochs": records,
                    "training_data_sha256": projected_hash,
                    "seed": recipe["seed"],
                    "training_loaded": loaded,
                },
            )
        else:
            import numpy as np

            predictions = scratch / "validation.npz"
            try:
                metrics, short_score = rescore(data, predictions, max_users=limit)
            except (ValueError, IndexError, KeyError, FileNotFoundError) as exc:
                raise InvalidCandidate(f"Invalid TIGER candidate predictions: {exc}") from exc
            if (
                file_hash(scratch / "checkpoint.pt") != receipt["checkpoint_sha256"]
                or file_hash(weights) != receipt["checkpoint_sha256"]
            ):
                raise ValueError("Checkpoint changed during inference.")
            predictions.replace(output / "validation.npz")
            truth = output / "truth.npz"
            np.savez_compressed(
                truth,
                user_ids=np.load(data / "validation/user_ids.npy")[:limit],
                target_items=np.load(data / "validation/target_items.npy")[:limit],
            )
            diagnostics = json.loads((scratch / "inference.json").read_text())
            diagnostics["short_history_ndcg_at_10"] = short_score
            write_json(
                output / "metrics.json",
                {
                    **identity,
                    "checkpoint_sha256": receipt["checkpoint_sha256"],
                    "predictions_sha256": file_hash(output / "validation.npz"),
                    "truth_sha256": file_hash(truth),
                    # The full scoring protocol is shared by baselines and candidates.
                    "purpose": "probe" if identity["kind"] == "probe" else "formal",
                    "score_aggregation": RANK_AGGREGATION,
                    "beam": 30,
                    "metrics": metrics,
                    "diagnostics": diagnostics,
                    "inference_loaded": loaded,
                    **preflight_evidence,
                    **({"calibration_sha256": receipt["calibration"]["sha256"]} if "calibration" in receipt else {}),
                    "seconds": time.monotonic() - started,
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True, choices=["stage", "evaluate", "train-child", "predict-child", "calibrate-child"]
    )
    parser.add_argument("--mode", choices=["retrain", "fixed_checkpoint"], default="fixed_checkpoint")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--parent-control", type=json.loads)
    parser.add_argument("--parent-control-requirement", type=json.loads)
    parser.add_argument("--kind", choices=["baseline","formal","probe"])
    parser.add_argument("--execution", type=Path)
    for arg in ("source", "output", "manifest"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    if args.stage in ("train-child", "predict-child", "calibrate-child"):
        recipe = json.loads(args.manifest.read_text(encoding="utf-8"))
        recorder = LoadedSource(source, recipe["changed_lines"])
        recorder.start()
        try:
            if args.stage == "train-child":
                run_trainer(source, output, recipe)
            elif args.stage == "calibrate-child":
                sys.path.insert(0, str(source))
                hook = runpy.run_path(str(source / "calibrate.py"))["calibrate"]
                parameters = hook(Path(recipe["input"]), Path(recipe["checkpoint"]), recipe["seed"])
                if not isinstance(parameters, dict):
                    raise ValueError("calibrate() must return a JSON object")
                write_json(output / "calibration.json", parameters)
            else:
                evaluate(source, output, recipe, predictions_only=True)
        finally:
            recorder.save(output / "loaded.json")
    else:
        try:
            run(args.stage, args.mode, load_manifest(args.manifest), source, output, args.baseline.resolve(), args.kind,
                parent_control=args.parent_control, parent_control_requirement=args.parent_control_requirement,
                execution=read_request(args.execution) if args.execution else None)
        except InvalidCandidate as exc:
            print(str(exc), file=sys.stderr, flush=True)
            raise SystemExit(65) from exc


if __name__ == "__main__":
    # The preflight imports the package module. Use its exception classes in
    # the CLI as well so candidate errors retain their repairable exit status.
    from openrse.tasks.tiger.source_protocol import main as protocol_main
    protocol_main()
