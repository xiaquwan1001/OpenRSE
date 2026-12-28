"""Record loaded candidate code and the changed lines actually observed at runtime."""

from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import weakref


class LoadedSource:
    def __init__(self, root, expected_lines):
        self.root = root.resolve()
        self.expected = {
            str((self.root / name).resolve()): set(lines)
            for name, lines in expected_lines.items()
            if lines
        }
        self.observed = {}
        self.loaded = {}
        self.training = {}
        self.execution = None

    def audit(self, event, args):
        if event != "exec":
            return
        filename = args[0].co_filename
        if not os.path.isabs(filename):
            return
        path = Path(filename).resolve()
        if path.is_relative_to(self.root) and path.is_file():
            self.loaded[path.relative_to(self.root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

    def watch_training(self):
        import torch
        from torch.optim.optimizer import (
            register_optimizer_step_pre_hook,
            register_optimizer_step_post_hook,
        )

        self.training.update(optimizer_steps=0, parameter_update_observed=False, optimizer_first_steps=[])
        samples = []
        first_steps = {}
        observed_optimizers = {}

        def before(optimizer, args, kwargs):
            prior = observed_optimizers.get(id(optimizer))
            if prior is None or prior() is not optimizer:
                groups = []
                for index, group in enumerate(optimizer.param_groups):
                    try:
                        lr = float(group["lr"])
                        if not math.isfinite(lr):
                            raise ValueError("Nonfinite optimizer learning rate")
                        groups.append({"group": index, "lr": lr})
                    except (KeyError, TypeError, ValueError):
                        groups.append({"group": index, "lr": None, "status": "unavailable"})
                first_steps[id(optimizer)] = {
                    "optimizer_class": type(optimizer).__module__ + "." + type(optimizer).__qualname__,
                    "param_groups": groups,
                }
            if self.training["parameter_update_observed"]:
                return
            samples.clear()
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    gradient = parameter.grad
                    if gradient is None or not gradient.numel():
                        continue
                    if gradient.is_sparse:
                        sparse = gradient.coalesce()
                        if not sparse._nnz():
                            continue
                        index = tuple(sparse.indices()[:, 0].unbind())
                        current = parameter.detach()[index]
                    else:
                        flat = gradient.detach().reshape(-1)
                        # Observe both extrema. This includes sparse-in-practice
                        # embedding rows without copying an entire parameter tensor.
                        index = torch.stack((flat.argmin(), flat.argmax()))
                        current = parameter.detach().reshape(-1)[index]
                    samples.append((parameter, index, current.clone()))

        def after(optimizer, args, kwargs):
            self.training["optimizer_steps"] += 1
            if id(optimizer) in first_steps:
                self.training["optimizer_first_steps"].append({
                    **first_steps.pop(id(optimizer)), "optimizer_step_call": self.training["optimizer_steps"]})
                observed_optimizers[id(optimizer)] = weakref.ref(optimizer)
            if self.execution is not None:
                self.execution.calls += 1
            for parameter, index, initial in samples:
                value = parameter.detach()
                if not isinstance(index, tuple):
                    value = value.reshape(-1)
                if not torch.equal(value[index], initial):
                    self.training["parameter_update_observed"] = True
                    break
            samples.clear()

        register_optimizer_step_pre_hook(before)
        register_optimizer_step_post_hook(after)

    @lru_cache(None)
    def targets(self, code):
        return self.expected.get(code.co_filename)

    def trace(self, frame, event, arg):
        targets = self.targets(frame.f_code)
        if not targets:
            return None
        if event == "line" and frame.f_code.co_flags & 1 and frame.f_lineno in targets:
            name = Path(frame.f_code.co_filename).relative_to(self.root).as_posix()
            self.observed.setdefault(name, set()).add(frame.f_lineno)
            targets.discard(frame.f_lineno)
        return self.trace

    def start(self):
        sys.addaudithook(self.audit)
        if self.expected:
            sys.settrace(self.trace)

    def save(self, path):
        sys.settrace(None)
        if self.execution is not None:
            self.training["execution"] = self.execution.summary()
            self.training["optimizer_step_calls"] = self.training["optimizer_steps"]
            self.training["optimizer_steps"] = self.execution.steps
        path.write_text(
            json.dumps(
                {
                    "loaded": self.loaded,
                    **self.training,
                    "executed_changed_lines": {
                        k: sorted(v) for k, v in self.observed.items()
                    },
                }
            )
        )


if __name__ == "__main__":
    root, evidence, script, *args = sys.argv[1:]
    recorder = LoadedSource(Path(root), json.loads(os.environ["OPENRSE_LINES"]))
    recorder.training["candidate_argv"] = [script, *args]
    sampling = None
    if os.environ.get("OPENRSE_STAGE") == "train":
        # Prepared training loops call execution_support helpers even when no
        # execution request is present. Import the trusted module before candidate
        # paths enter sys.path so candidate files cannot shadow the bare import.
        import execution_support
        if os.environ.get("OPENRSE_EXECUTION"):
            recorder.execution = execution_support.install_budget(
                json.loads(os.environ["OPENRSE_EXECUTION"]), os.environ["OPENRSE_EXECUTION_TASK"])
            if recorder.execution.task == "hstu":
                from torch.utils.data import DataLoader
                original_init = DataLoader.__init__
                def observed_init(self, dataset, *args, **kwargs):
                    recorder.execution.observe_users(dataset)
                    return original_init(self, dataset, *args, **kwargs)
                DataLoader.__init__ = observed_init
        recorder.watch_training()
        if os.environ.get("OPENRSE_SAMPLING_TASK"):
            from sampling import TrainingOrder

            rank = {key: os.environ.get(key) for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE")}
            recorder.training["launcher"] = {
                "kind": "torch.distributed.run" if os.environ.get("OPENRSE_TRAIN_LAUNCH_ARGV") else "python",
                "argv": json.loads(os.environ.get("OPENRSE_TRAIN_LAUNCH_ARGV", "null")) or list(sys.argv),
                "rank_environment": rank,
            }
            sampling = TrainingOrder(os.environ["OPENRSE_SAMPLING_TASK"], Path(root),
                                     os.environ.get("OPENRSE_TRAIN_INPUT_PATH"))
            sampling.install()
    recorder.start()
    sys.argv = [script, *args]
    sys.path[0] = str(Path(script).parent)
    sys.path.insert(1, str(Path(__file__).parent))
    if sampling and os.environ.get("OPENRSE_TRAIN_LAUNCH_ARGV"):
        sys.path.insert(1, str(Path(root)))
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        if sampling:
            sampling.close()
            recorder.training["sampling"] = sampling.summary()
        recorder.save(Path(evidence))
