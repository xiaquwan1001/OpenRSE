"""Candidate source permissions, integrity and portable workspace preparation."""

import difflib
import importlib.util
from fnmatch import fnmatchcase
from pathlib import Path
import os

from .provenance import file_hash, strict_files

SOURCE_PATTERNS = ("*.py", "*.json", "*.yaml", "*.yml")
PROTECTED = {
    "hstu": ("common.py", "evaluate.py", "submit.py", "popularity_submission.py"),
    "intsr": ("predict.py", "utils/dataset.py", "utils/sampler.py", "utils/const.py"),
    "rankmixer": ("evaluate.py", "predict.py", "data"),
    "onetrans": (
        "scripts/predict_kuaisar.py",
        "utils/kuaisar_data.py",
        "utils/kuaisar_metrics.py",
        "utils/metrics.py",
    ),
    "wukong": (
        "train.py",
        "fuxictr/fuxictr/datasets",
        "fuxictr/fuxictr/preprocess",
        "fuxictr/fuxictr/pytorch/dataloaders",
        "fuxictr/fuxictr/metrics.py",
        "fuxictr/fuxictr/features.py",
    ),
}
RESERVED = {"datasets", "artifacts", "working", "outputs", "runs", "__pycache__"}
# Runtime helper modules are imported by bare name from candidate-visible
# sys.path entries. Candidates must not add or replace files that could shadow them.
TRUSTED_HELPERS = frozenset({
    "execution_support", "loaded", "sampling", "worker", "isolated_worker",
    "provenance", "execution", "settings", "source",
})


def is_trusted_helper(name):
    return any(part in TRUSTED_HELPERS or Path(part).stem in TRUSTED_HELPERS
               for part in Path(name).parts)


def workspace_tools():
    # The task interpreter can be different from the installed OpenRSE interpreter.
    path = Path(__file__).resolve().parents[2] / "runtime/workspace.py"
    spec = importlib.util.spec_from_file_location("_openrse_workspace", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def files(root):
    return {path.relative_to(root).as_posix(): path for path in strict_files(root)}


def allowed(name, patterns):
    name = os.path.normcase(name).replace("\\", "/")
    for pattern in patterns:
        rule = os.path.normcase(pattern).replace("\\", "/")
        if (
            rule == "."
            or name == rule
            or name.startswith(rule.rstrip("/") + "/")
            or fnmatchcase(name, rule)
        ):
            return True
    return False


def differences(parent, candidate):
    old, new = files(parent), files(candidate)
    return {
        name
        for name in old.keys() | new.keys()
        if name not in old
        or name not in new
        or file_hash(old[name]) != file_hash(new[name])
    }


def check_changes(task, parent, candidate, permissions):
    changed = differences(parent, candidate)
    for name in sorted(changed):
        parts = Path(name).parts
        reserved = any(part.startswith(".") or part in RESERVED for part in parts)
        if (
            reserved
            or is_trusted_helper(name)
            or allowed(name, PROTECTED[task])
            or not allowed(name, permissions or SOURCE_PATTERNS)
        ):
            raise ValueError(f"Source path outside this task's writable scope: {name}")
        if Path(name).suffix not in {".py", ".json", ".yaml", ".yml"}:
            raise ValueError(f"Unexpected algorithm source file type: {name}")
    return changed


def editable_files(task, root, permissions=None, *, suffixes=None):
    """Return regular candidate files inside the task's writable source scope."""
    root = Path(root).resolve()
    allowed_suffixes = set(suffixes) if suffixes is not None else {".py", ".json", ".yaml", ".yml"}
    result = {}
    for name, path in sorted(files(root).items()):
        parts = Path(name).parts
        if any(part.startswith(".") or part in RESERVED for part in parts):
            continue
        if is_trusted_helper(name):
            continue
        if allowed(name, PROTECTED[task]) or not allowed(name, permissions or SOURCE_PATTERNS):
            continue
        if path.suffix not in allowed_suffixes:
            continue
        result[name] = path
    return result


def changed_lines(parent, candidate):
    """Map changed executable-source locations to their line numbers in the candidate."""
    result = {}
    for name in differences(parent, candidate):
        path = Path(candidate) / name
        if path.suffix != ".py" or not path.is_file():
            continue
        old_path = Path(parent) / name
        old = (
            old_path.read_text(encoding="utf-8").splitlines()
            if old_path.is_file()
            else []
        )
        new = path.read_text(encoding="utf-8").splitlines()
        result[name] = [
            line
            for op, _, _, start, end in difflib.SequenceMatcher(
                None, old, new, autojunk=False
            ).get_opcodes()
            if op != "equal"
            for line in range(start + 1, end + 1)
        ]
    return result
