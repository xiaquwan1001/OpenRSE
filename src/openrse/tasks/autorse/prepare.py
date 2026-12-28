"""Prepare only the requested public task under the checkout's ignored directories."""

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time

from openrse.config import load_task_yaml
from openrse.tasks import AUTORSE_ADAPTERS, BUILTIN_TEMPLATES, get_adapter
from openrse.runtime.workspace import copy_workspace, source_digest
from openrse.workflow import write_json
from .adapter import protocol_id
from .provenance import (REVISION, SOURCE_LAYOUTS, default_source_protocol, file_hash, input_fingerprint,
                         prepared_source_manifest, requested_source_protocol, strict_files)
from .specs import SPECS
from .execution import base_protocol_id, execution_protocol_id


def preparation_fingerprint():
    """Invalidate an unbound preview when either source-preparation pass changes."""
    return hashlib.sha256("\n".join(file_hash(Path(__file__).with_name(name)) for name in
        ("platform_source.py", "execution_source.py")).encode()).hexdigest()


def publish_directory(staged, destination):
    """Publish a staged tree once. The caller verifies the winner's contents."""
    for attempt in range(6):
        try:
            staged.rename(destination)
            return
        except OSError as exc:
            if destination.is_dir():
                return
            # Windows can briefly hold copied files open after copytree/checkout.
            if os.name != "nt" or not isinstance(exc, PermissionError) or attempt == 5:
                raise
            time.sleep(0.05)


def public_tree(root):
    repo = root / "vendor/AutoRSE"
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=repo.parent) as staging:
            checkout = Path(staging) / "source"
            subprocess.run(
                ["git", "clone", "https://github.com/Ray-Tiann/AutoRSE.git", str(checkout)],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--detach", REVISION], check=True
            )
            publish_directory(checkout, repo)
    rev = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if rev != REVISION:
        raise ValueError(f"Expected AutoRSE checkout {REVISION} in {repo}")
    subprocess.run(
        ["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "tools", "benchmark/tasks"],
        check=True,
    )
    extra = subprocess.check_output(
        ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "--",
         "tools", ":(glob)benchmark/tasks/*/environment/baseline/**"],
        text=True,
    )
    if extra:
        raise ValueError(f"Unexpected untracked file in pinned AutoRSE source: {extra.splitlines()[0]}")
    return repo


def install_data(repo, root, task, archive=None):
    script = repo / "tools/install_public_data.py"
    spec = importlib.util.spec_from_file_location("autorse_installer", script)
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    if archive is None:
        cache = root / "build/autorse-data"
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / installer.BUNDLE_NAME
        if not archive.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                downloaded = Path(temp) / installer.BUNDLE_NAME
                installer.download_bundle(installer.DEFAULT_REPO_ID, "main", downloaded)
                installer.check_archive_pin(downloaded)
                downloaded.replace(archive)
    subprocess.run(
        [sys.executable, str(script), "--archive", str(archive), "--task", task], check=True
    )


def load_task_template(root, task, *, preview=False):
    """Use a local template first; seed a fresh --root from the checkout or wheel."""
    root = Path(root).resolve()
    directory = root / "configs/tasks"
    target = directory / BUILTIN_TEMPLATES[task]
    if target.is_file():
        # Existing YAML and knowledge paths are user-owned. Preflight validates
        # missing sources instead of silently replacing a configured input.
        return load_task_yaml(target)
    checkout = Path(__file__).resolve().parents[4]
    installed = Path(sysconfig.get_path("data")) / "share/openrse"
    for base in (checkout, installed):
        source = base / "configs/tasks" / target.name
        if not source.is_file():
            continue
        config = load_task_yaml(source, base=directory)
        original = load_task_yaml(source)
        knowledge = list(zip(original.scenario.knowledge_paths, config.scenario.knowledge_paths))
        if preview:
            # Resolve absent local materials from the same distribution without
            # publishing either its YAML or its knowledge files during --plan.
            paths = []
            for bundled, local in knowledge:
                selected = local if local.exists() else bundled
                if not selected.is_file():
                    raise ValueError(f"Missing bundled knowledge source: {selected}")
                paths.append(selected)
            config.scenario.knowledge_paths = paths
            return config
        copies = [(bundled, local) for bundled, local in knowledge if not local.exists()]
        copies.append((source, target))
        # Validate the complete write set before creating any directories. This
        # also resolves junctions or symlinks in existing destination parents.
        for bundled, destination in copies:
            resolved = destination.resolve()
            if (not resolved.is_relative_to(root)
                    or ".git" in {part.casefold() for part in resolved.parts}):
                raise ValueError(f"Template destination must remain inside the task root outside .git: {destination}")
            if not bundled.is_file():
                raise ValueError(f"Missing bundled knowledge source: {bundled}")
        for bundled, destination in copies:
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                # Exclusive creation preserves an existing local material even
                # if another launch publishes it after the initial check.
                with destination.open("xb") as output, bundled.open("rb") as input_file:
                    shutil.copyfileobj(input_file, output)
            except FileExistsError:
                pass
        return load_task_yaml(target)
    raise ValueError(f"Missing task template: {target}")


def task_interpreter(root: Path, fallback: str, override: Path | None = None) -> str:
    """Retain the venv interpreter path; resolving its symlink can bypass the venv."""
    explicit = override or os.environ.get("OPENRSE_TASK_PYTHON")
    if explicit:
        python = Path(os.path.abspath(Path(explicit).expanduser()))
    else:
        local = root / ".venv-gpu" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        python = local if local.is_file() else Path(fallback)
    if not python.is_file():
        raise ValueError(f"Task Python does not exist: {python}")
    return str(python)


def validate_prepare_request(root, task, scenario):
    """Check portable task bindings without preparing data. Return True for an unbound protocol."""
    if task not in SPECS:
        raise ValueError(f"Unknown AutoRSE task: {task}")
    if (scenario.adapter, scenario.metric, scenario.direction, scenario.seed) != (
        task, SPECS[task].METRIC, "max", 2024
    ):
        raise ValueError(f"Task template differs from the pinned {task.upper()} evaluation protocol")
    directory = Path(root) / "tasks" / ("tiger_beauty" if task == "tiger" else task)
    bindings = [directory]
    prefix = "autorse-public-v2"
    if task == "tiger" and scenario.training_mode=="retrain":
        bindings.append(directory/"retrain-v1")
    if task != "tiger" and scenario.source_mode == "source":
        prefix = requested_source_protocol(task, scenario.protocol_id)
        version = scenario.repository.parent
        if version.parent == directory and re.fullmatch(SOURCE_LAYOUTS[prefix] + r"[0-9a-f]{64}", version.name):
            bindings.append(version)
    if not any(scenario.repository == binding / "source" and scenario.task_manifest == binding / "task.json"
               for binding in bindings):
        raise ValueError(f"{task.upper()} configuration points outside the prepared task")
    if task == "tiger":
        marker = "beauty-full-validation/beam30/top10/unprepared"
        pinned = r"beauty-full-validation/beam30/top10/[0-9a-f]{64}"
        if scenario.training_mode == "retrain":
            if scenario.source_mode != "source":
                raise ValueError("TIGER retraining requires source_mode=source")
            if scenario.protocol_id == marker:
                return True
            marker = "beauty-retrain-v1/seed2024/beam30/top10/unprepared"
            pinned = r"beauty-retrain-v1/seed2024/beam30/top10/[0-9a-f]{64}"
    else:
        split = {"intsr": "fixed100", "onetrans": "first204800"}.get(task, "full")
        marker = f"autorse-public-v2-{task}-{split}"
        pinned = rf"{prefix}/{task}/seed2024/[0-9a-f]{{64}}/[0-9a-f]{{64}}"
    if scenario.protocol_id == marker:
        return True
    base_protocol = base_protocol_id(scenario.protocol_id)
    if (not re.fullmatch(pinned, base_protocol)
            or scenario.protocol_id != execution_protocol_id(base_protocol, getattr(scenario, "execution", None))):
        raise ValueError(f"Unexpected {task.upper()} evaluation protocol: {scenario.protocol_id}")
    if task == "tiger" and scenario.training_mode != "retrain" and not (directory / "training.json").is_file():
        raise ValueError("A pinned TIGER protocol requires its existing checkpoint and training receipt")
    return False


def prepare_for_run(config):
    """Bind a portable experiment YAML to local task assets without starting a study."""
    if config.prepare_root is None:
        return config
    validate_prepare_request(config.prepare_root, config.scenario.adapter, config.scenario)
    return prepare(
        config.prepare_root, config.scenario.adapter, config.scenario.python,
        config=config.model_copy(deep=True),
    )


def preview_source_manifest(root, scenario):
    """Locate an already prepared local binding for the selected protocol, without publishing one."""
    task = scenario.adapter
    unbound = validate_prepare_request(root, task, scenario)
    version = requested_source_protocol(task, scenario.protocol_id)
    layout = SOURCE_LAYOUTS[version]
    directory = Path(root) / "tasks" / task
    pointer = directory / "current-source.json"
    scoped = scenario.repository.parent != directory
    candidates = []
    if scoped:
        candidates.append(scenario.task_manifest)
    elif pointer.is_file():
        current = json.loads(pointer.read_text(encoding="utf-8"))
        digest = current.get("prepared_sha256", "")
        if (re.fullmatch(r"[0-9a-f]{64}", digest)
                and current.get("protocol_id", "").startswith(f"{version}/{task}/")
                and current.get("preparation_sha256") == preparation_fingerprint()):
            candidates.append(directory / (layout + digest) / "task.json")
    # A portable pin can still select an older layout after the default pointer has advanced.
    if not unbound and not scoped:
        candidates.extend(sorted(directory.glob(layout + "*/task.json")))
    for path in dict.fromkeys(candidates):
        if not path.is_file() or not re.fullmatch(layout + r"[0-9a-f]{64}", path.parent.name):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data.get("task") != task or data.get("source_protocol") != version or data.get("source_mode") != "source"
                or data.get("platform") != os.name or data.get("prepared_sha256") != path.parent.name[len(layout):]
                or data.get("prepared_source") != str(path.parent / "source") or not (path.parent / "source").is_dir()
                or data.get("protocol_id") != protocol_id(data)):
            continue
        if unbound:
            if not scoped and current["protocol_id"] != data["protocol_id"]:
                continue
        elif execution_protocol_id(data["protocol_id"], getattr(scenario, "execution", None)) != scenario.protocol_id:
            continue
        return path, data
    return None, None


def prepare(root, task, python, archive=None, *, config=None):
    if task not in AUTORSE_ADAPTERS:
        raise ValueError(f"Unknown AutoRSE task: {task}")
    root = Path(root).resolve()
    python = Path(os.path.abspath(python))
    repo = public_tree(root)
    env = repo / f"benchmark/tasks/{task}_task/environment"
    deps = env / "requirements.txt"
    modules = {"PyYAML": "yaml", "scikit-learn": "sklearn"}
    required = [
        line.split(">")[0].split("==")[0].strip()
        for line in deps.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    imports = [modules.get(name, name) for name in required]
    source = config is not None and config.scenario.source_mode == "source" and (task != "tiger" or config.scenario.training_mode=="retrain")
    projection_only = source and config.scenario.executor == "docker"
    if projection_only:
        # Source training and its CUDA dependencies live in the frozen container.
        # Host code only prepares blind projections and scores returned predictions.
        imports = {"tiger": ["numpy"], "hstu": ["numpy"], "rankmixer": ["numpy"], "intsr": ["numpy", "pandas"],
                   "onetrans": ["numpy", "polars"], "wukong": ["numpy", "pandas"]}[task]
    command = "import " + ", ".join(imports)
    if not projection_only:
        command += "; assert torch.cuda.is_available(), 'CUDA unavailable'"
    check = subprocess.run([str(python), "-c", command], cwd=Path(__file__).parent, capture_output=True)
    if check.returncode:
        if projection_only:
            raise ValueError(f"Task interpreter {python} needs the host projection dependencies: {', '.join(imports)}")
        raise ValueError(f'Install CUDA PyTorch in the task environment, then run "{python}" -m pip install -r "{deps}"')
    return get_adapter(task).prepare(root, env, python, archive, config=config)


def prepared_task_id(scenario):
    """Settings tasks bind their ID to the dataset; TIGER keeps the configured ID."""
    task = scenario.adapter
    if task == "tiger" or task not in SPECS:
        return scenario.task_id
    return f"{task}-{SPECS[task].DATASET}"


def prepare_settings_task(root, env, python, archive, spec, *, config=None):
    """Materialize the bounded model.json workspace described by the selected task."""
    task = spec.TASK
    if config is None:
        config = load_task_template(root, task)
    scenario = config.scenario
    unbound = validate_prepare_request(root, task, scenario)
    directory = root / "tasks" / task
    manifest = directory / "task.json"
    workspace = directory / "source"
    inputs = env / "datasets" / spec.DATASET / "input"
    if not inputs.is_dir():
        install_data(root / "vendor/AutoRSE", root, task, archive)
    if not inputs.is_dir() or not any(inputs.iterdir()):
        raise ValueError(f"Missing public inputs for {task}: {inputs}")
    data = dict(
        task=task,
        revision=REVISION,
        input=str(inputs),
        baseline=str(env / "baseline"),
        data_sha256=input_fingerprint(inputs),
        source_sha256=source_digest(env / "baseline"),
    )
    if scenario.source_mode == "source":
        data["source_protocol"] = requested_source_protocol(task, scenario.protocol_id)
    historical_source = scenario.source_mode == "source" and data["source_protocol"] != default_source_protocol(task)
    data["protocol_id"] = protocol_id(data)
    if not unbound and scenario.protocol_id != execution_protocol_id(data["protocol_id"], getattr(scenario, "execution", None)):
        raise ValueError(f"{task} configuration differs from the prepared evaluation protocol")
    defaults = {key: values[0] for key, values in spec.SETTINGS.items()}
    if scenario.source_mode == "source":
        # Keep the original model.json-only manifest and existing job receipts valid.
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            staged = copy_workspace(env / "baseline", Path(staging) / "source")
            from .platform_source import prepare_platform
            prepare_platform(task, staged)
            write_json(staged / "model.json", defaults)
            prepared = source_digest(staged)
            directory = directory / (SOURCE_LAYOUTS[data["source_protocol"]] + prepared)
            if scenario.repository.parent != directory.parent and scenario.repository.parent != directory:
                raise ValueError("Requested source directory differs from the prepared source")
            directory.mkdir(parents=True, exist_ok=True)
            workspace = directory / "source"
            manifest = directory / "task.json"
            data.update(prepared_source_manifest(data, spec, env / "requirements.txt"))
            data.update(source_mode="source", prepared_source=str(workspace),
                        prepared_sha256=prepared)
            if not historical_source and workspace.is_dir() and not (workspace / "model.json").exists():
                # Restore only a missing default configuration. Verify every existing file.
                from .source import differences
                if differences(staged, workspace) == {"model.json"}:
                    write_json(workspace / "model.json", defaults)
            publish_directory(staged, workspace)
        strict_files(workspace)
        if source_digest(workspace) != data["prepared_sha256"]:
            raise ValueError("Prepared algorithm source or baseline settings differ from upstream")
    else:
        workspace.mkdir(parents=True, exist_ok=True)
        model = workspace / "model.json"
        if any(path != model for path in workspace.iterdir()):
            raise ValueError("Unexpected file in the prepared baseline workspace")
        if model.is_file():
            if get_adapter(task).config(workspace) != defaults:
                raise ValueError("Prepared baseline settings differ from upstream")
        else:
            write_json(model, defaults)
    if manifest.is_file():
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        # Older source manifests may lack descriptive entrypoint fields. Identity fields
        # and every previously persisted property still have to match exactly.
        identity = {"task", "input", "baseline", "source_sha256", "data_sha256", "revision", "protocol_id"}
        if data.get("source_mode") == "source":
            identity.update({"source_mode", "prepared_source", "prepared_sha256", "source_protocol"})
        if any(prior.get(k) != data[k] for k in identity) or (data.get("source_mode") != "source" and prior != data):
            raise ValueError("Prepared task manifest differs from the pinned sources or inputs")
        # Historical pins keep their original descriptions and manifest hashes on replay.
        if prior != data and data.get("source_mode") == "source" and not historical_source:
            write_json(manifest, {**prior, **data})
    else:
        write_json(manifest, data)
    if scenario.source_mode == "source" and not historical_source:
        write_json(directory.parent / "current-source.json", {
            "prepared_sha256": data["prepared_sha256"], "protocol_id": data["protocol_id"],
            "preparation_sha256": preparation_fingerprint(),
        })
    scenario.task_id = prepared_task_id(scenario)
    scenario.repository = workspace
    scenario.python = str(python)
    scenario.task_manifest = manifest
    scenario.protocol_id = execution_protocol_id(data["protocol_id"], getattr(scenario, "execution", None))
    scenario.device = scenario.device or "gpu:0"
    restriction = "Only change model.json within the declared action space."
    if scenario.source_mode == "source":
        scenario.constraints = [item for item in scenario.constraints if item != restriction]
    elif restriction not in scenario.constraints:
        scenario.constraints.append(restriction)
    config.prepare_root = None
    return config
