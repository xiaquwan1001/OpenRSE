from pathlib import Path
import os
import sys
import yaml
from openrse.contracts import AppConfig
from openrse.contracts import validate_protocol_id
from openrse.evolution.policy import read_checkpoint, read_observations
from openrse.store import read_memory


def load_config(path: Path) -> AppConfig:
    """Relative paths are relative to the YAML file, not the launch directory."""
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "recipe" in raw:
        raise ValueError("Recipe wrappers are retired; use a task YAML with methods and harnesses.")
    return _resolve_task(raw, path.parent)


def load_task_yaml(path: Path, *, base: Path | None = None) -> AppConfig:
    return _resolve_task(yaml.safe_load(path.read_text(encoding="utf-8")), base or path.parent)


def _resolve_task(raw: dict, base: Path) -> AppConfig:
    config = AppConfig.model_validate(raw)
    config.run_root = (base / config.run_root).resolve()
    config.scenario.repository = (base / config.scenario.repository).resolve()
    if config.scenario.task_manifest is not None:
        config.scenario.task_manifest = (base / config.scenario.task_manifest).resolve()
    config.scenario.knowledge_paths = [(base / p).resolve() for p in config.scenario.knowledge_paths]
    for observer in config.scenario.behavior_checks:
        observer.script = (base / observer.script).resolve()
    for field in ("prepare_root", "research_checkpoint", "policy_observations", "memory_source"):
        path_value = getattr(config, field)
        if path_value:
            setattr(config, field, (base / path_value).resolve())
    if not config.scenario.python:
        config.scenario.python = sys.executable
    else:
        # A POSIX venv's interpreter is often a symlink to the system binary.
        # Invoking the symlink preserves that venv's site-packages and pyvenv.cfg.
        config.scenario.python = os.path.abspath(base / config.scenario.python)
    return config


def check_model(config: AppConfig) -> None:
    if config.model.backend == "litellm":
        from openrse.runtime.credentials import load_credentials
        load_credentials()
        if not config.model.model_name or "YOUR_MODEL" in config.model.model_name:
            raise ValueError("Set model.model_name to your provider's model ID.")
        if not os.environ.get(config.model.api_key_env):
            raise ValueError(f"Missing API key environment variable: {config.model.api_key_env}")


def check_executor_platform(scenario):
    if scenario.executor == "docker" and scenario.source_mode != "source":
        raise ValueError("The Docker executor requires source_mode: source.")
    if (scenario.executor == "local" and scenario.source_mode == "source" and os.name == "nt"
            and scenario.adapter in {"rankmixer", "onetrans"}):
        raise ValueError(f"{scenario.adapter} requires Linux NCCL for its training protocol. "
                         f"Use Linux or: openrse run {scenario.adapter} --executor docker")


def check_task_runtime(config: AppConfig, *, baseline_only=False):
    from openrse.tasks import AUTORSE_ADAPTERS
    scenario = config.scenario
    check_executor_platform(scenario)
    if scenario.docker_source:
        from openrse.runtime.isolation import check_source_runtime
        check_source_runtime(gpu=scenario.adapter in AUTORSE_ADAPTERS or bool(scenario.device))
        return
    if config.model.backend == "litellm" and not baseline_only:
        from openrse.runtime.environment import check_bash
        check_bash()
    if scenario.source_mode == "source" and scenario.adapter in AUTORSE_ADAPTERS:
        from openrse.runtime.isolation import local_runtime_identity
        identity = local_runtime_identity(scenario.python)
        if scenario.adapter in {"rankmixer", "onetrans"} and not identity["nccl_available"]:
            raise ValueError(f"{scenario.adapter} requires a CUDA PyTorch build with NCCL.")
        return identity


def preview_definition(config: AppConfig):
    """Describe resolved permissions and distinguish portable protocol IDs from bound IDs."""
    import json
    from openrse.tasks.autorse.source import PROTECTED, SOURCE_PATTERNS
    scenario = config.scenario
    definition = scenario.model_dump(mode="json")
    if config.prepare_root:
        from openrse.tasks.autorse.prepare import prepared_task_id
        definition["task_id"] = prepared_task_id(scenario)
    manifest = scenario.task_manifest
    prepared_data = None
    source = scenario.source_mode == "source"
    if config.prepare_root and source and scenario.adapter == "tiger" and scenario.training_mode == "retrain":
        directory = config.prepare_root / "tasks" / "tiger_beauty" / "retrain-v1"
        manifest = directory / "task.json"
        definition.update(repository=str(directory / "source"), task_manifest=str(manifest),
                          protocol_id="beauty-retrain-v1/seed2024/beam30/top10/unprepared")
    if config.prepare_root and source and scenario.adapter in PROTECTED:
        from openrse.tasks.autorse.prepare import preview_source_manifest
        from openrse.tasks.autorse.provenance import requested_source_protocol
        manifest = None
        try:
            definition["source_protocol"] = requested_source_protocol(scenario.adapter, scenario.protocol_id)
            manifest, prepared_data = preview_source_manifest(config.prepare_root, scenario)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Doctor also renders configurations for which its binding check reported an error.
            definition["binding_problem"] = str(exc)
        if manifest:
            definition.update(repository=str(manifest.parent / "source"), task_manifest=str(manifest))
    if source and scenario.adapter in PROTECTED:
        definition.update(training_mode="retrain", editable_paths=scenario.editable_paths or list(SOURCE_PATTERNS),
                          protected_paths=list(PROTECTED[scenario.adapter]))
    elif source and scenario.adapter == "tiger":
        mode = "retrain" if scenario.training_mode == "retrain" else "fixed_checkpoint"
        definition.update(training_mode=mode, editable_paths=scenario.editable_paths or ["."],
                          protected_paths=["train.py"] if mode == "fixed_checkpoint" else [])
    definition["protocol_binding"] = "on_prepare" if config.prepare_root else "configured"
    if manifest and manifest.is_file():
        data = prepared_data if prepared_data is not None else json.loads(manifest.read_text(encoding="utf-8"))
        if scenario.adapter == "tiger":
            from openrse.tasks.tiger.protocol import protocol_id
            definition["protocol_id"] = protocol_id(data, definition.get("training_mode"))
        else:
            definition["protocol_id"] = data.get("protocol_id", scenario.protocol_id)
        from openrse.tasks.autorse.execution import execution_protocol_id
        definition["protocol_id"] = execution_protocol_id(definition["protocol_id"], scenario.execution)
        definition.update({k: data[k] for k in ("dependencies", "training_entry", "training_launcher", "inference_entry", "validation_samples",
                                                  "source_protocol") if k in data})
        definition["protocol_binding"] = "prepared_manifest"
    inputs = {name: str(getattr(config, name)) for name in ("research_checkpoint", "policy_observations", "memory_source")
              if getattr(config, name) is not None}
    if inputs:
        definition["research_inputs"] = inputs
        definition["research_input_protocol_check"] = (
            "exact_match_after_preparation" if definition["protocol_binding"] == "on_prepare"
            else "exact_match_and_recheck_after_preparation" if config.prepare_root else "exact_match")
    return definition


def save_config(config: AppConfig, path: Path) -> None:
    # ModelConfig only contains environment variable NAMES, never resolved credentials.
    path.write_text(yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True), encoding="utf-8")


def archived_config(raw: dict, *, base: Path | None = None) -> AppConfig:
    """Read a frozen journal or request. Before executor selection source jobs used Docker."""
    # Defaults belong to the original authorization, not to the installed release.
    raw = dict(raw)
    budget = dict(raw.get("budget", {}))
    budget.setdefault("max_calls", 150)
    budget.setdefault("max_calls_per_round", None)
    budget.setdefault("min_agent_calls", 1)
    budget.setdefault("completion_reserve_ratio", 0.0)
    budget.setdefault("probe_max_calls", None)
    budget.setdefault("observation_max_calls", None)
    budget.setdefault("formal_reserve_calls", 0)
    budget.setdefault("wall_time_seconds", 600)
    raw["budget"] = budget
    raw.setdefault("agent_step_limit", 30)
    raw.setdefault("agent_timeout", 180)
    raw.setdefault("probe_selection", "hypothesis")
    config = AppConfig.model_validate(raw) if base is None else _resolve_task(raw, base)
    if config.scenario.source_mode == "source" and "executor" not in raw["scenario"]:
        config.scenario.executor = "docker"
    return config


def load_archived_config(path: Path) -> AppConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return archived_config(raw, base=path.resolve().parent)


def validate_inputs(config, leaves, *, checkpoint_from_prior=False):
    from openrse.proposal.methods.knowledge import read_knowledge
    scenario = config.scenario
    if "retrieve_knowledge.paper_retrieval" in leaves:
        if config.methods.retrieve_knowledge != "default" and not scenario.knowledge_paths:
            raise ValueError("Explicit paper_retrieval requires at least one local .md/.txt knowledge source")
        for path in scenario.knowledge_paths:
            if config.prepare_root and scenario.adapter == "intsr" and not path.exists():
                from openrse.tasks.intsr.spec import KNOWLEDGE_FILE
                if path == config.prepare_root / KNOWLEDGE_FILE:
                    # The pinned upstream README arrives during preparation. The bound
                    # run checks it again before the first research step.
                    continue
            read_knowledge(path)
    generation = "generate_proposals.learned_generation" in leaves
    training = "apply_update.research_model" in leaves
    online_learning = scenario.source_mode == "source" and training
    if generation and not config.research_checkpoint and not checkpoint_from_prior and not online_learning:
        raise ValueError("learned_generation requires an initial checkpoint")
    if not (config.memory_source or (config.research_checkpoint and (training or generation))
            or (config.policy_observations and training)):
        return
    if config.prepare_root:
        preview = preview_definition(config)
        task_id = preview["task_id"]
        protocol = preview["protocol_id"] if preview["protocol_binding"] == "prepared_manifest" else None
    else:
        task_id = scenario.task_id
        protocol = scenario.protocol_id
    if config.memory_source:
        protocol, _ = read_memory(config.memory_source, task_id, protocol)
    if config.research_checkpoint and (training or generation):
        model = read_checkpoint(config.research_checkpoint, protocol)
        protocol = model["protocol"]
        if generation and scenario.source_mode == "source" and model.get("format_version", 1) != 2:
            raise ValueError("Source learned_generation requires a proposal-feature research_checkpoint; bootstrap from source observations")
    if config.policy_observations and training:
        rows = read_observations(config.policy_observations, protocol)
        protocol = rows[0]["protocol"]
    if config.prepare_root and preview["protocol_binding"] == "on_prepare" and protocol is not None:
        from openrse.tasks.autorse.prepare import validate_prepare_request
        family = preview.get("source_protocol")
        if family and protocol.partition("/")[0] != family:
            raise ValueError(f"Research input protocol mismatch: the selected task requires {family}, found {protocol}")
        external = scenario.model_copy(update={"protocol_id": protocol})
        if validate_prepare_request(config.prepare_root, scenario.adapter, external):
            raise ValueError("External research input must identify a bound evaluation protocol")
        if not validate_prepare_request(config.prepare_root, scenario.adapter, scenario):
            validate_protocol_id(protocol, scenario.protocol_id, "research inputs")
