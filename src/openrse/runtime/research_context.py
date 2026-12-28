"""Task-independent evidence supplied to every research harness."""

from pathlib import Path
from pydantic import Field
from typing import Literal
import ast
import hashlib
import json
from openrse.contracts import Contract, ExecutionSpec
from openrse.runtime.workspace import source_digest, file_digest


def check_fixture_context(services, request):
    """Bounded, verifiable scripts from this attempt's earlier source analysis."""
    from openrse.runtime.workspace import file_digest
    store = getattr(services, "store", None)
    saved = store.get("check_fixtures:" + str(request.directory.resolve()), {}) if store else {}
    records = []
    for name, digest in saved.get("references", {}).items():
        path = Path(name)
        if path.suffix != ".py" or "agents" not in path.parts:
            continue
        available = path.is_file() and file_digest(path) == digest
        text = path.read_text(encoding="utf-8")[:20000] if available else ""
        records.append({"source": name, "sha256": digest, "available": available,
            "analyzed_source_sha256": saved.get("analyzed_source_sha256"), "excerpt": text,
            "truncated": path.stat().st_size > 20000 if available else False,
            "status": "fixture_not_acceptance"})
    return records


def execution_context(services, request, context):
    """Give coding roles the same bounded evidence views as research roles."""
    if request.ctx.scenario.source_mode != "source":
        return context
    import os
    from openrse.workflow import write_json
    output = getattr(request, "output_dir", None) or request.directory / "agents" / "implementation-evidence"
    view = output.with_name(output.name + "-evidence")
    view.mkdir(parents=True, exist_ok=True)
    facts = request_research_context(services, request)
    model = services.config.model
    secrets = tuple(os.environ.get(k, "") for k in (model.api_key_env, model.api_base_env))
    payload, facts, mounts, hashes = _evidence_views(request, context, view, facts, secrets, coding=True)
    repository = getattr(request, "repository", None)
    prior = services.store.get("repository_evidence:" + repository.task_id) if repository else None
    if prior:
        from openrse.runtime.workspace import file_digest
        facts["prior_checks"] = []
        for original, digest in prior["references"].items():
            path = Path(original)
            if path.suffix != ".py" or "agents" not in path.parts:
                continue
            if not path.is_file() or file_digest(path) != digest:
                facts["missing_evidence"].append("Previously verified self-check changed or is missing: " + original)
                continue
            destination = view / "prior_checks" / (digest[:12] + "-" + path.name)
            destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(path.read_bytes())
            visible = "/evidence/prior_checks/" + destination.name if request.ctx.scenario.docker_source else str(destination.resolve())
            facts["prior_checks"].append({"path": visible, "sha256": digest, "source": original,
                "analyzed_source_sha256": prior["source_sha256"], "status": "fixture_not_acceptance"})
            hashes[str(destination.resolve())] = digest
        if facts["prior_checks"] and request.ctx.scenario.docker_source:
            mounts["/evidence/prior_checks"] = str((view / "prior_checks").resolve())
    facts["instructions"] = ("Use the supplied source and evidence paths. Report missing_evidence; do not search "
        "root directories or other runs. Prior checks are reproducible materials, not independent acceptance. "
        "Presets are optional hints. Frozen criteria remain unchanged; resolve old paths using evidence_path_aliases. "
        "Plan execution.parameters are injected by the shared launcher according to task.execution_capabilities. "
        "The worker's initial argument list is not the final command: valid declared CLI overrides are appended or replaced. "
        "Parameter-only research may preserve all source files; verify effective runtime values rather than requiring an edit.")
    write_json(view / "evidence.json", facts)
    return {**payload, "research_context": facts, "_evidence_mounts": mounts, "_evidence_hashes": hashes}


def request_research_context(services, request):
    """Recover this decision's frozen experiment, including feedback-only inputs."""
    result = getattr(request, "result", None) or getattr(getattr(request, "evidence", None), "result", None)
    plan = getattr(request, "plan", None)
    if plan is None and result is not None:
        store = getattr(services, "store", None)
        experiment = getattr(result, "experiment_id", None)
        raw = store.get("execution_plan:" + experiment) if store and experiment else None
        if raw is not None:
            from openrse.contracts import ExperimentPlan
            plan = ExperimentPlan.model_validate(raw)
            if plan.experiment_id != experiment or plan.kind != result.kind:
                raise ValueError("Research evidence differs from its frozen experiment plan")
    kind = (getattr(plan, "kind", None) or getattr(request, "kind", None)
            or getattr(result, "kind", None))
    artifacts = getattr(request, "artifacts", None)
    if artifacts is None and result is not None:
        artifacts = getattr(result, "artifacts", None)
    return research_context(services, request.ctx, plan, candidate_artifacts=artifacts,
                            candidate_result=result, experiment_kind=kind)


def research_context(services, ctx, plan=None, *, candidate_artifacts=None, selected_probe_id=None,
                     experiment_kind=None, candidate_result=None):
    from openrse.execution.interfaces import observation_capabilities
    purpose = experiment_context(services, ctx, getattr(plan, "kind", None) or experiment_kind or "formal",
        getattr(getattr(plan, "details", None), "execution", None))
    parent = ctx.champion
    source = parent.artifacts.workspace if parent else ctx.scenario.repository
    provider = getattr(services.adapter, "agent_context", None)
    task = provider(ctx.scenario) if provider else {}
    capabilities = {}
    for name, update in ctx.capabilities.items():
        values = {}
        for key, path in update.artifacts.items():
            path = Path(path)
            if hasattr(services.store, "verify_capability_artifact"):
                services.store.verify_capability_artifact(path)
            if path.suffix == ".json" and path.is_file() and path.stat().st_size <= 256_000:
                values[key] = json.loads(path.read_text(encoding="utf-8"))
        capabilities[name] = {"version": update.version, "content": values}
    return {"goal": ctx.scenario.goal, "experiment_purpose": purpose, "repository": str(source.resolve()),
            "observation_capabilities": observation_capabilities(services.adapter, ctx.scenario),
            "source_sha256": source_digest(source) if source.is_dir() else None,
            "protocol": ctx.scenario.protocol_id, "constraints": ctx.scenario.constraints,
            "execution": ctx.scenario.execution.model_dump(mode="json"),
            "research_execution": execution_evidence(services, ctx, plan,
                candidate_artifacts=candidate_artifacts, selected_probe_id=selected_probe_id,
                candidate_result=candidate_result),
            "execution_parameter_instructions": "Use execution.parameters for valid launcher overrides. The shared launcher applies "
                "these after the task worker constructs its initial arguments, so omitted worker flags can still be supplied. "
                "Inspect task.execution_capabilities for encoding, reserved fields and entrypoint rules. "
                "Source edits are required only when the requested behavior is not already implemented.",
            "probe_execution": ctx.scenario.probe_execution.model_dump(mode="json"),
            "task_python": ctx.scenario.python, "task": task,
            "parent_metrics": parent.metrics if parent else {},
            "previous_trial": ctx.previous_trial.model_dump(mode="json") if ctx.previous_trial else None,
            "memories": [m.model_dump(mode="json") for m in ctx.memories],
            "capabilities": capabilities}


class ExperimentPurpose(Contract):
    kind: Literal["baseline", "probe", "formal"]
    effective_execution: ExecutionSpec
    formal_execution: ExecutionSpec
    resolution_source: Literal["adapter", "configuration"]
    comparison: dict
    hard_constraints: dict
    instructions: list[str] = Field(default_factory=list)


def experiment_context(services, ctx, kind="formal", execution=None):
    """Resolve controls without reading outputs, invoking a model or writing receipts.

    Adapter defaults belong to the execution adapter. A custom adapter without a
    resolver exposes configured limits only; the framework invents no defaults.
    """
    scenario = ctx.scenario
    resolver = getattr(services.adapter, "resolve_execution_spec", None)
    if callable(resolver):
        effective = resolver(scenario, kind, execution)
        formal = resolver(scenario, "formal")
        source = "adapter"
    else:
        formal = scenario.execution.model_dump(exclude_none=True)
        effective = dict(formal)
        if kind == "probe":
            probe = scenario.probe_execution.model_dump(exclude_none=True)
            effective.update({key: value for key, value in probe.items() if key != "parameters"})
            effective["parameters"] = {**formal.get("parameters", {}), **probe.get("parameters", {})}
        if execution is not None:
            proposed = execution.model_dump(exclude_unset=True, exclude_none=True)
            effective.update({key: value for key, value in proposed.items() if key != "parameters"})
            effective["parameters"] = {**effective.get("parameters", {}), **proposed.get("parameters", {})}
        source = "configuration"
    effective = ExecutionSpec.model_validate(effective).model_dump(exclude_none=True)
    formal = ExecutionSpec.model_validate(formal).model_dump(exclude_none=True)
    provider = getattr(services.adapter, "agent_context", None)
    task = provider(scenario) if callable(provider) else {}
    permissions = {"editable": task.get("editable", scenario.editable_paths),
                   "protected": task.get("protected", []),
                   "source": "adapter" if "editable" in task or "protected" in task else "configuration"}
    hard = {
        "execution.entrypoint": {"kind": "entrypoint", "field": "entrypoint",
            "value": effective.get("entrypoint"),
            "description": "The selected candidate-relative entrypoint must exist when training starts; implementation may create it."},
        "execution.parameters": {"kind": "parameters", "field": "parameters",
            "value": effective.get("parameters", {}),
            "description": "Requested parameters must be permitted and consumed by the implemented launcher."},
        "task.permissions": {"kind": "permissions", "value": permissions,
            "description": "Respect the task adapter's editable and protected source paths."},
        "protocol.fixed": {"kind": "protocol", "value": scenario.protocol_id,
            "description": "Preserve the fixed inputs, prediction contract and scoring protocol; metric gain is not a prerequisite."},
        "environment.runtime": {"kind": "environment", "value": scenario.python,
            "description": "The configured task runtime must execute the implemented candidate."},
        "inputs.required": {"kind": "inputs", "value": str(scenario.task_manifest) if scenario.task_manifest else None,
            "description": "Required permitted task inputs must be available to execution; observer-only missing evidence is advisory."},
        "outputs.required": {"kind": "outputs", "value": list(services.adapter.required_artifacts())
            if callable(getattr(services.adapter, "required_artifacts", None)) else [],
            "description": "Execution must produce the adapter's required prediction and scoring artifacts."},
    }
    for name in ("max_optimizer_steps", "max_epochs", "max_evaluation_users", "training_user_limit",
                 "timeout_seconds", "initialization"):
        if name in effective:
            hard["execution." + name] = {"kind": "execution_control", "field": name, "value": effective[name],
                "rule": "fixed" if name in {"initialization", "training_user_limit"} else "upper_bound",
                "description": "This is the current execution control, not a minimum budget needed to improve the parent metric."}
    for constraint in scenario.constraints:
        identifier = "task.constraints." + hashlib.sha256(constraint.encode()).hexdigest()[:16]
        hard[identifier] = {"kind": "task_constraint", "value": constraint, "description": constraint}
    probe = kind == "probe"
    instructions = [
        "The experiment kind and effective_execution are authoritative. Parent training steps describe history, not a required candidate schedule.",
        "Keep the ultimate research hypothesis separate from this experiment's execution checks. A scientifically inconclusive result is still executable.",
        "Only observed inability to execute permitted training and scoring, or violation of a supplied hard constraint, can block execution.",
    ]
    if probe:
        instructions += [
            "Run a bounded screening experiment under the effective budget. Compare candidate scores with other probes using the same budget and population.",
            "The proposal's formal verification is a downstream objective. Do not require this probe to complete formal training, match parent steps, or exceed a formal parent score.",
            "A selected probe proceeds to an independent formal training and fixed evaluation. Keep limitations of short-run evidence as advisories.",
        ]
    else:
        instructions.append("Evaluate the formal candidate under its own execution controls and fixed scorer; report metric gain or loss as an outcome.")
    return ExperimentPurpose(kind=kind, effective_execution=effective, formal_execution=formal,
        resolution_source=source,
        comparison={"purpose": "screening" if probe else kind,
            "reference": "same_budget_candidates" if probe else "formal_parent",
            "parent_formal_metric_role": "context_only" if probe else "comparison",
            "requires_metric_gain": False}, hard_constraints=hard, instructions=instructions).model_dump(mode="json")


def _values(spec):
    if spec is None:
        return {}
    return spec.model_dump(exclude_none=True) if hasattr(spec, "model_dump") else dict(spec)


def research_execution(spec):
    """Only settings that define a research intervention participate in identity."""
    values = _values(spec)
    entry = values.get("entrypoint")
    return {"parameters": dict(values.get("parameters", {})),
            "entrypoint": entry.replace("\\", "/") if entry else None,
            "initialization": values.get("initialization") or "fresh"}


def _merged(scenario, plan=None):
    base = _values(getattr(scenario, "execution", None))
    proposed = _values(getattr(getattr(plan, "details", None), "execution", None))
    return {**base, **proposed,
            "parameters": {**base.get("parameters", {}), **proposed.get("parameters", {})}}


def _get(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _artifact_location(bundle, name):
    if bundle is None:
        return None, None
    files, hashes = _get(bundle, "files", {}), _get(bundle, "hashes", {})
    aliases = (name, name + ".json", Path(name).stem) if len(Path(name).parts) == 1 else (name, name + ".json")
    key = next((key for key in aliases if key in files), None)
    if key is not None:
        return Path(files[key]), hashes.get(key)
    workspace = _get(bundle, "workspace")
    root = Path(bundle) if isinstance(bundle, (str, Path)) else Path(workspace).parent / "artifacts" if workspace else None
    if root is not None:
        path = root / (name if Path(name).suffix else name + ".json")
        if path.is_file():
            return path, None
    return None, None


def _artifact_json(bundle, name):
    path, expected = _artifact_location(bundle, name)
    if path is None:
        return None, None
    if not path.is_file():
        raise ValueError("Execution evidence is missing after evaluation")
    digest = file_digest(path)
    if expected and digest != expected:
        raise ValueError("Execution evidence changed after evaluation")
    return json.loads(path.read_text(encoding="utf-8")), {
        "path": str(path.resolve()), "sha256": digest,
        "binding": "frozen_artifact_hash" if expected else "current_receipt_file"}


def _artifact(result, name):
    return _artifact_json(_get(result, "artifacts"), name)[0] if result is not None else None


def _cli_parameters(argv):
    """Only flags actually present in an archived invocation count as observed."""
    values = {}
    for index, flag in enumerate(argv):
        if not isinstance(flag, str) or not flag.startswith("--"):
            continue
        name, equals, raw = flag[2:].partition("=")
        if not equals:
            if index + 1 >= len(argv) or str(argv[index + 1]).startswith("--"):
                continue
            raw = argv[index + 1]
        try:
            values[name.replace("_", "-")] = json.loads(str(raw))
        except ValueError:
            values[name.replace("_", "-")] = raw
    return values


def _observed(result=None, *, artifacts=None, experiment_id=None, kind=None):
    """Read receipts and exported model metadata, without importing or rerunning task code."""
    bundle = artifacts if artifacts is not None else _get(result, "artifacts")
    training, receipt = _artifact_json(bundle, "training")
    execution, request = _artifact_json(bundle, "execution")
    protocol, protocol_source = _artifact_json(bundle, "protocol")
    training = training or {}
    optimizer = training.get("optimizer") or (protocol or {}).get("optimizer") or {}
    optimizer = optimizer if isinstance(optimizer, dict) else {}
    provenance = {key: value for key, value in (("training", receipt), ("execution", request),
                                               ("protocol", protocol_source)) if value}
    configs = {}
    names = {"inference_model.json", "model_params.json", "model_config.json", "training_config.json",
             "checkpoint_metadata.json"}
    files = _get(bundle, "files", {})
    available = [name for name in files if Path(name).name in names]
    # Shared artifact exports may be supplied before a result bundle is committed.
    available.extend(name for name in ("preprocessing/inference_model.json", *sorted(names)) if name not in available)
    for name in available:
        data, source = _artifact_json(bundle, name)
        if isinstance(data, dict):
            configs[name] = data
            provenance[name] = source
    if isinstance(training.get("model_params"), dict):
        configs["training.model_params"] = training["model_params"]
    checkpoint_path, checkpoint_hash = _artifact_location(bundle, "checkpoint")
    if checkpoint_path is None:
        checkpoint_path, checkpoint_hash = _artifact_location(bundle, "checkpoint.pt")
    checkpoint_hash = checkpoint_hash or training.get("checkpoint")
    if checkpoint_hash:
        provenance["checkpoint"] = {"path": str(checkpoint_path.resolve()) if checkpoint_path else None,
            "sha256": checkpoint_hash, "binding": "recorded_checkpoint_hash"}
    argv = training.get("candidate_argv", optimizer.get("candidate_argv", []))
    return {"status": "measured" if _get(result, "status") == "success" and _get(result, "metrics") else
                "training_recorded" if receipt or optimizer else "not_observed",
        "experiment_id": _get(result, "experiment_id", experiment_id),
        "kind": _get(result, "kind", kind) or training.get("kind"),
        "metrics": _get(result, "metrics", {}), "candidate_argv": argv,
        "cli_parameters": _cli_parameters(argv),
        "recorded_settings": training.get("settings", {}),
        "observed_model_settings": training.get("observed", {}),
        "optimizer_first_steps": training.get("optimizer_first_steps", optimizer.get("optimizer_first_steps")),
        "runtime_config": configs, "checkpoint_metadata": training.get("checkpoint_metadata", {}),
        "training": {key: training.get(key, optimizer.get(key)) for key in (
            "optimizer_steps", "optimizer_step_calls", "steps", "execution", "parameter_update_observed")
            if key in training or key in optimizer},
        "requested_execution_receipt": execution.get("execution", {}) if execution else {},
        "provenance": provenance,
        "instructions": "candidate_argv records actual launch flags; recorded_settings is a configuration snapshot, "
            "not proof those values were consumed. runtime_config is exported model metadata, not checkpoint tensor inspection. "
            "Missing settings remain unknown; parser defaults are never observed measurements."}


def parent_execution_facts(ctx):
    """Expose measured parent facts to diagnosis without launching task code."""
    parent = ctx.champion
    return {**_observed(parent),
            "protocol_id": _get(parent, "protocol_id"),
            "code_version": _get(parent, "code_version")}


def _cli_defaults(root, entry):
    """Read literal argparse defaults without importing task code."""
    path = Path(root) / entry
    if not path.is_file():
        return {}
    defaults = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        default = next((item.value for item in node.keywords if item.arg == "default"), None)
        if default is None:
            continue
        try:
            value = ast.literal_eval(default)
        except (ValueError, TypeError):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                defaults[arg.value[2:].replace("_", "-")] = value
    return defaults


def execution_evidence(services, ctx, plan, *, candidate_artifacts=None, selected_probe_id=None,
                       candidate_result=None):
    """Return exact requested settings and a parent-relative intervention decision."""
    parent = ctx.champion
    parent_request = _artifact(parent, "execution")
    if parent_request:
        parent_spec = parent_request["execution"]
    else:
        store = getattr(services, "store", None)
        saved = store.get("execution_plan:" + parent.experiment_id) if parent and store else None
        parent_spec = saved["details"].get("execution", {}) if saved else _merged(ctx.scenario)
    candidate_spec = _merged(ctx.scenario, plan)
    mode = getattr(ctx.scenario, "training_mode", "task_default")
    if mode == "task_default":
        mode = getattr(services.adapter, "default_training_mode", None)
    if mode == "fixed_checkpoint" and not candidate_spec.get("initialization"):
        candidate_spec["initialization"] = "pretrained"
    candidate = research_execution(candidate_spec)
    previous = research_execution(parent_spec)
    capability = getattr(services.adapter, "execution_capabilities", None)
    contract = capability(ctx.scenario).get("parameters", {}) if callable(capability) else {}
    default_entry = contract.get("default_entrypoint")
    compare_candidate, compare_parent = dict(candidate), dict(previous)
    compare_candidate["entrypoint"] = candidate["entrypoint"] or default_entry
    compare_parent["entrypoint"] = previous["entrypoint"] or default_entry
    defaults = {}
    root = parent.artifacts.workspace if parent else ctx.scenario.repository
    if contract.get("encoding") == "scalar_cli":
        normalize = lambda params: {key.removeprefix("--").replace("_", "-"): value for key, value in params.items()}
        requested, archived = normalize(candidate["parameters"]), normalize(previous["parameters"])
        defaults = _cli_defaults(root, compare_parent["entrypoint"]) if compare_parent["entrypoint"] else {}
        training = _artifact(parent, "training") or {}
        argv = training.get("candidate_argv", [])
        # Existing launcher flags override parser defaults. Explicit prior research
        # overrides are excluded when reconstructing the candidate's unchanged base.
        base = dict(defaults)
        for index, value in enumerate(argv[:-1]):
            if isinstance(value, str) and value.startswith("--") and not str(argv[index + 1]).startswith("--"):
                key = value[2:].replace("_", "-")
                if key not in archived:
                    try:
                        base[key] = json.loads(str(argv[index + 1]))
                    except ValueError:
                        base[key] = argv[index + 1]
        keys = requested.keys() | archived.keys()
        compare_candidate["parameters"] = {key: requested.get(key, base.get(key)) for key in keys}
        compare_parent["parameters"] = {key: archived.get(key, base.get(key)) for key in keys}
    store = getattr(services, "store", None)
    candidate_id = getattr(plan, "experiment_id", None) or _get(candidate_result, "experiment_id")
    measured = candidate_result if candidate_result is not None else (
        store.get("result:" + candidate_id) if store and candidate_id else None)
    selected_probe_id = selected_probe_id or getattr(plan, "probe_experiment_id", None)
    selection = store.get("probe_selection:" + str(ctx.round_id)) if store and hasattr(ctx, "round_id") else None
    probe_ids = list((selection or {}).get("candidates", {}))
    if selected_probe_id and selected_probe_id not in probe_ids:
        probe_ids.append(selected_probe_id)
    probes = {}
    for experiment in probe_ids:
        result = store.get("result:" + experiment) if store else None
        if result and result.get("kind") == "probe":
            probes[experiment] = _observed(result)
    declared = {"status": "declared_not_observed", "parameters": defaults,
                "entrypoint": compare_parent["entrypoint"], "provenance": None}
    if compare_parent["entrypoint"] and (Path(root) / compare_parent["entrypoint"]).is_file():
        path = Path(root) / compare_parent["entrypoint"]
        declared["provenance"] = {"path": str(path.resolve()), "sha256": file_digest(path)}
    return {"candidate_execution": candidate, "parent_execution": previous,
            "changed": compare_candidate != compare_parent,
            "requested_execution": {"parent": previous, "candidate": candidate},
            "observed_execution": {"parent": _observed(parent),
                "candidate": _observed(measured, artifacts=candidate_artifacts,
                    experiment_id=candidate_id, kind=getattr(plan, "kind", None)),
                "probes": probes, "selected_probe_id": selected_probe_id},
            "declared_cli_defaults": declared}


def evidence_artifact_files(root):
    """Enumerate the same small receipts and weights for reasoning and observers."""
    files, total = {}, 0
    for file in sorted(root.rglob("*")) if root is not None and root.is_dir() else []:
        if not file.is_file() or file.is_symlink():
            continue
        if file.name in EVIDENCE_RECEIPTS and file.stat().st_size <= 256_000 and total < 2_000_000:
            total += file.stat().st_size
        elif file.suffix not in {".pt", ".pth", ".ckpt", ".safetensors"}:
            continue
        files[file.relative_to(root).as_posix()] = file
    return files


def _material(request):
    """Resolve the candidate represented by execution, analysis, or evolution input."""
    result = getattr(request, "result", None) or getattr(getattr(request, "evidence", None), "result", None)
    artifacts = getattr(request, "artifacts", None)
    source = getattr(request, "workspace", None)
    if source is None and result is not None:
        source = result.artifacts.workspace
    if artifacts is None and source is not None:
        artifacts = Path(source).parent / "artifacts"
    if source is None and artifacts is not None:
        source = Path(artifacts).parent / "workspace"
    if source is None:
        parent = request.ctx.champion
        source = parent.artifacts.workspace if parent else request.ctx.scenario.repository
        artifacts = Path(source).parent / "artifacts" if parent else None
    return Path(source), Path(artifacts) if artifacts is not None else None


def _evidence_origin(source, subject, ctx, role):
    """Identify only the supplied workspace's ancestors, never search other runs."""
    source = source.resolve()
    run = next((p for p in source.parents if (p / "state.sqlite").is_file()), None)
    if run is None and source.is_relative_to(ctx.run_dir.resolve()):
        run = ctx.run_dir.resolve()
    round_id = getattr(subject, "round_id", None)
    if round_id is None and run is not None:
        parts = source.relative_to(run).parts
        if len(parts) > 1 and parts[0] == "rounds":
            round_id = parts[1]
    attempt = None
    if source.name == "workspace":
        attempt = int(source.parent.name) if source.parent.parent.name == "attempts" and source.parent.name.isdigit() else 1
    return {"source_role": role, "source_path": str(source), "run_dir": str(run) if run else None,
            "run_ownership": "identified" if run else "unavailable", "round_id": round_id,
            "experiment_id": getattr(subject, "experiment_id", None), "attempt": attempt,
            "attempt_directory": str(source.parent) if attempt is not None else None}


def _log_snapshot(path, secrets):
    """Read at most a 32 KiB head and 96 KiB tail, with secret-boundary overlap."""
    head, tail = 32 * 1024, 96 * 1024
    before = path.stat()
    private = sorted({s.encode("utf-8") for s in secrets if s}, key=len, reverse=True)
    overlap = max(map(len, private), default=0)
    ranges = [(0, before.st_size)] if before.st_size <= head + tail else [(0, head), (before.st_size - tail, tail)]
    chunks = []
    with path.open("rb") as stream:
        for start, length in ranges:
            offset = max(0, start - overlap)
            stream.seek(offset)
            raw = stream.read(min(before.st_size - offset, length + (start - offset) + overlap))
            # Length-preserving masking prevents a secret cut at either window boundary
            # from leaking a prefix/suffix after truncation.
            for secret in private:
                raw = raw.replace(secret, b"*" * len(secret))
            chunks.append(raw[start - offset:start - offset + length].decode("utf-8", errors="replace"))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Command log changed while its snapshot was read")
    omitted = max(0, before.st_size - head - tail)
    text = (f"\n[OpenRSE omitted {omitted} bytes; showing log head and tail]\n").join(chunks)
    return text, {"source_bytes": before.st_size, "truncated": bool(omitted), "omitted_bytes": omitted,
                  "source_ranges": [{"start": start, "bytes": length} for start, length in ranges]}


def _command_logs(source, staged, guest, secrets, *, available):
    from openrse.runtime.llm import redact
    from openrse.runtime.workspace import file_digest
    logs, remap, hashes = {}, [], {}
    for stage in ("training", "validation"):
        entry = {"status": "unavailable", "reason": "No command log for this source and attempt"}
        logs[stage] = entry
        log = source.parent / stage / "command.log"
        if (not available or not log.is_file() or log.is_symlink()
                or not log.resolve().is_relative_to(source.parent.resolve())):
            continue
        try:
            text, details = _log_snapshot(log, secrets)
        except (OSError, ValueError):
            entry["reason"] = "Command log could not be read as a stable snapshot"
            continue
        destination = staged / "logs" / stage / "command.log"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8")
        visible = guest + f"/logs/{stage}/command.log"
        digest = file_digest(destination)
        entry.update(status="available", path=visible, snapshot_sha256=digest,
                     excerpt=text[:6000], excerpt_truncated=len(text) > 6000, **details)
        entry.pop("reason")
        receipt = log.with_name("receipt.json")
        entry["command_receipt"] = {"status": "unavailable"}
        if receipt.is_file() and not receipt.is_symlink() and receipt.stat().st_size <= 64 * 1024:
            try:
                value = json.loads(receipt.read_text(encoding="utf-8"))
                entry["command_receipt"] = redact({key: value[key] for key in (
                    "status", "returncode", "fingerprint", "started_at", "finished_at", "elapsed_seconds",
                    "timeout_reason") if key in value}, secrets)
            except (OSError, ValueError, TypeError):
                pass
        remap.append((log.resolve(), visible))
        hashes[str(destination.resolve())] = digest
    return logs, remap, hashes


def _evidence_views(request, payload, workspace, facts, secrets, *, coding=False, native=False):
    """Copy small receipts; expose weight files individually, never the truth directory."""
    from openrse.runtime.llm import redact
    from openrse.runtime.workspace import copy_workspace, file_digest, source_digest
    from openrse.workflow import write_json
    ctx = request.ctx
    isolated = ctx.scenario.docker_source and not native
    facts["task_python"] = "python" if isolated else ctx.scenario.python
    source, artifacts = _material(request)
    if not source.is_dir():
        raise ValueError("The research decision's candidate source is missing")
    if not coding:
        copy_workspace(source, workspace / "source")
    target_source = ("/workspace" if isolated else str(source.resolve())) if coding else (
        "/workspace/source" if isolated else str((workspace / "source").resolve()))
    facts.update(repository=target_source, source_sha256=source_digest(source))
    remap = [(source.resolve(), target_source)]
    result = getattr(request, "result", None) or getattr(getattr(request, "evidence", None), "result", None)
    explicit = any(getattr(request, key, None) is not None for key in ("workspace", "artifacts")) or result is not None
    role = "candidate" if explicit else "champion" if ctx.champion else "repository"
    subject = (getattr(request, "plan", None) or result) if explicit else ctx.champion
    facts["source_role"] = role
    roots = {role: (artifacts, source, subject)}
    mounts, hashes, receipt_views = {}, {}, {}
    if ctx.champion:
        parent = ctx.champion.artifacts.workspace
        if role != "champion":
            roots["parent"] = (parent.parent / "artifacts", parent, ctx.champion)
        if parent.resolve() != source.resolve():
            if not (workspace / "parent").exists():
                copy_workspace(parent, workspace / "parent")
            elif source_digest(workspace / "parent") != source_digest(parent):
                raise ValueError("Previously supplied parent evidence changed")
            target_parent = ("/evidence/parent_source" if coding else "/workspace/parent") if isolated else str((workspace / "parent").resolve())
            if coding and isolated:
                mounts[target_parent] = str((workspace / "parent").resolve())
            facts.update(parent_repository=target_parent, parent_source_sha256=source_digest(parent))
            remap.append((parent.resolve(), target_parent))
    for label, (root, original_source, subject) in roots.items():
        staged = workspace / "evidence_artifacts" / label
        staged.mkdir(parents=True, exist_ok=True)
        guest = f"/evidence/{label}" if isolated else str(staged.resolve())
        files, digests = {}, {}
        for relative_name, file in evidence_artifact_files(root).items():
            relative = Path(relative_name)
            if file.name in EVIDENCE_RECEIPTS:
                original = json.loads(file.read_text(encoding="utf-8"))
                data = redact(original, secrets)
                if data == original:
                    (staged / relative).parent.mkdir(parents=True, exist_ok=True)
                    (staged / relative).write_bytes(file.read_bytes())
                else:
                    write_json(staged / relative, data)
                files[relative.as_posix()] = guest + "/" + relative.as_posix()
                digests[relative.as_posix()] = file_digest(staged / relative)
                hashes[str((staged / relative).resolve())] = digests[relative.as_posix()]
                receipt_views[file.resolve().as_posix()] = {
                    "sha256": digests[relative.as_posix()], "source_sha256": file_digest(file)}
                excerpt = json.dumps(data, ensure_ascii=False)
                facts.setdefault("receipt_excerpts", {}).setdefault(label, {})[relative.as_posix()] = {
                    "text": excerpt[:8000], "truncated": len(excerpt) > 8000,
                    "sha256": digests[relative.as_posix()]}
            elif file.suffix in {".pt", ".pth", ".ckpt", ".safetensors"}:
                hashes[str(file.resolve())] = file_digest(file)
                if isolated:
                    placeholder = staged / relative
                    placeholder.parent.mkdir(parents=True, exist_ok=True)
                    placeholder.touch()
                    target = guest + "/" + relative.as_posix()
                    mounts[target] = str(file.resolve())
                else:
                    target = str(file.resolve())
                    remap.append((file.resolve(), target))
                files[relative.as_posix()] = target
                digests[relative.as_posix()] = hashes[str(file.resolve())]
        origin = _evidence_origin(original_source, subject, ctx, label)
        origin["source_sha256"] = source_digest(original_source)
        log_staged = workspace / "command_logs" / label
        log_guest = f"/evidence/command_logs/{label}" if isolated else str(log_staged.resolve())
        logs, log_remap, log_hashes = _command_logs(original_source, log_staged, log_guest, secrets,
                                                   available=label != "repository")
        facts.setdefault("evidence_sources", {})[label] = origin
        facts.setdefault("command_logs", {})[label] = logs
        remap.extend(log_remap)
        hashes.update(log_hashes)
        if isolated:
            mounts[guest] = str(staged.resolve())
            if log_staged.is_dir():
                mounts[log_guest] = str(log_staged.resolve())
        facts[label + "_artifacts"] = {"directory": guest, "files": files, "sha256": digests,
            "note": "Small receipts are copies; weight files are read-only evidence. This evidence view omits formal labels."}
        if root is not None:
            remap.append((root.resolve(), guest))
    # Explicit aliases help interpret old frozen text without editing its criteria.
    facts["evidence_path_aliases"] = {
        "/evidence/evidence_artifacts/champion": facts.get("parent_artifacts", facts.get("champion_artifacts", {})).get("directory"),
        "/evidence/evidence_artifacts/candidate": facts.get("candidate_artifacts", {}).get("directory"),
    }
    facts["missing_evidence"] = [f"{label}.{stage}: {entry.get('reason', 'unavailable')}"
        for label, stages in facts.get("command_logs", {}).items() for stage, entry in stages.items()
        if entry.get("status") != "available"]
    # Grouping code gets the already sanitized public projection and prediction inputs.
    supplied = payload.get("input", {}) if isinstance(payload, dict) else {}
    # The checker receives the same explicit, hash-bound snapshots during its
    # self-test and final execution. They are never an implicit artifact subdir.
    for role, stages in supplied.get("command_logs", {}).items():
        for stage, entry in stages.items():
            if role not in {"candidate", "parent"} or stage not in {"training", "validation"}:
                raise ValueError("Invalid observer command log role or stage")
            if entry.get("status") != "available":
                continue
            source_log = Path(entry["path"])
            if (not source_log.is_file() or source_log.is_symlink()
                    or not source_log.resolve().is_relative_to(ctx.run_dir.resolve())
                    or file_digest(source_log) != entry["sha256"]):
                raise ValueError("Observer command log differs from its bound snapshot")
            destination = workspace / "observer_command_logs" / role / stage / "command.log"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source_log.read_bytes())
            target = f"/evidence/observer_command_logs/{role}/{stage}.log" if isolated else str(destination.resolve())
            if isolated:
                mounts[target] = str(destination.resolve())
            remap.append((source_log.resolve(), target))
            hashes[str(destination.resolve())] = entry["sha256"]
    for name in ("public_metadata", "predictions", "row_ids", "check_helper", "shared_directory"):
        value = supplied.get(name)
        if isinstance(value, str):
            path = Path(value)
            if path.exists() and (path.resolve().is_relative_to(ctx.run_dir.resolve())
                                 or name == "check_helper" and path.resolve() == Path(__file__).parents[1] / "execution/check_runner.py"):
                target = f"/evidence/inputs/{name}" if isolated else str(path.resolve())
                if isolated:
                    mounts[target] = str(path.resolve())
                    remap.append((path.resolve(), target))
                facts.setdefault("observation_inputs", {})[name] = target

    def visible(value):
        if isinstance(value, dict):
            mapped = {key: visible(item) for key, item in value.items()}
            path = value.get("path")
            view = receipt_views.get(path.replace("\\", "/")) if isinstance(path, str) else None
            if (view and value.get("sha256") == view["source_sha256"]
                    and view["sha256"] != view["source_sha256"]):
                mapped.update(sha256=view["sha256"], source_sha256=view["source_sha256"],
                              source_binding=value.get("binding"), binding="redacted_evidence_view")
            return mapped
        if isinstance(value, list):
            return [visible(item) for item in value]
        if isinstance(value, str):
            normalized = value.replace("\\", "/")
            for old, new in sorted(remap, key=lambda pair: len(str(pair[0])), reverse=True):
                prefix = old.as_posix()
                if normalized == prefix or normalized.startswith(prefix + "/"):
                    return new + normalized[len(prefix):]
        return value
    if "research_execution" in facts:
        facts["research_execution"] = visible(facts["research_execution"])
    return visible(payload), facts, mounts, hashes


EVIDENCE_RECEIPTS = {"training.json", "protocol.json", "metrics.json", "execution.json", "calibration.json",
                     "mechanism.json", "decoding_preflight.json", "loaded.json", "inference_model.json",
                     "model_params.json", "model_config.json", "training_config.json", "checkpoint_metadata.json"}
