"""Run a public recommendation task's assigned workflow methods and record evidence."""

from importlib import import_module
import json
import hashlib
from pathlib import Path

from openrse.config import archived_config, check_executor_platform, load_archived_config
from openrse.contracts import MethodsConfig
from openrse.orchestrator import ResearchOrchestrator
from openrse.runtime.budget import BudgetLedger
from openrse.store import RunStore
from openrse.tasks import AUTORSE_ADAPTERS
from openrse.runtime.jobs import lease
from openrse.runtime.workspace import file_digest
from openrse.workflow import write_json


def task_plan(task, config=None):
    """Read the same declarations used for execution. No GPU, database or API access."""
    if task not in AUTORSE_ADAPTERS:
        raise ValueError(f"Unknown public task: {task}")
    if config is None:
        from openrse.tasks.autorse.prepare import load_task_template
        config = load_task_template(Path.cwd(), task, preview=True)
    if config.scenario.adapter != task or config.acceptance is None:
        raise ValueError(f"{task} requires its matching task configuration and acceptance assignment")
    assigned = config.acceptance.assigned
    if not assigned:
        raise ValueError(f"{task} has no assigned methods")
    phases = _phase_declarations(config)
    targets = _phase_harness_targets(config, phases)
    unused = config.harnesses.keys() - set().union(*targets)
    if unused:
        raise ValueError("Harness override must target a selected atomic method: " + ", ".join(sorted(unused)))
    for phase, leaves in zip(phases, targets, strict=True):
        phase["harnesses"] = {key: value for key, value in config.harnesses.items() if key in leaves}
    return dict(task=task, assigned_methods=assigned,
                proposal_count=config.proposal_count, phases=phases)


def _phase_declarations(config):
    main = config.methods.model_dump(exclude_unset=True)
    phases = []
    prior = config.acceptance.prior if config.acceptance else None
    if prior:
        phases.append(dict(label=prior.label, methods=main | prior.methods, rounds=prior.rounds))
    phases.append(dict(label="main", methods=main, rounds=config.budget.max_rounds))
    return phases


def _phase_methods(config, phase):
    return MethodsConfig.model_validate(config.methods.model_dump() | phase["methods"])


def _phase_harness_targets(config, phases):
    from openrse.methods import build_registry

    registry = build_registry()
    targets = []
    for phase in phases:
        methods = _phase_methods(config, phase)
        targets.append({f"{step}.{leaf}" for step, choice in methods.model_dump().items()
                        for leaf in _leaves(registry.identity(registry.resolve(step, choice)), "id")})
    return targets


def task_harness_targets(config):
    """Return atomic override targets across the task's declared phases."""
    return set().union(*_phase_harness_targets(config, _phase_declarations(config)))


def _phase_config(config, plan, phase):
    cfg = config.model_copy(deep=True)
    cfg.acceptance = None
    cfg.methods = _phase_methods(config, phase)
    # Requests frozen before phase-specific routing used one override map.
    cfg.harnesses = dict(phase.get("harnesses", config.harnesses))
    cfg.proposal_count = plan["proposal_count"]
    # Older frozen plans bound the main budget at launch through a minimum.
    cfg.budget.max_rounds = phase["rounds"] or max(cfg.budget.max_rounds, plan.get("minimum_main_rounds", 1))
    return cfg


def _leaves(method, name):
    if method.get("components"):
        for child in method["components"]:
            yield from _leaves(child, name)
    else:
        yield method[name]


def _collect(run_dir, phase, instances):
    """Read resolved methods and successful, non-baseline/non-probe step checkpoints."""
    for entry in instances.values():
        entry["selected_in"] = [p for p in entry["selected_in"] if p != phase["label"]]
        entry["step_receipts"] = [r for r in entry["step_receipts"] if r["phase"] != phase["label"]]
    phase["provider_attempts"] = phase["provider_responses"] = 0
    if not (run_dir / "state.sqlite").is_file():
        return
    with RunStore(run_dir, create=False) as store:
        phase["budget"] = store.get("budget", {})
        calls = [json.loads(row[0]) for row in store.connection.execute("SELECT value FROM state WHERE key LIKE 'call:%'")]
        binding = run_dir / "budget.binding.json"
        if binding.is_file():
            owner = json.loads(binding.read_text(encoding="utf-8"))
            with RunStore(Path(owner["root"]) / "budget", create=False) as account:
                phase["budget"] = account.get("budget_phase:" + owner["phase"], {})
                calls = [item for (raw,) in account.connection.execute("SELECT value FROM state WHERE key LIKE 'call:%'")
                         if (item := json.loads(raw)).get("phase") == owner["phase"]]
        for item in calls:
            phase["provider_attempts"] += 1
            if item.get("status") == "returned":
                phase["provider_responses"] += 1
        persisted_summary = store.get("summary")
        if persisted_summary:
            phase["summary"] = persisted_summary
            budget = store.get("config", {}).get("budget", {})
            rounds = budget.get("max_rounds", phase.get("expected_rounds"))
            phase["status"] = "completed" if _completed(persisted_summary, rounds) else "incomplete"
            phase.pop("error_type", None)
        elif store.get("status") in {"failed", "interrupted"}:
            phase["status"] = store.get("status")
        for method in store.get("methods", []):
            for leaf in _leaves(method, "method_id"):
                if leaf in instances:
                    instances[leaf]["selected_in"].append(phase["label"])
        source_contract = store.get("source_contract_version")
        for event in store.events():
            if event["kind"] != "step":
                continue
            item = event["details"]
            round_id = item["round_id"]
            details = item.get("details", {})
            scope = details.get("scope_id")
            if item["status"] != "success" or round_id == "000":
                continue
            active = store.get(f"round:{round_id}:active_plan", f"exp-{round_id}")
            postprocess = store.get(f"postprocess:{active}") or {}
            postprocess_keys = set((postprocess.get("steps") or {}).values())
            if source_contract:
                final = store.get(f"result:{active}", {})
                if (final.get("kind") != "formal" or final.get("status") != "success"
                        or final.get("disposition") != "measured" or not final.get("attempts")):
                    continue
                attempt = (final.get("attempts") or [{}])[-1].get("number", 1)
                plan_scope = round_id if active == f"exp-{round_id}" else f"{round_id}:{active}"
                proposal_scope = (round_id if plan_scope == round_id else
                                  f"{round_id}:proposal-r{active.rsplit('-r', 1)[-1]}")
                attempt_scope = plan_scope if attempt == 1 else f"{plan_scope}::attempt-{attempt}"
                if item["step"] in ("resolve_scope","retrieve_knowledge","generate_proposals","select_proposal","build_plan"):
                    expected_scope = proposal_scope
                elif item["step"] == "analyze_repository":
                    expected_scope = final["attempts"][-1].get("evidence", {}).get("repository_scope", plan_scope)
                elif item["step"] in ("implement_and_check","run_training","evaluate","analyze_result"):
                    expected_scope = attempt_scope
                else:
                    expected_scope = round_id
                if scope != expected_scope and f"step:{scope}:{item['step']}" not in postprocess_keys:
                    continue
            elif scope != round_id and f"step:{scope}:{item['step']}" not in postprocess_keys:
                continue
            method = details.get("method")
            if not method:
                continue
            key = f"step:{scope}:{item['step']}"
            saved = store.get(key, {})
            if saved.get("status") != "success" or saved.get("method") != method or "output" not in saved:
                continue
            for leaf in _leaves(method, "id"):
                if leaf in instances:
                    receipt = {"phase": phase["label"], "key": key}
                    if source_contract:
                        component_key = f"method:{scope}:{item['step']}:{leaf}"
                        component = store.get(component_key, {})
                        packet = store.get("method_input:" + component.get("input_sha256", ""))
                        if not component or not component.get("output") or not isinstance(packet, dict):
                            continue
                        input_hash = hashlib.sha256(json.dumps(packet, sort_keys=True, allow_nan=False).encode()).hexdigest()
                        if (component.get("round") != round_id or component.get("scope") != scope
                                or component.get("instance") != leaf or component.get("step") != item["step"]
                                or input_hash != component["input_sha256"]):
                            continue
                        receipt["component"] = component_key
                    instances[leaf]["step_receipts"].append(receipt)


def _completed(summary, rounds):
    candidates = summary.get("candidate_experiments", {})
    return (summary.get("controller_status") == "completed" and summary.get("all_candidates_evaluated")
            and rounds is not None and candidates.get("evaluated") == rounds)


def _summarize(report):
    for entry in report["instances"]:
        entry["execution"] = ("step_completed" if entry["step_receipts"] else
                              "selected_only" if entry["selected_in"] else "not_observed")
    report["observed"] = sum(bool(entry["step_receipts"]) for entry in report["instances"])
    report["assigned"] = len(report["instances"])
    report["atomic_receipts"] = sum(any(r.get("component") for r in e["step_receipts"]) for e in report["instances"])
    report["scope"] = "named_workflow_execution"
    report["release_accepted"] = None
    report["behavior_evidence"] = {"positive_controls":"unverified","negative_controls":"unverified",
                                    "downstream_consumption":"unverified"}
    phases = report["phases"]
    for key in ("provider_attempts", "provider_responses"):
        report[key] = sum(p.get(key, 0) for p in phases)
    report["budget"] = {key: sum(p.get("budget", {}).get(key, 0) for p in phases)
                        for key in ("calls", "tokens", "known_cost", "unknown_cost_calls")}
    account = Path(report.get("run_dir", "")) / "budget/state.sqlite"
    if report.get("budget_contract") == 2:
        if not account.is_file():
            raise ValueError("Named task shared budget journal is missing")
        with RunStore(account.parent, create=False) as store:
            report["budget"] = store.get("budget")
            report["budget_limits"] = store.get("budget_limits")
            report["round_budgets"] = {row[0].removeprefix("budget_round:"): json.loads(row[1])
                for row in store.connection.execute("SELECT key,value FROM state WHERE key LIKE 'budget_round:%'")}
    if report["backend"] == "litellm":
        for phase in phases:
            if phase["status"] == "completed" and phase.get("provider_responses", 0) == 0:
                phase["status"] = "no_api_response"
    report["execution_complete"] = report["observed"] == report["assigned"] and all(p["status"] == "completed" for p in phases)
    report["ok"] = report["execution_complete"]  # Historical clients use ok for named-run completion only.


def _original_request(run_dir, report):
    request = run_dir / "acceptance.request.json"
    if "request_sha256" in report:
        if not request.is_file() or file_digest(request) != report["request_sha256"]:
            raise ValueError("Original task request is missing or changed")
        saved = json.loads(request.read_text(encoding="utf-8"))
        if saved["plan"]["task"] != report["task"]:
            raise ValueError("Acceptance report differs from its frozen task")
        if saved.get("budget_contract") != report.get("budget_contract"):
            raise ValueError("Acceptance report differs from its original budget contract")
        return saved["plan"], archived_config(saved["config"])
    # Before request snapshots, only a single main phase was recoverable.
    if report.get("budget_contract") == 2:
        raise ValueError("Shared task budget requires its original request snapshot")
    if [p["label"] for p in report["phases"]] != ["main"] or not (run_dir / "config.resolved.yaml").is_file():
        raise ValueError("Cannot recover this batch without its original request")
    config = load_archived_config(run_dir / "config.resolved.yaml")
    if config.scenario.adapter != report["task"] or report["task"] not in AUTORSE_ADAPTERS:
        raise ValueError("Previous acceptance report differs from its saved task")
    # Historical reports carry the methods assigned when the run was created.
    return dict(task=report["task"], assigned_methods=[entry["method"] for entry in report["instances"]],
                proposal_count=config.proposal_count,
                phases=[dict(label="main", methods=config.methods.model_dump(), rounds=config.budget.max_rounds)]), config


def refresh_report(run_dir, *, persist=True):
    """Rebuild from existing journals, optionally persisting a finished report."""
    run_dir = Path(run_dir).resolve()
    path = run_dir / "acceptance.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    plan, _ = _original_request(run_dir, report)
    if [p["label"] for p in report["phases"]] != [p["label"] for p in plan["phases"]]:
        raise ValueError("Acceptance report differs from its task phase plan")
    if {e["method"] for e in report["instances"]} != set(plan["assigned_methods"]):
        raise ValueError("Acceptance report differs from its assigned task methods")
    instances = {e["method"]: e for e in report["instances"]}
    for entry in instances.values():
        entry.update(selected_in=[], step_receipts=[])
    for phase in report["phases"]:
        label = phase["label"]
        directory = run_dir if label == "main" else run_dir.with_name(f"{run_dir.name}-{label}")
        if directory != Path(phase["run_dir"]).resolve():
            raise ValueError("Acceptance report phase directory differs from its run")
        if phase.get("summary"):
            # A persisted summary in the journal is authoritative after resume.
            phase.pop("summary")
            phase["status"] = "unavailable"
        phase.pop("budget", None)
        _collect(directory, phase, instances)
    _summarize(report)
    if persist and all(p["status"] in {"completed", "incomplete", "no_api_response"} for p in report["phases"]):
        write_json(path, report)
    return report


def run_task(task, config, run_dir, *, require_api=True):
    """Execute all declared phases. Use fresh directories so another run is never replayed."""
    if config.scenario.adapter != task:
        raise ValueError("Task name differs from configuration adapter")
    check_executor_platform(config.scenario)
    if require_api and config.model.backend != "litellm":
        raise ValueError("Public task acceptance requires the litellm API backend")
    plan = task_plan(task, config)
    preview_task(config, plan)
    run_dir = Path(run_dir).resolve()
    phase_dirs = [run_dir if p["label"] == "main" else run_dir.with_name(f"{run_dir.name}-{p['label']}")
                  for p in plan["phases"]]
    for directory in phase_dirs:
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise ValueError(f"Task run directory already has output: {directory}")
    # Claim every phase before the first experiment. An independent launch may
    # otherwise use a sibling's caller-specified name between validation and use.
    for directory in sorted(phase_dirs):
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".acceptance-owner").open("x", encoding="utf-8") as handle:
            handle.write(str(run_dir))
    instances = {m: dict(method=m, selected_in=[], step_receipts=[])
                 for m in plan["assigned_methods"]}
    phases = [dict(label=p["label"], run_dir=str(d), status="pending", provider_attempts=0, provider_responses=0)
              for p, d in zip(plan["phases"], phase_dirs)]
    report = dict(task=task, backend=config.model.backend, model=config.model.model_name, budget_contract=2,
                  scope="formal_step_execution",
                  run_dir=str(run_dir), ok=False, phases=phases, instances=list(instances.values()))
    with lease(run_dir / ".acceptance.lock"):
        with RunStore(run_dir / "budget") as account:
            account.put_once("budget_owner", str(run_dir))
            BudgetLedger(account, max_calls=config.budget.max_calls, max_cost=config.budget.max_cost,
                         max_calls_per_round=config.budget.max_calls_per_round,
                         wall_time_seconds=config.budget.wall_time_seconds)
        for phase in phases:
            write_json(Path(phase["run_dir"]) / "budget.binding.json", {"root": str(run_dir), "phase": phase["label"]})
        request = run_dir / "acceptance.request.json"
        write_json(request, {"plan": plan, "config": config.model_dump(mode="json"), "budget_contract": 2})
        report["request_sha256"] = file_digest(request)
        _summarize(report)
        write_json(run_dir / "acceptance.json", report)
        return _execute_phases(run_dir, report, plan, config)


def resume_task(run_dir):
    """Continue the original named batch under the original phase IDs and budgets."""
    run_dir = Path(run_dir).resolve()
    if not (run_dir / "acceptance.json").is_file():
        raise ValueError("No named task acceptance report in this directory")
    with lease(run_dir / ".acceptance.lock"):
        previous = json.loads((run_dir / "acceptance.json").read_text(encoding="utf-8"))
        if previous["run_dir"] != str(run_dir):
            raise ValueError("Acceptance run directory changed")
        plan, config = _original_request(run_dir, previous)
        if (config.scenario.adapter, config.model.backend, config.model.model_name) != (
            previous["task"], previous["backend"], previous["model"]
        ):
            raise ValueError("Original task or model differs from the acceptance report")
        for phase in previous["phases"]:
            directory = Path(phase["run_dir"])
            owner = directory / ".acceptance-owner"
            if not owner.is_file() or owner.read_text(encoding="utf-8") != str(run_dir):
                raise ValueError("Phase directory has a different acceptance owner")
            # Older single studies and direct leaf resumes may hold only the
            # controller's lock. Do not replace their live report with a failed resume.
            if (directory / ".lock").is_file():
                with lease(directory / ".lock"):
                    pass
            if not (directory / "state.sqlite").is_file() and (
                phase.get("summary") or phase.get("provider_attempts") or (directory / "config.resolved.yaml").exists()
                or (directory / "rounds").exists()
            ):
                raise ValueError("Phase SQLite journal is missing; cannot safely resume its work")
        report = refresh_report(run_dir)
        return _execute_phases(run_dir, report, plan, config)


def _execute_phases(run_dir, report, plan, config):
    task = plan["task"]
    profile = import_module(f"openrse.tasks.{task}.spec")
    instances = {entry["method"]: entry for entry in report["instances"]}
    phases = report["phases"]
    base = config.model_copy(deep=True)
    for index, (phase, declaration) in enumerate(zip(phases, plan["phases"])):
        directory = Path(phase["run_dir"])
        if (run_dir / "cancel.requested").exists():
            if phase["status"] != "completed":
                phase["status"] = "cancelled"
            _summarize(report)
            write_json(run_dir / "acceptance.json", report)
            return report
        if phase["status"] in {"incomplete", "no_api_response"}:
            return report
        cfg = _phase_config(base, plan, declaration)
        stored = None
        if (directory / "state.sqlite").is_file():
            with RunStore(directory, create=False) as store:
                stored = store.get("config")
                # The deadline starts before preparation, so a failed prepare may
                # leave only the budget projection, with no prepared config yet.
                non_budget = [row[0] for row in store.connection.execute("SELECT key FROM state")
                              if not row[0].startswith("budget")]
                if stored is None and non_budget:
                    raise ValueError("Phase configuration is missing from its journal")
        if stored is not None:
            saved = archived_config(stored)
            if ((saved.scenario.adapter, saved.scenario.executor, saved.model, saved.budget,
                 saved.methods, saved.harnesses, saved.proposal_count)
                    != (task, cfg.scenario.executor, cfg.model, cfg.budget,
                        cfg.methods, cfg.harnesses, cfg.proposal_count)):
                raise ValueError("Phase journal differs from the requested task, executor, model, budget, methods or harnesses")
            cfg = saved
            base.prepare_root = None
            base.scenario = cfg.scenario.model_copy(deep=True)
            if phase["status"] == "completed":
                continue
        phase["expected_rounds"] = cfg.budget.max_rounds
        phase["status"] = "running"
        _summarize(report)
        write_json(run_dir / "acceptance.json", report)
        print(f"[OpenRSE] {task} phase={phase['label']} run={directory}", flush=True)
        try:
            if hasattr(profile, "knowledge_file") and not cfg.scenario.knowledge_paths:
                cfg.scenario.knowledge_paths = [profile.knowledge_file(cfg)]
            if stored is None and index and hasattr(profile, "prepare_loop"):
                # Hooks derive their files deterministically from the same completed prior phase.
                profile.prepare_loop(cfg, run_dir, Path(phases[index - 1]["run_dir"]))
            controller = ResearchOrchestrator(cfg, directory)
            summary = controller.run()
            phase["summary"] = summary
            # Bind subsequent phases to the very same prepared protocol and inputs.
            base.prepare_root = None
            base.scenario = controller.config.scenario.model_copy(deep=True)
            phase["status"] = "completed" if _completed(summary, cfg.budget.max_rounds) else "incomplete"
        except BaseException as exc:
            phase.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            _collect(directory, phase, instances)
            _summarize(report)
            write_json(run_dir / "acceptance.json", report)
        if phase["status"] != "completed":
            return report
    return report


def preview_task(config, plan=None, *, check_coverage=True):
    """Resolve the exact phase selectors without creating a run or producing prior artifacts."""
    from openrse.methods import build_registry

    task = config.scenario.adapter
    plan = plan or task_plan(task, config)
    registry = build_registry()
    phases, covered = [], set()
    for index, stage in enumerate(plan["phases"]):
        cfg = _phase_config(config, plan, stage)
        if task == "intsr" and not cfg.scenario.knowledge_paths:
            from openrse.tasks.intsr.spec import knowledge_file
            cfg.scenario.knowledge_paths = [knowledge_file(cfg)]
        selected = registry.selected(cfg, checkpoint_from_prior=bool(index and task == "onetrans"))
        for method in selected:
            covered.update(_leaves(method, "method_id"))
        phases.append({"label": stage["label"], "rounds": cfg.budget.max_rounds, "methods": selected})
    missing = set(plan["assigned_methods"]) - covered
    if missing and check_coverage:
        raise ValueError(f"{task} assigns methods absent from its phases: " + ", ".join(sorted(missing)))
    return {"task": config.scenario.task_id, "goal": config.scenario.goal,
            "executor": config.scenario.executor, "budget": config.budget.model_dump(),
            "assigned_methods": [m for m in plan["assigned_methods"] if m in covered], "phases": phases}
