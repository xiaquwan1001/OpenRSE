"""Fixed research workflow outside the delegated mini agent action loop."""
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

from openrse.methods import build_registry
from openrse.config import archived_config, check_executor_platform, check_model, check_task_runtime, preview_definition, save_config
from openrse.contracts import (AppConfig, ExperimentPlan, ExperimentResult, MemoryRecord, PlanDetails,
                               ProposalSpec, ResearchContext, TrialObservation)
from openrse.evolution import EvolutionModule
from openrse.execution import ExecutionModule
from openrse.proposal import ProposalModule
from openrse.proposal.methods import ProbeSelectionError
from openrse.methods import MethodRegistry, MethodServices, RoundDirective
from openrse.runtime.agent_runner import MiniAgentRunner
from openrse.runtime.budget import BudgetExceeded, budget_session
from openrse.runtime.llm import ApiRequestError, FormatCorrectionExhausted, InvalidPlanOutput, JsonReasoner
from openrse.store import RunStore
from openrse.tasks import get_adapter
from openrse.tasks import AUTORSE_ADAPTERS
from openrse.tasks.base import InvalidProposalAction
from openrse.runtime.jobs import LocalJobRunner
from openrse.runtime.workspace import copy_workspace, file_digest, source_digest
from openrse.workflow import write_json


class GreedySearchPolicy:
    """Default single-parent greedy hill-climbing; deterministic settlement precedes LLM evolution."""

    def __init__(self, services: MethodServices):
        self.services = services

    def prepare_round(self, ctx: ResearchContext, round_number: int) -> RoundDirective:
        return RoundDirective(ctx=ctx)

    def allow_subexperiment(self, plan: ExperimentPlan, ctx: ResearchContext) -> bool:
        return plan.kind == "probe"

    def on_no_proposal(self, ctx: ResearchContext, round_number: int) -> ExperimentResult | None:
        return None

    def settle_trial(self, ctx: ResearchContext, result: ExperimentResult, round_number: int) -> None:
        if result.kind != "probe":
            margin = getattr(self.services.adapter, "promotion_margin", 0.0)
            self.services.store.update_champion(
                result.model_dump(mode="json"),
                self.services.config.scenario.direction,
                self.services.config.scenario.metric,
                self.services.config.scenario.protocol_id,
                min_gain=margin,
            )

    def should_stop(self, round_number: int) -> str | None:
        return None


class ResearchOrchestrator:
    def __init__(self, config: AppConfig, run_dir: Path, *, registry: MethodRegistry | None = None):
        self.config, self.run_dir = config, Path(run_dir).resolve()
        self.registry = registry if registry is not None else build_registry()

    def run(self, *, baseline_only: bool = False) -> dict:
        deadline = time.time() + self.config.budget.wall_time_seconds
        selected_methods = self.registry.selected(self.config, baseline_only=baseline_only)
        check_executor_platform(self.config.scenario)
        if not baseline_only:
            check_model(self.config)
        if self.config.prepare_root is not None:
            from openrse.tasks.autorse.prepare import prepare_for_run

            # Preparation may replace the task interpreter and bind the concrete
            # protocol. Probe the runtime only after that binding so the persisted
            # identity belongs to the worker that will actually execute the task.
            self.config = prepare_for_run(self.config)
            selected_methods = self.registry.selected(self.config, baseline_only=baseline_only)
        local_runtime = check_task_runtime(self.config, baseline_only=baseline_only)
        adapter = get_adapter(self.config.scenario.adapter)
        task = adapter.inspect(self.config.scenario)
        if task.get("ready") is False:
            raise NotImplementedError(task.get("reason", "Task is not ready for research."))
        # Validation must not create a research run; the captured deadline still
        # includes all preparation time. Named phases preserve their earlier deadline.
        with RunStore(self.run_dir) as store, store.locked(), budget_session(store, self.config.budget, deadline=deadline) as ledger:
            return self._run(store, ledger, selected_methods, local_runtime, adapter, baseline_only=baseline_only)

    def _run(self, store, ledger, selected_methods, local_runtime, adapter, *, baseline_only=False):
        from contextlib import nullcontext
        from openrse.runtime.isolation import execution_scope
        from openrse.runtime.jobs import device_path, lease
        device = self.config.scenario.device or getattr(adapter, "default_device", None)
        source_task = self.config.scenario.source_mode == "source" and self.config.scenario.adapter in AUTORSE_ADAPTERS
        with (lease(device_path("controller:"+device)) if device else nullcontext(),
              execution_scope(store, self.config.scenario, local_runtime) if source_task else nullcontext()):
            serialized = self.config.model_dump(mode="json")
            saved_config = store.get("config")
            # Configurations from the first framework slice omit methods: all default.
            if saved_config is not None and archived_config(saved_config).model_dump(mode="json") != serialized:
                raise ValueError("Run configuration differs from its saved state.")
            store.put_once("config", serialized)
            mode = "baseline_only" if baseline_only else "research"
            if store.get("run_mode", mode) != mode:
                raise ValueError("Run mode changed; start a new run.")
            store.put_once("run_mode", mode)
            saved_methods = store.get("methods")
            if saved_methods is not None and saved_methods != selected_methods:
                raise ValueError("Run method implementations changed; start a new run.")
            if store.get("status") == "postprocess_ready":
                from openrse.postprocess import restore_controller_after_postprocess
                restore_controller_after_postprocess(self, store)
            if store.get("status") in {"completed", "partial"}:
                self._verify_export()
                return store.get("summary")
            pending_export = store.get("export_reason")
            if pending_export is not None:
                return self._publish(store, pending_export)
            store.put_once("methods", selected_methods)
            if self.config.scenario.source_mode == "source":
                store.put_once("source_contract_version", 1)
            from openrse.runtime.workspace import runtime_manifest
            runtime = runtime_manifest()
            previous_runtime = store.get("runtime_manifest") or {}
            if (store.get("source_contract_version") and previous_runtime.get("source_sha256")
                    and previous_runtime["source_sha256"] != runtime.get("source_sha256")):
                raise ValueError("Source research implementation changed since submission. Preserve this run and start a linked continuation.")
            store.put_once("runtime_manifest",runtime)
            write_json(self.run_dir / "methods.resolved.json", selected_methods)
            write_json(self.run_dir / "definition.resolved.json", preview_definition(self.config))
            save_config(self.config, self.run_dir / "config.resolved.yaml")
            reasoner, runner = JsonReasoner(self.config.model, ledger), MiniAgentRunner(self.config.model, ledger)
            policy = None

            # The shared execution service allows selectors and search policies to run
            # authorized subexperiments without bypassing the shared budget/store.
            def run_experiment(plan, ctx):
                allowed = policy.allow_subexperiment(plan, ctx) if policy is not None else (plan.kind == "probe")
                if not allowed:
                    raise ValueError("Selection subexperiments must have kind=probe.")
                return execution.run(plan, ctx)

            services = MethodServices(config=self.config, store=store, reasoner=reasoner,
                runner=runner, jobs=LocalJobRunner(ledger, (self.config.model.api_key_env, self.config.model.api_base_env), device=device), adapter=adapter, run_experiment=run_experiment)
            policy = self.registry.bind_policy(self.config.search_policy, services)
            execution = ExecutionModule(services, self.registry)
            proposal = ProposalModule(services, self.registry)
            evolution = EvolutionModule(services, self.registry)
            store.set("status", "running")
            try:
                if self.config.memory_source and not baseline_only and store.get("imported_memory") is None:
                    self.import_memory(store, self.config.memory_source)
                baseline_ctx = self._context(store, "000")
                baseline_plan = ExperimentPlan(experiment_id="baseline", round_id="000", kind="baseline",
                    protocol_id=self.config.scenario.protocol_id,
                    proposal=ProposalSpec(proposal_id="baseline", hypothesis="Measure unchanged baseline",
                        change_object="none", expected_impact="Starting point", verification="Full validation"),
                    details=PlanDetails(implementation_task="No source changes"))
                if store.get("continuation"):
                    from openrse.continuation import inherited_baseline
                    baseline = inherited_baseline(store, self.config)
                else:
                    baseline = execution.run(baseline_plan, baseline_ctx)
                if baseline.status != "success":
                    raise RuntimeError("Baseline failed; inspect run records before starting research.")
                store.update_champion(baseline.model_dump(mode="json"), self.config.scenario.direction,
                                      self.config.scenario.metric, self.config.scenario.protocol_id)
                for number in range(1, (0 if baseline_only else self.config.budget.max_rounds) + 1):
                    round_id = f"{number:03d}"
                    if store.get(f"round:{round_id}:complete"):
                        stop_reason = policy.should_stop(number)
                        if stop_reason is not None:
                            reason = stop_reason
                            store.set("policy_stop", {"reason": stop_reason, "round": number})
                            break
                        continue
                    ledger.check()
                    directive = policy.prepare_round(self._context(store, round_id), number)
                    ctx = directive.ctx
                    store.put_once(f"round:{round_id}:context", ctx.model_dump(mode="json"))
                    # Reload the exact original context if resuming mid-round.
                    ctx = ResearchContext.model_validate(store.get(f"round:{round_id}:context"))
                    try:
                        result = self._research_trial(store, ledger, proposal, execution, ctx,
                                                      count=directive.proposal_count,
                                                      constraints=directive.constraints)
                    except FormatCorrectionExhausted as exc:
                        if (self.config.round_failure_policy == "continue"
                                and self._try_settle_proposal_format_failure(store, ledger, round_id, exc)):
                            stop_reason = policy.should_stop(number)
                            if stop_reason is not None:
                                reason = stop_reason
                                store.set("policy_stop", {"reason": stop_reason, "round": number})
                                break
                            continue
                        raise
                    if result is None:
                        result = policy.on_no_proposal(ctx, number)
                        if result is None:
                            reason = "no_viable_proposal"
                            break
                    if self.config.scenario.source_mode == "source" and result.disposition == "framework_error":
                        reason = "framework_error"
                        break
                    policy.settle_trial(ctx, result, number)
                    try:
                        evolution.run(result, ctx)
                    except (BudgetExceeded, ApiRequestError):
                        raise
                    except Exception as exc:
                        if (self.config.round_failure_policy == "continue"
                                and isinstance(exc, (FormatCorrectionExhausted, ValueError))):
                            with store.connection:
                                store._set(f"round:{round_id}:evolution_error", type(exc).__name__)
                                store._event("evolution_skipped", {
                                    "round": round_id,
                                    "experiment_id": result.experiment_id,
                                    "error_type": type(exc).__name__,
                                    "task": getattr(exc, "task", "distill_experience"),
                                    "issue": getattr(exc, "issue", None),
                                    "budget": ledger.snapshot(),
                                })
                                store._set(f"round:{round_id}:complete", True)
                            stop_reason = policy.should_stop(number)
                            if stop_reason is not None:
                                reason = stop_reason
                                store.set("policy_stop", {"reason": stop_reason, "round": number})
                                break
                            continue
                        store.set(f"round:{round_id}:evolution_error", type(exc).__name__)
                        reason = "evolution_failed"
                        break
                    store.set(f"round:{round_id}:complete", True)
                    stop_reason = policy.should_stop(number)
                    if stop_reason is not None:
                        reason = stop_reason
                        store.set("policy_stop", {"reason": stop_reason, "round": number})
                        break
                else:
                    reason = "baseline_only" if baseline_only else "max_rounds"
            except InvalidPlanOutput as exc:
                reason = "framework_error"
                store.add_event("research_stopped", {"reason": reason, "detail": "plan_output_invalid",
                                                     "diagnostic": str(exc)})
            except BudgetExceeded as exc:
                reason = "cancelled" if (exc.scope == "cancelled" or ledger.cancel_path.exists()
                                         or (self.run_dir / "cancel.requested").exists()) else "budget_exhausted"
                store.add_event("research_stopped", {"reason": reason, "detail": str(exc),
                                                     "budget_scope": getattr(exc, "scope", "task"),
                                                     "budget": ledger.snapshot()})
                if not store.get("champion"):
                    summary = {"run_dir": str(self.run_dir), "controller_status": "stopped",
                               "stop_reason": reason, "budget": store.get("budget"), "metrics": {}}
                    store.finish_run(summary)
                    return summary
            except BaseException as exc:
                store.set("status", "interrupted" if isinstance(exc, KeyboardInterrupt) or getattr(exc, "resumable_check", False) else "failed")
                store.add_event("controller_error", {"error_type": type(exc).__name__})
                raise
            if (not baseline_only and (reason == "max_rounds" or getattr(policy, "allows_holdout", lambda r: False)(reason))
                    and hasattr(adapter, "holdout_command") and not store.get("holdout")):
                winner = ExperimentResult.model_validate(store.get("champion"))
                holdout = self.run_dir / "holdout"
                holdout.mkdir(exist_ok=True)
                shutil.copy2(winner.artifacts.files["checkpoint"],holdout / "checkpoint.npz")
                receipt = services.jobs.run(adapter.holdout_command(winner.artifacts.workspace,holdout),
                                            holdout / "job", supervised=True)
                if receipt.returncode or receipt.timed_out:
                    raise RuntimeError("Final held-out evaluation failed")
                store.set("holdout", json.loads((holdout / "test.json").read_text()) | {"candidate":winner.experiment_id})
            store.set("export_reason", reason)
            return self._publish(store, reason)

    _PROPOSAL_FORMAT_STEPS = frozenset({"generate_proposals", "select_proposal", "build_plan"})

    def _try_settle_proposal_format_failure(self, store, ledger, round_id, exc: FormatCorrectionExhausted) -> bool:
        """Atomically settle an exhausted pre-handoff proposal format failure."""
        if exc.task not in self._PROPOSAL_FORMAT_STEPS:
            return False
        if (store.get(f"round:{round_id}:active_plan")
                or store.get(f"execution_plan:exp-{round_id}")
                or store.get(f"result:exp-{round_id}")):
            return False
        snapshot = store.snapshot()["state"]
        for key, value in snapshot.items():
            if key.startswith("call:") and isinstance(value, dict):
                if value.get("round") == round_id and value.get("status") == "unknown":
                    return False
            if key.startswith(f"result:probe-{round_id}-") and isinstance(value, dict):
                if value.get("status") not in {"success", "failed"}:
                    return False
        terminal = {
            "state": "format_failed",
            "step": exc.task,
            "reason": exc.issue.get("schema_error_type", "format_error"),
            "location": exc.issue.get("schema_location", "result"),
            "call_ref": exc.attempt_id,
            "budget": ledger.snapshot(),
        }
        with store.connection:
            store._set(f"round:{round_id}:terminal", terminal)
            store._event("round_format_failed", {
                "round": round_id,
                "step": exc.task,
                "reason": terminal["reason"],
                "location": terminal["location"],
                "call_ref": exc.attempt_id,
            })
            store._set(f"round:{round_id}:complete", True)
        return True

    def _publish(self, store, reason):
        summary = self._export(store, reason)
        store.finish_run(summary)
        return summary

    def _research_trial(self, store, ledger, proposal, execution, ctx, *, count=None, constraints=()):
        round_key = f"round:{ctx.round_id}"
        active = store.get(f"{round_key}:active_plan")
        if active:
            # Resume the exact handoff, including a revised candidate from an older run.
            saved = store.get(f"execution_plan:{active}")
            if saved is None:
                # Older controllers committed the active ID immediately before execution.
                base = ctx.run_dir / "rounds" / ctx.round_id
                path = base / "plan.json" if active == f"exp-{ctx.round_id}" else base / "experiments" / active / "plan.json"
                if not path.resolve().is_relative_to(base.resolve()) or not path.is_file():
                    raise ValueError("Active experiment has no recoverable plan handoff.")
                saved = json.loads(path.read_text(encoding="utf-8"))
            plan = ExperimentPlan.model_validate(saved)
            if plan.experiment_id != active or plan.round_id != ctx.round_id or plan.kind != "formal":
                raise ValueError("Active plan does not match its round handoff.")
            if plan.revises and not store.get(f"result:{active}"):
                ctx = self._legacy_execution_context(store, ctx, plan)
        else:
            blocked_key = f"proposal_blocked:{ctx.round_id}:0"
            blocked = store.get(blocked_key)
            if blocked is None:
                try:
                    if count is None and not constraints:
                        plan = proposal.run(ctx)
                    else:
                        plan = proposal.run(ctx, count=count, constraints=constraints)
                except ProbeSelectionError as exc:
                    blocked = {"reason": str(exc), "evidence": exc.evidence}
                    store.set(blocked_key, blocked)
                except InvalidProposalAction as exc:
                    from openrse.execution.interfaces import InvalidObservationPlan
                    failed_step = "build_plan" if isinstance(exc, InvalidObservationPlan) else "generate_proposals"
                    blocked = {"reason": str(exc), "evidence": [f"step:{ctx.round_id}:{failed_step}"]}
                    store.set(blocked_key, blocked)
            if blocked is not None:
                terminal = {"state": "no_viable_proposal", **blocked}
                store.set(f"{round_key}:terminal", terminal)
                # A failed selection has real probe experiments, but no formal plan.
                # Feed their evidence into evolution and the next research round.
                failed = [store.get(ref) for ref in blocked["evidence"] if ref.startswith("result:")]
                failed = [row for row in failed if row and row.get("kind") == "probe"
                          and row.get("round_id") == ctx.round_id and row.get("status") == "failed"]
                if failed:
                    result = ExperimentResult.model_validate(failed[-1])
                    raw_plan = store.get(f"execution_plan:{result.experiment_id}")
                    if raw_plan is None:
                        raise ValueError("Failed screening probe lacks its attributed execution plan")
                    self._record_trial(store, ctx, ExperimentPlan.model_validate(raw_plan), result)
                    observation = store.get(f"{round_key}:observation")
                    observation["diagnostic"]["screening"] = terminal
                    observation["evidence"] = list(dict.fromkeys([*observation["evidence"], *blocked["evidence"]]))
                    store.set(f"{round_key}:observation", observation)
                    write_json(ctx.run_dir / "rounds" / ctx.round_id / "screening-failure.json", terminal)
                    return result
                return None
            store.handoff_plan(ctx.round_id, plan.experiment_id, plan.model_dump(mode="json"))
        try:
            result = execution.run(plan, ctx)
        except BudgetExceeded:
            terminal = store.get(f"result:{plan.experiment_id}")
            if terminal:
                self._record_trial(store, ctx, plan, ExperimentResult.model_validate(terminal))
            raise
        self._record_trial(store, ctx, plan, result)
        if result.disposition in {"budget_exhausted", "cancelled"}:
            last = result.attempts[-1].evidence if result.attempts else {}
            scope = "cancelled" if result.disposition == "cancelled" else last.get("budget_scope", "task")
            raise BudgetExceeded(last.get("retry_stop") or result.error or result.disposition, scope=scope)
        return result

    def _legacy_execution_context(self, store, ctx, plan):
        # Only historical journals can have an already-issued revision. Rebuild its
        # original context from receipts without invoking any proposal method.
        revision = int(plan.experiment_id.rsplit("-r", 1)[1])
        for number in range(1, revision + 1):
            transition = store.get(f"plan_revision:{ctx.round_id}:{number}")
            if transition:
                source = transition["source"]
                previous = self._trial_observation(ctx,
                    ExperimentPlan.model_validate(store.get(f"execution_plan:{source}")),
                    ExperimentResult.model_validate(store.get(f"result:{source}")))
                ctx = ctx.model_copy(update={"plan_revision": number, "revision_of": source,
                    "revision_reason": transition["reason"], "previous_trial": previous})
            else:
                blocked = store.get(f"proposal_blocked:{ctx.round_id}:{number - 1}")
                if blocked is None:
                    raise ValueError("Historical revised handoff lacks its original context.")
                failures = [store.get(key, {}).get("error") for key in blocked["evidence"]]
                ctx = ctx.model_copy(update={"plan_revision": number,
                    "revision_of": f"proposal-{ctx.round_id}-r{number - 1}",
                    "revision_reason": json.dumps({"blocker": blocked, "errors": failures}, ensure_ascii=False)})
        return ctx

    def _record_trial(self, store, ctx, plan, result):
        observation = self._trial_observation(ctx, plan, result)
        store.set(f"round:{ctx.round_id}:observation", observation.model_dump(mode="json"))

    def _trial_observation(self, ctx, plan, result):
        parent = ctx.champion
        metric = ctx.scenario.metric
        delta = (result.metrics[metric] - parent.metrics[metric]
                 if parent and metric in result.metrics and metric in parent.metrics else None)
        last = result.attempts[-1].evidence if result.attempts else {}
        failure = last.get("failure", {})
        diagnostic = {key: failure[key] for key in ("message", "exit_code", "timed_out", "last_checks", "excerpt")
                      if key in failure}
        if failure.get("handoff"):
            handoff = failure["handoff"]
            diagnostic.update({k: handoff[k] for k in ("termination", "stop_reason", "calls", "step_limit",
                                                       "attempts") if k in handoff})
        if last.get("retry_stop"):
            diagnostic["retry_stop"] = last["retry_stop"]
        if last.get("behavior_checks"):
            diagnostic["behavior"] = [{"name": row["name"], "passed": row["passed"], "summary": row["summary"]}
                                      for row in last["behavior_checks"]]
        if last.get("summary"):
            diagnostic["feasibility"] = last["summary"]
        for key in ("blockers", "required_plan_changes"):
            if key in last:
                diagnostic[key] = last[key]
        return TrialObservation(experiment_id=result.experiment_id, round_id=ctx.round_id,
            protocol_id=result.protocol_id, parent_id=plan.parent_id, hypothesis=plan.proposal.hypothesis,
            change_object=plan.proposal.change_object, status=result.status, code_version=result.code_version,
            stage=result.stage, disposition=result.disposition, evaluated_code_version=result.evaluated_code_version,
            parent_code_version=result.parent_code_version, attempt_count=len(result.attempts),
            changed_files=sorted(last.get("source_changes", {})), diagnostic=diagnostic,
            metrics=result.metrics, metric_delta=delta, error=result.error, analysis=result.analysis,
            evidence=[f"execution_plan:{plan.experiment_id}", f"result:{result.experiment_id}",
                      *[f"execution_attempt:{result.experiment_id}:{a.number}" for a in result.attempts]])

    def import_memory(self, store, source):
        if source.resolve() == self.run_dir:
            raise ValueError("Memory source must be a separate completed run")
        from openrse.store import read_memory
        scenario = self.config.scenario
        _, imported = read_memory(source, scenario.task_id, scenario.protocol_id)
        records = [record.model_dump() | {"memory_id": source.name + ":" + record.memory_id}
                   for record in imported]
        store.apply_memory("import:" + str(source.resolve()), records)
        store.set("imported_memory", {"source": str(source.resolve()), "count": len(records)})

    def _context(self, store, round_id):
        champion = store.get("champion")
        memories = [MemoryRecord.model_validate(m) for m in store.memories()
                    if m.get("status") != "retracted" and m.get("task_id") == self.config.scenario.task_id]
        previous = None
        if int(round_id) > 1:
            prior_round = f"{int(round_id) - 1:03d}"
            previous = store.get(f"round:{prior_round}:observation")
            if previous is None:
                # Pre-observation journals can still supply a verified plan/result pair.
                experiment = store.get(f"round:{prior_round}:active_plan", f"exp-{prior_round}")
                raw, plan = store.get(f"result:{experiment}"), store.get(f"execution_plan:{experiment}")
                original_ctx = store.get(f"round:{prior_round}:context")
                if raw and plan and original_ctx:
                    self._record_trial(store, ResearchContext.model_validate(original_ctx),
                                       ExperimentPlan.model_validate(plan), ExperimentResult.model_validate(raw))
                    previous = store.get(f"round:{prior_round}:observation")
        capabilities = store.get("capabilities", {})
        for update in capabilities.values():
            for path in (update.get("artifacts") or {}).values():
                store.verify_capability_artifact(path)
        return ResearchContext(run_dir=self.run_dir, round_id=round_id, scenario=self.config.scenario,
            champion=ExperimentResult.model_validate(champion) if champion else None,
            previous_trial=TrialObservation.model_validate(previous) if previous else None,
            memories=memories, memory_version=store.get("memory_version", 0),
            capabilities=capabilities)

    def _export(self, store, reason):
        champion_data = store.get("champion")
        if not champion_data:
            raise RuntimeError("No valid baseline/candidate is available for export.")
        champion = ExperimentResult.model_validate(champion_data)
        if source_digest(champion.artifacts.workspace) != champion.code_version:
            raise ValueError("Champion source no longer matches its evaluated snapshot.")
        final = self.run_dir / "final"
        if final.exists():
            self._verify_export()
            published = json.loads((final / "summary.json").read_text(encoding="utf-8"))
            if published["champion"] != champion.experiment_id:
                raise ValueError("Published candidate differs from the selected champion.")
            return published
        destination = Path(tempfile.mkdtemp(prefix=".export-", dir=self.run_dir))
        if not (destination / "source").exists():
            copy_workspace(champion.artifacts.workspace, destination / "source")
        elif source_digest(destination / "source") != champion.code_version:
            raise ValueError("Existing final source does not match the selected candidate.")
        for name, path in champion.artifacts.files.items():
            if file_digest(path) != champion.artifacts.hashes[name]:
                raise ValueError("Champion artifact hash mismatch.")
            target = destination / self._artifact_relative(champion, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        write_json(destination / "candidate.json", champion)
        summary = {"run_dir": str(self.run_dir), "backend": self.config.model.backend,
            "task_id": self.config.scenario.task_id, "stop_reason": reason,
            "champion": champion.experiment_id, "metrics": champion.metrics,
            "memory_version": store.get("memory_version", 0), "budget": store.get("budget")}
        state = store.snapshot()["state"]
        results = [value for key, value in state.items() if key.startswith("result:")]
        formal = [r for r in results if r.get("kind") == "formal"]
        candidates = [r for r in formal if r["experiment_id"] == state.get(
            f"round:{r['round_id']}:active_plan", f"exp-{r['round_id']}")]
        metric, direction = self.config.scenario.metric, self.config.scenario.direction

        def evaluated(result):
            value = result.get("metrics", {}).get(metric)
            return (result.get("status") == "success" and result.get("checks_passed") is True
                    and result.get("protocol_id") == self.config.scenario.protocol_id
                    and not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value))

        planned = 0 if reason == "baseline_only" else self.config.budget.max_rounds
        policy_stop = state.get("policy_stop", {})
        if policy_stop.get("reason") == reason:
            planned = policy_stop["round"]
        summary["round_limit"] = self.config.budget.max_rounds
        counts = {"planned": planned, "recorded": len(candidates),
                  "succeeded": sum(result.get("status") == "success" for result in candidates),
                  "failed": sum(result.get("status") == "failed" for result in candidates),
                  "evaluated": sum(evaluated(result) for result in candidates)}
        baseline = state["result:baseline"]["metrics"][metric]
        delta = champion.metrics[metric] - baseline
        partial = reason in {"evolution_failed", "framework_error"} or any(r.get("analysis_status") == "failed" and not state.get("postprocess:"+r["experiment_id"]) for r in results)
        if self.config.scenario.source_mode == "source":
            partial = partial or counts["evaluated"] < counts["planned"] or any(
                r.get("disposition") == "measured" and r.get("analysis_status") != "complete"
                and not state.get("postprocess:" + r["experiment_id"]) for r in candidates)
        summary.update({"controller_status": "partial" if partial else "completed", "candidate_experiments": counts,
                        "all_candidates_evaluated": counts["evaluated"] == counts["planned"],
                        "research_outcome": ("baseline_only" if reason == "baseline_only" else
                            "all_measured" if counts["evaluated"] == counts["planned"] else
                            "partially_measured" if counts["evaluated"] else "no_measured_candidate"),
                        "formal_plans_started": sum(k.startswith("execution_plan:") and v.get("kind") == "formal"
                                                    for k,v in state.items()),
                        "formal_plans_settled": len(formal),
                        "baseline_comparison": {"metric": metric, "direction": direction,
                            "baseline": baseline, "champion": champion.metrics[metric], "delta": delta,
                            "improved": delta < 0 if direction == "min" else delta > 0}})
        summary["training_commits"] = [
            {"experiment_id": value["identity"]["plan"]["experiment_id"], "training_complete": True,
             "log": value["log"], "formal_evaluated": any(
                 evaluated(result) and result["experiment_id"] == value["identity"]["plan"]["experiment_id"]
                 and result["code_version"] == value["identity"]["candidate"] for result in formal)}
            for key, value in state.items() if key.startswith("training_commit:")
            and value["identity"]["plan"]["kind"] == "formal"]
        if store.get("holdout"):
            summary["holdout"] = store.get("holdout")
        if store.get("continuation"):
            lineage = store.get("continuation")
            summary["continuation"] = {key: lineage[key] for key in (
                "parent_run", "parent_champion", "parent_candidate_sha256", "protocol_id", "baseline_origin")}
        write_json(destination / "summary.json", summary)
        lines = ["# OpenRSE research run", "", f"Backend: {self.config.model.backend}",
                 f"Task: {self.config.scenario.task_id}; adapter={self.config.scenario.adapter}",
                 f"Protocol: {self.config.scenario.protocol_id}",
                 "AutoRSE-derived public validation is not an official hidden-test score.",
                 f"Stop: {reason}", f"Champion: {champion.experiment_id}",
                 f"Measured validation metrics: {champion.metrics}",
                 f"Controller status: {summary['controller_status']} (individual experiments may fail).",
                 f"Candidate evaluations: {counts['evaluated']}/{counts['planned']}; "
                 f"successful: {counts['succeeded']}; failed: {counts['failed']}.",
                 f"Improved baseline: {summary['baseline_comparison']['improved']}",
                 "", "## Experiments", ""]
        for key, value in state.items():
            if key.startswith("result:"):
                lines.append(f"- {value['experiment_id']}: {value['status']}; {value['metrics']}")
        (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        destination.rename(final)
        return summary

    def archived_summary(self, store):
        if store.get("status") not in {"completed", "partial"}:
            return None
        summary = store.get("summary")
        self._verify_export()
        final = self.run_dir / "final"
        if (json.loads((final / "summary.json").read_text(encoding="utf-8")) != summary or
                json.loads((final / "candidate.json").read_text(encoding="utf-8")).get("experiment_id")
                != summary["champion"]):
            raise ValueError("Archived export disagrees with the run journal")
        return summary

    def _verify_export(self):
        directory = self.run_dir / "final"
        candidate = ExperimentResult.model_validate(json.loads((directory / "candidate.json").read_text(encoding="utf-8")))
        if source_digest(directory / "source") != candidate.code_version:
            raise ValueError("Final source hash mismatch; inspect exported candidate.")
        for name, original in candidate.artifacts.files.items():
            exported = directory / self._artifact_relative(candidate, original)
            if file_digest(exported) != candidate.artifacts.hashes[name]:
                raise ValueError("Final artifact hash mismatch; inspect exported candidate.")

    @staticmethod
    def _artifact_relative(candidate: ExperimentResult, path: Path) -> Path:
        root = (candidate.artifacts.workspace.parent / "artifacts").resolve()
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Candidate artifact is outside its artifact directory.")
        relative = resolved.relative_to(root)
        if relative.parts[0] in {"source", "candidate.json", "summary.json", "report.md"}:
            raise ValueError("Candidate artifact collides with an export metadata path.")
        return relative

