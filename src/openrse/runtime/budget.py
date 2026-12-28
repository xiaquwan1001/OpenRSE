"""Durable provider accounting shared by phases, research rounds and subagents."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
from pathlib import Path
import time
from typing import Callable
from uuid import uuid4
from openrse.store import RunStore

call_context = ContextVar("openrse_call_context", default={})
_child_scopes = ContextVar("openrse_child_budget_scopes", default=())


@contextmanager
def child_budget(ledger, key, *, max_calls, reserve_calls=0):
    """Share a durable allowance across delegated agents, repairs and resumed attempts."""
    if ledger is None or max_calls is None:
        yield
        return
    with ledger.child_budget(key, max_calls=max_calls, reserve_calls=reserve_calls):
        yield


def begin_provider(ledger, role):
    return ledger.begin_provider(role) if hasattr(ledger, "begin_provider") else None


def end_provider(ledger, key, cost, tokens=0, status="returned"):
    if key is None:
        ledger.record_call(cost, tokens)
    else:
        ledger.end_provider(key, cost, tokens, status)


class BudgetExceeded(RuntimeError):
    def __init__(self, message, *, scope="task", budget_key=None):
        super().__init__(message)
        self.scope = scope
        self.budget_key = budget_key


def _empty(deadline):
    return {"calls": 0, "known_cost": 0.0, "unknown_cost_calls": 0,
            "tokens": 0, "deadline": deadline}


def _usage(cost, tokens):
    if cost is not None and (not math.isfinite(cost) or cost < 0):
        raise ValueError("Call cost must be nonnegative and finite, or None")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError("Token count must be a nonnegative integer")


@contextmanager
def budget_session(store, config, *, deadline=None):
    """Bind a phase to its original named-task account, or use its own journal."""
    binding_path = store.run_dir / "budget.binding.json"
    binding = json.loads(binding_path.read_text(encoding="utf-8")) if binding_path.is_file() else None
    if binding is None and (store.run_dir / ".acceptance-owner").is_file():
        owner = Path((store.run_dir / ".acceptance-owner").read_text(encoding="utf-8"))
        request_path = owner / "acceptance.request.json"
        request = json.loads(request_path.read_text(encoding="utf-8")) if request_path.is_file() else {}
        if (owner / "budget/state.sqlite").exists() or request.get("budget_contract") == 2:
            raise ValueError("Named task shared budget binding is missing")
    account = None
    try:
        if binding:
            root = Path(binding["root"]).resolve()
            owner = store.run_dir / ".acceptance-owner"
            phase = binding["phase"]
            expected = root if phase == "main" else root.with_name(f"{root.name}-{phase}")
            if (not owner.is_file() or owner.read_text(encoding="utf-8") != str(root)
                    or expected != store.run_dir or not (root / "budget/state.sqlite").is_file()):
                raise ValueError("Shared budget binding differs from the named task owner")
            account = RunStore(root / "budget")
            if account.get("budget_owner") != str(root):
                raise ValueError("Shared budget account belongs to a different task")
        ledger = BudgetLedger(store, max_calls=config.max_calls, max_cost=config.max_cost,
                              max_calls_per_round=config.max_calls_per_round,
                              wall_time_seconds=config.wall_time_seconds,
                              deadline=deadline,
                              budget_store=account, phase=binding["phase"] if binding else "main",
                              cancel_path=Path(binding["root"]) / "cancel.requested" if binding else None)
        yield ledger
    finally:
        if account is not None:
            account.close()


class BudgetLedger:
    def __init__(self, store: RunStore, max_calls: int = 2000, max_cost: float | None = None,
                 wall_time_seconds: float = 7200, deadline: float | None = None, *,
                 max_calls_per_round: int | None = 1000, budget_store: RunStore | None = None,
                 phase: str = "main", cancel_path: Path | None = None,
                 clock: Callable[[], float] = time.time):
        if max_calls <= 0 or wall_time_seconds <= 0 or (max_calls_per_round is not None and max_calls_per_round <= 0):
            raise ValueError("Call and wall-time limits must be positive")
        _usage(max_cost, 0)
        if max_cost == 0:
            raise ValueError("Cost limit must be positive")
        self.store, self.account, self.clock = store, budget_store or store, clock
        self.phase = phase
        self.cancel_path = cancel_path or store.run_dir / "cancel.requested"
        self.max_calls, self.max_cost, self.max_calls_per_round = max_calls, max_cost, max_calls_per_round
        limits = {"max_calls": max_calls, "max_cost": max_cost, "max_calls_per_round": max_calls_per_round}
        with self._transaction():
            saved_limits = self.account.get("budget_limits")
            if saved_limits is not None and saved_limits != limits:
                raise ValueError("Budget limits differ from the original task authorization")
            existing = self.account.get("budget")
            if existing is None:
                end = deadline if deadline is not None else clock() + wall_time_seconds
                if not math.isfinite(end):
                    raise ValueError("Deadline must be finite")
                self.account._set("budget", _empty(end))
            elif deadline is not None and deadline < existing["deadline"]:
                self.account._set("budget", existing | {"deadline": deadline})
            self.account._set("budget_limits", limits)
        self._sync_local(all_calls=True)

    @contextmanager
    def _transaction(self):
        # Reserve total and round quota in one write transaction, including cross-phase callers.
        self.account.connection.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.account.connection.commit()
        except BaseException:
            self.account.connection.rollback()
            raise

    def snapshot(self):
        return self.account.get("budget")

    def _round(self):
        value = call_context.get().get("round")
        return str(value) if value is not None and str(value) != "000" else None

    def _scope_keys(self):
        owner = str(self.account.path.resolve())
        return [key for account, key in _child_scopes.get() if account == owner]

    def active_budget_key(self):
        keys = self._scope_keys()
        return keys[-1] if keys else None

    @contextmanager
    def child_budget(self, key, *, max_calls, reserve_calls=0):
        """Freeze a cumulative sub-budget and preserve the rest for later workflow work."""
        if not isinstance(key, str) or not key or max_calls <= 0 or reserve_calls < 0:
            raise ValueError("Child budgets require a name, positive calls and nonnegative reserve")
        name = f"budget_scope:{self.phase}:{self._round() or '000'}:{key}"
        with self._transaction():
            saved = self.account.get(name)
            if saved is None:
                self._check(self._round())
                allocated = min(max_calls, max(0, self.remaining_calls() - reserve_calls))
                saved = _empty(self.snapshot()["deadline"]) | {
                    "max_calls": allocated, "requested_max_calls": max_calls, "reserve_calls": reserve_calls}
                self.account._set(name, saved)
            elif (saved["requested_max_calls"], saved["reserve_calls"]) != (max_calls, reserve_calls):
                raise ValueError("Child budget limits differ from their original allocation")
        token = _child_scopes.set((*_child_scopes.get(), (str(self.account.path.resolve()), name)))
        try:
            yield
        finally:
            _child_scopes.reset(token)
            self._sync_local()

    def _keys(self, round_id, scope_keys=None):
        keys = ["budget", "budget_phase:" + self.phase]
        if round_id is not None:
            keys.append(f"budget_round:{self.phase}:{round_id}")
        return keys + list(dict.fromkeys(self._scope_keys() if scope_keys is None else scope_keys))

    def _state(self, key):
        return self.account.get(key, _empty(self.snapshot()["deadline"]))

    def _check(self, round_id):
        if self.cancel_path.exists() or (self.store.run_dir / "cancel.requested").exists():
            raise BudgetExceeded("Run cancellation requested", scope="cancelled")
        state = self.snapshot()
        if self.clock() >= state["deadline"]:
            raise BudgetExceeded("Run wall-time budget exhausted", scope="deadline")
        if state["calls"] >= self.max_calls:
            raise BudgetExceeded("Model call budget exhausted", scope="task_calls")
        if self.max_cost is not None and state["known_cost"] >= self.max_cost:
            raise BudgetExceeded("Known model cost reached the run budget", scope="known_cost")
        if round_id is not None and self.max_calls_per_round is not None:
            used = self._state(f"budget_round:{self.phase}:{round_id}")["calls"]
            if used >= self.max_calls_per_round:
                raise BudgetExceeded(f"Research round {self.phase}/{round_id} call budget exhausted", scope="round_calls")
        for key in self._scope_keys():
            state = self.account.get(key)
            if state["calls"] >= state["max_calls"]:
                raise BudgetExceeded(f"Cumulative child model call budget exhausted: {key}",
                                     scope="sub_budget", budget_key=key)

    def check(self):
        self._check(self._round())

    def _sync_local(self, key=None, *, all_calls=False):
        if self.account is self.store:
            return
        state = self._state("budget_phase:" + self.phase) | {"deadline": self.snapshot()["deadline"]}
        self.store.set("budget", state)
        self.store.set("budget_account", {"path": str(self.account.path), "phase": self.phase,
                                         "limits": self.account.get("budget_limits")})
        records = [self.account.get("call:" + key)] if key else []
        if all_calls:
            records = [json.loads(row[0]) for row in self.account.connection.execute(
                "SELECT value FROM state WHERE key LIKE 'call:%'")]
        for item in records:
            if item and item.get("phase") == self.phase:
                self.store.set("call:" + item["call_id"], item)
        for row in self.account.connection.execute("SELECT key,value FROM state WHERE key LIKE 'budget_round:%'"):
            if row[0].startswith(f"budget_round:{self.phase}:"):
                self.store.set(row[0], json.loads(row[1]))
        for row in self.account.connection.execute("SELECT key,value FROM state WHERE key LIKE 'budget_scope:%'"):
            if row[0].startswith(f"budget_scope:{self.phase}:"):
                self.store.set(row[0], json.loads(row[1]))

    def record_call(self, cost: float | None, tokens: int = 0):
        """Canned calls retain accounting without claiming a real provider request."""
        _usage(cost, tokens)
        round_id = self._round()
        with self._transaction():
            self._check(round_id)
            for name in self._keys(round_id):
                state = self._state(name)
                state["calls"] += 1
                state["tokens"] += tokens
                state["known_cost"] += cost or 0
                state["unknown_cost_calls"] += int(cost is None)
                self.account._set(name, state)
        self._sync_local()

    def begin_provider(self, role):
        key, round_id = uuid4().hex, self._round()
        with self._transaction():
            self._check(round_id)
            for name in self._keys(round_id):
                state = self._state(name)
                state["calls"] += 1
                state["unknown_cost_calls"] += 1
                self.account._set(name, state)
            self.account._set("call:" + key, {**call_context.get(), "call_id": key, "phase": self.phase,
                "budget_round": round_id, "budget_scopes": self._scope_keys(),
                "role": role, "status": "unknown", "started": self.clock()})
        try:
            self._sync_local(key)
        except BaseException:
            # The attempt is already committed in the shared account. Mark it
            # settled-unknown so callers do not see a permanent in-flight call
            # whose key was lost by the local sync failure.
            try:
                with self._transaction():
                    item = self.account.get("call:" + key)
                    if item and item.get("status") == "unknown":
                        self.account._set("call:" + key, item | {
                            "status": "provider_error", "cost": None, "tokens": 0,
                            "seconds": self.clock() - item["started"], "settlement_error": True})
            except Exception:
                pass
            raise
        return key

    def end_provider(self, key, cost, tokens=0, status="returned"):
        _usage(cost, tokens)
        if status not in {"returned", "provider_error"}:
            raise ValueError("Provider settlement requires a final response status")
        with self._transaction():
            item = self.account.get("call:" + key)
            if not item or item["status"] != "unknown" or item["phase"] != self.phase:
                raise ValueError("Provider attempt already settled, missing or owned by another phase")
            for name in self._keys(item["budget_round"], item.get("budget_scopes", [])):
                state = self._state(name)
                if cost is not None:
                    state["unknown_cost_calls"] -= 1
                    state["known_cost"] += cost
                state["tokens"] += tokens
                self.account._set(name, state)
            self.account._set("call:" + key, item | {"status": status, "cost": cost, "tokens": tokens,
                                                       "seconds": self.clock() - item["started"]})
        self._sync_local(key)

    def remaining_cost(self):
        state = self.snapshot()
        return None if self.max_cost is None or state["unknown_cost_calls"] else max(0, self.max_cost - state["known_cost"])

    def remaining_seconds(self):
        return max(0.0, self.snapshot()["deadline"] - self.clock())

    def remaining_calls(self, *, include_scopes=True):
        remaining = self.max_calls - self.snapshot()["calls"]
        round_id = self._round()
        if round_id is not None and self.max_calls_per_round is not None:
            remaining = min(remaining, self.max_calls_per_round - self._state(f"budget_round:{self.phase}:{round_id}")["calls"])
        if include_scopes:
            for key in self._scope_keys():
                state = self.account.get(key)
                remaining = min(remaining, state["max_calls"] - state["calls"])
        return max(0, remaining)


FEEDBACK_STEPS: dict[str, tuple[list[str], set[str]]] = {
    "analyze_result": (["effect_analysis", "hypothesis_analysis"], {"hypothesis_analysis"}),
    "select_evidence": (["result_feedback", "process_feedback"], set()),
    "distill_experience": (["reflective_summary"], {"reflective_summary", "reusable_methods"}),
    "apply_update": (["context_memory"], set()),
}


def register_feedback_method(step: str, method_id: str) -> None:
    if step not in FEEDBACK_STEPS:
        raise ValueError(f"Feedback budget group applies only to post-evaluation steps, got: {step}")
    FEEDBACK_STEPS[step][1].add(method_id)


def is_feedback_method(step: str, method_id: str) -> bool:
    return method_id in FEEDBACK_STEPS.get(step, ([], set()))[1] or (
        step == "analyze_result" and method_id == "segment_diagnostics"
    )


def completion_groups(config, request, *, purpose="implementation", kind=None):
    """Only the remaining selected checks and LLM feedback need a reserve."""
    plan = getattr(request, "plan", None)
    if getattr(plan, "kind", None) == "baseline":
        return []
    if (plan is None or not hasattr(plan, "details")) and purpose not in {"feedback", "screening"}:
        return []
    groups = []
    kinds = {o.kind for o in plan.details.observations if o.required} if plan is not None and hasattr(plan, "details") else set()
    if config.methods.implement_and_check == "intent_verification":
        kinds.add("intent")
    if config.methods.run_training == "mechanism_verification":
        kinds.add("mechanism")
    if purpose != "feedback":
        for stage in ("intent", "mechanism"):
            if stage in kinds and (purpose != "check" or kind == "intent" and stage == "mechanism"):
                groups.append(stage)
    remaining_feedback = []
    for step, (defaults, names) in FEEDBACK_STEPS.items():
        if not names:
            continue
        selected = getattr(config.methods, step)
        selected = [selected] if isinstance(selected, str) else selected
        expanded = [item for value in selected for item in (defaults if value == "default" else [value])]
        remaining_feedback.extend(f"{step}.{value}" for value in expanded if value in names)
    if purpose == "feedback":
        current = call_context.get()
        item = f"{current.get('step')}.{current.get('instance')}"
        remaining_feedback = remaining_feedback[remaining_feedback.index(item) + 1:] if item in remaining_feedback else []
    groups.extend(remaining_feedback)
    return groups


def agent_limits(config, ledger, *, analyze=False, retry=False, needs_implementation=True,
                 pending_groups=(), purpose="research", call_cap=None, time_cap=None):
    """The same effective limits apply to reasoning and coding harnesses."""
    steps, timeout = config.agent_step_limit, config.agent_timeout
    if call_cap is not None:
        steps = min(steps, call_cap)
    if time_cap is not None:
        timeout = min(timeout, time_cap)
    if ledger is not None:
        ledger.check()
        available = (ledger.remaining_calls(include_scopes=False) if isinstance(ledger, BudgetLedger)
                     else ledger.remaining_calls())
        minimum = min(steps, config.budget.min_agent_calls)
        completion_minimum = min(config.agent_step_limit, config.budget.min_agent_calls)
        reserved = (min(available, max(len(pending_groups) * completion_minimum,
                    math.ceil(available * config.budget.completion_reserve_ratio)))
                    if pending_groups and config.budget.completion_reserve_ratio else 0)
        available -= reserved
        available = min(available, ledger.remaining_calls())
        if analyze:
            reserve = completion_minimum if needs_implementation else 0
            if available <= reserve:
                local_key = ledger.active_budget_key() if isinstance(ledger, BudgetLedger) else None
                raise BudgetExceeded("Insufficient model calls for repository analysis and implementation",
                                     scope="sub_budget" if local_key else "completion_reserve", budget_key=local_key)
            available = available - reserve if retry or not needs_implementation else max(1, (available - 1) // 2)
        if available < minimum:
            diagnostic = {"purpose": purpose, "available_calls": available, "minimum_calls": minimum,
                          "reserved_calls": reserved, "pending_groups": list(pending_groups), **call_context.get()}
            if hasattr(ledger, "store"):
                ledger.store.add_event("agent_start_blocked", diagnostic)
            local_key = ledger.active_budget_key() if isinstance(ledger, BudgetLedger) else None
            raise BudgetExceeded("Insufficient calls to start an agent while preserving required completion work",
                                 scope="sub_budget" if local_key else "completion_reserve" if reserved else "minimum_agent_calls",
                                 budget_key=local_key)
        steps = min(steps, available)
        timeout = min(timeout, max(1, int(ledger.remaining_seconds())))
        if hasattr(ledger, "store"):
            ledger.store.add_event("agent_allocation", {**call_context.get(), "purpose": purpose,
                "step_limit": steps, "reserved_calls": reserved, "pending_groups": list(pending_groups)})
    return {"step_limit": steps, "timeout_seconds": timeout}
