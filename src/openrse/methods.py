"""Independent method instances, explicit composition, and typed step execution."""

from __future__ import annotations
from dataclasses import dataclass, fields, replace
from importlib.resources import files as package_files
from pathlib import Path
from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing import Any, Callable, ClassVar, Generic, Literal, Protocol, TypeVar
import hashlib
import json
from openrse.contracts import AgentTask, AgentTaskResult, AppConfig, CommandSpec, ExperimentPlan, ExperimentResult, MethodsConfig, ResearchContext
from openrse.runtime.budget import FEEDBACK_STEPS, call_context, register_feedback_method
from openrse.runtime.harnesses import HarnessRegistry, capability
from openrse.runtime.jobs import CommandOutcome
from openrse.store import RunStore
from openrse.tasks.base import TaskAdapter
from openrse.tasks.capabilities import catalog_support, method_support, validate_task_selection
from openrse.workflow import step


I = TypeVar("I", contravariant=True)
O = TypeVar("O", covariant=True)
T = TypeVar("T", bound=BaseModel)


class Reasoner(Protocol):
    def complete(self, task: str, payload: dict, response_type: type[T]) -> T: ...


class AgentRunner(Protocol):
    def run(self, request: AgentTask) -> AgentTaskResult: ...


class JobRunner(Protocol):
    def run(self, command: CommandSpec, output_dir: Path) -> CommandOutcome: ...


@dataclass(frozen=True)
class MethodServices:
    config: AppConfig
    store: RunStore
    reasoner: Reasoner
    runner: AgentRunner | None = None
    jobs: JobRunner | None = None
    adapter: TaskAdapter | None = None
    run_experiment: Callable[[ExperimentPlan, ResearchContext], ExperimentResult] | None = None

    registry: MethodRegistry | None = None

    def method_config(self, key: str, model: type[T] | None = None) -> T | dict[str, Any]:
        raw = self.config.method_configs.get(key, {})
        return model.model_validate(raw) if model is not None else dict(raw)


@dataclass(frozen=True)
class RoundDirective:
    ctx: ResearchContext
    proposal_count: int | None = None
    constraints: tuple[str, ...] = ()


class SearchPolicy(Protocol):
    def prepare_round(self, ctx: ResearchContext, round_number: int) -> RoundDirective: ...
    def allow_subexperiment(self, plan: ExperimentPlan, ctx: ResearchContext) -> bool: ...
    def on_no_proposal(self, ctx: ResearchContext, round_number: int) -> ExperimentResult | None: ...
    def settle_trial(self, ctx: ResearchContext, result: ExperimentResult, round_number: int) -> None: ...
    def should_stop(self, round_number: int) -> str | None: ...


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    version: str
    description: str
    factory: Callable[[MethodServices], SearchPolicy] | None = None
    kind: Literal["atomic", "alias"] = "atomic"
    target: str | None = None
    config_type: type[BaseModel] | None = None
    config_key: str | None = None
    validator: Callable[[AppConfig, set[str]], None] | None = None


class StepMethod(Protocol[I, O]):
    def __call__(self, request: I) -> O: ...


class PlannedMethod(Generic[I, O]):
    """A named, typed extension location that cannot claim successful execution."""
    reason = "This research method has not been implemented."

    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: I) -> O:
        raise NotImplementedError(f"{type(self).__name__}: {self.reason}")


@dataclass(frozen=True)
class StepInput:
    # Standard dataclass constructors accept wrong field types. Validate the
    # envelope before it can hit a cache or trigger external work.
    __pydantic_config__: ClassVar[ConfigDict] = ConfigDict(revalidate_instances="always")
    ctx: ResearchContext


@dataclass(frozen=True)
class MethodSpec:
    step: str
    method_id: str
    version: str
    description: str
    factory: Callable[[MethodServices], StepMethod] | None = None
    status: Literal["implemented", "planned"] = "implemented"
    kind: Literal["atomic", "alias", "composite"] = "atomic"
    components: tuple[str, ...] = ()
    capability: Literal["program", "reason", "code"] = "program"
    budget_group: Literal["implementation", "feedback"] | None = None
    config_type: type[BaseModel] | None = None
    config_key: str | None = None
    validator: Callable[[AppConfig, set[str]], None] | None = None


class MethodRegistry:
    def __init__(self):
        self.harnesses = HarnessRegistry()
        self._methods: dict[tuple[str, str], MethodSpec] = {}
        self._combiners: dict[str, Callable] = {}
        self._combiner_versions: dict[str, str] = {}
        self._policies: dict[str, PolicySpec] = {}

    def _add(self, spec: MethodSpec) -> MethodRegistry:
        if spec.step not in MethodsConfig.model_fields:
            raise ValueError(f"Unknown workflow step: {spec.step}")
        if not spec.method_id.strip() or not spec.version.strip():
            raise ValueError("Method IDs and versions must be nonempty.")
        key = spec.step, spec.method_id
        if key in self._methods and self._methods[key].status != "planned":
            raise ValueError(f"Method already registered: {spec.step}/{spec.method_id}")
        self._methods[key] = spec
        if spec.kind == "atomic":
            self.harnesses.register_method(spec.step, spec.method_id, spec.capability,
                                           budget_group=spec.budget_group)
            if spec.budget_group == "feedback":
                register_feedback_method(spec.step, spec.method_id)
        return self

    def register(self, name: str, method_id: str, factory: Callable | None = None, *,
                 version: str = "1", description: str = "",
                 status: Literal["implemented", "planned"] | None = None,
                 capability: Literal["program", "reason", "code"] | None = None,
                 budget_group: Literal["implementation", "feedback"] | None = None,
                 config_type: type[BaseModel] | None = None,
                 config_key: str | None = None,
                 validator: Callable[[AppConfig, set[str]], None] | None = None) -> MethodRegistry:
        from openrse.runtime.harnesses import capability as default_capability
        status = status or ("implemented" if factory is not None else "planned")
        if status not in ("implemented", "planned"):
            raise ValueError("Invalid method implementation status.")
        if status == "implemented" and not callable(factory):
            raise ValueError("Implemented methods require a callable factory.")
        resolved_capability = capability or default_capability(name, method_id)
        if resolved_capability not in ("program", "reason", "code"):
            raise ValueError(f"Invalid method capability: {resolved_capability}")
        resolved_budget_group = budget_group
        if resolved_budget_group is None and resolved_capability == "reason" and name in FEEDBACK_STEPS:
            resolved_budget_group = "feedback"
        if resolved_budget_group not in (None, "implementation", "feedback"):
            raise ValueError(f"Invalid method budget group: {resolved_budget_group}")
        return self._add(MethodSpec(
            name, method_id, version, description, factory, status,
            capability=resolved_capability, budget_group=resolved_budget_group,
            config_type=config_type, config_key=config_key, validator=validator,
        ))

    def register_policy(self, policy_id: str, factory: Callable[[MethodServices], SearchPolicy], *,
                        version: str = "1", description: str = "",
                        config_type: type[BaseModel] | None = None,
                        config_key: str | None = None,
                        validator: Callable[[AppConfig, set[str]], None] | None = None) -> MethodRegistry:
        if not policy_id.strip() or not version.strip() or not callable(factory):
            raise ValueError("Search policies require a nonempty ID, version and callable factory.")
        if policy_id in self._policies:
            raise ValueError(f"Search policy already registered: {policy_id}")
        self._policies[policy_id] = PolicySpec(
            policy_id, version, description, factory, kind="atomic",
            config_type=config_type, config_key=config_key, validator=validator,
        )
        return self

    def register_policy_alias(self, policy_id: str, target: str, *,
                              version: str = "1", description: str = "") -> MethodRegistry:
        if not policy_id.strip() or not target.strip() or not version.strip():
            raise ValueError("Search policy aliases require nonempty IDs and version.")
        if policy_id in self._policies:
            raise ValueError(f"Search policy already registered: {policy_id}")
        self._policies[policy_id] = PolicySpec(policy_id, version, description, kind="alias", target=target)
        return self

    def resolve_policy(self, policy_id: str, ancestors: tuple[str, ...] = ()) -> PolicySpec:
        if policy_id in ancestors:
            raise ValueError(f"Search policy alias cycle: {policy_id}")
        spec = self._policies.get(policy_id)
        if spec is None:
            if policy_id in ("default", "greedy") and not self._policies:
                from openrse.orchestrator import GreedySearchPolicy
                return PolicySpec("greedy", "1", "Default single-parent greedy promotion policy.", GreedySearchPolicy)
            raise ValueError(f"Unknown search policy: {policy_id}")
        if spec.kind == "alias":
            return self.resolve_policy(spec.target, (*ancestors, policy_id))
        return spec

    def bind_policy(self, policy_id: str, services: MethodServices) -> SearchPolicy:
        spec = self.resolve_policy(policy_id)
        return spec.factory(replace(services, registry=self))

    def set_combiner(self, name: str, combine: Callable, *, version: str = "1") -> MethodRegistry:
        """combine(request, typed_outputs) -> the same step output type."""
        if name not in MethodsConfig.model_fields or not callable(combine) or not version.strip():
            raise ValueError("A combiner requires a known step and a callable.")
        self._combiners[name] = combine
        self._combiner_versions[name] = version
        return self

    def register_alias(self, name: str, method_id: str, target: str, *,
                       version: str = "1", description: str = "") -> MethodRegistry:
        self._validate_components((target,))
        return self._add(MethodSpec(name, method_id, version, description,
                                    kind="alias", components=(target,)))

    def register_composite(self, name: str, method_id: str, components: list[str] | tuple[str, ...], *,
                           version: str = "1", description: str = "") -> MethodRegistry:
        self._validate_components(components)
        return self._add(MethodSpec(name, method_id, version, description,
                                    kind="composite", components=tuple(components)))

    @staticmethod
    def _validate_components(components) -> None:
        if not components or any(not isinstance(item, str) or not item.strip() for item in components):
            raise ValueError("Method compositions require nonempty instance IDs.")
        if len(components) != len(set(components)):
            raise ValueError("A method composition contains duplicate instance IDs.")

    def _spec(self, name: str, selection: str | list[str]) -> MethodSpec:
        if isinstance(selection, list):
            self._validate_components(selection)
            return MethodSpec(name, "@selection", "1", "Explicit YAML instance composition.",
                              kind="composite", components=tuple(selection))
        spec = self._methods.get((name, selection))
        if spec is None:
            raise ValueError(f"Unknown method: {name}/{selection}")
        return spec

    def _manifest(self, spec: MethodSpec, ancestors: tuple = ()) -> dict:
        key = spec.step, spec.method_id
        if key in ancestors:
            raise ValueError(f"Method composition contains a cycle: {spec.step}/{spec.method_id}")
        children = [self._manifest(self._spec(spec.step, child), (*ancestors, key))
                    for child in spec.components]
        if spec.kind == "composite" and spec.step not in self._combiners:
            raise ValueError(f"No method combiner registered for step: {spec.step}")
        def leaves(item):
            return ([item["method_id"]] if not item["components"]
                    else [leaf for child in item["components"] for leaf in leaves(child)])
        leaf_ids = [leaf for child in children for leaf in leaves(child)]
        if len(leaf_ids) != len(set(leaf_ids)):
            raise ValueError("A method composition repeats an atomic instance through aliases.")
        status = "planned" if spec.status == "planned" or any(
            child["status"] == "planned" for child in children) else "implemented"
        implementation = None
        if spec.factory is not None:
            definition = spec.factory if hasattr(spec.factory, "__qualname__") else type(spec.factory)
            implementation = f"{definition.__module__}.{definition.__qualname__}"
        return {"step": spec.step, "method_id": spec.method_id, "version": spec.version,
                "status": status, "kind": spec.kind, "description": spec.description,
                "implementation": implementation, "components": children,
                "combiner_version": self._combiner_versions.get(spec.step) if spec.kind == "composite" else None}

    def resolve(self, name: str, selection: str | list[str]) -> MethodSpec:
        spec = self._spec(name, selection)
        manifest = self._manifest(spec)
        if manifest["status"] == "planned":
            def missing(item):
                if item["status"] == "planned" and not item["components"]:
                    return [item["method_id"]]
                return [method_id for child in item["components"] for method_id in missing(child)]
            raise NotImplementedError(f"Method is planned, not implemented: {name}/" + ", ".join(missing(manifest)))
        return spec

    def identity(self, spec: MethodSpec, *, source=False) -> dict:
        def minimal(item):
            identity = {"id": item["method_id"], "version": item["version"] + ("+source.10" if source else "")}
            if item["components"]:
                identity["components"] = [minimal(child) for child in item["components"]]
            if item["combiner_version"] is not None:
                identity["combiner_version"] = item["combiner_version"]
            return identity
        return minimal(self._manifest(spec))

    def bind(self, spec: MethodSpec, services: MethodServices, normalize: Callable) -> StepMethod:
        """Each child is independently constructed and its output type checked."""
        services = replace(services, registry=self)
        if spec.kind == "atomic":
            name = self.harnesses.resolve(spec.step, spec.method_id, services.config.harnesses,
                default="mini_swe" if services.config.model.backend == "litellm" else "direct_llm")
            implementation = None
            if name is not None:
                needed = self.harnesses.method_capability(spec.step, spec.method_id)
                _, factory = self.harnesses.factories[name, needed]
            else:
                implementation = spec.factory(services)
                if not callable(implementation):
                    raise TypeError(f"Method factory must return a callable: {spec.step}/{spec.method_id}")

            def invoke(request):
                identity = {**call_context.get(), "round": request.ctx.round_id, "step": spec.step,
                            "instance": spec.method_id, "harness": name}
                plan = getattr(request, "plan", None) or getattr(request, "result", None)
                if plan is not None:
                    identity["experiment"] = plan.experiment_id
                    identity["kind"] = plan.kind
                elif getattr(request, "kind", None) is not None:
                    identity["kind"] = request.kind
                token = call_context.set(identity)
                try:
                    bound = implementation if name is None else spec.factory(factory(services, request, spec.method_id))
                    result = normalize(bound(request))
                    if request.ctx.scenario.source_mode == "source":
                        # Persist what each leaf actually received and produced. A parent
                        # composition alone cannot prove that a particular leaf ran.
                        packet = {f.name: getattr(request, f.name) for f in fields(request)}
                        def encode(value):
                            if isinstance(value, BaseModel):
                                return value.model_dump(mode="json")
                            if isinstance(value, Path):
                                return str(value)
                            raise TypeError(f"Unsupported method evidence: {type(value).__name__}")
                        raw = json.dumps(packet, default=encode, sort_keys=True, allow_nan=False)
                        inputs = hashlib.sha256(raw.encode()).hexdigest()
                        scope = identity.get("scope", request.ctx.round_id)
                        services.store.put_once("method_input:" + inputs, json.loads(raw))
                        services.store.set(f"method:{scope}:{spec.step}:{spec.method_id}", {
                            **identity, "version": spec.version + "+source.10", "input_sha256": inputs,
                            "output": result.model_dump(mode="json") if isinstance(result, BaseModel) else result})
                    return result
                finally:
                    call_context.reset(token)
            return invoke
        children = [self.bind(self.resolve(spec.step, child), services, normalize) for child in spec.components]
        if spec.kind == "alias":
            return children[0]
        combine = self._combiners[spec.step]
        return lambda request: normalize(combine(request, [child(request) for child in children]))

    def selected(self, config: AppConfig, *, baseline_only=False, checkpoint_from_prior=False) -> list[dict]:
        from openrse.execution.checks import validate_observers
        validate_observers(config.scenario)
        selected = [self._manifest(self.resolve(name, choice)) for name, choice in config.methods.model_dump().items()]
        leaves = set()
        def visit(item):
            if config.scenario.source_mode == "source":
                item["version"] += "+source.10"
            for child in item["components"]:
                visit(child)
            if item["kind"] != "atomic":
                return
            step, method = item["step"], item["method_id"]
            leaves.add(f"{step}.{method}")
            if method in METHOD_PROMPTS:
                item["method_prompt"] = method_prompt(method)["method_prompt"]
            name = self.harnesses.resolve(step, method, config.harnesses,
                default="mini_swe" if config.model.backend == "litellm" else "direct_llm")
            if name:
                needed = self.harnesses.method_capability(step, method)
                item["model_backend"] = config.model.backend
                item["harness"] = {"id": name, "version": self.harnesses.factories[name, needed][0]}
                if name == "mini_swe":
                    import hashlib
                    role = ("reasoner" if needed=="reason" else
                            "repo_analyzer" if step=="analyze_repository" else "implementer")
                    prompt = Path(__file__).parent / "prompts/roles" / (role+".md")
                    item["harness"]["prompt_sha256"] = hashlib.sha256(prompt.read_bytes()).hexdigest()
        for item in selected:
            visit(item)
        if set(config.harnesses) - leaves:
            raise ValueError("Harness override must target a selected atomic method.")
        policy_spec = self.resolve_policy(config.search_policy)
        allowed_config_keys: set[str] = set()
        if policy_spec.config_type is not None:
            key = policy_spec.config_key or policy_spec.policy_id
            allowed_config_keys.add(key)
            policy_spec.config_type.model_validate(config.method_configs.get(key, {}))
        elif policy_spec.config_key:
            allowed_config_keys.add(policy_spec.config_key)
        for leaf in sorted(leaves):
            step_name, method_name = leaf.split(".", 1)
            leaf_spec = self._methods[step_name, method_name]
            if leaf_spec.config_type is not None:
                key = leaf_spec.config_key or leaf_spec.method_id
                allowed_config_keys.update({key, leaf})
                raw_cfg = config.method_configs.get(leaf, config.method_configs.get(key, {}))
                leaf_spec.config_type.model_validate(raw_cfg)
            elif leaf_spec.config_key:
                allowed_config_keys.update({leaf_spec.config_key, leaf})
        unknown_configs = set(config.method_configs) - allowed_config_keys
        if unknown_configs:
            raise ValueError(f"Unrecognized or unselected method_configs keys: {sorted(unknown_configs)}")
        scenario = config.scenario
        if (config.probe_selection == "implementation" and "select_proposal.probe_screening" in leaves
                and scenario.source_mode != "source"):
            raise ValueError("Selecting a measured implementation requires source mode")
        validate_task_selection(config, leaves)
        if policy_spec.validator is not None:
            policy_spec.validator(config, leaves)
        for leaf in sorted(leaves):
            step_name, method_name = leaf.split(".", 1)
            leaf_spec = self._methods[step_name, method_name]
            if leaf_spec.validator is not None:
                leaf_spec.validator(config, leaves)
        if not baseline_only:
            from openrse.config import validate_inputs
            validate_inputs(config, leaves, checkpoint_from_prior=checkpoint_from_prior)
        if "distill_experience.reusable_methods" in leaves and "apply_update.context_memory" not in leaves:
            raise ValueError("Reusable methods require a compatible context_memory consumer")
        if scenario.source_mode != "source" and "select_proposal.probe_screening" in leaves and not leaves.intersection({
                "generate_proposals.explicit_search","generate_proposals.learned_generation"}):
            raise ValueError("probe_screening needs executable action proposals")
        if config.model.backend != "litellm" and "mini_swe" in config.harnesses.values():
            raise ValueError("An explicit mini_swe override requires the litellm backend")
        return selected

    def catalog(self, scenario=None) -> list[dict]:
        def atomic_leaves(manifest):
            if not manifest["components"]:
                yield manifest["step"], manifest["method_id"]
            for child in manifest["components"]:
                yield from atomic_leaves(child)

        entries = []
        for spec in self._methods.values():
            entry = self._manifest(spec)
            leaves = tuple(atomic_leaves(entry))
            support = catalog_support(leaves)
            entry.update(adapters=support["legacy/task_default"], adapters_by_protocol=support,
                         harnesses=self.harnesses.choices(spec.step, spec.method_id) if spec.kind == "atomic" else [],
                         default_harness=self.harnesses.resolve(spec.step, spec.method_id, {})
                         if spec.kind == "atomic" else None)
            if scenario is not None:
                entry["task_supported"] = all(method_support(scenario, *leaf) for leaf in leaves)
            entries.append(entry)
        return entries


def canonical_input_sha256(request) -> str:
    """Stable hash of a step request's semantic fields for checkpoint reuse checks."""
    packet = {field.name: getattr(request, field.name) for field in fields(request)}

    def encode(value):
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Unsupported step input: {type(value).__name__}")

    raw = json.dumps(packet, default=encode, sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class WorkflowStep(Generic[I, O]):
    name: str
    input_type: type[I]
    output_type: Any

    def __init__(self, services: MethodServices, registry: MethodRegistry):
        self.services = services
        self.spec = registry.resolve(self.name, getattr(services.config.methods, self.name))
        self.identity = registry.identity(self.spec, source=services.config.scenario.source_mode == "source")
        if services.config.harnesses:
            overrides = {k:v for k,v in services.config.harnesses.items() if k.startswith(self.name+".")}
            if overrides:
                self.identity = dict(self.identity, harnesses=overrides)
        self.input_adapter = TypeAdapter(self.input_type)
        self.output_adapter = TypeAdapter(self.output_type)
        self.method = registry.bind(self.spec, services, self.output_adapter.validate_python)

    def validate_result(self, request: I, result: O) -> None:
        """Semantic invariants apply to the composed step output before success."""

    def restore_checkpoint(self, request: I, scope_id: str | None) -> None:
        """Recover a committed side effect before looking up the workflow checkpoint."""

    def run(self, request: I, *, scope_id: str | None = None) -> O:
        request = self.input_adapter.validate_python(request, strict=True)
        input_sha256 = canonical_input_sha256(request)
        self.restore_checkpoint(request, scope_id)

        def invoke():
            token = call_context.set({"scope": scope_id or request.ctx.round_id})
            try:
                result = self.method(request)
                self.validate_result(request, result)
                return self.output_adapter.dump_python(result, mode="json")
            finally:
                call_context.reset(token)

        raw = step(self.services.store, request.ctx.round_id, self.name, invoke,
                   method=self.identity, scope_id=scope_id, input_sha256=input_sha256)
        result = self.output_adapter.validate_python(raw)
        self.validate_result(request, result)
        return result


def build_registry() -> MethodRegistry:
    """Assemble independently registered instances from the three workflow modules."""
    from openrse.proposal.methods import register_methods as register_proposal
    from openrse.execution.methods import register_methods as register_execution
    from openrse.evolution.methods import register_methods as register_evolution
    from openrse.orchestrator import GreedySearchPolicy
    registry = MethodRegistry()
    register_proposal(registry)
    register_execution(registry)
    register_evolution(registry)
    registry.register_policy(
        "greedy", GreedySearchPolicy, version="1",
        description="Single-parent greedy hill-climbing with deterministic pre-evolution settlement.",
    )
    registry.register_policy_alias(
        "default", "greedy", version="1",
        description="Use the default greedy search and promotion policy.",
    )
    return registry


METHOD_PROMPTS = frozenset({"model_estimate", "reflective_summary"})

def method_prompt(method_id: str) -> dict:
    """Return packaged instructions and their exact identity for a method call."""
    if method_id not in METHOD_PROMPTS:
        raise ValueError(f"No shared method prompt registered for {method_id}")
    raw = package_files("openrse").joinpath("prompts", "methods", method_id + ".md").read_bytes()
    instructions = raw.decode("utf-8")
    if not instructions.strip():
        raise ValueError(f"Shared method prompt is empty: {method_id}")
    return {"method_instructions": instructions,
            "method_prompt": {"name": method_id, "sha256": hashlib.sha256(raw).hexdigest()}}
