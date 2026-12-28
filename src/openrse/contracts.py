"""Workflow data. Persist references and measured values, never API credentials."""

from pathlib import Path, PurePosixPath, PureWindowsPath
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Any, Literal


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ModelConfig(Contract):
    backend: Literal["litellm"] = "litellm"
    model_name: str = ""
    api_key_env: str = "OPENRSE_API_KEY"
    api_base_env: str = "OPENRSE_API_BASE"
    max_tokens: int = Field(default=4096, gt=0)
    temperature: float | None = 0.2
    timeout_seconds: float = Field(default=60, gt=0)


class BudgetConfig(Contract):
    max_rounds: int = Field(default=2, ge=1)
    max_calls: int = Field(default=2000, ge=1)
    max_calls_per_round: int | None = Field(default=1000, ge=1)
    min_agent_calls: int = Field(default=8, ge=1)
    completion_reserve_ratio: float = Field(default=0.2, ge=0, lt=1)
    probe_max_calls: int | None = Field(default=240, ge=1)
    observation_max_calls: int | None = Field(default=24, ge=1)
    formal_reserve_calls: int = Field(default=200, ge=0)
    max_cost: float | None = Field(default=10, gt=0)
    wall_time_seconds: float = Field(default=7200, gt=0)


class BehaviorCheck(Contract):
    """Researcher-owned independent observer, pinned before candidate implementation."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    script: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    required: bool = True
    gpu: bool = False
    timeout_seconds: int = Field(default=120, gt=0)


class SourceIntervention(Contract):
    """An enumerable research hypothesis; the coding agent chooses the implementation."""

    intervention_id: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    change_object: str = Field(min_length=1)
    verification: str = Field(min_length=1)


class ExecutionSpec(Contract):
    """Execution requirements, not an enumeration of permitted research ideas."""

    max_optimizer_steps: int | None = Field(default=None, gt=0)
    max_epochs: int | None = Field(default=None, gt=0)
    training_user_limit: int | None = Field(default=None, gt=0)
    max_evaluation_users: int | None = Field(default=None, gt=0)
    timeout_seconds: int | None = Field(default=None, gt=0)
    initialization: Literal["fresh", "pretrained"] | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    entrypoint: str | None = None

    @field_validator("entrypoint")
    @classmethod
    def candidate_entrypoint(cls, value):
        if value is not None:
            value = value.replace("\\", "/")
            if not value or PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive or ".." in value.split("/") or ":" in value:
                raise ValueError("Execution entrypoint must be a candidate-relative path")
            # Keep this contract aligned with source_digest()/copy_workspace().
            # Excluded directories are not part of the measured source identity
            # and cannot be reproduced from the final export.
            from openrse.runtime.workspace import EXCLUDED_DIRECTORIES
            if any(part in EXCLUDED_DIRECTORIES for part in PurePosixPath(value).parts):
                raise ValueError("Execution entrypoint must be part of the exported candidate source")
        return value


class ObservationSpec(Contract):
    """Freeze the research question and criterion; resolve code in execution."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    kind: Literal["intent", "mechanism", "segments"]
    question: str = Field(min_length=1)
    criterion: str = Field(min_length=1)
    required: bool = Field(default=True, description="Requires an observation receipt, not a successful research outcome. Execution validity and researcher-owned constraints are enforced separately.")
    capability: str | None = None
    inputs: list[str] = Field(default_factory=list)
    comparison: Literal["invariance", "change", "measurement"] | None = None
    parent_behavior: str = ""
    candidate_behavior: str = ""


class ScenarioSpec(Contract):
    task_id: str
    goal: str = ""
    adapter: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    repository: Path
    source_mode: Literal["legacy", "source"] = "legacy"
    executor: Literal["local", "docker"] = "local"

    training_mode: Literal["task_default", "fixed_checkpoint", "retrain"] = "task_default"
    editable_paths: list[str] = Field(default_factory=list)
    interventions: list[SourceIntervention] = Field(default_factory=list)
    behavior_checks: list[BehaviorCheck] = Field(default_factory=list)
    task_manifest: Path | None = None
    python: str = ""
    metric: str = "mse"
    direction: Literal["min", "max"] = "min"
    protocol_id: str
    device: str | None = None
    seed: int = 2024
    constraints: list[str] = Field(default_factory=list)
    knowledge_paths: list[Path] = Field(default_factory=list)
    command_timeout: int = Field(default=60, gt=0)
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)
    probe_execution: ExecutionSpec = Field(default_factory=ExecutionSpec)

    @property
    def docker_source(self) -> bool:
        return self.source_mode == "source" and self.executor == "docker"

    @field_validator("editable_paths")
    @classmethod
    def relative_source_paths(cls, paths: list[str]) -> list[str]:
        normalized = []
        for value in paths:
            name = value.replace("\\", "/")
            if (not name or name.startswith("/") or PureWindowsPath(name).drive
                    or ".." in name.split("/") or ":" in name or "\x00" in name):
                raise ValueError("Editable paths must be relative to the candidate source")
            normalized.append(str(PurePosixPath(name)))
        return list(dict.fromkeys(normalized))

    @field_validator("interventions")
    @classmethod
    def unique_interventions(cls, values: list[SourceIntervention]) -> list[SourceIntervention]:
        if len({v.intervention_id for v in values}) != len(values):
            raise ValueError("Research intervention IDs must be unique")
        return values

    @field_validator("behavior_checks")
    @classmethod
    def unique_checks(cls, values: list[BehaviorCheck]) -> list[BehaviorCheck]:
        if len({v.name for v in values}) != len(values):
            raise ValueError("Behavior check names must be unique")
        return values


class MethodsConfig(Contract):
    """Select independent instances; lists explicitly compose supported steps."""

    resolve_scope: str = "default"
    retrieve_knowledge: str | list[str] = "default"
    generate_proposals: str = "default"
    select_proposal: str = "default"
    build_plan: str = "default"
    analyze_repository: str = "default"
    implement_and_check: str = "default"
    run_training: str = "default"
    evaluate: str = "default"
    analyze_result: str | list[str] = "default"
    select_evidence: str | list[str] = "default"
    distill_experience: str | list[str] = "default"
    apply_update: str | list[str] = "default"


class TaskPrior(Contract):
    label: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    methods: dict[str, str | list[str]] = Field(default_factory=dict)
    rounds: int = Field(default=1, ge=1)

    @field_validator("label")
    @classmethod
    def distinct_from_main(cls, label):
        if label == "main":
            raise ValueError("The prior stage requires its own label")
        return label


class TaskAcceptanceConfig(Contract):
    assigned: list[str]
    prior: TaskPrior | None = None

    @field_validator("assigned")
    @classmethod
    def distinct_instances(cls, methods):
        if len(set(methods)) != len(methods):
            raise ValueError("Duplicate assigned method")
        return methods


class AppConfig(Contract):
    scenario: ScenarioSpec
    model: ModelConfig = Field(default_factory=ModelConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    harnesses: dict[str, str] = Field(default_factory=dict)
    methods: MethodsConfig = Field(default_factory=MethodsConfig)
    search_policy: str = "default"
    round_failure_policy: Literal["stop", "continue"] = "stop"
    method_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    acceptance: TaskAcceptanceConfig | None = None
    run_root: Path = Path("runs")
    prepare_root: Path | None = None
    research_checkpoint: Path | None = None
    policy_observations: Path | None = None
    memory_source: Path | None = None
    proposal_count: int = Field(default=3, ge=1, le=10)
    agent_step_limit: int = Field(default=80, ge=1)
    agent_timeout: int = Field(default=1200, gt=0)
    max_execution_attempts: int = Field(default=3, ge=1, le=20)
    probe_selection: Literal["hypothesis", "implementation"] = "implementation"

    @model_validator(mode="before")
    @classmethod
    def read_historical_config(cls, value):
        if isinstance(value, dict):
            value = dict(value)
            # Old run snapshots contain this retired setting. Only attempt retries are configurable.
            value.pop("max_plan_revisions", None)
            scenario = value.get("scenario", {})
            mode = scenario.get("source_mode", "legacy") if isinstance(scenario, dict) else scenario.source_mode
            # Legacy action tasks have no measured source workspace to hand off.
            if mode != "source":
                value.setdefault("probe_selection", "hypothesis")
        return value


class ProposalSpec(Contract):
    proposal_id: str
    intervention_id: str | None = None
    hypothesis: str
    change_object: str
    evidence: list[str] = Field(default_factory=list)
    action: dict[str, Any] = Field(default_factory=dict)
    expected_impact: str
    verification: str


class ProposalBatch(Contract):
    proposals: list[ProposalSpec] = Field(min_length=1)


class Selection(Contract):
    proposal_id: str
    rationale: str
    probe_experiment_id: str | None = None
    probe_code_version: str | None = None
    probe_evidence: dict[str, Any] = Field(default_factory=dict)


class ParentRankingControl(Contract):
    """Neutral inference settings under which the plan requires exact parent rankings."""

    parameters: dict[str, bool | int | float | str] = Field(min_length=1)
    user_count: int = Field(gt=0)
    min_changed_users: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def bounded_change(self):
        if self.min_changed_users is not None and self.min_changed_users > self.user_count:
            raise ValueError("min_changed_users exceeds the controlled user_count")
        return self


class PlanDetails(Contract):
    implementation_task: str
    changes: dict[str, Any] = Field(default_factory=dict)
    checks: list[str] = Field(default_factory=list)
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec)
    observations: list[ObservationSpec] = Field(default_factory=list)
    parent_ranking_control: ParentRankingControl | None = Field(
        default=None,
        description="For a task advertising parent ranking control, supply neutral parameter overrides "
                    "and the number of users whose ordered recommendations must exactly match the parent.",
    )


class ExperimentPlan(Contract):
    experiment_id: str
    round_id: str
    proposal: ProposalSpec
    parent_id: str | None = None
    kind: Literal["baseline", "formal", "probe"] = "formal"
    protocol_id: str
    details: PlanDetails
    constraints: list[str] = Field(default_factory=list)
    revises: str | None = None
    probe_experiment_id: str | None = None
    probe_code_version: str | None = None


class ArtifactBundle(Contract):
    workspace: Path
    files: dict[str, Path] = Field(default_factory=dict)
    hashes: dict[str, str] = Field(default_factory=dict)


class ResultAnalysis(Contract):
    summary: str
    hypothesis_verdict: Literal["supported", "unsupported", "inconclusive"] = "inconclusive"
    feedback: list["ResearchFeedback"] = Field(default_factory=list)


class ResearchFeedback(Contract):
    kind: str
    summary: str
    evidence: list[str] = Field(default_factory=list)
    values: dict[str, Any] = Field(default_factory=dict)


class ExecutionAttempt(Contract):
    number: int = Field(ge=1)
    stage: str
    outcome: str
    code_version: str
    workspace: Path
    evidence: dict[str, Any] = Field(default_factory=dict)


class ExperimentResult(Contract):
    disposition: Literal["measured", "failed", "infeasible", "revise_plan", "framework_error", "budget_exhausted", "cancelled"] | None = None
    stage: str | None = None
    parent_code_version: str = ""
    evaluated_code_version: str = ""
    attempts: list[ExecutionAttempt] = Field(default_factory=list)
    experiment_id: str
    round_id: str
    kind: Literal["baseline", "formal", "probe"]
    status: Literal["success", "failed"]
    protocol_id: str
    checks_passed: bool = False
    metrics: dict[str, float] = Field(default_factory=dict)
    artifacts: ArtifactBundle
    code_version: str = ""
    analysis_status: Literal["complete", "failed", "unavailable"] = "unavailable"
    analysis: ResultAnalysis | None = None
    error: str | None = None


class MemoryDraft(Contract):
    fact: str
    interpretation: str
    recommendation: str
    conditions: str


class MemoryRecord(MemoryDraft):
    memory_id: str
    source_experiment: str
    task_id: str
    evidence: list[str]
    status: Literal["tentative", "supported", "retracted"] = "tentative"


class EvolutionUpdate(Contract):
    update_id: str
    source_experiment: str
    before_version: int
    after_version: int
    memory_ids: list[str]
    updates: list["CapabilityUpdate"] = Field(default_factory=list)


class TrialObservation(Contract):
    experiment_id: str
    round_id: str
    protocol_id: str
    parent_id: str | None
    hypothesis: str
    change_object: str
    status: str
    stage: str | None = None
    disposition: str | None = None
    code_version: str
    evaluated_code_version: str = ""
    parent_code_version: str = ""
    attempt_count: int = Field(default=0, ge=0)
    changed_files: list[str] = Field(default_factory=list)
    diagnostic: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float]
    metric_delta: float | None = None
    error: str | None = None
    analysis: ResultAnalysis | None = None
    evidence: list[str]


class ResearchContext(Contract):
    run_dir: Path
    round_id: str
    scenario: ScenarioSpec
    champion: ExperimentResult | None = None
    previous_trial: TrialObservation | None = None
    plan_revision: int = Field(default=0, ge=0)
    revision_of: str | None = None
    revision_reason: str | None = None
    memories: list[MemoryRecord] = Field(default_factory=list)
    memory_version: int = 0
    capabilities: dict[str, "CapabilityUpdate"] = Field(default_factory=dict)


class ReasoningHandoff(Contract):
    """Method-owned limits and evidence for exploration followed by typed submission."""
    name: str
    evidence: dict[str, Any]
    exploration_calls: int = Field(ge=0)
    submission_calls: int = Field(ge=1)
    phase_seconds: int = Field(gt=0)
    tool_name: str
    instructions: str
    inspection: str
    summary_field: str


class AgentTask(Contract):
    isolated: bool = False
    task_id: str
    role: Literal["repo_analyzer", "implementer", "reasoner"]
    response_type: Any = Field(default=None, exclude=True)
    goal: str
    workspace: Path
    output_dir: Path
    context: dict[str, Any] = Field(default_factory=dict)
    handoff: ReasoningHandoff | None = Field(default=None, exclude=True)
    step_limit: int = Field(default=80, ge=1)
    timeout_seconds: int = Field(default=1200, gt=0)
    cost_limit: float | None = Field(default=None, gt=0)


class AgentTaskResult(Contract):
    task_id: str
    status: Literal["success", "failed"]
    summary: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    trajectory: Path | None = None
    error: str | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class CommandSpec(Contract):
    argv: list[str] = Field(min_length=1)
    cwd: Path
    timeout_seconds: int = Field(default=60, gt=0)


class ScopeSpec(Contract):
    task_id: str
    constraints: list[str] = Field(default_factory=list)
    exploration_mode: Literal["open", "constrained"] = "constrained"


class KnowledgeSource(Contract):
    source: str
    sha256: str = ""
    excerpt: str
    conditions: str = ""


class KnowledgeBundle(Contract):
    sources: list[KnowledgeSource] = Field(default_factory=list)
    memories: list[MemoryRecord] = Field(default_factory=list)
    diagnostics: list[ResearchFeedback] = Field(default_factory=list)


class ImplementationResult(Contract):
    checks_passed: bool
    check_log: str = ""
    code_version: str = ""
    attempts: int = Field(default=1, ge=1)
    intent_checks: list[ResearchFeedback] = Field(default_factory=list)


class TrainingResult(Contract):
    log: str
    mechanism_checks: list[ResearchFeedback] = Field(default_factory=list)


class EvidenceBundle(Contract):
    result: ExperimentResult
    result_feedback: list[ResearchFeedback] = Field(default_factory=list)
    process: list[ResearchFeedback] = Field(default_factory=list)


class ResearchInsight(Contract):
    """Extensible fact/reflection/reusable-method output, with provenance."""

    kind: str
    content: dict[str, Any]
    evidence: list[str] = Field(default_factory=list)
    conditions: str = ""


class DistilledExperience(Contract):
    memories: list[MemoryDraft] = Field(default_factory=list)
    insights: list[ResearchInsight] = Field(default_factory=list)


class CapabilityUpdate(Contract):
    target: str
    version: str
    artifacts: dict[str, Path] = Field(default_factory=dict)


class UpdateReceipt(Contract):
    after_version: int
    memory_ids: list[str] = Field(default_factory=list)
    updates: list[CapabilityUpdate] = Field(default_factory=list)


def validate_protocol_id(actual, expected, field):
    if not isinstance(actual, str) or not actual.strip():
        raise ValueError(f"{field} requires a nonempty protocol")
    if expected is not None and actual != expected:
        raise ValueError(f"Incompatible {field} protocol mismatch: expected {expected}, found {actual}")
