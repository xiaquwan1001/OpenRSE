export type RunStatus =
  | 'running'
  | 'queued'
  | 'success'
  | 'completed'
  | 'partial'
  | 'failed'
  | 'interrupted'
  | 'stopped'
  | 'pending'
  | 'skipped'
  | string

export interface RunBudget {
  calls?: number
  tokens?: number
  known_cost?: number
  unknown_cost_calls?: number
  max_calls?: number
  max_rounds?: number
  max_calls_per_round?: number
  max_cost?: number | null
  wall_time_seconds?: number
}

export interface RunSummary {
  id: string
  task: string
  goal: string
  adapter?: string
  status: RunStatus
  metric: string
  direction: 'max' | 'min' | string
  protocol?: string
  model: string
  mode: string
  planned_rounds: number
  baseline?: number | null
  champion?: number | null
  budget: RunBudget
  summary: {
    stop_reason?: string
    candidate_experiments?: {
      evaluated?: number
      planned?: number
    }
    [key: string]: unknown
  }
  updated_at: number
}

export interface PhaseSpec {
  label: string
  nodes: [string, string][]
}

export interface TrendPoint {
  id: string
  round: number
  status: RunStatus
  metrics: Record<string, number | undefined>
  kind: 'baseline' | 'formal' | 'probe' | string
}

export interface TimingInfo {
  started_at?: number | null
  ended_at?: number | null
  step?: {
    round_id: string | number
    name: string
    started_at: number
  } | null
  training?: {
    completed_epochs: number
    max_epochs?: number | null
    eta_seconds?: number | null
  } | null
}

export interface WorkflowEvent {
  timestamp?: number
  kind?: string
  details?: {
    round_id?: string
    step?: string
    status?: string
    details?: Record<string, unknown>
    [key: string]: unknown
  }
  [key: string]: unknown
}

export interface WorkflowSnapshot {
  run: RunSummary
  timing: TimingInfo
  rounds: number[]
  number: number
  phases: PhaseSpec[]
  statuses: Record<string, RunStatus>
  trends: TrendPoint[]
  detail: {
    node: string
    label: string
    input: unknown
    output: unknown
    checkpoint: unknown
    events: WorkflowEvent[]
  }
  context: Record<string, unknown>
  result: Record<string, unknown>
  links: string[]
  timeline: WorkflowEvent[]
}

export interface MethodCatalogItem {
  step: string
  method_id: string
  kind: 'atomic' | 'composite' | string
  status: 'implemented' | 'planned' | string
  description?: string
  components: { method_id: string }[]
  harnesses?: string[]
  default_harness?: string
  adapters_by_protocol: Record<string, string[]>
}

export interface TaskTemplate {
  config: string
  label: string
  model: string
  backend: string
  rounds: number
  calls: number
  problem: string | null
  ready: boolean
  prepare_on_run: boolean
  protocol?: string
  constraints?: unknown
  metric: string
  adapter: string
  defaults: {
    goal: string
    executor: string
    methods: Record<string, string | string[]>
    harnesses: Record<string, string>
    prior_methods?: Record<string, string | string[]> | null
    definition: Record<string, unknown>
    research_inputs: Record<string, string | null>
    budget: {
      max_rounds: number
      max_calls: number
      max_calls_per_round: number
      max_cost: number | null
      wall_time_seconds: number
    }
    model: {
      model_name: string
      max_tokens: number
      temperature: number | null
      timeout_seconds: number
    }
    proposal_count: number
    agent_step_limit: number
    agent_timeout: number
    command_timeout: number
  }
}

export interface PreflightResponse {
  ok: boolean
  task: string
  methods: unknown[]
  schedule: {
    assigned_methods: string[]
    phases: { label: string; rounds: number; methods: unknown[] }[]
  }
  budget: Record<string, unknown>
  definition: Record<string, unknown>
}

export interface CompareResponse {
  runs: RunSummary[]
  comparable: boolean
}

export interface ArtifactResponse {
  path: string
  text: string
  partial: boolean
}
