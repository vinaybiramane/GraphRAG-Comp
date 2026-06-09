/** TypeScript types mirroring the FastAPI response schemas exactly. */

export interface Provenance {
  entity_ids: string[]
  relationship_ids: string[]
  chunk_ids: string[]
  community_ids: string[]
}

export interface QueryResponse {
  question: string
  answer: string
  pipeline_used: string
  route: 'local' | 'global'
  latency_ms: number
  tokens_used: number
  provenance: Provenance
  context_chunks: string[]
}

export interface RouteExplainResponse {
  question: string
  route: 'local' | 'global'
  matched_global_patterns: string[]
  matched_local_patterns: string[]
  proper_nouns_found: string[]
  word_count: number
}

export interface EvalRunSummary {
  run_id: string
  timestamp: string
  total_results: number
  pipelines: string[]
}

export interface EvalResultOut {
  result_id: string
  run_id: string
  question_id: string
  question: string
  category: string
  pipeline: string
  answer: string
  faithfulness: number
  relevance: number
  entity_hit_rate: number
  latency_ms: number
  tokens_used: number
  ground_truth: string
}

export interface EvalRunDetail {
  run_id: string
  results: EvalResultOut[]
}

export interface ScorecardResponse {
  run_id: string
  rendered: string
  winner_per_category: Record<string, string>
  overall_faithfulness: Record<string, number>
  overall_relevance: Record<string, number>
  cost_comparison: Record<string, number>
  latency_comparison: Record<string, number>
}

export interface HealthResponse {
  status: string
  version: string
  llm_provider: string
  embedding_provider: string
}

/** UI state for a single pipeline query in flight */
export type PipelineStatus = 'idle' | 'loading' | 'success' | 'error'

export interface PipelineResult {
  status: PipelineStatus
  data?: QueryResponse
  error?: string
}
