/**
 * Typed API client — all calls go through the Vite dev proxy (/api → :8000).
 *
 * Why /api prefix + Vite proxy instead of a hardcoded URL?
 * - In development: Vite proxies /api/* to http://localhost:8000/*
 *   so the browser never makes a cross-origin request → no CORS issues.
 * - In production: nginx (or any reverse proxy) handles the same rewrite.
 *   The frontend code never needs to change.
 */

const BASE = '/api'

async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  })
  if (!response.ok) {
    const detail = await response.json().catch(() => ({ detail: response.statusText }))
    throw new Error(detail?.detail ?? `HTTP ${response.status}`)
  }
  return response.json() as Promise<T>
}

// ── Health ────────────────────────────────────────────────────────────────────

import type {
  EvalRunDetail,
  EvalRunSummary,
  HealthResponse,
  QueryResponse,
  RouteExplainResponse,
  ScorecardResponse,
} from './types'

export const api = {
  health(): Promise<HealthResponse> {
    return request('/health')
  },

  // ── Query ───────────────────────────────────────────────────────────────────

  query(
    question: string,
    pipeline: string = 'auto',
    includeContext = false,
  ): Promise<QueryResponse> {
    return request('/query', {
      method: 'POST',
      body: JSON.stringify({ question, pipeline, include_context: includeContext }),
    })
  },

  explainRoute(question: string): Promise<RouteExplainResponse> {
    const params = new URLSearchParams({ question })
    return request(`/query/explain-route?${params}`)
  },

  // ── Eval ────────────────────────────────────────────────────────────────────

  listRuns(): Promise<EvalRunSummary[]> {
    return request('/eval/runs')
  },

  triggerRun(params: {
    run_id?: string
    pipelines?: string[]
    limit?: number
    use_dynamic?: boolean
  }): Promise<EvalRunSummary> {
    return request('/eval/runs', {
      method: 'POST',
      body: JSON.stringify(params),
    })
  },

  getRun(runId: string): Promise<EvalRunDetail> {
    return request(`/eval/runs/${encodeURIComponent(runId)}`)
  },

  getScorecard(runId: string): Promise<ScorecardResponse> {
    return request(`/eval/runs/${encodeURIComponent(runId)}/scorecard`)
  },
}
