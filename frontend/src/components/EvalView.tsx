import { useState, useEffect, useCallback } from 'react'
import { api } from '../api'
import type { EvalRunSummary, ScorecardResponse } from '../types'
import { ScorecardPanel } from './ScorecardPanel'

const ALL_PIPELINES = ['traditional_rag', 'graphrag_local', 'graphrag_global']

export function EvalView() {
  const [runs, setRuns] = useState<EvalRunSummary[]>([])
  const [loadingRuns, setLoadingRuns] = useState(true)
  const [triggeringRun, setTriggeringRun] = useState(false)
  const [triggerError, setTriggerError] = useState<string | null>(null)

  // Run form state
  const [runId, setRunId] = useState('')
  const [limit, setLimit] = useState<number | ''>('')
  const [selectedPipelines, setSelectedPipelines] = useState<string[]>(ALL_PIPELINES)

  // Selected run for scorecard
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [scorecard, setScorecard] = useState<ScorecardResponse | null>(null)
  const [loadingScorecard, setLoadingScorecard] = useState(false)
  const [scorecardError, setScorecardError] = useState<string | null>(null)

  // Fetch run list
  const refreshRuns = useCallback(async () => {
    try {
      const data = await api.listRuns()
      setRuns(data)
    } catch {
      // silently fail — API might be offline
    } finally {
      setLoadingRuns(false)
    }
  }, [])

  useEffect(() => { refreshRuns() }, [refreshRuns])

  // Trigger new run
  const handleTrigger = async () => {
    if (selectedPipelines.length === 0) return
    setTriggeringRun(true)
    setTriggerError(null)
    try {
      const result = await api.triggerRun({
        run_id: runId.trim() || undefined,
        pipelines: selectedPipelines,
        limit: limit !== '' ? Number(limit) : undefined,
      })
      // Add to list immediately (202 — will complete in background)
      setRuns((prev) => [result, ...prev.filter(r => r.run_id !== result.run_id)])
      setRunId('')
    } catch (e: unknown) {
      setTriggerError(e instanceof Error ? e.message : 'Failed to trigger run')
    } finally {
      setTriggeringRun(false)
    }
  }

  // Load scorecard for selected run
  const handleSelectRun = async (id: string) => {
    if (selectedRunId === id) { setSelectedRunId(null); setScorecard(null); return }
    setSelectedRunId(id)
    setScorecard(null)
    setScorecardError(null)
    setLoadingScorecard(true)
    try {
      const data = await api.getScorecard(id)
      setScorecard(data)
    } catch (e: unknown) {
      setScorecardError(e instanceof Error ? e.message : 'Failed to load scorecard')
    } finally {
      setLoadingScorecard(false)
    }
  }

  const togglePipeline = (p: string) => {
    setSelectedPipelines(prev =>
      prev.includes(p) ? prev.filter(x => x !== p) : [...prev, p]
    )
  }

  return (
    <div className="space-y-6">
      {/* Trigger form */}
      <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5">
        <h2 className="text-base font-semibold text-slate-800 mb-4">
          🚀 Trigger evaluation run
        </h2>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-4">
          <div>
            <label className="text-xs font-medium text-slate-600 block mb-1">Run ID (optional)</label>
            <input
              type="text"
              value={runId}
              onChange={e => setRunId(e.target.value)}
              placeholder="e.g. 2026-06-09-baseline"
              className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2
                         focus:outline-none focus:ring-2 focus:ring-slate-400"
            />
          </div>
          <div>
            <label className="text-xs font-medium text-slate-600 block mb-1">
              Question limit (leave blank for all 30)
            </label>
            <input
              type="number"
              value={limit}
              onChange={e => setLimit(e.target.value === '' ? '' : Number(e.target.value))}
              min={1}
              max={30}
              placeholder="30"
              className="w-full text-sm border border-slate-300 rounded-lg px-3 py-2
                         focus:outline-none focus:ring-2 focus:ring-slate-400"
            />
          </div>
          <div>
            <label className="text-xs font-medium text-slate-600 block mb-1">Pipelines</label>
            <div className="flex flex-wrap gap-2">
              {ALL_PIPELINES.map(p => (
                <button
                  key={p}
                  onClick={() => togglePipeline(p)}
                  className={`text-xs px-2 py-1 rounded-full border transition-colors ${
                    selectedPipelines.includes(p)
                      ? 'bg-slate-800 text-white border-slate-800'
                      : 'bg-white text-slate-600 border-slate-300 hover:border-slate-400'
                  }`}
                >
                  {p.replace(/_/g, ' ')}
                </button>
              ))}
            </div>
          </div>
        </div>

        {triggerError && (
          <p className="text-sm text-red-600 mb-3">⚠️ {triggerError}</p>
        )}

        <div className="flex items-center gap-3">
          <button
            onClick={handleTrigger}
            disabled={triggeringRun || selectedPipelines.length === 0}
            className="px-4 py-2 bg-slate-800 text-white text-sm font-semibold rounded-lg
                       hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            {triggeringRun ? 'Submitting…' : 'Run evaluation'}
          </button>
          <button
            onClick={refreshRuns}
            className="px-3 py-2 text-sm text-slate-600 border border-slate-300 rounded-lg
                       hover:bg-slate-50 transition-colors"
          >
            ↻ Refresh
          </button>
          <p className="text-xs text-slate-400">
            Returns 202 immediately. Results appear as they complete (refresh to update).
          </p>
        </div>
      </div>

      {/* Past runs list */}
      <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5">
        <h2 className="text-base font-semibold text-slate-800 mb-4">
          📋 Past runs
          <span className="ml-2 text-sm font-normal text-slate-400">
            (click to view scorecard)
          </span>
        </h2>

        {loadingRuns ? (
          <div className="space-y-2">
            {[1, 2, 3].map(i => (
              <div key={i} className="skeleton h-12 rounded-lg" />
            ))}
          </div>
        ) : runs.length === 0 ? (
          <p className="text-sm text-slate-400 italic">
            No evaluation runs yet. Trigger one above, or run{' '}
            <code className="font-mono bg-slate-100 px-1 rounded">
              python scripts/run_eval.py --dry-run --limit 3
            </code>{' '}
            from the terminal.
          </p>
        ) : (
          <div className="space-y-2">
            {runs.map(run => (
              <div key={run.run_id}>
                <button
                  onClick={() => handleSelectRun(run.run_id)}
                  className={`w-full text-left rounded-lg border p-3 transition-colors ${
                    selectedRunId === run.run_id
                      ? 'bg-slate-800 border-slate-800 text-white'
                      : 'bg-white border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div>
                      <p className={`text-sm font-medium ${selectedRunId === run.run_id ? 'text-white' : 'text-slate-800'}`}>
                        {run.run_id}
                      </p>
                      <p className={`text-xs mt-0.5 ${selectedRunId === run.run_id ? 'text-slate-300' : 'text-slate-400'}`}>
                        {run.timestamp === 'pending' ? '⏳ In progress' : run.timestamp.slice(0, 19).replace('T', ' ')}
                        {' · '}
                        {run.total_results} results
                        {' · '}
                        {run.pipelines.map(p => p.replace('graphrag_', 'gr.')).join(', ')}
                      </p>
                    </div>
                    <span className={`text-xs ${selectedRunId === run.run_id ? 'text-slate-300' : 'text-slate-400'}`}>
                      {selectedRunId === run.run_id ? '▾ open' : '▸ scorecard'}
                    </span>
                  </div>
                </button>

                {/* Inline scorecard */}
                {selectedRunId === run.run_id && (
                  <div className="mt-2 border border-slate-200 rounded-xl p-5 bg-slate-50">
                    {loadingScorecard && (
                      <div className="space-y-2">
                        {[1, 2, 3].map(i => <div key={i} className="skeleton h-6 rounded" />)}
                      </div>
                    )}
                    {scorecardError && (
                      <p className="text-sm text-red-600">
                        ⚠️ {scorecardError}
                        {scorecardError.includes('2 results') && (
                          <span className="block text-xs text-slate-400 mt-1">
                            This run has too few results for a scorecard.
                            Run more questions, or use{' '}
                            <code className="font-mono bg-slate-100 px-1 rounded">--limit 5+</code>.
                          </span>
                        )}
                      </p>
                    )}
                    {scorecard && <ScorecardPanel scorecard={scorecard} />}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
