import { useState, useCallback, useEffect } from 'react'
import { api } from './api'
import type { PipelineResult } from './types'
import { NavBar } from './components/NavBar'
import { QuestionInput } from './components/QuestionInput'
import { RouteIndicator } from './components/RouteIndicator'
import { AnswerCard } from './components/AnswerCard'
import { EvalView } from './components/EvalView'

// ── Types ─────────────────────────────────────────────────────────────────────

type Tab = 'compare' | 'evaluate'

const PIPELINES = ['traditional_rag', 'graphrag_local', 'graphrag_global'] as const

type PipelinesState = Record<typeof PIPELINES[number], PipelineResult>

const IDLE_STATE: PipelinesState = {
  traditional_rag: { status: 'idle' },
  graphrag_local:  { status: 'idle' },
  graphrag_global: { status: 'idle' },
}

// ── CompareView ───────────────────────────────────────────────────────────────

function CompareView() {
  const [results, setResults] = useState<PipelinesState>(IDLE_STATE)
  const [loading, setLoading] = useState(false)
  const [liveQuestion, setLiveQuestion] = useState('')

  const handleAsk = useCallback(async (question: string) => {
    if (loading) return

    // Set all three to loading immediately
    setLoading(true)
    setResults({
      traditional_rag: { status: 'loading' },
      graphrag_local:  { status: 'loading' },
      graphrag_global: { status: 'loading' },
    })

    // Fire all three queries in parallel — each resolves independently
    const queries = PIPELINES.map(async (pipeline) => {
      try {
        const data = await api.query(question, pipeline, /* includeContext */ true)
        setResults(prev => ({
          ...prev,
          [pipeline]: { status: 'success', data },
        }))
      } catch (e: unknown) {
        setResults(prev => ({
          ...prev,
          [pipeline]: {
            status: 'error',
            error: e instanceof Error ? e.message : 'Pipeline error',
          },
        }))
      }
    })

    // Wait for all to settle before clearing loading
    await Promise.allSettled(queries)
    setLoading(false)
  }, [loading])

  const anyLoading = PIPELINES.some(p => results[p].status === 'loading')

  return (
    <div className="space-y-5">
      {/* Input section */}
      <QuestionInput
        onAsk={handleAsk}
        loading={anyLoading}
        onQuestionChange={setLiveQuestion}
      />

      {/* Live route prediction */}
      {liveQuestion.trim().length >= 3 && (
        <RouteIndicator question={liveQuestion} />
      )}

      {/* Three pipeline answers side by side on wide screens */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {PIPELINES.map((pipeline) => (
          <AnswerCard
            key={pipeline}
            pipelineId={pipeline}
            result={results[pipeline]}
          />
        ))}
      </div>

      {/* Teaching notes — shown only when at least one result is available */}
      {PIPELINES.some(p => results[p].status === 'success') && (
        <div className="rounded-lg bg-amber-50 border border-amber-200 p-4 text-xs text-amber-800 space-y-1">
          <p className="font-semibold">📘 What to notice:</p>
          <ul className="list-disc pl-4 space-y-0.5">
            <li>
              <strong>Traditional RAG</strong>: fast, verbatim passage retrieval. Struggles with
              questions that require joining information across multiple documents.
            </li>
            <li>
              <strong>GraphRAG Local</strong>: resolves entity names, traverses 2-hop relationships.
              Better for "who connects A and B?" type questions.
            </li>
            <li>
              <strong>GraphRAG Global</strong>: MAP-REDUCE over community summaries — slow but
              excellent for corpus-wide thematic questions ("What are the major collaborative
              clusters?").
            </li>
          </ul>
          <p className="text-amber-600 mt-1">
            Head to the <strong>Evaluate</strong> tab to run a quantitative scorecard across all
            30 golden questions.
          </p>
        </div>
      )}
    </div>
  )
}

// ── Root App ──────────────────────────────────────────────────────────────────

export default function App() {
  const [tab, setTab] = useState<Tab>('compare')
  const [apiStatus, setApiStatus] = useState<'unknown' | 'ok' | 'error'>('unknown')

  // Ping /health once on mount — updates the API status dot
  useEffect(() => {
    api.health()
      .then(() => setApiStatus('ok'))
      .catch(() => setApiStatus('error'))
  }, [])

  return (
    <div className="min-h-screen bg-slate-50">
      <NavBar activeTab={tab} onTabChange={setTab} apiStatus={apiStatus} />

      <main className="max-w-6xl mx-auto px-4 py-6">
        {tab === 'compare' && <CompareView />}
        {tab === 'evaluate' && <EvalView />}
      </main>

      <footer className="text-center text-xs text-slate-400 py-6">
        GraphRAG vs Traditional RAG · Movie domain POC ·{' '}
        <a
          href="https://arxiv.org/abs/2404.16130"
          target="_blank"
          rel="noopener noreferrer"
          className="underline hover:text-slate-600"
        >
          Edge et al., 2024
        </a>
      </footer>
    </div>
  )
}
