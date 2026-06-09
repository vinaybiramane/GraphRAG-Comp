import { useEffect, useState } from 'react'
import { api } from '../api'
import type { RouteExplainResponse } from '../types'

interface RouteIndicatorProps {
  question: string
}

/**
 * Client-side route prediction, updated as the user types (debounced).
 * When a question is submitted the route field on the QueryResponse takes over,
 * but this live preview is valuable as a teaching tool.
 */
export function RouteIndicator({ question }: RouteIndicatorProps) {
  const [info, setInfo] = useState<RouteExplainResponse | null>(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    if (question.trim().length < 3) { setInfo(null); return }

    const timer = setTimeout(async () => {
      try {
        const result = await api.explainRoute(question)
        setInfo(result)
        setError(false)
      } catch {
        setError(true)
      }
    }, 400) // 400ms debounce — don't spam the API on every keystroke

    return () => clearTimeout(timer)
  }, [question])

  if (!info && !error) return null

  if (error) {
    return (
      <div className="text-xs text-slate-400 px-1">
        Router unavailable — API offline?
      </div>
    )
  }

  if (!info) return null

  const isGlobal = info.route === 'global'

  return (
    <div className={`rounded-lg border px-4 py-3 text-sm ${
      isGlobal
        ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
        : 'bg-violet-50 border-violet-200 text-violet-800'
    }`}>
      <div className="flex items-center gap-2 font-semibold mb-1">
        <span>{isGlobal ? '🌐' : '🎯'}</span>
        <span>
          Router: {isGlobal ? 'GLOBAL search' : 'LOCAL search'}
        </span>
        <span className={`ml-auto text-xs font-normal px-2 py-0.5 rounded-full ${
          isGlobal ? 'bg-emerald-100 text-emerald-700' : 'bg-violet-100 text-violet-700'
        }`}>
          {info.word_count} words
        </span>
      </div>

      {/* Pattern explanation */}
      {info.matched_global_patterns.length > 0 && (
        <p className="text-xs opacity-80">
          Matched global pattern: <code className="font-mono bg-white/50 px-1 rounded">
            {info.matched_global_patterns[0]}
          </code>
        </p>
      )}
      {info.matched_local_patterns.length > 0 && !isGlobal && (
        <p className="text-xs opacity-80">
          Matched local pattern: <code className="font-mono bg-white/50 px-1 rounded">
            {info.matched_local_patterns[0]}
          </code>
        </p>
      )}
      {info.proper_nouns_found.length > 0 && (
        <p className="text-xs opacity-80 mt-0.5">
          Proper nouns: {info.proper_nouns_found.slice(0, 4).join(', ')}
          {info.proper_nouns_found.length > 4 && ` +${info.proper_nouns_found.length - 4} more`}
        </p>
      )}

      <p className="text-xs opacity-60 mt-1">
        {isGlobal
          ? 'GraphRAG Global will aggregate community summaries across the full corpus.'
          : 'GraphRAG Local will resolve entity names then traverse the knowledge graph.'}
      </p>
    </div>
  )
}
