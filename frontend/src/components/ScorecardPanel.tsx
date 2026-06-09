import type { ScorecardResponse } from '../types'

interface ScorecardPanelProps {
  scorecard: ScorecardResponse
}

const CATEGORY_LABELS: Record<string, string> = {
  A: 'A — Single-hop factual',
  B: 'B — Multi-hop relational',
  C: 'C — Global / thematic',
  D: 'D — Negative / abstain',
  E: 'E — Temporal ordering',
  F: 'F — Comparative',
}

const PIPELINE_COLORS: Record<string, string> = {
  traditional_rag:  'text-blue-700 bg-blue-50',
  graphrag_local:   'text-violet-700 bg-violet-50',
  graphrag_global:  'text-emerald-700 bg-emerald-50',
}

function WinnerBadge({ winner }: { winner: string }) {
  const isGraphRAG = winner.toLowerCase().includes('graphrag')
  const isTie = winner === 'TIE'
  return (
    <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
      isGraphRAG ? 'bg-emerald-100 text-emerald-800' :
      isTie      ? 'bg-slate-100 text-slate-600' :
                   'bg-blue-100 text-blue-800'
    }`}>
      {isTie ? '= TIE' : isGraphRAG ? `✓ ${winner.toLowerCase().replace('_', ' ')}` : `✓ trad. RAG`}
    </span>
  )
}

export function ScorecardPanel({ scorecard }: ScorecardPanelProps) {
  const pipelines = Object.keys(scorecard.overall_faithfulness)

  return (
    <div className="space-y-6">
      {/* Raw ASCII scorecard (collapsible) */}
      <details className="group">
        <summary className="cursor-pointer text-sm font-medium text-slate-600 hover:text-slate-800
                            list-none flex items-center gap-2">
          <span className="group-open:rotate-90 transition-transform">▸</span>
          Raw scorecard text
        </summary>
        <pre className="mt-2 text-xs font-mono bg-slate-900 text-slate-100 rounded-lg p-4
                        overflow-x-auto whitespace-pre leading-relaxed">
          {scorecard.rendered}
        </pre>
      </details>

      {/* Per-category winners */}
      <div>
        <h3 className="text-sm font-semibold text-slate-700 mb-3">Winners by category</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {Object.entries(scorecard.winner_per_category).map(([cat, winner]) => (
            <div key={cat} className="bg-white rounded-lg border border-slate-200 p-3">
              <p className="text-xs font-medium text-slate-600 mb-1">
                {CATEGORY_LABELS[cat] ?? `Category ${cat}`}
              </p>
              <WinnerBadge winner={winner} />
            </div>
          ))}
        </div>
      </div>

      {/* Overall metrics table */}
      <div>
        <h3 className="text-sm font-semibold text-slate-700 mb-3">Overall metrics</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-left text-xs text-slate-500">
                <th className="pb-2 font-semibold">Pipeline</th>
                <th className="pb-2 font-semibold text-right">Faithfulness</th>
                <th className="pb-2 font-semibold text-right">Relevance</th>
                <th className="pb-2 font-semibold text-right">Avg tokens</th>
                <th className="pb-2 font-semibold text-right">Avg latency</th>
              </tr>
            </thead>
            <tbody>
              {pipelines.map((p) => (
                <tr key={p} className="border-b border-slate-100">
                  <td className="py-2">
                    <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${PIPELINE_COLORS[p] ?? ''}`}>
                      {p.replace(/_/g, ' ')}
                    </span>
                  </td>
                  <td className="py-2 text-right font-mono text-xs">
                    <ScoreBar value={scorecard.overall_faithfulness[p] ?? 0} />
                  </td>
                  <td className="py-2 text-right font-mono text-xs">
                    <ScoreBar value={scorecard.overall_relevance[p] ?? 0} />
                  </td>
                  <td className="py-2 text-right text-xs text-slate-600">
                    {(scorecard.cost_comparison[p] ?? 0).toFixed(0)}
                  </td>
                  <td className="py-2 text-right text-xs text-slate-600">
                    {(scorecard.latency_comparison[p] ?? 0).toFixed(0)}ms
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Legend */}
      <div className="rounded-lg bg-slate-50 border border-slate-200 p-4 text-xs text-slate-600 space-y-1">
        <p className="font-semibold">Category guide:</p>
        {Object.entries(CATEGORY_LABELS).map(([k, v]) => (
          <p key={k}><span className="font-mono font-bold mr-2">{k}</span>{v}</p>
        ))}
        <p className="mt-2 text-slate-400">
          Expected pattern: GraphRAG wins B &amp; C clearly. TIE on A &amp; D.
          GraphRAG costs more tokens. Traditional RAG has lower latency.
        </p>
      </div>
    </div>
  )
}

function ScoreBar({ value }: { value: number }) {
  const pct = Math.round(value * 100)
  const color = value >= 0.75 ? 'bg-emerald-400' : value >= 0.5 ? 'bg-amber-400' : 'bg-red-400'
  return (
    <div className="flex items-center gap-2 justify-end">
      <div className="w-16 bg-slate-100 rounded-full h-1.5">
        <div className={`${color} h-1.5 rounded-full`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-slate-700 w-8 text-right">{(value).toFixed(2)}</span>
    </div>
  )
}
