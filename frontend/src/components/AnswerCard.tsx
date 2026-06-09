import { useState } from 'react'
import type { PipelineResult } from '../types'

// ── Pipeline metadata ──────────────────────────────────────────────────────────

const PIPELINE_META: Record<string, {
  label: string
  description: string
  icon: string
  color: string       // Tailwind bg class for badge
  border: string      // Tailwind border class
  bg: string          // Tailwind card background
}> = {
  traditional_rag: {
    label: 'Traditional RAG',
    description: 'BM25 + vector hybrid → RRF → LLM',
    icon: '📄',
    color: 'bg-blue-100 text-blue-800',
    border: 'border-blue-200',
    bg: 'bg-blue-50',
  },
  graphrag_local: {
    label: 'GraphRAG Local',
    description: 'Entity resolution → 2-hop graph traversal → LLM',
    icon: '🕸️',
    color: 'bg-violet-100 text-violet-800',
    border: 'border-violet-200',
    bg: 'bg-violet-50',
  },
  graphrag_global: {
    label: 'GraphRAG Global',
    description: 'MAP-REDUCE over community summaries → LLM',
    icon: '🌐',
    color: 'bg-emerald-100 text-emerald-800',
    border: 'border-emerald-200',
    bg: 'bg-emerald-50',
  },
}

// ── Skeleton ──────────────────────────────────────────────────────────────────

function AnswerSkeleton({ pipelineId }: { pipelineId: string }) {
  const meta = PIPELINE_META[pipelineId] ?? PIPELINE_META.traditional_rag
  return (
    <div className={`rounded-xl border ${meta.border} ${meta.bg} p-5`}>
      <div className="flex items-center gap-2 mb-3">
        <span className="text-xl">{meta.icon}</span>
        <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${meta.color}`}>
          {meta.label}
        </span>
      </div>
      <div className="space-y-2">
        <div className="skeleton h-4 rounded w-full" />
        <div className="skeleton h-4 rounded w-5/6" />
        <div className="skeleton h-4 rounded w-4/5" />
        <div className="skeleton h-4 rounded w-3/4" />
      </div>
      <p className="mt-3 text-xs text-slate-400">Thinking…</p>
    </div>
  )
}

// ── Card ──────────────────────────────────────────────────────────────────────

interface AnswerCardProps {
  pipelineId: string
  result: PipelineResult
}

export function AnswerCard({ pipelineId, result }: AnswerCardProps) {
  const [showProvenance, setShowProvenance] = useState(false)
  const [showContext, setShowContext] = useState(false)
  const meta = PIPELINE_META[pipelineId] ?? PIPELINE_META.traditional_rag

  if (result.status === 'loading') {
    return <AnswerSkeleton pipelineId={pipelineId} />
  }

  if (result.status === 'error') {
    return (
      <div className={`rounded-xl border ${meta.border} bg-red-50 p-5`}>
        <div className="flex items-center gap-2 mb-3">
          <span className="text-xl">{meta.icon}</span>
          <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${meta.color}`}>
            {meta.label}
          </span>
        </div>
        <p className="text-sm text-red-700">
          ⚠️ {result.error ?? 'Pipeline error'}
        </p>
      </div>
    )
  }

  if (result.status === 'idle') {
    return (
      <div className={`rounded-xl border ${meta.border} bg-white p-5`}>
        <div className="flex items-center gap-2 mb-3">
          <span className="text-xl">{meta.icon}</span>
          <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${meta.color}`}>
            {meta.label}
          </span>
        </div>
        <p className="text-sm text-slate-400 italic">{meta.description}</p>
        <p className="text-xs text-slate-300 mt-2">Submit a question to see this pipeline's answer.</p>
      </div>
    )
  }

  const data = result.data!
  const prov = data.provenance
  const hasProvenance = (
    prov.entity_ids.length + prov.chunk_ids.length +
    prov.community_ids.length + prov.relationship_ids.length > 0
  )

  return (
    <div className={`rounded-xl border ${meta.border} ${meta.bg} p-5 flex flex-col gap-3`}>
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="text-xl">{meta.icon}</span>
          <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${meta.color}`}>
            {meta.label}
          </span>
          <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${
            data.route === 'global'
              ? 'bg-emerald-100 text-emerald-700'
              : 'bg-violet-100 text-violet-700'
          }`}>
            {data.route}
          </span>
        </div>
        {/* Stats */}
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span title="Latency">⏱ {data.latency_ms.toFixed(0)}ms</span>
          <span title="Tokens used">🪙 {data.tokens_used}</span>
        </div>
      </div>

      {/* Answer */}
      <div className="text-sm text-slate-800 leading-relaxed whitespace-pre-wrap">
        {data.answer || (
          <em className="text-slate-400">
            No answer returned — the backend may be using FakeLLM (no real corpus ingested yet).
          </em>
        )}
      </div>

      {/* Provenance toggle */}
      {hasProvenance && (
        <div>
          <button
            onClick={() => setShowProvenance(!showProvenance)}
            className="text-xs text-slate-500 hover:text-slate-700 flex items-center gap-1"
          >
            <span>{showProvenance ? '▾' : '▸'}</span>
            Provenance ({prov.entity_ids.length} entities, {prov.chunk_ids.length} chunks
            {prov.community_ids.length > 0 ? `, ${prov.community_ids.length} communities` : ''})
          </button>
          {showProvenance && (
            <div className="mt-2 text-xs bg-white/70 rounded-lg p-3 space-y-2">
              {prov.entity_ids.length > 0 && (
                <div>
                  <span className="font-semibold text-slate-600">Entities: </span>
                  <span className="text-slate-500">{prov.entity_ids.slice(0, 8).join(', ')}
                    {prov.entity_ids.length > 8 && ` … +${prov.entity_ids.length - 8} more`}
                  </span>
                </div>
              )}
              {prov.chunk_ids.length > 0 && (
                <div>
                  <span className="font-semibold text-slate-600">Chunks: </span>
                  <span className="text-slate-500 font-mono">
                    {prov.chunk_ids.slice(0, 4).join(', ')}
                    {prov.chunk_ids.length > 4 && ` … +${prov.chunk_ids.length - 4}`}
                  </span>
                </div>
              )}
              {prov.community_ids.length > 0 && (
                <div>
                  <span className="font-semibold text-slate-600">Communities: </span>
                  <span className="text-slate-500 font-mono">{prov.community_ids.join(', ')}</span>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Context chunks toggle */}
      {data.context_chunks.length > 0 && (
        <div>
          <button
            onClick={() => setShowContext(!showContext)}
            className="text-xs text-slate-500 hover:text-slate-700 flex items-center gap-1"
          >
            <span>{showContext ? '▾' : '▸'}</span>
            Context chunks ({data.context_chunks.length})
          </button>
          {showContext && (
            <div className="mt-2 space-y-2 max-h-48 overflow-y-auto">
              {data.context_chunks.map((chunk, i) => (
                <p key={i} className="text-xs bg-white/70 rounded p-2 text-slate-600 border-l-2 border-slate-300">
                  {chunk}
                </p>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
