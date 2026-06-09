import { useState, useCallback } from 'react'

const EXAMPLE_QUESTIONS = [
  'Who directed Inception?',
  'Which actors have worked with both Christopher Nolan and Jon Favreau?',
  'What are the major creative collaboration groups in the film corpus?',
  'How is Robert Downey Jr. connected to the Avengers storyline?',
  'Compare the typical collaborators of Christopher Nolan and the MCU directors.',
]

interface QuestionInputProps {
  onAsk: (question: string) => void
  loading: boolean
  /** Called on every keystroke so the parent can drive RouteIndicator */
  onQuestionChange?: (q: string) => void
}

export function QuestionInput({ onAsk, loading, onQuestionChange }: QuestionInputProps) {
  const [question, setQuestion] = useState('')

  const updateQuestion = (q: string) => {
    setQuestion(q)
    onQuestionChange?.(q)
  }

  const handleSubmit = useCallback(() => {
    const q = question.trim()
    if (q.length >= 3) onAsk(q)
  }, [question, onAsk])

  const handleKeyDown = useCallback((e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) handleSubmit()
  }, [handleSubmit])

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-5">
      <label className="block text-sm font-semibold text-slate-700 mb-2">
        Ask a movie question
      </label>

      <div className="flex gap-3">
        <textarea
          value={question}
          onChange={(e) => updateQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="e.g. Who directed Inception? — or — Which actors connect Nolan and Favreau?"
          rows={2}
          className="flex-1 resize-none rounded-lg border border-slate-300 px-3 py-2 text-sm
                     focus:outline-none focus:ring-2 focus:ring-slate-400 focus:border-transparent
                     placeholder:text-slate-400"
          disabled={loading}
        />
        <button
          onClick={handleSubmit}
          disabled={loading || question.trim().length < 3}
          className="self-end px-5 py-2 rounded-lg bg-slate-800 text-white text-sm font-semibold
                     hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors
                     whitespace-nowrap"
        >
          {loading ? (
            <span className="flex items-center gap-2">
              <svg className="animate-spin w-4 h-4" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"/>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/>
              </svg>
              Asking…
            </span>
          ) : (
            'Ask All ⌘↵'
          )}
        </button>
      </div>

      {/* Example questions */}
      <div className="mt-3 flex flex-wrap gap-2">
        <span className="text-xs text-slate-400 self-center">Examples:</span>
        {EXAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            onClick={() => updateQuestion(q)}
            className="text-xs px-2 py-1 rounded-full bg-slate-100 text-slate-600
                       hover:bg-slate-200 transition-colors"
          >
            {q}
          </button>
        ))}
      </div>

      <p className="mt-2 text-xs text-slate-400">
        Tip: Specific questions ("Who directed X?") route to GraphRAG Local.
        Aggregate questions ("What are the major communities?") route to GraphRAG Global.
      </p>
    </div>
  )
}
