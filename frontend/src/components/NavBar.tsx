interface NavBarProps {
  activeTab: 'compare' | 'evaluate'
  onTabChange: (tab: 'compare' | 'evaluate') => void
  apiStatus: 'unknown' | 'ok' | 'error'
}

export function NavBar({ activeTab, onTabChange, apiStatus }: NavBarProps) {
  return (
    <header className="bg-slate-900 text-white shadow-lg">
      <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <span className="text-2xl">🔬</span>
          <div>
            <h1 className="text-lg font-bold leading-tight">GraphRAG Compare</h1>
            <p className="text-xs text-slate-400">Knowledge graph vs traditional retrieval</p>
          </div>
        </div>

        {/* Tabs */}
        <nav className="flex gap-1">
          {(['compare', 'evaluate'] as const).map((tab) => (
            <button
              key={tab}
              onClick={() => onTabChange(tab)}
              className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${
                activeTab === tab
                  ? 'bg-slate-700 text-white'
                  : 'text-slate-300 hover:bg-slate-800 hover:text-white'
              }`}
            >
              {tab === 'compare' ? '⚡ Compare' : '📊 Evaluate'}
            </button>
          ))}
        </nav>

        {/* API status dot */}
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span
            className={`w-2 h-2 rounded-full ${
              apiStatus === 'ok' ? 'bg-emerald-400' :
              apiStatus === 'error' ? 'bg-red-400' :
              'bg-slate-500'
            }`}
          />
          <span>API {apiStatus === 'ok' ? 'connected' : apiStatus === 'error' ? 'offline' : '...'}</span>
        </div>
      </div>
    </header>
  )
}
