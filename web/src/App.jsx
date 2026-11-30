import { useEffect, useState } from 'react'
import { health, planTrip } from './api'
import RequestPanel from './components/RequestPanel'
import Results from './components/Results'
import Loading from './components/Loading'
import Evaluation from './components/Evaluation'

export default function App() {
  const [view, setView] = useState('plan') // 'plan' | 'eval'
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [backend, setBackend] = useState(null)

  useEffect(() => { health().then(setBackend) }, [])

  async function submit(payload) {
    setLoading(true)
    setError('')
    try {
      setResult(await planTrip(payload))
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="mosaic"><i /><i /><i /></span>
          <div>
            <h1>Algeria Trip Planner</h1>
            <p>Fine-tuned LLM · two-tower recommender · constrained planning</p>
          </div>
        </div>
        <nav className="views" aria-label="Pages">
          {[['plan', 'Plan a trip'], ['eval', 'Evaluation results']].map(([k, l]) => (
            <button key={k} className={view === k ? 'view active' : 'view'} aria-current={view === k ? 'page' : undefined}
              onClick={() => setView(k)}>{l}</button>
          ))}
        </nav>
        {backend && (
          <span className={`status ${backend.llm_backend === 'hf' ? 'on' : ''}`}>
            {backend.llm_backend === 'hf' ? `LLM on GPU · ${backend.planner_mode} planner` : 'Offline mode · keyword extractor'}
          </span>
        )}
      </header>

      {view === 'eval' ? (
        <main className="layout single"><Evaluation /></main>
      ) : (
        <main className="layout">
          <RequestPanel onSubmit={submit} loading={loading} />
          <section className="results">
            {error && <div className="alert error">{error}</div>}
            {loading && <Loading />}
            {!loading && !result && !error && <Empty />}
            {!loading && result && <Results result={result} />}
          </section>
        </main>
      )}
    </div>
  )
}

function Empty() {
  return (
    <div className="empty">
      <div className="mosaic big"><i /><i /><i /><i /></div>
      <h2>Describe your trip in any language</h2>
      <p>English, French, Arabic or Darija. The agent extracts your preferences, ranks places, writes a day-by-day
        plan and checks it against budget, opening hours and travel time.</p>
    </div>
  )
}
