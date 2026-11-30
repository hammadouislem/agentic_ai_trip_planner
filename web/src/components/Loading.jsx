import { useEffect, useState } from 'react'

const STEPS = ['Understanding your request', 'Ranking places for you', 'Retrieving facts', 'Writing the plan', 'Checking constraints']

// The backend does not stream progress; this only shows the pipeline order while the request runs.
export default function Loading() {
  const [i, setI] = useState(0)
  useEffect(() => {
    const t = setInterval(() => setI((x) => Math.min(x + 1, STEPS.length - 1)), 2500)
    return () => clearInterval(t)
  }, [])
  return (
    <div className="loading">
      <div className="spinner" />
      <ol>
        {STEPS.map((s, k) => <li key={s} className={k < i ? 'done' : k === i ? 'active' : ''}>{s}</li>)}
      </ol>
      <p className="hint">The first request loads the models and can take up to a minute.</p>
    </div>
  )
}
