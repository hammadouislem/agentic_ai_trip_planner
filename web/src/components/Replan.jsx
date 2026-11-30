import { useState } from 'react'
import { replanTrip } from '../api'

export default function Replan({ result, replanned, onReplanned }) {
  const firstStop = result.days.find((d) => d.stops.length)?.stops[0]
  const suggestions = [
    'rain on day 2',
    firstStop ? `${firstStop.name} closed` : null,
    result.prefs.budget_dzd ? `budget cut to ${Math.round(result.prefs.budget_dzd * 0.6)}` : null,
  ].filter(Boolean)

  const [event, setEvent] = useState(suggestions[0])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function run(e) {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      // always re-plan from the original plan so events do not stack silently
      onReplanned(await replanTrip({ plan: result.plan, prefs: result.prefs, event }))
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="card replan">
      <h3>Something changed?</h3>
      <p className="hint">Only the affected day is re-planned; the rest of the trip stays the same.</p>
      <form onSubmit={run} className="replan-row">
        <input value={event} onChange={(e) => setEvent(e.target.value)} placeholder="rain on day 2 · Ahmed Bey Palace closed · budget cut to 15000" />
        <button className="primary small" disabled={busy || event.trim().length < 3}>{busy ? 'Re-planning…' : 'Re-plan'}</button>
        {replanned && <button type="button" className="ghost small" onClick={() => onReplanned(null)}>Back to original</button>}
      </form>
      <div className="chips">
        {suggestions.map((s) => <button type="button" key={s} className="chip" onClick={() => setEvent(s)}>{s}</button>)}
      </div>
      {error && <div className="alert error">{error}</div>}
      {replanned && (
        <div className="alert info">
          <b>Re-planned for: {replanned.event.type}{replanned.event.day ? ` (day ${replanned.event.day})` : ''}</b>
          <ul>{replanned.changes.map((c) => <li key={c}>{c}</li>)}</ul>
          <small>New stops are highlighted in the itinerary above.</small>
        </div>
      )}
    </section>
  )
}
