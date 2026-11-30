import { useState } from 'react'
import DayPlan from './DayPlan'
import TripMap from './TripMap'
import Replan from './Replan'

const fmt = (n) => (n == null ? '—' : Number(n).toLocaleString('fr-DZ'))

export default function Results({ result }) {
  const [tab, setTab] = useState('plan')
  const [replanned, setReplanned] = useState(null) // response of /api/replan, or null for the original plan

  const { prefs, metrics, sources } = result
  const view = replanned ?? { days: result.days, errors: result.errors, cost_dzd: metrics.cost_dzd }
  const originalIds = new Set(result.days.flatMap((d) => d.stops.map((s) => `${d.day}:${s.id}`)))
  const newIds = replanned ? new Set(view.days.flatMap((d) => d.stops.map((s) => `${d.day}:${s.id}`)).filter((k) => !originalIds.has(k))) : new Set()

  return (
    <div className="result">
      <div className="kpis">
        <Kpi label="Destination" value={prefs.destination} />
        <Kpi label="Days · group" value={`${prefs.days} · ${prefs.group}`} />
        <Kpi label="Known cost" value={`${fmt(view.cost_dzd)} DA`} sub={`budget ${fmt(prefs.budget_dzd)} DA`} />
        <Kpi label="Answer time" value={`${metrics.latency_s} s`} sub={`${metrics.loops} re-plan loop(s)`} />
      </div>

      <div className="tabs" role="tablist">
        {[['plan', 'Itinerary'], ['prefs', 'Preferences & ranking'], ['trace', 'Agent trace']].map(([k, l]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'tab active' : 'tab'} onClick={() => setTab(k)}>{l}</button>
        ))}
      </div>

      {tab === 'plan' && (
        <>
          {result.notices?.map((n) => <div key={n} className="alert warn">{n}</div>)}
          {view.errors.length ? (
            <div className="alert warn"><b>Constraint problems</b><ul>{view.errors.map((e) => <li key={e}>{e}</li>)}</ul></div>
          ) : (
            <div className="alert ok">✓ All checkable constraints satisfied — budget, opening hours, travel and daily time.</div>
          )}
          <div className="plan-grid">
            <div className="days">
              {view.days.map((d) => <DayPlan key={d.day} day={d} newIds={newIds} />)}
            </div>
            <TripMap days={view.days} />
          </div>
          <Unverified u={result.unverified} />
          <Replan result={result} replanned={replanned} onReplanned={setReplanned} />
        </>
      )}

      {tab === 'prefs' && <Preferences result={result} sources={sources} />}
      {tab === 'trace' && <Trace result={result} />}
    </div>
  )
}

function Kpi({ label, value, sub }) {
  return (
    <div className="kpi">
      <span>{label}</span>
      <strong>{value}</strong>
      {sub && <small>{sub}</small>}
    </div>
  )
}

function Unverified({ u }) {
  const n = new Set([...(u.unknown_price || []), ...(u.unknown_hours || [])]).size
  if (!n) return null
  return (
    <p className="hint unverified">
      Open data has no price for {u.unknown_price.length} and no opening hours for {u.unknown_hours.length} of these
      places, so those values could not be checked.
    </p>
  )
}

function Preferences({ result, sources }) {
  const max = Math.max(...result.ranked.map((r) => r.score), 1e-9)
  return (
    <div className="two-col">
      <div className="card">
        <h3>What the agent understood</h3>
        <dl className="prefs">
          {Object.entries(result.prefs).map(([k, v]) => (
            <div key={k}><dt>{k.replace('_', ' ')}</dt><dd>{Array.isArray(v) ? v.join(', ') || '—' : String(v ?? '—')}</dd></div>
          ))}
        </dl>
        <p className="hint">Extractor: <code>{sources.extractor}</code> · ranking: <code>{sources.ranking}</code> · planner: <code>{sources.planner}</code></p>
      </div>
      <div className="card">
        <h3>Ranked places</h3>
        <ol className="ranking">
          {result.ranked.slice(0, 15).map((r) => (
            <li key={r.id}>
              <span className="rname">{r.name}<small>{r.category}</small></span>
              <span className="bar"><i style={{ width: `${Math.max(4, (100 * r.score) / max)}%` }} /></span>
              <span className="score">{r.score.toFixed(3)}</span>
            </li>
          ))}
        </ol>
      </div>
      {Object.keys(result.facts).length > 0 && (
        <div className="card wide">
          <h3>Retrieved facts (RAG)</h3>
          {Object.entries(result.facts).map(([name, passages]) => (
            <p key={name} className="fact"><b>{name}</b> — {passages[0] || '—'}</p>
          ))}
        </div>
      )}
    </div>
  )
}

function Trace({ result }) {
  return (
    <div className="card">
      <h3>Agent steps</h3>
      <pre className="trace">{result.trace.length ? result.trace.join('\n') : '(no trace)'}</pre>
      {result.tool_log.length > 0 && (
        <>
          <h3>Tool calls</h3>
          <div className="table-wrap">
            <table>
              <thead><tr>{Object.keys(result.tool_log[0]).map((k) => <th key={k}>{k}</th>)}</tr></thead>
              <tbody>{result.tool_log.map((row, i) => (
                <tr key={i}>{Object.values(row).map((v, j) => <td key={j}>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</td>)}</tr>
              ))}</tbody>
            </table>
          </div>
        </>
      )}
    </div>
  )
}
