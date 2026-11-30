export const DAY_COLORS = ['#006b46', '#c93b2e', '#c58a14', '#2f6db0', '#7a3fa0', '#0e8a8a', '#8a5a2b', '#b03a76', '#4a6b00', '#555']

export default function DayPlan({ day, newIds }) {
  const color = DAY_COLORS[(day.day - 1) % DAY_COLORS.length]
  return (
    <article className="day">
      <header>
        <span className="dot" style={{ background: color }} />
        <h3>Day {day.day}</h3>
        {day.date && <span className="date">{new Date(day.date).toLocaleDateString(undefined, { weekday: 'short', day: 'numeric', month: 'short' })}</span>}
      </header>
      {day.stops.length === 0 && <p className="hint">Free day — nothing fits the constraints.</p>}
      <ol className="stops">
        {day.stops.map((s) => (
          <li key={s.id} className={newIds.has(`${day.day}:${s.id}`) ? 'new' : ''}>
            <time>{s.start}</time>
            <div>
              <div className="stop-title">
                <b>{s.name}</b>
                <span className={`cat ${s.category}`}>{s.category}</span>
                {s.indoor && <span className="cat indoor">indoor</span>}
                {newIds.has(`${day.day}:${s.id}`) && <span className="cat added">new</span>}
              </div>
              <small>
                {s.city}
                {s.visit_duration_h ? ` · ${s.visit_duration_h} h` : ''}
                {` · hours ${s.opening_hours ?? 'unknown'} · price ${s.price_dzd != null ? `${s.price_dzd} DA` : 'unknown'}`}
              </small>
              {s.note && <p className="note">{s.note}</p>}
            </div>
          </li>
        ))}
      </ol>
    </article>
  )
}
