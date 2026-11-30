import { useState } from 'react'

const EXAMPLES = [
  { lang: 'FR', text: "Je voudrais passer 3 jours à Constantine en famille avec 25 000 DA, on aime l'architecture et la gastronomie." },
  { lang: 'EN', text: 'Planning a 3-day trip to Djanet as a couple, budget 40000 DZD, we love nature and hiking.' },
  { lang: 'Darija', text: 'Habit nrouh l bgayet 3 iyam m3a shabi, budget 15000 DA, nhab nature w lbhar.' },
  { lang: 'AR', text: 'أريد زيارة تلمسان لمدة يومين مع عائلتي، الميزانية 20000 دينار، نحب التاريخ والطبيعة' },
]

const inTwoDays = () => {
  const d = new Date()
  d.setDate(d.getDate() + 2)
  return d.toISOString().slice(0, 10)
}

export default function RequestPanel({ onSubmit, loading }) {
  const [query, setQuery] = useState(EXAMPLES[0].text)
  const [startDate, setStartDate] = useState(inTwoDays())
  const [flags, setFlags] = useState({ use_recommender: true, use_rag: true, use_validator: true })

  const toggle = (k) => setFlags((f) => ({ ...f, [k]: !f[k] }))
  const submit = (e) => {
    e.preventDefault()
    if (query.trim().length >= 3) onSubmit({ query, start_date: startDate, ...flags })
  }
  const rtl = /[؀-ۿ]/.test(query)

  return (
    <form className="panel" onSubmit={submit}>
      <label className="label" htmlFor="q">Your request</label>
      <textarea id="q" value={query} dir={rtl ? 'rtl' : 'ltr'} rows={6}
        onChange={(e) => setQuery(e.target.value)} placeholder="e.g. 3 days in Oran with friends, 30 000 DA, beach and food" />

      <div className="chips">
        {EXAMPLES.map((ex) => (
          <button type="button" key={ex.lang} className="chip" onClick={() => setQuery(ex.text)}>{ex.lang} example</button>
        ))}
      </div>

      <label className="label" htmlFor="d">First day of the trip</label>
      <input id="d" type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} />

      <button className="primary" type="submit" disabled={loading}>
        {loading ? 'Planning…' : 'Plan my trip'}
      </button>

      <details className="ablation">
        <summary>Ablation study</summary>
        <p className="hint">Switch a component off to see what it contributes.</p>
        {[['use_recommender', 'Two-tower recommender'], ['use_rag', 'RAG knowledge base'], ['use_validator', 'Validator and re-plan loop']].map(([k, label]) => (
          <label className="switch" key={k}>
            <input type="checkbox" checked={flags[k]} onChange={() => toggle(k)} />
            <span className="track"><span className="thumb" /></span>
            {label}
          </label>
        ))}
      </details>
    </form>
  )
}
