import { useEffect, useState } from 'react'
import { getResults } from '../api'

// Offline evaluation results (GET /api/results), imported from the Colab GPU run.

const pct = (v) => (v == null ? '—' : `${Math.round(v * 100)}%`)
const f3 = (v) => (v == null ? '—' : Number(v).toFixed(3))
const SYSTEM_LABEL = {
  full_system: 'Full system', no_recommender: 'No recommender', no_rag: 'No RAG',
  no_validator: 'No validator', plain_llm: 'Plain LLM (no tools)',
}
const BASELINE_LABEL = { popularity: 'Popularity (baseline)', content_cosine: 'Content similarity (no training)', random: 'Random' }
const EXTRACTOR_LABEL ={ rule_keywords: 'Keyword rules', base: 'Qwen2.5-1.5B (base)', lora: 'Qwen2.5-1.5B + LoRA' }

export default function Evaluation() {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => { getResults().then(setData).catch((e) => setError(e.message)) }, [])

  if (error) return <div className="alert error">{error}</div>
  if (!data) return <div className="loading"><div className="spinner" /></div>
  if (!data.available) {
    return <div className="empty"><h2>No evaluation results yet</h2><p>Run <code>python -m evaluation.run_eval</code> or import the Colab results into <code>evaluation/results_colab/</code>.</p></div>
  }

  const rows = Object.fromEntries(data.system.summary.map((r) => [r.system, r]))
  const full = rows.full_system || {}
  const plain = rows.plain_llm || {}
  const hard = data.extractor.hard || {}

  return (
    <div className="result eval">
      <RunInfo data={data} />

      <div className="kpis">
        <Kpi label="Plans meeting all constraints" value={pct(full.constraint_satisfied)} sub={`plain LLM: ${pct(plain.constraint_satisfied)}`} />
        <Kpi label="Grounding in the catalogue" value={pct(full.grounding)} sub={`plain LLM: ${pct(plain.grounding)}`} />
        <Kpi label="Extractor macro-F1 (hard set)" value={f3(hard.lora?.overall.macro_f1)} sub={`base model: ${f3(hard.base?.overall.macro_f1)}`} />
        <Kpi label="Re-plans touching only that day" value={pct(data.replan?.only_affected_day)} sub={data.replan ? `${data.replan.events} events` : ''} />
      </div>

      <SystemTable data={data} />
      <div className="two-col">
        <ExtractorCard ex={data.extractor} />
        <AblationCard rows={data.lora_ablation} />
        <RecommenderCard reco={data.recommender} />
        <ReplanCard r={data.replan} />
      </div>
      <Limitations full={full} hard={hard} n={data.meta.n_requests} />
    </div>
  )
}

function RunInfo({ data }) {
  const m = data.meta
  const date = m.date ? new Date(m.date).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }) : ''
  return (
    <p className="hint run-info">
      {data.source === 'colab_gpu' ? 'GPU run on Google Colab (T4)' : 'Local run'} · {m.base_model}{m.lora ? ' + LoRA' : ''} ·
      {' '}{m.planner_mode} planner · {m.n_requests} test requests in 4 languages · {date}
    </p>
  )
}

function Kpi({ label, value, sub }) {
  return <div className="kpi"><span>{label}</span><strong>{value}</strong>{sub && <small>{sub}</small>}</div>
}

function Ci({ ci }) {
  if (!ci || ci.lo == null || ci.lo === ci.hi) return null
  return <small className="ci"> [{f3(ci.lo)}, {f3(ci.hi)}]</small>
}

function SystemTable({ data }) {
  const { summary, ci, vs_full: vs } = data.system
  return (
    <div className="card">
      <h3>Full system vs plain LLM and ablations</h3>
      <div className="table-wrap">
        <table className="num">
          <thead><tr>
            <th>System</th><th>Constraints met</th><th>Opening hours ok</th><th>Daily time ok</th>
            <th>Interest match</th><th>Grounding</th><th>Stops</th><th>Empty days</th><th>Latency</th>
          </tr></thead>
          <tbody>{summary.map((r) => (
            <tr key={r.system} className={r.system === 'full_system' ? 'hl' : ''}>
              <td>{SYSTEM_LABEL[r.system] || r.system}</td>
              <td>{pct(r.constraint_satisfied)}</td>
              <td>{pct(r.ok_hours)}</td>
              <td>{pct(r.ok_daily_time)}</td>
              <td>{f3(r.interest_match)}<Ci ci={ci[r.system]?.interest_match} /></td>
              <td>{f3(r.grounding)}</td>
              <td>{r.n_stops?.toFixed(1)}</td>
              <td>{r.empty_days?.toFixed(2)}</td>
              <td>{r.latency_s?.toFixed(1)} s</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="hint">
        Means over the test requests; brackets are 95% bootstrap intervals.
        {vs.plain_llm && <> Full system minus plain LLM: constraints {signed(vs.plain_llm.constraint_satisfied?.diff)} (p {pval(vs.plain_llm.constraint_satisfied?.p)}), grounding {signed(vs.plain_llm.grounding?.diff)} (p {pval(vs.plain_llm.grounding?.p)}).</>}
        {vs.no_validator && vs.no_validator.constraint_satisfied?.diff === 0 && <> Removing the validator changes nothing here: the constrained planner already produces feasible plans, so the validator acts as a safety net.</>}
      </p>
    </div>
  )
}

const signed = (v) => (v == null ? '—' : `${v >= 0 ? '+' : ''}${v.toFixed(3)}`)
const pval = (p) => (p == null ? '—' : p < 0.001 ? '< 0.001' : `= ${p.toFixed(3)}`)

function ExtractorCard({ ex }) {
  const names = Object.keys(ex.hard || ex.split || {})
  if (!names.length) return null
  return (
    <div className="card">
      <h3>Preference extractor</h3>
      <div className="table-wrap">
        <table className="num">
          <thead><tr><th>Extractor</th><th>Generated split</th><th>Hard set</th><th>Valid JSON</th><th>Interests F1</th></tr></thead>
          <tbody>{names.map((n) => (
            <tr key={n} className={n === 'lora' ? 'hl' : ''}>
              <td>{EXTRACTOR_LABEL[n] || n}</td>
              <td>{f3(ex.split?.[n]?.overall.macro_f1)}</td>
              <td>{f3(ex.hard?.[n]?.overall.macro_f1)}</td>
              <td>{pct(ex.hard?.[n]?.overall.json_validity)}</td>
              <td>{f3(ex.hard?.[n]?.overall.interests_f1)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="hint">Macro-F1 over destination, days, budget, interests and group. The generated split is template-like (keyword rules
        reach 1.000), so the 60 hand-written hard requests (typos, code-switching, missing fields) are the meaningful test.</p>
    </div>
  )
}

function Bars({ items, max = 1, digits = 3 }) {
  return (
    <ul className="hbars">
      {items.map((it) => (
        <li key={it.label} title={`${it.label}: ${Number(it.value).toFixed(digits)}${it.extra ? ` (${it.extra})` : ''}`}>
          <span className="hb-label">{it.label}</span>
          <span className="hb-track"><i className={it.ref ? 'ref' : it.hl ? 'hl' : ''} style={{ width: `${Math.max(1, (100 * it.value) / max)}%` }} /></span>
          <span className="hb-value">{Number(it.value).toFixed(digits)}{it.extra && <small> {it.extra}</small>}</span>
        </li>
      ))}
    </ul>
  )
}

function AblationCard({ rows }) {
  const hard = rows.filter((r) => r.test === 'hard')
  if (!hard.length) return null
  const rule = hard.find((r) => r.config === 'keyword_rules')
  const items = hard.filter((r) => r.config !== 'keyword_rules')
    .sort((a, b) => b.macro_f1 - a.macro_f1)
    .map((r) => ({ label: ablationLabel(r.config), value: r.macro_f1, hl: r.config === 'r16_qv_f1.0_s42' }))
  if (rule) items.push({ label: 'Keyword rules (reference)', value: rule.macro_f1, ref: true })
  return (
    <div className="card">
      <h3>LoRA ablation · hard-set macro-F1</h3>
      <Bars items={items} />
      <p className="hint">One factor at a time around rank 16 on q/v with all the data (highlighted). Training-set size matters most;
        rank and target modules move the score by about the same amount as changing the random seed.</p>
    </div>
  )
}

function ablationLabel(cfg) {
  const m = cfg.match(/^r(\d+)_(\w+?)_f([\d.]+)_s(\d+)$/)
  if (!m) return cfg
  const [, r, mods, frac, seed] = m
  const target = { qv: 'q,v', attn: 'q,k,v,o', all: 'all linear' }[mods] || mods
  return `r=${r} · ${target} · ${Math.round(parseFloat(frac) * 100)}% data · seed ${seed}`
}

function RecommenderCard({ reco }) {
  const b = reco.baselines || {}
  const tt = reco.two_tower || {}
  if (!Object.keys(b).length && !Object.keys(tt).length) return null
  const items = [
    ...Object.entries(tt).map(([loss, v]) => ({
      label: `Two-tower (${loss})`, value: v['ndcg@10_mean'], hl: loss === 'softmax', extra: `± ${v['ndcg@10_std'].toFixed(3)}`,
    })),
    ...Object.entries(b).map(([name, v]) => ({ label: BASELINE_LABEL[name] || name, value: v['ndcg@10'], ref: true })),
  ].sort((x, y) => y.value - x.value)
  const vsPop = tt.softmax?.['vs_popularity_ndcg@10']
  return (
    <div className="card">
      <h3>Recommender · NDCG@10 on held-out likes</h3>
      <Bars items={items} max={Math.max(...items.map((i) => i.value)) * 1.1} />
      <p className="hint">
        {reco.users} real Algerian users (DuksMaps), {reco.items} places, one held-out like per user; two-tower mean ± std over 5 seeds.
        {vsPop && <> Softmax vs popularity: {signed(vsPop.diff)} [{signed(vsPop.lo)}, {signed(vsPop.hi)}], p {pval(vsPop.p)}: on par with
          popularity, clearly above content similarity and random.</>}
      </p>
    </div>
  )
}

function ReplanCard({ r }) {
  if (!r) return null
  return (
    <div className="card">
      <h3>Re-planning after an event</h3>
      <dl className="prefs">
        <div><dt>Events</dt><dd>{r.events} ({Object.entries(r.by_type || {}).map(([k, v]) => `${v} ${k}`).join(', ')})</dd></div>
        <div><dt>Only that day changed</dt><dd>{pct(r.only_affected_day)}</dd></div>
        <div><dt>Rule respected</dt><dd>{pct(r.rule_respected)}</dd></div>
        <div><dt>Stops kept</dt><dd>{pct(r.mean_stops_kept_ratio)}</dd></div>
        <div><dt>Days emptied</dt><dd>{pct(r.emptied_day_rate)}</dd></div>
      </dl>
      <p className="hint">Rain keeps only indoor places on that day, a closed site is swapped for a nearby one, a budget cut drops the
        most expensive stops. Try it on the Itinerary tab.</p>
    </div>
  )
}

function Limitations({ full, hard, n }) {
  const rules = hard.rule_keywords?.overall
  const lora = hard.lora?.overall
  return (
    <div className="card limits">
      <h3>Known limitations</h3>
      <ul>
        <li>Open data gives no admission price for {pct(full.unknown_price_share)} and no opening hours for {pct(full.unknown_hours_share)} of
          the planned stops, so those checks only cover what is known.</li>
        {rules && lora && rules.macro_f1 > lora.macro_f1 && (
          <li>On the hard set the keyword rules ({f3(rules.macro_f1)}) still beat the LoRA model ({f3(lora.macro_f1)}), mostly on
            interests ({f3(rules.interests_f1)} vs {f3(lora.interests_f1)}): the synthetic training requests are too template-like.</li>
        )}
        <li>{n} system test requests, so the confidence intervals on interest match are wide.</li>
      </ul>
    </div>
  )
}
