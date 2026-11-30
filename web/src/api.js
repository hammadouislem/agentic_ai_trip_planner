// Thin client for the FastAPI backend (app/api.py).

async function post(path, body) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => d.msg).join('; ') : data.detail
    throw new Error(detail || `Request failed (${res.status})`)
  }
  return data
}

export const planTrip = (payload) => post('/api/plan', payload)
export const replanTrip = (payload) => post('/api/replan', payload)
export const getResults = () => fetch('/api/results').then((r) => {
  if (!r.ok) throw new Error(`Could not load the evaluation results (${r.status})`)
  return r.json()
})
export const health =() => fetch('/api/health').then((r) => (r.ok ? r.json() : null)).catch(() => null)
