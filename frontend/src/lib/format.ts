export const fmtNum = (v: unknown, digits = 3): string => {
  if (v === null || v === undefined || v === '') return '—'
  const n = typeof v === 'number' ? v : Number(v)
  if (!Number.isFinite(n)) return '—'
  if (n !== 0 && (Math.abs(n) < 1e-3 || Math.abs(n) >= 1e6)) return n.toExponential(2)
  return n.toFixed(digits).replace(/\.?0+$/, '') || '0'
}

export const fmtP = (v: unknown): string => {
  if (v === null || v === undefined || v === '') return '—'
  const n = Number(v)
  if (!Number.isFinite(n)) return '—'
  if (n === 0) return '<1e-300'
  if (n < 1e-3) return n.toExponential(1)
  return n.toFixed(3)
}

export const fmtPct = (v: unknown, digits = 0): string => {
  const n = Number(v)
  if (!Number.isFinite(n)) return '—'
  return `${(n * 100).toFixed(digits)}%`
}

export const fmtBytes = (n: number): string => {
  if (!Number.isFinite(n)) return '—'
  const u = ['B', 'KB', 'MB', 'GB', 'TB']
  let i = 0
  let v = n
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++ }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${u[i]}`
}

export const fmtDuration = (s: number | null | undefined): string => {
  if (s === null || s === undefined) return '—'
  if (s < 60) return `${s.toFixed(1)}s`
  const m = Math.floor(s / 60)
  return `${m}m ${Math.round(s - m * 60)}s`
}

export const fmtDate = (iso: string): string => {
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
  })
}

export const relativeTime = (iso: string): string => {
  const then = new Date(iso).getTime()
  if (Number.isNaN(then)) return iso
  const secs = Math.round((Date.now() - then) / 1000)
  if (secs < 60) return 'just now'
  if (secs < 3600) return `${Math.floor(secs / 60)} min ago`
  if (secs < 86400) return `${Math.floor(secs / 3600)} h ago`
  if (secs < 604800) return `${Math.floor(secs / 86400)} d ago`
  return fmtDate(iso)
}

export const titleCase = (s: string): string =>
  s.replace(/[_-]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())

/** Column header from a snake_case field name, keeping known acronyms upper. */
const KEEP_UPPER = new Set(['rsa', 'sasa', 'fdr', 'auc', 'rra', 'ss3', 'wcn', 'aa', 'qc', 'i2', 'pam'])
export const columnLabel = (c: string): string =>
  c.split('_').map((w) => (KEEP_UPPER.has(w.toLowerCase()) ? w.toUpperCase() : w)).join(' ')
