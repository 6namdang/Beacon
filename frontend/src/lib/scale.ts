/** Minimal linear scale — enough for the charts here, without pulling in d3. */
export function linear(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain
  const [r0, r1] = range
  const span = d1 - d0 || 1
  const fn = (v: number) => r0 + ((v - d0) / span) * (r1 - r0)
  fn.invert = (p: number) => d0 + ((p - r0) / (r1 - r0 || 1)) * span
  fn.domain = domain
  fn.range = range
  return fn
}

/** "Nice" axis ticks at 1/2/5 × 10^k. */
export function ticks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return [min]
  const raw = (max - min) / count
  const mag = Math.pow(10, Math.floor(Math.log10(raw)))
  const norm = raw / mag
  const step = (norm >= 7.5 ? 10 : norm >= 3 ? 5 : norm >= 1.5 ? 2 : 1) * mag
  const out: number[] = []
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) {
    out.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toFixed(10)))
  }
  return out
}

export const extent = (xs: number[]): [number, number] => {
  let lo = Infinity
  let hi = -Infinity
  for (const x of xs) {
    if (!Number.isFinite(x)) continue
    if (x < lo) lo = x
    if (x > hi) hi = x
  }
  return Number.isFinite(lo) ? [lo, hi] : [0, 1]
}

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))
