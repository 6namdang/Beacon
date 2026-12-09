export const TIER_COLORS: Record<string, string> = {
  consensus: 'var(--color-consensus)',
  structure_expanded: 'var(--color-expanded)',
  domain_expanded: 'var(--color-domainhit)',
  nominal: 'var(--color-nominal)',
  not_hit: '#d6d3d1',
  not_covered: 'var(--color-uncovered)',
}

export const TIER_LABELS: Record<string, string> = {
  consensus: 'Consensus',
  structure_expanded: 'Structure-expanded',
  domain_expanded: 'Domain-expanded',
  nominal: 'Nominal',
  not_hit: 'Not called',
  not_covered: 'Not covered',
}

export const tierColor = (t: string | null | undefined): string =>
  TIER_COLORS[t ?? 'not_covered'] ?? TIER_COLORS.not_hit

/** Blue (depleted) → white → red (enriched); `v` normalised to [-1, 1]. */
export function divergent(v: number): string {
  const t = Math.max(-1, Math.min(1, v))
  if (t < 0) {
    const k = -t
    return `rgb(${Math.round(255 - 226 * k)},${Math.round(255 - 177 * k)},${Math.round(255 - 39 * k)})`
  }
  const k = t
  return `rgb(${Math.round(255 - 70 * k)},${Math.round(255 - 227 * k)},${Math.round(255 - 227 * k)})`
}

/** Sequential ramp for burial / score heat (stone → teal). */
export function sequential(t: number): string {
  const k = Math.max(0, Math.min(1, t))
  return `rgb(${Math.round(245 - 230 * k)},${Math.round(245 - 127 * k)},${Math.round(244 - 134 * k)})`
}
