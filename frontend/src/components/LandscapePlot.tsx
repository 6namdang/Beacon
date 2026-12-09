import { useMemo, useRef, useState } from 'react'
import type { DomainBlock, Residue } from '../api/types'
import { TIER_LABELS, tierColor } from '../lib/colors'
import { clamp, linear, ticks } from '../lib/scale'
import { fmtNum, fmtP } from '../lib/format'
import { useWidth } from '../hooks/useApi'

const M = { top: 14, right: 16, bottom: 46, left: 54 }
const H = 290
const DOMAIN_H = 16

type Metric = 'effect_meta' | 'z_meta' | 'priority_score'

const METRIC_LABEL: Record<Metric, string> = {
  effect_meta: 'consensus effect',
  z_meta: 'consensus z',
  priority_score: 'priority score',
}

export default function LandscapePlot({
  residues, domains, selected, onSelect, metric = 'effect_meta', onMetricChange,
}: {
  residues: Residue[]
  domains: DomainBlock[]
  selected: number | null
  onSelect: (pos: number | null) => void
  metric?: Metric
  onMetricChange?: (m: Metric) => void
}) {
  const [wrapRef, width] = useWidth<HTMLDivElement>()
  const svgRef = useRef<SVGSVGElement | null>(null)
  const [hover, setHover] = useState<Residue | null>(null)
  const [view, setView] = useState<[number, number] | null>(null)
  const [drag, setDrag] = useState<{ x0: number; x1: number } | null>(null)

  const L = residues.length ? Math.max(...residues.map((r) => r.protein_pos)) : 1
  const domain: [number, number] = view ?? [1, L]
  const w = Math.max(360, width || 760)
  const innerW = w - M.left - M.right
  const innerH = H - M.top - M.bottom

  const visible = useMemo(
    () => residues.filter((r) => r.protein_pos >= domain[0] && r.protein_pos <= domain[1]),
    [residues, domain],
  )

  const yExtent = useMemo(() => {
    const vals = residues.map((r) => Number(r[metric])).filter(Number.isFinite)
    if (!vals.length) return [-1, 1] as [number, number]
    const lo = Math.min(0, ...vals)
    const hi = Math.max(0, ...vals)
    const pad = (hi - lo) * 0.08 || 0.5
    return [lo - pad, hi + pad] as [number, number]
  }, [residues, metric])

  const x = linear(domain, [M.left, M.left + innerW])
  const y = linear(yExtent, [M.top + innerH, M.top])
  const y0 = y(0)
  const bandW = Math.max(1.2, innerW / Math.max(1, domain[1] - domain[0] + 1))

  const posFromClientX = (clientX: number) => {
    const rect = svgRef.current?.getBoundingClientRect()
    if (!rect) return null
    const px = clientX - rect.left
    if (px < M.left || px > M.left + innerW) return null
    return clamp(Math.round(x.invert(px)), domain[0], domain[1])
  }

  const byPos = useMemo(() => {
    const m = new Map<number, Residue>()
    residues.forEach((r) => m.set(r.protein_pos, r))
    return m
  }, [residues])

  const selectedDrivers = useMemo(() => {
    if (selected === null) return []
    const r = byPos.get(selected)
    if (!r || r.attribution !== 'inherited') return []
    return (r.driver_positions ?? [])
      .filter((d) => d >= domain[0] && d <= domain[1])
      .map((d) => ({ from: selected, to: d }))
  }, [selected, byPos, domain])

  const onMove = (e: React.MouseEvent) => {
    const p = posFromClientX(e.clientX)
    setHover(p ? byPos.get(p) ?? null : null)
    if (drag) setDrag({ ...drag, x1: e.clientX })
  }

  const endDrag = () => {
    if (drag) {
      const a = posFromClientX(Math.min(drag.x0, drag.x1))
      const b = posFromClientX(Math.max(drag.x0, drag.x1))
      if (a !== null && b !== null && b - a >= 4) setView([a, b])
    }
    setDrag(null)
  }

  const tickVals = ticks(yExtent[0], yExtent[1], 5)
  const xTicks = useMemo(() => {
    const span = domain[1] - domain[0]
    const step = span <= 40 ? 5 : span <= 120 ? 10 : span <= 400 ? 25 : span <= 1000 ? 100 : 250
    const out: number[] = []
    for (let v = Math.ceil(domain[0] / step) * step; v <= domain[1]; v += step) out.push(v)
    return out
  }, [domain])

  const dragRect = drag
    ? (() => {
        const rect = svgRef.current?.getBoundingClientRect()
        if (!rect) return null
        const a = clamp(Math.min(drag.x0, drag.x1) - rect.left, M.left, M.left + innerW)
        const b = clamp(Math.max(drag.x0, drag.x1) - rect.left, M.left, M.left + innerW)
        return { x: a, w: Math.max(0, b - a) }
      })()
    : null

  return (
    <div ref={wrapRef} className="relative select-none">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted">
          {(['consensus', 'structure_expanded', 'domain_expanded', 'nominal', 'not_covered'] as const)
            .map((t) => (
              <span key={t} className="inline-flex items-center gap-1.5">
                <i className="w-2.5 h-2.5 rounded-full" style={{ background: tierColor(t) }} />
                {TIER_LABELS[t]}
              </span>
            ))}
          <span className="inline-flex items-center gap-1.5"
                title="Every edit at this residue is silent: the effect belongs to a residue co-edited by the same guide.">
            <i className="w-2.5 h-2.5 rounded-full border border-muted bg-panel" />
            inherited
          </span>
        </div>
        <div className="flex items-center gap-2">
          {onMetricChange && (
            <select
              value={metric}
              onChange={(e) => onMetricChange(e.target.value as Metric)}
              className="text-[12px] border border-line rounded-md px-2 py-1 bg-panel"
              aria-label="Y axis metric"
            >
              {Object.entries(METRIC_LABEL).map(([k, v]) => (
                <option key={k} value={k}>{v}</option>
              ))}
            </select>
          )}
          {view && (
            <button onClick={() => setView(null)}
              className="text-[12px] border border-line rounded-md px-2 py-1 bg-panel hover:bg-hair">
              Reset zoom ({domain[0]}–{domain[1]})
            </button>
          )}
        </div>
      </div>

      <svg
        ref={svgRef}
        width={w}
        height={H + DOMAIN_H + 10}
        className="block cursor-crosshair"
        onMouseMove={onMove}
        onMouseLeave={() => { setHover(null); setDrag(null) }}
        onMouseDown={(e) => setDrag({ x0: e.clientX, x1: e.clientX })}
        onMouseUp={endDrag}
        onDoubleClick={() => setView(null)}
        role="img"
        aria-label={`Base-editing ${METRIC_LABEL[metric]} across residues ${domain[0]} to ${domain[1]}`}
      >
        {tickVals.map((t) => (
          <g key={t}>
            <line x1={M.left} x2={M.left + innerW} y1={y(t)} y2={y(t)}
                  stroke={t === 0 ? 'var(--color-line)' : 'var(--color-hair)'} />
            <text x={M.left - 8} y={y(t)} textAnchor="end" dominantBaseline="middle"
                  className="tnum" fontSize="10" fill="var(--color-muted)">
              {t > 0 ? `+${fmtNum(t, 1)}` : fmtNum(t, 1)}
            </text>
          </g>
        ))}

        {/* needles */}
        {visible.map((r) => {
          const v = Number(r[metric])
          const cx = x(r.protein_pos)
          if (!r.covered || !Number.isFinite(v)) {
            return (
              <rect key={r.protein_pos} x={cx - bandW / 2} y={y0 - 1.5}
                    width={Math.max(1, bandW * 0.8)} height={3}
                    fill="var(--color-uncovered)" className="pointer-events-none" />
            )
          }
          const tier = r.hit_tier ?? 'not_hit'
          const isHit = Boolean(r.is_hit)
          const inherited = isHit && r.attribution === 'inherited'
          const col = isHit ? tierColor(tier) : '#cfcbc7'
          const isSel = selected === r.protein_pos
          return (
            <g key={r.protein_pos} className="pointer-events-none">
              <line x1={cx} x2={cx} y1={y0} y2={y(v)} stroke={col}
                    strokeWidth={isSel ? 2.2 : isHit ? 1.5 : 1}
                    strokeDasharray={inherited ? '2 2' : undefined}
                    opacity={isHit ? 0.95 : 0.6} />
              <circle cx={cx} cy={y(v)} r={isSel ? 4.6 : isHit ? 3.2 : 1.8}
                      fill={isHit && !inherited ? col : 'white'} stroke={col}
                      strokeWidth={isHit && !inherited ? 0 : 1}
                      opacity={isHit ? 1 : 0.75} />
              {isSel && <circle cx={cx} cy={y(v)} r={8} fill="none" stroke={col} strokeOpacity={0.35} />}
            </g>
          )
        })}

        <line x1={M.left} x2={M.left + innerW} y1={y0} y2={y0} stroke="var(--color-faint)" />

        {/* Invisible full-height hit columns. A 1.5px needle is far too small to click
            reliably, so the whole column for a residue is the target. */}
        {visible.map((r) => (
          <rect
            key={`hit-${r.protein_pos}`}
            x={x(r.protein_pos) - bandW / 2}
            y={M.top}
            width={Math.max(2, bandW)}
            height={innerH}
            fill="transparent"
            className="cursor-pointer"
            onClick={(e) => {
              e.stopPropagation()
              onSelect(selected === r.protein_pos ? null : r.protein_pos)
            }}
          />
        ))}

        {/* Where the selected residue's statistic actually comes from. Shown on
            selection only — drawing every link at once would be unreadable. */}
        {selectedDrivers.map((d) => (
          <g key={`drv-${d.from}-${d.to}`}>
            <line x1={x(d.from)} x2={x(d.to)} y1={M.top + 6} y2={M.top + 6}
                  stroke="var(--color-ink)" strokeOpacity={0.5} strokeDasharray="3 2" />
            <circle cx={x(d.to)} cy={M.top + 6} r={3} fill="var(--color-ink)" fillOpacity={0.6} />
            <text x={x(d.to)} y={M.top + 1} textAnchor="middle" fontSize="9"
                  fill="var(--color-ink)" fillOpacity={0.75}>{d.to}</text>
          </g>
        ))}

        {hover && (
          <line x1={x(hover.protein_pos)} x2={x(hover.protein_pos)} y1={M.top} y2={M.top + innerH}
                stroke="var(--color-ink)" strokeOpacity={0.14} />
        )}
        {dragRect && dragRect.w > 1 && (
          <rect x={dragRect.x} y={M.top} width={dragRect.w} height={innerH}
                fill="var(--color-ink)" fillOpacity={0.06} stroke="var(--color-faint)" />
        )}

        {xTicks.map((t) => (
          <text key={t} x={x(t)} y={M.top + innerH + 16} textAnchor="middle" fontSize="10"
                className="tnum" fill="var(--color-muted)">{t}</text>
        ))}
        <text x={M.left + innerW / 2} y={M.top + innerH + 34} textAnchor="middle" fontSize="11"
              fill="var(--color-muted)">residue position</text>
        <text transform={`rotate(-90) translate(${-(M.top + innerH / 2)} 13)`} textAnchor="middle"
              fontSize="11" fill="var(--color-muted)">{METRIC_LABEL[metric]}</text>

        {/* domain track */}
        <g transform={`translate(0 ${H - 8})`}>
          <rect x={M.left} y={0} width={innerW} height={DOMAIN_H} rx={3} fill="var(--color-hair)" />
          {domains.map((d, i) => {
            const a = Math.max(d.start, domain[0])
            const b = Math.min(d.end, domain[1])
            if (b < a) return null
            const dx = x(a)
            const dw = Math.max(2, x(b) - x(a))
            return (
              <g key={`${d.name}-${i}`}>
                <rect x={dx} y={0} width={dw} height={DOMAIN_H} rx={3}
                      fill="var(--color-consensus)" fillOpacity={0.18}
                      stroke="var(--color-consensus)" strokeOpacity={0.3} />
                {dw > 60 && (
                  <text x={dx + dw / 2} y={DOMAIN_H / 2 + 3} textAnchor="middle" fontSize="9.5"
                        fill="var(--color-ink)" fillOpacity={0.75}>{d.name}</text>
                )}
                <title>{`${d.name} (${d.start}–${d.end})`}</title>
              </g>
            )
          })}
        </g>
      </svg>

      {hover && (
        <div
          className="pointer-events-none absolute z-20 bg-panel border border-line rounded-lg
                     shadow-lg px-3 py-2 text-[12px] animate-in-soft"
          style={{
            left: clamp(x(hover.protein_pos) + 10, 0, Math.max(0, w - 220)),
            top: 28,
            width: 210,
          }}
        >
          <div className="font-semibold">
            {hover.aa ?? '?'}{hover.protein_pos}
            {hover.domain && <span className="font-normal text-muted"> · {hover.domain}</span>}
          </div>
          {hover.covered ? (
            <dl className="mt-1 space-y-0.5 text-muted">
              <Row k="effect" v={fmtNum(hover.effect_meta, 2)} />
              <Row k="z" v={fmtNum(hover.z_meta, 2)} />
              <Row k="FDR" v={fmtP(hover.fdr_meta)} />
              <Row k="screens" v={hover.n_screens ?? '—'} />
              <Row k="tier" v={TIER_LABELS[hover.hit_tier ?? ''] ?? hover.hit_tier ?? '—'} />
              {hover.attribution === 'inherited' && (
                <Row k="attributed to"
                     v={hover.driver_positions?.length
                       ? hover.driver_positions.join(', ')
                       : 'no driver found'} />
              )}
              {hover.rsa !== null && <Row k="RSA" v={fmtNum(hover.rsa, 2)} />}
            </dl>
          ) : (
            <p className="mt-1 text-muted leading-snug">
              No guide in the library edits this residue.
            </p>
          )}
          {hover.attribution === 'inherited' && (
            <p className="mt-1 text-[11px] text-muted leading-snug">
              Every edit here is silent — this effect is not caused by {hover.aa ?? ''}
              {hover.protein_pos}.
            </p>
          )}
          <p className="mt-1.5 text-[11px] text-faint">Click to inspect · drag to zoom</p>
        </div>
      )}
    </div>
  )
}

const Row = ({ k, v }: { k: string; v: React.ReactNode }) => (
  <div className="flex justify-between gap-3">
    <dt>{k}</dt>
    <dd className="tnum text-ink">{v}</dd>
  </div>
)
