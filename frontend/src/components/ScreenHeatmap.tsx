import { useMemo, useState } from 'react'
import type { PerScreenPoint } from '../api/types'
import { divergent } from '../lib/colors'
import { fmtNum } from '../lib/format'
import { useWidth } from '../hooks/useApi'

const LABEL_W = 148
const ROW_H = 20
const PAD = 8

/**
 * One row per screen, before combination. The fastest way to see whether a
 * consensus call rests on every screen or is carried by a single one.
 */
export default function ScreenHeatmap({
  perScreen, screens, proteinLength, selected, onSelect,
}: {
  perScreen: PerScreenPoint[]
  screens: string[]
  proteinLength: number
  selected: number | null
  onSelect: (pos: number) => void
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<{ screen: string; pos: number; v: number } | null>(null)

  const w = Math.max(420, width || 760)
  const plotW = w - LABEL_W - PAD * 2

  const { grid, vmax } = useMemo(() => {
    const g = new Map<string, Map<number, number>>()
    let max = 0
    for (const p of perScreen) {
      const v = p.effect ?? p.z
      if (v === null || v === undefined || !Number.isFinite(Number(v))) continue
      const val = Number(v)
      if (!g.has(p.screen_id)) g.set(p.screen_id, new Map())
      g.get(p.screen_id)!.set(p.protein_pos, val)
      max = Math.max(max, Math.abs(val))
    }
    return { grid: g, vmax: max || 1 }
  }, [perScreen])

  const rows = screens.length ? screens : [...grid.keys()]
  if (!rows.length) {
    return <p className="text-[13px] text-muted">No per-screen values for this run.</p>
  }

  const cellW = plotW / Math.max(1, proteinLength)
  const h = rows.length * ROW_H + 34

  return (
    <div ref={ref} className="relative">
      <svg width={w} height={h} className="block">
        {rows.map((s, i) => {
          const row = grid.get(s)
          return (
            <g key={s} transform={`translate(0 ${i * ROW_H})`}>
              <text x={LABEL_W - 10} y={ROW_H / 2 + 4} textAnchor="end" fontSize="10.5"
                    fill="var(--color-muted)" className="font-mono">
                {s.length > 22 ? `${s.slice(0, 21)}…` : s}
              </text>
              <rect x={LABEL_W} y={1} width={plotW} height={ROW_H - 3} fill="var(--color-hair)" />
              {row && [...row.entries()].map(([pos, v]) => (
                <rect
                  key={pos}
                  x={LABEL_W + (pos - 1) * cellW}
                  y={1}
                  width={Math.max(1, cellW)}
                  height={ROW_H - 3}
                  fill={divergent(v / vmax)}
                  onMouseEnter={() => setHover({ screen: s, pos, v })}
                  onMouseLeave={() => setHover(null)}
                  onClick={() => onSelect(pos)}
                  className="cursor-pointer"
                />
              ))}
              {selected !== null && (
                <rect x={LABEL_W + (selected - 1) * cellW - 0.5} y={0}
                      width={Math.max(2, cellW + 1)} height={ROW_H - 1}
                      fill="none" stroke="var(--color-ink)" strokeWidth={1} strokeOpacity={0.6} />
              )}
            </g>
          )
        })}

        {/* colour key */}
        <g transform={`translate(${LABEL_W} ${rows.length * ROW_H + 12})`}>
          <defs>
            <linearGradient id="bc-heat" x1="0" x2="1">
              <stop offset="0%" stopColor={divergent(-1)} />
              <stop offset="50%" stopColor={divergent(0)} />
              <stop offset="100%" stopColor={divergent(1)} />
            </linearGradient>
          </defs>
          <rect x={0} y={0} width={120} height={8} fill="url(#bc-heat)" stroke="var(--color-line)" />
          <text x={-6} y={8} textAnchor="end" fontSize="9.5" fill="var(--color-muted)">effect</text>
          <text x={0} y={20} fontSize="9.5" className="tnum" fill="var(--color-muted)">−{fmtNum(vmax, 1)}</text>
          <text x={120} y={20} textAnchor="end" fontSize="9.5" className="tnum"
                fill="var(--color-muted)">+{fmtNum(vmax, 1)}</text>
          <text x={140} y={8} fontSize="9.5" fill="var(--color-faint)">
            depleted ← → enriched
          </text>
        </g>
      </svg>

      {hover && (
        <div className="pointer-events-none absolute z-20 bg-panel border border-line rounded-md
                        shadow-md px-2.5 py-1.5 text-[11.5px] animate-in-soft"
             style={{ left: Math.min(LABEL_W + (hover.pos - 1) * cellW, w - 180), top: -6 }}>
          <span className="font-mono">{hover.screen}</span>
          <span className="text-muted"> · residue </span>
          <span className="tnum font-medium">{hover.pos}</span>
          <span className="text-muted"> · effect </span>
          <span className="tnum font-medium">{fmtNum(hover.v, 2)}</span>
        </div>
      )}
    </div>
  )
}
