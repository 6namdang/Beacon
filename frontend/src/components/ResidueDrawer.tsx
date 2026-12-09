import { useEffect } from 'react'
import { api } from '../api/client'
import type { Residue } from '../api/types'
import { useAsync } from '../hooks/useApi'
import { TIER_LABELS, tierColor } from '../lib/colors'
import { columnLabel, fmtNum, fmtP } from '../lib/format'
import { Badge, Button, ErrorNote, Spinner } from './ui'

/** Renders the narrator's light markdown (### head, **bold**, *italic*) safely. */
function Narrative({ text }: { text: string }) {
  const blocks = text.split(/\n{2,}/).filter(Boolean)
  return (
    <div className="space-y-2">
      {blocks.map((b, i) => {
        if (b.startsWith('###')) {
          return <h4 key={i} className="text-[13px] font-semibold mt-1">{b.replace(/^#+\s*/, '')}</h4>
        }
        const parts = b.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g).filter(Boolean)
        return (
          <p key={i} className="text-[12.5px] leading-relaxed text-ink/85">
            {parts.map((p, j) => {
              if (p.startsWith('**') && p.endsWith('**')) {
                return <strong key={j} className="font-semibold text-ink">{p.slice(2, -2)}</strong>
              }
              if (p.startsWith('*') && p.endsWith('*')) {
                return <em key={j}>{p.slice(1, -1)}</em>
              }
              return <span key={j}>{p}</span>
            })}
          </p>
        )
      })}
    </div>
  )
}

const FEATURE_ROWS: [string, string][] = [
  ['rsa', 'Solvent accessibility'],
  ['ss3', 'Secondary structure'],
  ['depth', 'Residue depth (Å)'],
  ['contact_number', 'Contacts within 10 Å'],
  ['dist_ligand', 'Distance to ligand (Å)'],
  ['dist_interface', 'Distance to interface (Å)'],
  ['plddt', 'pLDDT'],
  ['destab_score', 'Destabilisation prior'],
  ['conservation', 'Conservation'],
]

export default function ResidueDrawer({
  runId, pos, residue, onClose, onNavigate, onGoto,
}: {
  runId: string
  pos: number
  residue?: Residue
  onClose: () => void
  onNavigate?: (delta: number) => void
  /** Jump straight to another residue, e.g. the driver of an inherited hit. */
  onGoto?: (pos: number) => void
}) {
  const state = useAsync(() => api.residue(runId, pos), [runId, pos])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      if (e.key === 'ArrowRight') onNavigate?.(1)
      if (e.key === 'ArrowLeft') onNavigate?.(-1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose, onNavigate])

  const bundle = state.data?.bundle ?? {}
  const features: Record<string, unknown> = bundle.structure ?? bundle.features ?? {}

  return (
    <aside
      className="fixed inset-y-0 right-0 w-full sm:w-[460px] bg-panel border-l border-line
                 shadow-2xl z-40 flex flex-col animate-in-soft"
      role="dialog"
      aria-label={`Residue ${pos} detail`}
    >
      <header className="px-5 py-3.5 border-b border-line flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="text-[16px] font-semibold tracking-tight">
              {residue?.aa ?? bundle.aa ?? ''}{pos}
            </h3>
            {residue?.hit_tier && residue.hit_tier !== 'not_covered' && (
              <Badge color={tierColor(residue.hit_tier)}>
                {TIER_LABELS[residue.hit_tier] ?? residue.hit_tier}
              </Badge>
            )}
          </div>
          {residue?.domain && <p className="text-[12px] text-muted mt-0.5 truncate">{residue.domain}</p>}
        </div>
        <div className="flex items-center gap-1 shrink-0">
          {onNavigate && (
            <>
              <Button size="sm" variant="ghost" onClick={() => onNavigate(-1)} aria-label="Previous residue">←</Button>
              <Button size="sm" variant="ghost" onClick={() => onNavigate(1)} aria-label="Next residue">→</Button>
            </>
          )}
          <Button size="sm" variant="ghost" onClick={onClose} aria-label="Close">✕</Button>
        </div>
      </header>

      <div className="flex-1 overflow-y-auto thin-scroll px-5 py-4 space-y-5">
        {state.loading && <Spinner label="Building evidence…" />}
        {state.error && <ErrorNote error={state.error} onRetry={state.reload} />}

        {state.data && (
          <>
            {residue?.attribution === 'inherited' && (
              <div className="border border-warn/40 bg-warn/5 rounded-lg px-3 py-2.5">
                <p className="text-[12.5px] font-medium text-ink">
                  These numbers are not this residue's.
                </p>
                <p className="text-[12px] text-muted mt-1 leading-relaxed">
                  Every edit reaching {residue.aa ?? ''}{pos} is silent, so it cannot itself
                  cause a phenotype. The statistics below come from the guide, which also
                  edits{' '}
                  {residue.driver_positions?.length ? (
                    residue.driver_positions.map((d, i) => (
                      <span key={d}>
                        {i > 0 && ', '}
                        <button onClick={() => onGoto?.(d)}
                                className="underline underline-offset-2 text-ink hover:text-consensus">
                          residue {d}
                        </button>
                      </span>
                    ))
                  ) : (
                    <span className="text-ink">no residue with a coding change</span>
                  )}
                  {residue.driver_positions?.length
                    ? ', which does change the protein.'
                    : ' — so no driver was found, and the signal is unexplained.'}
                </p>
              </div>
            )}

            {residue?.covered ? (
              <div className="grid grid-cols-3 gap-2">
                <Mini label="effect" value={fmtNum(residue.effect_meta, 2)} />
                <Mini label="z" value={fmtNum(residue.z_meta, 2)} />
                <Mini label="FDR" value={fmtP(residue.fdr_meta)} />
                <Mini label="screens" value={residue.n_screens ?? '—'} />
                <Mini label="concordant" value={fmtNum(residue.frac_concordant, 2)} />
                <Mini label="spatial z" value={fmtNum(residue.spatial_z, 2)} />
              </div>
            ) : (
              <p className="text-[12.5px] text-muted bg-canvas border border-line rounded-lg px-3 py-2">
                No guide in this library edits residue {pos}, so it carries no screen
                evidence. It is shown for coverage, not as a negative result.
              </p>
            )}

            {state.data.narrative && (
              <section>
                <h4 className="text-[11px] uppercase tracking-wide text-muted mb-1.5">Interpretation</h4>
                <Narrative text={state.data.narrative} />
              </section>
            )}

            <section>
              <h4 className="text-[11px] uppercase tracking-wide text-muted mb-1.5">
                Structure &amp; features
              </h4>
              <dl className="text-[12.5px] divide-y divide-hair border border-line rounded-lg overflow-hidden">
                {FEATURE_ROWS.map(([k, label]) => {
                  const v = (features as any)[k] ?? (residue as any)?.[k]
                  if (v === null || v === undefined || v === '') return null
                  return (
                    <div key={k} className="flex justify-between gap-3 px-3 py-1.5">
                      <dt className="text-muted">{label}</dt>
                      <dd className="tnum">{typeof v === 'number' ? fmtNum(v, 3) : String(v)}</dd>
                    </div>
                  )
                })}
              </dl>
            </section>

            {state.data.edits.length > 0 && (
              <section>
                <h4 className="text-[11px] uppercase tracking-wide text-muted mb-1.5">
                  Predicted edits at this residue ({state.data.edits.length})
                </h4>
                <div className="border border-line rounded-lg overflow-x-auto thin-scroll">
                  <table className="w-full text-[12px]">
                    <thead className="bg-canvas">
                      <tr>
                        {['guide_id', 'editor', 'consequence', 'hgvs_p', 'grantham'].map((c) => (
                          <th key={c} className="text-left font-medium text-muted px-2 py-1.5
                                                 border-b border-line whitespace-nowrap">
                            {columnLabel(c)}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {state.data.edits.slice(0, 20).map((e, i) => (
                        <tr key={i} className="border-b border-hair last:border-0">
                          {['guide_id', 'editor', 'consequence', 'hgvs_p', 'grantham'].map((c) => (
                            <td key={c} className="px-2 py-1 whitespace-nowrap">
                              {e[c] === null || e[c] === undefined || e[c] === ''
                                ? <span className="text-faint">—</span>
                                : typeof e[c] === 'number'
                                  ? <span className="tnum">{fmtNum(e[c], 1)}</span>
                                  : String(e[c])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {state.data.per_screen.length > 0 && (
              <section>
                <h4 className="text-[11px] uppercase tracking-wide text-muted mb-1.5">
                  Per-screen evidence
                </h4>
                <ul className="space-y-1">
                  {state.data.per_screen.map((s, i) => {
                    const eff = Number(s.effect ?? s.z ?? 0)
                    const mag = Math.min(1, Math.abs(eff) / 4)
                    return (
                      <li key={i} className="flex items-center gap-2 text-[12px]">
                        <span className="font-mono text-muted w-40 truncate" title={String(s.screen_id)}>
                          {String(s.screen_id)}
                        </span>
                        <span className="flex-1 h-3 bg-hair rounded-sm relative overflow-hidden">
                          <span
                            className="absolute top-0 bottom-0"
                            style={{
                              background: eff < 0 ? 'var(--color-depleted)' : 'var(--color-enriched)',
                              width: `${mag * 50}%`,
                              left: eff < 0 ? `${50 - mag * 50}%` : '50%',
                            }}
                          />
                          <span className="absolute inset-y-0 left-1/2 w-px bg-faint" />
                        </span>
                        <span className="tnum w-12 text-right">{fmtNum(eff, 2)}</span>
                      </li>
                    )
                  })}
                </ul>
              </section>
            )}
          </>
        )}
      </div>
    </aside>
  )
}

const Mini = ({ label, value }: { label: string; value: React.ReactNode }) => (
  <div className="bg-canvas border border-line rounded-lg px-2.5 py-1.5">
    <div className="text-[14px] font-semibold tnum leading-tight">{value}</div>
    <div className="text-[10px] uppercase tracking-wide text-muted mt-0.5">{label}</div>
  </div>
)
