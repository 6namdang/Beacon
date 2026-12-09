import { api } from '../api/client'
import { useAsync } from '../hooks/useApi'
import { Badge, ErrorNote, Spinner } from './ui'

/** The pipeline's own default gate; shown so the bar's cut has a meaning. */
const AUC_GATE = 0.6

const FLAG_LABEL: Record<string, string> = {
  low_replicate_correlation: 'replicates agree weakly',
  weak_control_separation: 'controls barely separate',
  few_positive_controls: 'few positive controls',
  few_negative_controls: 'few negative controls',
  few_guides: 'few guides',
}

/**
 * Control AUC is the one number that decides whether a screen joins the consensus,
 * and in the full QC table it is the fourteenth column of twenty-six. This puts it
 * first, on a scale that shows what the value means rather than just its digits.
 */
export default function QcPanel({ runId }: { runId: string }) {
  const qc = useAsync(() => api.table(runId, 'qc', { limit: 200 }), [runId])

  if (qc.loading) return <Spinner label="Loading QC…" />
  if (qc.error) return <ErrorNote error={qc.error} onRetry={qc.reload} />
  const rows = qc.data?.rows ?? []
  if (!rows.length) return <p className="text-[13px] text-muted">No QC rows for this run.</p>

  return (
    <div>
      <ul className="space-y-2.5">
        {rows.map((r, i) => {
          const auc = Number(r.control_auc)
          const has = Number.isFinite(auc)
          const pass = r.qc_pass === true || r.qc_pass === 'True'
          // The informative range is 0.5 (no separation) to 1.0 (clean separation);
          // below 0.5 means the controls separated backwards, so the bar pins at zero.
          const frac = has ? Math.max(0, Math.min(1, (auc - 0.5) / 0.5)) : 0
          const flags = String(r.qc_flags ?? '').split(';').filter(Boolean)
          // qc_reason is the pipeline's single authoritative statement of why a
          // screen was gated out; the flags are advisory notes alongside it.
          const reason = String(r.qc_reason ?? '').trim()
          return (
            <li key={i}
                className="grid grid-cols-[minmax(0,11rem)_minmax(0,1fr)_auto] items-start gap-3">
              <div className="min-w-0">
                <p className="font-mono text-[12px] truncate" title={String(r.screen_id)}>
                  {String(r.screen_id)}
                </p>
                <p className="text-[10.5px] text-muted truncate">
                  {[r.editor, r.cell_line, r.selection].filter(Boolean).join(' · ')}
                </p>
              </div>

              <div className="min-w-0">
                <div className="relative h-3.5 bg-hair rounded-sm overflow-hidden">
                  <div
                    className="absolute inset-y-0 left-0"
                    style={{
                      // A measured value always shows something: a screen at 0.377 is
                      // a failure that was observed, not a number that is missing.
                      width: has ? `${Math.max(frac * 100, 1.5)}%` : 0,
                      background: pass ? 'var(--color-consensus)' : 'var(--color-bad)',
                      opacity: 0.75,
                    }}
                  />
                  <div
                    className="absolute inset-y-0 w-px bg-ink/45"
                    style={{ left: `${((AUC_GATE - 0.5) / 0.5) * 100}%` }}
                    title={`gate: ${AUC_GATE}`}
                  />
                </div>
                <div className="flex justify-between text-[9.5px] text-faint mt-0.5">
                  <span>0.5 no separation</span>
                  <span>1.0 clean</span>
                </div>
              </div>

              <div className="text-right w-[13rem] shrink-0">
                <span className="tnum text-[13px] font-medium">
                  {has ? auc.toFixed(3) : '—'}
                </span>
                <div className="mt-0.5">
                  <Badge color={pass ? 'var(--color-ok)' : 'var(--color-bad)'}>
                    {pass ? 'used' : 'excluded'}
                  </Badge>
                </div>
                {reason && (
                  <p className="text-[10px] text-bad mt-0.5 text-right leading-snug">
                    {reason}
                  </p>
                )}
                {flags.length > 0 && (
                  <p className="text-[10px] text-muted mt-0.5 text-right leading-snug">
                    <span className="text-faint">
                      {pass ? 'noted, not disqualifying: ' : 'also noted: '}
                    </span>
                    {flags.map((f) => FLAG_LABEL[f] ?? f.replace(/_/g, ' ')).join(' · ')}
                  </p>
                )}
              </div>
            </li>
          )
        })}
      </ul>

      <p className="text-[11.5px] text-muted mt-4 leading-relaxed border-t border-hair pt-3">
        <strong className="text-ink">Control AUC</strong> is how well a screen separates
        nonsense and splice-disrupting guides from silent and non-targeting ones:
        <strong className="text-ink"> 1.0</strong> is clean separation,
        <strong className="text-ink"> 0.5</strong> is none. A screen below the marked gate
        of {AUC_GATE} is dropped from the consensus — it would contribute noise, not
        evidence. Replicate correlation is reported but gated loosely: in a tiling library
        it sits at 0.1–0.4 even in screens that worked, so it is a weak signal on its own.
      </p>
      <p className="text-[11.5px] text-muted mt-2 leading-relaxed">
        Only the reason shown in red excludes a screen. The notes beside each verdict are
        observations that colour it without deciding it, so a screen can carry one and
        still be used — the gate reads the <em>mean</em> replicate correlation while the
        note reads the <em>minimum</em>, which is why one weak replicate of three is
        visible here without being fatal.
      </p>
    </div>
  )
}
