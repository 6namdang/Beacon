import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api, subscribeRun } from '../api/client'
import type { Residue, RunDetail } from '../api/types'
import { useAsync } from '../hooks/useApi'
import { fmtDuration, fmtNum, fmtPct, titleCase } from '../lib/format'
import DataTable from '../components/DataTable'
import QcPanel from '../components/QcPanel'
import LandscapePlot from '../components/LandscapePlot'
import ResidueDrawer from '../components/ResidueDrawer'
import ScreenHeatmap from '../components/ScreenHeatmap'
import StructureViewer from '../components/StructureViewer'
import {
  Button, ErrorNote, Info, Panel, Progress, Spinner, Stat, StatusDot,
} from '../components/ui'

type Tab = 'overview' | 'structure' | 'hits' | 'edits' | 'features' | 'screens' | 'method'

const TABS: [Tab, string][] = [
  ['overview', 'Overview'],
  ['structure', '3D structure'],
  ['hits', 'Hits'],
  ['edits', 'Edits'],
  ['features', 'Features'],
  ['screens', 'Screens & QC'],
  ['method', 'Method & log'],
]

export default function Explorer() {
  const { runId = '' } = useParams()
  const [params, setParams] = useSearchParams()
  const [tab, setTab] = useState<Tab>((params.get('tab') as Tab) || 'overview')
  const [selected, setSelected] = useState<number | null>(
    params.get('residue') ? Number(params.get('residue')) : null,
  )
  const [metric, setMetric] = useState<'effect_meta' | 'z_meta' | 'priority_score'>('effect_meta')
  const [ownOnly, setOwnOnly] = useState(false)
  const [allTested, setAllTested] = useState(false)
  const [live, setLive] = useState<{ status: string; stage: string; progress: number } | null>(null)

  const run = useAsync<RunDetail>(() => api.getRun(runId), [runId])
  const status = live?.status ?? run.data?.status
  const done = status === 'succeeded'

  // follow progress while the run is in flight, then refresh once
  useEffect(() => {
    if (!runId || !run.data) return
    if (run.data.status === 'succeeded' || run.data.status === 'failed') return
    const stop = subscribeRun(runId, (e) => {
      setLive(e)
      if (e.status === 'succeeded' || e.status === 'failed' || e.status === 'cancelled') {
        stop()
        run.reload()
      }
    })
    return stop
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId, run.data?.status])

  const landscape = useAsync(() => api.landscape(runId), [runId, done], Boolean(done))
  const structure = useAsync(
    () => api.structure(runId).catch(() => ''), [runId, done], Boolean(done),
  )

  useEffect(() => {
    const next = new URLSearchParams(params)
    next.set('tab', tab)
    if (selected !== null) next.set('residue', String(selected))
    else next.delete('residue')
    setParams(next, { replace: true })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab, selected])

  const residues = landscape.data?.residues ?? []
  const byPos = useMemo(() => {
    const m = new Map<number, Residue>()
    residues.forEach((r) => m.set(r.protein_pos, r))
    return m
  }, [residues])

  const navigate = useCallback((delta: number) => {
    setSelected((cur) => {
      if (cur === null) return cur
      const L = landscape.data?.protein_length ?? 0
      return Math.max(1, Math.min(L, cur + delta))
    })
  }, [landscape.data?.protein_length])

  if (run.loading) return <div className="p-8"><Spinner label="Loading run…" /></div>
  if (run.error) return <div className="p-8"><ErrorNote error={run.error} onRetry={run.reload} /></div>
  if (!run.data) return null

  const r = run.data
  const s = r.summary ?? {}
  const tiers = (s.tier_counts ?? {}) as Record<string, number>

  return (
    <div className="max-w-[1400px] mx-auto px-6 py-6">
      <header className="flex items-start justify-between gap-4 flex-wrap mb-5">
        <div className="min-w-0">
          <Link to={`/projects/${r.project_id}`} className="text-[12px] text-muted hover:text-ink">
            ← Back to project
          </Link>
          <h1 className="text-2xl font-semibold tracking-tight mt-1">
            {s.gene || 'Run'}{' '}
            <span className="text-muted font-normal text-[15px] font-mono">{s.transcript_id}</span>
          </h1>
          <p className="text-[12.5px] text-muted mt-0.5">
            {r.label} · {fmtDuration(r.duration_s)}
            {typeof s.protein_length === 'number' && ` · ${s.protein_length} aa`}
            {landscape.data && ` · ${landscape.data.n_covered}/${landscape.data.protein_length} residues covered`}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusDot status={status ?? 'queued'} />
          {done && s.has_report && (
            <a href={api.reportUrl(runId)} target="_blank" rel="noreferrer">
              <Button size="sm">Static report ↗</Button>
            </a>
          )}
        </div>
      </header>

      {(status === 'running' || status === 'queued') && (
        <Panel className="mb-5">
          <div className="flex items-center gap-4">
            <Spinner />
            <div className="flex-1">
              <p className="text-[13px] font-medium">{titleCase(live?.stage ?? r.stage)}</p>
              <div className="mt-2"><Progress value={live?.progress ?? r.progress} /></div>
            </div>
            <Button size="sm" variant="danger" onClick={() => api.cancelRun(runId).then(run.reload)}>
              Cancel
            </Button>
          </div>
        </Panel>
      )}

      {status === 'failed' && (
        <Panel className="mb-5">
          <ErrorNote error={r.error ?? 'The run failed.'} />
          <pre className="mt-3 text-[11px] bg-canvas border border-line rounded-lg p-3
                          overflow-x-auto thin-scroll whitespace-pre-wrap">{r.log.slice(-2500)}</pre>
        </Panel>
      )}

      {done && (
        <>
          <nav className="flex gap-1 border-b border-line mb-5 overflow-x-auto thin-scroll">
            {TABS.map(([k, label]) => (
              <button key={k} onClick={() => setTab(k)}
                className={`px-3 py-2 text-[13px] border-b-2 -mb-px whitespace-nowrap transition ${
                  tab === k
                    ? 'border-ink text-ink font-medium'
                    : 'border-transparent text-muted hover:text-ink'
                }`}>
                {label}
              </button>
            ))}
          </nav>

          {tab === 'overview' && (
            <div className="space-y-5">
              <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
                <Stat label="residues tested" value={landscape.data?.n_covered ?? '—'}
                      hint={`of ${s.protein_length ?? '—'} in the protein`} />
                <Stat label="hits called" value={s.n_hits ?? 0} />
                <Stat label="consensus" value={tiers.consensus ?? 0} />
                <Stat label="inherited" value={landscape.data?.n_inherited ?? 0}
                      tone={landscape.data?.n_inherited ? 'warn' : 'ink'}
                      hint="effect caused by a co-edited residue" />
                <Stat label="structure-expanded" value={tiers.structure_expanded ?? 0} />
                <Stat label="screens used" value={s.n_screens ?? 0}
                      tone={Number(s.n_screens_failing_qc) > 0 ? 'warn' : 'ink'}
                      hint={Number(s.n_screens_failing_qc) > 0
                        ? `${s.n_screens_failing_qc} failed QC` : undefined} />
              </div>

              {Array.isArray(s.warnings) && s.warnings.length > 0 && (
                <Panel title="Notes from the pipeline">
                  <ul className="text-[12.5px] text-muted space-y-1 list-disc pl-4">
                    {(s.warnings as string[]).map((w, i) => <li key={i}>{w}</li>)}
                  </ul>
                </Panel>
              )}

              <Panel title="Editing landscape"
                     subtitle="Each needle is one residue. Click to inspect, drag to zoom, double-click to reset.">
                {landscape.loading && <Spinner label="Loading landscape…" />}
                {landscape.error && <ErrorNote error={landscape.error} onRetry={landscape.reload} />}
                {landscape.data && (
                  <LandscapePlot
                    residues={residues}
                    domains={landscape.data.domains}
                    selected={selected}
                    onSelect={setSelected}
                    metric={metric}
                    onMetricChange={setMetric}
                  />
                )}
              </Panel>

              <Panel title="Per-screen effects"
                     subtitle="Before combination — shows whether a consensus call rests on one screen or all of them.">
                {landscape.data && (
                  <ScreenHeatmap
                    perScreen={landscape.data.per_screen}
                    screens={landscape.data.screens}
                    proteinLength={landscape.data.protein_length}
                    selected={selected}
                    onSelect={setSelected}
                  />
                )}
              </Panel>

              <div className="grid md:grid-cols-2 gap-5">
                <Panel className="min-w-0" title="Mechanism of the hits"
                       subtitle="Separating loss of the gene product from fold destabilisation and functional-site disruption.">
                  <MechanismBars counts={(s.mechanism_counts ?? {}) as Record<string, number>} />
                  <dl className="mt-3 text-[12.5px] space-y-1">
                    <Row k="Overall read" v={String(s.unfolding_vs_function ?? '—')} />
                    <Row k="Destabilising fraction" v={fmtPct(s.frac_destabilizing, 0)} />
                    <Row k="At a functional site" v={fmtPct(s.frac_functional_site, 0)} />
                    <Row k="Recapitulate a known variant"
                         v={String(s.n_hit_edits_recapitulating_known ?? 0)} />
                    <Row k="Carry a resistance variant"
                         v={String(s.n_hit_residues_with_resistance ?? 0)} />
                  </dl>
                </Panel>

                <Panel className="min-w-0" title="Feature enrichment"
                       subtitle="Which protein features mark an impactful edit.">
                  <DataTable runId={runId} name="enrichment" initialSort="p_value"
                             initialOrder="asc" pageSize={8} />
                </Panel>
              </div>
            </div>
          )}

          {tab === 'structure' && (
            <div className="grid lg:grid-cols-[1.4fr_1fr] gap-5 items-start">
              <Panel className="min-w-0" title="Structure"
                     subtitle="Coloured by the cross-screen result.">
                <StructureViewer
                  pdbText={structure.data || null}
                  residues={residues}
                  selected={selected}
                  onSelect={setSelected}
                  height={520}
                />
              </Panel>
              <Panel className="min-w-0" title="Spatial hotspots"
                     subtitle="Residues whose 3D neighbourhood is enriched for strong effects, even where the residue alone misses the FDR cut.">
                <DataTable runId={runId} name="spatial" initialSort="spatial_z" initialOrder="asc"
                           pageSize={12} highlightPos={selected}
                           onRowClick={(row) => setSelected(Number(row.protein_pos))} />
              </Panel>
            </div>
          )}

          {tab === 'hits' && (
            <Panel
              title="Consensus hits"
              subtitle="Click a row to open the full evidence for that residue."
              actions={
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-muted">
                  {landscape.data && landscape.data.n_inherited > 0 && (
                    <label className="flex items-center gap-1.5">
                      <input type="checkbox" checked={ownOnly}
                             onChange={(e) => setOwnOnly(e.target.checked)} />
                      Causes its own effect
                      <Info text={`${landscape.data.n_inherited} called hits inherit their statistics from a residue co-edited by the same guide and cannot themselves cause a phenotype. Ranking by priority alone puts them among your top hits.`} />
                    </label>
                  )}
                  <label className="flex items-center gap-1.5">
                    <input type="checkbox" checked={allTested}
                           onChange={(e) => setAllTested(e.target.checked)} />
                    Show every tested residue
                    <Info text="hits.csv carries a row for every residue the library reached, called or not. Unchecked, this lists only the residues called as hits." />
                  </label>
                </div>
              }
            >
              <DataTable runId={runId} name="hits" initialSort="priority_score" initialOrder="desc"
                         pageSize={25} highlightPos={selected}
                         pinned={['protein_pos', 'hit_tier', 'attribution', 'driver_positions',
                                  'priority_score', 'effect_meta', 'fdr_meta', 'n_screens']}
                         where={{
                           ...(allTested ? {} : { is_hit: true }),
                           ...(ownOnly ? { attribution: 'own' } : {}),
                         }}
                         onRowClick={(row) => setSelected(Number(row.protein_pos))} />
            </Panel>
          )}

          {tab === 'edits' && (
            <div className="space-y-5">
              <Panel title="Predicted edits"
                     subtitle="Every guide × editor × edited base, with its protein consequence.">
                <DataTable runId={runId} name="variants" initialSort="protein_pos" initialOrder="asc"
                           pageSize={25} highlightPos={selected}
                           onRowClick={(row) => setSelected(Number(row.protein_pos))} />
              </Panel>
              <Panel title="Library composition" subtitle="What each editor reaches in this library.">
                <DataTable runId={runId} name="library_summary" pageSize={10} />
              </Panel>
              <Panel title="Overlap with catalogued variants"
                     subtitle="Edits that exactly recapitulate a known pathogenic or resistance variant.">
                <DataTable runId={runId} name="known_overlap" pageSize={15}
                           onRowClick={(row) => setSelected(Number(row.protein_pos))} />
              </Panel>
            </div>
          )}

          {tab === 'features' && (
            <div className="space-y-5">
              <Panel title="Residue features"
                     subtitle="The sequence, structure and annotation matrix every test runs on.">
                <DataTable runId={runId} name="residue_features" initialSort="protein_pos"
                           initialOrder="asc" pageSize={25} highlightPos={selected}
                           onRowClick={(row) => setSelected(Number(row.protein_pos))} />
              </Panel>
              <div className="grid md:grid-cols-2 gap-5">
                <Panel className="min-w-0" title="Multivariate importance"
                       subtitle="Permutation importance from a cross-validated model.">
                  <DataTable runId={runId} name="model_importance" initialSort="permutation_importance"
                             initialOrder="desc" pageSize={12} />
                </Panel>
                <Panel className="min-w-0" title="Categorical enrichment">
                  <DataTable runId={runId} name="categorical" initialSort="p_value"
                             initialOrder="asc" pageSize={12} />
                </Panel>
              </div>
            </div>
          )}

          {tab === 'screens' && (
            <div className="space-y-5">
              <Panel title="Screen QC"
                     subtitle="Control separation is the primary gate: can the screen tell loss-of-function guides from controls?">
                <QcPanel runId={runId} />
              </Panel>
              <Panel title="All QC metrics" subtitle="Every column the QC stage computes.">
                <DataTable runId={runId} name="qc" pageSize={15} />
              </Panel>
              <Panel title="Per-residue, per-screen values">
                <DataTable runId={runId} name="per_screen" initialSort="protein_pos"
                           initialOrder="asc" pageSize={20} highlightPos={selected}
                           onRowClick={(row) => setSelected(Number(row.protein_pos))} />
              </Panel>
            </div>
          )}

          {tab === 'method' && (
            <div className="space-y-5">
              {s.benchmark && Object.keys(s.benchmark).length > 0 && (
                <Panel title="Benchmark against ground truth">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    {Object.entries(s.benchmark as Record<string, unknown>)
                      .filter(([, v]) => typeof v === 'number')
                      .slice(0, 8)
                      .map(([k, v]) => (
                        <Stat key={k} label={k.replace(/_/g, ' ')} value={fmtNum(v, 3)} />
                      ))}
                  </div>
                </Panel>
              )}
              <Panel title="Stage timings">
                <ul className="text-[12.5px] space-y-1">
                  {Object.entries((s.timings ?? {}) as Record<string, number>).map(([k, v]) => (
                    <li key={k} className="flex justify-between border-b border-hair py-1 last:border-0">
                      <span className="text-muted">{titleCase(k)}</span>
                      <span className="tnum">{v.toFixed(2)}s</span>
                    </li>
                  ))}
                </ul>
              </Panel>
              <Panel title="Run configuration">
                <pre className="text-[11px] bg-canvas border border-line rounded-lg p-3
                                overflow-x-auto thin-scroll max-h-80">
{JSON.stringify(r.config, null, 2)}
                </pre>
              </Panel>
              <Panel title="Pipeline log">
                <pre className="text-[11px] bg-canvas border border-line rounded-lg p-3
                                overflow-x-auto thin-scroll max-h-80 whitespace-pre-wrap">{r.log}</pre>
              </Panel>
            </div>
          )}
        </>
      )}

      {selected !== null && done && (
        <ResidueDrawer runId={runId} pos={selected} residue={byPos.get(selected)}
                       onClose={() => setSelected(null)} onNavigate={navigate}
                       onGoto={setSelected} />
      )}
    </div>
  )
}

const Row = ({ k, v }: { k: string; v: string }) => (
  <div className="flex justify-between gap-3 border-b border-hair py-1 last:border-0">
    <dt className="text-muted">{k}</dt>
    <dd className="tnum font-medium">{v}</dd>
  </div>
)

function MechanismBars({ counts }: { counts: Record<string, number> }) {
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1])
  const max = Math.max(1, ...entries.map(([, v]) => v))
  if (!entries.length) return <p className="text-[13px] text-muted">No mechanism assignments.</p>
  return (
    <ul className="space-y-1.5">
      {entries.map(([k, v]) => (
        <li key={k} className="flex items-center gap-2 text-[12.5px]">
          <span className="w-28 text-muted truncate" title={k}>{titleCase(k)}</span>
          <span className="flex-1 h-4 bg-hair rounded-sm overflow-hidden">
            <span className="block h-full bg-consensus/70" style={{ width: `${(v / max) * 100}%` }} />
          </span>
          <span className="tnum w-8 text-right">{v}</span>
        </li>
      ))}
    </ul>
  )
}
