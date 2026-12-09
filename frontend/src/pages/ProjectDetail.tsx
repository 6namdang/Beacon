import { useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api } from '../api/client'
import type { FileRole, InputFile, RunCreate } from '../api/types'
import { useAsync } from '../hooks/useApi'
import { fmtBytes, fmtDuration, relativeTime } from '../lib/format'
import {
  Badge, Button, Empty, ErrorNote, Field, Info, Input, Panel, Progress, Select,
  Spinner, StatusDot,
} from '../components/ui'

/** The roles a run needs, and what each one is. */
const ROLES: { role: FileRole; label: string; hint: string; required: boolean }[] = [
  { role: 'library', label: 'Guide library', required: true,
    hint: 'One row per sgRNA: id, protospacer and/or coordinates.' },
  { role: 'screens', label: 'Screen manifest', required: true,
    hint: 'One row per screen: screen_id, path, editor, cell line, score column.' },
  { role: 'fasta', label: 'Genome FASTA', required: true,
    hint: 'The build your library coordinates refer to.' },
  { role: 'gtf', label: 'Annotation GTF/GFF', required: true,
    hint: 'Must contain exon and CDS records for your transcript.' },
  { role: 'structure', label: 'Structure (PDB/mmCIF)', required: false,
    hint: 'Enables burial features, 3D hotspots and the structure view.' },
  { role: 'domains', label: 'Domain track', required: false,
    hint: 'name, start, end — drawn under the landscape and used for burden tests.' },
  { role: 'sites', label: 'Functional sites', required: false,
    hint: 'position, label — active sites, binding residues, PTMs.' },
  { role: 'known_variants', label: 'Known variants', required: false,
    hint: 'ClinVar / resistance tables, for recapitulation checks.' },
  { role: 'truth', label: 'Ground truth', required: false,
    hint: 'Benchmarking only: known hits to score the run against.' },
]

export default function ProjectDetail() {
  const { projectId = '' } = useParams()
  const nav = useNavigate()
  const project = useAsync(() => api.getProject(projectId), [projectId])
  const runs = useAsync(() => api.listRuns(projectId), [projectId])
  const editors = useAsync(() => api.editors(), [])
  const fileInput = useRef<HTMLInputElement | null>(null)

  const [uploadRole, setUploadRole] = useState<FileRole>('library')
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [cfg, setCfg] = useState<RunCreate>({
    editors: ['ABE8e', 'BE4max'],
    hits: { fdr: 0.1, min_abs_effect: 0.5, min_frac_concordant: 0.6 },
    min_screens: 1,
    drop_failed_qc: true,
    n_permutations: 2000,
  })

  const byRole = useMemo(() => {
    const m = new Map<string, InputFile[]>()
    for (const f of project.data?.files ?? []) {
      if (!m.has(f.role)) m.set(f.role, [])
      m.get(f.role)!.push(f)
    }
    return m
  }, [project.data])

  const pick = (role: FileRole): string | undefined => byRole.get(role)?.[0]?.id
  const missing = ROLES.filter((r) => r.required && !pick(r.role)).map((r) => r.label)

  const upload = async (files: FileList | null) => {
    if (!files?.length) return
    setBusy('upload')
    setError(null)
    try {
      await api.uploadFiles(projectId, Array.from(files), Array(files.length).fill(uploadRole))
      project.reload()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  const start = async () => {
    setBusy('run')
    setError(null)
    try {
      const run = await api.createRun(projectId, {
        ...cfg,
        label: `run ${new Date().toLocaleString()}`,
        fasta_id: pick('fasta'), gtf_id: pick('gtf'), library_id: pick('library'),
        screens_id: pick('screens'), structure_id: pick('structure'),
        domains_id: pick('domains'), sites_id: pick('sites'),
        known_variants_id: pick('known_variants'), truth_id: pick('truth'),
      })
      nav(`/runs/${run.id}`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  if (project.loading) return <div className="p-8"><Spinner label="Loading project…" /></div>
  if (project.error) return <div className="p-8"><ErrorNote error={project.error} onRetry={project.reload} /></div>
  if (!project.data) return null
  const p = project.data

  return (
    <div className="max-w-6xl mx-auto px-6 py-8 space-y-6">
      <header className="flex items-start justify-between gap-4 flex-wrap">
        <div>
          <Link to="/" className="text-[12px] text-muted hover:text-ink">← All projects</Link>
          <h1 className="text-2xl font-semibold tracking-tight mt-1">{p.name}</h1>
          <p className="text-[13px] text-muted mt-1">
            {p.gene && <span className="font-mono">{p.gene}</span>}
            {p.transcript_id && <span className="font-mono"> · {p.transcript_id}</span>}
            {p.description && <span> · {p.description}</span>}
          </p>
        </div>
      </header>

      {error && <ErrorNote error={error} />}

      <div className="grid lg:grid-cols-[1.15fr_1fr] gap-6 items-start">
        <Panel
          title="Input files"
          subtitle="Set each file's role so a run knows what it is."
          actions={
            <>
              <Button size="sm" variant="primary" onClick={() => fileInput.current?.click()}
                      disabled={busy === 'upload'}>
                {busy === 'upload' ? <Spinner size={13} /> : 'Upload'}
              </Button>
              <input ref={fileInput} type="file" multiple hidden
                     onChange={(e) => upload(e.target.files)} />
            </>
          }
        >
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); upload(e.dataTransfer.files) }}
            className="border border-dashed border-line rounded-lg px-4 py-3 text-[12.5px]
                       text-muted mb-3 flex flex-wrap items-center justify-center gap-2"
          >
            <span>Drop files here, or upload them, as</span>
            <span className="w-40">
              <Select value={uploadRole} aria-label="Role for uploaded files"
                      onChange={(e) => setUploadRole(e.target.value as FileRole)}
                      className="text-[12px] py-1">
                {ROLES.map((r) => <option key={r.role} value={r.role}>{r.label}</option>)}
                <option value="screen">Screen readout</option>
                <option value="other">Other</option>
              </Select>
            </span>
          </div>

          {p.files.length === 0 ? (
            <Empty title="No files yet">
              A run needs a guide library, a screen manifest, a genome FASTA and a GTF.
            </Empty>
          ) : (
            <ul className="divide-y divide-hair border border-line rounded-lg overflow-hidden">
              {p.files.map((f) => (
                <li key={f.id}
                    className="grid grid-cols-[minmax(0,1fr)_8.5rem_auto] items-center
                               gap-3 px-3 py-2">
                  <div className="min-w-0 flex-1">
                    <p className="text-[13px] font-medium truncate" title={f.filename}>
                      {f.filename}
                    </p>
                    <p className="text-[11px] text-muted truncate">
                      {fmtBytes(f.size_bytes)}
                      {f.n_rows ? ` · ${f.n_rows.toLocaleString()} rows` : ''}
                      {f.columns.length ? ` · ${f.columns.slice(0, 4).join(', ')}${f.columns.length > 4 ? '…' : ''}` : ''}
                    </p>
                  </div>
                  <Select
                    value={f.role}
                    onChange={async (e) => {
                      await api.setFileRole(projectId, f.id, e.target.value)
                      project.reload()
                    }}
                    className="text-[11.5px] py-1"
                  >
                    {ROLES.map((r) => <option key={r.role} value={r.role}>{r.label}</option>)}
                    <option value="screen">Screen readout</option>
                    <option value="other">Other</option>
                  </Select>
                  <Button size="sm" variant="ghost" className="shrink-0"
                          onClick={async () => { await api.deleteFile(projectId, f.id); project.reload() }}
                          aria-label={`Delete ${f.filename}`}>✕</Button>
                </li>
              ))}
            </ul>
          )}

          <ul className="mt-3 grid sm:grid-cols-2 gap-x-4 gap-y-1 text-[11.5px]">
            {ROLES.map((r) => (
              <li key={r.role} className="flex items-center gap-1.5">
                <span className={pick(r.role) ? 'text-ok' : r.required ? 'text-bad' : 'text-faint'}>
                  {pick(r.role) ? '●' : '○'}
                </span>
                <span className={pick(r.role) ? 'text-ink' : 'text-muted'}>{r.label}</span>
                {r.required && !pick(r.role) && <span className="text-bad text-[10px]">required</span>}
                <Info text={r.hint} />
              </li>
            ))}
          </ul>
        </Panel>

        <Panel title="New analysis" subtitle="Defaults follow the pipeline's published behaviour.">
          <div className="space-y-3">
            <Field label="Base editors"
                   hint="Each guide is mapped through every editor you select.">
              <div className="flex flex-wrap gap-1.5">
                {(editors.data ?? []).filter((e) => e.is_transition).map((e) => {
                  const on = cfg.editors?.includes(e.name)
                  return (
                    <button
                      key={e.name}
                      type="button"
                      title={`${e.base_from}>${e.base_to}, window ${e.window}, PAM ${e.pam}. ${e.notes}`}
                      onClick={() => setCfg((c) => ({
                        ...c,
                        editors: on
                          ? c.editors!.filter((n) => n !== e.name)
                          : [...(c.editors ?? []), e.name],
                      }))}
                      className={`text-[11.5px] px-2 py-1 rounded-full border transition ${
                        on ? 'bg-ink text-white border-ink' : 'bg-panel border-line hover:bg-hair'
                      }`}
                    >
                      {e.name}
                    </button>
                  )
                })}
              </div>
            </Field>

            <div className="grid grid-cols-2 gap-3">
              <Field label="Hit FDR" hint="Benjamini–Hochberg across residues.">
                <Input type="number" step="0.01" min="0.001" max="1" value={cfg.hits?.fdr ?? 0.1}
                       onChange={(e) => setCfg((c) => ({
                         ...c, hits: { ...c.hits, fdr: Number(e.target.value) },
                       }))} />
              </Field>
              <Field label="Min |effect|" hint="Guards against tiny but significant shifts.">
                <Input type="number" step="0.1" min="0" value={cfg.hits?.min_abs_effect ?? 0.5}
                       onChange={(e) => setCfg((c) => ({
                         ...c, hits: { ...c.hits, min_abs_effect: Number(e.target.value) },
                       }))} />
              </Field>
              <Field label="Min screens" hint="Residues seen in fewer screens are not combined.">
                <Input type="number" min="1" value={cfg.min_screens ?? 1}
                       onChange={(e) => setCfg((c) => ({ ...c, min_screens: Number(e.target.value) }))} />
              </Field>
              <Field label="Permutations" hint="Spatial hotspot and rank-aggregation nulls.">
                <Input type="number" min="100" step="100" value={cfg.n_permutations ?? 2000}
                       onChange={(e) => setCfg((c) => ({ ...c, n_permutations: Number(e.target.value) }))} />
              </Field>
            </div>

            <label className="flex items-center gap-2 text-[12.5px]">
              <input type="checkbox" checked={cfg.drop_failed_qc ?? true}
                     onChange={(e) => setCfg((c) => ({ ...c, drop_failed_qc: e.target.checked }))} />
              Exclude screens that fail QC
              <Info text="A screen that cannot separate known loss-of-function guides from controls carries no signal to combine." />
            </label>
            <label className="flex items-center gap-2 text-[12.5px]">
              <input type="checkbox" checked={cfg.coding_only ?? false}
                     onChange={(e) => setCfg((c) => ({ ...c, coding_only: e.target.checked }))} />
              Coding edits only
              <Info text="Drops splice and intronic edits from the residue collapse." />
            </label>

            {missing.length > 0 && (
              <p className="text-[12px] text-warn bg-canvas border border-line rounded-lg px-3 py-2">
                Still needed: {missing.join(', ')}.
              </p>
            )}

            <Button variant="primary" onClick={start}
                    disabled={missing.length > 0 || busy !== null || !(cfg.editors ?? []).length}
                    className="w-full">
              {busy === 'run' ? <Spinner size={13} label="Starting…" /> : 'Run analysis'}
            </Button>
          </div>
        </Panel>
      </div>

      <Panel title="Runs" subtitle="Every analysis against this project's inputs.">
        {runs.loading && <Spinner label="Loading runs…" />}
        {runs.data && runs.data.length === 0 && (
          <Empty title="No runs yet">Configure an analysis above to get started.</Empty>
        )}
        {runs.data && runs.data.length > 0 && (
          <ul className="divide-y divide-hair border border-line rounded-lg overflow-hidden">
            {runs.data.map((r) => (
              <li key={r.id}>
                <Link to={`/runs/${r.id}`} className="flex items-center gap-4 px-3 py-2.5 hover:bg-canvas">
                  <div className="min-w-0 flex-1">
                    <p className="text-[13px] font-medium truncate">{r.label || r.id}</p>
                    <p className="text-[11px] text-muted">
                      {relativeTime(r.created_at)}
                      {r.duration_s !== null && ` · ${fmtDuration(r.duration_s)}`}
                      {typeof r.summary?.n_hits === 'number' && ` · ${r.summary.n_hits} hits`}
                    </p>
                    {r.status === 'running' && (
                      <div className="mt-1.5 max-w-xs"><Progress value={r.progress} /></div>
                    )}
                  </div>
                  {r.error && <Badge color="var(--color-bad)" title={r.error}>error</Badge>}
                  <StatusDot status={r.status} />
                </Link>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </div>
  )
}
