import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { api } from '../api/client'
import { useAsync } from '../hooks/useApi'
import { relativeTime } from '../lib/format'
import { Button, Empty, ErrorNote, Field, Input, Panel, Spinner, StatusDot, Textarea } from '../components/ui'

export default function Projects() {
  const nav = useNavigate()
  const projects = useAsync(() => api.listProjects(), [])
  const [creating, setCreating] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)
  const [form, setForm] = useState({ name: '', gene: '', transcript_id: '', description: '' })
  const [error, setError] = useState<string | null>(null)

  const create = async () => {
    if (!form.name.trim()) return
    setBusy('create')
    setError(null)
    try {
      const p = await api.createProject({
        name: form.name.trim(),
        gene: form.gene.trim() || undefined,
        transcript_id: form.transcript_id.trim() || undefined,
        description: form.description.trim(),
      })
      nav(`/projects/${p.id}`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const demo = async () => {
    setBusy('demo')
    setError(null)
    try {
      const r = await api.createDemo({ name: 'Demo — DEMOK1 tiling screens' })
      nav(r.run_id ? `/runs/${r.run_id}` : `/projects/${r.project_id}`)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="max-w-5xl mx-auto px-6 py-8 space-y-6">
      <header className="flex items-end justify-between gap-4 flex-wrap">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Projects</h1>
          <p className="text-[13px] text-muted mt-1 max-w-prose">
            A project holds the inputs for one target — library, screen readouts, transcript
            and structure — and every analysis run against them.
          </p>
        </div>
        <div className="flex gap-2">
          <Button onClick={demo} disabled={busy !== null}>
            {busy === 'demo' ? <Spinner size={13} label="Simulating…" /> : 'Try a demo dataset'}
          </Button>
          <Button variant="primary" onClick={() => setCreating((v) => !v)}>New project</Button>
        </div>
      </header>

      {error && <ErrorNote error={error} />}

      {creating && (
        <Panel title="New project" subtitle="You can add files after creating it.">
          <div className="grid sm:grid-cols-2 gap-3">
            <Field label="Name">
              <Input value={form.name} autoFocus
                     onChange={(e) => setForm({ ...form, name: e.target.value })}
                     placeholder="BRAF ABE/CBE tiling" />
            </Field>
            <Field label="Gene symbol" hint="Used to pick the transcript from your GTF.">
              <Input value={form.gene} onChange={(e) => setForm({ ...form, gene: e.target.value })}
                     placeholder="BRAF" />
            </Field>
            <Field label="Transcript ID (optional)"
                   hint="Leave blank to use the longest-CDS isoform for the gene.">
              <Input value={form.transcript_id}
                     onChange={(e) => setForm({ ...form, transcript_id: e.target.value })}
                     placeholder="ENST00000646891" />
            </Field>
            <Field label="Description">
              <Textarea rows={2} value={form.description}
                        onChange={(e) => setForm({ ...form, description: e.target.value })} />
            </Field>
          </div>
          <div className="flex gap-2 mt-4">
            <Button variant="primary" onClick={create} disabled={!form.name.trim() || busy !== null}>
              {busy === 'create' ? <Spinner size={13} /> : 'Create project'}
            </Button>
            <Button onClick={() => setCreating(false)}>Cancel</Button>
          </div>
        </Panel>
      )}

      {projects.loading && <Spinner label="Loading projects…" />}
      {projects.error && <ErrorNote error={projects.error} onRetry={projects.reload} />}

      {projects.data && projects.data.length === 0 && !creating && (
        <Panel>
          <Empty title="No projects yet"
                 action={<Button onClick={demo} disabled={busy !== null}>Try a demo dataset</Button>}>
            Start from a simulated dataset to see the whole pipeline, or create a project
            and upload your own library and screen readouts.
          </Empty>
        </Panel>
      )}

      {projects.data && projects.data.length > 0 && (
        <div className="grid gap-3 sm:grid-cols-2">
          {projects.data.map((p) => (
            <Link key={p.id} to={`/projects/${p.id}`}
                  className="block bg-panel border border-line rounded-xl p-4 hover:border-faint
                             hover:shadow-sm transition">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <h3 className="font-medium truncate">{p.name}</h3>
                  <p className="text-[12px] text-muted mt-0.5">
                    {p.gene ? <span className="font-mono">{p.gene}</span> : <span className="text-faint">no gene set</span>}
                    {' · '}{p.n_files} file{p.n_files === 1 ? '' : 's'}
                    {' · '}{p.n_runs} run{p.n_runs === 1 ? '' : 's'}
                  </p>
                </div>
                {p.latest_run_status && <StatusDot status={p.latest_run_status} />}
              </div>
              {p.description && (
                <p className="text-[12.5px] text-muted mt-2 line-clamp-2">{p.description}</p>
              )}
              <p className="text-[11px] text-faint mt-2">Updated {relativeTime(p.updated_at)}</p>
            </Link>
          ))}
        </div>
      )}
    </div>
  )
}
