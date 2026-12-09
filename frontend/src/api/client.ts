import type {
  Editor, Landscape, Project, ProjectDetail, ResidueDetail, Run, RunCreate,
  RunDetail, TablePage,
} from './types'

const BASE = '/api'

export class ApiError extends Error {
  // Written as explicit fields rather than constructor parameter properties:
  // TypeScript 7 runs with erasableSyntaxOnly, which disallows that shorthand.
  status: number
  body?: unknown

  constructor(status: number, message: string, body?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.body = body
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body && !(init.body instanceof FormData)
        ? { 'content-type': 'application/json' }
        : {}),
      ...init?.headers,
    },
  })
  if (!res.ok) {
    let detail = res.statusText
    let body: unknown
    try {
      body = await res.json()
      const d = (body as { detail?: unknown })?.detail
      if (typeof d === 'string') detail = d
      else if (Array.isArray(d)) detail = d.map((e: any) => e?.msg ?? String(e)).join('; ')
    } catch {
      /* non-JSON error body: keep the status text */
    }
    throw new ApiError(res.status, detail, body)
  }
  if (res.status === 204) return undefined as T
  const ct = res.headers.get('content-type') ?? ''
  return (ct.includes('application/json') ? res.json() : res.text()) as Promise<T>
}

const qs = (params: Record<string, unknown>) => {
  const sp = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === '') continue
    sp.set(k, typeof v === 'object' ? JSON.stringify(v) : String(v))
  }
  const s = sp.toString()
  return s ? `?${s}` : ''
}

export const api = {
  health: () => request<Record<string, unknown>>('/health'),
  editors: () => request<Editor[]>('/editors'),

  listProjects: () => request<Project[]>('/projects'),
  getProject: (id: string) => request<ProjectDetail>(`/projects/${id}`),
  createProject: (body: { name: string; gene?: string; transcript_id?: string; description?: string }) =>
    request<ProjectDetail>('/projects', { method: 'POST', body: JSON.stringify(body) }),
  updateProject: (id: string, body: Record<string, unknown>) =>
    request<ProjectDetail>(`/projects/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteProject: (id: string) => request<void>(`/projects/${id}`, { method: 'DELETE' }),

  uploadFiles: (projectId: string, files: File[], roles: string[]) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    fd.append('roles', JSON.stringify(roles))
    return request<import('./types').InputFile[]>(`/projects/${projectId}/files`, {
      method: 'POST', body: fd,
    })
  },
  setFileRole: (projectId: string, fileId: string, role: string) =>
    request<import('./types').InputFile>(
      `/projects/${projectId}/files/${fileId}${qs({ role })}`, { method: 'PATCH' }),
  deleteFile: (projectId: string, fileId: string) =>
    request<void>(`/projects/${projectId}/files/${fileId}`, { method: 'DELETE' }),

  listRuns: (projectId: string) => request<Run[]>(`/projects/${projectId}/runs`),
  createRun: (projectId: string, body: RunCreate) =>
    request<RunDetail>(`/projects/${projectId}/runs`, {
      method: 'POST', body: JSON.stringify(body),
    }),
  getRun: (runId: string) => request<RunDetail>(`/runs/${runId}`),
  cancelRun: (runId: string) => request<Run>(`/runs/${runId}/cancel`, { method: 'POST' }),
  deleteRun: (runId: string) => request<void>(`/runs/${runId}`, { method: 'DELETE' }),

  landscape: (runId: string) => request<Landscape>(`/runs/${runId}/landscape`),
  summary: (runId: string) => request<Record<string, any>>(`/runs/${runId}/summary`),
  tables: (runId: string) => request<string[]>(`/runs/${runId}/tables`),
  table: (runId: string, name: string, opts: {
    offset?: number; limit?: number; sort?: string; order?: 'asc' | 'desc'
    q?: string; where?: Record<string, unknown>; columns?: string
  } = {}) => request<TablePage>(`/runs/${runId}/tables/${name}${qs(opts)}`),
  residue: (runId: string, pos: number) =>
    request<ResidueDetail>(`/runs/${runId}/residues/${pos}`),
  structure: (runId: string) => request<string>(`/runs/${runId}/structure`),

  downloadUrl: (runId: string, name: string) => `${BASE}/runs/${runId}/download/${name}`,
  reportUrl: (runId: string) => `${BASE}/runs/${runId}/report`,

  createDemo: (body: { name?: string; seed?: number; run?: boolean } = {}) =>
    request<{ project_id: string; run_id: string | null; files: Record<string, string> }>(
      '/demo', { method: 'POST', body: JSON.stringify({ name: 'Demo project', run: true, ...body }) }),
}

/** Subscribe to a run's progress stream. Returns an unsubscribe function. */
export function subscribeRun(
  runId: string,
  onUpdate: (e: { status: RunStatusLike; stage: string; progress: number; error: string | null; log_tail: string }) => void,
): () => void {
  const es = new EventSource(`${BASE}/runs/${runId}/events`)
  es.onmessage = (ev) => {
    try { onUpdate(JSON.parse(ev.data)) } catch { /* ignore malformed frame */ }
  }
  es.onerror = () => es.close()
  return () => es.close()
}

type RunStatusLike = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'
