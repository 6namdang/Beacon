// Mirrors beacon/server/schemas.py. Kept hand-written and small rather than
// generated, so the shapes the UI actually relies on are visible in one place.

export type RunStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export type FileRole =
  | 'fasta' | 'gtf' | 'library' | 'screens' | 'screen' | 'structure'
  | 'domains' | 'sites' | 'known_variants' | 'truth' | 'other'

export interface InputFile {
  id: string
  role: FileRole
  filename: string
  size_bytes: number
  n_rows: number | null
  created_at: string
  columns: string[]
  preview: Record<string, unknown>[]
}

export interface Project {
  id: string
  name: string
  gene: string | null
  transcript_id: string | null
  description: string
  created_at: string
  updated_at: string
  n_files: number
  n_runs: number
  latest_run_id: string | null
  latest_run_status: RunStatus | null
}

export interface ProjectDetail extends Project {
  files: InputFile[]
}

export interface Run {
  id: string
  project_id: string
  label: string
  status: RunStatus
  progress: number
  stage: string
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  duration_s: number | null
  summary: RunSummary
}

export interface RunDetail extends Run {
  config: Record<string, unknown>
  log: string
  tables: string[]
}

export interface RunSummary {
  gene?: string
  transcript_id?: string
  protein_length?: number
  n_hits?: number
  n_guides?: number
  n_edits?: number
  n_screens?: number
  tier_counts?: Record<string, number>
  mechanism_counts?: Record<string, number>
  unfolding_vs_function?: string
  frac_destabilizing?: number
  frac_functional_site?: number
  n_hit_edits_recapitulating_known?: number
  n_hit_residues_with_resistance?: number
  n_screens_failing_qc?: number
  warnings?: string[]
  timings?: Record<string, number>
  benchmark?: Record<string, number | string>
  tables?: string[]
  has_report?: boolean
  [k: string]: unknown
}

/** One residue in the protein-wide landscape payload. */
/**
 * Whose statistic a hit's numbers are. A residue whose every edit is silent still
 * carries the guide's effect, z and FDR, but it cannot itself cause the phenotype:
 * the driver is a residue co-edited by the same guide.
 */
export type Attribution = 'own' | 'inherited'

export interface Residue {
  protein_pos: number
  aa: string | null
  domain: string | null
  rsa: number | null
  ss3: string | null
  plddt: number | null
  destab_score: number | null
  mechanism: string | null
  z_meta: number | null
  effect_meta: number | null
  fdr_meta: number | null
  hit_tier: string | null
  is_hit: boolean
  n_screens: number | null
  frac_concordant: number | null
  spatial_z: number | null
  spatial_fdr: number | null
  priority_score: number | null
  direction: string | null
  covered: boolean
  attribution?: Attribution | null
  driver_positions?: number[]
}

export interface DomainBlock { name: string; start: number; end: number }

export interface PerScreenPoint {
  screen_id: string
  protein_pos: number
  effect: number | null
  z: number | null
  editor?: string
  cell_line?: string
}

export interface Landscape {
  residues: Residue[]
  domains: DomainBlock[]
  per_screen: PerScreenPoint[]
  screens: string[]
  protein_length: number
  gene: string
  transcript_id: string
  n_covered: number
  /** Called hits whose numbers belong to a co-edited residue, not to themselves. */
  n_inherited: number
}

export interface TablePage {
  rows: Record<string, unknown>[]
  total: number
  offset: number
  limit: number
  columns: string[]
}

export interface ResidueDetail {
  protein_pos: number
  bundle: Record<string, any>
  narrative: string
  edits: Record<string, unknown>[]
  per_screen: Record<string, unknown>[]
}

export interface Editor {
  name: string
  kind: string
  base_from: string
  base_to: string
  window: string
  pam: string
  is_transition: boolean
  notes: string
}

export interface RunCreate {
  label?: string
  fasta_id?: string | null
  gtf_id?: string | null
  library_id?: string | null
  screens_id?: string | null
  structure_id?: string | null
  domains_id?: string | null
  sites_id?: string | null
  known_variants_id?: string | null
  truth_id?: string | null
  gene?: string | null
  transcript_id?: string | null
  editors?: string[]
  check_pam?: boolean
  min_screens?: number
  coding_only?: boolean
  drop_failed_qc?: boolean
  qc_min_control_auc?: number
  qc_min_replicate_r?: number
  n_permutations?: number
  spatial_radius?: number
  seed?: number
  hits?: {
    fdr?: number
    min_abs_effect?: number
    min_screens?: number
    min_frac_concordant?: number
    direction?: string
    spatial_fdr?: number
    domain_fdr?: number
  }
}
