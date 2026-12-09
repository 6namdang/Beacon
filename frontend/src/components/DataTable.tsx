import { useEffect, useMemo, useState } from 'react'
import { api } from '../api/client'
import type { TablePage } from '../api/types'
import { useAsync, useDebounced } from '../hooks/useApi'
import { columnLabel, fmtNum, fmtP } from '../lib/format'
import { Button, ErrorNote, Input, Spinner } from './ui'

const P_COLS = /(^|_)(p_value|pval|fdr|p_meta|q_value)$/i
const INT_COLS = /(^|_)(protein_pos|cds_pos|pos|n_[a-z_]+|rank|exon_index|intron_index|resnum|proto_pos)$/i

function renderCell(col: string, v: unknown) {
  if (v === null || v === undefined || v === '') return <span className="text-faint">—</span>
  if (typeof v === 'boolean') {
    return <span className={v ? 'text-ok font-medium' : 'text-faint'}>{v ? 'yes' : 'no'}</span>
  }
  if (typeof v === 'number') {
    if (P_COLS.test(col)) return <span className="tnum">{fmtP(v)}</span>
    if (INT_COLS.test(col) && Number.isInteger(v)) return <span className="tnum">{v}</span>
    return <span className="tnum">{fmtNum(v, 3)}</span>
  }
  const s = String(v)
  return s.length > 64 ? <span title={s}>{s.slice(0, 63)}…</span> : <>{s}</>
}

export default function DataTable({
  runId, name, initialSort, initialOrder = 'desc', where, pageSize = 25,
  onRowClick, highlightPos, columns: columnFilter, pinned,
}: {
  runId: string
  name: string
  initialSort?: string
  initialOrder?: 'asc' | 'desc'
  where?: Record<string, unknown>
  pageSize?: number
  onRowClick?: (row: Record<string, unknown>) => void
  highlightPos?: number | null
  columns?: string[]
  /** Columns to show first. A wide stage table buries the decisive ones otherwise. */
  pinned?: string[]
}) {
  const [offset, setOffset] = useState(0)
  const [sort, setSort] = useState(initialSort)
  const [order, setOrder] = useState<'asc' | 'desc'>(initialOrder)
  const [rawQuery, setRawQuery] = useState('')
  const query = useDebounced(rawQuery, 300)

  useEffect(() => { setOffset(0) }, [query, sort, order, name, JSON.stringify(where)])

  const state = useAsync<TablePage>(
    () => api.table(runId, name, {
      offset, limit: pageSize, sort, order, q: query || undefined, where,
      columns: columnFilter?.join(','),
    }),
    [runId, name, offset, pageSize, sort, order, query, JSON.stringify(where), columnFilter?.join(',')],
  )

  const cols = useMemo(() => {
    const all = state.data?.columns ?? []
    if (!pinned?.length) return all
    const first = pinned.filter((c) => all.includes(c))
    return [...first, ...all.filter((c) => !first.includes(c))]
  }, [state.data, pinned?.join(',')])
  const total = state.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / pageSize))
  const page = Math.floor(offset / pageSize) + 1

  const toggleSort = (c: string) => {
    if (sort === c) setOrder((o) => (o === 'asc' ? 'desc' : 'asc'))
    else { setSort(c); setOrder('desc') }
  }

  if (state.error) return <ErrorNote error={state.error} onRetry={state.reload} />

  return (
    <div>
      <div className="flex items-center justify-between gap-3 mb-2.5">
        <Input
          value={rawQuery}
          onChange={(e) => setRawQuery(e.target.value)}
          placeholder={`Filter ${name.replace(/_/g, ' ')}…`}
          className="max-w-xs"
          aria-label={`Filter ${name}`}
        />
        <div className="flex items-center gap-2 text-[12px] text-muted whitespace-nowrap">
          {state.loading && <Spinner size={13} />}
          <span className="tnum">{total.toLocaleString()} rows</span>
          <a href={api.downloadUrl(runId, name)}
             className="underline underline-offset-2 hover:text-ink" download>CSV</a>
        </div>
      </div>

      <div className="border border-line rounded-lg overflow-auto thin-scroll max-h-[520px]">
        <table className="w-full text-[12.5px] border-collapse">
          <thead className="sticky top-0 bg-canvas z-10">
            <tr>
              {cols.map((c) => (
                <th key={c}
                    onClick={() => toggleSort(c)}
                    className="text-left font-medium text-muted px-2.5 py-2 border-b border-line
                               whitespace-nowrap cursor-pointer hover:text-ink select-none"
                    title={`Sort by ${c}`}>
                  {columnLabel(c)}
                  {sort === c && <span className="ml-1 text-ink">{order === 'asc' ? '▲' : '▼'}</span>}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {(state.data?.rows ?? []).map((row, i) => {
              const pos = Number(row.protein_pos)
              const hit = highlightPos !== null && highlightPos !== undefined && pos === highlightPos
              return (
                <tr key={i}
                    onClick={() => onRowClick?.(row)}
                    className={`border-b border-hair last:border-0 ${onRowClick ? 'cursor-pointer' : ''}
                                ${hit ? 'bg-depleted-soft/50' : 'hover:bg-canvas'}`}>
                  {cols.map((c) => (
                    <td key={c} className="px-2.5 py-1.5 whitespace-nowrap align-top">
                      {renderCell(c, row[c])}
                    </td>
                  ))}
                </tr>
              )
            })}
            {!state.loading && !(state.data?.rows ?? []).length && (
              <tr><td colSpan={Math.max(1, cols.length)}
                      className="px-3 py-8 text-center text-muted text-[13px]">
                Nothing matches this filter.
              </td></tr>
            )}
          </tbody>
        </table>
      </div>

      {pages > 1 && (
        <div className="flex items-center justify-between mt-2.5 text-[12px] text-muted">
          <span className="tnum">Page {page} of {pages}</span>
          <div className="flex gap-1.5">
            <Button size="sm" disabled={offset === 0}
                    onClick={() => setOffset(Math.max(0, offset - pageSize))}>Previous</Button>
            <Button size="sm" disabled={page >= pages}
                    onClick={() => setOffset(offset + pageSize)}>Next</Button>
          </div>
        </div>
      )}
    </div>
  )
}
