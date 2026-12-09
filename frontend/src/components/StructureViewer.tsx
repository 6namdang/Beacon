import { useEffect, useRef, useState } from 'react'
import type { Residue } from '../api/types'
import { Spinner } from './ui'

type Mode = 'effect' | 'tier' | 'rsa' | 'plddt'

const MODE_LABEL: Record<Mode, string> = {
  effect: 'consensus effect',
  tier: 'hit tier',
  rsa: 'solvent accessibility',
  plddt: 'model confidence (pLDDT)',
}

/**
 * 3Dmol.js viewer coloured by screen result. 3Dmol is bundled (not a CDN script),
 * so the viewer works with no network access.
 */
export default function StructureViewer({
  pdbText, residues, selected, onSelect, height = 420,
}: {
  pdbText: string | null
  residues: Residue[]
  selected: number | null
  onSelect: (pos: number) => void
  height?: number
}) {
  const host = useRef<HTMLDivElement | null>(null)
  const viewer = useRef<any>(null)
  const [mode, setMode] = useState<Mode>('effect')
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  const [message, setMessage] = useState('')

  // create the viewer once the structure text arrives
  useEffect(() => {
    if (!pdbText || !host.current) return
    let cancelled = false
    setStatus('loading')
    ;(async () => {
      try {
        const $3Dmol = await import('3dmol/build/3Dmol.js')
        if (cancelled || !host.current) return
        host.current.innerHTML = ''
        const v = ($3Dmol as any).createViewer(host.current, {
          backgroundColor: 'white', antialias: true,
        })
        v.addModel(pdbText, 'pdb')
        v.setStyle({}, { cartoon: { color: '#d6d3d1' } })
        v.addStyle({ hetflag: true }, { stick: { radius: 0.16, colorscheme: 'greenCarbon' } })
        v.zoomTo()
        v.render()
        viewer.current = v
        setStatus('ready')
      } catch (err) {
        if (!cancelled) {
          setStatus('error')
          setMessage(err instanceof Error ? err.message : String(err))
        }
      }
    })()
    return () => { cancelled = true }
  }, [pdbText])

  // recolour when the mode, the data, or the selection changes
  useEffect(() => {
    const v = viewer.current
    if (!v || status !== 'ready') return
    v.setStyle({}, { cartoon: { color: '#d6d3d1' } })
    v.addStyle({ hetflag: true }, { stick: { radius: 0.16, colorscheme: 'greenCarbon' } })

    const vmax = Math.max(
      0.5,
      ...residues.map((r) => Math.abs(Number(r.effect_meta) || 0)).filter(Number.isFinite),
    )
    for (const r of residues) {
      const color = colorFor(r, mode, vmax)
      if (!color) continue
      v.addStyle({ resi: r.protein_pos }, { cartoon: { color } })
    }
    if (selected !== null) {
      v.addStyle({ resi: selected }, {
        stick: { radius: 0.22, color: '#1c1917' },
        cartoon: { color: '#1c1917' },
      })
      v.addResLabels({ resi: selected }, {
        fontSize: 11, backgroundColor: '#1c1917', backgroundOpacity: 0.78,
      })
    }
    v.render()
  }, [mode, residues, selected, status])

  // click-to-select on the model
  useEffect(() => {
    const v = viewer.current
    if (!v || status !== 'ready') return
    v.setClickable({}, true, (atom: any) => {
      if (atom?.resi) onSelect(Number(atom.resi))
    })
    v.render()
  }, [status, onSelect])

  if (!pdbText) {
    return (
      <div className="text-[13px] text-muted border border-dashed border-line rounded-lg p-6 text-center">
        This run used no structure. Add a PDB or mmCIF file to the project and rerun to
        enable the 3D view, spatial hotspot expansion and burial features.
      </div>
    )
  }

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2 text-[11px] text-muted">
          {mode === 'tier' ? (
            <>
              <Key c="var(--color-consensus)" t="consensus" />
              <Key c="var(--color-expanded)" t="structure-expanded" />
              <Key c="var(--color-domainhit)" t="domain-expanded" />
            </>
          ) : mode === 'effect' ? (
            <>
              <Key c="#1d4ed8" t="depleted" />
              <Key c="#e7e5e4" t="no effect / untested" />
              <Key c="#b91c1c" t="enriched" />
            </>
          ) : (
            <Key c="#0f766e" t={MODE_LABEL[mode]} />
          )}
        </div>
        <select
          value={mode}
          onChange={(e) => setMode(e.target.value as Mode)}
          className="text-[12px] border border-line rounded-md px-2 py-1 bg-panel"
          aria-label="Structure colouring"
        >
          {Object.entries(MODE_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </div>

      <div className="relative border border-line rounded-lg overflow-hidden bg-white"
           style={{ height }}>
        <div ref={host} className="absolute inset-0" />
        {status === 'loading' && (
          <div className="absolute inset-0 grid place-items-center bg-white/70">
            <Spinner label="Loading structure…" />
          </div>
        )}
        {status === 'error' && (
          <div className="absolute inset-0 grid place-items-center p-6 text-center">
            <p className="text-[13px] text-muted">
              The 3D viewer failed to start.<br />
              <span className="text-[12px] text-faint">{message}</span>
            </p>
          </div>
        )}
      </div>
      <p className="text-[11px] text-faint mt-1.5">
        Drag to rotate, scroll to zoom, click a residue to inspect it. Grey ribbon marks
        residues the library cannot reach.
      </p>
    </div>
  )
}

function colorFor(r: Residue, mode: Mode, vmax: number): string | null {
  if (mode === 'tier') {
    if (!r.is_hit) return null
    return ({
      consensus: '#0f766e', structure_expanded: '#7c3aed', domain_expanded: '#c2410c',
    } as Record<string, string>)[r.hit_tier ?? ''] ?? null
  }
  if (mode === 'rsa') {
    if (r.rsa === null) return null
    return ramp(1 - Math.min(1, Number(r.rsa) / 0.5), '#0f766e')
  }
  if (mode === 'plddt') {
    if (r.plddt === null) return null
    const t = Math.min(1, Math.max(0, Number(r.plddt) / 100))
    return ramp(t, '#0f766e')
  }
  const v = Number(r.effect_meta)
  if (!Number.isFinite(v) || !r.covered) return null
  const t = Math.max(-1, Math.min(1, v / vmax))
  if (t < 0) {
    const k = -t
    return rgb(255 - 226 * k, 255 - 177 * k, 255 - 39 * k)
  }
  return rgb(255 - 70 * t, 255 - 227 * t, 255 - 227 * t)
}

const rgb = (r: number, g: number, b: number) =>
  `#${[r, g, b].map((c) => Math.round(Math.max(0, Math.min(255, c))).toString(16).padStart(2, '0')).join('')}`

const ramp = (t: number, _base: string) => rgb(245 - 230 * t, 245 - 127 * t, 244 - 134 * t)

const Key = ({ c, t }: { c: string; t: string }) => (
  <span className="inline-flex items-center gap-1">
    <i className="w-2.5 h-2.5 rounded-sm" style={{ background: c }} />{t}
  </span>
)
