import type { ReactNode } from 'react'

export function Panel({ title, subtitle, actions, children, className = '', bodyClass = '' }: {
  title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode
  children: ReactNode; className?: string; bodyClass?: string
}) {
  return (
    <section className={`bg-panel border border-line rounded-xl ${className}`}>
      {(title || actions) && (
        <header className="flex items-start justify-between gap-4 px-5 pt-4 pb-3">
          <div className="min-w-0">
            {title && <h2 className="text-[15px] font-semibold tracking-tight">{title}</h2>}
            {subtitle && <p className="text-[13px] text-muted mt-0.5 leading-snug">{subtitle}</p>}
          </div>
          {actions && <div className="flex items-center gap-2 shrink-0">{actions}</div>}
        </header>
      )}
      <div className={bodyClass || 'px-5 pb-5'}>{children}</div>
    </section>
  )
}

export function Stat({ label, value, hint, tone = 'ink' }: {
  label: string; value: ReactNode; hint?: string
  tone?: 'ink' | 'ok' | 'warn' | 'bad'
}) {
  const toneClass = { ink: 'text-ink', ok: 'text-ok', warn: 'text-warn', bad: 'text-bad' }[tone]
  return (
    <div className="bg-panel border border-line rounded-xl px-4 py-3 min-w-0">
      <div className={`text-2xl font-semibold tnum leading-tight truncate ${toneClass}`}>{value}</div>
      <div className="text-[11px] uppercase tracking-wide text-muted mt-1">{label}</div>
      {hint && <div className="text-[11px] text-faint mt-0.5 leading-snug">{hint}</div>}
    </div>
  )
}

const BTN_BASE =
  'inline-flex items-center justify-center gap-1.5 rounded-lg text-[13px] font-medium ' +
  'transition-colors disabled:opacity-45 disabled:cursor-not-allowed focus-visible:outline-2 ' +
  'focus-visible:outline-offset-2 focus-visible:outline-ink/40'

export function Button({ variant = 'default', size = 'md', className = '', ...rest }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & {
    variant?: 'default' | 'primary' | 'ghost' | 'danger'; size?: 'sm' | 'md'
  }) {
  const variants = {
    default: 'bg-panel border border-line hover:bg-hair text-ink',
    primary: 'bg-ink text-white hover:bg-ink/88 border border-ink',
    ghost: 'hover:bg-hair text-muted hover:text-ink border border-transparent',
    danger: 'bg-panel border border-line text-bad hover:bg-enriched-soft',
  }
  const sizes = { sm: 'px-2.5 py-1', md: 'px-3 py-1.5' }
  return <button className={`${BTN_BASE} ${variants[variant]} ${sizes[size]} ${className}`} {...rest} />
}

export function Badge({ children, color, title }: { children: ReactNode; color?: string; title?: string }) {
  return (
    <span
      title={title}
      className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5
                 rounded-full border border-line bg-canvas text-muted whitespace-nowrap"
    >
      {color && <i className="w-1.5 h-1.5 rounded-full" style={{ background: color }} />}
      {children}
    </span>
  )
}

export function Field({ label, hint, children, htmlFor }: {
  label: string; hint?: string; children: ReactNode; htmlFor?: string
}) {
  return (
    <label className="block" htmlFor={htmlFor}>
      <span className="block text-[12px] font-medium text-ink mb-1">{label}</span>
      {children}
      {hint && <span className="block text-[11px] text-muted mt-1 leading-snug">{hint}</span>}
    </label>
  )
}

const CONTROL =
  'w-full rounded-lg border border-line bg-panel px-2.5 py-1.5 text-[13px] text-ink ' +
  'focus:outline-none focus:ring-2 focus:ring-ink/15 focus:border-faint disabled:bg-hair'

export const Input = (p: React.InputHTMLAttributes<HTMLInputElement>) => (
  <input {...p} className={`${CONTROL} ${p.className ?? ''}`} />
)
export const Select = (p: React.SelectHTMLAttributes<HTMLSelectElement>) => (
  <select {...p} className={`${CONTROL} ${p.className ?? ''}`} />
)
export const Textarea = (p: React.TextareaHTMLAttributes<HTMLTextAreaElement>) => (
  <textarea {...p} className={`${CONTROL} ${p.className ?? ''}`} />
)

export function Spinner({ size = 16, label }: { size?: number; label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-muted text-[13px]" role="status">
      <svg width={size} height={size} viewBox="0 0 24 24" className="animate-spin" aria-hidden>
        <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" strokeOpacity=".2" strokeWidth="3" />
        <path d="M21 12a9 9 0 0 0-9-9" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
      </svg>
      {label}
    </span>
  )
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="text-center py-12 px-6">
      <p className="text-[15px] font-medium text-ink">{title}</p>
      {children && <div className="text-[13px] text-muted mt-1.5 max-w-prose mx-auto leading-relaxed">{children}</div>}
      {action && <div className="mt-4 flex justify-center">{action}</div>}
    </div>
  )
}

export function ErrorNote({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <div className="border border-enriched-soft bg-enriched-soft/40 rounded-lg px-4 py-3 text-[13px]">
      <p className="font-medium text-bad">Something went wrong</p>
      <p className="text-ink/80 mt-1 break-words">{error}</p>
      {onRetry && <Button size="sm" className="mt-2" onClick={onRetry}>Try again</Button>}
    </div>
  )
}

export function StatusDot({ status }: { status: string }) {
  const map: Record<string, [string, string]> = {
    succeeded: ['var(--color-ok)', 'Succeeded'],
    running: ['var(--color-depleted)', 'Running'],
    queued: ['var(--color-faint)', 'Queued'],
    failed: ['var(--color-bad)', 'Failed'],
    cancelled: ['var(--color-faint)', 'Cancelled'],
  }
  const [color, label] = map[status] ?? ['var(--color-faint)', status]
  return (
    <span className="inline-flex items-center gap-1.5 text-[12px] text-muted whitespace-nowrap">
      <i className={`w-2 h-2 rounded-full ${status === 'running' ? 'animate-pulse' : ''}`}
         style={{ background: color }} />
      {label}
    </span>
  )
}

export function Progress({ value }: { value: number }) {
  return (
    <div className="h-1.5 w-full bg-hair rounded-full overflow-hidden">
      <div className="h-full bg-ink/70 transition-[width] duration-500 rounded-full"
           style={{ width: `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%` }} />
    </div>
  )
}

/** Small inline help marker — scientific defaults need explaining, not hiding. */
export function Info({ text }: { text: string }) {
  return (
    <span title={text}
      className="inline-flex items-center justify-center w-3.5 h-3.5 rounded-full border
                 border-line text-[9px] text-muted align-middle ml-1 cursor-help select-none">
      ?
    </span>
  )
}
