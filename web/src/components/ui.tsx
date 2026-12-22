import type { ButtonHTMLAttributes, ReactNode } from 'react'

type PillProps = ButtonHTMLAttributes<HTMLButtonElement> & { tone?: 'ink' | 'line' | 'quiet' }

export function Pill({ tone = 'ink', className = '', ...rest }: PillProps) {
  const tones = {
    ink: 'bg-sand text-ink hover:bg-cream/75 disabled:bg-sand/50 disabled:text-ink/60',
    line: 'border border-ink/40 text-ink hover:bg-cream/75 disabled:opacity-40',
    quiet: 'text-ink-soft underline underline-offset-4 decoration-ink/30 hover:decoration-ink px-1!',
  }
  return (
    <button
      type="button"
      className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-full px-6 text-[0.95rem] font-medium transition-colors disabled:cursor-not-allowed ${tones[tone]} ${className}`}
      {...rest}
    />
  )
}

export function Wordmark({ className = '' }: { className?: string }) {
  return (
    <span className={`font-display font-normal tracking-[-0.035em] ${className}`}>
      SkinIQ
    </span>
  )
}

export function Callout({ tone, title, small = false, children }: { tone: 'note' | 'ok' | 'warn'; title?: string; small?: boolean; children: ReactNode }) {
  const style = tone === 'warn' ? 'bg-clay text-warn'
    : tone === 'ok' ? 'bg-sage/40 text-pine'   // light, see-through green for good news, deep green text
    : 'bg-sage text-ink'
  return (
    <div role={tone === 'warn' ? 'alert' : 'status'} className={`rounded-2xl px-5 py-4 ${small ? 'text-[0.9rem]' : 'text-[0.95rem]'} ${style}`}>
      {title && <p className="mb-1 font-semibold">{title}</p>}
      {children}
    </div>
  )
}
