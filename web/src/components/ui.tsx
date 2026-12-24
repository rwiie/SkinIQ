import type { ComponentPropsWithRef, ReactNode } from 'react'

type PillProps = ComponentPropsWithRef<'button'> & { tone?: 'ink' | 'line' | 'quiet' }

export function Pill({ tone = 'ink', className = '', ...rest }: PillProps) {
  const tones = {
    ink: 'bg-ink text-paper hover:bg-ink/85 disabled:bg-ink/35 disabled:text-paper/90',
    line: 'border border-ink text-ink hover:bg-ink hover:text-paper disabled:opacity-40',
    quiet: 'text-ink-soft underline underline-offset-4 decoration-ink/30 hover:decoration-ink px-1!',
  }
  return (
    <button
      type="button"
      className={`inline-flex min-h-11 items-center justify-center gap-2 rounded-full px-6 text-[0.8rem] font-medium uppercase tracking-[0.12em] transition-colors disabled:cursor-not-allowed ${tones[tone]} ${className}`}
      {...rest}
    />
  )
}

export function Wordmark({ className = '' }: { className?: string }) {
  return (
    <span className={`font-display font-normal tracking-[-0.01em] ${className}`}>
      Skin Notes
    </span>
  )
}

/** The SN monogram (traced from the client's logo); takes the text colour. */
export function Monogram({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 193.12 151.50" className={className} aria-hidden="true" focusable="false">
      <path fill="currentColor" fillRule="evenodd" d="M11.25 14.75 L9.62 16.88 L7.62 20.12 L5.62 24.62 L4.50 28.62 L3.62 34.88 L3.75 39.38 L4.75 44.75 L6.50 49.50 L9.88 55.25 L12.38 58.38 L16.50 62.50 L19.75 65.12 L24.75 68.50 L31.12 72.12 L37.88 75.50 L46.75 79.50 L48.25 80.38 L51.38 81.62 L61.38 86.75 L69.50 91.75 L74.12 95.38 L77.38 98.62 L80.38 102.50 L82.38 106.12 L83.50 109.12 L83.62 110.38 L84.38 113.00 L84.62 119.88 L84.38 122.62 L83.38 126.75 L82.62 128.25 L82.38 129.38 L80.50 133.00 L78.25 136.12 L76.12 138.38 L73.38 140.62 L70.75 142.38 L67.00 144.38 L63.62 145.62 L62.50 145.75 L60.38 146.50 L55.62 147.25 L52.50 147.50 L47.25 147.50 L40.25 146.38 L34.62 144.50 L28.38 141.38 L25.12 139.12 L22.00 136.50 L19.50 134.12 L16.62 130.88 L11.50 123.50 L8.38 117.50 L6.62 113.38 L4.50 107.00 L3.38 102.25 L2.75 98.12 L2.12 97.12 L0.75 97.00 L0.00 97.75 L0.75 122.25 L0.75 133.38 L1.00 135.88 L2.12 137.12 L11.25 142.25 L14.62 143.62 L15.88 144.38 L23.88 147.38 L31.25 149.38 L32.88 149.50 L36.88 150.38 L45.50 151.25 L53.75 151.25 L61.00 150.38 L66.12 149.25 L72.25 147.25 L78.62 144.25 L83.00 141.38 L87.00 138.00 L91.38 133.25 L94.12 129.00 L96.25 124.50 L98.25 117.88 L99.00 112.25 L99.00 107.38 L98.25 101.88 L97.00 97.38 L95.00 92.88 L93.12 89.75 L90.12 85.88 L86.12 81.88 L83.62 79.88 L79.25 76.75 L74.38 73.75 L60.88 66.88 L59.62 66.50 L56.25 64.75 L53.12 63.50 L42.50 58.38 L35.25 54.38 L30.38 51.25 L25.88 47.62 L22.62 44.25 L20.38 41.12 L18.62 37.75 L17.50 34.00 L17.25 31.88 L17.12 28.00 L17.50 23.62 L18.62 19.88 L19.50 17.88 L20.75 15.75 L22.75 13.12 L25.12 10.75 L27.75 8.75 L31.25 6.75 L34.00 5.62 L38.25 4.50 L42.88 3.88 L48.62 3.88 L54.25 4.62 L57.38 5.50 L60.38 6.62 L64.25 8.75 L66.75 10.62 L69.62 13.38 L71.25 15.25 L73.25 18.25 L74.50 20.62 L76.25 25.00 L76.62 26.88 L77.25 28.50 L78.25 34.38 L79.00 45.12 L79.12 55.25 L79.88 55.88 L81.88 55.88 L82.62 55.12 L82.62 40.62 L83.00 29.88 L83.38 29.25 L83.88 29.25 L84.38 29.62 L96.38 45.50 L105.62 58.50 L115.38 71.38 L129.38 90.50 L134.75 98.25 L148.38 116.50 L156.50 128.00 L171.75 148.62 L172.38 149.25 L173.25 149.62 L174.88 149.62 L175.62 149.00 L175.62 33.62 L175.75 29.00 L176.38 22.12 L177.62 16.62 L179.62 12.25 L180.88 10.50 L183.00 8.50 L186.38 6.62 L189.25 5.75 L192.50 5.25 L193.00 4.62 L193.00 3.38 L192.62 2.88 L192.00 2.62 L154.12 2.62 L153.75 2.75 L153.25 3.50 L153.38 4.75 L153.62 5.12 L154.75 5.50 L157.88 5.75 L160.88 6.62 L164.12 8.62 L166.25 10.75 L168.12 13.75 L169.25 16.38 L170.50 21.38 L171.38 30.88 L171.50 105.88 L171.38 118.25 L171.00 118.75 L170.50 118.62 L169.88 118.00 L163.38 109.38 L154.00 96.25 L140.62 78.38 L122.00 52.62 L98.25 20.62 L94.50 16.25 L91.75 13.50 L86.62 9.62 L81.75 6.88 L76.88 4.75 L75.62 4.50 L74.38 3.88 L72.62 3.50 L70.75 2.75 L69.00 2.50 L66.75 1.75 L64.25 1.50 L61.25 0.75 L52.88 0.00 L45.50 0.00 L37.00 0.88 L34.88 1.50 L32.38 1.88 L26.62 3.75 L21.88 6.00 L17.62 8.75 L13.88 11.88 Z" />
    </svg>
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
