import { Monogram } from './ui'

export type NavItem = { label: string; onClick: () => void }

/** Top bar on the page (never over the film), one row at every width: the name on the left, the section links
 *  in the middle (home page only), both in the same size of spaced capitals (the name bold), and the SN monogram on
 *  the right. */
export function SiteHeader({ nav = [], onHome }: { nav?: NavItem[]; onHome: () => void }) {
  return (
    <header className="relative z-10 bg-paper">
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-x-2 px-5 py-0.5 font-sans text-[clamp(0.6rem,2.6vw,0.78rem)] leading-none tracking-[0.08em] uppercase sm:gap-x-3 sm:px-9 sm:py-1 sm:text-[0.8rem] sm:tracking-[0.16em] [&_button]:uppercase">
        <button type="button" onClick={onHome} className="min-h-10 justify-self-start font-display text-[clamp(1.05rem,4vw,1.35rem)] tracking-[-0.01em] whitespace-nowrap normal-case!">skin notes.</button>
        {nav.length > 0 && (
          <nav aria-label="Site">
            <ul className="flex items-center gap-x-[1em] sm:gap-x-10">
              {nav.map((n) => (
                <li key={n.label}>
                  <button type="button" onClick={n.onClick}
                    className="min-h-10 underline-offset-[6px] decoration-1 hover:underline">{n.label}</button>
                </li>
              ))}
            </ul>
          </nav>
        )}
        <button type="button" onClick={onHome} aria-label="Skin Notes home"
          className="col-start-3 grid min-h-10 place-items-center justify-self-end pl-2">
          <Monogram className="h-[1.7em]" />
        </button>
      </div>
    </header>
  )
}

// The looped line across the top of the footer: one stroke that makes a small loop at the top and a tall loop at the
// bottom, then crosses itself on the way to the next pair. A curve with x = K t - B sin 2t - C sin t (it runs back
// near both ends of each swing, which makes the loops) and y = -A cos t - E cos 3t (rounder loops). One period is
// drawn with its neighbours and tiled with an SVG pattern, so the line runs on at any width.
const LOOP = { K: 20, B: 40, C: -12, A: 130, E: 10 }
const PERIOD = 2 * Math.PI * LOOP.K
const LOOP_TOP = -146, LOOP_HEIGHT = 292   // the curve's extent in y (±140) plus half the stroke, so the loops touch the edges
const LOOP_PATH = (() => {
  const { K, B, C, A, E } = LOOP, steps = 72, pts: string[] = []
  for (let i = -steps; i <= 2 * steps; i++) {       // the period before, this one and the next
    const t = (i / steps) * 2 * Math.PI
    pts.push(`${(K * t - B * Math.sin(2 * t) - C * Math.sin(t)).toFixed(1)} ${(-A * Math.cos(t) - E * Math.cos(3 * t)).toFixed(1)}`)
  }
  return 'M' + pts.join('L')
})()

function FooterLoops() {
  const tiles = 120   // wider than any screen once scaled to the line's height
  return (
    <svg aria-hidden="true" focusable="false" className="block h-[clamp(4rem,8vw,6.5rem)] w-full text-ink"
      viewBox={`0 ${LOOP_TOP} ${tiles * PERIOD} ${LOOP_HEIGHT}`} preserveAspectRatio="xMidYMid slice">
      <defs>
        <pattern id="footer-loops" patternUnits="userSpaceOnUse" x="0" y={LOOP_TOP} width={PERIOD} height={LOOP_HEIGHT}>
          <path d={LOOP_PATH} transform={`translate(0 ${-LOOP_TOP})`} fill="none"
            stroke="currentColor" strokeWidth="11" strokeLinejoin="round" strokeLinecap="round" />
        </pattern>
      </defs>
      <rect x="0" y={LOOP_TOP} width={tiles * PERIOD} height={LOOP_HEIGHT} fill="url(#footer-loops)" />
    </svg>
  )
}

/** Mist-blue footer: the looped line, what Skin Notes is, links, the medical note, and the name set large across
 *  the page. */
export function SiteFooter({ nav = [] }: { nav?: NavItem[] }) {
  return (
    <footer className="mt-24 bg-mist text-ink">
      <FooterLoops />
      <div className="mx-auto grid max-w-7xl gap-10 px-4 pt-12 sm:grid-cols-3 sm:px-8 sm:pt-14">
        <div>
          <h2 className="font-sans text-[0.75rem] font-medium uppercase tracking-[0.16em]">Skin Notes</h2>
          <p className="mt-3 text-justify text-[0.95rem]">
            A Korean skincare routine, morning and night, chosen for your skin and today's weather.
          </p>
        </div>
        {nav.length > 0 && (
          <div>
            <h2 className="font-sans text-[0.75rem] font-medium uppercase tracking-[0.16em]">Learn more</h2>
            <ul className="mt-2">
              {nav.map((n) => (
                <li key={n.label}>
                  <button type="button" onClick={n.onClick}
                    className="min-h-10 text-[0.95rem] underline-offset-4 hover:underline">{n.label}</button>
                </li>
              ))}
            </ul>
          </div>
        )}
        <div className={nav.length ? '' : 'sm:col-span-2'}>
          <h2 className="font-sans text-[0.75rem] font-medium uppercase tracking-[0.16em]">Disclaimer</h2>
          <p className="mt-3 text-justify text-[0.95rem]">
            Skin Notes gives general skincare guidance, not a medical diagnosis. For persistent or severe skin problems,
            or before using new actives while pregnant, consult a dermatologist.
          </p>
        </div>
      </div>
      {/* the name runs the full width of the screen: "skin notes." is 4.75 em wide in Bodoni Moda, so the size is the
          footer's width (less 1rem each side) divided by that */}
      <div className="mt-16 overflow-hidden pb-10 [container-type:inline-size] sm:pb-14">
        <p aria-hidden="true"
          className="text-center! font-display text-[calc((100cqw-2rem)/4.75)] leading-[0.9] tracking-[-0.01em] whitespace-nowrap">
          skin notes.
        </p>
      </div>
    </footer>
  )
}
