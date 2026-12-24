import { Monogram } from './ui'

export type NavItem = { label: string; onClick: () => void }

/** Top bar on the page (never over the film), one row at every width: the name on the left, the section links
 *  in the middle (home page only), both in the same size of spaced capitals (the name bold), and the SN monogram on
 *  the right. */
export function SiteHeader({ nav = [], onHome }: { nav?: NavItem[]; onHome: () => void }) {
  return (
    <header className="relative z-10 bg-paper">
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-x-2 px-3 py-0.5 font-sans text-[clamp(0.6rem,2.6vw,0.78rem)] leading-none tracking-[0.08em] uppercase sm:gap-x-3 sm:px-5 sm:py-1 sm:text-[0.8rem] sm:tracking-[0.16em] [&_button]:uppercase">
        <button type="button" onClick={onHome} className="min-h-10 justify-self-start font-display text-[clamp(1.05rem,4vw,1.35rem)] tracking-[-0.01em] whitespace-nowrap normal-case!">Skin Notes</button>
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

/** Mist-blue footer: what Skin Notes is, links, the medical note, and the name set large across the page. */
export function SiteFooter({ nav = [] }: { nav?: NavItem[] }) {
  return (
    <footer className="mt-24 bg-mist text-ink">
      <div className="mx-auto grid max-w-7xl gap-10 px-4 pt-14 sm:grid-cols-3 sm:px-8">
        <div>
          <h2 className="font-sans text-[0.75rem] font-medium uppercase tracking-[0.16em]">Skin Notes</h2>
          <p className="mt-3 max-w-[34ch] text-[0.95rem]">
            A Korean skincare routine, morning and night, chosen for your skin and today's weather.
          </p>
        </div>
        {nav.length > 0 && (
          <div>
            <h2 className="font-sans text-[0.75rem] font-medium uppercase tracking-[0.16em]">Explore</h2>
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
          <h2 className="font-sans text-[0.75rem] font-medium uppercase tracking-[0.16em]">Please note</h2>
          <p className="mt-3 max-w-[44ch] text-[0.95rem]">
            Skin Notes gives general skincare guidance. It is not a medical diagnosis. See a dermatologist for
            persistent or severe skin problems.
          </p>
        </div>
      </div>
      <p aria-hidden="true"
        className="mx-auto mt-16 max-w-7xl overflow-hidden px-4 text-center font-display text-[clamp(3rem,13.4vw,12.5rem)] leading-[0.82] tracking-[0.04em] whitespace-nowrap uppercase sm:px-8">
        Skin Notes
      </p>
      <p className="mx-auto max-w-7xl px-4 pt-6 pb-8 text-[0.78rem] text-ink-soft sm:px-8">© {new Date().getFullYear()} Skin Notes</p>
    </footer>
  )
}
