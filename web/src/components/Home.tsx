import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import { getShowcase } from '../api'
import type { Showcase } from '../types'
import { HomeSections, type SectionId } from './HomeSections'
import { enter } from './motion'

const NAV: { tab: SectionId; label: string }[] = [
  { tab: 'about', label: 'About' },
  { tab: 'routine', label: 'Routines' },
  { tab: 'products', label: 'Products' },
]

/** Full-screen opening: the serum-swatch photo, the navigation bar and the headline. */
function Hero({ onNav, onStart }: { onNav: (t: SectionId) => void; onStart: () => void }) {
  const reduce = useReducedMotion()
  const down = () => document.getElementById('home-content')?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' })
  return (
    <section className="hero-bg relative h-svh min-h-[34rem] overflow-hidden text-ink" aria-labelledby="hero-title">
      {/* Background film of petals in serum; a still (the CSS background) when motion is reduced */}
      {!reduce && (
        <video className="absolute inset-0 h-full w-full object-cover" src={`${import.meta.env.BASE_URL}hero.mp4`}
          autoPlay muted loop playsInline preload="auto" aria-hidden="true" tabIndex={-1} />
      )}
      <header className="absolute inset-x-0 top-0 z-10 flex items-center justify-between gap-3 px-4 py-5 sm:px-[6vw] sm:py-9">
        <a href="#" onClick={(e) => { e.preventDefault(); window.scrollTo({ top: 0 }) }}
          className="text-[0.95rem] font-medium tracking-[0.02em] sm:text-[1.35rem]">SKINIQ</a>
        <nav aria-label="Home" className="sm:absolute sm:left-1/2 sm:-translate-x-1/2">
          <ul className="flex items-center text-[0.8rem] tracking-[0.03em] sm:text-[1.35rem]">
            {NAV.map((n) => (
              <li key={n.tab} className="flex items-center before:content-['|'] before:px-1.5 before:font-light sm:before:px-5 last:after:content-['|'] last:after:px-1.5 last:after:font-light sm:last:after:px-5">
                <button type="button" onClick={() => onNav(n.tab)}
                  className="min-h-11 uppercase underline-offset-[6px] decoration-1 hover:underline">{n.label}</button>
              </li>
            ))}
          </ul>
        </nav>
      </header>

      <div className="wordmark-rise absolute inset-x-0 top-1/2 -translate-y-1/2 px-4 text-center">
        <p className="font-display text-[clamp(1.35rem,2.4vw,2.6rem)] tracking-[-0.01em]">Personalized Korean Skincare</p>
        <h1 id="hero-title" className="mx-auto mt-2 max-w-[18ch] font-sans text-[clamp(2.6rem,5.6vw,6.2rem)] font-normal leading-[1.05] tracking-[-0.02em] sm:max-w-none">
          Discover Your Skin. Define Your Glow.
        </h1>
        <button type="button" onClick={onStart}
          className="mt-8 min-h-13 rounded-full bg-deep px-9 text-base font-medium text-white shadow-[0_10px_30px_-12px_rgb(43_30_24/0.55)] transition-colors hover:bg-ink sm:mt-10 sm:min-h-14 sm:px-11 sm:text-lg">
          Start the analysis
        </button>
      </div>

      <motion.button type="button" onClick={down} aria-label="Scroll to learn about SkinIQ"
        initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} transition={enter(0.5, 1.2)}
        className="absolute bottom-3 left-1/2 z-10 grid h-14 w-14 -translate-x-1/2 place-items-center rounded-full text-ink hover:bg-white/30">
        <svg viewBox="0 0 48 24" className="scroll-hint h-6 w-12" aria-hidden="true">
          <path d="M3 4 24 20 45 4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </motion.button>
    </section>
  )
}

export function Home({ onStart }: { onStart: () => void }) {
  const [showcase, setShowcase] = useState<Showcase | null>(null)
  const reduce = useReducedMotion()
  // A link in the hero scrolls to its section
  const go = (id: SectionId) => document.getElementById(id)?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' })
  useEffect(() => { getShowcase().then(setShowcase).catch(() => setShowcase(null)) }, [])

  return (
    <>
      <Hero onNav={go} onStart={onStart} />
      <div id="home-content" className="home-bg pb-20">
        <HomeSections showcase={showcase} onStart={onStart} />
        <p className="mx-auto mt-16 max-w-6xl px-4 text-sm text-ink-soft sm:px-8">
          SkinIQ gives general skincare guidance from a Final Year Project prototype. It is not a medical diagnosis. See a
          dermatologist for persistent or severe skin problems.
        </p>
      </div>
    </>
  )
}
