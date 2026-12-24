import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import { getShowcase } from '../api'
import type { Showcase } from '../types'
import { HomeSections, type SectionId } from './HomeSections'
import { enter } from './motion'
import { SiteFooter, SiteHeader, type NavItem } from './SiteChrome'
import { Pill } from './ui'
import heroWater from '../assets/hero-water.webp'

export const SECTIONS: { id: SectionId; label: string }[] = [
  { id: 'about', label: 'About' },
  { id: 'explore', label: 'Explore' },
  { id: 'routine', label: 'Routines' },
  { id: 'products', label: 'Products' },
]

/** Opening screen under the header: the blush-flower film and the headline. */
function Hero({ onStart }: { onStart: () => void }) {
  const reduce = useReducedMotion()
  const down = () => document.getElementById('home-content')?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' })
  return (
    <section className="relative min-h-[30rem] flex-1 text-ink" aria-labelledby="hero-title">
      {/* The film sits in a thin white frame, clear of the screen edges, right under the header. Portrait screens (phones, upright tablets):
          it fills the top half. Landscape screens (desktop, sideways tablets): a wide band across the top. */}
      <div className="hero-bg absolute inset-x-3 top-0 bottom-3 overflow-hidden sm:inset-x-5 sm:bottom-5 portrait:bottom-auto portrait:h-[50%] landscape:bottom-[calc(55%+0.375rem)] sm:landscape:bottom-[calc(55%+0.625rem)] lg:landscape:bottom-[calc(42%+0.625rem)]">
        {/* Film of a blush flower in serum drops; a still (the CSS background) when motion is reduced */}
        {!reduce && (
          <video className="absolute inset-0 h-full w-full object-cover portrait:object-[78%_50%]"
            src={`${import.meta.env.BASE_URL}hero.mp4`} autoPlay muted loop playsInline preload="auto" aria-hidden="true" tabIndex={-1} />
        )}
      </div>
      {/* A soft pink water photo behind the headline, in the same white frame: under the film (a shorter band on landscape screens) */}
      <div aria-hidden="true" style={{ backgroundImage: `url(${heroWater})` }}
        className="absolute inset-x-3 bottom-3 bg-cover bg-center sm:inset-x-5 sm:bottom-5 portrait:top-[calc(50%+0.75rem)] sm:portrait:top-[calc(50%+1.25rem)] landscape:top-[calc(45%+0.375rem)] sm:landscape:top-[calc(45%+0.625rem)] lg:landscape:top-[calc(58%+0.625rem)]" />

      <div className="wordmark-rise absolute inset-x-0 mx-auto max-w-7xl px-4 sm:px-12 landscape:bottom-[calc(1.25rem+3.75rem)] lg:landscape:bottom-[calc(1.25rem+5rem)] lg:landscape:flex lg:landscape:items-end lg:landscape:gap-x-12 portrait:bottom-[9svh] portrait:px-9 sm:portrait:px-14 landscape:pl-10 lg:landscape:pl-20">
        <p className="text-[0.75rem] uppercase tracking-[0.2em] sm:text-[0.8rem]">Personalized Korean skincare</p>
        <h1 id="hero-title" className="mt-4 text-[clamp(2.1rem,5.6vw,5.75rem)] landscape:text-[clamp(1.6rem,3.6vw,3.6rem)] leading-[1.02] tracking-[-0.02em]">
          <span className="block whitespace-nowrap">Discover your skin.</span>
          <span className="block whitespace-nowrap">Define your glow.</span>
        </h1>
        <Pill onClick={onStart} className="mt-8 min-h-13 px-9 sm:mt-10 landscape:mt-5 lg:landscape:mt-0">Analyze my skin</Pill>
      </div>

      <motion.button type="button" onClick={down} aria-label="Scroll to learn about Skin Notes"
        initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} transition={enter(0.5, 1.2)}
        className="absolute bottom-6 left-1/2 z-10 grid h-14 w-14 portrait:bottom-2 -translate-x-1/2 place-items-center rounded-full text-ink">
        <svg viewBox="0 0 48 24" className="scroll-hint h-5 w-10" aria-hidden="true">
          <path d="M3 4 24 20 45 4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </motion.button>
    </section>
  )
}

/** `target`: a section to open at, when a footer link on another page leads here. */
export function Home({ onStart, target }: { onStart: () => void; target?: SectionId }) {
  const [showcase, setShowcase] = useState<Showcase | null>(null)
  const [loaded, setLoaded] = useState(false)
  const reduce = useReducedMotion()
  // A link in the header or footer scrolls to its section
  const go = (id: SectionId) => document.getElementById(id)?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' })
  useEffect(() => { getShowcase().then(setShowcase).catch(() => setShowcase(null)).finally(() => setLoaded(true)) }, [])
  // Opened from another page's footer: jump to the section once the sections above it have their final height
  // (About and Explore sit above the parts that wait for the showcase)
  const [jumped, setJumped] = useState(false)
  useEffect(() => {
    if (!target || jumped || (!loaded && target !== 'about' && target !== 'explore')) return
    document.getElementById(target)?.scrollIntoView({ behavior: 'auto' })
    setJumped(true)
  }, [target, loaded, jumped])

  const nav: NavItem[] = SECTIONS.map((n) => ({ label: n.label, onClick: () => go(n.id) }))

  return (
    <>
      {/* The header and the film together fill the first screen */}
      <div className="flex min-h-svh flex-col">
        <SiteHeader nav={nav} onHome={() => window.scrollTo({ top: 0 })} />
        <Hero onStart={onStart} />
      </div>
      <div id="home-content" className="home-bg">
        <HomeSections showcase={showcase} />
      </div>
      <SiteFooter nav={nav} />
    </>
  )
}
