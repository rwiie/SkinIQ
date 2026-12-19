import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useState } from 'react'
import { getShowcase } from '../api'
import type { Showcase } from '../types'
import { HomeTabs } from './HomeTabs'
import { ProductMarquee } from './Marquee'
import { enter } from './motion'
import { PouringBottle } from './PouringBottle'
import { Wordmark } from './ui'

/** Full-screen opening: the SkinIQ bottle pours its essence across the wordmark. */
function Hero({ onStart }: { onStart: () => void }) {
  const reduce = useReducedMotion()
  const down = () => document.getElementById('home-content')?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth' })
  return (
    <section className="hero-bg relative h-svh min-h-[34rem] overflow-hidden" aria-labelledby="hero-title">
      <h1 id="hero-title"
        className="wordmark-rise absolute inset-x-0 top-[24%] -translate-y-1/2 sm:top-[47%] text-center text-[clamp(5.5rem,24vw,22rem)] leading-none text-ink">
        <Wordmark />
      </h1>
      <PouringBottle />
      <header className="absolute inset-x-0 top-0 z-10 flex items-center justify-between gap-4 px-4 py-5 sm:px-8 sm:py-7">
        <span className="text-[0.95rem] sm:text-lg">Personalized Korean skincare</span>
        <button type="button" onClick={onStart}
          className="min-h-12 shrink-0 rounded-full border border-white/70 bg-white/35 px-6 text-[0.95rem] font-medium shadow-[0_8px_30px_-10px_rgb(23_35_58/0.45)] backdrop-blur-md transition-colors hover:bg-white/70 sm:min-h-14 sm:px-9 sm:text-base">
          Start the analysis
        </button>
      </header>
      <motion.button type="button" onClick={down} aria-label="Scroll to learn about SkinIQ"
        initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} transition={enter(0.5, 1.8)}
        className="absolute bottom-4 left-1/2 z-10 grid h-12 w-12 -translate-x-1/2 place-items-center rounded-full text-ink hover:bg-white/40">
        <svg viewBox="0 0 24 24" className="scroll-hint h-7 w-7" aria-hidden="true">
          <path d="M12 4v15M5.5 12.5 12 19l6.5-6.5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </motion.button>
    </section>
  )
}

export function Home({ onStart }: { onStart: () => void }) {
  const [showcase, setShowcase] = useState<Showcase | null>(null)
  useEffect(() => { getShowcase().then(setShowcase).catch(() => setShowcase(null)) }, [])

  return (
    <>
      <Hero onStart={onStart} />
      <div id="home-content" className="home-bg pb-20">
        {showcase && showcase.products.length > 0 &&
          <ProductMarquee products={showcase.products} label="Some of the products SkinIQ chooses from" />}
        <HomeTabs showcase={showcase} onStart={onStart} />
        <p className="mx-auto mt-16 max-w-6xl px-4 text-sm text-ink-soft sm:px-8">
          SkinIQ gives general skincare guidance from a Final Year Project prototype. It is not a medical diagnosis. See a
          dermatologist for persistent or severe skin problems.
        </p>
      </div>
    </>
  )
}
