import { DayPartIcon } from './DayPartIcon'
import { AnimatePresence, motion } from 'motion/react'
import { useState, type ReactNode } from 'react'
import type { Showcase, StepInfo } from '../types'
import { enter } from './motion'
import { Bone } from './Skeleton'
import { StepIcon } from './StepIcon'
import { ProductMarquee } from './Marquee'
import { Products } from './Products'
import { Pill } from './ui'

export type SectionId = 'about' | 'routine' | 'products'

const inputs = [
  { tile: 'bg-cream/75', title: 'An optional selfie',
    text: 'A photo model looks for six concerns: acne, blackheads, dark spots, redness, visible pores and fine lines. You can skip it.' },
  { tile: 'bg-dried-sage', title: "Today's weather",
    text: 'UV, humidity and temperature where you are adjust the routine, for example a stronger sunscreen on a high-UV day.' },
  { tile: 'bg-blush/75', title: 'Your answers',
    text: 'Thirteen short questions about how your skin behaves, your goals and the ingredients you want or avoid. They decide your skin type.' },
]

/** The home page below the hero, one section after another: About SkinIQ, Skincare Routine, Skincare Products.
 *  The hero's links scroll to the section ids. */
export function HomeSections({ showcase, onStart }: { showcase: Showcase | null; onStart: () => void }) {
  return (
    <>
      <div id="about" className="scroll-mt-6 pt-12 sm:pt-16"><About onStart={onStart} /></div>
      <div id="routine" className="mt-24 md:mt-28">
        <Panel data={showcase}>{(s) => <Routine showcase={s} />}</Panel>
      </div>
      <div id="products" className="scroll-mt-6 pt-2 sm:pt-4">
        <Panel data={showcase}>{(s) => (
          <>
            {s.products.length > 0 && <ProductMarquee products={s.products} label="Some of the products SkinIQ chooses from" />}
            <Products showcase={s} />
          </>
        )}</Panel>
      </div>
    </>
  )
}

function Panel({ data, children }: { data: Showcase | null; children: (s: Showcase) => ReactNode }) {
  if (data) return children(data)
  return (
    <div className="mx-auto grid max-w-6xl gap-4 px-4 sm:px-8" aria-busy="true">
      <span className="sr-only">Loading</span>
      {[0, 1, 2].map((i) => <Bone key={i} className="h-48 rounded-[32px]!" />)}
    </div>
  )
}

function About({ onStart }: { onStart: () => void }) {
  return (
    <section className="mx-auto max-w-6xl px-4 sm:px-8">
      <h2 className="text-[clamp(2rem,3.6vw,3rem)] leading-[1.1]">
        A Korean skincare routine, morning and night, chosen for your skin and today's weather.
      </h2>
      <div className="mt-5 flex flex-col items-start gap-6 sm:flex-row sm:items-center sm:gap-10">
        <p className="max-w-[62ch]">
          Every product comes with the reason it was picked: the ingredients that help you, and anything to be careful
          with. It takes about five minutes.
        </p>
        <Pill onClick={onStart} className="min-h-13 shrink-0 bg-ink! px-8 text-base text-white! hover:bg-deep!">Start the analysis</Pill>
      </div>

      <h3 className="mt-16 mb-6 text-[1.75rem]">What SkinIQ looks at</h3>
      {/* One row on wide screens, one column on phones */}
      <ul className="grid gap-5 md:grid-cols-3">
        {inputs.map((i) => (
          <li key={i.title}
            className={`${i.tile} rounded-[36px] border border-white/70 p-8 backdrop-blur-md`}>
            <h4 className="font-display text-[clamp(1.35rem,1.8vw,1.6rem)] leading-tight">{i.title}</h4>
            <p className="mt-3 leading-relaxed">{i.text}</p>
          </li>
        ))}
      </ul>
    </section>
  )
}

function Routine({ showcase }: { showcase: Showcase }) {
  const [part, setPart] = useState<'morning' | 'evening'>('morning')
  const [picked, setPicked] = useState(0)
  const steps = showcase.routine[part]
  const current = steps[Math.min(picked, steps.length - 1)]
  const switchTo = (p: 'morning' | 'evening') => { setPart(p); setPicked(0) }

  return (
    // Rises into view as the About section scrolls away; on wide screens it fills exactly one screen
    <motion.section aria-label="Skincare routine" initial={{ opacity: 0, y: 48 }} whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }} transition={enter(0.8)}
      className="mx-auto max-w-6xl px-4 sm:px-8">
      <div>
        <h2 className="text-[clamp(2rem,3.6vw,3rem)] leading-[1.05]">K-beauty routine, step by step</h2>
        <p className="mt-4">
          SkinIQ recommends suitable products for each skincare step. The 10-step Korean skincare routine is divided into
          AM (protection and hydration) and PM (deep cleansing and repair) routines to make daily skincare more
          manageable.
        </p>
        <p className="mt-4 text-ink-soft">
          <strong className="font-semibold text-ink">Skincare tip:</strong> You don't need to follow all 10 steps! The
          routine is flexible and can be simplified based on your preference and lifestyle.
        </p>
      </div>

      {/* The AM/PM switch and the wheel together fit one screen */}
      <div className="mt-8 flex flex-col items-start md:items-center">
        <div className="inline-flex rounded-full border border-ink/25 bg-white/50 p-1" role="group" aria-label="Routine">
          {(['morning', 'evening'] as const).map((p) => (
            <button key={p} type="button" aria-pressed={part === p} onClick={() => switchTo(p)}
              className={`inline-flex min-h-10 items-center gap-1.5 rounded-full px-5 text-sm font-medium transition-colors ${part === p ? 'bg-blush text-ink' : 'text-ink hover:bg-cream/75'}`}>
              <DayPartIcon part={p} />{p === 'morning' ? 'AM' : 'PM'}
            </button>
          ))}
        </div>

      {/* Wide screens: the steps around a ring, sized so the switch and ring fit the screen height */}
      <div className="relative mt-2 hidden aspect-square w-[min(640px,calc(100svh-6.5rem),90vw)] md:block">
        <div className="absolute inset-[11%] rounded-full border border-ink/35" aria-hidden="true" />
        <div className="absolute inset-[26%] grid place-items-center text-center">
          <AnimatePresence mode="wait">
            <motion.div key={`${part}-${current.step}`} initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }} transition={enter(0.3)} aria-live="polite">
              <p className="font-mono text-xs text-ink-soft">Step {steps.indexOf(current) + 1} of {steps.length}</p>
              <p className="mt-1 font-display text-[clamp(1.2rem,2vw,1.6rem)] leading-tight">{current.label}</p>
              <p className="mx-auto mt-2 max-w-[28ch] text-[0.88rem] leading-snug">{current.purpose}</p>
              <p className="mt-2 text-[0.78rem] text-ink-soft">{current.frequency}</p>
            </motion.div>
          </AnimatePresence>
        </div>
        <ol>
          {steps.map((s, i) => {
            const angle = (i / steps.length) * 2 * Math.PI - Math.PI / 2
            const left = 50 + 39 * Math.cos(angle), top = 50 + 39 * Math.sin(angle)
            const on = s === current
            return (
              <li key={`${part}-${s.step}`} className="absolute -translate-x-1/2 -translate-y-1/2" style={{ left: `${left}%`, top: `${top}%` }}>
                <motion.button type="button" onClick={() => setPicked(i)} aria-pressed={on}
                  initial={{ opacity: 0, scale: 0.8 }} animate={{ opacity: 1, scale: 1 }} transition={enter(0.35, i * 0.04)}
                  className="group flex w-24 flex-col items-center gap-1.5 text-center">
                  <span className={`grid h-14 w-14 place-items-center rounded-full border transition-colors ${on ? 'border-white/70 bg-cream text-ink' : 'border-white bg-white text-ink group-hover:border-blush'}`}>
                    <StepIcon step={s.step} />
                  </span>
                  <span className={`rounded-full bg-paper/85 px-2 py-0.5 text-[0.76rem] leading-tight ${on ? 'font-semibold' : ''}`}>{i + 1}. {short(s)}</span>
                </motion.button>
              </li>
            )
          })}
        </ol>
      </div>

      {/* Phones: the steps down one straight line */}
      <ol className="relative mt-8 md:hidden">
        {steps.map((s, i) => (
          <li key={`${part}-${s.step}`} className="relative flex gap-4 pb-6 last:pb-0">
            {/* the line runs from this icon to the next one, so it ends at the last icon */}
            {i < steps.length - 1 && <span className="absolute top-5 bottom-0 left-5 w-px bg-ink/30" aria-hidden="true" />}
            <span className="relative z-10 grid h-10 w-10 shrink-0 place-items-center rounded-full border border-ink/15 bg-white">
              <StepIcon step={s.step} className="h-7 w-7" />
            </span>
            <div className="pt-1.5">
              <p className="font-display text-[1.1rem] leading-tight">{i + 1}. {s.label}</p>
              <p className="mt-1 text-[0.92rem] leading-snug">{s.purpose}</p>
              <p className="mt-1 text-[0.8rem] text-ink-soft">{s.frequency}</p>
            </div>
          </li>
        ))}
      </ol>
      </div>
    </motion.section>
  )
}

// Ring labels need to be short; the full name shows in the middle
const short = (s: StepInfo) => ({ exfoliator: 'Exfoliator', treatment: 'Serum', first_cleanser: 'Oil cleanser' } as Record<string, string>)[s.step] ?? s.label
