import { AnimatePresence, motion } from 'motion/react'
import { useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import combination from '../assets/skin-combination.jpg'
import dry from '../assets/skin-dry.jpg'
import normal from '../assets/skin-normal.jpg'
import oily from '../assets/skin-oily.jpg'
import type { Showcase, StepInfo } from '../types'
import { enter } from './motion'
import { Bone } from './Skeleton'
import { StepIcon } from './StepIcon'
import { Products } from './Products'
import { Pill } from './ui'

const backgrounds: Record<string, string> = { normal, oily, dry, combination }

// short: the label on phones, where four full labels don't fit
const TABS = [
  { id: 'about', label: 'About SkinIQ', short: 'About' },
  { id: 'types', label: 'Skin Types', short: 'Skin types' },
  { id: 'routine', label: 'Skincare Routine', short: 'Routine' },
  { id: 'products', label: 'Skincare Products', short: 'Products' },
] as const
type TabId = (typeof TABS)[number]['id']

const inputs = [
  { tile: 'bg-bloom/75', title: 'Your answers',
    text: 'Thirteen short questions about how your skin behaves, your goals and the ingredients you want or avoid. They decide your skin type.' },
  { tile: 'bg-seaglass/75', title: 'An optional selfie',
    text: 'A photo model looks for six concerns: acne, blackheads, dark spots, redness, visible pores and fine lines. You can skip it.' },
  { tile: 'bg-fog/75', title: "Today's weather",
    text: 'UV, humidity and temperature where you are adjust the routine, for example a stronger sunscreen on a high-UV day.' },
]

/** The sticky segmented bar and its four panels: About SkinIQ, Skin Types, Skincare Routine, Skincare Products. */
export function HomeTabs({ showcase, onStart }: { showcase: Showcase | null; onStart: () => void }) {
  const [tab, setTab] = useState<TabId>('about')
  const top = useRef<HTMLDivElement>(null)
  const refs = useRef<Record<string, HTMLButtonElement | null>>({})
  const base = useId()

  const choose = (id: TabId) => {
    setTab(id)
    // Bring the start of the new panel into view if the reader had scrolled past it
    const el = top.current
    if (el && el.getBoundingClientRect().top < 0) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }
  const onKey = (e: KeyboardEvent) => {
    const i = TABS.findIndex((t) => t.id === tab)
    const next = e.key === 'ArrowRight' ? (i + 1) % TABS.length : e.key === 'ArrowLeft' ? (i + TABS.length - 1) % TABS.length
      : e.key === 'Home' ? 0 : e.key === 'End' ? TABS.length - 1 : -1
    if (next < 0) return
    e.preventDefault()
    choose(TABS[next].id)
    refs.current[TABS[next].id]?.focus()
  }

  return (
    <div ref={top} id="discover" className="scroll-mt-0">
      <div className="sticky top-3 z-30 px-3 sm:top-5">
        <div role="tablist" aria-label="Learn about SkinIQ" onKeyDown={onKey}
          className="mx-auto grid max-w-4xl grid-cols-4 rounded-full border border-white/80 bg-white/80 p-1.5 shadow-[0_10px_30px_-12px_rgb(23_35_58/0.35)] backdrop-blur-md">
          {TABS.map((t) => (
            <button key={t.id} ref={(el) => { refs.current[t.id] = el }} type="button" role="tab" id={`${base}-${t.id}`}
              aria-selected={tab === t.id} aria-controls={`${base}-${t.id}-panel`} tabIndex={tab === t.id ? 0 : -1}
              onClick={() => choose(t.id)}
              className={`relative min-h-11 rounded-full px-1.5 text-[0.82rem] leading-tight font-medium transition-colors sm:text-[0.98rem] ${tab === t.id ? 'text-white' : 'text-ink hover:text-deep'}`}>
              {tab === t.id && (
                <motion.span layoutId={`${base}-pill`} className="absolute inset-0 rounded-full bg-ink"
                  transition={{ type: 'spring', stiffness: 480, damping: 38 }} />
              )}
              <span className="relative sm:hidden">{t.short}</span>
              <span className="relative hidden sm:inline">{t.label}</span>
            </button>
          ))}
        </div>
      </div>

      <AnimatePresence mode="wait" initial={false}>
        <motion.div key={tab} role="tabpanel" id={`${base}-${tab}-panel`} aria-labelledby={`${base}-${tab}`} tabIndex={-1}
          initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -8 }} transition={enter(0.38)}
          className="pt-10 sm:pt-14">
          {tab === 'about' && <About onStart={onStart} />}
          {tab === 'types' && <Panel data={showcase}>{(s) => <SkinTypes showcase={s} onStart={onStart} />}</Panel>}
          {tab === 'routine' && <Panel data={showcase}>{(s) => <Routine showcase={s} />}</Panel>}
          {tab === 'products' && <Panel data={showcase}>{(s) => <Products showcase={s} />}</Panel>}
        </motion.div>
      </AnimatePresence>
    </div>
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
      <div className="grid gap-8 md:grid-cols-[1.3fr_1fr] md:items-end md:gap-16">
        <h2 className="max-w-[24ch] text-[clamp(2rem,3.6vw,3rem)] leading-[1.1]">
          A Korean skincare routine, morning and night, chosen for your skin and today's weather.
        </h2>
        <div className="flex flex-col items-start gap-5">
          <p className="max-w-[46ch]">
            Every product comes with the reason it was picked: the ingredients that help you, and anything to be careful
            with. It takes about five minutes.
          </p>
          <Pill onClick={onStart} className="min-h-13 bg-ink! px-8 text-base hover:bg-deep!">Start the analysis</Pill>
        </div>
      </div>

      <h3 className="mt-16 mb-6 text-[1.75rem]">What SkinIQ looks at</h3>
      <ul className="grid gap-5 md:grid-cols-2">
        {inputs.map((i, n) => (
          <li key={i.title}
            className={`${i.tile} flex min-h-60 flex-col justify-between rounded-[36px] border border-white/70 p-8 backdrop-blur-md sm:p-10 ${n === 2 ? 'md:col-span-2 md:mx-auto md:w-[calc(50%-0.625rem)]' : ''}`}>
            <h4 className="font-display text-[clamp(1.9rem,3vw,2.5rem)] leading-tight">{i.title}</h4>
            <p className="mt-8 max-w-[40ch] leading-relaxed">{i.text}</p>
          </li>
        ))}
      </ul>
    </section>
  )
}

// Close-up skin bands, one per type, with the text centred on the skin. A warm shade behind the
// text (about 5:1 for white on the typical pixel, with the text shadow for the bright specks)
// fades out towards the edges, so the skin stays light around it.
const SCRIM = 'radial-gradient(ellipse 60% 70% at 50% 50%, rgb(46 24 14 / 0.42), rgb(46 24 14 / 0.12))'
const onSkin = { textShadow: '0 1px 14px rgb(46 24 14 / 0.55)' }

function SkinTypes({ showcase, onStart }: { showcase: Showcase; onStart: () => void }) {
  return (
    <section aria-labelledby="skin-types-title" className="text-center text-white">
      <ul>
        {showcase.skin_types.map((t, i) => (
          <li key={t.key} className="bg-cover bg-center" style={{ backgroundImage: `${SCRIM}, url(${backgrounds[t.key]})` }}>
            <div className={`mx-auto flex max-w-3xl flex-col items-center justify-center px-5 ${i === 0 ? 'min-h-[25rem] py-14 sm:min-h-[30rem]' : 'min-h-[15rem] py-12 sm:min-h-[18rem]'}`}
              style={onSkin}>
              {i === 0 && (
                <>
                  <h2 id="skin-types-title" className="font-sans text-[clamp(2.6rem,7vw,4.6rem)] font-bold uppercase leading-none tracking-[0.02em]">
                    Skin types
                  </h2>
                  <p className="mt-4 mb-14 max-w-[46ch] text-[1rem] text-white/90 sm:mb-16">
                    SkinIQ works out yours from how your skin feels during the day: how oily it gets, where, and whether
                    it feels tight or flaky.
                  </p>
                </>
              )}
              <h3 className="font-sans text-[clamp(2rem,5vw,3.2rem)] font-bold uppercase leading-none tracking-[0.03em]">{t.label}</h3>
              <p className="mt-3 max-w-[34ch] text-[1.08rem] leading-snug sm:text-[1.2rem]">{t.summary}</p>
            </div>
          </li>
        ))}
      </ul>
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-center gap-5 px-4 py-12 text-ink sm:px-8">
        <p className="font-display text-[1.6rem]">Not sure which is yours?</p>
        <Pill onClick={onStart}>Find out with the analysis</Pill>
      </div>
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
    <section aria-label="Skincare routine" className="mx-auto max-w-6xl px-4 sm:px-8">
      <div className="flex flex-wrap items-end justify-between gap-5">
        <div>
          <h2 className="text-[clamp(2rem,4.4vw,3.4rem)] leading-[1.05]">The Korean routine, step by step</h2>
          <p className="mt-3 max-w-[54ch] text-ink-soft">
            Thin layers, lightest first. SkinIQ picks a product for each step; masks and exfoliators are only for some nights.
          </p>
        </div>
        <div className="flex rounded-full border border-deep/50 bg-white/50 p-1" role="group" aria-label="Routine">
          {(['morning', 'evening'] as const).map((p) => (
            <button key={p} type="button" aria-pressed={part === p} onClick={() => switchTo(p)}
              className={`min-h-10 rounded-full px-5 text-sm font-medium transition-colors ${part === p ? 'bg-deep text-white' : 'text-ink hover:text-deep'}`}>
              {p === 'morning' ? 'Morning' : 'Night'}
            </button>
          ))}
        </div>
      </div>

      {/* Wide screens: the steps around a ring, the chosen one explained in the middle */}
      <div className="relative mx-auto mt-10 hidden aspect-square w-full max-w-[640px] md:block">
        <div className="absolute inset-[11%] rounded-full border border-ink/35" aria-hidden="true" />
        <div className="absolute inset-[27%] grid place-items-center text-center">
          <AnimatePresence mode="wait">
            <motion.div key={`${part}-${current.step}`} initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }} transition={enter(0.3)} aria-live="polite">
              <p className="font-mono text-xs text-ink-soft">Step {steps.indexOf(current) + 1} of {steps.length}</p>
              <p className="mt-2 font-display text-[1.7rem] leading-tight">{current.label}</p>
              <p className="mx-auto mt-3 max-w-[30ch] text-[0.95rem] leading-relaxed">{current.purpose}</p>
              <p className="mt-3 text-[0.82rem] text-ink-soft">{current.frequency}</p>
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
                  className="group flex w-28 flex-col items-center gap-2 text-center">
                  <span className={`grid h-[4.5rem] w-[4.5rem] place-items-center rounded-full border transition-colors ${on ? 'border-deep bg-deep text-white' : 'border-white/80 bg-white/85 text-ink group-hover:border-deep'}`}>
                    <StepIcon step={s.step} />
                  </span>
                  <span className={`rounded-full bg-paper/85 px-2 py-0.5 text-[0.82rem] leading-tight ${on ? 'font-semibold' : ''}`}>{i + 1}. {short(s)}</span>
                </motion.button>
              </li>
            )
          })}
        </ol>
      </div>

      {/* Phones: the same steps as a list */}
      <ol className="mt-8 grid gap-3 md:hidden">
        {steps.map((s, i) => (
          <li key={`${part}-${s.step}`} className="flex gap-4 rounded-[24px] border border-white/70 bg-white/65 p-4 backdrop-blur-md">
            <span className="grid h-14 w-14 shrink-0 place-items-center rounded-full bg-fog"><StepIcon step={s.step} /></span>
            <div>
              <p className="font-display text-[1.2rem] leading-tight">{i + 1}. {s.label}</p>
              <p className="mt-1 text-[0.95rem] leading-relaxed">{s.purpose}</p>
              <p className="mt-1 text-[0.8rem] text-ink-soft">{s.frequency}</p>
            </div>
          </li>
        ))}
      </ol>
    </section>
  )
}

// Ring labels need to be short; the full name shows in the middle
const short = (s: StepInfo) => ({ exfoliator: 'Exfoliator', treatment: 'Serum', first_cleanser: 'Oil cleanser' } as Record<string, string>)[s.step] ?? s.label
