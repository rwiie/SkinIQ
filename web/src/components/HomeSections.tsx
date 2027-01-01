import { DayPartIcon } from './DayPartIcon'
import { AnimatePresence, motion } from 'motion/react'
import { useRef, useState, type ReactNode } from 'react'
import type { Showcase, StepInfo } from '../types'
import { enter } from './motion'
import { Bone } from './Skeleton'
import { StepIcon } from './StepIcon'
import { ProductMarquee } from './Marquee'
import { Products } from './Products'
import approachPhoto from '../assets/approach.jpg'

export type SectionId = 'about' | 'explore' | 'routine' | 'products'

// The mood-board photos between About and Explore, in file order (01-09)
const MOOD = Object.entries(import.meta.glob<string>('../assets/moodboard/*.jpg', { eager: true, import: 'default' }))
  .sort(([a], [b]) => a.localeCompare(b)).map(([, url]) => url)

const steps = [
  { title: 'Get to know your skin',
    text: 'Answer a few questions about your skin type, sensitivity, concerns and skincare goals. You can also provide a facial photo for additional skin concern analysis.' },
  { title: 'Understand your skin environment',
    text: 'Local environmental conditions, including temperature, humidity and UV levels, help provide additional context for your skincare recommendations.' },
  { title: 'Ingredient compatibility checked',
    text: "Each product's ingredients are checked against your skin and the ingredients you prefer to avoid. Combinations that may irritate are flagged or left out, so the products in your routine work well together!" },
  { title: 'Build your routine',
    text: "Get a personalized morning and evening skincare routine, with product recommendations and ingredient insights tailored to your skin's needs." },
]

/** The home page below the hero, one section after another: About (what Skin Notes is, with the cream photo), Explore
 *  ("A routine that starts with you", with "How it works"), Skincare Routine, Skincare Products. The header's links scroll to the section ids. */
export function HomeSections({ showcase }: { showcase: Showcase | null }) {
  return (
    <>
      <div id="about" className="-scroll-mt-6 pt-12 sm:-scroll-mt-10 sm:pt-16"><Approach /></div>
      <div className="mt-12"><MoodRow /></div>
      {/* "Explore" scrolls to "A routine that starts with you.", at the top of the screen */}
      <div id="explore" className="mt-12 scroll-mt-6"><About /></div>
      <div id="routine" className="mt-24 md:mt-28">
        <Panel data={showcase}>{(s) => <Routine showcase={s} />}</Panel>
      </div>
      <div id="products" className="scroll-mt-6 pt-2 sm:pt-4">
        <Panel data={showcase}>{(s) => (
          <>
            {s.products.length > 0 && <ProductMarquee products={s.products} label="Some of the products we choose from" />}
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
      {[0, 1, 2].map((i) => <Bone key={i} className="h-48 rounded-[8px]!" />)}
    </div>
  )
}

/** What Skin Notes is for, right under the hero (the header's "About"). */
function Approach() {
  return (
    <section aria-labelledby="approach-title" className="mx-auto max-w-6xl px-4 sm:px-8">
      {/* Text on the left, the client's cream photo on the right; stacked on phones */}
      <div className="grid gap-8 md:grid-cols-[1fr_minmax(0,26rem)] md:items-start md:gap-14">
        <div>
          <h2 id="approach-title" className="text-[clamp(2rem,3.6vw,3rem)] leading-[1.1]">A more personal approach to skincare.</h2>
          <div className="mt-6 space-y-4">
            <p className="text-justify">
              Skin Notes is a personalized Korean skincare advisory platform designed to help you make more informed
              skincare choices.
            </p>
            <p className="text-justify">
              By bringing together skin insights, ingredient knowledge, environmental factors and Korean skincare
              products, it helps you discover a routine that aligns with your individual needs.
            </p>
          </div>
        </div>
        <ApproachPhoto />
      </div>
      <div className="mt-10 grid gap-4 border-t border-line pt-8 md:grid-cols-[1fr_3fr] md:gap-10">
        <h3 className="font-display text-[1.75rem] leading-tight italic">Our goal is simple.</h3>
        <p className="leading-relaxed md:pt-1.5">To make skincare discovery more approachable, informative and personalized.</p>
      </div>
    </section>
  )
}

/** The client's cream photo, cut square, with its two notes set as real text (so they stay sharp and readable at
 *  any size) and thin leader lines pointing at the cream, as in the original artwork. Positions are in % of the
 *  square; the type scales with the photo's width. */
function ApproachPhoto() {
  return (
    <figure className="relative w-full max-w-md justify-self-center [container-type:inline-size] md:max-w-none">
      <img src={approachPhoto} width={736} height={736} loading="lazy" alt="A swatch of soft green cream"
        className="aspect-square w-full object-cover" />
      <figcaption className="absolute inset-0 text-[clamp(0.72rem,3.4cqw,1rem)] leading-snug text-ink">
        <p className="absolute top-[7%] left-[7%] w-[54%]">
          daily rituals, mindful routines and gentle care shape the way your skin feels over time
        </p>
        <p className="absolute top-[82%] left-[30%] w-[64%]">
          true wellness begins with small moments of attention to yourself, your body and your skin
        </p>
        {/* leader lines: hairline boxes with one or two borders, and a dot where each line meets the cream */}
        <span aria-hidden="true" className="absolute top-[9%] left-[62.5%] h-[12%] w-[5%] border-t border-r border-ink/70" />
        <span aria-hidden="true" className="absolute top-[21%] left-[67.5%] size-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink" />
        <span aria-hidden="true" className="absolute top-[64%] left-[19%] h-[20%] w-[9%] border-b border-l border-ink/70" />
        <span aria-hidden="true" className="absolute top-[64%] left-[19%] size-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink" />
      </figcaption>
    </figure>
  )
}

function About() {
  return (
    // On wide screens the title, the text and all four steps fit one screen: the row spacing shrinks on short screens
    <section className="mx-auto max-w-6xl px-4 sm:px-8">
      <h2 className="text-[clamp(2rem,3.6vw,3rem)] leading-[1.1]">A routine that starts with you.</h2>
      {/* the full width of the section, justified */}
      <p className="mt-3 text-justify">
        No two skin journeys are exactly alike. Your skin has its own characteristics, concerns and preferences.
        That's why choosing skincare should be more personal.
      </p>

      {/* Heading on the left, the four steps as rows between two hairlines on the right; stacked on phones */}
      <div className="mt-5 grid gap-6 md:grid-cols-[1fr_3fr] md:gap-10 short:mt-4 short:grid-cols-[12rem_1fr]">
        <h3 className="text-[1.75rem] leading-tight short:text-[1.5rem]">How it works</h3>
        <ol className="border-y border-line">
          {steps.map((st, n) => (
            <li key={st.title} className="grid gap-y-2 py-6 md:grid-cols-[4rem_1fr] md:py-[clamp(0.6rem,2svh,1.25rem)] short:py-2">
              <p className="tabular text-[0.85rem] text-ink-soft">{String(n + 1).padStart(2, '0')}</p>
              <div>
                <h4 className="font-display text-[1.5rem] leading-tight italic short:text-[1.3rem]">{st.title}</h4>
                <p className="mt-2 text-justify leading-relaxed text-ink-soft short:mt-1 short:text-[0.92rem] short:leading-snug">{st.text}</p>
              </div>
            </li>
          ))}
        </ol>
      </div>

    </section>
  )
}

/** Nine texture photos in one row (the client's mood board), between About and Explore, as wide as the hero film: the
 *  same 12 px / 20 px margin from the screen edge. On phones the nine photos stack 3 by 3. */
function MoodRow() {
  return (
    <ul aria-hidden="true"
      className="grid grid-cols-3 gap-1.5 px-3 sm:grid-cols-9 sm:px-5">
      {MOOD.map((src) => (
        <li key={src}>
          <img src={src} alt="" loading="lazy" className="aspect-square w-full object-cover" />
        </li>
      ))}
    </ul>
  )
}

// The client's product swatches, one per routine step (shown in the middle of the wheel)
const SWATCH_IMG = import.meta.glob<string>('../assets/swatches/*.webp', { eager: true, import: 'default' })

function Routine({ showcase }: { showcase: Showcase }) {
  const [part, setPart] = useState<'morning' | 'evening'>('morning')
  const [picked, setPicked] = useState(0)
  const steps = showcase.routine[part]
  const current = steps[Math.min(picked, steps.length - 1)]
  const switchTo = (p: 'morning' | 'evening') => { setPart(p); setPicked(0) }

  return (
    // Rises into view as the About section scrolls away. From 900 px wide the text sits left of the switch and the
    // wheel, and together they fill exactly one screen (never shorter than 36rem, so the wheel stays readable)
    <motion.section aria-label="Skincare routine" initial={{ opacity: 0, y: 48 }} whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.15 }} transition={enter(0.8)}
      className="mx-auto max-w-6xl px-4 sm:px-8 min-[900px]:grid min-[900px]:h-[max(100svh,36rem)] min-[900px]:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] min-[900px]:items-center min-[900px]:gap-10 min-[900px]:py-8">
      <div>
        <h2 className="text-[clamp(2rem,3.6vw,3rem)] leading-[1.05]">K-beauty routine, step by step</h2>
        <p className="mt-4 text-justify">
          Skin Notes recommends suitable products for each skincare step. The 10-step Korean skincare routine is divided into
          AM (protection and hydration) and PM (deep cleansing and repair) routines to make daily skincare more
          manageable.
        </p>
        <p className="mt-4 text-justify text-ink-soft">
          <strong className="font-semibold text-ink">Skincare tip:</strong> You don't need to follow all 10 steps! The
          routine is flexible and can be simplified based on your preference and lifestyle.
        </p>
      </div>

      {/* The AM/PM switch, then the wheel; from 900 px wide they sit right of the text, centered in the screen height */}
      <div className="mt-6 flex flex-col items-center min-[900px]:mt-0 min-[900px]:h-full min-[900px]:min-h-0 min-[900px]:justify-center">
        <div className="inline-flex rounded-full border border-ink/25 p-1" role="group" aria-label="Routine">
          {(['morning', 'evening'] as const).map((p) => (
            <button key={p} type="button" aria-pressed={part === p} onClick={() => switchTo(p)}
              className={`inline-flex min-h-10 items-center gap-1.5 rounded-full px-5 text-sm font-medium transition-colors ${part === p ? 'bg-ink text-paper' : 'text-ink hover:bg-ink/5'}`}>
              <DayPartIcon part={p} />{p === 'morning' ? 'AM' : 'PM'}
            </button>
          ))}
        </div>

      {/* Wide screens: the steps around a ring. Tablets size it by the screen height; from 900 px wide it is as large
          as the space left under the switch allows */}
      <div className="mt-2 hidden w-full md:block min-[900px]:max-h-[640px] min-[900px]:min-h-0 min-[900px]:flex-1 min-[900px]:[container-type:size]">
      <div className="relative mx-auto aspect-square w-[min(640px,calc(100svh-6.5rem),90vw)] min-[900px]:w-[min(640px,100cqh,100cqw)]">
        <div className="absolute inset-[11%] rounded-full border border-ink/35" aria-hidden="true" />
        <div className="absolute inset-[26%] grid place-items-center text-center">
          <AnimatePresence mode="wait">
            <motion.div key={`${part}-${current.step}`} initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }} transition={enter(0.3)} aria-live="polite">
              {/* the client's swatch for this step, on the page's own background */}
              {SWATCH_IMG[`../assets/swatches/${current.step}.webp`] && (
                <img src={SWATCH_IMG[`../assets/swatches/${current.step}.webp`]} alt=""
                  className="mx-auto mb-2 aspect-[20/11] h-[clamp(3rem,7.5svh,4.75rem)] object-contain" />
              )}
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
                  <span className={`grid h-14 w-14 place-items-center rounded-full border transition-colors ${on ? 'border-ink-soft bg-ivory text-ink-soft' : 'border-line bg-paper text-ink-soft group-hover:border-ink-soft'}`}>
                    <StepIcon step={s.step} />
                  </span>
                  <span className={`rounded-full bg-paper/85 px-2 py-0.5 text-[0.76rem] leading-tight ${on ? 'font-semibold' : ''}`}>{i + 1}. {short(s)}</span>
                </motion.button>
              </li>
            )
          })}
        </ol>
      </div>
      </div>

      {/* Phones: the steps side by side, swiped one at a time */}
      <StepCarousel steps={steps} part={part} index={steps.indexOf(current)} onPick={setPicked} />
      </div>
    </motion.section>
  )
}

// Phones: the picked step big in the middle, the step before and after peeking, smaller and blurred, at the sides.
// It loops, so the last step sits left of step 1. Swipe, tap a side step, or use the arrow keys.
function StepCarousel({ steps, part, index, onPick }: { steps: StepInfo[]; part: string; index: number; onPick: (i: number) => void }) {
  const n = steps.length
  const go = (d: number) => onPick((index + d + n) % n)
  const startX = useRef<number | null>(null)
  return (
    <div className="relative -mx-4 w-[calc(100%+2rem)] overflow-hidden md:hidden">
      {/* hints at both edges that there is more to swipe; tapping one goes to the step before or after */}
      {([[-1, 'Previous step', 'left-1', 'm11 6-6 6 6 6M18 6l-6 6 6 6'], [1, 'Next step', 'right-1', 'm6 6 6 6-6 6M13 6l6 6-6 6']] as const).map(([d, label, side, path]) => (
        <button key={d} type="button" onClick={() => go(d)} aria-label={label}
          className={`absolute ${side} top-[5.5rem] z-10 flex flex-col items-center px-2 py-1.5 text-ink-soft`}>
          <svg viewBox="0 0 24 24" className="h-6 w-6" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d={path} />
          </svg>
          <span className="text-[0.7rem] leading-none">swipe</span>
        </button>
      ))}
      <ol aria-roledescription="carousel" aria-label="Routine steps" tabIndex={0}
        onKeyDown={(e) => { if (e.key === 'ArrowRight') go(1); if (e.key === 'ArrowLeft') go(-1) }}
        onPointerDown={(e) => { startX.current = e.clientX }}
        onPointerUp={(e) => { if (startX.current === null) return; const dx = e.clientX - startX.current; startX.current = null; if (Math.abs(dx) > 40) go(dx < 0 ? 1 : -1) }}
        onPointerCancel={() => { startX.current = null }}
        className="mt-5 grid touch-pan-y select-none rounded-2xl outline-offset-4">
        {steps.map((s, i) => {
          // how far this step is from the picked one, the short way round the loop
          let off = (i - index + n) % n
          if (off > n / 2) off -= n
          const on = off === 0, near = Math.abs(off) === 1
          const img = SWATCH_IMG[`../assets/swatches/${s.step}.webp`]
          return (
            <li key={`${part}-${s.step}`} aria-hidden={!on} onClick={() => !on && near && onPick(i)}
              style={{ transform: `translateX(${off * 92}%) scale(${on ? 1 : 0.8})` }}
              className={`col-start-1 row-start-1 mx-auto flex w-[58%] flex-col items-center text-center transition-[transform,opacity,filter] duration-500 ease-out motion-reduce:transition-none ${on ? '' : near ? 'cursor-pointer opacity-45 blur-[2px]' : 'pointer-events-none opacity-0'}`}>
              {img && <img src={img} alt="" loading="lazy" draggable={false} className="aspect-[20/11] w-24 object-contain" />}
              <p className="mt-2 font-mono text-[0.7rem] text-ink-soft">Step {i + 1} of {n}</p>
              <p className="mt-1 font-display text-[1.25rem] leading-tight">{s.label}</p>
              <p className="mt-1.5 text-[0.85rem] leading-snug">{s.purpose}</p>
              <p className="mt-1.5 text-[0.75rem] text-ink-soft">{s.frequency}</p>
            </li>
          )
        })}
      </ol>
      <p className="sr-only" aria-live="polite">Step {index + 1} of {n}: {steps[index]?.label}</p>
    </div>
  )
}

// Ring labels need to be short; the full name shows in the middle
const short = (s: StepInfo) => ({ exfoliator: 'Exfoliator', treatment: 'Serum', first_cleanser: 'First cleanser' } as Record<string, string>)[s.step] ?? s.label
