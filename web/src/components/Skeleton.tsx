import { motion } from 'motion/react'
import { enter } from './motion'

/** A quiet placeholder block; the shimmer is a slow, low-contrast sweep (off with reduced motion). */
export const Bone = ({ className = '' }: { className?: string }) => <div className={`skeleton rounded-lg ${className}`} />

const card = (i: number) => ({ initial: { opacity: 0, y: 10 }, animate: { opacity: 1, y: 0 }, transition: enter(0.4, 0.06 * i) })

/** Same layout as the results page, cards appearing one after another. */
export function ResultsSkeleton() {
  return (
    <main aria-busy="true" aria-label="Building your routine" className="mx-auto max-w-6xl px-4 pb-20 sm:px-8">
      <p className="sr-only" role="status">Building your routine…</p>
      <section className="grid gap-8 border-b border-ink/20 pb-10 pt-8 md:grid-cols-[1fr_1.1fr] md:gap-14">
        <motion.div {...card(0)}><Bone className="h-4 w-28" /><Bone className="mt-3 h-[clamp(3.4rem,9vw,6.5rem)] w-4/5 rounded-2xl" /></motion.div>
        <motion.div {...card(1)} className="space-y-3 md:pt-6">
          {['100%', '96%', '92%', '98%', '70%'].map((w, i) => <div key={i} style={{ width: w }}><Bone className="h-4" /></div>)}
        </motion.div>
      </section>
      <Bone className="mt-12 h-8 w-56" />
      <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {[2, 3, 4].map((i) => (
          <motion.div key={i} {...card(i)} className="rounded-[24px] bg-card/70 p-6">
            <Bone className="h-3.5 w-16" /><Bone className="mt-3 h-7 w-32" /><Bone className="mt-5 h-3.5 w-full" /><Bone className="mt-2 h-3.5 w-2/3" />
          </motion.div>
        ))}
      </div>
      <div className="mt-12 grid gap-4 md:grid-cols-2">
        {[5, 6].map((i) => (
          <motion.div key={i} {...card(i)} className="h-44 rounded-[24px] bg-card/70 p-7">
            <Bone className="h-7 w-44" /><Bone className="mt-5 h-3.5 w-full" /><Bone className="mt-2 h-3.5 w-3/4" />
          </motion.div>
        ))}
      </div>
      <Bone className="mt-14 h-14 w-72 rounded-2xl" />
      <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {[7, 8, 9, 10, 11, 12].map((i) => (
          <motion.div key={i} {...card(i)} className="rounded-[22px] bg-card p-5 sm:p-6"><RoutineCardBones /></motion.div>
        ))}
      </div>
    </main>
  )
}

export function RoutineCardBones() {
  return <>
    <div className="flex justify-between"><Bone className="h-3.5 w-24" /><Bone className="h-3.5 w-28" /></div>
    <Bone className="mt-4 aspect-[4/3] w-full rounded-2xl" />
    <Bone className="mt-4 h-3.5 w-20" /><Bone className="mt-2 h-6 w-4/5" />
    <Bone className="mt-3 h-3.5 w-full" /><Bone className="mt-2 h-3.5 w-3/5" />
    <Bone className="mt-5 h-11 w-full rounded-full" />
  </>
}

/** Questions on their way (first load of the questionnaire). */
export function QuestionsSkeleton() {
  return (
    <div aria-busy="true" className="max-w-3xl">
      <p className="sr-only" role="status">Loading the questions…</p>
      {[0, 1, 2].map((i) => (
        <motion.div key={i} {...card(i)} className="border-t border-line py-7 pl-11">
          <Bone className="h-6 w-3/4" />
          <div className="mt-5 flex flex-wrap gap-2.5">{[88, 70, 96, 110].map((w, j) => <div key={j} style={{ width: w }}><Bone className="h-11 rounded-full" /></div>)}</div>
        </motion.div>
      ))}
    </div>
  )
}
