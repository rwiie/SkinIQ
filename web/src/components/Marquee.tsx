import { motion, useAnimationFrame, useMotionValue, useReducedMotion, useScroll, useSpring, useTransform, useVelocity } from 'motion/react'
import { useRef } from 'react'

const wrap = (min: number, max: number, v: number) => { const r = max - min; return ((((v - min) % r) + r) % r) + min }

/** A band that drifts on its own and speeds up (and turns around) with the reader's scrolling. */
export function VelocityMarquee({ items, baseVelocity = 2.4, label, className = 'border-y border-ink/80', sepClass = 'text-ink-soft' }: {
  items: string[]; baseVelocity?: number; label: string; className?: string; sepClass?: string
}) {
  const reduce = useReducedMotion()
  const baseX = useMotionValue(0)
  const { scrollY } = useScroll()
  const velocity = useSpring(useVelocity(scrollY), { damping: 50, stiffness: 400 })
  const factor = useTransform(velocity, [0, 1000], [0, 5], { clamp: false })
  const x = useTransform(baseX, (v) => `${wrap(-25, -50, v)}%`)
  const direction = useRef(1)

  useAnimationFrame((_, delta) => {
    if (reduce) return
    let move = direction.current * baseVelocity * (delta / 1000)
    const f = factor.get()
    if (f < 0) direction.current = -1
    else if (f > 0) direction.current = 1
    move += direction.current * move * f
    baseX.set(baseX.get() + move)
  })

  const row = (copy: number) => (
    <span className="flex shrink-0 items-center" aria-hidden={copy > 0 || undefined}>
      {items.map((t) => (
        <span key={`${copy}-${t}`} className="flex items-center">
          <span className="whitespace-nowrap px-6 font-display text-[clamp(2rem,5vw,3.6rem)] leading-none">{t}</span>
          <span className={`font-mono text-sm ${sepClass}`}>/</span>
        </span>
      ))}
    </span>
  )
  return (
    <section aria-label={label} className={`overflow-hidden py-6 ${className}`}>
      {reduce
        ? <p className="flex flex-wrap gap-y-2 px-4 sm:px-8">{row(0)}</p>
        : <motion.div className="flex w-max" style={{ x }}>{[0, 1, 2, 3].map(row)}</motion.div>}
    </section>
  )
}
