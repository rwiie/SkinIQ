import { motion, useAnimationFrame, useMotionValue, useReducedMotion } from 'motion/react'
import { useRef } from 'react'
import { productPhotoUrl } from '../api'
import type { ShowcaseProduct } from '../types'

const SPEED = 34        // px per second while drifting
const HOVER_SPEED = 0.18 // share of SPEED while the pointer (or keyboard focus) is on the band
const EASE_MS = 420      // how quickly it settles to the new speed

/** A slow band of product photos. It drifts on its own and slows right down under the cursor. */
export function ProductMarquee({ products, label }: { products: ShowcaseProduct[]; label: string }) {
  const reduce = useReducedMotion()
  const x = useMotionValue(0)
  const track = useRef<HTMLUListElement>(null)
  const speed = useRef(1)
  const target = useRef(1)

  useAnimationFrame((_, delta) => {
    if (reduce || !track.current) return
    speed.current += (target.current - speed.current) * Math.min(1, delta / EASE_MS)
    const half = track.current.scrollWidth / 2
    let next = x.get() - SPEED * speed.current * (delta / 1000)
    if (next <= -half) next += half
    x.set(next)
  })

  const slow = () => { target.current = HOVER_SPEED }
  const resume = () => { target.current = 1 }
  const items = (copy: number) => products.map((p) => (
    <li key={`${copy}-${p.brand}-${p.name}`} aria-hidden={copy > 0 || undefined} className="w-44 shrink-0 sm:w-52">
      <figure>
        <div className="grid aspect-square place-items-center rounded-[28px] bg-white/80 p-4 shadow-[0_1px_0_rgb(255_255_255/0.8)_inset]">
          <img src={productPhotoUrl(p.photo_url)} alt={copy > 0 ? '' : `${p.brand} ${p.name}`} loading="lazy"
            className="h-full w-full object-contain" draggable={false} />
        </div>
        <figcaption className="mt-3 px-1">
          <span className="block font-mono text-[0.7rem] text-ink-soft">{p.step_label}</span>
          <span className="mt-0.5 line-clamp-2 block text-[0.88rem] leading-snug">
            <span className="font-semibold">{p.brand}</span> {p.name}
          </span>
        </figcaption>
      </figure>
    </li>
  ))

  return (
    <section aria-label={label} onPointerEnter={slow} onPointerLeave={resume} onFocus={slow} onBlur={resume}
      className="overflow-hidden py-10">
      {reduce
        ? <ul className="flex gap-5 overflow-x-auto px-4 pb-2 sm:px-8">{items(0)}</ul>
        : <motion.ul ref={track} style={{ x }} className="flex w-max gap-5 pr-5">{items(0)}{items(1)}</motion.ul>}
    </section>
  )
}
