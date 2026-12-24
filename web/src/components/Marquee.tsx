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
      {/* The brand (bold) top right and the category bottom right, inside the photo card */}
      <figure className="relative grid aspect-square place-items-center bg-ivory p-[19%]">
        <img src={productPhotoUrl(p.photo_url)} alt={copy > 0 ? '' : `${p.brand} ${p.name}`} loading="lazy"
          className="h-full w-full object-contain mix-blend-multiply" draggable={false} />
        <figcaption className="contents">
          <span className="absolute top-3 right-3 left-3 truncate text-right text-[0.8rem] font-semibold leading-tight">{p.brand}</span>
          <span className="absolute right-3 bottom-3 left-3 truncate text-right text-[0.75rem] leading-tight text-ink-soft">{p.category ?? p.step_label}</span>
        </figcaption>
      </figure>
    </li>
  ))

  return (
    <section aria-label={label} onPointerEnter={slow} onPointerLeave={resume} onFocus={slow} onBlur={resume}
      className="overflow-hidden pt-10 pb-16 sm:pb-20">
      {reduce
        ? <ul className="flex gap-5 overflow-x-auto px-4 pb-2 sm:px-8">{items(0)}</ul>
        : <motion.ul ref={track} style={{ x }} className="flex w-max gap-5 pr-5">{items(0)}{items(1)}</motion.ul>}
    </section>
  )
}
