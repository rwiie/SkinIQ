import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useState, type ReactNode } from 'react'
import { Wordmark } from './ui'

const CARD = 'col-start-1 row-start-1 rounded-[8px]'
const HALF = 0.18   // seconds for each half of a turn

/** The result card: it opens on the powder-blue "skin notes." face and turns over once to the answer (a small
 *  earned reveal); pressing it turns it over again, either way. Each turn is two half-turns (the face shown goes
 *  away to 90 deg, then the other comes in from -90 deg), so no face relies on backface-visibility. The answer
 *  stays in the page (and is read by screen readers) whichever face is up; turning the card is only a flourish. */
export function FlipReveal({ children }: { children: ReactNode }) {
  const reduce = useReducedMotion()
  const [answer, setAnswer] = useState(!!reduce)   // which face is up
  const [turned, setTurned] = useState(false)     // false until the first turn: the name face shows without animating
  useEffect(() => {
    if (reduce) return
    const t = setTimeout(() => { setTurned(true); setAnswer(true) }, 350)
    return () => clearTimeout(t)
  }, [reduce])

  const out = { rotateY: [0, 90], transition: reduce ? { duration: 0 } : { duration: HALF, ease: 'easeIn' as const } }
  const into = { rotateY: [-90, 0], transition: reduce ? { duration: 0 } : { duration: HALF, delay: HALF, ease: 'easeOut' as const } }
  const flip = () => { setTurned(true); setAnswer((v) => !v) }

  return (
    <div onClick={flip} title="Press to turn the card over" className="grid cursor-pointer select-none [perspective:1400px]">
      <motion.div className={`${CARD} bg-ivory p-6 sm:p-7`}
        initial={{ rotateY: answer ? 0 : 90 }} animate={turned ? (answer ? into : out) : undefined}>
        {children}
      </motion.div>
      <motion.div aria-hidden="true"
        className={`${CARD} pointer-events-none flex items-center justify-center overflow-hidden bg-sage px-[6%] text-ink [container-type:inline-size]`}
        initial={{ rotateY: answer ? 90 : 0 }} animate={turned ? (answer ? out : into) : undefined}>
        {/* "skin notes." is 4.75 em wide in Bodoni Moda: the size that fills the card's width (less the padding) */}
        <Wordmark className="whitespace-nowrap text-[calc(100cqw/4.75)] leading-none" />
      </motion.div>
    </div>
  )
}
