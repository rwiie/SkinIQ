import { motion, useReducedMotion } from 'motion/react'
import { useState, type ReactNode } from 'react'
import { Wordmark } from './ui'
import { EASE_OUT } from './motion'

const CARD = 'col-start-1 row-start-1 rounded-[28px]'

/** The result card turns over once, from the SkinIQ face to the answer: a small earned reveal.
 *  Two half-turns (back face away to 90 deg, then the answer in from -90 deg), so no face ever relies on
 *  backface-visibility. 0.6 s in all. */
export function FlipReveal({ children }: { children: ReactNode }) {
  const reduce = useReducedMotion()
  const [turned, setTurned] = useState(false)   // the back face is removed once it has turned away
  const front = <div className="p-7 sm:p-9">{children}</div>
  if (reduce) return <div className={`${CARD} bg-glaucous`}>{front}</div>
  return (
    <div className="grid [perspective:1400px]">
      {!turned && <motion.div aria-hidden="true" className={`${CARD} pointer-events-none flex items-center justify-center bg-deep text-white`}
        onAnimationComplete={() => setTurned(true)}
        initial={{ rotateY: 0, opacity: 1 }} animate={{ rotateY: 90, opacity: 0 }}
        transition={{ rotateY: { duration: 0.3, delay: 0.35, ease: [0.55, 0, 1, 0.45] }, opacity: { duration: 0, delay: 0.65 } }}>
        <Wordmark className="text-5xl" />
      </motion.div>}
      <motion.div className={`${CARD} bg-glaucous`} initial={{ rotateY: -90 }} animate={{ rotateY: 0 }}
        transition={{ duration: 0.35, delay: 0.65, ease: EASE_OUT }}>
        {front}
      </motion.div>
    </div>
  )
}
