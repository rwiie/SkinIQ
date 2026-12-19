import { AnimatePresence, motion } from 'motion/react'
import { useId, useState, type ReactNode } from 'react'
import { enter } from './motion'

export const Chevron = ({ open }: { open: boolean }) => (
  <motion.svg viewBox="0 0 16 16" className="size-4 shrink-0" aria-hidden="true" animate={{ rotate: open ? 180 : 0 }} transition={enter(0.3)}>
    <path d="M3.5 6l4.5 4.5L12.5 6" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
  </motion.svg>
)

/** Chevron accordion: one section of a card that expands in place. */
export function AccordionItem({ title, children, defaultOpen = false }: { title: ReactNode; children: ReactNode; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen)
  const id = useId()
  return (
    <div className="border-t border-line first:border-t-0">
      <h4 className="font-sans text-[0.95rem] font-semibold tracking-normal">
        <button type="button" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}
          className="flex min-h-12 w-full items-center justify-between gap-3 text-left">
          {title}<Chevron open={open} />
        </button>
      </h4>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div id={id} key="body" initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }} transition={enter(0.35)} className="overflow-hidden">
            <div className="pb-4 text-[0.95rem]">{children}</div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
