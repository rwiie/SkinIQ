import { AnimatePresence, motion } from 'motion/react'
import { useState } from 'react'
import { productPhotoUrl } from '../api'
import type { RoutineStep } from '../types'
import { AccordionItem, Chevron } from './Accordion'
import { enter } from './motion'
import { ZoomImage } from './overlays'
import { Bone } from './Skeleton'

const tiles = ['bg-blush', 'bg-cream', 'bg-sage']

export function RoutineCard({ s, index, part, sourceName }: {
  s: RoutineStep; index: number; part: 'morning' | 'evening'; sourceName: string
}) {
  const p = s.product
  const src = p.image_url ? productPhotoUrl(p.image_url) : ''
  const [photo, setPhoto] = useState<'loading' | 'ok' | 'none'>(src ? 'loading' : 'none')
  const [open, setOpen] = useState(false)
  const number = String(index + 1).padStart(2, '0')
  const frequency = /^(daily|every)/i.test(s.frequency) ? null : s.frequency

  return (
    <article className="flex flex-col rounded-[22px] bg-card p-5 sm:p-6">
      <header className="flex items-baseline gap-3 font-mono text-[0.78rem] uppercase tracking-[0.06em]">
        <span className="tabular text-ink-soft">{number}</span>
        <span>{s.label}</span>
        {s.tag && (
          <span className={`-my-1 ml-auto self-center rounded-full border px-2 py-0.5 font-sans text-[0.7rem] normal-case tracking-normal ${s.tag === 'essential' ? 'border-dried-sage bg-dried-sage text-ink' : 'border-line text-ink-soft'}`}>
            {s.tag === 'essential' ? 'Essential' : 'Optional'}
          </span>
        )}
      </header>

      <div className={`relative mt-4 flex aspect-[4/3] items-center justify-center overflow-hidden rounded-2xl ${tiles[index % 3]}`}>
        {photo === 'none' && <span className="text-sm text-ink-soft">No photo</span>}
        {photo === 'loading' && <Bone className="absolute inset-0 rounded-none" />}
        {src && photo !== 'none' && (
          <img src={src} alt="" aria-hidden="true" className="hidden" onLoad={() => setPhoto('ok')} onError={() => setPhoto('none')} />
        )}
        {photo === 'ok' && (
          <motion.div className="h-[86%]" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={enter(0.4)}>
            <ZoomImage src={src} alt={p.product} blend={false} className="h-full cursor-zoom-in"
              caption={<>
                <p className="text-[0.92rem] font-semibold">{p.brand}</p>
                <p className="font-display text-[1.3rem] leading-snug">{p.name}</p>
              </>} />
          </motion.div>
        )}
      </div>

      {p.image_source
        ? <a href={p.image_source} target="_blank" rel="noreferrer"
            className="mt-2 self-end text-[0.8rem] underline decoration-ink/30 underline-offset-4 hover:decoration-ink">
            Full ingredients on {sourceName}<span className="sr-only"> (opens in a new tab)</span>
          </a>
        : <p className="mt-2 self-end text-[0.8rem] text-ink-soft">Not available on {sourceName}</p>}

      <p className="mt-2 text-[0.92rem] font-semibold leading-snug">{p.brand}</p>
      <h4 className="font-sans text-[0.95rem] leading-snug tracking-normal">{p.name}</h4>
      {frequency && <p className="mt-3 text-sm"><span className="font-semibold">How often:</span> {frequency}</p>}
      {s.notes.map((n) => <p key={n} className="mt-2 text-sm text-ink-soft">{n}</p>)}
      {p.cautions.length === 1 && (
        <p className="mt-3 rounded-xl bg-clay px-3 py-2 text-sm text-warn">Caution: {p.cautions[0]}</p>
      )}
      {p.cautions.length > 1 && (   // several cautions: one bullet each
        <div className="mt-3 rounded-xl bg-clay px-3 py-2 text-sm text-warn">
          <p>Caution:</p>
          <ul className="mt-1 list-disc space-y-1 pl-5">{p.cautions.map((c) => <li key={c}>{c}</li>)}</ul>
        </div>
      )}

      <div className="mt-4 rounded-2xl border border-ink/15">
        <button type="button" aria-expanded={open} aria-controls={`why-${part}-${s.step}`} onClick={() => setOpen(!open)}
          className="flex min-h-12 w-full items-center justify-between gap-3 rounded-2xl px-4 text-left text-[0.95rem] font-medium hover:bg-ink/[0.03]">
          Why this product<Chevron open={open} />
        </button>
        <AnimatePresence initial={false}>
          {open && (
            <motion.div id={`why-${part}-${s.step}`} initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }}
              exit={{ height: 0, opacity: 0 }} transition={enter(0.4)} className="overflow-hidden">
              <div className="border-t border-ink/15 px-4">
                {p.key_ingredients.length > 0 && (
                  <AccordionItem title="Key ingredients for you" defaultOpen>
                    <ul className="list-disc space-y-1 pl-5">{p.key_ingredients.map((k) => <li key={k}>{k}</li>)}</ul>
                  </AccordionItem>
                )}
                {p.why.length > 0 && (
                  <AccordionItem title="Why it suits you">
                    <ul className="list-disc space-y-1 pl-5">{p.why.map((w) => <li key={w}>{w}</li>)}</ul>
                  </AccordionItem>
                )}
                {s.alternatives.length > 0 && (
                  <AccordionItem title="Alternatives">
                    <ul className="list-disc space-y-1 pl-5">{s.alternatives.map((a) => <li key={a.product}>{a.product}</li>)}</ul>
                  </AccordionItem>
                )}
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </article>
  )
}
