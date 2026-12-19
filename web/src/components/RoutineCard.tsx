import { useState } from 'react'
import { productPhotoUrl } from '../api'
import type { RoutineStep } from '../types'

const tiles = ['bg-lilac', 'bg-sage', 'bg-mist']

export function RoutineCard({ s, index, part, sourceName }: {
  s: RoutineStep; index: number; part: 'morning' | 'evening'; sourceName: string
}) {
  const p = s.product
  const [photoOk, setPhotoOk] = useState(Boolean(p.image_url))
  const code = `${part === 'morning' ? 'AM' : 'PM'}-${String(index + 1).padStart(2, '0')}`
  const actives = p.key_ingredients.map((k) => k.split(':')[0].trim()).slice(0, 3)
  const frequency = /^(daily|every)/i.test(s.frequency) ? null : s.frequency

  return (
    <article className="flex flex-col rounded-[22px] bg-card p-5 sm:p-6">
      <header className="flex items-baseline justify-between gap-3 font-mono text-[0.78rem] uppercase tracking-[0.06em]">
        <span>{s.label}</span>
        <span className="tabular text-ink-soft">{code} [{part === 'morning' ? 'Morning' : 'Night'}]</span>
      </header>

      <div className={`mt-4 flex aspect-[4/3] items-center justify-center rounded-2xl ${tiles[index % 3]}`}>
        {photoOk && p.image_url
          ? <img src={productPhotoUrl(p.image_url)} alt={p.product} loading="lazy" width={320} height={320}
              onError={() => setPhotoOk(false)} className="h-[86%] w-auto object-contain mix-blend-multiply" />
          : <span className="text-sm text-ink-soft">No photo</span>}
      </div>
      {photoOk && p.image_source && (
        <p className="mt-1.5 text-right text-xs text-ink-soft">
          Photo: <a href={p.image_source} target="_blank" rel="noreferrer" className="underline underline-offset-2">{sourceName}</a>
        </p>
      )}

      <p className="mt-3 text-sm text-ink-soft">{p.brand}</p>
      <h4 className="font-display text-[1.4rem] leading-snug">{p.name}</h4>
      <p className="mt-2 text-[0.97rem]">{p.summary}</p>
      {actives.length > 0 && (
        <p className="mt-3 font-mono text-[0.78rem] uppercase tracking-[0.05em]">{actives.join(' / ')}</p>
      )}
      {frequency && <p className="mt-3 text-sm"><span className="font-semibold">How often:</span> {frequency}</p>}
      {s.notes.map((n) => <p key={n} className="mt-2 text-sm text-ink-soft">{n}</p>)}
      {p.cautions.length > 0 && (
        <p className="mt-3 rounded-xl bg-clay px-3 py-2 text-sm text-warn">Caution: {p.cautions.join(' ')}</p>
      )}

      <details className="group mt-auto pt-4">
        <summary className="flex min-h-11 cursor-pointer list-none items-center justify-between rounded-full border border-ink/25 px-5 text-[0.95rem] hover:border-ink [&::-webkit-details-marker]:hidden">
          Why this product
          <span aria-hidden="true" className="font-mono transition-transform group-open:rotate-45">+</span>
        </summary>
        <div className="space-y-4 px-1 pt-4 text-[0.95rem]">
          {p.key_ingredients.length > 0 && (
            <div>
              <p className="font-semibold">Key ingredients for you</p>
              <ul className="mt-1 list-disc space-y-1 pl-5">{p.key_ingredients.map((k) => <li key={k}>{k}</li>)}</ul>
            </div>
          )}
          {p.why.length > 0 && (
            <div>
              <p className="font-semibold">Why it suits you</p>
              <ul className="mt-1 list-disc space-y-1 pl-5">{p.why.map((w) => <li key={w}>{w}</li>)}</ul>
            </div>
          )}
          {s.alternatives.length > 0 && (
            <p><span className="font-semibold">Alternatives:</span> {s.alternatives.map((a) => a.product).join('; ')}</p>
          )}
        </div>
      </details>
    </article>
  )
}
