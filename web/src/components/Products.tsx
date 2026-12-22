import { useInView } from 'motion/react'
import { useDeferredValue, useEffect, useId, useMemo, useRef, useState } from 'react'
import { DEMO, getCatalogue, productPhotoUrl } from '../api'
import { ZoomImage } from './overlays'
import type { CatalogueProduct, Showcase } from '../types'
import { Bone } from './Skeleton'
import { Pill } from './ui'

const PAGE = 24
const SHEET = 4    // tiles per row of a preview sprite sheet (tools/make_web_demo.py)
const ALL = ''

const byName = (a: string, b: string) => a.localeCompare(b, 'en', { sensitivity: 'base' })
const plural = (n: number, word: string) => `${n.toLocaleString('en')} ${word}${n === 1 ? '' : 's'}`

/** The whole product catalogue SkinIQ chooses from, filtered by category, brand and a name search. */
export function Products({ showcase }: { showcase: Showcase }) {
  const [items, setItems] = useState<CatalogueProduct[] | null>(null)
  const [failed, setFailed] = useState(false)
  const [category, setCategory] = useState(ALL)
  const [brand, setBrand] = useState(ALL)
  const [query, setQuery] = useState('')
  const [shown, setShown] = useState(PAGE)
  const search = useDeferredValue(query.trim().toLowerCase())
  const id = useId()
  const box = useRef<HTMLElement>(null)
  // The full list is large: fetch it only when the section is about a screen away
  const near = useInView(box, { once: true, margin: '0px 0px 900px 0px' })

  useEffect(() => {
    if (!near) return
    let live = true
    getCatalogue().then((c) => live && setItems(c), () => live && setFailed(true))
    return () => { live = false }
  }, [near])

  // Counts follow the other filters, so each choice says how many products it would show
  const { list, brands, categoryCounts, total } = useMemo(() => {
    const all = items ?? []
    const searched = search
      ? all.filter((p) => `${p.brand} ${p.name} ${p.key_ingredients.join(' ')}`.toLowerCase().includes(search))
      : all
    const inCategory = searched.filter((p) => !category || p.category === category)
    const brandCount = new Map<string, number>()
    for (const p of all) brandCount.set(p.brand, 0)
    for (const p of inCategory) brandCount.set(p.brand, (brandCount.get(p.brand) ?? 0) + 1)
    const catCount = new Map<string, number>()
    for (const p of searched) if (!brand || p.brand === brand) catCount.set(p.category, (catCount.get(p.category) ?? 0) + 1)
    return {
      list: inCategory.filter((p) => !brand || p.brand === brand),
      brands: [...brandCount].sort(([a], [b]) => byName(a, b)),
      categoryCounts: catCount,
      total: all.length,
    }
  }, [items, category, brand, search])

  // A new filter starts again from the first page
  const pickCategory = (c: string) => { setCategory(c); setShown(PAGE) }
  const pickBrand = (b: string) => { setBrand(b); setShown(PAGE) }
  const type = (q: string) => { setQuery(q); setShown(PAGE) }
  const filtered = Boolean(category || brand || query)
  const reset = () => { setCategory(ALL); setBrand(ALL); setQuery(''); setShown(PAGE) }
  const brandTotal = new Set(items?.map((p) => p.brand)).size

  return (
    <section ref={box} aria-label="Skincare products" className="mx-auto max-w-6xl px-4 sm:px-8">
      <div className="grid gap-4 md:grid-cols-[1.2fr_1fr] md:items-end md:gap-16">
        <h2 className="text-[clamp(2rem,4.4vw,3.4rem)] leading-[1.05]">The products SkinIQ chooses from</h2>
        <p className="max-w-[50ch] text-ink-soft">
          {items ? `${plural(total, 'Korean skincare product')} from ${brandTotal} brands. ` : 'Korean skincare products from dozens of brands. '}
          Your routine is picked from this list, using your skin, your answers and the weather.
        </p>
      </div>

      {/* Filters */}
      <div className="mt-10">
        {/* min-w-0: a fieldset is otherwise as wide as all its chips, which widened the whole page on phones */}
        <fieldset className="min-w-0">
          <legend className="mb-3 text-sm font-medium">Category</legend>
          <div className="-mx-1 flex gap-2 overflow-x-auto px-1 pb-1 sm:flex-wrap sm:overflow-visible">
            {[ALL, ...showcase.categories].map((c) => {
              const n = c ? categoryCounts.get(c) ?? 0 : [...categoryCounts.values()].reduce((a, b) => a + b, 0)
              const on = category === c
              return (
                <button key={c || 'all'} type="button" aria-pressed={on} onClick={() => pickCategory(c)}
                  disabled={!items || (!n && !on)}
                  className={`min-h-10 shrink-0 rounded-full border px-4 text-[0.9rem] transition-colors disabled:opacity-40 ${on ? 'border-blush bg-blush text-ink' : 'border-ink/20 bg-white/70 text-ink hover:border-blush'}`}>
                  {c || 'All'}
                  {items && <span className={`ml-1.5 tabular text-[0.8rem] ${'text-ink-soft'}`}>{n}</span>}
                </button>
              )
            })}
          </div>
        </fieldset>

        <div className="mt-5 grid gap-4 sm:grid-cols-2">
          <label className="block" htmlFor={`${id}-brand`}>
            <span className="mb-1.5 block text-sm font-medium">Brand</span>
            <span className="relative block">
              <select id={`${id}-brand`} value={brand} onChange={(e) => pickBrand(e.target.value)} disabled={!items}
                className="min-h-11 w-full appearance-none rounded-2xl border border-deep/30 bg-white/90 pr-11 pl-3 text-[0.95rem]">
                <option value={ALL}>All brands</option>
                {brands.map(([b, n]) => (
                  <option key={b} value={b} disabled={!n && b !== brand}>{b} ({n})</option>
                ))}
              </select>
              {/* Own arrow, set in from the edge (the browser's sits against the border) */}
              <svg viewBox="0 0 16 16" aria-hidden="true" className="pointer-events-none absolute top-1/2 right-4 h-4 w-4 -translate-y-1/2 text-ink-soft">
                <path d="M3.5 6 8 10.5 12.5 6" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
          </label>
          <label className="block" htmlFor={`${id}-search`}>
            <span className="mb-1.5 block text-sm font-medium">Search</span>
            <input id={`${id}-search`} type="search" value={query} onChange={(e) => type(e.target.value)}
              placeholder="Product name or ingredient, e.g. centella" disabled={!items} autoComplete="off"
              className="min-h-11 w-full rounded-2xl border border-deep/30 bg-white/90 px-3 text-[0.95rem] placeholder:text-ink-soft/80" />
          </label>
        </div>
      </div>

      <div className="mt-6 flex min-h-11 flex-wrap items-center justify-between gap-3">
        <p className="tabular text-ink-soft" role="status">
          {items ? `Showing ${Math.min(shown, list.length).toLocaleString('en')} of ${plural(list.length, 'product')}` : failed ? '' : 'Loading the catalogue…'}
        </p>
        {filtered && <Pill tone="quiet" onClick={reset}>Clear filters</Pill>}
      </div>

      {failed && (
        <p className="mt-4 rounded-[24px] bg-clay p-5">The product list didn't load. Check your connection and open this tab again.</p>
      )}

      {!items && !failed && (
        <ul className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4" aria-busy="true">
          {Array.from({ length: 8 }, (_, i) => <li key={i}><Bone className="aspect-[3/4] rounded-[28px]!" /></li>)}
        </ul>
      )}

      {items && list.length === 0 && (
        <div className="mt-4 rounded-[28px] border border-white/70 bg-white/60 p-8 text-center">
          <p className="font-display text-[1.5rem]">No products match these filters.</p>
          <Pill tone="line" onClick={reset} className="mt-4 hover:border-blush! hover:bg-blush!">Clear filters</Pill>
        </div>
      )}

      {items && list.length > 0 && (
        <>
          <ul className="mt-4 grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 lg:grid-cols-4">
            {list.slice(0, shown).map((p) => <ProductCard key={p.id} p={p} sourceName={showcase.photo_source_name} />)}
          </ul>
          {shown < list.length && (
            <div className="mt-10 flex justify-center">
              <Pill tone="line" onClick={() => setShown((n) => n + PAGE)} className="hover:border-blush! hover:bg-blush!">
                Show {Math.min(PAGE, list.length - shown)} more
              </Pill>
            </div>
          )}
        </>
      )}
    </section>
  )
}

function ProductCard({ p, sourceName }: { p: CatalogueProduct; sourceName: string }) {
  return (
    <li className="flex flex-col">
      <div className="grid aspect-square place-items-center overflow-hidden rounded-[28px] bg-white p-4">
        <Thumb p={p} />
      </div>
      <p className="mt-3 font-mono text-[0.7rem] text-ink-soft">{p.category}</p>
      <p className="mt-0.5 text-[0.92rem] font-semibold leading-snug">{p.brand}</p>
      <h3 className="font-sans text-[0.95rem] leading-snug tracking-normal">{p.name}</h3>
      {p.page_url && (
        <a href={p.page_url} target="_blank" rel="noreferrer"
          className="mt-auto self-start pt-2 text-[0.8rem] underline decoration-ink/30 underline-offset-4 hover:decoration-ink">
          Full ingredients on {sourceName}<span className="sr-only"> (opens in a new tab)</span>
        </a>
      )}
    </li>
  )
}

function Thumb({ p }: { p: CatalogueProduct }) {
  const [broken, setBroken] = useState(false)
  const label = `${p.brand} ${p.name}`
  const caption = (
    <>
      <p className="text-[0.92rem] font-semibold">{p.brand}</p>
      <p className="font-display text-[1.3rem] leading-snug">{p.name}</p>
    </>
  )
  if (DEMO && p.sprite) {
    const [sheet, cell] = p.sprite
    const col = cell % SHEET, row = Math.floor(cell / SHEET)
    const tile = (
      <div aria-hidden="true" className="h-full w-full bg-no-repeat mix-blend-multiply"
        style={{
          backgroundImage: `url(demo/catalogue/sheet-${sheet}.webp)`,
          backgroundSize: `${SHEET * 100}% ${SHEET * 100}%`,
          backgroundPosition: `${(col * 100) / (SHEET - 1)}% ${(row * 100) / (SHEET - 1)}%`,
        }} />
    )
    return <ZoomImage alt={label} visual={tile} caption={caption} className="h-full w-full cursor-zoom-in" />
  }
  if (!p.photo_url || broken || DEMO) return <span className="text-sm text-ink-soft">No photo</span>
  const src = productPhotoUrl(p.photo_url)
  return (
    <ZoomImage alt={label} caption={caption} className="h-full w-full cursor-zoom-in"
      visual={<img src={src} alt="" loading="lazy" decoding="async" onError={() => setBroken(true)}
        className="h-full w-full object-contain mix-blend-multiply" />} />
  )
}
