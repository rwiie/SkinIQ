import { useEffect, useState } from 'react'
import { animate, useReducedMotion } from 'motion/react'
import type { Environment, SkinAnalysis, Weather } from '../types'
import { coordinatesLabel } from '../coordinates'
import { EASE_OUT } from './motion'

// Today's weather: the place card and a small square card per reading (weather page and results page).


const ICON = { viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.5, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true } as const
const WEATHER_ICONS = {
  temperature: <svg {...ICON} className="size-9"><path d="M10 14.5V5a2 2 0 1 1 4 0v9.5a4 4 0 1 1-4 0z" /><path d="M12 9v7.5" /></svg>,
  humidity: <svg {...ICON} className="size-9"><path d="M3 8c2-1.5 4-1.5 6 0s4 1.5 6 0M3 12c2-1.5 4-1.5 6 0s4 1.5 6 0M3 16c2-1.5 4-1.5 6 0" /><path d="M19 12.5c1.4 1.8 2.2 3.2 2.2 4.3a2.2 2.2 0 1 1-4.4 0c0-1.1.8-2.5 2.2-4.3z" /></svg>,
  uv: <svg {...ICON} className="size-9"><circle cx="12" cy="12" r="3.5" /><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4" /></svg>,
  peak: <svg {...ICON} className="size-9"><circle cx="10" cy="14" r="3" /><path d="M10 7v1.5M10 19.5V21M3 14h1.5M15.5 14H17M5 9l1 1M14 18l1 1M5 19l1-1" /><path d="M19 10V3M16.5 5.5 19 3l2.5 2.5" /></svg>,
}

/** A reading that counts up quickly from 0 to its value (shown at once when motion is reduced). */
function CountUp({ value }: { value: number }) {
  const reduce = useReducedMotion()
  const decimals = Number.isInteger(value) ? 0 : 1
  const [shown, setShown] = useState(reduce ? value : 0)
  useEffect(() => {
    if (reduce) return
    const controls = animate(0, value, { duration: 0.9, ease: EASE_OUT, onUpdate: setShown })
    return () => controls.stop()
  }, [value, reduce])
  return <>{(reduce ? value : shown).toFixed(decimals)}</>
}

/** loadFor: ms to show a loading spinner in the place card before the readings and note appear (weather page). */
export function WeatherCards({ w, loadFor = 0 }: { w: Weather; loadFor?: number }) {
  const [loading, setLoading] = useState(loadFor > 0)
  useEffect(() => {
    if (!loadFor) return
    const t = setTimeout(() => setLoading(false), loadFor)
    return () => clearTimeout(t)
  }, [loadFor])
  // OpenWeatherMap (the fallback) has no UV on its free plan: those two cards then say "Not available"
  const tiles: { key: keyof typeof WEATHER_ICONS; label: string; value: number | null; unit: string }[] = [
    { key: 'temperature', label: 'Average\ntemperature', value: w.temperature_c, unit: '°C' },
    { key: 'humidity', label: 'Average\nhumidity', value: w.humidity_pct, unit: '%' },
    { key: 'uv', label: 'Average\nUV index', value: w.uv_index, unit: '' },
    { key: 'peak', label: 'Peak\nUV index', value: w.uv_max, unit: '' },
  ]
  // the place card is exactly as wide as the four weather cards below it (w-0 min-w-full: the
  // place name and the note wrap instead of widening the block); on phones the two columns fill the width
  return (
    <div className="w-full sm:w-fit sm:max-w-full">
      <div className="flex w-0 min-w-full items-center gap-3 rounded-2xl border border-ink/15 bg-card px-5 py-4">
        <svg {...ICON} className="size-6 shrink-0"><path d="M12 21s-7-6.2-7-12a7 7 0 0 1 14 0c0 5.8-7 12-7 12z" /><circle cx="12" cy="9" r="2.5" /></svg>
        <div className="min-w-0">
          <p className="font-medium">{w.location}</p>
          {(w.coordinates && w.coordinates !== w.location) || w.date_label
            ? <p className="tabular text-sm text-ink-soft">{[w.coordinates !== w.location && w.coordinates, w.date_label].filter(Boolean).join(' · ')}</p>
            : null}
        </div>
        {loading && <>
          <svg viewBox="0 0 24 24" aria-hidden className="ml-auto size-6 shrink-0 animate-spin text-ink-soft motion-reduce:animate-none">
            <circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" strokeWidth="2" opacity="0.25" />
            <path d="M21 12a9 9 0 0 0-9-9" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          </svg>
          <span className="sr-only" role="status">Loading today's weather…</span>
        </>}
      </div>
      {/* while loading the readings keep their space (the place card takes its width from them) but stay hidden */}
      <div key={loading ? 'wait' : 'show'} className={loading ? 'invisible' : undefined} aria-hidden={loading || undefined}>
      <ul className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
        {tiles.map((t) => (
          <li key={t.key} className="flex aspect-square flex-col items-center sm:size-40 justify-center gap-1.5 rounded-3xl border border-ink/10 bg-card p-3 text-center">
            {WEATHER_ICONS[t.key]}
            <span className="whitespace-pre-line text-sm leading-snug text-ink-soft">{t.label}</span>
            {t.value == null
              ? <span className="text-sm font-medium leading-tight">Not available</span>
              : <span className="tabular text-[1.75rem] font-semibold leading-none">
                  <CountUp value={t.value} />{t.unit && <span className="text-[1.1rem] font-medium">{t.unit}</span>}
                </span>}
          </li>
        ))}
      </ul>
      <p className="mt-2 w-0 min-w-full text-xs text-ink-soft">
        {w.period === 'next_24h'
          ? 'Averages over the next 24 hours; the peak UV index is the highest in that time.'
          : "Averages over today; the peak UV index is the day's highest."}
        {w.source && ` Source: ${w.source}.`}
      </p>
      </div>
    </div>
  )
}

/** The results page: the weather the analysis used, from the result's environment and location. */
export function ResultWeather({ env, location }: { env: Environment; location: SkinAnalysis['location'] }) {
  const lat = location?.latitude, lon = location?.longitude
  return <WeatherCards w={{
    location: env.location, coordinates: lat != null && lon != null ? coordinatesLabel(lat, lon) : '',
    date_label: location?.date_label ?? '', temperature_c: env.temperature_c, humidity_pct: env.humidity_pct,
    uv_index: env.uv_index ?? null, uv_max: env.uv_max ?? null, source: env.source ?? '', period: env.period,
  }} />
}
