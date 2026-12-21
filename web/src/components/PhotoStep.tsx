import { useEffect, useMemo, useRef, useState } from 'react'
import { animate, useReducedMotion } from 'motion/react'
import { checkPhoto, DEMO, getWeather, placeName } from '../api'
import type { Location, Weather } from '../types'
import { FaceCamera } from './FaceCamera'
import { PermissionPrompt, SpringPop } from './overlays'
import { useBanner } from './banner'
import { EASE_OUT } from './motion'
import { Callout, Pill } from './ui'

export interface PhotoState { blob: Blob | null; status: 'empty' | 'checking' | 'ok' | 'rejected' | 'error'; problems: string[] }

const RULES_REST = [
  'Nothing covering your face: no glasses, sunglasses, mask, hands or hair',
  'Even light on both sides, no makeup or filters',
]
const RULES = {
  upload: ['Your whole face in the photo, centered and looking straight at the camera', ...RULES_REST],
  camera: ['Head and shoulders, facing the camera', ...RULES_REST],
}

function Check() {
  return (
    <svg viewBox="0 0 20 20" className="mt-1 size-4 shrink-0" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4 10.5 8 14.5 16 5.5" />
    </svg>
  )
}

const fileName = (b: Blob) => (b instanceof File && b.name ? b.name : 'Selfie.jpg')
const fileSize = (b: Blob) => (b.size >= 1e6 ? `${(b.size / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b.size / 1e3))} KB`)

/** First page: upload a face photo or take one with the live camera guide, then the photo check. */
export function PhotoStep({ photo, setPhoto }: { photo: PhotoState; setPhoto: (p: PhotoState) => void }) {
  const uploadRef = useRef<HTMLInputElement>(null)
  const [mode, setMode] = useState<'upload' | 'camera'>('upload')
  const preview = useMemo(() => (photo.blob ? URL.createObjectURL(photo.blob) : null), [photo.blob])
  const [ask, setAsk] = useState(false)   // the camera permission is explained before the browser asks
  const [drag, setDrag] = useState(false)
  const empty: PhotoState = { blob: null, status: 'empty', problems: [] }

  function pick(m: 'upload' | 'camera') {
    if (m === mode) return
    if (m === 'camera' && !DEMO) return setAsk(true)
    setPhoto(empty); setMode(m)
  }
  function startCamera() { setAsk(false); setPhoto(empty); setMode('camera') }
  const browse = () => uploadRef.current?.click()

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  async function choose(file: Blob | undefined, source: 'camera' | 'upload') {
    if (!file) return
    setPhoto({ blob: file, status: 'checking', problems: [] })
    try {
      const r = await checkPhoto(file, source)
      setPhoto({ blob: file, status: r.ok ? 'ok' : 'rejected', problems: r.problems })
    } catch (e) {
      setPhoto({ blob: file, status: 'error', problems: [(e as Error).message] })
    }
  }

  const tab = (m: 'upload' | 'camera', label: string) => (
    <button type="button" role="tab" aria-selected={mode === m} onClick={() => pick(m)}
      className={`min-h-10 border px-4 text-[0.92rem] transition-colors first:rounded-l-xl last:rounded-r-xl not-first:-ml-px ${
        mode === m ? 'relative border-blush bg-blush/75 text-ink' : 'border-ink/20 bg-card text-ink hover:bg-cream/75'}`}>
      {label}
    </button>
  )

  return (
    <section aria-labelledby="photo-h">
      <h2 id="photo-h" className="text-[1.6rem] leading-tight sm:text-[1.9rem]">A photo of your face</h2>

      <div role="tablist" aria-label="How to add your photo" className="mt-4 inline-flex">
        {tab('upload', 'Upload a photo')}
        {tab('camera', 'Take a selfie')}
      </div>

      <ul className="mt-3 space-y-1 text-[0.92rem] sm:text-[0.97rem]">
        {RULES[mode].map((r) => <li key={r} className="flex gap-2"><Check />{r}</li>)}
      </ul>

      <div className="mt-4">
        {mode === 'camera'
          ? DEMO
            ? <p className="text-sm text-ink-soft">The live camera guide works in the full app. This preview can only use an uploaded photo.</p>
            : <>
                <p className="mb-2 text-sm text-ink-soft">The outline turns green when your face is framed, uncovered and evenly lit; then take the photo.</p>
                <FaceCamera onPhoto={(b) => choose(b, 'camera')} onRetake={() => setPhoto(empty)} />
              </>
          : <>
              <input ref={uploadRef} type="file" accept="image/*" className="sr-only" tabIndex={-1}
                onChange={(e) => { choose(e.target.files?.[0], 'upload'); e.target.value = '' }} />
              <div
                onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files?.[0], 'upload') }}
                className={`flex min-h-[4.5rem] flex-wrap items-center gap-3 rounded-2xl border p-3 transition-colors ${drag ? 'border-ink/50 bg-cream/75' : 'border-ink/20 bg-card'}`}>
                {photo.blob && preview
                  ? <>
                      <div className="flex items-center gap-3 rounded-xl bg-white/90 py-1.5 pr-2 pl-1.5">
                        <img src={preview} alt="Your selected photo" className="size-10 rounded-lg object-cover" />
                        <div className="min-w-0">
                          <p className="max-w-[12rem] truncate text-sm sm:max-w-[18rem]">{fileName(photo.blob)}</p>
                          <p className="text-xs text-ink-soft">{fileSize(photo.blob)}</p>
                        </div>
                        <button type="button" onClick={() => setPhoto(empty)} aria-label="Remove the photo"
                          className="grid size-8 place-items-center rounded-full text-ink-soft hover:bg-cream/75 hover:text-ink">
                          <svg viewBox="0 0 20 20" className="size-4" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M5 5l10 10M15 5 5 15" /></svg>
                        </button>
                      </div>
                      <button type="button" onClick={browse} aria-label="Choose another photo"
                        className="grid size-9 place-items-center rounded-full text-xl text-ink-soft hover:bg-cream/75 hover:text-ink">+</button>
                    </>
                  : <>
                      <Pill onClick={browse}>Upload a photo</Pill>
                      <span className="hidden text-sm text-ink-soft sm:inline">or drag one here</span>
                    </>}
              </div>
            </>}
      </div>

      <div aria-live="polite" className="mt-4"><Verdict photo={photo} /></div>

      <PermissionPrompt open={ask} title="Use your camera?" allowLabel="Continue to the camera"
        onAllow={startCamera} onCancel={() => setAsk(false)}>
        Your browser will ask to use the camera next. The picture stays on screen while the guide checks your
        framing; only the photo you take is sent for analysis, and it is never stored.
      </PermissionPrompt>
    </section>
  )
}

/** Second page: today's weather from the viewer's location (optional). */
export function WeatherStep({ location, setLocation }: { location: Location; setLocation: (l: Location) => void }) {
  const [locating, setLocating] = useState(false)
  const [ask, setAsk] = useState(false)
  const [fetched, setFetched] = useState<{ key: string; data?: Weather; error?: string } | null>(null)
  const banner = useBanner()
  const ok = location?.status === 'ok' ? location : null
  // Today's weather for the found location (in the preview: the sample profile's weather)
  const key = DEMO ? 'sample' : ok ? `${ok.lat},${ok.lon},${ok.place ?? ''}` : null
  const current = fetched?.key === key ? fetched : null
  const weather = !key ? null : !current ? { status: 'loading' as const }
    : current.data ? { status: 'ok' as const, data: current.data } : { status: 'error' as const, message: current.error }

  useEffect(() => {
    if (!key) return
    let live = true
    getWeather(ok?.lat ?? 0, ok?.lon ?? 0, ok?.place)
      .then((data) => live && setFetched({ key, data }))
      .catch((e) => live && setFetched({ key, error: (e as Error).message }))
    return () => { live = false }
  }, [key])  // eslint-disable-line react-hooks/exhaustive-deps

  function locate() {
    if (!('geolocation' in navigator)) return setLocation({ status: 'unavailable' })
    setLocating(true)
    navigator.geolocation.getCurrentPosition(
      async (p) => {
        const { latitude: lat, longitude: lon } = p.coords
        const place = await placeName(lat, lon)
        setLocation({ status: 'ok', lat, lon, place: place || undefined }); setLocating(false)
        banner("Location found. Your routine will match today's weather.")
      },
      (e) => {
        const denied = e.code === e.PERMISSION_DENIED
        setLocation({ status: denied ? 'denied' : 'unavailable' }); setLocating(false)
        banner(denied ? 'Location blocked. Your routine will skip weather adjustments.' : 'Your location could not be found. Your routine will skip weather adjustments.', 'warn')
      },
      { timeout: 10000, maximumAge: 600000 },
    )
  }

  return (
    <section aria-labelledby="loc-h">
      <h2 id="loc-h" className="text-[1.6rem] leading-tight sm:text-[1.9rem]">Today's weather</h2>
      <p className="mt-3">
        Share your location to adjust the routine for today's UV index, humidity and temperature. You can skip this;
        the routine then has no weather adjustments.
      </p>
      <div className="mt-6" aria-live="polite">
        {DEMO
          ? <p className="mb-3 text-sm text-ink-soft">This preview can't use your location. It shows the weather saved with the sample profile.</p>
          : !ok && <>
              <Pill tone="line" onClick={() => setAsk(true)} disabled={locating}>{locating ? 'Finding you…' : 'Use my location'}</Pill>
              {location?.status === 'denied' && <p className="mt-3 text-sm">Location access was blocked. The routine will skip weather adjustments.</p>}
              {location?.status === 'unavailable' && <p className="mt-3 text-sm">Your location could not be found. The routine will skip weather adjustments.</p>}
            </>}
        {weather?.status === 'loading' && <p className="text-sm text-ink-soft">Fetching today's weather…</p>}
        {weather?.status === 'error' && <Callout tone="warn">{weather.message} The routine will skip weather adjustments.</Callout>}
        {weather?.status === 'ok' && <WeatherCards w={weather.data} />}
      </div>

      <PermissionPrompt open={ask} title="Share your location?" allowLabel="Continue"
        onAllow={() => { setAsk(false); locate() }} onCancel={() => setAsk(false)}>
        Your browser will ask for your location next. SkinIQ uses it only to look up today's UV index, humidity and
        temperature there, and does not keep it.
      </PermissionPrompt>
    </section>
  )
}

const ICON = { viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.5, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true } as const
const WEATHER_ICONS = {
  temperature: <svg {...ICON} className="size-7"><path d="M10 14.5V5a2 2 0 1 1 4 0v9.5a4 4 0 1 1-4 0z" /><path d="M12 9v7.5" /></svg>,
  humidity: <svg {...ICON} className="size-7"><path d="M3 8c2-1.5 4-1.5 6 0s4 1.5 6 0M3 12c2-1.5 4-1.5 6 0s4 1.5 6 0M3 16c2-1.5 4-1.5 6 0" /><path d="M19 12.5c1.4 1.8 2.2 3.2 2.2 4.3a2.2 2.2 0 1 1-4.4 0c0-1.1.8-2.5 2.2-4.3z" /></svg>,
  uv: <svg {...ICON} className="size-7"><circle cx="12" cy="12" r="3.5" /><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6l1.4 1.4M17 17l1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4" /></svg>,
  peak: <svg {...ICON} className="size-7"><circle cx="10" cy="14" r="3" /><path d="M10 7v1.5M10 19.5V21M3 14h1.5M15.5 14H17M5 9l1 1M14 18l1 1M5 19l1-1" /><path d="M19 10V3M16.5 5.5 19 3l2.5 2.5" /></svg>,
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

function WeatherCards({ w }: { w: Weather }) {
  const tiles: { key: keyof typeof WEATHER_ICONS; label: string; value: number; unit: string }[] = [
    { key: 'temperature', label: 'Temperature', value: w.temperature_c, unit: '°C' },
    { key: 'humidity', label: 'Humidity', value: w.humidity_pct, unit: '%' },
    ...(w.uv_index != null ? [{ key: 'uv' as const, label: 'UV index', value: w.uv_index, unit: '' }] : []),
    ...(w.uv_max != null ? [{ key: 'peak' as const, label: 'Peak UV index', value: w.uv_max, unit: '' }] : []),
  ]
  return (
    <div>
      <div className="flex items-center gap-3 rounded-2xl border border-ink/15 bg-card px-5 py-4">
        <svg {...ICON} className="size-5 shrink-0"><path d="M12 21s-7-6.2-7-12a7 7 0 0 1 14 0c0 5.8-7 12-7 12z" /><circle cx="12" cy="9" r="2.5" /></svg>
        <div className="min-w-0">
          <p className="font-medium">{w.location}</p>
          {(w.coordinates && w.coordinates !== w.location) || w.date_label
            ? <p className="tabular text-sm text-ink-soft">{[w.coordinates !== w.location && w.coordinates, w.date_label].filter(Boolean).join(' · ')}</p>
            : null}
        </div>
      </div>
      <ul className="mt-3 flex flex-wrap gap-3">
        {tiles.map((t) => (
          <li key={t.key} className="flex size-36 flex-col items-center justify-center gap-1.5 rounded-3xl border border-ink/10 bg-card p-3 text-center">
            {WEATHER_ICONS[t.key]}
            <span className="text-sm text-ink-soft">{t.label}</span>
            <span className="tabular text-[1.75rem] font-semibold leading-none">
              <CountUp value={t.value} />{t.unit && <span className="text-[1.1rem] font-medium">{t.unit}</span>}
            </span>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-xs text-ink-soft">Averages for today{w.uv_max != null ? '; peak UV is the highest of the day' : ''}.{w.source && ` Source: ${w.source}.`}</p>
    </div>
  )
}

function Verdict({ photo }: { photo: PhotoState }) {
  if (photo.status === 'checking') return <p className="text-sm">Checking your photo…</p>
  if (photo.status === 'ok') {
    return <SpringPop><Callout tone="note">
      <span className="flex items-center gap-2">
        <svg viewBox="0 0 20 20" className="size-5 shrink-0" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="10" cy="10" r="8" /><path d="M6.5 10.2 9 12.7l4.5-5" />
        </svg>
        {DEMO ? 'Photo added. In the full app it is checked and analyzed.' : 'Photo accepted: one clear face detected.'}
      </span>
    </Callout></SpringPop>
  }
  if (photo.status === 'rejected' || photo.status === 'error') {
    return (
      <Callout tone="warn" title={photo.status === 'rejected' ? 'Photo not accepted' : 'The photo could not be checked'}>
        <ul className="list-disc pl-5">{photo.problems.map((p) => <li key={p}>{p}</li>)}</ul>
        <p className="mt-2">Try another photo, or skip the photo to continue with your answers only.</p>
      </Callout>
    )
  }
  return null
}
