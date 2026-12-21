import { useEffect, useMemo, useRef, useState } from 'react'
import { checkPhoto, DEMO } from '../api'
import type { Location } from '../types'
import { FaceCamera } from './FaceCamera'
import { PermissionPrompt, SpringPop } from './overlays'
import { useBanner } from './banner'
import { Callout, Pill } from './ui'

export interface PhotoState { blob: Blob | null; status: 'empty' | 'checking' | 'ok' | 'rejected' | 'error'; problems: string[] }

const RULES_REST = [
  'Nothing covering your face: no glasses, sunglasses, mask, hands or hair',
  'Even light on both sides, no makeup or filters',
]
const RULES = {
  upload: ['Your whole face in the photo, centered and looking straight at the camera (a close-up is fine)', ...RULES_REST],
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
      <p className="mt-1 text-[0.92rem] text-ink-soft sm:text-base">
        The photo is checked first, used for this analysis only and never stored.
      </p>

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
              <p id="upload-label" className="text-sm">Face photo: your whole face, centered and looking straight ahead</p>
              <input ref={uploadRef} type="file" accept="image/*" className="sr-only" tabIndex={-1}
                onChange={(e) => { choose(e.target.files?.[0], 'upload'); e.target.value = '' }} />
              <div
                onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files?.[0], 'upload') }}
                className={`mt-2 flex min-h-[4.5rem] flex-wrap items-center gap-3 rounded-2xl border p-3 transition-colors ${drag ? 'border-ink/50 bg-cream/75' : 'border-ink/20 bg-card'}`}>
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
                      <Pill onClick={browse} aria-describedby="upload-label">Upload a photo</Pill>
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
  const banner = useBanner()

  function locate() {
    if (!('geolocation' in navigator)) return setLocation({ status: 'unavailable' })
    setLocating(true)
    navigator.geolocation.getCurrentPosition(
      (p) => {
        setLocation({ status: 'ok', lat: p.coords.latitude, lon: p.coords.longitude }); setLocating(false)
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
        Share your location to adjust the routine for today's UV index, humidity and temperature. Only the weather
        for that point is looked up. You can skip this; the routine then has no weather adjustments.
      </p>
      <div className="mt-8" aria-live="polite">
        {DEMO
          ? <p className="text-sm">This preview can't use your location. Your results show the weather saved with the sample profile.</p>
          : location?.status === 'ok'
          ? <p className="font-mono text-sm tabular">Location found: {location.lat.toFixed(3)}, {location.lon.toFixed(3)}</p>
          : <>
              <Pill tone="line" onClick={() => setAsk(true)} disabled={locating}>{locating ? 'Finding you…' : 'Use my location'}</Pill>
              {location?.status === 'denied' && <p className="mt-3 text-sm">Location access was blocked. The routine will skip weather adjustments.</p>}
              {location?.status === 'unavailable' && <p className="mt-3 text-sm">Your location could not be found. The routine will skip weather adjustments.</p>}
            </>}
      </div>

      <PermissionPrompt open={ask} title="Share your location?" allowLabel="Continue"
        onAllow={() => { setAsk(false); locate() }} onCancel={() => setAsk(false)}>
        Your browser will ask for your location next. SkinIQ uses it only to look up today's UV index, humidity and
        temperature there, and does not keep it.
      </PermissionPrompt>
    </section>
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
