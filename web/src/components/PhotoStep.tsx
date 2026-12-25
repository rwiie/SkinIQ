import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'
import { checkPhoto, DEMO, getWeather, placeName } from '../api'
import type { Location, Weather } from '../types'
import { FaceCamera } from './FaceCamera'
import { preloadFaceGuide } from './faceGuide'
import { PermissionPrompt, SpringPop } from './overlays'
import { useBanner } from './banner'
import { Callout, Pill } from './ui'
import { WeatherCards } from './WeatherCards'

export interface PhotoState { blob: Blob | null; status: 'empty' | 'checking' | 'ok' | 'rejected' | 'error'; problems: string[] }

const UPLOAD_RULES = [
  'Whole face visible and centered, looking straight at the camera.',
  'No glasses, masks or anything covering your face.',
  'Even lighting and avoid makeup or filters.',
]

function ImageAdd() {
  return (
    <svg viewBox="0 0 24 24" className="size-9 text-olive" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
      <path d="M13 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-6" />
      <path d="M17 3v6M14 6h6" />
      <circle cx="9" cy="9.5" r="1.6" />
      <path d="m4.5 18.5 5-5a1.5 1.5 0 0 1 2.1 0l5.9 5.9" />
    </svg>
  )
}

function CameraIcon({ className = 'size-5' }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true" fill="currentColor">
      <path fillRule="evenodd" d="M9.2 4h5.6a1.5 1.5 0 0 1 1.3.75L17 6.3h2.5A2.5 2.5 0 0 1 22 8.8v9.7a2.5 2.5 0 0 1-2.5 2.5h-15A2.5 2.5 0 0 1 2 18.5V8.8a2.5 2.5 0 0 1 2.5-2.5H7l.9-1.55A1.5 1.5 0 0 1 9.2 4ZM12 17.6a4.1 4.1 0 1 0 0-8.2 4.1 4.1 0 0 0 0 8.2Zm0-1.9a2.2 2.2 0 1 1 0-4.4 2.2 2.2 0 0 1 0 4.4ZM18.6 9.3a.9.9 0 1 0 0-1.8.9.9 0 0 0 0 1.8Z" />
    </svg>
  )
}

function Check() {
  return (
    <svg viewBox="0 0 20 20" className="mt-1 size-4 shrink-0" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M4 10.5 8 14.5 16 5.5" />
    </svg>
  )
}

// Touch screens get the full-screen camera layout instead of the camera inside the page
const PHONE = '(pointer: coarse)'   // touch screens: phones and tablets
function usePhoneCamera() {
  return useSyncExternalStore(
    (cb) => { const m = window.matchMedia(PHONE); m.addEventListener('change', cb); return () => m.removeEventListener('change', cb) },
    () => window.matchMedia(PHONE).matches, () => false)
}
const icon = (d: ReactNode) => (
  <svg viewBox="0 0 24 24" className="size-5" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">{d}</svg>
)
const CAMERA_POINTS = [
  { icon: icon(<><path d="M4 8.5A1.5 1.5 0 0 1 5.5 7h2l1.5-2h6l1.5 2h2A1.5 1.5 0 0 1 20 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z" /><circle cx="12" cy="12.5" r="3.2" /></>),
    text: 'Your browser will ask for permission to access your camera.' },
  { icon: icon(<><path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2" /><path d="M9 10v.5M15 10v.5M9.5 15a3.5 3.5 0 0 0 5 0" /></>),
    text: 'Your photo will be analyzed for visible skin concerns.' },
  { icon: icon(<><path d="M12 3.5 5 6v5.5c0 4.2 3 7.6 7 9 4-1.4 7-4.8 7-9V6z" /><path d="m9 12 2.2 2.2L15.2 10" /></>),
    text: 'Your photo will not be stored.' },
]
const LOCATION_POINTS = [
  { icon: icon(<><path d="M12 21s-6.5-5.6-6.5-11a6.5 6.5 0 0 1 13 0c0 5.4-6.5 11-6.5 11z" /><circle cx="12" cy="10" r="2.4" /></>),
    text: 'Your browser will ask for permission to access your location.' },
  { icon: icon(<><path d="M8 18.5h8.5a3.5 3.5 0 0 0 .4-7 5 5 0 0 0-9.6 1.2A3 3 0 0 0 8 18.5z" /><path d="M16 3.5v1.5M20.5 6l-1 1M22 10.5h-1.5" /></>),
    text: "Today's temperature, humidity and UV index will be looked up." },
  { icon: icon(<><path d="M11 4.5 12.6 9 17 10.5l-4.4 1.6L11 16.5l-1.6-4.4L5 10.5 9.4 9z" /><path d="M18 3v3M16.5 4.5h3" /></>),
    text: 'The weather is used to adjust your skincare routine.' },
]
// Phones and tablets use the device's own camera app; these tips are shown before it opens
const PHOTO_TIPS = UPLOAD_RULES.map((text) => ({ icon: icon(<path d="M5 12.5 9.5 17 19 7" />), text }))
const SCAN_MIN_MS = 1200   // the "Analyzing your photo…" screen stays up at least this long

/** Flips a photo from the device's camera app left to right, so it stays mirrored as it looked on screen (camera
 *  apps save front-camera photos unmirrored). The EXIF rotation is applied first; on any error the photo is kept as is. */
async function mirrorPhoto(file: File): Promise<File> {
  try {
    const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' })
    const scale = Math.min(1, Math.sqrt(16e6 / (bmp.width * bmp.height)))   // stay under iOS Safari's canvas limit
    const c = document.createElement('canvas')
    c.width = Math.round(bmp.width * scale)
    c.height = Math.round(bmp.height * scale)
    const ctx = c.getContext('2d')
    if (!ctx) return file
    ctx.setTransform(-1, 0, 0, 1, c.width, 0)
    ctx.drawImage(bmp, 0, 0, c.width, c.height)
    bmp.close()
    const blob = await new Promise<Blob | null>((ok) => c.toBlob(ok, 'image/jpeg', 0.92))
    return blob ? new File([blob], file.name.replace(/\.\w+$/, '') + '.jpg', { type: 'image/jpeg' }) : file
  } catch {
    return file
  }
}

const fileName = (b: Blob) => (b instanceof File && b.name ? b.name : 'Selfie.jpg')
const fileSize = (b: Blob) => (b.size >= 1e6 ? `${(b.size / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b.size / 1e3))} KB`)

/** First page: upload a face photo or take one (computers: the live camera guide; phones and tablets: the device's
 *  own camera, after the photo tips), then the photo check. */
export function PhotoStep({ photo, setPhoto }: { photo: PhotoState; setPhoto: (p: PhotoState) => void }) {
  const uploadRef = useRef<HTMLInputElement>(null)
  const nativeRef = useRef<HTMLInputElement>(null)   // phones and tablets: the device's own camera
  const phone = usePhoneCamera()
  const [tips, setTips] = useState(false)   // phones and tablets: the photo tips, before the camera opens
  const [open, setOpen] = useState(false)   // the full-screen phone camera
  const [mode, setMode] = useState<'upload' | 'camera'>('upload')
  const preview = useMemo(() => (photo.blob ? URL.createObjectURL(photo.blob) : null), [photo.blob])
  const [ask, setAsk] = useState(false)   // the camera permission is explained before the browser asks
  const [drag, setDrag] = useState(false)
  const empty: PhotoState = { blob: null, status: 'empty', problems: [] }

  function pick(m: 'upload' | 'camera') {
    if (m === mode) return
    if (m === 'camera' && !DEMO && phone) return setTips(true)
    if (m === 'camera' && !DEMO) { preloadFaceGuide(); return setAsk(true) }
    setPhoto(empty); setMode(m)
  }
  function startCamera() { setAsk(false); setPhoto(empty); setMode('camera'); setOpen(true) }
  const browse = () => uploadRef.current?.click()
  // Continue in the tips: opens the camera app straight from the tap (browsers only open it from a tap)
  function openNative() { nativeRef.current?.click(); setTips(false); setPhoto(empty); setMode('camera') }

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const run = useRef(0)   // the latest check: an older one that finishes after a retake or a new photo is ignored
  async function choose(file: Blob | undefined, source: 'camera' | 'upload') {
    if (!file) return
    const id = ++run.current
    setPhoto({ blob: file, status: 'checking', problems: [] })
    let next: PhotoState
    try {
      const [r] = await Promise.all([checkPhoto(file, source), new Promise((ok) => setTimeout(ok, SCAN_MIN_MS))])
      next = { blob: file, status: r.ok ? 'ok' : 'rejected', problems: r.problems }
    } catch (e) {
      next = { blob: file, status: 'error', problems: [(e as Error).message] }
    }
    if (id !== run.current) return
    setPhoto(next)
    setOpen(false)   // the camera closes once the photo is checked
  }
  function retake() { run.current++; setPhoto(empty) }   // also while the photo is being checked

  const chip = photo.blob && preview && (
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
  )
  const liveCamera = mode === 'camera' && !DEMO && !phone
  const scanning = photo.status === 'checking' && !!preview && !liveCamera && !open

  const tab = (m: 'upload' | 'camera', label: string) => (
    <button type="button" role="tab" aria-selected={mode === m} onClick={() => pick(m)}
      className={`min-h-11 rounded-full px-5 text-[0.97rem] transition-colors ${
        mode === m ? 'bg-ink text-paper' : 'text-ink-soft hover:bg-ivory hover:text-ink'}`}>
      {label}
    </button>
  )

  return (
    <section aria-labelledby="photo-h" className="@container">
      {/* while an uploaded photo is checked, the scan view sits on the right, level with the heading (below on phones) */}
      <div className="flex flex-col md:flex-row md:items-start md:gap-8">
      <div className="min-w-0 flex-1">
      <h2 id="photo-h" className="text-[1.6rem] leading-tight sm:text-[1.9rem]">A photo of your face</h2>
      <p className="mt-1 max-w-full text-sm text-ink-soft md:w-[calc(100cqw-20rem)]">   {/* as wide as the box below */}
        Let's take a closer look at your skin. We'll detect common visible skin concerns to provide a more personalized
        skincare analysis.
      </p>

      <div role="tablist" aria-label="How to add your photo" className="mt-4 inline-flex gap-1">
        {tab('upload', 'Upload a photo')}
        {tab('camera', 'Take a selfie')}
      </div>

      {/* upload tab, from md up: the drop zone and the verdict reach up to the "Analyzing your photo" column
          (page width minus that column's 18rem and the 2rem gap before it), whether or not it is showing */}
      <div className="max-w-full md:w-[calc(100cqw-20rem)]">
      <div className="mt-4">
        {/* phones and tablets: the device's own front camera; the photo is checked like an uploaded one */}
        <input ref={nativeRef} type="file" accept="image/*" capture="user" className="sr-only" tabIndex={-1}
          onChange={async (e) => {
            const file = e.target.files?.[0]
            e.target.value = ''
            if (file) choose(await mirrorPhoto(file), 'upload')   // kept mirrored, as it looked on screen
          }} />
        {/* the camera opens in a window over the page: full screen on phones, almost full screen on computers */}
        {mode === 'camera' && !DEMO
          ? <>
              {/* the same dashed box as the upload tab: the whole box opens the camera */}
              {chip
                ? <div className="flex flex-wrap items-center gap-3 rounded-3xl border-2 border-dashed border-ink/25 bg-card/60 p-2.5">
                    {chip}<Pill tone="line" className="bg-ivory" onClick={() => (phone ? setTips(true) : (setPhoto(empty), setOpen(true)))}>Retake</Pill>
                  </div>
                : <button type="button" onClick={() => (phone ? setTips(true) : setOpen(true))}
                    className="flex min-h-[15.25rem] w-full flex-col items-center justify-center gap-3 rounded-3xl border-2 border-dashed border-ink/25 bg-card/60 px-5 text-olive transition-colors hover:border-ink/45 hover:bg-cream/75">
                    <CameraIcon className="size-14" />
                    <span className="text-[1.05rem] font-medium">Open camera</span>
                  </button>}
              {/* phones and tablets: a 3:4 camera box on black; computers: a large window over the page */}
              {open && !phone && <FaceCamera variant="fullscreen" boxed={phone} windowed={!phone} scanning={photo.status === 'checking'}
                onPhoto={(b) => choose(b, 'camera')} onRetake={retake} onClose={() => { run.current++; if (photo.status === 'checking') setPhoto(empty); setOpen(false) }} />}
            </>
          : mode === 'camera'
          ? <p className="text-sm text-ink-soft">The live camera guide works in the full app. This preview can only use an uploaded photo.</p>
          : <>
              <input ref={uploadRef} type="file" accept="image/*" className="sr-only" tabIndex={-1}
                onChange={(e) => { choose(e.target.files?.[0], 'upload'); e.target.value = '' }} />
              <div
                onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
                onDrop={(e) => { e.preventDefault(); setDrag(false); choose(e.dataTransfer.files?.[0], 'upload') }}
                className={`flex flex-col justify-center rounded-3xl border-2 border-dashed transition-colors ${
                  chip ? 'items-start p-2.5' : 'items-center px-5 py-6 text-center sm:py-7'} ${drag ? 'border-ink/60 bg-cream/75' : 'border-ink/25 bg-card/60'}`}>
                {chip || <>
                  <ImageAdd />
                  <p className="mt-2 text-[0.94rem] font-semibold">{phone ? 'Choose a photo of your face' : 'Drag and drop your photo here'}</p>
                  <p className="mt-0.5 text-[0.81rem] text-ink-soft">{phone ? 'from your gallery or files' : 'or browse files from your device'}</p>
                  <p className="mt-3 rounded-full bg-cream px-3 py-1 text-[0.8rem] tracking-wide">JPG · PNG · JPEG · WEBP</p>
                  <Pill className="mt-4 min-h-10! px-5! text-[0.88rem]!" onClick={browse}>Browse files</Pill>
                </>}
              </div>
            </>}
      </div>

      <div aria-live="polite" className="mt-4">
        {!scanning && <Verdict photo={photo} />}
      </div>

      {/* the live camera's outline and hints show the same things (computers); phones and tablets show the list for
          their own camera too; hidden once the photo is accepted */}
      {(mode === 'upload' || phone) && photo.status !== 'ok' && (
        <ul className="mt-2 space-y-2.5 text-[0.9rem]">
          {UPLOAD_RULES.map((r) => <li key={r} className="flex gap-3"><span className="text-olive"><Check /></span>{r}</li>)}
        </ul>
      )}
      </div>
      </div>
      {scanning && preview && <div className="mt-4 w-full max-w-xs md:mt-0 md:ml-auto md:w-72 md:shrink-0"><Scanning src={preview} /></div>}
      </div>

      <PermissionPrompt open={ask} title="Use your camera?" allowLabel="Continue" points={CAMERA_POINTS}
        onAllow={startCamera} onCancel={() => setAsk(false)} />
      <PermissionPrompt open={tips} title="Before you take your photo" allowLabel="Continue" cancelLabel="Back"
        points={PHOTO_TIPS} onAllow={openNative} onCancel={() => setTips(false)} />
    </section>
  )
}

/** Second page: today's weather from the viewer's location (optional). */
export function WeatherStep({ location, setLocation, onReady }: {
  location: Location; setLocation: (l: Location) => void; onReady?: (loaded: boolean) => void
}) {
  const [locating, setLocating] = useState(false)
  const [ask, setAsk] = useState(false)
  // whether the browser already lets this site read the location: then it is found straight away, with no
  // button and no prompt; 'checking' until the browser answers (nothing is shown meanwhile)
  const [allowed, setAllowed] = useState<'checking' | 'yes' | 'no'>(DEMO || location ? 'no' : 'checking')
  const [fetched, setFetched] = useState<{ key: string; data?: Weather; error?: string } | null>(null)
  const banner = useBanner()
  const ok = location?.status === 'ok' ? location : null
  // Today's weather for the found location (in the preview: the sample profile's weather)
  const key = DEMO ? 'sample' : ok ? `${ok.lat},${ok.lon},${ok.place ?? ''}` : null
  const current = fetched?.key === key ? fetched : null
  const weather = !key ? null : !current ? { status: 'loading' as const }
    : current.data ? { status: 'ok' as const, data: current.data } : { status: 'error' as const, message: current.error }

  // tells the wizard whether today's weather is in, so it shows "Next" instead of "Skip"
  const loaded = weather?.status === 'ok'
  useEffect(() => { onReady?.(loaded) }, [loaded])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!key) return
    let live = true
    getWeather(ok?.lat ?? 0, ok?.lon ?? 0, ok?.place)
      .then((data) => live && setFetched({ key, data }))
      .catch((e) => live && setFetched({ key, error: (e as Error).message }))
    return () => { live = false }
  }, [key])  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (allowed !== 'checking') return
    let live = true
    const decide = (granted: boolean) => { if (!live) return; setAllowed(granted ? 'yes' : 'no'); if (granted) locate() }
    if (!navigator.permissions?.query) { decide(false); return }   // older browsers: ask with the button
    navigator.permissions.query({ name: 'geolocation' }).then((s) => decide(s.state === 'granted'), () => decide(false))
    return () => { live = false }
  }, [])  // eslint-disable-line react-hooks/exhaustive-deps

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
      <p className="mt-1 text-sm text-ink-soft">
        Discover how today's weather affects your skin and receive personalized skincare adjustments to keep your skin
        healthy and balanced.
      </p>
      <div className="mt-6" aria-live="polite">
        {DEMO
          ? <p className="mb-3 text-sm text-ink-soft">This preview can't use your location. It shows the weather saved with the sample profile.</p>
          : !ok && allowed === 'yes' && locating
          ? <p className="text-sm text-ink-soft">Finding your location…</p>
          : !ok && allowed !== 'checking' && <>
              <Pill tone="line" className="bg-ivory" onClick={() => setAsk(true)} disabled={locating}>{locating ? 'Finding you…' : 'Use my location'}</Pill>
              {location?.status === 'denied' && <p className="mt-3 text-sm">Location access is blocked for this site, so your browser can't ask again. To use it, allow location for this site in your browser or phone settings, then try again. Otherwise the routine skips weather adjustments.</p>}
              {location?.status === 'unavailable' && <p className="mt-3 text-sm">Your location could not be found. The routine will skip weather adjustments.</p>}
            </>}
        {weather?.status === 'loading' && <p className="text-sm text-ink-soft">Fetching today's weather…</p>}
        {weather?.status === 'error' && <Callout tone="warn">{weather.message} The routine will skip weather adjustments.</Callout>}
        {weather?.status === 'ok' && <WeatherCards w={weather.data} loadFor={2000} />}
      </div>

      <PermissionPrompt open={ask} title="Share your location?" allowLabel="Continue" points={LOCATION_POINTS}
        onAllow={() => { setAsk(false); locate() }} onCancel={() => setAsk(false)} />
    </section>
  )
}

/** The photo, dimmed, with a line sweeping over it while the server checks it. */
function Scanning({ src }: { src: string }) {
  const reduce = useReducedMotion()
  return (
    <div className="relative aspect-[3/4] w-full max-w-xs overflow-hidden rounded-3xl bg-ink">
      <img src={src} alt="" className="size-full object-cover" />
      <div className="absolute inset-0 bg-ink/45" />
      {/* the same light pink band as the camera's scan */}
      <motion.div aria-hidden="true" className="absolute inset-x-0 h-[20%] border-t-2 border-petal bg-linear-to-b from-petal/55 to-petal/10"
        initial={{ top: '8%' }} animate={reduce ? { top: '40%' } : { top: ['8%', '72%'] }}
        transition={reduce ? { duration: 0 } : { duration: 1.6, repeat: Infinity, repeatType: 'reverse', ease: 'easeInOut' }} />
      <p role="status" className="absolute inset-x-5 top-5 text-[1.6rem] font-medium leading-tight text-white md:text-[1.3rem]">Analyzing your photo…</p>
    </div>
  )
}

function Verdict({ photo }: { photo: PhotoState }) {
  if (photo.status === 'checking') return <p className="text-sm">Analyzing your photo…</p>
  if (photo.status === 'ok') {
    return <SpringPop><Callout tone="ok" small>
      <span className="flex items-center gap-2">
        <svg viewBox="0 0 20 20" className="size-5 shrink-0" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="10" cy="10" r="8" /><path d="M6.5 10.2 9 12.7l4.5-5" />
        </svg>
        {DEMO ? 'Photo added. In the full app it is checked and analyzed.' : 'Photo accepted'}
      </span>
    </Callout></SpringPop>
  }
  if (photo.status === 'rejected' || photo.status === 'error') {
    return (
      <Callout tone="warn" small title={photo.status === 'rejected' ? 'Photo not accepted' : 'The photo could not be checked'}>
        <ul className="list-disc pl-5">{photo.problems.map((p) => <li key={p}>{p}</li>)}</ul>
        <p className="mt-2">Try another photo, or skip the photo to continue with your answers only.</p>
      </Callout>
    )
  }
  return null
}
