import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { checkPhoto, DEMO } from '../api'
import type { Location } from '../types'
import { FaceCamera } from './FaceCamera'
import { BottomSheet, PermissionPrompt, SpringPop } from './overlays'
import { useBanner } from './banner'
import { Callout, Pill } from './ui'

export interface PhotoState { blob: Blob | null; status: 'empty' | 'checking' | 'ok' | 'rejected' | 'error'; problems: string[] }

const PHONE = '(max-width: 639px)'
const usePhone = () => useSyncExternalStore(
  (cb) => { const m = matchMedia(PHONE); m.addEventListener('change', cb); return () => m.removeEventListener('change', cb) },
  () => matchMedia(PHONE).matches,
)

export function PhotoStep({ photo, setPhoto }: { photo: PhotoState; setPhoto: (p: PhotoState) => void }) {
  const uploadRef = useRef<HTMLInputElement>(null)
  const [mode, setMode] = useState<'upload' | 'camera'>('upload')
  const preview = useMemo(() => (photo.blob ? URL.createObjectURL(photo.blob) : null), [photo.blob])
  const [ask, setAsk] = useState(false)   // the camera permission is explained before the browser asks
  const [sheet, setSheet] = useState(false)
  const phone = usePhone()

  function openCamera() { setSheet(false); setAsk(true) }
  function startCamera() { setAsk(false); setPhoto({ blob: null, status: 'empty', problems: [] }); setMode('camera') }
  function upload() { setSheet(false); uploadRef.current?.click() }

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

  const intro = (
    <>
      <h2 id="photo-h" className="text-[1.6rem] leading-tight sm:text-[1.9rem]">A photo of your face</h2>
      <p className={`mt-2 max-w-[52ch] text-[0.92rem] text-ink-soft sm:block sm:text-base ${photo.blob && mode === 'upload' ? 'hidden' : ''}`}>
        Face the camera in daylight, without make-up, glasses or a mask, with your hair off your forehead. The photo is
        checked first, used for this analysis only and never stored.
      </p>
    </>
  )

  return (
    <section aria-labelledby="photo-h" className="rounded-[28px] bg-card p-4 sm:p-8">
      {mode === 'camera'
        ? <div className="grid gap-5 lg:grid-cols-[auto_1fr] lg:items-start">
            <div className="lg:order-2">{intro}
              <p className="mt-3 text-sm text-ink-soft">
                The outline turns green when your face is framed, uncovered and evenly lit; then take the photo.
              </p>
              <div className="mt-3 w-full" aria-live="polite"><Verdict photo={photo} /></div>
              <Pill tone="quiet" className="mt-2" onClick={() => setMode('upload')}>Upload a photo instead</Pill>
            </div>
            <FaceCamera onPhoto={(b) => choose(b, 'camera')}
              onRetake={() => setPhoto({ blob: null, status: 'empty', problems: [] })} />
          </div>
        : <div className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-4 [grid-template-areas:'txt_txt''pic_act''ver_ver'] sm:grid-rows-[auto_auto_1fr] sm:gap-x-8 sm:[grid-template-areas:'pic_txt''pic_act''pic_ver']">
            <div className="flex aspect-[3/4] h-[clamp(8rem,22svh,11rem)] items-center justify-center overflow-hidden rounded-[22px] bg-cream [grid-area:pic] sm:h-[clamp(11rem,46svh,24rem)]">
              {preview
                ? <img src={preview} alt="Your selected photo" className="h-full w-full object-cover" />
                : <svg viewBox="0 0 120 160" className="w-2/3 text-ink/35" aria-hidden="true">
                    <ellipse cx="60" cy="68" rx="34" ry="44" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="5 6" />
                    <path d="M14 160c4-30 22-42 46-42s42 12 46 42" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="5 6" />
                  </svg>}
            </div>
            <div className="[grid-area:txt] sm:self-end">{intro}</div>
            <div className="flex flex-col items-start gap-3 self-center [grid-area:act] sm:self-start">
              <input ref={uploadRef} type="file" accept="image/*" className="sr-only" tabIndex={-1}
                onChange={(e) => { choose(e.target.files?.[0], 'upload'); e.target.value = '' }} />
              <div className="flex flex-wrap gap-3">
                {phone && !DEMO
                  ? <Pill onClick={() => setSheet(true)}>{photo.blob ? 'Change photo' : 'Add a photo'}</Pill>
                  : <Pill onClick={upload}>{photo.blob ? 'Choose another photo' : 'Upload a photo'}</Pill>}
                {!DEMO && !phone && <Pill tone="line" onClick={openCamera}>Take a selfie</Pill>}
              </div>
              <p className="text-sm text-ink-soft">
                {DEMO
                  ? 'This preview only shows your photo. In the full app it is checked and analyzed, and you can take a selfie with the live camera guide.'
                  : 'The camera guide shows you how to frame your face.'}
              </p>
            </div>
            <div aria-live="polite" className="w-full [grid-area:ver]"><Verdict photo={photo} /></div>
          </div>}

      <BottomSheet open={sheet} title="Add a photo" onClose={() => setSheet(false)}>
        <Pill className="w-full" onClick={openCamera}>Take a selfie</Pill>
        <Pill tone="line" className="w-full" onClick={upload}>Upload a photo</Pill>
        <Pill tone="quiet" className="self-center" onClick={() => setSheet(false)}>Cancel</Pill>
      </BottomSheet>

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
    <section aria-labelledby="loc-h" className="max-w-3xl rounded-[28px] bg-honey p-6 sm:p-10">
      <h2 id="loc-h" className="text-[1.6rem] leading-tight sm:text-[1.9rem]">Today's weather</h2>
      <p className="mt-3 max-w-[52ch]">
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
    return <SpringPop><Callout tone="note" title={DEMO ? 'Photo added' : 'Photo accepted'}>
      {DEMO ? 'In the full app it is checked and analyzed.' : 'Your face is clear and well lit.'}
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
