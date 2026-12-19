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

export function PhotoStep({ photo, setPhoto, location, setLocation }: {
  photo: PhotoState; setPhoto: (p: PhotoState) => void
  location: Location; setLocation: (l: Location) => void
}) {
  const uploadRef = useRef<HTMLInputElement>(null)
  const [mode, setMode] = useState<'upload' | 'camera'>('upload')
  const preview = useMemo(() => (photo.blob ? URL.createObjectURL(photo.blob) : null), [photo.blob])
  const [locating, setLocating] = useState(false)
  const [ask, setAsk] = useState<'camera' | 'location' | null>(null)   // permission explained before the browser asks
  const [sheet, setSheet] = useState(false)
  const phone = usePhone()
  const banner = useBanner()

  function openCamera() { setSheet(false); setAsk('camera') }
  function startCamera() { setAsk(null); setPhoto({ blob: null, status: 'empty', problems: [] }); setMode('camera') }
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
    <div className="grid gap-6 lg:grid-cols-[1.15fr_1fr]">
      <section aria-labelledby="photo-h" className="rounded-[28px] bg-card p-6 sm:p-8">
        <h2 id="photo-h" className="text-[1.9rem]">A photo of your face</h2>
        <p className="mt-2 max-w-[52ch] text-ink-soft">
          Face the camera in daylight, without make-up, glasses or a mask, with your hair off your forehead. The photo is
          checked first, used for this analysis only and never stored.
        </p>

        {mode === 'camera'
          ? <div className="mt-6">
              <FaceCamera onPhoto={(b) => choose(b, 'camera')}
                onRetake={() => setPhoto({ blob: null, status: 'empty', problems: [] })} />
              <p className="mt-3 text-sm text-ink-soft">
                The outline turns green when your face is framed, uncovered and evenly lit; then take the photo.
              </p>
              <div className="mt-3 w-full" aria-live="polite"><Verdict photo={photo} /></div>
              <Pill tone="quiet" className="mt-2" onClick={() => setMode('upload')}>Upload a photo instead</Pill>
            </div>
          : <div className="mt-6 grid gap-5 sm:grid-cols-[180px_1fr] sm:items-start">
              <div className="flex aspect-[3/4] items-center justify-center overflow-hidden rounded-[22px] bg-seaglass">
                {preview
                  ? <img src={preview} alt="Your selected photo" className="h-full w-full object-cover" />
                  : <svg viewBox="0 0 120 160" className="w-2/3 text-ink/35" aria-hidden="true">
                      <ellipse cx="60" cy="68" rx="34" ry="44" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="5 6" />
                      <path d="M14 160c4-30 22-42 46-42s42 12 46 42" fill="none" stroke="currentColor" strokeWidth="2" strokeDasharray="5 6" />
                    </svg>}
              </div>
              <div className="flex flex-col items-start gap-3">
                <input ref={uploadRef} type="file" accept="image/*" className="sr-only" tabIndex={-1}
                  onChange={(e) => { choose(e.target.files?.[0], 'upload'); e.target.value = '' }} />
                {phone && !DEMO
                  ? <Pill onClick={() => setSheet(true)}>{photo.blob ? 'Change photo' : 'Add a photo'}</Pill>
                  : <Pill onClick={upload}>{photo.blob ? 'Choose another photo' : 'Upload a photo'}</Pill>}
                {DEMO
                  ? <p className="text-sm text-ink-soft">This preview only shows your photo. In the full app it is checked and analyzed, and you can take a selfie with the live camera guide.</p>
                  : <>
                      {!phone && <Pill tone="line" onClick={openCamera}>Take a selfie</Pill>}
                      <p className="text-sm text-ink-soft">The camera guide shows you how to frame your face.</p>
                    </>}
                <div aria-live="polite" className="w-full"><Verdict photo={photo} /></div>
              </div>
            </div>}
      </section>

      <section aria-labelledby="loc-h" className="flex flex-col rounded-[28px] bg-fog p-6 sm:p-8">
        <h2 id="loc-h" className="text-[1.9rem]">Today's weather</h2>
        <p className="mt-2 max-w-[44ch]">
          Share your location to adjust the routine for today's UV index, humidity and temperature. Only the weather
          for that point is looked up.
        </p>
        <div className="mt-auto pt-6" aria-live="polite">
          {DEMO
            ? <p className="text-sm">This preview can't use your location. Your results show the weather saved with the sample profile.</p>
            : location?.status === 'ok'
            ? <p className="font-mono text-sm tabular">Location found: {location.lat.toFixed(3)}, {location.lon.toFixed(3)}</p>
            : <>
                <Pill tone="line" onClick={() => setAsk('location')} disabled={locating}>{locating ? 'Finding you…' : 'Use my location'}</Pill>
                {location?.status === 'denied' && <p className="mt-3 text-sm">Location access was blocked. The routine will skip weather adjustments.</p>}
                {location?.status === 'unavailable' && <p className="mt-3 text-sm">Your location could not be found. The routine will skip weather adjustments.</p>}
              </>}
        </div>
      </section>

      <BottomSheet open={sheet} title="Add a photo" onClose={() => setSheet(false)}>
        <Pill className="w-full" onClick={openCamera}>Take a selfie</Pill>
        <Pill tone="line" className="w-full" onClick={upload}>Upload a photo</Pill>
        <Pill tone="quiet" className="self-center" onClick={() => setSheet(false)}>Cancel</Pill>
      </BottomSheet>

      <PermissionPrompt open={ask === 'camera'} title="Use your camera?" allowLabel="Continue to the camera"
        onAllow={startCamera} onCancel={() => setAsk(null)}>
        Your browser will ask to use the camera next. The picture stays on screen while the guide checks your
        framing; only the photo you take is sent for analysis, and it is never stored.
      </PermissionPrompt>
      <PermissionPrompt open={ask === 'location'} title="Share your location?" allowLabel="Continue"
        onAllow={() => { setAsk(null); locate() }} onCancel={() => setAsk(null)}>
        Your browser will ask for your location next. SkinIQ uses it only to look up today's UV index, humidity and
        temperature there, and does not keep it.
      </PermissionPrompt>
    </div>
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
