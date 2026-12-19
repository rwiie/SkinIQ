import { useEffect, useLayoutEffect, useRef, useState } from 'react'

// The live guide's logic (YuNet face detection, framing, glasses/mask/hand/lighting checks) is the
// same browser code the Streamlit camera uses: app/static/facedetect/camera_guide.js, served by the API.
interface CameraConfig { static_base: string; settings: unknown; parts_models: Record<string, string> | null }
type Mount = (c: { data: unknown; parentElement: HTMLElement; setStateValue: (k: string, v: string | null) => void }) => () => void

const GUIDE_URL = '/app/static/facedetect/camera_guide.js'

async function dataUrlToBlob(url: string): Promise<Blob> {
  return (await fetch(url)).blob()
}

export function FaceCamera({ onPhoto, onRetake }: { onPhoto: (photo: Blob) => void; onRetake: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const [error, setError] = useState<string | null>(null)
  const callbacks = useRef({ onPhoto, onRetake })
  useLayoutEffect(() => { callbacks.current = { onPhoto, onRetake } })

  useEffect(() => {
    let cleanup: (() => void) | undefined
    let cancelled = false
    ;(async () => {
      try {
        const [config, mod] = await Promise.all([
          fetch('/api/camera-config').then((r) => (r.ok ? r.json() as Promise<CameraConfig> : Promise.reject(new Error(`server answered ${r.status}`)))),
          import(/* @vite-ignore */ GUIDE_URL) as Promise<{ default: Mount }>,
        ])
        if (cancelled || !ref.current) return
        cleanup = mod.default({
          data: { photo: null, ...config },
          parentElement: ref.current,
          setStateValue: (_key, value) => {
            if (value) dataUrlToBlob(value).then((b) => callbacks.current.onPhoto(b))
            else callbacks.current.onRetake()
          },
        })
      } catch (e) {
        if (!cancelled) setError((e as Error).message)
      }
    })()
    return () => { cancelled = true; cleanup?.() }
  }, [])

  if (error) {
    return <p role="alert" className="rounded-2xl bg-clay px-5 py-4 text-sm text-warn">
      The camera could not start ({error}). Upload a photo instead.
    </p>
  }

  return (
    <div ref={ref} className="face-camera">
      <div className="cam">
        <div className="stage">
          <video playsInline muted></video>
          <img className="still" alt="Your captured photo" hidden />
          <svg className="guide" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
            <defs>
              <mask id="cutout">
                <rect width="640" height="480" fill="white" />
                <ellipse cx="320" cy="205" rx="118" ry="152" fill="black" />
              </mask>
            </defs>
            <rect className="shade" width="640" height="480" mask="url(#cutout)" />
            <ellipse className="outline" cx="320" cy="205" rx="118" ry="152" />
            <path className="outline" d="M 150 480 C 160 405, 230 372, 268 360 M 372 360 C 410 372, 480 405, 490 480" />
          </svg>
          <div className="status" role="status" aria-live="polite">Starting camera…</div>
        </div>
        <div className="controls">
          <button type="button" className="shoot" disabled>Take photo</button>
          <button type="button" className="retake" hidden>Retake</button>
        </div>
      </div>
    </div>
  )
}
