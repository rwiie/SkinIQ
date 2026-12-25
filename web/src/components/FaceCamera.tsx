import { motion, useReducedMotion } from 'motion/react'
import { loadGuide } from './faceGuide'
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

// The live guide's logic (YuNet face detection, framing, glasses/mask/hand/lighting checks) is the
// browser code in api/static/facedetect/camera_guide.js, served by the API.


async function dataUrlToBlob(url: string): Promise<Blob> {
  return (await fetch(url)).blob()
}

interface Props {
  onPhoto: (photo: Blob) => void
  onRetake: () => void
  /** 'fullscreen': the phone layout, the camera filling the screen; the 3:4 area around the outline is the photo */
  variant?: 'inline' | 'fullscreen'
  onClose?: () => void
  /** with 'fullscreen' on a computer: a large window over the dimmed page instead of the whole screen */
  windowed?: boolean
  /** with 'fullscreen' on phones and tablets: a 3:4 camera box on black, with the title above it */
  boxed?: boolean
  /** the taken photo is being checked: show the scan band over it */
  scanning?: boolean
  /** shown beside the Take photo / Retake button (the photo check's verdict) */
  aside?: ReactNode
}

export function FaceCamera({ onPhoto, onRetake, variant = 'inline', windowed = false, boxed = false, onClose, scanning = false, aside }: Props) {
  const ref = useRef<HTMLDivElement>(null)
  const [error, setError] = useState<string | null>(null)
  const callbacks = useRef({ onPhoto, onRetake })
  useLayoutEffect(() => { callbacks.current = { onPhoto, onRetake } })
  const onCloseRef = useRef(onClose)
  useLayoutEffect(() => { onCloseRef.current = onClose })

  useEffect(() => {
    let cleanup: (() => void) | undefined
    let cancelled = false
    ;(async () => {
      try {
        const [config, mod] = await loadGuide()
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

  useEffect(() => {
    if (variant !== 'fullscreen') return
    const html = document.documentElement, before = html.style.overflow
    html.style.overflow = 'hidden'   // the page underneath does not scroll
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') onCloseRef.current?.() }
    window.addEventListener('keydown', esc)
    return () => { html.style.overflow = before; window.removeEventListener('keydown', esc) }
  }, [variant])

  if (error) {
    return <p role="alert" className="rounded-2xl bg-clay px-5 py-4 text-sm text-warn">
      The camera could not start ({error}). Upload a photo instead.
    </p>
  }

  if (variant === 'fullscreen' && boxed) {
    // phones and tablets: the live camera in a 3:4 box (the whole box is the photo), not the whole screen
    return createPortal(
      <div ref={ref} className="face-camera fullscreen boxed" role="dialog" aria-modal="true" aria-label="Take a selfie">
        <h2 className="box-title">Line up your face</h2>
        <div className="cam">
          <div className="stage">
            <video playsInline muted></video>
            <img className="still" alt="Your captured photo" hidden />
            <svg className="guide" viewBox="0 0 300 400" preserveAspectRatio="none" aria-hidden="true">
              <defs>
                <mask id="cutout-box">
                  <rect width="300" height="400" fill="white" />
                  <ellipse cx="150" cy="190" rx="112" ry="150" fill="black" />
                </mask>
              </defs>
              <rect className="shade" width="300" height="400" mask="url(#cutout-box)" />
              <ellipse className="outline" cx="150" cy="190" rx="112" ry="150" />
            </svg>
            {scanning && <><div className="scan-dim" aria-hidden="true" /><ScanBand /></>}
          </div>
          <div className="status" role="status" aria-live="polite">Starting camera…</div>
          <div className="controls">
            <button type="button" className="shoot" disabled aria-label="Take photo"></button>
            <button type="button" className="retake" hidden>Retake</button>
          </div>
        </div>
        {scanning && <p className="scanning" role="status">Analyzing your photo…</p>}
        <button type="button" className="close" onClick={onClose} aria-label="Close the camera">
          <svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M5 5l10 10M15 5 5 15" /></svg>
        </button>
      </div>, document.body)
  }

  if (variant === 'fullscreen' && windowed) {
    // computers: the in-page camera's look (the whole picture is the photo) in a large window over the page
    return createPortal(<>
      <div className="camera-backdrop" aria-hidden="true" />   {/* only the close button closes the camera */}
      <div ref={ref} className="face-camera fullscreen windowed" role="dialog" aria-modal="true" aria-label="Take a selfie">
        <div className="cam">
          <div className="stage">
            <video playsInline muted></video>
            <img className="still" alt="Your captured photo" hidden />
            <svg className="guide" viewBox="0 0 640 480" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
              <defs>
                <mask id="cutout-window">
                  <rect width="640" height="480" fill="white" />
                  <ellipse cx="320" cy="220" rx="139" ry="180" fill="black" />
                </mask>
              </defs>
              <rect className="shade" width="640" height="480" mask="url(#cutout-window)" />
              <ellipse className="outline" cx="320" cy="220" rx="139" ry="180" />
            </svg>
            <div className="status" role="status" aria-live="polite">Starting camera…</div>
            {scanning && <>
              <div className="scan-dim" aria-hidden="true" />
              <ScanBand />
              <p className="scan-title" role="status">Analyzing your photo…</p>
            </>}
          </div>
          <div className="controls">   {/* Retake stays available while the photo is checked */}
            <button type="button" className="shoot" disabled aria-label="Take photo"></button>
            <button type="button" className="retake" hidden>Retake</button>
          </div>
        </div>
        <button type="button" className="close" onClick={onClose} aria-label="Close the camera">
          <svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M5 5l10 10M15 5 5 15" /></svg>
        </button>
      </div>
    </>, document.body)
  }

  if (variant === 'fullscreen') {
    return createPortal(<>
      <div ref={ref} className="face-camera fullscreen" role="dialog" aria-modal="true" aria-label="Take a selfie">
        <div className="cam">
          <div className="stage">
            <video playsInline muted></video>
            <div className="frame-area"><div className="frame">
              <img className="still" alt="Your captured photo" hidden />
              <svg className="guide" viewBox="0 0 300 400" preserveAspectRatio="none" aria-hidden="true">
                <ellipse className="outline" cx="150" cy="178" rx="122" ry="160" />
              </svg>
              {scanning && <ScanBand />}
            </div></div>
            <div className="status" role="status" aria-live="polite">Starting camera…</div>
          </div>
          <div className="controls">
            <button type="button" className="shoot" disabled aria-label="Take photo"></button>
            <button type="button" className="retake" hidden>Retake</button>
          </div>
        </div>
        <button type="button" className="close" onClick={onClose} aria-label="Close the camera">
          <svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M5 5l10 10M15 5 5 15" /></svg>
        </button>
        {scanning && <p className="scanning" role="status">Analyzing your photo…</p>}
      </div>
    </>, document.body,
    )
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
                <ellipse cx="320" cy="220" rx="139" ry="180" fill="black" />
              </mask>
            </defs>
            <rect className="shade" width="640" height="480" mask="url(#cutout)" />
            <ellipse className="outline" cx="320" cy="220" rx="139" ry="180" />
          </svg>
          <div className="status" role="status" aria-live="polite">Starting camera…</div>
          {scanning && <>
            <div className="scan-dim" aria-hidden="true" />
            <ScanBand />
            <p className="scan-title" role="status">Analyzing your photo…</p>
          </>}
        </div>
        <div className="controls">
          <button type="button" className="shoot" disabled>Take photo</button>
          <button type="button" className="retake" hidden>Retake</button>
          {aside && <div className="aside" aria-live="polite">{aside}</div>}
        </div>
      </div>
    </div>
  )
}

/** A soft band sweeping down and up the photo while it is checked. */
function ScanBand() {
  const reduce = useReducedMotion()
  return (
    <motion.div aria-hidden="true" className="scan-band"
      initial={{ top: '8%' }} animate={reduce ? { top: '40%' } : { top: ['8%', '72%'] }}
      transition={reduce ? { duration: 0 } : { duration: 1.6, repeat: Infinity, repeatType: 'reverse', ease: 'easeInOut' }} />
  )
}
