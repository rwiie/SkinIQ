import { useEffect, useRef } from 'react'
import { createPortal } from 'react-dom'
import { ScanBand } from './FaceCamera'
import type { PhotoState } from './PhotoStep'

// Phones and tablets: the device's own Camera app takes the selfie. A web page can't draw inside that app,
// so the face outline and alignment tips show before it opens, and the photo is shown against the same
// outline afterwards, with the photo check's feedback.

const TIPS = [
  'Fit your whole face inside the oval',
  'Hold your device at eye level and look straight at it',
  'Remove glasses; keep hair and hands off your face',
  'Face a window or soft light, with no filters',
]

interface Props {
  photo: PhotoState
  preview: string | null
  onPhoto: (photo: Blob) => void
  onClose: () => void
}

export function NativeCamera({ photo, preview, onPhoto, onClose }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const openCamera = () => input.current?.click()
  const closeRef = useRef(onClose)
  useEffect(() => { closeRef.current = onClose })

  useEffect(() => {
    const html = document.documentElement, before = html.style.overflow
    html.style.overflow = 'hidden'   // the page underneath does not scroll
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') closeRef.current() }
    window.addEventListener('keydown', esc)
    return () => { html.style.overflow = before; window.removeEventListener('keydown', esc) }
  }, [])

  const taken = !!photo.blob && !!preview
  const state = !taken ? 'guide' : photo.status === 'checking' ? 'checking' : photo.status === 'ok' ? 'ok' : 'bad'

  return createPortal(
    <div className="native-camera" role="dialog" aria-modal="true" aria-label="Take a selfie" data-state={state}>
      <input ref={input} type="file" accept="image/*" capture="user" className="sr-only" tabIndex={-1}
        onChange={(e) => { const f = e.target.files?.[0]; if (f) onPhoto(f); e.target.value = '' }} />

      {state !== 'ok' && <h2 className="title">{state === 'guide' ? 'Line up your face' : state === 'checking' ? 'Analyzing your photo…'
        : 'Let\u2019s try that again'}</h2>}

      <div className="frame">
        {taken && <img src={preview!} alt="Your selfie" className="photo" />}
        {!taken && <FaceSketch />}
        <svg className="guide" viewBox="0 0 300 400" preserveAspectRatio="none" aria-hidden="true">
          <ellipse className="oval" cx="150" cy="178" rx="122" ry="160" />
        </svg>
        {state === 'checking' && <ScanBand />}
      </div>

      <div className="below" aria-live="polite">
        {state === 'guide' && <ul className="tips">{TIPS.map((t) => <li key={t}>{t}</li>)}</ul>}
        {state === 'ok' && <p className="verdict ok">   {/* the page's "Photo accepted" note */}
          <svg viewBox="0 0 20 20" className="size-5 shrink-0" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="10" cy="10" r="8" /><path d="M6.5 10.2 9 12.7l4.5-5" />
          </svg>
          Photo accepted
        </p>}
        {state === 'bad' && <ul className="verdict bad">{photo.problems.slice(0, 3).map((p) => <li key={p}>{p}</li>)}</ul>}
      </div>

      <div className="actions">
        {state === 'guide' && <button type="button" className="primary" onClick={openCamera}><CameraIcon />Open camera</button>}
        {state === 'ok' && <>
          <button type="button" className="secondary" onClick={openCamera}>Retake</button>
          <button type="button" className="primary" onClick={onClose}>Use photo</button>
        </>}
        {state === 'bad' && <button type="button" className="primary" onClick={openCamera}><CameraIcon />Retake</button>}
      </div>
      {state === 'guide' && <p className="note">Your photo is analyzed for visible skin concerns and is not stored.</p>}

      <button type="button" className="close" onClick={onClose} aria-label="Close the camera">
        <svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M5 5l10 10M15 5 5 15" /></svg>
      </button>
    </div>,
    document.body,
  )
}

/** A soft head-and-shoulders outline inside the oval, showing where the face goes. */
function FaceSketch() {
  return (
    <svg className="sketch" viewBox="0 0 300 400" preserveAspectRatio="none" aria-hidden="true" fill="none"
      stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
      <path d="M150 52c-52 0-86 42-86 104 0 70 40 122 86 122s86-52 86-122c0-62-34-104-86-104z" />
      <path d="M108 160c8-6 22-6 30 0M162 160c8-6 22-6 30 0M150 172v34l-10 8M126 238c14 10 34 10 48 0" />
      <path d="M40 400c4-58 50-92 110-92s106 34 110 92" />
    </svg>
  )
}

function CameraIcon() {
  return (
    <svg viewBox="0 0 24 24" className="size-5" aria-hidden="true" fill="currentColor">
      <path fillRule="evenodd" d="M9.2 4h5.6a1.5 1.5 0 0 1 1.3.75L17 6.3h2.5A2.5 2.5 0 0 1 22 8.8v9.7a2.5 2.5 0 0 1-2.5 2.5h-15A2.5 2.5 0 0 1 2 18.5V8.8a2.5 2.5 0 0 1 2.5-2.5H7l.9-1.55A1.5 1.5 0 0 1 9.2 4ZM12 17.6a4.1 4.1 0 1 0 0-8.2 4.1 4.1 0 0 0 0 8.2Zm0-1.9a2.2 2.2 0 1 1 0-4.4 2.2 2.2 0 0 1 0 4.4ZM18.6 9.3a.9.9 0 1 0 0-1.8.9.9 0 0 0 0 1.8Z" />
    </svg>
  )
}
