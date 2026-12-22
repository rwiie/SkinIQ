// Loads the live face guide (api/static/facedetect/camera_guide.js, served by the API) and its settings once,
// shared by every camera on the page.
const GUIDE_URL = '/static/facedetect/camera_guide.js'

export interface CameraConfig { static_base: string; settings: unknown; parts_models: Record<string, string> | null }
export type Mount = (c: { data: unknown; parentElement: HTMLElement; setStateValue: (k: string, v: string | null) => void }) => () => void
type Guide = { default: Mount; preload?: (data: CameraConfig) => void }
let guideLoad: Promise<[CameraConfig, Guide]> | null = null
// The guide's settings and code, fetched once and shared by every camera on the page
export function loadGuide() {
  guideLoad ??= Promise.all([
    fetch('/api/camera-config').then((r) => (r.ok ? r.json() as Promise<CameraConfig> : Promise.reject(new Error(`server answered ${r.status}`)))),
    import(/* @vite-ignore */ GUIDE_URL) as Promise<Guide>,
  ])
  guideLoad.catch(() => { guideLoad = null })   // try again next time
  return guideLoad
}

/** Start downloading the live face checks before the camera opens (on choosing "Take a selfie"). */
export function preloadFaceGuide() {
  loadGuide().then(([config, mod]) => mod.preload?.(config)).catch(() => {})
}

