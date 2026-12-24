import * as demo from '@demo'
import type { Answers, Location, Questionnaire, Result, Showcase, CatalogueProduct, Weather } from './types'

/** Static preview build (npm run build:demo): no server; see demo.ts. */
export const DEMO = import.meta.env.VITE_DEMO === '1'

async function fail(r: Response): Promise<never> {
  let message = `The server answered ${r.status}.`
  try {
    const body = await r.json()
    if (typeof body.detail === 'string') message = body.detail
  } catch { /* not JSON */ }
  throw new Error(message)
}

export async function getQuestions(): Promise<Questionnaire> {
  if (DEMO) return demo.getQuestions()
  const r = await fetch('/api/questions')
  return r.ok ? r.json() : fail(r)
}

export async function getShowcase(): Promise<Showcase> {
  if (DEMO) return demo.getShowcase()
  const r = await fetch('/api/showcase')
  return r.ok ? r.json() : fail(r)
}

export async function getCatalogue(): Promise<CatalogueProduct[]> {
  if (DEMO) return demo.getCatalogue()
  const r = await fetch('/api/catalogue')
  return r.ok ? r.json() : fail(r)
}

export async function checkPhoto(photo: Blob, source: 'camera' | 'upload'): Promise<{ ok: boolean; problems: string[] }> {
  if (DEMO) return demo.checkPhoto()
  const form = new FormData()
  form.append('photo', photo, 'photo.jpg')
  form.append('source', source)
  const r = await fetch('/api/photo-check', { method: 'POST', body: form })
  return r.ok ? r.json() : fail(r)
}

/** A place name for coordinates, from BigDataCloud's free client-side reverse geocoding;
 *  empty if it is unavailable. */
export async function placeName(lat: number, lon: number): Promise<string> {
  try {
    const r = await fetch(`https://api.bigdatacloud.net/data/reverse-geocode-client?latitude=${lat}&longitude=${lon}&localityLanguage=en`,
      { signal: AbortSignal.timeout(6000) })
    if (!r.ok) return ''
    const j = await r.json()
    const parts = [j.locality, j.city, j.principalSubdivision, j.countryName].filter((p) => p && String(p).trim())
    return [...new Set(parts)].join(', ')
  } catch {
    return ''
  }
}

export async function getWeather(lat: number, lon: number, place?: string): Promise<Weather> {
  if (DEMO) return demo.getWeather()
  const q = new URLSearchParams({ lat: String(lat), lon: String(lon), ...(place ? { place } : {}) })
  const r = await fetch(`/api/weather?${q}`)
  return r.ok ? r.json() : fail(r)
}

export async function analyse(answers: Answers, photo: Blob | null, location: Location): Promise<Result> {
  if (DEMO) return demo.analyse(answers)
  const form = new FormData()
  form.append('answers', JSON.stringify(answers))
  if (photo) form.append('photo', photo, 'photo.jpg')
  if (location?.status === 'ok') {
    form.append('lat', String(location.lat))
    form.append('lon', String(location.lon))
    if (location.place) form.append('place', location.place)
  }
  const r = await fetch('/api/analyse', { method: 'POST', body: form })
  return r.ok ? r.json() : fail(r)
}

// Raise when the server's photo tidying (background removal) changes, so browsers fetch the new photos
// instead of the ones they kept (cached for a day)
const PHOTO_VERSION = 14
export const productPhotoUrl = (url: string) =>
  DEMO ? demo.productPhotoUrl(url) : `/api/product-photo?url=${encodeURIComponent(url)}&v=${PHOTO_VERSION}`

async function toBase64(blob: Blob): Promise<string> {
  const data = await blob.arrayBuffer()
  let s = ''
  const bytes = new Uint8Array(data)
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(s)
}

export async function downloadReport(result: Result, photo: Blob | null, answers?: Answers): Promise<void> {
  if (DEMO) return demo.downloadReport(result, photo, answers)
  const r = await fetch('/api/report', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ result, photo_base64: photo ? await toBase64(photo) : null, answers: answers ?? null }),
  })
  if (!r.ok) await fail(r)
  const url = URL.createObjectURL(await r.blob())
  const a = Object.assign(document.createElement('a'), { href: url, download: 'SkinNotes_report.pdf' })
  a.click()
  URL.revokeObjectURL(url)
}
