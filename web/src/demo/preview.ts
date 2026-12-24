// Static preview (npm run build:demo): no Python server, so answers are matched to the closest of the
// sample profiles that tools/make_web_demo.py ran through the real pipeline (answers + weather, no photo).
import data from '../../demo/samples.json'
import questionnaire from '../../demo/questions.json'
import showcase from '../../demo/showcase.json'
import { buildPdf, saveFile } from './pdf'
import type { Answers, CatalogueProduct, Questionnaire, Result, Showcase, Weather } from '../types'

interface Sample { id: string; title: string; answers: Answers; result: Result }
const samples = (data as unknown as { samples: Sample[] }).samples
const photos = (data as { photos: Record<string, string | null> }).photos
type SkinType = Pick<Result['skin_analysis'], 'skin_type' | 'skin_type_text' | 'skin_type_reasons'>
const skinKeys = (data as { skin_type_keys: string[] }).skin_type_keys
const skinTypes = (data as unknown as { skin_types: Record<string, SkinType> }).skin_types

// Pregnancy must match; then skin-type questions (6-9) and skin conditions count most, as they change the routine most.
const WEIGHT: Record<string, number> = {
  tightness: 3, oiliness: 3, oil_location: 3, flakiness: 3, known_conditions: 4, gender: 3,
  pregnant: 50,   // never show pregnancy advice to someone who is not pregnant, or leave it out for someone who is
  sensitivity: 2, reacts_to_products: 2, breakouts: 2, goals: 2, prefer_ingredients: 2, avoid_ingredients: 2,
}

function similarity(a: Answers, b: Answers): number {
  let score = 0
  for (const q of (questionnaire as Questionnaire).questions) {
    const w = WEIGHT[q.id] ?? 1
    const x = a[q.id], y = b[q.id]
    if (Array.isArray(x) || Array.isArray(y)) {
      const sx = new Set(Array.isArray(x) ? x : x ? [x] : []), sy = new Set(Array.isArray(y) ? y : y ? [y] : [])
      const union = new Set([...sx, ...sy]).size
      score += w * (union ? [...sx].filter((v) => sy.has(v)).length / union : 1)
    } else if (x === y) {
      score += w
    }
  }
  return score
}

// City-centre coordinates of the places the sample profiles' weather was saved for
const PLACES: Record<string, [number, number]> = {
  'Kuala Lumpur, Malaysia': [3.139, 101.6869],
  'Cameron Highlands, Malaysia': [4.4719, 101.3762],
  'Seoul, South Korea (winter)': [37.5665, 126.978],
}
const fmt = (v: number, pos: string, neg: string) => `${Math.abs(v).toFixed(4)}° ${v >= 0 ? pos : neg}`
const coordinates = ([lat, lon]: [number, number]) => `${fmt(lat, 'N', 'S')}, ${fmt(lon, 'E', 'W')}`
/** "Monday, 21 December 2026", as skiniq.environment.EnvironmentData.date_label writes it. */
function todayLabel(): string {
  const d = new Date()
  return `${d.toLocaleDateString('en-US', { weekday: 'long' })}, ${d.getDate()} ${d.toLocaleDateString('en-US', { month: 'long' })} ${d.getFullYear()}`
}
const PAGE_WEATHER = samples[0].result.usce?.environment?.location ?? ''

/** The preview cannot use the viewer's location: it shows the first sample profile's saved weather. */
export async function getWeather(): Promise<Weather> {
  const e = samples[0].result.usce?.environment
  if (!e) throw new Error('No sample weather in this preview.')
  const at = PLACES[e.location]
  return { location: e.location, coordinates: at ? coordinates(at) : '', date_label: todayLabel(),
    temperature_c: e.temperature_c, humidity_pct: e.humidity_pct,
    uv_index: e.uv_index ?? null, uv_max: e.uv_max ?? null, source: 'Sample profile' }
}

export async function getQuestions(): Promise<Questionnaire> {
  return questionnaire as Questionnaire
}

export async function checkPhoto(): Promise<{ ok: boolean; problems: string[] }> {
  return { ok: true, problems: [] }
}

export async function analyse(answers: Answers): Promise<Result> {
  const a = { ...answers, pregnant: answers.gender === 'female' ? answers.pregnant : 'no' }
  // The viewer's own skin type, as the pipeline scores it (precomputed for every Q6-9 combination)
  const own = skinTypes[skinKeys.map((k) => a[k]).join('|')]
  // Pregnancy must match; then the same skin type; then the closest answers
  const pool = [samples.filter((s) => s.answers.pregnant === a.pregnant)].map((p) => (p.length ? p : samples))[0]
  const sameType = pool.filter((s) => s.result.skin_analysis.skin_type === own?.skin_type)
  const typed = sameType.length ? sameType : pool
  // prefer a profile saved with the weather the weather page showed, so both pages agree
  const sameWeather = typed.filter((s) => s.result.usce?.environment?.location === PAGE_WEATHER)
  const best = (sameWeather.length ? sameWeather : typed)
    .reduce((top, s) => (similarity(a, s.answers) > similarity(a, top.answers) ? s : top))
  await new Promise((r) => setTimeout(r, 500))
  const place = best.result.usce?.environment?.location ?? ''
  const at = PLACES[place]
  const location = best.result.skin_analysis.location && at
    ? { ...best.result.skin_analysis.location, latitude: at[0], longitude: at[1], date_label: todayLabel() }
    : best.result.skin_analysis.location
  const env = best.result.usce?.environment
  return {
    ...best.result,
    usce: best.result.usce && env ? { ...best.result.usce, environment: { ...env, source: 'Sample profile' } } : best.result.usce,
    skin_analysis: { ...best.result.skin_analysis, ...own, location },
    demo: { id: best.id, title: best.title },
  }
}

export const productPhotoUrl = (url: string) => (photos[url] ? `demo/photos/${photos[url]}` : '')

export async function getShowcase(): Promise<Showcase> {
  return showcase as Showcase
}

/** Every product; loaded only when the products tab opens. Thumbnails come from sprite sheets. */
export async function getCatalogue(): Promise<CatalogueProduct[]> {
  return (await import('../../demo/catalogue.json')).default as CatalogueProduct[]
}

/** The PDF report, drawn in the browser (the full app asks the server for it). */
export async function downloadReport(result: Result, photo: Blob | null, answers?: Answers): Promise<void> {
  await saveFile(await buildPdf(result, photo, productPhotoUrl, answers, questionnaire as Questionnaire), 'SkinNotes_report.pdf')
}
