export interface Option { key: string; label: string }
export interface Question {
  id: string; section: string; number: string; text: string; options: Option[]
  multi: boolean; required: boolean; help: string; other_id: string; shown_if: Record<string, string> | null
}
export interface Questionnaire { sections: string[]; questions: Question[] }
export type Answers = Record<string, string | string[] | undefined>

export interface Product {
  product: string; brand: string; name: string; category: string; step: string
  score: number; match: number; rule_score: number; summary: string
  key_ingredients: string[]; why: string[]; cautions: string[]
  image_url?: string | null; image_source?: string | null
}
export interface RoutineStep {
  step: string; label: string; frequency: string; product: Product
  alternatives: { product: string; score: number }[]; notes: string[]
  /** essential (evening cleanser, moisturizer, sunscreen) or optional (every other step) */
  tag?: 'essential' | 'optional'
}
export interface Concern { concern: string; label: string; status: string; confidence?: number; text: string; basis?: string }
export interface SkinAnalysis {
  skin_type: string; skin_type_text: string; skin_type_reasons: string[]
  concerns: Concern[]; no_concerns_text: string | null; sensitive: boolean
  environment_text: string
  location: { place: string; latitude: number | null; longitude: number | null; date_label?: string } | null
  age_guidance: { label: string; common_concerns: string; skin_changes: string; care_focus: string } | null
  photo_used: boolean
}
export interface Conflict { reason: string; advice: string; products: string[]; [k: string]: unknown }
export interface Environment {
  temperature_c: number; humidity_pct: number; uv_index?: number | null; uv_max?: number | null
  location: string; source?: string; period?: string
}
export interface Result {
  skin_analysis: SkinAnalysis; advice: string[]
  routine: { morning: RoutineStep[]; evening: RoutineStep[]; conflicts: Conflict[] }
  notes: string[]; disclaimer: string; photo_source_name: string
  demo?: { id: string; title: string }   // static preview: the sample profile shown
  usce?: { environment?: Environment | null }  // the weather the report's table shows
}
/** Today's weather at the viewer's location (GET /api/weather). */
export interface Weather {
  location: string; coordinates: string; date_label: string
  temperature_c: number; humidity_pct: number; uv_index: number | null; uv_max: number | null; source: string
  period?: string   // "today" or "next_24h" (MET Norway has no past hours)
}
export type Location =
  | { status: 'ok'; lat: number; lon: number; place?: string }
  | { status: 'denied' | 'unavailable' }
  | null

/** Home page content (GET /api/showcase, skiniq.showcase). */
export interface SkinTypeInfo { key: string; label: string; text: string }
export interface StepInfo { step: string; label: string; purpose: string; frequency: string }
export interface ShowcaseProduct { brand: string; name: string; step: string; step_label: string; category?: string; photo_url: string; page_url: string }
export interface Showcase {
  skin_types: SkinTypeInfo[]
  routine: { morning: StepInfo[]; evening: StepInfo[] }
  products: ShowcaseProduct[]
  categories: string[]
  photo_source_name: string
}
export interface CatalogueProduct {
  id: number; brand: string; name: string; category: string; step: string
  key_ingredients: string[]; photo_url: string | null; page_url: string | null
  sprite?: [number, number]   // preview only: [sprite sheet, cell] of its thumbnail
}
