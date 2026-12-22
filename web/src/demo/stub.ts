// Normal builds: the static preview's data is not bundled (vite.config.ts swaps in preview.ts for
// `npm run build:demo`). These are never called, because api.ts checks DEMO first.
import type { Answers, CatalogueProduct, Questionnaire, Result, Showcase, Weather } from '../types'

const off = () => Promise.reject(new Error('Preview data is not part of this build.'))
export const getQuestions = (): Promise<Questionnaire> => off()
export const checkPhoto = (): Promise<{ ok: boolean; problems: string[] }> => off()
export const analyse = (_answers?: unknown): Promise<Result> => off()
export const productPhotoUrl = (_url: string) => ''
export const getShowcase = (): Promise<Showcase> => off()
export const getCatalogue = (): Promise<CatalogueProduct[]> => off()
export const getWeather = (): Promise<Weather> => off()
export const downloadReport = (_result?: Result, _photo?: Blob | null, _answers?: Answers): Promise<void> => off()
