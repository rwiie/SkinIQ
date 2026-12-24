import { useEffect, useMemo } from 'react'
import type { Answers, Question, Questionnaire } from '../types'
import { Panel, ZoomImage } from './overlays'

const shown = (q: Question, answers: Answers) =>
  !q.shown_if || Object.entries(q.shown_if).every(([k, v]) => answers[k] === v)

/** The answer as the person saw it: option labels, with any "Other" text they typed. */
function answerText(q: Question, answers: Answers): string[] {
  const raw = answers[q.id]
  const keys = Array.isArray(raw) ? raw : raw ? [raw] : []
  const other = q.other_id ? String(answers[q.other_id] ?? '').trim() : ''
  return keys.map((k) => {
    const label = q.options.find((o) => o.key === k)?.label ?? k
    return k === 'other' && other ? `${label}: ${other}` : label
  })
}

/** Everything the person told Skin Notes: the questionnaire, the photo (if any) and where the weather came from. */
export function AnswersPanel({ open, onClose, questionnaire, answers, photo, place, coordinates }: {
  open: boolean; onClose: () => void; questionnaire: Questionnaire; answers: Answers
  photo: Blob | null; place: string | null; coordinates: string | null
}) {
  const photoUrl = useMemo(() => (photo ? URL.createObjectURL(photo) : null), [photo])
  useEffect(() => () => { if (photoUrl) URL.revokeObjectURL(photoUrl) }, [photoUrl])
  return (
    <Panel open={open} onClose={onClose} title="My Responses"
      subtitle="What your results are based on. To change anything, start a new analysis.">
      <dl className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="flex rounded-2xl border border-line bg-ivory p-2">
          {/* the photo fills the card's height with a small even gap around it; radius 16 - 8 px gap = 8 px (rounded-lg) */}
          {photoUrl && <ZoomImage src={photoUrl} alt="Your photo" blend={false} cover xClose
            className="min-h-20 w-16 shrink-0 cursor-zoom-in rounded-lg sm:w-20" />}
          <div className="min-w-0 self-center px-3 py-1">
            <dt className="text-xs text-ink-soft">Photo</dt>
            <dd className="mt-0.5 font-medium">{photo ? 'Analyzed' : 'Not used'}</dd>
          </div>
        </div>
        <div className="min-w-0 rounded-2xl border border-line bg-ivory px-4 py-3">
          <dt className="text-xs text-ink-soft">Weather location</dt>
          <dd className="mt-0.5 font-medium">{place ?? 'Not shared'}</dd>
          {coordinates && coordinates !== place && <dd className="tabular mt-0.5 text-sm text-ink-soft">{coordinates}</dd>}
        </div>
      </dl>
      {questionnaire.sections.map((section) => {
        const qs = questionnaire.questions.filter((q) => q.section === section && shown(q, answers))
        if (!qs.length) return null
        return (
          <section key={section} className="mt-7">
            <h3 className="font-sans text-[0.8rem] font-semibold tracking-wide text-olive">{section}</h3>
            <dl className="mt-1 divide-y divide-ink/10">
              {qs.map((q) => {
                const a = answerText(q, answers)
                return (
                  <div key={q.id} className="grid grid-cols-[1.75rem_1fr] gap-x-2 py-3.5 sm:grid-cols-[2rem_1fr_1fr] sm:gap-x-4">
                    <span className="tabular text-sm text-ink-soft">{q.number}</span>
                    <dt className="text-[0.95rem] leading-snug text-ink-soft">{q.text}</dt>
                    <dd className="col-start-2 mt-1.5 flex flex-wrap content-start items-start gap-1.5 sm:col-start-3 sm:mt-0">
                      {a.length
                        ? a.map((t) => <span key={t} className="rounded-full bg-sage/40 px-3 py-1 text-[0.9rem] leading-tight text-pine">{t}</span>)
                        : <span className="text-[0.9rem] text-ink-soft">Not answered</span>}
                    </dd>
                  </div>
                )
              })}
            </dl>
          </section>
        )
      })}
    </Panel>
  )
}
