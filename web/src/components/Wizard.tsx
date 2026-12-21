import { useEffect, useRef, useState } from 'react'
import { analyse } from '../api'
import type { Answers, Location, Question, Questionnaire, Result } from '../types'
import { ConfirmDialog } from './overlays'
import { PhotoStep, WeatherStep, type PhotoState } from './PhotoStep'
import { ResultsSkeleton } from './Skeleton'
import { QuestionField } from './QuestionField'
import { Callout, Pill } from './ui'

// Photo, today's weather, then the questionnaire: sections A, B and C & D.
// The titles are read by screen readers only; the pages show no heading.
const STEPS = [
  { title: 'Your photo', sections: [] as number[] },
  { title: "Today's weather", sections: [] as number[] },
  { title: 'About you', sections: [0] },
  { title: 'Your skin', sections: [1] },
  { title: 'Goals and ingredients', sections: [2, 3] },
]
const QUESTIONS_FROM = 2

const shown = (q: Question, answers: Answers) =>
  !q.shown_if || Object.entries(q.shown_if).every(([k, v]) => answers[k] === v)

export function Wizard({ questionnaire, onDone, onExit }: {
  questionnaire: Questionnaire; onDone: (r: Result, photo: Blob | null) => void; onExit: () => void
}) {
  const [step, setStep] = useState(0)
  const [answers, setAnswers] = useState<Answers>({})
  const [photo, setPhoto] = useState<PhotoState>({ blob: null, status: 'empty', problems: [] })
  const [skipPhoto, setSkipPhoto] = useState(false)
  const [location, setLocation] = useState<Location>(null)
  const [missing, setMissing] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [confirmSkip, setConfirmSkip] = useState(false)
  const headingRef = useRef<HTMLHeadingElement>(null)

  useEffect(() => { headingRef.current?.focus(); window.scrollTo({ top: 0 }) }, [step])

  const questions = (i: number) => questionnaire.questions.filter((q) =>
    STEPS[i].sections.some((s) => q.section === questionnaire.sections[s]) && shown(q, answers))
  const last = step === STEPS.length - 1

  function change(id: string, value: string | string[]) {
    setAnswers((a) => ({ ...a, [id]: value }))
    setMissing((m) => m.filter((x) => x !== id))
  }

  async function next(skip = false) {
    setError(null)
    if (step === 0) {
      if (skip) setSkipPhoto(true)
      else if (photo.status !== 'ok') return setError('Add a photo that passes the check, or skip the photo to continue without one.')
      else setSkipPhoto(false)
      return setStep(1)
    }
    const gaps = questions(step).filter((q) => !q.multi && !answers[q.id]).map((q) => q.id)
    setMissing(gaps)
    if (gaps.length) {
      document.getElementById(`q-${gaps[0]}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
      return
    }
    if (!last) return setStep(step + 1)
    setBusy(true)
    try {
      const usePhoto = skipPhoto ? null : photo.blob
      onDone(await analyse(answers, usePhoto, location), usePhoto)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  if (busy) return <ResultsSkeleton />

  return (
    <main className="mx-auto flex min-h-[calc(100svh-4.5rem)] max-w-6xl flex-col px-4 pb-6 sm:px-8">
      <ol aria-label="Progress" className="mt-2 grid grid-cols-5 gap-2 sm:gap-3">
        {STEPS.map((s, i) => (
          <li key={s.title} aria-current={i === step ? 'step' : undefined}
            className={`border-t-2 pt-2 text-xs sm:text-sm ${i <= step ? 'border-ink' : 'border-ink/20 text-ink-soft'}`}>
            <span className="tabular font-mono">{String(i + 1).padStart(2, '0')}</span>
            <span className="sr-only">{s.title}</span>
          </li>
        ))}
      </ol>

      <h1 ref={headingRef} tabIndex={-1} className="sr-only">
        Step {step + 1} of {STEPS.length}: {STEPS[step].title}
      </h1>

      <div className="mt-4 sm:mt-8">
        {step === 0
          ? <PhotoStep photo={photo} setPhoto={(p) => { setPhoto(p); setError(null) }} />
          : step === 1
          ? <WeatherStep location={location} setLocation={setLocation} />
          : <div className="max-w-3xl">
              {questions(step).map((q) => (
                <div id={`q-${q.id}`} key={q.id} className="scroll-mt-24">
                  <QuestionField q={q} answers={answers} onChange={change} invalid={missing.includes(q.id)} />
                </div>
              ))}
            </div>}
      </div>

      {error && <div className="mt-6 max-w-3xl"><Callout tone="warn">{error}</Callout></div>}
      {missing.length > 0 && (
        <p role="alert" className="mt-6 text-sm font-semibold text-warn">
          Answer the marked {missing.length === 1 ? 'question' : 'questions'} to continue.
        </p>
      )}

      <div className={`flex flex-wrap items-center gap-3 border-t border-ink/80 pt-4 sm:pt-5 ${step < QUESTIONS_FROM ? 'mt-auto' : 'mt-10'}`}>
        <Pill tone="line" onClick={() => (step === 0 ? onExit() : setStep(step - 1))} disabled={busy}>Back</Pill>
        <Pill onClick={() => next()} disabled={busy || photo.status === 'checking'}>
          {busy ? 'Building your routine…' : last ? 'See my results' : 'Next'}
        </Pill>
        {step === 0 && <Pill tone="quiet" onClick={() => setConfirmSkip(true)}>Skip the photo</Pill>}
      </div>

      <ConfirmDialog open={confirmSkip} title="Continue without a photo?"
        confirmLabel="Continue without a photo" cancelLabel="Add a photo"
        onConfirm={() => { setConfirmSkip(false); next(true) }} onCancel={() => setConfirmSkip(false)}>
        Your skin type and concerns will come from your answers only. You can come back and add a photo before you see
        your results.
      </ConfirmDialog>
    </main>
  )
}
