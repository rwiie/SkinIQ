import { useEffect, useRef, useState } from 'react'
import { analyse } from '../api'
import type { Answers, Location, Question, Questionnaire, Result } from '../types'
import { ConfirmDialog } from './overlays'
import { PhotoStep, WeatherStep, type PhotoState } from './PhotoStep'
import { ResultsSkeleton } from './Skeleton'
import { QuestionField } from './QuestionField'
import { Callout, Pill } from './ui'

function ArrowLeft({ className = 'size-6' }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M19 12H5M11 6l-6 6 6 6" />
    </svg>
  )
}

// Photo, today's weather, then the questionnaire: sections A, B and C & D.
// Photo and weather pages carry their own heading; questionnaire pages show the step title.
const STEPS = [
  { title: 'Your photo', sections: [] as number[] },
  { title: "Today's weather", sections: [] as number[] },
  { title: 'About you', sections: [0] },
  { title: 'Your skin', sections: [1] },
  { title: 'Goals and ingredients', sections: [2, 3] },
]

// A follow-up question (no number, e.g. pregnancy after gender) joins the question before it.
const groups = (qs: Question[]) => qs.reduce<Question[][]>((acc, q) => {
  if (!q.number && acc.length) acc[acc.length - 1].push(q)
  else acc.push([q])
  return acc
}, [])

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
      else if (photo.status !== 'ok') return setError('Upload a photo or press "Skip" to continue without one.')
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
      <div className="mt-2 flex items-start gap-3 sm:gap-4">
      {step === 0 && (
        <button type="button" onClick={onExit} aria-label="Back to the home page"
          className="-mt-2.5 -ml-2 grid size-11 shrink-0 place-items-center rounded-full text-ink hover:bg-cream">
          <ArrowLeft />
        </button>
      )}
      <ol aria-label="Progress" className="grid flex-1 grid-cols-5 gap-2 sm:gap-3">
        {STEPS.map((s, i) => (
          <li key={s.title} aria-current={i === step ? 'step' : undefined}
            className={`border-t-2 pt-2 text-xs sm:text-sm ${i <= step ? 'border-ink' : 'border-ink/20 text-ink-soft'}`}>
            <span className="tabular font-mono">{String(i + 1).padStart(2, '0')}</span>
            <span className="sr-only">{s.title}</span>
          </li>
        ))}
      </ol>
      </div>

      <h1 ref={headingRef} tabIndex={-1} className="sr-only">
        Step {step + 1} of {STEPS.length}: {STEPS[step].title}
      </h1>

      <div className="mt-4 sm:mt-8">
        {step === 0
          ? <PhotoStep photo={photo} setPhoto={(p) => { setPhoto(p); setError(null) }} />
          : step === 1
          ? <WeatherStep location={location} setLocation={setLocation} />
          : <div className="pb-6">
              <h2 className="mb-3 text-[1.6rem] leading-tight sm:text-[1.9rem]">{STEPS[step].title}</h2>
              {/* Two columns on wide screens (three for a three-question page) so a page fits one screen; a follow-up question stays under its parent. */}
              <div className={`grid gap-x-12 ${groups(questions(step)).length === 3 ? 'lg:grid-cols-3' : 'lg:grid-cols-2'}`}>
                {groups(questions(step)).map((g) => (
                  <div key={g[0].id}>
                    {g.map((q) => (
                      <div id={`q-${q.id}`} key={q.id} className="scroll-mt-24">
                        <QuestionField q={q} answers={answers} onChange={change} invalid={missing.includes(q.id)} />
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>}
      </div>

      {error && <div className="mt-6"><Callout tone="warn">{error}</Callout></div>}

      <div className={`flex flex-wrap items-center gap-3 border-t border-ink/80 pt-4 sm:pt-5 mt-auto`}>
        {step > 0 && <Pill tone="line" onClick={() => setStep(step - 1)} disabled={busy}><ArrowLeft className="-ml-1 size-4" />Previous</Pill>}
        <Pill onClick={() => next()} disabled={busy || photo.status === 'checking'}>
          {busy ? 'Building your routine…' : last ? 'See my results' : 'Next'}
        </Pill>
        {step === 0 && <Pill tone="line" onClick={() => setConfirmSkip(true)}>Skip</Pill>}
        {missing.length > 0 && <p role="alert" className="text-sm font-semibold text-warn">Answer all marked questions to continue.</p>}
      </div>

      <ConfirmDialog open={confirmSkip} title="Skip the photo?" hideTitle
        confirmLabel="Skip" cancelLabel="Close"
        onConfirm={() => { setConfirmSkip(false); next(true) }} onCancel={() => setConfirmSkip(false)}>
        If you skip, concerns will come from your answers only. You can come back and add a photo before you see your
        results.
      </ConfirmDialog>
    </main>
  )
}
