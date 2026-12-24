import { useEffect, useRef, useState, type ReactNode } from 'react'
import { analyse } from '../api'
import type { Answers, Location, Question, Questionnaire, Result } from '../types'
import { PermissionPrompt } from './overlays'
import { PhotoStep, WeatherStep, type PhotoState } from './PhotoStep'
import { ResultsSkeleton } from './Skeleton'
import { QuestionField } from './QuestionField'
import { Callout, Pill } from './ui'

const pointIcon = (d: ReactNode) => (
  <svg viewBox="0 0 24 24" className="size-5" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">{d}</svg>
)
const SKIP_POINTS = [
  { icon: pointIcon(<><circle cx="12" cy="12" r="8.5" /><path d="m8.5 12.2 2.3 2.3 4.7-4.9" /></>),
    text: 'Your questionnaire answers will be used to personalize your recommendations.' },
  { icon: pointIcon(<><path d="M13 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-6" /><path d="M17 3v6M14 6h6" /><circle cx="9" cy="9.5" r="1.6" /><path d="m4.5 18.5 5-5a1.5 1.5 0 0 1 2.1 0l5.9 5.9" /></>),
    text: 'You can come back and add a photo before you see your results.' },
]

function Chevron({ left = false, className }: { left?: boolean; className?: string }) {
  return (
    <svg viewBox="0 0 20 20" className={`shrink-0 ${className ?? `size-4 ${left ? '-ml-1.5' : '-mr-1.5'}`}`} aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d={left ? 'M12.5 4.5 7 10l5.5 5.5' : 'M7.5 4.5 13 10l-5.5 5.5'} />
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

const shown = (q: Question, answers: Answers) =>
  !q.shown_if || Object.entries(q.shown_if).every(([k, v]) => answers[k] === v)

export function Wizard({ questionnaire, onDone, onExit }: {
  questionnaire: Questionnaire; onDone: (r: Result, photo: Blob | null, answers: Answers) => void; onExit: () => void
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
    const unanswered = (v: Answers[string]) => (Array.isArray(v) ? v.length === 0 : !v)
    const gaps = questions(step).filter((q) => q.required && unanswered(answers[q.id])).map((q) => q.id)
    setMissing(gaps)
    if (gaps.length) {
      document.getElementById(`q-${gaps[0]}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' })
      return
    }
    if (!last) return setStep(step + 1)
    setBusy(true)
    try {
      const usePhoto = skipPhoto ? null : photo.blob
      onDone(await analyse(answers, usePhoto, location), usePhoto, answers)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  if (busy) return <ResultsSkeleton />

  return (
    <main className="mx-auto flex min-h-[calc(100svh-4.5rem)] max-w-6xl flex-col px-4 pb-6 sm:px-8">
      {/* on wide screens the back arrow sits in the margin, left of the content's edge */}
      <div className="relative mt-5 flex items-start gap-3 sm:gap-4">
      {step === 0 && (
        <button type="button" onClick={onExit} aria-label="Back to the home page"
          className="-mt-2.5 -ml-2 grid size-11 shrink-0 place-items-center rounded-full text-ink hover:bg-cream xl:absolute xl:top-0 xl:right-full xl:mr-4 xl:ml-0">
          <Chevron left className="size-6" />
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
              {questions(step).map((q) => (
                <div id={`q-${q.id}`} key={q.id} className="scroll-mt-24">
                  <QuestionField q={q} answers={answers} onChange={change} invalid={missing.includes(q.id)} />
                </div>
              ))}
            </div>}
      </div>

      {error && <div className="mt-6"><Callout tone="warn">{error}</Callout></div>}

      {/* room between the page and the footer line, however long the page is */}
      <div aria-hidden="true" className="h-8 shrink-0" />
      <div className={`flex flex-wrap items-center gap-3 border-t border-ink/80 pt-4 sm:pt-5 mt-auto`}>
        {step > 0 && <Pill tone="line" className="bg-ivory" onClick={() => setStep(step - 1)} disabled={busy}><Chevron left />Previous</Pill>}
        {step === 0 && photo.status === 'ok' ? (   // photo in: no Skip, so "Next" takes its chevron outside the outline
          <button type="button" onClick={() => next()} disabled={busy} className="group inline-flex items-center gap-1.5 rounded-full text-ink">
            <span className="inline-flex min-h-11 items-center rounded-full border border-ink bg-ivory px-6 text-[0.8rem] font-medium uppercase tracking-[0.12em] transition-colors group-hover:bg-ink group-hover:text-paper">Next</span>
            <Chevron />
          </button>
        ) : (
          <Pill tone="line" className="bg-ivory" onClick={() => next()} disabled={busy || photo.status === 'checking'}>
            {busy ? 'Building your routine…' : last ? 'See my results' : 'Next'}
            {!busy && step > 0 && !last && <Chevron />}
          </Pill>
        )}
        {step === 0 && photo.status !== 'ok' && (   // one button: the outlined "Skip" with the chevron outside its outline, on the right
          <button type="button" onClick={() => setConfirmSkip(true)} className="group inline-flex items-center gap-1.5 rounded-full text-ink">
            <span className="inline-flex min-h-11 items-center rounded-full border border-ink bg-ivory px-6 text-[0.8rem] font-medium uppercase tracking-[0.12em] transition-colors group-hover:bg-ink group-hover:text-paper">Skip</span>
            <Chevron />
          </button>
        )}
        {missing.length > 0 && <p role="alert" className="text-sm font-semibold text-alert">Answer all marked questions to continue.</p>}
      </div>

      <PermissionPrompt open={confirmSkip} title="Skipping photo?" points={SKIP_POINTS}
        subtitle="No worries!"
        allowLabel="Continue without photo" cancelLabel="Go back"
        onAllow={() => { setConfirmSkip(false); next(true) }} onCancel={() => setConfirmSkip(false)} />
    </main>
  )
}
