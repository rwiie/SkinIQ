import { DayPartIcon } from './DayPartIcon'
import { useRef, useState, type ReactNode } from 'react'
import { downloadReport } from '../api'
import type { Answers, Questionnaire, Result } from '../types'
import { AnswersPanel } from './AnswersPanel'
import { FlipReveal } from './FlipReveal'
import { PermissionPrompt } from './overlays'
import { useBanner } from './banner'
import { RoutineCard } from './RoutineCard'
import { Callout, Pill } from './ui'
import { ResultWeather } from './WeatherCards'
import { coordinatesLabel } from '../coordinates'

const pointIcon = (d: ReactNode) => (
  <svg viewBox="0 0 24 24" className="size-5" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">{d}</svg>
)
const RESTART_POINTS = [
  { icon: pointIcon(<><path d="M4.5 7h15M9.5 7V5a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1v2M6.5 7l.8 11.2a2 2 0 0 0 2 1.8h5.4a2 2 0 0 0 2-1.8L17.5 7" /><path d="M10.5 11v5M13.5 11v5" /></>),
    text: 'Your current results will be cleared.' },
  { icon: pointIcon(<><path d="M12 4v11M7.5 10.5 12 15l4.5-4.5" /><path d="M5 19.5h14" /></>),
    text: 'Download the PDF report first if you want to keep them.' },
]

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

export function Results({ result, photo, answers, questionnaire, onRestart, onHome }: {
  result: Result; photo: Blob | null; answers: Answers; questionnaire: Questionnaire | null
  onRestart: () => void; onHome: () => void
}) {
  const a = result.skin_analysis
  // the first sentence explains the type from the answers; the rest says what the type means, shown after the reasons
  const split = a.skin_type_text.indexOf('. ')
  const typeFromAnswers = split < 0 ? a.skin_type_text : a.skin_type_text.slice(0, split + 1)
  const typeMeaning = split < 0 ? '' : a.skin_type_text.slice(split + 2)
  const env = result.usce?.environment ?? null
  const [part, setPart] = useState<'morning' | 'evening'>('morning')
  const [pdf, setPdf] = useState<'idle' | 'busy'>('idle')
  // the confirmation before leaving the results; `leave` stays set while it closes so its text doesn't change
  const [leave, setLeave] = useState<'restart' | 'home'>('restart')
  const [confirm, setConfirm] = useState(false)
  const ask = (to: 'restart' | 'home') => { setLeave(to); setConfirm(true) }
  const pdfButton = useRef<HTMLButtonElement>(null)
  const actions = useRef<HTMLDivElement>(null)
  // "Keep my results" leads to the PDF download, which the pop-up suggests: the page scrolls so the line above the
  // buttons sits near the top of the screen (its scroll-mt), with the end of the routine just above it
  const keep = () => {
    setConfirm(false)
    if (leave !== 'home') return   // "Start a new analysis" is already beside it
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    setTimeout(() => {   // after the pop-up has handed focus back
      pdfButton.current?.focus({ preventScroll: true })
      actions.current?.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' })
    }, 0)
  }
  const [showAnswers, setShowAnswers] = useState(false)
  const banner = useBanner()
  const steps = result.routine[part]

  async function getPdf() {
    setPdf('busy')
    try { await downloadReport(result, photo, answers) } catch (e) { banner(`The PDF could not be made: ${(e as Error).message}`, 'warn') }
    setPdf('idle')
  }

  return (
    <main className="mx-auto max-w-6xl px-4 pb-20 sm:px-8">
      {result.demo && (
        <div className="mt-6"><Callout tone="note" title="Preview result">
          This preview has no server. Your skin type comes from your own answers. The concerns, weather, advice and routine
          come from the closest sample profile, {result.demo.id} ({result.demo.title}), which Skin Notes computed from that
          profile's answers and weather, without a photo. The full app builds all of it from your own answers, photo and weather.
        </Callout></div>
      )}
      <div className="mt-6 flex flex-wrap items-center gap-3">
        <Pill tone="line" className="pl-4" onClick={() => ask('home')}>
          <svg viewBox="0 0 24 24" className="size-4" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d="M14.5 6 8.5 12l6 6" /></svg>
          Back to main page
        </Pill>
        {questionnaire && <Pill tone="line" onClick={() => setShowAnswers(true)}>View my responses</Pill>}
      </div>
      <section aria-labelledby="type-h" className="grid gap-5 border-b border-ink/80 pb-10 pt-6 md:grid-cols-[auto_1fr] md:gap-8">
        <div className="self-start justify-self-stretch md:justify-self-start">{/* phones: full width */}<FlipReveal>
          <p className="text-ink">Your skin type</p>
          <h1 id="type-h" className="mt-1 text-ink text-[clamp(2.4rem,5.5vw,4rem)] leading-[0.95] tracking-[-0.03em]">
            {/* as wide as the longest type ("Combination"), so every type gets the same card */}
            <span className="grid">
              <span className="col-start-1 row-start-1">{cap(a.skin_type)}</span>
              <span aria-hidden="true" className="invisible col-start-1 row-start-1">Combination</span>
            </span>
          </h1>
          {a.sensitive && <p className="mt-4 inline-block rounded-full bg-clay px-4 py-1.5 text-sm text-warn">Sensitive skin</p>}
        </FlipReveal></div>
        <div className="md:pt-6">
          <p className="max-w-[60ch] text-justify">{typeFromAnswers}</p>
          {a.skin_type_reasons.length > 0 && (
            <ul className="mt-4 space-y-1 text-sm text-ink-soft">{a.skin_type_reasons.map((r) => <li key={r}>{r}</li>)}</ul>
          )}
          {typeMeaning && <p className="mt-4 max-w-[60ch] text-justify">{typeMeaning}</p>}
        </div>
      </section>

      {result.notes.length > 0 && (
        <div className="mt-8 space-y-3">{result.notes.map((n) => <Callout key={n} tone="note">{n}</Callout>)}</div>
      )}

      <section aria-labelledby="concern-h" className="mt-12">
        <h2 id="concern-h" className="text-[2rem]">Skin concerns</h2>
        {a.concerns.length === 0
          ? <p className="mt-3 max-w-[65ch]">{a.no_concerns_text}</p>
          : <ul className="mt-4 divide-y divide-line border-b border-line">
              {a.concerns.map((c) => (
                <li key={c.concern} className="flex flex-wrap items-center gap-x-4 gap-y-1.5 py-3.5">
                  <span className={`w-24 shrink-0 rounded-full px-3 py-1 text-center text-xs font-medium ${c.status === 'detected' ? 'bg-blush' : 'bg-mist'}`}>
                    {c.status === 'detected' ? 'Detected' : 'Possible'}
                  </span>
                  <h3 className="font-sans text-[1.05rem] font-semibold leading-snug tracking-normal">{cap(c.label)}</h3>
                  <p className="text-[0.95rem] text-ink-soft">{c.basis ?? c.text}</p>
                </li>
              ))}
            </ul>}
      </section>

      <section aria-labelledby="weather-h" className="mt-12">
        <h2 id="weather-h" className="text-[2rem]">Today's weather</h2>
        <div className="mt-4">
          {env ? <ResultWeather env={env} location={a.location} /> : <p>{a.environment_text}</p>}
        </div>
      </section>

      <section aria-labelledby="advice-h" className="mt-12">
        <h2 id="advice-h" className="text-[2rem]">Advice for you</h2>
        <ol className="mt-4 divide-y divide-line border-y border-line">
          {result.advice.map((t, i) => (
            <li key={t} className="flex gap-4 py-3">
              <span className="tabular w-7 shrink-0 font-mono text-sm text-ink-soft">{String(i + 1).padStart(2, '0')}</span>
              <span>{t}</span>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="routine-h" className="mt-14">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <h2 id="routine-h" className="text-[clamp(2.4rem,6vw,4rem)] leading-none">Your routine</h2>
          <div role="tablist" aria-label="Routine" className="inline-flex rounded-full border border-ink/30 p-1">
            {(['morning', 'evening'] as const).map((k) => (
              <button key={k} role="tab" type="button" aria-selected={part === k} aria-controls="routine-panel"
                onClick={() => setPart(k)}
                className={`inline-flex min-h-10 items-center gap-1.5 rounded-full px-5 text-[0.95rem] transition-colors ${part === k ? 'bg-ink text-paper' : 'hover:bg-ink/5'}`}>
                <DayPartIcon part={k} />{k === 'morning' ? 'AM' : 'PM'} <span className="tabular font-mono text-xs opacity-70">{result.routine[k].length}</span>
              </button>
            ))}
          </div>
        </div>
        <p className="mt-3 text-ink-soft">Use the steps in this order.</p>
        <div id="routine-panel" role="tabpanel" className="mt-6 grid items-start gap-4 sm:grid-cols-2 lg:grid-cols-3 lg:items-stretch">
          {steps.map((s, i) => (
            <RoutineCard key={`${part}-${s.step}`} s={s} index={i} part={part} sourceName={result.photo_source_name} />
          ))}
        </div>
      </section>

      {result.routine.conflicts.length > 0 && (
        <section aria-labelledby="conf-h" className="mt-12">
          <h2 id="conf-h" className="text-[1.8rem]">Products to keep apart</h2>
          <ul className="mt-4 space-y-3">
            {result.routine.conflicts.map((c) => (
              <li key={c.products.join('|')}>
                <Callout tone="warn" title={c.reason}>{c.advice} ({c.products.join(' + ')})</Callout>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div ref={actions} className="mt-14 flex scroll-mt-18 flex-wrap items-center gap-3 border-t border-ink/80 pt-8">
        <Pill ref={pdfButton} tone="line" onClick={getPdf} disabled={pdf === 'busy'}>{pdf === 'busy' ? 'Preparing your PDF…' : 'Download PDF report'}</Pill>
        <Pill tone="line" onClick={() => ask('restart')}>Start a new analysis</Pill>
      </div>

      {questionnaire && <AnswersPanel open={showAnswers} onClose={() => setShowAnswers(false)} questionnaire={questionnaire}
        answers={answers} photo={a.photo_used ? photo : null} place={a.location?.place ?? null}
        coordinates={a.location?.latitude != null && a.location?.longitude != null ? coordinatesLabel(a.location.latitude, a.location.longitude) : null} />}
      <PermissionPrompt open={confirm} title={leave === 'home' ? 'Go back to the main page?' : 'Start a new analysis?'}
        points={RESTART_POINTS} allowLabel={leave === 'home' ? 'Go to main page' : 'Start again'} cancelLabel="Keep my results"
        onAllow={() => { setConfirm(false); if (leave === 'home') onHome(); else onRestart() }}
        onCancel={keep} />
    </main>
  )
}
