import { MotionConfig, motion } from 'motion/react'
import { useEffect, useState } from 'react'
import { getQuestions } from './api'
import { Home } from './components/Home'
import { Results } from './components/Results'
import { Wizard } from './components/Wizard'
import { enter } from './components/motion'
import { BannerProvider } from './components/overlays'
import { QuestionsSkeleton } from './components/Skeleton'
import { Callout, Pill } from './components/ui'
import type { Answers, Questionnaire, Result } from './types'

type View = { name: 'home' } | { name: 'wizard' } | { name: 'results'; result: Result; photo: Blob | null; answers: Answers }

export default function App() {
  const [view, setView] = useState<View>({ name: 'home' })
  const [questionnaire, setQuestionnaire] = useState<Questionnaire | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)

  useEffect(() => {
    getQuestions().then(setQuestionnaire).catch((e: Error) => setLoadError(e.message))
  }, [])

  return (
    <MotionConfig reducedMotion="user">
    <BannerProvider>
    <div className="min-h-dvh">
      {view.name === 'home'
        ? <Home onStart={() => setView({ name: 'wizard' })} />
        : <header className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-8">
            <button type="button" onClick={() => setView({ name: 'home' })} aria-label="SkinIQ home"
              className="min-h-11 text-[0.85rem] font-medium tracking-[0.16em] sm:text-[1rem]">SKINIQ</button>
            <span className="text-[0.68rem] uppercase tracking-[0.16em] sm:text-[0.85rem]">Personalized Korean Skincare</span>
          </header>}
      {view.name === 'wizard' && (questionnaire
        ? <Wizard questionnaire={questionnaire} onExit={() => setView({ name: 'home' })}
            onDone={(result, photo, answers) => { setView({ name: 'results', result, photo, answers }); window.scrollTo({ top: 0 }) }} />
        : <main className="mx-auto max-w-3xl px-4 py-16 sm:px-8">
            {loadError
              ? <Callout tone="warn" title="The questions could not be loaded">
                  {loadError} Check that the SkinIQ server is running, then try again.
                  <div className="mt-3"><Pill tone="line" onClick={() => location.reload()}>Try again</Pill></div>
                </Callout>
              : <QuestionsSkeleton />}
          </main>)}
      {view.name === 'results' && (
        <motion.div key="results" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={enter(0.5)}>
          <Results result={view.result} photo={view.photo} answers={view.answers} questionnaire={questionnaire}
            onRestart={() => setView({ name: 'wizard' })} onHome={() => { setView({ name: 'home' }); window.scrollTo({ top: 0 }) }} />
        </motion.div>
      )}
    </div>
    </BannerProvider>
    </MotionConfig>
  )
}
