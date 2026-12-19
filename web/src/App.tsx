import { MotionConfig, motion } from 'motion/react'
import { useEffect, useState } from 'react'
import { getQuestions } from './api'
import { Home, HomeHero } from './components/Home'
import { Results } from './components/Results'
import { Wizard } from './components/Wizard'
import { enter } from './components/motion'
import { BannerProvider } from './components/overlays'
import { QuestionsSkeleton } from './components/Skeleton'
import { Callout, Pill, Wordmark } from './components/ui'
import type { Questionnaire, Result } from './types'

type View = { name: 'home' } | { name: 'wizard' } | { name: 'results'; result: Result; photo: Blob | null }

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
      <div className={view.name === 'home' ? 'sheen bg-glaucous' : ''}>
        <header className="mx-auto flex max-w-6xl items-center justify-between px-4 py-5 sm:px-8">
          <button type="button" onClick={() => setView({ name: 'home' })} aria-label="SkinIQ home"
            className={`text-[1.7rem] leading-none ${view.name === 'home' ? 'invisible' : ''}`}>
            <Wordmark />
          </button>
          <span className={`text-sm ${view.name === 'home' ? 'text-ink' : 'text-ink-soft'}`}>Personalized Korean skincare</span>
        </header>
        {view.name === 'home' && <HomeHero onStart={() => setView({ name: 'wizard' })} />}
      </div>

      {view.name === 'home' && <Home />}
      {view.name === 'wizard' && (questionnaire
        ? <Wizard questionnaire={questionnaire} onExit={() => setView({ name: 'home' })}
            onDone={(result, photo) => { setView({ name: 'results', result, photo }); window.scrollTo({ top: 0 }) }} />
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
          <Results result={view.result} photo={view.photo} onRestart={() => setView({ name: 'wizard' })} />
        </motion.div>
      )}
    </div>
    </BannerProvider>
    </MotionConfig>
  )
}
