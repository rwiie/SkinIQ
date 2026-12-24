import { MotionConfig, motion } from 'motion/react'
import { useEffect, useState } from 'react'
import { getQuestions } from './api'
import { Home, SECTIONS } from './components/Home'
import type { SectionId } from './components/HomeSections'
import { Results } from './components/Results'
import { Wizard } from './components/Wizard'
import { enter } from './components/motion'
import { BannerProvider } from './components/overlays'
import { QuestionsSkeleton } from './components/Skeleton'
import { SiteFooter, SiteHeader } from './components/SiteChrome'
import { Callout, Pill } from './components/ui'
import type { Answers, Questionnaire, Result } from './types'

type View = { name: 'home'; target?: SectionId } | { name: 'wizard' } | { name: 'results'; result: Result; photo: Blob | null; answers: Answers }

export default function App() {
  const [view, setView] = useState<View>({ name: 'home' })
  const [questionnaire, setQuestionnaire] = useState<Questionnaire | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)

  // From the questions or results: back to the top of the home page
  const goHome = () => { setView({ name: 'home' }); window.scrollTo({ top: 0 }) }

  useEffect(() => {
    getQuestions().then(setQuestionnaire).catch((e: Error) => setLoadError(e.message))
  }, [])

  return (
    <MotionConfig reducedMotion="user">
    <BannerProvider>
    <div className="min-h-dvh">
      {view.name === 'home'
        ? <Home onStart={() => setView({ name: 'wizard' })} target={view.target} />
        : <SiteHeader onHome={goHome} />}
      {view.name === 'wizard' && (questionnaire
        ? <Wizard questionnaire={questionnaire} onExit={() => setView({ name: 'home' })}
            onDone={(result, photo, answers) => { setView({ name: 'results', result, photo, answers }); window.scrollTo({ top: 0 }) }} />
        : <main className="mx-auto max-w-3xl px-4 py-16 sm:px-8">
            {loadError
              ? <Callout tone="warn" title="The questions could not be loaded">
                  {loadError} Check that the Skin Notes server is running, then try again.
                  <div className="mt-3"><Pill tone="line" onClick={() => location.reload()}>Try again</Pill></div>
                </Callout>
              : <QuestionsSkeleton />}
          </main>)}
      {view.name === 'results' && (
        <motion.div key="results" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={enter(0.5)}>
          <Results result={view.result} photo={view.photo} answers={view.answers} questionnaire={questionnaire}
            onRestart={() => setView({ name: 'wizard' })} onHome={() => { setView({ name: 'home' }); window.scrollTo({ top: 0 }) }} />
          <SiteFooter nav={SECTIONS.map((n) => ({ label: n.label, onClick: () => setView({ name: 'home', target: n.id }) }))} />
        </motion.div>
      )}
    </div>
    </BannerProvider>
    </MotionConfig>
  )
}
