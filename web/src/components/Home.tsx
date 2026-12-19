import { VelocityMarquee } from './Marquee'
import { Pill, Wordmark } from './ui'

// Ingredients SkinIQ's knowledge base looks for (data/knowledge/ingredient_functions.csv)
const actives = ['Niacinamide', 'Centella Asiatica', 'Hyaluronic Acid', 'Ceramides', 'Salicylic Acid', 'Panthenol',
  'Tranexamic Acid', 'Snail Secretion Filtrate', 'Beta-Glucan', 'Azelaic Acid', 'Propolis', 'Zinc Oxide', 'Green Tea', 'Adenosine']

const inputs = [
  {
    tile: 'bg-lilac',
    title: 'Your answers',
    text: 'Twelve short questions about how your skin behaves, your goals and the ingredients you avoid. They decide your skin type.',
  },
  {
    tile: 'bg-sage',
    title: 'An optional selfie',
    text: 'A photo model looks for six concerns: acne, blackheads, dark spots, redness, visible pores and fine lines. You can skip it.',
  },
  {
    tile: 'bg-mist',
    title: "Today's weather",
    text: 'UV, humidity and temperature where you are adjust the routine, for example a stronger sunscreen on a high-UV day.',
  },
]

export function Home({ onStart }: { onStart: () => void }) {
  return (
    <main className="mx-auto max-w-6xl px-4 pb-20 sm:px-8">
      <section className="pt-10 sm:pt-16">
        <h1 className="wordmark-rise font-display text-[clamp(5.5rem,22vw,17rem)] leading-[0.82] font-normal tracking-[-0.05em]">
          <Wordmark />
        </h1>
        <div className="mt-12 grid gap-8 border-t border-ink/80 pt-6 sm:mt-20 md:grid-cols-[1.3fr_1fr] md:gap-16">
          <p className="max-w-[34ch] font-display text-[clamp(1.6rem,3.2vw,2.4rem)] leading-[1.15]">
            A Korean skincare routine, morning and night, chosen for your skin and today's weather.
          </p>
          <div className="flex flex-col items-start gap-5 md:pt-2">
            <p className="max-w-[46ch] text-ink-soft">
              Every product comes with the reason it was picked: the ingredients that help you, and anything to be careful
              with. It takes about five minutes.
            </p>
            <Pill onClick={onStart} className="min-h-13 px-8 text-base">Start your analysis</Pill>
          </div>
        </div>
      </section>

      <div className="-mx-4 mt-20 sm:-mx-8 sm:mt-24">
        <VelocityMarquee items={actives} label="Some of the ingredients SkinIQ looks for" />
      </div>

      <section aria-labelledby="inputs" className="mt-16 sm:mt-20">
        <h2 id="inputs" className="mb-6 text-[1.75rem]">What SkinIQ looks at</h2>
        <ul className="grid gap-4 md:grid-cols-3">
          {inputs.map((i) => (
            <li key={i.title} className={`${i.tile} flex min-h-64 flex-col justify-between rounded-[28px] p-7`}>
              <h3 className="text-[1.9rem] leading-tight">{i.title}</h3>
              <p className="mt-8 max-w-[38ch] text-[0.98rem] leading-relaxed">{i.text}</p>
            </li>
          ))}
        </ul>
      </section>

      <p className="mt-16 max-w-[70ch] text-sm text-ink-soft">
        SkinIQ gives general skincare guidance from a Final Year Project prototype. It is not a medical diagnosis. See a
        dermatologist for persistent or severe skin problems.
      </p>
    </main>
  )
}
