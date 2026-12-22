import type { Answers, Question } from '../types'

const NONE = new Set(['none'])

export function QuestionField({ q, answers, onChange, invalid }: {
  q: Question; answers: Answers; onChange: (id: string, value: string | string[]) => void; invalid: boolean
}) {
  const value = answers[q.id]
  const selected = new Set(Array.isArray(value) ? value : value ? [value] : [])

  function toggle(key: string) {
    if (!q.multi) return onChange(q.id, key)
    const next = new Set(selected)
    if (next.has(key)) next.delete(key)
    else if (NONE.has(key)) { next.clear(); next.add(key) }   // "None" clears the rest
    else { next.add(key); NONE.forEach((n) => next.delete(n)) }
    onChange(q.id, [...next])
  }

  const helpId = q.help ? `${q.id}-help` : undefined
  return (
    <fieldset className={q.number ? 'border-t border-line py-4' : 'pb-4'} aria-describedby={helpId} aria-invalid={invalid || undefined}>
      <legend className="float-left w-full">
        <span className="flex gap-4">
          <span className="tabular w-7 shrink-0 pt-px font-mono text-sm text-ink-soft">{q.number}</span>
          <span className="text-[0.95rem] font-medium leading-snug sm:text-base">
            {q.required ? <>
              {/* the asterisk stays on the same line as the question's last word, even on a narrow screen */}
              {q.text.slice(0, q.text.lastIndexOf(' ') + 1)}
              <span className="whitespace-nowrap">{q.text.slice(q.text.lastIndexOf(' ') + 1)}<span aria-hidden="true" className="text-alert">{'\u00a0'}*</span></span>
              <span className="sr-only"> (required)</span>
            </> : q.text}
            {q.multi && <>{' '}<span className="text-sm font-normal text-ink-soft">Choose all that apply.</span></>}
          </span>
        </span>
      </legend>
      <div className="clear-both flow-root pl-11">
        {q.help && <p id={helpId} className="mt-1 text-sm text-ink-soft">{q.help}</p>}
        <div className="mt-3 flex flex-wrap gap-2">
          {q.options.map((o) => {
            const on = selected.has(o.key)
            return (
              <label key={o.key}
                className={`relative cursor-pointer rounded-full border px-4 py-2 text-[0.9rem] transition-colors has-focus-visible:outline-2 has-focus-visible:outline-offset-3 has-focus-visible:outline-ink ${
                  on ? 'border-blush/75 bg-blush/75 text-ink' : 'border-ink/25 bg-card hover:border-cream hover:bg-cream/75'}`}>
                <input type={q.multi ? 'checkbox' : 'radio'} name={q.id} value={o.key} checked={on}
                  onChange={() => toggle(o.key)} className="sr-only" />
                {o.label}
              </label>
            )
          })}
        </div>
        {q.other_id && selected.has('other') && (
          <label className="mt-4 block max-w-md">
            <span className="text-sm text-ink-soft">Tell us which</span>
            <input type="text" maxLength={200} value={(answers[q.other_id] as string) ?? ''}
              onChange={(e) => onChange(q.other_id, e.target.value)}
              className="mt-1 w-full rounded-xl border border-ink/25 bg-card px-4 py-2.5 focus:border-ink focus:outline-none" />
          </label>
        )}
      </div>
    </fieldset>
  )
}
