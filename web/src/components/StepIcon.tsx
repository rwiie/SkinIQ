// Small line drawings of the container each routine step usually comes in (original art).
const S = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.6, strokeLinejoin: 'round', strokeLinecap: 'round' } as const
const F = 'var(--color-ink-soft)'   // Deep Taupe bottles

export function StepIcon({ step, className = 'h-10 w-10' }: { step: string; className?: string }) {
  return (
    <svg viewBox="0 0 48 48" aria-hidden="true" focusable="false" className={className}>
      {shapes[step] ?? shapes.essence}
    </svg>
  )
}

const shapes: Record<string, React.ReactNode> = {
  // pump bottle with oil
  first_cleanser: <>
    <path d="M17 19h14l2 4v18a3 3 0 0 1-3 3H18a3 3 0 0 1-3-3V23z" {...S} fill={F} />
    <path d="M21 19v-4h6v4M24 15V9h8M32 9v3" {...S} /><path d="M18 30h12" {...S} />
  </>,
  // foam pump
  cleanser: <>
    <rect x="15" y="18" width="18" height="26" rx="4" {...S} fill={F} />
    <path d="M21 18v-4h6v4M24 14V8h7v3" {...S} /><circle cx="20" cy="27" r="1.4" {...S} /><circle cx="25" cy="31" r="1" {...S} />
  </>,
  // tube with flip cap
  exfoliator: <>
    <path d="M16 6h16l-2 28H18z" {...S} fill={F} /><rect x="18" y="34" width="12" height="8" rx="2" {...S} />
    <path d="M20 14h8" {...S} />
  </>,
  // tall bottle, screw cap
  toner: <>
    <rect x="20" y="4" width="8" height="8" rx="1.5" {...S} />
    <path d="M18 14c0-1 1-2 2-2h8c1 0 2 1 2 2v28a2 2 0 0 1-2 2h-8a2 2 0 0 1-2-2z" {...S} fill={F} />
    <path d="M18 24h12" {...S} />
  </>,
  // round bottle
  essence: <>
    <rect x="21" y="6" width="6" height="9" rx="1.5" {...S} />
    <path d="M19 15h10c4 3 6 7 6 12v13a4 4 0 0 1-4 4H17a4 4 0 0 1-4-4V27c0-5 2-9 6-12z" {...S} fill={F} />
  </>,
  // dropper
  treatment: <>
    <path d="M22 4h4a2 2 0 0 1 2 2v8h-8V6a2 2 0 0 1 2-2z" {...S} />
    <path d="M18 18h12a3 3 0 0 1 3 3v19a4 4 0 0 1-4 4H19a4 4 0 0 1-4-4V21a3 3 0 0 1 3-3z" {...S} fill={F} />
    <path d="M20 14h8v4h-8zM24 22v8" {...S} /><path d="M24 30c-1.2 1.8-1.2 3 0 3.6 1.2-.6 1.2-1.8 0-3.6z" {...S} />
  </>,
  // sheet mask
  sheet_mask: <>
    <path d="M24 6c8 0 13 6 13 15 0 11-6 21-13 21S11 32 11 21c0-9 5-15 13-15z" {...S} fill={F} />
    <path d="M17 20h5M26 20h5M21 33c2 1.5 4 1.5 6 0M24 24v4" {...S} />
  </>,
  // under-eye patch
  eye_mask: <>
    <path d="M8 22c5 10 13 12 16 12s11-2 16-12c-6 4-11 5-16 5S14 26 8 22z" {...S} fill={F} />
  </>,
  // jar
  moisturizer: <>
    <rect x="10" y="14" width="28" height="8" rx="3" {...S} />
    <path d="M11 22h26v16a4 4 0 0 1-4 4H15a4 4 0 0 1-4-4z" {...S} fill={F} />
    <path d="M17 30h14" {...S} />
  </>,
  // tube, cap down
  sunscreen: <>
    <path d="M14 6h20l-3 28H17z" {...S} fill={F} /><rect x="18" y="34" width="12" height="9" rx="2" {...S} />
    <circle cx="24" cy="18" r="4" {...S} /><path d="M24 10.5v2M24 23.5v2M16.5 18h2M29.5 18h2" {...S} />
  </>,
  // jar with a moon
  sleeping_mask: <>
    <rect x="10" y="14" width="28" height="8" rx="3" {...S} />
    <path d="M11 22h26v16a4 4 0 0 1-4 4H15a4 4 0 0 1-4-4z" {...S} fill={F} />
    <path d="M27 27a5 5 0 1 0 3 7 4 4 0 0 1-3-7z" {...S} />
  </>,
}
