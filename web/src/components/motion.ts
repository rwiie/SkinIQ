// Shared motion language: entrances 0.3-0.6 s, ease-out. Reduced motion is honored app-wide
// (<MotionConfig reducedMotion="user"> in App.tsx).
export const EASE_OUT = [0.16, 1, 0.3, 1] as const
export const enter = (duration = 0.4, delay = 0) => ({ duration, delay, ease: EASE_OUT })
export const spring = { type: 'spring', stiffness: 420, damping: 22, mass: 0.9 } as const
