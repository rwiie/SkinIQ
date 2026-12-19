import { createContext, useContext } from 'react'

/** Show a top banner (BannerProvider in overlays.tsx): for news that must not block the screen. */
export const BannerContext = createContext<(text: string, tone?: 'note' | 'warn') => void>(() => {})
export const useBanner = () => useContext(BannerContext)
