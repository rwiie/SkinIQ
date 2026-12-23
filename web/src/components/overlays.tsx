import { AnimatePresence, motion, useDragControls } from 'motion/react'
import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { BannerContext } from './banner'
import { enter, EASE_OUT, spring } from './motion'
import { Pill } from './ui'

/** Open dialogs, newest last: only the top one answers Escape and Tab, so a photo opened from a panel closes
 *  on its own and leaves the panel open. */
const openModals: object[] = []

/** Focus the dialog, keep Tab inside it, close on Escape and give focus back when it closes. */
function useModal(open: boolean, onClose: () => void) {
  const ref = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  useEffect(() => { close.current = onClose })
  useEffect(() => {
    if (!open) return
    const before = document.activeElement as HTMLElement | null
    const node = ref.current
    const focusables = () => [...(node?.querySelectorAll<HTMLElement>('button, [href], input, [tabindex]:not([tabindex="-1"])') ?? [])]
    requestAnimationFrame(() => focusables()[0]?.focus())
    const token = {}
    openModals.push(token)
    const onKey = (e: KeyboardEvent) => {
      if (openModals[openModals.length - 1] !== token) return
      if (e.key === 'Escape') { e.preventDefault(); close.current() }
      if (e.key !== 'Tab') return
      const f = focusables()
      if (!f.length) return
      if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f[f.length - 1].focus() }
      else if (!e.shiftKey && document.activeElement === f[f.length - 1]) { e.preventDefault(); f[0].focus() }
    }
    document.addEventListener('keydown', onKey)
    const overflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      openModals.splice(openModals.indexOf(token), 1)
      document.removeEventListener('keydown', onKey)
      document.body.style.overflow = overflow
      before?.focus?.({ preventScroll: true })
    }
  }, [open])
  return ref
}

const Backdrop = ({ onClick, blur = false }: { onClick: () => void; blur?: boolean }) => (
  <motion.div aria-hidden="true" onClick={onClick} className="fixed inset-0 z-40 bg-ink/35"
    initial={blur ? { opacity: 0, backdropFilter: 'blur(0px)' } : { opacity: 0 }}
    animate={blur ? { opacity: 1, backdropFilter: 'blur(8px)' } : { opacity: 1 }}
    exit={{ opacity: 0 }} transition={enter(0.35)} />
)

interface ConfirmProps {
  open: boolean; title: string; children: ReactNode
  confirmLabel: string; cancelLabel: string; onConfirm: () => void; onCancel: () => void
}

/** Calm confirmation: scale and fade in the middle of the screen. */
export function ConfirmDialog({ open, title, hideTitle = false, children, confirmLabel, cancelLabel, onConfirm, onCancel }: ConfirmProps & { hideTitle?: boolean }) {
  const ref = useModal(open, onCancel)
  const id = useId()
  return (
    <AnimatePresence>
      {open && <>
        <Backdrop onClick={onCancel} />
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center p-4">
          <motion.div ref={ref} role="dialog" aria-modal="true" aria-labelledby={id}
            className="pointer-events-auto w-full max-w-md rounded-[26px] bg-card p-7 shadow-[0_24px_60px_-20px_rgb(47_49_34/0.45)]"
            initial={{ opacity: 0, scale: 0.94 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.97 }}
            transition={enter(0.32)}>
            <h2 id={id} className={hideTitle ? 'sr-only' : 'text-[1.7rem] leading-tight'}>{title}</h2>
            <div className={hideTitle ? 'text-[1.05rem]' : 'mt-3 text-ink-soft'}>{children}</div>
            <div className="mt-6 flex flex-wrap gap-3">
              <Pill onClick={onConfirm}>{confirmLabel}</Pill>
              <Pill tone="line" onClick={onCancel}>{cancelLabel}</Pill>
            </div>
          </motion.div>
        </div>
      </>}
    </AnimatePresence>
  )
}

/** A longer read with its own close button: a tall sheet from the bottom on phones, a centered card on larger
    screens. The body scrolls; the title and the close button stay put. */
export function Panel({ open, title, subtitle, onClose, children }: { open: boolean; title: string; subtitle?: ReactNode; onClose: () => void; children: ReactNode }) {
  const ref = useModal(open, onClose)
  const id = useId()
  return (
    <AnimatePresence>
      {open && <>
        <Backdrop blur onClick={onClose} />
        <div className="pointer-events-none fixed inset-0 z-50 flex items-end justify-center sm:items-center sm:p-6">
          <motion.div ref={ref} role="dialog" aria-modal="true" aria-labelledby={id}
            className="pointer-events-auto flex max-h-[88svh] w-full flex-col rounded-t-[28px] bg-card shadow-[0_24px_60px_-20px_rgb(47_49_34/0.45)] sm:max-h-[85svh] sm:max-w-2xl sm:rounded-[28px]"
            initial={{ opacity: 0, y: 40 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 30 }} transition={enter(0.42)}>
            <div className="flex items-start gap-4 border-b border-ink/10 px-6 pt-6 pb-4 sm:px-8 sm:pt-7">
              <div className="min-w-0 flex-1">
                <h2 id={id} className="text-[1.6rem] leading-tight sm:text-[1.9rem]">{title}</h2>
                {subtitle && <p className="mt-1 text-sm text-ink-soft">{subtitle}</p>}
              </div>
              <button type="button" onClick={onClose} aria-label="Close"
                className="-mt-1 -mr-2 grid size-11 shrink-0 place-items-center rounded-full text-ink-soft hover:bg-ink/5 hover:text-ink">
                <svg viewBox="0 0 24 24" className="size-5" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M6 6l12 12M18 6 6 18" /></svg>
              </button>
            </div>
            <div className="overflow-y-auto overscroll-contain px-6 pt-2 pb-[max(1.5rem,env(safe-area-inset-bottom))] sm:px-8 sm:pb-8">{children}</div>
          </motion.div>
        </div>
      </>}
    </AnimatePresence>
  )
}

/** Thumb-friendly actions on phones: slides up from the bottom; drag down or tap outside to close. */
export function BottomSheet({ open, title, onClose, children }: { open: boolean; title: string; onClose: () => void; children: ReactNode }) {
  const ref = useModal(open, onClose)
  const id = useId()
  const drag = useDragControls()
  return (
    <AnimatePresence>
      {open && <>
        <Backdrop onClick={onClose} />
        <motion.div ref={ref} role="dialog" aria-modal="true" aria-labelledby={id}
          className="fixed inset-x-0 bottom-0 z-50 rounded-t-[28px] bg-card px-5 pt-3 shadow-[0_-12px_40px_-16px_rgb(47_49_34/0.4)]"
          style={{ paddingBottom: 'max(1.5rem, env(safe-area-inset-bottom))' }}
          initial={{ y: '100%' }} animate={{ y: 0 }} exit={{ y: '100%' }} transition={enter(0.42)}
          drag="y" dragControls={drag} dragListener={false} dragConstraints={{ top: 0, bottom: 0 }} dragElastic={{ top: 0, bottom: 0.6 }}
          onDragEnd={(_, info) => { if (info.offset.y > 80 || info.velocity.y > 500) onClose() }}>
          <div onPointerDown={(e) => drag.start(e)} className="mx-auto mb-3 flex h-6 w-24 cursor-grab touch-none items-center justify-center" aria-hidden="true">
            <span className="h-1.5 w-12 rounded-full bg-ink/20" />
          </div>
          <h2 id={id} className="text-[1.5rem]">{title}</h2>
          <div className="mt-4 flex flex-col gap-3">{children}</div>
        </motion.div>
      </>}
    </AnimatePresence>
  )
}

/** Explains a browser permission before the browser asks; blurs the page in to focus the choice. */
export interface PermissionPoint { icon: ReactNode; text: string }

/** A narrow card that explains a browser permission before the browser asks: optional points, each with an
    icon, then a full-width peach Continue and a quiet Not now. */
export function PermissionPrompt({ open, title, subtitle, children, points, allowLabel, cancelLabel = 'Not now', onAllow, onCancel }: Omit<ConfirmProps, 'confirmLabel' | 'cancelLabel' | 'onConfirm' | 'children'> & { subtitle?: string; children?: ReactNode; points?: PermissionPoint[]; allowLabel: string; cancelLabel?: string; onAllow: () => void }) {
  const ref = useModal(open, onCancel)
  const id = useId()
  return (
    <AnimatePresence>
      {open && <>
        <Backdrop blur onClick={onCancel} />
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center p-4">
          <motion.div ref={ref} role="dialog" aria-modal="true" aria-labelledby={id}
            className="pointer-events-auto w-full max-w-[21rem] rounded-[26px] bg-card p-6 shadow-[0_24px_60px_-20px_rgb(47_49_34/0.45)]"
            initial={{ opacity: 0, filter: 'blur(10px)', y: 8 }} animate={{ opacity: 1, filter: 'blur(0px)', y: 0 }}
            exit={{ opacity: 0, filter: 'blur(6px)' }} transition={enter(0.5)}>
            <h2 id={id} className="text-center text-[1.35rem] leading-tight">{title}</h2>
            {subtitle && <p className="mt-2 text-center text-[0.9rem] leading-snug text-ink-soft">{subtitle}</p>}
            {points && (
              <ul className="mt-4 space-y-3.5 text-[0.95rem] leading-snug text-ink-soft">
                {points.map((p) => (
                  <li key={p.text} className="flex gap-3"><span className="mt-px shrink-0 text-olive">{p.icon}</span>{p.text}</li>
                ))}
              </ul>
            )}
            {children && <div className="mt-3 text-ink-soft">{children}</div>}
            <div className="mt-6 flex flex-col gap-1">
              <Pill className="min-h-12! w-full bg-blush! text-ink! hover:bg-blush/80!" onClick={onAllow}>{allowLabel}</Pill>
              <Pill tone="quiet" className="min-h-11 w-full no-underline!" onClick={onCancel}>{cancelLabel}</Pill>
            </div>
          </motion.div>
        </div>
      </>}
    </AnimatePresence>
  )
}

// ---- top banner: news that must not block the screen ------------------------------------------

type Banner = { id: number; text: string; tone: 'note' | 'warn' }

export function BannerProvider({ children }: { children: ReactNode }) {
  const [banner, setBanner] = useState<Banner | null>(null)
  const show = useCallback((text: string, tone: Banner['tone'] = 'note') => setBanner({ id: Date.now(), text, tone }), [])
  useEffect(() => {
    if (!banner) return
    const t = setTimeout(() => setBanner(null), 5500)
    return () => clearTimeout(t)
  }, [banner])
  return (
    <BannerContext.Provider value={show}>
      {children}
      <div className="pointer-events-none fixed inset-x-0 top-0 z-[60] flex justify-center px-4"
        style={{ paddingTop: 'max(0.75rem, env(safe-area-inset-top))' }} role="status" aria-live="polite">
        <AnimatePresence>
          {banner && (
            <motion.div key={banner.id} initial={{ y: -80, opacity: 0 }} animate={{ y: 0, opacity: 1 }} exit={{ y: -80, opacity: 0 }}
              transition={enter(0.4)}
              className={`pointer-events-auto flex max-w-xl items-center gap-4 rounded-full py-2.5 pl-5 pr-2 text-[0.95rem] shadow-[0_12px_30px_-14px_rgb(47_49_34/0.5)] ${
                banner.tone === 'warn' ? 'bg-clay text-warn' : 'bg-ink text-paper'}`}>
              <span>{banner.text}</span>
              <button type="button" onClick={() => setBanner(null)} aria-label="Dismiss"
                className="flex size-9 shrink-0 items-center justify-center rounded-full hover:bg-white/10">
                <svg viewBox="0 0 16 16" className="size-3.5" aria-hidden="true"><path d="M3 3l10 10M13 3L3 13" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
              </button>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </BannerContext.Provider>
  )
}

/** Success state: springs in with a small overshoot. */
export function SpringPop({ children }: { children: ReactNode }) {
  return (
    <motion.div initial={{ opacity: 0, scale: 0.6 }} animate={{ opacity: 1, scale: 1 }} transition={spring}
      style={{ transformOrigin: 'left center' }}>
      {children}
    </motion.div>
  )
}

/** A tapped photo zooms up from where it sits (shared layout) and back down when closed. */
/** A photo that grows into a dialog when pressed. `visual` replaces the <img> (e.g. a sprite-sheet tile). */
/** `blend` multiplies the photo onto the tile color, hiding a white background but also tinting the product;
 *  routine photos come with their background already removed, so they show their true colors (blend off). */
/** `cover` fills the thumbnail (cropping); the enlarged photo always shows the whole picture. `xClose` puts an
 *  X button in the corner instead of the Close button below. */
export function ZoomImage({ src, alt, caption, className, children, visual, blend = true, cover = false, xClose = false }: { src?: string; alt: string; caption?: ReactNode; className?: string; children?: ReactNode; visual?: ReactNode; blend?: boolean; cover?: boolean; xClose?: boolean }) {
  const [open, setOpen] = useState(false)
  const layoutId = useId()
  const ref = useModal(open, () => setOpen(false))
  return (
    <>
      <button type="button" onClick={() => setOpen(true)} aria-label={`Enlarge photo: ${alt}`} className={className}>
        {visual
          ? <motion.div layoutId={layoutId} transition={enter(0.45)} className="h-full w-full">{visual}</motion.div>
          : <motion.img layoutId={layoutId} src={src} alt="" transition={enter(0.45)}
              className={`h-full w-full ${cover ? 'rounded-[inherit] object-cover' : 'object-contain'} ${blend ? 'mix-blend-multiply' : ''}`} />}
        {children}
      </button>
      {/* drawn on <body>, above any open panel (z-60), so it covers the page even when the photo sits inside one */}
      {createPortal(<div className="relative z-[60]"><AnimatePresence>
        {open && <>
          {/* with the X button, only the X or Esc closes it: a tap beside the photo does nothing */}
          <Backdrop onClick={() => { if (!xClose) setOpen(false) }} />
          <motion.div layoutRoot className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center p-6">
            <div ref={ref} role="dialog" aria-modal="true" aria-label={alt}
              className="pointer-events-auto relative flex w-full max-w-lg flex-col items-center">
              <motion.div className={xClose ? 'relative' : 'relative w-full rounded-[28px] bg-card p-8'}
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.3, ease: EASE_OUT }}>
                {visual
                  ? <motion.div layoutId={layoutId} transition={enter(0.45)} role="img" aria-label={alt}
                      className="mx-auto aspect-square w-full max-w-sm">{visual}</motion.div>
                  : <motion.img layoutId={layoutId} src={src} alt={alt} transition={enter(0.45)}
                      className={xClose
                        // no card: the photo alone at its own shape, as large as the screen allows
                        ? 'block max-h-[82vh] w-auto max-w-full rounded-2xl object-contain shadow-[0_24px_60px_rgba(47,49,34,0.35)]'
                        : `mx-auto aspect-square w-full max-w-sm object-contain ${blend ? 'mix-blend-multiply' : ''}`} />}
                {caption && <div className="mt-4 text-center">{caption}</div>}
                {xClose && (
                  <button type="button" onClick={() => setOpen(false)} aria-label="Close"
                    className="absolute top-3 right-3 grid size-11 place-items-center rounded-full bg-card/90 text-ink shadow-sm backdrop-blur-sm hover:bg-card">
                    <svg viewBox="0 0 24 24" className="size-5" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round"><path d="M6 6l12 12M18 6 6 18" /></svg>
                  </button>
                )}
              </motion.div>
              {!xClose && (
                <button type="button" onClick={() => setOpen(false)}
                  className="mt-4 min-h-11 rounded-full bg-card px-6 text-[0.95rem] font-medium">Close</button>
              )}
            </div>
          </motion.div>
        </>}
      </AnimatePresence></div>, document.body)}
    </>
  )
}
