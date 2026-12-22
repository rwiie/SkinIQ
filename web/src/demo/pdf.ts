// PDF report for the static preview, made in the browser. The full app builds the report on the
// server (skiniq/report.py, ReportLab); the preview has no server, so this file draws the same pages,
// with the same fonts, icons and layout, with jsPDF.
import { jsPDF } from 'jspdf'
import type { Answers, Questionnaire, Result, RoutineStep } from '../types'
import { coordinatesLabel } from '../coordinates'
import displayFont from '../../../skiniq/assets/fonts/BodoniModa-Medium.ttf?inline'
import sansFont from '../../../skiniq/assets/fonts/HankenGrotesk-Regular.ttf?inline'
import boldFont from '../../../skiniq/assets/fonts/HankenGrotesk-SemiBold.ttf?inline'
import monoFont from '../../../skiniq/assets/fonts/IBMPlexMono-Regular.ttf?inline'
import iconTemperature from '../../../skiniq/assets/icons/temperature.png?inline'
import iconHumidity from '../../../skiniq/assets/icons/humidity.png?inline'
import iconUv from '../../../skiniq/assets/icons/uv.png?inline'
import iconPeak from '../../../skiniq/assets/icons/peak.png?inline'
import iconLocation from '../../../skiniq/assets/icons/location.png?inline'
import iconMorning from '../../../skiniq/assets/icons/morning.png?inline'
import iconEvening from '../../../skiniq/assets/icons/evening.png?inline'

// Palette: the web app's design tokens (web/src/index.css @theme), as in report.py
const INK = '#2F3122', INK_SOFT = '#55573F', OLIVE = '#6B6D43', LINE = '#E3D5C2', CARD = '#FDF9F3'
const PINE = '#36574C', WARN = '#9A4530', BLUSH = '#E1B8A2', DRIED_SAGE = '#D6CE93', CLAY_BG = '#F5DCD2'
/** The color mixed with white (amount 0..1 of the color), as report.py's _tint. */
function tint(hex: string, amount: number) {
  const v = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))
  return '#' + v.map((c) => Math.round(255 * (1 - amount) + amount * c).toString(16).padStart(2, '0')).join('')
}
const NOTE_BG = tint('#F2DEC7', 0.6)
const PHOTO_TINTS = [tint('#E1B8A2', 0.55), tint('#F2DEC7', 0.8), tint('#99B4AA', 0.55)]
const CARD_BORDER = tint('#2F3122', 0.15), TILE_BORDER = tint('#2F3122', 0.1), DIVIDER = tint('#2F3122', 0.1)
const SAGE_CHIP = tint('#99B4AA', 0.4)

const PT = 25.4 / 72   // mm per point
const PAGE_W = 210, PAGE_H = 297
const LEFT = 18 + 6 * PT, WIDTH = PAGE_W - 36 - 12 * PT   // the frame's 6 pt padding, as report.py
const TOP = 24 + 6 * PT, BOTTOM = PAGE_H - 20 - 6 * PT

const REPLACE: Record<string, string> = { 'α': 'alpha', 'β': 'beta', 'γ': 'gamma', 'Ⅲ': 'III', 'Ⅱ': 'II', 'Ⅰ': 'I',
  '≥': '>=', '≤': '<=', '→': '->' }
const clean = (text: unknown) => [...String(text ?? '')].map((ch) => REPLACE[ch] ?? ch)
  .filter((ch) => ch.charCodeAt(0) < 0x0250 || '–—‘’“”…•°·™€'.includes(ch)).join('')
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

type Font = 'display' | 'sans' | 'bold' | 'mono'
interface Style { font: Font; size: number; leading: number; color?: string; align?: 'left' | 'center' | 'right' }
const S = {
  body: { font: 'sans', size: 9.5, leading: 14 },
  soft: { font: 'sans', size: 9.5, leading: 14, color: INK_SOFT },
  small: { font: 'sans', size: 8.5, leading: 12, color: INK_SOFT },
  tiny: { font: 'sans', size: 7.5, leading: 10, color: INK_SOFT },
  tinyBold: { font: 'bold', size: 7.5, leading: 10, color: INK_SOFT },
  title: { font: 'display', size: 36, leading: 40 },
  h2: { font: 'display', size: 20, leading: 24 },
  h3: { font: 'display', size: 15, leading: 19 },
  label: { font: 'mono', size: 7.5, leading: 10, color: INK_SOFT },
  strong: { font: 'bold', size: 9.5, leading: 14 },
} satisfies Record<string, Style>

/** Something laid out: its height, and how to draw it with its top-left corner at (x, y). */
interface Block { h: number; draw(x: number, y: number): void }
const gap = (h: number): Block => ({ h, draw() {} })
function stack(blocks: Block[]): Block {
  return { h: blocks.reduce((t, b) => t + b.h, 0), draw(x, y) { for (const b of blocks) { b.draw(x, y); y += b.h } } }
}

interface Img { data: string; w: number; h: number; format: 'PNG' | 'JPEG' }

class Pdf {
  doc = new jsPDF({ unit: 'mm', format: 'a4', compress: true })
  y = TOP

  constructor() {
    for (const [name, data] of [['display', displayFont], ['sans', sansFont], ['bold', boldFont], ['mono', monoFont]]) {
      this.doc.addFileToVFS(`${name}.ttf`, data.slice(data.indexOf(',') + 1))
      this.doc.addFont(`${name}.ttf`, name, 'normal')
    }
  }
  font(st: Style) {
    this.doc.setFont(st.font, 'normal')
    this.doc.setFontSize(st.size)
    this.doc.setTextColor(st.color ?? INK)
  }
  width(text: string, st: Style) { this.font(st); return this.doc.getTextWidth(clean(text)) }
  /** A paragraph wrapped to `w`. */
  text(text: string, st: Style, w: number, link?: string): Block {
    this.font(st)
    const lines = this.doc.splitTextToSize(clean(text), w) as string[]
    const lh = st.leading * PT
    return {
      h: lines.length * lh,
      draw: (x, y) => {
        this.font(st)
        lines.forEach((line, i) => {
          const base = y + i * lh + (lh + st.size * PT * 0.7) / 2
          const lx = st.align === 'center' ? x + w / 2 : st.align === 'right' ? x + w : x
          this.doc.text(line, lx, base, { align: st.align ?? 'left' })
          if (link) {
            const lw = this.doc.getTextWidth(line)
            this.doc.setDrawColor(st.color ?? INK); this.doc.setLineWidth(0.15)
            this.doc.line(lx, base + 0.6, lx + lw, base + 0.6)
            this.doc.link(lx, base - st.size * PT * 0.8, lw, st.size * PT, { url: link })
          }
        })
      },
    }
  }
  image(img: Img, maxW: number, maxH: number): Block & { w: number } {
    const scale = Math.min(maxW / img.w, maxH / img.h)
    const w = img.w * scale, h = img.h * scale
    return { w, h, draw: (x, y) => this.doc.addImage(img.data, img.format, x, y, w, h) }
  }
  /** A rounded card around a block. */
  box(inner: (w: number) => Block, w: number, bg: string, { pad = 5, radius = 4, border }: { pad?: number; radius?: number; border?: string } = {}): Block {
    const b = inner(w - 2 * pad)
    const h = b.h + pad * 0.75 + pad
    return {
      h,
      draw: (x, y) => {
        this.doc.setFillColor(bg)
        if (border) { this.doc.setDrawColor(border); this.doc.setLineWidth(0.6 * PT) }
        this.doc.roundedRect(x, y, w, h, radius, radius, border ? 'FD' : 'F')
        b.draw(x + pad, y + pad * 0.75)
      },
    }
  }
  badge(text: string, bg: string, fg: string, w: number): Block {
    const t = this.text(text, { ...S.tiny, color: fg, align: 'center' }, w)
    const h = t.h + 4.5 * PT
    return { h, draw: (x, y) => { this.doc.setFillColor(bg); this.doc.roundedRect(x, y, w, h, 2.6, 2.6, 'F'); t.draw(x, y + 1.5 * PT) } }
  }
  rule(color: string, width = 0.6): Block {
    return { h: 0, draw: (x, y) => { this.doc.setDrawColor(color); this.doc.setLineWidth(width * PT); this.doc.line(x, y, x + WIDTH, y) } }
  }
  /** Columns side by side (top-aligned), each laid out for its width; `pad` is the space after each column. */
  row(cols: { w: number; make: (w: number) => Block }[], { top = 0, bottom = 0, pad = 0, below, above }: { top?: number; bottom?: number; pad?: number; below?: string; above?: string } = {}): Block {
    const laid = cols.map((c) => ({ w: c.w, b: c.make(c.w - pad) }))
    const h = top + Math.max(...laid.map((c) => c.b.h)) + bottom
    const total = cols.reduce((t, c) => t + c.w, 0)
    return {
      h,
      draw: (x, y) => {
        let cx = x
        for (const c of laid) { c.b.draw(cx, y + top); cx += c.w }
        this.doc.setDrawColor(LINE); this.doc.setLineWidth(0.6 * PT)
        if (above) { this.doc.setDrawColor(above); this.doc.line(x, y, x + total, y) }
        if (below) { this.doc.setDrawColor(below); this.doc.line(x, y + h, x + total, y + h) }
      },
    }
  }
  bullets(items: string[], st: Style, w: number): Block {
    return stack(items.map((t) => {
      const b = this.text(t, st, w - 3)
      return { h: b.h + 1.5 * PT, draw: (x, y) => { this.text('•', st, 3).draw(x, y); b.draw(x + 3, y) } }
    }))
  }
  /** Draw a block in the flow, on a new page if it doesn't fit (a block is never split). */
  put(b: Block) {
    if (this.y + b.h > BOTTOM && this.y > TOP) this.newPage()
    b.draw(LEFT, this.y)
    this.y += b.h
  }
  newPage() { this.doc.addPage(); this.y = TOP }
  heading(text: string, st: Style = S.h2, before = 16, after = 7): Block {
    return stack([gap(before * PT), this.text(text, st, WIDTH), gap(after * PT)])
  }
  frame() {
    const pages = this.doc.getNumberOfPages()
    const left = LEFT, right = LEFT + WIDTH, top = 12
    for (let i = 1; i <= pages; i++) {
      this.doc.setPage(i)
      this.font({ font: 'bold', size: 9, leading: 11 })
      this.doc.text('S K I N I Q', left, top)
      this.font({ font: 'sans', size: 7.5, leading: 10 })
      this.doc.text('PERSONALIZED KOREAN SKINCARE'.split(' ').map((w) => w.split('').join(' ')).join('   '), right, top, { align: 'right' })
      this.doc.setDrawColor(INK); this.doc.setLineWidth(0.8 * PT); this.doc.line(left, top + 3.5, right, top + 3.5)
      this.doc.setDrawColor(LINE); this.doc.setLineWidth(0.6 * PT); this.doc.line(left, PAGE_H - 13, right, PAGE_H - 13)
      this.font({ ...S.tiny, size: 7.5 })
      this.doc.text('SkinIQ gives general skincare guidance, not a medical diagnosis', left, PAGE_H - 9)
      this.doc.text(`Page ${i}`, right, PAGE_H - 9, { align: 'right' })
    }
  }
}

async function loadImage(src: string, format: 'PNG' | 'JPEG'): Promise<Img | null> {
  try {
    const img = new Image()
    img.src = src
    await img.decode()
    const canvas = document.createElement('canvas')
    canvas.width = img.naturalWidth
    canvas.height = img.naturalHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return null
    if (format === 'JPEG') { ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, canvas.width, canvas.height) }
    ctx.drawImage(img, 0, 0)
    return { data: canvas.toDataURL(format === 'PNG' ? 'image/png' : 'image/jpeg', 0.88), w: img.naturalWidth, h: img.naturalHeight, format }
  } catch {
    return null
  }
}

function answerList(q: Questionnaire['questions'][number], answers: Answers) {
  const raw = answers[q.id]
  const keys = Array.isArray(raw) ? raw : raw ? [raw] : []
  const other = q.other_id ? String(answers[q.other_id] ?? '').trim() : ''
  return keys.map((k) => {
    const label = q.options.find((o) => o.key === k)?.label ?? k
    return k === 'other' && other ? `${label}: ${other}` : label
  })
}

/** Answers as rounded sage chips that wrap, as in the "My Responses" panel (bg-sage/40, pine text); a long
 *  answer wraps inside its chip. */
function chips(pdf: Pdf, items: string[], w: number): Block {
  const st: Style = { font: 'sans', size: 8.5, leading: 11, color: PINE }
  const padX = 3, padY = 3 * PT, lh = 11 * PT, g = 1.5
  let x = 0, y = 0, rowH = 0
  const placed = items.map((t) => {
    pdf.font(st)
    const lines = pdf.doc.splitTextToSize(clean(t), w - 2 * padX) as string[]
    const cw = Math.max(...lines.map((l) => pdf.doc.getTextWidth(l))) + 2 * padX
    const h = lines.length * lh + 2 * padY - 2.5 * PT
    if (x && x + cw > w) { x = 0; y += rowH + g; rowH = 0 }
    const at = { lines, x, y, cw, h }
    x += cw + g; rowH = Math.max(rowH, h)
    return at
  })
  return { h: y + rowH, draw: (bx, by) => {
    for (const c of placed) {
      const r = Math.min(c.h / 2, (8.5 + 3.5) * PT / 2)
      pdf.doc.setFillColor(SAGE_CHIP); pdf.doc.roundedRect(bx + c.x, by + c.y, c.cw, c.h, r, r, 'F')
      pdf.font(st)
      c.lines.forEach((l, k) => pdf.doc.text(l, bx + c.x + padX, by + c.y + padY + 8.5 * PT * 0.8 + k * lh))
    }
  } }
}

function coords(r: Result) {
  const loc = r.skin_analysis.location
  return loc?.latitude != null && loc?.longitude != null ? coordinatesLabel(loc.latitude, loc.longitude) : ''
}

const fmt = (v: number | null | undefined) => v == null ? null : Number.isInteger(v) ? String(v) : v.toFixed(1)

function weather(pdf: Pdf, r: Result, icons: Record<string, Img | null>): Block {
  const env = r.usce?.environment
  const head = pdf.heading("Today's weather")
  if (!env) return stack([head, pdf.text(r.skin_analysis.environment_text, S.body, WIDTH)])
  const c = coords(r)
  const date = r.skin_analysis.location?.date_label ?? ''
  const sub = [c !== env.location ? c : '', date].filter(Boolean).join(' · ')
  const icon = (name: string, size: number): Block => {
    const img = icons[name]
    return img ? pdf.image(img, size, size) : gap(0)
  }
  const place = pdf.box((w) => pdf.row([
    { w: 9, make: () => icon('location', 6) },
    { w: w - 9, make: (cw) => stack([pdf.text(env.location, S.strong, cw), ...(sub ? [pdf.text(sub, S.small, cw)] : [])]) },
  ]), WIDTH, CARD, { pad: 4, border: CARD_BORDER })
  const readings: [string, string, string | null, string][] = [
    ['temperature', 'Average\ntemperature', fmt(env.temperature_c), '°C'], ['humidity', 'Average\nhumidity', fmt(env.humidity_pct), '%'],
    ['uv', 'Average\nUV index', fmt(env.uv_index), ''], ['peak', 'Peak\nUV index', fmt(env.uv_max), '']]
  const g = 3, w = (WIDTH - 3 * g) / 4
  const tiles = readings.map(([name, label, value, unit]) => pdf.box((iw) => {
    const ic = icon(name, 8.5)
    const labelBlock = stack(label.split('\n').map((l) => pdf.text(l, { ...S.small, leading: 11, align: 'center' }, iw)))
    const valueSt: Style = { font: 'bold', size: 18, leading: 21 }
    const unitSt: Style = { font: 'bold', size: 11, leading: 21 }
    const shown: Block = value == null
      ? pdf.text('Not available', { font: 'bold', size: 9, leading: 14, align: 'center' }, iw)
      : { h: 21 * PT, draw: (x, y) => {
          const vw = pdf.width(value, valueSt), uw = unit ? pdf.width(unit, unitSt) : 0
          const sx = x + (iw - vw - uw) / 2, base = y + 21 * PT * 0.78
          pdf.font(valueSt); pdf.doc.text(value, sx, base)
          if (unit) { pdf.font(unitSt); pdf.doc.text(unit, sx + vw, base) }
        } }
    return stack([{ h: ic.h, draw: (x, y) => ic.draw(x + (iw - 8.5) / 2, y) }, gap(2 * PT), labelBlock, gap(4 * PT), shown])
  }, w, CARD, { pad: 4, radius: 5, border: TILE_BORDER }))
  const grid: Block = { h: Math.max(...tiles.map((t) => t.h)), draw: (x, y) => tiles.forEach((t, i) => t.draw(x + i * (w + g), y)) }
  const span = env.period === 'next_24h'
    ? 'Averages over the next 24 hours; the peak UV index is the highest in that time.'
    : "Averages over today; the peak UV index is the day's highest."
  const note = span + (env.source ? ` Source: ${env.source}.` : '')
  return stack([head, place, gap(3), grid, gap(4 * PT), pdf.text(note, S.small, WIDTH)])
}

function step(pdf: Pdf, i: number, s: RoutineStep, photo: Img | null, sourceName: string): Block {
  const p = s.product
  const first = 44
  const rest = WIDTH - first
  const listWs = [rest * 0.37, rest * 0.35, rest * 0.28]   // key ingredients are the longest
  const product = (w: number): Block => {
    const tileW = first - 8 * PT, tileH = 26
    const content: Block & { w?: number } = photo ? pdf.image(photo, tileW - 10, 20) : pdf.text('No photo', { ...S.tiny, align: 'center' }, tileW)
    const tile: Block = { h: tileH, draw: (x, y) => {
      pdf.doc.setFillColor(PHOTO_TINTS[(i - 1) % 3]); pdf.doc.roundedRect(x, y, tileW, tileH, 3.5, 3.5, 'F')
      const cw = 'w' in content && content.w ? content.w : tileW
      content.draw(x + (tileW - cw) / 2, y + (tileH - content.h) / 2)
    } }
    const num = String(i).padStart(2, '0'), indent = pdf.width(num + '  ', S.label)
    const name = pdf.text(s.label.toUpperCase(), S.label, w - indent)   // long names wrap under themselves
    const label: Block = { h: name.h, draw: (x, y) => { pdf.text(num, { ...S.label, color: OLIVE }, 10).draw(x, y); name.draw(x + indent, y) } }
    const parts: Block[] = [label, gap(5 * PT), tile, gap(5 * PT), pdf.text(p.brand, S.strong, w), pdf.text(p.name, S.small, w)]
    if (p.image_source) parts.push(gap(3 * PT), pdf.text(`Full ingredients on ${sourceName}`, S.tiny, w, p.image_source))
    if (s.frequency && !/^(daily|every)/i.test(s.frequency)) parts.push(gap(3 * PT), pdf.text(`How often: ${s.frequency}`, S.tiny, w))
    for (const n of s.notes ?? []) parts.push(gap(2 * PT), pdf.text(n, S.tiny, w))
    if (p.cautions?.length) {
      const warn = { ...S.tiny, color: WARN }
      parts.push(gap(3 * PT), pdf.box((bw) => p.cautions.length === 1
        ? pdf.text(`Caution: ${p.cautions[0]}`, warn, bw)
        : stack([pdf.text('Caution:', warn, bw), gap(1.5 * PT), pdf.bullets(p.cautions, warn, bw)]),   // one bullet each
      w, CLAY_BG, { pad: 2, radius: 2 }))
    }
    return stack(parts)
  }
  const lists: [string, string[]][] = [['Key ingredients for you', p.key_ingredients ?? []], ['Why it suits you', p.why ?? []],
    ['Alternatives', (s.alternatives ?? []).map((a) => a.product)]]
  return pdf.row([{ w: first, make: product },
    ...lists.map(([title, items], k) => ({ w: listWs[k], make: (w: number) => items.length
      ? stack([pdf.text(title, S.tinyBold, w), gap(2 * PT), pdf.bullets(items, S.tiny, w)]) : gap(0) }))],
  { top: 8 * PT, bottom: 9 * PT, pad: 8 * PT, below: LINE })
}

function routinePart(pdf: Pdf, part: 'morning' | 'evening', steps: RoutineStep[], photos: Map<string, Img | null>,
  icons: Record<string, Img | null>, sourceName: string) {
  if (!steps.length) return
  const icon = icons[part]
  const head = pdf.row([
    { w: 8, make: () => icon ? { h: 19 * PT, draw: (x, y) => pdf.image(icon, 6, 6).draw(x, y + (19 * PT - 6) / 2) } : gap(0) },
    { w: WIDTH * 0.6, make: (w) => pdf.text(part === 'morning' ? 'Morning AM' : 'Evening PM', S.h3, w) },
    { w: WIDTH * 0.4 - 8, make: (w) => ({ h: 19 * PT, draw: (x, y) => pdf.text(`${steps.length} steps`, { ...S.small, align: 'right' }, w).draw(x, y + 3.5 * PT) }) },
  ], { top: 12 * PT, bottom: 6 * PT, below: LINE })
  const rows = steps.map((s, i) => step(pdf, i + 1, s, s.product.image_url ? photos.get(s.product.image_url) ?? null : null, sourceName))
  pdf.put(stack([head, rows[0]]))   // the heading stays with the first step
  for (const r of rows.slice(1)) pdf.put(r)
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

/** The report as a PDF Blob, laid out as the server's report (skiniq/report.py). */
export async function buildPdf(result: Result, photo: Blob | null, photoUrl: (url: string) => string,
  answers?: Answers, questionnaire?: Questionnaire): Promise<Blob> {
  const steps = [...result.routine.morning, ...result.routine.evening]
  const urls = [...new Set(steps.map((s) => s.product.image_url).filter((u): u is string => !!u))]
  const photos = new Map(await Promise.all(urls.map(async (u) => [u, photoUrl(u) ? await loadImage(photoUrl(u), 'PNG') : null] as const)))
  const iconFiles = { temperature: iconTemperature, humidity: iconHumidity, uv: iconUv, peak: iconPeak, location: iconLocation,
    morning: iconMorning, evening: iconEvening }
  const icons = Object.fromEntries(await Promise.all(Object.entries(iconFiles).map(async ([k, v]) => [k, await loadImage(v, 'PNG')] as const)))
  const sa = result.skin_analysis
  let face: Img | null = null
  if (photo && sa.photo_used) {
    const url = URL.createObjectURL(photo)
    face = await loadImage(url, 'JPEG')
    URL.revokeObjectURL(url)
  }

  const pdf = new Pdf()
  pdf.doc.setProperties({ title: 'SkinIQ: Your Personalized Skincare Advice', author: 'SkinIQ' })
  const now = new Date()

  // Page 1: title, date, place and photo, then the answers
  const place = sa.location?.place || coords(result)
  const headW = WIDTH * 0.7
  const heading = stack([pdf.text('SkinIQ', S.title, headW), gap(8 * PT), pdf.text('Your Personalized Skincare Advice', S.h3, headW),
    gap(4 * PT), pdf.text(`Prepared ${now.getDate()} ${MONTHS[now.getMonth()]} ${now.getFullYear()}`, S.soft, headW),
    ...(place ? [pdf.text(place, S.strong, headW)] : [])])
  const picture = face ? pdf.image(face, WIDTH * 0.28, heading.h) : null
  pdf.put({ h: heading.h, draw: (x, y) => { heading.draw(x, y); picture?.draw(x + WIDTH - picture.w, y) } })
  if (answers && questionnaire) {
    for (const section of questionnaire.sections) {
      const qs = questionnaire.questions.filter((q) => q.section === section && (q.number || answers[q.id]))
      if (!qs.length) continue
      // as the "My Responses" panel: olive heading, soft questions, answer chips, faint lines between questions
      const question: Style = { font: 'sans', size: 9, leading: 12, color: INK_SOFT }
      const half = (WIDTH - 9) / 2
      const rows = qs.map((q, k) => pdf.row([
        { w: 9, make: (w) => pdf.text(q.number, { ...question, size: 8.5 }, w) },
        { w: half, make: (w) => pdf.text(q.text, question, w - 4) },
        { w: half, make: (w) => { const a = answerList(q, answers); return a.length ? chips(pdf, a, w) : pdf.text('-', question, w) } },
      ], { top: 7 * PT, bottom: 7 * PT, below: k < qs.length - 1 ? DIVIDER : undefined }))
      pdf.put(stack([gap(18 * PT), pdf.text(section, { font: 'bold', size: 8.5, leading: 11, color: OLIVE }, WIDTH), gap(2 * PT), rows[0]]))
      for (const r of rows.slice(1)) pdf.put(r)
    }
    if (pdf.doc.getNumberOfPages() === 1) pdf.newPage()   // results on page 2, unless the answers already reached it
    else pdf.put(gap(22 * PT))
  } else pdf.put(gap(14 * PT))

  // Skin type, as the results page: the blush card, then the explanation
  const text = sa.skin_type_text
  const split = text.indexOf('. ')
  const fromAnswers = split < 0 ? text : text.slice(0, split + 1), meaning = split < 0 ? '' : text.slice(split + 2)
  const name = cap(sa.skin_type)
  const cardW = WIDTH * 0.42 - 14 * PT
  const size = Math.min(30, (cardW - 12) / Math.max(pdf.width(name, { font: 'display', size: 30, leading: 33 }) / 30, 0.01))
  const card = pdf.box((w) => stack([pdf.text('Your skin type', S.body, w), gap(3 * PT),
    pdf.text(name, { font: 'display', size, leading: size * 1.1 }, w),
    ...(sa.sensitive ? [gap(8 * PT), pdf.badge('Sensitive skin: gentle products first', CLAY_BG, WARN, 52)] : [])]),
  cardW, BLUSH, { pad: 6, radius: 6 })
  pdf.put(pdf.row([
    { w: WIDTH * 0.42, make: () => card },
    { w: WIDTH * 0.58, make: (w) => stack([pdf.text(fromAnswers, S.body, w),
      ...(sa.skin_type_reasons?.length ? [gap(5 * PT), ...sa.skin_type_reasons.map((r) => pdf.text(r, S.small, w))] : []),
      ...(meaning ? [gap(6 * PT), pdf.text(meaning, S.body, w)] : [])]) },
  ], { bottom: 12 * PT, below: INK }))
  const notes = [...(result.demo ? [`Preview report: the skin type comes from your answers; the rest comes from the closest sample profile ` +
    `(${result.demo.id}, ${result.demo.title}), which the full app's pipeline analyzed beforehand.`] : []), ...(result.notes ?? [])]
  for (const n of notes) pdf.put(stack([gap(8 * PT), pdf.box((w) => pdf.text(n, S.body, w), WIDTH, NOTE_BG, { pad: 4 })]))

  // Skin concerns
  const concerns = pdf.heading('Skin concerns')
  if (!sa.concerns.length) pdf.put(stack([concerns, pdf.text(sa.no_concerns_text ?? '', S.body, WIDTH)]))
  else {
    // the name column fits the longest name on one line ("Fine lines and wrinkles")
    const nameW = Math.max(34, ...sa.concerns.map((c) => pdf.width(cap(c.label || c.concern), S.strong) + 8 * PT))
    const rows = sa.concerns.map((c) => {
      const detected = c.status === 'detected'
      return pdf.row([
        { w: 24, make: () => pdf.badge(detected ? 'Detected' : 'Possible', detected ? BLUSH : DRIED_SAGE, INK, 20) },
        { w: nameW, make: (w) => pdf.text(cap(c.label || c.concern), S.strong, w) },
        { w: WIDTH - 24 - nameW, make: (w) => pdf.text(c.basis || c.text, S.soft, w) },
      ], { top: 6 * PT, bottom: 7 * PT, pad: 6 * PT, below: LINE })
    })
    pdf.put(stack([concerns, rows[0]]))
    for (const r of rows.slice(1)) pdf.put(r)
  }

  pdf.put(weather(pdf, result, icons))

  const g = sa.age_guidance
  if (g) pdf.put(stack([gap(16 * PT), pdf.box((w) => stack([pdf.text(g.label, S.h3, w), gap(5 * PT), pdf.text(g.care_focus, S.body, w),
    gap(3 * PT), pdf.text(g.common_concerns, S.small, w)]), WIDTH, CARD, { border: LINE })]))

  pdf.put(stack([pdf.heading('Advice for you'), ...result.advice.map((t, k) => pdf.row([
    { w: 10, make: (w) => pdf.text(String(k + 1).padStart(2, '0'), S.label, w) },
    { w: WIDTH - 10, make: (w) => pdf.text(t, S.body, w) },
  ], { top: 5 * PT, bottom: 6 * PT, pad: 6 * PT, below: LINE, above: k === 0 ? LINE : undefined }))]))

  // Routine: Morning AM straight on to Evening PM
  const sourceName = result.photo_source_name || 'INKEEDecoder'
  pdf.put(stack([pdf.heading('Your routine'), pdf.text('Use the steps in this order.', S.soft, WIDTH)]))
  routinePart(pdf, 'morning', result.routine.morning, photos, icons, sourceName)
  routinePart(pdf, 'evening', result.routine.evening, photos, icons, sourceName)

  if (result.routine.conflicts.length) {
    pdf.put(pdf.heading('Products to keep apart'))
    for (const c of result.routine.conflicts) {
      pdf.put(stack([pdf.box((w) => stack([pdf.text(c.reason, { ...S.strong, color: WARN }, w),
        pdf.text(`${c.advice} (${c.products.join(' + ')})`, { ...S.body, color: WARN }, w)]), WIDTH, CLAY_BG, { pad: 4 }), gap(6 * PT)]))
    }
  }
  // the footer already says "not a medical diagnosis" on every page, so keep only the advice to see a dermatologist
  const disclaimer = result.disclaimer.replace(/^SkinIQ gives general skincare guidance, not a medical diagnosis\.\s*/, '')
  pdf.put(stack([gap(12 * PT), pdf.text(disclaimer, S.small, WIDTH)]))
  pdf.frame()
  return pdf.doc.output('blob')
}

type Downloads = { save(r: { filename: string; data: Blob }): Promise<unknown> }
type ClaudeHost = { use(name: string): Promise<unknown> }

/** Hand the file to the viewer: through the Claude page's downloads capability when the preview runs
 *  there (a sandboxed page can't start downloads itself), otherwise as a normal browser download. */
export async function saveFile(blob: Blob, filename: string): Promise<void> {
  const host = (window as unknown as { claude?: ClaudeHost }).claude
  const downloads = host?.use ? (await host.use('downloads')) as Downloads | null : null
  if (downloads) {
    try {
      await downloads.save({ filename, data: blob })
    } catch (e) {
      const code = (e as { code?: string }).code
      if (code === 'declined') return   // the viewer said no: nothing to report
      throw new Error((e as { message?: string }).message ?? 'The file could not be saved here.')
    }
    return
  }
  const url = URL.createObjectURL(blob)
  const a = Object.assign(document.createElement('a'), { href: url, download: filename })
  document.body.append(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}
