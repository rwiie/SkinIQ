// PDF report for the static preview, made in the browser. The full app builds the report on the
// server (skiniq/report.py, ReportLab); the preview has no server, so this file draws the same
// sections, in the same order and style, with jsPDF and its built-in Helvetica.
import { jsPDF } from 'jspdf'
import type { Result, RoutineStep } from '../types'

const ACCENT = '#b5485a'
const MUTED = '#6b6b6b'
const BORDER = '#e3d6d3'
const HEADER_BG = '#f6ecea'
const CAUTION = '#a0522d'
const PAGE_W = 210, PAGE_H = 297, LEFT = 18, RIGHT = 18, TOP = 16, BOTTOM = 22
const WIDTH = PAGE_W - LEFT - RIGHT
const PT = 25.4 / 72 // mm per point
const PHOTO_MM = 20

// Built-in fonts only cover Windows-1252, as in report.py's _clean
const REPLACE: Record<string, string> = { 'α': 'alpha', 'β': 'beta', 'γ': 'gamma', 'Ⅲ': 'III', 'Ⅱ': 'II', 'Ⅰ': 'I',
  '≥': '>=', '≤': '<=', '→': '->', '’': "'", '‘': "'", '“': '"', '”': '"' }
const CP1252_EXTRA = new Set('€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ')
const clean = (text: unknown) => [...String(text ?? '')].map((ch) => REPLACE[ch] ?? ch)
  .map((ch) => (ch.charCodeAt(0) < 256 || CP1252_EXTRA.has(ch) ? ch : '?')).join('')

interface Style { size: number; leading: number; bold?: boolean; italic?: boolean; color?: string }
const S = {
  title: { size: 20, leading: 24, bold: true, color: ACCENT },
  h2: { size: 13.5, leading: 16, bold: true, color: ACCENT },
  h3: { size: 10.5, leading: 13, bold: true },
  body: { size: 9.5, leading: 13 },
  small: { size: 8.5, leading: 11, color: MUTED },
  cell: { size: 9, leading: 12 },
  big: { size: 15, leading: 18, bold: true },
} satisfies Record<string, Style>

type Part = { text: string; style: Style }

class Writer {
  doc = new jsPDF({ unit: 'mm', format: 'a4', compress: true })
  y = TOP

  font(st: Style) {
    this.doc.setFont('helvetica', st.bold && st.italic ? 'bolditalic' : st.bold ? 'bold' : st.italic ? 'italic' : 'normal')
    this.doc.setFontSize(st.size)
    this.doc.setTextColor(st.color ?? '#000000')
  }
  lines(text: string, st: Style, width: number): string[] {
    this.font(st)
    return this.doc.splitTextToSize(clean(text), width) as string[]
  }
  ensure(h: number) {
    if (this.y + h > PAGE_H - BOTTOM) { this.doc.addPage(); this.y = TOP }
  }
  space(mm: number) { this.y += mm }

  para(text: string, st: Style, { indent = 0, before = 0, after = 1 }: { indent?: number; before?: number; after?: number } = {}) {
    this.space(before)
    const lh = st.leading * PT
    for (const line of this.lines(text, st, WIDTH - indent)) {
      this.ensure(lh)
      this.font(st)
      this.doc.text(line, LEFT + indent, this.y + st.size * PT * 0.8)
      this.y += lh
    }
    this.space(after)
  }
  heading(text: string, st: Style, keepWith = 12) {
    this.ensure((st.leading * PT) + keepWith)   // keep a heading with what follows it
    this.para(text, st, { before: st === S.h2 ? 3.5 : 2, after: st === S.h2 ? 1.4 : 0.7 })
  }
  bullets(items: string[]) {
    for (const item of items) {
      const st = S.body
      const lines = this.lines(item, st, WIDTH - 10)
      lines.forEach((line, i) => {
        this.ensure(st.leading * PT)
        this.font(st)
        if (i === 0) this.doc.text('•', LEFT + 4, this.y + st.size * PT * 0.8)
        this.doc.text(line, LEFT + 10, this.y + st.size * PT * 0.8)
        this.y += st.leading * PT
      })
      this.space(0.8)
    }
  }
  /** Height of rich text (parts on separate lines) in a column, and a function to draw it. */
  rich(parts: Part[], width: number) {
    const laid = parts.map((p) => ({ ...p, lines: this.lines(p.text, p.style, width) }))
    const height = laid.reduce((h, p) => h + p.lines.length * p.style.leading * PT, 0)
    const draw = (x: number, y: number) => {
      for (const p of laid) {
        this.font(p.style)
        for (const line of p.lines) {
          this.doc.text(line, x, y + p.style.size * PT * 0.8)
          y += p.style.leading * PT
        }
      }
    }
    return { height, draw }
  }
  box(x: number, y: number, w: number, h: number, fill?: string) {
    this.doc.setDrawColor(BORDER)
    this.doc.setLineWidth(0.2)
    if (fill) { this.doc.setFillColor(fill); this.doc.rect(x, y, w, h, 'FD') } else this.doc.rect(x, y, w, h)
  }
  footer() {
    const pages = this.doc.getNumberOfPages()
    for (let i = 1; i <= pages; i++) {
      this.doc.setPage(i)
      this.font({ size: 8, leading: 10, color: MUTED })
      this.doc.text(clean('SkinIQ · general skincare guidance, not a medical diagnosis'), LEFT, PAGE_H - 9)
      this.doc.text(`Page ${i}`, PAGE_W - RIGHT, PAGE_H - 9, { align: 'right' })
    }
  }
}

interface Img { data: string; w: number; h: number; format: 'PNG' | 'JPEG' }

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

function fit(img: Img, max: number) {
  const scale = max / Math.max(img.w, img.h)
  return { w: img.w * scale, h: img.h * scale }
}

function routinePart(pdf: Writer, title: string, steps: RoutineStep[], photos: Map<string, Img | null>, lead?: string) {
  if (!steps.length) { if (lead) pdf.heading(lead, S.h2); return }
  const c1 = 28, c2 = PHOTO_MM + 4, c3 = WIDTH - c1 - c2, pad = 1.4
  const header = () => {
    const h = S.cell.leading * PT + 2 * pad
    pdf.box(LEFT, pdf.y, c1, h, HEADER_BG); pdf.box(LEFT + c1, pdf.y, c2, h, HEADER_BG); pdf.box(LEFT + c1 + c2, pdf.y, c3, h, HEADER_BG)
    const b = { ...S.cell, bold: true }
    pdf.rich([{ text: 'Step', style: b }], c1).draw(LEFT + pad, pdf.y + pad)
    pdf.rich([{ text: 'Photo', style: b }], c2).draw(LEFT + c1 + pad, pdf.y + pad)
    pdf.rich([{ text: 'Product and why', style: b }], c3).draw(LEFT + c1 + c2 + pad, pdf.y + pad)
    pdf.y += h
  }
  const rows = steps.map((step) => {
    const p = step.product
    const parts: Part[] = [{ text: p.product, style: { ...S.cell, bold: true } }, { text: p.summary, style: S.cell }]
    if (p.key_ingredients?.length) parts.push({ text: `Key ingredients: ${p.key_ingredients.join('; ')}`, style: { ...S.cell, italic: true } })
    for (const c of p.cautions ?? []) parts.push({ text: `Caution: ${c}`, style: { ...S.cell, color: CAUTION } })
    if (step.frequency) parts.push({ text: `How often: ${step.frequency}`, style: S.cell })
    for (const n of step.notes ?? []) parts.push({ text: n, style: { ...S.cell, italic: true } })
    if (p.image_source) parts.push({ text: 'Photo: INKEEDecoder', style: { size: 7.5, leading: 10, color: MUTED } })
    const text = pdf.rich(parts, c3 - 2 * pad)
    const label = pdf.rich([{ text: step.label, style: S.cell }], c1 - 2 * pad)
    const img = p.image_url ? photos.get(p.image_url) ?? null : null
    const photoH = img ? fit(img, PHOTO_MM).h : S.small.leading * PT
    return { text, label, img, height: Math.max(text.height, label.height, photoH) + 2 * pad }
  })

  // Heading, table header and first row start on the same page
  const firstH = (lead ? 20 : 0) + 13 + S.cell.leading * PT + 2 * pad + rows[0].height
  pdf.ensure(firstH)
  if (lead) pdf.heading(lead, S.h2, 0)
  pdf.heading(title, S.h3, 0)
  header()
  for (const row of rows) {
    if (pdf.y + row.height > PAGE_H - BOTTOM) { pdf.doc.addPage(); pdf.y = TOP; header() }
    const y = pdf.y
    pdf.box(LEFT, y, c1, row.height); pdf.box(LEFT + c1, y, c2, row.height); pdf.box(LEFT + c1 + c2, y, c3, row.height)
    row.label.draw(LEFT + pad, y + pad)
    if (row.img) {
      const { w, h } = fit(row.img, PHOTO_MM)
      pdf.doc.addImage(row.img.data, row.img.format, LEFT + c1 + pad, y + pad, w, h)
    } else {
      pdf.rich([{ text: 'No photo', style: S.small }], c2 - 2 * pad).draw(LEFT + c1 + pad, y + pad)
    }
    row.text.draw(LEFT + c1 + c2 + pad, y + pad)
    pdf.y = y + row.height
  }
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
const stamp = (d: Date) => `${String(d.getDate()).padStart(2, '0')} ${MONTHS[d.getMonth()]} ${d.getFullYear()}, ` +
  `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`

/** The report as a PDF Blob, with the same sections as the server's report. */
export async function buildPdf(result: Result, photo: Blob | null, photoUrl: (url: string) => string): Promise<Blob> {
  const steps = [...result.routine.morning, ...result.routine.evening]
  const urls = [...new Set(steps.map((s) => s.product.image_url).filter((u): u is string => !!u))]
  const photos = new Map(await Promise.all(urls.map(async (u) => [u, photoUrl(u) ? await loadImage(photoUrl(u), 'PNG') : null] as const)))
  let face: Img | null = null
  if (photo) {
    const url = URL.createObjectURL(photo)
    face = await loadImage(url, 'JPEG')
    URL.revokeObjectURL(url)
  }

  const pdf = new Writer()
  pdf.doc.setProperties({ title: 'SkinIQ results', author: 'SkinIQ' })
  const sa = result.skin_analysis
  pdf.para('SkinIQ: your skincare results', S.title, { after: 0.5 })
  pdf.para(`Personalised Korean skincare advice · generated ${stamp(new Date())}`, S.small, { after: 2 })
  if (result.demo) {
    pdf.para(`Preview report: the skin type comes from your answers; the rest comes from the closest sample profile ` +
      `(${result.demo.id}, ${result.demo.title}), which the full app's pipeline analysed beforehand.`, S.small)
  }
  for (const note of result.notes ?? []) pdf.para(note, S.small)

  // Skin analysis
  pdf.heading('Skin analysis', S.h2)
  if (face) {
    const { w, h } = fit(face, 38)
    pdf.ensure(h)
    const top = pdf.y
    pdf.doc.addImage(face.data, 'JPEG', LEFT, top, w, h)
    const text = pdf.rich([{ text: `Skin type: ${cap(sa.skin_type)}`, style: S.big }, { text: sa.skin_type_text, style: S.body }], WIDTH - 42)
    text.draw(LEFT + 42, top)
    pdf.y = top + Math.max(h, text.height) + 1
  } else {
    pdf.para(`Skin type: ${cap(sa.skin_type)}`, S.big, { after: 1 })
    pdf.para(sa.skin_type_text, S.body)
  }

  pdf.heading('Skin concerns', S.h3)
  if (sa.concerns.length) pdf.bullets(sa.concerns.map((c) => c.text))
  else pdf.para(sa.no_concerns_text ?? '', S.body)

  const g = sa.age_guidance
  if (g) {
    pdf.heading(`Skin care for your age (${g.label.replace('Ages ', '')})`, S.h3)
    pdf.bullets([`Common concerns: ${g.common_concerns}`, `Skin changes: ${g.skin_changes}`, `Care focus: ${g.care_focus}`])
  }

  // Location and weather
  const env = result.usce?.environment
  pdf.heading("Your location and today's weather", S.h2)
  if (env) {
    const date = sa.location?.date_label ?? ''
    pdf.para(env.location + (date ? ` · ${date}` : ''), S.body)
    const cells: [string, string][] = [['Avg temperature', `${env.temperature_c} °C`], ['Avg humidity', `${env.humidity_pct}%`]]
    if (env.uv_index != null) cells.push(['Avg UV index', String(env.uv_index)])
    if (env.uv_max != null) cells.push(['Peak UV index', String(env.uv_max)])
    const w = WIDTH / cells.length, pad = 1.4
    const h1 = S.small.leading * PT + 2 * pad, h2 = S.body.leading * PT + 2 * pad
    pdf.space(1.4)
    pdf.ensure(h1 + h2)
    cells.forEach(([k, v], i) => {
      const x = LEFT + i * w
      pdf.box(x, pdf.y, w, h1); pdf.box(x, pdf.y + h1, w, h2)
      pdf.rich([{ text: k, style: S.small }], w - 2 * pad).draw(x + pad, pdf.y + pad)
      pdf.rich([{ text: v, style: { ...S.body, bold: true } }], w - 2 * pad).draw(x + pad, pdf.y + h1 + pad)
    })
    pdf.y += h1 + h2 + 1
    if (env.source) pdf.para(`Source: ${env.source}.`, S.small)
  } else {
    pdf.para(sa.environment_text, S.body)
  }

  // Advice
  pdf.heading('Advice for you', S.h2)
  pdf.bullets(result.advice)

  // Routine
  routinePart(pdf, 'Morning', result.routine.morning, photos, 'Your routine')
  routinePart(pdf, 'Night', result.routine.evening, photos)
  if (result.routine.conflicts.length) {
    pdf.heading('Ingredient conflicts', S.h3)
    pdf.bullets(result.routine.conflicts.map((c) => `${c.reason}: ${c.advice} (${c.products.join(' + ')}).`))
  }

  pdf.space(3.5)
  pdf.ensure(3 * S.small.leading * PT)
  pdf.para(result.disclaimer, S.small)
  pdf.footer()
  return pdf.doc.output('blob')
}

const cap = (s: string) => s.replace(/\b\w/g, (c) => c.toUpperCase())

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
