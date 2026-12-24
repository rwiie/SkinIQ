"""PDF version of the results (download from the results page).

`build_pdf(result, photo, answers=...)` turns the dict returned by `skiniq.pipeline.analyse`
into a PDF that follows the results page: the person's responses first (one page), then
the skin type, concerns, today's weather, age guidance, advice and the morning and
evening routine, with the same wording. It uses the web app's look: Bodoni Moda
headings, Hanken Grotesk text, IBM Plex Mono labels (SIL Open Font License, in
`skiniq/assets/fonts`), the line icons from the web app (`skiniq/assets/icons`) and the
spring-garden palette from `web/src/index.css`. Without the font files ReportLab's
built-in Times, Helvetica and Courier are used instead.
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.platypus import (
    Flowable,
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Image,
    KeepTogether,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from skiniq.environment import coordinates_label
from skiniq.questionnaire import QUESTIONS, SECTIONS

# Palette: the web app's design tokens (web/src/index.css @theme)
INK = colors.HexColor("#2F3122")
INK_SOFT = colors.HexColor("#55573F")
OLIVE = colors.HexColor("#6B6D43")
LINE = colors.HexColor("#E3D5C2")
CARD = colors.HexColor("#FDF9F3")
PAPER = colors.HexColor("#F8EFE4")
PINE = colors.HexColor("#36574C")
WARN = colors.HexColor("#9A4530")


def _tint(hex_color: str, amount: float) -> colors.Color:
    """The token mixed with white (amount 0..1 of the color), so large areas print lightly."""
    c = colors.HexColor(hex_color)
    return colors.Color(*(1 - amount + amount * v for v in (c.red, c.green, c.blue)))


BLUSH = colors.HexColor("#E1B8A2")          # "Detected" badge
DRIED_SAGE = colors.HexColor("#D6CE93")     # "Possible" badge
CLAY_BG = colors.HexColor("#F5DCD2")        # cautions, sensitive-skin note, products to keep apart
NOTE_BG = _tint("#F2DEC7", 0.6)             # notes
PHOTO_TINTS = [_tint("#E1B8A2", 0.55), _tint("#F2DEC7", 0.8), _tint("#99B4AA", 0.55)]  # product photo tiles, in turn

_REPLACE = {"α": "alpha", "β": "beta", "γ": "gamma", "Ⅲ": "III", "Ⅱ": "II", "Ⅰ": "I", "≥": ">=", "≤": "<="}
_ARROW = {"→": "->"}   # only for the built-in fallback fonts: the bundled Hanken Grotesk has the arrow

ASSETS = Path(__file__).parent / "assets"
FONT_DIR = ASSETS / "fonts"
_ARROW_OK = False   # set by _fonts()
ICON_DIR = ASSETS / "icons"
_FONTS = {"display": ("SkinIQ-Display", "BodoniModa-Medium.ttf", "Times-Roman"),
          "sans": ("SkinIQ-Sans", "HankenGrotesk-Regular.ttf", "Helvetica"),
          "bold": ("SkinIQ-SansBold", "HankenGrotesk-SemiBold.ttf", "Helvetica-Bold"),
          "mono": ("SkinIQ-Mono", "IBMPlexMono-Regular.ttf", "Courier")}


def _fonts() -> dict[str, str]:
    """Register the web app's fonts once; fall back to the built-in ones if a file is missing."""
    names = {}
    for role, (name, file, fallback) in _FONTS.items():
        if name not in pdfmetrics.getRegisteredFontNames():
            try:
                pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
            except Exception:  # missing or unreadable font file
                names[role] = fallback
                continue
        names[role] = name
    global _ARROW_OK
    _ARROW_OK = names["sans"] != "Helvetica" and names["bold"] != "Helvetica-Bold"
    if names["sans"] != "Helvetica" and names["bold"] != "Helvetica-Bold":
        pdfmetrics.registerFontFamily(names["sans"], normal=names["sans"], bold=names["bold"],
                                      italic=names["sans"], boldItalic=names["bold"])
    return names


def _clean(text) -> str:
    """Escape for ReportLab paragraphs and keep only characters the fonts can show."""
    text = str(text)
    for k, v in (_REPLACE if _ARROW_OK else {**_REPLACE, **_ARROW}).items():
        text = text.replace(k, v)
    return escape("".join(ch for ch in text if ord(ch) < 0x0250 or ch in "–—‘’“”…•°·™€→"))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _styles(f: dict[str, str]) -> dict[str, ParagraphStyle]:
    body = ParagraphStyle("body", fontName=f["sans"], fontSize=9.5, leading=14, textColor=INK)
    return {
        "body": body,
        "soft": ParagraphStyle("soft", parent=body, textColor=INK_SOFT),
        "small": ParagraphStyle("small", parent=body, fontSize=8.5, leading=12, textColor=INK_SOFT),
        "tiny": ParagraphStyle("tiny", parent=body, fontSize=7.5, leading=10, textColor=INK_SOFT),
        "title": ParagraphStyle("title", fontName=f["display"], fontSize=27, leading=32, textColor=INK),
        "h2": ParagraphStyle("h2", fontName=f["display"], fontSize=20, leading=24, textColor=INK,
                             spaceBefore=16, spaceAfter=7),
        "h3": ParagraphStyle("h3", fontName=f["display"], fontSize=15, leading=19, textColor=INK),
        "label": ParagraphStyle("label", fontName=f["mono"], fontSize=7.5, leading=10, textColor=INK_SOFT),
        "type": ParagraphStyle("type", fontName=f["display"], fontSize=30, leading=33, textColor=INK),
        "strong": ParagraphStyle("strong", parent=body, fontName=f["bold"]),
        "value": ParagraphStyle("value", fontName=f["bold"], fontSize=18, leading=21, textColor=INK, alignment=1),
        "tile": ParagraphStyle("tile", parent=body, fontSize=8.5, leading=11, textColor=INK_SOFT, alignment=1),
        "answer": ParagraphStyle("answer", parent=body, fontName=f["bold"], fontSize=8.5, leading=11.5, textColor=PINE),
        "question": ParagraphStyle("question", parent=body, fontSize=8.5, leading=11.5, textColor=INK_SOFT),
    }


def _plain(t: Table) -> Table:
    """No padding and top-aligned cells (a layout grid, not a visible table)."""
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return t


def _box(content, width: float, bg, pad: float = 5 * mm, radius: float = 4 * mm, border=None) -> Table:
    """A rounded, tinted card around flowables."""
    t = Table([[content]], colWidths=[width], hAlign="LEFT")
    style = [("BACKGROUND", (0, 0), (-1, -1), bg), ("ROUNDEDCORNERS", [radius] * 4),
             ("LEFTPADDING", (0, 0), (-1, -1), pad), ("RIGHTPADDING", (0, 0), (-1, -1), pad),
             ("TOPPADDING", (0, 0), (-1, -1), pad * 0.75), ("BOTTOMPADDING", (0, 0), (-1, -1), pad),
             ("VALIGN", (0, 0), (-1, -1), "TOP")]
    if border is not None:
        style.append(("BOX", (0, 0), (-1, -1), 0.6, border))
    t.setStyle(TableStyle(style))
    return t


def _badge(text: str, bg, fg, st: dict, width: float) -> Table:
    t = Table([[Paragraph(_clean(text), ParagraphStyle("b", parent=st["tiny"], textColor=fg, alignment=1))]],
              colWidths=[width], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("ROUNDEDCORNERS", [2.6 * mm] * 4),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return t


def _image(data: bytes | Path, max_w: float, max_h: float):
    img = Image(io.BytesIO(data) if isinstance(data, bytes) else str(data), mask="auto")
    scale = min(max_w / img.imageWidth, max_h / img.imageHeight)
    img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
    return img


def _icon(name: str, size: float):
    """A line icon from the web app, or nothing if the file is missing."""
    path = ICON_DIR / f"{name}.png"
    return _image(path, size, size) if path.is_file() else ""


def _bullets(items: list[str], st: dict, width: float, style: str = "small") -> Table:
    rows = [[Paragraph("•", st[style]), Paragraph(_clean(t), st[style])] for t in items]
    t = Table(rows, colWidths=[3 * mm, width - 3 * mm], hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


def _rows(rows: list[list], widths: list[float], line_above_first: bool = True, pad: float = 6) -> Table:
    """Rows divided by thin lines, as the lists on the results page."""
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
             ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), pad),
             ("BOTTOMPADDING", (0, 0), (-1, -1), pad + 1), ("LINEBELOW", (0, 0), (-1, -1), 0.6, LINE)]
    if line_above_first:
        style.append(("LINEABOVE", (0, 0), (-1, 0), 0.6, LINE))
    t.setStyle(TableStyle(style))
    return t


def _coords(sa: dict) -> str:
    loc = sa.get("location") or {}
    if loc.get("latitude") is None or loc.get("longitude") is None:
        return ""
    return coordinates_label(loc["latitude"], loc["longitude"])


# ---- Your Responses ------------------------------------------------------------------------------

def _answer_list(q, answers: dict) -> list[str]:
    raw = answers.get(q.id)
    keys = raw if isinstance(raw, list) else [raw] if raw else []
    other = str(answers.get(q.other_id) or "").strip() if q.other_id else ""
    return [f"{q.options.get(k, k)}: {other}" if k == "other" and other else q.options.get(k, k) for k in keys]


SAGE_CHIP = _tint("#99B4AA", 0.4)   # bg-sage/40, the answer chips of "My Responses"


class Chips(Flowable):
    """Answers as rounded chips that wrap onto more lines, as in the "My Responses" panel; a long answer wraps
    inside its chip."""

    def __init__(self, items: list[str], font: str, size: float = 8.5, gap: float = 1.5 * mm):
        super().__init__()
        self.items, self.font, self.size, self.gap = [_clean(t) for t in items], font, size, gap
        self.pad_x, self.leading = 3 * mm, size + 2.5

    def _layout(self, width: float):
        x, y, row_h, placed = 0.0, 0.0, 0.0, []
        for t in self.items:
            lines = simpleSplit(t, self.font, self.size, width - 2 * self.pad_x)
            w = max(pdfmetrics.stringWidth(line, self.font, self.size) for line in lines) + 2 * self.pad_x
            h = len(lines) * self.leading + 6 - 2.5
            if x and x + w > width:
                x, y, row_h = 0.0, y + row_h + self.gap, 0.0
            placed.append((lines, x, y, w, h))
            x, row_h = x + w + self.gap, max(row_h, h)
        return placed, y + row_h

    def wrap(self, aw, ah):
        self.width = aw
        self._placed, self.height = self._layout(aw)
        return aw, self.height

    def draw(self):
        c = self.canv
        for lines, x, y, w, h in self._placed:
            top = self.height - y
            c.setFillColor(SAGE_CHIP)
            c.roundRect(x, top - h, w, h, min(h / 2, (self.size + 3.5) / 2), stroke=0, fill=1)
            c.setFillColor(PINE)
            c.setFont(self.font, self.size)
            for k, line in enumerate(lines):
                c.drawString(x + self.pad_x, top - 3 - self.size * 0.8 - k * self.leading, line)


class _FirstPageBreak(Flowable):
    """Ends page 1 after the answers. When the answers spill onto page 2, it is a gap instead and the results
    follow them there."""

    def __init__(self, doc, space: float = 22):
        super().__init__()
        self.doc, self.space, self.broke = doc, space, False

    def wrap(self, aw, ah):
        if self.doc.page == 1:
            self.broke = True
            return aw, ah + 1   # too tall for page 1, so the next page starts
        return aw, 0 if self.broke else min(self.space, ah)

    def split(self, aw, ah):
        return []

    def draw(self):
        pass


def _responses(answers: dict, st: dict, width: float, fonts: dict[str, str]) -> list:
    """The questionnaire answers, section by section, as the "My Responses" panel shows them."""
    out: list = []
    heading = ParagraphStyle("sec", parent=st["strong"], fontSize=8.5, leading=11, textColor=OLIVE)
    question = ParagraphStyle("q", parent=st["soft"], fontSize=9, leading=12)
    for section in SECTIONS:
        qs = [q for q in QUESTIONS if q.section == section and (q.number or answers.get(q.id))]
        if not qs:
            continue
        rows = []
        for k, q in enumerate(qs):   # a table per question, so a page can end between questions
            answer = _answer_list(q, answers)
            t = Table([[Paragraph(q.number, ParagraphStyle("n", parent=question, fontSize=8.5)), Paragraph(_clean(q.text), question),
                        Chips(answer, fonts["sans"]) if answer else Paragraph("-", question)]],
                      colWidths=[9 * mm, (width - 9 * mm) / 2, (width - 9 * mm) / 2], hAlign="LEFT")
            t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 4 * mm), ("RIGHTPADDING", (-1, 0), (-1, -1), 0),
                                   ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]
                                  + ([("LINEBELOW", (0, 0), (-1, -1), 0.6, _tint("#2F3122", 0.1))] if k < len(qs) - 1 else [])))  # divide-y ink/10
            rows.append(t)
        out += [KeepTogether([Spacer(1, 18), Paragraph(_clean(section), heading), Spacer(1, 2), rows[0]]), *rows[1:]]
    return out


# ---- results ---------------------------------------------------------------------------------------

def _skin_type(sa: dict, st: dict, width: float) -> list:
    text = sa["skin_type_text"]
    split = text.find(". ")
    from_answers, meaning = (text, "") if split < 0 else (text[:split + 1], text[split + 2:])
    name = _cap(sa["skin_type"])
    room = width * 0.42 - 14 - 12 * mm   # inside the card
    size = min(30, room / max(pdfmetrics.stringWidth(name, st["type"].fontName, 30) / 30, 1))  # one line, as on the page
    left: list = [Paragraph("Your skin type", st["body"]), Spacer(1, 3),
                  Paragraph(_clean(name), ParagraphStyle("t", parent=st["type"], fontSize=size, leading=size * 1.1))]
    if sa.get("sensitive"):
        left += [Spacer(1, 8), _badge("Sensitive skin", CLAY_BG, WARN, st, 22 * mm)]
    right: list = [Paragraph(_clean(from_answers), st["body"])]
    if sa.get("skin_type_reasons"):
        right += [Spacer(1, 5)] + [Paragraph(_clean(r), st["small"]) for r in sa["skin_type_reasons"]]
    if meaning:
        right += [Spacer(1, 6), Paragraph(_clean(meaning), st["body"])]
    card = _box(left, width * 0.42 - 14, BLUSH, pad=6 * mm, radius=6 * mm)   # the blush card from the results page
    t = Table([[card, right]], colWidths=[width * 0.42, width * 0.58], hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (0, -1), 10), ("RIGHTPADDING", (1, 0), (1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.8, INK)]))
    return [t]


def _concerns(sa: dict, st: dict, width: float) -> list:
    out: list = [Paragraph("Skin concerns", st["h2"])]
    if not sa["concerns"]:
        return out + [Paragraph(_clean(sa["no_concerns_text"] or ""), st["body"])]
    rows = []
    for c in sa["concerns"]:
        detected = c.get("status") == "detected"
        rows.append([_badge("Detected" if detected else "Possible", BLUSH if detected else DRIED_SAGE, INK, st, 20 * mm),
                     Paragraph(_clean(_cap(c.get("label") or c["concern"])), st["strong"]),
                     Paragraph(_clean(c.get("basis") or c["text"]), st["soft"])])
    # the name column fits the longest name on one line ("Fine lines and wrinkles")
    name_w = max([34 * mm] + [pdfmetrics.stringWidth(_clean(_cap(c.get("label") or c["concern"])), st["strong"].fontName,
                                                     st["strong"].fontSize) + 8 for c in sa["concerns"]])
    return out + [_rows(rows, [24 * mm, name_w, width - 24 * mm - name_w], line_above_first=False)]


def _weather(env: dict | None, sa: dict, st: dict, width: float) -> list:
    out: list = [Paragraph("Today's weather", st["h2"])]
    if not env:
        return [KeepTogether(out + [Paragraph(_clean(sa["environment_text"]), st["body"])])]
    coords = _coords(sa)
    date = (sa.get("location") or {}).get("date_label") or ""
    sub = " · ".join(x for x in (coords if coords != env["location"] else "", date) if x)
    place = _plain(Table([[_icon("location", 6 * mm), [Paragraph(_clean(env["location"]), st["strong"]),
                                                       *([Paragraph(_clean(sub), st["small"])] if sub else [])]]],
                         colWidths=[9 * mm, width - 8 * mm - 9 * mm]))
    out.append(_box(place, width, CARD, pad=4 * mm, border=_tint("#2F3122", 0.15)))

    def fmt(v):
        return None if v is None else f"{v:.1f}" if not float(v).is_integer() else f"{v:g}"
    readings = [("temperature", "Average<br/>temperature", fmt(env["temperature_c"]), "°C"),
                ("humidity", "Average<br/>humidity", fmt(env["humidity_pct"]), "%"),
                ("uv", "Average<br/>UV index", fmt(env.get("uv_index")), ""),
                ("peak", "Peak<br/>UV index", fmt(env.get("uv_max")), "")]
    gap = 3 * mm
    w = (width - 3 * gap) / 4
    tiles = []
    for icon, label, value, unit in readings:
        shown = (Paragraph(f"{_clean(value)}<font size='11'>{_clean(unit)}</font>", st["value"]) if value is not None
                 else Paragraph("Not available", ParagraphStyle("na", parent=st["strong"], alignment=1, fontSize=9)))
        icon_row = Table([[_icon(icon, 8.5 * mm)]], colWidths=[w - 8 * mm])
        icon_row.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                      ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        tiles.append(_box([icon_row, Spacer(1, 2), Paragraph(label, st["tile"]), Spacer(1, 4), shown],
                          w, CARD, pad=4 * mm, radius=5 * mm, border=_tint("#2F3122", 0.1)))
    grid = Table([[tiles[0], "", tiles[1], "", tiles[2], "", tiles[3]]], colWidths=[w, gap, w, gap, w, gap, w],
                 hAlign="LEFT")
    span = ("Averages over the next 24 hours; the peak UV index is the highest in that time."
            if env.get("period") == "next_24h" else "Averages over today; the peak UV index is the day's highest.")
    note = span + (f" Source: {env['source']}." if env.get("source") else "")
    return [KeepTogether(out + [Spacer(1, 3 * mm), _plain(grid), Spacer(1, 4), Paragraph(_clean(note), st["small"])])]


def _step(i: int, step: dict, st: dict, width: float, photo: bytes | None, source_name: str) -> Table:
    """One routine step as a row: the product (as on the results page card), then 'Key ingredients for you',
    'Why it suits you' and 'Alternatives' in their own columns."""
    p = step["product"]
    first = 44 * mm
    rest = width - first
    list_ws = [rest * 0.37, rest * 0.35, rest * 0.28]   # key ingredients are the longest
    content = Paragraph("No photo", ParagraphStyle("np", parent=st["tiny"], alignment=1))
    if photo:
        try:
            content = _image(photo, first - 8 - 10 * mm, 20 * mm)
        except Exception:  # not a readable image
            pass
    picture = Table([[content]], colWidths=[first - 8], rowHeights=[26 * mm], hAlign="LEFT")  # the tile from the results page
    picture.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PHOTO_TINTS[(i - 1) % 3]),
                                 ("ROUNDEDCORNERS", [3.5 * mm] * 4), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    label = f"<font color='{OLIVE.hexval().replace('0x', '#')}'>{i:02d}</font>&nbsp;&nbsp;{_clean(step['label'].upper())}"
    head = Paragraph(label, st["label"])
    tag_text = {"optional": "Optional", "essential": "Essential"}.get(step.get("tag") or "")
    if tag_text:   # as the results page: a small tag at the top right
        tag_w = 13 * mm
        essential = tag_text == "Essential"
        tag = Table([[Paragraph(tag_text, ParagraphStyle("tag", parent=st["tiny"], fontSize=6, leading=7.5,
                                                         textColor=INK if essential else INK_SOFT, alignment=1))]],
                    colWidths=[tag_w], hAlign="RIGHT")
        tag.setStyle(TableStyle([("BACKGROUND" if essential else "BOX", (0, 0), (-1, -1),
                                  *((DRIED_SAGE,) if essential else (0.6, LINE))),
                                 ("ROUNDEDCORNERS", [2 * mm] * 4),
                                 ("TOPPADDING", (0, 0), (-1, -1), 0.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        head = Table([[head, tag]], colWidths=[first - 8 - tag_w, tag_w], hAlign="LEFT")
        head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                  ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                                  ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    product: list = [head, Spacer(1, 5), picture, Spacer(1, 5),
                     Paragraph(_clean(p["brand"]), st["strong"]), Paragraph(_clean(p["name"]), st["small"])]
    if p.get("image_source"):
        product += [Spacer(1, 3), Paragraph(f"<link href='{escape(p['image_source'])}'><u>Full ingredients on "
                                            f"{_clean(source_name)}</u></link>", st["tiny"])]
    frequency = step.get("frequency") or ""
    if frequency and not re.match(r"^(daily|every)", frequency, re.I):  # as the results page: only unusual timings
        product += [Spacer(1, 3), Paragraph(f"<b>How often:</b> {_clean(frequency)}", st["tiny"])]
    for note in step.get("notes", []):
        product += [Spacer(1, 2), Paragraph(_clean(note), st["tiny"])]
    if p.get("cautions"):
        warn = ParagraphStyle("c", parent=st["tiny"], textColor=WARN)
        if len(p["cautions"]) == 1:
            caution = Paragraph(_clean("Caution: " + p["cautions"][0]), warn)
        else:   # several cautions: one bullet each, as on the results page
            caution = [Paragraph("Caution:", warn), Spacer(1, 1.5),
                       _bullets(p["cautions"], {"warn": warn}, first - 8 - 4 * mm, "warn")]
        product += [Spacer(1, 3), _box(caution, first - 8, CLAY_BG, pad=2 * mm, radius=2 * mm)]
    lists = []
    for (title, items), lw in zip((("Key ingredients for you", p.get("key_ingredients") or []),
                                   ("Why it suits you", p.get("why") or []),
                                   ("Alternatives", [a["product"] for a in step.get("alternatives") or []])), list_ws):
        lists.append([Paragraph(f"<b>{title}</b>", st["tiny"]), Spacer(1, 2), _bullets(items, st, lw - 8, "tiny")]
                     if items else "")
    row = Table([[product, *lists]], colWidths=[first, *list_ws], hAlign="LEFT")
    row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 8),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("LINEBELOW", (0, 0), (-1, -1), 0.6, LINE)]))
    return row


def _routine_part(part: str, steps: list[dict], st: dict, width: float, photos: dict[str, bytes],
                  source_name: str) -> list:
    """'Morning AM' (sun) or 'Evening PM' (moon), then a row per step; the heading stays with the first step."""
    if not steps:
        return []
    title = "Morning AM" if part == "morning" else "Evening PM"
    head = Table([[_icon(part, 6 * mm), Paragraph(title, st["h3"]),
                   Paragraph(f"{len(steps)} steps", ParagraphStyle("n", parent=st["small"], alignment=2))]],
                 colWidths=[8 * mm, width * 0.6, width * 0.4 - 8 * mm], hAlign="LEFT")
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 12),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LINEBELOW", (0, 0), (-1, -1), 0.6, LINE)]))
    rows = [_step(i, s, st, width, photos.get(s["product"]["product"]), source_name) for i, s in enumerate(steps, 1)]
    return [KeepTogether([head, rows[0]]), *rows[1:]]


def build_pdf(result: dict, photo: bytes | None = None, generated: datetime | None = None,
              product_photos: dict[str, bytes] | None = None, answers: dict | None = None) -> bytes:
    """Render the analysis result as a PDF and return its bytes.

    `answers` (the questionnaire answers) adds the "Your Responses" page before the results.
    `product_photos` maps a product title to its photo bytes (from INKEEDecoder); products
    without one get a "No photo" tile.
    """
    f = _fonts()
    st = _styles(f)
    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=24 * mm,
                          bottomMargin=20 * mm, title="SkinIQ: Your Personalized Skincare Advice", author="SkinIQ")
    width = doc.width - 12  # the frame keeps 6 pt padding on each side
    generated = generated or datetime.now()
    sa = result["skin_analysis"]
    env = result["usce"].get("environment")
    source_name = result.get("photo_source_name") or "INKEEDecoder"

    place = (sa.get("location") or {}).get("place") or _coords(sa)
    heading: list = [Paragraph("SkinIQ", ParagraphStyle("brand", parent=st["title"], fontSize=36, leading=40)), Spacer(1, 8),
                     Paragraph("Your Personalized Skincare Advice", st["h3"]), Spacer(1, 4),
                     Paragraph(_clean(f"Prepared {generated.day} {generated:%B %Y}"), st["soft"])]
    if place:
        heading.append(Paragraph(_clean(place), st["strong"]))
    story: list = heading
    picture = None
    if photo and sa.get("photo_used", True):   # the analyzed photo, top right, from the title down to the place
        try:
            tall = _plain(Table([[heading]], colWidths=[width * 0.7])).wrap(width * 0.7, 1000)[1]
            picture = _image(photo, width * 0.28, tall)
        except Exception:  # unreadable photo
            picture = None
    if picture is not None:
        top = Table([[heading, picture]], colWidths=[width * 0.7, width * 0.3], hAlign="LEFT")
        top.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                 ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        story = [top]
    if answers:
        story += _responses(answers, st, width, f)
        story.append(_FirstPageBreak(doc))   # results on a new page only if the answers fit on page 1
    else:
        story.append(Spacer(1, 14))

    story += _skin_type(sa, st, width)
    for note in result.get("notes", []):
        story += [Spacer(1, 8), _box(Paragraph(_clean(note), st["body"]), width, NOTE_BG, pad=4 * mm)]
    story += _concerns(sa, st, width)
    story += _weather(env, sa, st, width)

    g = sa.get("age_guidance")
    if g:
        story += [Spacer(1, 16), KeepTogether([_box([Paragraph(_clean(g["label"]), st["h3"]), Spacer(1, 5),
                                                     Paragraph(_clean(g["care_focus"]), st["body"]), Spacer(1, 3),
                                                     Paragraph(_clean(g["common_concerns"]), st["small"])],
                                                    width, CARD, border=LINE)])]

    advice = [[Paragraph(f"{i:02d}", st["label"]), Paragraph(_clean(t), st["body"])]
              for i, t in enumerate(result["advice"], 1)]
    story.append(KeepTogether([Paragraph("Advice for you", st["h2"]), _rows(advice, [10 * mm, width - 10 * mm], pad=5)]))

    routine = result["routine"]
    photos = product_photos or {}
    story += [KeepTogether([Paragraph("Your routine", st["h2"]), Paragraph("Use the steps in this order.", st["soft"])])]
    story += _routine_part("morning", routine["morning"], st, width, photos, source_name)
    story += _routine_part("evening", routine["evening"], st, width, photos, source_name)

    if routine["conflicts"]:
        story.append(Paragraph("Products to keep apart", st["h2"]))
        for c in routine["conflicts"]:
            story += [Spacer(1, 4), _box([Paragraph(_clean(c["reason"]), ParagraphStyle("cr", parent=st["strong"], textColor=WARN)),
                                          Paragraph(_clean(f"{c['advice']} ({' + '.join(c['products'])})"),
                                                    ParagraphStyle("ca", parent=st["small"], textColor=WARN))],
                                         width, CLAY_BG, pad=4 * mm)]

    # the footer already says "not a medical diagnosis" on every page, so keep only the advice to see a dermatologist
    disclaimer = re.sub(r"^SkinIQ gives general skincare guidance, not a medical diagnosis\.\s*", "", result["disclaimer"])
    story += [Spacer(1, 10), KeepTogether([Paragraph(_clean(disclaimer), st["small"])])]

    def page(canvas, doc_):
        canvas.saveState()
        left, right = doc_.leftMargin + 6, A4[0] - doc_.rightMargin - 6  # line up with the frame's content
        top = A4[1] - 12 * mm
        canvas.setFillColor(INK)
        canvas.setFont(f["bold"], 9)
        canvas.drawString(left, top, " ".join("SKINIQ"))
        canvas.setFont(f["sans"], 7.5)
        canvas.drawRightString(right, top, "   ".join(" ".join(w) for w in "PERSONALIZED KOREAN SKINCARE".split()))
        canvas.setStrokeColor(INK)
        canvas.setLineWidth(0.8)
        canvas.line(left, top - 3.5 * mm, right, top - 3.5 * mm)
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.6)
        canvas.line(left, 13 * mm, right, 13 * mm)
        canvas.setFillColor(INK_SOFT)
        canvas.setFont(f["sans"], 7.5)
        canvas.drawString(left, 9 * mm, "SkinIQ gives general skincare guidance, not a medical diagnosis")
        canvas.drawRightString(right, 9 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate("page", [Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height)],
                                       onPage=page)])
    doc.build(story)
    return buf.getvalue()
