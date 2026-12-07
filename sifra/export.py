"""PDF (ReportLab) and Word (python-docx) exporters + Markdown bundle.

Export is gated: callers must pass approved=True (checked again here, like the original).
"""
from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from datetime import datetime
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, HRFlowable, ListFlowable, ListItem, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer,
)

from .config import TABS, TAB_META
from .textutils import parse_blocks, strip_markdown, transcript_paragraphs

INK = colors.HexColor("#1a1a1a")
FOREST = colors.HexColor("#1e293b")
CHARCOAL = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748b")
TERRACOTTA = colors.HexColor("#b84a24")
BRONZE = colors.HexColor("#a9865b")
LINE = colors.HexColor("#e5e3dc")
SUCCESS = colors.HexColor("#4f6f52")


class NotApprovedError(RuntimeError):
    pass


@dataclass
class ExportPayload:
    documents: dict[str, str]
    topic: str
    source_name: str
    approved: bool
    date: datetime


def file_stem(topic: str, date: datetime) -> str:
    base = re.sub(r"[^\w\s-]", "", topic.lower().encode("ascii", "ignore").decode())
    base = re.sub(r"[\s_]+", "-", base)
    base = re.sub(r"-+", "-", base).strip("-")[:64]
    return f"sifra-one-{base or 'learning-material'}-{date:%Y-%m-%d}"


def _require_approval(p: ExportPayload):
    if not p.approved:
        raise NotApprovedError("Approve the learning material before exporting it.")


def _date_label(d: datetime) -> str:
    return f"{d.day} {d:%B %Y}"


# ====================================================================== PDF
_FONTS_READY: dict[str, str] | None = None


def _fonts() -> dict[str, str]:
    """Prefer DejaVu (full Unicode: Hindi-Latin diacritics, Greek, Cyrillic ...) when present,
    otherwise fall back to the built-in Times/Helvetica pair."""
    global _FONTS_READY
    if _FONTS_READY:
        return _FONTS_READY
    dirs = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu",
            "/Library/Fonts", os.path.expanduser("~/.fonts"), "C:/Windows/Fonts"]
    names = {
        "SifraSans": "DejaVuSans.ttf", "SifraSans-B": "DejaVuSans-Bold.ttf",
        "SifraSans-I": "DejaVuSans-Oblique.ttf", "SifraSans-BI": "DejaVuSans-BoldOblique.ttf",
        "SifraSerif": "DejaVuSerif.ttf", "SifraSerif-B": "DejaVuSerif-Bold.ttf",
        "SifraSerif-I": "DejaVuSerif-Italic.ttf", "SifraSerif-BI": "DejaVuSerif-BoldItalic.ttf",
    }
    found = {}
    for reg, fname in names.items():
        for d in dirs:
            path = os.path.join(d, fname)
            if os.path.exists(path):
                found[reg] = path
                break
    if len(found) == len(names):
        for reg, path in found.items():
            pdfmetrics.registerFont(TTFont(reg, path))
        for fam in ("SifraSans", "SifraSerif"):
            pdfmetrics.registerFontFamily(
                fam, normal=fam, bold=f"{fam}-B", italic=f"{fam}-I", boldItalic=f"{fam}-BI")
        _FONTS_READY = {"sans": "SifraSans", "sans_b": "SifraSans-B",
                        "serif": "SifraSerif", "serif_b": "SifraSerif-B", "serif_i": "SifraSerif-I"}
    else:
        _FONTS_READY = {"sans": "Helvetica", "sans_b": "Helvetica-Bold",
                        "serif": "Times-Roman", "serif_b": "Times-Bold", "serif_i": "Times-Italic"}
    return _FONTS_READY


def _inline_xml(tokens) -> str:
    out = []
    for t in tokens:
        s = escape(t.text)
        if t.bold:
            s = f"<b>{s}</b>"
        if t.italic:
            s = f"<i>{s}</i>"
        out.append(s)
    return "".join(out)


def _styles():
    f = _fonts()
    base = dict(textColor=INK, alignment=TA_LEFT)
    return {
        "body": ParagraphStyle("body", fontName=f["sans"], fontSize=10.2, leading=16.2,
                               spaceAfter=7, **base),
        "h1": ParagraphStyle("h1", fontName=f["serif"], fontSize=23, leading=27, spaceBefore=4,
                             spaceAfter=10, textColor=FOREST),
        "h2": ParagraphStyle("h2", fontName=f["serif"], fontSize=16.5, leading=20, spaceBefore=15,
                             spaceAfter=6, textColor=CHARCOAL),
        "h3": ParagraphStyle("h3", fontName=f["serif_b"], fontSize=13, leading=17, spaceBefore=11,
                             spaceAfter=4, textColor=CHARCOAL),
        "quote": ParagraphStyle("quote", fontName=f["serif_i"], fontSize=11.5, leading=17,
                                leftIndent=12, borderPadding=(2, 0, 2, 8), textColor=colors.HexColor("#485568"),
                                spaceBefore=4, spaceAfter=9),
        "li": ParagraphStyle("li", fontName=f["sans"], fontSize=10.2, leading=15.5, textColor=INK),
        "eyebrow": ParagraphStyle("eyebrow", fontName=f["sans_b"], fontSize=7.5, leading=10,
                                  textColor=BRONZE, spaceAfter=2),
        "sec_title": ParagraphStyle("sec_title", fontName=f["serif"], fontSize=26, leading=30,
                                    textColor=FOREST, spaceAfter=6),
    }


def _block_flowables(md: str, st, *, plain: bool = False):
    flow = []
    if plain:
        for p in transcript_paragraphs(md):
            flow.append(Paragraph(escape(p), st["body"]))
        return flow
    blocks = parse_blocks(md)
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b.kind in ("bullet", "number"):
            kind, items = b.kind, []
            while i < len(blocks) and blocks[i].kind == kind:
                items.append(ListItem(Paragraph(_inline_xml(blocks[i].tokens), st["li"]), leftIndent=14))
                i += 1
            flow.append(ListFlowable(
                items, bulletType="bullet" if kind == "bullet" else "1",
                bulletColor=TERRACOTTA, bulletFontName=_fonts()["sans_b"], bulletFontSize=11 if kind == "bullet" else 9.5,
                start="•" if kind == "bullet" else None, leftIndent=14, spaceAfter=7))
            continue
        if b.kind == "heading":
            flow.append(Paragraph(_inline_xml(b.tokens), st[f"h{b.level}"]))
        elif b.kind == "quote":
            flow.append(Paragraph(_inline_xml(b.tokens), st["quote"]))
        elif b.kind == "rule":
            flow.append(HRFlowable(width="100%", thickness=0.5, color=LINE, spaceBefore=6, spaceAfter=8))
        else:
            flow.append(Paragraph(_inline_xml(b.tokens), st["body"]))
        i += 1
    return flow


class _SifraDoc(BaseDocTemplate):
    def __init__(self, buf, payload: ExportPayload):
        super().__init__(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                         topMargin=24 * mm, bottomMargin=20 * mm,
                         title=f"Sifra One - {payload.topic}", author="Sifra One Teacher Companion")
        self.payload = payload
        self.section_label = ""
        w, h = A4
        frame = Frame(self.leftMargin, self.bottomMargin, w - 36 * mm, h - 44 * mm, id="body")
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame], onPage=self._cover),
            PageTemplate(id="body", frames=[frame], onPageEnd=self._body),
        ])

    def _cover(self, canvas, doc):
        w, h = A4
        canvas.saveState()
        canvas.setFillColor(FOREST)
        canvas.rect(0, h - 10 * mm, w, 10 * mm, stroke=0, fill=1)
        canvas.setFillColor(TERRACOTTA)
        canvas.rect(0, h - 10.8 * mm, w, 0.8 * mm, stroke=0, fill=1)
        canvas.restoreState()

    def _body(self, canvas, doc):
        w, h = A4
        f = _fonts()
        canvas.saveState()
        canvas.setFont(f["sans"], 6.4)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, h - 12 * mm, "SIFRA TEACHER COMPANION")
        canvas.drawRightString(w - 18 * mm, h - 12 * mm, self.section_label.upper())
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.3)
        canvas.line(18 * mm, h - 15 * mm, w - 18 * mm, h - 15 * mm)
        canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
        label = "Approved by teacher" if self.payload.approved else "Draft"
        canvas.drawString(18 * mm, 10 * mm, f"{self.payload.topic[:70]}  ·  {label}")
        canvas.drawRightString(w - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()


class _SectionMarker(Paragraph):
    """Zero-height flowable that updates the running header label."""

    def __init__(self, label):
        super().__init__("", ParagraphStyle("m", fontSize=1, leading=1))
        self._label = label

    def draw(self):
        self.canv._doctemplate.section_label = self._label  # type: ignore[attr-defined]

    def wrap(self, aw, ah):
        self.canv._doctemplate.section_label = self._label  # type: ignore[attr-defined]
        return (0, 0)


def export_pdf(p: ExportPayload) -> bytes:
    _require_approval(p)
    st = _styles()
    buf = io.BytesIO()
    doc = _SifraDoc(buf, p)
    f = _fonts()
    story = [Spacer(1, 38 * mm),
             Paragraph("SIFRA TEACHER COMPANION", st["eyebrow"]),
             Paragraph(escape(p.topic), ParagraphStyle(
                 "cover_title", fontName=f["serif"], fontSize=36, leading=40, textColor=FOREST,
                 spaceAfter=14)),
             HRFlowable(width=40, thickness=2, color=TERRACOTTA, spaceAfter=16, hAlign="LEFT"),
             Paragraph("Learning material prepared from a lecture recording", ParagraphStyle(
                 "cover_sub", fontName=f["serif_i"], fontSize=14, leading=19, textColor=CHARCOAL,
                 spaceAfter=40)),
             Paragraph(f"<b>Source</b> &nbsp; {escape(p.source_name)}", st["body"]),
             Paragraph(f"<b>Prepared</b> &nbsp; {_date_label(p.date)}", st["body"]),
             Paragraph("<b>Status</b> &nbsp; <font color='#4f6f52'>Reviewed and approved by the teacher</font>",
                       st["body"]),
             Spacer(1, 16),
             Paragraph("<b>Contents</b>", st["body"])]
    for n, tab in enumerate(TABS, 1):
        story.append(Paragraph(f"{n:02d} &nbsp; {escape(TAB_META[tab].export_label)}", st["body"]))
    story.append(NextPageTemplate("body"))
    for tab in TABS:
        meta = TAB_META[tab]
        story += [PageBreak(), _SectionMarker(meta.export_label),
                  Paragraph(meta.export_eyebrow.upper(), st["eyebrow"]),
                  Paragraph(escape(meta.export_label), st["sec_title"]),
                  HRFlowable(width="100%", thickness=0.5, color=LINE, spaceAfter=10)]
        story += _block_flowables(p.documents.get(tab, ""), st, plain=(tab == "transcript"))
    doc.build(story)
    return buf.getvalue()


# ====================================================================== DOCX
def _add_page_number(paragraph):
    run = paragraph.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def _style_run(run, *, size=None, color=None, bold=None, italic=None, font=None):
    if size:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if font:
        run.font.name = font
        run._element.rPr.rFonts.set(qn("w:eastAsia"), font)


def _tokens_to_para(par, tokens, size=10.5):
    for t in tokens:
        r = par.add_run(t.text)
        _style_run(r, size=size, bold=t.bold or None, italic=t.italic or None)


def export_docx(p: ExportPayload) -> bytes:
    _require_approval(p)
    d = Document()
    sec = d.sections[0]
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Pt(54))
    normal = d.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.3

    hp = sec.header.paragraphs[0]
    _style_run(hp.add_run("SIFRA TEACHER COMPANION"), size=7, color="64748B", bold=True)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _style_run(fp.add_run(f"{p.topic[:60]}  ·  Page "), size=8, color="64748B")
    _add_page_number(fp)

    # cover
    for _ in range(5):
        d.add_paragraph()
    _style_run(d.add_paragraph().add_run("SIFRA TEACHER COMPANION"), size=9, color="A9865B", bold=True)
    tp = d.add_paragraph()
    _style_run(tp.add_run(p.topic), size=32, color="1E293B", font="Georgia")
    _style_run(d.add_paragraph().add_run("Learning material prepared from a lecture recording"),
               size=13, color="334155", italic=True, font="Georgia")
    d.add_paragraph()
    for label, value, color in (("Source", p.source_name, "1A1A1A"), ("Prepared", _date_label(p.date), "1A1A1A"),
                                ("Status", "Reviewed and approved by the teacher", "4F6F52")):
        par = d.add_paragraph()
        _style_run(par.add_run(f"{label}   "), bold=True, size=10.5)
        _style_run(par.add_run(value), size=10.5, color=color)
    d.add_paragraph()
    _style_run(d.add_paragraph().add_run("Contents"), bold=True, size=11)
    for n, tab in enumerate(TABS, 1):
        _style_run(d.add_paragraph().add_run(f"{n:02d}   {TAB_META[tab].export_label}"), size=10.5)

    for tab in TABS:
        meta = TAB_META[tab]
        d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        _style_run(d.add_paragraph().add_run(meta.export_eyebrow.upper()), size=8, color="A9865B", bold=True)
        _style_run(d.add_paragraph().add_run(meta.export_label), size=24, color="1E293B", font="Georgia")
        md = p.documents.get(tab, "")
        if tab == "transcript":
            for para in transcript_paragraphs(md):
                _style_run(d.add_paragraph().add_run(para), size=10.5)
            continue
        counter = 0
        for b in parse_blocks(md):
            if b.kind == "heading":
                sizes = {1: 20, 2: 15, 3: 12.5}
                par = d.add_paragraph()
                par.paragraph_format.space_before = Pt(12)
                par.paragraph_format.keep_with_next = True
                _tokens_to_para(par, b.tokens, sizes[b.level])
                for r in par.runs:
                    _style_run(r, color="1E293B" if b.level == 1 else "334155", font="Georgia")
                    if b.level == 3:
                        r.bold = True
                counter = 0
            elif b.kind == "bullet":
                _tokens_to_para(d.add_paragraph(style="List Bullet"), b.tokens)
            elif b.kind == "number":
                counter += 1
                par = d.add_paragraph(style="List Number")
                _tokens_to_para(par, b.tokens)
            elif b.kind == "quote":
                par = d.add_paragraph()
                par.paragraph_format.left_indent = Pt(18)
                _tokens_to_para(par, b.tokens, 11.5)
                for r in par.runs:
                    r.italic = True
            elif b.kind == "rule":
                d.add_paragraph("―" * 20)
            else:
                _tokens_to_para(d.add_paragraph(), b.tokens)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def export_markdown(p: ExportPayload) -> bytes:
    _require_approval(p)
    parts = [f"# {p.topic}\n", f"*Source:* {p.source_name}  \n*Prepared:* {_date_label(p.date)}  \n"
             f"*Status:* Reviewed and approved by the teacher\n"]
    for tab in TABS:
        parts.append(f"\n---\n\n## {TAB_META[tab].export_label}\n")
        parts.append(p.documents.get(tab, "").strip() + "\n")
    return "\n".join(parts).encode("utf-8")
