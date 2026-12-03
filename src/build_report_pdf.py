"""
Convert reports/report.md (with Markdown headings, tables, bullet lists,
code blocks, and embedded PNG figures) into a clean, academically formatted PDF:
reports/report.pdf using ReportLab.

Run from project root:
    python -m src.build_report_pdf
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_MD = PROJECT_ROOT / "reports" / "report.md"
REPORT_PDF = PROJECT_ROOT / "reports" / "report.pdf"


def escape_xml(text: str) -> str:
    """Escape XML entities while converting basic Markdown inline formatting safely."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Protect inline code spans `...` before bold/italic parsing so `*` inside code is untouched
    code_spans: List[str] = []

    def _stash_code(match: re.Match) -> str:
        code_spans.append(f"<font name='Courier' size='9'>{match.group(1)}</font>")
        return f"@@CODE{len(code_spans) - 1}@@"

    text = re.sub(r"`([^`]+)`", _stash_code, text)
    # Bold **...**
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # Italic *...*
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    # Restore code spans
    for idx, html in enumerate(code_spans):
        text = text.replace(f"@@CODE{idx}@@", html)
    return text


def add_page_number(canvas, doc) -> None:
    """Draw clean footer with course code and page number (skip cover page)."""
    page_num = canvas.getPageNumber()
    if page_num == 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2.0 * cm, 1.3 * cm, "CS4232 Machine Learning | Track A: Credit Default Prediction")
    canvas.drawRightString(A4[0] - 2.0 * cm, 1.3 * cm, f"Page {page_num}")
    canvas.restoreState()


def build_pdf(md_path: Path = REPORT_MD, pdf_path: Path = REPORT_PDF) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="CS4232 Credit Default Prediction Using Ensemble Machine Learning Techniques",
        author="BSc Computer Science Student — Academic City University",
    )

    styles = getSampleStyleSheet()
    style_h1 = ParagraphStyle(
        "CustomH1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#1a3a5c"),
        spaceBefore=14,
        spaceAfter=6,
    )
    style_h2 = ParagraphStyle(
        "CustomH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#244c73"),
        spaceBefore=11,
        spaceAfter=5,
    )
    style_h3 = ParagraphStyle(
        "CustomH3",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10.8,
        leading=14,
        textColor=colors.HexColor("#2f5f8a"),
        spaceBefore=8,
        spaceAfter=4,
    )
    style_body = ParagraphStyle(
        "CustomBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.8,
        leading=14.2,
        alignment=TA_JUSTIFY,
        spaceAfter=5,
    )
    style_bullet = ParagraphStyle(
        "CustomBullet",
        parent=style_body,
        leftIndent=14,
        firstLineIndent=-8,
        alignment=TA_LEFT,
        spaceAfter=3,
    )
    style_code = ParagraphStyle(
        "CustomCode",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=8.2,
        leading=10.5,
        backColor=colors.HexColor("#f4f6f8"),
        leftIndent=8,
        rightIndent=8,
        spaceBefore=4,
        spaceAfter=6,
    )
    style_caption = ParagraphStyle(
        "CustomCaption",
        parent=styles["Italic"],
        fontName="Helvetica-Oblique",
        fontSize=8.8,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#444444"),
        spaceBefore=2,
        spaceAfter=10,
    )
    style_table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        alignment=TA_LEFT,
    )
    style_table_header = ParagraphStyle(
        "TableHeader",
        parent=style_table_cell,
        fontName="Helvetica-Bold",
        textColor=colors.white,
    )

    story: List = []
    i = 0
    n = len(lines)
    max_img_width = A4[0] - 4.4 * cm

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Page break marker
        if stripped == "<!-- PAGEBREAK -->":
            story.append(PageBreak())
            i += 1
            continue

        # Horizontal rule
        if stripped == "---":
            story.append(HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#cccccc")))
            story.append(Spacer(1, 6))
            i += 1
            continue

        # Code block
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            story.append(Preformatted("\n".join(code_lines), style_code))
            continue

        # Image: ![caption](path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_match:
            caption, rel_path = img_match.group(1), img_match.group(2)
            img_path = (md_path.parent / rel_path).resolve()
            if img_path.exists():
                img = Image(str(img_path))
                iw, ih = img.drawWidth, img.drawHeight
                scale = min(max_img_width / iw, 10.5 * cm / ih, 1.0)
                img.drawWidth = iw * scale
                img.drawHeight = ih * scale
                img.hAlign = "CENTER"
                story.append(Spacer(1, 4))
                story.append(img)
                if caption:
                    story.append(Paragraph(escape_xml(caption), style_caption))
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            if len(table_lines) >= 2:
                rows = []
                for idx, tl in enumerate(table_lines):
                    # Skip separator row |---|---|
                    if idx == 1 and re.match(r"^\|[\s:\-\|]+\|$", tl):
                        continue
                    cells = [c.strip() for c in tl.strip("|").split("|")]
                    if idx == 0:
                        rows.append([Paragraph(escape_xml(c), style_table_header) for c in cells])
                    else:
                        rows.append([Paragraph(escape_xml(c), style_table_cell) for c in cells])
                if rows:
                    num_cols = len(rows[0])
                    col_w = (A4[0] - 4.0 * cm) / num_cols
                    tbl = Table(rows, colWidths=[col_w] * num_cols, repeatRows=1)
                    tbl.setStyle(
                        TableStyle(
                            [
                                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a5c")),
                                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fb")]),
                                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8e3")),
                                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                ("TOPPADDING", (0, 0), (-1, -1), 4),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                            ]
                        )
                    )
                    story.append(Spacer(1, 4))
                    story.append(tbl)
                    story.append(Spacer(1, 8))
            continue

        # Headings
        if stripped.startswith("# "):
            story.append(Paragraph(escape_xml(stripped[2:]), style_h1))
            i += 1
            continue
        if stripped.startswith("## "):
            story.append(Paragraph(escape_xml(stripped[3:]), style_h2))
            i += 1
            continue
        if stripped.startswith("### "):
            story.append(Paragraph(escape_xml(stripped[4:]), style_h3))
            i += 1
            continue

        # Bullets
        if stripped.startswith("- ") or stripped.startswith("* "):
            story.append(Paragraph("&bull; " + escape_xml(stripped[2:]), style_bullet))
            i += 1
            continue

        # Numbered lists
        num_match = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if num_match:
            story.append(Paragraph(f"<b>{num_match.group(1)}</b> " + escape_xml(num_match.group(2)), style_bullet))
            i += 1
            continue

        # Blank line
        if not stripped:
            story.append(Spacer(1, 4))
            i += 1
            continue

        # Normal paragraph (coalesce consecutive non-special lines)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "-", "*", "|", "```", "![", "---", "<!--"))
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        story.append(Paragraph(escape_xml(" ".join(para_lines)), style_body))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Generated PDF report: {pdf_path}")


if __name__ == "__main__":
    build_pdf()
