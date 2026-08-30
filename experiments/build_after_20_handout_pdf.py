from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path("/Users/nathansun/Documents/Structural Break Proj")
SOURCE = ROOT / "ADIA_After_20_Features_Handout.md"
OUT_DIR = ROOT / "output/pdf"
OUT_FILE = OUT_DIR / "ADIA_After_20_Features_Handout.pdf"


def inline_markup(text):
    parts = text.split("`")
    rendered = []
    for idx, part in enumerate(parts):
        escaped = escape(part)
        if idx % 2 == 1:
            rendered.append(
                '<font name="Courier" backColor="#f3f4f6" color="#111827">'
                f"{escaped}</font>"
            )
        else:
            rendered.append(escaped)
    return "".join(rendered)


def code_paragraph(lines, styles):
    escaped_lines = [escape(line) if line else " " for line in lines]
    body = "<br/>".join(escaped_lines)
    return Table(
        [[Paragraph(f'<font name="Courier">{body}</font>', styles["Code"])]],
        colWidths=[6.25 * inch],
        style=TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f8fa")),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#d0d7de")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        ),
        hAlign="LEFT",
    )


def build_styles():
    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#111827"),
            spaceAfter=18,
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#4b5563"),
            spaceAfter=16,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=23,
            textColor=colors.HexColor("#111827"),
            spaceBefore=14,
            spaceAfter=8,
            keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=15.2,
            textColor=colors.HexColor("#1f2937"),
            spaceAfter=6,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=15.2,
            textColor=colors.HexColor("#1f2937"),
            leftIndent=18,
            firstLineIndent=-10,
            spaceAfter=4,
        ),
        "Code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.2,
            leading=11,
            textColor=colors.HexColor("#111827"),
            wordWrap="CJK",
        ),
    }
    return styles


def parse_markdown(text, styles):
    story = []
    paragraph = []
    code_lines = []
    in_code = False

    def flush_paragraph():
        if paragraph:
            story.append(Paragraph(inline_markup(" ".join(paragraph)), styles["Body"]))
            paragraph.clear()

    def add_spacer(height=0.08):
        story.append(Spacer(1, height * inch))

    lines = text.splitlines()
    for raw_line in lines:
        line = raw_line.rstrip()

        if line.startswith("```"):
            if in_code:
                story.append(code_paragraph(code_lines, styles))
                add_spacer(0.08)
                code_lines = []
                in_code = False
            else:
                flush_paragraph()
                in_code = True
                code_lines = []
            continue

        if in_code:
            code_lines.append(line)
            continue

        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            add_spacer(0.035)
            continue

        if stripped == "---":
            flush_paragraph()
            add_spacer(0.05)
            continue

        if stripped.startswith("# "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[2:]), styles["H1"]))
            continue

        if stripped.startswith("## "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[3:]), styles["H1"]))
            continue

        if stripped.startswith("### "):
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped[4:]), styles["H2"]))
            continue

        if stripped.startswith("- "):
            flush_paragraph()
            story.append(Paragraph("- " + inline_markup(stripped[2:]), styles["Bullet"]))
            continue

        numbered_prefix = stripped.split(".", 1)
        if len(numbered_prefix) == 2 and numbered_prefix[0].isdigit():
            flush_paragraph()
            story.append(Paragraph(inline_markup(stripped), styles["Bullet"]))
            continue

        paragraph.append(stripped)

    flush_paragraph()
    return story


def draw_header_footer(canvas, doc):
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(colors.HexColor("#e5e7eb"))
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, height - 0.58 * inch, width - doc.rightMargin, height - 0.58 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6b7280"))
    canvas.drawString(doc.leftMargin, height - 0.43 * inch, "ADIA Structural Break - After The First 20 Features")
    canvas.drawRightString(width - doc.rightMargin, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    styles = build_styles()
    raw = SOURCE.read_text()

    title = [
        Spacer(1, 1.8 * inch),
        Paragraph("ADIA Structural Break", styles["Title"]),
        Paragraph("Everything After The First 20 Features", styles["Title"]),
        Paragraph("A plain-English handout for learning the current model system.", styles["Subtitle"]),
        Spacer(1, 0.4 * inch),
        code_paragraph(
            [
                "Current local best: 0.584388 TS-AUC / 58.4388%",
                "Uploaded submission #4 estimate: 0.584377 TS-AUC / 58.4377%",
            ],
            styles,
        ),
        PageBreak(),
    ]

    body = parse_markdown(raw, styles)
    story = title + body

    doc = BaseDocTemplate(
        str(OUT_FILE),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.72 * inch,
        title="ADIA Structural Break Handout",
        author="Codex",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=draw_header_footer)])
    doc.build(story)
    print(OUT_FILE)


if __name__ == "__main__":
    build_pdf()
