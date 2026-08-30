from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_BREAK
from docx.shared import Inches, Pt, RGBColor


ROOT = Path("/Users/nathansun/Documents/Structural Break Proj")
MD = ROOT / "ADIA_Project_Study_Guide.md"
DOCX = ROOT / "ADIA_Project_Study_Guide.docx"


def set_font(run, name="Arial", size=11, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def configure_styles(doc):
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12

    for style_name, size, color, before, after in [
        ("Title", 24, (0, 0, 0), 0, 4),
        ("Heading 1", 17, (0, 0, 0), 16, 6),
        ("Heading 2", 14, (67, 67, 67), 12, 4),
        ("Heading 3", 12, (67, 67, 67), 10, 3),
    ]:
        style = doc.styles[style_name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(*color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    if "Code Block" not in doc.styles:
        code_style = doc.styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
    else:
        code_style = doc.styles["Code Block"]
    code_style.font.name = "Courier New"
    code_style.font.size = Pt(9)
    code_style.paragraph_format.left_indent = Inches(0.18)
    code_style.paragraph_format.right_indent = Inches(0.08)
    code_style.paragraph_format.space_before = Pt(2)
    code_style.paragraph_format.space_after = Pt(6)
    code_style.paragraph_format.line_spacing = 1.0


def add_inline_code_paragraph(doc, line):
    p = doc.add_paragraph(style="Code Block")
    run = p.add_run(line)
    set_font(run, name="Courier New", size=9)


def add_table_from_markdown(doc, rows):
    parsed = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        parsed.append(cells)
    if len(parsed) < 2:
        return
    header = parsed[0]
    body = [r for r in parsed[2:] if len(r) == len(header)]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.autofit = True
    for i, text in enumerate(header):
        run = table.rows[0].cells[i].paragraphs[0].add_run(text)
        set_font(run, bold=True)
    for row in body:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            run = cells[i].paragraphs[0].add_run(text)
            set_font(run)
    doc.add_paragraph()


def build():
    doc = Document()
    configure_styles(doc)

    lines = MD.read_text().splitlines()
    in_code = False
    code_lines = []
    table_rows = []
    first_title = True

    def flush_code():
        nonlocal code_lines
        for code_line in code_lines:
            add_inline_code_paragraph(doc, code_line)
        code_lines = []

    def flush_table():
        nonlocal table_rows
        if table_rows:
            add_table_from_markdown(doc, table_rows)
            table_rows = []

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("```"):
            if in_code:
                flush_code()
                in_code = False
            else:
                flush_table()
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        if line.startswith("|") and line.endswith("|"):
            table_rows.append(line)
            continue
        flush_table()

        if not line.strip():
            continue

        if line == "---":
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(2)
            continue

        if line.startswith("# "):
            text = line[2:].strip()
            if first_title:
                p = doc.add_paragraph(style="Title")
                p.add_run(text)
                first_title = False
            else:
                doc.add_paragraph(text, style="Heading 1")
            continue
        if line.startswith("## "):
            doc.add_paragraph(line[3:].strip(), style="Heading 1")
            continue
        if line.startswith("### "):
            doc.add_paragraph(line[4:].strip(), style="Heading 2")
            continue

        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(line[2:].strip())
            continue

        if len(line) > 3 and line[0].isdigit() and ". " in line[:5]:
            p = doc.add_paragraph(style="List Number")
            p.add_run(line.split(". ", 1)[1])
            continue

        p = doc.add_paragraph()
        p.add_run(line)

    flush_table()
    if in_code:
        flush_code()

    doc.save(DOCX)
    print(DOCX)


if __name__ == "__main__":
    build()
