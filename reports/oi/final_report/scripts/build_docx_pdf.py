#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Build DOCX from markdown report; convert to PDF via LibreOffice."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "OSD_Insight_Complete_Research_Report.md"
DOCX = ROOT / "OSD_Insight_Complete_Research_Report.docx"
PDF = ROOT / "OSD_Insight_Complete_Research_Report.pdf"


def set_narrow_margins(doc):
    for s in doc.sections:
        s.top_margin = Cm(2.0)
        s.bottom_margin = Cm(2.0)
        s.left_margin = Cm(2.2)
        s.right_margin = Cm(2.2)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr)
    run._r.append(fld_char2)


def parse_table(lines, start):
    """Return (rows, next_index) for a markdown table starting at start."""
    rows = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        line = lines[i].strip()
        if re.match(r"^\|[\s\-:|]+\|$", line):
            i += 1
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows.append(cells)
        i += 1
    return rows, i


def add_md_table(doc, rows):
    if not rows:
        return
    cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=cols)
    table.style = "Table Grid"
    for ri, row in enumerate(rows):
        for ci in range(cols):
            text = row[ci] if ci < len(row) else ""
            cell = table.rows[ri].cells[ci]
            cell.text = text
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
                    if ri == 0:
                        run.bold = True


def build():
    text = MD.read_text(encoding="utf-8")
    # strip YAML front matter
    if text.startswith("---"):
        text = re.sub(r"^---.*?---\s*", "", text, count=1, flags=re.S)

    doc = Document()
    set_narrow_margins(doc)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    # Title page
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("OSD-Insight")
    r.bold = True
    r.font.size = Pt(22)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Open-Set Detection: Experimental Insight and Analysis")
    r.font.size = Pt(14)
    for line in [
        "",
        "Tier A — Experimental Analysis",
        "Historical framework name: VSC-OSOD",
        "Visibility constant (vis ≡ 1): not an occlusion estimator",
        "Open Images V7 locked everyday-object subset",
        "Date: 2026-10-31",
        "",
        "Authoritative locked results: audit_corrections/results/",
        "Supplementary analyses: research_improvements/v1/",
    ]:
        p = doc.add_paragraph(line)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    lines = text.splitlines()
    i = 0
    # skip duplicate H1 title already on title page
    while i < len(lines) and not lines[i].startswith("# "):
        i += 1
    if i < len(lines) and lines[i].startswith("# "):
        i += 1

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("![") and "](" in line:
            m = re.search(r"!\[(.*?)\]\((.*?)\)", line)
            if m:
                caption, path = m.group(1), m.group(2)
                img = ROOT / path
                if img.exists():
                    doc.add_picture(str(img), width=Inches(6.2))
                    cap = doc.add_paragraph(caption)
                    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in cap.runs:
                        run.italic = True
                        run.font.size = Pt(9)
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            rows, i = parse_table(lines, i)
            add_md_table(doc, rows)
            doc.add_paragraph("")
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=3)
        elif line.startswith("---"):
            pass
        elif line.startswith("*") and line.endswith("*") and not line.startswith("**"):
            p = doc.add_paragraph(line.strip("*"))
            for run in p.runs:
                run.italic = True
                run.font.size = Pt(9)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            # basic bold/inline cleanup
            clean = line
            p = doc.add_paragraph()
            # split **bold**
            parts = re.split(r"(\*\*.*?\*\*)", clean)
            for part in parts:
                if part.startswith("**") and part.endswith("**"):
                    run = p.add_run(part[2:-2])
                    run.bold = True
                else:
                    p.add_run(part)
        i += 1

    # footer page numbers
    section = doc.sections[0]
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(fp)

    doc.save(DOCX)
    print("wrote", DOCX)

    # LibreOffice PDF
    cmd = [
        "soffice",
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(ROOT),
        str(DOCX),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout)
    print(r.stderr)
    if PDF.exists():
        print("wrote", PDF, PDF.stat().st_size)
    else:
        print("PDF missing; soffice exit", r.returncode)


if __name__ == "__main__":
    build()
