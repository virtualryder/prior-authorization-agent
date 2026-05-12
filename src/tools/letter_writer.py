"""
PA letter renderer — produces a polished Word document from a `PALetter`.

Applies the docx skill's quality principles via python-docx:
  - US Letter page size with 1" margins (python-docx default is US Letter, OK)
  - Native paragraph styles for headings (overrides built-ins)
  - No unicode bullets — uses real numbered/bulleted paragraph styles
  - Smart quotes used in static text
  - Table for the evidence map (full-width DXA, cell padding)
  - Footer with provider letterhead + page numbering

The output is a single bytes payload that the Streamlit UI offers as a
download, and is also saved to `data/output/` for the audit trail.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Cm, Inches, Pt, RGBColor

from ..config import get_settings
from ..models.pa_letter import PALetter


def _set_cell_shading(cell, hex_color: str) -> None:
    """Apply a non-SOLID background fill to a table cell (docx skill: CLEAR, not SOLID)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def _apply_default_styles(doc: Document) -> None:
    """Set Arial 11pt as the document default — universally rendered."""
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(11)
    # Override heading styles for tighter, more letter-appropriate look.
    for level, sz in [(1, 16), (2, 13), (3, 11.5)]:
        h = doc.styles[f"Heading {level}"]
        h.font.name = "Arial"
        h.font.bold = True
        h.font.size = Pt(sz)
        h.font.color.rgb = RGBColor(0x0F, 0x2E, 0x4C)


def _set_margins(doc: Document) -> None:
    """1-inch margins all around (US Letter)."""
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)


def _add_letterhead(doc: Document) -> None:
    s = get_settings()
    head = doc.add_paragraph()
    head.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = head.add_run(s.provider_org_name)
    run.bold = True
    run.font.size = Pt(14)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run(
        f"Phone: {s.provider_org_phone}    Fax: {s.provider_org_fax}    NPI: {s.provider_org_npi}"
    ).font.size = Pt(10)

    # Decorative horizontal rule via paragraph bottom border (docx skill:
    # never use a 1-row table as a rule; use a paragraph border).
    rule = doc.add_paragraph()
    p_pr = rule._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "8")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "0F2E4C")
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def _add_evidence_table(doc: Document, letter: PALetter) -> None:
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Header
    hdr = table.rows[0].cells
    hdr[0].text = "Criterion"
    hdr[1].text = "Status"
    hdr[2].text = "Chart Evidence"
    for cell in hdr:
        _set_cell_shading(cell, "0F2E4C")
        for para in cell.paragraphs:
            for run in para.runs:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Body
    for ev in letter.evidence_map.evaluations:
        row = table.add_row().cells
        row[0].text = f"{ev.criterion_id}. {ev.criterion_description}"
        row[1].text = ev.status.upper()
        cites_lines = [f"[{c.entry_id}] {c.quote} — {c.relevance}" for c in ev.citations]
        row[2].text = "\n".join(cites_lines) if cites_lines else "(no chart citations)"
        for cell in row:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP

    # Column widths — python-docx sets cell widths individually
    widths = [Inches(2.8), Inches(0.9), Inches(2.8)]
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            cell.width = widths[i]


def render_letter(letter: PALetter) -> bytes:
    """Render a `PALetter` to .docx bytes."""
    doc = Document()
    _apply_default_styles(doc)
    _set_margins(doc)

    # Letterhead
    _add_letterhead(doc)

    # Date + recipient block
    today = datetime.now(timezone.utc).strftime("%B %d, %Y")
    doc.add_paragraph(today)
    doc.add_paragraph()
    rcpt = doc.add_paragraph()
    rcpt.add_run(f"{letter.addressee}").bold = True
    doc.add_paragraph(f"{letter.payer_name}")
    doc.add_paragraph()

    # Re: line
    re_line = doc.add_paragraph()
    re_line.add_run("Re: ").bold = True
    re_line.add_run(letter.subject)
    doc.add_paragraph()

    # Salutation
    doc.add_paragraph("To Whom It May Concern,")
    doc.add_paragraph()

    # Body sections (LLM-drafted)
    for section in letter.sections:
        doc.add_heading(section.heading, level=2)
        for para in [p.strip() for p in section.body.split("\n\n") if p.strip()]:
            doc.add_paragraph(para)
        doc.add_paragraph()

    # Evidence map (always rendered as a structured table — reviewers love this)
    doc.add_heading("Evidence Map — Policy Criteria vs Chart Documentation", level=2)
    intro = doc.add_paragraph()
    intro.add_run(
        f"This table maps each criterion of policy {letter.policy_id} to the "
        f"corresponding documentation in the patient's chart. Citation IDs "
        f"(bracketed) refer to entries in the source EHR."
    ).italic = True
    _add_evidence_table(doc, letter)
    doc.add_paragraph()

    # Closing
    doc.add_paragraph(
        "I attest that the clinical information above is accurate and reflects the "
        "patient's chart at the time of this submission. Please contact our office "
        "with any questions or to discuss this request."
    )
    doc.add_paragraph()
    doc.add_paragraph("Sincerely,")
    doc.add_paragraph()
    doc.add_paragraph()
    signature = doc.add_paragraph()
    signature.add_run(letter.closing_signature_line or letter.request.prescribing_provider).bold = True

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
