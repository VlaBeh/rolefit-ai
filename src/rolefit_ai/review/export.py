import html
import io

from rolefit_ai.schemas import CVData

_PDF_CSS = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.4; color: #111827; }
h1 { font-size: 18pt; margin: 0 0 2pt 0; color: #0f172a; }
.headline { font-size: 10.5pt; font-weight: bold; color: #334155; margin: 0 0 3pt 0; }
.contacts { font-size: 9pt; color: #475569; margin: 0 0 10pt 0; }
h2 {
  font-size: 11.5pt; color: #0f172a; margin: 12pt 0 4pt 0;
  border-bottom: 1pt solid #cbd5e1; padding-bottom: 2pt;
}
h3 { font-size: 10pt; color: #1e293b; margin: 7pt 0 2pt 0; }
p { margin: 2pt 0 5pt 0; }
ul { margin: 2pt 0 6pt 0; padding-left: 16pt; }
li { margin: 1.5pt 0; }
"""


def _contacts_line(cv: CVData) -> str:
    c = cv.contacts
    return " · ".join(p.strip() for p in [c.email, c.phone, c.location, *c.links] if p.strip())


def _cv_html(cv: CVData) -> str:
    esc = html.escape
    parts: list[str] = []
    if cv.name:
        parts.append(f"<h1>{esc(cv.name)}</h1>")
    if cv.headline:
        parts.append(f'<p class="headline">{esc(cv.headline)}</p>')
    if contacts := _contacts_line(cv):
        parts.append(f'<p class="contacts">{esc(contacts)}</p>')
    if cv.summary:
        parts.append(f"<h2>{esc(cv.section_title('summary'))}</h2><p>{esc(cv.summary)}</p>")
    if cv.skills:
        skills_title = esc(cv.section_title("skills"))
        if any(":" in s for s in cv.skills):
            items = "".join(f"<li>{esc(s)}</li>" for s in cv.skills)
            parts.append(f"<h2>{skills_title}</h2><ul>{items}</ul>")
        else:
            parts.append(f"<h2>{skills_title}</h2><p>{esc(', '.join(cv.skills))}</p>")
    if cv.experience:
        parts.append(f"<h2>{esc(cv.section_title('experience'))}</h2>")
        for exp in cv.experience:
            period = f" ({esc(exp.period)})" if exp.period else ""
            parts.append(f"<h3>{esc(exp.title)} — {esc(exp.company)}{period}</h3>")
            if exp.bullets:
                bullets = "".join(f"<li>{esc(b.text)}</li>" for b in exp.bullets)
                parts.append(f"<ul>{bullets}</ul>")
    if cv.projects:
        parts.append(f"<h2>{esc(cv.section_title('projects'))}</h2>")
        for proj in cv.projects:
            link = f" — {esc(proj.link)}" if proj.link else ""
            parts.append(f"<h3>{esc(proj.name)}{link}</h3>")
            if proj.description:
                parts.append(f"<p>{esc(proj.description.text)}</p>")
            if proj.bullets:
                bullets = "".join(f"<li>{esc(b.text)}</li>" for b in proj.bullets)
                parts.append(f"<ul>{bullets}</ul>")
    for key, items in [
        ("education", cv.education),
        ("certifications", cv.certifications),
        ("languages", cv.languages),
    ]:
        if items:
            li = "".join(f"<li>{esc(item)}</li>" for item in items)
            parts.append(f"<h2>{esc(cv.section_title(key))}</h2><ul>{li}</ul>")
    for section in cv.extra_sections:
        title = esc(section.title or cv.section_title("other"))
        li = "".join(f"<li>{esc(line)}</li>" for line in section.lines)
        parts.append(f"<h2>{title}</h2><ul>{li}</ul>")
    return "".join(parts) or "<p></p>"


def render_pdf(cv: CVData) -> bytes:
    import pymupdf

    story = pymupdf.Story(html=_cv_html(cv), user_css=_PDF_CSS)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (48, 48, -48, -48)
    more = 1
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()


def render_docx(cv: CVData) -> bytes:
    import docx
    from docx.shared import Inches, Pt, RGBColor

    doc = docx.Document()
    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)

    def add_heading(text: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(12)
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    def add_bullet(text: str) -> None:
        p = doc.add_paragraph(text, style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)

    if cv.name:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(cv.name)
        run.bold = True
        run.font.size = Pt(18)
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    if cv.headline:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(cv.headline)
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    if contacts := _contacts_line(cv):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(contacts)
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    if cv.summary:
        add_heading(cv.section_title("summary"))
        p = doc.add_paragraph(cv.summary)
        p.paragraph_format.space_after = Pt(4)

    if cv.skills:
        add_heading(cv.section_title("skills"))
        if any(":" in s for s in cv.skills):
            for s in cv.skills:
                add_bullet(s)
        else:
            p = doc.add_paragraph(", ".join(cv.skills))
            p.paragraph_format.space_after = Pt(4)

    if cv.experience:
        add_heading(cv.section_title("experience"))
        for exp in cv.experience:
            header = f"{exp.title} — {exp.company}" + (f" ({exp.period})" if exp.period else "")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(header)
            run.bold = True
            for b in exp.bullets:
                add_bullet(b.text)

    if cv.projects:
        add_heading(cv.section_title("projects"))
        for proj in cv.projects:
            header = proj.name + (f" — {proj.link}" if proj.link else "")
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(header)
            run.bold = True
            if proj.description:
                dp = doc.add_paragraph(proj.description.text)
                dp.paragraph_format.space_after = Pt(2)
            for b in proj.bullets:
                add_bullet(b.text)

    for key, items in [
        ("education", cv.education),
        ("certifications", cv.certifications),
        ("languages", cv.languages),
    ]:
        if items:
            add_heading(cv.section_title(key))
            for item in items:
                add_bullet(item)

    for section in cv.extra_sections:
        add_heading(section.title or cv.section_title("other"))
        for line in section.lines:
            add_bullet(line)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
