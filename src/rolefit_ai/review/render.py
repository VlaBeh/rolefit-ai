"""Render an approved CVData into Markdown. Every extracted section is preserved."""

from rolefit_ai.schemas import CVData


def _contacts_line(cv: CVData) -> str:
    c = cv.contacts
    return " · ".join(p.strip() for p in [c.email, c.phone, c.location, *c.links] if p.strip())


def _skills(skills: list[str]) -> list[str]:
    # Grouped skills ("Backend: Python, Django") read better as a list than one long line.
    if any(":" in s for s in skills):
        return [f"- {s}" for s in skills]
    return [", ".join(skills)]


def render_markdown(cv: CVData) -> str:
    lines: list[str] = []
    if cv.name:
        lines.append(f"# {cv.name}")
    if cv.headline:
        lines += ["", f"**{cv.headline}**"]
    if contacts := _contacts_line(cv):
        lines += ["", contacts]
    if cv.summary:
        lines += ["", "## Summary", cv.summary]
    if cv.skills:
        lines += ["", "## Skills", *_skills(cv.skills)]
    if cv.experience:
        lines += ["", "## Experience"]
        for exp in cv.experience:
            header = f"### {exp.title} — {exp.company}"
            lines += ["", header + (f" ({exp.period})" if exp.period else "")]
            lines += [f"- {b.text}" for b in exp.bullets]
    if cv.projects:
        lines += ["", "## Projects"]
        for p in cv.projects:
            lines += ["", f"### {p.name}" + (f" — {p.link}" if p.link else "")]
            if p.description:
                lines.append(p.description.text)
            lines += [f"- {b.text}" for b in p.bullets]
    for title, items in [
        ("Education", cv.education),
        ("Certifications", cv.certifications),
        ("Languages", cv.languages),
    ]:
        if items:
            lines += ["", f"## {title}", *(f"- {i}" for i in items)]
    for section in cv.extra_sections:
        lines += ["", f"## {section.title or 'Other'}", *(f"- {ln}" for ln in section.lines)]
    return "\n".join(lines).strip() + "\n"
