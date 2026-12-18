from rolefit_ai.schemas import CVData


def _contacts_line(cv: CVData) -> str:
    c = cv.contacts
    return " · ".join(p.strip() for p in [c.email, c.phone, c.location, *c.links] if p.strip())


def _skills(skills: list[str]) -> list[str]:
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
        lines += ["", f"## {cv.section_title('summary')}", cv.summary]
    if cv.skills:
        lines += ["", f"## {cv.section_title('skills')}", *_skills(cv.skills)]
    if cv.experience:
        lines += ["", f"## {cv.section_title('experience')}"]
        for exp in cv.experience:
            header = f"### {exp.title} — {exp.company}"
            lines += ["", header + (f" ({exp.period})" if exp.period else "")]
            lines += [f"- {b.text}" for b in exp.bullets]
    if cv.projects:
        lines += ["", f"## {cv.section_title('projects')}"]
        for p in cv.projects:
            lines += ["", f"### {p.name}" + (f" — {p.link}" if p.link else "")]
            if p.description:
                lines.append(p.description.text)
            lines += [f"- {b.text}" for b in p.bullets]
    for key, items in [
        ("education", cv.education),
        ("certifications", cv.certifications),
        ("languages", cv.languages),
    ]:
        if items:
            lines += ["", f"## {cv.section_title(key)}", *(f"- {i}" for i in items)]
    for section in cv.extra_sections:
        heading = section.title or cv.section_title("other")
        lines += ["", f"## {heading}", *(f"- {ln}" for ln in section.lines)]
    return "\n".join(lines).strip() + "\n"
