import re

from rolefit_ai.schemas import (
    Contacts,
    CVData,
    ExtractedCV,
    ExtractedExperience,
    ExtractedProject,
    ExtraSection,
)

_CANONICAL_SECTIONS: dict[str, str] = {
    "summary": "summary",
    "professional summary": "summary",
    "profile": "summary",
    "about": "summary",
    "about me": "summary",
    "objective": "summary",
    "про себе": "summary",
    "резюме": "summary",
    "skills": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "tech stack": "skills",
    "technologies": "skills",
    "навички": "skills",
    "технічні навички": "skills",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment": "experience",
    "employment history": "experience",
    "career history": "experience",
    "досвід": "experience",
    "досвід роботи": "experience",
    "projects": "projects",
    "personal projects": "projects",
    "pet projects": "projects",
    "open source": "projects",
    "selected projects": "projects",
    "проєкти": "projects",
    "проекти": "projects",
    "education": "education",
    "academic background": "education",
    "освіта": "education",
    "certifications": "certifications",
    "certificates": "certifications",
    "licenses": "certifications",
    "licenses & certifications": "certifications",
    "сертифікати": "certifications",
    "сертифікація": "certifications",
    "languages": "languages",
    "мови": "languages",
}

_EXTRA_SECTIONS = {
    "awards",
    "honors",
    "publications",
    "volunteering",
    "interests",
    "courses",
    "achievements",
    "досягнення",
    "нагороди",
    "курси",
    "публікації",
}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")
_URL_RE = re.compile(
    r"(?:https?://\S+|(?:www\.|github\.com/|linkedin\.com/|gitlab\.com/|t\.me/)\S+)",
    re.IGNORECASE,
)
_PERIOD_TRAIL_RE = re.compile(r"^(.*?)\s*\(([^()]*\d{4}[^()]*)\)\s*$")
_PERIOD_LINE_RE = re.compile(
    r"^(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+)?\d{4}\s*[-–—]\s*"
    r"(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+)?(?:\d{4}|present|current|now|дотепер)$",
    re.IGNORECASE,
)
_MD_H2_RE = re.compile(r"^##\s+(.+)$")


def _strip_md(text: str) -> str:
    s = text.strip()
    if s.startswith("**") and s.endswith("**") and len(s) > 4:
        s = s[2:-2].strip()
    return s


def _match_heading(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("- "):
        return None
    md_match = _MD_H2_RE.match(stripped)
    candidate = md_match.group(1) if md_match else stripped.lstrip("#").strip()
    candidate = _strip_md(candidate).rstrip(":").strip()
    key = candidate.lower()
    if key in _CANONICAL_SECTIONS:
        return _CANONICAL_SECTIONS[key], candidate
    if key in _EXTRA_SECTIONS or (md_match is not None and not stripped.startswith("###")):
        return "extra", candidate
    return None


def _is_contact_token(token: str) -> bool:
    return bool(_EMAIL_RE.search(token) or _URL_RE.search(token) or _PHONE_RE.fullmatch(token))


def _parse_header(lines: list[str]) -> tuple[str, str, Contacts, str, int]:
    name = ""
    headline = ""
    contacts = Contacts()
    summary_parts: list[str] = []
    accounted = 0

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# "):
            if not name:
                name = _strip_md(line[2:])
                accounted += 1
                continue
        parts = [p.strip() for p in re.split(r"\s*[·|]\s*", line) if p.strip()]
        if any(_is_contact_token(p) for p in parts):
            accounted += 1
            for idx, part in enumerate(parts):
                rest = part
                for rx, kind in ((_EMAIL_RE, "email"), (_URL_RE, "url"), (_PHONE_RE, "phone")):
                    for m in rx.finditer(rest):
                        val = m.group(0).strip()
                        if kind == "email" and not contacts.email:
                            contacts.email = val
                        elif kind == "url":
                            contacts.links.append(val)
                        elif kind == "phone" and not contacts.phone:
                            contacts.phone = val
                    rest = rx.sub(" ", rest)
                leftover = _strip_md(re.sub(r"\s+", " ", rest).strip())
                if not leftover:
                    continue
                if idx == 0 and not name and len(leftover) <= 100:
                    name = leftover
                elif idx == 0 and not headline and len(leftover) <= 100:
                    headline = leftover
                elif not contacts.location:
                    contacts.location = leftover
            continue

        clean = _strip_md(line.lstrip("#").strip())
        if not name:
            name = clean
            accounted += 1
        elif not headline and len(clean) <= 100 and "." not in clean:
            headline = clean
            accounted += 1
        else:
            summary_parts.append(clean)
            accounted += 1

    return name, headline, contacts, " ".join(summary_parts), accounted


def _parse_skills(lines: list[str]) -> tuple[list[str], int]:
    skills: list[str] = []
    accounted = 0
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        accounted += 1
        text = line.removeprefix("- ").strip()
        if ":" in text:
            skills.append(text)
        else:
            for item in re.split(r"\s*[,;·|]\s*", text):
                if item.strip():
                    skills.append(item.strip())
    return skills, accounted


def _split_experience_header(line: str) -> tuple[str, str, str] | None:
    clean = _strip_md(line.lstrip("#").strip())
    period = ""
    if m := _PERIOD_TRAIL_RE.match(clean):
        clean, period = m.group(1).strip(), m.group(2).strip()

    if " | " in clean:
        parts = [p.strip() for p in clean.split("|") if p.strip()]
        if len(parts) >= 2:
            if len(parts) >= 3 and not period:
                return parts[0], parts[1], parts[2]
            return parts[0], parts[1], period

    for sep in (" — ", " – ", " - ", " @ ", " at "):
        if sep in clean:
            left, right = clean.split(sep, 1)
            if left.strip() and right.strip():
                return left.strip(), right.strip(), period
    return None


def _parse_experience(lines: list[str]) -> tuple[list[ExtractedExperience], int] | None:
    items: list[ExtractedExperience] = []
    pending_title: str | None = None
    accounted = 0

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("- "):
            bullet = line[2:].strip()
            if not items or not bullet:
                return None
            items[-1].bullets.append(bullet)
            accounted += 1
            continue

        clean = _strip_md(line.lstrip("#").strip())
        if _PERIOD_LINE_RE.match(clean):
            if items and not items[-1].period:
                items[-1].period = clean
                accounted += 1
                continue
            return None

        if parsed := _split_experience_header(line):
            title, company, period = parsed
            items.append(ExtractedExperience(title=title, company=company, period=period))
            pending_title = None
            accounted += 1
            continue

        if pending_title is None:
            pending_title = clean
            accounted += 1
        else:
            company = clean
            period = ""
            if m := _PERIOD_TRAIL_RE.match(company):
                company, period = m.group(1).strip(), m.group(2).strip()
            items.append(ExtractedExperience(title=pending_title, company=company, period=period))
            pending_title = None
            accounted += 1

    if pending_title is not None:
        return None
    return items, accounted


def _parse_projects(lines: list[str]) -> tuple[list[ExtractedProject], int]:
    projects: list[ExtractedProject] = []
    accounted = 0
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("- "):
            if not projects:
                continue
            projects[-1].bullets.append(line[2:].strip())
            accounted += 1
            continue

        clean = _strip_md(line.lstrip("#").strip())
        is_heading = line.startswith("###")
        if is_heading or not projects or projects[-1].bullets:
            name, link = clean, ""
            for sep in (" — ", " – ", " - ", " | "):
                if sep in clean:
                    left, right = clean.split(sep, 1)
                    if _URL_RE.search(right.strip()):
                        name, link = left.strip(), right.strip()
                        break
            projects.append(ExtractedProject(name=name, link=link))
            accounted += 1
        elif not projects[-1].description:
            projects[-1].description = clean
            accounted += 1
        else:
            projects[-1].description = f"{projects[-1].description} {clean}"
            accounted += 1
    return projects, accounted


def _parse_list(lines: list[str]) -> tuple[list[str], int]:
    out: list[str] = []
    accounted = 0
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        out.append(line.removeprefix("- ").strip())
        accounted += 1
    return out, accounted


def parse_cv_fast(cv_text: str) -> CVData | None:
    lines = cv_text.splitlines()
    non_empty_total = sum(1 for ln in lines if ln.strip())
    if non_empty_total == 0:
        return None

    header_lines: list[str] = []
    sections: list[tuple[str, str, list[str]]] = []
    current_kind: str | None = None
    current_title = ""
    current_lines: list[str] = []
    heading_count = 0

    for line in lines:
        if matched := _match_heading(line):
            if current_kind is not None:
                sections.append((current_kind, current_title, current_lines))
            current_kind, current_title = matched
            current_lines = []
            heading_count += 1
        elif current_kind is None:
            header_lines.append(line)
        else:
            current_lines.append(line)

    if current_kind is not None:
        sections.append((current_kind, current_title, current_lines))

    canonical_count = sum(1 for kind, _, _ in sections if kind != "extra")
    if canonical_count < 2:
        return None

    name, headline, contacts, header_summary, accounted = _parse_header(header_lines)
    accounted += heading_count
    if not name.strip() and contacts.is_empty():
        return None

    summary_parts: list[str] = []
    skills: list[str] = []
    experience: list[ExtractedExperience] = []
    projects: list[ExtractedProject] = []
    education: list[str] = []
    certifications: list[str] = []
    languages: list[str] = []
    extra_sections: list[ExtraSection] = []
    section_titles: dict[str, str] = {}

    for kind, title, sec_lines in sections:
        if kind != "extra" and title.strip():
            section_titles.setdefault(kind, title.strip())
        if kind == "summary":
            items, used = _parse_list(sec_lines)
            summary_parts.extend(items)
            accounted += used
        elif kind == "skills":
            items, used = _parse_skills(sec_lines)
            skills.extend(items)
            accounted += used
        elif kind == "experience":
            parsed = _parse_experience(sec_lines)
            if parsed is None:
                return None
            items, used = parsed
            experience.extend(items)
            accounted += used
        elif kind == "projects":
            items, used = _parse_projects(sec_lines)
            projects.extend(items)
            accounted += used
        elif kind == "education":
            items, used = _parse_list(sec_lines)
            education.extend(items)
            accounted += used
        elif kind == "certifications":
            items, used = _parse_list(sec_lines)
            certifications.extend(items)
            accounted += used
        elif kind == "languages":
            items, used = _parse_list(sec_lines)
            languages.extend(items)
            accounted += used
        else:
            items, used = _parse_list(sec_lines)
            if items:
                extra_sections.append(ExtraSection(title=title, lines=items))
            accounted += used

    has_exp_bullets = bool(experience) and any(e.bullets for e in experience)
    has_proj_bullets = not experience and bool(projects) and any(p.bullets for p in projects)
    if not (has_exp_bullets or has_proj_bullets):
        return None
    if any(not e.title.strip() or not e.company.strip() for e in experience):
        return None
    if any(not e.bullets and not e.period.strip() for e in experience):
        return None
    if accounted / non_empty_total < 0.75:
        return None

    summary = " ".join(summary_parts) if summary_parts else header_summary
    return CVData.from_extracted(
        ExtractedCV(
            name=name,
            headline=headline,
            contacts=contacts,
            summary=summary,
            skills=skills,
            experience=experience,
            projects=projects,
            education=education,
            certifications=certifications,
            languages=languages,
            extra_sections=extra_sections,
        ),
        section_titles=section_titles,
    )
