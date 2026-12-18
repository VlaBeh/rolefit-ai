import re
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, Field, field_validator

from rolefit_ai.language import DEFAULT_SECTION_TITLES, detect_cv_language


class SourceKind(StrEnum):
    CV = "cv"
    EXPERIENCE_NOTES = "experience_notes"
    GAP_ANSWER = "gap_answer"


class Evidence(BaseModel):
    source: SourceKind = Field(description="Which input the quote comes from.")
    quote: str = Field(description="Exact verbatim quote copied from that source.")


class Contacts(BaseModel):
    email: str = ""
    phone: str = ""
    location: str = ""
    links: list[str] = Field(
        default_factory=list, description="LinkedIn, GitHub, portfolio and other URLs, verbatim."
    )

    def is_empty(self) -> bool:
        return not (self.email or self.phone or self.location or self.links)


class ExtractedExperience(BaseModel):
    title: str
    company: str
    period: str = ""
    bullets: list[str] = Field(default_factory=list, description="Verbatim bullet texts.")


class ExtractedProject(BaseModel):
    name: str
    link: str = ""
    description: str = Field(default="", description="Verbatim free-text description, if any.")
    bullets: list[str] = Field(default_factory=list, description="Verbatim bullet texts.")


class ExtraSection(BaseModel):
    title: str
    lines: list[str] = Field(default_factory=list, description="Verbatim lines of the section.")


class SectionTitles(BaseModel):
    summary: str = ""
    skills: str = ""
    experience: str = ""
    projects: str = ""
    education: str = ""
    certifications: str = ""
    languages: str = ""
    other: str = ""

    def non_empty_values(self) -> list[str]:
        return [v.strip() for v in self.model_dump().values() if v and v.strip()]

    def merged_with(self, override: "SectionTitles | dict[str, str] | None") -> "SectionTitles":
        if override is None:
            return self.model_copy()
        extra = override if isinstance(override, dict) else override.model_dump()
        base = self.model_dump()
        for key, val in extra.items():
            if key in base and isinstance(val, str) and val.strip():
                base[key] = val.strip()
        return SectionTitles(**base)


class ExtractedCV(BaseModel):
    name: str = ""
    headline: str = ""
    contacts: Contacts = Field(default_factory=Contacts)
    summary: str = ""
    skills: list[str] = Field(default_factory=list)
    experience: list[ExtractedExperience] = Field(default_factory=list)
    projects: list[ExtractedProject] = Field(
        default_factory=list, description="Pet / personal / open-source projects."
    )
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(
        default_factory=list, description='Spoken languages with level, e.g. "English - B2".'
    )
    extra_sections: list[ExtraSection] = Field(
        default_factory=list,
        description="Any CV sections not covered above (awards, publications, ...).",
    )
    section_titles: SectionTitles = Field(
        default_factory=SectionTitles,
        description="Exact verbatim section headings from the CV; leave empty if absent.",
    )


class JobAnalysis(BaseModel):
    role: str
    must_have: list[str] = Field(default_factory=list, description="Required skills/tools.")
    nice_to_have: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list, description="ATS terms from the posting.")


class Bullet(BaseModel):
    id: str
    text: str


class Experience(BaseModel):
    title: str
    company: str
    period: str = ""
    bullets: list[Bullet] = Field(default_factory=list)


class Project(BaseModel):
    name: str
    link: str = ""
    description: Bullet | None = None
    bullets: list[Bullet] = Field(default_factory=list)


def _bullets(prefix: str, texts: list[str]) -> list[Bullet]:
    return [
        Bullet(id=f"{prefix}.b{j}", text=t.strip())
        for j, t in enumerate((t for t in texts if t.strip()), start=1)
    ]


SKILLS_SEPARATOR = "; "


def split_skills(text: str) -> list[str]:
    if ";" not in text and ":" not in text:
        return dedupe_skills(re.split(r"[,\n]", text))
    return dedupe_skills(text.replace("\n", ";").split(";"))


def dedupe_skills(skills: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in skills:
        skill = raw.strip()
        if skill and skill.lower() not in seen:
            seen.add(skill.lower())
            out.append(skill)
    return out


class CVData(BaseModel):
    name: str = ""
    headline: str = ""
    contacts: Contacts = Field(default_factory=Contacts)
    summary: str = ""
    skills: list[str] = Field(default_factory=list)
    experience: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    extra_sections: list[ExtraSection] = Field(default_factory=list)
    language: str = ""
    section_titles: SectionTitles = Field(default_factory=SectionTitles)

    SUMMARY_ID: ClassVar[str] = "summary"
    SKILLS_ID: ClassVar[str] = "skills"

    @field_validator("section_titles", mode="before")
    @classmethod
    def _coerce_section_titles(cls, value: object) -> object:
        if value is None:
            return SectionTitles()
        return value

    @classmethod
    def from_extracted(
        cls,
        data: ExtractedCV,
        section_titles: SectionTitles | dict[str, str] | None = None,
    ) -> "CVData":
        merged_titles = data.section_titles.merged_with(section_titles)
        cv = cls(
            name=data.name,
            headline=data.headline,
            contacts=data.contacts,
            summary=data.summary,
            skills=dedupe_skills(data.skills),
            education=data.education,
            certifications=data.certifications,
            languages=data.languages,
            extra_sections=[s for s in data.extra_sections if s.title.strip() or s.lines],
            section_titles=merged_titles,
            experience=[
                Experience(
                    title=e.title,
                    company=e.company,
                    period=e.period,
                    bullets=_bullets(f"exp{i}", e.bullets),
                )
                for i, e in enumerate(data.experience, start=1)
            ],
            projects=[
                Project(
                    name=p.name,
                    link=p.link,
                    description=(
                        Bullet(id=f"proj{i}.desc", text=p.description.strip())
                        if p.description.strip()
                        else None
                    ),
                    bullets=_bullets(f"proj{i}", p.bullets),
                )
                for i, p in enumerate(data.projects, start=1)
            ],
        )
        cv.language = detect_cv_language(cv)
        return cv

    def _all_bullets(self) -> list[Bullet]:
        out = [b for exp in self.experience for b in exp.bullets]
        for p in self.projects:
            if p.description:
                out.append(p.description)
            out.extend(p.bullets)
        return out

    def skills_text(self) -> str:
        return SKILLS_SEPARATOR.join(self.skills)

    def editable_texts(self) -> dict[str, str]:
        texts = {self.SUMMARY_ID: self.summary} if self.summary else {}
        texts.update({b.id: b.text for b in self._all_bullets()})
        return texts

    def section_title(self, key: str) -> str:
        custom = getattr(self.section_titles, key, "")
        if isinstance(custom, str) and custom.strip():
            return custom.strip()
        return DEFAULT_SECTION_TITLES.get(key, key.title())

    def scoped_cv_source(self, target_id: str, full_cv_text: str) -> str:
        if target_id == self.SUMMARY_ID:
            return "\n".join(p for p in (full_cv_text, self.summary, self.skills_text()) if p)
        head = target_id.split(".", 1)[0]
        if head.startswith("exp") and head[3:].isdigit():
            idx = int(head[3:]) - 1
            if 0 <= idx < len(self.experience):
                exp = self.experience[idx]
                parts = [exp.title, exp.company, exp.period, *(b.text for b in exp.bullets)]
                return "\n".join(p for p in parts if p)
        if head.startswith("proj") and head[4:].isdigit():
            idx = int(head[4:]) - 1
            if 0 <= idx < len(self.projects):
                proj = self.projects[idx]
                desc = proj.description.text if proj.description else ""
                parts = [proj.name, proj.link, desc, *(b.text for b in proj.bullets)]
                return "\n".join(p for p in parts if p)
        return full_cv_text

    def with_replacements(self, replacements: dict[str, str]) -> "CVData":
        cv = self.model_copy(deep=True)
        if self.SUMMARY_ID in replacements:
            cv.summary = replacements[self.SUMMARY_ID]
        if self.SKILLS_ID in replacements:
            cv.skills = split_skills(replacements[self.SKILLS_ID])
        for b in cv._all_bullets():
            if b.id in replacements:
                b.text = replacements[b.id]
        return cv


class GapQuestion(BaseModel):
    id: str
    requirement: str
    question: str


class GapAnswer(BaseModel):
    question_id: str
    requirement: str
    answer: str


class ProposedEdit(BaseModel):
    target_id: str = Field(description="Id of the bullet or 'summary' being rewritten.")
    proposed_text: str
    why_changed: str = Field(description="One short sentence: which job requirement it targets.")
    evidence: list[Evidence] = Field(
        min_length=1, description="Verbatim quotes that support every fact in proposed_text."
    )


class RewriteResponse(BaseModel):
    edits: list[ProposedEdit] = Field(default_factory=list)


class BulletEdit(BaseModel):
    target_id: str
    original_text: str
    proposed_text: str
    why_changed: str
    evidence: list[Evidence]
    warnings: list[str] = Field(default_factory=list)


class RejectedEdit(BaseModel):
    edit: ProposedEdit
    reasons: list[str]
