"""Skill additions: deterministic, evidence-backed, and always reviewed by the user.

A job requirement is proposed for the Skills section only when it is missing there but
the user's own sources confirm it: a non-empty gap answer for that requirement, a line in
the experience notes, or a line elsewhere in the CV (e.g. a bullet mentioning Docker).
The LLM is never involved, so nothing can be invented here.
"""

from rolefit_ai.pipeline.gaps import has_answer
from rolefit_ai.pipeline.rewrite import Sources
from rolefit_ai.pipeline.textmatch import has_term
from rolefit_ai.schemas import BulletEdit, CVData, Evidence, JobAnalysis, SourceKind
from rolefit_ai.schemas.models import SKILLS_SEPARATOR


def _line_with_term(text: str, term: str) -> str | None:
    for line in text.splitlines():
        if has_term(line, term):
            return line.strip().removeprefix("- ").strip()
    return None


def _find_evidence(term: str, sources: Sources) -> Evidence | None:
    for a in sources.gap_answers:
        if has_answer(a) and a.requirement.strip().lower() == term.strip().lower():
            return Evidence(source=SourceKind.GAP_ANSWER, quote=a.answer.strip())
    for kind, text in [
        (SourceKind.EXPERIENCE_NOTES, sources.experience_notes),
        (SourceKind.CV, sources.cv_text),
    ]:
        if quote := _line_with_term(text, term):
            return Evidence(source=kind, quote=quote)
    return None


def propose_skill_additions(cv: CVData, job: JobAnalysis, sources: Sources) -> BulletEdit | None:
    """One reviewable edit of the Skills section, or None if nothing is confirmed."""
    current = cv.skills_text()
    added: list[str] = []
    evidence: list[Evidence] = []
    seen: set[str] = set()
    for term in [*job.must_have, *job.nice_to_have]:
        term = term.strip()
        key = term.lower()
        if not term or key in seen or has_term(current, term):
            continue
        seen.add(key)
        if ev := _find_evidence(term, sources):
            added.append(term)
            evidence.append(ev)
    if not added:
        return None
    proposed = SKILLS_SEPARATOR.join([*cv.skills, *added])
    return BulletEdit(
        target_id=CVData.SKILLS_ID,
        original_text=current,
        proposed_text=proposed,
        why_changed=f"Job asks for {', '.join(added)}; confirmed by your own sources.",
        evidence=evidence,
    )
