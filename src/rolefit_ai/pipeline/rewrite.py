from collections.abc import Callable
from dataclasses import dataclass, field

from rolefit_ai.config import Settings
from rolefit_ai.language import cv_non_latin_scripts, detect_cv_language
from rolefit_ai.llm import StructuredLLM
from rolefit_ai.pipeline.gaps import answers_to_text
from rolefit_ai.pipeline.grounding import check_edit
from rolefit_ai.pipeline.prompts import REWRITE_SYSTEM, build_rewrite_user_prompt
from rolefit_ai.schemas import (
    BulletEdit,
    CVData,
    GapAnswer,
    JobAnalysis,
    RejectedEdit,
    RewriteResponse,
    SourceKind,
)


@dataclass
class Sources:
    cv_text: str
    experience_notes: str = ""
    gap_answers: list[GapAnswer] = field(default_factory=list)

    def as_dict(self) -> dict[SourceKind, str]:
        return {
            SourceKind.CV: self.cv_text,
            SourceKind.EXPERIENCE_NOTES: self.experience_notes,
            SourceKind.GAP_ANSWER: answers_to_text(self.gap_answers),
        }


@dataclass
class RewriteResult:
    edits: list[BulletEdit]
    rejected: list[RejectedEdit]


def format_job(job: JobAnalysis) -> str:
    lines = [f"Role: {job.role}"]
    for label, items in [
        ("Must have", job.must_have),
        ("Nice to have", job.nice_to_have),
        ("Responsibilities", job.responsibilities),
        ("Keywords", job.keywords),
    ]:
        if items:
            lines.append(f"{label}: {'; '.join(items)}")
    return "\n".join(lines)


def propose_edits(
    llm: StructuredLLM,
    settings: Settings,
    cv: CVData,
    job: JobAnalysis,
    sources: Sources,
    on_chunk: Callable[[int], None] | None = None,
) -> RewriteResult:
    editable = cv.editable_texts()
    source_map = sources.as_dict()
    extra_sources = {k.value: v for k, v in source_map.items() if k is not SourceKind.CV}
    cv_lang = detect_cv_language(cv)
    allowed_scripts = cv_non_latin_scripts(cv)
    response = llm.complete(
        system=REWRITE_SYSTEM,
        user=build_rewrite_user_prompt(
            editable,
            format_job(job),
            extra_sources,
            cv_skills=cv.skills,
            cv_language=cv_lang,
        ),
        schema=RewriteResponse,
        model=settings.llm_rewrite_model,
        temperature=settings.llm_rewrite_temperature,
        reasoning_effort=settings.llm_rewrite_reasoning_effort,
        on_chunk=on_chunk,
    )

    edits: list[BulletEdit] = []
    rejected: list[RejectedEdit] = []
    seen: set[str] = set()
    for proposed in response.edits:
        if proposed.target_id not in editable:
            rejected.append(RejectedEdit(edit=proposed, reasons=["unknown target_id"]))
            continue
        if proposed.target_id in seen:
            rejected.append(RejectedEdit(edit=proposed, reasons=["duplicate edit for target"]))
            continue
        scoped_sources = {
            **source_map,
            SourceKind.CV: cv.scoped_cv_source(proposed.target_id, sources.cv_text),
        }
        grounded, reasons = check_edit(
            proposed,
            editable[proposed.target_id],
            scoped_sources,
            job,
            cv_language=cv_lang,
            allowed_non_latin=allowed_scripts,
        )
        if grounded is None:
            rejected.append(RejectedEdit(edit=proposed, reasons=reasons))
        else:
            seen.add(proposed.target_id)
            edits.append(grounded)
    return RewriteResult(edits=edits, rejected=rejected)
