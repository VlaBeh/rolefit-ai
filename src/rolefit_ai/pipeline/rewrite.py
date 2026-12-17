"""Rewriting step: tailor wording to the job, then filter every edit through grounding checks."""

from dataclasses import dataclass, field

from rolefit_ai.config import Settings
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
    """The only allowed sources of facts."""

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
) -> RewriteResult:
    editable = cv.editable_texts()
    source_map = sources.as_dict()
    response = llm.complete(
        system=REWRITE_SYSTEM,
        user=build_rewrite_user_prompt(
            editable, format_job(job), {k.value: v for k, v in source_map.items()}
        ),
        schema=RewriteResponse,
        model=settings.llm_rewrite_model,
        temperature=settings.llm_rewrite_temperature,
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
        grounded, reasons = check_edit(proposed, editable[proposed.target_id], source_map, job)
        if grounded is None:
            rejected.append(RejectedEdit(edit=proposed, reasons=reasons))
        else:
            seen.add(proposed.target_id)
            edits.append(grounded)
    return RewriteResult(edits=edits, rejected=rejected)
