"""Pipeline steps: Extraction -> Gap analysis -> Rewriting -> Grounding checks -> Skills."""

from rolefit_ai.pipeline.extraction import extract_cv, extract_job, unverified_items
from rolefit_ai.pipeline.gaps import answers_to_text, find_gaps, has_answer
from rolefit_ai.pipeline.grounding import check_edit
from rolefit_ai.pipeline.rewrite import RewriteResult, Sources, propose_edits
from rolefit_ai.pipeline.skills import propose_skill_additions

__all__ = [
    "RewriteResult",
    "Sources",
    "answers_to_text",
    "check_edit",
    "extract_cv",
    "extract_job",
    "find_gaps",
    "has_answer",
    "propose_edits",
    "propose_skill_additions",
    "unverified_items",
]
