"""Human-in-the-loop review: nothing reaches the final CV without an explicit decision."""

import difflib
from enum import StrEnum

from pydantic import BaseModel

from rolefit_ai.schemas import BulletEdit, CVData


class Decision(StrEnum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    EDITED = "edited"
    REJECTED = "rejected"


class ReviewItem(BaseModel):
    edit: BulletEdit
    decision: Decision = Decision.PENDING
    final_text: str | None = None


class PendingReviewError(RuntimeError):
    pass


class ReviewSession:
    def __init__(self, cv: CVData, edits: list[BulletEdit]) -> None:
        self.cv = cv
        self.items: dict[str, ReviewItem] = {e.target_id: ReviewItem(edit=e) for e in edits}

    def accept(self, target_id: str) -> None:
        item = self.items[target_id]
        item.decision, item.final_text = Decision.ACCEPTED, item.edit.proposed_text

    def edit(self, target_id: str, text: str) -> None:
        """User-written text is trusted: the user is the source of truth about their experience."""
        if not text.strip():
            raise ValueError("Edited text must not be empty; use reject() instead.")
        item = self.items[target_id]
        item.decision, item.final_text = Decision.EDITED, text.strip()

    def reject(self, target_id: str) -> None:
        item = self.items[target_id]
        item.decision, item.final_text = Decision.REJECTED, None

    @property
    def pending(self) -> list[str]:
        return [tid for tid, it in self.items.items() if it.decision is Decision.PENDING]

    def apply(self) -> CVData:
        """Build the tailored CV. Refuses to run while any edit is still undecided."""
        if self.pending:
            raise PendingReviewError(f"Undecided edits: {', '.join(self.pending)}")
        replacements = {
            tid: it.final_text
            for tid, it in self.items.items()
            if it.decision in (Decision.ACCEPTED, Decision.EDITED) and it.final_text
        }
        return self.cv.with_replacements(replacements)


def inline_diff(original: str, proposed: str) -> str:
    """Word-level diff: [-removed-] {+added+}."""
    a, b = original.split(), proposed.split()
    out: list[str] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b).get_opcodes():
        if op == "equal":
            out.extend(a[i1:i2])
            continue
        if op in ("replace", "delete"):
            out.append("[-" + " ".join(a[i1:i2]) + "-]")
        if op in ("replace", "insert"):
            out.append("{+" + " ".join(b[j1:j2]) + "+}")
    return " ".join(out)
