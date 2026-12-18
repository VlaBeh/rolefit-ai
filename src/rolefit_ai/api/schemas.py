from enum import StrEnum

from pydantic import BaseModel

from rolefit_ai.review import Decision
from rolefit_ai.schemas import BulletEdit, CVData, RejectedEdit


class HealthResponse(BaseModel):
    status: str
    endpoint: str
    extraction_model: str
    rewrite_model: str
    message: str


class SessionStatus(StrEnum):
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class SessionStage(StrEnum):
    QUEUED = "queued"
    EXTRACTING_CV = "extracting_cv"
    EXTRACTING_JOB = "extracting_job"
    TAILORING = "tailoring"
    DONE = "done"


class EditProposal(BulletEdit):
    diff: str
    decision: Decision = Decision.ACCEPTED
    final_text: str | None = None


class StatusResponse(BaseModel):
    session_id: str
    status: SessionStatus
    stage: SessionStage
    step: int
    total_steps: int = 3
    progress_percent: int
    elapsed_seconds: float
    estimated_remaining_seconds: float | None = None
    tokens_generated: int
    tokens_per_second: float | None = None
    poll_after_seconds: int | None = None
    message: str
    next_step: str
    error: str | None = None


class PreviewCounts(BaseModel):
    accepted: int
    edited: int
    rejected: int


class PreviewResponse(BaseModel):
    session_id: str
    cv: CVData
    job_role: str
    edits: list[EditProposal]
    rejected: list[RejectedEdit]
    missing_requirements: list[str]
    unverified_items: list[str]
    counts: PreviewCounts
    message: str
    next_step: str


class EditAction(StrEnum):
    ACCEPT = "accept"
    EDIT = "edit"
    REJECT = "reject"


class EditOverride(BaseModel):
    target_id: str
    action: EditAction
    text: str | None = None


class PatchEditsRequest(BaseModel):
    edits: list[EditOverride]
