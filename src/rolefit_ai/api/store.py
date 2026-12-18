import hashlib
import threading
import time
import uuid
from dataclasses import dataclass, field

from rolefit_ai.api.schemas import (
    EditProposal,
    PreviewCounts,
    PreviewResponse,
    SessionStage,
    SessionStatus,
    StatusResponse,
)
from rolefit_ai.errors import QueueFullError
from rolefit_ai.review import Decision, ReviewSession, inline_diff
from rolefit_ai.schemas import BulletEdit, CVData, JobAnalysis, RejectedEdit

BASELINE_TOKENS_PER_SECOND = 10.0

_STAGE_STEP = {
    SessionStage.QUEUED: 1,
    SessionStage.EXTRACTING_CV: 1,
    SessionStage.EXTRACTING_JOB: 2,
    SessionStage.TAILORING: 3,
    SessionStage.DONE: 3,
}

_STAGE_LABELS = {
    SessionStage.QUEUED: "Queued — waiting for active job",
    SessionStage.EXTRACTING_CV: "Step 1/3: Reading CV",
    SessionStage.EXTRACTING_JOB: "Step 2/3: Analyzing job",
    SessionStage.TAILORING: "Step 3/3: Tailoring CV",
    SessionStage.DONE: "Done",
}


def estimate_cv_tokens(cv_text: str) -> int:
    return max(120, min(2000, round(len(cv_text) / 3.2)))


def estimate_job_tokens(job_text: str) -> int:
    return max(100, min(600, round(len(job_text) / 6.0) + 80))


def estimate_tailor_tokens(cv: CVData) -> int:
    total_chars = sum(len(v) for v in cv.editable_texts().values())
    return max(150, min(1800, round(total_chars / 3.0) + 100))


@dataclass
class SessionState:
    id: str
    cv_text: str
    job_text: str
    notes: str = ""
    status: SessionStatus = SessionStatus.PROCESSING
    stage: SessionStage = SessionStage.QUEUED
    started_at: float = field(default_factory=time.monotonic)
    processing_started_at: float | None = None
    finished_at: float | None = None
    tokens_generated: int = 0
    stage_tokens: int = 0
    est_cv_tokens: int = 200
    est_job_tokens: int = 150
    est_tailor_tokens: int = 250
    error: str | None = None
    cv: CVData | None = None
    unverified_items: list[str] = field(default_factory=list)
    job: JobAnalysis | None = None
    missing_requirements: list[str] = field(default_factory=list)
    edits: list[BulletEdit] = field(default_factory=list)
    rejected: list[RejectedEdit] = field(default_factory=list)
    review: ReviewSession | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def skip_cv_stage(self) -> None:
        with self._lock:
            self.est_cv_tokens = 0

    def start_processing(self) -> None:
        with self._lock:
            self.processing_started_at = time.monotonic()
            self.stage = SessionStage.EXTRACTING_CV
            self.stage_tokens = 0

    def set_stage(self, stage: SessionStage) -> None:
        with self._lock:
            self.stage = stage
            self.stage_tokens = 0

    def add_tokens(self, count: int) -> None:
        with self._lock:
            self.tokens_generated += count
            self.stage_tokens += count

    def mark_ready(self) -> tuple[float, int]:
        with self._lock:
            self.status = SessionStatus.READY
            self.stage = SessionStage.DONE
            self.finished_at = time.monotonic()
            active_start = self.processing_started_at or self.started_at
            active_elapsed = round(self.finished_at - active_start, 1)
            return active_elapsed, self.tokens_generated

    def mark_failed(self, message: str) -> None:
        with self._lock:
            self.status = SessionStatus.FAILED
            self.error = message
            self.finished_at = time.monotonic()

    def to_status(self, baseline_tps: float | None = None) -> StatusResponse:
        with self._lock:
            now = self.finished_at or time.monotonic()
            elapsed = round(now - self.started_at, 1)
            active_elapsed = round(now - (self.processing_started_at or self.started_at), 1)
            step = _STAGE_STEP[self.stage]
            total_est = max(1, self.est_cv_tokens + self.est_job_tokens + self.est_tailor_tokens)

            if self.status is SessionStatus.PROCESSING:
                if self.stage is SessionStage.QUEUED:
                    live_tps = None
                    effective_tps = baseline_tps or BASELINE_TOKENS_PER_SECOND
                    progress = 0
                    remaining = max(1.0, round(total_est / effective_tps, 1))
                    message = (
                        f"{_STAGE_LABELS[self.stage]} — ~{int(round(remaining))}s est. processing"
                    )
                else:
                    live_tps = (
                        round(self.tokens_generated / active_elapsed, 1)
                        if self.tokens_generated >= 5 and active_elapsed >= 0.5
                        else None
                    )
                    effective_tps = live_tps or baseline_tps or BASELINE_TOKENS_PER_SECOND
                    if self.stage is SessionStage.EXTRACTING_CV:
                        prior, current_est, future = (
                            0,
                            self.est_cv_tokens,
                            self.est_job_tokens + self.est_tailor_tokens,
                        )
                    elif self.stage is SessionStage.EXTRACTING_JOB:
                        prior, current_est, future = (
                            self.est_cv_tokens,
                            self.est_job_tokens,
                            self.est_tailor_tokens,
                        )
                    else:
                        prior, current_est, future = (
                            self.est_cv_tokens + self.est_job_tokens,
                            self.est_tailor_tokens,
                            0,
                        )

                    effective_done = prior + min(self.stage_tokens, current_est)
                    progress = min(
                        95,
                        max(
                            2 if self.tokens_generated > 0 or active_elapsed >= 0.5 else 0,
                            int((effective_done / total_est) * 95),
                        ),
                    )
                    rem_tokens = max(0, current_est - self.stage_tokens) + future
                    if rem_tokens > 0:
                        remaining = max(1.0, round(rem_tokens / effective_tps, 1))
                    else:
                        remaining = max(1.0, round((total_est / effective_tps) * 0.08, 1))
                    tps_note = f" ({live_tps} tok/s)" if live_tps else ""
                    message = (
                        f"{_STAGE_LABELS[self.stage]} — ~{int(round(remaining))}s remaining"
                        f"{tps_note}"
                    )
                poll_after = 2
                next_step = f"GET /sessions/{self.id}/status"
            elif self.status is SessionStatus.READY:
                progress = 100
                remaining = 0.0
                live_tps = (
                    round(self.tokens_generated / active_elapsed, 1)
                    if self.tokens_generated > 0 and active_elapsed > 0
                    else None
                )
                poll_after = None
                applied = (
                    sum(
                        1
                        for it in self.review.items.values()
                        if it.decision in (Decision.ACCEPTED, Decision.EDITED)
                    )
                    if self.review
                    else 0
                )
                message = (
                    f"Ready in {elapsed}s: {applied} edit(s) applied, "
                    f"{len(self.rejected)} hallucination(s) blocked."
                )
                next_step = f"GET /sessions/{self.id}/preview"
            else:
                progress = 0
                remaining = None
                live_tps = None
                poll_after = None
                message = f"Failed at {self.stage}: {self.error}"
                next_step = "POST /tailor"

            return StatusResponse(
                session_id=self.id,
                status=self.status,
                stage=self.stage,
                step=step,
                progress_percent=progress,
                elapsed_seconds=elapsed,
                estimated_remaining_seconds=remaining,
                tokens_generated=self.tokens_generated,
                tokens_per_second=live_tps,
                poll_after_seconds=poll_after,
                message=message,
                next_step=next_step,
                error=self.error,
            )

    def to_preview(self) -> PreviewResponse:
        with self._lock:
            assert self.review is not None and self.job is not None
            applied_cv = self.review.apply()
            proposals: list[EditProposal] = []
            counts_map = {Decision.ACCEPTED: 0, Decision.EDITED: 0, Decision.REJECTED: 0}
            for it in self.review.items.values():
                if it.decision in counts_map:
                    counts_map[it.decision] += 1
                diff_target = (
                    it.final_text
                    if it.decision is Decision.EDITED and it.final_text is not None
                    else it.edit.proposed_text
                )
                proposals.append(
                    EditProposal(
                        **it.edit.model_dump(),
                        diff=inline_diff(it.edit.original_text, diff_target),
                        decision=it.decision,
                        final_text=it.final_text,
                    )
                )
            counts = PreviewCounts(
                accepted=counts_map[Decision.ACCEPTED],
                edited=counts_map[Decision.EDITED],
                rejected=counts_map[Decision.REJECTED],
            )
            active = counts.accepted + counts.edited
            message = (
                f"{active} change(s) applied ({counts.rejected} reverted), "
                f"{len(self.rejected)} hallucination(s) blocked."
            )
            return PreviewResponse(
                session_id=self.id,
                cv=applied_cv,
                job_role=self.job.role,
                edits=proposals,
                rejected=list(self.rejected),
                missing_requirements=list(self.missing_requirements),
                unverified_items=list(self.unverified_items),
                counts=counts,
                message=message,
                next_step=f"GET /sessions/{self.id}/download?format=pdf",
            )


class SessionStore:
    def __init__(self, max_sessions: int = 128, ttl_seconds: float = 3600.0) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionState] = {}
        self._cv_cache: dict[str, CVData] = {}
        self._observed_tps: float | None = None
        self._max_sessions = max_sessions
        self._ttl_seconds = ttl_seconds

    def _prune_locked(self, now: float, require_slot: bool = False) -> None:
        expired = [
            sid
            for sid, s in self._sessions.items()
            if s.finished_at is not None and (now - s.finished_at) > self._ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]
        if not require_slot:
            return
        while len(self._sessions) >= self._max_sessions:
            victim = next(
                (sid for sid, s in self._sessions.items() if s.finished_at is not None),
                None,
            )
            if victim is None:
                raise QueueFullError("Server processing queue is full; try again shortly.")
            del self._sessions[victim]

    def get_cached_cv(self, cv_text: str) -> CVData | None:
        key = hashlib.sha256(cv_text.encode("utf-8")).hexdigest()
        with self._lock:
            cached = self._cv_cache.get(key)
            return cached.model_copy(deep=True) if cached is not None else None

    def cache_cv(self, cv_text: str, cv: CVData) -> None:
        key = hashlib.sha256(cv_text.encode("utf-8")).hexdigest()
        snapshot = cv.model_copy(deep=True)
        with self._lock:
            if key in self._cv_cache:
                del self._cv_cache[key]
            elif len(self._cv_cache) >= 64:
                oldest = next(iter(self._cv_cache))
                del self._cv_cache[oldest]
            self._cv_cache[key] = snapshot

    @property
    def baseline_tps(self) -> float | None:
        with self._lock:
            return self._observed_tps

    def record_speed(self, tokens: int, elapsed: float) -> None:
        if tokens < 10 or elapsed < 0.5:
            return
        tps = tokens / elapsed
        with self._lock:
            if self._observed_tps is None:
                self._observed_tps = round(tps, 2)
            else:
                self._observed_tps = round(0.5 * tps + 0.5 * self._observed_tps, 2)

    def create(self, cv_text: str, job_text: str, notes: str = "") -> SessionState:
        session = SessionState(
            id=uuid.uuid4().hex[:12],
            cv_text=cv_text,
            job_text=job_text,
            notes=notes,
            est_cv_tokens=estimate_cv_tokens(cv_text),
            est_job_tokens=estimate_job_tokens(job_text),
            est_tailor_tokens=estimate_cv_tokens(cv_text),
        )
        with self._lock:
            self._prune_locked(time.monotonic(), require_slot=True)
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> SessionState | None:
        with self._lock:
            self._prune_locked(time.monotonic())
            return self._sessions.get(session_id)
