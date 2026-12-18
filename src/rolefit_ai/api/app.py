import importlib.resources
import logging
import os
import threading
from typing import Annotated, Literal

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response

from rolefit_ai import __version__
from rolefit_ai.api.schemas import (
    EditAction,
    HealthResponse,
    PatchEditsRequest,
    PreviewResponse,
    SessionStage,
    SessionStatus,
    StatusResponse,
)
from rolefit_ai.api.store import SessionState, SessionStore, estimate_tailor_tokens
from rolefit_ai.config import Settings, get_settings
from rolefit_ai.errors import DocumentError, LLMError, QueueFullError, RolefitError
from rolefit_ai.ingestion import load_document_bytes, normalize_text, parse_cv_fast
from rolefit_ai.llm import OpenAICompatibleLLM, StructuredLLM
from rolefit_ai.pipeline import (
    Sources,
    extract_cv,
    extract_job,
    find_gaps,
    propose_edits,
    propose_skill_additions,
    unverified_items,
)
from rolefit_ai.review import PendingReviewError, ReviewSession, render_docx, render_pdf

logger = logging.getLogger("rolefit_ai.api")

_UI_HTML = (
    importlib.resources.files("rolefit_ai.api").joinpath("ui.html").read_text(encoding="utf-8")
)

_DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _read_upload_bytes(upload: UploadFile, max_bytes: int = _MAX_UPLOAD_BYTES) -> bytes:
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        name = upload.filename or "uploaded file"
        raise DocumentError(f"{name} exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")
    return data


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(DocumentError)
    def handle_document_error(_req: Request, exc: DocumentError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(LLMError)
    def handle_llm_error(_req: Request, exc: LLMError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(PendingReviewError)
    def handle_pending_review(_req: Request, exc: PendingReviewError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(QueueFullError)
    def handle_queue_full(_req: Request, exc: QueueFullError) -> JSONResponse:
        return JSONResponse(status_code=429, content={"detail": str(exc)})

    @app.exception_handler(RolefitError)
    def handle_rolefit_error(_req: Request, exc: RolefitError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})


def _require_session(store: SessionStore, session_id: str) -> SessionState:
    session = store.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return session


def _require_ready(session: SessionState) -> None:
    if session.status is SessionStatus.PROCESSING:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Session is still processing ({session.stage}). "
                f"Poll GET /sessions/{session.id}/status."
            ),
        )
    if session.status is SessionStatus.FAILED:
        raise HTTPException(status_code=400, detail=session.error or "Tailoring failed.")
    if session.review is None:
        raise HTTPException(status_code=400, detail="Session has not finished tailoring.")


def create_app(
    llm: StructuredLLM | None = None,
    settings: Settings | None = None,
    store: SessionStore | None = None,
) -> FastAPI:
    app = FastAPI(
        title="RoleFit AI",
        version=__version__,
        description=(
            "Upload a CV and job description, track tailoring progress, preview the result "
            "as JSON, optionally adjust individual edits, and download as PDF or DOCX."
        ),
    )
    _register_error_handlers(app)

    cfg = settings or get_settings()
    session_store = store or SessionStore()
    cached_llm: StructuredLLM | None = llm
    llm_lock = threading.Lock()
    pipeline_semaphore = threading.Semaphore(1)

    def get_llm() -> StructuredLLM:
        nonlocal cached_llm
        with llm_lock:
            if cached_llm is None:
                cached_llm = OpenAICompatibleLLM(cfg)
            return cached_llm

    def _run_pipeline(session: SessionState) -> None:
        with pipeline_semaphore:
            session.start_processing()
            _execute_pipeline(session)

    def _execute_pipeline(session: SessionState) -> None:
        logger.info(
            "[%s] Starting pipeline (cv=%d chars, job=%d chars)",
            session.id,
            len(session.cv_text),
            len(session.job_text),
        )
        try:
            client = get_llm()

            if (cv := session_store.get_cached_cv(session.cv_text)) is not None:
                logger.info("[%s] CV loaded from cache", session.id)
                session.skip_cv_stage()
            elif (cv := parse_cv_fast(session.cv_text)) is not None:
                logger.info("[%s] CV parsed deterministically without LLM", session.id)
                session.skip_cv_stage()
                session_store.cache_cv(session.cv_text, cv)
            else:
                cv = extract_cv(client, cfg, session.cv_text, on_chunk=session.add_tokens)
                session_store.cache_cv(session.cv_text, cv)

            unverified = unverified_items(cv, session.cv_text)
            with session._lock:
                session.cv = cv
                session.unverified_items = unverified
                session.est_tailor_tokens = estimate_tailor_tokens(cv)

            session.set_stage(SessionStage.EXTRACTING_JOB)
            job = extract_job(client, cfg, session.job_text, on_chunk=session.add_tokens)
            gaps = find_gaps(job, session.cv_text, session.notes)
            with session._lock:
                session.job = job
                session.missing_requirements = [g.requirement for g in gaps]

            session.set_stage(SessionStage.TAILORING)
            sources = Sources(session.cv_text, session.notes)
            result = propose_edits(client, cfg, cv, job, sources, on_chunk=session.add_tokens)
            edits = list(result.edits)
            if skill_edit := propose_skill_additions(cv, job, sources):
                edits.append(skill_edit)
            review = ReviewSession(cv, edits)
            for e in edits:
                review.accept(e.target_id)
            with session._lock:
                session.edits = edits
                session.rejected = list(result.rejected)
                session.review = review

            elapsed, tokens = session.mark_ready()
            session_store.record_speed(tokens, elapsed)
            logger.info(
                "[%s] Pipeline finished in %.1fs (%d tokens, %d edits, %d rejected)",
                session.id,
                elapsed,
                tokens,
                len(edits),
                len(result.rejected),
            )
        except Exception as exc:
            logger.exception("[%s] Pipeline failed: %s", session.id, exc)
            session.mark_failed(str(exc))

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def web_ui() -> HTMLResponse:
        return HTMLResponse(_UI_HTML)

    @app.get(
        "/health",
        response_model=HealthResponse,
        response_model_exclude_none=True,
        tags=["System"],
        summary="Check Ollama connection and models",
    )
    def health() -> HealthResponse:
        client = get_llm()
        if hasattr(client, "ensure_models"):
            client.ensure_models([cfg.llm_extraction_model, cfg.llm_rewrite_model])
        return HealthResponse(
            status="ok",
            endpoint=cfg.llm_base_url,
            extraction_model=cfg.llm_extraction_model,
            rewrite_model=cfg.llm_rewrite_model,
            message=f"Connected to {cfg.llm_base_url}; models ready.",
        )

    @app.post(
        "/tailor",
        response_model=StatusResponse,
        response_model_exclude_none=True,
        status_code=202,
        tags=["CV Tailoring"],
        summary="1. Upload CV and job description",
        description=(
            "Accepts a CV file (.pdf, .docx, .txt, .md), a job description (plain text or file), "
            "and optional experience notes. Runs extraction and tailoring in the background; "
            "poll GET /sessions/{session_id}/status."
        ),
    )
    def start_tailoring(
        background_tasks: BackgroundTasks,
        cv_file: Annotated[UploadFile, File()],
        job_text: Annotated[str | None, Form()] = None,
        job_file: Annotated[UploadFile | None, File()] = None,
        notes_text: Annotated[str | None, Form()] = None,
        notes_file: Annotated[UploadFile | None, File()] = None,
    ) -> StatusResponse:
        cv_text = load_document_bytes(_read_upload_bytes(cv_file), cv_file.filename or "cv.txt")

        has_job_file = job_file is not None and bool(job_file.filename)
        has_job_text = bool(job_text and job_text.strip())
        if has_job_file == has_job_text:
            raise HTTPException(
                status_code=400,
                detail="Provide either job_text or job_file, not both or neither.",
            )
        if has_job_file:
            assert job_file is not None and job_file.filename
            parsed_job = load_document_bytes(_read_upload_bytes(job_file), job_file.filename)
        else:
            assert job_text is not None
            parsed_job = normalize_text(job_text)
            if not parsed_job:
                raise DocumentError("Job description text is empty.")

        note_parts: list[str] = []
        if notes_text and (cleaned := normalize_text(notes_text)):
            note_parts.append(cleaned)
        if notes_file is not None and notes_file.filename:
            note_parts.append(
                load_document_bytes(_read_upload_bytes(notes_file), notes_file.filename)
            )
        notes = "\n\n".join(note_parts)

        session = session_store.create(cv_text=cv_text, job_text=parsed_job, notes=notes)
        background_tasks.add_task(_run_pipeline, session)
        return session.to_status(baseline_tps=session_store.baseline_tps)

    @app.get(
        "/sessions/{session_id}/status",
        response_model=StatusResponse,
        response_model_exclude_none=True,
        tags=["CV Tailoring"],
        summary="2. Check processing status & ETA",
        description="Returns current step (1-3), progress_percent, remaining ETA, and next_step.",
    )
    def session_status(session_id: str) -> StatusResponse:
        session = _require_session(session_store, session_id)
        return session.to_status(baseline_tps=session_store.baseline_tps)

    @app.get(
        "/sessions/{session_id}/preview",
        response_model=PreviewResponse,
        response_model_exclude_none=True,
        tags=["CV Tailoring"],
        summary="3. Preview tailored CV (JSON)",
        description=(
            "Returns the tailored CV JSON, applied edits with diffs/evidence, blocked "
            "hallucinations, and job requirements not covered by your CV."
        ),
    )
    def preview_cv(session_id: str) -> PreviewResponse:
        session = _require_session(session_store, session_id)
        _require_ready(session)
        return session.to_preview()

    @app.patch(
        "/sessions/{session_id}/edits",
        response_model=PreviewResponse,
        response_model_exclude_none=True,
        tags=["CV Tailoring"],
        summary="Optional: Adjust or reject specific edits",
        description=(
            "Override one or more proposed edits (accept, edit with custom text, or reject "
            "to keep the original wording) and return the updated preview."
        ),
    )
    def patch_edits(session_id: str, body: PatchEditsRequest) -> PreviewResponse:
        session = _require_session(session_store, session_id)
        _require_ready(session)
        assert session.review is not None

        with session._lock:
            for item in body.edits:
                if item.target_id not in session.review.items:
                    raise HTTPException(
                        status_code=400, detail=f"Unknown target_id: {item.target_id}"
                    )
                if item.action is EditAction.EDIT and (item.text is None or not item.text.strip()):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Edited text must not be empty for target_id: {item.target_id}",
                    )

            for item in body.edits:
                if item.action is EditAction.ACCEPT:
                    session.review.accept(item.target_id)
                elif item.action is EditAction.REJECT:
                    session.review.reject(item.target_id)
                elif item.action is EditAction.EDIT:
                    assert item.text is not None
                    session.review.edit(item.target_id, item.text)

        return session.to_preview()

    @app.get(
        "/sessions/{session_id}/download",
        tags=["CV Tailoring"],
        summary="4. Download tailored CV as PDF or DOCX",
        description="Generates and downloads the final tailored CV in .pdf or .docx format.",
    )
    def download_cv(
        session_id: str,
        format: Literal["pdf", "docx"] = "pdf",
    ) -> Response:
        session = _require_session(session_store, session_id)
        _require_ready(session)
        assert session.review is not None

        cv = session.review.apply()
        if format == "pdf":
            content = render_pdf(cv)
            media_type = "application/pdf"
        else:
            content = render_docx(cv)
            media_type = _DOCX_MEDIA_TYPE
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="tailored_cv.{format}"'},
        )

    return app


_lazy_app: FastAPI | None = None


def __getattr__(name: str) -> FastAPI:
    global _lazy_app
    if name == "app":
        if _lazy_app is None:
            _lazy_app = create_app()
        return _lazy_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def serve() -> None:
    import uvicorn

    uvicorn.run(
        "rolefit_ai.api:create_app",
        factory=True,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
    )
