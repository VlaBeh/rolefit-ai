import os
import threading
from pathlib import Path
from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP

from rolefit_ai.config import Settings, get_settings
from rolefit_ai.errors import DocumentError
from rolefit_ai.ingestion import load_document, normalize_text, parse_cv_fast
from rolefit_ai.language import cv_non_latin_scripts, detect_cv_language
from rolefit_ai.llm import OpenAICompatibleLLM, StructuredLLM
from rolefit_ai.pipeline import (
    Sources,
    check_edit,
    extract_cv,
    extract_job,
    find_gaps,
    propose_edits,
    propose_skill_additions,
    unverified_items,
)
from rolefit_ai.pipeline.textmatch import has_term
from rolefit_ai.review import ReviewSession, render_docx, render_markdown, render_pdf
from rolefit_ai.schemas import (
    BulletEdit,
    CVData,
    JobAnalysis,
    ProposedEdit,
    RejectedEdit,
    SourceKind,
)
from rolefit_ai.schemas.models import SKILLS_SEPARATOR

Transport = Literal["stdio", "sse", "streamable-http"]
ExportFormat = Literal["pdf", "docx", "md"]


def _write_export(cv: CVData, output_path: str, fmt: ExportFormat) -> dict[str, Any]:
    dest = Path(output_path).expanduser()
    expected_suffix = f".{fmt}"
    if dest.suffix.lower() != expected_suffix:
        raise DocumentError(
            f"Output path '{output_path}' extension must match format '{expected_suffix}'."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "pdf":
        data = render_pdf(cv)
    elif fmt == "docx":
        data = render_docx(cv)
    else:
        data = render_markdown(cv).encode("utf-8")
    dest.write_bytes(data)
    return {"output_path": str(dest.resolve()), "format": fmt, "bytes_written": len(data)}


def create_mcp_server(
    llm: StructuredLLM | None = None,
    settings: Settings | None = None,
) -> FastMCP:
    cfg = settings or get_settings()
    cached_llm: StructuredLLM | None = llm
    llm_lock = threading.Lock()
    llm_semaphore = threading.Semaphore(1)

    def get_llm() -> StructuredLLM:
        nonlocal cached_llm
        with llm_lock:
            if cached_llm is None:
                cached_llm = OpenAICompatibleLLM(cfg)
            return cached_llm

    mcp = FastMCP(
        "rolefit-ai",
        instructions=(
            "Parse CVs, enforce strict fact-grounding on proposed edits, "
            "export ATS-ready PDF/DOCX/Markdown, or run full local Ollama tailoring."
        ),
    )

    @mcp.tool(
        description=(
            "Parse a CV file (.pdf, .docx, .txt, .md) into structured CVData with editable_texts "
            "item IDs. Uses the fast deterministic parser first; set use_llm_fallback=True to fall "
            "back to Ollama extraction on unstructured layouts."
        )
    )
    def parse_cv(cv_path: str, use_llm_fallback: bool = False) -> dict[str, Any]:
        cv_text = load_document(cv_path)
        cv = parse_cv_fast(cv_text)
        if cv is not None:
            parser: str | None = "deterministic"
        elif use_llm_fallback:
            with llm_semaphore:
                cv = extract_cv(get_llm(), cfg, cv_text)
            parser = "llm"
        else:
            return {
                "parsed": False,
                "parser": None,
                "cv_text": cv_text,
                "cv": None,
                "editable_texts": {},
                "skills": [],
                "unverified_items": [],
                "hint": (
                    "Deterministic parser could not parse this CV layout. Retry with "
                    "use_llm_fallback=True (requires Ollama) or construct CVData from cv_text."
                ),
            }

        return {
            "parsed": True,
            "parser": parser,
            "cv_text": cv_text,
            "cv": cv.model_dump(),
            "editable_texts": cv.editable_texts(),
            "skills": cv.skills,
            "unverified_items": unverified_items(cv, cv_text),
        }

    @mcp.tool(
        description=(
            "Validate proposed CV edits and optional skill additions against source text with "
            "strict anti-hallucination grounding rules, returning tailored CVData and Markdown."
        )
    )
    def validate_and_apply_edits(
        cv: CVData,
        cv_text: str,
        edits: list[ProposedEdit],
        experience_notes: str = "",
        job_keywords: list[str] | None = None,
        added_skills: list[str] | None = None,
    ) -> dict[str, Any]:
        editable = cv.editable_texts()
        source_map = Sources(cv_text=cv_text, experience_notes=experience_notes).as_dict()
        job = JobAnalysis(role="", keywords=job_keywords) if job_keywords else None
        cv_lang = detect_cv_language(cv)
        allowed_scripts = cv_non_latin_scripts(cv)

        accepted: list[BulletEdit] = []
        rejected: list[RejectedEdit] = []
        seen_targets: set[str] = set()
        for proposed in edits:
            if proposed.target_id not in editable:
                rejected.append(RejectedEdit(edit=proposed, reasons=["unknown target_id"]))
                continue
            if proposed.target_id in seen_targets:
                rejected.append(RejectedEdit(edit=proposed, reasons=["duplicate edit for target"]))
                continue
            scoped_sources = {
                **source_map,
                SourceKind.CV: cv.scoped_cv_source(proposed.target_id, cv_text),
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
                seen_targets.add(proposed.target_id)
                accepted.append(grounded)

        corpus = f"{cv_text}\n{experience_notes}"
        current_skills = cv.skills_text()
        verified_skills: list[str] = []
        rejected_skills: list[str] = []
        seen_skills: set[str] = set()
        for raw_skill in added_skills or []:
            skill = raw_skill.strip()
            key = skill.lower()
            if not skill or key in seen_skills or has_term(current_skills, skill):
                continue
            seen_skills.add(key)
            if has_term(corpus, skill):
                verified_skills.append(skill)
            else:
                rejected_skills.append(skill)

        replacements = {e.target_id: e.proposed_text for e in accepted}
        if verified_skills:
            replacements[CVData.SKILLS_ID] = SKILLS_SEPARATOR.join([*cv.skills, *verified_skills])
        tailored = cv.with_replacements(replacements)

        return {
            "tailored_cv": tailored.model_dump(),
            "markdown": render_markdown(tailored),
            "accepted": [e.model_dump() for e in accepted],
            "rejected": [r.model_dump() for r in rejected],
            "added_skills": verified_skills,
            "rejected_skills": rejected_skills,
        }

    @mcp.tool(description="Export a structured CVData object to PDF, DOCX, or Markdown on disk.")
    def export_cv(
        cv: CVData,
        output_path: str,
        format: ExportFormat = "pdf",
    ) -> dict[str, Any]:
        return _write_export(cv, output_path, format)

    @mcp.tool(
        description=(
            "Run the full offline CV tailoring pipeline using local Ollama against a job "
            "description, returning grounded edits, gaps, Markdown, and optional exported file."
        )
    )
    def tailor_cv_local(
        cv_path: str,
        job_description: str,
        notes: str = "",
        output_path: str | None = None,
        output_format: ExportFormat = "pdf",
    ) -> dict[str, Any]:
        cv_text = load_document(cv_path)
        job_text = normalize_text(job_description)
        if not job_text:
            raise DocumentError("Job description text is empty.")
        cleaned_notes = normalize_text(notes) if notes else ""

        with llm_semaphore:
            client = get_llm()
            cv = parse_cv_fast(cv_text) or extract_cv(client, cfg, cv_text)
            job = extract_job(client, cfg, job_text)
            gaps = find_gaps(job, cv_text, cleaned_notes)
            sources = Sources(cv_text=cv_text, experience_notes=cleaned_notes)
            result = propose_edits(client, cfg, cv, job, sources)

        edits = list(result.edits)
        if skill_edit := propose_skill_additions(cv, job, sources):
            edits.append(skill_edit)

        review = ReviewSession(cv, edits)
        for edit in edits:
            review.accept(edit.target_id)
        tailored = review.apply()

        export_info = _write_export(tailored, output_path, output_format) if output_path else None
        return {
            "tailored_cv": tailored.model_dump(),
            "markdown": render_markdown(tailored),
            "job": job.model_dump(),
            "accepted": [e.model_dump() for e in edits],
            "rejected": [r.model_dump() for r in result.rejected],
            "missing_requirements": [g.requirement for g in gaps],
            "export": export_info,
        }

    return mcp


def serve() -> None:
    transport = os.getenv("MCP_TRANSPORT", "stdio")
    if transport not in ("stdio", "sse", "streamable-http"):
        raise ValueError(
            f"Unsupported MCP_TRANSPORT={transport!r}; use 'stdio', 'sse', or 'streamable-http'."
        )
    create_mcp_server().run(transport=cast(Transport, transport))
