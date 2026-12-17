"""Extraction step: precise, structure-only parsing at low temperature (0-0.2)."""

from rolefit_ai.config import Settings
from rolefit_ai.llm import StructuredLLM
from rolefit_ai.pipeline.prompts import EXTRACT_CV_SYSTEM, EXTRACT_JOB_SYSTEM
from rolefit_ai.pipeline.textmatch import contains
from rolefit_ai.schemas import CVData, ExtractedCV, JobAnalysis


def extract_cv(llm: StructuredLLM, settings: Settings, cv_text: str) -> CVData:
    extracted = llm.complete(
        system=EXTRACT_CV_SYSTEM,
        user=f"CV:\n{cv_text}",
        schema=ExtractedCV,
        model=settings.llm_extraction_model,
        temperature=settings.llm_extraction_temperature,
    )
    return CVData.from_extracted(extracted)


def extract_job(llm: StructuredLLM, settings: Settings, job_text: str) -> JobAnalysis:
    return llm.complete(
        system=EXTRACT_JOB_SYSTEM,
        user=f"JOB DESCRIPTION:\n{job_text}",
        schema=JobAnalysis,
        model=settings.llm_extraction_model,
        temperature=settings.llm_extraction_temperature,
    )


def unverified_items(cv: CVData, cv_text: str) -> list[str]:
    """Ids of extracted texts that are not verbatim in the CV (extraction paraphrased them)."""
    return [tid for tid, text in cv.editable_texts().items() if not contains(cv_text, text)]
