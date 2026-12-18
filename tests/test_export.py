import io

import docx
import pymupdf

from rolefit_ai.review import render_docx, render_pdf
from rolefit_ai.schemas import (
    Contacts,
    CVData,
    ExtractedCV,
    ExtractedExperience,
    ExtractedProject,
    ExtraSection,
)


def _sample_cv() -> CVData:
    return CVData.from_extracted(
        ExtractedCV(
            name="Іван Петренко",
            headline="Senior Python Developer",
            contacts=Contacts(
                email="ivan@example.com",
                phone="+380 50 000 0000",
                location="Київ",
                links=["github.com/ivan", "linkedin.com/in/ivan"],
            ),
            summary="Backend engineer building reliable APIs.",
            skills=["Backend: Python, FastAPI", "Infra: Docker, PostgreSQL"],
            experience=[
                ExtractedExperience(
                    title="Backend Engineer",
                    company="Acme",
                    period="2022–2026",
                    bullets=["Built billing API in FastAPI", "Added Redis caching"],
                )
            ],
            projects=[
                ExtractedProject(
                    name="RoleFit AI",
                    link="github.com/ivan/rolefit-ai",
                    description="CV tailoring CLI",
                    bullets=["Added grounding checks"],
                )
            ],
            education=["KPI — Computer Science"],
            certifications=["AWS Cloud Practitioner"],
            languages=["English - B2", "Ukrainian - native"],
            extra_sections=[ExtraSection(title="Awards", lines=["Hackathon Winner 2025"])],
        )
    )


def test_render_pdf_preserves_all_sections_and_cyrillic() -> None:
    pdf_bytes = render_pdf(_sample_cv())
    assert pdf_bytes.startswith(b"%PDF")
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        text = "\n".join(page.get_text("text") for page in doc)
    for expected in [
        "Іван Петренко",
        "Київ",
        "ivan@example.com",
        "Backend engineer building reliable APIs.",
        "Built billing API in FastAPI",
        "RoleFit AI",
        "AWS Cloud Practitioner",
        "Hackathon Winner 2025",
    ]:
        assert expected in text


def test_render_docx_preserves_all_sections() -> None:
    docx_bytes = render_docx(_sample_cv())
    document = docx.Document(io.BytesIO(docx_bytes))
    text = "\n".join(p.text for p in document.paragraphs)
    for expected in [
        "Іван Петренко",
        "ivan@example.com",
        "Backend Engineer — Acme (2022–2026)",
        "Built billing API in FastAPI",
        "RoleFit AI — github.com/ivan/rolefit-ai",
        "AWS Cloud Practitioner",
        "English - B2",
        "Hackathon Winner 2025",
    ]:
        assert expected in text
