import io
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import docx
import docx.opc.constants
import httpx
import openai
import pymupdf
import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from mcp.server.fastmcp.exceptions import ToolError

from rolefit_ai.api import create_app
from rolefit_ai.api.app import _read_upload_bytes
from rolefit_ai.api.store import SessionStore
from rolefit_ai.cli import main as cli_main
from rolefit_ai.cli import run_tailor
from rolefit_ai.config import Settings
from rolefit_ai.errors import DocumentError, LLMError, QueueFullError
from rolefit_ai.ingestion import load_document, load_document_bytes, normalize_text, parse_cv_fast
from rolefit_ai.llm import OpenAICompatibleLLM, parse_json_output
from rolefit_ai.mcp_server import create_mcp_server
from rolefit_ai.pipeline import Sources, check_edit, propose_edits
from rolefit_ai.pipeline.textmatch import contains, has_term
from rolefit_ai.review import render_docx, render_markdown
from rolefit_ai.schemas import (
    Contacts,
    CVData,
    Evidence,
    ExtractedCV,
    ExtractedExperience,
    JobAnalysis,
    ProposedEdit,
    RewriteResponse,
    SectionTitles,
    SourceKind,
    split_skills,
)

SETTINGS = Settings(_env_file=None, llm_extraction_temperature=0.0, llm_rewrite_temperature=0.25)


class FakeLLM:
    def __init__(self, responses: dict[type, Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system,
        user,
        schema,
        model,
        temperature,
        reasoning_effort=None,
        on_chunk=None,
    ):
        self.calls.append({"system": system, "user": user, "schema": schema})
        if on_chunk is not None:
            on_chunk(2)
        return self.responses[schema]


def _add_docx_hyperlink(paragraph, text: str, url: str) -> None:
    part = paragraph.part
    r_id = part.relate_to(url, docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = docx.oxml.shared.OxmlElement("w:hyperlink")
    hyperlink.set(docx.oxml.shared.qn("r:id"), r_id)
    new_run = docx.oxml.shared.OxmlElement("w:r")
    r_text = docx.oxml.shared.OxmlElement("w:t")
    r_text.text = text
    new_run.append(r_text)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def test_normalize_preserves_name_email_links_and_lowercase_project_under_heading() -> None:
    plain_cv = """Vladyslav Beha
vladyslav@gmail.com
github.com/vlabeh

Skills
Python, FastAPI

Experience
Backend Developer — Acme (2023-2025)
- Built APIs in FastAPI

Projects
rolefit-ai — https://github.com/vlabeh/rolefit-ai
- Local CV tailoring service
"""
    cv = parse_cv_fast(normalize_text(plain_cv))
    assert cv is not None
    assert cv.name == "Vladyslav Beha"
    assert cv.contacts.email == "vladyslav@gmail.com"
    assert cv.contacts.links == ["github.com/vlabeh"]
    assert len(cv.projects) == 1
    assert cv.projects[0].name == "rolefit-ai"
    assert cv.projects[0].link == "https://github.com/vlabeh/rolefit-ai"

    md_cv = """# Jane Doe
jane@example.com

## Skills
Python, Django

## Experience
### Backend Dev — Acme (2022-2024)
- Built billing API in Django
"""
    parsed_md = parse_cv_fast(normalize_text(md_cv))
    assert parsed_md is not None
    assert parsed_md.name == "Jane Doe"
    assert parsed_md.contacts.email == "jane@example.com"


def test_multiline_pdf_bullet_with_uppercase_tech_does_not_create_phantom_job() -> None:
    pdf_cv = """Jane Doe
Backend Engineer
jane@example.com

Skills
Python, FastAPI, PostgreSQL

Experience
Backend Developer — Acme (2022-2024)
• Built payment service with
  FastAPI and Celery for async tasks and
  PostgreSQL for transactional ledger
"""
    cv = parse_cv_fast(normalize_text(pdf_cv))
    assert cv is not None
    assert len(cv.experience) == 1
    assert cv.experience[0].bullets[0].text == (
        "Built payment service with FastAPI and Celery for async tasks and "
        "PostgreSQL for transactional ledger"
    )


def test_docx_reader_extracts_hyperlink_targets(tmp_path: Path) -> None:
    path = tmp_path / "linked_cv.docx"
    doc = docx.Document()
    doc.add_paragraph("Jane Doe")
    p = doc.add_paragraph("")
    _add_docx_hyperlink(p, "GitHub", "https://github.com/jane")
    doc.add_paragraph("Skills")
    doc.add_paragraph("Python, FastAPI")
    doc.add_paragraph("Experience")
    doc.add_paragraph("Backend Developer — Acme (2022-2025)")
    doc.add_paragraph("- Built FastAPI services")
    doc.save(str(path))

    text = load_document(path)
    assert "https://github.com/jane" in text
    cv = parse_cv_fast(text)
    assert cv is not None
    assert "https://github.com/jane" in cv.contacts.links


def test_ukrainian_cv_with_english_job_keeps_ukrainian_language_and_headings() -> None:
    uk_cv_raw = """Іван Петренко
Python розробник
ivan@example.com | Київ

Про себе
Розробник серверної частини на Python.

Навички
Python, FastAPI, PostgreSQL

Досвід роботи
Backend Developer — FinTech UA (2022-2025)
- Розробив сервіс обробки платежів на FastAPI
- Налаштував тести у pytest

Освіта
- КПІ ім. Ігоря Сікорського

Мови
- Українська - рідна
- Англійська - B2
"""
    english_job = (
        "Senior Backend Engineer. Requirements: Python, FastAPI, PostgreSQL, Redis, Docker. "
        "Build reliable payment microservices."
    )
    notes = "Додав кешування курсів валют у Redis."

    llm = FakeLLM(
        {
            JobAnalysis: JobAnalysis(
                role="Senior Backend Engineer",
                must_have=["Python", "FastAPI", "PostgreSQL", "Redis", "Docker"],
            ),
            RewriteResponse: RewriteResponse(
                edits=[
                    ProposedEdit(
                        target_id="exp1.b1",
                        proposed_text=(
                            "Розробив сервіс обробки платежів на FastAPI з кешуванням у Redis"
                        ),
                        why_changed="Matches FastAPI and Redis payment requirements",
                        evidence=[
                            Evidence(
                                source=SourceKind.CV,
                                quote="Розробив сервіс обробки платежів на FastAPI",
                            ),
                            Evidence(
                                source=SourceKind.EXPERIENCE_NOTES,
                                quote="Додав кешування курсів валют у Redis",
                            ),
                        ],
                    ),
                    ProposedEdit(
                        target_id="exp1.b2",
                        proposed_text="Configured automated tests in pytest",
                        why_changed="Translated into English by mistake",
                        evidence=[
                            Evidence(source=SourceKind.CV, quote="Налаштував тести у pytest")
                        ],
                    ),
                ]
            ),
        }
    )

    client = TestClient(create_app(llm=llm, settings=SETTINGS))
    sid = client.post(
        "/tailor",
        files={
            "cv_file": ("cv.txt", uk_cv_raw.encode("utf-8"), "text/plain"),
            "job_file": ("job_en.txt", english_job.encode("utf-8"), "text/plain"),
        },
        data={"notes_text": notes},
    ).json()["session_id"]

    assert "CV LANGUAGE: 'uk'" in llm.calls[-1]["user"]
    preview = client.get(f"/sessions/{sid}/preview").json()
    accepted_ids = {e["target_id"] for e in preview["edits"]}
    assert "exp1.b1" in accepted_ids
    assert "exp1.b2" not in accepted_ids
    assert any(
        "language mismatch" in "; ".join(r["reasons"])
        for r in preview["rejected"]
        if r["edit"]["target_id"] == "exp1.b2"
    )

    tailored_cv = CVData.model_validate(preview["cv"])
    md = render_markdown(tailored_cv)
    assert "## Про себе" in md
    assert "## Навички" in md
    assert "## Досвід роботи" in md
    assert "## Summary" not in md

    pdf_bytes = client.get(f"/sessions/{sid}/download", params={"format": "pdf"}).content
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(p.get_text("text") for p in pdf_doc)
    assert "Досвід роботи" in pdf_text
    assert "Розробив сервіс обробки платежів на FastAPI з кешуванням у Redis" in pdf_text

    llm_extracted_uk = CVData.from_extracted(
        ExtractedCV(
            name="Олена Коваль",
            summary="Інженерка програмного забезпечення на Python.",
            skills=["Python", "FastAPI"],
            experience=[
                ExtractedExperience(
                    title="Backend розробниця",
                    company=" SoftUA",
                    bullets=["Створювала вебсервіси на FastAPI"],
                )
            ],
            section_titles=SectionTitles(summary="Про себе", experience="Досвід роботи"),
        )
    )
    assert llm_extracted_uk.language == "uk"
    assert "## Про себе" in render_markdown(llm_extracted_uk)
    docx_doc = docx.Document(io.BytesIO(render_docx(llm_extracted_uk)))
    docx_text = "\n".join(p.text for p in docx_doc.paragraphs)
    assert "Досвід роботи" in docx_text


def test_english_cv_with_ukrainian_job_rejects_ukrainian_translation() -> None:
    en_cv = CVData.from_extracted(
        ExtractedCV(
            name="Jane Doe",
            summary="Backend developer building Python services.",
            skills=["Python", "Django"],
            experience=[
                ExtractedExperience(
                    title="Backend Developer",
                    company="Acme",
                    bullets=["Worked on billing API in Django"],
                )
            ],
        )
    )
    llm = FakeLLM(
        {
            RewriteResponse: RewriteResponse(
                edits=[
                    ProposedEdit(
                        target_id="exp1.b1",
                        proposed_text="Працювала над billing API на Django",
                        why_changed="Ukrainian job posting",
                        evidence=[
                            Evidence(source=SourceKind.CV, quote="Worked on billing API in Django")
                        ],
                    )
                ]
            )
        }
    )
    job = JobAnalysis(role="Python розробник", must_have=["Python", "Django"])
    res = propose_edits(
        llm, SETTINGS, en_cv, job, Sources(cv_text="Worked on billing API in Django")
    )
    assert "CV LANGUAGE: 'en'" in llm.calls[0]["user"]
    assert res.edits == []
    assert any("language mismatch" in "; ".join(r.reasons) for r in res.rejected)


def test_scoped_grounding_blocks_cross_company_tech_and_metric_transfer() -> None:
    cv_text = "Deployed services on AWS cutting latency by 40%\nMaintained legacy PHP billing app"
    cv = CVData.from_extracted(
        ExtractedCV(
            name="Jane Doe",
            summary="Backend engineer",
            skills=["AWS", "PHP", "Python"],
            experience=[
                ExtractedExperience(
                    title="Senior Engineer",
                    company="CloudCorp",
                    period="2023-2025",
                    bullets=["Deployed services on AWS cutting latency by 40%"],
                ),
                ExtractedExperience(
                    title="Junior Dev",
                    company="OldShop",
                    period="2020-2021",
                    bullets=["Maintained legacy PHP billing app"],
                ),
            ],
        )
    )
    llm = FakeLLM(
        {
            RewriteResponse: RewriteResponse(
                edits=[
                    ProposedEdit(
                        target_id="exp2.b1",
                        proposed_text="Maintained PHP billing app on AWS cutting latency by 40%",
                        why_changed="Smuggles CloudCorp AWS and 40% into OldShop",
                        evidence=[
                            Evidence(
                                source=SourceKind.CV, quote="Maintained legacy PHP billing app"
                            ),
                            Evidence(
                                source=SourceKind.CV,
                                quote="Deployed services on AWS cutting latency by 40%",
                            ),
                        ],
                    ),
                    ProposedEdit(
                        target_id="summary",
                        proposed_text="Backend engineer deploying services on AWS",
                        why_changed="Summary may reference any role in CV",
                        evidence=[
                            Evidence(source=SourceKind.CV, quote="Backend engineer"),
                            Evidence(source=SourceKind.CV, quote="Deployed services on AWS"),
                        ],
                    ),
                ]
            )
        }
    )
    res = propose_edits(
        llm,
        SETTINGS,
        cv,
        JobAnalysis(role="Cloud Engineer", must_have=["AWS"]),
        Sources(cv_text=cv_text),
    )
    assert [e.target_id for e in res.edits] == ["summary"]
    assert [r.edit.target_id for r in res.rejected] == ["exp2.b1"]


def test_symbol_boundaries_and_abbreviation_word_boundaries() -> None:
    assert has_term("Experience with C++ and C#", "C") is False
    assert has_term("Experience with C, C++ and Python", "C") is True
    assert has_term("Wrote low-latency C++20 services", "C++") is True
    assert has_term("Built APIs in C#/.NET", "C#") is True

    original = "Wrote unit tests and maintained billing backend"
    sources = {SourceKind.CV: original, SourceKind.EXPERIENCE_NOTES: "", SourceKind.GAP_ANSWER: ""}
    proposed = ProposedEdit(
        target_id="exp1.b1",
        proposed_text="Wrote TS unit tests and maintained AI billing backend",
        why_changed="Injected TS and AI substrings",
        evidence=[Evidence(source=SourceKind.CV, quote=original)],
    )
    grounded, reasons = check_edit(proposed, original, sources)
    assert grounded is None
    assert any("TS" in r and "AI" in r for r in reasons)


def test_empty_reasoning_effort_health_errors_and_fenced_prose_json() -> None:
    cfg = Settings(
        _env_file=None,
        llm_extraction_reasoning_effort="   ",
        llm_rewrite_reasoning_effort="null",
    )
    assert cfg.llm_extraction_reasoning_effort is None
    assert cfg.llm_rewrite_reasoning_effort is None

    captured: dict[str, Any] = {}

    def _create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='Sure! Here is the JSON:\n```json\n{"role": "Platform"}\n```\nDone.'
                    ),
                    finish_reason="stop",
                )
            ]
        )

    llm = OpenAICompatibleLLM(cfg)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    job = llm.complete(
        system="s",
        user="u",
        schema=JobAnalysis,
        model="gpt-4o-mini",
        temperature=0.0,
        reasoning_effort=cfg.llm_extraction_reasoning_effort,
    )
    assert job.role == "Platform"
    assert "reasoning_effort" not in captured

    assert (
        parse_json_output('Result: {"role": "Data Engineer"}', JobAnalysis).role == "Data Engineer"
    )

    req = httpx.Request("GET", "http://127.0.0.1:11434/v1/models")
    resp_401 = httpx.Response(401, request=req, json={"error": {"message": "bad key"}})
    auth_err = openai.AuthenticationError("bad key", response=resp_401, body=None)
    llm._client = SimpleNamespace(
        models=SimpleNamespace(list=lambda: (_ for _ in ()).throw(auth_err))
    )
    with pytest.raises(LLMError, match="rejected the API key"):
        llm.ensure_models(["qwen3.5:2b"])

    resp_404 = httpx.Response(404, request=req, json={"error": {"message": "no /models"}})
    not_found = openai.NotFoundError("no /models", response=resp_404, body=None)
    llm._client = SimpleNamespace(
        models=SimpleNamespace(list=lambda: (_ for _ in ()).throw(not_found))
    )
    llm.ensure_models(["qwen3.5:2b"])


def test_cli_exports_real_pdf_and_docx_and_rejects_bad_suffix(tmp_path: Path) -> None:
    cv_path = tmp_path / "cv.md"
    cv_path.write_text(
        "# Jane Doe\njane@example.com\n\n## Skills\nPython, FastAPI\n\n"
        "## Experience\n### Backend Dev — Acme (2022-2025)\n- Built API in FastAPI\n",
        encoding="utf-8",
    )
    job_path = tmp_path / "job.txt"
    job_path.write_text("Backend Engineer with Python and FastAPI", encoding="utf-8")

    llm = FakeLLM(
        {
            JobAnalysis: JobAnalysis(role="Backend Engineer", must_have=["Python", "FastAPI"]),
            RewriteResponse: RewriteResponse(edits=[]),
        }
    )

    pdf_out = tmp_path / "tailored.pdf"
    assert run_tailor(cv_path, job_path, None, pdf_out, llm, SETTINGS) == 0
    assert pdf_out.read_bytes().startswith(b"%PDF")
    with pymupdf.open(pdf_out) as doc:
        assert "Jane Doe" in doc[0].get_text("text")

    docx_out = tmp_path / "tailored.docx"
    assert run_tailor(cv_path, job_path, None, docx_out, llm, SETTINGS) == 0
    assert "Jane Doe" in "\n".join(p.text for p in docx.Document(str(docx_out)).paragraphs)

    assert cli_main(["tailor", str(cv_path), str(job_path), "-o", str(tmp_path / "out.doc")]) == 1


async def test_api_diff_update_upload_limit_store_pruning_and_mcp_extension_guard(
    tmp_path: Path,
) -> None:
    assert split_skills("Python, FastAPI, Docker") == ["Python", "FastAPI", "Docker"]
    assert split_skills("Python, FastAPI\nDocker, Redis") == [
        "Python",
        "FastAPI",
        "Docker",
        "Redis",
    ]

    big_file = UploadFile(filename="huge.pdf", file=io.BytesIO(b"x" * 100))
    with pytest.raises(DocumentError, match="upload limit"):
        _read_upload_bytes(big_file, max_bytes=32)

    store = SessionStore(max_sessions=2, ttl_seconds=0.01)
    s1 = store.create("cv1", "job1")
    s1.mark_ready()
    time.sleep(0.02)
    assert store.get(s1.id) is None

    s2 = store.create("cv2", "job2")
    s2.mark_ready()
    s3 = store.create("cv3", "job3")
    s3.mark_ready()
    s4 = store.create("cv4", "job4")
    assert store.get(s2.id) is None
    assert store.get(s4.id) is not None

    llm = FakeLLM(
        {
            ExtractedCV: ExtractedCV(
                name="Jane Doe",
                summary="Python developer",
                skills=["Python"],
                experience=[
                    ExtractedExperience(
                        title="Dev", company="Acme", bullets=["Built API in Python"]
                    )
                ],
            ),
            JobAnalysis: JobAnalysis(role="Backend", must_have=["Python"]),
            RewriteResponse: RewriteResponse(
                edits=[
                    ProposedEdit(
                        target_id="summary",
                        proposed_text="Backend Python developer",
                        why_changed="Role alignment",
                        evidence=[Evidence(source=SourceKind.CV, quote="Python developer")],
                    )
                ]
            ),
        }
    )
    client = TestClient(create_app(llm=llm, settings=SETTINGS))
    sid = client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", b"Jane Doe\n- Built API in Python", "text/plain")},
        data={"job_text": "Backend Python"},
    ).json()["session_id"]
    patched = client.patch(
        f"/sessions/{sid}/edits",
        json={
            "edits": [{"target_id": "summary", "action": "edit", "text": "Staff Python Engineer"}]
        },
    ).json()
    assert "{+Staff+}" in patched["edits"][0]["diff"]

    mcp = create_mcp_server(llm=llm, settings=SETTINGS)
    with pytest.raises(ToolError, match="extension must match"):
        await mcp.call_tool(
            "export_cv",
            {
                "cv": CVData(name="Jane Doe").model_dump(),
                "output_path": str(tmp_path / "bad.bashrc"),
                "format": "md",
            },
        )


def test_automated_polish_and_german_cvs_keep_language_and_headings_against_english_job() -> None:
    pl_bullet = "Tworzyłem skalowalne mikroserwisy płatnicze oraz automatyczne testy integracyjne"
    pl_cv = CVData.from_extracted(
        ExtractedCV(
            name="Jan Kowalski",
            summary="Inżynier oprogramowania specjalizujący się w systemach rozproszonych.",
            skills=["Python", "FastAPI", "PostgreSQL"],
            experience=[
                ExtractedExperience(
                    title="Programista Backend",
                    company="PolTech",
                    period="2022-2025",
                    bullets=[pl_bullet],
                )
            ],
            section_titles=SectionTitles(
                summary="Podsumowanie",
                skills="Umiejętności",
                experience="Doświadczenie zawodowe",
            ),
        )
    )
    assert pl_cv.language == "pl"

    llm_pl = FakeLLM(
        {
            RewriteResponse: RewriteResponse(
                edits=[
                    ProposedEdit(
                        target_id="exp1.b1",
                        proposed_text=(
                            "Projektowałem i tworzyłem skalowalne mikroserwisy płatnicze "
                            "oraz automatyczne testy integracyjne w FastAPI"
                        ),
                        why_changed="Matches FastAPI payment microservices",
                        evidence=[
                            Evidence(source=SourceKind.CV, quote=pl_bullet),
                            Evidence(source=SourceKind.EXPERIENCE_NOTES, quote="w FastAPI"),
                        ],
                    ),
                    ProposedEdit(
                        target_id="summary",
                        proposed_text=(
                            "Backend software engineer specializing in distributed payment "
                            "systems and high-availability services."
                        ),
                        why_changed="Wrongly translated Polish summary into English",
                        evidence=[
                            Evidence(
                                source=SourceKind.CV,
                                quote="Inżynier oprogramowania specjalizujący się",
                            )
                        ],
                    ),
                ]
            )
        }
    )
    res_pl = propose_edits(
        llm_pl,
        SETTINGS,
        pl_cv,
        JobAnalysis(role="Senior Backend Engineer", must_have=["FastAPI"]),
        Sources(cv_text=pl_bullet, experience_notes="Budowałem serwisy w FastAPI."),
    )
    assert "CV LANGUAGE: 'pl'" in llm_pl.calls[0]["user"]
    assert [e.target_id for e in res_pl.edits] == ["exp1.b1"]
    assert [r.edit.target_id for r in res_pl.rejected] == ["summary"]
    assert any("language mismatch" in "; ".join(r.reasons) for r in res_pl.rejected)
    assert "## Doświadczenie zawodowe" in render_markdown(pl_cv)

    de_bullet = "Entwicklung skalierbarer Zahlungsdienste und automatisierter Integrationstests"
    de_cv = CVData.from_extracted(
        ExtractedCV(
            name="Max Mustermann",
            summary="Softwareentwickler mit Schwerpunkt auf verteilten Backend-Systemen.",
            skills=["Python", "Docker"],
            experience=[
                ExtractedExperience(
                    title="Backend-Entwickler",
                    company="FinDe GmbH",
                    bullets=[de_bullet],
                )
            ],
            section_titles=SectionTitles(experience="Berufserfahrung"),
        )
    )
    assert de_cv.language == "de"
    assert "## Berufserfahrung" in render_markdown(de_cv)


def test_docx_list_bullet_roundtrip_two_char_quotes_queue_full_and_no_ext_guard(
    tmp_path: Path,
) -> None:
    cv = CVData.from_extracted(
        ExtractedCV(
            name="Jane Doe",
            headline="Backend Developer",
            contacts=Contacts(email="jane@example.com"),
            summary="Python engineer.",
            skills=["Python", "Go", "C#"],
            experience=[
                ExtractedExperience(
                    title="Backend Developer",
                    company="Acme",
                    period="2022-2025",
                    bullets=[
                        "Built billing API in Go",
                        "Maintained reporting service in C#",
                    ],
                )
            ],
            education=["BSc Computer Science, KPI"],
        )
    )
    docx_bytes = render_docx(cv)
    loaded = load_document_bytes(docx_bytes, "tailored_cv.docx")
    reparsed = parse_cv_fast(loaded)
    assert reparsed is not None
    assert reparsed.name == "Jane Doe"
    assert [b.text for b in reparsed.experience[0].bullets] == [
        "Built billing API in Go",
        "Maintained reporting service in C#",
    ]

    assert contains("Built billing API in Go", "Go") is True
    assert contains("Built billing API in Django", "Go") is False
    assert contains("Maintained reporting service in C#", "C#") is True

    no_ext = tmp_path / "passwd"
    no_ext.write_text("root:x:0:0", encoding="utf-8")
    with pytest.raises(DocumentError, match="unsupported file type"):
        load_document(no_ext)

    store = SessionStore(max_sessions=2, ttl_seconds=60.0)
    active1 = store.create("cv1", "job1")
    assert active1.to_status().stage == "queued"
    assert active1.to_status().progress_percent == 0
    store.create("cv2", "job2")
    with pytest.raises(QueueFullError, match="queue is full"):
        store.create("cv3", "job3")
    assert store.get(active1.id) is not None
