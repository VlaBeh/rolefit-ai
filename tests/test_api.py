import io
from typing import Any

import docx
import pymupdf
from fastapi.testclient import TestClient

from rolefit_ai.api import create_app
from rolefit_ai.api.store import SessionStore
from rolefit_ai.config import Settings
from rolefit_ai.errors import LLMError
from rolefit_ai.schemas import (
    Contacts,
    Evidence,
    ExtractedCV,
    ExtractedExperience,
    JobAnalysis,
    ProposedEdit,
    RewriteResponse,
    SourceKind,
)

CV_TEXT = (
    "Jane Doe\njane@example.com\n"
    "Summary: Python developer\n"
    "- Worked on billing API in Django\n"
    "- Wrote tests with pytest"
)
JOB_TEXT = "Backend Engineer requiring Python, Django, Redis, Docker, Kafka."
NOTES_TEXT = "Added Redis caching for exchange rates."
SETTINGS = Settings(_env_file=None, llm_extraction_temperature=0.0, llm_rewrite_temperature=0.25)


class FakeLLM:
    def __init__(
        self,
        responses: dict[type, Any],
        health_error: LLMError | None = None,
        complete_error: Exception | None = None,
    ) -> None:
        self.responses = responses
        self.health_error = health_error
        self.complete_error = complete_error

    def ensure_models(self, _models: list[str]) -> None:
        if self.health_error is not None:
            raise self.health_error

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
        if on_chunk is not None:
            on_chunk(3)
        if self.complete_error is not None:
            raise self.complete_error
        return self.responses[schema]


def _default_llm() -> FakeLLM:
    return FakeLLM(
        {
            ExtractedCV: ExtractedCV(
                name="Jane Doe",
                contacts=Contacts(email="jane@example.com"),
                summary="Python developer",
                skills=["Python", "Django"],
                experience=[
                    ExtractedExperience(
                        title="Backend Dev",
                        company="Acme",
                        bullets=["Worked on billing API in Django", "Wrote tests with pytest"],
                    )
                ],
            ),
            JobAnalysis: JobAnalysis(
                role="Backend Engineer",
                must_have=["Python", "Django", "Redis", "Docker"],
                nice_to_have=["Kafka"],
            ),
            RewriteResponse: RewriteResponse(
                edits=[
                    ProposedEdit(
                        target_id="exp1.b1",
                        proposed_text="Developed billing API in Django with Redis caching",
                        why_changed="Matches Django and Redis requirements",
                        evidence=[
                            Evidence(source=SourceKind.CV, quote="Worked on billing API in Django"),
                            Evidence(
                                source=SourceKind.EXPERIENCE_NOTES, quote="Added Redis caching"
                            ),
                        ],
                    ),
                    ProposedEdit(
                        target_id="exp1.b2",
                        proposed_text="Wrote tests with pytest on Kafka",
                        why_changed="Matches Kafka",
                        evidence=[Evidence(source=SourceKind.CV, quote="Wrote tests with pytest")],
                    ),
                    ProposedEdit(
                        target_id="summary",
                        proposed_text="Backend Python developer",
                        why_changed="Aligns summary with role",
                        evidence=[Evidence(source=SourceKind.CV, quote="Python developer")],
                    ),
                ]
            ),
        }
    )


def _client(llm: FakeLLM | None = None, store: SessionStore | None = None) -> TestClient:
    return TestClient(create_app(llm=llm or _default_llm(), settings=SETTINGS, store=store))


def test_web_ui_served_at_root() -> None:
    resp = _client().get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert "RoleFit AI" in resp.text


def test_health_ok_and_llm_failure() -> None:
    ok = _client().get("/health")
    assert ok.status_code == 200
    assert ok.json()["status"] == "ok"

    bad = _client(FakeLLM({}, health_error=LLMError("Ollama is down"))).get("/health")
    assert bad.status_code == 502
    assert "Ollama is down" in bad.json()["detail"]


def test_streamlined_flow_preview_patch_and_downloads() -> None:
    client = _client()

    start_resp = client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", CV_TEXT.encode("utf-8"), "text/plain")},
        data={"job_text": JOB_TEXT, "notes_text": NOTES_TEXT},
    )
    assert start_resp.status_code == 202
    start = start_resp.json()
    session_id = start["session_id"]
    assert start["status"] == "processing"
    assert start["step"] == 1
    assert start["poll_after_seconds"] == 2
    assert start["estimated_remaining_seconds"] > 0

    status_resp = client.get(f"/sessions/{session_id}/status")
    assert status_resp.status_code == 200
    status = status_resp.json()
    assert status["status"] == "ready"
    assert status["stage"] == "done"
    assert status["progress_percent"] == 100
    assert status["tokens_generated"] == 9
    assert status["next_step"] == f"GET /sessions/{session_id}/preview"

    prev_resp = client.get(f"/sessions/{session_id}/preview")
    assert prev_resp.status_code == 200
    prev = prev_resp.json()
    assert prev["job_role"] == "Backend Engineer"
    assert prev["missing_requirements"] == ["Docker", "Kafka"]
    assert prev["counts"] == {"accepted": 3, "edited": 0, "rejected": 0}
    assert [e["target_id"] for e in prev["edits"]] == ["exp1.b1", "summary", "skills"]
    assert [r["edit"]["target_id"] for r in prev["rejected"]] == ["exp1.b2"]
    assert prev["cv"]["experience"][0]["bullets"][0]["text"] == (
        "Developed billing API in Django with Redis caching"
    )
    assert prev["cv"]["skills"] == ["Python", "Django", "Redis"]

    pdf_resp = client.get(f"/sessions/{session_id}/download", params={"format": "pdf"})
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert 'filename="tailored_cv.pdf"' in pdf_resp.headers["content-disposition"]
    with pymupdf.open(stream=pdf_resp.content, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(p.get_text("text") for p in pdf_doc)
    assert "Developed billing API in Django with Redis caching" in pdf_text
    assert "Redis" in pdf_text

    docx_resp = client.get(f"/sessions/{session_id}/download", params={"format": "docx"})
    assert docx_resp.status_code == 200
    assert 'filename="tailored_cv.docx"' in docx_resp.headers["content-disposition"]
    word_doc = docx.Document(io.BytesIO(docx_resp.content))
    word_text = "\n".join(p.text for p in word_doc.paragraphs)
    assert "Developed billing API in Django with Redis caching" in word_text

    patch_resp = client.patch(
        f"/sessions/{session_id}/edits",
        json={
            "edits": [
                {"target_id": "exp1.b1", "action": "reject"},
                {"target_id": "summary", "action": "edit", "text": "Senior Python Engineer"},
            ]
        },
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.json()
    assert patched["counts"] == {"accepted": 1, "edited": 1, "rejected": 1}
    assert patched["cv"]["summary"] == "Senior Python Engineer"
    assert patched["cv"]["experience"][0]["bullets"][0]["text"] == "Worked on billing API in Django"

    updated_docx = client.get(f"/sessions/{session_id}/download", params={"format": "docx"})
    updated_text = "\n".join(
        p.text for p in docx.Document(io.BytesIO(updated_docx.content)).paragraphs
    )
    assert "Senior Python Engineer" in updated_text
    assert "Worked on billing API in Django" in updated_text


def test_tailor_accepts_binary_cvs_and_job_file() -> None:
    client = _client()

    doc = docx.Document()
    doc.add_paragraph("Jane Doe")
    doc.add_paragraph("- Built API in Django")
    docx_buf = io.BytesIO()
    doc.save(docx_buf)

    resp_docx = client.post(
        "/tailor",
        files={
            "cv_file": ("cv.docx", docx_buf.getvalue(), "application/octet-stream"),
            "job_file": ("job.txt", JOB_TEXT.encode("utf-8"), "text/plain"),
        },
    )
    assert resp_docx.status_code == 202
    assert (
        client.get(f"/sessions/{resp_docx.json()['session_id']}/status").json()["status"] == "ready"
    )

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Jane Doe\n- Built API in Django")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    resp_pdf = client.post(
        "/tailor",
        files={"cv_file": ("cv.pdf", pdf_bytes, "application/pdf")},
        data={"job_text": JOB_TEXT},
    )
    assert resp_pdf.status_code == 202
    assert (
        client.get(f"/sessions/{resp_pdf.json()['session_id']}/status").json()["status"] == "ready"
    )


def test_validation_not_found_busy_and_failure_cases() -> None:
    client = _client()

    bad_cv = client.post(
        "/tailor",
        files={"cv_file": ("cv.rtf", b"hello", "text/rtf")},
        data={"job_text": JOB_TEXT},
    )
    assert bad_cv.status_code == 400
    assert "unsupported file type" in bad_cv.json()["detail"]

    no_job = client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", CV_TEXT.encode("utf-8"), "text/plain")},
    )
    assert no_job.status_code == 400

    both_jobs = client.post(
        "/tailor",
        files={
            "cv_file": ("cv.txt", CV_TEXT.encode("utf-8"), "text/plain"),
            "job_file": ("job.txt", JOB_TEXT.encode("utf-8"), "text/plain"),
        },
        data={"job_text": JOB_TEXT},
    )
    assert both_jobs.status_code == 400

    assert client.get("/sessions/missing/status").status_code == 404
    assert client.get("/sessions/missing/preview").status_code == 404
    assert client.patch("/sessions/missing/edits", json={"edits": []}).status_code == 404
    assert client.get("/sessions/missing/download").status_code == 404

    store = SessionStore()
    busy = store.create(cv_text=CV_TEXT, job_text=JOB_TEXT)
    busy_client = _client(store=store)
    assert busy_client.get(f"/sessions/{busy.id}/preview").status_code == 409
    assert busy_client.patch(f"/sessions/{busy.id}/edits", json={"edits": []}).status_code == 409
    assert busy_client.get(f"/sessions/{busy.id}/download").status_code == 409

    failing_client = _client(FakeLLM({}, complete_error=LLMError("Ollama timed out")))
    fail_id = failing_client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", CV_TEXT.encode("utf-8"), "text/plain")},
        data={"job_text": JOB_TEXT},
    ).json()["session_id"]
    fail_status = failing_client.get(f"/sessions/{fail_id}/status").json()
    assert fail_status["status"] == "failed"
    assert "Ollama timed out" in fail_status["error"]
    assert failing_client.get(f"/sessions/{fail_id}/preview").status_code == 400
    assert failing_client.get(f"/sessions/{fail_id}/download").status_code == 400


def test_patch_validation_and_zero_edits_flow() -> None:
    client = _client()
    sid = client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", CV_TEXT.encode("utf-8"), "text/plain")},
        data={"job_text": JOB_TEXT},
    ).json()["session_id"]

    assert (
        client.patch(
            f"/sessions/{sid}/edits",
            json={"edits": [{"target_id": "unknown", "action": "accept"}]},
        ).status_code
        == 400
    )
    assert (
        client.patch(
            f"/sessions/{sid}/edits",
            json={"edits": [{"target_id": "exp1.b1", "action": "edit", "text": "  "}]},
        ).status_code
        == 400
    )

    zero_client = _client(
        FakeLLM(
            {
                ExtractedCV: ExtractedCV(name="Jane Doe", skills=["Python"]),
                JobAnalysis: JobAnalysis(role="Backend", must_have=["Python"]),
                RewriteResponse: RewriteResponse(edits=[]),
            }
        )
    )
    zero_id = zero_client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", b"Jane Doe\nPython", "text/plain")},
        data={"job_text": "Python"},
    ).json()["session_id"]
    assert zero_client.get(f"/sessions/{zero_id}/preview").json()["edits"] == []
    assert (
        zero_client.get(f"/sessions/{zero_id}/download", params={"format": "pdf"}).status_code
        == 200
    )


def test_fast_parser_and_sha256_cache_skip_cv_llm_extraction() -> None:
    structured_cv = (
        "# Jane Doe\n"
        "jane@example.com\n\n"
        "## Summary\nPython developer\n\n"
        "## Skills\nPython, Django\n\n"
        "## Experience\n"
        "### Backend Dev — Acme (2022–2025)\n"
        "- Worked on billing API in Django\n"
        "- Wrote tests with pytest\n"
    )
    client = _client()
    fast_sid = client.post(
        "/tailor",
        files={"cv_file": ("cv.md", structured_cv.encode("utf-8"), "text/markdown")},
        data={"job_text": JOB_TEXT, "notes_text": NOTES_TEXT},
    ).json()["session_id"]
    fast_status = client.get(f"/sessions/{fast_sid}/status").json()
    assert fast_status["status"] == "ready"
    assert fast_status["tokens_generated"] == 6

    first_sid = client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", CV_TEXT.encode("utf-8"), "text/plain")},
        data={"job_text": JOB_TEXT},
    ).json()["session_id"]
    assert client.get(f"/sessions/{first_sid}/status").json()["tokens_generated"] == 9

    second_sid = client.post(
        "/tailor",
        files={"cv_file": ("cv.txt", CV_TEXT.encode("utf-8"), "text/plain")},
        data={"job_text": "Senior Backend Engineer with Python and Redis"},
    ).json()["session_id"]
    second_status = client.get(f"/sessions/{second_sid}/status").json()
    assert second_status["status"] == "ready"
    assert second_status["tokens_generated"] == 6
