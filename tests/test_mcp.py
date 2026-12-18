import json
from pathlib import Path
from typing import Any

import docx
import pymupdf
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from rolefit_ai.config import Settings
from rolefit_ai.errors import LLMError
from rolefit_ai.mcp_server import create_mcp_server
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

SETTINGS = Settings(_env_file=None, llm_extraction_temperature=0.0, llm_rewrite_temperature=0.25)

STRUCTURED_CV = """# Jane Doe
jane@example.com

## Summary
Python developer building backend APIs.

## Skills
Python, Django

## Experience
### Backend Developer — Acme (2022–2024)
- Worked on billing API in Django
- Wrote tests with pytest
"""

UNSTRUCTURED_CV = "Jane Doe\njane@example.com\nWorked on billing API in Django and pytest tests."


class FakeLLM:
    def __init__(
        self,
        responses: dict[type, Any] | None = None,
        complete_error: Exception | None = None,
    ) -> None:
        self.responses = responses or {}
        self.complete_error = complete_error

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
        if self.complete_error is not None:
            raise self.complete_error
        return self.responses[schema]


def _decode_tool_result(result: Any) -> dict[str, Any]:
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[1]
    if isinstance(result, dict):
        return result
    if isinstance(result, list) and result:
        return json.loads(result[0].text)
    raise AssertionError(f"Unexpected tool result format: {type(result)!r} -> {result!r}")


def _default_llm() -> FakeLLM:
    return FakeLLM(
        {
            ExtractedCV: ExtractedCV(
                name="Jane Doe",
                contacts=Contacts(email="jane@example.com"),
                summary="Python developer building backend APIs.",
                skills=["Python", "Django"],
                experience=[
                    ExtractedExperience(
                        title="Backend Developer",
                        company="Acme",
                        period="2022–2024",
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
                ]
            ),
        }
    )


async def test_list_tools_exposes_all_expected_tools() -> None:
    server = create_mcp_server(llm=_default_llm(), settings=SETTINGS)
    tools = await server.list_tools()
    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == {
        "parse_cv",
        "validate_and_apply_edits",
        "export_cv",
        "tailor_cv_local",
    }
    for tool in tools:
        assert tool.inputSchema["type"] == "object"
        assert "properties" in tool.inputSchema


async def test_parse_cv_deterministic_skips_llm(tmp_path: Path) -> None:
    cv_path = tmp_path / "cv.md"
    cv_path.write_text(STRUCTURED_CV, encoding="utf-8")

    server = create_mcp_server(
        llm=FakeLLM(complete_error=LLMError("Ollama should not be called")),
        settings=SETTINGS,
    )
    data = _decode_tool_result(await server.call_tool("parse_cv", {"cv_path": str(cv_path)}))

    assert data["parsed"] is True
    assert data["parser"] == "deterministic"
    assert data["editable_texts"]["summary"] == "Python developer building backend APIs."
    assert data["editable_texts"]["exp1.b1"] == "Worked on billing API in Django"
    assert data["skills"] == ["Python", "Django"]
    assert data["unverified_items"] == []


async def test_parse_cv_unstructured_hint_and_llm_fallback(tmp_path: Path) -> None:
    cv_path = tmp_path / "cv.txt"
    cv_path.write_text(UNSTRUCTURED_CV, encoding="utf-8")

    server = create_mcp_server(llm=_default_llm(), settings=SETTINGS)

    no_fallback = _decode_tool_result(
        await server.call_tool("parse_cv", {"cv_path": str(cv_path), "use_llm_fallback": False})
    )
    assert no_fallback["parsed"] is False
    assert no_fallback["parser"] is None
    assert "Worked on billing API in Django" in no_fallback["cv_text"]
    assert no_fallback["hint"]

    with_fallback = _decode_tool_result(
        await server.call_tool("parse_cv", {"cv_path": str(cv_path), "use_llm_fallback": True})
    )
    assert with_fallback["parsed"] is True
    assert with_fallback["parser"] == "llm"
    assert with_fallback["cv"]["name"] == "Jane Doe"
    assert with_fallback["editable_texts"]["exp1.b1"] == "Worked on billing API in Django"


async def test_validate_and_apply_edits_grounds_edits_and_skills(tmp_path: Path) -> None:
    cv_path = tmp_path / "cv.md"
    cv_path.write_text(STRUCTURED_CV, encoding="utf-8")
    server = create_mcp_server(llm=_default_llm(), settings=SETTINGS)

    parsed = _decode_tool_result(await server.call_tool("parse_cv", {"cv_path": str(cv_path)}))
    notes = "Added Redis caching for exchange rates."

    result = _decode_tool_result(
        await server.call_tool(
            "validate_and_apply_edits",
            {
                "cv": parsed["cv"],
                "cv_text": parsed["cv_text"],
                "experience_notes": notes,
                "job_keywords": ["Redis", "Kafka"],
                "added_skills": ["Redis", "Kubernetes", "Python"],
                "edits": [
                    {
                        "target_id": "exp1.b1",
                        "proposed_text": "Developed billing API in Django with Redis caching",
                        "why_changed": "Highlights Django and Redis experience.",
                        "evidence": [
                            {"source": "cv", "quote": "Worked on billing API in Django"},
                            {"source": "experience_notes", "quote": "Added Redis caching"},
                        ],
                    },
                    {
                        "target_id": "exp1.b1",
                        "proposed_text": "Duplicate edit for same bullet",
                        "why_changed": "Duplicate test",
                        "evidence": [{"source": "cv", "quote": "Worked on billing API in Django"}],
                    },
                    {
                        "target_id": "exp1.b2",
                        "proposed_text": "Wrote 99 tests with pytest and Kafka",
                        "why_changed": "Unsupported number and tech",
                        "evidence": [{"source": "cv", "quote": "Wrote tests with pytest"}],
                    },
                    {
                        "target_id": "missing.id",
                        "proposed_text": "Unknown bullet",
                        "why_changed": "Invalid id",
                        "evidence": [{"source": "cv", "quote": "Wrote tests with pytest"}],
                    },
                ],
            },
        )
    )

    assert [e["target_id"] for e in result["accepted"]] == ["exp1.b1"]
    assert len(result["rejected"]) == 3
    rejected_reasons = ["; ".join(r["reasons"]) for r in result["rejected"]]
    assert any("duplicate edit" in r for r in rejected_reasons)
    assert any("new numbers" in r or "technologies/terms" in r for r in rejected_reasons)
    assert any("unknown target_id" in r for r in rejected_reasons)

    assert result["added_skills"] == ["Redis"]
    assert result["rejected_skills"] == ["Kubernetes"]
    assert result["tailored_cv"]["skills"] == ["Python", "Django", "Redis"]
    assert "Developed billing API in Django with Redis caching" in result["markdown"]


async def test_export_cv_pdf_docx_and_md(tmp_path: Path) -> None:
    cv_path = tmp_path / "cv.md"
    cv_path.write_text(STRUCTURED_CV, encoding="utf-8")
    server = create_mcp_server(llm=_default_llm(), settings=SETTINGS)
    parsed = _decode_tool_result(await server.call_tool("parse_cv", {"cv_path": str(cv_path)}))

    pdf_out = tmp_path / "out" / "cv.pdf"
    pdf_res = _decode_tool_result(
        await server.call_tool(
            "export_cv",
            {"cv": parsed["cv"], "output_path": str(pdf_out), "format": "pdf"},
        )
    )
    assert pdf_res["format"] == "pdf"
    assert pdf_res["bytes_written"] > 100
    assert pdf_out.read_bytes().startswith(b"%PDF")
    with pymupdf.open(pdf_out) as doc:
        assert "Jane Doe" in "\n".join(page.get_text("text") for page in doc)

    docx_out = tmp_path / "out" / "cv.docx"
    docx_res = _decode_tool_result(
        await server.call_tool(
            "export_cv",
            {"cv": parsed["cv"], "output_path": str(docx_out), "format": "docx"},
        )
    )
    assert docx_res["format"] == "docx"
    word_doc = docx.Document(str(docx_out))
    assert "Jane Doe" in "\n".join(p.text for p in word_doc.paragraphs)

    md_out = tmp_path / "out" / "cv.md"
    md_res = _decode_tool_result(
        await server.call_tool(
            "export_cv",
            {"cv": parsed["cv"], "output_path": str(md_out), "format": "md"},
        )
    )
    assert md_res["format"] == "md"
    assert "# Jane Doe" in md_out.read_text(encoding="utf-8")


async def test_tailor_cv_local_end_to_end_and_export(tmp_path: Path) -> None:
    cv_path = tmp_path / "cv.md"
    cv_path.write_text(STRUCTURED_CV, encoding="utf-8")
    out_pdf = tmp_path / "tailored.pdf"

    server = create_mcp_server(llm=_default_llm(), settings=SETTINGS)
    data = _decode_tool_result(
        await server.call_tool(
            "tailor_cv_local",
            {
                "cv_path": str(cv_path),
                "job_description": "Backend Engineer requiring Python, Django, Redis, Docker.",
                "notes": "Added Redis caching for exchange rates.",
                "output_path": str(out_pdf),
                "output_format": "pdf",
            },
        )
    )

    accepted_ids = {e["target_id"] for e in data["accepted"]}
    assert accepted_ids == {"exp1.b1", "skills"}
    assert len(data["rejected"]) == 1
    assert data["rejected"][0]["edit"]["target_id"] == "exp1.b2"
    assert data["missing_requirements"] == ["Docker", "Kafka"]
    assert "Developed billing API in Django with Redis caching" in data["markdown"]
    assert data["export"]["format"] == "pdf"
    assert out_pdf.read_bytes().startswith(b"%PDF")


async def test_parse_cv_missing_file_and_empty_job_errors(tmp_path: Path) -> None:
    server = create_mcp_server(llm=_default_llm(), settings=SETTINGS)

    with pytest.raises(ToolError, match="File not found"):
        await server.call_tool("parse_cv", {"cv_path": str(tmp_path / "missing.pdf")})

    cv_path = tmp_path / "cv.md"
    cv_path.write_text(STRUCTURED_CV, encoding="utf-8")
    with pytest.raises(ToolError, match="empty"):
        await server.call_tool(
            "tailor_cv_local",
            {"cv_path": str(cv_path), "job_description": "   "},
        )
