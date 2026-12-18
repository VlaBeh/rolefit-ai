from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from rolefit_ai.cli import main
from rolefit_ai.config import Settings
from rolefit_ai.errors import DocumentError, LLMError
from rolefit_ai.ingestion import load_document
from rolefit_ai.llm import OpenAICompatibleLLM
from rolefit_ai.schemas import JobAnalysis

LOCAL = Settings(_env_file=None, llm_base_url="http://127.0.0.1:9/v1", llm_timeout_seconds=5)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="File not found"):
        load_document(tmp_path / "nope.pdf")


@pytest.mark.parametrize(("name", "match"), [("cv.doc", "legacy .doc"), ("cv.rtf", "unsupported")])
def test_unsupported_types(tmp_path: Path, name: str, match: str) -> None:
    path = tmp_path / name
    path.write_text("x")
    with pytest.raises(DocumentError, match=match):
        load_document(path)


def test_empty_and_non_utf8_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n")
    with pytest.raises(DocumentError, match="No text found"):
        load_document(empty)
    latin = tmp_path / "latin.txt"
    latin.write_bytes("café".encode("cp1252"))
    with pytest.raises(DocumentError, match="UTF-8"):
        load_document(latin)


def test_corrupted_pdf(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"not a pdf at all")
    with pytest.raises(DocumentError, match="Could not read"):
        load_document(path)


def _llm_with(fake) -> OpenAICompatibleLLM:
    llm = OpenAICompatibleLLM(LOCAL)
    llm._client = fake
    return llm


def _raise(exc):
    def _f(*_a, **_k):
        raise exc

    return _f


def test_connection_error_explains_ollama() -> None:
    req = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    fake = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=_raise(openai.APIConnectionError(request=req)))
        )
    )
    with pytest.raises(LLMError, match="ollama serve"):
        _llm_with(fake).complete(
            system="s", user="u", schema=JobAnalysis, model="qwen3.5:9b", temperature=0
        )


def test_missing_model_suggests_pull() -> None:
    req = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    resp = httpx.Response(404, request=req, json={"error": {"message": "model not found"}})
    err = openai.NotFoundError("model not found", response=resp, body=None)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_raise(err))))
    with pytest.raises(LLMError, match="ollama pull qwen3.5:9b"):
        _llm_with(fake).complete(
            system="s", user="u", schema=JobAnalysis, model="qwen3.5:9b", temperature=0
        )


def test_ensure_models_reports_missing_and_accepts_latest_tag() -> None:
    listed = [SimpleNamespace(id="qwen3.5:9b"), SimpleNamespace(id="llama3:latest")]
    llm = _llm_with(SimpleNamespace(models=SimpleNamespace(list=lambda: listed)))
    llm.ensure_models(["qwen3.5:9b", "llama3"])
    with pytest.raises(LLMError, match="ollama pull qwen3:14b"):
        llm.ensure_models(["qwen3.5:9b", "qwen3:14b"])


def test_cli_reports_missing_cv_without_traceback(tmp_path: Path, capsys) -> None:
    job = tmp_path / "job.txt"
    job.write_text("Backend developer, Python")
    code = main(["tailor", str(tmp_path / "missing.pdf"), str(job)])
    assert code == 1
    assert "File not found" in capsys.readouterr().err


def test_cli_reports_unreachable_ollama(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    cv, job = tmp_path / "cv.txt", tmp_path / "job.txt"
    cv.write_text("Jane\n- Built API in Python")
    job.write_text("Backend developer, Python")
    code = main(["tailor", str(cv), str(job), "-o", str(tmp_path / "out.md")])
    assert code == 1
    assert "Cannot connect" in capsys.readouterr().err


def test_streaming_passes_reasoning_effort_and_reports_chunks() -> None:
    captured: dict[str, object] = {}

    def _create(**kwargs):
        captured.update(kwargs)
        return [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content='{"role": ', reasoning=""),
                        finish_reason=None,
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content='"Backend"}', reasoning=None),
                        finish_reason="stop",
                    )
                ]
            ),
        ]

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    counts: list[int] = []
    result = _llm_with(fake).complete(
        system="s",
        user="u",
        schema=JobAnalysis,
        model="qwen3.5:4b",
        temperature=0.0,
        reasoning_effort="none",
        on_chunk=counts.append,
    )
    assert result.role == "Backend"
    assert captured["stream"] is True
    assert captured["reasoning_effort"] == "none"
    assert sum(counts) == 2
