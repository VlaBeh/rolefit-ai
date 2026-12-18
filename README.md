# RoleFit AI

Privacy-first CV tailoring for target job descriptions with **deterministic anti-hallucination guardrails**, automatic language preservation, and human-in-the-loop diff review.

Most AI resume tools invent metrics, inflate responsibilities, or silently translate your CV to match a job posting. **RoleFit AI** separates LLM rewriting from deterministic verification: every proposed edit is checked in code before you ever see it.

## Highlights

- **Deterministic Fact Grounding** — Every edit must cite verbatim quotes from that specific role/project or your extra notes. Unverified numbers, technologies, cross-company transfers, and scope inflation (`worked on` → `led`) are automatically blocked.
- **Automatic Language Preservation** — Detects the original CV language (55+ languages) and keeps both rewritten bullets and section headings in your CV's language, regardless of what language the job description is written in.
- **Fast Hybrid Pipeline** — Parses structured PDF, DOCX, Markdown, and text CVs deterministically in milliseconds (falling back to LLM extraction only on unstructured layouts) and caches parsed CVs by SHA-256.
- **Human-in-the-Loop Review & ATS Export** — Inspect inline word diffs, evidence quotes, blocked hallucinations, and uncovered job requirements, then export clean **PDF**, **DOCX**, or **Markdown**.
- **Web UI, REST API, CLI & MCP Server** — Use it via the built-in browser UI, FastAPI endpoints, interactive CLI, or as an MCP server inside Claude Desktop, Cursor, or other AI IDEs.

---

## Quick Start (Docker)

Starts local Ollama, automatically pulls the default `qwen3.5:2b` model on first run, and launches the API + Web UI:

```bash
docker compose up -d
```

- **Web UI:** [http://localhost:8000](http://localhost:8000)
- **Swagger / OpenAPI:** [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Local Setup & CLI

Requires **Python 3.13+** and **[uv](https://docs.astral.sh/uv/)** (with [Ollama](https://ollama.com/) running locally or any OpenAI-compatible API configured in `.env`):

```bash
cp .env.example .env
uv sync

# Verify LLM connection and models
uv run rolefit-ai check

# Interactive CLI tailoring (outputs .pdf, .docx, or .md)
uv run rolefit-ai tailor cv.pdf job.txt --notes notes.txt -o tailored_cv.pdf

# Start FastAPI + Web UI locally
uv run rolefit-ai-api
```

---

## REST API

| Method & Path | Description |
| :--- | :--- |
| `POST /tailor` | Upload `cv_file` (`.pdf`, `.docx`, `.txt`, `.md`) + `job_text` or `job_file` (+ optional `notes_text` / `notes_file`). |
| `GET /sessions/{id}/status` | Poll stage (`queued` → `extracting_cv` → `extracting_job` → `tailoring` → `done`), progress %, tok/s, and ETA. |
| `GET /sessions/{id}/preview` | Tailored CV JSON, inline diffs with evidence, blocked hallucinations, and missing job requirements. |
| `PATCH /sessions/{id}/edits` | Accept, edit with custom text, or revert individual changes by `target_id`. |
| `GET /sessions/{id}/download` | Download the final CV (`?format=pdf` or `?format=docx`). |
| `GET /health` | Check LLM endpoint connectivity and model availability. |

---

## MCP Server Integration

RoleFit AI can run as a local **Model Context Protocol (MCP)** server. In this mode, your host AI assistant (Claude Desktop, Cursor, Windsurf) can rewrite bullets in seconds while RoleFit AI handles deterministic parsing, anti-hallucination validation, and PDF/DOCX rendering — without requiring Ollama to run:

```json
{
  "mcpServers": {
    "rolefit-ai": {
      "command": "uv",
      "args": ["--directory", "/absolute/path/to/rolefit-ai", "run", "rolefit-ai-mcp"]
    }
  }
}
```

Exposed MCP tools:
- `parse_cv` — Parse `.pdf`/`.docx`/`.txt`/`.md` into structured `CVData` with editable item IDs.
- `validate_and_apply_edits` — Enforce deterministic fact-grounding, role-scoping, and language preservation on proposed edits and skills.
- `export_cv` — Render `CVData` to `.pdf`, `.docx`, or `.md`.
- `tailor_cv_local` — Run the full offline tailoring pipeline via local Ollama.

---

## Configuration

Copy `.env.example` to `.env` to customize models or point to another OpenAI-compatible endpoint:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Ollama or OpenAI-compatible base URL |
| `LLM_API_KEY` | `ollama` | API key (`ollama` for local Ollama) |
| `LLM_EXTRACTION_MODEL` | `qwen3.5:2b` | Model for job analysis & unstructured CV fallback |
| `LLM_REWRITE_MODEL` | `qwen3.5:2b` | Model for grounded bullet rewriting |
| `LLM_TIMEOUT_SECONDS` | `600` | Request timeout in seconds |

## Development

```bash
uv run ruff check .
uv run pytest
```
