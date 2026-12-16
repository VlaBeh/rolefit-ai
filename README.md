# RoleFit AI

AI-assisted CV tailoring for specific job descriptions, grounded strictly in your real experience.

## Key Features

- **Zero Fabrication** — Every suggested edit must reference an explicit fact from your CV or background notes; no invented metrics, tools, or responsibilities.
- **Targeted Tailoring** — Aligns phrasing and terminology with a target job description without AI clichés or inflated claims.
- **Human-in-the-Loop Diffs** — Presents clear before/after changes with brief reasoning so you approve, edit, or reject every suggestion before export.
- **Local or Cloud LLM** — Works offline with Ollama by default, or connects to any OpenAI-compatible API.

## Quick Start

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env
uv sync
uv run rolefit-ai
```
