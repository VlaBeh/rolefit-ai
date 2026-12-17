"""Read CV / job description files and return normalized text."""

from pathlib import Path

from rolefit_ai.errors import DocumentError
from rolefit_ai.ingestion.normalize import normalize_text

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md", ""}


def read_pdf_pages(path: Path) -> list[str]:
    import pymupdf

    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise DocumentError(f"{path} is password-protected. Remove the password and retry.")
        return [page.get_text("text") for page in doc]


def read_docx_text(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _read_raw(path: Path, suffix: str) -> str | list[str]:
    if suffix == ".pdf":
        return read_pdf_pages(path)
    if suffix == ".docx":
        return read_docx_text(path)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentError(f"{path} is not valid UTF-8 text. Re-save it as UTF-8.") from exc


def load_document(path: str | Path) -> str:
    """Load a .pdf, .docx, .txt or .md file and return cleaned text ready for the LLM.

    Raises DocumentError with an actionable message for every expected failure.
    """
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix == ".doc":
        raise DocumentError(f"{path}: legacy .doc is not supported. Save it as .docx or .pdf.")
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentError(
            f"{path}: unsupported file type '{suffix}'. Use .pdf, .docx, .txt or .md."
        )
    if not path.exists():
        raise DocumentError(f"File not found: {path}")
    if not path.is_file():
        raise DocumentError(f"Not a file: {path}")

    try:
        text = normalize_text(_read_raw(path, suffix))
    except DocumentError:
        raise
    except PermissionError as exc:
        raise DocumentError(f"No permission to read {path}.") from exc
    except Exception as exc:  # corrupted PDF/DOCX: library-specific exception types
        raise DocumentError(f"Could not read {path}: {exc}") from exc

    if not text:
        hint = " It may be a scanned image; export a text-based PDF." if suffix == ".pdf" else ""
        raise DocumentError(f"No text found in {path}.{hint}")
    return text
