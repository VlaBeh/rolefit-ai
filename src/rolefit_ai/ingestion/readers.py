import io
import zipfile
from pathlib import Path

from rolefit_ai.errors import DocumentError
from rolefit_ai.ingestion.normalize import normalize_text

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}
MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
_EXISTING_BULLET_PREFIXES = tuple("•●▪■◦‣∙·*–-")


def _validate_suffix(label: str, suffix: str) -> None:
    if suffix == ".doc":
        raise DocumentError(f"{label}: legacy .doc is not supported. Save it as .docx or .pdf.")
    if suffix not in SUPPORTED_SUFFIXES:
        raise DocumentError(
            f"{label}: unsupported file type '{suffix or '(no extension)'}'. "
            "Use .pdf, .docx, .txt or .md."
        )


def _check_byte_limit(size: int, label: str, max_bytes: int = MAX_DOCUMENT_BYTES) -> None:
    if size > max_bytes:
        raise DocumentError(f"{label} exceeds the {max_bytes // (1024 * 1024)} MB file size limit.")


def _check_docx_archive(
    source: Path | io.BytesIO,
    label: str,
    max_uncompressed: int = MAX_DOCX_UNCOMPRESSED_BYTES,
) -> None:
    with zipfile.ZipFile(source) as archive:
        total = sum(info.file_size for info in archive.infolist())
    if isinstance(source, io.BytesIO):
        source.seek(0)
    if total > max_uncompressed:
        limit_mb = max_uncompressed // (1024 * 1024)
        raise DocumentError(f"{label} unpacked content exceeds the {limit_mb} MB safety limit.")


def _extract_pdf_pages(doc, label: str) -> list[str]:
    if doc.needs_pass:
        raise DocumentError(f"{label} is password-protected. Remove the password and retry.")
    return [page.get_text("text") for page in doc]


def _is_docx_list_paragraph(paragraph) -> bool:
    style = getattr(paragraph, "style", None)
    style_name = (getattr(style, "name", "") or "").lower()
    if "list" in style_name or "bullet" in style_name:
        return True
    p_elm = getattr(paragraph, "_p", None)
    p_pr = getattr(p_elm, "pPr", None)
    return getattr(p_pr, "numPr", None) is not None


def _paragraph_with_links(paragraph) -> str:
    text = paragraph.text
    extras: list[str] = []
    for link in getattr(paragraph, "hyperlinks", ()):
        url = (getattr(link, "url", "") or "").strip()
        if url.startswith("mailto:"):
            url = url.removeprefix("mailto:").strip()
        if url and url not in text and url not in extras:
            extras.append(url)
    if extras:
        sep = " · " if text.strip() else ""
        text = f"{text}{sep}{' · '.join(extras)}"
    stripped = text.strip()
    if (
        stripped
        and _is_docx_list_paragraph(paragraph)
        and not stripped.startswith(_EXISTING_BULLET_PREFIXES)
    ):
        return f"- {stripped}"
    return text


def _extract_docx_text(document) -> str:
    parts = [_paragraph_with_links(p) for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def read_pdf_pages(path: Path) -> list[str]:
    import pymupdf

    with pymupdf.open(path) as doc:
        return _extract_pdf_pages(doc, str(path))


def read_docx_text(path: Path) -> str:
    import docx

    _check_docx_archive(path, str(path))
    return _extract_docx_text(docx.Document(str(path)))


def _read_raw_path(path: Path, suffix: str) -> str | list[str]:
    if suffix == ".pdf":
        return read_pdf_pages(path)
    if suffix == ".docx":
        return read_docx_text(path)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentError(f"{path} is not valid UTF-8 text. Re-save it as UTF-8.") from exc


def _read_raw_bytes(data: bytes, filename: str, suffix: str) -> str | list[str]:
    if suffix == ".pdf":
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return _extract_pdf_pages(doc, filename)
    if suffix == ".docx":
        import docx

        buf = io.BytesIO(data)
        _check_docx_archive(buf, filename)
        return _extract_docx_text(docx.Document(buf))
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentError(f"{filename} is not valid UTF-8 text. Re-save it as UTF-8.") from exc


def _finalize_text(raw: str | list[str], label: str, suffix: str) -> str:
    text = normalize_text(raw)
    if not text:
        hint = " It may be a scanned image; export a text-based PDF." if suffix == ".pdf" else ""
        raise DocumentError(f"No text found in {label}.{hint}")
    return text


def load_document(path: str | Path) -> str:
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    _validate_suffix(str(path), suffix)
    if not path.exists():
        raise DocumentError(f"File not found: {path}")
    if not path.is_file():
        raise DocumentError(f"Not a file: {path}")

    try:
        _check_byte_limit(path.stat().st_size, str(path))
        raw = _read_raw_path(path, suffix)
        return _finalize_text(raw, str(path), suffix)
    except DocumentError:
        raise
    except PermissionError as exc:
        raise DocumentError(f"No permission to read {path}.") from exc
    except Exception as exc:
        raise DocumentError(f"Could not read {path}: {exc}") from exc


def load_document_bytes(data: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    _validate_suffix(filename, suffix)
    _check_byte_limit(len(data), filename)

    try:
        raw = _read_raw_bytes(data, filename, suffix)
        return _finalize_text(raw, filename, suffix)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Could not read {filename}: {exc}") from exc
