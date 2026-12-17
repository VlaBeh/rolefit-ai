"""Deterministic text cleanup applied before any text reaches the LLM."""

import re
import unicodedata
from collections import Counter

_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"), None)
_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\t": " ",
    }
)
_BULLET_CHARS = "•●▪■◦‣∙·*–-"
_BULLET_RE = re.compile(rf"^\s*[{re.escape(_BULLET_CHARS)}]\s+")
_PAGE_NUMBER_RE = re.compile(r"^\s*(page\s*)?\d+\s*(/|of)?\s*\d*\s*$", re.IGNORECASE)
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")


def _clean_chars(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # also expands ligatures like "ﬁ"
    text = text.translate(_INVISIBLE).translate(_CHAR_MAP)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Drop remaining control / private-use characters except newlines.
    return "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] not in ("C",))


def remove_repeated_lines(pages: list[str], min_ratio: float = 0.6) -> list[str]:
    """Remove headers/footers: short lines repeated on most pages, plus bare page numbers."""
    if len(pages) < 2:
        return [
            "\n".join(ln for ln in p.split("\n") if not _PAGE_NUMBER_RE.match(ln)) for p in pages
        ]
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({ln.strip().lower() for ln in page.split("\n") if ln.strip()})
    threshold = max(2, round(len(pages) * min_ratio))
    repeated = {ln for ln, c in counts.items() if c >= threshold and len(ln) <= 80}
    return [
        "\n".join(
            ln
            for ln in page.split("\n")
            if ln.strip().lower() not in repeated and not _PAGE_NUMBER_RE.match(ln)
        )
        for page in pages
    ]


def _join_wrapped_lines(text: str) -> str:
    """Join lines broken mid-sentence while keeping bullets, headings and paragraphs."""
    out: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            out.append("")
            continue
        is_bullet = bool(_BULLET_RE.match(line))
        if is_bullet:
            line = "- " + _BULLET_RE.sub("", line)
        prev = out[-1] if out else ""
        continues = prev and not is_bullet and prev[-1] not in ".:;!?" and line[0].islower()
        if continues:
            out[-1] = f"{prev} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def normalize_text(text: str | list[str]) -> str:
    """Normalize raw extracted text (a string or a list of page texts)."""
    pages = text if isinstance(text, list) else [text]
    pages = remove_repeated_lines([_clean_chars(p) for p in pages])
    joined = "\n".join(p.strip() for p in pages)
    joined = _HYPHEN_BREAK_RE.sub(r"\1\2", joined)
    joined = re.sub(r"[ ]{2,}", " ", joined)
    joined = _join_wrapped_lines(joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()
