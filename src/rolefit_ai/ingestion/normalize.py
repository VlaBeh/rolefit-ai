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
_CONTACT_OR_URL_RE = re.compile(
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|https?://\S+|(?:www\.|github\.com/|linkedin\.com/|gitlab\.com/|t\.me/)\S+"
    r"|\s[·|]\s)",
    re.IGNORECASE,
)
_PERIOD_HINT_RE = re.compile(
    r"(?:\(\s*[^()]*\d{4}[^()]*\)\s*$|^\d{4}\s*[-–—]\s*(?:\d{4}|present|current|now|дотепер)$)",
    re.IGNORECASE,
)
_TRAILING_CONNECTOR_RE = re.compile(
    r"(?:,|\b(?:with|and|or|for|to|in|on|of|by|via|using|including|across|into|from|as|at"
    r"|та|і|й|або|з|із|зі|у|в|на|для|через|під|над))$",
    re.IGNORECASE,
)
_HEADING_KEYS = {
    "summary", "professional summary", "profile", "about", "about me", "objective",
    "про себе", "резюме", "skills", "technical skills", "core skills", "tech stack",
    "technologies", "навички", "технічні навички", "experience", "work experience",
    "professional experience", "employment", "employment history", "career history",
    "досвід", "досвід роботи", "projects", "personal projects", "pet projects",
    "open source", "selected projects", "проєкти", "проекти", "education",
    "academic background", "освіта", "certifications", "certificates", "licenses",
    "licenses & certifications", "сертифікати", "сертифікація", "languages", "мови",
    "awards", "honors", "publications", "volunteering", "interests", "courses",
    "achievements", "досягнення", "нагороди", "курси", "публікації",
}  # fmt: skip


def _is_heading_line(line: str) -> bool:
    if line.startswith("#"):
        return True
    cleaned = line.strip().strip("*").rstrip(":").strip().lower()
    return cleaned in _HEADING_KEYS


def _clean_chars(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_INVISIBLE).translate(_CHAR_MAP)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] not in ("C",))


def remove_repeated_lines(pages: list[str], min_ratio: float = 0.6) -> list[str]:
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


def _should_join_line(prev: str, line: str, is_indented: bool) -> bool:
    if not prev or prev[-1] in ".:;!?" or _is_heading_line(prev) or _is_heading_line(line):
        return False
    if _CONTACT_OR_URL_RE.search(line) or _CONTACT_OR_URL_RE.search(prev):
        return False
    if _PERIOD_HINT_RE.search(line):
        return False
    if prev.startswith("- "):
        if not is_indented and any(sep in line for sep in (" - ", " — ", " – ", " | ", " @ ")):
            return False
        return line[0].islower() or is_indented or bool(_TRAILING_CONNECTOR_RE.search(prev))
    return line[0].islower() and len(prev) >= 40


def _join_wrapped_lines(text: str) -> str:
    out: list[str] = []
    for raw in text.split("\n"):
        stripped = raw.strip()
        if not stripped:
            out.append("")
            continue
        is_indented = raw.startswith(" ")
        line = re.sub(r"[ ]{2,}", " ", stripped)
        is_bullet = bool(_BULLET_RE.match(line))
        if is_bullet:
            line = "- " + _BULLET_RE.sub("", line)
        prev = out[-1] if out else ""
        if not is_bullet and _should_join_line(prev, line, is_indented):
            out[-1] = f"{prev} {line}"
        else:
            out.append(line)
    return "\n".join(out)


def normalize_text(text: str | list[str]) -> str:
    pages = text if isinstance(text, list) else [text]
    pages = remove_repeated_lines([_clean_chars(p) for p in pages])
    joined = "\n".join(p.strip() for p in pages)
    joined = _HYPHEN_BREAK_RE.sub(r"\1\2", joined)
    joined = _join_wrapped_lines(joined)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()
