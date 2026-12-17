"""Text matching helpers used for evidence checks and gap detection."""

import re
import unicodedata

_PUNCT_MAP = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_PUNCT_MAP).lower()
    return re.sub(r"\s+", " ", text).strip()


def contains(haystack: str, needle: str) -> bool:
    """Whitespace/case-insensitive verbatim containment; ignores trailing punctuation/bullets."""
    n = norm(needle).strip(" .,;:-\"'")
    n = re.sub(r"^[-•*]\s*", "", n)
    return len(n) >= 3 and n in norm(haystack)


def has_term(text: str, term: str) -> bool:
    """Word-boundary-aware term search (works for 'C#', 'CI/CD', 'Node.js')."""
    t = norm(term)
    if not t:
        return False
    pattern = rf"(?<![\w]){re.escape(t)}(?![\w])"
    return re.search(pattern, norm(text)) is not None
