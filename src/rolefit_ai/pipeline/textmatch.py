import re
import unicodedata

_PUNCT_MAP = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_PUNCT_MAP).lower()
    return re.sub(r"\s+", " ", text).strip()


def contains(haystack: str, needle: str) -> bool:
    n = norm(needle).strip(" .,;:-\"'")
    n = re.sub(r"^[-•*]\s*", "", n)
    if len(n) >= 3:
        return n in norm(haystack)
    if len(n) == 2:
        return has_term(haystack, n)
    return False


def has_term(text: str, term: str) -> bool:
    t = norm(term)
    if not t:
        return False
    prefix = r"(?<![\w])" if t[0] == "." else r"(?<![\w.])"
    if t[-1] == "+":
        suffix = r"(?![+#A-Za-z_])"
    elif t[-1] == "#":
        suffix = r"(?![#\w])"
    else:
        suffix = r"(?![\w+#])"
    pattern = rf"{prefix}{re.escape(t)}{suffix}"
    return re.search(pattern, norm(text)) is not None
