import re
import unicodedata
from collections import Counter
from typing import TYPE_CHECKING

from langdetect import DetectorFactory, LangDetectException, detect_langs

if TYPE_CHECKING:
    from rolefit_ai.schemas.models import CVData

DetectorFactory.seed = 0

DEFAULT_SECTION_TITLES: dict[str, str] = {
    "summary": "Summary",
    "skills": "Skills",
    "experience": "Experience",
    "projects": "Projects",
    "education": "Education",
    "certifications": "Certifications",
    "languages": "Languages",
    "other": "Other",
}

_URL_EMAIL_RE = re.compile(
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|https?://\S+|(?:www\.|github\.com/|linkedin\.com/|gitlab\.com/|t\.me/)\S+)",
    re.IGNORECASE,
)
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9+#./_-]+")
_TECH_IDENT_RE = re.compile(r"(?:\b[A-Za-z]*[A-Z][A-Za-z]*[A-Z][A-Za-z0-9]*\b|\S*[0-9+#/._]\S*)")
_TECH_BRANDS_RE = re.compile(
    r"\b(?:python|django|fastapi|flask|docker|kubernetes|redis|kafka|postgres|postgresql"
    r"|mysql|mongodb|terraform|ansible|pytest|react|angular|vue|golang|kotlin|rust|java"
    r"|javascript|typescript|linux|git|github|gitlab|azure|aws|gcp|graphql|grpc)\b",
    re.IGNORECASE,
)
_CJK_SCRIPTS = {"CJK", "HIRAGANA", "KATAKANA"}


def _script_family(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    if not name:
        return None
    head = name.split(" ", 1)[0]
    return "CJK" if head in _CJK_SCRIPTS else head


def _non_latin_scripts(text: str) -> tuple[Counter[str], int]:
    counts: Counter[str] = Counter()
    total_alpha = 0
    for ch in text:
        family = _script_family(ch)
        if family is None:
            continue
        total_alpha += 1
        if family != "LATIN":
            counts[family] += 1
    return counts, total_alpha


def _script_word_count(text: str, script: str) -> int:
    run = 0
    words = 0
    min_run = 1 if script == "CJK" else 2
    for ch in text:
        if _script_family(ch) == script:
            run += 1
        else:
            if run >= min_run:
                words += 1
            run = 0
    if run >= min_run:
        words += 1
    return words


def _strip_tech_noise(text: str) -> str:
    cleaned = _URL_EMAIL_RE.sub(" ", text)
    non_latin, total_alpha = _non_latin_scripts(cleaned)
    if total_alpha > 0 and (sum(non_latin.values()) / total_alpha) >= 0.15:
        cleaned = _ASCII_TOKEN_RE.sub(" ", cleaned)
    else:
        cleaned = _TECH_IDENT_RE.sub(" ", cleaned)
        cleaned = _TECH_BRANDS_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _detect_ranked(text: str) -> list[tuple[str, float]]:
    cleaned = _strip_tech_noise(text)
    if sum(ch.isalpha() for ch in cleaned) < 6:
        return []
    try:
        return [(item.lang, float(item.prob)) for item in detect_langs(cleaned)]
    except LangDetectException:
        return []


def detect_text_language(text: str) -> str:
    ranked = _detect_ranked(text)
    return ranked[0][0] if ranked else ""


def _cv_prose(cv: "CVData") -> str:
    titles = cv.section_titles.non_empty_values()
    parts: list[str] = [
        cv.summary,
        cv.headline,
        *(exp.title for exp in cv.experience),
        *(b.text for exp in cv.experience for b in exp.bullets),
        *(p.description.text for p in cv.projects if p.description),
        *(b.text for p in cv.projects for b in p.bullets),
        *cv.education,
        *cv.certifications,
        *cv.languages,
        *(s.title for s in cv.extra_sections),
        *(ln for s in cv.extra_sections for ln in s.lines),
        *titles,
    ]
    prose = "\n".join(p for p in parts if p)
    if any(ch.isalpha() for ch in prose):
        return prose
    return f"{cv.name}\n{cv.contacts.location}"


def detect_cv_language(cv: "CVData") -> str:
    detected = detect_text_language(_cv_prose(cv))
    return detected or cv.language


def cv_non_latin_scripts(cv: "CVData") -> set[str]:
    counts, total = _non_latin_scripts(_cv_prose(cv))
    if total == 0:
        return set()
    return {script for script, count in counts.items() if count >= 3 and (count / total) >= 0.10}


def check_language_preservation(
    original_text: str,
    proposed_text: str,
    cv_language: str | None = None,
    allowed_non_latin: set[str] | None = None,
) -> str | None:
    allowed_scripts = allowed_non_latin or set()
    orig_scripts, orig_alpha = _non_latin_scripts(original_text)
    prop_scripts, prop_alpha = _non_latin_scripts(proposed_text)

    for script, count in prop_scripts.items():
        if count > 0 and orig_scripts[script] == 0 and script not in allowed_scripts:
            return (
                f"language mismatch: unexpected {script.lower()} script in proposed_text, "
                "keep original CV language"
            )

    for script, orig_count in orig_scripts.items():
        significant = (
            orig_alpha > 0 and orig_count >= 3 and (orig_count / orig_alpha) >= 0.15
        ) or (script in allowed_scripts and orig_count >= 2)
        if not significant:
            continue
        orig_words = _script_word_count(original_text, script)
        prop_words = _script_word_count(proposed_text, script)
        min_words = 2 if orig_words >= 2 else 1
        prop_ratio = prop_scripts[script] / max(1, prop_alpha)
        if prop_words < min_words or prop_ratio < 0.12:
            return "language mismatch: must keep original CV language"

    prop_clean = _strip_tech_noise(proposed_text)
    if sum(ch.isalpha() for ch in prop_clean) < 25:
        return None

    orig_clean = _strip_tech_noise(original_text)
    orig_ranked = _detect_ranked(original_text)
    orig_top = orig_ranked[0][0] if orig_ranked else ""
    if sum(ch.isalpha() for ch in orig_clean) >= 20 and orig_ranked and orig_ranked[0][1] >= 0.85:
        expected_lang = orig_ranked[0][0]
    else:
        expected_lang = (cv_language or "").strip()

    if not expected_lang:
        return None

    prop_ranked = _detect_ranked(proposed_text)
    if not prop_ranked:
        return None
    top_lang, top_prob = prop_ranked[0]
    expected_prob = next((prob for lang, prob in prop_ranked if lang == expected_lang), 0.0)
    if (
        top_lang != expected_lang
        and top_lang != orig_top
        and top_prob >= 0.88
        and expected_prob < 0.15
    ):
        return (
            f"language mismatch: must keep original CV language "
            f"(expected '{expected_lang}', got '{top_lang}')"
        )

    return None
