from rolefit_ai.ingestion import normalize_text, parse_cv_fast
from rolefit_ai.pipeline import unverified_items

ENGLISH_MD_CV = """# Jane Doe
**Senior Backend Developer**
jane@example.com · +380 50 000 0000 · Kyiv · github.com/jane · linkedin.com/in/jane

## Summary
Backend engineer focused on Python APIs and PostgreSQL.

## Skills
- Backend: Python, Django, FastAPI
- Infra: Docker, PostgreSQL

## Experience
### Backend Engineer — Acme (2022–2026)
- Worked on billing API in Django
- Wrote tests with pytest

## Projects
### RoleFit AI — github.com/jane/rolefit
Local CV tailoring tool
- Added deterministic grounding checks

## Education
- BSc Computer Science, KPI

## Certifications
- AWS Cloud Practitioner

## Languages
- English - B2
- Ukrainian - native

## Awards
- Hackathon Winner 2025
"""

UKRAINIAN_CV = """Іван Петренко
Python розробник
ivan@example.com | Київ

Про себе
Розробник серверної частини на Python.

Навички
Python, FastAPI, PostgreSQL, Docker

Досвід роботи
Backend Developer — FinTech UA
2021 - 2025
- Розробив сервіс обробки платежів на FastAPI
- Налаштував інтеграційні тести в pytest

Освіта
- КПІ ім. Ігоря Сікорського

Мови
- Українська - рідна
- Англійська - B2
"""


def test_parses_structured_english_cv_with_all_sections() -> None:
    text = normalize_text(ENGLISH_MD_CV)
    cv = parse_cv_fast(text)
    assert cv is not None
    assert cv.name == "Jane Doe"
    assert cv.headline == "Senior Backend Developer"
    assert cv.contacts.email == "jane@example.com"
    assert cv.contacts.phone == "+380 50 000 0000"
    assert cv.contacts.location == "Kyiv"
    assert cv.contacts.links == ["github.com/jane", "linkedin.com/in/jane"]
    assert cv.summary == "Backend engineer focused on Python APIs and PostgreSQL."
    assert cv.skills == ["Backend: Python, Django, FastAPI", "Infra: Docker, PostgreSQL"]
    assert len(cv.experience) == 1
    assert cv.experience[0].title == "Backend Engineer"
    assert cv.experience[0].company == "Acme"
    assert cv.experience[0].period == "2022-2026"
    assert [b.text for b in cv.experience[0].bullets] == [
        "Worked on billing API in Django",
        "Wrote tests with pytest",
    ]
    assert len(cv.projects) == 1
    assert cv.projects[0].name == "RoleFit AI"
    assert cv.projects[0].link == "github.com/jane/rolefit"
    assert cv.projects[0].description is not None
    assert cv.projects[0].description.text == "Local CV tailoring tool"
    assert cv.education == ["BSc Computer Science, KPI"]
    assert cv.certifications == ["AWS Cloud Practitioner"]
    assert cv.languages == ["English - B2", "Ukrainian - native"]
    assert cv.extra_sections[0].title == "Awards"
    assert unverified_items(cv, text) == []


def test_parses_ukrainian_plain_text_cv() -> None:
    text = normalize_text(UKRAINIAN_CV)
    cv = parse_cv_fast(text)
    assert cv is not None
    assert cv.name == "Іван Петренко"
    assert cv.headline == "Python розробник"
    assert cv.contacts.email == "ivan@example.com"
    assert cv.contacts.location == "Київ"
    assert cv.skills == ["Python", "FastAPI", "PostgreSQL", "Docker"]
    assert cv.experience[0].title == "Backend Developer"
    assert cv.experience[0].company == "FinTech UA"
    assert cv.experience[0].period == "2021 - 2025"
    assert len(cv.experience[0].bullets) == 2
    assert cv.education == ["КПІ ім. Ігоря Сікорського"]
    assert unverified_items(cv, text) == []


def test_falls_back_to_llm_on_unstructured_or_ambiguous_cv() -> None:
    assert parse_cv_fast("Jane\n- Worked on billing API") is None

    missing_company = """Jane Doe
Summary
Python developer
Experience
Backend Developer
- Built billing API
"""
    assert parse_cv_fast(missing_company) is None
