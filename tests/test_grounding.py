import pytest

from rolefit_ai.pipeline.grounding import check_edit
from rolefit_ai.schemas import Evidence, JobAnalysis, ProposedEdit, SourceKind

CV = "- Worked on payment service in Python and PostgreSQL\n- Wrote unit tests with pytest"
NOTES = "On the payment service I added Redis caching for exchange rates."
SOURCES = {SourceKind.CV: CV, SourceKind.EXPERIENCE_NOTES: NOTES, SourceKind.GAP_ANSWER: ""}
ORIGINAL = "Worked on payment service in Python and PostgreSQL"
JOB = JobAnalysis(role="Backend", must_have=["Python", "Redis", "AWS"], keywords=["Kafka"])


def edit(text: str, *quotes: tuple[SourceKind, str]) -> ProposedEdit:
    return ProposedEdit(
        target_id="exp1.b1",
        proposed_text=text,
        why_changed="Matches Redis requirement",
        evidence=[Evidence(source=s, quote=q) for s, q in quotes]
        or [Evidence(source=SourceKind.CV, quote=ORIGINAL)],
    )


def test_grounded_edit_passes_with_evidence_from_notes() -> None:
    e = edit(
        "Worked on payment service in Python and PostgreSQL, added Redis caching",
        (SourceKind.CV, ORIGINAL),
        (SourceKind.EXPERIENCE_NOTES, "added Redis caching for exchange rates"),
    )
    result, reasons = check_edit(e, ORIGINAL, SOURCES, JOB)
    assert reasons == []
    assert result is not None
    assert result.original_text == ORIGINAL
    assert result.why_changed


def test_rejects_quote_not_in_sources() -> None:
    e = edit("Worked on payment service with Redis", (SourceKind.CV, "Used Redis daily"))
    result, reasons = check_edit(e, ORIGINAL, SOURCES, JOB)
    assert result is None
    assert any("not found" in r for r in reasons)


def test_fixes_wrong_source_label_when_quote_exists_elsewhere() -> None:
    e = edit(
        "Worked on payment service in Python and PostgreSQL; added Redis caching",
        (SourceKind.CV, ORIGINAL),
        (SourceKind.CV, "added Redis caching"),
    )
    result, _ = check_edit(e, ORIGINAL, SOURCES, JOB)
    assert result is not None
    assert result.evidence[1].source is SourceKind.EXPERIENCE_NOTES


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Worked on payment service in Python, cutting latency by 40%", "numbers"),
        ("Worked on payment service in Python and PostgreSQL on AWS", "technologies"),
        ("Worked on payment service in Python and PostgreSQL using Kafka", "technologies"),
        ("Led payment service development in Python and PostgreSQL", "inflation"),
        ("Managed the payment service team (Python, PostgreSQL)", "inflation"),
        ("Worked on payment service REST API in Python and PostgreSQL", "technologies"),
    ],
)
def test_rejects_unsupported_facts(text: str, expected: str) -> None:
    result, reasons = check_edit(edit(text), ORIGINAL, SOURCES, JOB)
    assert result is None
    assert any(expected in r for r in reasons), reasons


def test_cliche_is_a_warning_not_a_rejection() -> None:
    result, reasons = check_edit(
        edit("Worked on robust payment service in Python and PostgreSQL"), ORIGINAL, SOURCES, JOB
    )
    assert reasons == []
    assert result is not None and any("robust" in w for w in result.warnings)


def test_rejects_no_change() -> None:
    result, reasons = check_edit(edit(ORIGINAL), ORIGINAL, SOURCES, JOB)
    assert result is None and reasons == ["no change"]
