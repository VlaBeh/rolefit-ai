import pytest

from rolefit_ai.pipeline.gaps import answers_to_text, find_gaps
from rolefit_ai.review import PendingReviewError, ReviewSession, inline_diff, render_markdown
from rolefit_ai.schemas import (
    BulletEdit,
    CVData,
    Evidence,
    ExtractedCV,
    ExtractedExperience,
    GapAnswer,
    JobAnalysis,
    SourceKind,
)


def make_cv() -> CVData:
    return CVData.from_extracted(
        ExtractedCV(
            name="Jane",
            summary="Python developer",
            experience=[
                ExtractedExperience(
                    title="Dev", company="Acme", bullets=["Built API", "Wrote tests"]
                )
            ],
        )
    )


def make_edit(target: str, original: str, proposed: str) -> BulletEdit:
    return BulletEdit(
        target_id=target,
        original_text=original,
        proposed_text=proposed,
        why_changed="job asks for REST",
        evidence=[Evidence(source=SourceKind.CV, quote=original)],
    )


def test_cv_ids_are_stable() -> None:
    assert make_cv().editable_texts() == {
        "summary": "Python developer",
        "exp1.b1": "Built API",
        "exp1.b2": "Wrote tests",
    }


def test_find_gaps_only_for_missing_terms() -> None:
    job = JobAnalysis(
        role="Backend", must_have=["Python", "CI/CD"], nice_to_have=["Redis", "python"]
    )
    gaps = find_gaps(job, "Python developer", "used redis cache")
    assert [g.requirement for g in gaps] == ["CI/CD"]


def test_empty_gap_answers_are_not_sources() -> None:
    answers = [
        GapAnswer(question_id="gap1", requirement="CI/CD", answer="Set up GitLab CI for tests"),
        GapAnswer(question_id="gap2", requirement="AWS", answer="  "),
    ]
    assert answers_to_text(answers) == "CI/CD: Set up GitLab CI for tests"


def test_apply_refuses_with_pending_edits() -> None:
    session = ReviewSession(make_cv(), [make_edit("exp1.b1", "Built API", "Built REST API")])
    with pytest.raises(PendingReviewError):
        session.apply()


def test_apply_uses_only_user_decisions() -> None:
    cv = make_cv()
    session = ReviewSession(
        cv,
        [
            make_edit("exp1.b1", "Built API", "Built REST API"),
            make_edit("exp1.b2", "Wrote tests", "Wrote pytest tests"),
            make_edit("summary", "Python developer", "Backend Python developer"),
        ],
    )
    session.accept("exp1.b1")
    session.reject("exp1.b2")
    session.edit("summary", "Python backend developer")
    result = session.apply()

    assert result.editable_texts() == {
        "summary": "Python backend developer",
        "exp1.b1": "Built REST API",
        "exp1.b2": "Wrote tests",
    }
    assert cv.experience[0].bullets[0].text == "Built API"
    assert "- Built REST API" in render_markdown(result)


def test_inline_diff() -> None:
    assert inline_diff("Built API", "Built REST API") == "Built {+REST+} API"


def test_preview_includes_or_excludes_pending_edits() -> None:
    cv = make_cv()
    session = ReviewSession(
        cv,
        [
            make_edit("exp1.b1", "Built API", "Built REST API"),
            make_edit("exp1.b2", "Wrote tests", "Wrote pytest tests"),
        ],
    )
    session.accept("exp1.b1")
    with_pending = session.preview(include_pending=True)
    assert with_pending.editable_texts()["exp1.b1"] == "Built REST API"
    assert with_pending.editable_texts()["exp1.b2"] == "Wrote pytest tests"

    only_accepted = session.preview(include_pending=False)
    assert only_accepted.editable_texts()["exp1.b1"] == "Built REST API"
    assert only_accepted.editable_texts()["exp1.b2"] == "Wrote tests"
