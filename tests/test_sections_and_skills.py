from rolefit_ai.pipeline import Sources, propose_skill_additions
from rolefit_ai.review import ReviewSession, render_markdown
from rolefit_ai.schemas import (
    Contacts,
    CVData,
    ExtractedCV,
    ExtractedExperience,
    ExtractedProject,
    ExtraSection,
    GapAnswer,
    JobAnalysis,
    SourceKind,
)

CV_TEXT = "Jane\n- Built billing API in Django\n- Packaged services with Docker"


def full_cv() -> CVData:
    return CVData.from_extracted(
        ExtractedCV(
            name="Jane Doe",
            headline="Backend developer",
            contacts=Contacts(
                email="jane@example.com",
                phone="+380 00 000 0000",
                location="Kyiv",
                links=["linkedin.com/in/jane", "github.com/jane"],
            ),
            summary="Python developer",
            skills=["Backend: Python, Django", "Tools: Git"],
            experience=[
                ExtractedExperience(
                    title="Dev",
                    company="Acme",
                    bullets=["Built billing API in Django", "Packaged services with Docker"],
                )
            ],
            projects=[
                ExtractedProject(
                    name="rolefit-ai",
                    link="github.com/jane/rolefit-ai",
                    description="CLI for CV tailoring",
                    bullets=["Wrote grounding checks"],
                )
            ],
            education=["BSc Computer Science, KPI"],
            certifications=["AWS Cloud Practitioner"],
            languages=["English - B2", "Ukrainian - native"],
            extra_sections=[ExtraSection(title="Awards", lines=["Hackathon winner 2024"])],
        )
    )


def test_render_keeps_every_section() -> None:
    md = render_markdown(full_cv())
    for expected in [
        "jane@example.com",
        "+380 00 000 0000",
        "github.com/jane",
        "## Projects",
        "### rolefit-ai — github.com/jane/rolefit-ai",
        "CLI for CV tailoring",
        "- Wrote grounding checks",
        "## Certifications\n- AWS Cloud Practitioner",
        "## Languages\n- English - B2",
        "## Awards\n- Hackathon winner 2024",
        "- Backend: Python, Django",
    ]:
        assert expected in md, expected


def test_project_texts_are_editable_but_skills_are_not() -> None:
    texts = full_cv().editable_texts()
    assert texts["proj1.desc"] == "CLI for CV tailoring"
    assert texts["proj1.b1"] == "Wrote grounding checks"
    assert "skills" not in texts


def test_skill_additions_need_evidence() -> None:
    cv = full_cv()
    job = JobAnalysis(
        role="Backend",
        must_have=["Python", "Docker", "AWS", "Kafka", "Redis"],
        nice_to_have=["Terraform"],
    )
    sources = Sources(
        cv_text=CV_TEXT,
        experience_notes="Added Redis caching for exchange rates.",
        gap_answers=[
            GapAnswer(question_id="gap1", requirement="AWS", answer="Deployed Lambdas at Acme"),
            GapAnswer(question_id="gap2", requirement="Kafka", answer="no"),
            GapAnswer(question_id="gap3", requirement="Terraform", answer=""),
        ],
    )
    edit = propose_skill_additions(cv, job, sources)
    assert edit is not None and edit.target_id == "skills"
    # Python already listed; Kafka answered "no"; Terraform unanswered.
    assert edit.proposed_text == "Backend: Python, Django; Tools: Git; Docker; AWS; Redis"
    assert {(e.source, e.quote) for e in edit.evidence} == {
        (SourceKind.CV, "Packaged services with Docker"),
        (SourceKind.GAP_ANSWER, "Deployed Lambdas at Acme"),
        (SourceKind.EXPERIENCE_NOTES, "Added Redis caching for exchange rates."),
    }


def test_no_skill_edit_without_confirmed_terms() -> None:
    job = JobAnalysis(role="Backend", must_have=["Python", "Kafka"])
    assert propose_skill_additions(full_cv(), job, Sources(cv_text=CV_TEXT)) is None


def test_accepted_skill_edit_preserves_groups() -> None:
    cv = full_cv()
    job = JobAnalysis(role="Backend", must_have=["Docker"])
    edit = propose_skill_additions(cv, job, Sources(cv_text=CV_TEXT))
    assert edit is not None
    session = ReviewSession(cv, [edit])
    session.accept("skills")
    assert session.apply().skills == ["Backend: Python, Django", "Tools: Git", "Docker"]


def test_user_edited_skills_are_parsed_and_deduped() -> None:
    cv = full_cv()
    job = JobAnalysis(role="Backend", must_have=["Docker"])
    edit = propose_skill_additions(cv, job, Sources(cv_text=CV_TEXT))
    assert edit is not None
    session = ReviewSession(cv, [edit])
    session.edit("skills", "Python; Docker;\ndocker ; Git")
    assert session.apply().skills == ["Python", "Docker", "Git"]
