from typing import Any

from rolefit_ai.config import Settings
from rolefit_ai.llm import parse_json_output
from rolefit_ai.pipeline import Sources, extract_cv, extract_job, propose_edits
from rolefit_ai.schemas import (
    Evidence,
    ExtractedCV,
    ExtractedExperience,
    JobAnalysis,
    ProposedEdit,
    RewriteResponse,
    SourceKind,
)

CV_TEXT = "Jane\n- Worked on billing API in Django\n- Wrote tests"
SETTINGS = Settings(_env_file=None, llm_extraction_temperature=0.1, llm_rewrite_temperature=0.3)


class FakeLLM:
    def __init__(self, responses: dict[type, Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        system,
        user,
        schema,
        model,
        temperature,
        reasoning_effort=None,
        on_chunk=None,
    ):
        self.calls.append(
            {
                "schema": schema,
                "temperature": temperature,
                "system": system,
                "user": user,
                "reasoning_effort": reasoning_effort,
            }
        )
        return self.responses[schema]


def test_steps_are_separate_calls_with_their_own_temperature() -> None:
    llm = FakeLLM(
        {
            ExtractedCV: ExtractedCV(
                skills=["Django", "PostgreSQL"],
                experience=[
                    ExtractedExperience(
                        title="Dev",
                        company="Acme",
                        bullets=["Worked on billing API in Django", "Wrote tests"],
                    )
                ],
            ),
            JobAnalysis: JobAnalysis(role="Backend", must_have=["Django", "AWS"]),
            RewriteResponse: RewriteResponse(
                edits=[
                    ProposedEdit(
                        target_id="exp1.b1",
                        proposed_text="Developed billing API in Django",
                        why_changed="Job requires Django APIs",
                        evidence=[Evidence(source=SourceKind.CV, quote="billing API in Django")],
                    ),
                    ProposedEdit(
                        target_id="exp1.b2",
                        proposed_text="Wrote tests for services deployed on AWS",
                        why_changed="Job requires AWS",
                        evidence=[Evidence(source=SourceKind.CV, quote="Wrote tests")],
                    ),
                    ProposedEdit(
                        target_id="exp9.b9",
                        proposed_text="x",
                        why_changed="x",
                        evidence=[Evidence(source=SourceKind.CV, quote="Wrote tests")],
                    ),
                ]
            ),
        }
    )

    cv = extract_cv(llm, SETTINGS, CV_TEXT)
    job = extract_job(llm, SETTINGS, "Backend dev. Django, AWS required.")
    result = propose_edits(
        llm,
        SETTINGS,
        cv,
        job,
        Sources(cv_text=CV_TEXT, experience_notes="Added Redis cache."),
    )

    assert [c["temperature"] for c in llm.calls] == [0.1, 0.1, 0.3]
    assert [c["reasoning_effort"] for c in llm.calls] == ["none", "none", "none"]
    assert len({c["system"] for c in llm.calls}) == 3
    rewrite_user = llm.calls[2]["user"]
    assert "### cv" not in rewrite_user
    assert rewrite_user.count("Worked on billing API in Django") == 1
    assert "CV SKILLS (source: cv):\nDjango; PostgreSQL" in rewrite_user
    assert "### experience_notes\nAdded Redis cache." in rewrite_user
    assert [e.target_id for e in result.edits] == ["exp1.b1"]
    assert result.edits[0].original_text == "Worked on billing API in Django"
    assert result.edits[0].evidence[0].quote == "billing API in Django"
    rejected = {r.edit.target_id: r.reasons for r in result.rejected}
    assert "aws" in " ".join(rejected["exp1.b2"]).lower()
    assert rejected["exp9.b9"] == ["unknown target_id"]


def test_parse_json_output_strips_think_and_fences() -> None:
    raw = '<think>hmm</think>\n```json\n{"role": "Backend"}\n```'
    assert parse_json_output(raw, JobAnalysis).role == "Backend"
