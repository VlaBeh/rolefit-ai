from rolefit_ai.pipeline.textmatch import has_term, norm
from rolefit_ai.schemas import GapAnswer, GapQuestion, JobAnalysis

_NEGATIVE_ANSWERS = {"no", "n", "nope", "none", "-", "n/a", "na", "ні", "нi", "нет"}


def has_answer(answer: GapAnswer) -> bool:
    text = norm(answer.answer).strip(" .!")
    return bool(text) and text not in _NEGATIVE_ANSWERS


def find_gaps(job: JobAnalysis, cv_text: str, experience_notes: str = "") -> list[GapQuestion]:
    corpus = f"{cv_text}\n{experience_notes}"
    questions: list[GapQuestion] = []
    seen: set[str] = set()
    for term in [*job.must_have, *job.nice_to_have]:
        key = term.strip().lower()
        if not key or key in seen or has_term(corpus, term):
            continue
        seen.add(key)
        questions.append(
            GapQuestion(
                id=f"gap{len(questions) + 1}",
                requirement=term.strip(),
                question=(
                    f'The job asks for "{term.strip()}", but it is not in your CV or notes. '
                    "Have you used it? If yes, describe it in one sentence (what and where). "
                    "Leave empty if not."
                ),
            )
        )
    return questions


def answers_to_text(answers: list[GapAnswer]) -> str:
    return "\n".join(f"{a.requirement}: {a.answer.strip()}" for a in answers if has_answer(a))
