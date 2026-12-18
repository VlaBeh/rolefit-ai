import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from rolefit_ai.config import Settings, get_settings
from rolefit_ai.errors import RolefitError
from rolefit_ai.ingestion import load_document, parse_cv_fast
from rolefit_ai.llm import OpenAICompatibleLLM, StructuredLLM
from rolefit_ai.pipeline import (
    Sources,
    extract_cv,
    extract_job,
    find_gaps,
    propose_edits,
    propose_skill_additions,
    unverified_items,
)
from rolefit_ai.review import (
    ReviewSession,
    inline_diff,
    render_docx,
    render_markdown,
    render_pdf,
)
from rolefit_ai.schemas import CVData, GapAnswer

_OUTPUT_SUFFIXES = {"", ".md", ".txt", ".pdf", ".docx"}


def _ask(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return ""


def _err(message: str) -> None:
    print(f"✗ Error: {message}", file=sys.stderr)


def _check_output_path(output: Path) -> None:
    suffix = output.suffix.lower()
    if suffix not in _OUTPUT_SUFFIXES:
        raise RolefitError(f"Unsupported output format '{suffix}'. Use .md, .txt, .pdf, or .docx.")
    parent = output.expanduser().resolve().parent
    if not parent.is_dir():
        raise RolefitError(f"Output folder does not exist: {parent}")


def _save(output: Path, cv: CVData) -> None:
    suffix = output.suffix.lower()
    try:
        if suffix == ".pdf":
            output.write_bytes(render_pdf(cv))
        elif suffix == ".docx":
            output.write_bytes(render_docx(cv))
        else:
            output.write_text(render_markdown(cv), encoding="utf-8")
    except OSError as exc:
        raise RolefitError(f"Could not write {output}: {exc.strerror or exc}") from exc


def run_tailor(
    cv_path: Path,
    job_path: Path,
    notes_path: Path | None,
    output: Path,
    llm: StructuredLLM,
    settings: Settings,
    preflight: Callable[[], None] | None = None,
) -> int:
    _check_output_path(output)
    cv_text = load_document(cv_path)
    job_text = load_document(job_path)
    notes = load_document(notes_path) if notes_path else ""
    if preflight:
        preflight()

    print("→ Extracting CV and job requirements...")
    cv = parse_cv_fast(cv_text) or extract_cv(llm, settings, cv_text)
    job = extract_job(llm, settings, job_text)
    for tid in unverified_items(cv, cv_text):
        print(f"  ! {tid}: extracted text is not verbatim in the CV — review carefully")

    answers: list[GapAnswer] = []
    gaps = find_gaps(job, cv_text, notes)
    if gaps:
        print(f"\n→ {len(gaps)} requirement(s) not found in your CV/notes:")
        for q in gaps:
            answer = _ask(f"\n{q.question}\n> ").strip()
            answers.append(GapAnswer(question_id=q.id, requirement=q.requirement, answer=answer))

    print("\n→ Generating grounded edits...")
    sources = Sources(cv_text, notes, answers)
    result = propose_edits(llm, settings, cv, job, sources)
    for r in result.rejected:
        print(f"  ✗ rejected {r.edit.target_id}: {'; '.join(r.reasons)}")

    edits = list(result.edits)
    if skill_edit := propose_skill_additions(cv, job, sources):
        edits.append(skill_edit)
    if not edits:
        print("No grounded edits proposed. CV left unchanged.")
        _save(output, cv)
        print(f"✓ Saved structured CV to {output}")
        return 0

    session = ReviewSession(cv, edits)
    for n, edit in enumerate(edits, start=1):
        print(f"\n[{n}/{len(edits)}] {edit.target_id}")
        print(f"  Was:  {edit.original_text or '(empty)'}")
        print(f"  Now:  {edit.proposed_text}")
        print(f"  Diff: {inline_diff(edit.original_text, edit.proposed_text)}")
        print(f"  Why:  {edit.why_changed}")
        for ev in edit.evidence:
            print(f'  Evidence ({ev.source}): "{ev.quote}"')
        for w in edit.warnings:
            print(f"  ⚠ {w}")
        while True:
            choice = _ask("  [a]ccept / [e]dit / [r]eject: ").strip().lower()
            if choice == "a":
                session.accept(edit.target_id)
            elif choice == "r" or choice == "":
                session.reject(edit.target_id)
            elif choice == "e":
                hint = " (separate skills with ';')" if edit.target_id == cv.SKILLS_ID else ""
                text = _ask(f"  Your text{hint}: ").strip()
                if not text:
                    continue
                session.edit(edit.target_id, text)
            else:
                continue
            break

    _save(output, session.apply())
    print(f"\n✓ Saved reviewed CV to {output}")
    return 0


def _print_config(settings: Settings) -> None:
    print(
        f"endpoint={settings.llm_base_url}\n"
        f"extraction={settings.llm_extraction_model} "
        f"(temp={settings.llm_extraction_temperature})\n"
        f"rewrite={settings.llm_rewrite_model} (temp={settings.llm_rewrite_temperature})\n"
        f"timeout={settings.llm_timeout_seconds:.0f}s"
    )


def _models(settings: Settings) -> list[str]:
    return [settings.llm_extraction_model, settings.llm_rewrite_model]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rolefit-ai", description="Tailor a CV to a job.")
    sub = parser.add_subparsers(dest="command")
    tailor = sub.add_parser("tailor", help="Tailor a CV to a job description.")
    tailor.add_argument("cv", type=Path, help="CV file (.pdf, .docx, .txt, .md)")
    tailor.add_argument("job", type=Path, help="Job description file (.txt, .md, .pdf, .docx)")
    tailor.add_argument("--notes", type=Path, help="Extra experience notes (free text)")
    tailor.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("tailored_cv.md"),
        help="Output CV path (.md, .pdf, .docx)",
    )
    sub.add_parser("config", help="Show active LLM configuration.")
    sub.add_parser("check", help="Verify the LLM endpoint is reachable and models are installed.")

    args = parser.parse_args(argv)
    try:
        settings = get_settings()
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, e["loc"])).upper() for e in exc.errors())
        _err(f"invalid configuration in .env / environment: {fields}\n{exc}")
        return 2

    try:
        if args.command == "tailor":
            llm = OpenAICompatibleLLM(settings)
            return run_tailor(
                args.cv,
                args.job,
                args.notes,
                args.output,
                llm,
                settings,
                preflight=lambda: llm.ensure_models(_models(settings)),
            )
        if args.command == "config":
            _print_config(settings)
            return 0
        if args.command == "check":
            _print_config(settings)
            OpenAICompatibleLLM(settings).ensure_models(_models(settings))
            print("✓ LLM endpoint reachable, models available.")
            return 0
    except RolefitError as exc:
        _err(str(exc))
        return 1
    except KeyboardInterrupt:
        print("\nAborted. Nothing was saved.", file=sys.stderr)
        return 130
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
