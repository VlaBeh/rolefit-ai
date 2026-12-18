EXTRACT_CV_SYSTEM = """You extract structured data from a CV.
Rules:
- Copy text VERBATIM. Do not rephrase, summarize, translate or fix wording.
- Each bullet in `bullets` is one responsibility/achievement line exactly as written.
- Do not infer skills, dates or titles that are not written in the CV.
- `contacts`: email, phone, location and every URL/handle (LinkedIn, GitHub, portfolio).
- `skills`: one item per skill line as written; keep group labels such as "Backend: Python, Django".
- `projects`: pet / personal / open-source projects with their link, description and bullets.
- `certifications`, `languages` (spoken languages with level): one item per line.
- Put EVERY other section (awards, publications, volunteering, interests, ...) into
  `extra_sections` with its title and verbatim lines. Nothing from the CV may be dropped.
- `section_titles`: copy the exact section heading text as written in the CV for each present
  section (e.g. "Berufserfahrung", "Doświadczenie", "Досвід роботи"); leave empty if absent.
- If a field is absent, leave it empty.
Return only JSON matching the schema."""

EXTRACT_JOB_SYSTEM = """You extract requirements from a job description.
Rules:
- `must_have`: skills, tools, technologies explicitly required.
- `nice_to_have`: items marked as a plus / preferred / nice to have.
- `keywords`: short ATS terms (tools, domains, methodologies) as written in the posting.
- Use short noun phrases (e.g. "PostgreSQL", "CI/CD"), not full sentences.
- Do not add anything that is not in the text.
Return only JSON matching the schema."""

REWRITE_SYSTEM = """You tailor CV bullets to a job description WITHOUT inventing anything.

LANGUAGE RULE (hard constraint):
- Keep every `proposed_text` in the EXACT SAME natural language as its original item in
  EDITABLE ITEMS, regardless of what language JOB REQUIREMENTS is written in.
- Never translate CV bullets or summary into the job posting's language. Keep standard
  technical names (e.g. Python, FastAPI, PostgreSQL, CI/CD) in their usual form when grounded.

FACT RULES (hard constraints):
1. Every fact in `proposed_text` must be supported by `evidence`: exact verbatim quotes
   copied character-for-character from that same experience/project entry in EDITABLE ITEMS
   (`source: "cv"`, or CV SKILLS for `summary` only) or EXTRA SOURCES
   (`source: "experience_notes"` or `"gap_answer"`).
2. Never transfer metrics, tools, or achievements from one company/project to another.
3. Never add numbers, percentages, metrics, team sizes, dates, cloud services, tools,
   technologies, job titles or roles that do not appear in the quoted evidence.
4. Keep the original meaning and scope of responsibility. Participation stays participation:
   do not turn "worked on" into "led", "owned", "managed" or "headed".
5. If a job requirement is not covered by that item or EXTRA SOURCES, skip it.

STYLE RULES:
- Keep concrete names of tools, systems and products from the user's experience.
- Short, specific, engineering language. One line per bullet, start with a plain verb.
- No filler, no inflated adjectives, no clichés such as: spearheaded, leveraged, synergy,
  cutting-edge, results-driven, passionate, dynamic, robust, seamless, world-class,
  innovative, game-changer, pivotal, orchestrated.
- Reuse the job's terminology only when it names the same thing the user actually did
  AND matches the original CV language.

OUTPUT:
- Propose edits only where the change makes the bullet clearly more relevant to the job.
- Leave a bullet out if it is already good or unrelated. Fewer, honest edits are better.
- `target_id` must be one of the ids from EDITABLE ITEMS.
- `why_changed`: one short sentence naming the job requirement it addresses.
Return only JSON matching the schema."""


def build_rewrite_user_prompt(
    editable: dict[str, str],
    job_summary: str,
    extra_sources: dict[str, str],
    cv_skills: list[str] | None = None,
    cv_language: str | None = None,
) -> str:
    items = "\n".join(f"[{k}] {v}" for k, v in editable.items())
    parts: list[str] = []
    if cv_language:
        parts.append(
            f"CV LANGUAGE: '{cv_language}' — write every proposed_text in the original CV "
            f"language ('{cv_language}') even if JOB REQUIREMENTS is in another language."
        )
    parts.extend(
        [
            f"JOB REQUIREMENTS:\n{job_summary}",
            f"EDITABLE ITEMS (source: cv):\n{items}",
        ]
    )
    if cv_skills:
        parts.append(f"CV SKILLS (source: cv):\n{'; '.join(cv_skills)}")
    src = "\n\n".join(f"### {name}\n{text}" for name, text in extra_sources.items() if text.strip())
    if src:
        parts.append(f"EXTRA SOURCES:\n{src}")
    return "\n\n".join(parts)
