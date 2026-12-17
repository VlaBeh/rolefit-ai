"""Anti-hallucination checks: every proposed edit must be grounded in the user's sources.

Hard violations (edit is rejected):
- evidence quote not found verbatim in any source;
- new numbers/metrics, technologies, cloud services or job keywords absent from evidence;
- role/scope inflation ("led", "managed", ...) absent from evidence.
Soft violations (edit kept, warning shown to the user):
- clichés / buzzwords, suspicious length growth.
"""

import re

from rolefit_ai.pipeline.textmatch import contains, has_term, norm
from rolefit_ai.schemas import BulletEdit, Evidence, JobAnalysis, ProposedEdit, SourceKind

TECH_TERMS = {
    "aws", "azure", "gcp", "google cloud", "lambda", "s3", "ec2", "eks", "ecs", "rds",
    "dynamodb", "cloudformation", "terraform", "ansible", "kubernetes", "k8s", "docker",
    "helm", "openshift", "kafka", "rabbitmq", "redis", "elasticsearch", "postgresql",
    "postgres", "mysql", "mongodb", "cassandra", "snowflake", "bigquery", "spark", "airflow",
    "graphql", "grpc", "react", "angular", "vue", "django", "fastapi", "flask", "spring",
    "node.js", "golang", "rust", "java", "kotlin", "scala", "typescript", "javascript",
    "c#", "c++", ".net", "jenkins", "gitlab", "github actions", "ci/cd", "prometheus",
    "grafana", "datadog", "llm", "pytorch", "tensorflow", "microservices", "serverless",
}  # fmt: skip

ROLE_GROUPS = {
    "lead": r"\b(led|lead|leads|leading|leader|leadership)\b",
    "manage": r"\b(manag\w*)\b",
    "head": r"\b(head|headed|heading)\b",
    "direct": r"\b(director|directed|directing)\b",
    "own": r"\b(own|owned|owner|ownership)\b",
    "oversee": r"\b(oversaw|oversee\w*|supervis\w*)\b",
    "architect": r"\b(architect\w*)\b",
    "seniority": r"\b(senior|principal|chief|staff engineer|cto|vp)\b",
    "mentor": r"\b(mentor\w*|coach\w*)\b",
}

CLICHES = [
    "spearheaded", "leveraged", "leveraging", "synergy", "cutting-edge", "results-driven",
    "passionate", "dynamic", "robust", "seamless", "seamlessly", "world-class",
    "best-in-class", "innovative", "game-changer", "pivotal", "orchestrated",
    "utilized", "proven track record", "go-getter", "detail-oriented", "visionary",
]  # fmt: skip

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_TOKEN_RE = re.compile(r"[A-Za-z.][A-Za-z0-9+#./]*[A-Za-z0-9+#]|[A-Za-z]")
_TECHY_RE = re.compile(r"[A-Z].*[A-Z]|\d|[+#/]|\.[a-z]")


def _resolve_evidence(ev: Evidence, sources: dict[SourceKind, str]) -> Evidence | None:
    """Return evidence with a corrected source label, or None if the quote is not verbatim."""
    if contains(sources.get(ev.source, ""), ev.quote):
        return ev
    for kind, text in sources.items():
        if contains(text, ev.quote):
            return Evidence(source=kind, quote=ev.quote)
    return None


def _job_terms(job: JobAnalysis | None) -> set[str]:
    if job is None:
        return set()
    return {t.strip().lower() for t in [*job.must_have, *job.nice_to_have, *job.keywords] if t}


def _unsupported_terms(proposed: str, allowed: str, job_terms: set[str]) -> list[str]:
    found: set[str] = set()
    for term in TECH_TERMS | job_terms:
        if has_term(proposed, term) and not has_term(allowed, term):
            found.add(term)
    allowed_norm = norm(allowed)
    for tok in _TOKEN_RE.findall(proposed):
        tok = tok.strip(".")
        if len(tok) > 1 and _TECHY_RE.search(tok) and tok.lower() not in allowed_norm:
            found.add(tok)
    return sorted(found)


def check_edit(
    edit: ProposedEdit,
    original_text: str,
    sources: dict[SourceKind, str],
    job: JobAnalysis | None = None,
) -> tuple[BulletEdit | None, list[str]]:
    """Validate one edit. Returns (grounded edit, []) or (None, rejection reasons)."""
    reasons: list[str] = []
    proposed = edit.proposed_text.strip()
    if not proposed:
        return None, ["empty proposed_text"]
    if norm(proposed) == norm(original_text):
        return None, ["no change"]

    evidence: list[Evidence] = []
    for ev in edit.evidence:
        resolved = _resolve_evidence(ev, sources)
        if resolved is None:
            reasons.append(f"evidence quote not found in sources: {ev.quote!r}")
        else:
            evidence.append(resolved)
    if not evidence:
        reasons.append("no verifiable evidence")

    allowed = "\n".join([original_text, *(e.quote for e in evidence)])

    allowed_numbers = set(_NUMBER_RE.findall(allowed))
    new_numbers = [n for n in _NUMBER_RE.findall(proposed) if n not in allowed_numbers]
    if new_numbers:
        reasons.append(f"new numbers/metrics without evidence: {', '.join(new_numbers)}")

    terms = _unsupported_terms(proposed, allowed, _job_terms(job))
    if terms:
        reasons.append(f"technologies/terms without evidence: {', '.join(terms)}")

    allowed_n, proposed_n = norm(allowed), norm(proposed)
    inflated = [
        group
        for group, pattern in ROLE_GROUPS.items()
        if re.search(pattern, proposed_n) and not re.search(pattern, allowed_n)
    ]
    if inflated:
        reasons.append(f"role/scope inflation without evidence: {', '.join(inflated)}")

    if reasons:
        return None, reasons

    warnings = [
        f"cliché: {c}" for c in CLICHES if has_term(proposed, c) and not has_term(original_text, c)
    ]
    if len(proposed) > 2 * len(original_text) + 40:
        warnings.append("proposed text is much longer than the original")

    return (
        BulletEdit(
            target_id=edit.target_id,
            original_text=original_text,
            proposed_text=proposed,
            why_changed=edit.why_changed.strip(),
            evidence=evidence,
            warnings=warnings,
        ),
        [],
    )
