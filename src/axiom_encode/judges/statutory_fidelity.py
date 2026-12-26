"""Stage 1 — statutory-fidelity referee (per generation, post-gates pre-apply).

Cross-family read of a generated RuleSpec artifact against the pinned provision
text. Structured questions:

* Does every rule branch trace to provision language?
* Is any provision clause unrepresented?
* Are boundary inequalities the right direction ("exceeding" vs "not less than")?
* Do parameterized amounts match the verbatim source atoms?
* Is each requirement mark (``metadata.requirement``) right, and is one missing?
  The validator can't tell either (:mod:`~axiom_encode.harness.requirement_marks`).
* Does the provision speak of every result that the artifact imports?

Wired as advisory first: a ``needs-review`` label + run-log event, NOT a hard
gate. Promotion to a hard gate is a later decision on the calibration evidence
(see :mod:`~axiom_encode.judges.calibration`).
"""

from __future__ import annotations

from typing import Any, Optional

from .client import JudgeClient, truncate_provision, with_call_diagnostics
from .run_log import (
    Finding,
    JudgeEvent,
    JudgeStage,
    Verdict,
    coerce_confidence,
    error_event,
)

# The fidelity finding taxonomy, shared with the System One pre-screen
# (:mod:`~axiom_encode.judges.statutory_fidelity_screen`) so both stages
# report the same four kinds. The referee alone is asked about requirement marks
# (:data:`REQUIREMENT_MARK_KINDS`): a probability without a sentence and a rule
# would tell a reader nothing.
FIDELITY_KINDS: tuple[str, ...] = (
    "unrepresented_clause",
    "untraceable_branch",
    "boundary_direction",
    "amount_mismatch",
)
REQUIREMENT_MARK_KINDS: tuple[str, ...] = (
    "requirement_mark_wrong",
    "requirement_mark_missing",
)
_KINDS = [*FIDELITY_KINDS, *REQUIREMENT_MARK_KINDS]

_SYSTEM = (
    "You are a statutory-fidelity referee for encoded law. You receive the "
    "verbatim text of a legal provision and a machine-generated RuleSpec YAML "
    "artifact claimed to encode it. You judge fidelity only — not style. Be "
    "precise and conservative: a finding must name a specific clause and a "
    "specific place in the artifact. Do not invent provision text. If the "
    "artifact is faithful, return an empty findings list and verdict 'pass'."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "flag"]},
        "confidence": {"type": "number"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "clause_ref": {"type": "string"},
                    "rule_path": {"type": "string"},
                    "kind": {"type": "string", "enum": _KINDS},
                    "explanation": {"type": "string"},
                },
                "required": ["clause_ref", "rule_path", "kind", "explanation"],
            },
        },
    },
    "required": ["verdict", "confidence", "findings"],
}

_QUESTIONS = (
    "1. Does every branch / condition in the artifact trace to specific "
    "provision language? Flag branches with no source basis (untraceable_branch).\n"
    "2. Is any operative provision clause left unrepresented by the artifact? "
    "Flag it (unrepresented_clause).\n"
    "3. Are boundary inequalities the correct direction? 'exceeding X' is a "
    "strict '> X'; 'not less than X' is '>= X'; 'up to X' includes X. Flag "
    "reversed or off-by-boundary comparisons (boundary_direction).\n"
    "4. Do parameterized amounts, rates, and thresholds match the verbatim "
    "source atoms exactly? Flag any value the artifact states that the "
    "provision does not (amount_mismatch).\n"
    "5. A mark `metadata.requirement` says that nobody gets the benefit it names "
    "(only SNAP, `snap`) without passing that rule. Is each mark right? The "
    "quoted sentence has to say so, the rule has to hold for whoever passes and "
    "not for whoever is barred, and `puts_out` has to name whom the sentence "
    "puts out: the household or one person. Read in the provision what stands "
    'before and behind the quote. A "No", an "Only" or an exception that the '
    "quote and the rule leave out makes the mark wrong; no other check looks "
    "for it. A rule that only defines or "
    "verifies, or that a State may adopt but need not, takes no mark. Flag a "
    "wrong mark (requirement_mark_wrong).\n"
    "6. Is a mark missing? If the provision says that nobody gets SNAP without "
    "passing a test and no rule for whoever passes carries the mark, flag it and "
    "name the sentence as clause_ref (requirement_mark_missing).\n"
    "7. Does the provision itself speak of every result that the artifact "
    "imports? Flag an import that it doesn't speak of (untraceable_branch)."
)


def build_prompt(
    provision_text: str, generated_rule: str, *, citation: str | None
) -> str:
    header = f"Citation: {citation}\n\n" if citation else ""
    return (
        f"{header}Answer these fidelity questions about the artifact below.\n\n"
        f"{_QUESTIONS}\n\n"
        "=== PROVISION TEXT (verbatim) ===\n"
        f"{provision_text}\n\n"
        "=== GENERATED RULESPEC ARTIFACT ===\n"
        f"{generated_rule}\n\n"
        "Return JSON: verdict ('pass' or 'flag'), confidence (0..1 that your "
        "verdict is correct), and findings[]. Each finding: clause_ref (the "
        "provision locus), rule_path (the artifact locus, e.g. a variable or "
        "key path), kind (one of "
        f"{_KINDS}), explanation."
    )


def _clamp_kind(kind: str) -> str:
    return kind if kind in _KINDS else "untraceable_branch"


def finding_objects(
    payload: dict[str, Any], key: str = "findings"
) -> list[dict[str, Any]]:
    """Return the list of objects under ``key``, or raise ``ValueError``.

    The benchmark's referee uses this too, so both read a response the same way.
    """
    findings = payload.get(key)
    if not isinstance(findings, list) or not all(isinstance(f, dict) for f in findings):
        raise ValueError(f"{key} must be a list of objects")
    return findings


def run(
    provision_text: str,
    generated_rule: str,
    *,
    citation: Optional[str] = None,
    rule_path: Optional[str] = None,
    run_id: Optional[str] = None,
    client: Optional[JudgeClient] = None,
) -> JudgeEvent:
    """Judge one generation and return a structured :class:`JudgeEvent`."""

    client = client or JudgeClient()
    subject = citation or rule_path
    prompt = build_prompt(
        truncate_provision(provision_text, client.provision_chars),
        generated_rule,
        citation=citation,
    )
    call = client.call(system=_SYSTEM, user_prompt=prompt, schema=_SCHEMA)
    if not call.ok:
        return error_event(
            JudgeStage.STATUTORY_FIDELITY,
            call.error.message if call.error else "unknown judge failure",
            error_type=call.error.type if call.error else "unknown",
            model=call.model,
            generator_model=client.generator_model,
            tokens=call.tokens,
            escalated=call.escalated,
            run_id=run_id,
            subject_ref=subject,
        )

    def response_error(error_type: str, message: str) -> JudgeEvent:
        return with_call_diagnostics(
            error_event(
                JudgeStage.STATUTORY_FIDELITY,
                message,
                error_type=error_type,
                model=call.model,
                generator_model=client.generator_model,
                tokens=call.tokens,
                escalated=call.escalated,
                run_id=run_id,
                subject_ref=subject,
            ),
            call,
        )

    # The prompt-guided fallback checks required keys but not their values.
    payload = call.payload or {}
    raw_verdict = str(payload.get("verdict", "")).lower()
    if raw_verdict not in ("pass", "flag"):
        return response_error(
            "unrecognized_verdict", f"unrecognized verdict {raw_verdict!r} from judge"
        )
    try:
        raw_findings = finding_objects(payload)
    except ValueError as exc:
        return response_error("schema_error", f"{exc} (judge verdict {raw_verdict!r})")

    findings = [
        Finding(
            clause_ref=str(f.get("clause_ref", "")),
            rule_path=str(f.get("rule_path", rule_path or "")),
            kind=_clamp_kind(str(f.get("kind", ""))),
            explanation=str(f.get("explanation", "")),
        )
        for f in raw_findings
    ]
    verdict = Verdict.FLAG if (raw_verdict == "flag" or findings) else Verdict.PASS
    event = JudgeEvent(
        stage=JudgeStage.STATUTORY_FIDELITY,
        verdict=verdict,
        confidence=coerce_confidence(payload.get("confidence")),
        advisory=True,
        findings=findings,
        model=call.model,
        generator_model=client.generator_model,
        escalated=call.escalated,
        tokens=call.tokens,
        run_id=run_id,
        subject_ref=subject,
    )
    return with_call_diagnostics(event, call)


def needs_review_label(event: JudgeEvent) -> Optional[str]:
    """Advisory wiring: the label to apply when the referee flags a generation.

    Returns ``None`` for a pass. An *error* event also returns the label — a
    judge that could not run is itself a reason for a human to look, and must
    never be dropped as if it were a pass.
    """

    if event.stage != JudgeStage.STATUTORY_FIDELITY:
        return None
    if event.verdict in (Verdict.FLAG, Verdict.ERROR):
        return "needs-review"
    return None
