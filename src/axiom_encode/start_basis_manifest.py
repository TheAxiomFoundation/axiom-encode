"""The code-computed start basis in a signed promotion manifest (#2212).

A reviewed-candidate promotion manifest (``applied-rulespec/v5``) can carry
``start_basis``: one entry per stated start of the promoted module, with the
rule, the start field, the ``effective_from`` date and its basis
(``printed``, ``heading``, ``metadata`` or ``snapshot``). Code computes the
basis from the unit's corpus evidence
(:func:`axiom_encode.harness.start_date_evidence.start_basis`); the model
never writes it, and the module bytes do not carry it. A reader of a landed
module can then tell a floor date from a printed one.

Rollout. The reader admits the field now and checks its shape. The writer is
off (:data:`START_BASIS_WRITER_ENABLED`): a promotion manifest with the field
fails the verifier of an older pinned encoder, so the writer is switched on
only after the RuleSpec repositories pin an encoder whose verifier admits it.
A unit with amendment context is out of the start-basis rule; its manifest
carries no ``start_basis``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Final

import yaml

from axiom_encode.checks import declare_check
from axiom_encode.harness.start_date_evidence import (
    START_BASES,
    StartDateEvidence,
    candidate_start_date_evidence,
    module_start_bases,
    start_basis_manifest_entries,
)

FIELD: Final = "start_basis"
ENTRY_FIELDS: Final = frozenset({"rule", "field", "effective_from", "basis"})
#: Off until the RuleSpec repositories pin an encoder whose verifier admits
#: the field (see the module docstring).
START_BASIS_WRITER_ENABLED: Final[bool] = False

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

CHECK_START_BASIS_SHAPE = declare_check(
    "manifest:start-basis/shape",
    title="Signed start basis of a promotion manifest is malformed",
    requires=(
        "A promotion manifest's `start_basis` is a non-empty list of objects "
        "with exactly `rule`, `field`, `effective_from` (a `YYYY-MM-DD` "
        "date) and `basis` (`printed`, `heading`, `metadata` or `snapshot`), "
        "one per stated start of the promoted module."
    ),
    why=(
        "The start basis tells a reader of a landed module whether its start "
        "is printed, headed, metadata-stated or the snapshot floor. A "
        "malformed label would sign a basis that no code computed."
    ),
    fix=(
        "Promote the module again with the writer that computes the start "
        "basis from the unit's corpus evidence; never edit a signed manifest."
    ),
    cause="encoder_output",
    gate="manifest",
    site="axiom_encode/start_basis_manifest.py:shape_problems",
)


def writer_enabled() -> bool:
    return START_BASIS_WRITER_ENABLED is True


def shape_problems(value: object) -> list[str]:
    """What is malformed in a ``start_basis`` value; empty when it is sound."""

    if not isinstance(value, list) or not value:
        return [f"{FIELD} must be a non-empty list"]
    problems: list[str] = []
    for index, entry in enumerate(value):
        where = f"{FIELD}[{index}]"
        if not isinstance(entry, dict) or set(entry) != ENTRY_FIELDS:
            problems.append(
                f"{where} must have exactly the fields {sorted(ENTRY_FIELDS)}"
            )
            continue
        for name in ("rule", "field"):
            if not isinstance(entry[name], str) or not entry[name].strip():
                problems.append(f"{where}.{name} must be a non-empty string")
        start = entry["effective_from"]
        if not isinstance(start, str) or not _ISO_DATE.fullmatch(start):
            problems.append(f"{where}.effective_from must be a YYYY-MM-DD date")
        if entry["basis"] not in START_BASES:
            problems.append(f"{where}.basis must be one of {list(START_BASES)}")
    return problems


def promotion_start_basis(
    *,
    corpus_citation_path: str,
    rulespec_content: str,
    source_text: str,
    source_attestation: Mapping[str, Any],
    local_corpus_release: object,
    amendment_context: bool = False,
) -> list[dict[str, str]] | None:
    """The ``start_basis`` entries of a promoted module, or ``None``.

    The evidence is the validator's (:func:`candidate_start_date_evidence`).
    ``None`` for a unit with amendment context (out of the rule). Raises
    ``ValueError`` when a start has no basis: such a module is not signed
    with a label.
    """

    if amendment_context:
        return None
    evidence: StartDateEvidence = candidate_start_date_evidence(
        corpus_citation_path,
        {"source_attestation": dict(source_attestation)},
        local_corpus_release,
    )
    payload = yaml.safe_load(rulespec_content)
    if not isinstance(payload, Mapping):
        raise ValueError("promoted RuleSpec content is not a mapping")
    return start_basis_manifest_entries(
        module_start_bases(
            payload, source_text, evidence=evidence, raw_content=rulespec_content
        )
    )
