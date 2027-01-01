"""The code-computed start basis in a signed promotion manifest (#2212).

A reviewed-candidate promotion manifest (``applied-rulespec/v5``) can carry
``start_basis``: one entry per stated start of the promoted module, with the
rule, the start field, the ``effective_from`` date and its basis
(``printed``, ``heading``, ``metadata``, ``page_line``, ``revision``,
``unchanged_since`` or ``snapshot``; in the manifest of a reviewed replacement
also ``carried``, the start of the replaced module), and the kind of that date
(#2782: ``effective``, ``version``, ``snapshot`` or ``unclear``). Code computes
both from the unit's corpus evidence
(:func:`axiom_encode.harness.start_date_evidence.start_basis` and
:func:`~axiom_encode.harness.start_date_evidence.start_kind`); the model
never writes them, and the module bytes do not carry them. A reader of a landed
module can then tell a floor date from a printed one, and a stated effective
date from the date of a page version. The reader still admits a record without
any kind, from before the kind existed.

Rollout. The reader admits the field now and checks its shape. The writer is
off (:data:`START_BASIS_WRITER_ENABLED`): a promotion manifest with the field
fails the verifier of an older pinned encoder, so the writer is switched on
only after the RuleSpec repositories pin an encoder whose verifier admits it.
A start of a unit with amendment context can have its support in the bound
documents (``harness.amendment_start_evidence``), which is none of these bases;
its manifest carries no ``start_basis``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from typing import Any, Final

import yaml

from axiom_encode.checks import declare_check
from axiom_encode.harness.publisher_history_notes import (
    corpus_publisher_history_notes,
)
from axiom_encode.harness.start_date_evidence import (
    NEVER_CARRIED_STARTS,
    REPLACEMENT_START_BASES,
    START_BASES,
    START_BASIS_CARRIED,
    START_BASIS_PAGE_LINE,
    START_KINDS_OF_BASIS,
    ReplacedModule,
    StartDateEvidence,
    candidate_start_date_evidence,
    module_start_bases,
    rules_named,
    start_basis_manifest_entries,
    unsupported_replacement_starts,
)

FIELD: Final = "start_basis"
#: The fields of an entry before #2782, and the one it added.
ENTRY_FIELDS: Final = frozenset({"rule", "field", "effective_from", "basis"})
KIND_FIELD: Final = "kind"
#: Off until the RuleSpec repositories pin an encoder whose verifier admits
#: the field (see the module docstring).
START_BASIS_WRITER_ENABLED: Final[bool] = False

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# The start field as `module_start_bases` names it: a version's start
# (`versions[N].effective_from`, `.from`, or the duplicate alias pair) or a
# rule-level implicit version's start.
_START_FIELD = re.compile(
    r"(?:versions\[(?:0|[1-9]\d*)\]\.)?(?:effective_from|from|effective_from/from)"
)

CHECK_START_BASIS_SHAPE = declare_check(
    "manifest:start-basis/shape",
    title="Signed start basis of a promotion manifest is malformed",
    requires=(
        "A promotion manifest's `start_basis` is a non-empty list of objects "
        "with exactly `rule`, `field` (`versions[N].effective_from`, "
        "`versions[N].from` or a rule-level `effective_from`/`from`), "
        "`effective_from` (a real `YYYY-MM-DD` calendar date), `basis` "
        "(`printed`, `heading`, `metadata`, `page_line`, `revision`, "
        "`unchanged_since` or `snapshot`; `carried` only in the manifest of a "
        "reviewed replacement; neither `page_line` nor `carried` for `0001-01-01`, "
        "`1974-01-01`, `1990-01-01` or `2024-01-01`) and, on "
        "every entry or on none, `kind` (`effective` for `heading`, `version` "
        "for `revision` and `unchanged_since`, `snapshot` for `snapshot`, "
        "`unclear` for `page_line` and `carried`, "
        "else `effective`, `version` or `unclear`), one per stated "
        "start of the promoted module: no `(rule, field)` pair twice."
    ),
    why=(
        "The start basis tells a reader of a landed module whether its start "
        "is printed, headed, metadata-stated, printed in the last line of "
        "its manual page or the snapshot floor. A "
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


def shape_problems(value: object, *, replacement: bool = False) -> list[str]:
    """What is malformed in a ``start_basis`` value; empty when it is sound.

    ``replacement`` is true only for a manifest with a reviewed-replacement
    receipt: no other manifest may name the basis ``carried``.
    """

    admitted = REPLACEMENT_START_BASES if replacement else START_BASES

    if not isinstance(value, list) or not value:
        return [f"{FIELD} must be a non-empty list"]
    fields = ENTRY_FIELDS
    if any(isinstance(entry, dict) and KIND_FIELD in entry for entry in value):
        fields = ENTRY_FIELDS | {KIND_FIELD}
    problems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(value):
        where = f"{FIELD}[{index}]"
        if not isinstance(entry, dict) or set(entry) != fields:
            problems.append(f"{where} must have exactly the fields {sorted(fields)}")
            continue
        rule, field = entry["rule"], entry["field"]
        if not isinstance(rule, str) or not rule.strip():
            problems.append(f"{where}.rule must be a non-empty string")
        if not isinstance(field, str) or not _START_FIELD.fullmatch(field):
            problems.append(
                f"{where}.field must be `versions[N].effective_from`, "
                "`versions[N].from` or a rule-level `effective_from`/`from`"
            )
        if isinstance(rule, str) and isinstance(field, str):
            if (rule, field) in seen:
                problems.append(f"{where} repeats the start of `{rule}` {field}")
            seen.add((rule, field))
        start = entry["effective_from"]
        if not _is_calendar_date(start):
            problems.append(f"{where}.effective_from must be a YYYY-MM-DD date")
        if entry["basis"] not in admitted:
            problems.append(f"{where}.basis must be one of {list(admitted)}")
            continue
        if entry["basis"] in (
            START_BASIS_CARRIED,
            START_BASIS_PAGE_LINE,
        ) and start in [
            item.isoformat() for item in NEVER_CARRIED_STARTS
        ]:  # A list: a malformed start can be unhashable.
            problems.append(f"{where}: the start {start} is never `{entry['basis']}`")
        if KIND_FIELD in fields:
            kinds = START_KINDS_OF_BASIS[entry["basis"]]
            if entry[KIND_FIELD] not in kinds:
                problems.append(
                    f"{where}.{KIND_FIELD} must be one of {list(kinds)} "
                    f"for the basis `{entry['basis']}`"
                )
    return problems


def _formula(content: str, rule_name: str, field: str) -> object:
    """What the engine computes from the version (or the rule) with this start."""

    [rule] = rules_named(content, rule_name)
    version = re.match(r"versions\[(\d+)\]", field)
    holder = rule["versions"][int(version[1])] if version else rule
    return holder.get("formula"), holder.get("values")


def carried_start_lines(
    entries: list[dict[str, str]], *, rulespec_content: str, replaced_content: str
) -> list[str]:
    """One run-log line per ``carried`` start of a manifest's ``start_basis``.

    The line says when the formula or the values at that start changed: the
    date is then kept for a new content.
    """

    lines = []
    for entry in entries:
        if entry["basis"] != START_BASIS_CARRIED:
            continue
        rule, field = entry["rule"], entry["field"]
        changed = _formula(rulespec_content, rule, field) != _formula(
            replaced_content, rule, field
        )
        lines.append(
            f"carried start: `{rule}` {field} = {entry['effective_from']} is kept "
            "from the replaced module; the source states no start of the rule"
            + ("; the formula of the rule changed" if changed else "")
        )
    return lines


def _is_calendar_date(value: object) -> bool:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def promotion_start_basis(
    *,
    corpus_citation_path: str,
    rulespec_content: str,
    source_text: str,
    source_attestation: Mapping[str, Any],
    local_corpus_release: object,
    amendment_context: bool = False,
    amendments_elsewhere: bool = False,
    replaced_module: ReplacedModule | None = None,
) -> list[dict[str, str]] | None:
    """The ``start_basis`` entries of a promoted module, or ``None``.

    The evidence is the validator's (:func:`candidate_start_date_evidence`).
    ``None`` for a unit with amendment context or with the publisher's
    amendment notes on its row: neither gets a label. Raises
    ``ValueError`` when a start has no basis: such a module is not signed
    with a label. ``replaced_module`` is the module that a reviewed
    replacement replaces; only then can a start be ``carried``. A replacement
    with amendment context also raises for the starts of
    :func:`~axiom_encode.harness.start_date_evidence.unsupported_replacement_starts`:
    no label would show them. Whether a bound document supports any other start
    of such a unit is the validator's check, not this function's. When all bound
    documents amend other provisions (``amendments_elsewhere``), a start can be
    ``carried``, so the entries are given; it raises if they cannot name every
    start.
    """

    if amendment_context and replaced_module is None:
        return None
    if (
        corpus_publisher_history_notes(corpus_citation_path, local_corpus_release)
        is not None
    ):
        return None
    evidence: StartDateEvidence = replace(
        candidate_start_date_evidence(
            corpus_citation_path,
            {"source_attestation": dict(source_attestation)},
            local_corpus_release,
            amendment_context=amendment_context,
            replaced_module=replaced_module,
        ),
        amendments_elsewhere=amendments_elsewhere,
    )
    payload = yaml.safe_load(rulespec_content)
    if not isinstance(payload, Mapping):
        raise ValueError("promoted RuleSpec content is not a mapping")
    records = module_start_bases(
        payload, source_text, evidence=evidence, raw_content=rulespec_content
    )
    if amendment_context:
        for record in unsupported_replacement_starts(records, evidence, source_text):
            raise ValueError(
                f"start `{record.effective_from}` of `{record.rule}` "
                f"({record.field}) has no start basis"
            )
        if not any(record.basis == START_BASIS_CARRIED for record in records):
            return None
    return start_basis_manifest_entries(records)
