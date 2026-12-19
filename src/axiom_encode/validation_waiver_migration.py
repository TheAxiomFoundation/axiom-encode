"""Waiver ledger transition of a metadata-only migration.

A metadata-only migration removes a load failure. A waived module then fails
with fewer findings, or passes. Its ledger record must change in the same
change, or the waiver audit fails on the migrated tree.

This module holds the pure rules. A migration plan may carry one
``waiver_transition`` section with one operation per changed file:

``retire``
    The file passes after the migration. Its entry, which has an active record
    and no pending record, is removed.
``reduce``
    The file still fails, and every remaining finding is one that the owner's
    active record already covers. The plan carries both canonical outcomes.
    The base outcome must hash to the base active fingerprint, the post
    outcome to the new fingerprint, and the post findings must be a sub-multiset
    of the base findings, validator by validator. Owner, issue and expiry do
    not change.
``consume``
    The post fingerprint equals the pending record that the owner staged on
    the protected base. The entry becomes that pending record.

A section may also list ``importers``: operation paths of waived modules that
the migration does not change and that reach a changed file through their
imports. Their observed outcome can change because a load failure of an import
goes away. An importer takes ``retire``, ``reduce``, or ``consume`` of the exact
pending record that the owner staged on the protected base for the findings
that the load failure hid. An importer ``consume`` binds both outcomes, like
``reduce``: the post outcome hashes to the pending fingerprint, adds at least
one finding, and ``removed_findings`` lists exactly what disappeared
(:func:`finding_difference`). An importer without such a record that gains a
finding still refuses the plan. The plan proves the import closure from the base tree
(:func:`require_importers_reach_changed_files`), and the lane measures every
waived importer of the changed files, named or not
(:func:`waived_importers`).

Nothing here runs validation. The proof of ``reduce`` needs none: the base
fingerprint is the owner-approved record, the waiver audit observes the head
fingerprint on the change, and the subset relation between the two bound
outcomes is checked here. The ledger postimage is computed from the base
ledger bytes and the operations; it is never supplied.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from datetime import date
from typing import Final

from .checks import declare_check
from .validation_waivers import (
    DEFAULT_WAIVER_PATH,
    FINGERPRINT_RE,
    OUTCOME_SCHEMA,
    ValidationWaiverSet,
    WaiverEntry,
    WaiverTransitionError,
    load_validation_waivers_bytes,
)

_TRANSITION_WHY = (
    "A metadata-only migration changes the bytes of waived files, so their "
    "ledger records must change in the same change. The ledger is waiver "
    "authority: it may change only as the receipt's bound operations compute "
    "it from the protected base, never as supplied bytes."
)
_TRANSITION_FIX = (
    "Run the migration again from the protected base so that the tool writes "
    "the ledger, or remove every ledger edit that the receipt does not compute. "
    "Submit any other waiver change in a separate reviewed change."
)
GUARD_TRANSITION_CHECK = declare_check(
    "guard:waiver/migration-transition",
    title="A migration changes the waiver ledger only as its receipt computes",
    requires=(
        "At most one introduced migration receipt with a waiver transition, "
        "one that replays against the base, and a waiver ledger equal byte for "
        "byte to the protected-base ledger with its bound operations applied."
    ),
    why=_TRANSITION_WHY,
    fix=_TRANSITION_FIX,
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/cli.py:_guard_migration_waiver_transition_issues",
)
AUDIT_TRANSITION_CHECK = declare_check(
    "validation-waivers:migration-transition/ledger",
    title="The audited ledger is the one a changed migration receipt computes",
    requires=(
        "At most one changed migration receipt with a waiver transition, whose "
        "operations name only files it migrates in this change, and a head "
        "ledger equal byte for byte to the protected-base ledger with those "
        "operations applied."
    ),
    why=_TRANSITION_WHY,
    fix=_TRANSITION_FIX,
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/cli.py:_audit_migration_waiver_transition_issues",
)
LANE_MEASUREMENT_CHECK = declare_check(
    "migrate:waiver-transition/measurement",
    title="Each migrated file measures as the computed ledger records it",
    requires=(
        "On the installed tree, every migrated file with an active waiver "
        "fails with exactly that record's fingerprint, and every other "
        "migrated file passes."
    ),
    why=(
        "The lane keeps a transaction with a waiver transition only when the "
        "measured tree agrees with the ledger it installs; otherwise the "
        "waiver audit fails on the migrated tree, or a waiver covers a failure "
        "its owner did not approve."
    ),
    fix=(
        "Correct the plan's operation for the file: retire a waiver of a file "
        "that now passes, and state the observed fingerprint for a file that "
        "still fails. A file that gains a failure does not belong in the plan."
    ),
    cause="encoder_output",
    gate="manifest",
    site="axiom_encode/cli.py:_retired_source_metadata_waiver_measurement_issues",
)

IMPORTER_OUTCOME_CHECK = declare_check(
    "migrate:waiver-transition/importer-outcome",
    title="A waived importer of a migrated file keeps, reduces or ends its waiver",
    requires=(
        "On the installed tree, every waived module that the migration does not "
        "change and that reaches a changed file through its imports either "
        "fails with exactly the fingerprint of its record in the computed "
        "ledger, or passes and has no record there. The plan may change such a "
        "record only by retire, by reduce to a sub-multiset of the waived "
        "findings, or by consume of the exact pending record on the protected "
        "base."
    ),
    why=(
        "A migrated import can change what an unchanged importer reports. A "
        "finding with another text, or a finding that the load failure hid, is "
        "a failure that the waiver's owner did not approve; a transition may "
        "never add or widen a waiver unless the owner staged that exact outcome "
        "as a pending record on the protected base."
    ),
    fix=(
        "Name the importer in the plan with retire or reduce when its outcome "
        "only loses findings. When its findings change text or it gains a "
        "finding, take the cause out of the plan, land the change that removes "
        "it first, or have the owner stage the observed outcome as a pending "
        "record in a waiver-only change; the plan then consumes it."
    ),
    cause="encoder_output",
    gate="manifest",
    site="axiom_encode/cli.py:_retired_source_metadata_waiver_measurement_issues",
)

TRANSITION_SCHEMA: Final = "axiom-encode/migration-waiver-transition/v1"
OPERATION_RETIRE: Final = "retire"
OPERATION_REDUCE: Final = "reduce"
OPERATION_CONSUME: Final = "consume"
OPERATIONS: Final = (OPERATION_RETIRE, OPERATION_REDUCE, OPERATION_CONSUME)
MAX_OPERATIONS: Final = 512
_TRANSITION_KEYS: Final = frozenset({"schema", "base_ledger_sha256", "operations"})
IMPORTERS_KEY: Final = "importers"
_OPERATION_KEYS: Final = frozenset(
    {
        "path",
        "operation",
        "base_fingerprint",
        "post_fingerprint",
        "base_outcome",
        "post_outcome",
        "removed_findings",
    }
)
_SHA256_HEX: Final = re.compile(r"[0-9a-f]{64}")
_TOOLCHAIN_DIGEST: Final = re.compile(
    r'(?m)^validation_waiver_set_sha256 = "[0-9a-f]{64}"$'
)
_ENTRY_HEADER: Final = re.compile(r'^  "((?:[^"\\]|\\.)+)":[ \t]*(?:#.*)?$')
_STATE_HEADER: Final = re.compile(r"^    (active|pending):[ \t]*$")
_FIELD_LINE: Final = re.compile(r"^      [a-z]+: ")


@dataclass(frozen=True, slots=True)
class WaiverOperation:
    """One bound ledger operation of a migration."""

    path: str
    operation: str
    base_fingerprint: str
    post_fingerprint: str | None
    base_outcome: Mapping[str, object] | None
    post_outcome: Mapping[str, object] | None
    removed_findings: tuple[Mapping[str, str], ...]


@dataclass(frozen=True, slots=True)
class WaiverTransition:
    """The parsed ``waiver_transition`` section of a migration plan."""

    base_ledger_sha256: str
    operations: tuple[WaiverOperation, ...]
    #: Operation paths of waived modules that the migration does not change.
    importers: frozenset[str] = frozenset()

    @property
    def paths(self) -> frozenset[str]:
        return frozenset(operation.path for operation in self.operations)

    @property
    def changed_paths(self) -> frozenset[str]:
        """Operation paths of files that the migration itself changes."""

        return self.paths - self.importers


def canonical_outcome_bytes(outcome: Mapping[str, object]) -> bytes:
    """Return the fingerprint preimage of an already canonical outcome."""

    try:
        return (
            json.dumps(
                outcome,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise WaiverTransitionError(
            "a bound validation outcome is not finite JSON"
        ) from exc


def outcome_fingerprint(outcome: Mapping[str, object]) -> str:
    return "sha256:" + hashlib.sha256(canonical_outcome_bytes(outcome)).hexdigest()


def _validators(outcome: Mapping[str, object], *, label: str) -> dict[str, dict]:
    validate = outcome.get("validate")
    validators = validate.get("validators") if isinstance(validate, Mapping) else None
    if not isinstance(validators, Mapping):
        raise WaiverTransitionError(f"{label}: outcome has no validator results")
    result: dict[str, dict] = {}
    for name, value in validators.items():
        if (
            not isinstance(name, str)
            or not isinstance(value, Mapping)
            or set(value) != {"error", "issues"}
            or not isinstance(value["issues"], list)
            or not all(isinstance(issue, str) for issue in value["issues"])
            or not (value["error"] is None or isinstance(value["error"], str))
        ):
            raise WaiverTransitionError(f"{label}: outcome validator is malformed")
        result[name] = {"error": value["error"], "issues": list(value["issues"])}
    return result


def _companion(outcome: Mapping[str, object], *, label: str) -> dict[str, object]:
    companion = outcome.get("companion")
    if (
        not isinstance(companion, Mapping)
        or not isinstance(companion.get("failures"), list)
        or not isinstance(companion.get("passed"), bool)
        or not isinstance(companion.get("present"), bool)
    ):
        raise WaiverTransitionError(f"{label}: outcome companion result is malformed")
    failures = []
    for failure in companion["failures"]:
        if not isinstance(failure, Mapping):
            raise WaiverTransitionError(f"{label}: companion failure is malformed")
        failures.append(
            json.dumps(
                failure, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        )
    return {
        "passed": companion["passed"],
        "present": companion["present"],
        "path": companion.get("path"),
        "cases": companion.get("cases"),
        "failures": failures,
    }


def _outcome_fails(outcome: Mapping[str, object], *, label: str) -> bool:
    validate = outcome.get("validate")
    if not isinstance(validate, Mapping) or not isinstance(
        validate.get("passed"), bool
    ):
        raise WaiverTransitionError(f"{label}: outcome validate result is malformed")
    companion = _companion(outcome, label=label)
    return bool(
        not validate["passed"]
        or _validators(outcome, label=label)
        or companion["failures"]
        or (companion["present"] and not companion["passed"])
    )


def _require_producer_shape(outcome: Mapping[str, object], *, label: str) -> None:
    """Refuse an outcome that ``validation-waivers fingerprint`` cannot emit.

    The subset proof reads an outcome as the measured result of one module. A
    hand-made outcome can hold a failure that has no finding to compare: a
    validator that fails with no error and no issue, a companion that does not
    pass and lists no failure, or a failed validation with no failing
    validator. The producer emits none of these, so each is refused here
    instead of being read as "no finding".
    """

    validate = outcome.get("validate")
    if not isinstance(validate, Mapping) or not isinstance(
        validate.get("passed"), bool
    ):
        raise WaiverTransitionError(f"{label}: outcome validate result is malformed")
    validators = _validators(outcome, label=label)
    if validate["passed"] is bool(validators):
        raise WaiverTransitionError(
            f"{label}: outcome validate result disagrees with its validators "
            "(a failed validation names each failing validator, and a passed "
            "one names none)"
        )
    for name, result in sorted(validators.items()):
        if result["error"] is None and not result["issues"]:
            raise WaiverTransitionError(
                f"{label}: validator `{name}` fails with no error and no finding"
            )
    companion = _companion(outcome, label=label)
    cases = companion["cases"]
    if isinstance(cases, bool) or not isinstance(cases, int) or cases < 0:
        raise WaiverTransitionError(
            f"{label}: companion cases must be a non-negative integer"
        )
    if companion["present"]:
        if companion["passed"] is bool(companion["failures"]):
            raise WaiverTransitionError(
                f"{label}: the companion result disagrees with its failures (a "
                "companion that does not pass lists each failure, and one that "
                "passes lists none)"
            )
    elif not companion["passed"] or companion["failures"] or cases:
        raise WaiverTransitionError(
            f"{label}: an absent companion has a result (it passes with no case "
            "and no failure)"
        )


def removed_findings(
    base_outcome: Mapping[str, object],
    post_outcome: Mapping[str, object],
    *,
    path: str,
) -> tuple[Mapping[str, str], ...]:
    """Prove that the post outcome adds no finding; return what disappeared.

    Raise unless every post finding is a base finding of the same validator,
    counted with multiplicity, and every post companion failure is a base
    companion failure. A validator that did not fail on the base must not fail
    on the post side. A validator error counts as a finding on both sides: a
    post error that is not one of the post validator's own listed findings is
    refused (the validator did not measure), and a base error that is no
    listed finding and is gone is returned as a removed finding. A companion that passed must still pass, its file must
    be the same file, and it must not run fewer cases. Both outcomes must have
    a shape that the producer can emit (``_require_producer_shape``).
    """

    for label, outcome in (("base", base_outcome), ("post", post_outcome)):
        if outcome.get("schema") != OUTCOME_SCHEMA or set(outcome) != {
            "schema",
            "validate",
            "companion",
        }:
            raise WaiverTransitionError(
                f"{path}: {label} outcome is not a {OUTCOME_SCHEMA} outcome"
            )
    _require_producer_shape(base_outcome, label=f"{path} base")
    _require_producer_shape(post_outcome, label=f"{path} post")
    base_validators = _validators(base_outcome, label=f"{path} base")
    post_validators = _validators(post_outcome, label=f"{path} post")
    removed: list[dict[str, str]] = []
    for name in sorted(set(post_validators) - set(base_validators)):
        raise WaiverTransitionError(
            f"{path}: validator `{name}` fails after the migration and did not "
            "fail on the protected base; this is a new finding"
        )
    for name in sorted(base_validators):
        base_result = base_validators[name]
        post_result = post_validators.get(name)
        if post_result is not None and post_result["error"] not in (
            None,
            *post_result["issues"],
        ):
            # The measured outcome of a failing validator names one of its own
            # findings as the error. An error that is no listed finding means
            # the validator did not give its findings: nothing was measured.
            raise WaiverTransitionError(
                f"{path}: validator `{name}` reports an error after the "
                "migration that is not one of its listed findings; an errored "
                "validator is not a measured subset: "
                f"{post_result['error'][:400]}"
            )
        base_issues = Counter(base_result["issues"])
        if base_result["error"] is not None and not base_issues[base_result["error"]]:
            # An error of the base that is no listed finding is a finding.
            base_issues[base_result["error"]] += 1
        post_issues = Counter(post_result["issues"]) if post_result else Counter()
        new = post_issues - base_issues
        if new:
            first = sorted(new)[0]
            raise WaiverTransitionError(
                f"{path}: validator `{name}` reports a finding after the migration "
                f"that the active waiver does not cover: {first[:400]}"
            )
        for text, count in sorted((base_issues - post_issues).items()):
            removed.extend({"validator": name, "finding": text} for _ in range(count))
    base_companion = _companion(base_outcome, label=f"{path} base")
    post_companion = _companion(post_outcome, label=f"{path} post")
    if base_companion["passed"] and not post_companion["passed"]:
        raise WaiverTransitionError(
            f"{path}: the companion passed on the protected base and does not "
            "pass after the migration"
        )
    new_failures = Counter(post_companion["failures"]) - Counter(
        base_companion["failures"]
    )
    if new_failures:
        raise WaiverTransitionError(
            f"{path}: a companion test fails after the migration that did not "
            "fail on the protected base"
        )
    if (
        base_companion["path"] is not None
        and post_companion["path"] != base_companion["path"]
    ):
        raise WaiverTransitionError(f"{path}: the companion file changed")
    if post_companion["cases"] < base_companion["cases"]:
        raise WaiverTransitionError(
            f"{path}: the companion ran {base_companion['cases']} case(s) on the "
            f"protected base and {post_companion['cases']} after the migration; "
            "a case that no longer runs is not a removed finding"
        )
    for text, count in sorted(
        (
            Counter(base_companion["failures"]) - Counter(post_companion["failures"])
        ).items()
    ):
        removed.extend(
            {"validator": "companion", "finding": text} for _ in range(count)
        )
    return tuple(removed)


def finding_difference(
    base_outcome: Mapping[str, object],
    post_outcome: Mapping[str, object],
    *,
    path: str,
) -> tuple[tuple[Mapping[str, str], ...], tuple[Mapping[str, str], ...]]:
    """Return ``(added, removed)`` findings between two producer outcomes.

    Findings are counted with multiplicity, validator by validator, and the
    companion failures as the validator ``companion``. A validator error that
    is not one of its listed findings counts as a finding on either side. On
    the post side that is an added finding here, where
    :func:`removed_findings` refuses it: a reduce may add nothing, and an
    importer consume binds the owner's exact outcome, error included. Both
    outcomes must have a shape that the producer can emit.
    """

    for label, outcome in (("base", base_outcome), ("post", post_outcome)):
        if outcome.get("schema") != OUTCOME_SCHEMA or set(outcome) != {
            "schema",
            "validate",
            "companion",
        }:
            raise WaiverTransitionError(
                f"{path}: {label} outcome is not a {OUTCOME_SCHEMA} outcome"
            )
    _require_producer_shape(base_outcome, label=f"{path} base")
    _require_producer_shape(post_outcome, label=f"{path} post")

    def counted(outcome: Mapping[str, object], label: str) -> dict[str, Counter]:
        result: dict[str, Counter] = {}
        for name, validator in _validators(outcome, label=label).items():
            issues = Counter(validator["issues"])
            if validator["error"] is not None and not issues[validator["error"]]:
                issues[validator["error"]] += 1
            result[name] = issues
        result["companion"] = Counter(_companion(outcome, label=label)["failures"])
        return result

    base = counted(base_outcome, f"{path} base")
    post = counted(post_outcome, f"{path} post")
    added: list[dict[str, str]] = []
    removed: list[dict[str, str]] = []
    for name in sorted(set(base) | set(post)):
        before, after = base.get(name, Counter()), post.get(name, Counter())
        for text, count in sorted((after - before).items()):
            added.extend({"validator": name, "finding": text} for _ in range(count))
        for text, count in sorted((before - after).items()):
            removed.extend({"validator": name, "finding": text} for _ in range(count))
    return tuple(added), tuple(removed)


def _fingerprint(value: object, *, label: str) -> str:
    if not isinstance(value, str) or FINGERPRINT_RE.fullmatch(value) is None:
        raise WaiverTransitionError(f"{label} must be a sha256 fingerprint")
    return value


def _importer_consume(
    raw: Mapping[str, object],
    *,
    label: str,
    declared_removed: tuple[Mapping[str, str], ...],
) -> WaiverOperation:
    """Prove the bound outcomes of an importer that consumes a pending record.

    The importer's bytes do not change; a load failure of an import goes away
    and findings that it hid become visible. The plan binds both outcomes: the
    base outcome hashes to the active fingerprint, the post outcome hashes to
    the post fingerprint, which :func:`transitioned_waiver_set` requires to be
    the exact protected-base pending record. The post outcome must fail, must
    add at least one finding (an outcome that only loses findings is a
    ``reduce``), and ``removed_findings`` must list exactly what disappeared.
    """

    path = str(raw["path"])
    base_fingerprint = str(raw["base_fingerprint"])
    base_outcome = raw["base_outcome"]
    post_outcome = raw["post_outcome"]
    if not isinstance(base_outcome, Mapping) or not isinstance(post_outcome, Mapping):
        raise WaiverTransitionError(
            f"{label}: an importer consume needs the base outcome and the post outcome"
        )
    post_fingerprint = _fingerprint(
        raw["post_fingerprint"], label=f"{label} post_fingerprint"
    )
    if outcome_fingerprint(base_outcome) != base_fingerprint:
        raise WaiverTransitionError(
            f"{path}: the bound base outcome does not hash to the base fingerprint"
        )
    if outcome_fingerprint(post_outcome) != post_fingerprint:
        raise WaiverTransitionError(
            f"{path}: the bound post outcome does not hash to the post fingerprint"
        )
    if not _outcome_fails(post_outcome, label=f"{path} post"):
        raise WaiverTransitionError(
            f"{path}: the post outcome passes; the operation must be retire"
        )
    added, removed = finding_difference(base_outcome, post_outcome, path=path)
    if not added:
        raise WaiverTransitionError(
            f"{path}: an importer consume adds no finding; an outcome that only "
            "loses findings is a reduce"
        )
    if declared_removed != tuple(dict(item) for item in removed):
        raise WaiverTransitionError(
            f"{path}: removed_findings does not equal the difference of the "
            "bound outcomes"
        )
    return WaiverOperation(
        path,
        OPERATION_CONSUME,
        base_fingerprint,
        post_fingerprint,
        dict(base_outcome),
        dict(post_outcome),
        declared_removed,
    )


def load_waiver_transition(payload: object) -> WaiverTransition:
    """Parse the exact ``waiver_transition`` schema and prove each operation.

    The proofs that need only the section itself run here: outcome hashes and
    the subset relation of ``reduce``. The comparison with the protected-base
    ledger runs in :func:`transitioned_waiver_set`.
    """

    if not isinstance(payload, Mapping) or set(payload) - {IMPORTERS_KEY} != set(
        _TRANSITION_KEYS
    ):
        raise WaiverTransitionError(
            "waiver_transition must contain exactly schema, base_ledger_sha256, "
            "operations, and optionally importers"
        )
    if payload["schema"] != TRANSITION_SCHEMA:
        raise WaiverTransitionError("waiver_transition schema is unsupported")
    base_sha256 = payload["base_ledger_sha256"]
    if not isinstance(base_sha256, str) or _SHA256_HEX.fullmatch(base_sha256) is None:
        raise WaiverTransitionError(
            "waiver_transition base_ledger_sha256 must be a sha256 hex digest"
        )
    raw_operations = payload["operations"]
    if (
        not isinstance(raw_operations, list)
        or not 1 <= len(raw_operations) <= MAX_OPERATIONS
    ):
        raise WaiverTransitionError(
            f"waiver_transition operations must contain 1 to {MAX_OPERATIONS} items"
        )
    importers: frozenset[str] = frozenset()
    if IMPORTERS_KEY in payload:
        raw_importers = payload[IMPORTERS_KEY]
        if (
            not isinstance(raw_importers, list)
            or not raw_importers
            or not all(isinstance(item, str) for item in raw_importers)
            or raw_importers != sorted(set(raw_importers))
        ):
            raise WaiverTransitionError(
                "waiver_transition importers must be a non-empty list of paths, "
                "sorted without duplicates"
            )
        importers = frozenset(raw_importers)
    operations: list[WaiverOperation] = []
    for index, raw in enumerate(raw_operations):
        label = f"waiver_transition operations[{index}]"
        if not isinstance(raw, Mapping) or set(raw) != _OPERATION_KEYS:
            raise WaiverTransitionError(
                f"{label} must contain exactly " + ", ".join(sorted(_OPERATION_KEYS))
            )
        path = raw["path"]
        if not isinstance(path, str) or not path or path != path.strip():
            raise WaiverTransitionError(f"{label} path is malformed")
        kind = raw["operation"]
        if kind not in OPERATIONS:
            raise WaiverTransitionError(
                f"{label} operation must be one of " + ", ".join(OPERATIONS)
            )
        base_fingerprint = _fingerprint(
            raw["base_fingerprint"], label=f"{label} base_fingerprint"
        )
        raw_removed = raw["removed_findings"]
        if not isinstance(raw_removed, list) or not all(
            isinstance(item, Mapping)
            and set(item) == {"validator", "finding"}
            and all(isinstance(value, str) for value in item.values())
            for item in raw_removed
        ):
            raise WaiverTransitionError(f"{label} removed_findings is malformed")
        declared_removed = tuple(dict(item) for item in raw_removed)
        if kind == OPERATION_REDUCE:
            base_outcome = raw["base_outcome"]
            post_outcome = raw["post_outcome"]
            if not isinstance(base_outcome, Mapping) or not isinstance(
                post_outcome, Mapping
            ):
                raise WaiverTransitionError(
                    f"{label}: reduce needs the base outcome and the post outcome"
                )
            post_fingerprint = _fingerprint(
                raw["post_fingerprint"], label=f"{label} post_fingerprint"
            )
            if outcome_fingerprint(base_outcome) != base_fingerprint:
                raise WaiverTransitionError(
                    f"{path}: the bound base outcome does not hash to the base "
                    "fingerprint"
                )
            if outcome_fingerprint(post_outcome) != post_fingerprint:
                raise WaiverTransitionError(
                    f"{path}: the bound post outcome does not hash to the post "
                    "fingerprint"
                )
            if post_fingerprint == base_fingerprint:
                raise WaiverTransitionError(
                    f"{path}: reduce does not change the fingerprint"
                )
            if not _outcome_fails(post_outcome, label=f"{path} post"):
                raise WaiverTransitionError(
                    f"{path}: the post outcome passes; the operation must be retire"
                )
            computed = removed_findings(base_outcome, post_outcome, path=path)
            if not computed:
                raise WaiverTransitionError(
                    f"{path}: reduce removes no finding and still changes the "
                    "fingerprint"
                )
            if declared_removed != tuple(dict(item) for item in computed):
                raise WaiverTransitionError(
                    f"{path}: removed_findings does not equal the difference of the "
                    "bound outcomes"
                )
            operations.append(
                WaiverOperation(
                    path,
                    kind,
                    base_fingerprint,
                    post_fingerprint,
                    dict(base_outcome),
                    dict(post_outcome),
                    declared_removed,
                )
            )
            continue
        if kind == OPERATION_CONSUME and path in importers:
            operations.append(
                _importer_consume(raw, label=label, declared_removed=declared_removed)
            )
            continue
        if raw["base_outcome"] is not None or raw["post_outcome"] is not None:
            raise WaiverTransitionError(
                f"{label}: only reduce and an importer consume bind outcomes"
            )
        if declared_removed:
            raise WaiverTransitionError(
                f"{label}: only reduce and an importer consume list removed findings"
            )
        if kind == OPERATION_RETIRE:
            if raw["post_fingerprint"] is not None:
                raise WaiverTransitionError(f"{label}: retire has no post fingerprint")
            post_fingerprint = None
        else:
            post_fingerprint = _fingerprint(
                raw["post_fingerprint"], label=f"{label} post_fingerprint"
            )
        operations.append(
            WaiverOperation(
                path, kind, base_fingerprint, post_fingerprint, None, None, ()
            )
        )
    paths = [operation.path for operation in operations]
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        raise WaiverTransitionError(
            "waiver_transition operations must be sorted by path without duplicates"
        )
    if importers:
        unnamed = sorted(importers - set(paths))
        if unnamed:
            raise WaiverTransitionError(
                "waiver_transition importers must each have an operation: "
                + ", ".join(unnamed)
            )
    return WaiverTransition(base_sha256, tuple(operations), importers)


def _import_closures(
    base_files: Mapping[str, bytes], starts: Collection[str]
) -> dict[str, set[str]]:
    """The modules each start reaches through top-level imports, as the engines read them."""

    from .reviewed_replacement_pin_cascade import (
        PinCascadeError,
        _Tree,
        import_closure,
    )

    tree = _Tree(base_files)
    closures: dict[str, set[str]] = {}
    for start in starts:
        if start not in tree.files:
            closures[start] = set()
            continue
        try:
            closures[start] = import_closure(tree, start)
        except PinCascadeError:
            # The start, or a module it reaches, cannot be read (a waived
            # module may be one that does not parse). Its imports cannot be
            # followed, so everything in the tree counts as reached, as for a
            # malformed ``imports`` list. The module is then measured for
            # every plan; one unreadable module refuses no plan by itself.
            closures[start] = set(tree.files)
    return closures


def require_importers_reach_changed_files(
    transition: WaiverTransition,
    *,
    base_files: Mapping[str, bytes],
    changed_paths: Collection[str],
) -> None:
    """Prove each named importer from the base tree, or refuse the plan.

    An importer is a module of the base tree that the migration does not
    change and whose import closure holds a file that the migration changes.
    The plan only names it; the closure is read from the base bytes here, in
    the lane and again in every replay of the receipt.
    """

    changed = set(changed_paths)
    both = sorted(transition.importers & changed)
    if both:
        raise WaiverTransitionError(
            "waiver_transition lists a file that the migration changes as an "
            "importer: " + ", ".join(both)
        )
    closures = _import_closures(base_files, transition.importers)
    for path in sorted(transition.importers):
        if path not in base_files:
            raise WaiverTransitionError(
                f"{path}: the importer is not a module of the base tree"
            )
        if not closures[path] & changed:
            raise WaiverTransitionError(
                f"{path}: the importer does not reach a file that the migration "
                "changes through its imports"
            )


def waived_importers(
    waivers: ValidationWaiverSet,
    *,
    base_files: Mapping[str, bytes],
    changed_paths: Collection[str],
) -> tuple[str, ...]:
    """Every waived module of the base tree that reaches a changed file.

    These are the modules whose observed outcome a metadata-only migration can
    change without a change of their bytes. The lane measures all of them.
    """

    changed = set(changed_paths)
    candidates = [
        path
        for path, entry in sorted(waivers.entries.items())
        if path not in changed and entry.active is not None
    ]
    closures = _import_closures(base_files, candidates)
    return tuple(path for path in candidates if closures[path] & changed)


def transitioned_waiver_set(
    base: ValidationWaiverSet,
    transition: WaiverTransition,
    *,
    today: date | None = None,
) -> ValidationWaiverSet:
    """Apply the operations to the protected-base set, or refuse the plan."""

    current_date = today or date.today()
    entries = dict(base.entries)
    for operation in transition.operations:
        path = operation.path
        entry = entries.get(path)
        if entry is None:
            raise WaiverTransitionError(
                f"{path}: the protected base has no waiver entry for this operation"
            )
        if operation.operation == OPERATION_CONSUME:
            if entry.pending is None:
                raise WaiverTransitionError(
                    f"{path}: consume needs a pending record on the protected base"
                )
            if entry.pending.fingerprint != operation.post_fingerprint:
                raise WaiverTransitionError(
                    f"{path}: the post fingerprint differs from the protected "
                    "base's pending record"
                )
            if entry.pending.expiry_date <= current_date:
                raise WaiverTransitionError(
                    f"{path}: protected-base pending approval expired on "
                    f"{entry.pending.expires}"
                )
            if (
                entry.active is not None
                and entry.active.fingerprint != operation.base_fingerprint
            ):
                raise WaiverTransitionError(
                    f"{path}: the base fingerprint differs from the protected "
                    "base's active record"
                )
            if entry.active is None and (
                operation.base_fingerprint != entry.pending.fingerprint
            ):
                raise WaiverTransitionError(
                    f"{path}: a pending-only entry binds its pending fingerprint "
                    "as the base fingerprint"
                )
            entries[path] = WaiverEntry(path=path, active=entry.pending)
            continue
        if (
            entry.active is None
            or entry.active.fingerprint != operation.base_fingerprint
        ):
            raise WaiverTransitionError(
                f"{path}: the base fingerprint differs from the protected base's "
                "active record"
            )
        if operation.operation == OPERATION_RETIRE:
            if entry.pending is not None:
                raise WaiverTransitionError(
                    f"{path}: retire can remove only an entry that has an active "
                    "record and no pending record"
                )
            del entries[path]
            continue
        assert operation.post_fingerprint is not None
        entries[path] = WaiverEntry(
            path=path,
            active=replace(entry.active, fingerprint=operation.post_fingerprint),
            pending=entry.pending,
        )
    return ValidationWaiverSet(entries=entries)


def _entry_blocks(lines: list[str]) -> dict[str, tuple[int, int]]:
    blocks: dict[str, tuple[int, int]] = {}
    current: tuple[str, int] | None = None
    for index, line in enumerate(lines):
        body = line.rstrip("\n")
        header = _ENTRY_HEADER.match(body)
        ends = header is not None or (
            body.strip() != "" and not body.startswith("    ")
        )
        if current is not None and ends:
            blocks[current[0]] = (current[1], index)
            current = None
        if header is not None:
            key = json.loads('"' + header.group(1) + '"')
            if key in blocks:
                raise WaiverTransitionError(f"{key}: duplicated ledger entry")
            current = (key, index)
    if current is not None:
        blocks[current[0]] = (current[1], len(lines))
    # A block ends at its last record line. A blank line or a comment after it
    # (also an indented one) is not part of the entry: an operation on the
    # entry must leave it as it is.
    for key, (start, end) in blocks.items():
        while end > start + 1 and (
            lines[end - 1].strip() == "" or lines[end - 1].lstrip().startswith("#")
        ):
            end -= 1
        blocks[key] = (start, end)
    return blocks


def _state_span(lines: list[str], start: int, end: int, state: str) -> tuple[int, int]:
    found = [
        index
        for index in range(start + 1, end)
        if (match := _STATE_HEADER.match(lines[index].rstrip("\n")))
        and match.group(1) == state
    ]
    if len(found) != 1:
        raise WaiverTransitionError(f"ledger entry has no single `{state}` record")
    stop = found[0] + 1
    while stop < end and _FIELD_LINE.match(lines[stop]):
        stop += 1
    return found[0], stop


def waiver_ledger_postimage(
    base_raw: bytes,
    transition: WaiverTransition,
    *,
    today: date | None = None,
    source: str = DEFAULT_WAIVER_PATH,
) -> bytes:
    """Compute the exact ledger bytes after the migration.

    Only the lines of the named entries change. The result is parsed again and
    must equal the base set with the operations applied.
    """

    if hashlib.sha256(base_raw).hexdigest() != transition.base_ledger_sha256:
        raise WaiverTransitionError(
            "waiver_transition base_ledger_sha256 differs from the protected-base "
            "ledger"
        )
    base = load_validation_waivers_bytes(
        base_raw, source=source, allow_expired=True, require_paths=False
    )
    expected = transitioned_waiver_set(base, transition, today=today)
    try:
        lines = base_raw.decode("utf-8").splitlines(keepends=True)
    except UnicodeError as exc:
        raise WaiverTransitionError("the ledger is not UTF-8") from exc
    blocks = _entry_blocks(lines)
    edits: list[tuple[int, int, list[str]]] = []
    for operation in transition.operations:
        if operation.path not in blocks:
            raise WaiverTransitionError(
                f"{operation.path}: the ledger entry is not in the canonical block form"
            )
        start, end = blocks[operation.path]
        block = lines[start:end]
        if operation.operation == OPERATION_RETIRE:
            edits.append((start, end, []))
        elif operation.operation == OPERATION_REDUCE:
            active_start, active_end = _state_span(lines, start, end, "active")
            old = f'      fingerprint: "{operation.base_fingerprint}"'
            hits = [
                index
                for index in range(active_start + 1, active_end)
                if lines[index].rstrip("\n") == old
            ]
            if len(hits) != 1:
                raise WaiverTransitionError(
                    f"{operation.path}: the active fingerprint line is not canonical"
                )
            new_block = list(block)
            new_block[hits[0] - start] = lines[hits[0]].replace(
                operation.base_fingerprint, str(operation.post_fingerprint)
            )
            edits.append((start, end, new_block))
        else:
            pending_start, pending_end = _state_span(lines, start, end, "pending")
            kept = [lines[start]]
            kept.append(lines[pending_start].replace("pending:", "active:", 1))
            kept.extend(lines[pending_start + 1 : pending_end])
            edits.append((start, end, kept))
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = replacement
    raw = "".join(lines).encode("utf-8")
    try:
        actual = load_validation_waivers_bytes(
            raw, source=source, allow_expired=True, require_paths=False
        )
    except Exception as exc:
        raise WaiverTransitionError(
            f"the computed ledger postimage is not a valid ledger: {exc}"
        ) from exc
    if dict(actual.entries) != dict(expected.entries):
        raise WaiverTransitionError(
            "the computed ledger postimage differs from the applied operations"
        )
    return raw


def toolchain_postimage(base_toolchain_raw: bytes, ledger_postimage: bytes) -> bytes:
    """Return the toolchain bytes with the one waiver-set digest line updated."""

    try:
        text = base_toolchain_raw.decode("utf-8")
    except UnicodeError as exc:
        raise WaiverTransitionError("the toolchain file is not UTF-8") from exc
    digest = hashlib.sha256(ledger_postimage).hexdigest()
    rewritten, count = _TOOLCHAIN_DIGEST.subn(
        f'validation_waiver_set_sha256 = "{digest}"', text
    )
    if count != 1:
        raise WaiverTransitionError(
            "the toolchain waiver binding is not one canonical entry"
        )
    return rewritten.encode("utf-8")


def _measured_outcomes(
    path: str,
    base_results: Mapping[str, Mapping[str, object]],
    post: Mapping[str, object],
    base_fingerprint: str,
) -> tuple[dict[str, object], dict[str, object]]:
    measured_base = base_results.get(path)
    if measured_base is None:
        raise WaiverTransitionError(f"{path}: no base measurement")
    if measured_base.get("fingerprint") != base_fingerprint:
        raise WaiverTransitionError(
            f"{path}: the measured base outcome does not hash to the "
            "active fingerprint; restate the ledger for this verifier first"
        )
    base_outcome = measured_base.get("outcome")
    post_outcome = post.get("outcome")
    if not isinstance(base_outcome, Mapping) or not isinstance(post_outcome, Mapping):
        raise WaiverTransitionError(f"{path}: a measurement has no outcome")
    return dict(base_outcome), dict(post_outcome)


def _importer_consume_outcomes(
    path: str,
    base_results: Mapping[str, Mapping[str, object]],
    post: Mapping[str, object],
    base_fingerprint: str,
) -> tuple[dict[str, object], dict[str, object], tuple[Mapping[str, str], ...]] | None:
    """The bound outcomes and removals of an importer consume, or ``None``.

    ``None`` when the importer adds no finding: that outcome is a reduce.
    """

    base_outcome, post_outcome = _measured_outcomes(
        path, base_results, post, base_fingerprint
    )
    added, removed = finding_difference(base_outcome, post_outcome, path=path)
    if not added:
        return None
    return base_outcome, post_outcome, removed


def build_waiver_transition(
    base_ledger_raw: bytes,
    *,
    base_results: Mapping[str, Mapping[str, object]],
    post_results: Mapping[str, Mapping[str, object]],
    importers: Collection[str] = (),
    today: date | None = None,
) -> dict[str, object] | None:
    """Build the plan section from measured results, or refuse.

    ``base_results`` and ``post_results`` map a module path to one module
    record of ``validation-waivers fingerprint --json`` (``passed``,
    ``fingerprint``, ``outcome``), measured on the protected base and on the
    migrated tree. A file without a ledger entry must pass after the migration.

    ``importers`` names the measured paths that the migration does not change
    (see :func:`waived_importers`). One whose outcome is not the base outcome,
    a pass, its exact protected-base pending record, or a sub-multiset of the
    waived findings refuses the plan.
    """

    importer_paths = frozenset(importers)
    unmeasured = sorted(importer_paths - set(post_results))
    if unmeasured:
        raise WaiverTransitionError(
            "importers have no measurement: " + ", ".join(unmeasured)
        )

    base = load_validation_waivers_bytes(
        base_ledger_raw, allow_expired=True, require_paths=False
    )
    operations: list[dict[str, object]] = []
    for path in sorted(post_results):
        post = post_results[path]
        entry = base.entries.get(path)
        if entry is None:
            if post.get("passed") is not True:
                raise WaiverTransitionError(
                    f"{path}: the file fails after the migration and has no waiver"
                )
            continue
        if entry.active is None:
            raise WaiverTransitionError(
                f"{path}: a pending-only entry cannot be transitioned here"
            )
        base_fingerprint = entry.active.fingerprint
        record: dict[str, object] = {
            "path": path,
            "base_fingerprint": base_fingerprint,
            "post_fingerprint": None,
            "base_outcome": None,
            "post_outcome": None,
            "removed_findings": [],
        }
        if post.get("passed") is True:
            record["operation"] = OPERATION_RETIRE
        elif post.get("fingerprint") == base_fingerprint:
            continue
        elif (
            path not in importer_paths
            and entry.pending is not None
            and post.get("fingerprint") == entry.pending.fingerprint
        ):
            record.update(
                operation=OPERATION_CONSUME, post_fingerprint=post["fingerprint"]
            )
        elif (
            path in importer_paths
            and entry.pending is not None
            and post.get("fingerprint") == entry.pending.fingerprint
            and (
                consumed := _importer_consume_outcomes(
                    path, base_results, post, base_fingerprint
                )
            )
            is not None
        ):
            # An importer consumes the owner's pending record only for findings
            # that it adds; an outcome that only loses findings is a reduce.
            base_outcome, post_outcome, removed = consumed
            record.update(
                operation=OPERATION_CONSUME,
                post_fingerprint=post["fingerprint"],
                base_outcome=base_outcome,
                post_outcome=post_outcome,
                removed_findings=[dict(item) for item in removed],
            )
        else:
            base_outcome, post_outcome = _measured_outcomes(
                path, base_results, post, base_fingerprint
            )
            record.update(
                operation=OPERATION_REDUCE,
                post_fingerprint=post.get("fingerprint"),
                base_outcome=dict(base_outcome),
                post_outcome=dict(post_outcome),
                removed_findings=[
                    dict(item)
                    for item in removed_findings(base_outcome, post_outcome, path=path)
                ],
            )
        operations.append(record)
    if not operations:
        return None
    section: dict[str, object] = {
        "schema": TRANSITION_SCHEMA,
        "base_ledger_sha256": hashlib.sha256(base_ledger_raw).hexdigest(),
        "operations": operations,
    }
    named = sorted(
        str(record["path"]) for record in operations if record["path"] in importer_paths
    )
    if named:
        section[IMPORTERS_KEY] = named
    # Prove the section and the ledger edit before a plan carries it.
    waiver_ledger_postimage(
        base_ledger_raw, load_waiver_transition(section), today=today
    )
    return section
