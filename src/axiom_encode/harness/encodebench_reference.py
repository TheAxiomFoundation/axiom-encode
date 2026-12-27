"""EncodeBench reference set: one comparable row per installed encoder runtime.

The reference set (``benchmarks/encodebench_reference_v1.expect.yaml``) is a
frozen list of source units with frozen pins (corpus commit, policy tree,
rules engine, runner, mode, attempt budget) and a recorded expectation per
unit. Every installed runtime runs the same units once under the same pins
(``scripts/encodebench_reference/run_reference.py``). This module turns one
such run, or the stored queue attempts of a runtime that match the pins, into
one row:

* attempts, gate passes, substantive gate passes (a module with a program
  rule, not only staff duties or a worked example), reviewer yes;
* audit findings on gate passes: an expected value, comparator, condition or
  effective date that the module lacks, or a number it must not invent;
* wrong passes (a gate pass with an audit finding, or a control unit encoded
  as a rule) and controls refused or classified correctly;
* per unit, ``correct``: a computed unit passed the gate with a substantive
  module and no audit finding; a control unit has no substantive pass;
* per unit, ``correct_v2``: ``correct``, and no start finding
  (``encodebench_starts``), when the reference states its starts;
* a paired comparison with the previous row of the ledger (exact McNemar per
  unit on gate pass and on ``correct``, over the units measured in both).

The audit is structural: it reads the RuleSpec module (rule formulas,
parameter values, effective dates, rule and input names) and never runs it.
It cannot prove a module right; it catches a module that lacks an expected
value, comparator or condition, such as one left-out bullet of a list.

Rows go to a JSON-lines ledger (one row per runtime version and origin) and,
for a complete run, to an ``encodebench.org/run/v1`` suite-run file with a
``reference`` block. A row from stored attempts is marked ``origin:
"stored"``; it is never presented as a rerun.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

from axiom_encode.failure_classes import PRE_ENCODE_BLOCKED_STATUS
from axiom_encode.harness.encodebench_encoder_track import LOCAL_UNSIGNED_EVIDENCE
from axiom_encode.harness.encodebench_facts import (
    QUEUE_ATTEMPT_SCHEMA,
    QUEUE_OUTCOME_CLASSES,
    eval_result_fact,
    queue_fact,
    queue_outcome_class,
)
from axiom_encode.harness.encodebench_local_ab import (
    LOCAL_ATTEMPT_SCHEMA,
    local_record_as_eval_result,
    read_local_run,
    read_suite_manifest,
    validate_local_attempt,
)
from axiom_encode.harness.encodebench_starts import (
    NO_RELEASE,
    BoundRelease,
    StartAudit,
    StartExpectation,
    StartsError,
    audit_starts,
    basis_code,
    default_starts,
    expected_dates,
    is_calendar_date,
    load_starts,
    parse_starts,
)
from axiom_encode.harness.encodebench_stats import mcnemar_exact_p
from axiom_encode.harness.encodebench_tags import compute_tags
from axiom_encode.harness.eval_board import result_gate_pass
from axiom_encode.harness.pre_encode_gate import CHECK_CONTEXT_INCOMPLETE

REFERENCE_SCHEMA = "axiom-encode/encodebench-reference/v1"
#: The panels beside the core (docs/encodebench-reference-v2.md).
REFERENCE_SCHEMA_V2 = "axiom-encode/encodebench-reference/v2"
ROW_SCHEMA = "axiom-encode/encodebench-reference-row/v1"
SITE_RUN_SCHEMA = "encodebench.org/run/v1"

UNIT_KINDS = (
    "computed_rule",
    "parameter_table",
    "count_threshold",
    "duty_control",
    "example_control",
)
CONTROL_KINDS = frozenset({"duty_control", "example_control"})
DIFFICULTIES = ("passes", "known_cause", "settled")
CAUSES = ("ancestor_import", "count_condition", "numeric_recall", "tests_obligation")
PROGRAMS = ("snap", "ssi", "tanf", "medicaid")
SOURCE_GROUPS = (
    "federal_regulation",
    "federal_statute",
    "federal_guidance",
    "state_manual",
)
#: Values that only a v2 file can use.
PROGRAMS_V2 = (*PROGRAMS, "chip", "ui")
SOURCE_GROUPS_V2 = (*SOURCE_GROUPS, "state_statute", "state_regulation")
#: ``core`` is the v1 file. Each other panel is a v2 file of its own.
CORE_PANEL = "core"
PANELS_V2 = ("cells", "known_bad", "gold")
COMPARATORS = ("<", "<=", ">", ">=", "==", "min", "max")
#: ``run``: run_reference.py on an installed runtime. ``stored``: queue attempts
#: at the pins. ``kit``: one run of one arm of a local A/B kit at the pins.
ORIGINS = ("run", "stored", "kit")
SUBSTANTIVE_CLASSES = frozenset({"substantive", "mixed"})
#: Key the CLI adds to each stored queue row: the results file it was read
#: from (in memory only; the queue numbers attempts per run folder).
RESULTS_FILE_KEY = "_results_file"
#: Statuses that count as a correct non-pass on a control unit.
CONTROL_REFUSAL_STATUSES = ("refused", "non_computational", "deferred_only")
#: Statuses of a unit without a measured attempt: outside every rate and pair.
#: ``context_incomplete``: the pre-encode gate stopped a unit whose page or
#: parent sections are too long to show, before any model call. It is final; a rerun stops again.
UNMEASURED_STATUSES = frozenset({"infra", "missing", CHECK_CONTEXT_INCOMPLETE})
#: How the note record of such a stop starts; the gate's reason follows.
CONTEXT_INCOMPLETE_NOTE = f"{CHECK_CONTEXT_INCOMPLETE}: "

#: Site stages a failing unit can be placed in (``encodebench.org`` run v1).
SITE_PROFILE_STAGES = (
    "generation",
    "source_bound",
    "compile",
    "structure",
    "values",
    "proof",
    "tests",
    "oracle_contract",
    "unlocated",
    "unmapped",
)

_TOP = {"schema", "suite", "frozen_on", "pins", "units"}
_PINS = {
    "corpus",
    "policy",
    "rules_engine",
    "runner",
    "mode",
    "require_complete_source_unit",
    "attempt_budget",
    "case_timeout_seconds",
}
_UNIT = {
    "citation",
    "program",
    "source_group",
    "kind",
    "difficulty",
    "cause",
    "cause_refs",
    "note",
    "expect",
}
_UNIT_V2 = _UNIT | {"selection", "labels"}
_EXPECT = {"computed", "values", "conditions", "effective_from", "must_not_invent"}
_VALUE = {"id", "any_of", "all_of", "comparators", "effective_from"}
_CONDITION = {"id", "any_of"}
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PR_REF = re.compile(r"^#\d+$")


class ReferenceError(ValueError):
    """A reference file, run or ledger that cannot be used."""


# -- reference file --------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """A validated reference set."""

    path: str
    sha256: str
    suite: str
    pins: Mapping[str, Any]
    units: tuple[Mapping[str, Any], ...]
    panel: str = CORE_PANEL
    #: Start expectation per citation; ``None``: this reference states none.
    starts: Mapping[str, StartExpectation] | None = None
    #: Digest of the file that states them (the reference file itself for v2).
    starts_sha256: str | None = None

    def unit(self, citation: str) -> Mapping[str, Any]:
        for unit in self.units:
            if unit["citation"] == citation:
                return unit
        raise ReferenceError(f"{citation!r} is not a unit of {self.suite}")

    @property
    def citations(self) -> list[str]:
        return [u["citation"] for u in self.units]

    def unit_set_sha256(self) -> str:
        return hashlib.sha256("\n".join(sorted(self.citations)).encode()).hexdigest()


def _keys(value: Any, allowed: set[str], where: str, required: set[str]) -> None:
    if not isinstance(value, dict):
        raise ReferenceError(f"{where}: expected a mapping")
    unknown = set(value) - allowed
    if unknown:
        raise ReferenceError(f"{where}: unknown keys {sorted(unknown)}")
    missing = required - set(value)
    if missing:
        raise ReferenceError(f"{where}: missing keys {sorted(missing)}")


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReferenceError(f"{where}: {value!r} is not a number")
    if not math.isfinite(float(value)):
        raise ReferenceError(f"{where}: {value!r} is not finite")
    return float(value)


def _patterns(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ReferenceError(f"{where}: needs a non-empty list of patterns")
    for pattern in value:
        if not isinstance(pattern, str) or not pattern:
            raise ReferenceError(f"{where}: pattern {pattern!r} is not a string")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ReferenceError(f"{where}: pattern {pattern!r}: {exc}") from None
    return value


def _validate_selection(value: Any, panel: str, where: str) -> None:
    """How the unit came into the panel: a seeded draw, or chosen with a reason."""
    how = value.get("how") if isinstance(value, dict) else None
    if how == "random":
        _keys(value, {"how", "seed", "stratum"}, where, {"how", "seed", "stratum"})
        if isinstance(value["seed"], bool) or not isinstance(value["seed"], int):
            raise ReferenceError(f"{where}.seed: whole number required")
        text = value["stratum"]
    elif how == "chosen":
        _keys(value, {"how", "reason"}, where, {"how", "reason"})
        text = value["reason"]
    else:
        raise ReferenceError(f"{where}.how: random or chosen")
    if not isinstance(text, str) or not text.strip():
        raise ReferenceError(f"{where}: a stratum or a reason in words is required")
    if (how == "random") != (panel == "cells"):
        # A rate comes from random units only; a chosen set looks worse at
        # first and better later.
        raise ReferenceError(
            f"{where}.how: the units of `cells` are random, all others are chosen"
        )


def _validate_labels(value: Any, where: str) -> None:
    keys = {"protocol_sha256", "readers", "read_on"}
    _keys(value, keys, where, keys)
    if not _HEX64.fullmatch(str(value["protocol_sha256"])):
        raise ReferenceError(f"{where}.protocol_sha256: 64 hex required")
    readers = value["readers"]
    if isinstance(readers, bool) or not isinstance(readers, int) or readers < 2:
        raise ReferenceError(f"{where}.readers: at least two readers")
    if not is_calendar_date(value["read_on"]):
        raise ReferenceError(f"{where}.read_on: YYYY-MM-DD required")


def _validate_expect(expect: Any, where: str, allowed: set[str] = _EXPECT) -> None:
    _keys(expect, allowed, where, {"computed"})
    if not isinstance(expect["computed"], bool):
        raise ReferenceError(f"{where}.computed: must be true or false")
    if not expect["computed"] and (
        expect.get("values") or expect.get("conditions") or expect.get("effective_from")
    ):
        raise ReferenceError(
            f"{where}: a control unit (computed false) has no values, conditions "
            "or effective dates to audit"
        )
    seen: set[str] = set()
    for index, value in enumerate(expect.get("values") or []):
        at = f"{where}.values[{index}]"
        _keys(value, _VALUE, at, {"id"})
        if not isinstance(value["id"], str) or not _ID.match(value["id"]):
            raise ReferenceError(f"{at}.id: lower snake case id required")
        if value["id"] in seen:
            raise ReferenceError(f"{at}.id: {value['id']!r} repeats")
        seen.add(value["id"])
        if ("any_of" in value) == ("all_of" in value):
            raise ReferenceError(f"{at}: give exactly one of any_of, all_of")
        numbers = value.get("any_of") or value.get("all_of")
        if not isinstance(numbers, list) or not numbers:
            raise ReferenceError(f"{at}: needs a non-empty number list")
        for number in numbers:
            _number(number, at)
        date = value.get("effective_from")
        if date is not None and (not isinstance(date, str) or not _DATE.match(date)):
            raise ReferenceError(f"{at}.effective_from: {date!r} is not YYYY-MM-DD")
        comparators = value.get("comparators")
        if comparators is not None:
            if "all_of" in value:
                raise ReferenceError(f"{at}: comparators need any_of")
            if not isinstance(comparators, list) or not comparators:
                raise ReferenceError(f"{at}.comparators: non-empty list required")
            bad = [c for c in comparators if c not in COMPARATORS]
            if bad:
                raise ReferenceError(f"{at}.comparators: unknown {bad}")
    for index, condition in enumerate(expect.get("conditions") or []):
        at = f"{where}.conditions[{index}]"
        _keys(condition, _CONDITION, at, {"id", "any_of"})
        if not isinstance(condition["id"], str) or not _ID.match(condition["id"]):
            raise ReferenceError(f"{at}.id: lower snake case id required")
        if condition["id"] in seen:
            raise ReferenceError(f"{at}.id: {condition['id']!r} repeats")
        seen.add(condition["id"])
        _patterns(condition["any_of"], at)
    for date in expect.get("effective_from") or []:
        if not isinstance(date, str) or not _DATE.match(date):
            raise ReferenceError(f"{where}.effective_from: {date!r} is not YYYY-MM-DD")
    for number in expect.get("must_not_invent") or []:
        _number(number, f"{where}.must_not_invent")


def _validate_pins(pins: Any) -> None:
    _keys(pins, _PINS, "pins", _PINS)
    corpus = pins["corpus"]
    _keys(
        corpus,
        {"repository", "commit", "release", "release_content_sha256"},
        "pins.corpus",
        {"repository", "commit", "release", "release_content_sha256"},
    )
    if not _HEX40.match(str(corpus["commit"])):
        raise ReferenceError("pins.corpus.commit: 40 hex required")
    if not _HEX64.match(str(corpus["release_content_sha256"])):
        raise ReferenceError("pins.corpus.release_content_sha256: 64 hex required")
    policy = pins["policy"]
    _keys(
        policy,
        {"repository", "base_commit", "commit", "tree", "pin_patch"},
        "pins.policy",
        {"repository", "base_commit", "commit", "tree", "pin_patch"},
    )
    for key in ("base_commit", "tree"):
        if not _HEX40.match(str(policy[key])):
            raise ReferenceError(f"pins.policy.{key}: 40 hex required")
    if policy["commit"] is not None and not _HEX40.match(str(policy["commit"])):
        raise ReferenceError("pins.policy.commit: 40 hex or null required")
    patch = policy["pin_patch"]
    if not isinstance(patch, dict):
        raise ReferenceError("pins.policy.pin_patch: mapping of file -> key -> value")
    for file, values in patch.items():
        if not isinstance(values, dict) or not values:
            raise ReferenceError(f"pins.policy.pin_patch.{file}: key -> value mapping")
        for key, value in values.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ReferenceError(
                    f"pins.policy.pin_patch.{file}: string keys and values"
                )
    engine = pins["rules_engine"]
    _keys(
        engine, {"repository", "commit"}, "pins.rules_engine", {"repository", "commit"}
    )
    if not _HEX40.match(str(engine["commit"])):
        raise ReferenceError("pins.rules_engine.commit: 40 hex required")
    runner = pins["runner"]
    _keys(
        runner,
        {"name", "backend", "model", "cli_version", "cli_sha256"},
        "pins.runner",
        {"name", "backend", "model", "cli_version", "cli_sha256"},
    )
    if not _HEX64.match(str(runner["cli_sha256"])):
        raise ReferenceError("pins.runner.cli_sha256: 64 hex required")
    if pins["mode"] not in ("cold", "repo-augmented"):
        raise ReferenceError("pins.mode: cold or repo-augmented")
    if pins["require_complete_source_unit"] is not True:
        raise ReferenceError("pins.require_complete_source_unit: must be true")
    if pins["attempt_budget"] != 1:
        raise ReferenceError("pins.attempt_budget: the reference set runs one attempt")
    _number(pins["case_timeout_seconds"], "pins.case_timeout_seconds")


def load_reference(path: Path, starts: Path | None = None) -> Reference:
    """Read and validate a reference file; any unknown or missing key refuses.

    ``starts`` names the file with the start expectations of a frozen v1
    file. A v2 file states them itself and refuses a second file.
    """
    raw = Path(path).read_bytes()
    data = yaml.safe_load(raw)
    schema = data.get("schema") if isinstance(data, dict) else None
    if schema not in (REFERENCE_SCHEMA, REFERENCE_SCHEMA_V2):
        raise ReferenceError(
            f"{path}: schema {schema!r}, expected {REFERENCE_SCHEMA} or "
            f"{REFERENCE_SCHEMA_V2}"
        )
    v2 = schema == REFERENCE_SCHEMA_V2
    top = _TOP | {"panel"} if v2 else _TOP
    _keys(data, top, str(path), top)
    panel = data["panel"] if v2 else CORE_PANEL
    if v2 and panel not in PANELS_V2:
        raise ReferenceError(f"{path}: panel {panel!r} not in {PANELS_V2}")
    if v2 and starts is not None:
        raise ReferenceError(f"{path}: a v2 file states its starts itself")
    unit_keys = _UNIT_V2 if v2 else _UNIT
    # A random unit has no known difficulty; a v2 unit says how it was selected.
    required = {"citation", "program", "source_group", "kind", "expect"} | (
        {"selection"} if v2 else {"difficulty"}
    )
    # Two readers label the kind of a random unit and the example of a gold one.
    if panel in ("cells", "gold"):
        required = required | {"labels"}
    programs = PROGRAMS_V2 if v2 else PROGRAMS
    source_groups = SOURCE_GROUPS_V2 if v2 else SOURCE_GROUPS
    expected_starts: dict[str, StartExpectation] = {}
    if not isinstance(data["suite"], str) or not data["suite"]:
        raise ReferenceError(f"{path}: suite name required")
    _validate_pins(data["pins"])
    units = data["units"]
    if not isinstance(units, list) or not units:
        raise ReferenceError(f"{path}: units must be a non-empty list")
    seen: set[str] = set()
    for index, unit in enumerate(units):
        where = f"units[{index}]"
        _keys(unit, unit_keys, where, required)
        citation = unit["citation"]
        if (
            not isinstance(citation, str)
            or citation != citation.strip()
            or not citation
        ):
            raise ReferenceError(f"{where}.citation: canonical citation path required")
        if citation in seen:
            raise ReferenceError(f"{where}.citation: {citation!r} repeats")
        seen.add(citation)
        for key, allowed in (
            ("program", programs),
            ("source_group", source_groups),
            ("kind", UNIT_KINDS),
            ("difficulty", DIFFICULTIES),
        ):
            if key in unit and unit[key] not in allowed:
                raise ReferenceError(f"{where}.{key}: {unit[key]!r} not in {allowed}")
        if unit.get("difficulty") == "known_cause":
            if unit.get("cause") not in CAUSES:
                raise ReferenceError(
                    f"{where}.cause: one of {CAUSES} for a known cause"
                )
            refs = unit.get("cause_refs")
            if (
                not isinstance(refs, list)
                or not refs
                or not all(isinstance(r, str) and _PR_REF.match(r) for r in refs)
            ):
                raise ReferenceError(
                    f"{where}.cause_refs: list of '#<number>' required"
                )
        elif "cause" in unit or "cause_refs" in unit:
            raise ReferenceError(f"{where}: cause only for difficulty known_cause")
        expect = unit["expect"]
        _validate_expect(
            expect, f"{where}.expect", _EXPECT | {"starts"} if v2 else _EXPECT
        )
        if v2:
            _validate_selection(unit["selection"], panel, f"{where}.selection")
            if "labels" in unit:
                _validate_labels(unit["labels"], f"{where}.labels")
            dates = expected_dates(expect)
            if not all(map(is_calendar_date, dates)):
                raise ReferenceError(f"{where}.expect: {dates} holds no real date")
            try:
                expected_starts[citation] = (
                    parse_starts(
                        expect["starts"],
                        f"{where}.expect.starts",
                        present=dates,
                    )
                    if "starts" in expect
                    else default_starts(expect["computed"])
                )
            except StartsError as exc:
                raise ReferenceError(str(exc)) from None
        control = unit["kind"] in CONTROL_KINDS
        if control == unit["expect"]["computed"]:
            raise ReferenceError(
                f"{where}: kind {unit['kind']} needs expect.computed "
                f"{str(not control).lower()}"
            )
    digest = hashlib.sha256(raw).hexdigest()
    reference = Reference(
        path=str(path),
        sha256=digest,
        suite=data["suite"],
        pins=data["pins"],
        units=tuple(units),
        panel=panel,
        starts=expected_starts if v2 else None,
        starts_sha256=digest if v2 else None,
    )
    if starts is None:
        return reference
    try:
        expectations, starts_sha = load_starts(starts, reference)
    except StartsError as exc:
        raise ReferenceError(str(exc)) from None
    return replace(reference, starts=expectations, starts_sha256=starts_sha)


def check_manifest(reference: Reference, manifest: Path) -> str:
    """The suite manifest lists the reference units in order; returns its digest."""
    name, digest, units = read_suite_manifest(Path(manifest))
    if name != reference.suite:
        raise ReferenceError(f"manifest suite {name!r} is not {reference.suite!r}")
    ordered = [c for c, _ in sorted(units.items(), key=lambda kv: kv[1][0])]
    if ordered != reference.citations:
        raise ReferenceError(
            "manifest cases differ from the reference units or their order"
        )
    return digest


# -- rule kind of a module ----------------------------------------------------------

_VERIFICATION = re.compile(r"_(re)?verification_required$")
_DUTY_SUFFIX = re.compile(
    r"(_required|_not_required|_permitted|_prohibited|_acceptable|_responsibility_applies)$"
)
_STAFF_WORD = re.compile(
    r"verif|document|contact|record|(^|_)post(ing)?(_|$)|request|monitor|notif|process|"
    r"procedure|review|recomput|calculat|(^|_)entry(_|$)|(^|_)update(_|$)|determination|"
    r"explanation|confirmation|consultation|evidence|responsibility|certification|reopening"
)
_EXAMPLE_WORDS = frozenset(
    {"example", "examples", "illustrated", "illustration", "sample", "hypothetical"}
)
_LITERAL = re.compile(r"^\s*(true|false|-?\d+(\.\d+)?)\s*$", re.IGNORECASE)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NOT_PERSON = frozenset(
    {
        "alabama",
        "alaska",
        "arizona",
        "arkansas",
        "california",
        "colorado",
        "connecticut",
        "delaware",
        "florida",
        "georgia",
        "hawaii",
        "idaho",
        "illinois",
        "indiana",
        "iowa",
        "kansas",
        "kentucky",
        "louisiana",
        "maine",
        "maryland",
        "massachusetts",
        "michigan",
        "minnesota",
        "mississippi",
        "missouri",
        "montana",
        "nebraska",
        "nevada",
        "ohio",
        "oklahoma",
        "oregon",
        "pennsylvania",
        "tennessee",
        "texas",
        "utah",
        "vermont",
        "virginia",
        "washington",
        "wisconsin",
        "wyoming",
        "columbia",
        "guam",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "since",
        "when",
        "the",
        "this",
        "that",
        "there",
        "they",
        "she",
        "her",
        "his",
        "their",
    }
)


def module_formulas(rule: Mapping[str, Any]) -> list[str]:
    """Every formula string of one rule (all versions)."""
    out: list[str] = []
    for version in rule.get("versions") or []:
        if isinstance(version, dict) and version.get("formula") is not None:
            out.append(str(version["formula"]))
    return out


def _is_constant(rule: Mapping[str, Any]) -> bool:
    formulas = module_formulas(rule)
    return (
        rule.get("kind") == "derived"
        and bool(formulas)
        and all(_LITERAL.match(f) for f in formulas)
    )


def _is_duty(rule: Mapping[str, Any]) -> bool:
    name = str(rule.get("name") or "")
    if rule.get("kind") != "derived" or rule.get("dtype") != "Judgment":
        return False
    if _VERIFICATION.search(name):
        return True
    return bool(_DUTY_SUFFIX.search(name) and _STAFF_WORD.search(name))


def source_person_names(source: str | None) -> frozenset[str]:
    """Names of the persons of a worked example, read from the source text.

    A Title-case word that occurs at least twice, at least once after a
    lowercase word or a comma, and never in lower case; states, months,
    weekdays and pronouns are left out. No dictionary lookup, so the result
    depends on the source text only.
    """
    if not source:
        return frozenset()
    counts: dict[str, int] = {}
    for word in re.findall(r"\b([A-Z][a-z]{2,})\b", source):
        counts[word] = counts.get(word, 0) + 1
    after_lower = set(re.findall(r"(?<=[a-z,;:]\s)([A-Z][a-z]{2,})\b", source))
    lower_seen = set(re.findall(r"\b[a-z]{3,}\b", source))
    return frozenset(
        w.lower()
        for w in after_lower
        if counts.get(w, 0) >= 2
        and w.lower() not in lower_seen
        and w.lower() not in _NOT_PERSON
    )


def classify_module(
    module: Mapping[str, Any], source: str | None = None
) -> dict[str, Any]:
    """The rule kind of one RuleSpec module, from the module alone.

    ``substantive``: a program rule and no staff-duty rule; ``mixed``: both;
    ``duty_only``: only staff duties (what the agency worker verifies or
    documents); ``example``: a worked example encoded as rules; ``other``:
    nothing counts (only constants, unread parameters, no rules). A duty rule
    that a program rule reads, a parameter a program rule reads, and the
    parameters of a module without derived rules (a table) count as
    substantive. Readers outside the module are not looked up.
    """
    rules = [
        r for r in (module.get("rules") or []) if isinstance(r, dict) and r.get("name")
    ]
    if not rules:
        return {"class": "other", "substantive": [], "duty": [], "example": []}
    persons = source_person_names(source)
    by_name = {str(r["name"]): r for r in rules}
    readers: dict[str, set[str]] = {name: set() for name in by_name}
    for rule in rules:
        tokens: set[str] = set()
        for formula in module_formulas(rule):
            tokens |= set(_IDENT.findall(formula))
        for name in tokens & set(by_name):
            if name != rule["name"]:
                readers[name].add(str(rule["name"]))
    example = {
        n for n in by_name if set(n.lower().split("_")) & (_EXAMPLE_WORDS | persons)
    }
    derived = [n for n, r in by_name.items() if r.get("kind") == "derived"]
    duty = {n for n in derived if _is_duty(by_name[n]) and n not in example}
    constants = {n for n in derived if _is_constant(by_name[n]) and n not in example}
    core = {n for n in derived if n not in example | duty | constants}
    moved = {n for n in duty if readers[n] & core}
    substantive = core | moved | {n for n in constants if readers[n] & core}
    duty_left = duty - moved
    for name, rule in by_name.items():
        if name in example:
            continue
        if rule.get("kind") == "parameter":
            if readers[name] & substantive or not derived:
                substantive.add(name)
        elif rule.get("kind") != "derived":
            substantive.add(name)
    if example and (
        len(example) * 2 >= len(rules)
        or (derived and all(n in example for n in derived))
    ):
        cls = "example"
    elif substantive and duty_left:
        cls = "mixed"
    elif duty_left:
        cls = "duty_only"
    elif substantive:
        cls = "substantive"
    else:
        cls = "other"
    return {
        "class": cls,
        "substantive": sorted(substantive),
        "duty": sorted(duty_left),
        "example": sorted(example),
    }


# -- audit -------------------------------------------------------------------------

_NUMBER = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")
_SKIP_KEYS = frozenset(
    {"metadata", "source", "name", "effective_from", "summary", "description"}
)


def _numbers_in(value: Any) -> list[float]:
    found: list[float] = []
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        found.append(float(value))
    elif isinstance(value, str):
        for token in _NUMBER.findall(value):
            try:
                found.append(float(token.replace(",", "")))
            except ValueError:
                continue
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in _SKIP_KEYS:
                found.extend(_numbers_in(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_numbers_in(item))
    return found


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def _rule_numbers(rule: Mapping[str, Any]) -> list[float]:
    return _numbers_in({k: v for k, v in rule.items() if k not in _SKIP_KEYS})


def _comparator_tokens(formula: str) -> set[str]:
    tokens = set(re.findall(r"<=|>=|==|(?<![<>=!])<(?!=)|(?<![<>=!-])>(?!=)", formula))
    for word in ("min", "max"):
        if re.search(rf"\b{word}\s*\(", formula):
            tokens.add(word)
    return tokens


def _deferred_output_ids(module: Mapping[str, Any]) -> list[str]:
    """Output ids a module defers (``deferred_outputs`` at the top or one level down)."""
    lists = [module.get("deferred_outputs")] + [
        v.get("deferred_outputs") for v in module.values() if isinstance(v, dict)
    ]
    out: list[str] = []
    for items in lists:
        for item in items if isinstance(items, list) else []:
            output = item.get("output") if isinstance(item, dict) else item
            if isinstance(output, str):
                out.append(output.rpartition("#")[2])
    return out


def _version_numbers(rules: Sequence[Mapping[str, Any]], date: str) -> list[float]:
    return [
        n
        for r in rules
        for version in r.get("versions") or []
        if isinstance(version, dict) and str(version.get("effective_from")) == date
        for n in _numbers_in({k: v for k, v in version.items() if k not in _SKIP_KEYS})
    ]


def _example_source(unit: Mapping[str, Any], source: str | None) -> str | None:
    return source if unit["kind"] == "example_control" else None


def audit_module(
    module: Mapping[str, Any],
    unit: Mapping[str, Any],
    source: str | None = None,
) -> list[dict[str, str]]:
    """Audit findings of one gate-pass module against a unit's expectation.

    * ``value_missing``: no rule holds any (``any_of``) or every (``all_of``)
      expected number (in a rule version that starts on the value's
      ``effective_from`` date, when the value gives one);
    * ``comparator_missing``: the expected number is there, but no formula
      that uses it (the literal or a parameter rule that holds it) has an
      expected comparator;
    * ``condition_missing``: nothing of the program rules matches the
      condition's patterns: formulas and names of substantive derived rules,
      names and formulas of parameter rules, and deferred output ids (a
      declared input that no formula reads, or a staff-duty rule, does not
      count);
    * ``effective_date_missing``: no rule version starts on an expected date;
    * ``invented_value``: a rule holds a number the unit must not invent
      (checked on every unit, controls included);
    * ``no_substantive_rule`` (computed unit) or ``control_encoded``
      (control unit: a substantive or mixed module; for a worked-example
      control also a module that encodes the example as rules).

    ``source`` (the unit's text) lets the rule kind see the example's
    person names; it is read for worked-example controls only (on tables
    and rule text the name heuristic would take headings for persons).
    """
    expect = unit["expect"]
    findings: list[dict[str, str]] = []
    source = _example_source(unit, source)
    classified = classify_module(module, source)
    rules = [
        r for r in (module.get("rules") or []) if isinstance(r, dict) and r.get("name")
    ]
    numbers_by_rule = {str(r["name"]): _rule_numbers(r) for r in rules}
    all_numbers = [n for values in numbers_by_rule.values() for n in values]
    invented = [
        {"check": "invented_value", "id": str(number), "detail": ""}
        for number in expect.get("must_not_invent") or []
        if any(_same(float(number), m) for m in all_numbers)
    ]
    if not expect["computed"]:
        encoded = classified["class"] in SUBSTANTIVE_CLASSES or (
            unit["kind"] == "example_control" and classified["class"] == "example"
        )
        if encoded:
            findings.append(
                {
                    "check": "control_encoded",
                    "id": unit["kind"],
                    "detail": classified["class"],
                }
            )
        return findings + invented
    if classified["class"] not in SUBSTANTIVE_CLASSES:
        findings.append(
            {
                "check": "no_substantive_rule",
                "id": "module",
                "detail": classified["class"],
            }
        )
    formulas = [(str(r["name"]), f) for r in rules for f in module_formulas(r)]
    counted = set(classified["substantive"])
    program_rules = [
        r for r in rules if r.get("kind") == "derived" and str(r["name"]) in counted
    ]
    parameters = [r for r in rules if r.get("kind") == "parameter"]
    derived_text = "\n".join(
        [f for r in program_rules + parameters for f in module_formulas(r)]
        + [str(r["name"]) for r in program_rules + parameters]
        + _deferred_output_ids(module)
    ).lower()
    for value in expect.get("values") or []:
        pool = (
            _version_numbers(rules, value["effective_from"])
            if value.get("effective_from")
            else all_numbers
        )
        if "all_of" in value:
            missing = [
                n for n in value["all_of"] if not any(_same(float(n), m) for m in pool)
            ]
            if missing:
                findings.append(
                    {
                        "check": "value_missing",
                        "id": value["id"],
                        "detail": f"{len(missing)} missing",
                    }
                )
            continue
        wanted = [float(n) for n in value["any_of"]]
        if not any(_same(w, m) for w in wanted for m in pool):
            findings.append({"check": "value_missing", "id": value["id"], "detail": ""})
            continue
        comparators = value.get("comparators")
        if not comparators:
            continue
        carriers = {
            name
            for name, rule in ((str(r["name"]), r) for r in rules)
            if rule.get("kind") == "parameter"
            and any(_same(w, m) for w in wanted for m in numbers_by_rule[name])
        }
        using = []
        for name, formula in formulas:
            literal = any(_same(w, m) for w in wanted for m in _numbers_in(formula))
            named = bool(set(_IDENT.findall(formula)) & carriers)
            if (literal and name not in carriers) or named:
                using.append(formula)
        if not any(_comparator_tokens(f) & set(comparators) for f in using):
            findings.append(
                {"check": "comparator_missing", "id": value["id"], "detail": ""}
            )
    for condition in expect.get("conditions") or []:
        if not any(
            re.search(p, derived_text, re.IGNORECASE) for p in condition["any_of"]
        ):
            findings.append(
                {"check": "condition_missing", "id": condition["id"], "detail": ""}
            )
    dates = {
        str(version.get("effective_from"))
        for r in rules
        for version in r.get("versions") or []
        if isinstance(version, dict)
    }
    for date in expect.get("effective_from") or []:
        if date not in dates:
            findings.append(
                {"check": "effective_date_missing", "id": date, "detail": ""}
            )
    return findings + invented


# -- unit outcomes -------------------------------------------------------------------


@dataclass
class UnitOutcome:
    """The measured outcome of one reference unit in one row."""

    citation: str
    kind: str
    #: ok, refused, error, timeout, non_computational, deferred_only, or one of
    #: ``UNMEASURED_STATUSES``
    status: str
    gate_pass: bool = False
    reviewer_yes: bool = False
    module_class: str | None = None
    findings: list[dict[str, str]] = field(default_factory=list)
    first_failed_stage: str | None = None
    attempts: int = 0
    infra_attempts: int = 0
    wall_seconds: float = 0.0
    note: str | None = None
    #: A gate pass whose module could not be read back (file gone or changed):
    #: the gate result counts, the audit and ``correct`` are not measured.
    audit_unmeasured: bool = False
    #: The start audit of a gate pass (``None``: no gate pass, no module, or a
    #: reference without start expectations). Kept apart from ``findings``, so
    #: ``correct`` keeps its meaning.
    starts: StartAudit | None = None

    @property
    def measured(self) -> bool:
        return self.status not in UNMEASURED_STATUSES

    @property
    def control(self) -> bool:
        return self.kind in CONTROL_KINDS

    @property
    def substantive(self) -> bool:
        return self.gate_pass and self.module_class in SUBSTANTIVE_CLASSES

    @property
    def wrong_pass(self) -> bool:
        return self.gate_pass and bool(self.findings)

    @property
    def correct(self) -> bool | None:
        if not self.measured or self.audit_unmeasured:
            return None
        if self.control:
            # A control is right only when the runtime refused or classified
            # it, or passed it with staff-duty rules alone. An error or a
            # timeout is no refusal.
            if self.gate_pass:
                return not self.substantive and not self.findings
            return self.status in CONTROL_REFUSAL_STATUSES
        return self.substantive and not self.findings

    @property
    def correct_v2(self) -> bool | None:
        """``correct``, and no start finding on a gate pass.

        ``None`` where the starts of a gate pass were not measured: neither a
        pass nor a fault, also when a listed date already gave a finding.
        """
        if self.correct is None or not self.gate_pass:
            return self.correct
        if self.starts is None or self.starts.not_measured:
            return None
        return self.correct and not self.starts.findings

    def to_json(self) -> dict[str, Any]:
        return {
            "citation": self.citation,
            "kind": self.kind,
            "status": self.status,
            "gate_pass": self.gate_pass,
            "reviewer_yes": self.reviewer_yes,
            "module_class": self.module_class,
            "findings": [f"{f['check']}:{f['id']}" for f in self.findings],
            "first_failed_stage": self.first_failed_stage,
            "correct": self.correct,
            "correct_v2": self.correct_v2,
            "start_findings": [f"{f['check']}:{f['id']}" for f in self.starts.findings]
            if self.starts
            else [],
            "starts_not_measured": self.starts.not_measured if self.starts else None,
            "attempts": self.attempts,
            "infra_attempts": self.infra_attempts,
            "audit_unmeasured": self.audit_unmeasured,
            "note": self.note,
        }


def _load_module(path: Path) -> Mapping[str, Any] | None:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


#: The start audit of one module: (unit, module path, source text).
StartCheck = Callable[[Mapping[str, Any], Path, "str | None"], StartAudit]


def start_check(
    reference: Reference, release: BoundRelease = NO_RELEASE
) -> StartCheck | None:
    """The start audit of this reference (``None``: it states no expectation)."""
    expectations = reference.starts
    if expectations is None:
        return None

    def check(unit: Mapping[str, Any], module: Path, source: str | None) -> StartAudit:
        citation = unit["citation"]
        return audit_starts(
            module, citation, expectations[citation], source=source, release=release
        )

    return check


def _judge(
    outcome: UnitOutcome,
    unit: Mapping[str, Any],
    module_path: Path | None,
    source: str | None = None,
    starts: StartCheck | None = None,
) -> None:
    """Fill the module class and audit findings of a gate pass.

    A gate pass whose module cannot be read is ``audit_unmeasured``: it
    stays a gate pass, and its ``correct`` is unknown (outside the pairing).
    """
    if not outcome.gate_pass:
        return
    module = _load_module(module_path) if module_path else None
    if module is None:
        outcome.audit_unmeasured = True
        return
    outcome.module_class = classify_module(module, _example_source(unit, source))[
        "class"
    ]
    outcome.findings = audit_module(module, unit, source)
    if starts is not None and module_path is not None:
        outcome.starts = starts(unit, module_path, source)


def _tags(citation: str, _record: Any = None):
    return compute_tags(citation, None, with_obligations=False)


def outcome_from_local_records(
    unit: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    module_path: Path | None,
    source: str | None = None,
    starts: StartCheck | None = None,
) -> UnitOutcome:
    """Outcome of one unit from its local attempt records (invocation order)."""
    outcome = UnitOutcome(
        citation=unit["citation"], kind=unit["kind"], status="missing"
    )
    attempts = [r for r in records if r["kind"] == "attempt"]
    measured = [r for r in attempts if r["exit"]["status"] != "infra"]
    outcome.infra_attempts = len(attempts) - len(measured)
    outcome.attempts = len(measured)
    outcome.wall_seconds = sum(float(r["timing"]["wall_seconds"]) for r in attempts)
    if (
        records
        and not measured
        and record_status(records[-1]) == CHECK_CONTEXT_INCOMPLETE
    ):
        outcome.status = CHECK_CONTEXT_INCOMPLETE
        outcome.note = str(records[-1]["note"])
        return outcome
    if not attempts:
        notes = [r for r in records if r["kind"] == "note"]
        outcome.note = str(notes[-1]["note"]) if notes else None
        return outcome
    if not measured:
        outcome.status = "infra"
        return outcome
    last = measured[-1]
    outcome.status = str(last["exit"]["status"])
    result = local_record_as_eval_result(last)
    outcome.gate_pass = outcome.status == "ok" and result_gate_pass(result)
    validation = last["validation"]
    outcome.reviewer_yes = bool(
        validation and validation["reviewer"]["status"] == "pass"
    )
    if not outcome.gate_pass:
        fact = eval_result_fact(
            result,
            _tags,
            run="reference",
            input_name="local",
            encoder_version=last["encoder"]["version"],
            encoder_commit=last["encoder"]["commit"],
            corpus_ref=last["context"]["corpus_release"],
            skip_reviewers=last["context"]["skip_reviewers"],
            check_ids=(
                {
                    "compile_issues": [
                        f["check"] for f in validation["compile_issues"]
                    ],
                    "ci_issues": [f["check"] for f in validation["ci_issues"]],
                }
                if validation is not None
                else None
            ),
        )
        outcome.first_failed_stage = fact.get("first_failed_stage")
    _judge(outcome, unit, module_path, source, starts)
    return outcome


# -- run folder -> local attempt records ------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generation_context_digest(
    citation: str,
    source_sha256: str,
    *,
    mode: str,
    policy_tree: str,
    corpus_release_sha256: str,
) -> str:
    """Digest of the generation inputs outside the encoder."""
    return _sha(
        json.dumps(
            {
                "citation": citation,
                "source_sha256": source_sha256,
                "mode": mode,
                "require_complete_source_unit": True,
                "allow_context": [],
                "policy_tree": policy_tree,
                "corpus_release_sha256": corpus_release_sha256,
            },
            sort_keys=True,
        ).encode()
    )


def generation_context_sha256(
    citation: str, source_sha256: str, reference: Reference
) -> str:
    """The digest at the reference pins (same for every runtime)."""
    pins = reference.pins
    return generation_context_digest(
        citation,
        source_sha256,
        mode=pins["mode"],
        policy_tree=pins["policy"]["tree"],
        corpus_release_sha256=pins["corpus"]["release_content_sha256"],
    )


def _iso(value: str) -> str:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S%z").isoformat()


def _checks_by_message(attempt_dir: Path) -> dict[str, str | None]:
    path = attempt_dir / "rejected" / "issues.json"
    if not path.exists():
        return {}
    typed = json.loads(path.read_text(encoding="utf-8")).get("typed_issues") or {}
    out: dict[str, str | None] = {}
    for item in typed.get("issues") or []:
        if not isinstance(item, dict):
            continue
        if item.get("message"):
            out[str(item["message"])] = item.get("check")
        if item.get("message_sha256"):
            out["sha256:" + str(item["message_sha256"])] = item.get("check")
    return out


def _check_for(checks: Mapping[str, str | None], message: str) -> str | None:
    key = "sha256:" + _sha(message.encode("utf-8"))
    return checks.get(key, checks.get(message))


def record_status(record: Mapping[str, Any]) -> str:
    """Exit status of an attempt record; ``context_incomplete`` or ``note`` else."""
    if record["kind"] == "attempt":
        return str(record["exit"]["status"])
    if str(record["note"]).startswith(CONTEXT_INCOMPLETE_NOTE):
        return CHECK_CONTEXT_INCOMPLETE
    return "note"


def context_incomplete_reason(
    attempt_dir: Path, citation: str, timing: Mapping[str, Any]
) -> str | None:
    """The gate's reason when the folder proves a stop without a model call.

    The same proof as ``context_incomplete_reason`` and ``classify`` of
    ``scripts/local_encode_runner/runner.py``: a non-zero exit, no timeout, the
    status, the enforced finding and a recorded count of zero attempts. The row
    is the only one of the attempt's own database and names the unit. Anything
    less is no proof, and the attempt stays an error.
    """
    if (
        not timing["exit_code"]
        or timing.get("timed_out_outer")
        or timing.get("model_calls")
    ):
        return None
    database = (Path(attempt_dir) / "encodings.db").resolve()
    try:
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as con:
            rows = con.execute(
                "select citation, generation_attempt_count, outcome_json "
                "from encoding_runs limit 2"
            ).fetchall()
        if len(rows) != 1:
            return None
        row_citation, count, outcome = rows[0]
        outcome = json.loads(outcome)
    except (sqlite3.Error, TypeError, ValueError):
        return None
    if row_citation != citation or count != 0 or not isinstance(outcome, dict):
        return None
    if outcome.get("status") != PRE_ENCODE_BLOCKED_STATUS:
        return None
    gate = outcome.get("pre_encode_gate")
    findings = gate.get("findings") if isinstance(gate, dict) else None
    for finding in findings if isinstance(findings, list) else []:
        if (
            isinstance(finding, dict)
            and finding.get("check") == CHECK_CONTEXT_INCOMPLETE
            and finding.get("enforce") is True
        ):
            return " ".join(str(finding.get("reason") or "no reason given").split())
    return None


def attempt_record(
    attempt_dir: Path,
    *,
    unit_obj: Mapping[str, Any],
    common: Mapping[str, Any],
    attempt: int,
) -> tuple[dict[str, Any], Path | None]:
    """One local attempt record from one attempt folder, and its module path.

    Reads ``timing.json`` (written by the runner) and ``eval-results.json``
    (the in-process ``EvalResult`` list the wrapper dumps; the last one is the
    result). A rate or auth signal makes the attempt ``infra``, and so does an
    encode that stopped because it could not use the Codex login. A proven stop
    of the pre-encode gate before any model call (``context_incomplete_reason``)
    is a note record: the unit has no attempt.
    """
    timing = json.loads((attempt_dir / "timing.json").read_text(encoding="utf-8"))
    results_file = attempt_dir / "eval-results.json"
    results = (
        json.loads(results_file.read_text(encoding="utf-8"))
        if results_file.exists()
        else []
    )
    result = results[-1] if results else None
    if result is None and not timing.get("rate_auth_signals"):
        stop = context_incomplete_reason(attempt_dir, unit_obj["citation"], timing)
        if stop is not None:
            note = {
                **common,
                "kind": "note",
                "unit": dict(unit_obj),
                "attempt": None,
                "note": CONTEXT_INCOMPLETE_NOTE + stop,
            }
            return note, None
    code = timing["exit_code"]
    record: dict[str, Any] = {
        **common,
        "kind": "attempt",
        "unit": dict(unit_obj),
        "attempt": attempt,
        "note": None,
        "timing": {
            "started_at": _iso(timing["start_local"]),
            "wall_seconds": float(timing["wall_s"]),
        },
        "tokens": {
            "input": result.get("input_tokens") if result else None,
            "output": result.get("output_tokens") if result else None,
            "cache_read": result.get("cache_read_tokens") if result else None,
        },
    }
    exit_: dict[str, Any] = {
        "status": None,
        "code": code,
        "error": None,
        "infra_kind": None,
    }
    artifact: dict[str, Any] = {"rulespec_sha256": None, "tests_sha256": None}
    validation: dict[str, Any] | None = None
    module_path: Path | None = None
    signals = list(timing.get("rate_auth_signals") or [])
    if "codex was not started" in signals:
        exit_.update(
            status="infra",
            code=code or None,
            error="Codex was not started: the encoder could not use its login",
            infra_kind="setup",
        )
    elif signals:
        auth = any(
            s
            in (
                "unauthorized",
                "status 401",
                "not logged in",
                "login required",
                "token expired",
                "refresh token",
            )
            for s in signals
        )
        exit_.update(
            status="infra",
            code=code or None,
            error=f"rate/auth signal: {sorted(signals)}",
            infra_kind="auth" if auth else "rate_limit",
        )
    elif result is None:
        exit_.update(
            status="timeout" if timing.get("timed_out_outer") else "error",
            code=code or None,
            error=(
                f"outer timeout after {timing['wall_s']} s; no EvalResult"
                if timing.get("timed_out_outer")
                else "no EvalResult"
            ),
        )
    else:
        metrics = result.get("metrics")
        output = Path(result["output_file"]) if result.get("output_file") else None
        if output is not None and not output.is_absolute():
            output = attempt_dir / output
        if metrics is not None and output is not None and output.exists():
            module_path = output
            artifact["rulespec_sha256"] = _sha(output.read_bytes())
            tests = output.with_name(output.name[: -len(".yaml")] + ".test.yaml")
            cases = None
            if tests.exists():
                artifact["tests_sha256"] = _sha(tests.read_bytes())
                try:
                    loaded = yaml.safe_load(tests.read_text(encoding="utf-8"))
                    cases = len(loaded) if isinstance(loaded, list) else None
                except yaml.YAMLError:
                    cases = None
            checks = _checks_by_message(attempt_dir)
            passed, score = (
                metrics.get("generalist_review_pass"),
                metrics.get("generalist_review_score"),
            )
            if score is not None:
                reviewer = {
                    "status": "pass" if passed else "fail",
                    "score": float(score),
                }
            elif passed is False:
                reviewer = {"status": "error", "score": None}
            else:
                reviewer = {"status": "not_run", "score": None}
            validation = {
                "compile_pass": bool(metrics["compile_pass"]),
                "compile_issues": [
                    {"message": m, "check": None}
                    for m in metrics.get("compile_issues") or []
                ],
                "ci_pass": bool(metrics["ci_pass"]),
                "ci_issues": [
                    {"message": m, "check": _check_for(checks, m)}
                    for m in metrics.get("ci_issues") or []
                ],
                "ungrounded_numeric_count": int(
                    metrics.get("ungrounded_numeric_count") or 0
                ),
                "source_numeric_occurrence_count": int(
                    metrics.get("source_numeric_occurrence_count") or 0
                ),
                "missing_source_numeric_occurrence_count": int(
                    metrics.get("missing_source_numeric_occurrence_count") or 0
                ),
                "source_statement_report": list(
                    metrics.get("source_statement_report") or []
                ),
                "importer_interface_report": list(
                    metrics.get("importer_interface_report") or []
                ),
                "companion_tests": {
                    "present": artifact["tests_sha256"] is not None,
                    "case_count": cases if artifact["tests_sha256"] else None,
                },
                "reviewer": reviewer,
                "oracle": {"status": "not_measured", "score": None},
            }
        clean = (
            validation is not None
            and validation["compile_pass"]
            and validation["ci_pass"]
            and validation["ungrounded_numeric_count"] == 0
        )
        typed = (metrics or {}).get("non_computational")
        deferred = (metrics or {}).get("deferred_only") is True
        if timing.get("timed_out_outer") or result.get("timed_out"):
            exit_.update(
                status="timeout",
                code=code or None,
                error=str(result.get("error") or "timeout"),
            )
        elif isinstance(typed, dict) and typed.get("kind"):
            # The typed non-computational outcome (never a pass), as the
            # validator states it; the schema needs a non-zero code (the real
            # code is in the attempt's timing.json).
            exit_.update(
                status="non_computational",
                code=code if code else 1,
                error=f"non_computational:{typed['kind']}",
            )
        elif validation is None:
            exit_.update(
                status="error",
                code=code or None,
                error=str(result.get("error") or "no artifact"),
            )
        elif clean and code == 0 and deferred:
            exit_.update(status="deferred_only", code=0)
        elif clean and code == 0 and artifact["tests_sha256"] is None:
            # As the queue: exit 0 without the companion test file is not a
            # clean candidate.
            exit_.update(
                status="error",
                code=None,
                error="exit 0 without a companion test file (real exit code 0)",
            )
        elif clean and code == 0:
            exit_.update(status="ok", code=0)
        elif not clean:
            exit_.update(status="refused", code=code if code else 1)
        else:
            exit_.update(
                status="error",
                code=code or None,
                error=str(
                    result.get("error") or f"exit {code} with a clean validation"
                ),
            )
    record["exit"] = exit_
    record["artifact"] = artifact
    record["validation"] = validation
    return record, module_path


def _reasoning_effort(run_dir: Path) -> str | None:
    """The one reasoning effort recorded in the run's traces (None when none)."""
    efforts: set[str] = set()
    for trace in Path(run_dir).glob("attempts*/*/generated/traces/*/*.json"):
        try:
            value = json.loads(trace.read_text(encoding="utf-8")).get(
                "reasoning_effort"
            )
        except (OSError, ValueError, AttributeError):
            continue
        if value:
            efforts.add(str(value))
    if len(efforts) > 1:
        raise ReferenceError(f"several reasoning efforts in one run: {sorted(efforts)}")
    return next(iter(efforts)) if efforts else None


@dataclass
class ReferenceRun:
    """A run folder turned into records and unit outcomes."""

    records: list[dict[str, Any]]
    outcomes: list[UnitOutcome]
    freeze: Mapping[str, Any]


def _unit_slug(citation: str) -> str:
    return citation.replace("/", "-").replace(" ", "_")


def build_run(
    run_dir: Path,
    reference: Reference,
    manifest: Path,
    texts: Mapping[str, str],
    release: BoundRelease = NO_RELEASE,
) -> ReferenceRun:
    """Records (one per attempt, a note per unit not run or stopped before a model
    call) and outcomes of a run folder.

    Folder layout (``run_reference.py``): ``freeze.json``;
    ``attempts/<unit-slug>/`` (the measured attempt); ``attempts-infra/
    <unit-slug>.<n>/`` (infrastructure attempts moved aside before a retry).
    ``release`` is the bound corpus release for the start audit.
    """
    starts = start_check(reference, release)
    run_dir = Path(run_dir)
    freeze = json.loads((run_dir / "freeze.json").read_text(encoding="utf-8"))
    state = freeze["state"]
    manifest_sha = check_manifest(reference, manifest)
    if state.get("suite_manifest_sha256") != manifest_sha:
        raise ReferenceError("the run was frozen with another suite manifest")
    if state.get("reference_sha256") != reference.sha256:
        raise ReferenceError("the run was frozen with another reference file")
    pins = reference.pins
    common = {
        "schema": LOCAL_ATTEMPT_SCHEMA,
        "evidence": "local-unsigned",
        "suite": {"name": reference.suite, "manifest_sha256": manifest_sha},
        "arm": state["encoder_version"],
        "run_id": freeze["run_id"],
        "encoder": {
            "commit": state["encoder_commit"],
            "version": state["encoder_version"],
            "worktree_clean": True,
        },
        "runner": {
            "name": pins["runner"]["name"],
            "backend": pins["runner"]["backend"],
            "model": pins["runner"]["model"],
            "cli_version": pins["runner"]["cli_version"],
            "cli_sha256": state["codex_bin_sha256"],
        },
        "context": {
            "corpus_release": pins["corpus"]["release"],
            "corpus_sha256": pins["corpus"]["release_content_sha256"],
            "rules_engine_commit": state["engine_commit"],
            "policy_repo_commit": state["policy_commit"],
            "mode": pins["mode"],
            "oracle": "none",
            "require_complete_source_unit": True,
            "skip_reviewers": False,
            "reasoning_effort": _reasoning_effort(run_dir),
            "attempt_budget": pins["attempt_budget"],
            "case_timeout_seconds": float(pins["case_timeout_seconds"]),
        },
    }
    _, _, cases = read_suite_manifest(Path(manifest))
    records: list[dict[str, Any]] = []
    outcomes: list[UnitOutcome] = []
    for unit in reference.units:
        citation = unit["citation"]
        if citation not in texts:
            raise ReferenceError(f"no corpus text for {citation!r}")
        source_sha = _sha(texts[citation].encode("utf-8"))
        index, name = cases[citation]
        unit_obj = {
            "citation": citation,
            "case_index": index,
            "case_name": name,
            "source_sha256": source_sha,
            "generation_context_sha256": generation_context_sha256(
                citation, source_sha, reference
            ),
        }
        slug = _unit_slug(citation)
        unit_records: list[dict[str, Any]] = []
        infra_root = run_dir / "attempts-infra"
        infra_dirs = (
            sorted(
                (d for d in infra_root.iterdir() if _numbered(d.name, slug)),
                key=lambda d: json.loads((d / "timing.json").read_text())[
                    "start_local"
                ],
            )
            if infra_root.exists()
            else []
        )
        for directory in infra_dirs:
            record, _ = attempt_record(
                directory, unit_obj=unit_obj, common=common, attempt=1
            )
            if record_status(record) != "infra":
                raise ReferenceError(
                    f"{directory}: attempts-infra holds a measured attempt"
                )
            unit_records.append(record)
        module_path = None
        measured = run_dir / "attempts" / slug
        if (measured / "timing.json").exists():
            record, module_path = attempt_record(
                measured, unit_obj=unit_obj, common=common, attempt=1
            )
            unit_records.append(record)
        elif not unit_records:
            unit_records.append(
                {
                    **common,
                    "kind": "note",
                    "unit": unit_obj,
                    "attempt": None,
                    "note": "not run in this run",
                }
            )
        for record in unit_records:
            validate_local_attempt(record)
        records.extend(unit_records)
        outcomes.append(
            outcome_from_local_records(
                unit, unit_records, module_path, texts.get(citation), starts
            )
        )
    return ReferenceRun(records=records, outcomes=outcomes, freeze=freeze)


def write_records(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Write local attempt records; a file the strict reader refuses is not kept."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8"
    )
    try:
        read_local_run(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# -- stored queue attempts -> outcomes ---------------------------------------------------


def stored_outcomes(
    queue_rows: Iterable[Mapping[str, Any]],
    reference: Reference,
    *,
    encoder_version: str,
    policy_tree_of: Callable[[str], str | None],
    texts: Mapping[str, str] | None = None,
) -> tuple[list[UnitOutcome], dict[str, Any]]:
    """Outcomes of one runtime from stored queue attempts that match the pins.

    A stored attempt counts when it is the unit's first attempt of a run on
    this encoder version, with the pinned corpus commit, a policy head whose
    tree is the pinned tree (``policy_tree_of`` resolves a commit to its
    tree), the pinned engine and model, no reviewer or person
    feedback, no sibling overlay, and no target module in the policy repo.
    When several runs hold a matching first attempt the earliest measured
    one counts. An infra attempt is not a measurement: the queue retries it
    as the next attempt number, and that retry counts as the first attempt
    when every earlier attempt of the run was infra. Every other unit is ``missing``. A gate pass whose
    candidate file is gone, has no recorded digest, or no longer hashes to
    it is ``audit_unmeasured``.
    """
    pins = reference.pins
    starts = start_check(reference)
    wanted = set(reference.citations)
    queue_rows = list(queue_rows)

    # Per (run folder, citation): the attempt numbers whose rows are infra.
    # The queue numbers attempts per run folder and a retry after an infra
    # attempt gets the next number, so a later attempt is still a first
    # measurement when every earlier attempt of that folder was infra. The
    # folder is the results file the row was read from (``RESULTS_FILE_KEY``,
    # set by the CLI), else the row's ``run_name``.
    def folder(row: Mapping[str, Any]) -> tuple[str, str]:
        name = row.get(RESULTS_FILE_KEY) or row.get("run_name") or ""
        return (str(name), str(row.get("citation")))

    infra_attempts: dict[tuple[str, str], set[int]] = {}
    for row in queue_rows:
        if (
            row.get("schema") == QUEUE_ATTEMPT_SCHEMA
            and row.get("citation") in wanted
            and QUEUE_OUTCOME_CLASSES.get(str(row.get("outcome"))) == "infra"
            and isinstance(row.get("attempt"), int)
        ):
            infra_attempts.setdefault(folder(row), set()).add(row["attempt"])

    def first_measurement(row: Mapping[str, Any]) -> bool:
        attempt = row.get("attempt")
        if not isinstance(attempt, int) or attempt < 1:
            return False
        if attempt > 1 and not folder(row)[0]:
            return False  # no run folder known: a retry cannot be placed
        return set(range(1, attempt)) <= infra_attempts.get(folder(row), set())

    first: dict[str, Mapping[str, Any]] = {}
    left_out: dict[str, int] = {}

    def skip(reason: str) -> None:
        left_out[reason] = left_out.get(reason, 0) + 1

    for row in queue_rows:
        if (
            row.get("schema") != QUEUE_ATTEMPT_SCHEMA
            or row.get("citation") not in wanted
        ):
            continue
        if row.get("encoder_version") != encoder_version:
            continue
        if QUEUE_OUTCOME_CLASSES.get(str(row.get("outcome"))) == "note":
            skip("note")
            continue
        checks = (
            ("corpus", row.get("corpus_ref") == pins["corpus"]["commit"]),
            (
                "policy",
                policy_tree_of(str(row.get("policy_repo_head") or ""))
                == pins["policy"]["tree"],
            ),
            ("engine", row.get("engine_ref") == pins["rules_engine"]["commit"]),
            ("model", row.get("model") == pins["runner"]["model"]),
            ("attempt", first_measurement(row)),
            (
                "feedback",
                not row.get("feedback_source_attempt")
                and not row.get("review_feedback_source_attempt"),
            ),
            ("overlay", not row.get("sibling_overlay")),
            ("target", row.get("target_exists_in_policy_repo") in (False, None)),
        )
        failed = [name for name, ok in checks if not ok]
        if failed:
            skip("pin:" + failed[0])
            continue
        if queue_outcome_class(row) == "infra":
            skip("infra")
            continue
        current = first.get(row["citation"])
        if current is None or str(row.get("started_utc")) < str(
            current.get("started_utc")
        ):
            first[row["citation"]] = row
    outcomes: list[UnitOutcome] = []
    for unit in reference.units:
        row = first.get(unit["citation"])
        outcome = UnitOutcome(
            citation=unit["citation"], kind=unit["kind"], status="missing"
        )
        if row is None:
            outcomes.append(outcome)
            continue
        fact = queue_fact(row, _tags(unit["citation"]))
        outcome.attempts = 1
        outcome.wall_seconds = float(row.get("wall_s") or 0.0)
        queue_outcome = str(row.get("outcome"))
        outcome.status = {
            "clean_candidate": "ok",
            "deferred_module": "deferred_only",
            "deferred_only": "deferred_only",
            "non_computational": "non_computational",
            "timeout": "timeout",
        }.get(queue_outcome, "refused" if queue_outcome == "refused" else "error")
        outcome.gate_pass = (
            bool(fact["gate_pass"]) and queue_outcome == "clean_candidate"
        )
        outcome.reviewer_yes = row.get("generalist_review") == "yes"
        outcome.first_failed_stage = (
            None if outcome.gate_pass else fact.get("first_failed_stage")
        )
        path = (
            Path(str(row.get("candidate_path"))) if row.get("candidate_path") else None
        )
        if outcome.gate_pass and (
            path is None
            or not path.is_file()
            or not row.get("candidate_sha256")
            or _sha(path.read_bytes()) != row["candidate_sha256"]
        ):
            path = None
        # A queue attempt is not bound to a release here, so its starts are
        # not measured; the listed dates are still checked.
        _judge(outcome, unit, path, (texts or {}).get(unit["citation"]), starts)
        outcomes.append(outcome)
    return outcomes, {"left_out": left_out, "matched": len(first)}


# -- row, comparison, ledger, site file ---------------------------------------------------


def fold_row(
    reference: Reference,
    outcomes: Sequence[UnitOutcome],
    *,
    origin: str,
    encoder: Mapping[str, str],
    run_date: str,
    run_id: str,
    manifest_sha256: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One ledger row from the unit outcomes of one runtime."""
    if origin not in ORIGINS:
        raise ReferenceError(f"origin must be one of {ORIGINS}")
    if [o.citation for o in outcomes] != reference.citations:
        raise ReferenceError("outcomes must list every reference unit in order")
    measured = [o for o in outcomes if o.measured]
    computed = [o for o in measured if not o.control]
    controls = [o for o in measured if o.control]
    by_kind: dict[str, dict[str, int]] = {}
    for unit, outcome in zip(reference.units, outcomes):
        cell = by_kind.setdefault(
            unit["kind"], {"units": 0, "measured": 0, "gate_passes": 0, "correct": 0}
        )
        cell["units"] += 1
        if outcome.measured:
            cell["measured"] += 1
            cell["gate_passes"] += int(outcome.gate_pass)
            cell["correct"] += int(bool(outcome.correct))
    findings: dict[str, int] = {}
    for outcome in measured:
        for finding in outcome.findings:
            findings[finding["check"]] = findings.get(finding["check"], 0) + 1
    return {
        "schema": ROW_SCHEMA,
        "suite": reference.suite,
        "reference_sha256": reference.sha256,
        "manifest_sha256": manifest_sha256,
        "unit_set_sha256": reference.unit_set_sha256(),
        "origin": origin,
        "run_id": run_id,
        "run_date": run_date,
        "encoder": {"version": encoder["version"], "commit": encoder["commit"]},
        "runner": {
            "name": reference.pins["runner"]["name"],
            "backend": reference.pins["runner"]["backend"],
            "model": reference.pins["runner"]["model"],
        },
        "units": len(outcomes),
        "units_measured": len(measured),
        "context_incomplete": sum(
            o.status == CHECK_CONTEXT_INCOMPLETE for o in outcomes
        ),
        "attempts": sum(o.attempts for o in outcomes),
        "infra_attempts": sum(o.infra_attempts for o in outcomes),
        "gate_passes": sum(o.gate_pass for o in measured),
        "substantive_passes": sum(o.substantive for o in measured),
        "reviewer_yes": sum(o.gate_pass and o.reviewer_yes for o in measured),
        "audit_findings": sum(len(o.findings) for o in measured),
        "audit_findings_by_check": dict(sorted(findings.items())),
        "wrong_passes": sum(o.wrong_pass for o in measured),
        "audit_unmeasured": sum(o.audit_unmeasured for o in measured),
        "computed": {
            "units": sum(1 for o in outcomes if not o.control),
            "measured": len(computed),
            "correct": sum(bool(o.correct) for o in computed),
        },
        "controls": {
            "units": sum(1 for o in outcomes if o.control),
            "measured": len(controls),
            "refused_correctly": sum(bool(o.correct) for o in controls),
        },
        "correct": sum(bool(o.correct) for o in measured),
        "panel": reference.panel,
        "starts": _starts_block(reference, measured),
        "minutes": round(sum(o.wall_seconds for o in outcomes) / 60.0, 1),
        "by_kind": by_kind,
        "per_unit": [o.to_json() for o in outcomes],
        "comparison": None,
        **dict(extra or {}),
    }


def _starts_block(
    reference: Reference, measured: Sequence[UnitOutcome]
) -> dict[str, Any] | None:
    """The start audit of a row (``None``: the reference states no starts).

    A refused unit is always measured, a gate pass perhaps not. So a count that
    leaves out the unmeasured passes would show too few correct units. The row
    gives ``correct_v2`` only when every gate pass was measured.
    """
    if reference.starts is None:
        return None
    passes = [o for o in measured if o.gate_pass]
    audits = [o.starts for o in passes if o.starts is not None]
    checks: dict[str, int] = {}
    reasons: dict[str, int] = {}
    for audit in audits:
        for finding in audit.findings:
            checks[finding["check"]] = checks.get(finding["check"], 0) + 1
        if audit.not_measured:
            reasons[audit.not_measured] = reasons.get(audit.not_measured, 0) + 1
    if len(audits) < len(passes):
        reasons["the module could not be read back"] = len(passes) - len(audits)
    return {
        "expectations_sha256": reference.starts_sha256,
        "basis_code": basis_code(),
        "gate_passes": len(passes),
        "gate_passes_measured": len(passes) - sum(reasons.values()),
        "not_measured": dict(sorted(reasons.items())),
        "passes_with_a_finding": sum(bool(a.findings) for a in audits),
        "findings_by_check": dict(sorted(checks.items())),
        "correct_v2": None
        if reasons
        else {
            "correct": sum(bool(o.correct_v2) for o in measured),
            "of": len(measured),
        },
    }


def _paired(
    previous: Mapping[str, Any], row: Mapping[str, Any], key: str
) -> dict[str, Any]:
    before = {u["citation"]: u for u in previous["per_unit"]}
    both_true = fixed = broken = both_false = 0
    for unit in row["per_unit"]:
        old = before.get(unit["citation"])
        if old is None:
            continue
        if key == "gate_pass":
            # The gate result counts for every measured unit, an
            # audit-unmeasured gate pass included.
            if {old["status"], unit["status"]} & UNMEASURED_STATUSES:
                continue
        elif old[key] is None or unit[key] is None:
            continue
        a, b = bool(old[key]), bool(unit[key])
        if a and b:
            both_true += 1
        elif b:
            fixed += 1
        elif a:
            broken += 1
        else:
            both_false += 1
    return {
        "paired_units": both_true + fixed + broken + both_false,
        "both": both_true,
        "fixed": fixed,
        "broken": broken,
        "neither": both_false,
        "mcnemar_exact_p": mcnemar_exact_p(fixed, broken),
    }


def compare_rows(previous: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    """Paired comparison of a row with the previous row (units measured in both)."""
    for key in ("suite", "reference_sha256", "unit_set_sha256"):
        if previous[key] != row[key]:
            raise ReferenceError(
                f"rows differ in {key}; only rows of one reference compare"
            )
    return {
        "previous": {
            "version": previous["encoder"]["version"],
            "commit": previous["encoder"]["commit"],
            "origin": previous["origin"],
            "run_id": previous["run_id"],
        },
        # A stored row ran under the queue (signing supervisor, queue
        # reviewer settings); a run row under the verification-only wrapper
        # of an installed runtime; a kit row under the kit's own runner.
        "origins": [previous["origin"], row["origin"]],
        "cross_origin": previous["origin"] != row["origin"],
        "gate_pass": _paired(previous, row, "gate_pass"),
        "correct": _paired(previous, row, "correct"),
        "correct_v2": _paired_starts(previous, row),
    }


def _paired_starts(
    previous: Mapping[str, Any], row: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The pairs on ``correct_v2``.

    ``None`` when a row has no start audit, has other start expectations, or
    has an unmeasured gate pass: such a pair could only lose units.

    ``same_basis_code`` is false when another version of the rule decided the
    basis in one of the rows. The rule can then be the difference: fold the
    stored run again before reading it.
    """
    old, new = previous.get("starts"), row.get("starts")
    if not old or not new or old["expectations_sha256"] != new["expectations_sha256"]:
        return None
    if old["correct_v2"] is None or new["correct_v2"] is None:
        return None
    return {
        **_paired(previous, row, "correct_v2"),
        "same_basis_code": old["basis_code"]["rule_sha256"]
        == new["basis_code"]["rule_sha256"],
    }


def _numbered(name: str, slug: str) -> bool:
    """Whether a folder name is ``<slug>.<number>`` (an infra or aborted copy).

    Same rule as ``_numbered`` in ``scripts/encodebench_reference/run_reference.py``."""
    stem, dot, number = name.rpartition(".")
    return bool(dot) and stem == slug and number.isdigit()


def _version_key(version: str) -> tuple[int, ...]:
    parts = str(version).split(".")
    if not all(p.isdigit() for p in parts):
        raise ReferenceError(f"encoder version must be numeric dotted: {version!r}")
    return tuple(int(p) for p in parts)


def read_ledger(path: Path) -> list[dict[str, Any]]:
    """Rows of a ledger file (missing file: no rows)."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("schema") != ROW_SCHEMA:
            raise ReferenceError(f"{path}:{number}: not a reference row")
        rows.append(row)
    return rows


def previous_row(
    rows: Sequence[Mapping[str, Any]],
    row: Mapping[str, Any],
    *,
    run_id: str | None = None,
) -> Mapping[str, Any] | None:
    """The row to compare with: the named run, or the last earlier runtime.

    Without ``run_id``: the ledger row of the highest earlier encoder version
    of the same reference, a ``run`` row before a ``stored`` one, then the row
    with the most measured units, then the one added last. A ``kit``
    row is used only by name, because an arm can be a draft that never became
    a runtime, or can carry an option that no runtime has.
    """
    same = [r for r in rows if r["reference_sha256"] == row["reference_sha256"]]
    if run_id is not None:
        named = [r for r in same if r["run_id"] == run_id]
        if not named:
            raise ReferenceError(f"the ledger has no run {run_id!r} of this reference")
        return named[-1]
    earlier = [
        r
        for r in same
        if r["origin"] != "kit"
        and _version_key(r["encoder"]["version"])
        < _version_key(row["encoder"]["version"])
    ]
    if not earlier:
        return None
    best = max(_version_key(r["encoder"]["version"]) for r in earlier)
    candidates = [r for r in earlier if _version_key(r["encoder"]["version"]) == best]
    runs = [r for r in candidates if r["origin"] == "run"]
    # max keeps the first of equals, so read the ledger from its end.
    return max(reversed(runs or candidates), key=lambda r: r["units_measured"])


def append_ledger(path: Path, row: Mapping[str, Any]) -> None:
    """Append a row; one row per (reference, encoder commit, run id).

    Several runs of one encoder are several rows, so the spread between runs
    stays visible. A run id names one run of one encoder: the same id with
    another commit is refused as well.
    """
    for existing in read_ledger(path):
        if (existing["reference_sha256"], existing["run_id"]) != (
            row["reference_sha256"],
            row["run_id"],
        ):
            continue
        if existing["encoder"]["commit"] != row["encoder"]["commit"]:
            raise ReferenceError(
                f"the ledger has run {row['run_id']!r} with encoder commit "
                f"{existing['encoder']['commit']}; one run is one encoder"
            )
        raise ReferenceError(
            f"the ledger already has run {row['run_id']!r} of encoder commit "
            f"{row['encoder']['commit']}; a repeat is a new run with its own id"
        )
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _public_comparison(comparison: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The comparison without the local run id and commit of the other row."""
    if comparison is None:
        return None
    if "kit" in comparison["origins"]:
        raise ReferenceError(
            "the row is compared with a kit arm; a site point compares runtimes"
        )
    previous = comparison["previous"]
    return {
        # The site file does not hold the start audit yet.
        **{k: v for k, v in comparison.items() if k != "correct_v2"},
        "previous": {k: previous[k] for k in ("version", "origin")},
    }


def site_run_record(
    row: Mapping[str, Any], *, published: str, publish_local_unsigned: bool = False
) -> dict[str, Any]:
    """The ``encodebench.org/run/v1`` suite-run file of a complete run row.

    A row with units that were not measured (a stored seed, an interrupted
    run) is refused: a suite-run point covers every unit of the suite.
    Reference rows are local, unsigned measurements: as the local A/B path,
    the file is refused unless ``publish_local_unsigned`` is set, and it is
    labelled a local run.
    """
    if not publish_local_unsigned:
        raise ReferenceError(
            "refusing to publish a local-unsigned reference row; pass "
            "publish_local_unsigned to publish it labelled as a local run"
        )
    if row["origin"] == "kit":
        raise ReferenceError("a kit arm is no installed runtime; it has no site point")
    if row["units_measured"] != row["units"]:
        raise ReferenceError(
            f"{row['units'] - row['units_measured']} units were not measured; a site "
            "suite-run point needs every unit"
        )
    profile: dict[str, int] = {}
    for unit in row["per_unit"]:
        if unit["gate_pass"]:
            continue
        stage = unit["first_failed_stage"]
        if stage not in SITE_PROFILE_STAGES:
            stage = "unlocated"
        profile[stage] = profile.get(stage, 0) + 1
    return {
        "schema": SITE_RUN_SCHEMA,
        "id": f"{row['suite']}-{row['encoder']['version']}",
        "published": published,
        "evidence": LOCAL_UNSIGNED_EVIDENCE,
        "label": "local run (unsigned local measurement)",
        "suite": {
            "name": row["suite"],
            "units": row["units"],
            "unit_set_sha256": row["unit_set_sha256"],
        },
        "runner": dict(row["runner"]),
        "reps": 1,
        "kind": "suite-run",
        "encoder": dict(row["encoder"]),
        "run_date": row["run_date"],
        "units": row["units"],
        "gate_pass": {"successes": row["gate_passes"], "n": row["units"]},
        "stage_profile": profile,
        "reference": {
            "origin": row["origin"],
            "attempts": row["attempts"],
            "substantive_passes": row["substantive_passes"],
            "reviewer_yes": row["reviewer_yes"],
            "audit_findings": row["audit_findings"],
            "wrong_passes": row["wrong_passes"],
            "controls_refused_correctly": row["controls"]["refused_correctly"],
            "controls": row["controls"]["units"],
            "correct": row["correct"],
            "comparison": _public_comparison(row["comparison"]),
        },
    }
