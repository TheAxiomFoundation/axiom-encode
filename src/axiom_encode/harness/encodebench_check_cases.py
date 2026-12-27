"""Check cases: stored modules with the answer that one validator check must give.

No model and no engine. An index lists the cases by digest and stands in Git; the
modules, tests and source texts stay in a local bundle, one folder per case::

    <bundle>/<case id>/module.yaml
    <bundle>/<case id>/tests.yaml     only for a check that reads the tests
    <bundle>/<case id>/source.txt

Three families of checks can run. The paired-case check reads module, tests and
source. The other two also need the corpus release, because they read the row of
the unit as the encoder does. A start-basis case names the one start that it is
about. An empty-module case has a module without rules: it asks if the check
believes the claim that the unit states nothing to compute.

A case is ``active`` or ``known_open``. An active case fails when the check gives
the other answer. A known open case shows a defect that is not fixed: the wrong
answer is counted, and the right answer fails with "set the case to active", so a
fix cannot pass without a change of the index.
"""

from __future__ import annotations

import functools
import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from axiom_encode import __version__
from axiom_encode.corpus_resolver import resolve_local_corpus_source
from axiom_encode.harness import (
    non_computational,
    source_completeness,
    start_date_evidence,
)
from axiom_encode.harness import validator_pipeline as pipeline
from axiom_encode.harness.encodebench_starts import BoundRelease, is_calendar_date
from axiom_encode.harness.publisher_history_notes import corpus_publisher_history_notes

INDEX_SCHEMA = "axiom-encode/encodebench-check-cases/v1"

PAIRED_CASES = "complete-source-unit:tests/exception-pair-missing"
START_CHECKS = (
    start_date_evidence.CHECK_START_WITHOUT_BASIS.id,
    start_date_evidence.CHECK_SNAPSHOT_START_WITH_STATED_DATE.id,
)
EMPTY_MODULE = non_computational.CHECK_NON_COMPUTATIONAL_UNPROVEN.id
#: These read the row of the unit in the corpus release.
RELEASE_CHECKS = (*START_CHECKS, EMPTY_MODULE)
CHECKS = (PAIRED_CASES, *RELEASE_CHECKS)

ACCEPT, REFUSE = "accept", "refuse"
ACTIVE, KNOWN_OPEN = "active", "known_open"
PASS, FAIL, OPEN = "pass", "fail", "open"
FIXED = "fixed: set the case to active"
#: Results that make the command fail.
BAD = (FAIL, FIXED)

_ID = re.compile(r"[a-z0-9][a-z0-9.-]*")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_NOT_RUN = (
    "[complete-source-unit:unanalyzable]",
    "[complete-source-unit:authoritative-source]",
)
_FILES = {"module": "module.yaml", "tests": "tests.yaml", "source": "source.txt"}


class CheckCaseError(ValueError):
    """An index or a bundle that cannot be used."""


@dataclass(frozen=True)
class CheckCase:
    case_id: str
    citation: str
    check: str
    expect: str
    status: str
    start: str | None
    fix: int | None
    issue: int | None
    digests: Mapping[str, str]


@dataclass(frozen=True)
class CheckIndex:
    cases: tuple[CheckCase, ...]
    #: ``release`` and ``release_content_sha256``, for ``RELEASE_CHECKS``.
    corpus: Mapping[str, str] | None
    sha256: str


def _need(condition: bool, where: str, message: str) -> None:
    if not condition:
        raise CheckCaseError(f"{where}: {message}")


def _yaml(text: str, where: str) -> Any:
    """One YAML text; a repeated key is an error, as in the validator."""
    try:
        return pipeline._safe_load_unique_keys(text)
    except (yaml.YAMLError, ValueError) as exc:
        raise CheckCaseError(f"{where}: not readable as YAML: {exc}") from exc


def _keys(value: Any, where: str, required: set[str], optional: set[str]) -> dict:
    _need(isinstance(value, dict), where, "expected a mapping")
    unknown = set(value) - required - optional
    _need(not unknown, where, f"unknown keys {sorted(map(str, unknown))}")
    missing = required - set(value)
    _need(not missing, where, f"missing {sorted(missing)}")
    return value


def _number(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _parse_case(value: Any, where: str) -> CheckCase:
    value = _keys(
        value,
        where,
        {"id", "citation", "check", "expect", "status", "inputs", "labels"},
        {"start", "tracking"},
    )
    case_id, check = value["id"], value["check"]
    _need(
        isinstance(case_id, str) and _ID.fullmatch(case_id) is not None,
        where,
        "id: small letters, digits, dot and hyphen only",
    )
    where = f"case {case_id}"
    _need(
        isinstance(value["citation"], str) and value["citation"].strip() != "",
        where,
        "citation: expected a text",
    )
    _need(check in CHECKS, where, f"check {check!r} has no runner")
    _need(value["expect"] in (ACCEPT, REFUSE), where, "expect: accept or refuse")
    _need(value["status"] in (ACTIVE, KNOWN_OPEN), where, "status: active, known_open")

    start = value.get("start")
    if check in START_CHECKS:
        _need(is_calendar_date(start), where, "start: a start check needs one date")
    else:
        _need(start is None, where, "start: only for a start check")

    tracking = _keys(value.get("tracking", {}), where, set(), {"issue", "fix"})
    issue, fix = tracking.get("issue"), tracking.get("fix")
    for name, number in (("issue", issue), ("fix", fix)):
        _need(number is None or _number(number), where, f"tracking.{name}: a number")
    if value["status"] == KNOWN_OPEN:
        _need(issue is not None, where, "a known open case needs tracking.issue")

    files = {"module_sha256", "source_sha256"}
    if check == PAIRED_CASES:
        files.add("tests_sha256")
    inputs = _keys(value["inputs"], where, files, {"policy_commit"})
    for name in files:
        _need(
            isinstance(inputs[name], str)
            and _HEX64.fullmatch(inputs[name]) is not None,
            where,
            f"inputs.{name}: a sha256",
        )
    commit = inputs.get("policy_commit")
    _need(
        commit is None
        or (isinstance(commit, str) and _HEX40.fullmatch(commit) is not None),
        where,
        "inputs.policy_commit: a commit",
    )

    labels = _keys(value["labels"], where, {"from"}, {"readers", "read_on"})
    if labels["from"] == "readers":
        _need(
            _number(labels.get("readers")) and labels["readers"] >= 2,
            where,
            "labels: two readers or more",
        )
        _need(is_calendar_date(labels.get("read_on")), where, "labels.read_on: a date")
    else:
        _need(
            labels == {"from": "code_case"},
            where,
            "labels.from: readers, or code_case alone",
        )
    return CheckCase(
        case_id=case_id,
        citation=value["citation"],
        check=check,
        expect=value["expect"],
        status=value["status"],
        start=start,
        fix=fix,
        issue=issue,
        digests={name.removesuffix("_sha256"): inputs[name] for name in files},
    )


def load_index(path: Path) -> CheckIndex:
    raw = Path(path).read_bytes()
    data = _keys(
        _yaml(raw.decode("utf-8"), str(path)),
        str(path),
        {"schema", "cases"},
        {"corpus"},
    )
    _need(data["schema"] == INDEX_SCHEMA, str(path), f"schema is not {INDEX_SCHEMA}")
    _need(isinstance(data["cases"], list) and data["cases"], str(path), "no cases")
    cases = tuple(
        _parse_case(value, f"{path}: case {number}")
        for number, value in enumerate(data["cases"], start=1)
    )
    repeated = [i for i, n in Counter(c.case_id for c in cases).items() if n > 1]
    _need(not repeated, str(path), f"repeated ids {repeated}")
    judged = Counter(
        (c.citation, c.check, c.start, *sorted(c.digests.values())) for c in cases
    )
    _need(max(judged.values()) == 1, str(path), "one judgment stands twice")
    corpus = data.get("corpus")
    if corpus is not None:
        names = {"release", "release_content_sha256"}
        _keys(corpus, f"{path}: corpus", names, set())
        _need(
            all(isinstance(corpus[name], str) for name in names),
            f"{path}: corpus",
            "expected texts",
        )
    _need(
        corpus is not None or all(c.check not in RELEASE_CHECKS for c in cases),
        str(path),
        "a start or empty-module check needs the corpus release",
    )
    return CheckIndex(cases, corpus, hashlib.sha256(raw).hexdigest())


def _files_of(case: CheckCase, bundle: Path) -> dict[str, str]:
    """The texts of a case, only with the digests of the index."""
    texts = {}
    for name, digest in sorted(case.digests.items()):
        path = Path(bundle) / case.case_id / _FILES[name]
        _need(
            path.is_file(), f"case {case.case_id}", f"no {_FILES[name]} in the bundle"
        )
        raw = path.read_bytes()
        _need(
            hashlib.sha256(raw).hexdigest() == digest,
            f"case {case.case_id}",
            f"{_FILES[name]} is another file than the index names",
        )
        texts[name] = raw.decode("utf-8")
    return texts


def _findings(
    case: CheckCase, module: str, source: str, tests: Sequence[Any], **row: Any
) -> int:
    """How often the validator's analysis of the unit reports the case's check."""
    profile = pipeline._numeric_profile_for_citation_path(case.citation)
    bindings = pipeline.collect_artifact_numeric_bindings(
        module,
        extract_named_scalars=pipeline.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = source_completeness.analyze_complete_source_unit(
        module,
        source,
        corpus_citation_path=case.citation,
        test_cases=tests,
        extract_numeric_occurrences=functools.partial(
            pipeline.extract_typed_numeric_inventory_occurrences_from_text,
            profile=profile,
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            pipeline.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=pipeline.extract_named_scalar_occurrences,
        numeric_value_is_grounded=pipeline.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
        **row,
    )
    # These two say that the analysis did not run, so no finding means nothing.
    not_run = [str(i) for i in analysis.issues if str(i).startswith(_NOT_RUN)]
    _need(not not_run, f"case {case.case_id}", f"the check did not run: {not_run[:1]}")
    return sum(str(getattr(i, "check", "")) == case.check for i in analysis.issues)


def _paired_case_findings(case: CheckCase, texts: Mapping[str, str]) -> int:
    where = f"case {case.case_id}"
    module = texts["module"]
    payload = _yaml(module, f"{where}: module")
    _need(
        not (isinstance(payload, dict) and payload.get("imports")),
        where,
        "the module has imports, and this check follows them",
    )
    tests = _yaml(texts["tests"], f"{where}: tests")
    if isinstance(tests, dict):
        tests = tests.get("cases")  # the validator reads both forms
    _need(isinstance(tests, list) and tests, where, "the tests are no list of cases")
    return _findings(case, module, texts["source"], tests)


def _row_and_payload(
    case: CheckCase, texts: Mapping[str, str], release: BoundRelease
) -> tuple[Any, dict[str, Any]]:
    """The unit's row in the release, with the case's text, and the module."""
    where = f"case {case.case_id}"
    _need(not isinstance(release, str), where, f"needs the corpus: {release}")
    resolved = resolve_local_corpus_source(case.citation, release)
    _need(
        resolved.body == texts["source"], where, "the release has another source text"
    )
    payload = _yaml(texts["module"], f"{where}: module")
    _need(
        isinstance(payload, dict) and payload.get("format") == "rulespec/v1",
        where,
        "the module is no rulespec/v1, so the validator does not run this check",
    )
    return resolved, payload


def _empty_module_findings(
    case: CheckCase, texts: Mapping[str, str], release: BoundRelease
) -> int:
    resolved, payload = _row_and_payload(case, texts, release)
    _need(
        non_computational.is_empty_module_claim(payload),
        f"case {case.case_id}",
        "the module has a rule or a deferral, so it makes no such claim",
    )
    return _findings(
        case,
        texts["module"],
        resolved.body,
        (),
        unit_heading=non_computational.corpus_unit_heading(case.citation, release),
        sibling_headings=non_computational.corpus_sibling_headings(
            case.citation, release
        ),
    )


def _start_findings(
    case: CheckCase, texts: Mapping[str, str], release: BoundRelease
) -> int:
    where = f"case {case.case_id}"
    resolved, payload = _row_and_payload(case, texts, release)
    source = texts["source"]
    evidence = start_date_evidence.candidate_start_date_evidence(
        case.citation, {"source_attestation": resolved.to_attestation()}, release
    )
    _need(evidence.stated_metadata is not None, where, "the row is not in the release")
    starts = {
        str(record.effective_from)
        for record in start_date_evidence.module_start_bases(
            payload, source, evidence=evidence, raw_content=texts["module"]
        )
    }
    _need(case.start in starts, where, f"the module has no start {case.start}")
    if corpus_publisher_history_notes(case.citation, release) is not None:
        # The validator leaves such a unit out of the rule.
        return 0
    issues = start_date_evidence.start_basis_issues(
        payload,
        source,
        corpus_citation_path=case.citation,
        evidence=evidence,
        raw_content=texts["module"],
    )
    return sum(
        str(issue.check) == case.check and str(issue.found) == case.start
        for issue in issues
    )


def result_of(case: CheckCase, answer: str) -> str:
    right = answer == case.expect
    if case.status == ACTIVE:
        return PASS if right else FAIL
    return FIXED if right else OPEN


def run_case(case: CheckCase, bundle: Path, release: BoundRelease) -> dict[str, Any]:
    texts = _files_of(case, bundle)
    if case.check == PAIRED_CASES:
        findings = _paired_case_findings(case, texts)
    elif case.check == EMPTY_MODULE:
        findings = _empty_module_findings(case, texts, release)
    else:
        findings = _start_findings(case, texts, release)
    answer = REFUSE if findings else ACCEPT
    return {
        "id": case.case_id,
        "check": case.check,
        "expect": case.expect,
        "answer": answer,
        "result": result_of(case, answer),
        "issue": case.issue,
        "fix": case.fix,
    }


def summary(index: CheckIndex, lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    checks: dict[str, dict[str, Counter]] = {}
    for line in lines:
        by_answer = checks.setdefault(
            line["check"], {ACCEPT: Counter(), REFUSE: Counter()}
        )
        by_answer[line["expect"]][line["result"]] += 1
    return {
        "checked_with": __version__,
        "index_sha256": index.sha256,
        "cases": len(lines),
        "results": dict(Counter(line["result"] for line in lines)),
        "must": {
            check: {expect: dict(n) for expect, n in groups.items() if n}
            for check, groups in sorted(checks.items())
        },
        "failed": [line["id"] for line in lines if line["result"] in BAD],
        "open_without_a_fix": [
            line["id"]
            for line in lines
            if line["result"] == OPEN and line["fix"] is None
        ],
    }
