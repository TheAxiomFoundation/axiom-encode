"""Every version of a multi-version derived rule has a companion case."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness.validator_pipeline import (
    CHECK_TESTS_DERIVED_VERSION_UNTESTED,
    ValidatorPipeline,
    _rule_effective_intervals,
    find_local_dependency_temporal_coverage_issues,
    find_untested_derived_version_issues,
)
from axiom_encode.prompts.encoder import ENCODER_PROMPT

PIPELINE = object.__new__(ValidatorPipeline)
P = "us-xx:statutes/1/2#"
TWO = [
    {"effective_from": "2025-01-01", "formula": "income * 0.1"},
    {"effective_from": "2026-07-01", "formula": "income - 100"},
]


def _module(versions: list[dict], *, kind: str = "derived", **extra) -> str:
    rule = {"name": "tax", "kind": kind, "dtype": "Money", "versions": versions}
    return yaml.safe_dump(
        {"format": "rulespec/v1", "rules": [{**rule, **extra}]}, sort_keys=False
    )


def _case(period: object, key: str = f"{P}tax", value: object = 5) -> dict:
    return {"name": "case", "period": period, "input": {}, "output": {key: value}}


def _year(start: str, end: str) -> dict:
    return {"period_kind": "tax_year", "start": start, "end": end}


def _untested(content: str, cases: list) -> list[str]:
    issues = find_untested_derived_version_issues(
        content, cases, coerce_period=PIPELINE._coerce_rulespec_period
    )
    assert {issue.check for issue in issues} <= {
        CHECK_TESTS_DERIVED_VERSION_UNTESTED.id
    }
    return [issue.subject.field for issue in issues]


def test_known_bad_a_version_with_no_case_is_refused():
    """Known bad: a rule passed when its cases covered one version only."""
    module = _module(TWO)
    assert _untested(module, [_case("2025-03")]) == ["versions[1]"]
    assert _untested(module, [_case("2026-07")]) == ["versions[0]"]
    assert _untested(module, []) == ["versions[0]", "versions[1]"]
    assert _untested(module, [_case("2025-03"), _case("2026-07")]) == []
    (issue,) = find_untested_derived_version_issues(
        module, [_case("2026-07")], coerce_period=PIPELINE._coerce_rulespec_period
    )
    assert "on or after 2025-01-01 and on or before 2026-06-30" in issue
    assert issue.subject.rule == "tax"


def test_the_first_day_of_the_period_picks_the_version():
    first = _case(_year("2025-01-01", "2025-12-31"))
    # The year holds the first day of version 2, but the engine reads version 1.
    crossing = _case(_year("2026-01-01", "2026-12-31"))
    assert _untested(_module(TWO), [first, crossing]) == ["versions[1]"]
    assert _untested(_module(TWO), [first, _case(date(2026, 6, 30))]) == ["versions[1]"]
    assert _untested(_module(TWO), [first, _case(date(2026, 7, 1))]) == []
    # A case after an end date, or in a gap between versions, tests no version.
    ended = [{**TWO[0], "effective_to": "2025-12-31"}, TWO[1]]
    assert _untested(_module(ended), [_case("2026-02"), _case("2026-08")]) == [
        "versions[0]"
    ]


@pytest.mark.parametrize(
    "case",
    [
        _case("2026-08", key=f"{P}other"),
        _case("2026-08", key=f"{P}tax_before_credits"),
        _case("2026-08", value=None),
        _case("2026-08", value=[]),
        _case(2026),
        _case("August 2026"),
        {"name": "no period", "output": {f"{P}tax": 5}},
        {"name": "no output", "period": "2026-08"},
        {**_case("2026-08"), "expected_refusal": True},
        "no mapping",
    ],
)
def test_a_case_that_asserts_nothing_there_does_not_count(case):
    assert _untested(_module(TWO), [_case("2025-03"), case]) == ["versions[1]"]


def test_rules_with_one_version_and_parameters_need_no_case_for_each_version():
    assert _untested(_module(TWO[:1]), []) == []
    assert _untested(_module(TWO, kind="parameter"), []) == []
    assert _untested("format: rulespec/v1\nrules: 5\n", []) == []
    assert _untested("[", []) == []


def test_from_and_to_give_the_same_intervals_as_the_long_names():
    """Known bad: a `from`/`to` rule had no interval, so no date check ran."""
    long = [
        {"effective_from": "2025-01-01", "effective_to": "2025-12-31", "formula": "1"},
        {"effective_from": "2026-01-01", "formula": "2"},
    ]
    short = [
        {"from": "2025-01-01", "to": "2025-12-31", "formula": "1"},
        {"from": date(2026, 1, 1), "to": None, "formula": "2"},
    ]
    mixed = [{"from": "2025-01-01", "effective_to": "2025-12-31"}, short[1]]
    expected = [
        (0, date(2025, 1, 1), date(2025, 12, 31)),
        (1, date(2026, 1, 1), None),
    ]
    for versions in (long, short, mixed):
        intervals = _rule_effective_intervals({"versions": versions})
        assert [(i, first, last) for i, _, first, last in intervals] == expected
    assert _untested(_module(short), [_case("2026-03")]) == ["versions[0]"]


def test_the_temporal_check_reads_from_and_to():
    content = """\
format: rulespec/v1
rules:
  - name: rate
    kind: parameter
    versions:
      - from: '2026-01-01'
        to: '2026-12-31'
        formula: 0.02
  - name: tax
    kind: derived
    versions:
      - from: '2026-01-01'
        formula: rate * income
"""
    (issue,) = find_local_dependency_temporal_coverage_issues(content)
    assert "2026-01-01 through 2026-12-31" in issue


def test_only_a_new_candidate_is_checked():
    """`validate` gives no source metadata: modules already landed stay as they are."""

    def checks(source_metadata: dict | None) -> list[str]:
        pipeline = object.__new__(ValidatorPipeline)
        pipeline.source_metadata = source_metadata
        issues = pipeline._companion_test_payload_issues(
            _module(TWO),
            [_case("2025-03")],
            rules_file=Path("us-xx/statutes/1/2.yaml"),
            strict_layout_checks=False,
        )
        return [getattr(issue, "check", None) for issue in issues]

    assert CHECK_TESTS_DERIVED_VERSION_UNTESTED.id in checks({"source_attestation": {}})
    assert CHECK_TESTS_DERIVED_VERSION_UNTESTED.id not in checks(None)


def test_the_prompts_and_the_coverage_error_give_the_same_advice():
    """Known bad: the error asked for a later version that the prompt forbade."""
    eval_prompt = Path(evals.__file__).read_text(encoding="utf-8")
    for prompt in (ENCODER_PROMPT, eval_prompt):
        text = " ".join(prompt.split())
        assert "does not yet support period-selecting" not in text
        assert (
            "except when the source replaces the whole computation from a date "
            "that it states"
        ) in text
        assert "its `period` starts on a day inside that version" in text
    content = _module(TWO[:1]).replace("income * 0.1", "rate * income")
    content += (
        "- name: rate\n  kind: parameter\n  versions:\n"
        "  - effective_from: '2026-01-01'\n    formula: '0.1'\n"
    )
    (issue,) = find_local_dependency_temporal_coverage_issues(content)
    assert (
        "Only when the source replaces the whole computation from a date that it "
        "states, add a later derived version, with a companion case"
    ) in issue
