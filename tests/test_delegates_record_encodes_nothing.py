"""A ``delegates`` record names an authority. It encodes no rule and no branch."""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.harness.non_computational import (
    CHECK_NON_COMPUTATIONAL_UNPROVEN,
    has_no_rules,
    is_deferred_only_module,
    is_empty_module_claim,
    zero_rule_admission_refusal,
)
from axiom_encode.harness.source_completeness import (
    CHECK_DEFERRAL_NO_RULE_FOREIGN_UNIT,
)
from tests.test_source_completeness_fail_closed import _analyze

CITATION = "us/regulation/20/609/4"
UNENCODED = "complete-source-unit:structure/branch-unencoded"
WAGES = "The weekly amount is 30 percent of weekly wages."
STATE_LAW = (
    "The weekly amount for a partial week is the amount determined under the "
    "applicable State law."
)
ONE_BRANCH = f"(b) Partial. {STATE_LAW}\n"
TWO_BRANCHES = f"(a) Total. {WAGES}\n{ONE_BRANCH}"


def _proof(kind: str, excerpt: str) -> dict:
    source = {"corpus_citation_path": CITATION, "excerpt": excerpt}
    atom = {"path": "versions[0].formula", "kind": kind, "source": source}
    return {"proof": {"atoms": [atom]}}


def _money(name: str, label: str, excerpt: str, formula: str) -> dict:
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Money",
        "unit": "USD",
        "period": "Week",
        "source": f"20 CFR 609.4({label})",
        "metadata": _proof("formula", excerpt),
        "versions": [{"effective_from": "1994-01-01", "formula": formula}],
    }


RATE = {
    "name": "weekly_rate",
    "kind": "parameter",
    "dtype": "Decimal",
    "source": "20 CFR 609.4(a)",
    "metadata": _proof("parameter", WAGES),
    "versions": [{"effective_from": "1994-01-01", "formula": "0.30"}],
}
WEEKLY = _money("weekly_amount", "a", WAGES, "weekly_rate * weekly_wages")
SLOT = "state_law_weekly_amount_for_a_partial_week"
PARTIAL = _money("partial_weekly_amount", "b", STATE_LAW, SLOT)


def _record(kind: str = "delegates") -> dict:
    return {
        "name": "state_law_sets_the_partial_amount",
        "kind": "source_relation",
        "source": "20 CFR 609.4(b)",
        "source_relation": {
            "type": kind,
            "target": "us:regulations/20-cfr/609/4/b",
            "excerpt": STATE_LAW,
        },
    }


def _module(rules: list, source: str, deferred: list | None = None) -> str:
    module: dict = {
        "proof_validation": {"required": True},
        "source_verification": {"corpus_citation_path": CITATION},
        "summary": source,
    }
    if deferred:
        module["deferred_outputs"] = deferred
    money = {"entity": "Person", "dtype": "Money", "unit": "USD", "period": "Week"}
    inputs = [{"name": name, **money} for name in ("weekly_wages", SLOT)]
    payload = {"format": "rulespec/v1", "module": module, "inputs": inputs}
    return yaml.safe_dump({**payload, "rules": rules}, sort_keys=False, width=10000)


def _case(inputs: dict, outputs: dict) -> dict:
    return {"name": "week", "period": "2026-01", "input": inputs, "output": outputs}


TOTAL_CASE = _case({"weekly_wages": 100}, {"weekly_amount": 30})
PARTIAL_CASE = _case({SLOT: 200}, {"partial_weekly_amount": 200})


def _checks(rules: list, source: str, cases: list, deferred=None) -> list[str]:
    content = _module(rules, source, deferred)
    return [i.check for i in _analyze(content, source, CITATION, cases).issues]


def test_a_module_with_only_the_record_is_refused():
    checks = _checks([_record()], ONE_BRANCH, [])
    assert CHECK_NON_COMPUTATIONAL_UNPROVEN.id in checks
    assert UNENCODED in checks


def test_a_unit_without_branches_is_refused_too():
    assert CHECK_NON_COMPUTATIONAL_UNPROVEN.id in _checks([_record()], STATE_LAW, [])


def test_the_refusal_names_the_record():
    source = STATE_LAW
    issues = _analyze(_module([_record()], source), source, CITATION, []).issues
    message = next(
        str(i) for i in issues if i.check == CHECK_NON_COMPUTATIONAL_UNPROVEN.id
    )
    assert "`delegates`" in message
    issues = _analyze(_module([], source), source, CITATION, []).issues
    assert all("`delegates`" not in str(i) for i in issues)


def test_the_record_on_a_blank_page_is_the_same_as_an_empty_module():
    page = "This page is intentionally left blank."
    for rules in ([], [_record()]):
        analysis = _analyze(_module(rules, page), page, CITATION, [])
        assert list(analysis.issues) == []
        assert analysis.non_computational is not None
        assert zero_rule_admission_refusal(_module(rules, page)) is not None


def test_a_deferral_of_another_unit_does_not_help():
    foreign = {
        "output": "us:regulations/20-cfr/610/4#other_unit_amount",
        "reason": "Cannot be computed until 20 CFR 610.4 is encoded.",
    }
    for rules in ([], [_record()]):
        content = _module(rules, STATE_LAW, [foreign])
        issues = _analyze(content, STATE_LAW, CITATION, []).issues
        message = next(
            str(i) for i in issues if i.check == CHECK_DEFERRAL_NO_RULE_FOREIGN_UNIT.id
        )
        assert ("`delegates`" in message) is bool(rules)


def test_the_record_does_not_cover_a_branch_beside_a_rule():
    rules = [RATE, WEEKLY]
    assert _checks(rules, TWO_BRANCHES, [TOTAL_CASE]) == [UNENCODED]
    assert _checks([*rules, _record()], TWO_BRANCHES, [TOTAL_CASE]) == [UNENCODED]


def test_a_rule_that_reads_the_state_amount_passes_with_and_without_the_record():
    rules, cases = [RATE, WEEKLY, PARTIAL], [TOTAL_CASE, PARTIAL_CASE]
    assert _checks(rules, TWO_BRANCHES, cases) == []
    assert _checks([*rules, _record()], TWO_BRANCHES, cases) == []


def test_a_restates_record_still_covers_its_branch():
    rules = [RATE, WEEKLY, _record("restates")]
    assert _checks(rules, TWO_BRANCHES, [TOTAL_CASE]) == []


def test_a_deferral_with_the_record_is_a_deferral_only_module():
    deferral = {"module": {"deferred_outputs": [{"output": "x"}]}}
    for rules in ([], [_record()]):
        payload = {"format": "rulespec/v1", "rules": rules, **deferral}
        assert is_deferred_only_module(payload)
        assert not is_empty_module_claim(payload)
        refusal = zero_rule_admission_refusal(yaml.safe_dump(payload))
        assert refusal is not None and "deferred_only" in refusal


@pytest.mark.parametrize(
    ("rules", "expected"),
    [
        (None, True),
        ([], True),
        ([_record()], True),
        ([_record(" Delegates ")], True),
        ([{**_record(), "kind": "Source_Relation"}], True),
        ([_record(), _record("cites")], False),
        ([_record(), {"name": "r", "kind": "data_relation"}], False),
        ([_record(), RATE], False),
        ([_record(), WEEKLY], False),
        ([_record(), {**WEEKLY, "kind": "derived_relation"}], False),
        ([_record("restates")], False),
        ([{**_record(), "kind": "derived"}], False),
        ([{**_record(), "source_relation": "delegates"}], False),
        (["delegates"], False),
        ({}, False),
        ("delegates", False),
    ],
)
def test_has_no_rules(rules, expected):
    assert has_no_rules({"rules": rules}) is expected
