"""A rule that states the old amount of a printed increase is refused."""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.harness import old_amount_check as check
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

UNIT = "us-zz/guidance/agency/letter-1/block-1"
TEXT = "The SUA amount increased from $563 to $586 (Attachment I)."
OLD = "complete-source-unit:old-amount/stated"
UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"


def _rule(name, formula, start="2030-10-01", **version):
    return {
        "name": name,
        "kind": "parameter",
        "dtype": "Money",
        "unit": "USD",
        "versions": [{"effective_from": start, "formula": formula, **version}],
    }


def _checks(rules, text=TEXT):
    found = sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
        text,
        corpus_citation_path=UNIT,
        test_cases=[],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    return sorted({issue.check for issue in found if issue.check in (OLD, UNNAMED)})


NEW = _rule("sua", "586")
BARE = {
    "name": "previous_sua",
    "kind": "parameter",
    "dtype": "Money",
    "effective_from": "2030-10-01",
    "formula": "563",
}


@pytest.mark.parametrize(
    ("rules", "found"),
    [
        ([NEW], []),
        # The old amount with the new start, and with any other start.
        ([NEW, _rule("previous_sua", "563")], [OLD]),
        ([NEW, _rule("previous_sua", "563", start="2029-10-01")], [OLD]),
        # A rule without versions, which the engine reads as one version.
        ([NEW, BARE], [OLD]),
        ([NEW, BARE | {"versions": []}], [OLD]),
        ([NEW, BARE | {"versions": None, "formula": "sua"}], []),
        ([NEW, _rule("previous_sua", "563e0")], [OLD]),
        ([NEW, _rule("previous_sua", "5.63E+2")], [OLD]),
        ([NEW, _rule("previous_sua", "5630e-1")], [OLD]),
        ([NEW, _rule("previous_sua", int("9" * 400))], []),
        # A rule that pays the old amount, with and without the new amount.
        ([_rule("sua", "563")], [UNNAMED, OLD]),
        ([NEW, _rule("paid", "if eligible: 563 else: 0")], [OLD]),
        ([NEW, _rule("paid", "max(0, 563.00)")], [OLD]),
        ([NEW, _rule("paid", "max(0,563)")], [OLD]),
        ([NEW, _rule("paid", "min(563,sua)")], [OLD]),
        ([NEW, _rule("paid", "sua # was 563")], []),
        ([NEW, _rule("paid", "if code == '#7': 563 else: 0")], [OLD]),
        ([NEW, _rule("paid", 'if code == "#7": 563 else: 0')], [OLD]),
        ([NEW, _rule("paid", "if code == '563': sua else: 0")], []),
        ([NEW, _rule("paid", 'if code == "563": sua else: 0')], []),
        ([NEW, _rule("paid", 563)], [OLD]),
        ([NEW, _rule("paid", None, values={"1": 563})], [OLD]),
        ([NEW, _rule("paid", None, values=[{"amount": "563"}])], [OLD]),
        # The new amount is left out.
        ([_rule("sua_increases", "1")], [UNNAMED]),
        # A factor, a name, a part of a longer number.
        ([NEW, _rule("yearly", "sua * 563")], []),
        ([NEW, _rule("yearly", "563 * sua")], []),
        ([NEW, _rule("yearly", "sua/563")], []),
        ([NEW, _rule("yearly", "sua_563 + 1563 + 563.5")], []),
        ([NEW, _rule("yearly", "563.5 * sua")], []),
        ([NEW, _rule("yearly", "5634 * sua")], []),
        ([NEW, _rule("flag", True)], []),
    ],
)
def test_the_old_amount_is_refused(rules, found):
    assert _checks(rules) == found


def test_an_old_amount_with_a_comma_or_cents():
    text = "The maximum shelter deduction will increase from $1,563.50 to $1,586."
    assert _checks([_rule("limit", "1586"), _rule("old", "1563.50")], text) == [OLD]
    assert _checks([_rule("limit", "1586"), _rule("old", "1_563.5")], text) == [OLD]
    assert _checks([_rule("limit", "1586"), _rule("old", "1,563.50")], text) == [OLD]


def test_an_old_amount_with_a_comma_and_no_cents():
    text = "The maximum shelter deduction will increase from $1,563 to $1,586."
    assert _checks([_rule("limit", "1586"), _rule("old", "1,563")], text) == [OLD]


def test_an_amount_that_the_unit_prints_at_another_place_may_be_stated():
    text = TEXT + " The LUA amount increased from $500 to $563."
    assert _checks([NEW, _rule("lua", "563")], text) == []
    assert _checks([NEW], text) == [UNNAMED]


@pytest.mark.parametrize(
    "text",
    [
        "The SUA costs from $563 to $586 a month.",
        "The SUA amount decreased from $586 to $563.",
    ],
)
def test_other_pairs_ask_for_both_amounts(text):
    assert _checks([NEW], text) == [UNNAMED]
    assert _checks([NEW, _rule("other", "563")], text) == []


def test_a_truth_value_is_no_amount():
    text = "The TUA amount increased from $1 to $2."
    assert _checks([_rule("tua", "2"), _rule("flag", True)], text) == []
    assert _checks([_rule("tua", "2"), _rule("old", "1")], text) == [OLD]


def test_one_issue_per_rule_names_the_rule_and_the_amount():
    rule = _rule("previous_sua", "563")
    rule["versions"] *= 2
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]})

    class Item:
        rule = check.RULE_OLD_AMOUNT
        span = (TEXT.index("$563"), TEXT.index("$563") + 4)

    class Other(Item):
        rule = "another-rule"

    assert not check.old_amount_issues(
        content, TEXT, [Other()], [586.0], corpus_citation_path=UNIT
    )
    issues = check.old_amount_issues(
        content, TEXT, [Item()], [586.0], corpus_citation_path=UNIT
    )
    assert len(issues) == 1
    assert "`previous_sua` states 563" in issues[0]
    assert issues[0].subject.citation == UNIT


@pytest.mark.parametrize(
    "content", ["", "[", "rules: 3", "rules: [3, {versions: 4}, {versions: [5]}]", "[]"]
)
def test_a_module_without_rules_has_no_finding(content):
    class Item:
        rule = check.RULE_OLD_AMOUNT
        span = (TEXT.index("$563"), TEXT.index("$563") + 4)

    assert not check.old_amount_issues(
        content, TEXT, [Item()], [], corpus_citation_path=UNIT
    )
