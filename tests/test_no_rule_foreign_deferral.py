"""A no-rule module must not pass on a deferral that names another unit only."""

import functools

import pytest
import yaml

from axiom_encode.checks import load_checks
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.encodebench_stages import stage_for_check
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

CHECK = "complete-source-unit:deferral/no-rule-foreign-unit"
MANUAL = "us-az/manual/des/faa5/shelter-expenses-and-deduction/block-1"
MODULE = "us-az:policies/des/faa5/shelter-expenses-and-deduction"
TEXT = "Shelter\n\nA household that pays rent is eligible for the deduction."
RULE = {
    "name": "pays_rent",
    "kind": "derived",
    "entity": "Household",
    "dtype": "Judgment",
    "period": "Month",
    "versions": [{"effective_from": "2026-01-01", "formula": "household_pays_rent"}],
}


def _found(deferred, *, rules=(), citation=MANUAL, source=TEXT):
    module = {"summary": "probe"}
    if deferred is not None:
        module["deferred_outputs"] = deferred
    content = yaml.safe_dump(
        {"format": "rulespec/v1", "module": module, "rules": list(rules)},
        sort_keys=False,
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return [getattr(issue, "check", None) for issue in analysis.issues]


def _entry(output):
    return {
        "output": output,
        "reason": "Requires the missing deduction from another block.",
        "blocked_by": [output],
    }


@pytest.mark.parametrize(
    "deferred",
    [
        [_entry(f"{MODULE}/block-999#x")],
        [_entry(f"{MODULE}/block-3#shelter_expense_deduction")],
        [_entry("us-az:policies/des/no-such-page/block-1#x")],
        [_entry(f"{MODULE}/block-10#x")],  # a name that only begins like block-1
        [_entry(f"{MODULE}/block-998#x"), _entry(f"{MODULE}/block-999#x")],
        ["not a mapping"],
        [{"reason": "no output"}],
        {"output": f"{MODULE}/block-999#x"},  # not a list: nothing reads it
    ],
)
def test_a_no_rule_module_that_defers_only_elsewhere_is_refused(deferred):
    assert CHECK in _found(deferred)


def test_the_module_without_the_deferral_keeps_its_own_refusal():
    found = _found(None)
    assert CHECK not in found
    assert "complete-source-unit:non-computational/unproven" in found


def test_a_deferral_of_the_own_unit_is_left_to_the_deferral_checks():
    found = _found([_entry(f"{MODULE}/block-1#x")])
    assert CHECK not in found
    assert any(
        str(check).startswith("complete-source-unit:deferral/") for check in found
    )


def test_one_own_entry_is_enough():
    deferred = [_entry(f"{MODULE}/block-999#x"), _entry(f"{MODULE}/block-1#x")]
    assert CHECK not in _found(deferred)


def test_a_module_with_a_rule_is_unchanged():
    assert CHECK not in _found([_entry(f"{MODULE}/block-999#x")], rules=[RULE])


@pytest.mark.parametrize(
    ("citation", "output"),
    [
        (
            "us-de/regulation/title-16/9000-food-stamp-program/9041.5",
            "us-de:regulations/title-16/9000-food-stamp-program/9041/5#time_limit",
        ),
        (
            "us-ne/regulation/title-475/chapter-3/001.03.b",
            "us-ne:regulations/title-475/chapter-3/001/03/b#status_met",
        ),
        ("us/regulation/7/273/6/g", "us:regulations/7-cfr/273/6/g#entry"),
        ("us/regulation/7/273/6/g", "us:regulations/7-cfr/273/6/g/1#entry"),
    ],
)
def test_each_spelling_of_the_own_unit_is_the_own_unit(citation, output):
    assert CHECK not in _found([_entry(output)], citation=citation)


def test_a_dotted_leaf_of_another_unit_is_refused():
    assert CHECK in _found(
        [_entry("us-de:regulations/title-16/9000-food-stamp-program/9041/6#x")],
        citation="us-de/regulation/title-16/9000-food-stamp-program/9041.5",
    )


def test_the_check_is_declared_blocking_and_staged():
    check = load_checks()[CHECK]
    assert check.enforcement == "blocking" and check.gate == "ci"
    assert stage_for_check(check.id, gate=check.gate) == "structure"
