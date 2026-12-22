"""A no-rule module must not pass on a deferral that names another unit only."""

import functools

import pytest
import yaml

from axiom_encode.checks import load_checks
from axiom_encode.harness import evals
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
        # Spellings that no reader reads and that are not the module's target.
        [_entry(f"{MODULE}/block-1.yaml#x")],
        [_entry(f"{MODULE}/Block-1#x")],
        [_entry(f"{MODULE}/block\u20131#x")],
        [_entry(f"{MODULE}/block-1.foo#x")],
        [_entry(MODULE + "#x")],  # the parent page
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
        (
            "us-de/regulation/title-16/9000-food-stamp-program/9041.5",
            "us-de:regulations/title-16/9000-food-stamp-program/9041/5/a#limit",
        ),
        (
            "uk/statute/ukpga/1992/4/section/8",
            "uk:statutes/ukpga/1992/4/8#claimant_condition",
        ),
        ("us/statute/42/1437c\u20131", "us:statutes/42/1437c\u20131/b#plan"),
        ("us/statute/42/1437c\u20131", "us:statutes/42/1437c-1/b#plan"),
        ("us-nc/statute/105/105-153.5", "us-nc:statutes/105/105-153.5/b#other"),
        ("us/rulemaking/90-fr-1/x", "us:policies/rulemaking/90-fr-1/x#y"),
        ("us-nc/statute/105/105-153.5", "us-nc:statutes/105/105-153/5/b#other"),
        ("us/regulation/7/273/6/g", "us:regulations/7-cfr/273/6/g#entry"),
        ("us/regulation/7/273/6/g", "us:regulations/7-cfr/273/6/g/1#entry"),
    ],
)
def test_each_spelling_of_the_own_unit_is_the_own_unit(citation, output):
    assert CHECK not in _found([_entry(output)], citation=citation)


@pytest.mark.parametrize(
    ("citation", "output"),
    [
        (
            "us-de/regulation/title-16/9000-food-stamp-program/9041.5",
            "us-de:regulations/title-16/9000-food-stamp-program/9041/6#x",
        ),
        # Section 17041.5 is not a part of section 17041.
        ("us-ca/statute/rtc/17041", "us-ca:statutes/rtc/17041.5#x"),
        ("us/statute/26/24/c", "us:statutes/26/24/C#x"),
        ("us/rulemaking/90-fr-1/x", "us:policies/90-fr-1/x#y"),
        ("us/statute/26/24/c", "us:statutes/26/24#x"),
        ("us/regulation/7/273/9", "us:regulations/7-cfr/273.9#x"),
        ("us/regulation/7/273/9", "us:regulations/7\u2013cfr/273/9#x"),
    ],
)
def test_another_unit_or_an_unread_spelling_is_refused(citation, output):
    assert CHECK in _found([_entry(output)], citation=citation)


CLAUSE = sc.SourceStructureBranch(
    path=("9",), kind="paragraph", label="(9)", text="x", start=0, end=1
)


def test_a_credited_definition_deferral_is_not_foreign(monkeypatch):
    # `_deferred_coverage` can credit a clause at another file target.
    def credited(*_args, deferred_clauses, **_kwargs):
        deferred_clauses.append(CLAUSE)
        return set(), []

    deferred = [_entry(f"{MODULE}/block-999#x")]
    without = _found(deferred)
    monkeypatch.setattr(sc, "_deferred_coverage", credited)
    # Exactly this refusal goes; an analysis error would add another.
    without.remove(CHECK)
    assert _found(deferred) == without


def test_the_messages_never_offer_a_deferral_and_forbid_an_invented_rule():
    (issue,) = sc._no_rule_foreign_deferral_issues(
        {"module": {"deferred_outputs": [_entry(f"{MODULE}/block-999#x")]}},
        corpus_citation_path=MANUAL,
    )
    check = load_checks()[CHECK]
    manual_fix = evals._MANUAL_OR_FORM_UNIT_ENCODE_FIRST_FIXES[CHECK]
    assert MANUAL in str(issue)
    for text in (str(issue), check.fix, manual_fix):
        assert "Do not invent a rule the source does not state." in text
    assert "No deferral is credited in a manual or form unit" in manual_fix
    assert "or defer" not in f"{issue} {check.requires} {check.fix}"


def test_the_check_is_declared_blocking_and_staged():
    check = load_checks()[CHECK]
    assert check.enforcement == "blocking" and check.gate == "ci"
    assert stage_for_check(check.id, gate=check.gate) == "structure"
