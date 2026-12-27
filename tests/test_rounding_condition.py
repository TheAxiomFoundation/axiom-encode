""" "If it is not a multiple of $50, it shall be rounded" is shown by two amounts.

One that is a multiple already and stays, and one that isn't and is rounded. The rules and
cases are constructed.
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.rounding_condition import roundings_left

CITATION = "us/regulation/99/9999/6"
MODULE = "us:regulations/99/9999/6"
NEAREST = (
    "(b) Rounding. If the amount so determined is not a multiple of $10, it shall be "
    "rounded to the nearest multiple of $10."
)
FORM = "If any {what} is not a multiple of $50, {then} multiple of $50{end}"
LOWEST = "such amount shall be rounded to the next lowest"
SENTENCE = FORM.format(what="amount", then=LOWEST, end=".")
DOWN = "floor(before / step) * step"


def _case(before, after, *, stated="output"):
    case = {"input": {}, "output": {f"{MODULE}#limit": after}}
    if stated:
        prefix = "input." if stated == "input" else ""
        case[stated][f"{MODULE}#{prefix}before"] = before
    return case


def _left(clause, cases, formula=DOWN, output=None):
    """The note of the clause, or None if it is shown."""

    branch = sc.SourceStructureBranch(("b",), "exception-clause", "b", clause, 0, 9)
    branch = replace(branch, required_principal_output=output)
    notes = {}
    left = roundings_left(
        [branch],
        notes=notes,
        principal_rules={
            "limit": {"versions": [{"formula": formula}]},
            "other": {"versions": [{"formula": "1"}]},
        },
        principal_rule_paths={"limit": {("b",)}, "other": {("b",)}},
        asserted_by_rule={"limit": cases},
    )
    assert left in ((), (branch,))
    return notes.get(branch, "") if left else None


BOTH = [_case(100, 100), _case(149.5, 100), _case(250, 250)]


@pytest.mark.parametrize(
    ("clause", "unit"),
    [
        (SENTENCE, 50),
        # 26 USC 32(j)(2)(B)
        (
            "(B) Disqualified income threshold amount If the dollar amount in subsection "
            "(i)(1), after being increased under paragraph (1), is not a multiple of $50, "
            "such amount shall be rounded to the next lowest multiple of $50.",
            50,
        ),
        (
            "(2) ROUNDING.—If any increase determined under subparagraph (A) is not a "
            "multiple of $50, such increase shall be rounded to the next lowest multiple "
            "of $50.",
            50,
        ),
        (
            "If any cost-of-living adjustment is not a multiple of $25, that adjustment "
            "shall be rounded to the next lowest multiple of $25.",
            25,
        ),
        (
            "(D) If any adjustment determined under subparagraph (B) of this paragraph is "
            "not a multiple of $1,000, the adjustment shall be rounded to the next lower "
            "multiple of $1,000.",
            1000,
        ),
        # The benefit base of the Social Security Administration for 2026
        (
            "If the amount so determined is not a multiple of $300, it is rounded to the "
            "nearest multiple of $300.",
            300,
        ),
        (
            "If the amount of any increase under clause (i) is not a multiple of $50,\n"
            "such increase shall be rounded to the next lowest multiple of $50",
            50,
        ),
    ],
)
def test_the_sentence_is_shown_by_two_amounts(clause, unit):
    cases = [_case(2 * unit, 2 * unit), _case(2 * unit + 1, 2 * unit)]
    assert _left(clause, cases) is None
    assert "add no yes/no input" in _left(clause, cases[1:])


@pytest.mark.parametrize(
    "clause",
    [
        # A second condition.
        FORM.format(what="taxpayer is married and any amount", then=LOWEST, end="."),
        FORM.format(what="amount of a married taxpayer", then=LOWEST, end="."),
        "In the case of a joint return, " + SENTENCE,
        FORM.format(what="amount", then=LOWEST, end=", if the taxpayer elects."),
        FORM.format(what="amount", then=LOWEST, end=" (or, if greater, $100)."),
        # Another amount is rounded, or to another unit.
        FORM.format(what="increase", then=LOWEST, end="."),
        FORM.format(what="amount", then=LOWEST, end="0."),
        FORM.format(what="age", then=LOWEST, end="."),
        # The sentence doesn't say "rounded", or says more.
        SENTENCE.replace("rounded to the next lowest", "decreased to the next lower"),
        FORM.format(what="amount", then="we round it to the nearest", end="."),
        FORM.format(what="amount", then=LOWEST, end=" and no credit is allowed."),
        SENTENCE.replace("is not", "is"),
        "If any amount is not a multiple of $50, no credit is allowed.",
    ],
)
def test_any_other_sentence_stays_as_it_was(clause):
    assert _left(clause, BOTH) == ""


@pytest.mark.parametrize("stated", ["output", "input"])
@pytest.mark.parametrize("after", [100, 150])
def test_a_case_asserts_the_amount_or_has_it_as_input(stated, after):
    cases = [_case(100, 100, stated=stated), _case(149.5, after, stated=stated)]
    assert _left(SENTENCE, cases) is None


@pytest.mark.parametrize(
    "cases",
    [
        [],
        BOTH[1:2],
        [BOTH[0], BOTH[2]],
        [*BOTH, _case(149, 149)],
        [*BOTH, _case(300, 250)],
        [*BOTH, _case(149, 50)],
        [*BOTH, _case(149, 100, stated=None)],
        [*BOTH, _case("holds", 100)],
        [*BOTH, _case(149, [100])],
    ],
    ids=[
        "no-case",
        "no-multiple",
        "only-multiples",
        "one-not-rounded",
        "a-multiple-moved",
        "a-whole-unit-too-far",
        "amount-not-stated",
        "no-amount",
        "rows",
    ],
)
def test_the_cases_show_it_or_the_note_says_how(cases):
    note = _left(SENTENCE, cases)
    assert "in one of them it is a multiple already and stays" in note


def test_the_rule_of_the_path_reads_the_amount():
    assert _left(SENTENCE, BOTH, formula="floor(wages / step) * step  # before")
    assert _left(SENTENCE, BOTH, output="limit") is None
    assert _left(SENTENCE, BOTH, output="other")


def _findings(text, formula, result):
    def rule(name, kind, body):
        subject = "    entity: TaxUnit\n    period: Year\n" if kind == "derived" else ""
        return (
            f"  - name: {name}\n    kind: {kind}\n    dtype: Money\n{subject}"
            "    source: 99 CFR 9999.6(b)\n    versions:\n"
            f"      - effective_from: '2026-01-01'\n        formula: {body}\n"
        )

    analysis = sc.analyze_complete_source_unit(
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {CITATION}\nrules:\n"
        + rule("rounding_step", "parameter", "10")
        + rule("limit", "derived", formula),
        text,
        corpus_citation_path=CITATION,
        test_cases=[
            {
                "name": f"amount_{amount}",
                "period": {
                    "period_kind": "tax_year",
                    "start": "2026-01-01",
                    "end": "2026-12-31",
                },
                "input": {f"{MODULE}#input.amount_before": amount},
                "output": {f"{MODULE}#limit": result(amount)},
            }
            for amount in (20, 29.8, 30, 30.1, 35, 200)
        ],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return {getattr(i, "check", str(i)): str(i) for i in analysis.issues}


PAIR = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
ABSENT = sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id
NEAREST_RULE = "floor(amount_before / rounding_step + 0.5) * rounding_step"


def _nearest(amount):
    return math.floor(amount / 10 + 0.5) * 10


def test_a_rule_that_rounds_passes_the_whole_check():
    assert not _findings(NEAREST, NEAREST_RULE, _nearest)


@pytest.mark.parametrize(
    ("formula", "result", "checks"),
    [
        ("amount_before", lambda amount: amount, {PAIR, ABSENT}),
        (
            "floor((amount_before - 6) / rounding_step + 0.5) * rounding_step",
            lambda amount: _nearest(amount - 6),
            {PAIR},
        ),
    ],
    ids=["no-rounding", "a-multiple-goes-down-too"],
)
def test_a_wrong_rule_stays_refused(formula, result, checks):
    found = _findings(NEAREST, formula, result)
    assert set(found) == checks
    assert "add no yes/no input" in found[PAIR]


def test_a_second_condition_still_needs_its_pair():
    text = NEAREST.replace("the amount so", "the taxpayer is married and the amount so")
    found = _findings(text, NEAREST_RULE, _nearest)
    assert set(found) == {PAIR} and "yes/no input" not in found[PAIR]
