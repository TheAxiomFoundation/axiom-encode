""" "If it is not a multiple of $50, it shall be rounded" asks for no pair of cases.

The end-to-end sentences and rules are constructed.
"""

from __future__ import annotations

import functools
import math

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.rounding_condition import only_asks_for_rounding

CITATION = "us/regulation/99/9999/6"
MODULE = "us:regulations/99/9999/6"
NEAREST = (
    "(b) Rounding. If the amount so determined is not a multiple of $10, it shall be "
    "rounded to the nearest multiple of $10."
)


FORM = "If any {what} is not a multiple of $50, {then} multiple of $50{end}"
LOWEST = "such amount shall be rounded to the next lowest"


@pytest.mark.parametrize(
    "clause",
    [
        NEAREST,
        FORM.format(what="amount", then=LOWEST, end="."),
        # 26 USC 32(j)(2)(B)
        "(B) Disqualified income threshold amount If the dollar amount in subsection "
        "(i)(1), after being increased under paragraph (1), is not a multiple of $50, "
        "such amount shall be rounded to the next lowest multiple of $50.",
        "(2) ROUNDING.—If any increase determined under subparagraph (A) is not a "
        "multiple of $50, such increase shall be rounded to the next lowest multiple of "
        "$50.",
        "If the 0.3 cent amount as increased under this paragraph is not a multiple of "
        "0.05 cent, such amount shall be rounded to the nearest multiple of 0.05 cent.",
        "If any resulting dollar amount is not a multiple of ten dollars ($10), that "
        "dollar amount shall be rounded to the nearest multiple of ten dollars ($10).",
        "(D) If any adjustment determined under subparagraph (B) of this paragraph is "
        "not a multiple of $1,000, the adjustment shall be rounded to the next lower "
        "multiple of $1,000.",
        # The benefit base of the Social Security Administration for 2026
        "If the amount so determined is not a multiple of $300, it is rounded to the "
        "nearest multiple of $300.",
        "If the amount of any increase under clause (i) is not a multiple of $50,\n"
        "such increase shall be rounded to the next lowest multiple of $50",
    ],
)
def test_the_sentence_only_asks_for_rounding(clause):
    assert only_asks_for_rounding(clause)


@pytest.mark.parametrize(
    "clause",
    [
        # A second condition.
        FORM.format(what="taxpayer is married and any amount", then=LOWEST, end="."),
        FORM.format(what="amount of a married taxpayer", then=LOWEST, end="."),
        "In the case of a joint return, "
        + FORM.format(what="amount", then=LOWEST, end=""),
        FORM.format(what="amount", then=LOWEST, end=", if the taxpayer elects."),
        FORM.format(what="amount", then=LOWEST, end=" (or, if greater, $100)."),
        # Another amount is rounded, or to another unit: the "if" decides something.
        FORM.format(what="increase", then=LOWEST, end="."),
        FORM.format(what="amount", then=LOWEST, end="0."),
        FORM.format(what="age", then=LOWEST, end="."),
        # The sentence doesn't say "rounded", or says more.
        FORM.format(
            what="amount",
            then="such amount shall be decreased to the next lower",
            end=".",
        ),
        FORM.format(what="amount", then="we round it to the nearest", end="."),
        FORM.format(what="amount", then=LOWEST, end=" and no credit is allowed."),
        FORM.format(what="amount", then=LOWEST, end=".").replace("is not", "is"),
        "If any amount is not a multiple of $50, no credit is allowed.",
    ],
)
def test_any_other_sentence_keeps_its_pair(clause):
    assert not only_asks_for_rounding(clause)


def _findings(text, formula, result, amounts=(20, 29.8, 30, 30.1, 35, 200)):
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
            for amount in amounts
        ],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return {getattr(issue, "check", str(issue)) for issue in analysis.issues}


PAIR = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
ABSENT = sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id
NEAREST_RULE = (
    "floor(amount_before / rounding_step + 0.5) * rounding_step",
    lambda amount: math.floor(amount / 10 + 0.5) * 10,
)


def test_a_rule_that_rounds_passes():
    assert _findings(NEAREST, *NEAREST_RULE) == set()


@pytest.mark.parametrize(
    ("formula", "result"),
    [
        ("amount_before", lambda amount: amount),
        (
            "ceil(amount_before / rounding_step) * rounding_step",
            lambda amount: math.ceil(amount / 10) * 10,
        ),
    ],
    ids=["no-rounding", "rounded-up"],
)
def test_a_rule_that_does_not_round_that_way_stays_refused(formula, result):
    assert _findings(NEAREST, formula, result) == {ABSENT}


def test_a_second_condition_still_needs_its_pair():
    text = NEAREST.replace("the amount so", "the taxpayer is married and the amount so")
    assert _findings(text, *NEAREST_RULE) == {PAIR}
