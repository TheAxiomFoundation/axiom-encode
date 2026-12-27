"""The direction of "round the product up to the next dollar"."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from decimal import Decimal

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

SHARE = "The service credit is 30 percent of the net fee."
CITATION = "us-zz/regulation/title-9/chapter-4/4.02"
MODULE = "us-zz:regulations/9/4/4.02"
UNROUNDED = "unrounded_service_credit"

ABSENT = sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id
UNWITNESSED = sc.CHECK_TESTS_ROUNDING_UNWITNESSED.id

Formula = tuple[str, Callable[[Decimal], Decimal]]
NONE: Formula = (UNROUNDED, lambda value: value)
DOWN: Formula = (f"floor({UNROUNDED})", lambda value: Decimal(math.floor(value)))
UP: Formula = (f"ceil({UNROUNDED})", lambda value: Decimal(math.ceil(value)))
NEAREST: Formula = (
    f"floor({UNROUNDED} + 0.5)",
    lambda value: Decimal(math.floor(value + Decimal("0.5"))),
)
NAMED_HALF: Formula = (f"floor({UNROUNDED} + half)", NEAREST[1])


def _issues(
    sentence: str,
    formula: Formula,
    fees: Sequence[str] = ("1000", "1234", "1290.5"),
) -> list[ValidationIssue]:
    """The findings on a rule for the share and a second one that rounds it."""

    text, rounded = formula

    def rule(name: str, value: str, dtype: str, **fields: str) -> dict[str, object]:
        version = {"effective_from": "2026-01-01", "formula": value}
        return {
            "name": name,
            **(fields or {"kind": "parameter"}),
            "dtype": dtype,
            "source": CITATION,
            "versions": [version],
        }

    derived = {"kind": "derived", "entity": "Household", "period": "Month"}
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {
                    "name": "net_fee",
                    "entity": "Household",
                    "period": "Month",
                    "dtype": "Money",
                }
            ],
            "rules": [
                rule("credit_rate", "0.30", "Rate"),
                rule("half", "0.5", "Decimal"),
                rule(UNROUNDED, "credit_rate * net_fee", "Money", **derived),
                rule("service_credit", text, "Money", **derived),
            ],
        },
        sort_keys=False,
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        f"{SHARE} {sentence}",
        corpus_citation_path=CITATION,
        test_cases=[
            {
                "name": f"fee {fee}",
                "period": "2026-08",
                "input": {f"{MODULE}#input.net_fee": float(fee)},
                "output": {
                    f"{MODULE}#{UNROUNDED}": float(share),
                    f"{MODULE}#service_credit": float(rounded(share)),
                },
            }
            for fee in fees
            for share in [Decimal(fee) * Decimal("0.3")]
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [issue for issue in analysis.issues if isinstance(issue, ValidationIssue)]


def _findings(sentence: str, formula: Formula) -> list[tuple[str, str | None]]:
    return [
        (issue.check, issue.found)
        for issue in _issues(sentence, formula)
        if issue.check in (ABSENT, UNWITNESSED)
    ]


UP_SENTENCES = [
    "Round the credit up to the next dollar.",
    "Round the monthly service credit up to the next whole dollar if it ends in cents.",
    "The credit is found by rounding the result upward to the next dollar.",
]


@pytest.mark.parametrize("sentence", UP_SENTENCES)
def test_up_to_the_next_dollar_asks_for_rounding_up(sentence: str) -> None:
    assert _findings(sentence, UP) == []
    # The finding names what the formula does instead.
    assert _findings(sentence, DOWN) == [(ABSENT, "downward rounding applied")]
    for nearest in (NEAREST, NAMED_HALF):
        assert _findings(sentence, nearest) == [(ABSENT, "nearest rounding applied")]
    assert _findings(sentence, NONE) == [(ABSENT, "no rounding applied")]


def test_down_to_the_next_dollar_asks_for_rounding_down() -> None:
    sentence = "Round the credit down to the next dollar."
    assert _findings(sentence, DOWN) == []
    assert _findings(sentence, UP) == [(ABSENT, "upward rounding applied")]
    assert _findings(sentence, NONE) == [(ABSENT, "no rounding applied")]


def test_a_case_has_an_amount_to_round() -> None:
    checks = {issue.check for issue in _issues(UP_SENTENCES[0], UP, ("1000", "2000"))}
    assert UNWITNESSED in checks
    assert ABSENT not in checks


def _directions(sentence: str) -> list[str]:
    return [
        direction
        for _branch, direction in sc._source_rounding_obligations(
            sentence, branches=(), active_branches=(), deferred_paths=set()
        )
    ]


@pytest.mark.parametrize(
    ("sentence", "directions"),
    [
        ("Round the credit up to the next dollar.", ["upward"]),
        ("Round the credit upwards to the next dollar.", ["upward"]),
        ("Round the credit down to the next dollar.", ["downward"]),
        # As before.
        ("The credit is rounded to the nearest dollar.", ["nearest"]),
        ("Round the credit up to the nearest higher dollar.", ["upward"]),
        ("Round the credit up.", ["upward"]),
        # "up to" a cap, a grade or a date is no direction.
        ("The cost of each round trip up to $30 is allowed.", ["downward"]),
        ("The pay goes up to the next grade.", []),
        ("Each round trip is paid, up to the next workday.", ["downward"]),
    ],
)
def test_direction_of_a_sentence(sentence: str, directions: list[str]) -> None:
    assert _directions(sentence) == directions


@pytest.mark.parametrize(
    "sentence",
    [
        "Round the credit up to the next dollar, and the fee is rounded up.",
        "The fee is rounded up, and then round the credit up to the next dollar.",
        "Round the credit up to the next dollar and round the fee up to the next dime.",
    ],
)
def test_two_roundings_in_a_sentence_stay_two(sentence: str) -> None:
    obligations = sc._source_rounding_obligations(
        sentence, branches=(), active_branches=(), deferred_paths=set()
    )
    assert [direction for _branch, direction in obligations] == ["upward"] * 2
    assert len(set(obligations)) == 2
    # One rounding in the module doesn't answer both.
    [(check, _found)] = _findings(sentence, UP)
    assert check == UNWITNESSED


def test_a_clause_with_both_directions_is_read_as_down() -> None:
    clause = "Round the credit down to the next dollar, and the fee is rounded up."
    assert sc._rounding_direction(clause) == "downward"


def test_a_clause_belongs_to_the_output_that_rounds_its_way() -> None:
    down = "The service credit is rounded down to whole dollars."
    up = "Round the late charge up to the next dollar."

    def unbound(formula: Formula) -> list[str | None]:
        return [
            issue.evidence
            for issue in _issues(f"{down} {up}", formula)
            if issue.check == sc.CHECK_FORMULA_BRANCH_WITHOUT_OUTPUT.id
            and issue.evidence != SHARE
        ]

    assert unbound(DOWN) == [up]
    assert unbound(UP) == [down]
