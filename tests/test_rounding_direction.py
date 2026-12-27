"""The direction of a printed rounding rule, and the formulas that follow it."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from decimal import Decimal

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.scaling import assert_linear_growth, lowest_work

SHARE = "The service credit is 30 percent of the net fee."
CITATION = "us-zz/regulation/title-9/chapter-4/4.02"
MODULE = "us-zz:regulations/9/4/4.02"
FEES = ("1000", "1234", "1290.5", "1333", "2010")

UNROUNDED = "unrounded_service_credit"
HALF = Decimal("0.5")


def _down(value: Decimal, step: int = 1) -> Decimal:
    return Decimal(math.floor(value / step) * step)


def _up(value: Decimal, step: int = 1) -> Decimal:
    return Decimal(math.ceil(value / step) * step)


def _nearest(value: Decimal, step: int = 1) -> Decimal:
    return Decimal(math.floor(value / step + HALF) * step)


Formula = tuple[str, Callable[[Decimal], Decimal]]
WHOLE: dict[str, Formula] = {
    "none": (UNROUNDED, lambda value: value),
    "down": (f"floor({UNROUNDED})", _down),
    "up": (f"ceil({UNROUNDED})", _up),
    "nearest": (f"floor({UNROUNDED} + 0.5)", _nearest),
}
FIFTY: dict[str, Formula] = {
    "none": (UNROUNDED, lambda value: value),
    "down": (f"floor({UNROUNDED} / step) * step", lambda value: _down(value, 50)),
    "up": (f"ceil({UNROUNDED} / step) * step", lambda value: _up(value, 50)),
    "nearest": (
        f"floor({UNROUNDED} / step + 0.5) * step",
        lambda value: _nearest(value, 50),
    ),
    "nearest, half a step first": (
        f"floor(({UNROUNDED} + 25) / step) * step",
        lambda value: _nearest(value, 50),
    ),
    "nearest, half a named step first": (
        f"floor(({UNROUNDED} + step / 2) / step) * step",
        lambda value: _nearest(value, 50),
    ),
    "nearest, from above": (
        f"ceil({UNROUNDED} / step - 0.5) * step",
        lambda value: _up(value - 25, 50),
    ),
}


def rounding_findings(
    sentence: str,
    formula: Formula,
    *,
    fees: Sequence[str] = FEES,
    place: str = "",
    checks: Sequence[str] = (
        sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id,
        sc.CHECK_TESTS_ROUNDING_UNWITNESSED.id,
    ),
) -> list[str]:
    """The rounding findings on a rule for the share and one that rounds it.

    `place` is the paragraph that the second rule cites.
    """

    text, rounded = formula
    constants = {"credit_rate": ("0.30", "Rate"), "step": ("50", "Money")}
    if "step" not in text:
        del constants["step"]
    derived = {"kind": "derived", "entity": "Household", "period": "Month"}

    def rule(name: str, formula: str, **fields: str) -> dict[str, object]:
        version = {"effective_from": "2026-01-01", "formula": formula}
        source = CITATION + (place if name == "service_credit" else "")
        return {"name": name, **fields, "source": source, "versions": [version]}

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
                *(
                    rule(name, value, kind="parameter", dtype=dtype)
                    for name, (value, dtype) in constants.items()
                ),
                rule(UNROUNDED, "credit_rate * net_fee", **derived, dtype="Money"),
                rule("service_credit", text, **derived, dtype="Money"),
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
    return [
        issue.check
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue) and issue.check in checks
    ]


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
        ("Round the credit down to the next dollar.", ["downward"]),
        ("The credit is rounded to the next higher whole dollar.", ["upward"]),
        ("The credit is rounded to the next lower whole dollar.", ["downward"]),
        ("Rounding the credit to the next highest multiple of $50.", ["upward"]),
        ("The credit is rounded to the next lowest multiple of $50.", ["downward"]),
        ("It shall be increased to the next higher multiple of $1.", ["upward"]),
        ("It shall be decreased to the next lower multiple of $1.", ["downward"]),
        ("It shall be reduced to the next lowest multiple of $1.", ["downward"]),
        # Each keeps its own direction, in the order of the text.
        (
            "It is increased to the next higher multiple of $1 and the rest is rounded "
            "to the next lower dollar.",
            ["upward", "downward"],
        ),
        # Quoted words state no rounding.
        (
            "The words “increased to the next higher multiple of $5” in the old notice no "
            "longer apply.",
            [],
        ),
        # A step to something else than a multiple is no rounding.
        ("The pay is increased to the next higher grade.", []),
        ("The due date is adjusted to the next workday.", []),
        # "nearest" keeps its reading.
        ("The credit is rounded to the nearest dollar.", ["nearest"]),
        ("The credit is rounded to the nearest higher dollar.", ["nearest"]),
        ("The credit is rounded to the nearest lower dollar.", ["downward"]),
        # "up to" a cap is no direction.
        ("The cost of each round trip up to $30 is allowed.", ["downward"]),
    ],
)
def test_direction_of_a_sentence(sentence: str, directions: list[str]) -> None:
    assert _directions(sentence) == directions


@pytest.mark.parametrize(
    ("sentence", "right"),
    [
        ("The credit shall be rounded up to the next dollar.", "up"),
        ("Round the credit up to the next dollar.", "up"),
        ("Round the credit down to the next dollar.", "down"),
        ("The credit shall be rounded to the next higher dollar.", "up"),
        ("The credit shall be rounded to the next lower dollar.", "down"),
        ("The credit shall be rounded down to the nearest dollar.", "down"),
        ("The credit shall be rounded to the nearest dollar.", "nearest"),
    ],
)
def test_whole_dollars_follow_the_printed_direction(sentence: str, right: str) -> None:
    met = [way for way, rule in WHOLE.items() if not rounding_findings(sentence, rule)]
    assert met == [right]


@pytest.mark.parametrize(
    ("sentence", "right"),
    [
        ("The credit shall be rounded to the next highest multiple of $50.", ["up"]),
        ("The credit shall be rounded to the next lowest multiple of $50.", ["down"]),
        ("The credit shall be increased to the next higher multiple of $50.", ["up"]),
        ("The credit shall be reduced to the next lower multiple of $50.", ["down"]),
        ("The credit shall be rounded to the nearest multiple of $50.", ["nearest"]),
    ],
)
def test_multiples_follow_the_printed_direction(
    sentence: str, right: list[str]
) -> None:
    met = [way for way, rule in FIFTY.items() if not rounding_findings(sentence, rule)]
    assert met == right


def test_a_rounding_without_a_direction_is_met_by_any_floor() -> None:
    sentence = "The credit is rounded to whole dollars."
    met = [way for way, rule in WHOLE.items() if not rounding_findings(sentence, rule)]
    assert met == ["down", "nearest"]


@pytest.mark.parametrize(
    ("ending", "right"),
    [
        ("rounded to the nearest multiple of $50.", "nearest"),
        ("rounded to the next higher multiple of $50.", "up"),
        ("increased to the next higher multiple of $50.", "up"),
        ("rounded to the next lower multiple of $50.", "down"),
    ],
)
def test_a_heading_asks_for_nothing_else(ending: str, right: str) -> None:
    sentence = f"(2) Rounding The credit that isn't a multiple of $50 shall be {ending}"
    met = [way for way, rule in FIFTY.items() if not rounding_findings(sentence, rule)]
    assert met == [right]


HALVES = (
    "Round the credit down if it ends in less than 50 cents. "
    "Round the credit up if it ends in 50 cents or more."
)


@pytest.mark.parametrize(
    "sentence",
    [
        HALVES,
        "A credit that ends in less than 50 cents is rounded to the next lower dollar "
        "and a credit that ends in 50 cents or more is rounded to the next higher "
        "dollar.",
        "Fifty cents or more is rounded up and less than fifty cents is rounded down.",
    ],
)
def test_two_printed_halves_are_a_nearest_rounding(sentence: str) -> None:
    met = [way for way, rule in WHOLE.items() if not rounding_findings(sentence, rule)]
    assert met == ["nearest"]


def test_each_printed_half_has_a_case() -> None:
    unwitnessed = [sc.CHECK_TESTS_ROUNDING_UNWITNESSED.id]
    nearest = WHOLE["nearest"]
    # 370.20 goes down, 399.90 and 388.50 go up, 300 shows nothing.
    assert rounding_findings(HALVES, nearest, fees=("1234", "1333")) == []
    assert rounding_findings(HALVES, nearest, fees=("1234", "1295")) == []
    assert rounding_findings(HALVES, nearest, fees=("1234", "1000")) == unwitnessed
    assert rounding_findings(HALVES, nearest, fees=("1333", "1000")) == unwitnessed


@pytest.mark.parametrize(
    ("clause", "half"),
    [
        ("calculations that end in 1 through 49 cents", True),
        ("calculations that end in 50 through 99 cents", True),
        ("fractional parts in excess of fifty cents ($.50)", True),
        ("if the cents are 50-99", True),
        ("and fifty (50) to ninety-nine (99) cents is rounded up", True),
        ("if the third decimal position is five to nine", True),
        ("round up for one-half penny or more", True),
        ("which is a multiple of $0.50 but not of $1 goes to the next higher $1", True),
        ("if it is a multiple of $25, to the next higher multiple of $50", True),
        ("to the next higher $60 where it is a multiple of $30 but not of $60", True),
        # A sum, a share, a count or the step itself is no half.
        ("rounded up to the next multiple of $0.50", False),
        ("rounded to the next lower multiple of $50", False),
        ("fifty percent of the fee is rounded down to the next dollar", False),
        ("a household of 5 or more rounds up to the next dollar", False),
        ("multiplied by 1.50 and rounded up to the next dollar", False),
        ("the $49.00 fee is rounded down", False),
        ("49 percent of the fee is rounded down to the next dollar", False),
        ("unless it is a multiple of $1, up to the next higher multiple of $1", False),
    ],
)
def test_words_that_print_a_half(clause: str, half: bool) -> None:
    expected = ("upward", "upward half") if half else ("upward",)
    assert sc._accepted_roundings("upward", clause) == expected


@pytest.mark.parametrize(
    ("operand", "half"),
    [
        ("x + 0.5", 1),
        ("0.5 + x", 1),
        ("x + 1 / 2", 1),
        ("x + half", 1),
        ("x - 0.5", -1),
        ("x - 0.5 + y", -1),
        ("(x + 25) / 50", 1),
        ("(x + step / 2) / step", 1),
        ("(x - 25) / step", -1),
        ("x", 0),
        ("half", 0),
        ("25 / step", 0),
        ("x + 1", 0),
        ("x + 25", 0),
        ("(x + 20) / 50", 0),
        ("x / 50", 0),
        ("x / 0", 0),
        ("x + unknown", 0),
        ("x * 0.5", 0),
        ("max(0, x - 5)", 0),
        ("if a: b else: c", 0),
    ],
)
def test_half_in_a_rounded_operand(operand: str, half: int) -> None:
    known = {"step": 50, "half": Decimal("0.5")}
    assert sc._half_in_rounding_operand(operand, known) == half


def test_many_roundings_in_one_sentence_take_linear_work() -> None:
    def work(count: int):
        text = "The credit is " + "rounded and " * count + "paid."

        def forget() -> None:
            sc._printed_directions.cache_clear()
            sc._accepted_roundings.cache_clear()

        def read() -> list[tuple[str, ...]]:
            return [
                sc._accepted_roundings(direction, branch.text)
                for branch, direction in sc._source_rounding_obligations(
                    text, branches=(), active_branches=(), deferred_paths=set()
                )
            ]

        def check(found: list[tuple[str, ...]]) -> None:
            assert found == [("downward", "floor")] * count

        return lowest_work(read, check, setup=forget)

    assert_linear_growth(work(150), work(2_400), input_ratio=16)
