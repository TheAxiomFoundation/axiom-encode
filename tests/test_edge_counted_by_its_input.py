"""A case at a printed edge counts, also if a second amount is zero there (#3223).

Rev. Proc. 2026-35, section 3.27, adds an amount "for each percentage point" above 25
percent. The points are an input of their own, so a right case at exactly 25 percent has
0 points and its result is the same just above the edge. The module is test-made.
"""

from __future__ import annotations

import functools
from fractions import Fraction

import pytest
import yaml

from axiom_encode.checks import load_checks
from axiom_encode.harness import edge_by_two_cases as two_cases
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
CITATION = "us/guidance/irs/rev-proc-2026-35/section-3.27"
PREFIX = "us:policies/irs/rev-proc-2026-35/section-3/27#"
SOURCE = (
    "For taxable years beginning in 2027, the applicable dollar value used to determine "
    "the maximum allowance of the deduction under § 179D(b)(2) is $0.61 increased (but "
    "not above $1.23) by $0.02 for each percentage point by which the total annual energy "
    "and power costs for the buildings are certified to be reduced by a percentage greater "
    "than 25 percent."
)
RIGHT = "if cost_reduction > reduction_threshold: points_above_threshold else: 0"


def _rule(name, formula, excerpt=SOURCE, **fields):
    parameter = fields.get("kind") == "parameter"
    return {
        "name": name,
        "kind": "derived",
        **({} if parameter else {"entity": "Building", "period": "Year"}),
        "dtype": "Money",
        "source": "Rev. Proc. 2026-35, section 3.27",
        **fields,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "amount" if parameter else "formula",
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": excerpt,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2027-01-01", "formula": formula}],
    }


def _module(points=RIGHT, *extra_inputs):
    amount = {"kind": "parameter", "unit": "USD"}
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "test-made",
                "source_verification": {"corpus_citation_path": CITATION},
                "proof_validation": {"required": True},
            },
            "inputs": [
                {"name": name, "entity": "Building", "dtype": dtype, "period": "Year"}
                for name, dtype in (
                    ("cost_reduction", "Rate"),
                    ("points_above_threshold", "Decimal"),
                    *extra_inputs,
                )
            ],
            "rules": [
                _rule("base", "0.61", "(b)(2) is $0.61", **amount),
                _rule("maximum", "1.23", "(but not above $1.23)", **amount),
                _rule("per_point", "0.02", "$0.02 for each percentage point", **amount),
                _rule(
                    "reduction_threshold",
                    "0.25",
                    "a percentage greater than 25 percent",
                    kind="parameter",
                    dtype="Rate",
                ),
                _rule("counted_points", points, dtype="Decimal"),
                _rule("dollar_value", "base + per_point * counted_points", unit="USD"),
                _rule("capped_value", "min(dollar_value, maximum)", unit="USD"),
            ],
        },
        sort_keys=False,
    )


def _case(reduction, points, counted=None, **more):
    counted = points if counted is None else counted
    value = round(0.61 + 0.02 * counted, 2)
    return {
        "name": f"reduction {reduction}, {points} points",
        "period": "2027",
        "input": {
            f"{PREFIX}input.cost_reduction": reduction,
            f"{PREFIX}input.points_above_threshold": points,
            **{f"{PREFIX}input.{name}": given for name, given in more.items()},
        },
        "output": {
            f"{PREFIX}counted_points": counted,
            f"{PREFIX}dollar_value": value,
            f"{PREFIX}capped_value": min(value, 1.23),
        },
    }


BELOW, AT, ABOVE = _case(0.24, 0), _case(0.25, 0), _case(0.26, 1)
AT_THE_CAP = _case(0.56, 31)


def _issues(content, cases, source=SOURCE):
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    return sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
        imported_symbol_contents=(),
        imported_export_bindings=(),
    ).issues


def _edge_finding(content, cases):
    found = [issue for issue in _issues(content, cases) if issue.check == BOUNDARY]
    return next((str(issue) for issue in found if "=0.25" in issue.found), None)


def test_the_section_with_its_three_cases_passes():
    assert not _issues(_module(), [BELOW, AT, ABOVE, AT_THE_CAP])


CASES = [BELOW, AT, ABOVE, AT_THE_CAP]


def _counts(points=RIGHT, cases=CASES, *extra_inputs):
    return _edge_finding(_module(points, *extra_inputs), cases) is None


@pytest.mark.parametrize(
    "points",
    [
        RIGHT,
        "if cost_reduction > 0.25: points_above_threshold else: 0",
        "if cost_reduction > reduction_threshold: points_above_threshold * 2 / 2 else: 0",
    ],
)
def test_the_one_form_counts(points):
    assert _counts(points)


CERTIFIED = ("building_is_certified", "Boolean")
GATED = (
    "if building_is_certified and cost_reduction > reduction_threshold: "
    "points_above_threshold else: 0"
)


def _with(value, name="building_is_certified", cases=CASES):
    return [
        {**case, "input": {**case["input"], f"{PREFIX}input.{name}": value}}
        for case in cases
    ]


def test_a_yes_no_input_beside_the_comparison_must_hold_in_both_cases():
    assert _counts(GATED, _with(True), CERTIFIED)
    assert not _counts(
        GATED,
        [*_with(True, cases=[BELOW, ABOVE, AT_THE_CAP]), *_with(False, cases=[AT])],
        CERTIFIED,
    )
    blocked = {
        **ABOVE,
        "output": {**AT["output"]},
    }
    assert not _counts(GATED, _with(False, cases=[AT, blocked]), CERTIFIED)


# --------------------------------------------------------------------------
# Cases of the review: refused, as without the new form
# --------------------------------------------------------------------------


def test_a_reversed_comparison_beside_the_right_one_does_not_count():
    points = (
        "if cost_reduction < reduction_threshold or (building_is_certified and "
        "cost_reduction > reduction_threshold): points_above_threshold else: 0"
    )
    cases = _with(False, cases=[AT, _case(0.26, 1, 0)])
    assert not _counts(points, cases, CERTIFIED)


INCOME = "monthly_income"


def _bonus(source, formula, amounts, **limits):
    """A bonus that starts at an income. ``amounts`` are (income, bonus, paid)."""

    rules = [
        _rule(name, value, source, kind="parameter", unit="USD")
        for name, value in limits.items()
    ]
    rules.append(_rule("paid", formula, source, unit="USD"))
    module = yaml.safe_load(_module())
    module["rules"] = rules
    module["inputs"] = [
        {"name": name, "entity": "Building", "dtype": "Money", "period": "Year"}
        for name in (INCOME, "bonus")
    ]
    cases = [
        {
            "name": f"income {income}",
            "period": "2027",
            "input": {
                f"{PREFIX}input.{INCOME}": income,
                f"{PREFIX}input.bonus": bonus,
            },
            "output": {f"{PREFIX}paid": paid},
        }
        for income, bonus, paid in amounts
    ]
    return yaml.safe_dump(module, sort_keys=False), cases, source


def _missing(built, value):
    content, cases, source = built
    return any(
        f"={value}" in issue.found
        for issue in _issues(content, cases, source)
        if issue.check == BOUNDARY
    )


OVER_100 = "The bonus is paid if the monthly income is more than $100."
AMOUNTS = [(99, 0, 0), (100, 0, 0), (101, 1, 1)]


def test_the_form_for_an_amount_of_money():
    right = _bonus(
        OVER_100, "if monthly_income > limit: bonus else: 0", AMOUNTS, limit="100"
    )
    assert not _missing(right, 100)


@pytest.mark.parametrize(
    ("formula", "limit"),
    [
        ("if monthly_income >= limit: bonus else: 0", "101"),
        ("if monthly_income > limit + 0.01: bonus else: 0", "100"),
        ("if monthly_income > limit: bonus else: 0", "100.01"),
        ("if monthly_income - 1 > limit: bonus else: 0", "100"),
        ("if monthly_income >= limit: bonus else: 0", "100"),
        ("if monthly_income > limit: 0 else: bonus", "100"),
    ],
)
def test_a_limit_that_is_wrong_by_a_dollar_or_a_cent_does_not_count(formula, limit):
    assert _missing(_bonus(OVER_100, formula, AMOUNTS, limit=limit), 100)


def test_a_case_beyond_the_other_end_of_a_range_does_not_count():
    source = (
        "The bonus is paid if the monthly income is more than $100 and not more than "
        "$200."
    )
    built = _bonus(
        source,
        "if monthly_income > low and monthly_income <= high: 0 else: bonus",
        [(90, 1, 1), (100, 1, 1), (150, 0, 0), (200, 0, 0)],
        low="100",
        high="200",
    )
    assert _missing(built, 200)


def test_the_case_across_the_edge_has_to_show_the_change():
    points = (
        "if cost_reduction > reduction_threshold and cost_reduction < 0.255: "
        "points_above_threshold else: 0"
    )
    assert not _counts(points, [AT, _case(0.26, 1, 0)])
    # Its own output says 0 where the rule gives 1, or both say the same.
    assert not _counts(RIGHT, [BELOW, AT, _case(0.26, 1, 0)])
    assert not _counts(RIGHT, [BELOW, AT, _case(0.26, 0)])


@pytest.mark.parametrize(
    "points",
    [
        "if cost_reduction > reduction_threshold: "
        "(if stories > 3: points_above_threshold else: 0) else: 0",
        "if stories > 3 and cost_reduction > reduction_threshold: "
        "points_above_threshold else: 0",
        "if stories > 3: (if cost_reduction > reduction_threshold: "
        "points_above_threshold else: 0) else: 0",
    ],
)
def test_a_second_numeric_condition_does_not_count(points):
    cases = [_case(0.25, 0, stories=2), _case(0.26, 1, stories=9)]
    assert not _counts(points, cases, ("stories", "Count"))


def test_a_case_without_named_inputs_is_skipped():
    broken = {**AT, "name": "broken", "input": [0.25]}
    assert _counts(RIGHT, [broken, *CASES])
    assert not _counts(RIGHT, [BELOW, broken, ABOVE, AT_THE_CAP])


@pytest.mark.parametrize(
    ("second", "counts"),
    [
        (RIGHT, True),
        (RIGHT.replace(">", ">="), False),
        ("points_above_threshold * cost_reduction", False),
        ("if points_above_threshold > 0: 1 else: 0", False),
    ],
)
def test_one_formula_does_not_cover_another(second, counts):
    module = yaml.safe_load(_module())
    module["rules"].append(_rule("second_points", second, dtype="Decimal"))
    cases = [
        {
            **case,
            "output": {
                **case["output"],
                f"{PREFIX}second_points": case["output"][f"{PREFIX}counted_points"],
            },
        }
        for case in CASES
    ]
    assert (_edge_finding(yaml.safe_dump(module), cases) is None) is counts


def test_a_computed_amount_at_the_edge_is_judged_as_before():
    """``net = income - deduction`` isn't an input: documented, not read."""

    module = yaml.safe_load(_module(RIGHT.replace("cost_reduction", "net_reduction")))
    module["rules"].insert(
        0, _rule("net_reduction", "cost_reduction - other_reduction", dtype="Rate")
    )
    module["inputs"].append({**module["inputs"][0], "name": "other_reduction"})
    cases = _with(0, "other_reduction", [BELOW, AT, ABOVE, AT_THE_CAP])
    for case in cases:
        reduction = case["input"][f"{PREFIX}input.cost_reduction"]
        case["output"] = {**case["output"], f"{PREFIX}net_reduction": reduction}
    assert _edge_finding(yaml.safe_dump(module), cases)


def test_the_message_stays_as_it_was_and_the_advice_is_in_the_check():
    """A file waiver holds a digest of the message, so new words would void it."""

    finding = _edge_finding(_module(), [BELOW, AT, _case(0.26, 0)])
    assert "add a case across the value" not in finding
    assert "add a case across the value" in load_checks()[BOUNDARY].fix


# --------------------------------------------------------------------------
# Wrong rules and incomplete cases
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "points",
    [
        "if cost_reduction >= reduction_threshold: points_above_threshold else: 0",
        "if cost_reduction < reduction_threshold: 0 else: points_above_threshold",
        "if not (cost_reduction < reduction_threshold): points_above_threshold else: 0",
    ],
)
def test_a_wrong_sign_gives_the_same_amounts_and_does_not_count(points):
    """At 0 points these rules give all amounts right, so only the sign tells."""

    rule = _rule("counted_points", points.replace("reduction_threshold", "0.25"))
    for case in CASES:
        given = sc._formula_value_for_case(rule, case, formula_environment={})
        assert float(given) == case["output"][f"{PREFIX}counted_points"]
    assert not _counts(points)


@pytest.mark.parametrize(
    "points",
    [
        "if cost_reduction < reduction_threshold: points_above_threshold else: 0",
        "if cost_reduction > reduction_threshold: 0 else: 0",
        "if cost_reduction > 0.24: points_above_threshold else: 0",
        "points_above_threshold",
    ],
)
def test_a_rule_that_gives_other_amounts_or_has_no_edge_does_not_count(points):
    assert not _counts(points)


@pytest.mark.parametrize(
    "points",
    [
        "if cost_reduction > 0.2 + 0.05: points_above_threshold else: 0",
        "if reduction_threshold < cost_reduction: points_above_threshold else: 0",
        "if cost_reduction <= reduction_threshold: 0 else: points_above_threshold",
        "if not (cost_reduction > reduction_threshold): 0 else: points_above_threshold",
        "if cost_reduction > reduction_threshold: max(points_above_threshold, 0) else: 0",
    ],
)
def test_a_right_rule_in_another_form_is_judged_as_before(points):
    assert not _counts(points)


@pytest.mark.parametrize(
    "cases",
    [
        [BELOW, ABOVE, AT_THE_CAP],
        [BELOW, AT, _case(0.24, 1, 0)],
        # Only the second input has the printed value.
        [BELOW, ABOVE, AT_THE_CAP, _case(0.24, 0.25, 0), _case(0.3, 0.25)],
        # The case at the edge asserts nothing that the edge decides.
        [BELOW, ABOVE, AT_THE_CAP, {**AT, "output": {f"{PREFIX}base": 0.61}}],
        # The other case is another year or household, or a cent short of the edge.
        [BELOW, AT, {**ABOVE, "period": "2028"}],
        [{**case, "period": "2026"} for case in CASES],
        [BELOW, AT, *_with("x", "note", [ABOVE])],
        [BELOW, _case(0.2499, 0), ABOVE],
    ],
    ids=[
        "none at the edge",
        "none across it",
        "the other input",
        "nothing asserted",
        "another year",
        "before the rule starts",
        "other facts",
        "nearly at the edge",
    ],
)
def test_without_two_cases_that_belong_together_it_does_not_count(cases):
    assert not _counts(RIGHT, cases)


def test_the_amounts_at_the_edge_come_from_the_comparison_alone():
    """The other case would get 3 at the edge, this one gets 2."""

    points = "if cost_reduction > reduction_threshold: points_above_threshold else: low"
    low = ("low", "Decimal")
    across = _case(0.26, 1, low=3)
    assert not _counts(points, [_case(0.25, 2, low=2), across], low)
    assert _counts(points, [_case(0.25, 3, low=3), across], low)
    same = points.replace("low", "points_above_threshold")
    assert not _counts(same, [AT, ABOVE])


@pytest.mark.parametrize(
    ("values", "counts"),
    [
        ({"2027-01-01": "0.25", "2028-01-01": "0.30"}, True),
        ({"2027-01-01": "0.24", "2028-01-01": "0.25"}, False),
        ({"2027-01-01": "0.2501"}, False),
        ({"2027-01-01": "25"}, False),
    ],
)
def test_the_limit_is_the_printed_number_on_the_date_of_the_case(values, counts):
    module = yaml.safe_load(_module())
    (limit,) = [r for r in module["rules"] if r["name"] == "reduction_threshold"]
    limit["versions"] = [
        {"effective_from": day, "formula": value} for day, value in values.items()
    ]
    assert (_edge_finding(yaml.safe_dump(module), CASES) is None) is counts


# --------------------------------------------------------------------------
# The words beside the number
# --------------------------------------------------------------------------


QUARTER = Fraction(1, 4)


@pytest.mark.parametrize(
    ("text", "asked"),
    [
        ("a percentage greater than 25 percent", (">", QUARTER)),
        ("a share of more than 25% of costs", (">", QUARTER)),
        ("a share that exceeds 25 percent", (">", QUARTER)),
        ("a share greater than 25.5 percent", (">", Fraction(51, 200))),
        ("a share not greater than 25 percent", ("<=", QUARTER)),
        ("a share that does not exceed 25 percent", ("<=", QUARTER)),
        ("a share that cannot exceed 25 percent", ("<=", QUARTER)),
        ("a share of at least 25 percent", (">=", QUARTER)),
        ("a share of not less than 25 percent", (">=", QUARTER)),
        ("a share of less than 25 percent", ("<", QUARTER)),
        ("a share of 25 percent or more", (">=", QUARTER)),
        ("a share of 25 percent or less", ("<=", QUARTER)),
        ("an amount of more than $25", (">", Fraction(25))),
        # Other words, or a second phrase.
        ("a share over 25 percent", None),
        ("a share equal to or greater than 25 percent", None),
        ("a share greater than or equal to 25 percent", None),
        ("a share greater than 25 percent or equal to it", None),
        ("a share of at least 25 percent or more", None),
        ("a share of not 25 percent or more", None),
        ("a share of not at least 25 percent", None),
        ("a share greater than 25-30 percent", None),
        ("a share of 25 percent", None),
    ],
)
def test_the_sign_that_the_words_ask_for(text, asked):
    assert two_cases._sign_and_number(text, text.index("25")) == asked
