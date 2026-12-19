"""Two number readings in the formula-branch witness check.

1. When a percent is anywhere in a branch, the grounding stream also reads each
   bare number as a rate that needs a rate context (`12` as 0.12). The number
   `12` in "divided by 12" has no rate context, so that reading grounds no
   value. It was a second obligation of the same span, beside the plain 12, so
   a correct `/ 12` formula could never satisfy both and
   `complete-source-unit:tests/formula-branch-unwitnessed` refused it. That
   reading of a `divided by` operand is now dropped beside its plain reading.
   Every other rate reading stays an obligation ("140 or 150 percent").
2. A relative clause with its own subject ("from a lot in which a member is
   not actively working at least 15 hours a week") states a condition on a
   noun of the computation.
   The number right after its bound comparator is the condition's threshold,
   not an operand of the branch's arithmetic, so the executed subtraction no
   longer has to contain it. Every other number stays demanded.

The source sentences and candidates below are synthetic and test-made. They
are not policy text and not encoder outputs.
"""

from __future__ import annotations

import functools

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"


def _checks(content: str, cases: list[dict], source: str, citation: str) -> set[str]:
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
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
    )
    return {issue.check for issue in analysis.issues}


def _parameter(name: str, value: str, dtype: str, excerpt: str, citation: str) -> str:
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: parameter
            source:
              corpus_citation_path: {citation}
              excerpt: "{excerpt}"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          {value}
"""


def _derived(
    name: str, formula: str, excerpt: str, citation: str, dtype: str = "Money"
) -> str:
    unit = "    unit: USD\n" if dtype == "Money" else ""
    return f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: {dtype}
    period: Month
{unit}    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {citation}
              excerpt: "{excerpt}"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          {formula}
"""


def _inputs(*names: tuple[str, str]) -> str:
    return "".join(
        f"""  - name: {name}
    entity: Household
    dtype: {dtype}
    period: Month
"""
        + ("    unit: USD\n" if dtype == "Money" else "")
        for name, dtype in names
    )


# --- 1. A divisor in a sentence that also states a percent -----------------

LIMIT_CITATION = "us/regulation/7/273/98/a/3/i"
LIMIT_PREFIX = "us:regulations/7-cfr/273/98/a/3/i"
LIMIT_FIRST = (
    "(i) 150 percent of the yearly base amount shall be divided by 12 to set "
    "the monthly limit."
)
LIMIT_SECOND = (
    "For units larger than six persons, the yearly step amount is multiplied "
    "by 150 percent and divided by 12."
)
LIMIT_SOURCE = f"{LIMIT_FIRST} {LIMIT_SECOND}"


def _limit_module(
    *,
    rate: str = "1.50",
    divisor: str = "12",
    limit_formula: str = "yearly_base_amount * limit_rate / months_per_year",
    step_formula: str = (
        "if unit_size > step_size_threshold: "
        "yearly_step_amount * limit_rate / months_per_year else: 0"
    ),
) -> str:
    c = LIMIT_CITATION
    return (
        f"""format: rulespec/v1
module:
  summary: Synthetic monthly limit.
  source_verification:
    corpus_citation_path: {c}
inputs:
"""
        + _inputs(
            ("yearly_base_amount", "Money"),
            ("yearly_step_amount", "Money"),
            ("unit_size", "Count"),
        )
        + "rules:\n"
        + _parameter("limit_rate", rate, "Rate", LIMIT_FIRST, c)
        + _parameter("months_per_year", divisor, "Integer", LIMIT_FIRST, c)
        + _parameter("step_size_threshold", "6", "Count", LIMIT_SECOND, c)
        + _derived("monthly_limit", limit_formula, LIMIT_FIRST, c)
        + _derived("monthly_step", step_formula, LIMIT_SECOND, c)
    )


def _limit_case(name: str, base, step, size, limit, monthly_step) -> dict:
    p = LIMIT_PREFIX
    return {
        "name": name,
        "period": "2026-07",
        "input": {
            f"{p}#input.yearly_base_amount": base,
            f"{p}#input.yearly_step_amount": step,
            f"{p}#input.unit_size": size,
        },
        "output": {
            f"{p}#monthly_limit": limit,
            f"{p}#monthly_step": monthly_step,
        },
    }


# 12,000 * 1.5 / 12 = 1,500 and 2,400 * 1.5 / 12 = 300.
LIMIT_CASES = [
    _limit_case("seven_persons", 12000, 2400, 7, 1500, 300),
    _limit_case("six_persons", 12000, 2400, 6, 1500, 0),
]


def test_percent_elsewhere_adds_an_inert_rate_reading_of_the_divisor():
    # The trigger of the false refusal: `12` gets a second reading, 0.12, that
    # needs a rate context, and the span has none.
    profile = _numeric_profile_for_citation_path(LIMIT_CITATION)
    readings = [
        (occurrence.value, occurrence.requires_rate_context)
        for occurrence in extract_typed_numeric_occurrences_from_text(
            LIMIT_FIRST, profile=profile
        )
        if occurrence.raw == "12"
    ]
    assert sorted(readings) == [(0.12, True), (12.0, False)]


def test_correct_divisor_and_percent_candidate_is_witnessed():
    checks = _checks(_limit_module(), LIMIT_CASES, LIMIT_SOURCE, LIMIT_CITATION)
    assert UNWITNESSED not in checks


def test_multiplying_by_the_rate_reading_of_the_divisor_is_still_unwitnessed():
    # Known-bad: 0.12 is no reading of "divided by 12".
    content = _limit_module(
        limit_formula="yearly_base_amount * limit_rate * 0.12",
        step_formula=(
            "if unit_size > step_size_threshold: "
            "yearly_step_amount * limit_rate * 0.12 else: 0"
        ),
    )
    cases = [
        _limit_case("seven_persons", 12000, 2400, 7, 2160, 432),
        _limit_case("six_persons", 12000, 2400, 6, 2160, 0),
    ]
    assert UNWITNESSED in _checks(content, cases, LIMIT_SOURCE, LIMIT_CITATION)


def test_dividing_by_another_number_is_still_unwitnessed():
    # Known-bad: the source divides by 12, the formula by 100.
    content = _limit_module(divisor="100")
    cases = [
        _limit_case("seven_persons", 12000, 2400, 7, 180, 36),
        _limit_case("six_persons", 12000, 2400, 6, 180, 0),
    ]
    assert UNWITNESSED in _checks(content, cases, LIMIT_SOURCE, LIMIT_CITATION)


def test_percent_used_as_a_whole_number_is_still_unwitnessed():
    # Known-bad: "multiplied by 150 percent" is the rate 1.50, not 150.
    content = _limit_module(rate="150")
    cases = [
        _limit_case("seven_persons", 12000, 2400, 7, 150000, 30000),
        _limit_case("six_persons", 12000, 2400, 6, 150000, 0),
    ]
    assert UNWITNESSED in _checks(content, cases, LIMIT_SOURCE, LIMIT_CITATION)


GREATER_FIRST = (
    "(i) The greater of 140 or 150 percent of the yearly base amount shall be "
    "divided by 12 to set the monthly limit."
)


def _greater_module(low_rate: str) -> str:
    c = LIMIT_CITATION
    return (
        f"""format: rulespec/v1
module:
  summary: Synthetic monthly limit.
  source_verification:
    corpus_citation_path: {c}
inputs:
"""
        + _inputs(("yearly_base_amount", "Money"))
        + "rules:\n"
        + _parameter("low_rate", low_rate, "Rate", GREATER_FIRST, c)
        + _parameter("limit_rate", "1.50", "Rate", GREATER_FIRST, c)
        + _parameter("months_per_year", "12", "Integer", GREATER_FIRST, c)
        + _derived(
            "monthly_limit",
            "max(yearly_base_amount * low_rate, yearly_base_amount * limit_rate)"
            " / months_per_year",
            GREATER_FIRST,
            c,
        )
    )


def test_rate_reading_of_a_listed_percent_still_refuses_the_whole_number():
    # Known-bad: 140 in "140 or 150 percent" is a rate; the extractor gives it
    # no rate context, and only a divisor's rate reading is dropped, so a
    # formula with 140 instead of 1.40 must not pass.
    p = LIMIT_PREFIX
    cases = [
        {
            "name": "base",
            "period": "2026-07",
            "input": {f"{p}#input.yearly_base_amount": 12000},
            "output": {f"{p}#monthly_limit": 140000},
        }
    ]
    checks = _checks(_greater_module("140"), cases, GREATER_FIRST, LIMIT_CITATION)
    assert UNWITNESSED in checks


# --- 2. The threshold of a relative condition clause ------------------------

RENT_CITATION = "us/regulation/7/273/98/b/2/ii"
RENT_PREFIX = "us:regulations/7-cfr/273/98/b/2/ii"
RENT_SOURCE = (
    "(ii) Pensions; strike pay; the gross rent minus the upkeep costs from a "
    "lot in which a member of the unit is not actively working at least 15 "
    "hours a week."
)


def _rent_module(*, net_formula: str = "gross_rent - upkeep_costs") -> str:
    c = RENT_CITATION
    excerpt = RENT_SOURCE[5:]
    return (
        f"""format: rulespec/v1
module:
  summary: Synthetic rent income.
  source_verification:
    corpus_citation_path: {c}
inputs:
"""
        + _inputs(
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        )
        + "rules:\n"
        + _parameter("work_hours_threshold", "15", "Decimal", excerpt, c)
        + _derived("net_rent", net_formula, excerpt, c)
        + _derived(
            "rent_counted",
            "weekly_work_hours < work_hours_threshold",
            excerpt,
            c,
            dtype="Judgment",
        )
        + _derived(
            "counted_net_rent",
            "if rent_counted: net_rent else: 0",
            excerpt,
            c,
        )
    )


def _rent_case(name: str, rent, costs, hours, net, counted, amount) -> dict:
    p = RENT_PREFIX
    return {
        "name": name,
        "period": "2026-07",
        "input": {
            f"{p}#input.gross_rent": rent,
            f"{p}#input.upkeep_costs": costs,
            f"{p}#input.weekly_work_hours": hours,
        },
        "output": {
            f"{p}#net_rent": net,
            f"{p}#rent_counted": counted,
            f"{p}#counted_net_rent": amount,
        },
    }


RENT_CASES = [
    _rent_case("below", 1000, 300, 14, 700, "holds", 700),
    _rent_case("at", 1000, 300, 15, 700, "not_holds", 0),
    _rent_case("above", 1000, 300, 16, 700, "not_holds", 0),
]


def _threshold_spans(text: str) -> list[str]:
    return [text[a:b] for a, b in sc._relative_condition_threshold_spans(text)]


def test_relative_clause_threshold_is_marked():
    assert _threshold_spans(RENT_SOURCE) == ["15"]
    assert _threshold_spans(
        "the wages of each member who is at least 18 and less than 60 years old"
    ) == ["18", "60"]
    assert _threshold_spans("a home whose owner has more than $2,000 saved") == [
        "2,000"
    ]


def test_other_numbers_are_not_marked():
    # Known-bad readings: a difference, an arithmetic floor, a number outside
    # the clause, a number without a bound comparator, and a clause that ends
    # at a comma before the comparator.
    for text in (
        "the amount by which income exceeds 130 percent of the limit",
        "the extent to which costs are more than $50",
        "the rent minus $20, but not less than $10",
        "the rent minus 20 for a lot in which a member works",
        "a lot in which a member works 15 hours a week",
        "a lot in which a member works, at least 15 hours a week",
        "income that is at least 20 percent of the limit",
        "costs of which not more than $200 a month may be deducted",
        "shelter costs, for which no more than $569 may be deducted",
        "rent under which the unit pays no more than 30 percent of income",
        "expenses for which the member is responsible that are more than $35",
        "a lot in which a member works minus at least $5",
    ):
        assert _threshold_spans(text) == [], text


def test_computation_number_beside_the_threshold_stays_demanded():
    text = "the rent minus $20 from a lot in which a member works at least 20 hours"
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "clause", text, 0, len(text)
    )
    profile = _numeric_profile_for_citation_path(RENT_CITATION)
    occurrences = sc._formula_branch_computation_occurrences(
        branch,
        interval=None,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
    )
    # Only the subtracted $20 is demanded; the threshold after `at least` is not.
    assert {occurrence.value for occurrence in occurrences} == {20.0}
    assert all(
        occurrence.end <= text.index(" from a lot") for occurrence in occurrences
    )


def test_correct_split_condition_candidate_is_witnessed():
    checks = _checks(_rent_module(), RENT_CASES, RENT_SOURCE, RENT_CITATION)
    assert UNWITNESSED not in checks


def test_amount_in_the_computation_clause_is_still_demanded():
    # Known-bad: the computation also subtracts an amount; the formula never
    # does. The amount equals the clause's threshold in the second source, so
    # the mask must be by position, not by value.
    for source in (
        RENT_SOURCE.replace("upkeep costs", "upkeep costs and $25"),
        RENT_SOURCE.replace("upkeep costs", "upkeep costs and $15"),
    ):
        content = _rent_module().replace(RENT_SOURCE[5:], source[5:])
        assert UNWITNESSED in _checks(content, RENT_CASES, source, RENT_CITATION), (
            source
        )


def test_wrong_arithmetic_is_still_unwitnessed():
    # Known-bad: the source subtracts the costs; the formula adds them.
    content = _rent_module(net_formula="gross_rent + upkeep_costs")
    cases = [
        _rent_case("below", 1000, 300, 14, 1300, "holds", 1300),
        _rent_case("at", 1000, 300, 15, 1300, "not_holds", 0),
        _rent_case("above", 1000, 300, 16, 1300, "not_holds", 0),
    ]
    assert UNWITNESSED in _checks(content, cases, RENT_SOURCE, RENT_CITATION)


def test_clause_threshold_operator_follows_comparator_and_negators():
    def operators(text: str) -> list[tuple[float, str]]:
        return [
            (threshold.value, threshold.operator)
            for threshold in sc._relative_condition_thresholds(text)
        ]

    assert operators(RENT_SOURCE) == [(15.0, "<")]
    assert operators("a lot in which no member works at least 15 hours") == [
        (15.0, "<")
    ]
    assert operators("each member who works more than 20 hours") == [(20.0, ">")]
    assert operators("each member who works no more than 20 hours") == [(20.0, "<=")]
    assert operators("a home whose owner has fewer than 3 cars") == [(3.0, "<")]
    # A percent is a rate of another amount, not a plain threshold.
    assert operators("each member whose pay is more than 130 percent of x") == []


def test_wrong_comparator_on_the_split_condition_is_unwitnessed():
    # Known-bad: the clause states `< 15` ("not ... at least 15"); `<=` and
    # the inverted `>=` must not pass, nor a condition rule that is unused.
    for formula, at_threshold in (
        ("weekly_work_hours <= work_hours_threshold", "holds"),
        ("weekly_work_hours >= work_hours_threshold", None),
    ):
        content = _rent_module().replace(
            "weekly_work_hours < work_hours_threshold", formula
        )
        if at_threshold == "holds":
            cases = [
                _rent_case("below", 1000, 300, 14, 700, "holds", 700),
                _rent_case("at", 1000, 300, 15, 700, "holds", 700),
                _rent_case("above", 1000, 300, 16, 700, "not_holds", 0),
            ]
        else:
            cases = [
                _rent_case("below", 1000, 300, 14, 700, "not_holds", 0),
                _rent_case("at", 1000, 300, 15, 700, "holds", 700),
                _rent_case("above", 1000, 300, 16, 700, "holds", 700),
            ]
        assert UNWITNESSED in _checks(content, cases, RENT_SOURCE, RENT_CITATION), (
            formula
        )
