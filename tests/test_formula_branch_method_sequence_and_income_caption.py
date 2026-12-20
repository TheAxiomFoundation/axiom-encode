"""Three structural readings in the complete-source companion-test checks.

1. A method stated as two ordered steps ("calculated by first subtracting ...
   and dividing ...") used to put the adverb `first` into the numbers that the
   executed formula must contain, as the value 1. No correct formula contains
   it, so `complete-source-unit:tests/formula-branch-unwitnessed` refused a
   correct candidate. Only that adverb is masked now.
2. A labeled published income table (`Table 1: Net Monthly Income Limit (N% of
   Federal Poverty Level)` above all eight size rows and the additional-member
   row) has a descriptive percentage caption, as the two older layouts already
   have. The caption is masked from computation classification only when the
   complete table follows it.
3. A rounding direction stated after the verb ("rounded upward", "rounding the
   results upwards as necessary", "round the amount up to the nearest higher
   dollar") used to fall back to "downward", because only the bare verb was
   read. A correct `ceil` formula was then refused as
   `complete-source-unit:tests/rounding-formula-absent`. The direction is now
   read from the phrase that starts at the verb, inside its clause.

The source sentences, tables and candidates below are synthetic and test-made.
They are not policy text and not encoder outputs.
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

# --- 1. The two-step method -------------------------------------------------

CITATION = "us/regulation/7/273/99/c/2/ii"
PREFIX = "us:regulations/7-cfr/273/99/c/2/ii"

METHOD = (
    "This share is calculated by first subtracting the allowed repairs from "
    "the lodger's rent and dividing the rent evenly among the tenants, "
    "including the lodger."
)


def _source(method: str = METHOD) -> str:
    return (
        "(ii) Rent. A share of the rent of a lodger is counted for the other "
        f"tenants. {method} All but the lodger's share is counted for the other "
        "tenants."
    )


def _rule(name: str, formula: str, excerpt: str) -> str:
    return f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    source: synthetic rent share (ii)
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{excerpt}"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          {formula}
"""


def _module(
    *,
    excerpt: str = METHOD,
    after_formula: str = "lodger_rent - allowed_repairs",
    extra_parameter: str = "",
) -> str:
    return (
        f"""format: rulespec/v1
module:
  summary: Synthetic rent share.
  source_verification:
    corpus_citation_path: {CITATION}
inputs:
  - name: lodger_rent
    entity: Household
    dtype: Money
    period: Month
    unit: USD
  - name: allowed_repairs
    entity: Household
    dtype: Money
    period: Month
    unit: USD
  - name: tenant_count
    entity: Household
    dtype: Count
    period: Month
  - name: lodger_count
    entity: Household
    dtype: Count
    period: Month
rules:
{extra_parameter}"""
        + _rule("lodger_rent_after_repairs", after_formula, excerpt)
        + _rule(
            "lodger_rent_per_tenant",
            "lodger_rent_after_repairs / tenant_count",
            excerpt,
        )
        + _rule(
            "lodger_rent_counted_for_other_tenants",
            "lodger_rent_per_tenant * (tenant_count - lodger_count)",
            "A share of the rent of a lodger is counted for the other tenants.",
        )
    )


def _case(name: str, rent, repairs, tenants, lodgers, after, per, counted) -> dict:
    return {
        "name": name,
        "period": "2026-07",
        "input": {
            f"{PREFIX}#input.lodger_rent": rent,
            f"{PREFIX}#input.allowed_repairs": repairs,
            f"{PREFIX}#input.tenant_count": tenants,
            f"{PREFIX}#input.lodger_count": lodgers,
        },
        "output": {
            f"{PREFIX}#lodger_rent_after_repairs": after,
            f"{PREFIX}#lodger_rent_per_tenant": per,
            f"{PREFIX}#lodger_rent_counted_for_other_tenants": counted,
        },
    }


CASES = [
    _case("one_lodger", 1200, 300, 3, 1, 900, 300, 600),
    _case("two_lodgers", 1200, 0, 4, 2, 1200, 300, 600),
]


def _checks(content: str, cases: list[dict], source: str) -> set[str]:
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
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
    )
    return {issue.check for issue in analysis.issues}


def _spans(text: str) -> list[str]:
    return [text[a:b] for a, b in sc._method_sequence_adverb_spans(text)]


def test_two_step_method_marks_only_the_adverb():
    assert _spans(METHOD) == ["first"]
    assert _spans("found by first adding the fees and then rounding the sum") == [
        "first"
    ]


def test_ordinal_first_keeps_its_value():
    # Known-bad readings: each `first` here is an ordinal or has no second step.
    for text in (
        "the first $50 of the rent is excluded and dividing is not allowed",
        "paid by the first day of the month and counting from then",
        "the first 20 hours of work and training count",
        "calculated by first subtracting the allowed repairs from the rent.",
        "By first subtracting the repairs and dividing the rent evenly",
        "by first-class mail and forwarding the notice",
        "by first subtracting the repairs; dividing the rent comes later",
    ):
        assert _spans(text) == [], text


def test_method_numbers_stay_demanded():
    text = (
        "calculated by first subtracting $20 from the rent and dividing the rest by 3"
    )
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "clause", text, 0, len(text)
    )
    profile = _numeric_profile_for_citation_path(CITATION)
    occurrences = sc._formula_branch_computation_occurrences(
        branch,
        interval=None,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
    )
    values = sorted(occurrence.value for occurrence in occurrences)
    assert values == [3.0, 20.0]


def test_correct_two_step_candidate_is_witnessed():
    assert UNWITNESSED not in _checks(_module(), CASES, _source())


def test_unasserted_method_is_still_unwitnessed():
    # Known-bad: no case asserts the outputs that execute the method.
    cases = [
        {
            **case,
            "output": {
                f"{PREFIX}#lodger_rent_counted_for_other_tenants": case["output"][
                    f"{PREFIX}#lodger_rent_counted_for_other_tenants"
                ]
            },
        }
        for case in CASES
    ]
    assert UNWITNESSED in _checks(_module(), cases, _source())


def test_stated_amount_missing_from_the_formula_is_still_unwitnessed():
    # Known-bad: the method states $20; the formula never uses it.
    method = (
        "This share is calculated by first subtracting $20 from the lodger's "
        "rent and dividing the rent evenly among the tenants, including the "
        "lodger."
    )
    content = _module(
        excerpt=method,
        after_formula="lodger_rent - allowed_repairs",
    )
    assert UNWITNESSED in _checks(content, CASES, _source(method))


ORDINAL_METHOD = (
    "This share is calculated by subtracting the first $10 of the lodger's "
    "rent and dividing the rent evenly among the tenants, including the "
    "lodger."
)
TEN_PARAMETER = f"""  - name: first_rent_exclusion
    kind: parameter
    dtype: Money
    unit: USD
    source: synthetic rent share (ii)
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: value
            source:
              corpus_citation_path: {CITATION}
              excerpt: "$10"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          10
"""


def test_ordinal_first_in_the_method_is_still_demanded():
    # Known-bad: `the first $10` is an ordinal amount, not a step order. The
    # formula uses the $10, so the ordinal 1 is the only number it lacks.
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "clause", ORDINAL_METHOD, 0, len(ORDINAL_METHOD)
    )
    profile = _numeric_profile_for_citation_path(CITATION)
    values = {
        occurrence.value
        for occurrence in sc._formula_branch_computation_occurrences(
            branch,
            interval=None,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile=profile
            ),
        )
    }
    assert values == {1.0, 10.0}
    content = _module(
        excerpt=ORDINAL_METHOD,
        after_formula="lodger_rent - first_rent_exclusion",
        extra_parameter=TEN_PARAMETER,
    )
    cases = [
        _case("one_lodger", 1200, 0, 2, 1, 1190, 595, 595),
        _case("two_lodgers", 1210, 0, 4, 2, 1200, 300, 600),
    ]
    assert UNWITNESSED in _checks(content, cases, _source(ORDINAL_METHOD))


def test_an_ing_noun_after_first_keeps_its_value():
    # Known-bad: `first meeting` here is an ordinal before a noun.
    assert _spans("Payment is made by first meeting and filing the report.") == []
    assert (
        _spans("The fee is reduced by first billing cycle charges and closing costs.")
        == []
    )


# --- 2. The labeled income table ----------------------------------------------

HEADINGS = (
    "Household Size 48 States, District of Columbia, Guam, Virgin Islands Alaska Hawaii"
)


def _rows(sizes=range(1, 9)) -> str:
    return " ".join(
        f"{size} ${1000 + size:,} ${2000 + size:,} ${3000 + size:,}" for size in sizes
    )


def _table(
    caption: str = "Table 1: Net Monthly Income Limit (100% of Federal Poverty Level)",
    rows: str | None = None,
    tail: str = "Each Additional Member $401 $502 $603",
) -> str:
    return f"{caption} {HEADINGS} {_rows() if rows is None else rows} {tail}"


CAPTION = "(100% of Federal Poverty Level)"


def _masked(text: str) -> str:
    return sc._without_precomputed_income_table_percentage_captions(text)


def test_complete_labeled_table_masks_its_caption():
    text = (
        "The tables give the limits. "
        + _table()
        + " "
        + _table(
            caption="Table 2: Gross Monthly Income Limit (130% of Federal Poverty Level)",
            tail="Each Additional Member $404 $505 $606",
        )
    )
    masked = _masked(text)
    assert CAPTION not in masked
    assert "(130% of Federal Poverty Level)" not in masked
    assert len(masked) == len(text)
    assert "$1,001" in masked and "$606" in masked


def test_incomplete_or_prose_caption_is_kept():
    # Known-bad shapes: each keeps the caption, so it stays a computation.
    for text in (
        _table(rows=_rows(range(1, 8))),
        _table(tail="Each Additional Member $401 $502"),
        _table(tail=""),
        _table(
            caption="table 1: Net Monthly Income Limit (100% of Federal Poverty Level)"
        ),
        _table(
            caption="Table 1: Net Monthly Income Limit (100% of Federal Poverty Level)"
            " is computed as follows"
        ),
        "The net monthly income limit is (100% of Federal Poverty Level) for "
        "each household size.",
    ):
        assert CAPTION in _masked(text), text


def test_prose_percentage_of_poverty_stays_a_computation():
    assert sc.source_states_explicit_computation(
        "The net monthly income limit is 100% of Federal Poverty Level."
    )
    assert sc.source_states_explicit_computation(_table(rows=_rows(range(1, 8))))
    assert not sc.source_states_explicit_computation(_table())


# --- 3. The rounding direction -----------------------------------------------


def _obligation_directions(source: str) -> list[str]:
    return [
        direction
        for _branch, direction in sc._source_rounding_obligations(
            source, branches=(), active_branches=(), deferred_paths=set()
        )
    ]


def test_direction_after_the_verb_is_read():
    assert _obligation_directions(
        "The guideline is divided by 12, rounding the results upwards as necessary."
    ) == ["upward"]
    assert _obligation_directions(
        "The increment is divided by 12, and the results rounded upward if necessary."
    ) == ["upward"]
    assert _obligation_directions(
        "The agency shall round the 30 percent of net income up to the nearest "
        "higher dollar."
    ) == ["upward"]
    assert _obligation_directions(
        "The agency shall round the allotment down to the nearest lower dollar."
    ) == ["downward"]
    assert _obligation_directions(
        "The benefit is rounded to the nearest whole dollar."
    ) == ["nearest"]


def test_each_verb_keeps_its_own_direction():
    # Known-bad: a later phrase of the same sentence must not decide the first.
    assert _obligation_directions(
        "The agency shall round the amount up to the nearest dollar or round the "
        "allotment down to the nearest lower dollar."
    ) == ["upward", "downward"]


def test_a_floor_or_cap_after_the_rule_is_not_a_direction():
    # Known-bad readings: the rule is nearest, or `round` is no verb at all.
    assert _obligation_directions(
        "Benefits are rounded to the nearest dollar down to a floor of $10."
    ) == ["nearest"]
    assert _obligation_directions(
        "The cost of each round trip up to $30 is allowed."
    ) == ["downward"]


def test_a_later_particle_is_not_a_direction():
    # Known-bad readings: the `up` belongs to another verb, or no direction is
    # stated, so the old fallback (downward) stays.
    for text in (
        "The agency shall round the amount and add up to $5.",
        "The agency shall round the figure, then sum up to the cap.",
        "The agency shall not round the 30 percent of net income at all.",
        "The agency shall round the amount before adding it up.",
        "Amounts are rounded if a fraction comes up.",
        "The agency shall round the amount of the upward adjustment.",
    ):
        assert _obligation_directions(text) == ["downward"], text


ROUNDING_ABSENT = "complete-source-unit:tests/rounding-formula-absent"
LIMIT_SENTENCE = (
    "The annual limit shall be divided by 12 to determine the monthly limit, "
    "rounding the result upward as necessary."
)
LIMIT_SOURCE = f"(ii) Monthly limit. {LIMIT_SENTENCE}"


def _limit_module(function: str) -> str:
    return f"""format: rulespec/v1
module:
  summary: Synthetic monthly limit.
  source_verification:
    corpus_citation_path: {CITATION}
inputs:
  - name: annual_limit
    entity: Household
    dtype: Money
    period: Month
    unit: USD
rules:
  - name: months_per_year_divisor
    kind: parameter
    dtype: Integer
    source: synthetic monthly limit (ii)
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: value
            source:
              corpus_citation_path: {CITATION}
              excerpt: "divided by 12"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          12
  - name: monthly_limit
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    source: synthetic monthly limit (ii)
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{LIMIT_SENTENCE}"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          {function}(annual_limit / months_per_year_divisor)
"""


def _limit_case(name: str, annual: int, monthly: int) -> dict:
    return {
        "name": name,
        "period": "2026-07",
        "input": {f"{PREFIX}#input.annual_limit": annual},
        "output": {f"{PREFIX}#monthly_limit": monthly},
    }


def test_upward_rounding_needs_a_ceiling_formula():
    ceil_cases = [_limit_case("exact", 12000, 1000), _limit_case("up", 12001, 1001)]
    assert ROUNDING_ABSENT not in _checks(
        _limit_module("ceil"), ceil_cases, LIMIT_SOURCE
    )
    # Known-bad: a floor formula for "rounding the result upward" is refused.
    floor_cases = [_limit_case("exact", 12000, 1000), _limit_case("down", 12001, 1000)]
    assert ROUNDING_ABSENT in _checks(_limit_module("floor"), floor_cases, LIMIT_SOURCE)
