"""A State manual prints "133% FPG" where a statute says "of the federal poverty guideline".

The boundary check counts a case at the printed percentage of an amount only if the
source names that amount as the base. It has to know the two acronyms, also directly
behind the percentage.
"""

from __future__ import annotations

import functools
import operator
import re

import pytest

from axiom_encode.harness.source_completeness import (
    _percentage_place_named,
    _source_percentage_base_matches,
    analyze_complete_source_unit,
    collect_artifact_numeric_bindings,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us-mn/manual/dhs/chip/epm-2-2-3-3/block-6"
TARGET = "us-mn:manual/dhs/chip/epm-2-2-3-3/block-6"
OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _missing_boundaries(
    source: str,
    limits: tuple[tuple[str, float], ...],
    *relations: str,
    base: str,
    incomes: tuple[int, ...],
    own_limit_rule: bool = False,
    one_row: bool = False,
) -> list[float]:
    """Percentages that the check misses for `income <relation> base * rate`.

    The base is 1,000 in every case. Each case agrees with the made-up rule, so only
    the source can expose a wrong one.
    """

    def proof(excerpt: str, kind: str) -> str:
        return (
            "    metadata:\n      proof:\n        atoms:\n"
            "          - path: versions[0].formula\n"
            f"            kind: {kind}\n            source:\n"
            f"              corpus_citation_path: {CITATION}\n"
            f'              excerpt: "{excerpt}"\n'
        )

    def rule(name: str, kind: str, dtype: str, evidence: str, formula: str) -> str:
        owner = "    entity: Person\n    period: Month\n" if kind == "derived" else ""
        return (
            f"  - name: {name}\n    kind: {kind}\n    dtype: {dtype}\n{owner}{evidence}"
            "    versions:\n      - effective_from: '2026-01-01'\n"
            f"        formula: '{formula}'\n"
        )

    content = (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {CITATION}\ninputs:\n"
    ) + "".join(
        f"  - name: {name}\n    entity: Person\n    dtype: Money\n    period: Month\n"
        for name in ("income", base)
    )
    content += "rules:\n"
    comparisons = []
    for index, ((excerpt, rate), relation) in enumerate(
        zip(limits, relations, strict=True)
    ):
        content += rule(
            f"rate_{index}", "parameter", "Rate", proof(excerpt, "amount"), str(rate)
        )
        product = f"{base} * rate_{index}"
        if own_limit_rule:
            content += rule(
                f"limit_{index}", "derived", "Money", proof(excerpt, "formula"), product
            )
            product = f"limit_{index}"
        comparisons.append(f"income {relation} {product}")
    content += rule(
        "person_eligible",
        "derived",
        "Judgment",
        proof(source, "formula"),
        " and ".join(comparisons),
    )
    cases = []
    for income in incomes:
        eligible = all(
            OPERATORS[relation](income, round(rate * 1000))
            for (_excerpt, rate), relation in zip(limits, relations, strict=True)
        )
        output = {f"{TARGET}#person_eligible": "holds" if eligible else "not_holds"}
        if own_limit_rule:
            output |= {
                f"{TARGET}#limit_{index}": round(rate * 1000)
                for index, (_excerpt, rate) in enumerate(limits)
            }
        cases.append(
            {
                "name": f"income {income}",
                "period": "2026-01",
                "input": {
                    f"{TARGET}#input.income": income,
                    f"{TARGET}#input.{base}": 1000,
                },
                "output": output,
            }
        )
    if one_row:
        cases = [
            case
            | {
                "input": {},
                "tables": {"Person": [case["input"]]},
                "output": {name: [value] for name, value in case["output"].items()},
            }
            for case in cases
        ]
    bindings = collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    result = analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    )
    found = [issue for issue in result.issues if "boundary input" in issue]
    if not found:
        return []
    [issue] = found
    named = issue.split("missing: ", 1)[1].split(". Boundary details", 1)[0]
    return [float(value) for value in re.findall(r"=(\d+(?:\.\d+)?)", named)]


def _at_or_below(share: str, relation: str, base: str, **options) -> list[float]:
    options.setdefault("incomes", (0, 500, 1329, 1330, 1331, 9000))
    rate = options.pop("rate", 1.33)
    return _missing_boundaries(
        f"A person whose income is at or below {share} may enroll.",
        ((share.split(" or ")[0], rate),),
        relation,
        base=base,
        **options,
    )


@pytest.mark.parametrize(
    ("share", "base"),
    [
        (share, base)
        for acronym, bases in (
            (
                "FPG",
                ("federal_poverty_guideline", "federal_poverty_guidelines", "fpg"),
            ),
            ("FPL", ("federal_poverty_level", "poverty_level_amount", "fpl")),
        )
        for share in (
            f"133% {acronym}",
            f"133 percent {acronym}",
            f"133% of {acronym}",
            f"133% of the {acronym}",
        )
        for base in bases
    ]
    + [
        ("133% of the federal poverty guideline", "fpg"),
        ("133 percent FPL for family size", "family_size_fpl"),
        ("133% FPG for the household size", "fpg_for_household_size"),
    ],
)
def test_the_acronym_is_the_base_of_the_percentage(share, base):
    assert _at_or_below(share, "<=", base) == []
    assert _at_or_below(share, "<", base) == [1.33]


@pytest.mark.parametrize("share", ("133% FPG", "133% FPL", "133% of the FPG"))
def test_another_amount_is_not_the_base(share):
    assert _at_or_below(share, "<=", "state_median_income") == [1.33]


@pytest.mark.parametrize(
    ("share", "base"),
    (
        # The amount further on has no percentage of its own.
        ("133% FPG or the state median income", "state_median_income"),
        ("133% FPL for a family or the state median income", "state_median_income"),
        ("133% FPL or the need standard for family size", "need_standard"),
        # Only the two poverty acronyms are read directly behind a percentage.
        ("133% SMI", "state_median_income"),
        ("133% SMI", "smi"),
    ),
)
def test_a_name_from_further_on_is_not_the_base(share, base):
    assert _at_or_below(share, "<=", base) == [1.33]


@pytest.mark.parametrize(
    ("prefix", "matches"),
    [
        ("Alaska Income Limits\n", True),
        ("Alaska uses other limits. ", False),
        ("Alaska Income Limits\nMinnesota Income Limits\n", False),
        # A line in small letters or with a full stop is no heading.
        ("The limits of Alaska differ from ours\n", False),
        ("Alaska Has Other Limits.\n", False),
    ],
)
def test_only_the_current_heading_can_supply_the_place(prefix, matches):
    missing = _missing_boundaries(
        prefix + "A person whose income is at or below 133% FPG may enroll.",
        (("133% FPG", 1.33),),
        "<=",
        base="alaska_fpg",
        incomes=(0, 1329, 1330, 1331),
    )
    assert missing == ([] if matches else [1.33])


def test_the_first_percentage_cannot_borrow_the_second_base():
    assert _missing_boundaries(
        "A person whose income is at least 100% of state median income but at most "
        "133% FPG may enroll.",
        (("100% of state median income", 1.0), ("133% FPG", 1.33)),
        ">=",
        "<=",
        base="fpg",
        incomes=AROUND_BOTH,
    ) == [1.0]


def test_short_reference_still_matches_without_expanding_the_input():
    assert (
        _missing_boundaries(
            "The federal poverty guidelines (FPG) apply. A person whose income is at "
            "or below 133% of the guidelines for family size may enroll.",
            (("133% of the guidelines for family size", 1.33),),
            "<=",
            base="family_size_fpg",
            incomes=(0, 1329, 1330, 1331),
        )
        == []
    )


@pytest.mark.parametrize(
    "base", ["fpg_ak", "alaska_fpg", "fpg_pr", "fpg_contiguous", "lower_48_fpg"]
)
def test_a_different_place_cannot_supply_minnesotas_limits(base):
    assert _missing_boundaries(
        "People whose PAI is equal to or greater than 100% FPG, but equal to or "
        "less than 133% FPG using the MinnesotaCare income methodology and "
        "household composition rules are eligible for MinnesotaCare.",
        (("100% FPG", 1.0), ("133% FPG", 1.33)),
        ">=",
        "<=",
        base=base,
        incomes=AROUND_BOTH,
    ) == [1.0, 1.33]


@pytest.mark.parametrize(
    ("share", "base"),
    [
        ("133% fpg", "federal_poverty_guideline"),
        ("133% FPG for a family of the same size", "family_size_fpg"),
        ("133% FPG for the family size", "family_size_fpg"),
        ("133% FPG for a household of that size", "household_size_fpg"),
        ("133% FPG for family size", "family_size_fpg"),
        ("133% FPG", "mn_fpg"),
        ("133% FPG", "xyz_fpg"),
    ],
)
def test_recognized_qualifiers(share, base):
    assert _at_or_below(share, "<=", base) == []


@pytest.mark.parametrize(
    "middle", ["family 2", "family $50", "family above", "family state median income"]
)
def test_size_cannot_swallow_another_amount(middle):
    assert _at_or_below(f"133% FPG for {middle} size", "<=", "family_size_fpg") == [
        1.33
    ]


@pytest.mark.parametrize(
    ("suffix", "base", "matches"),
    [
        ("FPGextra", "federal_poverty_guideline", False),
        ("FPIG", "federal_poverty_guideline", False),
        ("(FPL)", "federal_poverty_level", False),
        ("federal poverty level", "federal_poverty_level", False),
        ("income", "income", False),
        ("FPG in West Virginia", "va_fpg", False),
        ("FPG in West Virginia", "wv_fpg", True),
        ("FPG in New York", "ny_fpg", True),
        ("of FPG", "fpg_ak", False),
        ("of the federal poverty guideline", "fpg_ak", False),
        ("of Alaska FPG", "alaska_fpg", True),
        ("of FPGextra", "federal_poverty_guideline", False),
        ("of nonFPG", "poverty_guideline", False),
        ("of state income 150% FPG", "fpg", False),
        ("of state income 150 percent FPG", "fpg", False),
        ("of state income at most FPG", "fpg", False),
        ("of state income above FPG", "fpg", False),
        ("of the 2026 FPG", "fpg", True),
        ("of the FY 2027 federal income poverty guidelines", "fpg", True),
        ("of the Federal Poverty Income Guidelines (FPIG)", "fpg", True),
        ("of the state income FPG", "fpg", False),
        ("of the 20 FPG", "fpg", False),
        # The words of the name are printed there, and that is enough.
        ("of FPG for family 2 size", "family_size_fpg", True),
        ("of FPG for family size", "family_size_fpg", True),
        ("of FPG in Alaska", "fpg_ak", True),
        ("FPG. Alaska has other rules", "fpg_ak", False),
        ("FPG", "fpg_oh", False),
        ("FPG", "fpg_as", False),
        ("FPG", "fpg_vi", False),
        ("of family size", "family_size", True),
        ("of the guidelines", "fpg", False),
        ("of the federal poverty guideline", "fpg", True),
        ("FPG", "federal_poverty_guideline", True),
        ("FPG", "fpg", True),
        ("in Alaska FPG", "fpg", False),
        ("FPG in Alaska", "fpg_ak", True),
        ("FPG in PR", "puerto_rico_fpg", True),
        ("FPG in the lower 48", "lower_48_fpg", True),
        ("FPG in contiguous states", "contiguous_fpg", True),
        ("FPG in the state", "fpg_in", False),
        # A place written out counts anywhere in the name.
        ("FPG in Alaska", "fpg_for_alaska_household", True),
        # A code counts at either end of the name and beside the amount.
        ("FPG", "ak_household_fpg", False),
        ("FPG", "fpg_for_household_ak", False),
        ("FPG", "household_ak_poverty_guideline", False),
        ("FPG", "household_ak_federal_poverty_guideline", False),
        ("FPG", "federal_poverty_guideline_ak_household", False),
        ("FPL", "poverty_level_ak_household", False),
        ("FPG for family size", "fpg_ak_for_family_size", False),
        ("FPG for family size", "family_size_ak_fpg", False),
        ("FPG in Alaska for a family", "household_fpg_ak", True),
        # Each place in the name needs its own evidence.
        ("FPG in Alaska", "fpg_ak_hi", False),
        ("FPG in Alaska and Hawaii", "fpg_ak_hi", True),
        # The point of an amount doesn't end the clause.
        ("FPG, now $1,330.50, in Alaska", "fpg_ak", True),
        # Everywhere else it is a word: no Indiana, no Oregon.
        ("FPG", "fpg_for_individual_or_household", True),
        ("FPG", "fpg_for_person_in_household", True),
        ("of the FPG in effect", "fpg_in_effect", True),
        # A name that doesn't say poverty isn't its amount.
        ("FPG for family size", "family_size", False),
        ("FPG", "guideline_amount", False),
        # The second number belongs to the same base.
        ("of 100% FPL", "fpl", True),
        ("of the 100% FPL", "fpl", True),
    ],
)
def test_base_at_a_numeric_token(suffix, base, matches):
    text = f"133 percent {suffix}"
    boundary = next(
        iter(extract_typed_numeric_occurrences_from_text(text, profile="en-US"))
    )
    assert text[boundary.end :].startswith(" percent")
    assert (
        _source_percentage_base_matches(text, boundary=boundary, base_name=base)
        is matches
    )


@pytest.mark.parametrize(
    "word",
    [
        "the",
        "current",
        "applicable",
        "appropriate",
        "annual",
        "monthly",
        "federal",
        "HHS",
    ],
)
def test_a_word_that_may_stand_before_the_amount(word):
    text = f"133 percent of {word} FPG"
    [boundary] = extract_typed_numeric_occurrences_from_text(text, profile="en-US")

    assert _source_percentage_base_matches(text, boundary=boundary, base_name="fpg")


@pytest.mark.parametrize(
    ("citation", "place", "named"),
    [
        ("us-or/manual/fpg", "or", True),
        ("us-mn/manual/or/or-1", "or", False),
        ("us/guidance/poverty-guidelines/new-york", "ny", True),
    ],
)
def test_the_citation_path_names_its_jurisdiction_or_a_whole_place(
    citation, place, named
):
    evidence = ("income at or below 133% FPG", citation)

    assert _percentage_place_named(place, evidence) is named


# Pieces of stored pages and of the U.S. Code. Each prints the words of the name.
STORED = (
    (  # Louisiana, SNAP, E-0280, page 4
        "When a BBCE household reports or the agency learns that their gross monthly "
        "income exceeds 130% of the FPL for their household size, verification of the "
        "household’s income must be requested.",
        (("130% of the FPL for their household size", 1.3),),
        "fpl_for_household_size",
        ((">",), []),
        ((">=",), [1.3]),
    ),
    (  # Georgia, SNAP, 3720, block 6
        "When an AU reports income changes that exceed 130% of the FPL for the AU’s "
        "size, the agency must reestablish the AU’s eligibility.",
        (("130% of the FPL for the AU’s size", 1.3),),
        "fpl_for_au_size",
        ((">",), []),
        ((">=",), [1.3]),
    ),
    (  # Wisconsin, FoodShare handbook, release 26-01, page 268
        "A sponsored immigrant is considered indigent if the sum of the immigrant's "
        "own income plus any cash, food, housing, in-kind assistance, or other "
        "assistance provided by other individuals, including their sponsor does not "
        "exceed 130% of the FPL for the FoodShare assistance group's size.",
        (("130% of the FPL for the FoodShare assistance group's size", 1.3),),
        "fpl_for_assistance_group_size",
        (("<=",), []),
        (("<",), [1.3]),
    ),
    (  # 26 USC 36B(c)(1)(A). Its first number has no base of its own.
        "The term “applicable taxpayer” means, with respect to any taxable year, a "
        "taxpayer whose household income for the taxable year equals or exceeds 100 "
        "percent but does not exceed 400 percent of an amount equal to the poverty "
        "line for a family of the size involved.",
        (
            ("equals or exceeds 100 percent", 1.0),
            ("400 percent of an amount equal to the poverty line", 4.0),
        ),
        "poverty_line_for_family_size_involved",
        ((">=", "<="), [1.0]),
        ((">=", "<"), [1.0, 4.0]),
    ),
    (  # Nebraska, 475 NAC 1-002.64
        "The training wage of at least 85% of the federal or state minimum wage may "
        "be paid to employees under age 20 for up to 90 days under certain "
        "conditions.",
        (("85% of the federal or state minimum wage", 0.85),),
        "federal_or_state_minimum_wage",
        ((">=",), []),
        ((">",), [0.85]),
    ),
)


@pytest.mark.parametrize(("sentence", "limits", "base", "right", "wrong"), STORED)
def test_what_main_reads_in_stored_law_stays_read(sentence, limits, base, right, wrong):
    around = {
        round(rate * 1000) + step for _excerpt, rate in limits for step in (-1, 0, 1)
    }
    for relations, missing in (right, wrong):
        assert (
            _missing_boundaries(
                sentence,
                limits,
                *relations,
                base=base,
                incomes=(0, 500, *sorted(around), 9000),
            )
            == missing
        )


@pytest.mark.parametrize(
    "rest",
    [
        " (200% FPG)",
        "/200% FPG",
        " or the FPG",
        " and FPG",
        "\n- the FPG table lists the family sizes",
    ],
)
@pytest.mark.parametrize("median", ["state median income", "SMI"])
def test_a_later_amount_does_not_lend_its_name(median, rest):
    assert _missing_boundaries(
        f"A family may enroll if its income is at or below 60% of {median}{rest}",
        ((f"60% of {median}", 0.6),),
        "<=",
        base="fpg",
        incomes=(0, 500, 599, 600, 601, 9000),
    ) == [0.6]


@pytest.mark.parametrize("between", [" but at most ", " (", "/"])
def test_a_name_behind_the_next_percentage_still_counts_for_the_first(between):
    """Wrong for the first percentage, and older than the two acronyms: #3196."""

    text = f"at least 100% of state median income{between}133% of FPL"
    first, second = extract_typed_numeric_occurrences_from_text(text, profile="en-US")

    assert _source_percentage_base_matches(text, boundary=first, base_name="fpl")
    assert _source_percentage_base_matches(text, boundary=second, base_name="fpl")


@pytest.mark.parametrize(("relation", "missing"), [("<=", []), ("<", [0.25])])
def test_a_base_may_hold_a_percentage_of_its_own(relation, missing):
    """42 USC 1472(g)(1), its last sentence."""

    assert (
        _missing_boundaries(
            "Deferred amounts shall not exceed 25 percent of the amount of the payment "
            "due at 1 percent interest and shall be subject to recapture.",
            (("25 percent of the amount of the payment due at 1 percent", 0.25),),
            relation,
            base="payment_due_at_1_percent_interest",
            incomes=(0, 249, 250, 251, 9000),
        )
        == missing
    )


@pytest.mark.parametrize(("base", "missing"), [("mn_fpg", []), ("fpg_ak", [1.33])])
def test_a_case_written_as_one_row_sees_the_same_places(base, missing):
    assert _at_or_below("133% FPG", "<=", base, one_row=True) == missing


def test_a_case_beside_the_limit_does_not_count():
    beside = (0, 500, 1329, 1331, 9000)

    assert _at_or_below(
        "133% FPG", "<=", "federal_poverty_guideline", incomes=beside
    ) == [1.33]


def test_another_percentage_of_the_guideline_does_not_count():
    at_138_percent = (0, 500, 1379, 1380, 1381, 9000)

    assert _at_or_below(
        "133% FPG",
        "<=",
        "federal_poverty_guideline",
        rate=1.38,
        incomes=at_138_percent,
    ) == [1.33]


def test_the_limit_may_have_a_rule_of_its_own():
    def missing(relation: str) -> list[float]:
        return _at_or_below(
            "133% FPG", relation, "federal_poverty_guideline", own_limit_rule=True
        )

    assert missing("<=") == []
    assert missing("<") == [1.33]


BOTH_LIMITS = (
    ((">=", "<="), []),
    ((">=", "<"), [1.33]),
    ((">", "<="), [1.0]),
    ((">", "<"), [1.0, 1.33]),
)
AROUND_BOTH = (0, 500, 999, 1000, 1001, 1329, 1330, 1331, 9000)


@pytest.mark.parametrize(("relations", "missing"), BOTH_LIMITS)
def test_each_of_two_limits_has_its_own_base(relations, missing):
    assert (
        _missing_boundaries(
            "A person whose income is at least 100% FPG, but at most 133% FPG may "
            "enroll.",
            (("100% FPG", 1.0), ("133% FPG", 1.33)),
            *relations,
            base="federal_poverty_guideline",
            incomes=AROUND_BOTH,
        )
        == missing
    )


@pytest.mark.parametrize(("relations", "missing"), BOTH_LIMITS)
def test_a_page_that_words_both_limits_equal_to_or(relations, missing):
    """This needs both readings: of the acronym, and of "equal to or less than"."""

    assert (
        _missing_boundaries(
            "People whose PAI is equal to or greater than 100% FPG, but equal to or "
            "less than 133% FPG using the MinnesotaCare income methodology and "
            "household composition rules are eligible for MinnesotaCare.",
            (("100% FPG", 1.0), ("133% FPG", 1.33)),
            *relations,
            base="federal_poverty_guideline",
            incomes=AROUND_BOTH,
        )
        == missing
    )
