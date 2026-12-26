"""A case's dollars are read as a share of the printed base (#3170).

"At or below 133% of the federal poverty guideline" gives a range of shares. The
check for a case that runs the sentence's computation compared the dollars of the
case with 1.33 itself, so a right rule passed only with an income near 0.

Every rule and case here is made up. Each case follows the rule it tests, so only
the source text can show that a rule is wrong.
"""

from __future__ import annotations

import functools
from types import SimpleNamespace

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.source_completeness import (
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
BASE = "federal_poverty_guideline"
SOURCE = (
    "A person whose income is at or below 133% of the federal poverty guideline "
    "may enroll."
)
AROUND = (500, 1329, 1330, 1331, 9000)


def _issues(
    source: str,
    formula: str,
    rule,
    *,
    incomes=AROUND,
    base: str = BASE,
    rates=(("133%", 1.33),),
    guideline: float = 1000,
    extra_inputs: dict[str, object] | None = None,
    quoted: str | None = None,
) -> str:
    extra_inputs = extra_inputs or {}

    def proof(excerpt: str, kind: str) -> str:
        return (
            "    metadata:\n      proof:\n        atoms:\n"
            "          - path: versions[0].formula\n"
            f"            kind: {kind}\n            source:\n"
            f"              corpus_citation_path: {CITATION}\n"
            f'              excerpt: "{excerpt}"\n'
        )

    content = (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {CITATION}\ninputs:\n"
    )
    for name in ("income", base, *extra_inputs):
        dtype = "Judgment" if extra_inputs.get(name) == "holds" else "Money"
        content += (
            f"  - name: {name}\n    entity: Person\n    dtype: {dtype}\n"
            "    period: Month\n"
        )
    content += "rules:\n"
    for index, (excerpt, rate) in enumerate(rates):
        content += (
            f"  - name: rate_{index}\n    kind: parameter\n    dtype: Rate\n"
            + proof(excerpt, "amount")
            + "    versions:\n      - effective_from: '2026-01-01'\n"
            f"        formula: '{rate}'\n"
        )
    content += (
        "  - name: person_eligible\n    kind: derived\n    dtype: Judgment\n"
        "    entity: Person\n    period: Month\n"
        + proof(quoted or source, "formula")
        + "    versions:\n      - effective_from: '2026-01-01'\n"
        f"        formula: '{formula}'\n"
    )
    cases = [
        {
            "name": f"income {income}",
            "period": "2026-01",
            "input": {
                f"{TARGET}#input.income": income,
                f"{TARGET}#input.{base}": guideline,
                **{
                    f"{TARGET}#input.{name}": value
                    for name, value in extra_inputs.items()
                },
            },
            "output": {
                f"{TARGET}#person_eligible": "holds" if rule(income) else "not_holds"
            },
        }
        for income in incomes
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
    return "\n".join(result.issues)


UNWITNESSED = "do not demonstrate"
RIGHT = f"income <= {BASE} * rate_0"


def _at_or_below(income: float) -> bool:
    return income <= 1330


@pytest.mark.parametrize(
    "source",
    [
        SOURCE,
        "A person is eligible if income does not exceed 133% of the federal poverty "
        "guideline.",
        "A person may enroll if income is not more than 133 percent of the federal "
        "poverty guideline for the family size.",
    ],
)
@pytest.mark.parametrize("formula", [RIGHT, f"rate_0 * {BASE} >= income"])
def test_right_rule_needs_no_case_near_zero(source, formula):
    rates = (("133 percent" if "133 percent" in source else "133%", 1.33),)
    assert _issues(source, formula, _at_or_below, rates=rates) == ""


@pytest.mark.parametrize(
    ("words", "base"),
    [
        ("the federal poverty level", "federal_poverty_level"),
        ("the federal poverty level", "fpl"),
        ("FPL", "federal_poverty_level"),
        ("FPL", "fpl"),
    ],
)
def test_the_base_may_be_the_poverty_level(words, base):
    source = SOURCE.replace("the federal poverty guideline", words)
    formula = f"income <= {base} * rate_0"
    assert _issues(source, formula, _at_or_below, base=base) == ""


def test_the_acronym_fpg_follows_the_boundary_check():
    # "of FPG" is the base here as soon as the boundary check reads it so.
    found = _issues(
        SOURCE.replace("the federal poverty guideline", "FPG"),
        "income <= fpg * rate_0",
        _at_or_below,
        base="fpg",
    )
    assert (UNWITNESSED in found) == ("boundary input" in found)


def test_a_case_at_the_limit_alone_is_within_an_inclusive_limit_only():
    assert _issues(SOURCE, RIGHT, _at_or_below, incomes=(1330, 1331)) == ""
    below = SOURCE.replace("at or below", "below")
    found = _issues(
        below, f"income < {BASE} * rate_0", lambda x: x < 1330, incomes=(1330, 1331)
    )
    assert UNWITNESSED in found


@pytest.mark.parametrize(
    ("formula", "rule", "options"),
    [
        pytest.param(
            RIGHT,
            lambda x: x <= 1380,
            {"rates": (("133%", 1.38),), "incomes": (500, 1379, 1380, 1381, 9000)},
            id="another percentage",
        ),
        pytest.param(
            "income <= state_median_income * rate_0",
            _at_or_below,
            {"base": "state_median_income"},
            id="another base",
        ),
        pytest.param(
            f"income < {BASE} * rate_0", lambda x: x < 1330, {}, id="limit left out"
        ),
        pytest.param(
            f"income <= {BASE} + rate_0",
            lambda x: x <= 1001.33,
            {"incomes": (500, 1001, 1001.33, 1002, 9000)},
            id="percentage added",
        ),
        pytest.param(
            f"income <= {BASE} + {BASE} * rate_0",
            lambda x: x <= 2330,
            {"incomes": (500, 2329, 2330, 2331, 9000)},
            id="limit added to the base",
        ),
        pytest.param(
            f"income * rate_0 <= {BASE}",
            lambda x: x * 1.33 <= 1000,
            {"incomes": (500, 751, 752, 9000)},
            id="percentage of the income",
        ),
        pytest.param(
            RIGHT, _at_or_below, {"incomes": (1331, 9000)}, id="no case below"
        ),
        pytest.param(
            RIGHT, _at_or_below, {"incomes": (500, 1329, 1330)}, id="no case above"
        ),
        pytest.param(
            f"{RIGHT} or resident",
            lambda _x: True,
            {"extra_inputs": {"resident": "holds"}},
            id="joined by or",
        ),
        pytest.param(
            f"{RIGHT} and assets <= 50000",
            _at_or_below,
            {"extra_inputs": {"assets": 100}},
            id="a second comparison",
        ),
        pytest.param(
            f"{RIGHT} and resident",
            _at_or_below,
            {"extra_inputs": {"resident": "holds"}},
            id="a condition the text never states",
        ),
    ],
)
def test_wrong_or_other_rule_stays_unwitnessed(formula, rule, options):
    assert UNWITNESSED in _issues(SOURCE, formula, rule, **options)


PERSON = SOURCE.removesuffix(" may enroll.")
SHARE = "133% of the federal poverty guideline"


@pytest.mark.parametrize(
    "source",
    [
        # Barred at or below the limit.
        *(
            PERSON + ending
            for ending in (
                " may not enroll.",
                "\nmay not enroll.",
                " may\nnot enroll.",
                "\nis ineligible.",
                " shall be refused enrollment.",
                " shall be terminated.",
                " ceases to be eligible.",
                " may no longer enroll.",
                " can't enroll.",
            )
        ),
        "No" + SOURCE.removeprefix("A"),
        f"No person may enroll if income is at or below {SHARE}.",
        f"Coverage ends if income is at or below {SHARE}.",
        f"The agency shall deny enrollment if income is at or below {SHARE}.",
        f"A person whose income isn't at or below {SHARE} may enroll.",
        f"A person with no income at or below {SHARE} may enroll.",
        # Another base.
        *(
            SOURCE.replace("the federal poverty guideline", base)
            for base in (
                "the need standard rather than the federal poverty guideline",
                "the greater of the federal poverty guideline and the median income",
                "the federal poverty guideline and the state supplement",
            )
        ),
        *(
            PERSON + change + " may enroll."
            for change in (
                " increased by the standard deduction",
                " in addition to the medical deduction",
                " multiplied by the household size",
            )
        ),
        SOURCE.replace("the federal", "the need standard instead of the federal"),
        # Another condition, another benefit or another amount.
        *(
            PERSON + " is eligible for " + rest
            for rest in (
                "coverage upon payment of a premium.",
                "medical assistance so long as the person remains a resident.",
                "medical assistance throughout pregnancy.",
                "termination of coverage.",
            )
        ),
        f"An individual is eligible for assistance during pregnancy if income is at or "
        f"below {SHARE}.",
        SOURCE.replace("income", "income in combination with assets"),
        PERSON + " and who is a citizen may enroll.",
        PERSON + " may enroll, other than a minor.",
        PERSON + " may enroll unless the person is a minor.",
        PERSON + " may enroll provided the person is a citizen.",
        "A person whose income exceeds the federal poverty guideline but is at or "
        f"below {SHARE} may enroll.",
        SOURCE.replace("income", "assets"),
        SOURCE.replace("income is", "assets for the income year are"),
    ],
)
def test_a_sentence_that_grants_less_is_judged_as_before(source):
    assert UNWITNESSED in _issues(source.replace("\n", " "), RIGHT, _at_or_below)
    assert not _within(500, 1331, source=source)


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace(" may", "\nmay"),
        "(1) " + SOURCE,
        f"Individuals with income not more than {SHARE} are eligible for "
        "medical assistance.",
        f"The household's income for the month must not exceed {SHARE}.",
        f"To be eligible, income must be at or below {SHARE} for the family size.",
    ],
)
def test_plain_grants_are_read(source):
    assert _within(500, 1331, source=source)


def test_a_limit_that_floating_point_moves_is_no_case_above():
    # 1.38 * 150 is a little less than 207, which is the limit itself.
    assert 1.38 * 150 < 207
    found = _issues(
        SOURCE.replace("133%", "138%"),
        RIGHT,
        lambda x: x <= 207,
        rates=(("138%", 1.38),),
        incomes=(100, 207),
        guideline=150,
    )
    assert UNWITNESSED in found


def test_an_income_near_zero_still_passes():
    assert _issues(SOURCE, RIGHT, _at_or_below, incomes=(0, *AROUND)) == ""


@pytest.mark.parametrize(
    "more",
    [
        " This does not apply to a person who is a minor.",
        " The person must be a resident.",
        " Minors may not enroll.",
        "\nThis paragraph does not apply to a noncitizen.",
        "\n\nThis paragraph does not apply to a noncitizen.",
        "\n\nHowever, a noncitizen may not enroll.",
    ],
)
def test_a_sentence_about_the_same_people_is_not_passed_over(more):
    assert UNWITNESSED in _issues(SOURCE + more, RIGHT, _at_or_below, quoted=SOURCE)
    assert not _within(500, 1331, after=more)


def test_the_text_before_the_sentence_counts_too():
    assert _within(500, 1331, before="Income limits\n\n", after="\n\nOther pages.")
    assert not _within(500, 1331, before="This does not apply to:\n\n")
    assert not _within(500, 1331, before="A minor may not enroll. ")


@pytest.mark.parametrize(
    ("printed", "name", "same"),
    [
        ("income", "income", True),
        ("income", "monthly_income", True),
        ("monthly income", "monthly_income", True),
        ("household income", "household_income", True),
        ("the person's countable income", "countable_income", True),
        ("gross income", "gross_income", True),
        ("gross income", "net_income", False),
        ("gross income", "income", False),
        ("annual income", "monthly_income", False),
        ("family income", "spouse_income", False),
        ("countable income", "excluded_income", False),
        ("income", "income_tax", False),
    ],
)
def test_the_formula_tests_the_printed_amount(printed, name, same):
    options = {
        "source": SOURCE.replace("income", printed).replace("whose the", "whose"),
        "leaf": RIGHT.replace("income", name),
        "amount": name,
    }
    if printed.startswith("the "):
        options["source"] = f"A person is eligible if {printed} is at or below {SHARE}."
    assert _within(500, 1331, **options) is same


def test_the_formula_uses_the_printed_base_alone():
    base = "federal_poverty_guideline_for_two"
    assert not _within(500, 1331, leaf=f"income <= {base} * rate_0", base=base)
    base = "federal_poverty_guideline_amount"
    assert _within(500, 1331, leaf=f"income <= {base} * rate_0", base=base)


def test_the_lower_end_of_a_printed_range_may_not_be_left_out():
    source = SOURCE.replace("at or below 133%", "between 100% and 133%")
    assert UNWITNESSED in _issues(source, RIGHT, _at_or_below)


def _within(
    income,
    *others,
    trace=(),
    source=SOURCE,
    leaf=RIGHT,
    amount="income",
    base=BASE,
    before="",
    after="",
) -> bool:
    """The new reading alone, for one case and the other cases of its rule."""

    interval = sc._formula_interval_from_text(
        sc.authoritative_numeric_recall_text(source.splitlines()[0]),
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
    )
    assert interval is not None
    case, *rest = ({"input": {amount: x, base: 1000}} for x in (income, *others))
    return sc._case_amount_reaches_printed_share(
        case,
        SimpleNamespace(leaf=leaf, trace=trace, constant_environment={"rate_0": 1.33}),
        interval,
        rule_cases=(case, *rest),
        selector_names={amount, base},
        branch=sc.SourceStructureBranch(
            (), "formula-clause", "", source, len(before), len(before) + len(source)
        ),
        unit_text=before + source + after,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )


def test_the_case_itself_must_be_within_the_limit():
    assert _within(500, 1331)
    assert _within(1330, 1331)
    assert not _within(1331, 9000)
    assert not _within(1331, 500)
    assert not _within(500, 1330)


def test_an_exclusive_limit_is_not_within_itself():
    options = {
        "source": SOURCE.replace("at or below", "below"),
        "leaf": f"income < {BASE} * rate_0",
    }
    assert _within(1329, 1330, **options)
    assert not _within(1330, 1331, **options)


def test_a_formula_with_branches_is_judged_as_before():
    assert not _within(500, 1331, trace=("a branch",))


@pytest.mark.parametrize(
    "leaf",
    [
        f"{RIGHT} and resident",
        f"not {RIGHT.replace('<=', '>')}",
        f"0 <= income <= {BASE} * rate_0",
        f"{RIGHT} <= 5000",
        f"income * 1 <= {BASE} * rate_0",
        f"income <= {BASE} * rate_0 * assets",
        "income <= 1000 * rate_0",
        f"1000 <= {BASE} * rate_0",
        f"{RIGHT} and assets <= 50000",
    ],
)
def test_any_other_shape_is_judged_as_before(leaf):
    assert not _within(500, 1331, leaf=leaf)
