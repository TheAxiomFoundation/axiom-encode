"""Publisher marks in New Zealand formula, rounding and condition clauses.

The provisions, modules and cases are made up.
"""

import dataclasses
import re
import time
from datetime import date

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

NZ = "nz/statute/kites/section/8"
MODULE = "nz:statutes/kites/section/8#"
KINDS = {
    sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id: "formula",
    sc.CHECK_TESTS_ROUNDING_UNWITNESSED.id: "rounding",
    sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id: "rounding",
    sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id: "pair",
    sc.CHECK_FORMULA_CONTROL_WITHOUT_OUTPUT.id: "control",
}
CITED = "sections KF 9 to KF 12"

LEVY = (
    "1\n"
    "For the purposes of sections KF 9 to KF 12 the kite levy for a season is calculated "
    "using the formula—\n"
    "full levy × weeks flown ÷ 52.\n"
)
# A known gap: "who" is a word that the reader of whole formulas doesn't take before
# a formula, so this levy asks for no shape, and only the numbers decide.
UNSHAPED_LEVY = LEVY.replace("for a season", "of a person who flies for a season")
ROUNDED = (
    "1\n"
    "This section applies to every kite levy set under Part 7 of Schedule 4.\n"
    "2\n"
    "The kite levy must be rounded up to the complete dollar.\n"
)
HEADING = "When this section applies\n"
SEASON = {"full_levy": 104, "weeks_flown": 26}
OTHER_SEASON = {"full_levy": 208, "weeks_flown": 39}


def marks_of(body, *citations):
    """Mark every number that stands alone on its line, and the citations."""

    spans = [
        [match.start(), match.end(), "label"]
        for match in re.finditer(r"(?m)^(?:\d+[A-Z]*|[a-z])(?=\r?$)", body)
    ]
    for citation in citations:
        start = body.index(citation)
        spans.append([start, start + len(citation), "citation"])
    return parse_publisher_spans(sorted(spans), body=body, citation_path=NZ)


def helper_rule(name, value):
    """A table for a mapping, a derived rule for a text, else a parameter."""

    rule = dict(name=name, dtype="Count", source="Kites Act, section 8")
    version = dict(effective_from="2020-01-01")
    if isinstance(value, dict):
        rule.update(kind="parameter", indexed_by="band")
        version["values"] = value
    elif isinstance(value, str):
        rule.update(kind="derived", entity="Person", dtype="Money", unit="NZD")
        rule["period"] = "Year"
        version["formula"] = value
    else:
        rule["kind"] = "parameter"
        version["formula"] = str(value)
    return dict(rule, versions=[version])


def analyse(body, formula, cases, marks, constants, imported=()):
    # Quote each subsection without its label, and no heading above the first.
    quotes = re.split(r"(?m)^\d+\n", body)
    quotes = quotes[1:] or quotes
    output = dict(
        name="kite_levy",
        kind="derived",
        entity="Person",
        dtype="Money",
        unit="NZD",
        period="Year",
        source="Kites Act, section 8",
        metadata=dict(
            proof=dict(
                atoms=[
                    dict(
                        path="versions[0].formula",
                        kind="formula",
                        source=dict(corpus_citation_path=NZ, excerpt=quote.strip()),
                    )
                    for quote in quotes
                ]
            )
        ),
        versions=[dict(effective_from="2020-01-01", formula=formula)],
    )
    helpers = [helper_rule(*item) for item in constants.items()]
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(
            dict(
                format="rulespec/v1",
                module=dict(source_verification=dict(corpus_citation_path=NZ)),
                rules=[*helpers, output] if formula else [],
            ),
            allow_unicode=True,
        ),
        body,
        corpus_citation_path=NZ,
        test_cases=[
            dict(
                name=f"case {number}",
                period="2026",
                input={f"{MODULE}input.{key}": value for key, value in given.items()},
                output={
                    f"{MODULE}{key}": value
                    for key, value in (
                        expected
                        if isinstance(expected, dict)
                        else {"kite_levy": expected}
                    ).items()
                },
            )
            for number, (given, expected) in enumerate(cases)
        ],
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        artifact_numeric_bindings=imported,
        publisher_spans=marks,
    )
    return {KINDS[issue.check] for issue in analysis.issues if issue.check in KINDS}


def findings(body, formula, cases, *citations, **constants):
    """The findings without and with the marks, which add none in these cases."""

    before = analyse(body, formula, cases, None, constants)
    after = analyse(body, formula, cases, marks_of(body, *citations), constants)
    assert after <= before
    return before, after


def levy(formula, expected, *, body=LEVY, **constants):
    cases = [(SEASON, expected(**SEASON)), (OTHER_SEASON, expected(**OTHER_SEASON))]
    return findings(body, formula, cases, CITED, **constants)


def rounded(formula, expected):
    name = "kite_levy_before_rounding"
    cases = [({name: value}, expected(value)) for value in (100.25, 99.75)]
    return findings(ROUNDED, formula, cases, "Part 7 of Schedule 4")


def right(full_levy, weeks_flown):
    return full_levy * weeks_flown / 52


def test_label_and_cited_section_are_no_operands():
    before, after = levy(
        "full_levy * weeks_flown / weeks_in_year", right, weeks_in_year=52
    )
    assert (before, after) == ({"formula"}, set())


def test_a_one_is_no_use_of_the_first_label():
    formula = "full_levy * (weeks_flown / one_week) / weeks_in_year"
    assert levy(formula, right, one_week=1, weeks_in_year=52)[1] == set()


def test_a_citation_that_the_publisher_did_not_mark_stays_an_operand():
    formula = "full_levy * weeks_flown / weeks_in_year"
    cases = [(SEASON, right(**SEASON))]
    assert findings(LEVY, formula, cases, weeks_in_year=52)[1] == {"formula"}


@pytest.mark.parametrize(
    "formula, constants",
    [
        ("full_levy * weeks_flown * weeks", {"weeks": 52}),
        ("full_levy * weeks_flown / weeks", {"weeks": 53}),
        ("full_levy * weeks_flown", {}),
        ("full_levy * weeks_flown / weeks * rate", {"weeks": 52, "rate": 9}),
        ("full_levy * weeks_flown / weeks * 9", {"weeks": 52}),
        ("full_levy * weeks_flown / weeks / rate", {"weeks": 52, "rate": 12}),
        ("full_levy * weeks_flown / weeks * rate", {"weeks": 52, "rate": 2}),
        ("full_levy * weeks_flown / weeks * 3", {"weeks": 52}),
    ],
    ids=[
        "multiplied",
        "other divisor",
        "no divisor",
        "cited section as a rate",
        "cited section written out",
        "cited section as a divisor",
        "unprinted two",
        "unprinted three",
    ],
)
def test_wrong_formulas_stay_refused(formula, constants):
    def as_computed(full_levy, weeks_flown):
        season = {"full_levy": full_levy, "weeks_flown": weeks_flown}
        return eval(formula, {}, {**season, **constants})

    assert levy(formula, as_computed, **constants) == ({"formula"}, {"formula"})


SHARE = "full_levy * weeks_flown / 52"


@pytest.mark.parametrize("number, refused", [(9, {"formula"}), (8, set())])
@pytest.mark.parametrize(
    "formula, helpers, factor",
    [
        ("if weeks_flown > {n}: " + SHARE + " else: 0", lambda n: {}, lambda n: 1),
        (
            "if weeks_flown > least_weeks: " + SHARE + " else: 0",
            lambda n: {"least_weeks": n},
            lambda n: 1,
        ),
        ("if weeks_flown > 1: " + SHARE + " else: {n}", lambda n: {}, lambda n: 1),
        (
            "match weeks_flown >= {n}:\n    true => " + SHARE + "\n    false => 0",
            lambda n: {},
            lambda n: 1,
        ),
        (
            SHARE + " * band_rate[band]",
            lambda n: {"band_rate": {1: n, 4: 5}},
            lambda n: n,
        ),
        (
            SHARE + " * band_rate[band]",
            lambda n: {"band_rate": {1: 5, n: 6}},
            lambda n: 5,
        ),
        (SHARE + " * rate", lambda n: {"rate": -n}, lambda n: -n),
    ],
    ids=[
        "condition",
        "named in a condition",
        "branch not reached",
        "match",
        "table value",
        "table key",
        "negative constant",
    ],
)
def test_a_number_of_a_cited_section_is_seen_wherever_the_rule_uses_it(
    formula, helpers, factor, number, refused
):
    # The row prints no 8 either: it is no number of a label or a citation.
    cases = [
        (dict(given, band=1), right(**given) * factor(number))
        for given in (SEASON, OTHER_SEASON)
    ]
    formula = formula.replace("{n}", str(number))
    before, after = findings(UNSHAPED_LEVY, formula, cases, CITED, **helpers(number))
    assert (before, after) == ({"formula"}, refused)
    if factor(number) != 1:
        # The formula that is read whole prints no such factor.
        found = findings(LEVY, formula, cases, CITED, **helpers(number))
        assert found == ({"formula"}, {"formula"})


@pytest.mark.parametrize("number, refused", [(9, {"formula"}), (8, set())])
def test_a_number_of_an_imported_constant_counts(number, refused):
    cases = [(given, right(**given) * number) for given in (SEASON, OTHER_SEASON)]
    imported = [("their_rate", number)]
    formula = SHARE + " * their_rate"
    marks = marks_of(UNSHAPED_LEVY, CITED)
    assert analyse(UNSHAPED_LEVY, formula, cases, marks, {}, imported) == refused
    # The formula that is read whole prints no such step.
    marks = marks_of(LEVY, CITED)
    assert analyse(LEVY, formula, cases, marks, {}, imported) == {"formula"}


@pytest.mark.parametrize("number, refused", [(9, {"formula"}), (8, set())])
def test_a_number_of_a_helper_rule_counts(number, refused):
    helpers = {
        "levy_per_season": f"full_levy * {number}",
        "scaled_levy": "levy_per_season * 1",
    }
    cases = [
        (
            given,
            {
                "kite_levy": right(**given) * number,
                **dict.fromkeys(helpers, given["full_levy"] * number),
            },
        )
        for given in (SEASON, OTHER_SEASON)
    ]
    formula = "scaled_levy * weeks_flown / 52"
    before, after = findings(LEVY, formula, cases, CITED, **helpers)
    assert (before, after) == ({"formula"}, refused)


@pytest.mark.parametrize("number, refused", [(9, {"formula"}), (8, set())])
@pytest.mark.parametrize(
    "rules, outputs",
    [
        (
            {"levy_due": "kite_levy * {n}"},
            lambda levy, weeks, n: {"levy_due": levy * n},
        ),
        (
            {"levy_due": "if weeks_flown > {n}: kite_levy else: 0"},
            lambda levy, weeks, n: {"levy_due": levy if weeks > n else 0},
        ),
        (
            {"levy_kept": "kite_levy * 1", "levy_due": "levy_kept * {n}"},
            lambda levy, weeks, n: {"levy_kept": levy, "levy_due": levy * n},
        ),
        (
            {"fee": "weeks_flown * {n}", "levy_due": "kite_levy + fee"},
            lambda levy, weeks, n: {"fee": weeks * n, "levy_due": levy + weeks * n},
        ),
    ],
    ids=["product", "condition", "two steps later", "from a third rule"],
)
def test_a_number_used_after_the_rule_counts(rules, outputs, number, refused):
    later = {name: text.format(n=number) for name, text in rules.items()}
    cases = []
    for given in (SEASON, OTHER_SEASON):
        levy = right(**given)
        expected = outputs(levy, given["weeks_flown"], number)
        cases.append((given, {"kite_levy": levy, **expected}))
    before, after = findings(LEVY, SHARE, cases, CITED, **later)
    assert (before, after) == ({"formula"}, refused)


def free_of_stray_numbers(rules, constants=()):
    return sc._rules_without_stray_numbers(
        rules,
        marks_of(LEVY, CITED),
        constants=constants,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )


BIG_KITES = {
    "kind": "derived_relation",
    "derived_relation": {
        "arity": 2,
        "source_relation": "kites_of_keeper",
        "member_relation": "big_ones",
        "entity": "KiteUnit",
    },
    "versions": [{"formula": "kite_size > 9"}],
}


@pytest.mark.parametrize(
    "rule, source, stray",
    [
        ({"formula": "len(big_kites)"}, "kites_of_keeper", True),
        ({"formula": "len(big_ones)"}, "kites_of_keeper", True),
        ({"formula": "x", "entity": "KiteUnit"}, "kites_of_keeper", True),
        ({"formula": "x", "source_relation": {"value": "big_kites"}}, None, True),
        ({"formula": "len(new_kites)"}, "big_kites", True),
        ({"formula": "len(new_kites)"}, "nz:statutes/kites#relation.big_kites", True),
        ({"formula": "len(new_kites)"}, "nz:statutes/kites#relation.their_kites", True),
        ({"formula": "len(new_kites)"}, None, True),
        ({"formula": "len(new_kites)"}, "kites_of_keeper", False),
        ({"formula": "len(new_kites)"}, "nz:kites#relation.kites_of_keeper", False),
        ({"formula": "x", "entity": "Person"}, "kites_of_keeper", False),
    ],
)
def test_a_stray_number_is_followed_through_relations(rule, source, stray):
    new_kites = {
        "derived_relation": {"arity": 2, "source_relation": source},
        "versions": [{"formula": "kite_is_new"}],
    }
    rules = {
        "kite_levy": rule,
        "kites_of_keeper": {"data_relation": {"arity": 2}},
        "big_kites": BIG_KITES,
        "new_kites": new_kites,
    }
    assert ("kite_levy" not in free_of_stray_numbers(rules)) is stray


@pytest.mark.parametrize(
    "rule, constants, stray",
    [
        ({"versions": [{"formula": "x * 9"}, {"formula": "x"}]}, (), True),
        ({"versions": [{"formula": "x"}, {"formula": "x * 9"}]}, (), True),
        ({"formula": "x * 9.0"}, (), True),
        ({"formula": "x * 90e-1"}, (), True),
        ({"default": 9}, (), True),
        ({"indexed_by": "other_rule"}, (), True),
        ({"versions": [{"formula": "x * their_rate"}]}, [("their_rate", -9.0)], True),
        ({"versions": [{"formula": "x * their[1]"}]}, [("their[1]", 9.0)], True),
        ({"versions": [{"formula": "x * rate_9 * 19 * 0.9"}]}, (), False),
        ({"versions": [{"formula": "x", "effective_from": "2026-09-09"}]}, (), False),
        ({"versions": [{"formula": "if day > '2026-09-09': x else: 0"}]}, (), False),
        ({"versions": [{"values": {1: date(2009, 9, 9)}}]}, (), False),
        ({"versions": [{"formula": "x * .9"}]}, (), False),
    ],
)
def test_where_a_rule_can_hold_a_stray_number(rule, constants, stray):
    rules = {"kite_levy": rule, "other_rule": {"formula": 9}}
    assert ("kite_levy" not in free_of_stray_numbers(rules, constants)) is stray


@pytest.mark.parametrize(
    "words, good, wrong",
    [
        (
            "dividing the full levy by 52",
            ["full_levy / 52", "full_levy / weeks"],
            ["full_levy * 52", "52 / full_levy", "full_levy - 52"],
        ),
        (
            "dividing the full levy by 1,040",
            ["full_levy / 1040"],
            ["1040 / full_levy"],
        ),
        (
            # The number may belong to either "by": the printed reading stays.
            "dividing the full levy paid by the keeper by 1,040",
            [],
            ["full_levy / 1040", "1040 / full_levy"],
        ),
        (
            "dividing the full levy by the weeks flown and multiplying the result by 40",
            [],
            ["full_levy / weeks_flown * 40", "full_levy * weeks_flown * 40"],
        ),
        (
            "multiplying the full levy by the weeks flown and subtracting 40",
            ["full_levy * weeks_flown - 40"],
            ["full_levy - 40", "full_levy * weeks_flown + 40"],
        ),
        ("subtracting 40 from the full levy", ["full_levy - 40"], ["full_levy + 40"]),
        ("deducting 40 from the full levy", ["full_levy - 40"], ["full_levy * 40"]),
        ("reducing the full levy by 40", ["full_levy - 40"], ["full_levy + 40"]),
        ("adding 40 to the full levy", ["full_levy + 40"], ["full_levy - 40"]),
        ("increasing the full levy by 40", ["full_levy + 40"], ["full_levy - 40"]),
    ],
)
def test_an_operation_written_as_a_verb_must_be_performed(words, good, wrong):
    body = f"2\nThe kite levy is calculated by {words}.\n"
    for formula in [*good, *wrong]:
        cases = [
            (given, eval(formula, {}, {**given, "weeks": 52}))
            for given in (SEASON, OTHER_SEASON)
        ]
        constants = {"weeks": 52} if "weeks" in formula.split() else {}
        before, after = findings(body, formula, cases, **constants)
        assert before == {"formula"}, formula
        assert after == (set() if formula in good else {"formula"}), formula


@pytest.mark.parametrize(
    "text, numbers",
    [
        ("dividing the levy by 1,040.", [1040]),
        ("dividing the levy by 52 weeks, and dividing the fee by the days", [52]),
        ("dividing the levy by .9", [0.9]),
        ("dividing the levy by 1.5; the fee is paid by 40 keepers", [1.5]),
        ("dividing the levy by the weeks. The fee is paid by 40 keepers.", []),
        ("dividing the levy by the weeks\nThe fee is paid by 40 keepers", []),
        ("dividing the levy by 1.5%", None),
        ("dividing the levy by 1,040%", None),
        ("dividing the levy by 15 per cent", None),
        ("dividing the levy by 2/3", None),
        ("dividing the levy by $40", None),
        ("dividing the levy by 2 million", None),
        ("dividing the levy by 2½", None),
        ("dividing the levy by 1 − the tax rate", None),
        ("dividing the levy by 52 minus the weeks", None),
        ("dividing the levy by 52: the result is the fee", [52]),
        ("(the result of dividing the levy by 52)", [52]),
        ("dividing the levy by 52, being weeks", [52]),
        ("dividing the levy by 1 000", None),
        ("dividing the levy by 1\N{NO-BREAK SPACE}000", None),
        ("dividing the levy by 1, 000", None),
        ("dividing the levy by 2 and a half", None),
        ("dividing the levy by 5 dozen", None),
        ("dividing the levy by 2 thirds", None),
        ("dividing the levy payable by 31 March among 4 keepers", None),
        ("dividing the levy by 52 or 53", None),
        ("dividing the levy by 52, or 53 in a long season", None),
        ("dividing the levy by 52, plus the fee", None),
        ("dividing the levy by 52, minus the fee", None),
        ("dividing the levy by 52, − 40", None),
        ("dividing the levy by 365 (or 366 in a leap year)", None),
        ("dividing the levy by 10^2", None),
        ("dividing the levy by 52 weeks plus the nights", None),
        ("dividing the levy by the weeks and reducing the result by 40", None),
    ],
)
def test_the_number_that_a_clause_divides_by(text, numbers):
    assert sc._numbers_divided_by(text) == numbers


@pytest.mark.parametrize(
    "words, right_formula, wrong_formula",
    [
        ("the full levy reduced by 40", "full_levy - 40", "full_levy + 40"),
        ("the full levy less 40", "full_levy - 40", "full_levy + 40"),
        ("the full levy after deduction of 40", "full_levy - 40", "full_levy + 40"),
        ("what is left on taking 40 from it", "full_levy - 40", "full_levy + 40"),
        ("the full levy increased by 40", "full_levy + 40", "full_levy - 40"),
        ("the full levy decreased by 40", "full_levy - 40", "full_levy + 40"),
        ("the division of the full levy by 40", "full_levy / 40", "full_levy * 40"),
        ("the full levy over 40", "full_levy / 40", "full_levy * 40"),
        ("the amount of the excess", "full_levy - 40", "full_levy + 40"),
        (
            "the amount (if any) by which the full levy is more than 40",
            "full_levy - 40",
            "full_levy + 40",
        ),
        ("the full levy with 40 withheld", "full_levy - 40", "full_levy + 40"),
        ("the full levy −40", "full_levy - 40", "full_levy + 40"),
        ("40 x the full levy", "full_levy * 40", "full_levy / 40"),
        ("the full levy shared equally among 40", "full_levy / 40", "full_levy * 40"),
        ("one-fortieth of the full levy", "full_levy / 40", "full_levy * 40"),
        ("80% or less of the full levy", "full_levy * 0.8", "full_levy / 0.8"),
        # A cap or a floor that the second formula leaves out.
        (
            "the full levy, which must not be more than the fee",
            "min(full_levy, weeks_flown)",
            "full_levy",
        ),
        (
            "the full levy, but at least the amount of the fee",
            "max(full_levy, weeks_flown)",
            "full_levy",
        ),
    ],
)
def test_an_operation_in_unread_words_leaves_the_clause_as_printed(
    words, right_formula, wrong_formula
):
    body = f"2\nThe kite levy is calculated as {words}.\n"
    for formula in (right_formula, wrong_formula):
        cases = [(given, eval(formula, {}, given)) for given in (SEASON, OTHER_SEASON)]
        assert findings(body, formula, cases) == ({"formula"}, {"formula"}), formula
    # The same clause without such words is read without its label.
    body = "2\nThe kite levy is calculated as the full levy − 40.\n"
    cases = [
        (given, {"kite_levy": given["full_levy"] - 40})
        for given in (SEASON, OTHER_SEASON)
    ]
    assert findings(body, "full_levy - 40", cases) == ({"formula"}, set())


@pytest.mark.parametrize(
    "text",
    [
        phrase.strip()
        for phrase in """
    the fee is added to the levy; add the fee; the keeper adds the fee
    the addition of the fee; the levy together with the fee; the combined levies
    the combination of levies; combine the levies; the levy combines both fees
    combining the levies; the total of the levies; the totals of the levies
    the levies totalled; the levies totaling 40; the aggregate of the levies
    the aggregates of the levies; the levies are aggregated; aggregating the levies
    the sums of the levies; the summed levies; summing the levies
    a summation of the levies; increase the levy; the levy increases
    the increased levy; uplift the levy; the fee uplifts the levy; uplifted by 5%
    subtract the fee; the fee subtracts 40; the fee is subtracted
    the subtraction of the fee; deduct the fee; the fee deducts 40
    the fee is deducted; a deduction of 40; a deduction from the levy
    the levy after all earlier deductions; reduce the levy; the fee reduces the levy
    the reduced levy; a reduction of 40; a reduction in the levy; a reduction by 40
    a reduction to 40; decrease the levy; the levy decreases; the decreased levy
    decreasing the levy; the levy less 40; the levy less the fee; the levy less, 40
    levy less capital; levy less any fee, if more than 40; take 40 from the levy
    the fee takes 40 off the levy; the fee taken away; taking 1,040.50 from the levy
    offset the fee; the fee offsets the levy; offsetting the fee; set off the fee
    the levy net of the fee; the levy excluding the fee; the levy exclusive of tax
    the difference; the percentage difference; the differences between the levies
    the holding differential; the remainder; the excess of the levy
    the amount by which the levy rises; the amounts by which the levies rise
    the extent to which the levy exceeds 40; the extent that it is more than 40
    the extent to which the levy, of $1.50, is less than 40
    the extent to which it is greater than 40; 3 times the levy; times that levy
    times this levy; times its levy; times their levy; times any levy
    times each levy; 3 times a levy; 3 times an amount; times 40; double the levy
    double that levy; double its levy; double any levy; the levy doubled
    doubling the levy; the levy is trebled; triple the levy; 40 for each kite
    40 for every kite; 40 in respect of each kite; 40 in respect of every kite
    40 cents per kite; ten per cent of the levy; ten percent of the levy
    the applicable percentage of the levy; the percentages of the levies
    a fraction of the levy; the proportions of the levy; half the levy; half that levy
    half this levy; half its levy; half a levy; half an hour; one-third of the levy
    three quarters of the levy; one-fourth of it; one-fifth of it; one-sixth of it
    one-seventh of it; one-eighth of it; one-ninth of it; four-tenths of it
    one-hundredth of it; divide the levy; the keeper divides the levy
    the division of the levy; the divisor; the quotient; the ratio of the levies
    the levy over 40; the average of the levies; the averages of the levies
    the averaged levies; averaging the levies; on a pro rata basis; pro-rated levies
    prorating the levy; the keepers apportion the levy; the fee apportions the levy
    the apportioned levy; apportioning the levy; abated by 40; abates by 40
    adjusted by 40; diminished by 40; discounted by 40; lowering it by 40
    adjust the levy by 40; the fee lowers the levy by 40; scaled by 40
    raise it by 40; the fee raised by 40
    the lesser of the levies
    the least of the levies; the greatest of the levies; the lower of the levies
    the highest of the levies; the smaller of the levies; the largest of the levies
    the levy or the fee, whichever applies; interest compounding monthly at 5%
    the compounded levy; halve the levy; a fee that halves it; the levy is halved
    halving the levy; $40 less than the levy; $1.50 more than the levy
    5% higher than the levy; 5% lower than the levy; an amount 40 greater than it
    a charge made up of two fees; a season calculated including any night flown
    the total, for one season, of— a the levy; the total amount of rent, fees and tax
    the total amounts of rent, fees and tax; the amount of the excess
    the amounts of the excess; the amount of an excess; the amount of any excess
    the amount of that excess; the amount of the deficiency; the amount of the surplus
    the amount of the shortfall; the amount of the difference
    the amount (if any) by which the levy is more than 40
    the amounts, for the season, by which the levies are more than 40
    a deduction equal to the fee; deductions equal to the fees
    the levy before a deduction (if any) of the fee; a deduction (if any) from it
    the levy after any fair apportionment; the levy excludes the fee; exclude the fee
    with the exception of the fee; the levy with the fee withheld
    the levy, not including the fee; the fee is not included in the levy
    it does not include the amount; it does not include an amount
    it does not include any value; it does not include a change in the fee
    remove the fee; it removes the fee; the fee is removed; removing the fee
    eliminate the fee; it eliminates the fee; the fee is eliminated
    eliminating the fee; the surplus of the levy above 40; on a percentage basis
    a proportion (worked out below) of the levy; the portion of the total levies
    one-eleventh of it
    a twelfth of the levy; one-thirteenth of it; one-fourteenth of it
    one-fifteenth of it; one-sixteenth of it; one-seventeenth of it
    one-eighteenth of it; one-nineteenth of it; one-twentieth of it
    one-thirtieth of it; one-fortieth of it; one-fiftieth of it; one-sixtieth of it
    one-seventieth of it; one-eightieth of it; one-ninetieth of it
    one-thousandth of it; one twenty-first of it; one thirty-first of it
    one forty-first of it; one fifty-second of the levy; one sixty-first of it
    one seventy-first of it; one eighty-first of it; one ninety-first of it
    a third part of the levy; three fourth parts of it
    applying the rate to the levy; applying a low rate; applying an old rate
    the fee calculated at the rate below; the fee is computed at the basic rate
    the fee determined at the rate below; calculated using the exchange rates
    calculated by reference to the rate; interest on the daily balance
    interest with daily rests; weekly rests; monthly rests; yearly rests
    the basis of apportionment; the basis for apportionment
    equally between the 6 seasons; equally among them; equally amongst them
    paid at a uniform rate; paid at a uniform daily rate
    adjust the levy of that keeper for the season by 40
    adjust its yearly levy for this and the next season by 40
    adjust their yearly levy for this and the next season by 40
    adjust that yearly levy for this and the next season by 40
    adjusted, if the keeper asks for it, by 40; the absolute value of the result
    the greatest fee is taken; the lowest fee is taken; the highest fee is taken
    the smallest fee is taken; the largest fee is taken
    it must not exceed 40; a fee not to exceed 40; it cannot exceed 40
    a fee not exceeding 40; if it has not exceeded 40; it is not more than 40
    it is no more than 40; it is not less than 40; it is no less than 40
    it is not greater than 40; it is not higher than 40; it is not lower than 40
    it will not be more than 40; it cannot be more than 40
    a levy that must not, for one season, be more than 40
    a levy that may not, for one season, be less than 40
    a levy that shall not, for one season, be greater than 40
    a levy that can not, for one season, be higher than 40
    a levy that cannot, for one season, be lower than 40
    limited to 40; limited by the fee; capped at 40; a maximum of 40; a minimum of 40
    up to $40; up to a maximum fee; up to an overall limit; up to the maximum fee
    subject to a maximum fee; subject to an overall minimum; subject to the limit
    subject to a yearly fee cap; at least $40; at most $40; at least the amount set
    at least an equal amount; at least the full yearly set amount
    to the extent of the amount set; to the extent of an amount
    the amount is zero; the amount is nil; it is treated as zero
    it is treated as if it were zero
    80% or less of the levy; 80 % or more of the levy; 80 per cent or less of the levy
    80 percent or more of the levy
    the levy −40; the levy −$40; levy−fee; the levy− 40; the levy –40; the levy –$40
    the levy –.5; levy–40; the levy -40; the levy -$40; the levy -.5; (-40)
    Σ(the levies); 40 x the levy; 40 x (the levy + the fee)
    """.replace("\n", ";").split(";")
        if phrase.strip()
    ]
    # A run of spaces longer than the gap that other words may fill.
    + ["the amount" + " " * 200 + "by which it grows"],
)
def test_words_for_an_operation_that_is_not_read(text):
    assert sc._UNREAD_OPERATION.search(text)


@pytest.mark.parametrize(
    "text",
    [
        # Read by the shared operation reader or by the second reading.
        "the full levy plus the fee, multiplied by 40 and divided by 52",
        "the sum of the levies minus the product of the fees",
        "the difference between the levy and the fee",
        "15% of the levy, twice the fee and half of the rest",
        "a charge of 15 per cent on the levy",
        "dividing the levy by 12, adding together the fees and subtracting 40",
        "deducting 40, reducing it by 40, increasing it by 40, multiplying it by 40",
        # Another sense.
        "the levy is less than 40, and in total less in all than 40",
        "a period of 4 weeks or less, no less notice, not less often",
        "a period that is less or more than 1 year",
        "keepers 18 years of age or over, and those aged 65 and over",
        "if the levy is less: the fee",
        "or, if less, the fee",
        "at all times the keeper flies a kite",
        "a double tax agreement; in addition to setting a rate",
        "the keeper takes a kite. It came from the shop",
        # Names of amounts, and formulas whose words are all names.
        "total instalments, net income, average cost, full-year abatement",
        "(residual income tax × instalment number ÷ total instalments) − tax",
        "The extent to which the levy is paid is calculated using the formula—",
        "the abating kite credit, adjusted when the Commissioner says so",
        "the total value of the levies; an amount of excess levy; the surplus credit",
        "the total amount of the levy, for a season; the portion of that levy",
        "the amount of the levy. The day by which it is paid",
        "a levy that accrued at a uniform daily rate",
        "calculated using the kite rate of return method, applying the levy rate methods",
        "each keeper equally; removal of a kite; it does not include a kite",
        "the maximum levy; the minimum fee; rounded up to the next dollar",
        "at least 1 keeper, for at least 35% of the season; subject to section 4",
        "a share of 10% or more, or 50% or less in the club; 4 or more of the kites",
        "must not fly a kite; a levy of more than 40; a company limited by guarantee",
        # A sign that joins two words or numbers.
        "the pre-1993 levy − 40 for the 2010–11 season, a 90-day season, a class 4 x",
    ],
)
def test_words_that_state_no_unread_operation(text):
    assert sc._UNREAD_OPERATION.search(text) is None


@pytest.mark.parametrize(
    "words, unread",
    [
        ("take 4 ", False),
        ("taking a kite and ", False),
        ("extent ", False),
        ("extent of more ", False),
        ("amount of the ", False),
        ("must not ", False),
        ("must not be a ", False),
        # The gap after the last such word still counts.
        ("take a kite, taking 40 from it; ", True),
        ("the extent, or the extent to which it exceeds 40; ", True),
    ],
)
def test_long_gaps_are_read_in_one_pass(words, unread):
    # A second reading of the whole gap at each word took 26 seconds for this
    # length; one pass takes a hundredth of a second.
    text = words * (100_000 // len(words))
    start = time.process_time()
    assert (sc._UNREAD_OPERATION.search(text) is not None) is unread
    assert time.process_time() - start < 1


def test_a_number_that_the_row_also_prints_as_an_amount_can_be_used():
    amount = "2\nThe full levy is 9 dollars for each kite.\n"
    formula = "full_levy * nine * weeks_flown / weeks_in_year"
    for body, refused in ((UNSHAPED_LEVY, set()), (LEVY, {"formula"})):
        _before, after = levy(
            formula,
            lambda full_levy, weeks_flown: full_levy * 9 * weeks_flown / 52,
            body=body + amount,
            nine=9,
            weeks_in_year=52,
        )
        assert after == refused


@pytest.mark.parametrize(
    "words, formula, share",
    [
        ("half of", "full_levy / 2 + night_fee", 0.5),
        ("twice", "full_levy * 2 + night_fee", 2),
    ],
)
def test_worded_halves_and_doubles_print_a_two(words, formula, share):
    body = (
        "4\nThe kite levy is calculated using the formula—\n"
        f"{words} the full levy + night fee.\n"
    )
    cases = [
        ({"full_levy": value, "night_fee": 10}, value * share + 10)
        for value in (104, 208)
    ]
    assert findings(body, formula, cases) == ({"formula"}, set())


def test_a_blanked_label_and_a_shared_lead_in_lose_their_cited_numbers():
    row = LEVY + "a\nthe night fee.\n"
    lead_in = " " + LEVY[1:]
    start = row.index("the night fee")
    clause = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "clause",
        "the night fee.",
        start,
        start + len("the night fee."),
        computation_chapeaux=((0, len(lead_in), lead_in),),
        publisher_spans=marks_of(row, CITED),
        rules_without_stray_numbers=frozenset({"kite_levy"}),
    )
    options = {"rule_name": "kite_levy", "formula": "night_fee", "environment": {}}
    # A clause that no mark's number touches has one reading.
    plain = dataclasses.replace(clause, computation_chapeaux=())
    assert list(sc._formula_clause_readings(plain, **options)) == [(plain, None)]
    printed, unmarked = sc._formula_clause_readings(clause, **options)
    assert printed == (clause, None)
    assert re.findall(r"\d+", unmarked[0].computation_text) == ["52"]
    assert "divide" in unmarked[1]


def test_qualified_levy_that_is_read_whole():
    body = LEVY.replace("for a season", "of a resident person for a season")
    cases = [(SEASON, right(**SEASON))]
    assert findings(body, SHARE, cases, CITED)[1] == set()
    wrong = [(SEASON, 104 * 26 * 52)]
    formula = "full_levy * weeks_flown * 52"
    assert findings(body, formula, wrong, CITED) == ({"formula"}, {"formula"})


def test_without_a_marked_number_the_sign_counts_where_the_formula_is_read_whole():
    cases = [(SEASON, 104 * 26 * 52)]
    for levy_text, found in ((UNSHAPED_LEVY, set()), (LEVY, {"formula"})):
        body = levy_text.removeprefix("1\n").replace(CITED, "this Act")
        formula = "full_levy * weeks_flown * 52"
        assert findings(body, formula, cases) == (found, found)


def test_rounding_sentence_with_a_label_needs_no_two():
    before, after = rounded("ceil(kite_levy_before_rounding)", lambda x: int(x) + 1)
    assert (before, after) == ({"formula", "rounding"}, set())


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("ceil(kite_levy_before_rounding) * 2", lambda x: (int(x) + 1) * 2),
        ("ceil(kite_levy_before_rounding) * 7", lambda x: (int(x) + 1) * 7),
        ("ceil(kite_levy_before_rounding) * 3", lambda x: (int(x) + 1) * 3),
        ("floor(kite_levy_before_rounding)", int),
        ("kite_levy_before_rounding", lambda x: x),
    ],
    ids=["times the label", "times the part", "times three", "down", "not rounded"],
)
def test_wrong_rounding_stays_refused(formula, expected):
    before, after = rounded(formula, expected)
    assert "rounding" in before & after


@pytest.mark.parametrize("number, refused", [(7, True), (6, False)])
@pytest.mark.parametrize(
    "formula, expected",
    [
        ("if {x} > {n}: ceil({x}) else: {x}", lambda up, n: up),
        ("ceil({x}) * rate", lambda up, n: -n * up),
    ],
    ids=["condition", "negative constant"],
)
def test_rounding_sees_a_number_of_a_cited_part(formula, expected, number, refused):
    name = "kite_levy_before_rounding"
    cases = [
        ({name: value}, expected(int(value) + 1, number)) for value in (100.25, 99.75)
    ]
    before, after = findings(
        ROUNDED,
        formula.replace("{x}", name).replace("{n}", str(number)),
        cases,
        "Part 7 of Schedule 4",
        **({"rate": -number} if "rate" in formula else {}),
    )
    assert "rounding" in before and ("rounding" in after) is refused


@pytest.mark.parametrize(
    "helper, refused",
    [("full_levy / 4", False), ("4 / full_levy", True)],
)
def test_a_rounded_result_of_dividing_divides_by_the_number(helper, refused):
    body = (
        "2\nThe kite levy is calculated by dividing the full levy by 4, "
        "rounded up to the complete dollar.\n"
    )
    cases = []
    for full_levy in (401, 399):
        share = eval(helper, {}, {"full_levy": full_levy})
        cases.append(
            (
                {"full_levy": full_levy},
                {"kite_levy_share": share, "kite_levy": int(share) + 1},
            )
        )
    before, after = findings(
        body, "ceil(kite_levy_share)", cases, kite_levy_share=helper
    )
    assert "rounding" in before and ("rounding" in after) is refused


@pytest.mark.parametrize(
    "formula, refused",
    [
        ("ceil(full_levy / share)", set()),
        ("ceil(kite_levy_before_rounding)", {"rounding"}),
    ],
)
def test_a_rounded_division_must_be_the_division(formula, refused):
    body = "1\nThe kite levy is full levy ÷ share, rounded up to the complete dollar.\n"
    cases = [
        (
            {"full_levy": 401, "share": 4, "kite_levy_before_rounding": 100.25},
            101,
        ),
        ({"full_levy": 399, "share": 4, "kite_levy_before_rounding": 99.75}, 100),
    ]
    before, after = findings(body, formula, cases)
    assert "rounding" in before and after & {"rounding"} == refused


def test_a_formula_that_passes_as_printed_still_passes():
    # Wrong, but it uses the label's 2, so it passed before the marks were read.
    formula = "ceil(kite_levy_before_rounding * 2)"
    assert rounded(formula, lambda x: -int(-x * 2 // 1)) == (set(), set())


def test_heading_above_the_first_label_is_no_condition():
    formula = "full_levy * weeks_flown / 52"
    assert levy(formula, right, body=HEADING + LEVY) == ({"formula", "pair"}, set())
    # A module without a rule for the clause owes no rule to the heading.
    before, after = findings(HEADING + "1\nThe levy is due in June.\n", "", [])
    assert "control" in before and "control" not in after


@pytest.mark.parametrize(
    "text",
    [
        "1\nThis section applies to a person who keeps a kite.\n",
        "1\nThis section applies if a person keeps a kite.\n",
        "1\nThe person must keep a kite unless section KF 9 excuses them.\n",
    ],
)
def test_a_condition_in_the_numbered_text_keeps_its_pair(text):
    body = HEADING + text + "2\nThe kite levy is the full levy × 52.\n"
    cases = [({"full_levy": 104}, 104 * 52)]
    before, after = findings(body, "full_levy * 52", cases)
    assert "pair" in before & after


def conditions(body):
    marks = marks_of(body)
    text = body.strip()
    branches = sc.recognize_source_structure(text, corpus_citation_path=NZ)
    return [
        [
            clause.text
            for clause in sc._source_exception_branches(
                text,
                branches=branches,
                active_branches=branches,
                deferred_paths=set(),
                corpus_citation_path=NZ,
                application_heading=heading,
            )
        ]
        for heading in (None, marks.application_heading())
    ]


@pytest.mark.parametrize(
    "text",
    [
        "1\nThe keeper pays the levy; and if the keeper flies at night, twice it.\n",
        "1\nThe keeper pays the levy and if the night rate applies to them, twice it.\n",
    ],
)
def test_only_the_clause_of_the_heading_goes(text):
    before, after = conditions(HEADING + text)
    assert len(before) == 2 and before[0].startswith("When this section applies")
    assert after == before[1:]


@pytest.mark.parametrize(
    "text, limited",
    [
        ("for the purposes of section KF 9 (which relates to kites).", False),
        ("for the purposes of this subpart to determine the levy for a season.", False),
        ("for the purposes of section KF 9 to a keeper of a kite.", True),
        ("for the purposes of the levy of a keeper who flies at night.", True),
        ("in relation to a keeper of a kite.", True),
    ],
)
def test_a_purpose_limits_nothing_by_itself(text, limited):
    before, after = conditions(f"{HEADING}1\nThis section applies {text}\n")
    assert len(before) == 1 and after == (before if limited else [])


def test_the_heading_keeps_its_clause_before_another_condition():
    # The words after "applies to" say what the section covers.
    text = "1\nThis section applies to a keeper who flies; and if at night, twice.\n"
    before, after = conditions(HEADING + text)
    assert len(before) == 2 and after == before


@pytest.mark.parametrize(
    "body, recognised",
    [
        ("When this section applies\n1\nThe levy is due.\n", True),
        ("\n When this section applies\r\n1\r\nThe levy is due.\n", True),
        ("How and when this subpart applies\n1A\nThe levy is due.\n", True),
        ("When sections apply\n1\nThe levy is due.\n", True),
        ("When keeper exempt\n1\nThe keeper holds a permit.\n", False),
        ("When this section applies—\n1\nThe levy is due.\n", False),
        ("When this section applies: night flights\n1\nThe levy is due.\n", False),
        ("Kites\nWhen this section applies\n1\nThe levy is due.\n", False),
        ("When this section applies\na\nthe levy is due.\n", False),
        ("1\nThe levy is due.\nWhen this section applies\n2\nIt is due.\n", False),
        ("When this section applies\nThe levy is due.\n", False),
    ],
)
def test_which_heading_is_recognised(body, recognised):
    span = marks_of(body).application_heading()
    assert (span is not None) is recognised
    if span is not None:
        assert re.fullmatch(r"[^\n]*appl(y|ies)\r?\n", body.strip()[slice(*span)])


def test_a_label_that_shares_its_line_places_no_heading():
    body = "When this section applies\n1 The levy is due.\n"
    start = body.index("1")
    marks = parse_publisher_spans(
        [[start, start + 1, "label"]], body=body, citation_path=NZ
    )
    assert marks.application_heading() is None
