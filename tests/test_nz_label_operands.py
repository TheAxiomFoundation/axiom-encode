"""Publisher marks in New Zealand formula, rounding and condition clauses.

The provisions, modules and cases are made up.
"""

import dataclasses
import re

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
    before, after = findings(
        LEVY, formula.replace("{n}", str(number)), cases, CITED, **helpers(number)
    )
    assert (before, after) == ({"formula"}, refused)


@pytest.mark.parametrize("number, refused", [(9, {"formula"}), (8, set())])
def test_a_number_of_an_imported_constant_counts(number, refused):
    cases = [(given, right(**given) * number) for given in (SEASON, OTHER_SEASON)]
    marks = marks_of(LEVY, CITED)
    imported = [("their_rate", number)]
    found = analyse(LEVY, SHARE + " * their_rate", cases, marks, {}, imported)
    assert found == refused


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


@pytest.mark.parametrize(
    "rule, constants, stray",
    [
        ({"versions": [{"formula": "x * 9"}, {"formula": "x"}]}, (), True),
        ({"formula": "x * 9.0"}, (), True),
        ({"formula": "x * 90e-1"}, (), True),
        ({"default": 9}, (), True),
        ({"indexed_by": "other_rule"}, (), True),
        ({"versions": [{"formula": "x * their_rate"}]}, [("their_rate", -9.0)], True),
        ({"versions": [{"formula": "x * their[1]"}]}, [("their[1]", 9.0)], True),
        ({"versions": [{"formula": "x * rate_9 * 19 * 0.9"}]}, (), False),
        ({"versions": [{"formula": "x", "effective_from": "2026-09-09"}]}, (), False),
        ({"versions": [{"formula": "if day > '2026-09-09': x else: 0"}]}, (), False),
    ],
)
def test_where_a_rule_can_hold_a_stray_number(rule, constants, stray):
    names = sc._rules_without_stray_numbers(
        {"kite_levy": rule, "other_rule": {"formula": 9}},
        marks_of(LEVY, CITED),
        constants=constants,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    assert names == (frozenset() if stray else {"kite_levy"})


@pytest.mark.parametrize(
    "words, good, wrong",
    [
        (
            "dividing the full levy by 52",
            ["full_levy / 52", "full_levy / weeks"],
            ["full_levy * 52", "52 / full_levy", "full_levy - 52"],
        ),
        (
            "dividing the full levy paid by the keeper by 1,040",
            ["full_levy / 1040"],
            ["1040 / full_levy"],
        ),
        (
            "dividing the full levy by the weeks flown and multiplying the result by 40",
            ["full_levy / weeks_flown * 40"],
            ["full_levy * weeks_flown * 40"],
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


def test_a_number_that_the_row_also_prints_as_an_amount_can_be_used():
    body = LEVY + "2\nThe full levy is 9 dollars for each kite.\n"
    formula = "full_levy * nine * weeks_flown / weeks_in_year"
    _before, after = levy(
        formula,
        lambda full_levy, weeks_flown: full_levy * 9 * weeks_flown / 52,
        body=body,
        nine=9,
        weeks_in_year=52,
    )
    assert after == set()


@pytest.mark.parametrize(
    "words, formula, share",
    [
        ("half", "full_levy / 2 + night_fee", 0.5),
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


def test_without_a_marked_number_the_sign_asks_for_nothing_new():
    body = LEVY.removeprefix("1\n").replace(CITED, "this Act")
    cases = [(SEASON, 104 * 26 * 52)]
    assert findings(body, "full_levy * weeks_flown * 52", cases) == (set(), set())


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
