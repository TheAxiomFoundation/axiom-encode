"""Two phrases of New Zealand law that the pair check read wrongly (#2970).

The modules are made up. The examples include wording from sections ME 3, MD 12
and MD 13 of the Income Tax Act 2007.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

NZ = "nz/statute/kites/section/8"
OTHERS = ("us/statute/26/32", "ca/statute/x/1", "uk/statute/x/1", "de/statute/x/1", "")
PAIR = "complete-source-unit:tests/exception-pair-missing"

FALLS = "the tax year in which the relationship period falls"
LEVY = f"The kite levy for a pilot is the yearly rate (divided by 52) for {FALLS}."
BAR = (
    "The formula in subsection (2) should not be used to calculate an amount of levy "
    "except for the purposes of determining the amount of the levy for the single day."
)
ME_3 = (
    "the amount of the person's family scheme income for the tax year in which the "
    "relationship period falls that is attributable to the number of weeks in which "
    "the person is a full-time earner, adjusted to an annualised amount that is found "
    "by multiplying the amount by the fraction that is 52 divided by the number of weeks "
    "in the relationship period for which the person is a full-time earner; and"
)
MD_13 = (
    "the formula in subsection (2) should not be used to calculate an amount of parental "
    "tax credit abatement for the days described in paragraph (a), except for the purposes "
    "of determining the amount of parental tax credit abatement for the single day "
    "described in section MD 16(3)(a)(ii)."
)
MD_12 = MD_13.replace(" abatement", "")
FACT = "determining_amount_for_single_day"


def asks_for_a_pair(text, citation=NZ):
    """Whether "falls" makes the check ask for a pair of cases."""

    branches = sc.recognize_source_structure(text, corpus_citation_path=citation)
    asked = sc._source_exception_branches(
        text,
        branches=branches,
        active_branches=branches,
        deferred_paths=set(),
        corpus_citation_path=citation,
    )
    return any("falls" in branch.text for branch in asked)


@pytest.mark.parametrize(
    "parent,asked",
    [
        ("(a) adjusted income is\u2014\n", False),
        ("adjusted income is\n(a)\n", False),
        ("a\nadjusted income means\ni\n", False),
        ("A pilot is not entitled to\n", True),
        ("A grant is payable only for\n", True),
        ("(a) adjusted income does not include\n", True),
    ],
)
def test_the_item_is_an_amount_only_under_a_parent_that_says_so(parent, asked):
    item = (
        "(i) the amount of the levy for the tax year in which the period falls that is "
        "attributable to weeks; and"
    )
    assert asks_for_a_pair(parent + item) is asked


def direction(text, citation=NZ):
    with sc._condition_cue_scope(citation):
        return sc._source_exception_effect_requirement(text)


def findings(text, rules, cases, inputs, citation=NZ):
    """The checks that refuse a module whose rules all quote the whole text."""

    module = {
        "format": "rulespec/v1",
        "inputs": [
            {"name": name, "dtype": dtype, "entity": "Pilot", "period": "Year"}
            for name, dtype in inputs.items()
        ],
        "rules": [
            {
                "name": name,
                "kind": "derived" if dtype != "Integer" else "parameter",
                "entity": "Pilot",
                "dtype": dtype,
                "period": "Year",
                "source": citation,
                "versions": [{"effective_from": "2020-01-01", "formula": formula}],
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": citation,
                                    "excerpt": text,
                                },
                            }
                        ]
                    }
                },
                **more,
            }
            for name, dtype, formula, more in rules
        ],
    }
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        text,
        corpus_citation_path=citation,
        test_cases=[
            {"name": f"case {n}", "period": "2021", "input": given, "output": wanted}
            for n, (given, wanted) in enumerate(cases)
        ],
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return sorted({getattr(issue, "check", str(issue)) for issue in analysis.issues})


# --- "falls" ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        LEVY,
        pytest.param(ME_3, id="me3"),
        pytest.param(f"(3)\n(a) adjusted income is—\n(i) {ME_3}", id="me3-outline"),
        f"The levy is the rate for {FALLS}; and",
        f"Rate of levy\n2\nThe levy means the average income of {FALLS}.",
        f"The levy is the amount of tax for\u2014\ni\n{FALLS}; and\nii\nthe year after.",
    ],
)
def test_a_verb_that_dates_an_amount_is_no_condition(text):
    assert not asks_for_a_pair(text)
    # Every other country reads as before: only the UK leaves the verb out.
    for citation in OTHERS:
        assert asks_for_a_pair(text, citation) is not citation.startswith("uk/")


@pytest.mark.parametrize(
    "text",
    [
        "The levy is the rate for the day, falls der Antrag gestellt wird.",
        "A pilot who falls within the junior class is entitled to a grant.",
        "The levy is due if the pilot's income falls below $160.",
        # The time itself is the condition.
        f"The pilot isn't entitled to a grant for {FALLS}.",
        f"A levy is payable for {FALLS}.",
        f"The levy is $5 for {FALLS}.",
        f"The levy is only the rate for {FALLS}.",
        f"The grant is not payable, except for {FALLS}.",
        "The levy is the rate for a week in which a holiday falls.",
        "The levy is the rate for the week in which the pilot's birthday falls.",
        pytest.param(
            ME_3.replace(
                "that is attributable",
                "to the extent to which the amount is attributable",
            ),
            id="me3-2007",
        ),
        # The income drops.
        "The levy is the rate for the month in which the income for the month falls.",
        # What stands before or behind it can state a condition.
        f"The pilot being resident, the levy is the rate for {FALLS}.",
        f"The levy of a pilot who is resident is the rate for {FALLS}.",
        f"The levy is the rate for {FALLS}, to a pilot in the junior class.",
        f"The levy is the rate for {FALLS}:\nb\nfor a junior pilot, $50.",
        f"The levy is the rate for {FALLS}\nb\nfor a junior pilot, $50.",
        f"The levy is the rate for {FALLS} and the pilot is resident.",
        "The levy is the rate for the tax year in which the period falls due.",
    ],
)
def test_any_other_falls_keeps_its_demand(text):
    assert asks_for_a_pair(text)


@pytest.mark.parametrize(
    "formula, amount, missing",
    [
        ("yearly_rate / weeks", 10, []),
        ("yearly_rate", 520, ["formula-branch-unwitnessed"]),
        ("yearly_rate * weeks", 27040, ["formula-branch-unwitnessed"]),
    ],
)
def test_the_levy_needs_no_pair_and_still_needs_its_formula(formula, amount, missing):
    rules = [("weeks", "Integer", "52", {}), ("kite_levy", "Money", formula, {})]
    cases = [({"yearly_rate": 520}, {"kite_levy": amount})]
    inputs = {"yearly_rate": "Money"}
    missing = [f"complete-source-unit:tests/{check}" for check in missing]
    assert findings(LEVY, rules, cases, inputs) == missing
    assert PAIR in findings(LEVY, rules, cases, inputs, "us/statute/kites/8")


# --- "should not be used ... except" ----------------------------------------


def judged(name, formula, *, text=BAR, citation=NZ, description=""):
    """Whether a Judgment that reads one fact, or "not" that fact, passes."""

    fact = formula.removeprefix("not ")
    cases = [
        ({fact: given}, {name: "holds" if given is (formula == fact) else "not_holds"})
        for given in (True, False)
    ]
    rules = [(name, "Judgment", formula, {"description": description})]
    found = findings(text, rules, cases, {fact: "Boolean"}, citation)
    assert found in ([], [PAIR])
    return not found


@pytest.mark.parametrize(
    "start", ["", "However, ", "For the purposes of this section, "]
)
@pytest.mark.parametrize(
    "name", ["formula_may_be_used", "formula_used", "subsection_2_formula_applies"]
)
def test_the_exception_lets_the_formula_be_used(name, start):
    text = start + (BAR if not start else BAR.replace("The", "the", 1))
    may = "Whether the formula in subsection (2) may be used under this section."
    for description in ("", may):
        assert judged(name, FACT, text=text, description=description)
        assert not judged(name, f"not {FACT}", text=text, description=description)
    # Read backwards, as it was and as other countries still are.
    assert not judged(name, FACT, text=text, citation="us/statute/kites/8")
    assert judged(name, f"not {FACT}", text=text, citation="us/statute/kites/8")


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(MD_13, id="md13"),
        pytest.param(f"4B\nb\n{MD_13}", id="md13-outline"),
        pytest.param(MD_12, id="md12"),
        pytest.param(f"4B\nb\n{MD_12}", id="md12-outline"),
    ],
)
@pytest.mark.parametrize(
    ("name", "formula", "passes"),
    [
        ("formula_may_be_used", FACT, True),
        ("formula_may_be_used", f"not {FACT}", False),
        ("formula_must_not_be_used", f"not {FACT}", True),
        ("formula_must_not_be_used", FACT, False),
    ],
)
def test_parental_tax_credit_formula(text, name, formula, passes):
    assert judged(name, formula, text=text) is passes


@pytest.mark.parametrize("reference", ["subsection (2)", "section MD 16(3)(a)(ii)"])
def test_purpose_can_end_in_one_reference(reference):
    assert direction(MD_13.replace("paragraph (a)", reference)) == "enable"


HEADED = f"Restriction on use\n{BAR}"
KITE = "The kite must not be used, except for {}."


@pytest.mark.parametrize(
    "text, name, fact, description",
    [
        # The output can state the bar, or what applies instead.
        (BAR, "formula_must_not_be_used", FACT, ""),
        (BAR, "subsection_2_formula_is_available", FACT, ""),
        (BAR, "calculation_formula_used", FACT, ""),
        (BAR, "formula_use_prohibited", FACT, ""),
        (BAR, "formula_use_ceases", FACT, ""),
        (BAR, "formula_is_excluded", FACT, ""),
        (BAR, "other_formula_used", FACT, ""),
        (BAR, "subsection_3_formula_used", FACT, ""),
        (BAR, "levy_state", FACT, ""),
        (BAR, "formula_used", FACT, "The formula must not be used."),
        (BAR, "formula_used", FACT, "True when the formula must not be used."),
        (BAR, "formula_used", FACT, "May be used, as the bar does not apply."),
        (HEADED, "restriction_applies", FACT, ""),
        (BAR, "single_day_applies", FACT, ""),
        (
            "The daily rate must not be used to work out the weekly rate, except for a "
            "display.",
            "weekly_rate_applies",
            "display",
            "",
        ),
        # The fact or the exception is in negative words.
        (KITE.format("a non-resident pilot"), "kite_used", "pilot_is_non_resident", ""),
        (KITE.format("a non-resident pilot"), "kite_used", "pilot_is_resident", ""),
        (KITE.format("a missing record"), "kite_used", "record_is_missing", ""),
        (KITE.format("a paid levy"), "kite_used", "levy_unpaid", ""),
        # The bar has a limit of its own, or the exception two parts.
        (
            "The kite must not be used on a Sunday, except for a race.",
            "kite_used",
            "race",
            "",
        ),
        (KITE.format("a race or a display"), "kite_used", "race", ""),
    ],
)
def test_a_doubtful_output_or_fact_keeps_its_reading(text, name, fact, description):
    options = {"text": text, "description": description}
    for formula in (fact, f"not {fact}"):
        assert judged(name, formula, **options) == judged(
            name, formula, **options, citation="us/statute/kites/8"
        )


@pytest.mark.parametrize("amount", ["7", "0"])
def test_a_module_that_ignores_the_exception_is_refused(amount):
    cases = [({FACT: given}, {"levy": int(amount)}) for given in (True, False)]
    rules = [("levy", "Money", amount, {})]
    assert PAIR in findings(BAR, rules, cases, {FACT: "Boolean"})


@pytest.mark.parametrize("verb", ["should", "must", "may", "shall"])
@pytest.mark.parametrize("cue", ["except for a display", "unless the pilot asks"])
def test_each_verb_of_the_issue_is_read_as_a_bar(verb, cue):
    text = f"and\nb\nthe formula {verb} not be used to work out a levy, {cue};"
    assert direction(text) == "enable"
    assert "enable, where the output's name says" in f"[{direction(text)}]"
    assert {direction(text, citation) for citation in OTHERS} == {"exclude"}


@pytest.mark.parametrize(
    "text",
    [
        "A kite that must not be used after dark costs $5, except on Sundays.",
        "If it rains, the formula must not be used, except for a display.",
        "The kite must not be used and a pilot pays $5, except on Sundays.",
        "The kite must not be used after dark, a pilot pays $5, except on Sundays.",
        "The formula must not be used to show that a levy is due, except on Sundays.",
        "The formula must not be used, except for a display if the pilot is resident.",
        "The formula must not be used, except as provided in subsection (3).",
        "The formula must not be used, except that a pilot may use it on Sundays.",
        "The levy must be paid, except on Sundays.",
        "Formula Should Not Be Used\n(1) The formula applies except for holidays.",
        "The formula should not be used except for a single day or except for a holiday.",
        MD_13.replace("paragraph (a)", "paragraph (a) or paragraph (b)"),
    ],
)
def test_a_doubtful_sentence_keeps_its_reading(text):
    assert direction(text) == direction(text, "us/statute/x/1") == "exclude"


def test_a_relation_that_brings_the_bar_about_still_excludes():
    text = "If the levy exceeds the fee, the formula must not be used unless asked."
    witness = sc._ExceptionWitness("formula_used", "x", True, True, True, False, None)
    for blocks in (True, False):
        pair = sc.replace(witness, blocks=blocks)
        for citation in (NZ, *OTHERS):
            with sc._condition_cue_scope(citation):
                assert blocks is sc._relational_exception_witness_has_source_effect(
                    text, pair, relation_index=0
                )
