"""Two phrases of New Zealand law that the pair check read wrongly (#2970).

The laws and modules are made up around the words that the issue quotes from sections
ME 3 and MD 13 of the Income Tax Act 2007.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

NZ = "nz/statute/kites/section/8"
OTHERS = ("us/statute/26/32", "ca/statute/x/1", "uk/statute/x/1", "de/statute/x/1", "")
PAIR = "complete-source-unit:tests/exception-pair-missing"

FALLS = "the tax year in which the relationship period falls"
LEVY = f"The kite levy is the yearly levy (divided by 52) for {FALLS}."
CLASS = "A pilot who falls within the junior class is entitled to a grant of $50."
BAR = (
    "The formula in subsection (2) should not be used to calculate an amount of levy "
    "except for the purposes of determining the amount of the levy for the single day."
)
FACT = "determining_amount_for_single_day"


def cues(text, citation=NZ):
    with sc._condition_cue_scope(citation):
        found = sc._source_exception_or_applicability_matches(text)
    return [cue.group() for cue in found]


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
        FALLS,
        f"{FALLS}; and",
        f"The levy is the rate for {FALLS}.",
        "the week in which that day falls.",
        "The tax year\nin which the relationship period\nfalls;",
    ],
)
def test_a_verb_that_names_a_time_is_no_condition(text):
    assert cues(text) == []
    # Every other country reads as before: only the UK leaves the verb out.
    for citation in OTHERS:
        assert cues(text, citation) == ([] if citation.startswith("uk") else ["falls"])


@pytest.mark.parametrize(
    "text",
    [
        "Der Betrag steigt, falls der Antrag gestellt wird.",
        "the pilot's income falls below $160.",
        CLASS,
        "The levy isn't due for a week in which a holiday falls.",
        "any week in which the pay day falls.",
        "the week in which the pilot's income falls.",
        "the week in which the relationship period falls below 30 days.",
        # What follows can state a condition without a word for one.
        f"The grant is for {FALLS}, to a pilot in the junior class.",
        f"The grant is for {FALLS}:\nb\nfor a pilot in the junior class, $50.",
        f"{FALLS} and the pilot is resident.",
        "the tax year in which the relationship period falls due.",
        "The tax year. In which the relationship period falls.",
    ],
)
def test_any_other_falls_keeps_its_demand(text):
    assert cues(text) == ["falls"]


@pytest.mark.parametrize(
    "formula, amount, missing",
    [
        ("yearly_levy / weeks", 10, []),
        ("yearly_levy", 520, ["formula-branch-unwitnessed"]),
        ("yearly_levy * weeks", 27040, ["formula-branch-unwitnessed"]),
    ],
)
def test_the_levy_needs_no_pair_and_still_needs_its_formula(formula, amount, missing):
    rules = [("weeks", "Integer", "52", {}), ("kite_levy", "Money", formula, {})]
    cases = [({"yearly_levy": 520}, {"kite_levy": amount})]
    inputs = {"yearly_levy": "Money"}
    missing = [f"complete-source-unit:tests/{check}" for check in missing]
    assert findings(LEVY, rules, cases, inputs) == missing
    # Without the change no module passed.
    assert PAIR in findings(LEVY, rules, cases, inputs, "us/statute/kites/8")


@pytest.mark.parametrize("reads_the_class", [True, False])
def test_a_module_that_ignores_the_class_is_still_refused(reads_the_class):
    formula = "if in_junior_class: grant_rate else: 0" if reads_the_class else "50"
    cases = [
        ({"in_junior_class": junior}, {"grant": 50 if junior or formula == "50" else 0})
        for junior in (True, False)
    ]
    rules = [("grant_rate", "Integer", "50", {}), ("grant", "Money", formula, {})]
    found = findings(CLASS, rules, cases, {"in_junior_class": "Boolean"})
    assert found == ([] if reads_the_class else [PAIR])


def test_the_named_time_does_not_hide_the_exception_before_it():
    text = f"The formula isn't used, except to work out the levy for {FALLS}."
    with sc._condition_cue_scope(NZ):
        assert sc._source_exception_condition_text(text).startswith("except to work")
    with sc._condition_cue_scope("uk/statute/x/1"):
        assert sc._source_exception_condition_text(text) == "falls."


# --- "should not be used ... except" ----------------------------------------


def judged(name, formula, *, text=BAR, citation=NZ, description=""):
    """Whether a Judgment that reads the exception's fact passes."""

    truth = {FACT: (True, False), f"not {FACT}": (False, True)}[formula]
    cases = [
        ({FACT: given}, {name: "holds" if value else "not_holds"})
        for given, value in zip((True, False), truth, strict=True)
    ]
    rules = [(name, "Judgment", formula, {"description": description})]
    found = findings(text, rules, cases, {FACT: "Boolean"}, citation)
    assert found in ([], [PAIR])
    return not found


@pytest.mark.parametrize(
    "name",
    [
        "formula_may_be_used",
        "formula_used",
        "subsection_2_formula_applies",
        "formula_available_for_single_day",
    ],
)
def test_the_exception_lets_the_formula_be_used(name):
    assert judged(name, FACT)
    assert not judged(name, f"not {FACT}")
    # Read backwards, as it was and as other countries still are.
    assert not judged(name, FACT, citation="us/statute/kites/8")
    assert judged(name, f"not {FACT}", citation="us/statute/kites/8")


@pytest.mark.parametrize(
    "name, description",
    [
        ("formula_must_not_be_used", ""),
        ("formula_use_prohibited", ""),
        ("formula_use_ceases", ""),
        ("formula_does_not_apply", ""),
        ("other_method_used", ""),
        ("subsection_3_formula_used", ""),
        ("levy_state", ""),
        ("formula_used", "The formula must not be used."),
    ],
)
def test_an_output_that_may_state_the_bar_keeps_its_reading(name, description):
    assert judged(name, f"not {FACT}", description=description)
    assert not judged(name, FACT, description=description)


def test_a_negative_name_that_the_check_knows_is_read_the_right_way():
    assert judged("formula_is_excluded", f"not {FACT}")
    assert not judged("formula_is_excluded", FACT)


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
        "The formula must not be used to find who is entitled, except on Sundays.",
        "The levy must be paid, except on Sundays.",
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
