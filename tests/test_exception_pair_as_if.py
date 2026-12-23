"""An "as if" says how a result is worked out, not when it applies.

"For a lone flyer, the fee is the rate that applies as if Wind Test 3 applied"
sets a fee for lone flyers. The pair of cases must switch the lone flyer, not
Wind Test 3. A clause with an "as if" still needs its pair. The provisions,
modules and cases are made up.
"""

import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

LONE = (
    "For a lone flyer, the kite fee is the rate in Part 1 as if Wind Test 3 "
    "applied to that rate instead of Wind Test 1."
)
STATED = "If the flyer is a pupil, the kite fee is set as if the kite were tethered."


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("The fee is set as if the kite were new.", "as if the kite were new"),
        ("The fee is set AS\nIF the kite were new.", "AS\nIF the kite were new"),
        ("It is as if the kite were new, or old", "as if the kite were new"),
        ("It is as if the kite were new except at sea", "as if the kite were new "),
        ("It is as if the kite were new if it flies", "as if the kite were new "),
        ("It is as if the kite were new UNLESS it is lost", "as if the kite were new "),
        ("It is as if the kite were new when it flies", "as if the kite were new "),
        ("It is as if the kite were new provided it flies", "as if the kite were new "),
        (
            "Paid as if 1.5 kites (if any) flew. It is due",
            "as if 1.5 kites (if any) flew",
        ),
        ("A fee set as if the kite were new is due", "as if the kite were new"),
        ("The fee is the same as if the kite were new", "as if the kite were new"),
    ],
)
def test_as_if_span_ends_with_its_clause(text, phrase):
    ((start, end),) = sc._as_if_spans(text)
    assert text[start:end] == phrase


@pytest.mark.parametrize(
    "text",
    [
        "The fee is due in a case such as if the kite is lost.",
        "The fee is due for a new kite as well as if the kite is lost.",
        "The fee is due as, if the kite is lost, it can't be returned.",
        "The fee is due if the kite is lost.",
    ],
)
def test_an_if_that_names_a_case_is_no_as_if(text):
    assert sc._as_if_spans(text) == ()
    assert sc._source_exception_condition_text(text).startswith("if the kite is lost")


@pytest.mark.parametrize(
    ("text", "words"),
    [
        # Nothing else is a condition word: the pair may be about any word.
        (LONE, LONE),
        (
            "For a pupil, the fee is set as if the kite were not subject to the levy.",
            "For a pupil, the fee is set as if the kite were not subject to the levy.",
        ),
        (
            "For a pupil, the fee is set as if a kite (if any) were tethered",
            "For a pupil, the fee is set as if a kite (if any) were tethered",
        ),
        # A stated condition: the pair must be about its words.
        (STATED, "If the flyer is a pupil, the kite fee is set ."),
        (
            "Subject to section 5, a pupil pays the fee as if the kite were tethered.",
            "Subject to section 5, a pupil pays the fee .",
        ),
        (
            "The fee is set as if the kite were tethered if the flyer is a pupil.",
            "if the flyer is a pupil.",
        ),
        (
            "The fee is set as if the kite were tethered, unless it is a gift.",
            "unless it is a gift.",
        ),
        (
            "The fee is set as if the kite were tethered except for a gift.",
            "except for a gift.",
        ),
        (
            "A fee set as if the kite were tethered is subject to a remission.",
            "subject to a remission.",
        ),
    ],
)
def test_words_that_the_pair_must_be_about(text, words):
    region = sc._source_exception_condition_text(text)
    assert re.sub(r"\s+", " ", region) == words


def unpaired(source, formula, inputs, cases, citation="nz/regulation/kites/section/4"):
    """How many stated conditions lack a pair of cases."""

    module = citation.replace("/", ":", 1).replace("regulation", "regulations") + "#"
    payload = dict(
        format="rulespec/v1",
        inputs=[
            dict(name=name, entity="Person", dtype=dtype, period="Year")
            for name, dtype in inputs.items()
        ],
        rules=[
            dict(
                name="kite_fee",
                kind="derived",
                entity="Person",
                dtype="Money",
                period="Year",
                source="Kites Regulations, regulation 4",
                metadata=dict(
                    proof=dict(
                        atoms=[
                            dict(
                                path="versions[0].formula",
                                kind="formula",
                                source=dict(
                                    corpus_citation_path=citation, excerpt=source
                                ),
                            )
                        ]
                    )
                ),
                versions=[dict(effective_from="2020-01-01", formula=formula)],
            )
        ],
    )
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload),
        source,
        corpus_citation_path=citation,
        test_cases=[
            dict(
                name=f"case {number}",
                period="2026",
                input={f"{module}input.{key}": value for key, value in given.items()},
                output={f"{module}kite_fee": fee},
            )
            for number, (given, fee) in enumerate(cases)
        ],
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    found = [
        issue.found
        for issue in issues
        if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]
    return int(found[0].split()[0]) if found else 0


RATES = {"wind_test_3_rate": "Money", "usual_rate": "Money"}
GIVEN = {"wind_test_3_rate": 70, "usual_rate": 40}


def fees(fact, true_fee=70, false_fee=40):
    return [
        ({fact: True, **GIVEN}, true_fee),
        ({fact: False, **GIVEN}, false_fee),
    ]


@pytest.mark.parametrize(
    "citation", ["nz/regulation/kites/section/4", "us/regulation/99/9999/4"]
)
def test_a_pair_on_who_the_as_if_result_is_for_passes(citation):
    fact = "lone_flyer"
    formula = f"if {fact}: wind_test_3_rate else: usual_rate"
    inputs = {fact: "Boolean", **RATES}
    assert unpaired(LONE, formula, inputs, fees(fact), citation) == 0
    assert unpaired(LONE, formula, inputs, fees(fact)[:1], citation) == 1


def test_the_as_if_result_for_everyone_is_refused():
    inputs = {"lone_flyer": "Boolean", **RATES}
    cases = fees("lone_flyer", false_fee=70)
    assert unpaired(LONE, "wind_test_3_rate", inputs, cases) == 1
    # Reading the fact without using it is the same mistake.
    formula = "if lone_flyer: wind_test_3_rate else: wind_test_3_rate"
    assert unpaired(LONE, formula, inputs, cases) == 1


def test_a_pair_on_a_fact_that_the_clause_does_not_name_is_refused():
    formula = "if blue_tail: wind_test_3_rate else: usual_rate"
    inputs = {"blue_tail": "Boolean", **RATES}
    assert unpaired(LONE, formula, inputs, fees("blue_tail")) == 1


BEFORE = "The kite fee is set as if the kite were tethered if the flyer is a pupil."
UNLESS = BEFORE.replace(" if the flyer", ", unless the flyer")


@pytest.mark.parametrize("source", [STATED, BEFORE, UNLESS])
def test_a_condition_beside_an_as_if_keeps_its_demand(source):
    wind, usual = GIVEN.values()
    if source == UNLESS:
        wind, usual = usual, wind
    cases = fees("flyer_is_pupil", wind, usual)
    names = ["wind_test_3_rate", "usual_rate"]
    if source == UNLESS:
        names.reverse()
    formula = f"if flyer_is_pupil: {names[0]} else: {names[1]}"
    inputs = {"flyer_is_pupil": "Boolean", **RATES}
    assert unpaired(source, formula, inputs, cases) == 0
    # The same result for everyone.
    everyone = [(given, GIVEN["wind_test_3_rate"]) for given, _fee in cases]
    assert unpaired(source, "wind_test_3_rate", inputs, everyone) == 1
    # A switch named after the words of the "as if" says nothing about pupils.
    formula = "if is_tethered: wind_test_3_rate else: usual_rate"
    inputs = {"is_tethered": "Boolean", **RATES}
    assert unpaired(source, formula, inputs, fees("is_tethered")) == 1
