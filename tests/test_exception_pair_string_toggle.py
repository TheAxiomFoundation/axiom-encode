"""A same-period pair that toggles one String input can witness a condition.

The pair differs in exactly one String input, exactly one of the two values is
a literal that the executed formula compares the input to with ``==``, the
condition states that literal (its words, in order, close together), it does
not state the other value, and the asserted outputs differ. Every other String
toggle stays unbound. The sentences are constructed.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/regulation/99/9999/7"
MODULE = "us:regulations/99/9999/7"
RULE = "absent_household_housing_costs_counted"

SOURCE = (
    "(C) The housing costs for the dwelling if temporarily left by the "
    "household because of military service away from home, hospital care, "
    "or flood damage."
)
FORMULA = (
    "pays_housing_costs\n"
    "and (\n"
    '  temporary_absence_reason == "military service away from home"\n'
    '  or temporary_absence_reason == "hospital care"\n'
    '  or temporary_absence_reason == "flood damage"\n'
    ")"
)
INPUTS = {
    "pays_housing_costs": "Boolean",
    "temporary_absence_reason": "String",
    "county_name": "String",
}


def _module(
    formula: str = FORMULA, source: str = SOURCE, inputs: dict | None = None
) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "entity": "Household", "dtype": dtype, "period": "Month"}
                for name, dtype in (inputs or INPUTS).items()
            ],
            "rules": [
                {
                    "name": RULE,
                    "kind": "derived",
                    "entity": "Household",
                    "dtype": "Boolean",
                    "period": "Month",
                    "source": CITATION,
                    "metadata": {
                        "proof": {
                            "atoms": [
                                {
                                    "path": "versions[0].formula",
                                    "kind": "condition",
                                    "source": {
                                        "corpus_citation_path": CITATION,
                                        "excerpt": source,
                                    },
                                }
                            ]
                        }
                    },
                    "versions": [{"effective_from": "2025-01-01", "formula": formula}],
                }
            ],
        },
        sort_keys=False,
    )


def _case(
    name: str,
    reason: str,
    output: bool,
    *,
    pays: bool = True,
    county: str = "north",
) -> dict[str, object]:
    inputs = {
        "pays_housing_costs": pays,
        "temporary_absence_reason": reason,
        "county_name": county,
    }
    return {
        "name": name,
        "period": "2025-01",
        "input": {f"{MODULE}#input.{key}": value for key, value in inputs.items()},
        "output": {f"{MODULE}#{RULE}": output},
    }


def _pair_findings(
    cases: list,
    *,
    source: str = SOURCE,
    formula: str = FORMULA,
    inputs: dict | None = None,
    excerpt: str | None = None,
):
    analysis = sc.analyze_complete_source_unit(
        _module(formula, excerpt or source, inputs),
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return tuple(
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    )


QUALIFYING = [
    _case("military", "military service away from home", True),
    _case("hospital", "hospital care", True),
    _case("flood", "flood damage", True),
    _case("no_costs", "military service away from home", False, pays=False),
]
VACATION = _case("vacation", "vacation", False)


def test_string_toggle_to_a_stated_literal_witnesses_the_condition():
    assert _pair_findings([*QUALIFYING, VACATION]) == ()


def test_without_the_ordinary_case_the_condition_stays_unpaired():
    # Known-bad twin: every remaining String pair compares two formula
    # literals with equal outputs, so no pair toggles the condition.
    (finding,) = _pair_findings(QUALIFYING)
    assert finding.found == "1 condition(s) unpaired"


def test_literal_not_stated_in_the_condition_is_not_a_witness():
    formula = FORMULA.replace("hospital care", "inpatient stay")
    cases = [
        _case("inpatient", "inpatient stay", True),
        _case("vacation", "vacation", False),
        _case("no_costs", "inpatient stay", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, formula=formula)
    assert finding.found == "1 condition(s) unpaired"


def test_string_toggle_with_equal_outputs_is_not_a_witness():
    cases = [
        _case("hospital_no_costs", "hospital care", False, pays=False),
        _case("vacation_no_costs", "vacation", False, pays=False),
        _case("hospital", "hospital care", True),
    ]
    (finding,) = _pair_findings(cases)
    assert finding.found == "1 condition(s) unpaired"


def test_toggle_of_a_string_input_the_formula_never_compares_is_not_a_witness():
    cases = [
        _case("hospital_north", "hospital care", True, county="hospital care"),
        _case("hospital_south", "hospital care", True, county="vacation"),
        _case("no_costs", "hospital care", False, pays=False),
    ]
    (finding,) = _pair_findings(cases)
    assert finding.found == "1 condition(s) unpaired"


def test_ordinary_value_stated_in_the_condition_is_not_a_witness():
    # The formula omits a stated reason; the pair's orientation is ambiguous.
    formula = (
        'pays_housing_costs and (temporary_absence_reason == "hospital care"'
        ' or temporary_absence_reason == "military service away from home")'
    )
    cases = [
        _case("hospital", "hospital care", True),
        _case("flood", "flood damage", False),
        _case("no_costs", "hospital care", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, formula=formula)
    assert finding.found == "1 condition(s) unpaired"


def test_negated_literal_in_the_condition_is_not_a_witness():
    source = (
        "(C) The housing costs for the dwelling if temporarily left by the "
        "household for a reason other than vacation."
    )
    formula = 'pays_housing_costs and not (temporary_absence_reason == "vacation")'
    cases = [
        _case("hospital", "hospital care", True),
        _case("vacation", "vacation", False),
        _case("no_costs", "hospital care", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, source=source, formula=formula)
    assert finding.found == "1 condition(s) unpaired"


def test_literal_words_must_be_in_order_and_close_together():
    text = "if left because of military service away from home or flood damage"
    assert sc._string_literal_source_span(text, "military service away from home")
    assert sc._string_literal_source_span(text, "military away from home")
    assert sc._string_literal_source_span(text, "flood_damage")
    assert sc._string_literal_source_span(text, "home military") is None
    assert sc._string_literal_source_span(text, "military damage") is None
    # No word of four or more letters: never stated.
    assert sc._string_literal_source_span("if it is on", "on") is None


def test_string_choice_is_one_or_of_bare_equalities_under_and_only():
    choice = sc._formula_string_selector_choice
    assert choice('ok and (reason == "a b" or "c" == reason) and x', "reason") == {
        "a b",
        "c",
    }
    assert choice('reason == "a" or reason == "b"  # or reason == "c"', "reason") == {
        "a",
        "b",
    }
    for text in (
        'reason == "a" or reason != "b"',
        'reason == "a" or reason.x == "b"',
        'reason == "a" or other_reason == "b"',
        'reason == "a" or (reason == "b" and flag)',
        'not (reason == "a" or reason == "b")',
        'ok or (reason == "a" or reason == "b")',
        '(reason == "a" or reason == "b") and reason == "c"',
        'reason == "a" or reason == "a"',
        "reason == (",
    ):
        assert choice(text, "reason") is None, text


def test_string_toggle_of_a_rule_that_does_not_quote_the_condition_is_not_a_witness():
    # Known-bad twin: the literal's word occurs in another rule's condition
    # as a modifier ("the helper's meals"). The String pair toggles the rule
    # that quotes only the first sentence, so it cannot witness the second.
    service = "The cost of keeping a helper or a homemaker is deductible."
    meals = "A further amount is deducted if the household provides most of the helper's meals."
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "entity": "Household", "dtype": dtype, "period": "Month"}
                for name, dtype in {
                    "kept_service": "String",
                    "household_provides_most_helper_meals": "Boolean",
                }.items()
            ],
            "rules": [
                {
                    "name": name,
                    "kind": "derived",
                    "entity": "Household",
                    "dtype": "Boolean",
                    "period": "Month",
                    "source": CITATION,
                    "metadata": {
                        "proof": {
                            "atoms": [
                                {
                                    "path": "versions[0].formula",
                                    "kind": "condition",
                                    "source": {
                                        "corpus_citation_path": CITATION,
                                        "excerpt": excerpt,
                                    },
                                }
                            ]
                        }
                    },
                    "versions": [{"effective_from": "2025-01-01", "formula": formula}],
                }
                for name, excerpt, formula in (
                    (
                        "service_cost_deductible",
                        service,
                        'kept_service == "helper" or kept_service == "homemaker"',
                    ),
                    (
                        "meal_amount_deducted",
                        meals,
                        "household_provides_most_helper_meals",
                    ),
                )
            ],
        },
        sort_keys=False,
    )

    def case(name: str, service_value: str, meals_value: bool, outputs: dict):
        return {
            "name": name,
            "period": "2025-01",
            "input": {
                f"{MODULE}#input.kept_service": service_value,
                f"{MODULE}#input.household_provides_most_helper_meals": meals_value,
            },
            "output": {f"{MODULE}#{key}": value for key, value in outputs.items()},
        }

    cases = [
        case("helper", "helper", True, {"service_cost_deductible": True}),
        case("gardener", "gardener", True, {"service_cost_deductible": False}),
        case("meals", "helper", True, {"meal_amount_deducted": True}),
    ]
    analysis = sc.analyze_complete_source_unit(
        content,
        f"{service} {meals}",
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    (finding,) = (
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    )
    assert "helper's meals" in str(finding)


NOT_EQUAL_FORMULA = FORMULA.replace(
    '"flood damage"\n', '"flood damage"\n  or temporary_absence_reason != "vacation"\n'
)


def test_not_equal_read_of_the_input_on_the_path_is_not_a_witness():
    # Known-bad twin: the pair is decided by ``!= "vacation"``, not by the
    # stated literal, although ``== "hospital care"`` is on the same path.
    cases = [
        _case("hospital", "hospital care", True),
        _case("vacation", "vacation", False),
        _case("no_costs", "hospital care", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, formula=NOT_EQUAL_FORMULA)
    assert finding.found == "1 condition(s) unpaired"


def test_input_name_not_linked_to_the_condition_is_not_a_witness():
    # Known-bad twins: a neutral name, and a name that only repeats a word of
    # the compared literal. Neither encodes the absence the condition states.
    for name in ("xyz_code", "flood_type"):
        inputs = {
            (name if key == "temporary_absence_reason" else key): dtype
            for key, dtype in INPUTS.items()
        }
        cases = [
            {
                **case,
                "input": {
                    key.replace("temporary_absence_reason", name): value
                    for key, value in case["input"].items()
                },
            }
            for case in [*QUALIFYING, VACATION]
        ]
        formula = FORMULA.replace("temporary_absence_reason", name)
        (finding,) = _pair_findings(cases, formula=formula, inputs=inputs)
        assert finding.found == "1 condition(s) unpaired", name


def _renamed(name: str, cases: list) -> tuple[dict, list]:
    inputs = {
        (name if key == "temporary_absence_reason" else key): dtype
        for key, dtype in INPUTS.items()
    }
    renamed = [
        {
            **case,
            "input": {
                key.replace("temporary_absence_reason", name): value
                for key, value in case["input"].items()
            },
        }
        for case in cases
    ]
    return inputs, renamed


def test_negation_inside_the_literal_list_is_not_a_statement():
    # Known-bad twin: "temporarily not occupied" does not state the literal
    # "temporarily occupied", although its words occur in order.
    source = (
        "(C) The housing costs for the dwelling if the household is "
        "temporarily not occupied or partly occupied."
    )
    formula = (
        'pays_housing_costs and (dwelling_use == "temporarily occupied"'
        ' or dwelling_use == "partly occupied")'
    )
    inputs, cases = _renamed(
        "dwelling_use",
        [
            _case("occupied", "temporarily occupied", True),
            _case("rented", "rented", False),
            _case("no_costs", "temporarily occupied", False, pays=False),
        ],
    )
    (finding,) = _pair_findings(cases, source=source, formula=formula, inputs=inputs)
    assert finding.found == "1 condition(s) unpaired"
    assert (
        sc._string_literal_list_region(
            "if temporarily not occupied or partly occupied.",
            {"temporarily occupied", "partly occupied"},
        )
        is None
    )


def test_condition_that_states_a_number_is_not_witnessed_by_a_string_toggle():
    source = SOURCE.replace("household because", "household for a fortnight because")
    (finding,) = _pair_findings([*QUALIFYING, VACATION], source=source)
    assert finding.found == "1 condition(s) unpaired"


@pytest.mark.parametrize(
    ("name", "literals", "on", "off"),
    [
        # One literal is never a list (the inverse "at home" of "away from home").
        ("service_location", ["home"], "home", "office"),
        ("military_status", ["hospital care"], "hospital care", "employed"),
        # A name token that occurs only inside the list.
        ("flood_source", ["hospital care", "flood damage"], "hospital care", "theft"),
        # The tail of the list: the first item is not compared.
        (
            "temporary_absence_reason",
            ["hospital care", "flood damage"],
            "hospital care",
            "vacation",
        ),
        # A list item and a word outside the list.
        (
            "temporary_absence_reason",
            ["household", "flood damage"],
            "household",
            "landlord",
        ),
    ],
)
def test_literals_that_do_not_tile_the_whole_stated_list_are_not_a_witness(
    name, literals, on, off
):
    formula = (
        "pays_housing_costs and ("
        + " or ".join(f'{name} == "{literal}"' for literal in literals)
        + ")"
    )
    inputs, cases = _renamed(
        name,
        [
            _case("on", on, True),
            _case("off", off, False),
            _case("no_costs", on, False, pays=False),
        ],
    )
    (finding,) = _pair_findings(cases, formula=formula, inputs=inputs)
    assert finding.found == "1 condition(s) unpaired"


@pytest.mark.parametrize(
    "source",
    [
        # "apart from" before the whole list (the negation narrowing).
        SOURCE.replace("because of", "for any reason apart from"),
        # The list does not end the clause.
        SOURCE.replace("flood damage.", "flood damage in the area."),
        # A literal also occurs outside the list.
        SOURCE.replace("if temporarily", "unless hospital care ends, if temporarily"),
    ],
    ids=["apart-from", "not-clause-end", "second-occurrence"],
)
def test_list_that_is_not_the_clean_end_of_the_condition_is_not_a_witness(source):
    (finding,) = _pair_findings([*QUALIFYING, VACATION], source=source)
    assert finding.found == "1 condition(s) unpaired"


def test_helper_rule_that_reads_the_input_blocks_the_witness():
    # Known-bad twin: ``!= "vacation"`` behind a helper rule decides the pair.
    payload = yaml.safe_load(_module())
    helper = dict(payload["rules"][0])
    helper["name"] = "absence_is_not_vacation"
    helper["versions"] = [
        {
            "effective_from": "2025-01-01",
            "formula": 'temporary_absence_reason != "vacation"',
        }
    ]
    payload["rules"][0]["versions"][0]["formula"] = FORMULA.replace(
        '"flood damage"\n', '"flood damage"\n  or absence_is_not_vacation\n'
    )
    payload["rules"].append(helper)
    cases = [
        _case("hospital", "hospital care", True),
        _case("vacation", "vacation", False),
        _case("no_costs", "hospital care", False, pays=False),
    ]
    # Assert the helper too, so the principal formula executes.
    for case, helper_value in zip(cases, (True, False, True)):
        case["output"][f"{MODULE}#absence_is_not_vacation"] = helper_value
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False),
        SOURCE,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    findings = [
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]
    assert findings


def test_stated_literal_that_blocks_under_a_change_requirement_is_not_a_witness():
    # Known-bad twin: the formula negates the stated reason, so the stated
    # literal gives the blocking output.
    formula = FORMULA.replace(
        "pays_housing_costs\nand (", "pays_housing_costs\nand not ("
    )
    cases = [
        _case("hospital", "hospital care", False),
        _case("vacation", "vacation", True),
        _case("no_costs", "vacation", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, formula=formula)
    assert finding.found == "1 condition(s) unpaired"


def test_rule_whose_proof_does_not_quote_the_condition_is_not_a_witness():
    (finding,) = _pair_findings(
        [*QUALIFYING, VACATION],
        excerpt="(C) The housing costs for the dwelling",
    )
    assert finding.found == "1 condition(s) unpaired"


def test_ordinary_value_stated_outside_the_list_is_not_a_witness():
    source = SOURCE.replace("household because", "household after a vacation because")
    (finding,) = _pair_findings([*QUALIFYING, VACATION], source=source)
    assert finding.found == "1 condition(s) unpaired"


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("dwelling if", "dwelling do not count if"),
        SOURCE.replace("dwelling if", "dwelling are disregarded if"),
        SOURCE.replace("dwelling if", "dwelling cannot be included if"),
    ],
    ids=["do-not-count", "disregarded", "cannot-be-included"],
)
def test_negative_claim_under_a_change_requirement_is_not_a_witness(source):
    # Known-bad twins: the claim outside the condition inverts the polarity
    # that the String path assumes for a "change" requirement.
    (finding,) = _pair_findings([*QUALIFYING, VACATION], source=source)
    assert finding.found == "1 condition(s) unpaired"


def test_comparison_under_not_is_not_a_plain_equality():
    # Known-bad twin: a stated list item is negated with ``not (... == ...)``
    # but still counts toward the list.
    formula = (
        'pays_housing_costs and (temporary_absence_reason == "military service'
        ' away from home" or temporary_absence_reason == "hospital care")'
        ' and not (temporary_absence_reason == "flood damage")'
    )
    cases = [
        _case("hospital", "hospital care", True),
        _case("vacation", "vacation", False),
        _case("no_costs", "hospital care", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, formula=formula)
    assert finding.found == "1 condition(s) unpaired"


@pytest.mark.parametrize(
    "source",
    [
        # The name link word is in another conjunct.
        "(C) The housing costs for the dwelling if temporarily left by the "
        "household and the landlord is away because of military service away "
        "from home, hospital care, or flood damage.",
        # A quoted list.
        "(C) The housing costs for the dwelling if temporarily left by the "
        'household with the stated cause "military service away from home, '
        'hospital care, or flood damage".',
        # "A, B, and C" is a conjunction, not a choice.
        SOURCE.replace("or flood damage", "and flood damage"),
        # An example list does not enumerate the values.
        SOURCE.replace("because of", "for causes such as"),
        SOURCE.replace("because of", "for causes including"),
    ],
    ids=["other-conjunct", "quoted", "and-list", "such-as", "including"],
)
def test_list_that_is_not_the_conditions_own_choice_is_not_a_witness(source):
    (finding,) = _pair_findings([*QUALIFYING, VACATION], source=source)
    assert finding.found == "1 condition(s) unpaired"


LIVE_CASES = [
    _case("military", "military service away from home", True),
    _case("hospital", "hospital care", True),
    VACATION,
    _case("no_costs", "military service away from home", False, pays=False),
]


@pytest.mark.parametrize(
    "formula",
    [
        # A listed item that is only commented out.
        FORMULA.replace(
            '  or temporary_absence_reason == "flood damage"\n',
            '  # or temporary_absence_reason == "flood damage"\n',
        ),
        # K1: a dead literal.
        FORMULA.replace(
            '  or temporary_absence_reason == "flood damage"\n',
            '  or (temporary_absence_reason == "flood damage" and False)\n',
        ),
        # K2: one literal needs an extra condition that the source does not state.
        FORMULA.replace(
            '  or temporary_absence_reason == "flood damage"\n',
            '  or (temporary_absence_reason == "flood damage" and pays_housing_costs)\n',
        ),
        # K2c: only one literal is live.
        FORMULA.replace(
            '  temporary_absence_reason == "military service away from home"\n',
            '  (temporary_absence_reason == "military service away from home"'
            " and False)\n",
        ).replace(
            '  or temporary_absence_reason == "flood damage"\n',
            '  or (temporary_absence_reason == "flood damage" and False)\n',
        ),
        # One literal names two list items.
        FORMULA.replace(
            '  or temporary_absence_reason == "hospital care"\n'
            '  or temporary_absence_reason == "flood damage"\n',
            '  or temporary_absence_reason == "hospital care or flood damage"\n',
        ),
    ],
    ids=["commented", "K1-dead", "K2-guarded", "K2c-one-live", "combined-literal"],
)
def test_literal_that_is_not_one_live_list_item_is_not_a_witness(formula):
    cases = LIVE_CASES
    if 'military service away from home"\n' not in formula:
        cases = [
            _case("hospital", "hospital care", True),
            VACATION,
            _case("no_costs", "hospital care", False, pays=False),
        ]
    (finding,) = _pair_findings(cases, formula=formula)
    assert finding.found == "1 condition(s) unpaired"


def test_versions_with_different_choices_are_not_a_witness():
    # Known-bad twin: the current version drops a listed item that only an
    # earlier version compares.
    module = yaml.safe_load(_module())
    versions = module["rules"][0]["versions"]
    versions[0]["formula"] = FORMULA.replace(
        '  or temporary_absence_reason == "flood damage"\n', ""
    )
    versions.append(
        {
            "effective_from": "2010-01-01",
            "effective_to": "2024-12-31",
            "formula": 'pays_housing_costs and temporary_absence_reason == "flood damage"',
        }
    )
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        SOURCE,
        corpus_citation_path=CITATION,
        test_cases=LIVE_CASES,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    assert [
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


def test_distributed_modifier_items_are_one_item_each():
    tokens = sc._string_condition_tokens(
        "because of work or study away from home, illness, or loss caused by "
        "a storm or fire"
    )
    literals = {
        "work away from home",
        "study away from home",
        "illness",
        "loss caused by a storm",
        "loss caused by fire",
    }
    words = {literal: sc._string_literal_words(literal) for literal in literals}
    for literal in literals:
        others = [words[other] for other in literals if other != literal]
        for occurrence in sc._string_literal_occurrences(tokens, literal):
            assert sc._string_literal_occurrence_is_one_item(
                tokens, occurrence, others
            ), literal
    # Without the partner literal the gap is a second item, not a shared head.
    (occurrence,) = sc._string_literal_occurrences(tokens, "work away from home")
    assert not sc._string_literal_occurrence_is_one_item(
        tokens, occurrence, [words["illness"]]
    )


def test_literal_that_spans_a_comma_is_not_one_list_item():
    # Known-bad twin: one literal covers two comma-separated items.
    formula = FORMULA.replace(
        '  temporary_absence_reason == "military service away from home"\n'
        '  or temporary_absence_reason == "hospital care"\n',
        '  temporary_absence_reason == "military service away from home hospital care"\n',
    )
    cases = [
        _case("flood", "flood damage", True),
        VACATION,
        _case("no_costs", "flood damage", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, formula=formula)
    assert finding.found == "1 condition(s) unpaired"


def test_literal_with_or_in_its_words_is_not_one_list_item():
    # Known-bad twin: an enum-style literal joins the last two items.
    source = SOURCE.replace(
        "hospital care, or flood damage", "hospital care or flood damage"
    )
    formula = FORMULA.replace(
        '  or temporary_absence_reason == "hospital care"\n'
        '  or temporary_absence_reason == "flood damage"\n',
        '  or temporary_absence_reason == "hospital_care_or_flood_damage"\n',
    )
    (finding,) = _pair_findings(
        LIVE_CASES[:1] + LIVE_CASES[2:], source=source, formula=formula
    )
    assert finding.found == "1 condition(s) unpaired"


DISTRIBUTED_SOURCE = (
    "(C) The housing costs for the dwelling if temporarily left by the "
    "household because of work or study away from home, illness, or loss "
    "caused by a storm or fire."
)
DISTRIBUTED_LITERALS = (
    "work away from home",
    "study away from home",
    "illness",
    "loss caused by a storm",
    "loss caused by fire",
)


def _choice_formula(literals) -> str:
    return (
        "pays_housing_costs\nand (\n"
        + "\n  or ".join(
            f'temporary_absence_reason == "{literal}"' for literal in literals
        )
        + "\n)"
    )


def _choice_findings(literals, listed: str, *, source: str = DISTRIBUTED_SOURCE):
    cases = [
        _case("listed", listed, True),
        VACATION,
        _case("no_costs", listed, False, pays=False),
    ]
    return _pair_findings(cases, source=source, formula=_choice_formula(literals))


def test_distributed_modifier_list_is_a_witness():
    assert not _choice_findings(DISTRIBUTED_LITERALS, "study away from home")


@pytest.mark.parametrize(
    ("literals", "listed", "source"),
    [
        # B1: an item split into a bare head and a shared tail literal.
        (
            ("work", "study", "away from home", *DISTRIBUTED_LITERALS[2:]),
            "study",
            DISTRIBUTED_SOURCE,
        ),
        # B3: "hospital care" split into two literals.
        (
            ("military service away from home", "hospital", "care", "flood damage"),
            "care",
            SOURCE,
        ),
        # A1: a shared tail claimed through a bare head literal.
        (
            ("work", "work away from home", "study", *DISTRIBUTED_LITERALS[2:]),
            "study",
            DISTRIBUTED_SOURCE,
        ),
        # A2: a shared head claimed through a bare tail literal.
        (
            (*DISTRIBUTED_LITERALS[:3], "a storm", "loss caused by fire", "fire"),
            "a storm",
            DISTRIBUTED_SOURCE,
        ),
        # A distributed "or" in "A, B or C D" (no ", or" coordinator).
        (
            ("illness", "work away from home", "study away from home"),
            "illness",
            DISTRIBUTED_SOURCE.replace(
                "work or study away from home, illness, or loss caused by a "
                "storm or fire",
                "illness, work or study away from home",
            ),
        ),
    ],
    ids=[
        "B1-split-item",
        "B3-split-item",
        "A1-bare-head",
        "A2-bare-tail",
        "no-comma-or",
    ],
)
def test_literal_that_is_part_of_a_list_item_is_not_a_witness(literals, listed, source):
    (finding,) = _choice_findings(literals, listed, source=source)
    assert finding.found == "1 condition(s) unpaired"


LIST = "military service away from home, hospital care, or flood damage"


@pytest.mark.parametrize(
    ("items", "literals", "listed"),
    [
        # E1: the first item loses its head word ("hospital care" as "care").
        (
            "hospital care, military service away from home, or flood damage",
            ("care", "military service away from home", "flood damage"),
            "care",
        ),
        # H3: "self-employment" as "employment".
        ("self-employment or training", ("employment", "training"), "training"),
        # L5: the list starts inside an item ("loss caused by flood or fire").
        ("uninsured loss caused by flood or fire", ("flood", "fire"), "fire"),
        # A quoted item.
        (
            "'military service away from home', hospital care, or flood damage",
            ("military service away from home", "hospital care", "flood damage"),
            "hospital care",
        ),
    ],
    ids=["E1-first-item-head", "H3-hyphen-head", "L5-no-causal-lead", "quoted-item"],
)
def test_list_that_does_not_start_after_a_causal_lead_is_not_a_witness(
    items, literals, listed
):
    (finding,) = _choice_findings(literals, listed, source=SOURCE.replace(LIST, items))
    assert finding.found == "1 condition(s) unpaired"


@pytest.mark.parametrize(
    "lead", ["due to", "by reason of", "on account of"], ids=lambda lead: lead
)
def test_list_after_another_causal_lead_is_a_witness(lead):
    source = SOURCE.replace("because of", lead).replace(
        "household", "household's members"
    )
    assert not _choice_findings(
        ("military service away from home", "hospital care", "flood damage"),
        "hospital care",
        source=source,
    )
