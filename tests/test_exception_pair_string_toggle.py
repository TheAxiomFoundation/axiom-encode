"""A same-period pair that toggles one String input can witness a condition.

The pair differs in exactly one String input, exactly one of the two values is
a literal that the executed formula compares the input to with ``==``, the
condition states that literal (its words, in order, close together), it does
not state the other value, and the asserted outputs differ. Every other String
toggle stays unbound. The sentences are constructed.
"""

from __future__ import annotations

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
):
    analysis = sc.analyze_complete_source_unit(
        _module(formula, source, inputs),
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


def test_formula_string_comparisons_read_only_equality_on_the_input():
    text = (
        'reason == "a b" or "c" == reason or other_reason == "d" '
        'or reason != "e" or reason.x == "f"'
    )
    assert sc._formula_string_literal_comparisons(text, "reason") == {"a b", "c"}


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


NOT_EQUAL_FORMULA = (
    'pays_housing_costs and (temporary_absence_reason == "hospital care"'
    ' or temporary_absence_reason != "vacation")'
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


def test_negation_inside_the_literal_span_is_not_a_statement():
    # Known-bad twin: "temporarily not occupied" does not state the literal
    # "temporarily occupied", although its words occur in order.
    source = "(C) The housing costs for the dwelling if the dwelling is temporarily not occupied."
    formula = (
        'pays_housing_costs and temporary_absence_reason == "temporarily occupied"'
    )
    cases = [
        _case("occupied", "temporarily occupied", True),
        _case("rented", "rented", False),
        _case("no_costs", "temporarily occupied", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, source=source, formula=formula)
    assert finding.found == "1 condition(s) unpaired"
    assert (
        sc._string_literal_source_span(
            "if the dwelling is temporarily not occupied", "temporarily occupied"
        )
        is None
    )


def test_condition_that_states_a_number_is_not_witnessed_by_a_string_toggle():
    source = SOURCE.replace("hospital care,", "hospital care at one listed hospital,")
    (finding,) = _pair_findings([*QUALIFYING, VACATION], source=source)
    assert finding.found == "1 condition(s) unpaired"


def test_stated_literal_that_blocks_under_a_change_requirement_is_not_a_witness():
    # Known-bad twin: the formula negates the stated reason, so the stated
    # literal gives the blocking output.
    formula = 'pays_housing_costs and not (temporary_absence_reason == "hospital care")'
    cases = [
        _case("hospital", "hospital care", False),
        _case("vacation", "vacation", True),
        _case("no_costs", "vacation", False, pays=False),
    ]
    (finding,) = _pair_findings(cases, formula=formula)
    assert finding.found == "1 condition(s) unpaired"
