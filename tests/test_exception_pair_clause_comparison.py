"""Pin the clause-owned comparison route of the exception-pair check.

The sources, modules and cases below are synthetic and test-made. They are
not policy text and not encoder outputs.

Two shapes are pinned:

- a pair whose cases assert different auxiliary outputs, or state an extra
  input that nothing they assert reads, binds a source condition only through
  the module's structure: the pair's rule owns the clause, and its formula
  compares the toggled input with a number the clause states;
- ``When C, E`` encoded as ``not C or E`` enables the limit E, so a pair whose
  output turns off when C becomes true meets the ``enable`` requirement.

Each must-pass case has a must-fail twin.
"""

from __future__ import annotations

import ast
import functools
import re

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

PAIR = "complete-source-unit:tests/exception-pair-missing"


def _checks(content, cases, *, citation, source):
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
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


def _atom(citation, excerpt, kind):
    return f"""          - path: versions[0].formula
            kind: {kind}
            source:
              corpus_citation_path: {citation}
              excerpt: "{excerpt}"
"""


def _parameter(citation, excerpt, name, value, dtype):
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    source: synthetic
    metadata:
      proof:
        atoms:
{_atom(citation, excerpt, "parameter")}    versions:
      - effective_from: '2026-01-01'
        formula: '{value}'
"""


def _derived(citation, excerpt, name, dtype, formula, kind="condition"):
    unit = "    unit: USD\n" if dtype == "Money" else ""
    indented = "\n".join(f"          {line}" for line in formula.splitlines())
    return f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: {dtype}
{unit}    period: Month
    source: synthetic
    metadata:
      proof:
        atoms:
{_atom(citation, excerpt, kind)}    versions:
      - effective_from: '2026-08-01'
        formula: |-
{indented}
"""


def _inputs(*declarations):
    lines = ["inputs:"]
    for name, dtype in declarations:
        lines += [
            f"  - name: {name}",
            "    entity: Household",
            f"    dtype: {dtype}",
            "    period: Month",
        ]
        if dtype == "Money":
            lines.append("    unit: USD")
    return "\n".join(lines) + "\n"


def _header(citation):
    return f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {citation}
  summary: synthetic
"""


def _case(prefix, name, inputs, outputs):
    return {
        "name": name,
        "period": "2026-08",
        "input": {f"{prefix}#input.{key}": value for key, value in inputs.items()},
        "output": {f"{prefix}#{key}": value for key, value in outputs.items()},
    }


# --- Shape 1: a stated minimum inside a list item ------------------------

NET_CITATION = "us-az/manual/des/faa5/synthetic-outlay/block-1"
NET_PREFIX = "us-az:policies/des/faa5/synthetic-outlay/block-1"
NET_LEAD = "Staff confirm the outlays before allowing the following deduction:"
NET_CLAUSE = "At least $40.01 when using the flat deduction."
NET_NOTICE = "The flat amount is shown on the notice."
NET_SOURCE = f"Outlay deduction.\n\n{NET_LEAD}\n\n\u25cf {NET_CLAUSE}\n\n{NET_NOTICE}\n"
TOGGLE = "confirmed_outlays"
FLAG = "staff_note_present"
TARGET = "flat_deduction_available"


def _net_module(target_excerpt=NET_CLAUSE, shown_excerpt=NET_NOTICE):
    return (
        _header(NET_CITATION)
        + _inputs((TOGGLE, "Money"), (FLAG, "Boolean"))
        + "rules:\n"
        + _parameter(NET_CITATION, NET_CLAUSE, "flat_minimum", 40.01, "Money")
        + _parameter(NET_CITATION, NET_CLAUSE, "flat_amount", 150, "Money")
        + _derived(
            NET_CITATION,
            target_excerpt,
            TARGET,
            "Money",
            f"if {TOGGLE} >= flat_minimum: flat_amount\nelse: 0",
        )
        + _derived(
            NET_CITATION,
            shown_excerpt,
            "flat_amount_shown",
            "Money",
            "flat_amount",
            kind="formula",
        )
        + _derived(
            NET_CITATION, NET_CLAUSE, "staff_note_kept", "Judgment", FLAG, "formula"
        )
    )


def _net(name, inputs, outputs):
    return _case(NET_PREFIX, name, inputs, outputs)


SIDE_CASES = [
    _net("noted", {FLAG: True}, {"staff_note_kept": "holds"}),
    _net("not_noted", {FLAG: False}, {"staff_note_kept": "not_holds"}),
]
NET_CASES = [
    # One-sided output and one-sided input: nothing both cases assert reads
    # the extra input, and the extra output is asserted by one case only.
    _net(
        "at_minimum",
        {TOGGLE: 40.01, FLAG: True},
        {TARGET: 150, "flat_amount_shown": 150},
    ),
    _net("below_minimum", {TOGGLE: 40}, {TARGET: 0}),
    *SIDE_CASES,
]


def _net_checks(cases, module=None):
    return _checks(
        _net_module() if module is None else module,
        cases,
        citation=NET_CITATION,
        source=NET_SOURCE,
    )


def test_minimum_pair_binds_through_the_clause_comparison():
    assert PAIR not in _net_checks(NET_CASES)


def test_minimum_pair_needs_the_new_route(monkeypatch):
    """Mutant proof: without the route, the main refusal returns."""

    monkeypatch.setattr(sc, "_clause_comparison_witness", lambda *a, **k: False)
    assert PAIR in _net_checks(NET_CASES)


def test_minimum_pair_with_one_side_dropped_is_refused():
    assert PAIR in _net_checks([c for c in NET_CASES if c["name"] != "below_minimum"])


def test_pair_toggling_an_unread_input_is_refused():
    cases = [
        _net("flag_on", {TOGGLE: 40.01, FLAG: True}, {TARGET: 150}),
        _net("flag_off", {TOGGLE: 40.01, FLAG: False}, {TARGET: 150}),
        *SIDE_CASES,
    ]
    assert PAIR in _net_checks(cases)


def test_pair_with_equal_target_values_is_refused():
    cases = [
        _net("above", {TOGGLE: 41}, {TARGET: 150}),
        _net("at_minimum", {TOGGLE: 40.01}, {TARGET: 150}),
        *SIDE_CASES,
    ]
    assert PAIR in _net_checks(cases)


def test_pair_with_a_disagreeing_side_output_is_refused():
    cases = [
        # The side output does not read the toggled input, yet it changes.
        _net(
            "at_minimum",
            {TOGGLE: 40.01, FLAG: True},
            {TARGET: 150, "staff_note_kept": "holds"},
        ),
        _net(
            "below_minimum",
            {TOGGLE: 40, FLAG: True},
            {TARGET: 0, "staff_note_kept": "not_holds"},
        ),
        *SIDE_CASES,
    ]
    assert PAIR in _net_checks(cases)


def test_one_sided_input_read_by_a_shared_output_is_refused():
    cases = [
        _net(
            "at_minimum",
            {TOGGLE: 40.01, FLAG: True},
            {TARGET: 150, "staff_note_kept": "holds"},
        ),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 0, "staff_note_kept": "holds"}),
        *SIDE_CASES,
    ]
    assert PAIR in _net_checks(cases)


def _net_rule(formula):
    return _net_module().replace(
        f"if {TOGGLE} >= flat_minimum: flat_amount\n          else: 0", formula
    )


def test_inverted_minimum_rule_is_refused():
    """The comparison holds below the stated minimum: polarity is wrong."""

    module = _net_rule(f"if {TOGGLE} < flat_minimum: flat_amount\n          else: 0")
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 0}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 150}),
        *SIDE_CASES,
    ]
    assert PAIR in _net_checks(cases, module=module)


def test_rule_comparing_with_another_stated_number_is_refused():
    """The threshold is the effect amount, not the stated minimum."""

    module = _net_rule(f"if {TOGGLE} >= flat_amount: flat_amount\n          else: 0")
    cases = [
        _net("at_amount", {TOGGLE: 150, FLAG: True}, {TARGET: 150}),
        _net("below_amount", {TOGGLE: 149}, {TARGET: 0}),
        *SIDE_CASES,
    ]
    assert PAIR in _net_checks(cases, module=module)


def test_pair_on_one_side_of_the_minimum_is_refused():
    cases = [
        _net("well_above", {TOGGLE: 500, FLAG: True}, {TARGET: 150}),
        _net("at_minimum", {TOGGLE: 40.01}, {TARGET: 150}),
        *SIDE_CASES,
    ]
    assert PAIR in _net_checks(cases)


def test_one_sided_input_from_another_module_is_refused():
    other = "us-az:policies/des/faa5/synthetic-other/block-1#input.staff_note_present"
    at_minimum = _net("at_minimum", {TOGGLE: 40.01}, {TARGET: 150})
    at_minimum["input"][other] = True
    cases = [at_minimum, _net("below_minimum", {TOGGLE: 40}, {TARGET: 0})]
    assert PAIR in _net_checks([*cases, *SIDE_CASES])


def test_relaxed_pair_does_not_bind_through_the_name_route():
    """The toggled input's name repeats the condition words, but the rule does
    not own the clause: a relaxed pair may bind only through the clause route.
    """

    module = _net_module(target_excerpt=NET_LEAD).replace(
        TOGGLE, "flat_deduction_use_total"
    )
    cases = [
        {
            **case,
            "input": {
                key.replace(TOGGLE, "flat_deduction_use_total"): value
                for key, value in case["input"].items()
            },
        }
        for case in NET_CASES
    ]
    assert PAIR in _net_checks(cases, module=module)


def test_unjoined_value_rule_citing_the_clause_is_refused():
    """Another amount cites the same clause but never reads the pair's rule:
    the clause's effect may sit where the condition does not gate it."""

    module = _net_module(shown_excerpt=NET_CLAUSE)
    assert PAIR in _net_checks(NET_CASES, module=module)


def _net_variant_checks(clause, formula, cases, *, minimum=40.01):
    module = _net_rule(formula).replace(NET_CLAUSE, clause)
    module = module.replace("formula: '40.01'", f"formula: '{minimum}'")
    return _checks(
        module,
        [*cases, *SIDE_CASES],
        citation=NET_CITATION,
        source=NET_SOURCE.replace(NET_CLAUSE, clause),
    )


def test_negated_bound_states_no_bound():
    """ "Not over $145" keeps the low side; a rule that pays above it is wrong."""

    clause = "Not over $145 when using the flat deduction."
    formula = f"if {TOGGLE} > flat_minimum: flat_amount\n          else: 0"
    cases = [
        _net("above", {TOGGLE: 146, FLAG: True}, {TARGET: 150}),
        _net("at_bound", {TOGGLE: 145}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(clause, formula, cases, minimum=145)


def test_effect_amount_is_not_a_condition_bound():
    """ "Up to $150" bounds the amount the rule returns, not the outlays."""

    clause = "Up to $150 when the outlays are confirmed by staff."
    formula = f"if {TOGGLE} <= flat_amount: flat_amount\n          else: 0"
    cases = [
        _net("at_amount", {TOGGLE: 150, FLAG: True}, {TARGET: 150}),
        _net("above_amount", {TOGGLE: 151}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(clause, formula, cases)


def test_exception_side_without_the_effect_is_refused():
    """The comparison is right, but the amount is paid below the minimum."""

    formula = f"if {TOGGLE} >= flat_minimum: 0\n          else: flat_amount"
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 0}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 150}),
    ]
    assert PAIR in _net_variant_checks(NET_CLAUSE, formula, cases)


def test_plain_number_does_not_bound_a_money_input():
    clause = "At least 40.01 sites when using the flat deduction."
    formula = f"if {TOGGLE} >= flat_minimum: flat_amount\n          else: 0"
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 150}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(clause, formula, cases)


def test_unjoined_value_rule_citing_part_of_the_clause_is_refused():
    module = _net_module(shown_excerpt="At least $40.01")
    assert PAIR in _net_checks(NET_CASES, module=module)


def test_exclusion_clause_does_not_bind_a_paying_rule():
    """An "excluded" range that the rule pays inside is the inverted rule."""

    clause = "Outlays of more than $145 are excluded when using the flat deduction."
    formula = f"if {TOGGLE} > flat_minimum: flat_amount\n          else: 0"
    cases = [
        _net("above", {TOGGLE: 146, FLAG: True}, {TARGET: 150}),
        _net("at_bound", {TOGGLE: 145}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(clause, formula, cases, minimum=145)


@pytest.mark.parametrize(
    "formula",
    [
        # A dead branch on the stated minimum hides the real threshold.
        f"if {TOGGLE} >= flat_amount: flat_amount\n"
        f"          elif {TOGGLE} >= flat_minimum: 0\n"
        "          else: 0",
        # A second comparison on the same input also changes in the pair.
        f"if {TOGGLE} >= flat_minimum and {TOGGLE} >= flat_amount: flat_amount\n"
        "          else: 0",
    ],
)
def test_second_selector_comparison_that_decides_the_pair_is_refused(formula):
    cases = [
        _net("far_above", {TOGGLE: 500, FLAG: True}, {TARGET: 150}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(NET_CLAUSE, formula, cases)


def _far_cases(far_target, **far_outputs):
    return [
        _net("far_above", {TOGGLE: 500}, {TARGET: far_target, **far_outputs}),
        _net(
            "below_minimum", {TOGGLE: 40}, {TARGET: 0, **dict.fromkeys(far_outputs, 0)}
        ),
    ]


def test_arithmetic_on_the_selector_that_moves_the_threshold_is_refused():
    """Nothing is paid until 450: the stated minimum does not decide it."""

    formula = (
        f"if {TOGGLE} >= flat_minimum: min(flat_amount, max(0, {TOGGLE} - 450))\n"
        "          else: 0"
    )
    assert PAIR in _net_variant_checks(NET_CLAUSE, formula, _far_cases(50))


def test_local_rule_that_also_reads_the_selector_is_refused():
    formula = (
        f"if {TOGGLE} >= flat_minimum and outlay_gate > 0: flat_amount\n"
        "          else: 0"
    )
    gate = _derived(
        NET_CITATION, NET_NOTICE, "outlay_gate", "Money", f"max(0, {TOGGLE} - 450)"
    )
    module = _net_rule(formula) + gate
    cases = _far_cases(150, outlay_gate=50)
    cases[1]["output"][f"{NET_PREFIX}#outlay_gate"] = 0
    assert PAIR in _net_checks([*cases, *SIDE_CASES], module=module)


def test_derived_selector_with_its_own_threshold_is_refused():
    formula = "if counted_outlays >= flat_minimum: flat_amount\n          else: 0"
    counted = _derived(
        NET_CITATION,
        NET_NOTICE,
        "counted_outlays",
        "Money",
        f"if {TOGGLE} >= 450: {TOGGLE}\nelse: 0",
    )
    module = _net_rule(formula) + counted
    cases = _far_cases(150, counted_outlays=500)
    cases[1]["output"][f"{NET_PREFIX}#counted_outlays"] = 0
    assert PAIR in _net_checks([*cases, *SIDE_CASES], module=module)


def test_unstated_upper_cap_on_the_selector_is_refused():
    formula = (
        f"if {TOGGLE} >= flat_minimum and {TOGGLE} < 450: flat_amount\n"
        "          else: 0"
    )
    cases = [
        _net("at_minimum", {TOGGLE: 40.01}, {TARGET: 150}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(NET_CLAUSE, formula, cases)


def _low_far_cases(**extra_outputs):
    return [
        _net("well_below", {TOGGLE: 10}, {TARGET: 0, **extra_outputs}),
        _net("far_above", {TOGGLE: 500}, {TARGET: 150}),
    ]


def test_far_pair_with_a_lower_helper_threshold_is_refused():
    """10 also fails a helper gate at 20, so the pair does not isolate the
    stated minimum: it is neither a near pair nor a sole comparison read."""

    formula = (
        f"if {TOGGLE} >= flat_minimum and outlay_gate > 0: flat_amount\n"
        "          else: 0"
    )
    gate = _derived(
        NET_CITATION, NET_NOTICE, "outlay_gate", "Money", f"max(0, {TOGGLE} - 20)"
    )
    cases = _low_far_cases(outlay_gate=0)
    cases[1]["output"][f"{NET_PREFIX}#outlay_gate"] = 480
    assert PAIR in _net_checks([*cases, *SIDE_CASES], module=_net_rule(formula) + gate)


def test_far_pair_with_selector_arithmetic_is_refused():
    formula = (
        f"if {TOGGLE} >= flat_minimum: "
        f"flat_amount * min(1, max(0, {TOGGLE} - 20))\n"
        "          else: 0"
    )
    assert PAIR in _net_variant_checks(NET_CLAUSE, formula, _low_far_cases())


def test_far_pair_binds_when_the_selector_is_read_only_in_its_comparison():
    formula = f"if {TOGGLE} >= flat_minimum: flat_amount\n          else: 0"
    assert PAIR not in _net_variant_checks(NET_CLAUSE, formula, _low_far_cases())


def test_pair_two_steps_apart_is_not_a_near_pair():
    """40.00 and 40.02 straddle a helper gate at exactly the minimum."""

    formula = (
        f"if {TOGGLE} >= flat_minimum and outlay_gate > 0: flat_amount\n"
        "          else: 0"
    )
    gate = _derived(
        NET_CITATION,
        NET_NOTICE,
        "outlay_gate",
        "Money",
        f"max(0, {TOGGLE} - flat_minimum)",
    )
    cases = [
        _net("two_cents_above", {TOGGLE: 40.02}, {TARGET: 150, "outlay_gate": 0.01}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 0, "outlay_gate": 0}),
    ]
    assert PAIR in _net_checks([*cases, *SIDE_CASES], module=_net_rule(formula) + gate)


def test_selector_read_beyond_the_parsed_expressions_is_refused():
    """The expression scan is capped; a read past the cap still counts."""

    padding = "".join("          elif flat_amount < 1: 0\n" for _ in range(130))
    formula = (
        "if flat_amount < 1: 0\n"
        + padding
        + f"          elif {TOGGLE} >= flat_minimum: "
        f"flat_amount * min(1, max(0, {TOGGLE} - 450))\n"
        "          else: 0"
    )
    # The far case asserts what the capped scan reads (150), not the full
    # formula's 50: the scan is what the route must not trust.
    cases = [
        _net("far_above", {TOGGLE: 500}, {TARGET: 150}),
        _net("well_below", {TOGGLE: 10}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(NET_CLAUSE, formula, cases)


@pytest.mark.parametrize(
    ("clause", "formula", "inside", "outside", "minimum"),
    [
        (
            "Outlays under $40.01 are disregarded when using the flat deduction.",
            f"if {TOGGLE} < flat_minimum: flat_amount\n          else: 0",
            40,
            40.01,
            40.01,
        ),
        (
            "If outlays are less than $40.01, no flat deduction is allowed.",
            f"if {TOGGLE} < flat_minimum: flat_amount\n          else: 0",
            40,
            40.01,
            40.01,
        ),
        (
            "Outlays of more than $145 are not deductible when using the flat "
            "deduction.",
            f"if {TOGGLE} > flat_minimum: flat_amount\n          else: 0",
            145.01,
            145,
            145,
        ),
    ],
)
def test_negative_effect_clause_does_not_bind_a_paying_rule(
    clause, formula, inside, outside, minimum
):
    """The stated side is the blocked side: a rule that pays there is wrong."""

    cases = [
        _net("inside", {TOGGLE: inside, FLAG: True}, {TARGET: 150}),
        _net("outside", {TOGGLE: outside}, {TARGET: 0}),
    ]
    assert PAIR in _net_variant_checks(clause, formula, cases, minimum=minimum)


@pytest.mark.parametrize(
    "clause",
    [
        # The negative effect lies outside the excerpt the rule cites.
        "The flat deduction is disallowed if outlays are less than $40.01.",
        "No flat deduction is allowed when outlays are less than $40.01.",
        "The flat deduction is withheld if outlays are less than $40.01.",
        "The agency shall disregard the flat deduction if outlays are less "
        "than $40.01.",
        "The agency excludes the flat deduction if outlays are less than $40.01.",
    ],
)
def test_negative_effect_anywhere_in_the_clause_is_refused(clause):
    condition = (
        clause[clause.index(" if ") + 1 :]
        if " if " in clause
        else (clause[clause.index(" when ") + 1 :])
    )
    formula = f"if {TOGGLE} < flat_minimum: flat_amount\n          else: 0"
    module = _net_rule(formula).replace(NET_CLAUSE, condition)
    cases = [
        _net("below", {TOGGLE: 40, FLAG: True}, {TARGET: 150}),
        _net("at_minimum", {TOGGLE: 40.01}, {TARGET: 0}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


LEAF = "When outlays are at least $40.01."


def _parent_checks(parent):
    source = f"Outlay deduction.\n\n(a) {parent}\n\n(1) {LEAF}\n\n(2) {NET_NOTICE}\n"
    module = _net_module().replace(NET_CLAUSE, LEAF)
    return _checks(module, NET_CASES, citation=NET_CITATION, source=source)


def test_lettered_leaf_under_a_positive_parent_binds():
    assert PAIR not in _parent_checks("The flat deduction is allowed in this case:")


@pytest.mark.parametrize(
    "parent",
    [
        "The flat deduction is not allowed in this case:",
        "The flat deduction is allowed in this case, unless the household is a "
        "student household:",
    ],
)
def test_lettered_leaf_under_a_negative_parent_is_refused(parent):
    """The parent states the effect: a rule that pays in the leaf is wrong."""

    assert PAIR in _parent_checks(parent)


NEG = "The flat deduction is not allowed in this case"
POS = "The flat deduction is allowed in this case"
LAYOUTS = {
    "single_newline_second_item": "Outlay deduction.\n(a) {lead}:\n(1) {notice}\n(2) {leaf}\n",
    "grandparent": (
        "Outlay deduction.\n\n(a) {lead}:\n\n(1) For a household with these "
        "features:\n\n(A) {leaf}\n"
    ),
    "em_dash": "Outlay deduction.\n\n(a) {lead}\u2014\n\n(1) {leaf}\n",
    "run_in": "Outlay deduction.\n\n(a) {lead}: (1) {notice} (2) {leaf}\n",
    "wrapped_lead_in": (
        "Outlay deduction.\n(a) {lead_wrapped}:\n(1) {notice}\n(2) {leaf}\n"
    ),
    "wrapped_item": (
        "Outlay deduction.\n(a) {lead}:\n(1) The flat amount is shown\n"
        "on the notice.\n(2) {leaf}\n"
    ),
    "prose_between_items": (
        "Outlay deduction.\n(a) {lead}:\n(1) {notice}\nStaff keep a copy.\n(2) {leaf}\n"
    ),
    "run_in_with_abbreviation": (
        "Outlay deduction.\n\n(a) {lead} under 7 U.S.C. 2014: (1) {notice} (2) {leaf}\n"
    ),
    "first_item_unmarked_lead_in": "Outlay deduction.\n{lead}:\n(1) {leaf}\n(2) {notice}\n",
    "wrapped_first_item_unmarked_lead_in": (
        "Outlay deduction.\n{lead_wrapped}:\n(1) {leaf}\n(2) {notice}\n"
    ),
    "number_dot_markers": "Outlay deduction.\n{lead}:\n1. {notice}\n2. {leaf}\n",
    "dash_markers": "Outlay deduction.\n{lead}:\n- {notice}\n- {leaf}\n",
    "hyphen_lead_in": "Outlay deduction.\n\n(a) {lead} -\n\n(1) {leaf}\n",
    "colon_in_quotes": 'Outlay deduction.\n\n(a) "{lead}:"\n\n(1) {leaf}\n',
    "bold_colon": "Outlay deduction.\n\n(a) **{lead}:**\n\n(1) {leaf}\n",
    "footnote_after_colon": "Outlay deduction.\n\n(a) {lead}:[1]\n\n(1) {leaf}\n",
    "closing_tag_after_colon": (
        "Outlay deduction.\n\n(a) <strong>{lead}:</strong>\n\n(1) {leaf}\n"
    ),
    "superscript_after_colon": "Outlay deduction.\n\n(a) {lead}:\u00b9\n\n(1) {leaf}\n",
    "full_width_colon": "Outlay deduction.\n\n(a) {lead}\uff1a\n\n(1) {leaf}\n",
    "run_in_with_en_dash": (
        "Outlay deduction.\n\n(a) {lead}: (1) Notices of Jan. 1\u2013Mar. 31. "
        "(2) {leaf}\n"
    ),
}


def _layout_checks(layout, lead):
    source = LAYOUTS[layout].format(
        lead=lead,
        lead_wrapped=lead.replace(" in this", "\nin this"),
        notice=NET_NOTICE,
        leaf=LEAF,
    )
    module = _net_module().replace(NET_CLAUSE, LEAF)
    return _checks(module, NET_CASES, citation=NET_CITATION, source=source)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_negative_lead_in_is_read_in_every_list_layout(layout):
    assert PAIR in _layout_checks(layout, NEG)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_positive_lead_in_binds_in_every_list_layout(layout):
    assert PAIR not in _layout_checks(layout, POS)


@pytest.mark.parametrize(
    "lead",
    [
        "The agency shall disregard the flat deduction in this case",
        "The agency denies the flat deduction in this case",
        "The agency can disregard the flat deduction in this case",
        "The agency shall also disregard the flat deduction in this case",
        "The agency shall count income and disregard the flat deduction in this case",
        "Beginning October 1, 2025, disregard the flat deduction in this case",
        "The resource limit is $3,000. Disregard the flat deduction in this case",
        "Effective October 1, 2025 disregard the flat deduction in this case",
    ],
)
def test_active_voice_negative_lead_in_is_refused(lead):
    assert PAIR in _layout_checks("single_newline_second_item", lead)


def test_disregard_as_a_noun_is_not_a_negative_effect():
    lead = "The flat deduction, minus the $35 disregard, is allowed in this case"
    assert PAIR not in _layout_checks("single_newline_second_item", lead)


@pytest.mark.parametrize(
    "lead",
    [
        "The flat deduction is disal-\nlowed in this case:",
        "The flat deduction is ex-\ncluded in this case:",
    ],
)
def test_hyphenated_line_break_does_not_hide_a_negative_lead_in(lead):
    source = f"Outlay deduction.\n\n(a) {lead}\n\n(1) {LEAF}\n"
    module = _net_module().replace(NET_CLAUSE, LEAF)
    assert PAIR in _checks(module, NET_CASES, citation=NET_CITATION, source=source)


def test_rule_that_does_not_own_the_clause_is_refused():
    module = _net_module(target_excerpt=NET_LEAD)
    assert PAIR in _net_checks(NET_CASES, module=module)


# --- Shape 2: "When C, E" encoded as "not C or E" ------------------------

LIMIT_CITATION = "us-az/manual/des/faa5/synthetic-sites/block-1"
LIMIT_PREFIX = "us-az:policies/des/faa5/synthetic-sites/block-1"
SITES = "sites_with_listed_charges"
GRANTS = "allowance_count"
OTHER = "charges_reviewed"
OTHER_COUNT = "rooms_rented"


def _limit_source(clause):
    return f"Allowance limits.\n\nNOTE {clause}\n"


def _limit_module(clause, *, site_mark, grant_limit, guard=SITES, formula=None):
    return (
        _header(LIMIT_CITATION)
        + _inputs(
            (SITES, "Count"),
            (GRANTS, "Count"),
            (OTHER_COUNT, "Count"),
            (OTHER, "Boolean"),
        )
        + "rules:\n"
        + _parameter(LIMIT_CITATION, clause, "site_mark", site_mark, "Count")
        + _parameter(LIMIT_CITATION, clause, "grant_limit", grant_limit, "Count")
        + _derived(
            LIMIT_CITATION,
            clause,
            "allowance_request_within_limit",
            "Judgment",
            formula or f"{guard} <= site_mark\nor {GRANTS} <= grant_limit",
        )
    )


def _limit(name, sites, grants, holds, **extra):
    inputs = {SITES: sites, GRANTS: grants, **extra}
    return _case(
        LIMIT_PREFIX,
        name,
        inputs,
        {"allowance_request_within_limit": "holds" if holds else "not_holds"},
    )


DISTINCT = (
    "When charges are listed for more than two sites in the same month, "
    "at most one allowance is allowed."
)
SAME_NUMBER = (
    "When charges are listed for more than one site in the same month, "
    "only one allowance is allowed."
)


def _limit_cases(threshold):
    return [
        _limit("at_mark", threshold, 2, True),
        _limit("past_mark", threshold + 1, 2, False),
        _limit("past_mark_one_grant", threshold + 1, 1, True),
    ]


@pytest.mark.parametrize(("clause", "threshold"), [(DISTINCT, 2), (SAME_NUMBER, 1)])
def test_implication_pair_meets_the_enable_requirement(clause, threshold):
    module = _limit_module(clause, site_mark=threshold, grant_limit=1)
    assert PAIR not in _checks(
        module,
        _limit_cases(threshold),
        citation=LIMIT_CITATION,
        source=_limit_source(clause),
    )


@pytest.mark.parametrize(("clause", "threshold"), [(DISTINCT, 2), (SAME_NUMBER, 1)])
def test_implication_pair_needs_the_new_route(monkeypatch, clause, threshold):
    monkeypatch.setattr(sc, "_clause_implication_enables", lambda *a, **k: False)
    module = _limit_module(clause, site_mark=threshold, grant_limit=1)
    assert PAIR in _checks(
        module,
        _limit_cases(threshold),
        citation=LIMIT_CITATION,
        source=_limit_source(clause),
    )


@pytest.mark.parametrize(("clause", "threshold"), [(DISTINCT, 2), (SAME_NUMBER, 1)])
def test_implication_limit_toggle_alone_does_not_cover_the_condition(clause, threshold):
    """Only the limit input is toggled; the site condition has no pair."""

    module = _limit_module(clause, site_mark=threshold, grant_limit=1)
    cases = [
        _limit("past_mark", threshold + 1, 2, False),
        _limit("past_mark_one_grant", threshold + 1, 1, True),
    ]
    assert PAIR in _checks(
        module, cases, citation=LIMIT_CITATION, source=_limit_source(clause)
    )


def test_implication_pair_toggling_an_unread_input_is_refused():
    module = _limit_module(DISTINCT, site_mark=2, grant_limit=1)
    cases = [
        _limit("reviewed", 3, 2, False, **{OTHER: True}),
        _limit("not_reviewed", 3, 2, False, **{OTHER: False}),
        _limit("past_mark_one_grant", 3, 1, True, **{OTHER: True}),
    ]
    assert PAIR in _checks(
        module, cases, citation=LIMIT_CITATION, source=_limit_source(DISTINCT)
    )


def test_implication_with_the_limit_inside_the_condition_is_refused():
    """``eligible when sites > 2 and requests <= 1`` written as ``not C or E``
    is a wrong rule: the limit's number lies in the condition, not the effect."""

    clause = (
        "A household is allowed the allowance when charges are listed for more "
        "than two sites and at most one allowance is requested."
    )
    module = _limit_module(clause, site_mark=2, grant_limit=1)
    assert PAIR in _checks(
        module,
        _limit_cases(2),
        citation=LIMIT_CITATION,
        source=_limit_source(clause),
    )


@pytest.mark.parametrize(
    "formula",
    [
        # The condition and limit variables are swapped.
        f"{GRANTS} <= site_mark\nor {SITES} <= grant_limit",
        # The limit holds in the wrong direction.
        f"{SITES} <= site_mark\nor {GRANTS} >= grant_limit",
        # The limit reads a count the clause does not name.
        f"{SITES} <= site_mark\nor {OTHER_COUNT} <= grant_limit",
        # A third, unstated disjunct.
        f"{SITES} <= site_mark\nor {GRANTS} <= grant_limit\nor {OTHER}",
    ],
)
def test_wrong_implication_rules_are_refused(formula):
    module = _limit_module(DISTINCT, site_mark=2, grant_limit=1, formula=formula)
    cases = [
        _limit("at_mark", 2, 2, True, **{OTHER: False, OTHER_COUNT: 2}),
        _limit("past_mark", 3, 2, False, **{OTHER: False, OTHER_COUNT: 2}),
        _limit("past_mark_one_grant", 3, 1, True, **{OTHER: False, OTHER_COUNT: 1}),
        _limit("at_mark_three_grants", 2, 3, True, **{OTHER: False, OTHER_COUNT: 3}),
        _limit("past_mark_no_grant", 3, 0, True, **{OTHER: False, OTHER_COUNT: 0}),
    ]
    assert PAIR in _checks(
        module, cases, citation=LIMIT_CITATION, source=_limit_source(DISTINCT)
    )


def test_negative_effect_clause_does_not_reach_the_implication_route():
    clause = (
        "When charges are listed for more than two sites in the same month, "
        "the household is eligible, but allowances over one are disregarded."
    )
    formula = f"{SITES} <= site_mark\nor {GRANTS} > grant_limit"
    module = _limit_module(clause, site_mark=2, grant_limit=1, formula=formula)
    cases = [
        _limit("at_mark", 2, 1, True),
        _limit("past_mark", 3, 1, False),
        _limit("past_mark_two_grants", 3, 2, True),
    ]
    assert PAIR in _checks(
        module, cases, citation=LIMIT_CITATION, source=_limit_source(clause)
    )


@pytest.mark.parametrize(
    "phrase",
    ["equal or exceed", "are equal to or greater than", "are at or above"],
)
def test_inclusive_joined_phrase_does_not_bind_a_strict_rule(phrase):
    """The source keeps the stated number on the exception side."""

    clause = f"Outlays that {phrase} $40.01 when using the flat deduction."
    module = _net_rule(
        f"if {TOGGLE} > flat_minimum: flat_amount\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 0}),
        _net("above_minimum", {TOGGLE: 40.02}, {TARGET: 150}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


def test_rule_that_returns_the_selector_does_not_bind_a_cap_phrase():
    """ "Up to $40.01" may cap the amount: a cliff on the amount is not proven."""

    clause = "Outlays up to $40.01 when using the flat deduction."
    module = _net_rule(
        f"if {TOGGLE} <= flat_minimum: {TOGGLE}\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 40.01}),
        _net("above_minimum", {TOGGLE: 40.02}, {TARGET: 0}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


def test_frequency_or_more_is_not_a_stated_bound():
    clause = (
        "Outlays of $40.01 billed monthly or more often when using the flat deduction."
    )
    module = _net_rule(
        f"if {TOGGLE} >= flat_minimum: flat_amount\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 150}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 0}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


@pytest.mark.parametrize(
    ("clause", "returned", "paid"),
    [
        (
            "Outlays up to $40.01 when using the flat deduction.",
            f"max({TOGGLE}, 0)",
            40.01,
        ),
        (
            "Up to $40.01 of outlays at half rate when using the flat deduction.",
            f"{TOGGLE} * 0.5",
            20.005,
        ),
    ],
)
def test_computed_selector_under_a_cap_phrase_is_refused(clause, returned, paid):
    module = _net_rule(
        f"if {TOGGLE} <= flat_minimum: {returned}\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: paid}),
        _net("above_minimum", {TOGGLE: 40.02}, {TARGET: 0}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


def test_computed_selector_under_a_portion_phrase_is_refused():
    clause = (
        "That portion of outlays in excess of $40.01 when using the flat deduction."
    )
    module = _net_rule(
        f"if {TOGGLE} > flat_minimum: {TOGGLE} - 10\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    cases = [
        _net("above_minimum", {TOGGLE: 40.02, FLAG: True}, {TARGET: 30.02}),
        _net("at_minimum", {TOGGLE: 40.01}, {TARGET: 0}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


def test_helper_rule_that_carries_the_selector_is_refused_under_a_cap():
    clause = "Outlays up to $40.01 are allowed when using the flat deduction."
    module = _net_rule(
        f"if {TOGGLE} <= flat_minimum: counted_outlays\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    module = module.replace(
        "rules:\n",
        "rules:\n"
        + _derived(
            NET_CITATION, clause, "counted_outlays", "Money", TOGGLE, kind="formula"
        ),
        1,
    )
    cases = [
        _net(
            "at_minimum",
            {TOGGLE: 40.01, FLAG: True},
            {TARGET: 40.01, "counted_outlays": 40.01},
        ),
        _net("above_minimum", {TOGGLE: 40.02}, {TARGET: 0, "counted_outlays": 40.02}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


@pytest.mark.parametrize(
    "clause",
    [
        "At least $40.01 if the household is elderly.",
        "At least $40.01 when the outlays are verified by staff.",
    ],
)
def test_condition_region_with_a_new_predicate_is_refused(clause):
    """The pair isolates the amount, not the predicate the region adds."""

    module = _net_module().replace(NET_CLAUSE, clause)
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, NET_CASES, citation=NET_CITATION, source=source)


def test_new_predicate_in_the_rule_name_is_refused():
    """A name the encoder chose is not something the rule reads."""

    clause = "At least $40.01 if the household is elderly."
    renamed = "elderly_household_deduction"
    module = _net_module().replace(NET_CLAUSE, clause).replace(TARGET, renamed)
    cases = [
        {
            **case,
            "output": {
                key.replace(f"#{TARGET}", f"#{renamed}"): value
                for key, value in case["output"].items()
            },
        }
        for case in NET_CASES
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


def test_new_predicate_in_a_helper_rule_name_is_refused():
    clause = "At least $40.01 if the household is elderly."
    helper = "elderly_household_amount"
    module = _net_rule(
        f"if {TOGGLE} >= flat_minimum: {helper}\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    module = module.replace(
        "rules:\n",
        "rules:\n"
        + _derived(
            NET_CITATION, clause, helper, "Money", "flat_amount", kind="formula"
        ),
        1,
    )
    cases = [
        _net("at_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 150, helper: 150}),
        _net("below_minimum", {TOGGLE: 40}, {TARGET: 0, helper: 150}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


@pytest.mark.parametrize(
    "clause",
    [
        "At least $40.01 when using the flat deduction if the household is elderly.",
        "At least $40.01 when using the flat deduction, if the household is elderly.",
        "At least $40.01 when using the flat deduction for an elderly household.",
    ],
)
def test_predicate_after_the_method_phrase_is_refused(clause):
    renamed = "flat_deduction_elderly_household"
    module = _net_module().replace(NET_CLAUSE, clause).replace(TARGET, renamed)
    cases = [
        {
            **case,
            "output": {
                key.replace(f"#{TARGET}", f"#{renamed}"): value
                for key, value in case["output"].items()
            },
        }
        for case in NET_CASES
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


@pytest.mark.parametrize(
    "clause",
    [
        "If outlays are at least $40.01 and the household is elderly, the flat "
        "deduction applies.",
        "When the household is elderly and outlays are at least $40.01.",
        "For an elderly household, at least $40.01 when using the flat deduction.",
        "At least $40.01, for elderly households, when using the flat deduction.",
    ],
)
def test_status_predicate_the_rule_does_not_read_is_refused(clause):
    module = _net_module().replace(NET_CLAUSE, clause)
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, NET_CASES, citation=NET_CITATION, source=source)


def test_status_predicate_in_the_list_lead_in_is_refused():
    lead = "Staff confirm the outlays of elderly households before allowing:"
    module = _net_module().replace(NET_LEAD, lead)
    source = NET_SOURCE.replace(NET_LEAD, lead)
    assert PAIR in _checks(module, NET_CASES, citation=NET_CITATION, source=source)


@pytest.mark.parametrize(
    "source",
    [
        "Outlay deduction.\n(a) The flat deduction is allowed for an elderly\n"
        "household in this case:\n(1) {notice}\n(2) {leaf}\n",
        "Outlay deduction.\nFor an elderly household, the flat\n"
        "deduction is allowed in this case:\n(1) {leaf}\n",
        "Outlay deduction.\n\n(a) The flat deduction is allowed in this case:\n\n"
        "(1) For an elderly\nhousehold with these features:\n\n(A) {leaf}\n",
        "Outlay deduction.\n(a) The flat deduction is allowed for a dis-\n"
        "abled household in this case:\n(1) {leaf}\n",
        "Outlay deduction.\n\n(a) For an elderly household under Part 2, Sec. A "
        "of this manual, the flat deduction is allowed in this case:\n\n(1) {leaf}\n",
        "Outlay deduction.\n\n(a) For an elderly household as defined in 7 U.S.C.\n"
        "2012(j), the flat deduction is allowed in this case:\n\n(1) {leaf}\n",
        "Outlay deduction.\n\n(a) For an elderly household as defined in Sec.\n"
        "273.1, the flat deduction is allowed in this case:\n\n(1) {leaf}\n",
        "Outlay deduction.\n(a) For an elderly household described in paragraph\n"
        "(c) of this section and living in the State, the flat\n"
        "deduction is allowed in this case:\n(1) {notice}\n(2) {leaf}\n",
        "Outlay deduction.\n(a) For an elderly household described in\n"
        "Sec. 273.1 and living in the State, the flat deduction\n"
        "is allowed in this case:\n(1) {notice}\n(2) {leaf}\n",
        "Outlay deduction.\n\n(a) For an elderly household as defined in Ariz. "
        "Admin. Code R6-14-101, the flat deduction is allowed in this case:\n\n"
        "(1) {leaf}\n",
    ],
)
def test_status_in_a_wrapped_list_lead_in_is_refused(source):
    module = _net_module().replace(NET_CLAUSE, LEAF)
    text = source.format(notice=NET_NOTICE, leaf=LEAF)
    assert PAIR in _checks(module, NET_CASES, citation=NET_CITATION, source=text)


@pytest.mark.parametrize(
    "clause",
    [
        "If outlays exceed $40 and income is less than $1,000, the flat deduction "
        "is allowed.",
        "If outlays exceed $40 and the household has 4 or more members, the flat "
        "deduction is allowed.",
        "If outlays exceed $40 and income is between $500 and $1,000, the flat "
        "deduction is allowed.",
        "If outlays exceed $40 for a household of 3, the flat deduction is allowed.",
        "If outlays exceed $40, and are paid within 30 days, the flat deduction is "
        "allowed.",
        "If outlays exceed $40, the flat deduction is allowed when income is below "
        "$1,000.",
        "If outlays exceed $40, the flat deduction is allowed to households of 3 or "
        "more members.",
        "For the first 4 months of employment, if outlays exceed $40, the flat "
        "deduction is allowed.",
        "During the first 6 months: if outlays exceed $40, the flat deduction is "
        "allowed.",
    ],
)
def test_second_numeric_condition_in_the_region_is_refused(clause):
    module = _net_rule(
        f"if {TOGGLE} > flat_minimum: flat_amount\n          else: 0"
    ).replace(NET_CLAUSE, clause)
    module = re.sub(r"40\.01", "40", module)
    cases = [
        _net("above_minimum", {TOGGLE: 40.01, FLAG: True}, {TARGET: 150}),
        _net("at_minimum", {TOGGLE: 40}, {TARGET: 0}),
        *SIDE_CASES,
    ]
    source = NET_SOURCE.replace(NET_CLAUSE, clause)
    assert PAIR in _checks(module, cases, citation=NET_CITATION, source=source)


def test_second_numeric_condition_in_an_implication_is_refused():
    clause = (
        "When charges are listed for more than two sites in the same month and "
        "rent exceeds $500, at most one allowance is allowed."
    )
    module = _limit_module(clause, site_mark=2, grant_limit=1)
    cases = [
        _limit("at_mark", 2, 2, True),
        _limit("past_mark", 3, 2, False),
        _limit("past_mark_one_grant", 3, 1, True),
    ]
    assert PAIR in _checks(
        module, cases, citation=LIMIT_CITATION, source=_limit_source(clause)
    )


def test_second_numeric_condition_in_an_implication_effect_is_refused():
    clause = (
        "When charges are listed for more than two sites in the same month, at "
        "most one allowance is allowed per 12 months."
    )
    module = _limit_module(clause, site_mark=2, grant_limit=1)
    cases = [
        _limit("at_mark", 2, 2, True),
        _limit("past_mark", 3, 2, False),
        _limit("past_mark_one_grant", 3, 1, True),
    ]
    assert PAIR in _checks(
        module, cases, citation=LIMIT_CITATION, source=_limit_source(clause)
    )


# --- Two limits of the page in one formula --------------------------------

UPPER = "Outlays over $200 give a deduction of $170."
RANGE = "Outlays between $40.01 and $200 give a deduction of $150."
SHOWN = "shown_outlays"
NEAR_PAIR = ((40, 0), (40.01, 150))
UPPER_FIRST = (
    f"if {TOGGLE} > flat_upper: upper_amount\n"
    f"elif {TOGGLE} >= flat_minimum: flat_amount\n"
    "else: 0"
)
IN_RANGE = (
    f"if {TOGGLE} >= flat_minimum and {TOGGLE} <= flat_upper: flat_amount\nelse: 0"
)
UP_TO_SHOWN = (
    f"if {TOGGLE} >= flat_minimum and {TOGGLE} <= {SHOWN}: flat_amount\nelse: 0"
)


def _limit_checks(
    formula,
    *,
    second=None,
    second_atom=None,
    upper=200,
    pair=NEAR_PAIR,
    shown=({}, {}),
    shown_dtype="Money",
    shown_name=SHOWN,
    page=None,
):
    """The pair at $40.01 for a formula that reads the outlays a second time.

    ``page`` is the text above the list. It holds the second quote.
    """

    page = page or " ".join(dict.fromkeys((UPPER, RANGE, second or UPPER)))

    target = _derived(NET_CITATION, NET_CLAUSE, TARGET, "Money", formula)
    if second_atom is None and second:
        second_atom = _atom(NET_CITATION, second, "condition")
    if second_atom:
        target = target.replace("    versions:\n", second_atom + "    versions:\n")
    amounts = (
        ("flat_minimum", 40.01),
        ("flat_amount", 150),
        ("flat_upper", upper),
        ("upper_amount", 170),
    )
    module = (
        _header(NET_CITATION)
        + _inputs((TOGGLE, "Money"), (shown_name, shown_dtype), (FLAG, "Boolean"))
        + "rules:\n"
        + "".join(
            _parameter(NET_CITATION, NET_NOTICE, name, value, "Money")
            for name, value in amounts
        )
        + target
        + _derived(
            NET_CITATION, NET_NOTICE, "staff_note_kept", "Judgment", FLAG, "formula"
        )
    )
    cases = [
        _net(f"at_{value}", {TOGGLE: value, **more}, {TARGET: amount})
        for (value, amount), more in zip(pair, shown, strict=True)
    ]
    return _checks(
        module,
        [*cases, *SIDE_CASES],
        citation=NET_CITATION,
        source=NET_SOURCE.replace(NET_NOTICE, f"{page}\n\n{NET_NOTICE}"),
    )


@pytest.mark.parametrize(
    ("formula", "second"),
    [(UPPER_FIRST, UPPER), (IN_RANGE, UPPER), (IN_RANGE, RANGE)],
)
def test_a_formula_can_hold_a_second_stated_limit(formula, second):
    assert PAIR not in _limit_checks(formula, second=second)
    # The second limit needs its own quote, from this page.
    assert PAIR in _limit_checks(formula)
    assert PAIR in _limit_checks(formula, second=NET_NOTICE)
    other = _atom(f"{NET_CITATION}0", second, "condition")
    assert PAIR in _limit_checks(formula, second_atom=other)
    # The page states another limit.
    assert PAIR in _limit_checks(formula, second=second, upper=450)


def test_a_second_limit_on_the_wrong_side_is_refused():
    for wrong in (
        IN_RANGE.replace("<= flat_upper", "< flat_upper"),
        IN_RANGE.replace("<= flat_upper", "!= flat_upper"),
    ):
        for second in (UPPER, RANGE):
            assert PAIR in _limit_checks(wrong, second=second)


def test_an_amount_that_the_rule_pays_is_no_second_limit():
    """ "Up to $150" bounds the deduction, not the outlays."""

    amount = "The deduction is up to $150."
    assert PAIR in _limit_checks(IN_RANGE, second=amount, upper=150)


@pytest.mark.parametrize(
    "second",
    [
        "The deduction is up to $200.",
        "The deduction cannot exceed $200.",
        "A deduction above $200 is limited to $200.",
        "The deduction is that portion of outlays over $200.",
        UPPER,
        RANGE,
    ],
)
def test_a_rule_that_computes_the_amount_takes_no_second_limit(second):
    """A cap on the deduction must not become a cliff that pays nothing above it."""

    computed = IN_RANGE.replace("flat_amount", f"{TOGGLE} - 35")
    pair = ((40, 0), (40.01, 5.01))
    assert PAIR in _limit_checks(computed, second=second, pair=pair)


ELDERLY = "For an elderly household, outlays over $200 give a deduction of $170."
DISABLED = "Outlays between $40.01 and $200 of a disabled member give $150."


@pytest.mark.parametrize(
    ("second", "page"),
    [
        (ELDERLY, ELDERLY),
        (DISABLED, DISABLED),
        # The status stands beside the quote: before it, behind it, or above its list.
        (UPPER, f"A household can be elderly. {UPPER}"),
        (UPPER, f"A household can\nbe elderly.\n{UPPER}"),
        (UPPER[:-1], f"{UPPER[:-1]} to a veteran."),
        (UPPER[:-1], f"{UPPER[:-1]}\nto a veteran."),
        (UPPER, f"With a disabled member:\n\n\u2022 {UPPER}\n\n\u2022 {RANGE}"),
        (UPPER, f"{UPPER}\n\nWith a disabled member:\n\n\u2022 {UPPER}"),
    ],
)
def test_a_second_limit_for_a_status_needs_the_status(second, page):
    formula = UPPER_FIRST if "over" in second else IN_RANGE
    assert PAIR in _limit_checks(formula, second=second, page=page)
    status = "elderly_disabled_veteran_member_present"
    read = formula.replace("if ", f"if {status} and ")
    checks = _limit_checks(
        read,
        second=second,
        page=page,
        shown=({status: True}, {status: True}),
        shown_name=status,
        shown_dtype="Boolean",
    )
    assert PAIR not in checks


def test_a_status_in_another_part_of_the_page_is_not_the_quotes():
    for page in (
        f"A household can be elderly.\n\n{UPPER}",
        f"{UPPER} A household can be elderly.",
        f"{UPPER}\n\nA household can be elderly.",
        f"With a disabled member:\n\n\u2022 {RANGE}\n\nNote it.\n\n{UPPER}",
    ):
        assert PAIR not in _limit_checks(UPPER_FIRST, second=UPPER, page=page)
    # A blank line ends a sentence that has no full stop.
    page = f"{UPPER[:-1]}\n\nA household can be elderly."
    assert PAIR not in _limit_checks(UPPER_FIRST, second=UPPER[:-1], page=page)
    # A line can break in the quote or on the page.
    broken = UPPER.replace(" over ", "\nover\n")
    assert PAIR not in _limit_checks(UPPER_FIRST, second=UPPER, page=broken)
    assert PAIR not in _limit_checks(UPPER_FIRST, second=broken, page=UPPER)
    assert sc._excerpt_surroundings(UPPER, " ") == ()
    # The page doesn't hold the quote.
    assert PAIR in _limit_checks(UPPER_FIRST, second=UPPER, page=RANGE)


def test_the_changing_comparison_needs_the_limit_of_the_clause():
    """The pair changes the second limit and leaves the clause's one alone."""

    pair = ((200, 150), (200.01, 170))
    assert PAIR in _limit_checks(UPPER_FIRST, second=UPPER, pair=pair)
    assert PAIR in _limit_checks(UPPER_FIRST, second=UPPER, pair=pair[::-1])


def test_a_far_pair_with_a_second_limit_is_refused():
    assert PAIR not in _limit_checks(UPPER_FIRST, second=UPPER)
    for pair in (((20, 0), (40.01, 150)), ((40, 0), (100, 150))):
        assert PAIR in _limit_checks(UPPER_FIRST, second=UPPER, pair=pair)


def test_a_second_number_that_stays_the_same_decides_no_pair():
    shown = ({SHOWN: 300}, {SHOWN: 300})
    assert PAIR not in _limit_checks(UP_TO_SHOWN, shown=shown)
    turned = UP_TO_SHOWN.replace(f"{TOGGLE} <= {SHOWN}", f"{SHOWN} >= {TOGGLE}")
    assert PAIR not in _limit_checks(turned, shown=shown)


@pytest.mark.parametrize(
    ("formula", "options"),
    [
        # The comparison changes with the pair.
        (
            UP_TO_SHOWN.replace(f"<= {SHOWN}", f"> {SHOWN}"),
            {"shown": ({SHOWN: 40}, {SHOWN: 40})},
        ),
        # A far pair.
        (
            UP_TO_SHOWN,
            {
                "shown": ({SHOWN: 300}, {SHOWN: 300}),
                "pair": ((20, 0), (40.01, 150)),
            },
        ),
        # The other name is no number of the cases.
        (UP_TO_SHOWN, {}),
        (UP_TO_SHOWN, {"shown": ({}, {SHOWN: 300})}),
        (
            UP_TO_SHOWN,
            {"shown": ({SHOWN: True}, {SHOWN: True}), "shown_dtype": "Boolean"},
        ),
        # More than one plain comparison.
        (
            UP_TO_SHOWN.replace(f"<= {SHOWN}", f"<= {SHOWN} + 5"),
            {"shown": ({SHOWN: 300}, {SHOWN: 300})},
        ),
        (
            UP_TO_SHOWN.replace(f"<= {SHOWN}", f"!= {SHOWN}"),
            {"shown": ({SHOWN: 300}, {SHOWN: 300})},
        ),
    ],
)
def test_a_second_number_that_could_decide_the_pair_is_refused(formula, options):
    assert PAIR in _limit_checks(formula, **options)


@pytest.mark.parametrize(
    ("text", "bounds"),
    [
        ("between $35.01 and $195", ((35.01, ">=", True), (195, "<=", True))),
        ("Between 18 and 60 years", ((18, ">=", False), (60, "<=", False))),
        ("between $1 and $2 or between $5 and $6", 4),
        ("$35.01 to $195", ()),
        ("between $35.01 or $195", ()),
        ("between $35 and 195 people", ()),
        ("between the $35 and $195", ()),
        ("between the 35 and 195 people", ()),
        ("the gap between A and $195 and $200", ()),
        ("not between $35 and $195", ()),
        ("neither between $35 and $195", ()),
        ("between $35 for one and $195", ()),
    ],
)
def test_a_range_states_two_bounds(text, bounds):
    found = sc._stated_range_bounds(
        text,
        extract_numeric_occurrences=extract_typed_numeric_inventory_occurrences_from_text,
    )
    assert (len(found) if isinstance(bounds, int) else found) == bounds


@pytest.mark.parametrize(
    ("expression", "first", "second", "found"),
    [
        ("bills <= shown", {"bills": 40, "shown": 50}, {"bills": 41, "shown": 50}, 1),
        ("shown > bills", {"bills": 40, "shown": 50}, {"bills": 41, "shown": 50}, 1),
        ("bills >= shown", {"bills": 40, "shown": 41}, {"bills": 41, "shown": 41}, 0),
        ("shown <= bills", {"bills": 40, "shown": 41}, {"bills": 41, "shown": 41}, 0),
        ("bills <= shown", {"bills": 40, "shown": 50}, {"bills": 41, "shown": 60}, 0),
        ("bills <= shown <= rent", {"bills": 40, "shown": 50, "rent": 60}, None, 0),
        ("bills != shown", {"bills": 40, "shown": 50}, None, 0),
        ("shown <= rent", {"bills": 40, "shown": 50, "rent": 60}, None, 0),
        ("bills <= bills", {"bills": 40}, None, 0),
        ("bills <= shown + 1", {"bills": 40, "shown": 50}, None, 0),
        ("bills <= 50", {"bills": 40}, None, 0),
        ("bills <= unknown", {"bills": 40, "unknown": 50}, None, 0),
        ("bills >= shown", {"bills": 40, "shown": True}, None, 0),
        ("bills >= shown", {"bills": 40, "shown": "a"}, None, 0),
        ("bills >= shown", {"bills": 40}, None, 0),
        ("bills >= shown", None, None, 0),
    ],
)
def test_which_comparison_with_another_input_decides_nothing(
    expression, first, second, found
):
    comparisons = sc._selector_input_comparisons(
        ast.parse(expression, mode="eval"),
        "bills",
        input_declarations={"bills": {}, "shown": {}, "rent": {}},
        case_inputs=[first, first if second is None else second],
    )
    assert len(comparisons) == found


def test_a_range_is_read_in_the_order_of_the_text():
    def backwards(text):
        return extract_typed_numeric_inventory_occurrences_from_text(text)[::-1]

    assert sc._stated_range_bounds(
        "between $35 and $195", extract_numeric_occurrences=backwards
    ) == ((35, ">=", True), (195, "<=", True))
