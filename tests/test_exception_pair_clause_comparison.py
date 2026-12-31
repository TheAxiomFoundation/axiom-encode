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

import functools
import re
from decimal import Decimal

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


# --- A clause that states a range -----------------------------------------

OUTLAYS = "confirmed_monthly_outlays_of_household_members"
WINDOW_CLAUSE = (
    "When between $40.01 and $200, the $150 flat deduction is allowed when at least "
    "$40.01 of outlays are confirmed."
)
IN_WINDOW = (
    f"if {OUTLAYS} >= flat_minimum and {OUTLAYS} <= flat_upper: flat_amount\nelse: 0"
)
WINDOW_CASES = ((40, 0), (40.01, 150), (200, 150), (200.01, 0))


def _window_checks(
    formula=IN_WINDOW,
    *,
    clause=WINDOW_CLAUSE,
    cases=WINDOW_CASES,
    upper=200,
    amount=150,
    beside="",
    selector=OUTLAYS,
    more=({},) * 4,
    case_fields=({},) * 4,
):
    """The checks for a formula that holds both ends of the range in ``clause``.

    ``beside`` is a further sentence of the page, which the rule then quotes too.
    """

    target = _derived(
        NET_CITATION, clause, TARGET, "Money", formula.replace(OUTLAYS, selector)
    )
    if beside:
        target = target.replace(
            "    versions:\n",
            _atom(NET_CITATION, beside, "condition") + "    versions:\n",
        )
    module = (
        _header(NET_CITATION)
        + _inputs((selector, "Money"), (FLAG, "Boolean"))
        + "rules:\n"
        + "".join(
            _parameter(NET_CITATION, clause, name, value, "Money")
            for name, value in (
                ("flat_minimum", 40.01),
                ("flat_upper", upper),
                ("flat_amount", amount),
            )
        )
        + target
        + _derived(
            NET_CITATION, NET_NOTICE, "staff_note_kept", "Judgment", FLAG, "formula"
        )
    )
    return _checks(
        module,
        [
            *(
                {
                    **_net(
                        f"case_{number}", {selector: value, **inputs}, {TARGET: result}
                    ),
                    **fields,
                }
                for number, ((value, result), inputs, fields) in enumerate(
                    zip(cases, (*more, *more), (*case_fields, *case_fields))
                )
            ),
            *SIDE_CASES,
        ],
        citation=NET_CITATION,
        source=(f"Outlay deduction.\n\n\u25cf {clause}\n\n{beside}\n\n{NET_NOTICE}\n"),
    )


def test_a_formula_can_hold_both_ends_of_a_range():
    outlays = WINDOW_CLAUSE.replace("When", "If the monthly outlays are")
    for clause in (WINDOW_CLAUSE, outlays):
        assert PAIR not in _window_checks(clause=clause)
    assert PAIR not in _window_checks(cases=WINDOW_CASES[::-1])


@pytest.mark.parametrize(
    "cases",
    [
        WINDOW_CASES[:2],
        WINDOW_CASES[:3],
        (*WINDOW_CASES[:3], (201, 0)),
        (*WINDOW_CASES[:2], (199.99, 150), (200, 150)),
        (*WINDOW_CASES[:2], (200.01, 0), (200.02, 0)),
        # Nothing shows the lower end.
        WINDOW_CASES[2:],
        ((20, 0), *WINDOW_CASES[1:]),
    ],
)
def test_the_cases_must_show_both_ends(cases):
    assert PAIR in _window_checks(cases=cases)


@pytest.mark.parametrize(
    "formula",
    [
        IN_WINDOW.replace(" and ", " or "),
        f"if {OUTLAYS} >= flat_minimum: flat_amount\nelse: 0",
        f"if {OUTLAYS} > flat_upper: flat_amount\n"
        f"elif {OUTLAYS} >= flat_minimum: flat_amount\nelse: 0",
    ],
)
def test_a_rule_that_pays_the_same_above_the_range_is_refused(formula):
    assert PAIR in _window_checks(formula, cases=(*WINDOW_CASES[:3], (200.01, 150)))


def test_the_rule_must_pay_the_amount_of_the_page_in_the_range():
    cases = tuple((value, result and 170) for value, result in WINDOW_CASES)
    assert PAIR in _window_checks(amount=170, cases=cases)
    outside = IN_WINDOW.replace("flat_amount", "0").replace("else: 0", "else: 150")
    cases = tuple((value, 150 - result) for value, result in WINDOW_CASES)
    assert PAIR in _window_checks(outside, cases=cases)


@pytest.mark.parametrize(
    ("change", "options"),
    [
        (("<= flat_upper", "< flat_upper"), {}),
        (("<= flat_upper", "!= flat_upper"), {}),
        (("<= flat_upper", "<= flat_upper + 0"), {}),
        ((), {"upper": 450}),
        ((), {"upper": 199.99}),
    ],
)
def test_the_other_end_must_be_the_one_of_the_page(change, options):
    formula = IN_WINDOW.replace(*change) if change else IN_WINDOW
    cases = (*WINDOW_CASES, (450, 150), (450.01, 0), (199.99, 150))
    assert PAIR in _window_checks(formula, cases=cases, **options)


def test_an_end_that_is_also_the_amount_is_refused():
    clause = WINDOW_CLAUSE.replace("$200", "$150")
    cases = (*WINDOW_CASES[:2], (150, 150), (150.01, 0))
    assert PAIR in _window_checks(clause=clause, cases=cases, upper=150)


def test_a_computed_amount_takes_no_second_end():
    """Above the range the page can pay more, and this rule pays nothing."""

    computed = IN_WINDOW.replace("flat_amount", f"{OUTLAYS} - 35")
    cases = ((185, 150), (40, 0), (40.01, 5.01), (200, 165), (200.01, 0))
    assert PAIR in _window_checks(computed, cases=cases)
    flat = IN_WINDOW.replace("flat_amount", f"flat_amount + 0 * {OUTLAYS}")
    assert PAIR in _window_checks(flat)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("When", "When the rent is"),
        ("When", "When outlays of a child are"),
        ("When", "When outlays in Alaska are"),
        ("When", "When yearly outlays are"),
        ("When", "When outlays are not"),
        ("When", "When the household pays and outlays are"),
        ("When", "Unless outlays are"),
        ("When", "For cash assistance, when"),
        ("between", "not between"),
        (" and $200", " or $200"),
        (" and $200", " and 200"),
        ("$200,", "$200 of rent,"),
        ("$200,", "$200 and a child is present,"),
        ("$200,", "$200 in May,"),
        ("$200,", "$200 or $300,"),
        ("the $150", "in Alaska the $150"),
        ("the $150 flat", "150 percent of the flat"),
        ("flat deduction", "flat rent deduction"),
        ("flat deduction", "flat deduction for a child"),
        ("is allowed", "is not allowed"),
        ("is allowed", "is refused"),
        ("is allowed", "is allowed once"),
        ("at least", "more than"),
        ("at least $40.01", "at least $60"),
        ("at least $40.01", "at least 40.01"),
        ("of outlays", "of rent"),
        ("of outlays", "of excess outlays"),
        ("of outlays", "of outlays over minimum"),
        ("of outlays", "of outlaying costs"),
        ("When", "When excess outlays are"),
        ("flat deduction", "maximum flat deduction"),
        ("flat deduction", "outlays"),
        ("of outlays", "of outlays without bills"),
        ("of outlays", "of child outlays"),
        (" of outlays", ""),
        ("confirmed.", "reported."),
        ("confirmed.", "confirmed by a doctor."),
        ("confirmed.", "confirmed and a child is present."),
        ("confirmed.", "confirmed. This is for Alaska."),
    ],
)
def test_a_clause_that_says_anything_more_is_refused(old, new):
    assert WINDOW_CLAUSE.count(old) == 1
    clause = WINDOW_CLAUSE.replace(old, new)
    assert PAIR in _window_checks(clause=clause)
    names = {"selector_name": OUTLAYS, "output_names": {TARGET, "flat_amount"}}
    assert sc._range_clause(WINDOW_CLAUSE, **names)
    assert sc._range_clause(clause, **names) is None


@pytest.mark.parametrize(
    "selector",
    [
        "confirmed_monthly_income_of_household_members",
        "reported_monthly_outlays_of_household_members",
        "rent_paid_by_the_members_each_month",
    ],
)
def test_the_input_must_be_what_the_page_names(selector):
    assert PAIR in _window_checks(selector=selector)


@pytest.mark.parametrize(
    "beside",
    [
        "Outlays over $200 give a deduction of $180.",
        "Outlays between $40.01 and $200 give a deduction of $150.",
        "Resources over $200 are too high.",
        "For a child, outlays over $200 give a deduction of $180.",
        "In Alaska, outlays over $200 give a deduction of $180.",
        "Staff ask a supervisor to review outlays over $200.",
        "The deduction cannot exceed $200.",
    ],
)
def test_another_sentence_gives_no_second_end(beside):
    """Only the range of the clause itself states the other end."""

    clause = "The $150 flat deduction is allowed when at least $40.01 of outlays are confirmed."
    assert PAIR in _window_checks(clause=clause, beside=beside)


RANGE_FORM = (
    "\u25cf When bills are between $1,035.01 and $1,195, the $160 basic amount is allowed "
    "when at least $1,035.01 of monthly bills are shown."
)


def _range_form(old="", new=""):
    assert not old or RANGE_FORM.count(old) == 1
    return sc._range_clause(
        RANGE_FORM.replace(old, new) if old else RANGE_FORM,
        selector_name="shown_monthly_bills",
        output_names={"basic_amount", "monthly_flat_deduction"},
    )


def test_the_form_gives_the_amount_and_both_ends():
    ends = ((1035.01, ">=", True), (1195, "<=", True))
    assert _range_form() == (160, ends)
    assert _range_form("When", "If") == _range_form("When", "where") == (160, ends)
    assert _range_form("bills are between", "between") == (160, ends)
    assert _range_form("\u25cf ", "") == (160, ends)
    assert _range_form("bills are between", "the monthly bills are between")
    assert _range_form("basic amount", "MFD") == (160, ends)
    assert _range_form("basic amount", "FD") == (160, ends)
    plain = RANGE_FORM.replace("$", "")
    assert sc._range_clause(
        plain, selector_name="shown_monthly_bills", output_names={"basic_amount"}
    ) == (160, ((1035.01, ">=", False), (1195, "<=", False)))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("\u25cf ", "Alaska: "),
        ("When", "Unless"),
        ("When", "Whenever"),
        ("bills are between", "basic bills are between"),
        ("bills are between", "bills are not between"),
        ("bills are between", "the are between"),
        (" and $1,195", " or $1,195"),
        ("$1,195", "1,195"),
        ("$1,195", "$1,195 net"),
        ("basic amount", "basic and amount"),
        ("basic amount", "rent amount"),
        ("basic amount", "maximum basic amount"),
        ("basic amount", "basic monthly bills"),
        ("basic amount", "basically amount"),
        ("basic amount", "MD"),
        ("basic amount", "M"),
        ("basic amount", "the"),
        ("is allowed", "is not allowed"),
        ("at least $1,035.01", "at least $1,035"),
        ("at least", "more than"),
        ("monthly bills are shown", "basic bills are shown"),
        ("monthly bills are shown", "excess monthly bills are shown"),
        ("monthly bills are shown", "monthly bills over minimum are shown"),
        ("monthly bills are shown", "monthly bills only are shown"),
        ("monthly bills are shown", "month bills are shown"),
        ("monthly bills are shown", "s m are shown"),
        ("monthly bills are shown", "bills and monthly bills are shown"),
        ("monthly bills are shown", "the are shown"),
        ("are shown", "are basic"),
        ("are shown", "are and"),
        ("are shown", "are is"),
        ("are shown.", "are shown. Not in May."),
        ("are shown.", "are shown"),
    ],
)
def test_any_other_form_gives_no_range(old, new):
    assert _range_form(old, new) is None


def _shown(*cases, amount=160):
    results = {}
    for number, result in cases:
        results.setdefault(Decimal(str(number)), []).append(result)
    ends = ((35.01, ">=", True), (195.0, "<=", True))
    return sc._cases_show_range(amount, ends, results, step=0.01)


LOW, HIGH = ((35, 0), (35.01, 160)), ((195, 160), (195.01, 0))


def test_the_cases_show_the_amount_only_inside_the_range():
    assert _shown(*LOW, *HIGH)
    assert _shown(*HIGH, (100, 160), *LOW, (35, 0))


@pytest.mark.parametrize(
    "cases",
    [
        (),
        LOW,
        HIGH,
        ((34.99, 0), (35.01, 160), *HIGH),
        (*LOW, (195, 160), (195.02, 0)),
        (*LOW, (194.99, 160), (195, 0)),
        (*LOW, (195, 160), (195.01, 160)),
        (*LOW, (195, 0), (195.01, 160)),
        (*LOW, (195, 160), (195.01, 75)),
        (*LOW, (195, 150), (195.01, 0)),
        ((35, 75), (35.01, 160), *HIGH),
        # Two cases with the same number do not agree.
        (*LOW, *HIGH, (195, 0)),
        (*LOW, *HIGH, (195.01, 160)),
    ],
)
def test_cases_that_do_not_show_the_range(cases):
    assert not _shown(*cases)
    assert not _shown(*LOW, *HIGH, amount=150)


@pytest.mark.parametrize(
    "formula",
    [
        f"if {FLAG} and {OUTLAYS} >= flat_minimum and {OUTLAYS} <= flat_upper: "
        "flat_amount\nelse: 0",
        f"if {OUTLAYS} >= flat_minimum and ({OUTLAYS} <= flat_upper or {FLAG}): "
        "flat_amount\nelse: 0",
        f"if ({FLAG} and {OUTLAYS} >= flat_minimum) or (not {FLAG} and {OUTLAYS} "
        "<= flat_upper): flat_amount\nelse: 0",
    ],
)
def test_a_rule_that_reads_another_input_takes_no_second_end(formula):
    """The page names one input. Another one could lift or split the range."""

    for lower in (True, False):
        for upper in (True, False):
            flags = {FLAG: lower}, {FLAG: lower}, {FLAG: upper}, {FLAG: upper}
            assert PAIR in _window_checks(formula, more=flags)


def test_another_amount_outside_the_range_is_refused():
    formula = (
        f"if {OUTLAYS} > flat_upper: 75\n"
        f"elif {OUTLAYS} >= flat_minimum: flat_amount\nelse: 0"
    )
    assert PAIR in _window_checks(formula, cases=(*WINDOW_CASES[:3], (200.01, 75)))


def test_only_the_results_of_the_rule_itself_count():
    fields = [
        {
            "output": {
                f"{NET_PREFIX}#{TARGET}": result,
                f"{NET_PREFIX}#staff_note_kept": "holds",
            }
        }
        for _value, result in WINDOW_CASES
    ]
    assert PAIR not in _window_checks(more=({FLAG: True},) * 4, case_fields=fields)


def test_a_rule_that_reads_the_date_takes_no_second_end():
    formula = IN_WINDOW.replace("if ", "if period_start >= date(2026, 1, 1) and ")
    assert PAIR in _window_checks(formula)


def test_both_ends_are_shown_in_one_period():
    """A limit can be another number in the next year."""

    for period in ("2026-08", "2027-08"):
        fields = [{}, {}, {}, {"period": period}]
        assert (PAIR in _window_checks(case_fields=fields)) is (period == "2027-08")
