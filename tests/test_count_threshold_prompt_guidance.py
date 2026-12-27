"""Pin the count-threshold prompt guidance and the analyzer behavior behind it.

The encoder prompt used to tell the model to encode a count condition such as
"more than one consecutive month" as a fact predicate. The companion-test
boundary check reads "more than one" as a source-stated boundary at 1 and
refuses a Boolean input that restates the comparison, because no case can be
at the number (issue #2305 records that this refusal is right). So the prompt
asked for a form that the gate refuses. The prompt now asks for a Count input
compared with a named parameter and cases at N and next to N.

The source sentence and the candidates below are synthetic and test-made.
They are not policy text and not encoder outputs.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from axiom_encode.prompts import encoder as encoder_prompt

CITATION = "us-az/manual/des/faa5/synthetic-shared-dwelling/block-1"
PREFIX = "us-az:policies/des/faa5/synthetic-shared-dwelling/block-1"
OUTPUT = f"{PREFIX}#shared_dwelling_heating_allowance_entitlement"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
PAIR = "complete-source-unit:tests/exception-pair-missing"

CONDITION = (
    "More than one family lives in the same dwelling and shares the heating bill."
)


def _source(condition: str) -> str:
    return f"""A family is entitled to a heating allowance when this situation occurs:

● {condition}

The allowance is the same for every family in the dwelling."""


SOURCE = _source(CONDITION)

GUIDANCE_PHRASES = (
    'when the source\n  says "more than N", "at least N", or "no more than N" of something',
    "declare a\n  `dtype: Count` input for how many of those things there are",
    '("more than\n  N" gives `> N`, "at least N" gives `>= N`, "no more than N" gives `<= N`)',
    'add companion cases at N and at N+1 ("more than N", "no more than N") or\n  N-1 ("at least N")',
    "Do not restate that comparison as a Boolean input.",
    "When the counted things are household members or other related persons "
    "with a stated attribute",
    "count them with `count_where` over the relation and a Person rule",
    "This applies to the same three wordings only.",
    "household cases at N and across N, in the same period, whose member lists "
    "differ only in who meets the rule and whose other inputs are identical",
    "do not let the Person rule compare with N",
    "Make that comparison the whole formula or one part of a top-level `and`",
    "let the other parts of that `and` read only local rules, parameters and "
    "declared inputs",
)


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_encoder_prompt_asks_for_a_count_input_for_a_count_threshold():
    protocol = _flat(encoder_prompt._NAMING_PROTOCOL)
    for phrase in GUIDANCE_PHRASES:
        assert _flat(phrase) in protocol
    assert "qualifies a local factual condition" not in protocol


def test_eval_prompt_carries_the_same_count_threshold_rule(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("The annual allowance is £100.\n")
    workspace = evals.EvalWorkspace(tmp_path, source, tmp_path / "manifest.json")
    prompt = evals._build_eval_prompt(
        "uk/statute/2020/1/section/1",
        "cold",
        workspace,
        [],
        "statutes/2020/1/1.yaml",
        include_tests=True,
        runner_backend="openai",
    )
    flat_prompt = _flat(prompt)
    for phrase in GUIDANCE_PHRASES:
        assert _flat(phrase) in flat_prompt
    assert "qualifies a local factual condition" not in flat_prompt
    # Both prompt copies hold the identical bullet.
    start = _flat(encoder_prompt._NAMING_PROTOCOL).split(" - Do not append")[0]
    assert start in flat_prompt


def _module(
    input_dtype: str,
    condition_formula: str,
    parameter: bool,
    condition: str = CONDITION,
    n: int = 1,
) -> str:
    parameter_rule = (
        f"""  - name: shared_dwelling_family_threshold
    kind: parameter
    dtype: Count
    source: synthetic shared dwelling block 1
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: parameter
            source:
              corpus_citation_path: {CITATION}
              excerpt: {condition}
    versions:
      - effective_from: '2026-08-01'
        formula: '{n}'
"""
        if parameter
        else ""
    )
    input_name = (
        "families_living_in_dwelling_and_sharing_heating_bill"
        if input_dtype == "Count"
        else "family_shares_dwelling_and_heating_bill_with_another_family"
    )
    return f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {CITATION}
  summary: Synthetic shared-dwelling heating allowance.
inputs:
  - name: heating_bill_verified
    entity: Household
    dtype: Boolean
    period: Month
  - name: {input_name}
    entity: Household
    dtype: {input_dtype}
    period: Month
rules:
{parameter_rule}  - name: shared_dwelling_heating_allowance_entitlement
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    source: synthetic shared dwelling block 1
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: condition
            source:
              corpus_citation_path: {CITATION}
              excerpt: "A family is entitled to a heating allowance when this situation occurs:"
          - path: versions[0].formula
            kind: condition
            source:
              corpus_citation_path: {CITATION}
              excerpt: {condition}
    versions:
      - effective_from: '2026-08-01'
        formula: |-
          heating_bill_verified and {condition_formula}
"""


def _case(name: str, verified: bool, key: str, value, holds: bool) -> dict:
    return {
        "name": name,
        "period": "2026-08",
        "input": {f"{PREFIX}#input.heating_bill_verified": verified, key: value},
        "output": {OUTPUT: "holds" if holds else "not_holds"},
    }


def _checks(content: str, cases: list[dict], source: str = SOURCE) -> set[str]:
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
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


COUNT_KEY = f"{PREFIX}#input.families_living_in_dwelling_and_sharing_heating_bill"
BOOLEAN_KEY = (
    f"{PREFIX}#input.family_shares_dwelling_and_heating_bill_with_another_family"
)


def _count_cases(values_and_holds) -> list[dict]:
    cases = [
        _case(f"families_{value}", True, COUNT_KEY, value, holds)
        for value, holds in values_and_holds
    ]
    cases.append(_case("bill_not_verified", False, COUNT_KEY, 2, False))
    return cases


@pytest.mark.parametrize(
    ("wording", "operator", "n", "values_and_holds"),
    [
        ("More than one", ">", 1, [(1, False), (2, True)]),
        ("At least two", ">=", 2, [(1, False), (2, True)]),
        ("No more than two", "<=", 2, [(2, True), (3, False)]),
    ],
)
def test_count_form_the_prompt_asks_for_passes_both_test_checks(
    wording, operator, n, values_and_holds
):
    condition = CONDITION.replace("More than one", wording)
    content = _module(
        "Count",
        "families_living_in_dwelling_and_sharing_heating_bill "
        f"{operator} shared_dwelling_family_threshold",
        parameter=True,
        condition=condition,
        n=n,
    )
    checks = _checks(content, _count_cases(values_and_holds), source=_source(condition))
    assert BOUNDARY not in checks
    assert PAIR not in checks


def test_boolean_form_the_old_prompt_asked_for_is_still_refused():
    """Known-bad case: the gate keeps refusing the Boolean restatement."""
    content = _module(
        "Boolean",
        "family_shares_dwelling_and_heating_bill_with_another_family",
        parameter=False,
    )
    cases = [
        _case("shares", True, BOOLEAN_KEY, True, True),
        _case("does_not_share", True, BOOLEAN_KEY, False, False),
        _case("bill_not_verified", False, BOOLEAN_KEY, True, False),
    ]
    assert BOUNDARY in _checks(content, cases)


@pytest.mark.parametrize(
    ("label", "formula", "values_and_holds"),
    [
        # "more than one" read as "at least one": wrong operator.
        (
            "wrong_operator",
            "families_living_in_dwelling_and_sharing_heating_bill >= "
            "shared_dwelling_family_threshold",
            [(0, False), (1, True)],
        ),
        # Right operator, but no case at the number itself.
        (
            "no_case_at_n",
            "families_living_in_dwelling_and_sharing_heating_bill > "
            "shared_dwelling_family_threshold",
            [(2, True), (3, True)],
        ),
    ],
)
def test_count_form_without_a_correct_boundary_case_is_refused(
    label, formula, values_and_holds
):
    content = _module("Count", formula, parameter=True)
    assert BOUNDARY in _checks(content, _count_cases(values_and_holds)), label


def test_count_form_with_swapped_expected_outputs_is_refused():
    """Right operator and cases at N and N+1, but the outputs are swapped."""
    content = _module(
        "Count",
        "families_living_in_dwelling_and_sharing_heating_bill > "
        "shared_dwelling_family_threshold",
        parameter=True,
    )
    checks = _checks(content, _count_cases([(1, True), (2, False)]))
    assert checks & {BOUNDARY, PAIR}


def test_carve_out_wording_count_form_is_refused_today():
    """Why the bullet keeps "two or more" on the fact-predicate form.

    If this starts to pass, the carve-out in the prompt can be revisited.
    """
    condition = (
        "Two or more families live in the same dwelling and share the heating bill."
    )
    content = _module(
        "Count",
        "families_living_in_dwelling_and_sharing_heating_bill >= "
        "shared_dwelling_family_threshold",
        parameter=True,
        condition=condition,
        n=2,
    )
    checks = _checks(
        content, _count_cases([(1, False), (2, True)]), source=_source(condition)
    )
    assert PAIR in checks


ELDERLY_SENTENCE = (
    "A household with at least one member who is age 60 or older qualifies for "
    "the higher asset limit."
)


def _elderly_atom(kind: str) -> str:
    return f"""          - path: versions[0].formula
            kind: {kind}
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{ELDERLY_SENTENCE}"
"""


def _elderly_parameter(name: str, value: int, dtype: str) -> str:
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    source: synthetic
    metadata:
      proof:
        atoms:
{_elderly_atom("parameter")}    versions:
      - effective_from: '2026-01-01'
        formula: '{value}'
"""


def _elderly_derived(name: str, entity: str, formula: str) -> str:
    return f"""  - name: {name}
    kind: derived
    entity: {entity}
    dtype: Judgment
    period: Month
    source: synthetic
    metadata:
      proof:
        atoms:
{_elderly_atom("condition")}    versions:
      - effective_from: '2026-08-01'
        formula: |-
          {formula}
"""


def test_person_count_where_form_the_prompt_asks_for_passes_both_test_checks():
    """The person-count route of the bullet passes the gate's test checks.

    The bullet sends "at least one member who is age 60 or older" to
    `count_where` over the relation, compared with a named Count parameter.
    The count_where boundary witness reads that comparison from cases at 0
    and 1 matching persons; its refusals are pinned in
    tests/test_count_where_boundary_witness.py.
    """
    content = (
        f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {CITATION}
  summary: synthetic
inputs:
  - name: person_age
    entity: Person
    dtype: Integer
    period: Month
rules:
  - name: member_of_household
    kind: data_relation
    data_relation:
      predicate: member_of_household
      arity: 2
      arguments:
      - Person
      - Household
    source: synthetic
"""
        + _elderly_parameter("elderly_age_threshold", 60, "Integer")
        + _elderly_parameter("elderly_member_minimum", 1, "Count")
        + _elderly_derived(
            "person_is_age_60_or_older",
            "Person",
            "person_age >= elderly_age_threshold",
        )
        + _elderly_derived(
            "household_qualifies_for_higher_asset_limit",
            "Household",
            "count_where(member_of_household, person_is_age_60_or_older) "
            ">= elderly_member_minimum",
        )
    )
    output = f"{PREFIX}#household_qualifies_for_higher_asset_limit"

    def household(name: str, ages: list[int], holds: bool) -> dict:
        return {
            "name": name,
            "period": "2026-08",
            "input": {
                f"{PREFIX}#relation.member_of_household": [
                    {f"{PREFIX}#input.person_age": age} for age in ages
                ]
            },
            "output": {output: "holds" if holds else "not_holds"},
        }

    def person(name: str, age: int, holds: bool) -> dict:
        return {
            "name": name,
            "period": "2026-08",
            "input": {f"{PREFIX}#input.person_age": age},
            "output": {
                f"{PREFIX}#person_is_age_60_or_older": "holds" if holds else "not_holds"
            },
        }

    cases = [
        person("age_59", 59, False),
        person("age_60", 60, True),
        household("no_member_60_or_older", [59, 30], False),
        household("one_member_60_or_older", [60, 30], True),
        household("two_members_60_or_older", [60, 61], True),
    ]
    source = f"Asset limits.\n\n{ELDERLY_SENTENCE}\n"
    assert not _checks(content, cases, source=source) & {BOUNDARY, PAIR}
