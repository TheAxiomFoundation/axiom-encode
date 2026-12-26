"""Pin the count_where boundary witness and its refusals.

The sources and modules below are synthetic and test-made. They are not
policy text and not encoder outputs.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
PAIR = "complete-source-unit:tests/exception-pair-missing"
CITATION = "us-az/manual/des/faa5/synthetic-elderly/block-1"
PREFIX = "us-az:policies/des/faa5/synthetic-elderly/block-1"
SENTENCE = (
    "A household with at least one member who is age 60 or older qualifies for "
    "the higher asset limit."
)
SOURCE = f"Asset limits.\n\n{SENTENCE}\n"
HOUSEHOLD_RULE = "household_qualifies_for_higher_asset_limit"
PERSON_RULE = "person_is_age_60_or_older"
COUNT_FORMULA = (
    f"count_where(member_of_household, {PERSON_RULE}) >= elderly_member_minimum"
)
PERSON_FORMULA = "person_age >= elderly_age_threshold"


def _atom(kind: str) -> str:
    return f"""          - path: versions[0].formula
            kind: {kind}
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{SENTENCE}"
"""


def _parameter(name: str, value: int, dtype: str) -> str:
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    source: synthetic
    metadata:
      proof:
        atoms:
{_atom("parameter")}    versions:
      - effective_from: '2026-01-01'
        formula: '{value}'
"""


def _derived(name: str, entity: str, formula: str) -> str:
    return f"""  - name: {name}
    kind: derived
    entity: {entity}
    dtype: Judgment
    period: Month
    source: synthetic
    metadata:
      proof:
        atoms:
{_atom("condition")}    versions:
      - effective_from: '2026-08-01'
        formula: |-
          {formula}
"""


INPUT_ENTITIES = {
    "person_age": ("Person", "Integer"),
    "person_service_years": ("Person", "Integer"),
    "person_years_resident": ("Person", "Integer"),
    "household_flag": ("Household", "Boolean"),
    "household_size": ("Household", "Integer"),
    "person_is_long_term_resident": ("Person", "Boolean"),
}


def _inputs_block(count_formula: str, person_formula: str, extra: str = "") -> str:
    text = f"{count_formula} {person_formula} {extra}"
    used = [name for name in INPUT_ENTITIES if name in text]
    if not used:
        return ""
    lines = ["inputs:"]
    for name in used:
        entity, dtype = INPUT_ENTITIES[name]
        lines += [
            f"  - name: {name}",
            f"    entity: {entity}",
            f"    dtype: {dtype}",
            "    period: Month",
        ]
    return "\n".join(lines) + "\n"


def _module(
    count_formula: str = COUNT_FORMULA,
    person_formula: str = PERSON_FORMULA,
    declare: str = "",
):
    return (
        f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {CITATION}
  summary: synthetic
{_inputs_block(count_formula, person_formula, declare)}rules:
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
        + _parameter("elderly_age_threshold", 60, "Integer")
        + _parameter("elderly_member_minimum", 1, "Count")
        + _derived(PERSON_RULE, "Person", person_formula)
        + _derived(HOUSEHOLD_RULE, "Household", count_formula)
    )


def _member(age, **extra):
    member = {f"{PREFIX}#input.person_age": age}
    member.update({f"{PREFIX}#input.{key}": value for key, value in extra.items()})
    return member


def _household(name, members, holds, **inputs):
    case_inputs = {f"{PREFIX}#relation.member_of_household": members}
    case_inputs.update(
        {f"{PREFIX}#input.{key}": value for key, value in inputs.items()}
    )
    return {
        "name": name,
        "period": "2026-08",
        "input": case_inputs,
        "output": {f"{PREFIX}#{HOUSEHOLD_RULE}": "holds" if holds else "not_holds"},
    }


def _person(name, age, holds):
    return {
        "name": name,
        "period": "2026-08",
        "input": {f"{PREFIX}#input.person_age": age},
        "output": {f"{PREFIX}#{PERSON_RULE}": "holds" if holds else "not_holds"},
    }


PERSON_CASES = [_person("age_59", 59, False), _person("age_60", 60, True)]
HOUSEHOLD_CASES = [
    _household("none", [_member(59), _member(30)], False),
    _household("one", [_member(60), _member(30)], True),
    _household("two", [_member(60), _member(61)], True),
]


def _checks(content, cases, source=None):
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        SOURCE if source is None else source,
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


@pytest.mark.parametrize(
    "count_formula",
    [
        COUNT_FORMULA,
        f"count_where(member_of_household, {PERSON_RULE}) >= 1",
        f"elderly_member_minimum <= count_where(member_of_household, {PERSON_RULE})",
    ],
)
def test_count_where_with_cases_at_and_across_the_count_is_witnessed(count_formula):
    assert not _checks(_module(count_formula), PERSON_CASES + HOUSEHOLD_CASES)


@pytest.mark.parametrize(
    ("label", "count_formula", "person_formula", "cases"),
    [
        (
            "no_case_at_the_count",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES + [HOUSEHOLD_CASES[0], HOUSEHOLD_CASES[2]],
        ),
        (
            "equal_outputs_at_and_across",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], True),
                _household("one", [_member(60), _member(30)], True),
            ],
        ),
        (
            "predicate_never_false",
            COUNT_FORMULA,
            PERSON_FORMULA,
            [_person("age_60", 60, True), _person("age_70", 70, True)]
            + HOUSEHOLD_CASES,
        ),
        (
            "predicate_cases_disagree_with_the_formula",
            COUNT_FORMULA,
            PERSON_FORMULA,
            [_person("age_59", 59, True), _person("age_60", 60, True)]
            + [_person("age_30", 30, False)]
            + HOUSEHOLD_CASES,
        ),
        # "at least one" read as "more than one": counts 0 and 1 both fail.
        (
            "wrong_operator",
            f"count_where(member_of_household, {PERSON_RULE}) > elderly_member_minimum",
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], False),
                _household("one", [_member(60), _member(30)], False),
                _household("two", [_member(60), _member(61)], True),
            ],
        ),
        (
            "member_without_the_predicate_input",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [{}, _member(30)], False),
                _household("one", [_member(60), _member(30)], True),
            ],
        ),
        (
            "second_input_differs",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [_member(59)], False, household_size=1),
                _household("one", [_member(60)], True, household_size=2),
            ],
        ),
        (
            "predicate_reads_a_non_member_construct",
            COUNT_FORMULA,
            "max(person_age, 0) >= elderly_age_threshold",
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
    ],
)
def test_count_where_that_does_not_resolve_stays_refused(
    label, count_formula, person_formula, cases
):
    checks = _checks(_module(count_formula, person_formula), cases)
    assert checks & {BOUNDARY, PAIR}, label


R = "member_of_household"
NONE_ONE = [
    _household("none", [_member(59), _member(30)], False),
    _household("one", [_member(60), _member(30)], True),
]


def _shifted(cases, period):
    shifted = []
    for case in cases:
        copy = dict(case)
        copy["period"] = period
        shifted.append(copy)
    return shifted


def _two_version_module(count_formula, person_formula, minimum_values=(1, 1)):
    content = _module(count_formula, person_formula)
    first, second = minimum_values
    return content.replace(
        """    versions:
      - effective_from: '2026-01-01'
        formula: '1'
""",
        f"""    versions:
      - effective_from: '2026-01-01'
        formula: '{first}'
      - effective_from: '2026-06-01'
        formula: '{second}'
""",
    )


@pytest.mark.parametrize(
    ("label", "content", "cases"),
    [
        # Direction: "at least one" encoded with the opposite or a point test.
        (
            "inverted_operator",
            _module(f"count_where({R}, {PERSON_RULE}) < 1"),
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], True),
                _household("one", [_member(60), _member(30)], False),
            ],
        ),
        (
            "equality_for_at_least",
            _module(f"count_where({R}, {PERSON_RULE}) == 1"),
            PERSON_CASES
            + HOUSEHOLD_CASES[:2]
            + [_household("two", [_member(60), _member(61)], False)],
        ),
        (
            "negated_comparison",
            _module(f"not (count_where({R}, {PERSON_RULE}) >= 1)"),
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], True),
                _household("one", [_member(60), _member(30)], False),
            ],
        ),
        # Another term reads the member list and carries the difference.
        (
            "member_list_read_twice",
            _module(f"count_where({R}, {PERSON_RULE}) > 1 or len({R}) >= 3"),
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], False),
                _household("one", [_member(60), _member(30), _member(10)], True),
            ],
        ),
        (
            "second_count_where_call",
            _module(
                f"count_where({R}, {PERSON_RULE}) >= elderly_member_minimum "
                f"and count_where({R}, {PERSON_RULE}) >= 0"
            ),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
        # Timing.
        (
            "cases_before_the_rules_take_effect",
            _module(),
            _shifted(PERSON_CASES + HOUSEHOLD_CASES, "2026-03"),
        ),
        (
            "pair_in_different_periods",
            _module(),
            PERSON_CASES + [NONE_ONE[0], {**NONE_ONE[1], "period": "2026-09"}],
        ),
        # Threshold resolution.
        (
            "count_parameter_is_another_number",
            _module().replace(
                "    dtype: Count\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n"
                + _atom("parameter")
                + "    versions:\n      - effective_from: '2026-01-01'\n        formula: '1'\n",
                "    dtype: Count\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n"
                + _atom("parameter")
                + "    versions:\n      - effective_from: '2026-01-01'\n        formula: '2'\n",
            ),
            PERSON_CASES
            + [
                _household("one", [_member(60), _member(30)], False),
                _household("two", [_member(60), _member(61)], True),
            ],
        ),
        (
            "count_parameter_changes_between_versions",
            _two_version_module(COUNT_FORMULA, PERSON_FORMULA, (1, 2)),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
        (
            "count_parameter_not_a_count",
            _module().replace(
                "  - name: elderly_member_minimum\n    kind: parameter\n    dtype: Count",
                "  - name: elderly_member_minimum\n    kind: parameter\n    dtype: Integer",
            ),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
        (
            "covering_rule_versions_differ",
            _module().replace(
                f"""      - effective_from: '2026-08-01'
        formula: |-
          {COUNT_FORMULA}
""",
                f"""      - effective_from: '2026-01-01'
        formula: |-
          {COUNT_FORMULA}
      - effective_from: '2026-06-01'
        formula: |-
          count_where({R}, {PERSON_RULE}) >= 2
""",
            ),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
        # The household cases contradict the formula's count (the engine run
        # would fail them); the witness must still bind K to the source number.
        (
            "count_parameter_differs_from_the_source_number",
            _module().replace("        formula: '1'\n", "        formula: '2'\n"),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
        # The count comparison is right, but another term reads the list.
        (
            "member_list_read_by_another_term",
            _module(f"count_where({R}, {PERSON_RULE}) >= 1 or len({R}) >= 3"),
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], False),
                _household("one", [_member(60), _member(30), _member(10)], True),
            ],
        ),
        (
            "person_cases_before_the_rules_take_effect",
            _module(),
            _shifted(PERSON_CASES, "2026-03") + HOUSEHOLD_CASES,
        ),
        (
            "household_cases_before_the_rules_take_effect",
            _module(),
            PERSON_CASES + _shifted(HOUSEHOLD_CASES, "2026-03"),
        ),
        # A predicate that names itself must not crash the analyzer.
        (
            "cyclic_predicate",
            _module(
                person_formula=f"person_age >= elderly_age_threshold and {PERSON_RULE}"
            ),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
    ],
)
def test_count_where_review_repros_stay_refused(label, content, cases):
    checks = _checks(content, cases)
    assert checks & {BOUNDARY, PAIR}, label


def test_count_where_boundary_shared_with_a_predicate_threshold_stays_refused():
    """The count and the predicate threshold are the same number.

    "at least one member who has lived in the state for at least one year":
    the person cases never sit at one year, so the count witness must not
    cover the year boundary just because K is also 1.
    """

    sentence = (
        "A household with at least one member who has lived in the state for at "
        "least one year qualifies for the higher asset limit."
    )
    content = _module(
        person_formula="person_years_resident >= residency_minimum_years"
    ).replace(SENTENCE, sentence) + _parameter(
        "residency_minimum_years", 1, "Integer"
    ).replace(SENTENCE, sentence)

    def resident(years):
        return {f"{PREFIX}#input.person_years_resident": years}

    def person(name, years, holds):
        return {
            "name": name,
            "period": "2026-08",
            "input": resident(years),
            "output": {f"{PREFIX}#{PERSON_RULE}": "holds" if holds else "not_holds"},
        }

    cases = [
        person("years_0", 0, False),
        person("years_5", 5, True),
        _household("none", [resident(0)], False),
        _household("one", [resident(5)], True),
    ]
    checks = _checks(content, cases, source=f"Asset limits.\n\n{sentence}\n")
    assert BOUNDARY in checks


def _veteran_checks(sentence, person_formula, extra_parameter=""):
    content = (_module(person_formula=person_formula) + extra_parameter).replace(
        SENTENCE, sentence
    )

    def member(years):
        return {f"{PREFIX}#input.person_service_years": years}

    def person(name, years, holds):
        return {
            "name": name,
            "period": "2026-08",
            "input": member(years),
            "output": {f"{PREFIX}#{PERSON_RULE}": "holds" if holds else "not_holds"},
        }

    cases = [
        person("years_0", 0, False),
        person("years_5", 5, True),
        _household("none", [member(0)], False),
        _household("one", [member(5)], True),
    ]
    return _checks(content, cases, source=f"Asset limits.\n\n{sentence}\n")


def test_count_equal_to_an_unstated_predicate_threshold_stays_refused():
    """The predicate compares with the same number as the count."""

    sentence = (
        "A household with at least one member who is a veteran qualifies for the "
        "higher asset limit."
    )
    checks = _veteran_checks(
        sentence,
        "person_service_years >= service_minimum_years",
        _parameter("service_minimum_years", 1, "Integer"),
    )
    assert BOUNDARY in checks


def test_count_number_stated_twice_in_the_branch_stays_refused():
    """The branch states the count number twice: which one K binds is open."""

    sentence = (
        "A household with at least one member who is a veteran, and one adult "
        "who signs the application, qualifies for the higher asset limit."
    )
    checks = _veteran_checks(sentence, "person_service_years >= 2")
    assert BOUNDARY in checks


def _asserting(case, output):
    copy = dict(case)
    copy["output"] = {f"{PREFIX}#{HOUSEHOLD_RULE}": output}
    return copy


@pytest.mark.parametrize(
    ("label", "content", "cases"),
    [
        # The output never depends on the count; the two cases only spell
        # "false" two ways.
        (
            "mixed_output_spellings",
            _module(f"count_where({R}, {PERSON_RULE}) >= 1 and household_flag"),
            PERSON_CASES
            + [
                _asserting(
                    _household("none", [_member(59)], False, household_flag=False),
                    "not_holds",
                ),
                _asserting(
                    _household("one", [_member(60)], False, household_flag=False),
                    False,
                ),
            ],
        ),
        # A local helper reads a name that no case gives (the engine may
        # derive it from the member list).
        (
            "helper_reads_an_unpinned_name",
            _module(
                f"count_where({R}, {PERSON_RULE}) >= 1 and household_is_large",
                declare="household_size",
            )
            + _derived("household_is_large", "Household", "household_size >= 2"),
            PERSON_CASES
            + [
                _household("none", [_member(30)], False),
                _household("one", [_member(60), _member(30)], True),
            ],
        ),
        # Another term compares with the same number as the count.
        (
            "other_term_uses_the_source_number",
            _module(f"count_where({R}, {PERSON_RULE}) >= 1 and household_size >= 1"),
            PERSON_CASES
            + [
                _household("none", [_member(59)], False, household_size=2),
                _household("one", [_member(60)], True, household_size=2),
            ],
        ),
        # Inverted shapes that keep the source operator inside.
        (
            "comparison_compared_with_false",
            _module(f"(count_where({R}, {PERSON_RULE}) >= 1) == False"),
            PERSON_CASES
            + [
                _household("none", [_member(59)], True),
                _household("one", [_member(60)], False),
            ],
        ),
        (
            "comparison_inside_a_conditional",
            _module(f"False if count_where({R}, {PERSON_RULE}) >= 1 else True"),
            PERSON_CASES
            + [
                _household("none", [_member(59)], True),
                _household("one", [_member(60)], False),
            ],
        ),
        # Right shape, but the rule is False inside the source interval.
        (
            "inside_case_asserts_false",
            _module(),
            PERSON_CASES
            + [
                _household("none", [_member(59)], True),
                _household("one", [_member(60)], False),
            ],
        ),
        # Amount outputs are not truth values.
        (
            "amount_output",
            _module(),
            PERSON_CASES
            + [
                _asserting(_household("none", [_member(59)], False), 0),
                _asserting(_household("one", [_member(60)], False), 100),
            ],
        ),
        # A version that starts mid-month is not in effect at the month start.
        (
            "version_starts_after_the_period_start",
            _module().replace(
                "effective_from: '2026-08-01'", "effective_from: '2026-08-15'"
            ),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
        (
            "version_ended_before_the_period",
            _module().replace(
                "      - effective_from: '2026-08-01'\n",
                "      - effective_from: '2026-08-01'\n        effective_to: '2026-07-31'\n",
            ),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
    ],
)
def test_count_where_round_two_repros_stay_refused(label, content, cases):
    checks = _checks(content, cases)
    assert checks & {BOUNDARY, PAIR}, label


def test_count_where_and_term_constant_across_the_pair_is_witnessed():
    content = _module(
        f"count_where({R}, {PERSON_RULE}) >= elderly_member_minimum and household_flag"
    )
    cases = PERSON_CASES + [
        _household("none", [_member(59)], False, household_flag=True),
        _household("one", [_member(60)], True, household_flag=True),
    ]
    assert not _checks(content, cases) & {BOUNDARY, PAIR}


OTHER = "us-az:policies/des/faa5/synthetic-other/block-1"


@pytest.mark.parametrize(
    ("label", "content", "cases"),
    [
        # The predicate threshold is an imported parameter; members carry a
        # key named after it, which the engine does not read as a value.
        (
            "imported_predicate_threshold_given_as_member_key",
            _module(person_formula="person_service_years >= service_minimum_years"),
            [
                {
                    "name": name,
                    "period": "2026-08",
                    "input": {
                        f"{PREFIX}#input.person_service_years": years,
                        f"{OTHER}#service_minimum_years": 1,
                    },
                    "output": {
                        f"{PREFIX}#{PERSON_RULE}": "holds" if holds else "not_holds"
                    },
                }
                for name, years, holds in (("y0", 0, False), ("y5", 5, True))
            ]
            + [
                _household(
                    name,
                    [
                        {
                            f"{PREFIX}#input.person_service_years": years,
                            f"{OTHER}#service_minimum_years": 1,
                        }
                    ],
                    holds,
                )
                for name, years, holds in (("none", 0, False), ("one", 5, True))
            ],
        ),
        # A rest term names an imported rule; the cases carry a key named
        # after it, which the engine does not read as a value.
        (
            "imported_rest_term_given_as_case_key",
            _module(f"count_where({R}, {PERSON_RULE}) >= 1 and household_is_large"),
            PERSON_CASES
            + [
                {
                    **_household(name, members, holds),
                    "input": {
                        f"{PREFIX}#relation.member_of_household": members,
                        f"{OTHER}#household_is_large": True,
                    },
                }
                for name, members, holds in (
                    ("none", [_member(59)], False),
                    ("one", [_member(60)], True),
                )
            ],
        ),
        # Member keys without the module's input id.
        (
            "bare_member_keys",
            _module(),
            PERSON_CASES
            + [
                _household("none", [{"person_age": 59}], False),
                _household("one", [{"person_age": 60}], True),
            ],
        ),
        # The predicate is not a Person rule.
        (
            "predicate_not_a_person_rule",
            _module().replace(
                f"  - name: {PERSON_RULE}\n    kind: derived\n    entity: Person",
                f"  - name: {PERSON_RULE}\n    kind: derived\n    entity: Household",
            ),
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
    ],
)
def test_count_where_round_three_repros_stay_refused(label, content, cases):
    checks = _checks(content, cases)
    assert checks & {BOUNDARY, PAIR}, label


# A count of one ("more than one member", "at least one member") that is one
# alternative of a wider condition.
RESIDENT_RULE = "person_is_resident"
ALL_RESIDENTS = f"count_where({R}, {RESIDENT_RULE}) == len({R})"


SENIOR_COPY = "person_is_senior"


def _count_of_one_checks(sentence, count_formula, cases, extra_rules=""):
    content = (
        _module(count_formula, declare="person_is_long_term_resident")
        + _derived(RESIDENT_RULE, "Person", "person_is_long_term_resident")
        + _derived(SENIOR_COPY, "Person", PERSON_FORMULA)
        + extra_rules
    ).replace(SENTENCE, sentence)
    return _checks(content, cases, source=f"Asset limits.\n\n{sentence}\n")


def _resident(age, resident):
    return _member(age, person_is_long_term_resident=resident)


MORE_THAN_ONE = (
    "A household with more than one member who is age 60 or older, or with a "
    "household flag, qualifies for the higher asset limit."
)
ALL_OR_AT_LEAST_ONE = (
    "A household in which all members are long-term residents, or in which at "
    "least one member is age 60 or older, qualifies for the higher asset limit."
)
ALL_OR_AT_LEAST_ONE_CASES = PERSON_CASES + [
    _household("none", [_resident(30, True), _resident(59, False)], False),
    _household("one", [_resident(30, True), _resident(60, False)], True),
]


def test_more_than_one_member_in_an_or_condition_is_witnessed():
    cases = PERSON_CASES + [
        _household("one", [_member(60), _member(30)], False, household_flag=False),
        _household("two", [_member(60), _member(61)], True, household_flag=False),
    ]
    checks = _count_of_one_checks(
        MORE_THAN_ONE, f"count_where({R}, {PERSON_RULE}) > 1 or household_flag", cases
    )
    assert BOUNDARY not in checks


def test_at_least_one_member_beside_an_evaluated_member_count_is_witnessed():
    """The other operand counts members too; it is false in both cases."""

    checks = _count_of_one_checks(
        ALL_OR_AT_LEAST_ONE,
        f"{ALL_RESIDENTS} or count_where({R}, {PERSON_RULE}) >= 1",
        ALL_OR_AT_LEAST_ONE_CASES,
    )
    assert BOUNDARY not in checks


def test_an_ordinal_in_a_name_is_not_a_second_count_of_one():
    sentence = (
        "A household with at least one member who is age 60 or older and in the "
        "Seniors First program qualifies for the higher asset limit."
    )
    content = _module().replace(SENTENCE, sentence)
    checks = _checks(
        content, PERSON_CASES + NONE_ONE, source=f"Asset limits.\n\n{sentence}\n"
    )
    assert BOUNDARY not in checks


@pytest.mark.parametrize(
    ("label", "sentence", "count_formula", "cases"),
    [
        # The cases never put the count at one.
        (
            "never_at_one",
            MORE_THAN_ONE,
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
                _household(
                    "three",
                    [_member(60), _member(61), _member(62)],
                    True,
                    household_flag=False,
                ),
            ],
        ),
        # The cases never cross one: both are at zero or one.
        (
            "never_across_one",
            MORE_THAN_ONE,
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "none", [_member(59), _member(30)], False, household_flag=False
                ),
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
            ],
        ),
        # "more than one" encoded as "at least one".
        (
            "wrong_operator_in_or",
            MORE_THAN_ONE,
            f"count_where({R}, {PERSON_RULE}) >= 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "none", [_member(59), _member(30)], False, household_flag=False
                ),
                _household(
                    "one", [_member(60), _member(30)], True, household_flag=False
                ),
            ],
        ),
        # The other member count is true in the case at one: it, not the
        # count comparison, decides that output.
        (
            "other_member_count_not_neutral",
            ALL_OR_AT_LEAST_ONE,
            f"{ALL_RESIDENTS} or count_where({R}, {PERSON_RULE}) >= 1",
            PERSON_CASES
            + [
                _household("none", [_resident(30, True), _resident(59, False)], False),
                _household("one", [_resident(30, True), _resident(60, True)], True),
            ],
        ),
        # Two member counts compare with the source number: which one the
        # boundary names is open.
        (
            "two_counts_at_the_source_number",
            ALL_OR_AT_LEAST_ONE,
            f"count_where({R}, {RESIDENT_RULE}) >= 1 "
            f"or count_where({R}, {PERSON_RULE}) >= 1",
            ALL_OR_AT_LEAST_ONE_CASES,
        ),
        # A second bound on the same count is not an independent operand.
        (
            "same_rule_second_bound",
            MORE_THAN_ONE,
            f"count_where({R}, {PERSON_RULE}) > 1 "
            f"and count_where({R}, {PERSON_RULE}) <= 5",
            PERSON_CASES
            + [
                _household("one", [_member(60), _member(30)], False),
                _household("two", [_member(60), _member(61)], True),
            ],
        ),
        # A renamed copy of the counted rule (it reads the same member input)
        # puts a second bound on the same count.
        (
            "renamed_rule_second_bound_len",
            MORE_THAN_ONE,
            f"count_where({R}, {PERSON_RULE}) > 1 "
            f"and count_where({R}, {SENIOR_COPY}) < len({R})",
            PERSON_CASES
            + [
                _household("one", [_member(60), _member(30)], False),
                _household("two", [_member(60), _member(61), _member(30)], True),
            ],
        ),
        (
            "renamed_rule_second_bound_number",
            MORE_THAN_ONE,
            f"count_where({R}, {PERSON_RULE}) > 1 "
            f"and count_where({R}, {SENIOR_COPY}) <= 5",
            PERSON_CASES
            + [
                _household("one", [_member(60), _member(30)], False),
                _household("two", [_member(60), _member(61)], True),
            ],
        ),
        # "no more than one" / "not more than one" is a ceiling, not this
        # shape: the "or" form is not read.
        (
            "no_more_than_one",
            MORE_THAN_ONE.replace("more than one", "no more than one"),
            f"count_where({R}, {PERSON_RULE}) <= 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], True, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], False, household_flag=False
                ),
            ],
        ),
        (
            "not_more_than_one",
            MORE_THAN_ONE.replace("more than one", "not more than one"),
            f"count_where({R}, {PERSON_RULE}) <= 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], True, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], False, household_flag=False
                ),
            ],
        ),
        # "at least one of the following" selects; it is not this shape.
        (
            "at_least_one_of_the_following",
            "A household that meets at least one of the following conditions "
            "qualifies for the higher asset limit: a member is age 60 or older; "
            "a household flag.",
            f"count_where({R}, {PERSON_RULE}) >= 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "none", [_member(59), _member(30)], False, household_flag=False
                ),
                _household(
                    "one", [_member(60), _member(30)], True, household_flag=False
                ),
            ],
        ),
        # A negation or exception cue earlier in the clause turns the side of
        # the count around: not this shape.
        (
            "neither_nor_more_than_one",
            "A household with neither a household flag nor more than one member "
            "who is age 60 or older qualifies for the higher asset limit.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
        (
            "unless_more_than_one",
            "A household qualifies for the higher asset limit unless it has more "
            "than one member who is age 60 or older, or a household flag.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
        # Any negation or exception cue before the comparator in the branch
        # (also across a colon or a line break) is not this shape.
        (
            "other_than_more_than_one",
            "Other than a household with more than one member who is age 60 or older, or with a household flag, a household qualifies for the higher asset limit.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
        (
            "excluding_more_than_one",
            "A household qualifies for the higher asset limit, excluding a household with more than one member who is age 60 or older, or with a household flag.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
        (
            "does_not_have_colon_newline",
            "A household qualifies for the higher asset limit if it does not have:\nmore than one member who is age 60 or older, or a household flag.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
        (
            "lacks_more_than_one",
            "A household qualifies for the higher asset limit if it lacks more than one member who is age 60 or older, or a household flag.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
        (
            "fails_to_have_more_than_one",
            "A household that fails to have more than one member who is age 60 or older, or a household flag, qualifies for the higher asset limit.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
        # A run of spaces before "of the following" does not hide the "of".
        (
            "spaced_one_of_the_following",
            "A household that meets at least one    of the following conditions "
            "qualifies for the higher asset limit: a member is age 60 or older; "
            "a household flag.",
            f"count_where({R}, {PERSON_RULE}) >= 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "none", [_member(59), _member(30)], False, household_flag=False
                ),
                _household(
                    "one", [_member(60), _member(30)], True, household_flag=False
                ),
            ],
        ),
        # The other member count's own asserted cases contradict the
        # witness's evaluation of it.
        (
            "other_member_count_cases_disagree",
            ALL_OR_AT_LEAST_ONE,
            f"{ALL_RESIDENTS} or count_where({R}, {PERSON_RULE}) >= 1",
            ALL_OR_AT_LEAST_ONE_CASES
            + [
                {
                    "name": "resident_misasserted",
                    "period": "2026-08",
                    "input": {f"{PREFIX}#input.person_is_long_term_resident": True},
                    "output": {f"{PREFIX}#{RESIDENT_RULE}": "not_holds"},
                }
            ],
        ),
        # A negated operand: the side of the count is not read.
        (
            "negated_operand",
            MORE_THAN_ONE,
            f"count_where({R}, {PERSON_RULE}) > 1 or not household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=True
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=True
                ),
            ],
        ),
        # No count term: "one member" read as a yes/no fact.
        (
            "no_count_term",
            MORE_THAN_ONE,
            "household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=True
                ),
            ],
        ),
        # The "or" form is read for a count of one only: a count of two
        # stays as on main.
        (
            "count_of_two_in_or",
            MORE_THAN_ONE.replace("more than one", "more than two"),
            f"count_where({R}, {PERSON_RULE}) > 2 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "two", [_member(60), _member(61)], False, household_flag=False
                ),
                _household(
                    "three",
                    [_member(60), _member(61), _member(62)],
                    True,
                    household_flag=False,
                ),
            ],
        ),
        # "one" that is not a count of one ("one-third") gets no "or" form.
        (
            "one_third_is_not_a_count",
            "A household with more than one-third of its members age 60 or older, "
            "or with a household flag, qualifies for the higher asset limit.",
            f"count_where({R}, {PERSON_RULE}) > 1 or household_flag",
            PERSON_CASES
            + [
                _household(
                    "one", [_member(60), _member(30)], False, household_flag=False
                ),
                _household(
                    "two", [_member(60), _member(61)], True, household_flag=False
                ),
            ],
        ),
    ],
)
def test_count_of_one_twins_stay_refused(label, sentence, count_formula, cases):
    assert BOUNDARY in _count_of_one_checks(sentence, count_formula, cases), label


def test_one_third_is_not_a_count_of_one():
    from types import SimpleNamespace

    text = "more than one-third of its members"
    start = text.index("one-third")
    boundary = SimpleNamespace(
        value=1.0,
        start=start,
        end=start + len("one-third"),
        raw="one-third",
        has_rate_context=False,
    )
    assert sc._is_count_of_one_threshold(SimpleNamespace(text=text), boundary) is False


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a household with more than one member", True),
        ("a household with at least one member", True),
        ("a household with no more than one member", False),
        ("a household with not more than one member", False),
        ("a household meets at least one of the following", False),
        ("a household with one member", False),
        ("neither a flag nor more than one member", False),
        ("it does not qualify unless it has more than one member", False),
        ("a household that doesn't have more than one member", False),
        ("at least one    of the following", False),
        ("no flag. A household with more than one member", False),
        ("other than a household with more than one member", False),
        ("excluding a household with more than one member", False),
        ("if it does not have:\nmore than one member", False),
        ("it lacks more than one member", False),
        ("it fails to have more than one member", False),
        ("it cannot have more than one member", False),
        ("another household with more than one member", True),
    ],
)
def test_count_of_one_shape(text, expected):
    from types import SimpleNamespace

    start = text.index("one")
    boundary = SimpleNamespace(
        value=1.0, start=start, end=start + 3, raw="one", has_rate_context=False
    )
    assert sc._is_count_of_one_threshold(SimpleNamespace(text=text), boundary) is (
        expected
    )


@pytest.mark.parametrize(
    ("sentence", "minimum", "cases"),
    [
        # An ordinal beside a count of one does not hide a second cardinal one.
        (
            "A household with at least one member who is age 60 or older and in "
            "the Seniors First program, and one adult who signs the application, "
            "qualifies for the higher asset limit.",
            1,
            PERSON_CASES + NONE_ONE,
        ),
        # The ordinal discount is for a count of one only: "Second" still
        # makes a count of two ambiguous.
        (
            "A household with at least two members who are age 60 or older and in "
            "the Seniors Second program qualifies for the higher asset limit.",
            2,
            PERSON_CASES
            + [
                _household("one", [_member(60), _member(30)], False),
                _household("two", [_member(60), _member(61)], True),
            ],
        ),
    ],
)
def test_ordinal_discount_twins_stay_refused(sentence, minimum, cases):
    content = _module(f"count_where({R}, {PERSON_RULE}) >= {minimum}").replace(
        SENTENCE, sentence
    )
    checks = _checks(content, cases, source=f"Asset limits.\n\n{sentence}\n")
    assert BOUNDARY in checks
