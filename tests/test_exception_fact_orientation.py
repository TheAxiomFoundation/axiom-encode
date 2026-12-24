"""A rule that makes a source exception a requirement is refused.

In "A unless C" and in "A if B, unless C", A must be possible while C is false. The
exception-pair check refuses a rule whose formula can't give A then, whatever pairs
the test cases show. The sentences are constructed. "A if B, unless C" is the sentence of
issue 2838; "no ... shall be valid, except X or Y" has the shape of a state statute
whose reversed rule the check accepted.
"""

from __future__ import annotations

import itertools

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import exception_fact_orientation as orientation
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/regulation/99/9999/7"
MODULE = "us:regulations/99/9999/7"
B = "is_resident"
C = "confined_to_public_institution"
RESIDENT = "the person is a resident"
CONFINED = "the person is confined to a public institution"

IF_FIRST = f"If {RESIDENT}, a person is entitled to the supplement unless {CONFINED}."
CLAIM_FIRST = (
    f"A person is entitled to the supplement if {RESIDENT}, unless {CONFINED}."
)
CLAIM_FIRST_EXCEPT = (
    f"A person is entitled to the supplement if {RESIDENT}, except if {CONFINED}."
)
UNLESS_FIRST = (
    f"Unless {CONFINED}, a person is entitled to the supplement if {RESIDENT}."
)

WAIVES = "agreement_waives_chapter_rights"
SUPPORT = "agreement_satisfies_child_support_obligations"
RECOVERY = "agreement_specifies_withholding_for_uncollected_overissuance"
NO_WAIVER = (
    "No agreement to waive chapter rights shall be valid, except an agreement to "
    "satisfy child support obligations or an agreement that specifies withholding "
    "for an uncollected overissuance."
)


def _module(name, formula, inputs, helper=None) -> str:
    fact = {"entity": "Person", "dtype": "Boolean", "period": "Month"}
    rules = [(name, formula), *([helper] if helper else [])]
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [{"name": item, **fact} for item in inputs],
            "rules": [
                {
                    "name": rule_name,
                    "kind": "derived",
                    "entity": "Person",
                    "dtype": "Judgment",
                    "period": "Month",
                    "source": CITATION,
                    "versions": [{"effective_from": "2025-01-01", "formula": text}],
                }
                for rule_name, text in rules
            ],
        },
        sort_keys=False,
    )


def _findings(source, name, formula, inputs, rows, helper=None) -> list[str]:
    """The pair check's findings for a rule with cases that match the rule."""

    cases = []
    for row in rows:
        facts = dict(zip(inputs, row, strict=True))
        known = {**facts, helper[0]: eval(helper[1], {}, facts)} if helper else facts
        holds = eval(formula, {}, known)  # noqa: S307 - constructed formulas only
        cases.append(
            {
                "name": "_".join(str(int(value)) for value in row),
                "period": "2025-01",
                "input": {f"{MODULE}#input.{key}": val for key, val in facts.items()},
                "output": {f"{MODULE}#{name}": "holds" if holds else "not_holds"},
            }
        )
    analysis = sc.analyze_complete_source_unit(
        _module(name, formula, inputs, helper),
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [
        str(issue)
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


def _refused(*args, **kwargs) -> bool:
    return bool(_findings(*args, **kwargs))


ALL_FOUR = tuple(itertools.product((True, False), repeat=2))
ALL_EIGHT = tuple(itertools.product((True, False), repeat=3))


@pytest.mark.parametrize(
    "source", [IF_FIRST, CLAIM_FIRST, CLAIM_FIRST_EXCEPT, UNLESS_FIRST]
)
def test_reversed_unless_is_refused_in_each_word_order(source):
    formula = f"{B} and {C}"
    assert _refused(source, "entitled_to_supplement", formula, (B, C), ALL_FOUR)


@pytest.mark.parametrize("source", [IF_FIRST, CLAIM_FIRST_EXCEPT, UNLESS_FIRST])
def test_right_unless_rule_keeps_its_verdict(source):
    formula = f"{B} and not {C}"
    assert not _refused(source, "entitled_to_supplement", formula, (B, C), ALL_FOUR)


@pytest.mark.parametrize("source", [CLAIM_FIRST, UNLESS_FIRST])
def test_exception_that_excuses_the_condition_keeps_its_verdict(source):
    """ "unless" can also excuse B ("..., unless the alien is a refugee"): B or C."""

    formula = f"{B} or {C}"
    assert not _refused(source, "entitled_to_supplement", formula, (B, C), ALL_FOUR)


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(ALL_EIGHT, id="all-cases"),
        pytest.param(
            tuple(row for row in ALL_EIGHT if row != (True, False, False)),
            id="without-the-case-that-contradicts-the-source",
        ),
    ],
)
@pytest.mark.parametrize(
    ("first", "second"), [("", "not "), ("not ", ""), ("", "")], ids=str
)
def test_one_exception_pair_does_not_cover_a_reversed_second_exception(
    first, second, rows
):
    formula = f"{WAIVES} and {first}{SUPPORT} and {second}{RECOVERY}"
    assert _refused(
        NO_WAIVER, "waiver_invalid", formula, (WAIVES, SUPPORT, RECOVERY), rows
    )


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(ALL_EIGHT, id="all-cases"),
        pytest.param(
            ((True, False, False), (True, True, False), (True, False, True)),
            id="one-case-for-each-exception",
        ),
    ],
)
def test_right_rule_with_two_exceptions_keeps_its_verdict(rows):
    formula = f"{WAIVES} and not {SUPPORT} and not {RECOVERY}"
    facts = (WAIVES, SUPPORT, RECOVERY)
    assert not _refused(NO_WAIVER, "waiver_invalid", formula, facts, rows)


STRIKE, MOVED, APPLIED = "on_strike", "transferred_resources", "completed_interview"
ELIGIBLE = "A household is eligible for assistance"


@pytest.mark.parametrize(("formula", "fact"), [("barred", None), ("not barred", C)])
def test_a_reversed_fact_is_found_through_a_helper_rule(formula, fact):
    def rule(name, text):
        return {"name": name, "dtype": "Judgment", "versions": [{"formula": text}]}

    rules = {
        "entitled": rule("entitled", f"{B} and {formula}"),
        "barred": rule("barred", f"not {C}"),
    }
    found = orientation.required_exception_fact(
        CLAIM_FIRST, "entitled", [C], requirement="enable", principal_rules=rules
    )
    assert found == fact


HOSPITAL = "in_hospital"
BARRED_SOURCE = (
    f"A person is eligible unless {CONFINED}, other than a person in a hospital."
)


@pytest.mark.parametrize(
    ("output", "helper"),
    [
        ("person_barred_from_assistance", None),
        ("assistance_denied", None),
        ("eligibility_lost", None),
        ("person_eligible", "barred_by_rule"),
    ],
)
def test_an_output_that_states_the_bar_is_not_reversed(output, helper):
    bar = f"{C} and not {HOSPITAL}"
    found = _findings(
        BARRED_SOURCE,
        output,
        f"not {helper}" if helper else bar,
        (C, HOSPITAL),
        ALL_FOUR,
        helper=(helper, bar) if helper else None,
    )
    assert not any("sentence's main effect" in text for text in found)


@pytest.mark.parametrize(
    ("output", "fact"), [("benefits_paid", None), ("benefits_payment_denied", MOVED)]
)
def test_a_denial_is_only_read_with_an_output_that_states_it(output, fact):
    text = "No benefits may be paid, except if the household has transferred resources."
    rules = {
        output: {
            "name": output,
            "dtype": "Judgment",
            "versions": [{"formula": f"{APPLIED} and {MOVED}"}],
        }
    }
    found = orientation.required_exception_fact(
        text, output, [MOVED], requirement="exclude", principal_rules=rules
    )
    assert found == fact


def test_a_first_exception_after_a_heading_is_read():
    text = f"In general Unless {CONFINED}, a person is not entitled."
    part = orientation.exception_part(text, requirement="enable")
    assert part == (f"Unless {CONFINED}", False)


def test_every_version_of_a_rule_and_of_a_helper_is_read():
    def rule(name, *formulas):
        return {
            "name": name,
            "dtype": "Judgment",
            "versions": [{"formula": formula} for formula in formulas],
        }

    def found(*rules):
        return orientation.required_exception_fact(
            CLAIM_FIRST,
            "entitled",
            [C],
            requirement="enable",
            principal_rules={item["name"]: item for item in rules},
        )

    wrong, right = f"{B} and {C}", f"{B} and not {C}"
    assert found(rule("entitled", wrong)) == C
    assert found(rule("entitled", wrong, wrong)) == C
    assert found(rule("entitled", wrong, right)) is None
    assert found(rule("entitled", "helper"), rule("helper", wrong)) == C
    assert found(rule("entitled", "helper"), rule("helper", wrong, right)) is None


def test_a_long_helper_chain_counts_as_free():
    rules = {
        f"h{level}": {
            "dtype": "Judgment",
            "versions": [{"formula": f"h{level + 1} and h{level + 1}"}],
        }
        for level in range(40)
    }
    rules["h40"] = {"dtype": "Judgment", "versions": [{"formula": "x"}]}
    assert orientation._possible_values("h0", "x", rules, ()) == BOTH
    assert orientation._possible_values("h38", "x", rules, ()) == F


def test_the_finding_names_the_rule_and_the_fact():
    formula = f"{B} and {C}"
    (message,) = _findings(
        CLAIM_FIRST, "entitled_to_supplement", formula, (B, C), ALL_FOUR
    )
    assert "Rule `entitled_to_supplement`" in message
    assert f"while `{C}` is true" in message


@pytest.mark.parametrize(
    ("source", "formula", "rows"),
    [
        pytest.param(
            f"{ELIGIBLE} unless the household is on strike, provided that the "
            "household has completed an interview.",
            f"not {STRIKE} and {APPLIED}",
            None,
            id="condition-after-a-comma",
        ),
        pytest.param(
            f"{ELIGIBLE} unless the household is on strike, and the household has "
            "completed an interview.",
            f"not {STRIKE} and {APPLIED}",
            None,
            id="second-requirement",
        ),
        pytest.param(
            "All households except households on strike must have completed an "
            "interview.",
            f"not {STRIKE} and {APPLIED}",
            None,
            id="exception-inside-the-subject",
        ),
        pytest.param(
            f"{ELIGIBLE} if it is not on strike, except that the household must have "
            "completed an interview.",
            f"not {STRIKE} and {APPLIED}",
            None,
            id="except-that-adds-a-requirement",
        ),
        pytest.param(
            f"{ELIGIBLE} unless the household is on strike and transferred resources.",
            f"not ({STRIKE} and {MOVED})",
            ((True, True), (False, True)),
            id="one-case-absent",
        ),
    ],
)
def test_right_rule_is_no_finding_of_this_check(source, formula, rows):
    facts = (STRIKE, MOVED if MOVED in formula else APPLIED)
    args = (source, "household_eligible", formula, facts, rows or ALL_FOUR)
    assert not any("sentence's main effect" in text for text in _findings(*args))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"Entitled if {RESIDENT}.", None),
        (f"Unless {CONFINED} a person is entitled.", None),
        ("A person is entitled, except as provided in paragraph (B).", None),
        ("A person is entitled, except that the person must apply.", None),
        ("Benefits are not available, except to a person in a hospital.", None),
        (UNLESS_FIRST, (f"Unless {CONFINED}", True)),
        (CLAIM_FIRST, (f"unless {CONFINED}", True)),
        (CLAIM_FIRST_EXCEPT, (f"except if {CONFINED}", True)),
        (f"A person is not entitled unless {CONFINED}.", (f"unless {CONFINED}", False)),
        (
            f"Except as provided in (b), a person is entitled unless {CONFINED}.",
            (f"unless {CONFINED}", True),
        ),
    ],
)
def test_exception_part_and_main_effect(text, expected):
    requirement = sc._source_exception_effect_requirement(text)
    assert orientation.exception_part(text, requirement=requirement) == expected


@pytest.mark.parametrize(
    ("text", "exception"),
    [
        (f"It is paid unless {CONFINED}; the State pays.", f"unless {CONFINED}"),
        (f"It is paid unless {CONFINED}. The State pays.", f"unless {CONFINED}"),
        (f"It is paid unless {CONFINED}, the State pays.", f"unless {CONFINED}"),
        (f"It is paid unless {CONFINED} when it is due.", f"unless {CONFINED}"),
        (f"It is paid unless {CONFINED} if it is due.", f"unless {CONFINED}"),
        (f"(A) In general Unless {CONFINED}, it is paid.", f"Unless {CONFINED}"),
        ("All (except aliens) who apply are paid.", "except aliens"),
        ("All persons except aliens must apply.", "except aliens"),
        (
            "It is valid, except an agreement on support, as amended, or a plan, "
            "which the State approved, the rest is void.",
            "except an agreement on support, as amended, or a plan, which the State "
            "approved",
        ),
    ],
)
def test_exception_part_ends_where_the_exception_ends(text, exception):
    part = orientation.exception_part(text, requirement="exclude")
    assert part == (exception, True)


@pytest.mark.parametrize(
    ("name", "exception", "named"),
    [
        (C, f"unless {CONFINED}", True),
        ("person_not_confined_to_public_institution", f"unless {CONFINED}", False),
        (
            "tests_met_except_confined_to_public_institution",
            f"unless {CONFINED}",
            False,
        ),
        (C, f"unless {CONFINED} for less than a month", False),
        ("household_responds_to_request", "unless it fails to respond to it", False),
        ("resources_within_resource_limit", "unless resources pass the limit", False),
        # The name of the exception's subject isn't the exception.
        ("is_applicant_or_client", "unless the applicant or client prefers it", False),
        ("is_applicant_or_client", "unless the applicant or client is paid", False),
        # One shared word isn't enough for a name with two.
        ("expired_confined_to_public_institution", f"unless {CONFINED}", False),
        (C, f"unless {CONFINED} other than a hospital", False),
        (
            "household_files_report_timely",
            "unless the household is on strike or files the report late",
            False,
        ),
        (
            "social_security_number_valid",
            "unless the social security number is invalid",
            False,
        ),
        (
            "resources_under_resource_limit",
            "unless it is over the resource limit",
            False,
        ),
        ("in_state_of_residence", "unless it is outside the state of residence", False),
        ("has_unearned_income", "unless it is the total income", False),
    ],
)
def test_only_a_plain_fact_names_the_exception(name, exception, named):
    clause = f"It is paid {exception}."
    assert orientation.names_exception(name, exception, clause) is named


def test_a_main_clause_fact_does_not_name_the_exception():
    shared = "unless there is child support"
    clause = f"Child support is counted {shared}."
    assert not orientation.names_exception("child_support", shared, clause)
    exception = NO_WAIVER[NO_WAIVER.index("except") :]
    assert orientation.names_exception(SUPPORT, exception, NO_WAIVER)
    assert not orientation.names_exception(WAIVES, exception, NO_WAIVER)


T, F = frozenset({True}), frozenset({False})
BOTH = T | F


@pytest.mark.parametrize(
    ("formula", "possible"),
    [
        ("x", F),
        ("not x", T),
        ("a and x", F),
        ("a and not x", BOTH),
        ("a or x", BOTH),
        ("a or not x", T),
        ("not (a and x)", T),
        ("a", BOTH),
        ("true", T),
        ("a and false", F),
        ("n > 3 and x", F),
        ("if x: a else: false", F),
        ("if a and x: false else: true", T),
        ("if x: a elif a: true else: false", BOTH),
        ("if a: x else: not x", BOTH),
        ("helper", F),
        ("not helper and a", BOTH),
        ("loops or x", BOTH),
        ("amount", BOTH),
        ("a ===", BOTH),
        ("a and (if a: true else: true)", BOTH),
    ],
)
def test_possible_values_while_one_fact_is_false(formula, possible):
    def rule(text, dtype="Judgment"):
        return {"dtype": dtype, "versions": [{"formula": text}]}

    rules = {
        "helper": rule("b and x"),
        "loops": rule("loops"),
        "amount": rule("x", "Money"),
    }
    assert orientation._possible_values(formula, "x", rules, ()) == possible


def test_a_pair_of_another_right_rule_still_covers_the_condition():
    class Pair:
        def __init__(self, rule_name):
            self.rule_name = rule_name
            self.selector_name = C

    class Clause:
        text = CLAIM_FIRST

    def rule(name, formula):
        return {
            "name": name,
            "dtype": "Judgment",
            "versions": [{"formula": formula}],
        }

    rules = {
        "entitled": rule("entitled", f"{B} and {C}"),
        "excused": rule("excused", f"{B} or {C}"),
        # Reversed too: its output is worded the other way round.
        "ineligible": rule("ineligible", f"not {B} or not {C}"),
    }
    clause = Clause()

    def found(*names, missing=()):
        return orientation.reversed_exceptions(
            {clause: [Pair(name) for name in names]}, missing, principal_rules=rules
        )

    assert clause in found("entitled")
    assert clause in found("entitled", "ineligible")
    assert not found("entitled", "excused")
    assert not found("entitled", missing=[clause])
    assert not found()
