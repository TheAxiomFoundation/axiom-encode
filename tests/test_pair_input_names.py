"""True names of the switched fact that the exception-pair check missed.

Made-up law and rules (#2968, #2944). Each sentence has its right rule next to
wrong ones: a reversed fact, an unrelated fact, or another paragraph's fact.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.harness import pair_input_names as names
from axiom_encode.harness import source_completeness as sc
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/statute/7/9999/a"
MODULE = "us:statutes/7/9999/a"


def _finding(source, rules, cases, where=CITATION):
    """The exception-pair finding, or ``None``; a rule is name -> (dtype, formula)."""

    names = {name: value for facts, _out in cases for name, value in facts.items()}
    module = {
        "format": "rulespec/v1",
        "module": {
            "summary": "Made-up law.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [
            {
                "name": name,
                "entity": "Person",
                "dtype": "Boolean" if isinstance(value, bool) else "Integer",
                "period": "Year",
            }
            for name, value in names.items()
        ],
        "rules": [
            {
                "name": name,
                "kind": "derived",
                "entity": "Person",
                "dtype": dtype,
                "period": "Year",
                "source": where,
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": CITATION,
                                    "excerpt": source,
                                },
                            }
                        ]
                    }
                },
                "versions": [{"effective_from": "2020-01-01", "formula": formula}],
            }
            for name, (dtype, formula) in rules.items()
        ],
    }
    truth = {True: "holds", False: "not_holds"}
    tests = [
        {
            "name": f"case_{index}",
            "period": "2021",
            "input": {f"{MODULE}#input.{name}": v for name, v in facts.items()},
            "output": {
                f"{MODULE}#{name}": truth[v] if isinstance(v, bool) else v
                for name, v in out.items()
            },
        }
        for index, (facts, out) in enumerate(cases)
    ]
    report = replay_case(
        ReplayCase(
            case_id="made-up",
            run_id="made-up",
            citation=CITATION,
            module_path="statutes/7/9999/a.yaml",
            candidate=yaml.safe_dump(module, sort_keys=False),
            tests=yaml.safe_dump(tests, sort_keys=False),
            source=source,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert report["error"] is None
    found = [i for i in report["issues"] if "paired positive/blocking" in i]
    return found[0] if found else None


def _supplement(condition, name, *, excluded):
    """A right module says "unless <condition>" with ``name`` false or true."""

    return _finding(
        f"A person is entitled to a supplement unless the person is {condition}.",
        {"entitled": ("Judgment", f"applied and {'not ' if excluded else ''}{name}")},
        [
            ({"applied": True, name: value}, {"entitled": value != excluded})
            for value in (False, True)
        ],
    )


@pytest.mark.parametrize(
    ("condition", "name", "right"),
    [
        ("a beneficiary", "is_beneficiary", True),
        ("a beneficiary", "is_beneficiary_under_regulation_57", True),
        ("a covered worker", "is_covered_worker_in_schedule_3a", True),
        ("a beneficiary under regulation 57", "is_beneficiary_under_regulation_57", True),
        # Another fact, one shared word, or a place the sentence contradicts.
        ("a beneficiary", "is_insured_under_regulation_57", False),
        ("a covered worker", "is_foreign_worker_under_regulation_57", False),
        ("a beneficiary", "is_beneficiary_with_regulation_57_debt", False),
    ],
)  # fmt: skip
def test_a_name_may_end_in_the_place_that_defines_its_term(condition, name, right):
    finding = _supplement(condition, name, excluded=True)
    assert (finding is None) is right
    if not right:
        assert f"The cases switch `{name}`, whose name isn't connected" in finding


def test_a_place_that_the_sentence_contradicts_stays_in_the_name():
    name = "is_beneficiary_under_regulation_57"
    short = names._name_without_defining_place
    assert short(name, "unless the person is a beneficiary") == "is_beneficiary"
    assert short(name, "a beneficiary under regulation 57") == "is_beneficiary"
    assert short(name, "a beneficiary under regulation 58") is None


def test_the_defining_place_does_not_excuse_a_reversed_rule():
    assert _supplement(
        "a beneficiary", "is_beneficiary_under_regulation_57", excluded=False
    )


DAYS = (
    "The days are counted as follows:\n"
    "(1) If 2 or more entitlement periods form 1 continuous period, the days are "
    "the days in the continuous period.\n"
    "(2) For an entitlement period to which paragraph (1) does not apply, the days "
    "are the days in the entitlement period.\n"
    "(3) If the person is insured, the insurer is notified."
)
JOINED = "two_or_more_entitlement_periods_form_one_continuous_period"


@pytest.mark.parametrize(
    ("name", "covered"),
    [
        (JOINED, True),
        (f"no_{JOINED}", True),
        ("person_is_insured", False),
        ("person_is_resident", False),
    ],
)
def test_a_name_may_state_what_the_cited_paragraph_says(name, covered):
    finding = _finding(
        DAYS,
        {"days": ("Integer", f"if {name}: joined_days else: period_days")},
        [
            (
                {"joined_days": 90, "period_days": 30, name: value},
                {"days": 90 if value else 30},
            )
            for value in (True, False)
        ],
        where="7 U.S.C. 9999(a)(2)",
    )
    # The rule is bound to paragraph (2) only, so (1) and (3) stay open.
    assert ("9999/a [exclude]: `(2)" not in finding) is covered


ENTITLED = DAYS.replace(
    "the days are the days in the entitlement period", "the person is entitled"
)


@pytest.mark.parametrize(
    ("formula", "covered"), [(f"not {JOINED}", True), (JOINED, False)]
)
def test_the_cited_paragraph_keeps_the_direction_of_a_yes_or_no_result(
    formula, covered
):
    finding = _finding(
        ENTITLED,
        {"entitled": ("Judgment", formula)},
        [
            ({JOINED: value}, {"entitled": value == (formula == JOINED)})
            for value in (True, False)
        ],
        where="7 U.S.C. 9999(a)(2)",
    )
    assert ("`(2)" not in finding) is covered


DISPUTE = (
    "Benefits shall not be paid for unemployment caused by a labor dispute. This "
    "section shall not apply if the individual is not participating in, financing "
    "or directly interested in the dispute."
)
NEITHER = "individual_neither_participates_finances_nor_is_directly_interested"
PLAIN = "individual_participates_finances_or_is_directly_interested"


@pytest.mark.parametrize(
    ("fact", "right"),
    [(f"not {NEITHER}", True), (NEITHER, False), (PLAIN, True), (f"not {PLAIN}", False)],
)  # fmt: skip
def test_neither_nor_in_a_name_is_a_negation(fact, right):
    name = fact.removeprefix("not ")
    finding = _finding(
        DISPUTE,
        {"disqualification_applies": ("Judgment", f"dispute and {fact}")},
        [
            (
                {"dispute": True, name: value},
                {"disqualification_applies": value == (fact == name)},
            )
            for value in (False, True)
        ],
    )
    assert (finding is None) is right


@pytest.mark.parametrize(
    ("text", "name", "active"),
    [
        ("if neither spouse is employed", "neither_spouse_is_employed", True),
        ("if neither spouse is employed", "spouse_is_employed", False),
        ("if the spouse is employed", "neither_spouse_is_employed", False),
        ("if the spouse is employed", "spouse_is_employed", True),
    ],
)
def test_neither_reads_alike_in_the_text_and_in_a_name(text, name, active):
    assert sc._source_exception_selector_active_value(text, name) is active


EMPLOYER = (
    "Benefits shall not be paid for unemployment caused by a labor dispute. This "
    "section shall not apply if the employer refused to conform to the agreement."
)
REFUSED = "employer_refused_to_conform_to_agreement"
HELPER = "nonconformity_precludes_labor_dispute_disqualification"


@pytest.mark.parametrize(
    ("fact", "helper", "blocked", "right"),
    [
        (REFUSED, "{0}", "not {1}", True),
        (REFUSED, "{0} and agreement_exists", "not {1}", True),
        # Reversed in the result, or another fact.
        (REFUSED, "{0}", "{1}", False),
        ("employer_is_insured", "{0}", "not {1}", False),
    ],
)
def test_a_helper_rule_carries_the_exception_of_its_input(fact, helper, blocked, right):
    helper = helper.format(fact)
    blocked = blocked.format(fact, HELPER)
    cases = []
    for value in (False, True):
        held = value != helper.startswith("not ")
        result = held != blocked.startswith("not ")
        facts = {"dispute": True, "agreement_exists": True, fact: value}
        cases.append((facts, {HELPER: held, "disqualification_applies": result}))
    rules = {
        HELPER: ("Judgment", helper),
        "disqualification_applies": ("Judgment", f"dispute and {blocked}"),
    }
    assert (_finding(EMPLOYER, rules, cases) is None) is right
    # Without the pair, the right module stays refused.
    assert _finding(EMPLOYER, rules, cases[:1])
