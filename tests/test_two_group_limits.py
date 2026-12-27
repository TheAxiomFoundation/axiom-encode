"""The question whether a yes/no gives two printed amounts to the right groups.

The rules and sentences here are made up.
"""

import re

import pytest
import yaml

from axiom_encode.checks import get_check
from axiom_encode.harness import two_group_limits
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text as extract_numbers,
)
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "policies/fns/synthetic-handbook/page-9"
PREFIX = f"us:{MODULE}"
QUESTION = "complete-source-unit:tests/limit-for-each-group"
MONTHLY = {"entity": "Household", "period": "Month"}
SOURCE = (
    "The resources of a household will not exceed $3,000, except that, for a household "
    "with a member age 60 or older, the resources will not exceed $4,750."
)
R = "household_resources"
WITHIN = f"if has_older: {R} <= higher_limit else: {R} <= lower_limit"
TURNED = f"if has_older: {R} <= lower_limit else: {R} <= higher_limit"


def rule(name, formula, dtype="Judgment", kind="derived", **fields):
    source = {"corpus_citation_path": CITATION, "excerpt": SOURCE}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    return {
        "name": name,
        "kind": kind,
        **(MONTHLY if kind == "derived" else {}),
        "dtype": dtype,
        **({"unit": "USD"} if dtype == "Money" else {}),
        "source": "synthetic",
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{"effective_from": "2026-01-01", "formula": str(formula)}],
        **fields,
    }


def module(*rules, limits=(3000, 4750)):
    return {
        "format": "rulespec/v1",
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [
            {"name": R, **MONTHLY, "dtype": "Money", "unit": "USD"},
            {"name": "has_older", **MONTHLY, "dtype": "Boolean"},
        ],
        "rules": [
            rule("lower_limit", limits[0], "Money", "parameter"),
            rule("higher_limit", limits[1], "Money", "parameter"),
            {"name": "member_of_household", "kind": "data_relation"},
            *rules,
        ],
    }


def ask(*rules, source=SOURCE, **fields):
    return [
        text.removeprefix("[complete-source-unit:tests] A question for the reviewer: ")
        for _condition, text in two_group_limits.limit_questions(
            module(*rules, **fields), source, extract_numbers
        )
    ]


@pytest.mark.parametrize(
    ("formula", "yes", "no"),
    [
        ("if has_older: higher_limit else: lower_limit", "4,750", "3,000"),
        ("if has_older: lower_limit else: higher_limit", "3,000", "4,750"),
        ("if has_older:\n  4_750\nelse:\n  3000", "4,750", "3,000"),
        ('if has_older """or not""": 4750 else: 3000', "4,750", "3,000"),
        ("match has_older:\n  true => 4750\n  false => 3000", "4,750", "3,000"),
        ("match has_older:\n  false => 3000\n  true => 4750", "4,750", "3,000"),
        (WITHIN, "4,750", "3,000"),
        (f"{R} <= (if has_older: 4750 else: 3000)", "4,750", "3,000"),
        (f"if age > 6: 9000 else: ({WITHIN})", "4,750", "3,000"),
        (
            "if age > 6:\n  9000\nelif has_older:\n  4750\nelse:\n  3000",
            "4,750",
            "3,000",
        ),
        ("(if age > 6: 1 else: 2) + (if has_older: 4750 else: 3000)", "4,750", "3,000"),
        ("if has_older: max(4750, aid) else: max(3000, aid)", "4,750", "3,000"),
        ("if has_older: max(0, 4750 - aid) else: 3000 * 1", "4,750", "3,000"),
        (
            f"registers or (has_older and {R} <= 4750 or not has_older and {R} <= 3000)",
            "4,750",
            "3,000",
        ),
    ],
)
def test_the_question_shows_what_the_rule_does_and_what_the_source_says(
    formula, yes, no
):
    assert ask(rule("limit", formula)) == [
        f"`limit` takes {yes} for a yes of `has_older` and {no} for a no. The source "
        f"says: `{SOURCE}`. Is it this way round?"
    ]


@pytest.mark.parametrize(
    "condition", ["not has_older", "has_older or has_disabled", "a and not b"]
)
def test_a_yes_no_may_be_joined(condition):
    (asked,) = ask(rule("limit", f"if {condition}: 4750 else: 3000"))
    assert f"takes 4,750 for a yes of `{condition}` and 3,000 for a no" in asked


@pytest.mark.parametrize(
    "formula",
    [
        "if has_older: 4750 else: 9000",
        "if has_older: 9000 else: 3000",
        "if has_older: 4750 else: 4750",
        "if has_older: 4750 else: 0",
        "if has_older: 4750 + 3000 * size else: 3000",
        "if has_older: 4750 + 3000 * size else: 4750",
        "if age >= 60: 4750 else: 3000",
        "match size:\n  1 => 3000\n  2 => 4750",
        "match size:\n  1 => 3000",
        f"(has_older and {R} <= 4750) or (registers and {R} <= 3000)",
        f"(has_older or {R} <= 4750) and (not has_older or {R} <= 3000)",
        "if has_older: ( else: 3000",
    ],
)
def test_nothing_is_asked_about_other_formulas(formula):
    assert ask(rule("limit", formula)) == []


def test_the_source_is_read_only_where_a_rule_has_a_choice():
    questions = two_group_limits.limit_questions(module(), SOURCE, fails)
    assert questions == []


@pytest.mark.parametrize(
    ("source", "limits", "told"),
    [
        ("At most 100 percent, but 130 percent with a child.", (100, 130), "130"),
        ("At most 90 percent, but 130 percent with a child.", (0.9, 1.3), "1.3"),
    ],
)
def test_percentages_are_read(source, limits, told):
    (asked,) = ask(rule("meets_test", WITHIN), source=source, limits=limits)
    assert f"takes {told} for a yes" in asked


def sentences(source):
    (asked,) = ask(rule("meets_test", WITHIN), source=source)
    return re.findall("`([^`]*)`", asked.split("The source says: ")[1])


def test_a_sentence_with_both_amounts_comes_before_others():
    fund = "A burial fund of up to $3,000 is left out, or one of $4,750 by contract"
    assert sentences(f"Up to $3,000 is left out. {SOURCE}") == [SOURCE]
    assert sentences(f"Up to $3,000 is left out. {fund}. {SOURCE}") == [f"{fund}."]


def test_each_amount_may_stand_in_a_sentence_of_its_own():
    older = "With an `older` member (Sec. 271.2, P.L. 104-193), up to $4,750."
    others = "Or else, up to $3,000."
    assert sentences(f"{others} Loans don't count. {older} Or $3,000.") == [
        older.replace("`", "'"),
        others,
    ]
    assert sentences("Limits\n\n$3,000 for others\n\n$4,750 with a child\n\n") == [
        "$4,750 with a child",
        "$3,000 for others",
    ]
    assert sentences("(a) up to $3,000;\n(b) with a child, $4,750; or\n(c) none") == [
        "(b) with a child, $4,750; or",
        "(a) up to $3,000;",
    ]


def test_a_long_sentence_is_cut_around_each_amount():
    more = "and so on " * 200
    higher, lower = sentences(f"{more}up to $3,000 {more}up to $4,750 {more}")
    assert "$4,750" in higher and "$3,000" in lower
    assert max(len(higher), len(lower)) <= 800


def test_the_last_version_counts():
    versions = [
        {"effective_from": "2025-01-01", "formula": "if has_older: 3000 else: 4750"},
        {"effective_from": "2027-01-01", "formula": "if has_older: 4750 else: 3000"},
        {"effective_from": "2026-01-01", "formula": "if has_older: 3000 else: 4750"},
    ]
    (asked,) = ask(rule("limit", "", versions=versions))
    assert asked.startswith("`limit` takes 4,750 for a yes")


def test_at_most_five_questions_are_asked():
    rules = [rule(f"limit_{n}", "if has_older: 4750 else: 3000") for n in range(6)]
    assert [text[:9] for text in ask(*rules)] == [f"`limit_{n}`" for n in range(5)]


def fails(*args):
    raise RecursionError


@pytest.mark.parametrize("formula", [WITHIN, TURNED])
def test_the_question_changes_no_other_finding(formula, monkeypatch):
    payload = module(rule("meets_test", formula))
    # A number that is too large to read stops nothing.
    payload["rules"].append(rule("largest", "1e9999999", "Money", "parameter"))
    cases = [
        {
            "name": f"{resources} {older}",
            "period": {
                "period_kind": "month",
                "start": "2027-01-01",
                "end": "2027-01-31",
            },
            "input": {
                f"{PREFIX}#input.{R}": resources,
                f"{PREFIX}#input.has_older": older,
            },
            "output": {
                f"{PREFIX}#meets_test": "holds"
                if resources <= (4750 if older is (formula == WITHIN) else 3000)
                else "not_holds"
            },
        }
        for resources in (2999, 3000, 3001, 4749, 4750, 4751)
        for older in (True, False)
    ]

    def findings():
        result = replay_case(
            ReplayCase(
                case_id="two-group-limits",
                run_id="synthetic",
                citation=CITATION,
                module_path=f"{MODULE}.yaml",
                candidate=yaml.safe_dump(payload, sort_keys=False),
                tests=yaml.safe_dump(cases, sort_keys=False),
                source=SOURCE,
                source_metadata=None,
                policy_prefix="us",
            )
        )
        assert result["error"] is None, result
        return result["issues"], result["advisory"]

    issues, advisory = findings()
    assert [note.check for note in advisory] == [QUESTION]
    # The same without the question, and with one that fails.
    for instead in (lambda *args: [], fails):
        monkeypatch.setattr(two_group_limits, "limit_questions", instead)
        assert findings() == (issues, [])


def test_the_question_is_for_the_reviewer():
    assert get_check(QUESTION).enforcement == "advisory"
