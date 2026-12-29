"""A clause that states no operation asks for no computed case; every stated one still does.

The rule was frozen before it was measured on refused units that it had not seen. These
tests hold its bytes, and made-up modules with the faults of the known-bad sets: a
computation that no case shows, a computed amount taken as an input, a wrong operator and
exchanged operands. Each known-bad module is refused, and it isn't refused when the guard
is off, so each test fails without the guard.
"""

from __future__ import annotations

import functools
import hashlib
import re
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import unstated_computation as uc
from axiom_encode.harness import unstated_computation_forms as forms
from axiom_encode.harness import unstated_computation_rule as rule
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"
CITATION = "us-va/manual/dss/synthetic/page-1"
PREFIX = "us-va:policies/dss/synthetic/page-1#"
MONEY = {"entity": "Household", "dtype": "Money", "period": "Month", "unit": "USD"}


# --- The frozen files ---------------------------------------------------------


def test_the_rule_is_the_frozen_file_but_for_one_import_line():
    shipped = Path(rule.__file__).read_bytes()
    line = b"from .unstated_computation_forms import mask\n"
    assert shipped.count(line) == 1
    frozen = shipped.replace(line, b"from forms import mask\n")
    assert (
        hashlib.sha256(frozen).hexdigest()
        == "9decc7a11162db2df9c91b41d8bdba461c59ae073ff8e44e777f9563d7ad9283"
    )


def test_the_forms_are_the_frozen_file_without_its_script_block():
    # The hash of the frozen file up to its ``__main__`` block, which held a local path.
    assert (
        hashlib.sha256(Path(forms.__file__).read_bytes()).hexdigest()
        == "216c091b26ba5111ed8a13d4cbb60e60d609dd9057ad6b1612a5f7db8c483f97"
    )


# --- Whole modules ------------------------------------------------------------


def _draft(sentence: str, formula: str, inputs, name="net_amount", citation=CITATION):
    def atom(path, kind):
        source = {"corpus_citation_path": citation, "excerpt": sentence}
        return {"path": path, "kind": kind, "source": source}

    atoms = [
        atom("versions[0].formula", "formula"),
        atom("versions[0].effective_from", "effective_period"),
    ]
    return {
        "format": "rulespec/v1",
        "module": {
            "source_verification": {"corpus_citation_path": citation},
            "summary": "A made-up page.",
        },
        "rules": [
            {
                "name": name,
                "kind": "derived",
                **MONEY,
                "source": "Made-up page",
                "metadata": {"proof": {"atoms": atoms}},
                "versions": [{"effective_from": "2026-01-01", "formula": formula}],
            }
        ],
        "inputs": [{"name": key, **MONEY} for key in inputs],
    }


def _case(inputs, value, name="net_amount"):
    return {
        "name": "case",
        "period": "2026-01",
        "input": {f"{PREFIX}input.{key}": item for key, item in inputs.items()},
        "output": {f"{PREFIX}{name}": value},
    }


def _refused(draft, cases, source) -> bool:
    citation = draft["module"]["source_verification"]["corpus_citation_path"]
    content = yaml.safe_dump(draft, sort_keys=False, allow_unicode=True)
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        content, extract_named_scalars=extract_named_scalar_occurrences
    )
    issues = sc.analyze_complete_source_unit(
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
    ).issues
    return UNWITNESSED in [issue.check for issue in issues]


# sentence, inputs, right formula and value, wrong operator, exchanged operands. ``None``
# stands for a fault that this check has never seen (test_the_older_gap_stays).
STATED = {
    "minus": (
        "The net amount is the gross income minus the rent.",
        {"gross_income": 900, "rent": 300},
        ("gross_income - rent", 600),
        ("gross_income + rent", 1200),
        None,
    ),
    "plus": (
        "The net amount is the earned income plus the unearned income.",
        {"earned_income": 900, "unearned_income": 300},
        ("earned_income + unearned_income", 1200),
        ("earned_income - unearned_income", 600),
        None,
    ),
    "percent of": (
        "The net amount is 20 percent of the gross income.",
        {"gross_income": 900},
        ("gross_income * 0.20", 180),
        None,
        None,
    ),
    "multiplied by": (
        "The weekly income is multiplied by 4.3.",
        {"weekly_income": 200},
        ("weekly_income * 4.3", 860),
        ("weekly_income / 4.3", 46.511628),
        None,
    ),
    "divided by": (
        "The net amount is the total cost divided by the number of owners.",
        {"total_cost": 900, "owner_count": 3},
        ("total_cost / owner_count", 300),
        ("total_cost * owner_count", 2700),
        None,
    ),
    "divided and rounded": (
        "The monthly hours are the allotment divided by the wage, rounded down to the "
        "nearest whole number.",
        {"allotment": 290, "wage": 12},
        ("floor(allotment / wage)", 24),
        ("floor(allotment * wage)", 3480),
        ("floor(wage / allotment)", 0),
    ),
    "sign": (
        "Net amount = gross income - rent.",
        {"gross_income": 900, "rent": 300},
        ("gross_income - rent", 600),
        ("gross_income + rent", 1200),
        None,
    ),
}


def _known_bad():
    for form, (text, inputs, right, wrong, exchanged) in STATED.items():
        zeros = dict.fromkeys(inputs, 0)
        if "/" not in right[0]:
            yield f"{form}: not shown", text, right[0], inputs, _case(zeros, 0)
        # The module takes the computed amount as an input.
        given = {"stated_amount": right[1]}
        yield f"{form}: skipped", text, "stated_amount", given, _case(given, right[1])
        if wrong:
            case = _case(inputs, wrong[1])
            yield f"{form}: wrong operator", text, wrong[0], inputs, case
        if exchanged:
            case = _case(inputs, exchanged[1])
            yield f"{form}: exchanged operands", text, exchanged[0], inputs, case


KNOWN_BAD = list(_known_bad())


@pytest.mark.parametrize(
    ("text", "formula", "inputs", "case"),
    [row[1:] for row in KNOWN_BAD],
    ids=[row[0] for row in KNOWN_BAD],
)
def test_a_known_bad_module_is_refused_only_with_the_guard(
    text, formula, inputs, case, monkeypatch
):
    draft = _draft(text, formula, inputs)
    assert _refused(draft, [case], text)
    monkeypatch.setattr(sc, "states_no_computation", lambda *_: True)
    assert not _refused(draft, [case], text)


@pytest.mark.parametrize("form", STATED)
def test_the_right_module_passes(form):
    text, inputs, (formula, value), _, _ = STATED[form]
    assert not _refused(_draft(text, formula, inputs), [_case(inputs, value)], text)


@pytest.mark.parametrize(
    ("form", "formula", "value"),
    (
        ("percent of", "gross_income / 0.20", 4500),
        ("minus", "rent - gross_income", -600),
        ("divided by", "owner_count / total_cost", 0.003333),
    ),
)
def test_the_older_gap_stays(form, formula, value, monkeypatch):
    """The check compares kinds of operation and numbers, not what the operands mean.

    So a wrong formula whose expected values follow it can pass. That was so before.
    """
    text, inputs, *_ = STATED[form]
    module = _draft(text, formula, inputs), [_case(inputs, value)], text
    monkeypatch.setattr(sc, "states_no_computation", lambda *_: False)
    assert not _refused(*module)


# --- Clauses without an operation ---------------------------------------------

# Printed signs and words that the check reads as arithmetic, each in a made-up clause.
NOT_STATED = {
    "dash before a title": "Form 414-175-0005 – Application for the sample benefit",
    "dates": "Sample facility rate 06/13/2011 - 12/31/2022 at a fixed amount of $485.",
    "a slash in a form number": "If the person need not be in the unit, use TA 05/TAR 14 to deny.",
    "or less": "Exclude each payment of $2,000 or less from the resources.",
    "a name with a plus": "The list names Sample Direct PLUS Loans and other loans.",
    "twice as a count": "A person may be eligible to receive the grant twice in the same year.",
}


def _yes_or_no(text, citation=CITATION):
    draft = _draft(text, "listed_fact", ["listed_fact"], "is_excluded", citation)
    for item in (draft["rules"][0], draft["inputs"][0]):
        item["dtype"] = "Judgment"
        item.pop("unit")
    cases = []
    for value in ("holds", "not_holds"):
        case = _case({"listed_fact": value}, value, "is_excluded")
        cases.append({**case, "name": value})
    return draft, cases, text


@pytest.mark.parametrize("form", NOT_STATED)
def test_a_clause_without_an_operation_is_released(form, monkeypatch):
    module = _yes_or_no(NOT_STATED[form])
    assert not _refused(*module)
    monkeypatch.setattr(sc, "states_no_computation", lambda *_: False)
    assert _refused(*module)


# --- What keeps the finding ---------------------------------------------------

PLAIN = "Exclude each payment of $2,000 or less from the resources."
FACTS = _yes_or_no(PLAIN)[:2]


def _released(payload, cases, text=PLAIN, citation=CITATION):
    return uc.states_no_computation(citation, text, payload, cases)


def test_the_plain_clause_is_released():
    assert _released(*FACTS)


@pytest.mark.parametrize(
    "citation",
    (
        "nz/statutes/1/2",
        "uk/manual/page-1",
        "usa/manual/page-1",
        "us",
        "ca-us/manual/1",
    ),
)
def test_only_us_citations(citation):
    assert not _released(*FACTS, citation=citation)


@pytest.mark.parametrize(
    "formula",
    (
        "income + costs",
        "income - costs",
        "income * 2",
        "income / 12",
        "max(0, income)",
        "min(income, costs)",
        "floor(income)",
        "if is_listed: income + costs else: 0",
        "income",
    ),
)
def test_a_rule_that_quotes_the_clause_and_computes_keeps_it(formula):
    draft = _draft(PLAIN, formula, ["income", "costs"])
    cases = [_case({"income": 5, "costs": 2}, 7)]
    assert not _released(draft, cases)
    # The same rule on another sentence says nothing about this one.
    other = _draft("The other page adds two amounts.", formula, ["income", "costs"])
    assert _released(other, cases)


@pytest.mark.parametrize(
    "payload",
    (
        None,
        {},
        {"rules": None},
        {"rules": {"a": 1}},
        {"rules": ["text"]},
        {"rules": [{"kind": "derived"}]},
        {"rules": [{"name": "a", "kind": "derived", "versions": "text"}]},
        {"rules": [{"name": "a", "kind": "derived", "metadata": "text"}]},
    ),
)
def test_a_module_that_cannot_be_read_keeps_it(payload):
    assert not _released(payload, FACTS[1])


@pytest.mark.parametrize("cases", (None, []))
def test_a_unit_without_cases_keeps_it(cases):
    assert not _released(FACTS[0], cases)


def test_an_empty_clause_is_not_released():
    assert not _released(*FACTS, text=" \n")


def test_a_left_out_sum_that_opens_with_add_is_refused(monkeypatch):
    # The module leaves out the sum: its only rule repeats a fact.
    module = _yes_or_no("Add the training allowance to the countable income.")
    assert _refused(*module)
    monkeypatch.setattr(uc, "_ADD", re.compile(r"(?!)"))
    assert not _refused(*module)


@pytest.mark.parametrize(
    "text",
    (
        "Add the training allowance to the countable income.",
        "Add the amounts of both parents together.",
        "Add the rent and the heating cost.",
        "Adding the grant to the wages gives the total.",
        "ADD THE RENT TO THE HEATING COST.",
    ),
)
def test_add_in_capital_letters_is_kept(text, monkeypatch):
    draft = _yes_or_no(text)[0]
    assert not _released(draft, FACTS[1], text=text)
    monkeypatch.setattr(uc, "_ADD", re.compile(r"(?!)"))
    assert _released(draft, FACTS[1], text=text)


def test_a_left_out_operation_in_unusual_words_is_refused(monkeypatch):
    # The module leaves out the operation, and no case has its one rule hold.
    draft, cases, text = _yes_or_no(
        "The correct benefit is computed without applying the earned income disregard."
    )
    module = draft, [case for case in cases if case["name"] == "not_holds"], text
    assert _refused(*module)
    monkeypatch.setattr(uc, "_COMPUTE", re.compile(r"(?!)"))
    assert not _refused(*module)


@pytest.mark.parametrize(
    "text",
    (
        "The benefit is computed without applying the disregard.",
        "Perform the eligibility computation with the income of both members.",
        "Excluded rent is not calculated as part of the shelter cost.",
        "Recalculate the benefit without the excluded rent.",
        "COMPUTE the benefit without the excluded rent.",
    ),
)
def test_a_form_of_compute_or_calculate_is_kept(text, monkeypatch):
    draft = _yes_or_no(text)[0]
    assert not _released(draft, FACTS[1], text=text)
    monkeypatch.setattr(uc, "_COMPUTE", re.compile(r"(?!)"))
    assert _released(draft, FACTS[1], text=text)


@pytest.mark.parametrize(
    "text",
    (
        "Net income is gross income – allowable deductions.",
        "Countable Income - Exemptions is the net income.",
        "Line 5 - Deductions",
        "Add the monthly rent + utilities.",
        "The benefit is the allotment - 30 percent of net income.",
        "income / household size",
        "The monthly amount is annual income/12.",
        "1/2 of the income",
        "$448 + $225 for each additional member",
        "Monthly Allotment × (31 - date of application) ÷ 30",
        "rate • A percent",
        "The first $50 per month of child/spousal support paid shall be disregarded.",
        "the monthly income less medical expenses",
        "Round the amount down to the next whole dollar.",
        "Use the standard or the actual amount, whichever is greater.",
        "This is determined before the computation of the shelter deduction.",
        "The rent is prorated among the members.",
        "The gross income exceeds 130% of the poverty level.",
        "The benefit is twice the base amount.",
    ),
)
def test_a_stated_operation_is_kept(text):
    draft = _yes_or_no(text)[0]
    assert not _released(draft, FACTS[1], text=text)
