"""A slash date asks for no division in a sentence on a share of the poverty level.

A page of Arizona's SNAP manual opens with "200% of the current Federal Poverty Level
(FPL) is used for all of the following: Effective 03/01/2026, the maximum gross
monthly income of ...". The formula check took the slashes of the date for a division
that a draft has to do. It refused a right draft in every try, and the same draft with
a wrong "/ 12" passed.

The page and the drafts here are made up in that form. They are not policy text and
not encoder outputs.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.dated_poverty_share import (
    ADVICE,
    dated_poverty_shares,
    rules_with_own_words,
    takes_poverty_shares,
    without_slash_dates,
)
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"
CITATION = "us-az/manual/des/faa6/synthetic-income-share/block-1"
PREFIX = "us-az:policies/des/faa6/synthetic-income-share/block-1#"
OPENING = "150% of the current Federal Poverty Level (FPL) is used for all of these:"
FIRST = "Effective 03/01/2026, the maximum gross monthly income of sample units."
SECOND = "Effective 03/01/2026, the maximum gross monthly income for sample reports."
SOURCE = f"Previous Years\n\n{OPENING}\n\n● {FIRST}\n\n● {SECOND}"


def _atom(path: str, kind: str, excerpt: str) -> dict:
    return {
        "path": path,
        "kind": kind,
        "source": {"corpus_citation_path": CITATION, "excerpt": excerpt},
    }


def _rule(name: str, kind: str, use: str, formula: str, **fields) -> dict:
    proof = "amount" if kind == "parameter" else "formula"
    return {
        "name": name,
        "kind": kind,
        **fields,
        "source": "Synthetic income share page",
        "metadata": {
            "proof": {
                "atoms": [
                    _atom("versions[0].formula", proof, OPENING),
                    _atom("versions[0].formula", proof, use),
                    _atom("versions[0].effective_from", "effective_period", use),
                ]
            }
        },
        "versions": [{"effective_from": "2026-03-01", "formula": formula}],
    }


def _draft(
    unit_formula: str = "unit_fpl_rate * monthly_poverty_level",
    report_formula: str = "report_fpl_rate * monthly_poverty_level",
    unit_rate: str = "1.50",
) -> dict:
    money = {"entity": "Household", "dtype": "Money", "period": "Month", "unit": "USD"}
    return {
        "format": "rulespec/v1",
        "module": {
            "source_verification": {"corpus_citation_path": CITATION},
            "summary": "A share of the poverty level.",
        },
        "rules": [
            _rule("unit_fpl_rate", "parameter", FIRST, unit_rate, dtype="Rate"),
            _rule("report_fpl_rate", "parameter", SECOND, "1.50", dtype="Rate"),
            _rule("unit_income_limit", "derived", FIRST, unit_formula, **money),
            _rule("report_income_limit", "derived", SECOND, report_formula, **money),
        ],
        "inputs": [
            {"name": name, **money}
            for name in (
                "monthly_poverty_level",
                "yearly_poverty_level",
                "gross_income",
            )
        ],
    }


def _case(unit: float, report: float | None = 1500, period: str = "2026-03", **inputs):
    values = {
        "monthly_poverty_level": 1000,
        "yearly_poverty_level": 12000,
        "gross_income": 700,
        **inputs,
    }
    asserted = {"unit_income_limit": unit, "report_income_limit": report}
    return {
        "name": f"{period} {unit} {report}",
        "period": period,
        "input": {f"{PREFIX}input.{name}": value for name, value in values.items()},
        "output": {
            f"{PREFIX}{name}": value
            for name, value in asserted.items()
            if value is not None
        },
    }


def _cases(unit: float, report: float | None = 1500) -> list[dict]:
    return [_case(unit, report), _case(unit, report, "2026-10")]


def _issues(draft: dict, cases: list[dict], source: str = SOURCE):
    content = yaml.safe_dump(draft, sort_keys=False, allow_unicode=True)
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content, extract_named_scalars=extract_named_scalar_occurrences
    )
    return sc.analyze_complete_source_unit(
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
    ).issues


def _requoted(draft: dict, old: str, new: str) -> dict:
    """The draft for a page that prints ``new`` where the made-up one has ``old``."""

    text = yaml.safe_dump(draft, sort_keys=False, allow_unicode=True, width=10**6)
    return yaml.safe_load(text.replace(old, new))


# --- The right draft ----------------------------------------------------------


@pytest.mark.parametrize(
    "printed",
    (
        "03/01/2026",
        "3/1/2026",
        # Without a leading zero the date also reads as a printed `a / b / c`.
        "10/1/2025",
        "12/31/2025",
        "1/1/14",
        "31/03/2025",
    ),
)
def test_a_right_draft_passes_whatever_date_the_sentence_prints(printed: str):
    source = SOURCE.replace("03/01/2026", printed)
    draft = _requoted(_draft(), "03/01/2026", printed)
    assert _issues(draft, _cases(1500), source) == ()


@pytest.mark.parametrize(
    ("formula", "value"),
    (
        ("monthly_poverty_level * 1.50", 1500),
        ("unit_fpl_rate * yearly_poverty_level / 12", 1500),
        ("unit_fpl_rate * (yearly_poverty_level / 12)", 1500),
        ("ceil(unit_fpl_rate * monthly_poverty_level)", 1500),
    ),
)
def test_other_forms_of_the_right_product_pass(formula: str, value: float):
    assert _issues(_draft(formula), _cases(value)) == ()


# --- Wrong drafts stay out ----------------------------------------------------


@pytest.mark.parametrize(
    ("draft", "value"),
    (
        # No rate.
        (_draft("monthly_poverty_level"), 1000),
        # A wrong rate.
        (_draft(unit_rate="1.85"), 1850),
        (_draft(unit_rate="150"), 150000),
        # The rate on another amount.
        (_draft("unit_fpl_rate * gross_income"), 1050),
        # One step too many. The first one passed before.
        (_draft("unit_fpl_rate * monthly_poverty_level / 12"), 125),
        (_draft("unit_fpl_rate * monthly_poverty_level + 1"), 1501),
        (_draft("unit_fpl_rate * (monthly_poverty_level - gross_income)"), 450),
        (_draft("monthly_poverty_level / unit_fpl_rate"), 1000 / 1.5),
    ),
)
def test_a_wrong_rule_is_refused_beside_a_right_one(draft: dict, value: float):
    # The rule for the second use is right and quotes the same opening.
    (issue,) = [i for i in _issues(draft, _cases(value)) if i.check == UNWITNESSED]
    assert "150% of the current Federal Poverty Level" in issue
    assert ADVICE in issue


@pytest.mark.parametrize(
    ("formula", "value"),
    (
        ("{}_fpl_rate * gross_income", 1050),
        ("monthly_poverty_level", 1000),
        ("{}_fpl_rate * 1000", 1500),
    ),
)
def test_a_wrong_formula_in_every_use_is_refused(formula: str, value: float):
    draft = _draft(formula.format("unit"), formula.format("report"))
    assert UNWITNESSED in [i.check for i in _issues(draft, _cases(value, value))]


def test_the_caption_of_a_table_gets_no_advice_to_multiply():
    # There the printed amounts are the rule.
    caption = "Sample Income Standard (150% of the Federal Poverty Level)"
    source = (
        f"{caption}\n\nEffective 03/01/2026\n\nUnit Size Maximum Monthly Income "
        "1 $1100 2 $1500 Each Additional Participant, add $400"
    )
    draft = _draft("monthly_poverty_level", "monthly_poverty_level")
    draft = _requoted(_requoted(draft, FIRST, caption), SECOND, caption)
    issues = _issues(draft, _cases(1000, 1000), source)
    (issue,) = [i for i in issues if i.check == UNWITNESSED]
    assert ADVICE not in issue


def test_a_draft_whose_cases_never_reach_the_product_is_refused():
    before_the_start = [_case(1500, 1500, "2025-01")]
    assert UNWITNESSED in [i.check for i in _issues(_draft(), before_the_start)]
    only_the_other_use = _cases(1500)
    for case in only_the_other_use:
        del case["output"][f"{PREFIX}unit_income_limit"]
    assert UNWITNESSED in [i.check for i in _issues(_draft(), only_the_other_use)]


def test_a_sentence_without_a_date_is_judged_as_before():
    # There the check doesn't ask what the percentage is taken of.
    source = SOURCE.replace("Effective 03/01/2026, t", "T")
    draft = _requoted(_draft(), "Effective 03/01/2026, t", "T")
    assert UNWITNESSED not in [i.check for i in _issues(draft, _cases(1500), source)]
    draft["rules"][2]["versions"][0]["formula"] = "unit_fpl_rate * gross_income"
    assert UNWITNESSED not in [i.check for i in _issues(draft, _cases(1050), source)]


# --- The parts ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "shares"),
    (
        ("Effective 1/1/2026, 133% of FPL", {1.33}),
        ("133 percent of the federal income poverty guidelines (1/1/2026)", {1.33}),
        ("100% or 120.5 per cent of the FPL from 1/1/2026", {1.205}),
        ("133% of FPL from January 1, 2026", set()),
        ("Effective 1/1/2026, 20% of earned income", set()),
        ("Effective 1/1/2026, the Federal Poverty Level", set()),
    ),
)
def test_shares_of_the_poverty_level_beside_a_date(text: str, shares: set[float]):
    assert dated_poverty_shares(text) == shares


@pytest.mark.parametrize(
    ("text", "blanked"),
    (
        ("From 10/1/2026 on, 1/2 of it", "From _________ on, 1/2 of it"),
        ("10/01/2025-09/30/2026", "__________-__________"),
        ("(1/1/14)", "(______)"),
        # None of these is a whole date.
        ("07/2026", "07/2026"),
        ("10/40/2026", "10/40/2026"),
        ("5/10/12/2026", "5/10/12/2026"),
        ("0.5/12/2026", "0.5/12/2026"),
        ("$5/10/25", "$5/10/25"),
        ("40/10/50", "40/10/50"),
    ),
)
def test_only_whole_dates_are_blanked(text: str, blanked: str):
    assert without_slash_dates(text) == blanked.replace("_", "\0")


@pytest.mark.parametrize(
    ("leaf", "expected"),
    (
        ("rate * fpl_by_size[size]", True),
        ("rate * (fpl_first + (size - 1) * fpl_more)", True),
        ("income <= rate * fpl", True),
        ("elderly or income <= rate * fpl", True),
        ("rate * income_by_band[fpl_band]", False),
        ("rate * (fpl_first + income)", False),
        ("fpl_rate * income", False),
        ("fpl / rate", False),
        ("rate * fpl * 3", False),
        ("rate / fpl", False),
        ("rate", False),
        ("rate *", False),
    ),
)
def test_the_formula_takes_the_share_of_the_poverty_level(leaf: str, expected: bool):
    environment = {"rate": 1.5, "fpl_rate": 1.5}
    assert takes_poverty_shares(leaf, {1.5}, environment) is expected


def test_rules_that_quote_the_words_after_the_colon_come_first():
    text = f"{OPENING}\n\n● {FIRST}"
    names = {"opening", "first", "both"}
    quotes = {"opening": [OPENING], "first": [FIRST], "both": [text]}
    assert rules_with_own_words(text, names, quotes) == {"first", "both"}
    assert rules_with_own_words(text, {"opening"}, quotes) == {"opening"}
    undated = text.replace("Effective 03/01/2026, t", "T")
    assert rules_with_own_words(undated, names, quotes) == names
