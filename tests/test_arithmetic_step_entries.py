"""The reviewed entries for arithmetic steps, in 26 USC 32(a)(2) and (i)(2).

The texts are the stored ones from paragraph (2) on. A made-up
paragraph (1) stands in front of them, and the entries are bound to the result. One case
reads the whole stored text of 32(i) with the entries as they are. The rules and cases
are made up.
"""

import functools
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_source_completeness_us_bibliographic_recall import EITC_REPEAL_NOTES

PAGES_OF_EVIDENCE = {
    "32": "docs/review-evidence/reviewed-readings/steps-26-usc-32.md",
}
PAGES = {
    page["citation_path"]: page
    for page in map(
        json.loads,
        (Path(__file__).parent / "fixtures/arithmetic_step_entries/texts.jsonl")
        .read_text("utf8")
        .splitlines(),
    )
}
FIRST = "(1) In general The first paragraph.\n"
LIMIT, INCOME = "eitc_limit_of_credit_after_phaseout", "eitc_phase_out_income"
RENTS = "rents_and_royalties_counted_as_disqualified_income"
PASSIVE = "passive_activity_income_counted_as_disqualified_income"
# Each text: for each rule the provision in the title, the formula, and the words that its proof
# quotes. The other rules of the clause are there as well.
CREDIT = {
    LIMIT: (
        "32(a)(2)",
        "max(0, eitc_maximum - eitc_reduction)",
        "shall not exceed the excess (if any) of—\n"
        "(A) the credit percentage of the earned income amount, over",
    ),
    INCOME: (
        "32(a)(2)(B)",
        "max(adjusted_gross_income, earned_income_of_taxpayer)",
        "adjusted gross income (or, if greater, the earned income) of the taxpayer",
    ),
    "eitc_maximum": (
        "32(a)(2)(A)",
        "credit_percentage * earned_income_amount",
        "the credit percentage of the earned income amount, over",
    ),
    "eitc_reduction": (
        "32(a)(2)(B)",
        "phaseout_percentage * max(0, eitc_phase_out_income - phaseout_amount)",
        "the phaseout percentage of so much of",
    ),
    "eitc_allowed": (
        "32(a)(2)",
        f"min(eitc_before_limit, {LIMIT})",
        "The amount of the credit allowable to a taxpayer under paragraph (1)",
    ),
}
DISQUALIFIED = {
    RENTS: (
        "32(i)(2)(C)",
        "max(0, gross_rents_and_royalties_outside_trade_or_business"
        " - deductions_allocable_to_rents_and_royalties)",
        "(C) the excess (if any) of—\n(i) gross income from rents or royalties",
    ),
    PASSIVE: (
        "32(i)(2)(E)",
        "max(0, aggregate_income_from_passive_activities"
        " - aggregate_losses_from_passive_activities)",
        "(E) the excess (if any) of—\n(i) the aggregate income from all passive",
    ),
    "disqualified_income": (
        "32(i)(2)",
        f"interest_and_dividends + {RENTS} + {PASSIVE}",
        "the term “disqualified income” means",
    ),
}
FILES = {"32/a": CREDIT, "32/i": DISQUALIFIED}
ANY = "excess (if any) of"
# Each entry: text, first character, words, rule, the provision in the finding, and
# another formula in place of the step.
PLACES = [
    ("32/a", 428, ANY, LIMIT, "(2)", "eitc_maximum - eitc_reduction"),
    (
        "32/a",
        576,
        "(or, if greater, the earned income)",
        INCOME,
        "(2)(B)",
        "adjusted_gross_income",
    ),
    (
        "32/i",
        483,
        ANY,
        RENTS,
        "(2)(C)",
        "gross_rents_and_royalties_outside_trade_or_business",
    ),
    ("32/i", 912, ANY, PASSIVE, "(2)(E)", "aggregate_income_from_passive_activities"),
]
# The two amounts of each step in the order of its evidence.
AMOUNTS = {
    LIMIT: ["eitc_maximum", "eitc_reduction"],
    INCOME: ["adjusted_gross_income", "earned_income_of_taxpayer"],
    RENTS: [
        "gross_rents_and_royalties_outside_trade_or_business",
        "deductions_allocable_to_rents_and_royalties",
    ],
    PASSIVE: [
        "aggregate_income_from_passive_activities",
        "aggregate_losses_from_passive_activities",
    ],
}


def _entries():
    return tuple(row for row in rr.load() if row["reading"] == "arithmetic_step")


def _text(page):
    """The text of these tests, and how far its places are from the stored ones."""

    first = FIRST if page["begins_at"] else ""
    return first + page["text"], len(first) - page["begins_at"]


def _bound_to_these_texts():
    """The entries as they'd be for the texts of these tests."""

    return tuple(
        dict(
            row,
            source_text_sha256=rr.text_sha256(text),
            physical_start=row["physical_start"] + further,
        )
        for row in _entries()
        for text, further in [_text(PAGES[row["citation_path"]])]
    )


def _pairs(monkeypatch, path, entries, text=None, **formulas):
    """The findings on pairs, and all other findings, for one file and one case."""

    cite = f"us/statute/26/{path}"
    monkeypatch.setattr(rr, "load", lambda: entries)
    rules = [
        {
            "name": name,
            "kind": "derived",
            "entity": "TaxUnit",
            "dtype": "Money",
            "period": "Year",
            "source": f"26 U.S.C. {provision}",
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "formula",
                            "source": {"corpus_citation_path": cite, "excerpt": quote},
                        }
                    ]
                }
            },
            "versions": [
                {
                    "effective_from": "2026-01-01",
                    "formula": formulas.get(name, formula),
                }
            ],
        }
        for name, (provision, formula, quote) in FILES[path].items()
    ]
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": cite}},
        "rules": rules,
    }
    case = {
        "name": "one_taxpayer",
        "period": {
            "period_kind": "tax_year",
            "start": "2026-01-01",
            "end": "2026-12-31",
        },
        "input": {f"us:statutes/26/{path}#input.earned_income_amount": 4000},
        "output": {f"us:statutes/26/{path}#{rule['name']}": 1 for rule in rules},
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        text or _text(PAGES[cite])[0],
        corpus_citation_path=cite,
        test_cases=[case],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    check = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    pairs = [issue for issue in issues if getattr(issue, "check", None) == check]
    return "".join(pairs), [issue for issue in issues if issue not in pairs]


def test_the_entries_stand_at_these_places():
    found = {
        (row["citation_path"], row["physical_start"], row["text"], row["step"]["rule"])
        for row in _entries()
    }
    assert found == {
        (f"us/statute/26/{path}", start, words, rule)
        for path, start, words, rule, *_rest in PLACES
    }
    for row in _entries():
        page, path = PAGES[row["citation_path"]], row["citation_path"][14:]
        start = row["physical_start"]
        assert row["source_text_sha256"] == page["sha256"]
        assert page["text"].startswith(row["text"], start - page["begins_at"])
        assert row["step"]["amounts"] == AMOUNTS[row["step"]["rule"]]
        assert row["review_evidence"] == PAGES_OF_EVIDENCE[path[:2]]
        evidence = (rr.ROOT / row["review_evidence"]).read_text("utf8")
        place = f"characters {start}–{start + len(row['text'])}."
        [section] = [part for part in evidence.split("\n## ") if place in part]
        [said] = [line for line in section.split("\n") if line.startswith("Reader: ")]
        assert " Finding: " in said
        assert "I approve the " in said
        assert " entry as written." in said


@pytest.mark.parametrize("path", FILES)
def test_the_named_steps_answer_their_condition_words(monkeypatch, path):
    entries = _bound_to_these_texts()
    asked, others = _pairs(monkeypatch, path, ())
    settled, same = _pairs(monkeypatch, path, entries)
    assert same == others
    for own, _start, _words, _rule, place, _other in PLACES:
        if own == path:
            assert f"provision {place} of" in asked
            assert f"provision {place} of" not in settled


def test_the_limit_of_32_i_1_keeps_its_pair(monkeypatch):
    """In the whole stored text, the entries free their own two places and no other."""

    page = PAGES["us/statute/26/32/i"]
    first = EITC_REPEAL_NOTES[EITC_REPEAL_NOTES.index("(1) In general ") :]
    text = f"{first}\n\n{page['text']}"
    assert rr.text_sha256(text) == page["sha256"]
    entries = _entries()
    asked, others = _pairs(monkeypatch, "32/i", (), text)
    settled, same = _pairs(monkeypatch, "32/i", entries, text)
    assert same == others
    for place in ("(1)", "(2)(C)", "(2)(E)"):
        assert f"provision {place} of" in asked
    assert "provision (1) of" in settled
    assert "provision (2)" not in settled


@pytest.mark.parametrize("place", PLACES, ids=lambda place: f"{place[0]}, {place[4]}")
def test_another_formula_keeps_the_pair(monkeypatch, place):
    path, _start, _words, rule, provision, other = place
    entries = _bound_to_these_texts()
    asked, others = _pairs(monkeypatch, path, (), **{rule: other})
    still, same = _pairs(monkeypatch, path, entries, **{rule: other})
    assert same == others
    assert f"provision {provision} of" in asked
    assert f"provision {provision} of" in still
