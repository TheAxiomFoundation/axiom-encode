"""The reviewed entry for Arizona's SNAP medical deduction between $35.01 and $195.

The text is the stored one. The rules, facts and cases are made up for these tests.
"""

import json
import re
from decimal import Decimal
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

PAGE = json.loads(
    (Path(__file__).parent / "fixtures/arizona_medical_range/texts.jsonl").read_text(
        "utf8"
    )
)
CITE, TEXT = PAGE["citation_path"], PAGE["text"]
EVIDENCE = "docs/review-evidence/reviewed-readings/az-medical-deduction-range.md"
SENTENCE = (
    "When between $35.01 and $195, the $160 SMD is allowed when at least $35.01 of "
    "expenses are verified."
)
VERIFIED = "verified_monthly_medical_expenses_of_elderly_or_disabled_members"
REPORTED = "reported_monthly_medical_expenses_of_elderly_or_disabled_members"
RENT = "monthly_rent_of_elderly_or_disabled_members"
IN_RANGE = "{0} >= 35.01 and {0} <= 195"


def entry():
    [row] = [r for r in rr.load() if r["citation_path"] == CITE]
    return row


def refused(
    monkeypatch,
    *,
    cases=((0, 0), (100, 160)),
    condition=IN_RANGE,
    amounts=(160, 0),
    names=(VERIFIED,),
    others=None,
    listed=True,
    text=TEXT,
):
    """Whether the sentence still asks for its own pair of cases."""

    formula = " and ".join(condition.format(name) for name in names)
    payload = {
        "format": "rulespec/v1",
        "inputs": [
            {"name": n, "dtype": "Money", "entity": "Household", "period": "Month"}
            for n in dict.fromkeys((*names, *(others or {})))
        ],
        "rules": [
            {
                "name": "medical_deduction_in_the_range",
                "kind": "derived",
                "dtype": "Money",
                "unit": "USD",
                "entity": "Household",
                "period": "Month",
                "source": "FAA5.I03E",
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": CITE,
                                    "excerpt": SENTENCE,
                                },
                            }
                        ]
                    }
                },
                "versions": [
                    {
                        "effective_from": "2026-10-01",
                        "formula": "if {}: {}\nelse: {}".format(formula, *amounts),
                    }
                ],
            }
        ],
    }
    tests = [
        {
            "name": f"case_{number}",
            "period": "2026-10",
            "input": {n: value for n in names}
            | {n: given[number] for n, given in (others or {}).items()},
            "output": {"medical_deduction_in_the_range": result},
        }
        for number, (value, result) in enumerate(cases)
    ]
    with monkeypatch.context() as patch:
        patch.setattr(rr, "load", lambda: (entry_row,) if listed else ())
        issues = sc.analyze_complete_source_unit(
            json.dumps(payload),
            text,
            corpus_citation_path=CITE,
            test_cases=tests,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
    found = [
        str(issue)
        for issue in issues
        if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]
    # The hint of an entry that isn't met repeats the sentence. It is no demand.
    found = [issue.split(f" For `{SENTENCE}`, show")[0] for issue in found]
    # The page has two more sentences with a condition, and no rule here is for them.
    assert found and all("When over $195" in issue for issue in found)
    assert all("When $35 or less" in issue for issue in found)
    return any("When between $35.01" in issue for issue in found)


entry_row = entry()


def test_the_entry_and_its_evidence():
    row, start = entry(), TEXT.index(SENTENCE)
    assert PAGE["sha256"] == row["source_text_sha256"] == rr.text_sha256(TEXT)
    assert (row["text"], row["physical_start"]) == (SENTENCE, start)
    assert (row["reading"], row["pair"]["effect"]) == ("joint_condition", "raises")
    assert row["pair"]["facts"] == row["operand_words"]
    assert row["review_evidence"] == EVIDENCE
    page = (rr.ROOT / EVIDENCE).read_text("utf8")
    assert f": characters {start}\N{EN DASH}{start + len(SENTENCE)}\n" in page
    assert TEXT in page
    # The page and the entry say the same, point by point.
    points, below = {}, page.partition("**Not examined.**")[2]
    for name, end in (
        ("not_examined", "**The reviewer must verify.**"),
        ("reviewer_must_verify", "**Cases, "),
    ):
        part, _, below = below.partition(end)
        points[name] = [line[2:] for line in part.splitlines() if line]
    assert points == {name: list(row[name]) for name in points}
    lower, upper, *_ = row["reviewer_must_verify"]
    assert "$35.01" in lower and "$35.00" in lower
    assert all(amount in upper for amount in ("$194.99", "$195.00", "$195.01"))


def test_the_table_of_cases_follows_the_page():
    table = (rr.ROOT / EVIDENCE).read_text("utf8").partition("**Cases, ")[2]
    results = {}
    for line in table.splitlines():
        if line.startswith("| $"):
            _, _, verified, result, *_ = line.split("|")
            amounts = [Decimal(a) for a in re.findall(r"\$([\d.]+)", verified)]
            results[sum(amounts)] = Decimal(result.strip(" $"))
    low, high = Decimal("35.01"), Decimal("195")
    assert results.keys() >= {low, high, low - Decimal("0.01"), high + Decimal("0.01")}
    for verified, result in results.items():
        above = verified - 35 if verified > high else 160
        assert result == (0 if verified < low else above)


def test_the_entry_belongs_to_one_text():
    assert entry() in rr.lookup(CITE, TEXT)
    assert entry() not in rr.lookup(CITE, TEXT[:-1])
    assert entry() not in rr.lookup(CITE[: -len("3")] + "2", TEXT)


def test_the_pair_of_the_entry_counts(monkeypatch):
    assert refused(monkeypatch, listed=False)
    assert not refused(monkeypatch)
    # Beside the same reported expenses in both cases.
    same = {REPORTED: (100, 100)}
    assert refused(monkeypatch, others=same, listed=False)
    assert not refused(monkeypatch, others=same)


@pytest.mark.parametrize(
    ("name", "needs_it"),
    [
        # The name has the words of the sentence and no others.
        ("verified_expenses", False),
        # The check stops at the status in the words above the list.
        ("verified_medical_expenses", True),
        ("total_verified_out_of_pocket_costs", True),
        # The name has the status, and the check stops at $195.
        (VERIFIED, True),
        ("verified_medical_costs_of_elderly_or_disabled_members", True),
    ],
)
def test_the_name_of_the_amount_decides_whether_the_entry_is_needed(
    monkeypatch, name, needs_it
):
    assert refused(monkeypatch, names=(name,), listed=False) is needs_it
    assert not refused(monkeypatch, names=(name,))


def test_a_name_outside_the_groups_gets_no_help(monkeypatch):
    assert refused(monkeypatch, names=("verified_medical_expense_amount",))


def test_each_fact_of_the_entry_is_a_verified_one():
    assert all("verified" in words for words in entry()["operand_words"])


def test_the_pair_does_not_show_which_amount_the_upper_end_limits(monkeypatch):
    """A known limit: `not_examined` and the reviewer's points say so."""
    condition = f"{VERIFIED} >= 35.01 and {REPORTED} <= 195"
    same = {REPORTED: (100, 100)}
    assert not refused(monkeypatch, condition=condition, others=same)
    assert any("which amount $195 limits" in p for p in entry()["not_examined"])


@pytest.mark.parametrize(
    "changes",
    [
        {"cases": ((100, 160),)},
        # Above zero in both cases, and zero twice.
        {"cases": ((20, 0), (100, 160))},
        {"cases": ((0, 0), (20, 0))},
        # The expenses take the deduction away.
        {"cases": ((0, 160), (100, 0)), "amounts": (0, 160)},
        # Another amount decides: the reported expenses, or the rent.
        {"names": (REPORTED,)},
        {"names": (REPORTED,), "others": {VERIFIED: (0, 0)}},
        {"names": (RENT,)},
        # Another input changes with the expenses.
        {"others": {REPORTED: (0, 100)}},
        {"others": {RENT: (0, 500)}},
        {"text": TEXT.replace("$160 SMD", "$165 SMD")},
    ],
)
def test_the_sentence_stays_refused(monkeypatch, changes):
    assert refused(monkeypatch, **changes)
