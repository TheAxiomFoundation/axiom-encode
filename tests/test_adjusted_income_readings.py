"""The reviewed entries for 26 USC 24(b) and 151(d)(5), each with small rules.

The texts are the stored ones. The rules, facts and cases are made up for these tests.
"""

import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

EVIDENCE = "docs/review-evidence/reviewed-readings/adjusted-income-26-usc-24-and-151.md"
SENIORS, CHILD = "us/statute/26/151/d/5", "us/statute/26/24/b"
PAGES = {
    page["citation_path"]: page
    for page in map(
        json.loads,
        (Path(__file__).parent / "fixtures/adjusted_income_24_151/texts.jsonl")
        .read_text("utf8")
        .splitlines(),
    )
}
TEXTS = {cite: page["text"] for cite, page in PAGES.items()}
# Each place with its citation and the first character of its entry.
PLACES = {
    "excluded income, 151(d)(5)": (SENIORS, 1493),
    "threshold for joint returns": (SENIORS, 1263),
    "excluded income, 24(b)": (CHILD, 393),
}
# What each entry settles: a printed number that has no name, or a computation of the
# law, by its characters, that no case shows.
OWN = {
    "excluded income, 151(d)(5)": {"933", "1304:1562"},
    "threshold for joint returns": {"1035:1303"},
    "excluded income, 24(b)": {"933", "270:462"},
}
INCOME, EXCLUDED = "adjusted_gross_income", "excluded_income_under_911_931_or_933"
TOTAL = "modified_adjusted_gross_income"
JOINT, OTHER = "individual_amount_on_a_joint_return", "individual_amount_otherwise"
FILED, LEFT = "files_joint_return", "deduction_for_each_qualified_individual"
# Names that a reader could take for the right fact. No entry names them.
OTHER_FACTS = {
    EXCLUDED: "foreign_earned_income",
    JOINT: "individual_amount_for_a_married_taxpayer",
}


def rule(name, provision, formula, excerpt=None):
    made = {
        "name": name,
        "kind": "parameter" if excerpt else "derived",
        "dtype": "Rate" if name == "rate" else "Money",
        "entity": "Person",
        "period": "Year",
        "source": f"26 USC {provision}",
        "versions": [{"effective_from": "2025-01-01", "formula": formula}],
    }
    if excerpt:
        proof = {"corpus_citation_path": SENIORS, "excerpt": excerpt}
        atom = {"path": "versions[0].formula", "kind": "formula", "source": proof}
        made["metadata"] = {"proof": {"atoms": [atom]}}
    return made


def excluded_income(cite, pair):
    # The check reads the subclauses of (d)(5)(C)(iii) as items of (d)(5).
    provision = "24(b)(1)" if cite == CHILD else "151(d)(5)(ii)"
    # Without the pair, the cases differ in the adjusted gross income alone.
    cases = [
        ({INCOME: income, EXCLUDED: excluded}, {TOTAL: income + excluded})
        for income, excluded in (
            (40_000, 7_320),
            (40_000, 0) if pair else (50_000, 7_320),
        )
    ]
    return [rule(TOTAL, provision, f"{INCOME} + {EXCLUDED}")], cases


def joint_returns(cite, pair):
    provision = "151(d)(5)(i)"
    left = f"max(0, amount - rate * max(0, {TOTAL} - threshold_%s))"
    rules = [
        rule("amount", "151(d)(5)(C)(i)", "6000", "an amount equal to $6,000"),
        rule("rate", provision, "0.06", "by 6 percent of so much"),
        rule("threshold_otherwise", provision, "75000", "as exceeds $75,000"),
        rule("threshold_joint", provision, "150000", "$150,000 in the case of a joint"),
        rule(JOINT, provision, left % "joint"),
        rule(OTHER, provision, left % "otherwise"),
        rule(LEFT, provision, f"if {FILED}: {JOINT} else: {OTHER}"),
    ]
    # Without the pair, no income is above the threshold for joint returns.
    amounts = {100_000: (6_000, 4_500), 160_000: (5_400, 900)}
    if not pair:
        amounts = {100_000: (6_000, 4_500), 120_000: (6_000, 3_300)}
    cases = [
        (
            {TOTAL: income, FILED: "holds" if filed else "not_holds"},
            {JOINT: joint, OTHER: other, LEFT: joint if filed else other},
        )
        for filed in (True, False)
        for income, (joint, other) in amounts.items()
    ]
    return rules, cases


def entries():
    return tuple(r for r in rr.load() if r["review_evidence"] == EVIDENCE)


def owed(monkeypatch, place, *, pair=True, listed=True, text=None, names=None):
    """What the check still asks for: unnamed numbers, computations without a case."""
    cite, start = PLACES[place]
    build = joint_returns if start == 1263 else excluded_income
    rules, cases = build(cite, pair)
    made = {
        "format": "rulespec/v1",
        "inputs": [
            {
                "name": name,
                "dtype": "Judgment" if name == FILED else "Money",
                "entity": "Person",
                "period": "Year",
            }
            for name in cases[0][0]
        ],
        "rules": rules,
        "cases": [{"period": "2026", "input": i, "output": o} for i, o in cases],
    }
    written = json.dumps(made)
    for name, other in (names or {}).items():
        written = written.replace(name, other)
    payload = json.loads(written)
    cases = payload.pop("cases")
    rows = entries() if listed else ()
    with monkeypatch.context() as patch:
        patch.setattr(rr, "load", lambda: rows)
        issues = sc.analyze_complete_source_unit(
            json.dumps(payload),
            text or TEXTS[cite],
            corpus_citation_path=cite,
            test_cases=cases,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
    found = set()
    for issue in issues:
        if issue.check == sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id:
            found |= set(re.findall(r"numeric value (\S+) has no", str(issue)))
        if issue.check == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id:
            found |= set(
                re.findall(r"computation \(characters (\d+:\d+)\)", str(issue))
            )
    return found


def test_the_entries_and_their_evidence():
    page = (rr.ROOT / EVIDENCE).read_text("utf8")
    rows = entries()
    assert [(r["citation_path"], r["physical_start"]) for r in rows] == list(
        PLACES.values()
    )
    for row in rows:
        held, start = PAGES[row["citation_path"]], row["physical_start"]
        assert held["sha256"] == row["source_text_sha256"]
        assert held["sha256"] == rr.text_sha256(held["text"])
        assert held["text"].startswith(row["text"], start)
        heading = f": characters {start}–{start + len(row['text'])}\n\nReader: "
        assert page.count(heading) == 1
        said = page.split(heading)[1].split("\n")[0]
        assert said.startswith("Codex (based on GPT-6), ") and " Finding: " in said


def test_each_entry_belongs_to_one_text():
    for row in entries():
        cite = row["citation_path"]
        others = [TEXTS[c] for c in TEXTS if c != cite]
        assert row in rr.lookup(cite, TEXTS[cite])
        assert row not in rr.lookup(cite + "/1", TEXTS[cite])
        for text in [TEXTS[cite][:-1], *others]:
            assert row not in rr.lookup(cite, text)


@pytest.mark.parametrize("place", PLACES)
def test_an_entry_counts_with_its_pair(monkeypatch, place):
    """It settles its own demand and no other one."""
    before = owed(monkeypatch, place, listed=False)
    assert OWN[place] <= before
    assert owed(monkeypatch, place) == before - OWN[place]


@pytest.mark.parametrize("place", PLACES)
def test_refused_without_the_pair(monkeypatch, place):
    assert OWN[place] <= owed(monkeypatch, place, pair=False)


@pytest.mark.parametrize("place", PLACES)
def test_refused_with_another_fact(monkeypatch, place):
    assert OWN[place] <= owed(monkeypatch, place, names=OTHER_FACTS)


@pytest.mark.parametrize("place", PLACES)
def test_refused_with_a_changed_text(monkeypatch, place):
    text = TEXTS[PLACES[place][0]]
    assert text[-1] == "."
    assert OWN[place] <= owed(monkeypatch, place, text=text[:-1] + ";")
