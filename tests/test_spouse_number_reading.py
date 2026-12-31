"""The reviewed entry for 26 USC 32(c)(1)(E)(ii), the spouse's number on the return.

The law around the entry's own words is made up, and so are the rules and cases. The
stored text is named by its digest alone.
"""

import hashlib
import json
import re
from itertools import product

import pytest

from axiom_encode.harness import reviewed_readings as rr
from tests.pair_cases import pair_finding

EVIDENCE = "docs/review-evidence/reviewed-readings/identification-numbers-26-usc-32.md"
CITE = "us/statute/26/32/c/1"
GRANTS = "us/statute/7/9999/a"
# Another law with a condition in the words of the entry.
BEFORE = """(A) Grants A grant is paid to a farmer for a year if\u2014
(i) the farm lies in the valley, and
(ii) the farmer hasn\u2019t leased it to somebody else.

(B) Forms The grant is lowered for a farmer whose form for the year leaves out\u2014
(i) the farmer\u2019s own number, or
"""
NUMBER = "social_security_number_of_spouse_is_valid_for_this_section"
MARRIED = "individual_is_treated_as_married"
# The rules of a small file: two hand an output on, and one holds the condition.
NO_NUMBER, WED, UNMET, REFUSED = "no_number", "wed", "unmet", "refused"
NO_OWN = "own_number_is_left_out"
RULES = {
    NO_NUMBER: f"not {NUMBER}",
    WED: MARRIED,
    UNMET: f"{WED} and {NO_NUMBER}",
    REFUSED: f"{NO_OWN} or {UNMET}",
}
# Own number left out, spouse's number left out, married: all eight combinations.
EIGHT = list(product((False, True), repeat=3))


def entry():
    [row] = [r for r in rr.load() if r.get("decided_by") and r["citation_path"] == CITE]
    return row


def law(own, number, married):
    """Whether what (ii) asks is missing, and whether (E) refuses the credit."""
    unmet = married and number
    return unmet, own or unmet


def finding(monkeypatch, cases=EIGHT, rules=(), listed=True, start=0):
    """The finding on missing pairs for a file whose cases state what the law gives."""
    row = entry()
    text = BEFORE + row["text"]
    # The entry with its words, addresses and questions, but for the place in this law.
    part = row | {
        "citation_path": GRANTS,
        "source_text_sha256": rr.text_sha256(text),
        "physical_start": len(BEFORE) + start,
    }
    outputs = dict(address.split("#")[::-1] for address in row["decided_by"])
    context, imports = {}, {}
    for rule, name in ((NO_NUMBER, NUMBER), (WED, MARRIED)):
        context[outputs[name]] = module = json.dumps(
            {
                "format": "rulespec/v1",
                "inputs": [{"name": f"fact_{name}"}],
                "rules": [
                    {
                        "name": name,
                        "kind": "derived",
                        "entity": "Person",
                        "dtype": "Judgment",
                        "period": "Year",
                        "versions": [
                            {"effective_from": "2021-01-01", "formula": f"fact_{name}"}
                        ],
                    }
                ],
            }
        )
        digest = f"sha256:{hashlib.sha256(module.encode()).hexdigest()}"
        address = f"{outputs[name]}#{name}"
        imports[rule] = [{"target": address, "output": name, "hash": digest}]
    listing = []
    for own, number, married in cases:
        unmet, refused = law(own, number, married)
        given = {
            f"{outputs[NUMBER]}#input.fact_{NUMBER}": not number,
            f"{outputs[MARRIED]}#input.fact_{MARRIED}": married,
            NO_OWN: own,
        }
        stated = {NO_NUMBER: number, WED: married, UNMET: unmet, REFUSED: refused}
        listing.append(("2026-01", given, stated))
    words = {
        NO_NUMBER: "the taxpayer identification number of such individual’s spouse",
        WED: "if the individual is married",
        UNMET: row["text"],
        REFUSED: "The grant is lowered for a farmer",
    }
    formulas = RULES | dict(rules)
    with monkeypatch.context() as patch:
        patch.setattr(rr, "load", lambda: (part,) if listed else ())
        found = pair_finding(
            text,
            {n: [("2021-01-01", f, words[n])] for n, f in formulas.items()},
            listing,
            where="7 USC 9999(a)(B), 7 USC 9999(a)(B)(i), 7 USC 9999(a)(B)(ii)",
            imports=imports,
            context=context,
            citation=GRANTS,
        )
    return found or ""


OWN = "(ii) if the individual is married"


def test_the_entry_and_its_evidence():
    row, page = entry(), (rr.ROOT / EVIDENCE).read_text("utf8")
    start, end = row["physical_start"], row["physical_start"] + len(row["text"])
    assert row["review_evidence"] == EVIDENCE
    assert f"{CITE}`, SHA-256 of the text `{row['source_text_sha256']}`" in page
    assert f"~~~text\n{row['text']}\n~~~" in page
    digest = hashlib.sha256(row["text"].encode()).hexdigest()
    assert f"| {start}\u2013{end} | `{digest}` |" in page
    assert f"The condition is characters {start}\u2013{end}" in page
    [said] = [line for line in page.split("\n") if line.startswith("Reader: ")]
    assert said.startswith("Reader: GPT-6 (Codex), ") and " Finding: " in said
    for address in row["decided_by"]:
        assert f"`{address}`" in page
    questions = [line for line in page.split("\n") if re.match(r"\*\*\d\. ", line)]
    assert len(questions) == len(row["reviewer_must_verify"])
    for number, question in enumerate(row["reviewer_must_verify"], 1):
        shown = questions[number - 1].replace("`", "")
        assert shown.startswith(f"**{number}. {question}**")


def test_the_page_has_all_eight_answers():
    page = (rr.ROOT / EVIDENCE).read_text("utf8")
    table = page.split("### All the answers\n")[1].split("\n## ")[0]
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in table.split("\n")
        if re.match(r"\| (yes|no) \|", line)
    ]
    said = {
        (own == "missing", number == "missing", married == "yes"): (
            unmet == "yes",
            refused == "yes",
        )
        for married, number, unmet, own, refused, _household in rows
    }
    assert len(rows) == 8
    assert said == {answers: law(*answers) for answers in EIGHT}


def test_the_entry_settles_its_condition(monkeypatch):
    assert OWN in finding(monkeypatch, listed=False)
    assert OWN not in finding(monkeypatch)


@pytest.mark.parametrize(
    "cases",
    [
        [(False, True, True), (False, False, True)],
        [(False, True, True), (False, True, False)],
        [(False, False, False), (True, True, True)],
    ],
    ids=["no pair for the marriage", "no pair for the number", "both change"],
)
def test_each_output_needs_its_pair(monkeypatch, cases):
    assert OWN in finding(monkeypatch, cases)


@pytest.mark.parametrize(
    "formula",
    [
        f"{WED} or {NO_NUMBER}",
        f"not {WED} and {NO_NUMBER}",
        f"{WED} and not {NO_NUMBER}",
    ],
)
def test_refused_with_another_rule(monkeypatch, formula):
    """The cases state what the law gives, and this rule gives something else."""
    assert OWN in finding(monkeypatch, rules={UNMET: formula})


def test_refused_at_another_place(monkeypatch):
    assert OWN in finding(monkeypatch, start=-1)
