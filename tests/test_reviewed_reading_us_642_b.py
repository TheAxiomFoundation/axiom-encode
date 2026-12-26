"""The reviewed entry for 26 USC 642(b)(2)(C)(iii)(I), on the stored text of 642(b).

The law and the module come from a replay fixture. The module there tests the exemption
amount of section 151 and is refused. These tests give the clause its one parameter and
its one rule instead, and look only at the finding on this clause.
"""

import json
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITE = "us/statute/26/642/b"
MODULE = "us:statutes/26/642/b#"
FIXTURE = (
    Path(__file__).parent
    / "fixtures/us_replay_benchmark/local-usc-26-642-b-footnote-marks-20261222"
)
HEADING = "(iii) Years when personal exemption amount is zero"
STATED = "disability_trust_substitution_base_amount"
AWARD = "disability_trust_exemption_base_before_adjustments"
# These read section 151 or section 67(e). No other rule here needs an import.
DROPPED = (
    "disability_trust_zero_exemption_substitution_applies",
    "qualified_disability_trust_adjusted_gross_income",
)


def the_entry():
    (row,) = [r for r in rr.load() if r["citation_path"] == CITE]
    return row


def unit():
    """Section 642(b), and a module that meets the entry."""
    text = (FIXTURE / "source.txt").read_text("utf8").strip()
    payload = yaml.safe_load((FIXTURE / "candidate.yaml").read_text("utf8"))
    cases = yaml.safe_load((FIXTURE / "candidate.test.yaml").read_text("utf8"))
    del payload["imports"]
    payload["rules"] = [r for r in payload["rules"] if r["name"] not in DROPPED]
    law = the_entry()["fixed_by"]
    clause = the_entry()["text"]
    for rule in payload["rules"]:
        if rule["name"] in (STATED, AWARD):
            rule["source"] = "26 USC 642(b)(2)(C)(iii)(I)"
            rule["metadata"]["proof"]["atoms"] = [
                dict(
                    path="versions[0].formula",
                    kind="formula",
                    source=dict(corpus_citation_path=cite, excerpt=excerpt),
                )
                for cite, excerpt in (
                    (CITE, clause[clause.index("In the case of") :]),
                    (law["citation_path"], law["excerpt"]),
                )
            ]
            formula = "4150" if rule["name"] == STATED else STATED
            rule["versions"] = [dict(effective_from="2018-01-01", formula=formula)]
    gone = {MODULE + name for name in (*DROPPED, AWARD)}
    cases = [c for c in cases if not gone & c["output"].keys()]
    period = dict(period_kind="tax_year", start="2022-01-01", end="2022-12-31")
    output = {MODULE + AWARD: 4150}
    cases.append(dict(name="amount", period=period, input={}, output=output))
    return text, payload, cases


def finding(text, payload, cases):
    """The finding that asks for a pair on this clause, or nothing."""
    issues = sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path=CITE,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return "".join(
        str(i) for i in issues if getattr(i, "check", None) == pair and HEADING in i
    )


def named(payload, name):
    (rule,) = [r for r in payload["rules"] if r["name"] == name]
    return rule


def test_the_entry_stands_at_the_whole_clause():
    text, _payload, _cases = unit()
    row = the_entry()
    assert rr.lookup(CITE, text) == (row,)
    assert text.count(row["text"]) == 1
    assert row["text"].startswith(HEADING)
    assert text[rr.span(row)[1] :].startswith(" (II) Inflation adjustment")
    assert rr.stands_alone(row, text)


def test_the_entry_lets_the_stated_amount_through(monkeypatch):
    law_and_module = unit()
    assert not finding(*law_and_module)
    # Without the entry the same module is refused.
    monkeypatch.setattr(rr, "load", lambda: ())
    assert finding(*law_and_module)


@pytest.mark.parametrize("asserted", [4150, 4400])
def test_another_amount_is_refused(asserted):
    """$4,400 is the amount for 2022 after subclause (II), not the one printed here."""
    text, payload, cases = unit()
    named(payload, STATED)["versions"][0]["formula"] = "4400"
    cases[-1]["output"] = {MODULE + AWARD: asserted}
    assert "a law fixes the fact" in finding(text, payload, cases)


def test_a_second_rule_for_the_clause_is_refused():
    text, payload, cases = unit()
    second = json.loads(json.dumps(named(payload, AWARD))) | dict(name="second_amount")
    payload["rules"].append(second)
    assert "a law fixes the fact" in finding(text, payload, cases)


def test_a_changed_source_text_is_refused():
    """The entry holds for the text that was reviewed, so any change ends it.

    The new word is as long as the old one. The clause keeps its place, and only the
    fingerprint of the whole text can tell the two apart.
    """
    text, payload, cases = unit()
    text = text.replace("An estate shall", "No estate shall")
    payload = json.loads(
        json.dumps(payload).replace("An estate shall", "No estate shall")
    )
    row = the_entry()
    assert text != unit()[0]
    assert text.startswith(row["text"], row["physical_start"])
    found = finding(text, payload, cases)
    assert found
    # A stale entry gives no advice either.
    assert "a law fixes the fact" not in found
