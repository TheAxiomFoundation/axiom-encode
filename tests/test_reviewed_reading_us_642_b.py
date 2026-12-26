"""The stored entry for 26 USC 642(b)(2)(C)(iii)(I), on the stored text of 642(b).

``test_reviewed_readings_next_part`` tests the reading on this law with an entry made in
the test. These tests use its modules, with the entry that the data file holds.
"""

import copy
import json

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from tests import test_reviewed_readings_next_part as law

HEADING = "(iii) Years when personal exemption amount is zero"
EXPLAINED = "a law fixes the fact"


def the_entry():
    (row,) = [r for r in rr.load() if r["citation_path"] == law.CITE]
    return row


def raised_module():
    """A module that raises the $4,150 and pays the raised amount for 2026."""
    payload, cases, named, case = law.unit(law.RAISED_AMOUNT, amount=5300)
    law.raising(payload, named, case)
    return payload, cases, named


def test_the_entry_stands_at_the_whole_clause():
    row = the_entry()
    (part,) = row["must_also_answer"]
    assert rr.reviewed(law.CITE, law.STATUTE) == (row,)
    assert row["text"].startswith(HEADING)
    assert rr.stands_alone(row, law.STATUTE)
    # The clause, subclause (II) and paragraph (3) follow each other without a gap.
    assert row["text"] == law.CLAUSE
    assert part["text"] == law.SUBCLAUSE
    for words in (row["text"], part["text"]):
        assert law.STATUTE.count(words) == 1
    for field in ("fixed_by", "operand_words", "must_also_answer"):
        assert row[field] == law.ENTRY[field]


def test_a_module_that_raises_the_amount_passes(monkeypatch):
    row = the_entry()
    payload, cases, _named = raised_module()
    assert not law.findings(monkeypatch, payload, cases, row)
    # Without the entry the same module is refused.
    assert law.findings(monkeypatch, payload, cases, None)


def test_a_module_that_defers_the_increase_passes(monkeypatch):
    row = the_entry()
    payload, cases, named, _case = law.unit(year=2018)
    law.deferring(payload, "iii/II")
    law.ending(named)
    assert not law.findings(monkeypatch, payload, cases, row)


def test_the_flat_amount_for_2026_is_refused(monkeypatch):
    row = the_entry()
    payload, cases, _named, _case = law.unit()
    found = law.findings(monkeypatch, payload, cases, row)
    assert law.UNANSWERED in found[law.PAIR]


@pytest.mark.parametrize("asserted", [4150, 4400])
def test_another_amount_is_refused(monkeypatch, asserted):
    """$4,400 is the amount for 2022 after subclause (II), not the one printed here."""
    row = the_entry()
    payload, cases, named = raised_module()
    named[law.STATED]["versions"][0]["formula"] = "4400"
    (stated,) = [c for c in cases if law.MODULE + law.AWARD in c["output"]]
    stated["output"][law.MODULE + law.AWARD] = asserted
    assert EXPLAINED in law.findings(monkeypatch, payload, cases, row)[law.PAIR]


def test_a_second_rule_for_the_clause_is_refused(monkeypatch):
    row = the_entry()
    payload, cases, named = raised_module()
    payload["rules"].append(copy.deepcopy(named[law.AWARD]) | {"name": "second_amount"})
    assert EXPLAINED in law.findings(monkeypatch, payload, cases, row)[law.PAIR]


def test_a_changed_source_text_is_refused(monkeypatch):
    """The entry holds for the text that was reviewed, so any change ends it.

    The new word is as long as the old one. The clause and subclause (II) keep their
    places, and only the fingerprint of the whole text can tell the two texts apart.
    """
    row = the_entry()
    old, new = "An estate shall", "No estate shall"
    payload, cases, _named = raised_module()
    text = law.STATUTE.replace(old, new)
    assert text != law.STATUTE
    assert text.startswith(row["text"], row["physical_start"])
    payload = json.loads(json.dumps(payload).replace(old, new))
    monkeypatch.setattr(law.made_up, "CITE", law.CITE)
    found = "".join(
        str(issue)
        for issue in law.made_up.findings(monkeypatch, text, payload, cases, row)
        if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        and HEADING in issue
    )
    assert found
    # A stale entry gives no advice either.
    assert EXPLAINED not in found
