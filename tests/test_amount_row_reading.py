"""A whole row of SNAP amounts: "10/26" is a month and "6+ AG" is six or more."""

import json

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness.numeric_recall_structural_labels import RULE_NO_AMOUNT
from tests.test_joined_words_reading import CITE, entry, formulas, install
from tests.test_reviewed_numbers import demands

ROW = (
    "1 2 3 4 5 6 7\n\n10/26\n\n1-3 AG = $217\n\n4 AG = $229\n\n5 AG = $268\n\n"
    "6+ AG = $308\n\nHCS = $536\n\nNHCS = $342\n\nOUS = $91\n\n$769\n\n$205.66"
)
SIGNS = ["10/26", "6+ AG"]
WEST_VIRGINIA = (
    "us-wv/manual/bfa/income-maintenance-manual-chapter-4-appendix-b--edition-2026-10/"
    "amounts-2026-10"
)
PLACES = {ROW.index("/"), ROW.index("+")}


def row_entry(text=ROW, signs=SIGNS):
    made = entry(text, reading="amount_row", signs=signs)
    del made["pairs"]
    return made


def test_the_listed_row_is_west_virginia_s_and_no_other_page_s(monkeypatch):
    everything = rr.load()
    [row] = [r for r in everything if r["reading"] == "amount_row"]
    assert (row["text"], row["physical_start"], row["signs"]) == (ROW, 0, SIGNS)
    assert row["source_text_sha256"] == (
        "bb4e34ee5d8e8f04c732b57e52238966d0523f981527123fc137ee5c7c6ef46b"
    )
    assert row["citation_path"] == WEST_VIRGINIA
    pages = (
        WEST_VIRGINIA,
        WEST_VIRGINIA.replace("appendix-b", "appendix-a"),
        WEST_VIRGINIA.replace("us-wv", "us-va"),
        WEST_VIRGINIA + "-b",
    )
    assert len(set(pages)) == 4

    def asked():
        return {page: (formulas(ROW, page), *demands(ROW, page)) for page in pages}

    with_entry = asked()
    others = tuple(r for r in everything if r is not row)
    monkeypatch.setattr(rr, "load", lambda: others)
    without = asked()

    for page in pages[1:]:
        assert with_entry[page] == without[page]
    for page in pages:
        assert [(f.start, f.end) for f in without[page][0]] == [(0, len(ROW))]
    clauses, counted, names = without[WEST_VIRGINIA]
    assert with_entry[WEST_VIRGINIA] == (
        (),
        [value for value in counted if value not in (10, 26, 10 / 26)],
        [value for value in names if value not in (10, 26, 0.384615)],
    )
    assert {10, 26, 10 / 26} <= set(counted) and {10, 26, 0.384615} <= set(names)


def test_the_row_loses_its_two_signs_and_the_month(monkeypatch):
    assert [(found.start, found.end) for found in formulas(ROW)] == [(0, len(ROW))]
    counted, asked = demands(ROW)

    install(monkeypatch, row_entry())

    positions = set()
    assert formulas(ROW, positions=positions) == ()
    assert positions == PLACES
    month = {10, 26, 10 / 26}
    left = [value for value in counted if value not in month]
    assert len(left) == len(counted) - 3
    assert demands(ROW) == (left, [v for v in asked if v not in (10, 26, 0.384615)])
    [found] = rr.number_discharges(CITE, ROW)
    assert (found.rule, ROW[slice(*found.span)]) == (RULE_NO_AMOUNT, "\n\n10/26\n\n")


@pytest.mark.parametrize(
    "changes,signs",
    [
        ([("10/26", "1/27"), ("$217", "$1,217")], ["1/27", "6+ AG"]),
        ([("1-3 AG", "1 AG"), ("4 AG", "2-4 AG"), ("$205.66", "$9")], SIGNS),
        ([("5 AG = $268\n\n", ""), ("6+ AG", "5+ AG")], ["10/26", "5+ AG"]),
    ],
)
def test_another_row_of_the_form_loses_the_same(monkeypatch, changes, signs):
    text = ROW
    for old, new in changes:
        assert old in text
        text = text.replace(old, new, 1)
    before = demands(text)
    assert formulas(text)

    install(monkeypatch, row_entry(text, signs))

    positions = set()
    assert formulas(text, positions=positions) == ()
    assert positions == {text.index("/"), text.index("+")}
    assert len(demands(text)[0]) == len(before[0]) - 3


@pytest.mark.parametrize(
    "value",
    # The size of "6+ AG", its amount, the number of the last column, the rest.
    [6, 308, 7, 1, 2, 3, 4, 5, 217, 229, 268, 536, 342, 91, 769, 205.66],
)
def test_every_other_number_stays_asked_for(monkeypatch, value):
    before = demands(ROW)
    assert value in before[1]

    install(monkeypatch, row_entry())

    after = demands(ROW)
    assert value in after[1]
    assert after[0].count(value) == before[0].count(value)


@pytest.mark.parametrize(
    "old,new",
    [
        # A second amount behind the last size, in every line that could hold it.
        ("$308", "$217 + $91"),
        ("$308", "$308 + $225 for each additional person"),
        ("$308", "$308 plus $225"),
        ("$308", "$308 each"),
        ("$308", "$308\n+ $225"),
        ("$308", "$308\n\nAdd $225 for each additional person"),
        ("$308", "$308\n\n$225"),
        ("$308", "$308\n\n2 x $91"),
        ("OUS = $91", "OUS = $217 + $91"),
        ("$769", "$217 + $91"),
        ("$205.66", "$205.66\n\n$225"),
        ("$205.66", "$205.66 a month"),
        # Only the three printed names.
        *(
            ("OUS", name)
            for name in "EACH ADD PLUS EXTRA PER MORE LESS HCS ous".split()
        ),
        ("\n\nHCS", "\n\nADD"),
        ("NHCS", "ADD"),
        ("OUS = $91", "OUS = $91\n\nADD = $225"),
        # Every size from 1 up, once, and "or more" behind the last.
        ("1-3 AG", "2-3 AG"),
        ("1-3 AG", "3-1 AG"),
        ("4 AG", "4-4 AG"),
        ("4 AG", "\uff14 AG"),
        ("6+ AG", "\uff16+ AG"),
        ("$229", "$22\uff19"),
        ("1-3 AG", "1-4 AG"),
        ("4 AG", "5 AG"),
        ("4 AG = $229", "4-3 AG = $229\n\n4 AG = $229"),
        ("5 AG = $268", "5 AG = $268\n\n6 AG = $300"),
        ("$308", "$308\n\n8 AG = $350"),
        ("$308", "$308\n\n7-9 AG = $350"),
        ("$308", "$308\n\n7+ AG = $350"),
        ("5 AG", "5+ AG"),
        ("6+ AG", "7+ AG"),
        ("6+ AG", "5+ AG"),
        ("6+ AG", "16+ AG"),
        ("6+ AG", "6 AG"),
        ("6+ AG", "6 + AG"),
        ("6+ AG", "6+4 AG"),
        ("6+ AG", "6+ people"),
        ("= $308", "= 308"),
        ("= $308", "= $308.50"),
        ("$217", "$0"),
        ("$308", "$0"),
        ("$536", "$0"),
        ("$342", "$0"),
        ("$91", "$0"),
        ("$769", "$0"),
        ("$205.66", "$0"),
        ("$205.66", "$0.00"),
        ("$205.66", "$205.6"),
        ("$205.66", "$205.666"),
        ("$205.66", "$205.\uff166"),
        ("$769", "$769.00"),
        ("$536", "$1,06"),
        ("$536", "$1,0622"),
        ("$536", "$1234,567"),
        # One month that exists, alone on its line.
        ("10/26", "13/26"),
        ("10/26", "0/26"),
        ("10/26", "01/26"),
        ("10/26", "10/2\uff16"),
        ("10/26", "10 / 26"),
        ("10/26", "10/2026"),
        ("10/26", "10/26/27"),
        ("10/26", "10/26 of the amount"),
        ("10/26", "$1,200 x 10/26"),
        ("10/26", "From 10/26 on"),
        ("10/26", "10/26\n\n11/26"),
        ("10/26", "10/25 - 10/26"),
        # The numbers of the seven columns and nothing else around the row.
        ("5 6 7", "5 6 8"),
        ("5 6 7", "5 6 7 8"),
        ("1 2 3", "Add these: 1 2 3"),
        ("$205.66", "$205.66\n\nThe amounts are shared by all members."),
        ("$205.66", "$205.66\n"),
        ("\n\n4 AG", "\n4 AG"),
        ("\n\n4 AG", " 4 AG"),
        # No line can be missing.
        *((f"{line}\n\n", "") for line in ROW.split("\n\n")[:-1]),
        ("\n\n$205.66", ""),
        (ROW[ROW.index("1-3 AG") : ROW.index("6+ AG")] + "6+ AG", "1+ AG"),
    ],
)
def test_a_row_of_another_form_is_refused(old, new):
    assert rr.parse(json.dumps(row_entry()))
    text = ROW.replace(old, new, 1)
    assert text != ROW
    lines = text.split("\n\n")
    month = next((line for line in lines if "/" in line), "10/26")
    last = next((line.split(" = ")[0] for line in lines if "+ AG" in line), "6+ AG")
    for signs in (SIGNS, [month, last]):
        with pytest.raises(ValueError):
            rr.parse(json.dumps(row_entry(text, signs=signs)))


@pytest.mark.parametrize(
    "text",
    [
        "Benefits issued from 10/22 to 12/22.",
        "The amounts of the table hold from 10/26.",
        "In 10/26 the award is the base amount reduced by the amount shown.",
        "He quit his job on 6/14.",
        "10/26",
    ],
)
def test_a_date_outside_such_a_row_keeps_its_demand(monkeypatch, text):
    before = formulas(text), demands(text)
    assert before[0] and before[1][0]

    install(monkeypatch, row_entry())
    assert (formulas(text), demands(text)) == before
    for signs in (SIGNS, ["10/26"], [text]):
        with pytest.raises(ValueError):
            rr.parse(json.dumps(row_entry(text, signs=signs)))


@pytest.mark.parametrize(
    "changes",
    [
        dict(signs=[]),
        dict(signs=["10/26"]),
        dict(signs=["6+ AG"]),
        dict(signs=["6+ AG", "10/26"]),
        dict(signs=["10/26", "6+"]),
        dict(signs=["10/26", "6+ AG", "1-3 AG"]),
        dict(signs="10/26"),
        dict(text=None),
        dict(physical_start=1),
        dict(source_text_sha256=rr.text_sha256(ROW + ".")),
        dict(operand_words=[["six", "more"]]),
        dict(pairs=["heating/cooling"]),
    ],
)
def test_the_entry_names_both_signs_of_the_whole_stored_text(changes):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row_entry() | changes))


def test_a_row_inside_a_longer_text_has_no_entry(monkeypatch):
    text = ROW + "\n\nOther amounts follow."
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row_entry(text) | dict(text=ROW)))
    before = formulas(text), demands(text)
    install(monkeypatch, row_entry())
    assert (formulas(text), demands(text)) == before


@pytest.mark.parametrize("old,new", [("$229", "$231"), ("10/26", "10/27")])
def test_another_edition_keeps_every_demand(monkeypatch, old, new):
    text = ROW.replace(old, new)
    before = formulas(text), demands(text)
    assert before[0]
    install(monkeypatch, row_entry())
    assert (formulas(text), demands(text)) == before


def test_a_list_that_cannot_be_read_clears_nothing(monkeypatch):
    before = formulas(ROW), demands(ROW)
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(row_entry()) + "\n{"))
    assert (formulas(ROW), demands(ROW)) == before


def test_the_entry_is_no_other_reading(monkeypatch):
    install(monkeypatch, row_entry())
    assert rr.lookup(CITE, ROW) == ()
    assert not rr.matching(CITE, ROW, numbers=True)
    assert not rr.inventory_positions(CITE, ROW)
    assert not rr.numeric(rr.matching(CITE, ROW, joined=True))
