"""The page counter between ``Effective Date:`` and ``Approval Date:`` (#2786).

State plan pages print a bare page counter between two footer labels. The
sibling-page witness releases that counter and nothing else of the line. All
source text here is synthetic; the shapes are modeled on state plan pages.
"""

import pytest

from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import running_header_witness as witness
from axiom_encode.harness import source_completeness as sc
from tests.test_running_header_witness import _page, _provider, _readings

DOC = "us-zz/policy/agency/state-plan/amendment-20-0001"
BODY = (
    "The State covers a child in a household.\n"
    "The family reports a change within 15 days.\n"
    "The agency keeps the record.\n"
    "The agency reviews the case."
)
LINE = "Effective Date: March 1, 2020 {n} Approval Date: June 30, 2020"
RULE = "running-header/date-label-page-counter"


def page(line, n, body=BODY):
    return f"{body}\n\n{line.format(n=n)}"


def siblings(line, pages=range(1, 10), offset=0):
    return {m: page(line, m + offset, f"{BODY}\nBody {m}.") for m in pages}


def released(source, citation, pages):
    with witness.document_pages_scope(_provider(pages) if pages else None):
        return [
            (item.rule, source[item.span[0] : item.span[1]])
            for item in labels.structural_label_discharges(
                source, corpus_citation_path=citation
            )
            if item.rule.startswith("running-header/")
        ]


@pytest.mark.parametrize(
    "line",
    [
        LINE,
        "Effective Date: {n} Approval Date:",
        "Effective Date: 3/1/2020 {n} Approval Date: 6/30/2020",
        "SPA # ZZ-20-0001 Effective Date: Mar. 1, 2020 {n} Approval Date: 6-30-20",
    ],
)
@pytest.mark.parametrize("offset", [0, -2, 40])
def test_the_counter_is_released(line, offset):
    pages, source = siblings(line, offset=offset), page(line, 6 + offset)
    found = released(source, _page(DOC, 6), pages)
    assert found == [(RULE, str(6 + offset))]


def test_only_the_counter_loses_its_demand():
    source, pages = page(LINE, 6), siblings(LINE)
    citation = _page(DOC, 6)
    _, view, typed = _readings(source, citation, pages)
    _, old_view, old_typed = _readings(source, citation, None)
    assert 6.0 in old_typed and old_typed - typed == {6.0}
    old_view.remove(6.0)
    assert view == old_view


KEPT = {
    "one-label": "Effective Date: March 1, 2020 {n}",
    "other-label-only": "{n} Approval Date: June 30, 2020",
    "counter-before-both": "{n} ZZ-20-0001 Approval Date: x Effective Date: y",
    "words-between": "Effective Date: March 1, 2020 limit {n} Approval Date: x",
    "counter-is-the-day": "Effective Date: March {n}, 2020 Approval Date: x",
    "counter-ends-a-date": "Effective Date: March 1, {n} Approval Date: x",
    "counter-in-a-numeric-date": "Effective Date: 3/{n}/2020 Approval Date: x",
    "money": "Effective Date: {n} Approval Date: fee $25",
    "percent": "Effective Date: {n} Approval Date: at 50%",
    "decimal": "Effective Date: 1.{n} Approval Date: x",
    "labels-twice": (
        "Effective Date: {n} Approval Date: x Effective Date: 7 Approval Date: y"
    ),
    "part-of-a-word": "Non-Effective Date: {n} Approval Date: x",
    "page-word-beside-a-date": "Effective Date: March 1, 2020 Page {n}",
}


@pytest.mark.parametrize("line", KEPT.values(), ids=KEPT)
def test_another_position_keeps_every_demand(line):
    source, citation = page(line, 6), _page(DOC, 6)
    pages = siblings(line)
    assert released(source, citation, pages) == []
    assert _readings(source, citation, pages) == _readings(source, citation, None)


@pytest.mark.parametrize(
    "date", ["March 1, 20", "March 1, 202", "3/1/20", "3-1-20", "3/1-2020"]
)
def test_a_number_after_an_incomplete_date_keeps_its_demand(date):
    """``March 1, 20 20`` can be a year that the text extraction split."""

    line = f"Effective Date: {date} {{n}} Approval Date: x"
    pages = siblings(line, offset=14)
    assert released(page(line, 20), _page(DOC, 6), pages) == []


def test_a_year_is_never_a_counter():
    line = "Effective Date: {n} Approval Date:"
    pages = siblings(line, offset=2015)
    assert released(page(line, 2021), _page(DOC, 6), pages) == []


@pytest.mark.parametrize(
    "pages",
    [
        pytest.param(None, id="no-pages-bound"),
        pytest.param(siblings(LINE, pages=(1, 2, 3)), id="three-siblings"),
        pytest.param(
            siblings(LINE, pages=(1, 2, 3)) | siblings(LINE, (7, 8, 9), offset=1),
            id="two-offsets",
        ),
        pytest.param(siblings(LINE.format(n=6)), id="the-same-number-on-each-page"),
        pytest.param(
            siblings(LINE.replace("March 1", "April 1")), id="siblings-with-other-dates"
        ),
    ],
)
def test_without_the_proof_the_counter_keeps_its_demand(pages):
    assert released(page(LINE, 6), _page(DOC, 6), pages) == []


def test_the_line_in_the_middle_of_the_page_keeps_its_demand():
    source = f"{BODY}\n{LINE.format(n=6)}\n{BODY}"
    assert released(source, _page(DOC, 6), siblings(LINE)) == []


def test_another_item_at_the_edge_keeps_its_proof():
    """What the witness proved before, it still proves."""

    line = f"{LINE}\nPage {{n}}"
    found = released(page(line, 6), _page(DOC, 6), siblings(line))
    assert found == [(labels.RULE_SIBLING_PAGE_HEADER, "6")]


def test_two_such_lines_at_one_edge_prove_neither():
    line = f"AA {LINE}\nZZ {LINE}"
    assert released(page(line, 6), _page(DOC, 6), siblings(line)) == []


def test_the_line_keeps_its_arithmetic_reading():
    """The dates of the line are not typography for the formula checks."""

    line = "Effective Date: 3/1/2020 {n} Approval Date: 10/24"
    source, citation = page(line, 6), _page(DOC, 6)
    with witness.document_pages_scope(_provider(siblings(line))):
        assert released(source, citation, siblings(line)) == [(RULE, "6")]
        with sc._proven_running_header_scope(citation, source):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()


def test_a_recorded_page_line_keeps_its_proof_beside_such_a_line():
    header = "10/24 VOLUME V, PART II, PAGE 12"
    citation = "us-va/manual/dss/snap/full-manual/page-40"
    pages = {m: f"{LINE.format(n=m)}\n\nBody {m}." for m in range(35, 46)}
    source = f"{LINE.format(n=40)}\n{header}\n\n{BODY}"
    assert released(source, citation, pages) == [(labels.RULE_RUNNING_HEADER, header)]
