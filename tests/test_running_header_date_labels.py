"""The page counter between ``Effective Date:`` and ``Approval Date:`` (#2786).

State plan pages print a bare page counter between two footer labels. The
sibling-page witness releases that counter and nothing else of the line, and
only where the whole line is such a footer. All page text here is synthetic; the
footer forms and the two titles are those of the stored CHIP plan pages.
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
TITLE = "State Plan for the Idaho State Children's Health Insurance Program"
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
        "Effective Date: 3/1/2020 {n} Approval Date: 6/30/2020",
        "Effective Date: 3-1-2020 {n} Approval Date: ____________",
        "Effective Date: Mar. 1, 2020 {n} Approval Date:____",
        "Effective Date: March 1st, 2020 {n} Approval Date: June 2nd, 2020",
        "Effective Date: March 3rd, 2020 {n} Approval Date: June 4th, 2020",
        "Effective Date: March 11th, 2020 {n} Approval Date: June 12th, 2020",
        "Effective Date: March 13th, 2020 {n} Approval Date: June 21st, 2020",
        "Effective Date: March 22nd, 2020 {n} Approval Date: June 23rd, 2020",
        "Effective Date: February 29, 2020 {n} Approval Date:",
        "Effective Date: March 31, 2020 {n} Approval Date: May 31, 2020",
        "Effective Date: March 1, 2020 {n} Approval Date: __",
        "Effective Date: March 1, 2020 {n} Approval Date: Model Application "
        "Template for the State Children's Health Insurance Program",
        "Effective Date: March 1, 2020 {n} Approval Date: June 30, 2020 State Plan "
        "for the Idaho State Children\u2019s Health Insurance Program",
    ],
)
@pytest.mark.parametrize("offset", [0, -2, 40, 140])
def test_the_counter_is_released(line, offset):
    pages, source = siblings(line, offset=offset), page(line, 6 + offset)
    found = released(source, _page(DOC, 6), pages)
    assert found == [(RULE, str(6 + offset))]


def test_a_zero_padded_counter_is_released():
    line = LINE.replace("{n}", "{n:03d}")
    found = released(page(line, 6), _page(DOC, 6), siblings(line))
    assert found == [(RULE, "006")]


def test_a_number_that_means_something_and_counts_with_the_pages_is_released():
    """The accepted limit (`docs/validator-checks.md`): the proof reads no meaning."""

    below = (
        "The number immediately before Approval Date is the maximum household "
        "size eligible for benefits."
    )
    pages = {m: f"{LINE.format(n=m)}\n{below}\n{BODY}" for m in range(1, 10)}
    for source in (pages[6], f"{LINE.format(n=6)}\n{BODY}"):
        assert released(source, _page(DOC, 6), pages) == [(RULE, "6")]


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
    "counter-before-both": (
        "{n} ZZ-20-0001 Approval Date: June 30, 2020 Effective Date: March 1, 2020"
    ),
    "words-between": "Effective Date: March 1, 2020 limit {n} Approval Date:",
    "counter-is-the-day": "Effective Date: March {n}, 2020 Approval Date:",
    "counter-ends-a-date": "Effective Date: March 1, {n} Approval Date:",
    "counter-in-a-numeric-date": "Effective Date: 3/{n}/2020 Approval Date:",
    "day-of-month-before": "Day of month - Effective Date: March 1, 2020 {n} Approval Date: 30",
    "day-of-month-blank-after": "Day of month - Effective Date: March 1, 2020 {n} Approval Date:",
    "year-before": "Year (YY) Effective Date: March 1, 2020 {n} Approval Date: 18",
    "number-alone-after": "Effective Date: March 1, 2020 {n} Approval Date: 30",
    "plan-number-before": "SPA # ZZ-20-0001 Effective Date: March 1, 2020 {n} Approval Date:",
    "word-joined-before": "Non-Effective Date: March 1, 2020 {n} Approval Date:",
    "text-after": "Effective Date: March 1, 2020 {n} Approval Date: the limit is 30 days",
    "money": "Effective Date: March 1, 2020 {n} Approval Date: fee $25",
    "decimal": "Effective Date: 1.{n} Approval Date:",
    "pair-twice": (
        "Effective Date: March 1, 2020 {n} Approval Date: Effective Date: 7 Approval Date:"
    ),
    "first-label-twice": (
        "Effective Date: March 1, 2020 {n} Approval Date: June 30, 2020 Effective Date: May 1, 2020"
    ),
    "second-label-twice": (
        "Effective Date: March 1, 2020 {n} Approval Date: June 30, 2020 "
        "Approval Date: July 1, 2020"
    ),
    "other-case": "EFFECTIVE DATE: March 1, 2020 {n} APPROVAL DATE:",
    "no-first-colon": "Effective Date March 1, 2020 {n} Approval Date:",
    "no-second-colon": "Effective Date: March 1, 2020 {n} Approval Date",
    "joined-to-the-second-label": "Effective Date: March 1, 2020 {n}Approval Date:",
    "impossible-date": "Effective Date: 2/30/2020 {n} Approval Date:",
    "impossible-month": "Effective Date: 13/1/2020 {n} Approval Date:",
    "impossible-named-date": "Effective Date: February 30, 2020 {n} Approval Date:",
    "no-leap-day": "Effective Date: February 29, 2021 {n} Approval Date:",
    "month-zero": "Effective Date: 0/1/2020 {n} Approval Date:",
    "day-zero": "Effective Date: 1/0/2020 {n} Approval Date:",
    "named-day-zero": "Effective Date: March 0, 2020 {n} Approval Date:",
    "year-zero": "Effective Date: 2/29/0000 {n} Approval Date:",
    "named-year-zero": "Effective Date: February 29, 0000 {n} Approval Date:",
    "approval-year-zero": "Effective Date: March 1, 2020 {n} Approval Date: 2/29/0000",
    "ordinal-1th": "Effective Date: March 1th, 2020 {n} Approval Date:",
    "ordinal-11st": "Effective Date: March 11st, 2020 {n} Approval Date:",
    "ordinal-12nd": "Effective Date: March 12nd, 2020 {n} Approval Date:",
    "ordinal-13rd": "Effective Date: March 13rd, 2020 {n} Approval Date:",
    "ordinal-22th": "Effective Date: March 22th, 2020 {n} Approval Date:",
    "approval-ordinal-2st": "Effective Date: March 1, 2020 {n} Approval Date: June 2st, 2020",
    "title-twice": f"Effective Date: March 1, 2020 {{n}} Approval Date: {TITLE} {TITLE}",
    "one-underscore": "Effective Date: March 1, 2020 {n} Approval Date: _",
    "one-underscore-joined": "Effective Date: March 1, 2020 {n} Approval Date:_",
    "joined-to-the-first-label": "Effective Date:{n} Approval Date:",
    "joined-to-the-date": "Effective Date: March 1, 2020{n} Approval Date:",
    "date-joined-to-the-first-label": "Effective Date:3/1/2020 {n} Approval Date:",
    "date-joined-to-the-second-label": "Effective Date: March 1, 2020 {n} Approval Date:6/30/2020",
    "title-joined-to-the-label": (
        f"Effective Date: March 1, 2020 {{n}} Approval Date:{TITLE}"
    ),
    "title-joined-to-the-date": (
        f"Effective Date: March 1, 2020 {{n}} Approval Date: 6/30/2020{TITLE}"
    ),
    "unknown-title": (
        "Effective Date: March 1, 2020 {n} Approval Date: Oklahoma Title XXI Revised"
    ),
    "title-without-its-apostrophe": (
        "Effective Date: March 1, 2020 {n} Approval Date: State Plan for the Idaho "
        "State Childrens Health Insurance Program"
    ),
    "impossible-approval-date": "Effective Date: March 1, 2020 {n} Approval Date: June 31, 2020",
    "advancing-approval-day": (
        "Effective Date: March 1, 2020 5 Approval Date: June {n}, 2020"
    ),
    "two-advancing-numbers": (
        "Effective Date: March 1, 2020 {n} Approval Date: June {n}, 2020"
    ),
    "page-word-beside-a-date": "Effective Date: March 1, 2020 Page {n}",
    "year-zero-other-day": "Effective Date: 3/1/0000 {n} Approval Date:",
    "named-year-zero-other-day": "Effective Date: March 1, 0000 {n} Approval Date:",
    "no-date": "Effective Date: {n} Approval Date:",
    "no-date-but-an-approval-date": "Effective Date: {n} Approval Date: June 30, 2020",
    "no-date-with-a-title": (
        "Effective Date: {n} Approval Date: Oklahoma Title XXI Revised"
    ),
    "no-date-blank-to-fill-in": "Effective Date: {n} Approval Date: ________",
    "month-and-year-only": "Effective Date: March 2020 {n} Approval Date:",
}


@pytest.mark.parametrize("top", [True, False], ids=["top", "bottom"])
@pytest.mark.parametrize("line", KEPT.values(), ids=KEPT)
def test_another_line_keeps_every_demand(line, top):
    def with_line(n, body):
        text = line.format(n=n)
        return f"{text}\n\n{body}" if top else f"{body}\n\n{text}"

    pages = {m: with_line(m, f"{BODY}\nBody {m}.") for m in range(1, 10)}
    source, citation = with_line(6, BODY), _page(DOC, 6)
    assert released(source, citation, pages) == []
    assert _readings(source, citation, pages) == _readings(source, citation, None)


@pytest.mark.parametrize(
    "date", ["March 1, 20", "March 1, 202", "3/1/20", "3-1-20", "3/1-2020"]
)
def test_a_number_after_an_incomplete_date_keeps_its_demand(date):
    """``March 1, 20 20`` can be a year that the text extraction split."""

    line = f"Effective Date: {date} {{n}} Approval Date:"
    pages = siblings(line, offset=14)
    assert released(page(line, 20), _page(DOC, 6), pages) == []


def test_a_part_of_the_date_keeps_its_demand_whatever_explains_it():
    """The three outside-review pages: the text above or below names the year."""

    footer = "Effective Date: {n} Approval Date:"
    below = "The Effective Date above is the last two digits of the year."
    citation = _page(DOC, 6)
    alone = {m: f"{footer.format(n=m + 14)}\n{BODY}" for m in range(1, 6)}
    above = {m: f"Year (YY)\n{text}" for m, text in alone.items()}
    explained = {m: f"{footer.format(n=m + 14)}\n{below}\n{BODY}" for m in range(1, 10)}
    for source, pages in (
        (f"{footer.format(n=20)}\n{below}\n{BODY}", explained),
        (f"{footer.format(n=20)}\n{BODY}", above),
        (f"Year (YY)\n{footer.format(n=20)}\n{BODY}", above),
    ):
        assert released(source, citation, pages) == []
        assert _readings(source, citation, pages) == _readings(source, citation, None)


def test_an_ordinary_header_stands_with_a_counter_at_the_bottom():
    title = "SAMPLE PLAN {n} of 9"
    pages = {
        m: f"{title.format(n=m)}\n\n{page(LINE, m, f'{BODY} {m}')}"
        for m in range(1, 10)
    }
    source = f"{title.format(n=6)}\n\n{page(LINE, 6)}"
    assert released(source, _page(DOC, 6), pages) == [
        (labels.RULE_SIBLING_PAGE_HEADER, "6"),
        (labels.RULE_SIBLING_PAGE_HEADER, "9"),
        (RULE, "6"),
    ]


def test_a_year_is_never_a_counter():
    pages = siblings(LINE, offset=2015)
    assert released(page(LINE, 2021), _page(DOC, 6), pages) == []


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
    line = f"{LINE}\n{LINE.replace('March', 'April')}"
    assert released(page(line, 6), _page(DOC, 6), siblings(line)) == []


def test_the_line_keeps_its_arithmetic_reading():
    """The dates of the line are not typography for the formula checks."""

    line = "Effective Date: 3/1/2020 {n} Approval Date: 10/24/2020"
    source, citation = page(line, 6), _page(DOC, 6)
    with witness.document_pages_scope(_provider(siblings(line))):
        assert released(source, citation, siblings(line)) == [(RULE, "6")]
        with sc._proven_running_header_scope(citation, source):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()


def test_the_counter_alone_at_the_top_edge_is_released():
    pages = {m: f"{LINE.format(n=m)}\n\n{BODY}\nBody {m}." for m in range(1, 10)}
    source = f"{LINE.format(n=6)}\n\n{BODY}"
    assert released(source, _page(DOC, 6), pages) == [(RULE, "6")]


def test_a_recorded_page_line_stands_with_a_counter_at_the_bottom():
    header = "10/24 VOLUME V, PART II, PAGE 12"
    citation = "us-va/manual/dss/snap/full-manual/page-40"
    source = f"{header}\n\n{page(LINE, 40)}"
    assert released(source, citation, siblings(LINE, range(35, 46))) == [
        (labels.RULE_RUNNING_HEADER, header),
        (RULE, "40"),
    ]


def test_a_recorded_page_line_keeps_its_proof_beside_such_a_line():
    header = "10/24 VOLUME V, PART II, PAGE 12"
    citation = "us-va/manual/dss/snap/full-manual/page-40"
    pages = {m: f"{LINE.format(n=m)}\n\nBody {m}." for m in range(35, 46)}
    source = f"{LINE.format(n=40)}\n{header}\n\n{BODY}"
    assert released(source, citation, pages) == [(labels.RULE_RUNNING_HEADER, header)]


OK_PLAN = "us-ok/policy/cms/chip-state-plan/spa/ok-chipspa-18-0001/approval-package"
OK_LINE = "Effective Date: {n} Approval Date: Oklahoma Title XXI Revised"


def ok_page(m):
    return f"{OK_LINE.format(n=m - 3)}\n{BODY}"


def test_undated_plan_counter_releases_only_the_counter():
    pages = {m: ok_page(m) for m in range(4, 9)}
    source, citation = pages[5], _page(OK_PLAN, 5)
    assert _readings(source, citation, None)[1:] == ([2.0, 15.0], {2.0, 15.0})
    assert released(source, citation, None) == []
    assert released(source, _page(DOC, 5), pages) == []
    assert released(source, citation, pages) == [(RULE, "2")]
    assert _readings(source, citation, pages)[1:] == ([15.0], {15.0})


@pytest.mark.parametrize("ordinal", [5, 8], ids=["target", "fourth-witness"])
@pytest.mark.parametrize(
    "change",
    [
        lambda s: "Year (YY)\n" + s,
        lambda s: s.replace("\n", "\nYear (YY)\n", 1),
        lambda s: s.replace("\n", "\nThe Effective Date above gives the year.\n", 1),
        lambda s: s + "\nThe Effective Date above is the last two digits of the year.",
        lambda s: s.replace("Revised", "Amended"),
        lambda s: s.replace(" Approval", "  Approval"),
        lambda s: s.replace(s.split()[2], "27", 1),
        lambda s: page(OK_LINE, s.split()[2]),
        lambda s: s + "\n" + s.splitlines()[0],
        lambda s: s + "\r",
    ],
)
def test_undated_counter_requires_the_same_proof_on_each_page(ordinal, change):
    pages = {m: ok_page(m) for m in range(4, 9)}
    pages[ordinal] = change(pages[ordinal])
    assert released(pages[5], _page(OK_PLAN, 5), pages) == []


def test_undated_counter_yields_to_existing_proof():
    pages = {
        m: f"{ok_page(m).splitlines()[0]}\n{LINE.format(n=m)}\n{BODY}"
        for m in range(4, 9)
    }
    assert released(pages[5], _page(OK_PLAN, 5), pages) == [(RULE, "5")]
