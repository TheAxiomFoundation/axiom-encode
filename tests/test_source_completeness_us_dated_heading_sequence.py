"""Dated section headings proven by the other pages of the manual (shape 14).

A manual page prints ``<N> <Title> <PROG> Manual <date>`` for each section.
Shape 8 releases N only when the page's own outline names it. Here the bound
sibling pages prove it: N stands in order between the dated headings of the
pages around it (`dated_heading_sequence`).

Every known-bad case keeps main's demand, value for value: the same reader with
no bound pages gives the same view. All source text is synthetic.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import dated_heading_sequence as sequence
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.running_header_witness import document_pages_scope
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from tests.scaling import assert_linear_growth, lowest_work

DOC = "us-zz/manual/agency/food-manual"
UNIT = f"{DOC}/page-5"
SHAPE = "dated-heading-in-document-sequence"
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
TOP = "ABC CERTIFICATION MANUAL – SECTION 5000\n\n"
BODY = "The household reports the loan to the county office."


def _heading(number: str, title: str, date: str = "01/01/00") -> str:
    return f"{number} {title} ABC Manual {date}"


def _page(*parts: str, top: str = TOP) -> str:
    return top + "\n\n".join(parts)


STAMPED = _heading("5720", "Farm Loans")
OWN = _page(STAMPED, BODY)
PAGES = {
    2: _page(_heading("5600", "Shared Homes"), BODY),
    3: _page(BODY),
    4: _page(_heading("5700", "Counted Things"), BODY),
    5: OWN,
    6: _page(_heading("5730", "Rented Cars"), BODY),
    7: _page(_heading("5740", "Rented Boats"), BODY),
}


def _with(**changes: str | None) -> dict[int, str]:
    pages = dict(PAGES)
    for name, body in changes.items():
        ordinal = int(name.removeprefix("p"))
        if body is None:
            del pages[ordinal]
        else:
            pages[ordinal] = body
    return pages


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _view(source: str, citation: str = UNIT) -> list[tuple[int, int, float]]:
    return sorted(
        (occurrence.start, occurrence.end, occurrence.value)
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    )


def _typed(source: str, citation: str = UNIT) -> set[float]:
    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=_extractor(),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in issues
        if getattr(issue, "check", None) == VALUE_UNNAMED
    }


def _released(source: str, pages, citation: str = UNIT) -> list[str]:
    with document_pages_scope(lambda _citation: pages):
        shapes = sc._us_numeric_locator_shape_spans(
            source, corpus_citation_path=citation
        )
    return [source[start:end] for start, end in shapes.get(SHAPE, ())]


def _values(source: str, pages, citation: str = UNIT) -> list[float]:
    with document_pages_scope(lambda _citation: pages):
        return sorted(value for _start, _end, value in _view(source, citation))


def _own(source: str) -> dict[int, str]:
    """The pages with the unit's own page replaced by `source`."""

    return {**PAGES, 5: source}


# --- Released ------------------------------------------------------------------

RELEASED = [
    pytest.param(OWN, ["5720"], id="heading-on-one-line"),
    pytest.param(
        _page("5720 Farm Loans\n\nABC Manual 01/01/00 " + BODY),
        ["5720"],
        id="whole-line-with-the-stamp-on-the-next-line",
    ),
    pytest.param(
        _page(_heading("5720", "Farm Loans"), BODY, _heading("5721", "Tools"), BODY),
        ["5720", "5721"],
        id="two-headings-of-one-page",
    ),
    pytest.param(
        _page(_heading("5720.9", "Farm Loans"), _heading("5720.10", "Tools")),
        ["5720.9", "5720.10"],
        id="part-after-the-point-is-a-counter-not-a-decimal",
    ),
    pytest.param(
        _page(
            _heading("5720", "Farm Loans"),
            BODY,
            top="ABC CERTIFICATION MANUAL – SECTION 5000 5600 Shared Homes\n\n",
        ),
        ["5720"],
        id="first-line-names-other-sections-only",
    ),
]


def _assert_released(source: str, expected: list[str]) -> None:
    pages = _own(source)
    assert _released(source, pages) == expected
    released = {float(number) for number in expected}
    with document_pages_scope(None):
        off_view, off_typed = _view(source), _typed(source)
    with document_pages_scope(lambda _citation: pages):
        on_view, on_typed = _view(source), _typed(source)
    assert set(on_view) < set(off_view)
    assert {value for _s, _e, value in set(off_view) - set(on_view)} == released
    assert len(off_view) - len(on_view) == len(expected)
    assert released <= off_typed
    assert on_typed == off_typed - released


@pytest.mark.parametrize(("source", "expected"), RELEASED)
def test_heading_number_is_released(source, expected):
    _assert_released(source, expected)


def test_only_the_heading_with_a_name_title_is_released():
    source = _page(STAMPED, BODY, _heading("5721", "Maximum Loan"), BODY)
    assert _released(source, _own(source)) == ["5720"]


def test_sibling_title_that_agrees_keeps_the_release():
    top = "ABC CERTIFICATION MANUAL – SECTION 5000 5720 Farm Loans 5730 Rented Cars\n\n"
    pages = _with(p6=_page(_heading("5730", "Rented Cars"), top=top))
    assert _released(OWN, pages) == ["5720"]


@pytest.mark.parametrize("cue", ["See ABC", "under Section"])
def test_reference_in_a_sibling_first_line_is_not_an_outline_entry(cue):
    """A page on one line: its first line holds its body text too."""

    one_line = (
        "ABC CERTIFICATION MANUAL – SECTION 5000 5750 Rented Tools "
        f"The office acts. {cue} 5720 for the steps."
    )
    assert _released(OWN, {**PAGES, 8: one_line}) == ["5720"]


# --- Known-bad: the value keeps its demand ----------------------------------------


def _assert_kept(source: str, pages, citation: str = UNIT) -> None:
    assert _released(source, pages, citation) == []
    with document_pages_scope(None):
        off = _view(source, citation)
    with document_pages_scope(lambda _citation: pages):
        assert _view(source, citation) == off


def test_no_bound_pages_no_release():
    with document_pages_scope(None):
        shapes = sc._us_numeric_locator_shape_spans(OWN, corpus_citation_path=UNIT)
        assert not shapes.get(SHAPE)
        assert 5720.0 in _typed(OWN)
    for pages in (None, {}):
        _assert_kept(OWN, pages)


def test_failing_provider_no_release():
    def fail(_citation):
        raise OSError("corpus is not available")

    with document_pages_scope(fail):
        shapes = sc._us_numeric_locator_shape_spans(OWN, corpus_citation_path=UNIT)
        assert not shapes.get(SHAPE)


OUTLINE = "ABC CERTIFICATION MANUAL – SECTION 5000 5600 Shared Homes "
KEPT_SOURCE = [
    pytest.param(_page("5720 Farm Loans", BODY), id="heading-without-a-stamp"),
    pytest.param(
        _page("5720 Farm Loans are counted. ABC Manual 01/01/00"),
        id="stamp-in-the-next-sentence",
    ),
    pytest.param(
        _page("See ABC 5600 " + _heading("5720", "Farm Loans")),
        id="heading-in-the-middle-of-a-sentence",
    ),
    pytest.param(
        _page("$" + _heading("5720", "Farm Loans")), id="dollar-amount-at-line-start"
    ),
    pytest.param(
        _page(_heading("5,720", "Farm Loans")), id="number-with-a-digit-group"
    ),
    pytest.param(
        _page(_heading("5720", "households with Farm Loans")),
        id="lower-case-word-after-the-number",
    ),
    pytest.param(
        _page(_heading("5720", "Maximum Farm Loan")), id="title-names-a-quantity"
    ),
    pytest.param(
        _page(_heading("5720", "Farm Loans - Factor - 4.334")),
        id="title-with-a-value",
    ),
    pytest.param(
        _page("5720 Farm Loans XYZ Manual 01/01/00"), id="stamp-of-another-manual"
    ),
    pytest.param(
        _page(_heading("4720", "Farm Loans")), id="number-outside-the-page-family"
    ),
    pytest.param(
        _page(_heading("5720", "Farm Loans"), top="ABC CERTIFICATION MANUAL\n\n"),
        id="first-line-names-no-section",
    ),
    pytest.param(
        _page(f"The limit is $\n{_heading('5720', 'Farm Loans')}"),
        id="dollar-sign-on-the-line-before",
    ),
    pytest.param(
        _page(STAMPED, top=TOP.replace("5000", "5000 The Limit #")),
        id="first-line-ends-in-a-number-sign",
    ),
    pytest.param(
        _page("5720 Food Boxes may be issued as stated in the ABC Manual 01/01/00."),
        id="count-opens-a-sentence-that-cites-the-manual",
    ),
    pytest.param(
        _page("5720 Households received Food Boxes ABC Manual 01/01/00"),
        id="sentence-that-ends-in-a-capital-word",
    ),
    pytest.param(
        _page("5720 HOUSEHOLDS MAY RECEIVE FOOD BOXES UNDER THE ABC MANUAL 01/01/00."),
        id="sentence-in-capitals-that-cites-the-manual",
    ),
    pytest.param(
        _page("5720 Farm Loans (See ABC Manual 01/01/00)"),
        id="citation-of-the-manual-in-brackets",
    ),
    pytest.param(
        _page("5720 Farm Loans are in the ABC Manual 01/01/00."),
        id="sentence-of-small-words-that-cites-the-manual",
    ),
    pytest.param(
        _page(_heading("5720.05", "Farm Loans")), id="part-that-starts-with-zero"
    ),
    pytest.param(
        _page(STAMPED, top=TOP.replace("5000", "5000 The loan may not be more than")),
        id="first-line-breaks-off-inside-a-sentence",
    ),
    pytest.param(
        _page(f"The loan may not be more than\n{_heading('5720', 'Farm Loans')}"),
        id="wrapped-amount-in-the-middle-of-a-sentence",
    ),
    pytest.param(
        _page("The loan may not be more than", _heading("5720", "Farm Loans")),
        id="paragraph-break-in-the-middle-of-a-sentence",
    ),
    pytest.param(
        _page("The net income standard is:", "5720 Farm Loans", "ABC Manual 01/01/00"),
        id="amount-after-a-colon-with-the-stamp-on-the-next-line",
    ),
    pytest.param(
        _page("5710 Net Income\n5720 Farm Loans\nABC Manual 01/01/00"),
        id="table-row-above-a-page-foot-stamp",
    ),
    pytest.param(
        _page(f"The office counts approx.\n{_heading('5720', 'Farm Loans')}"),
        id="abbreviation-at-the-end-of-the-line-before",
    ),
    pytest.param(
        _page(f"1.\n{_heading('5720', 'Farm Loans')}"),
        id="list-label-on-the-line-before",
    ),
    pytest.param(
        _page(_heading("5725", "Maximum Loan"), _heading("5720", "Farm Loans")),
        id="higher-heading-that-names-a-quantity-before",
    ),
    pytest.param(
        _page(_heading("5650", "Farm Loans")), id="number-below-the-page-before"
    ),
    pytest.param(
        _page(_heading("5735", "Farm Loans")), id="number-above-the-page-after"
    ),
    pytest.param(_page(_heading("5700", "Farm Loans")), id="number-of-the-page-before"),
    pytest.param(
        _page(_heading("5725", "Farm Loans"), _heading("5720", "Tools")),
        id="headings-of-the-page-in-descending-order",
    ),
    pytest.param(
        _page(_heading("5720", "Farm Loans"), _heading("5720", "Farm Loans")),
        id="same-heading-twice-on-the-page",
    ),
]


@pytest.mark.parametrize("source", KEPT_SOURCE)
def test_unproven_heading_keeps_its_demand(source):
    _assert_kept(source, _own(source))


KEPT_PAGES = [
    pytest.param(_with(p5=None), id="own-page-not-in-the-corpus"),
    pytest.param(
        _with(p5=_page(_heading("5720", "Farm Tools"), BODY)),
        id="own-page-has-another-title",
    ),
    pytest.param(
        _with(p5=_page(_heading("5720", "Farm Loans", "02/01/00"), BODY)),
        id="own-page-has-another-date",
    ),
    pytest.param(_with(p2=None), id="one-heading-before"),
    pytest.param(_with(p7=None), id="one-heading-after"),
    pytest.param(
        _with(p2=_page(_heading("5800", "Shared Homes"))),
        id="second-heading-before-is-higher",
    ),
    pytest.param(
        _with(p7=_page(_heading("5710", "Rented Boats"))),
        id="second-heading-after-is-lower",
    ),
    pytest.param(
        _with(
            p7="XYZ POLICY MANUAL – SECTION 5000\n\n"
            "5740 Rented Boats XYZ Manual 01/01/00"
        ),
        id="neighbour-of-another-program",
    ),
    pytest.param(
        _with(
            p2="XYZ POLICY MANUAL – SECTION 5000\n\n"
            "5600 Shared Homes XYZ Manual 01/01/00"
        ),
        id="neighbour-of-another-program-before",
    ),
    pytest.param(
        {**PAGES, 9: _page(_heading("5720", "Other Loans"))},
        id="number-of-a-second-heading-on-a-far-page",
    ),
    pytest.param(
        {**PAGES, 9: _page("The office reviews " + _heading("5720", "Farm Loans"))},
        id="number-of-a-second-heading-inside-a-line",
    ),
    pytest.param(
        {**PAGES, 9: _page(_heading("5720", "Maximum Loan"))},
        id="number-of-a-second-heading-that-names-a-quantity",
    ),
    pytest.param(
        {**PAGES, 9: _page(_heading("5720", "Tools"), top="ABC MANUAL\n\n")},
        id="number-of-a-second-heading-on-a-page-with-no-section",
    ),
    pytest.param(
        {**PAGES, 9: _page("5720 Tools XYZ Manual 01/01/00")},
        id="number-of-a-second-heading-of-another-program",
    ),
    pytest.param(
        {**PAGES, 9: _page(_heading("5720", "Tools"), top=TOP.replace("5", "6"))},
        id="number-of-a-second-heading-in-another-section",
    ),
    pytest.param(
        _with(p4=_page(_heading("5700", "Tools"), _heading("5725", "Maximum Loan"))),
        id="nearest-heading-before-names-a-quantity-and-is-higher",
    ),
    pytest.param({**PAGES, 5: None}, id="own-page-with-no-body"),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nThe loan may not be more than"),
        id="page-before-breaks-off-inside-a-sentence",
    ),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nThe Standard:"), id="page-before-ends-in-a-colon"
    ),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nTHE LOAN MAY NOT BE MORE THAN"),
        id="page-before-breaks-off-in-capitals",
    ),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nThe loan costs the household"),
        id="page-before-ends-in-a-lower-case-word",
    ),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nThe Standard $"), id="page-before-ends-in-a-dollar"
    ),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nThe Standard ("), id="page-before-ends-in-a-bracket"
    ),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nThe Standard –"), id="page-before-ends-in-a-dash"
    ),
    pytest.param(
        _with(p4=PAGES[4] + "\n\nThe office acts under The"),
        id="page-before-ends-in-an-article",
    ),
    pytest.param(
        {1: PAGES[2], 2: PAGES[4], 5: OWN, 6: PAGES[6], 7: PAGES[7]},
        id="page-before-is-not-in-the-corpus",
    ),
    pytest.param(
        _own(_page(f"The office reviews {STAMPED}")),
        id="own-page-has-the-text-in-the-middle-of-a-sentence",
    ),
    pytest.param(
        _own(_page(STAMPED, BODY, top=TOP.replace("\n", " 5720 Tools\n", 1))),
        id="own-page-has-another-title-in-its-first-line",
    ),
]


@pytest.mark.parametrize("pages", KEPT_PAGES)
def test_sibling_pages_that_do_not_prove_the_number(pages):
    _assert_kept(OWN, pages)


def test_manual_whose_headings_name_another_program_is_kept():
    pages = {
        page: body.replace("ABC Manual", "XYZ Manual") for page, body in PAGES.items()
    }
    _assert_kept(pages[5], pages)


def test_number_in_order_but_outside_the_page_family_is_kept():
    source = OWN.replace("SECTION 5000", "SECTION 6000")
    _assert_kept(source, _own(source))


@pytest.mark.parametrize(
    "named", ["Farm Loan", "FarmLoans", "Farm Loans Overview", "Tools"]
)
@pytest.mark.parametrize("page", [3, 5], ids=["sibling-page", "own-page"])
def test_heading_with_another_title_than_its_outline_entry_is_kept(named, page):
    """The known-bad of shape 8: the outline calls the number something else.

    `Farm Loan` and `Farm Loans Overview` differ by one letter or one word.
    """

    top = f"{OUTLINE}5720 {named}\n\n"
    if page == 5:
        source = _page(_heading("5720", "Farm Loans"), BODY, top=top)
        _assert_kept(source, _own(source))
    else:
        _assert_kept(OWN, {**PAGES, 3: _page(BODY, top=top)})


def test_hyphen_difference_between_heading_and_outline_is_kept():
    source = _page(_heading("5720", "In-Kind Loans"), BODY)
    top = f"{OUTLINE}5720 In Kind Loans\n\n"
    _assert_kept(source, {**_own(source), 3: _page(BODY, top=top)})


@pytest.mark.parametrize("page", [3, 5], ids=["sibling-page", "own-page"])
def test_heading_with_another_title_than_its_bookmark_is_kept(page):
    body = f"{BODY}\n\n3B5720 Tools\n\n{BODY}"
    if page == 5:
        source = _page(_heading("5720", "Farm Loans"), body)
        _assert_kept(source, _own(source))
    else:
        _assert_kept(OWN, {**PAGES, 3: _page(body)})


@pytest.mark.parametrize(
    "entries",
    ["", " 5400 Shared Homes", " 5400 Shared Homes 5405 (By) Federal Statute"],
    ids=["no-entries", "entries", "line-that-is-no-list"],
)
def test_page_opening_needs_a_page_before_that_is_complete(entries):
    source = _page(STAMPED, BODY, top=TOP.replace("5000", f"5000{entries}"))
    pages = _own(source)
    assert _released(source, pages) == ["5720"]
    broken = PAGES[4] + "\n\nThe loan may not be more than"
    _assert_kept(source, {**pages, 4: broken})


def test_heading_below_the_page_opening_does_not_need_the_page_before():
    source = _page(BODY, STAMPED)
    pages = {**_own(source), 4: PAGES[4] + "\n\nThe loan may not be more than"}
    assert _released(source, pages) == ["5720"]


@pytest.mark.parametrize("title", ["Loans that are not Farm Loans", "Loans to a Farm"])
def test_title_with_small_words_is_released(title):
    _assert_released(_page(_heading("5720", title), BODY), ["5720"])


@pytest.mark.parametrize("token", ["3B5720 tools", "3B5720: Tools", "3B5720"])
def test_bookmark_whose_title_does_not_read_is_no_agreement(token):
    _assert_kept(OWN, {**PAGES, 3: _page(f"{BODY}\n\n{token}\n\n{BODY}")})


def test_bookmark_of_a_numbered_part_is_read():
    source = _page(_heading("5720.1", "Farm Loans"), BODY)
    pages = _own(source)
    assert _released(source, pages) == ["5720.1"]
    agrees = {**pages, 3: _page(f"{BODY}\n\n3B5720.1 Farm Loans\n\n{BODY}")}
    assert _released(source, agrees) == ["5720.1"]
    _assert_kept(source, {**pages, 3: _page(f"{BODY}\n\n3B5720.1 Tools\n\n{BODY}")})


def test_bookmark_with_the_same_title_keeps_the_release():
    pages = {**PAGES, 3: _page(f"{BODY}\n\n3B5720 Farm Loans\n\n{BODY}")}
    assert _released(OWN, pages) == ["5720"]


@pytest.mark.parametrize("cue", ["Moving to ABC", "Loan Section"])
def test_title_that_ends_in_a_reference_word_does_not_hide_another_title(cue):
    """The first line of the sibling page reads as entries: no reference."""

    top = f"ABC CERTIFICATION MANUAL – SECTION 5000 5700 {cue} 5720 Tools\n\n"
    _assert_kept(OWN, {**PAGES, 3: _page(BODY, top=top)})


def test_outline_number_with_a_full_stop_is_an_entry():
    top = f"{OUTLINE}5720. Tools\n\n"
    _assert_kept(OWN, {**PAGES, 3: _page(BODY, top=top)})


def test_reference_word_on_the_own_page_does_not_hide_another_title():
    top = f"{OUTLINE}of ABC 5720 Tools\n\n"
    source = _page(_heading("5720", "Farm Loans"), BODY, top=top)
    _assert_kept(source, _own(source))


@pytest.mark.parametrize(
    "citation",
    [
        "us-zz/manual/agency/food-manual/block-5",
        "us-zz/regulation/7/273/2/page-5",
        "uk/manual/agency/food-manual/page-5",
    ],
)
def test_other_units_keep_their_view(citation):
    _assert_kept(OWN, PAGES, citation)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            _page(STAMPED, "The office acts.", STAMPED), id="heading-twice-in-the-unit"
        ),
        pytest.param(
            _page(STAMPED, BODY, top=f"{OUTLINE}5720 Tools\n\n"),
            id="first-line-of-the-unit-has-another-title",
        ),
        pytest.param(
            _page(STAMPED, f"{BODY}\n\n3B5720 Tools\n\n{BODY}"),
            id="bookmark-of-the-unit-has-another-title",
        ),
        pytest.param(
            _page(_heading("5725", "Tools"), STAMPED),
            id="headings-of-the-unit-descend",
        ),
        pytest.param(
            _page(STAMPED, "The office reviews 5720 Tools ABC Manual 01/01/00"),
            id="second-heading-form-inside-a-sentence-of-the-unit",
        ),
    ],
)
def test_unit_text_that_differs_from_its_page_is_read_too(source):
    """The bound page alone would prove the heading."""

    assert _released(OWN, PAGES) == ["5720"]
    _assert_kept(source, PAGES)


@pytest.mark.parametrize(
    ("before", "expected"),
    [
        ("... are counted.", True),
        ("See ABC 5600.2.", True),
        ("See ABC 560.", True),
        ("is $45.", True),
        ("on 08/01/05.", True),
        ("in the table).", True),
        ("(10%).", True),
        ('the word "loan."', True),
        ("Is it a loan?", True),
        ("may not be more than", False),
        ("the standard is:", False),
        ("in the table)", False),
        ("approx.", False),
        ("Dept.", False),
        ("(max.)", False),
        ("U.S.", False),
        ("under A.", False),
        ("iv.", False),
        ("1.", False),
        ("Step 1.", False),
        ("1.2.", False),
        ("(a).", False),
        ("1).", False),
        ("(iv).", False),
        ("•.", False),
        (".", False),
        ("", False),
    ],
)
def test_sentence_end(before, expected):
    assert sequence._ends_a_sentence(before) is expected


def test_sibling_page_with_no_body_is_skipped():
    assert _released(OWN, {**PAGES, 3: None}) == ["5720"]
    assert _released(OWN, {1_000_000_000: PAGES[7], **_with(p7=None)}) == ["5720"]


def test_entry_longer_than_the_window_is_not_read_as_equal():
    """The title fills the part of the line that is read, and more follows it."""

    title = "Farm Loans" + " " * (sequence.WINDOW - 11) + "Overview"
    top = f"{OUTLINE}5720 {title}\n\n"
    _assert_kept(OWN, {**PAGES, 3: _page(BODY, top=top)})


# --- Only the digits of the heading's own number ------------------------------------


@pytest.mark.parametrize(
    ("tail", "value"),
    [
        ("30 days after the loan the office acts.", 30.0),
        ("$5,720 is the limit.", 5720.0),
        ("5720 households are counted.", 5720.0),
        ("| Size | Amount |\n| 1 | 5720 |", 5720.0),
        ("The loan is 45.50 at most.", 45.5),
    ],
)
@pytest.mark.parametrize("gap", [" ", "\n\n"], ids=["same-line", "next-paragraph"])
def test_real_value_after_the_heading_keeps_its_demand(tail, value, gap):
    source = _page(_heading("5720", "Farm Loans") + gap + tail)
    pages = _own(source)
    assert _released(source, pages) == ["5720"]
    with document_pages_scope(None):
        off = sorted(item for *_span, item in _view(source))
    on = _values(source, pages)
    assert value in on
    assert sorted([*on, 5720.0]) == off


# --- A heading directly after a sentence --------------------------------------------


@pytest.mark.parametrize(
    "before",
    [
        "These loans are excluded as income.",
        "These loans are excluded. See ABC 5600.2.",
        "The limit is $45.",
        "The office counts 45 loans (see the table).",
    ],
)
def test_heading_after_a_sentence_is_released(before):
    _assert_released(_page(f"{before} {STAMPED} {BODY}"), ["5720"])


def test_value_that_ends_the_sentence_before_keeps_its_demand():
    source = _page(f"The limit is $45. {STAMPED} {BODY}")
    assert 45.0 in _values(source, _own(source))


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(f"See ABC 5600 {STAMPED}", id="number-of-a-reference-before"),
        pytest.param(f"The office reviews {STAMPED}", id="middle-of-a-sentence"),
        pytest.param(f"The office reviews No. {STAMPED}", id="abbreviation-no"),
        pytest.param(f"The office reviews Sec. {STAMPED}", id="abbreviation-sec"),
        pytest.param(f"The office reviews Sect. {STAMPED}", id="abbreviation-sect"),
        pytest.param(f"The office counts approx. {STAMPED}", id="abbreviation-approx"),
        pytest.param(f"The office reviews Fig. {STAMPED}", id="abbreviation-fig"),
        pytest.param(f"The office reviews U.S. {STAMPED}", id="initials"),
        pytest.param(f"The office acts under A. {STAMPED}", id="single-letter"),
        pytest.param(f"1. {STAMPED}", id="list-label"),
        pytest.param(f"The factor is 0.{STAMPED}", id="decimal"),
        pytest.param(f"The factor is .{STAMPED}", id="decimal-with-no-zero"),
        pytest.param(f"The office acts; {STAMPED}", id="semicolon"),
        pytest.param(f"The office acts: {STAMPED}", id="colon"),
        pytest.param(f"The office acts, {STAMPED}", id="comma"),
        pytest.param(f"Does the office act? {STAMPED}", id="question-mark"),
        pytest.param(
            f"The limit is $45. 5720 households are counted. {BODY}",
            id="amount-ends-the-sentence-and-a-value-opens-the-next",
        ),
        pytest.param(
            f"The limit is $45. $5720 Farm Loans ABC Manual 01/01/00 {BODY}",
            id="amount-opens-the-next-sentence",
        ),
        pytest.param(
            "The office acts. 5720 Farm Loans are counted. ABC Manual 01/01/00",
            id="stamp-in-a-later-sentence",
        ),
        pytest.param(
            f"The office acts.{' ' * 600}{STAMPED}", id="blank-longer-than-the-window"
        ),
        pytest.param(f"Step 1. {STAMPED}", id="step-label"),
        pytest.param(f"iv. {STAMPED}", id="roman-label"),
        pytest.param(f"The office reviews Dept. {STAMPED}", id="abbreviation-dept"),
        pytest.param(
            "The office acts. " + _heading("5735", "Farm Loans"),
            id="number-out-of-the-sequence",
        ),
    ],
)
def test_number_that_no_sentence_end_precedes_is_kept(source):
    source = _page(source)
    _assert_kept(source, _own(source))


def test_heading_after_a_sentence_with_another_outline_title_is_kept():
    source = _page(f"{BODY} {STAMPED}")
    _assert_kept(
        source, {**_own(source), 3: _page(BODY, top=f"{OUTLINE}5720 Tools\n\n")}
    )


def test_page_on_one_line_is_released():
    source = f"{TOP.strip()} The office acts. {STAMPED} {BODY}"
    _assert_released(source, ["5720"])


def test_the_nearest_headings_of_a_page_are_its_neighbours():
    """The last headings of the page before, not its first ones."""

    before = _page(
        *(_heading(number, "Tools") for number in ("5600", "5601", "5702", "5725"))
    )
    _assert_kept(OWN, _with(p4=before))


def test_heading_in_the_middle_of_a_sentence_is_no_neighbour():
    middle = _page("The office reviews " + _heading("5710", "Tools"))
    assert _released(OWN, _with(p6=middle)) == []
    pages = {**PAGES, 6: middle, 7: PAGES[6], 8: PAGES[7]}
    assert _released(OWN, pages) == ["5720"]


def test_neighbour_after_a_sentence_counts():
    pages = _with(
        p6=_page(f"{BODY} " + _heading("5710", "Rented Cars")),
    )
    _assert_kept(OWN, pages)


# --- Cost ---------------------------------------------------------------------------


def test_work_grows_linearly_with_the_document():
    def work(size: int):
        pages = {
            page: _page(_heading(f"5{page:03d}", "Farm Loans"), BODY)
            for page in range(1, size + 1)
        }
        middle = size // 2

        def clear() -> None:
            sequence.dated_headings.cache_clear()
            sequence._outline_mentions.cache_clear()

        def check(released) -> None:
            assert released == [f"5{middle:03d}"]

        return lowest_work(
            lambda: _released(pages[middle], pages, f"{DOC}/page-{middle}"),
            check,
            setup=clear,
        )

    assert_linear_growth(work(200), work(800), input_ratio=4)


@pytest.mark.parametrize("kind", ["headings", "references"])
def test_work_grows_linearly_with_the_page(kind):
    top = "ABC CERTIFICATION MANUAL – SECTION 50000\n\n"

    def work(size: int):
        if kind == "headings":
            numbers = [f"5{1000 + index}" for index in range(size)]
            source = _page(*(_heading(number, "Tools") for number in numbers), top=top)
        else:
            numbers = ["51000"]
            words = " ".join(f"See ABC {52000 + index}." for index in range(size))
            source = _page(f"{top.strip()} {words}", _heading("51000", "Tools"), top="")
        pages = {
            2: _page(_heading("50100", "Shared Homes"), top=top),
            4: _page(_heading("50200", "Counted Things"), top=top),
            5: source,
            6: _page(_heading("59998", "Rented Cars"), top=top),
            7: _page(_heading("59999", "Rented Boats"), top=top),
        }

        def clear() -> None:
            sequence.dated_headings.cache_clear()
            sequence._outline_mentions.cache_clear()

        def run():
            with document_pages_scope(lambda _citation: pages):
                return sequence.dated_heading_sequence_spans(
                    source, corpus_citation_path=UNIT
                )

        def check(spans) -> None:
            assert [source[start:end] for start, end in spans] == numbers

        return lowest_work(run, check, setup=clear)

    assert_linear_growth(work(500), work(2000), input_ratio=4)
