"""A running header or footer proven against the other pages of its document.

`running_header_witness` proves an item at the top or the bottom edge of a
page unit when at least four other pages of the same document print the same
item except one page counter that advances with the page. Both gates that
read numbers from the source read the same proof: numeric recall
(`running-header/sibling-page-counter`) and the arithmetic reading of the
complete-source unit. Every look-alike below keeps its demand.

All source text here is synthetic. The shapes are modeled on three page
layouts: a title line with an ``N of M`` counter (Michigan-like), a page label
that the extraction joins to the first body line (Hawaii-like), and a revision
date with a page number (Virginia-like).
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import running_header_witness as witness
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

DOC = "us-zz/manual/agency/eligibility-manual/item-900"
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
FORMULA_OUTPUT = "complete-source-unit:formula-output/branch-without-output"
RULE = labels.RULE_SIBLING_PAGE_HEADER
LAST = 9
BODY = "The household reports a change within 15 days."


def _title(page: int, last: int = LAST) -> str:
    return f"ITEM 900 {page} of {last} SAMPLE POLICY TOPIC BPB 2026-001 5-1-2026"


def _title_page(page: int) -> str:
    return (
        f"{_title(page)}\nSAMPLE ELIGIBILITY MANUAL STATE OF EXAMPLE\n\n"
        f"Body text of page {page} describes the steps."
    )


TITLE_PAGES = {page: _title_page(page) for page in range(1, LAST + 1)}


def _label_page(page: int) -> str:
    """A title, then the page label; odd pages hold the label alone."""

    label = f"500-{page}"
    first = (
        f"{label}\n\n(a) The office keeps the record."
        if page % 2
        else f"{label} (a) The office keeps the record."
    )
    return f"SAMPLE RULES\n\n{first}\n\nThe office decides."


LABEL_DOC = "us-zz/regulation/sample-rules/chapter-500"
LABEL_PAGES = {page: _label_page(page) for page in range(1, 11)}


def _page(document: str, page: int) -> str:
    return f"{document}/page-{page}"


def _provider(pages):
    return lambda _citation: pages


def _view(source: str, citation: str) -> list[float]:
    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
            ),
        )
    )


def _analysis(source: str, citation: str) -> list[object]:
    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    return list(
        sc.analyze_complete_source_unit(
            candidate,
            source,
            corpus_citation_path=citation,
            test_cases=None,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile="legacy"
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
        ).issues
    )


def _typed(source: str, citation: str) -> set[float]:
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in _analysis(source, citation)
        if getattr(issue, "check", None) == VALUE_UNNAMED
    }


def _proven(source: str, citation: str) -> list[str]:
    """The proven items (the whole item, once each)."""

    found = [
        item.matched
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
        if item.rule == RULE
    ]
    return [source[a:b] for a, b in sorted(set(found))]


def _released(source: str, citation: str, pages) -> list[str]:
    """The number runs the proof releases."""

    with witness.document_pages_scope(_provider(pages)):
        return [
            source[item.span[0] : item.span[1]]
            for item in labels.structural_label_discharges(
                source, corpus_citation_path=citation
            )
            if item.rule == RULE
        ]


def _readings(source: str, citation: str, pages):
    with witness.document_pages_scope(_provider(pages) if pages else None):
        return (
            _proven(source, citation),
            _view(source, citation),
            _typed(source, citation),
        )


# -- released: numeric recall ---------------------------------------------------


def test_title_line_with_page_counter_is_proven():
    """An earlier page-label rule already drops `4 of 9`; the proof agrees."""

    source = f"{_title(4)}\nSAMPLE ELIGIBILITY MANUAL STATE OF EXAMPLE\n\n{BODY}"
    proven, view, typed = _readings(source, _page(DOC, 4), TITLE_PAGES)
    assert proven == [_title(4)]
    assert view == [15.0] and typed == {15.0}


def test_last_page_n_of_n_counter_is_released():
    """`9 of 9`: the slot is the first 9; the rest is the same on every page."""

    source = f"{_title(LAST)}\nSAMPLE ELIGIBILITY MANUAL STATE OF EXAMPLE\n\n{BODY}"
    proven, view, typed = _readings(source, _page(DOC, LAST), TITLE_PAGES)
    assert proven == [_title(LAST)]
    assert view == [15.0] and typed == {15.0}
    # Without the other pages the page counter is demanded twice.
    off_proven, off_view, off_typed = _readings(source, _page(DOC, LAST), None)
    assert off_proven == [] and off_view.count(9.0) == 2 and 9.0 in off_typed


def test_joined_page_label_head_token_is_released():
    """`500-6 (a) ...`: only the label goes; the rest of the line keeps its own."""

    source = f"SAMPLE RULES\n\n500-6 (a) The office acts within 30 days.\n\n{BODY}"
    proven, view, _typed_values = _readings(source, _page(LABEL_DOC, 6), LABEL_PAGES)
    assert proven == ["500-6"]
    assert 30.0 in view and 15.0 in view
    assert 500.0 not in view and 6.0 not in view
    off_view = _readings(source, _page(LABEL_DOC, 6), None)[1]
    assert {500.0, 6.0} <= set(off_view)


def test_bottom_page_footer_is_released():
    pages = {
        page: f"Rules of the program.\nMore text.\nEven more text.\n\n"
        f"Body {page}.\nClosing line.\nPage {page} of 12"
        for page in range(1, 13)
    }
    source = (
        f"Rules of the program.\nMore text.\nEven more text.\n\n{BODY}\nPage 7 of 12"
    )
    proven, view, _ = _readings(source, _page(DOC, 7), pages)
    assert proven == ["Page 7 of 12"]
    assert view == [15.0]


def test_four_supporting_pages_are_enough():
    pages = {page: TITLE_PAGES[page] for page in (1, 2, 3, 4, 5)}
    source = f"{_title(3)}\n\n{BODY}"
    assert _readings(source, _page(DOC, 3), pages)[0] == [_title(3)]


def test_document_page_numbers_need_not_be_contiguous():
    """Missing page rows do not break the counter; the offset is per page."""

    pages = {page: TITLE_PAGES[page] for page in (1, 2, 5, 7, 8)}
    source = f"{_title(4)}\n\n{BODY}"
    assert _readings(source, _page(DOC, 4), pages)[0] == [_title(4)]


# -- kept: numeric recall -------------------------------------------------------


KEPT = [
    pytest.param(
        f"The standard amount is 198 for this page.\n\n{BODY}",
        TITLE_PAGES,
        id="real-value-at-top-that-does-not-repeat",
    ),
    pytest.param(
        f"{_title(4)}\n\nSee {_title(4)} for the steps.\n\n{BODY}",
        TITLE_PAGES,
        id="header-text-also-in-the-body",
    ),
    pytest.param(
        f"{_title(4)}\nPage 4\n\n{BODY}",
        {
            page: f"{_title(page)}\nPage {page}\n\nBody {page}."
            for page in range(1, LAST + 1)
        },
        id="two-proven-items-at-one-edge",
    ),
    pytest.param(
        f"{_title(4)}\n\n{BODY}",
        {page: TITLE_PAGES[page] for page in (1, 2, 3)},
        id="three-supporting-pages",
    ),
    pytest.param(
        f"{_title(4)}\n\n{BODY}",
        {
            page: f"{_title(page + (1 if page > 5 else 0))}\n\nBody."
            for page in (1, 2, 3, 6, 7, 8, 9)
        },
        id="counter-offset-differs-on-the-other-pages",
    ),
    pytest.param(
        f"SAMPLE MANUAL SECTION 4\n\n{BODY}",
        {
            page: f"SAMPLE MANUAL SECTION {4 if page < 6 else 5}\n\nBody {page}."
            for page in range(1, 10)
        },
        id="section-counter-that-does-not-advance-with-the-page",
    ),
    pytest.param(
        f"Notice must be given within 10 days.\n\n{BODY}",
        {
            page: f"Notice must be given within 10 days.\n\nBody {page}."
            for page in range(1, 10)
        },
        id="identical-text-on-every-page",
    ),
    pytest.param(
        f"Fee schedule page 4: $25\n\n{BODY}",
        {
            page: f"Fee schedule page {page}: $25\n\nBody {page}."
            for page in range(1, 10)
        },
        id="money-on-the-line",
    ),
    pytest.param(
        f"Rate table page 4 at 50%\n\n{BODY}",
        {
            page: f"Rate table page {page} at 50%\n\nBody {page}."
            for page in range(1, 10)
        },
        id="percent-on-the-line",
    ),
    pytest.param(
        f"{'Long form question text ' * 10}page 4\n\n{BODY}",
        {
            page: f"{'Long form question text ' * 10}page {page}\n\nBody {page}."
            for page in range(1, 10)
        },
        id="line-longer-than-a-header",
    ),
    pytest.param(
        f"{BODY}\nSecond line.\nThird line.\n{_title(4)}\n\nMore body text.",
        TITLE_PAGES,
        id="header-in-the-middle-of-the-page",
    ),
    pytest.param(
        f"{BODY}\nSecond line.\nThird line.\nFourth line.\n"
        "TN No. 20-0001 Effective Date: March 1, 2020 Page 4",
        {
            page: f"Body {page}.\nSecond line.\nThird line.\nFourth line.\n"
            f"TN No. 20-0001 Effective Date: March 1, 2020 Page {page}"
            for page in range(1, 10)
        },
        id="dated-footer-with-a-page-counter",
    ),
    pytest.param(
        f"SAMPLE MANUAL Page 4 Revised February 13, 2026\n\n{BODY}",
        {
            page: f"SAMPLE MANUAL Page {page} Revised February 13, 2026\n\nBody."
            for page in range(1, 10)
        },
        id="dated-header-with-a-page-counter",
    ),
    pytest.param(
        f"SAMPLE MANUAL Page 4 effective 3/1/20\n\n{BODY}",
        {
            page: f"SAMPLE MANUAL Page {page} effective 3/1/20\n\nBody."
            for page in range(1, 10)
        },
        id="effective-date-line-with-a-page-counter",
    ),
    pytest.param(
        f"Income limits for household size 4\n\n{BODY}",
        {
            page: f"Income limits for household size {page}\n\nBody {page}."
            for page in range(1, 10)
        },
        id="content-keyed-to-the-page-without-a-page-cue",
    ),
    pytest.param(
        f"300-4\n\n{BODY}",
        {page: f"300-{page}\n\nBody {page}." for page in range(1, 10)},
        id="designator-prefix-not-in-the-document-path",
    ),
    pytest.param(
        f"SAMPLE MANUAL Page 4 Revised March 2020\n\n{BODY}",
        {
            page: f"SAMPLE MANUAL Page {page} Revised March 2020\n\nBody."
            for page in range(1, 10)
        },
        id="month-and-year-dated-header",
    ),
]


@pytest.mark.parametrize(("source", "pages"), KEPT)
def test_look_alike_keeps_every_demand(source, pages):
    citation = _page(DOC, 4)
    on = _readings(source, citation, pages)
    off = _readings(source, citation, None)
    assert on[0] == []
    assert on[1:] == off[1:]


def test_head_token_needs_a_page_with_the_label_alone():
    pages = {
        page: f"500-{page} (a) The office keeps the record.\n\nText."
        for page in range(1, 11)
    }
    source = "500-6 (a) The office acts within 30 days.\n\nText."
    proven, view, _ = _readings(source, _page(LABEL_DOC, 6), pages)
    assert proven == [] and 500.0 in view


@pytest.mark.parametrize(
    "provider",
    [
        pytest.param(None, id="no-provider"),
        pytest.param(lambda _c: None, id="provider-knows-no-pages"),
        pytest.param(lambda _c: {}, id="provider-returns-no-pages"),
        pytest.param(lambda _c: 1 / 0, id="provider-fails"),
    ],
)
def test_no_sibling_pages_prove_nothing(provider):
    source = f"{_title(4)}\n\n{BODY}"
    with witness.document_pages_scope(provider):
        assert (
            witness.running_header_items(source, corpus_citation_path=_page(DOC, 4))
            == ()
        )


def test_unit_that_is_not_a_page_proves_nothing():
    source = f"{_title(4)}\n\n{BODY}"
    assert _readings(source, f"{DOC}/section-4", TITLE_PAGES)[0] == []


def test_crlf_unit_proves_nothing():
    """The masker reads `\\n` lines; a CRLF unit is not proven, as in #2746."""

    pages = {page: body.replace("\n", "\r\n") for page, body in TITLE_PAGES.items()}
    source = f"{_title(4)}\r\n\r\n{BODY}"
    assert _readings(source, _page(DOC, 4), pages)[0] == []


def test_lone_number_line_proves_nothing():
    """A shape needs fixed text besides the counter."""

    pages = {page: f"{page + 10}\n\nBody {page}." for page in range(1, 10)}
    assert _readings(f"14\n\n{BODY}", _page(DOC, 4), pages)[0] == []


def test_page_with_the_shape_twice_does_not_support():
    pages = {
        page: f"{_title(page)}\n{_title(page)} copy\n{_title(page)}\n\nBody."
        for page in range(1, 10)
    }
    assert _readings(f"{_title(4)}\n\n{BODY}", _page(DOC, 4), pages)[0] == []


def test_head_token_inside_a_proven_line_is_one_item():
    """`500-6 SAMPLE RULES` is proven whole; its head token adds no item."""

    pages = {
        page: f"500-{page}\n\nText."
        if page == 3
        else f"500-{page} SAMPLE RULES\n\nText."
        for page in range(1, 11)
    }
    source = f"500-6 SAMPLE RULES\n\n{BODY}"
    assert _readings(source, _page(LABEL_DOC, 6), pages)[0] == ["500-6 SAMPLE RULES"]


def test_same_shape_twice_at_the_unit_edge_proves_nothing():
    source = f"{_title(4)}\n{_title(5)}\n\n{BODY}"
    assert _readings(source, _page(DOC, 4), TITLE_PAGES)[0] == []


def test_token_occurrence_ignores_longer_designators():
    text = "500-6 (a) See \u00a799-500-6 and 500-61; also 500-6.1 and 500-6."
    assert witness.token_occurrences(text, "500-6") == 2


# -- the recorded grammar stays -------------------------------------------------


VA_PAGE = "us-va/manual/dss/snap/full-manual/page-40"


def test_recorded_grammar_proves_without_sibling_pages():
    header = "10/24 VOLUME V, PART II, PAGE 12"
    source = f"TITLE\n\n{header}\n\n{BODY}"
    spans = labels.running_header_discharges(source, corpus_citation_path=VA_PAGE)
    assert [source[a:b] for a, b in (d.span for d in spans)] == [header]


def test_recorded_grammar_and_a_different_top_item_prove_neither():
    header = "10/24 VOLUME V, PART II, PAGE 12"
    pages = {
        page: f"Sample page {page} of the manual\n\nBody {page}."
        for page in range(35, 46)
    }
    source = f"Sample page 40 of the manual\n{header}\n\n{BODY}"
    with witness.document_pages_scope(_provider(pages)):
        assert (
            labels.running_header_discharges(source, corpus_citation_path=VA_PAGE) == ()
        )


def test_recorded_grammar_and_the_same_top_line_keep_the_grammar_rule():
    pages = {
        page: f"10/24 VOLUME V, PART II, PAGE {page - 28}\n\nBody {page}."
        for page in range(35, 46)
    }
    source = f"10/24 VOLUME V, PART II, PAGE 12\n\n{BODY}"
    with witness.document_pages_scope(_provider(pages)):
        found = labels.running_header_discharges(source, corpus_citation_path=VA_PAGE)
    assert [item.rule for item in found] == [labels.RULE_RUNNING_HEADER]


# -- the arithmetic reading -----------------------------------------------------


DATE_DOC = "us-zz/manual/agency/other-manual"
DATE_PAGES = {
    page: f"10/24 VOLUME I, PART III, PAGE {page}\n\nThe worker records the case."
    for page in range(1, 10)
}
DUTY = (
    "the household reports the change to the local agency.\n\n"
    "The worker records the change in the case record."
)


def _arithmetic(source: str, citation: str, pages) -> tuple[bool, int]:
    with witness.document_pages_scope(_provider(pages) if pages else None):
        with sc._proven_running_header_scope(citation, source):
            states = sc.source_states_explicit_computation(
                source, corpus_citation_path=citation
            )
        findings = [
            issue
            for issue in _analysis(source, citation)
            if str(getattr(issue, "check", "")) == FORMULA_OUTPUT
        ]
    return states, len(findings)


def test_proven_header_date_is_not_a_division():
    source = f"TITLE OF THE PAGE\n\n10/24 VOLUME I, PART III, PAGE 4\n\n{DUTY}"
    citation = _page(DATE_DOC, 4)
    assert _arithmetic(source, citation, None) == (True, 1)
    assert _arithmetic(source, citation, DATE_PAGES) == (False, 0)


def test_body_division_keeps_its_reading_beside_a_proven_header():
    division = "The worker counts 10/24 of the annual payment as monthly income."
    source = f"10/24 VOLUME I, PART III, PAGE 4\n\n{division}\n\n{DUTY}"
    states, findings = _arithmetic(source, _page(DATE_DOC, 4), DATE_PAGES)
    assert states is True and findings >= 1


def test_header_text_in_the_body_keeps_the_division_reading():
    source = (
        "10/24 VOLUME I, PART III, PAGE 4\n\n"
        "See 10/24 VOLUME I, PART III, PAGE 4 for the rule.\n\n" + DUTY
    )
    assert _arithmetic(source, _page(DATE_DOC, 4), DATE_PAGES)[0] is True


def test_head_token_is_masked_only_at_the_line_start():
    source = f"SAMPLE RULES\n\n500-6 (a) The office acts.\n\n{BODY}"
    with witness.document_pages_scope(_provider(LABEL_PAGES)):
        with sc._proven_running_header_scope(_page(LABEL_DOC, 6), source):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == (("500-6", "head"),)
            start = source.index("500-6 (a)")
            assert sc._proven_running_header_line_spans(source) == [
                (start, start + len("500-6"))
            ]
            assert sc._proven_running_header_line_spans("See 500-6 here.") == []
            assert sc._proven_running_header_line_spans("500-6\nnext") == []


def test_scope_records_line_items_and_restores():
    source = f"{_title(4)}\n\n{BODY}"
    with witness.document_pages_scope(_provider(TITLE_PAGES)):
        with sc._proven_running_header_scope(_page(DOC, 4), source):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ((_title(4), "line"),)
    assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()


# -- the corpus provider --------------------------------------------------------


def test_page_document_reads_page_paths_only():
    assert witness.page_document("us-zz/manual/a/b/page-12") == ("us-zz/manual/a/b", 12)
    assert witness.page_document("us-zz/manual/a/b/page-0") is None
    assert witness.page_document("us-zz/manual/a/b/section-12") is None


def test_corpus_provider_without_a_release_provides_nothing():
    provider = witness.corpus_document_pages(object())
    assert provider(_page(DOC, 4)) is None


def test_corpus_provider_reads_the_document_pages_of_the_release(tmp_path):
    """The validator's corpus scope binds the pages of the pinned release."""

    from axiom_encode.harness.validator_pipeline import _authoritative_corpus_scope
    from tests.test_corpus_resolver import _release, _write_rows, _write_selector

    version = "2026-01-01-pages"
    document = "us/manual/agency/item-900"
    _write_selector(
        tmp_path,
        [{"jurisdiction": "us", "document_class": "manual", "version": version}],
    )
    rows = [{"citation_path": document, "heading": "Item 900", "body": None}]
    rows += [
        {
            "citation_path": _page(document, page),
            "heading": f"Page {page}",
            "body": body,
        }
        for page, body in TITLE_PAGES.items()
    ]
    # Another document's pages and a non-page child are not the document's pages.
    rows += [
        {"citation_path": f"{document}-b/page-50", "heading": "Other", "body": "x"},
        {"citation_path": f"{document}/section-1", "heading": "Section", "body": "y"},
    ]
    _write_rows(
        tmp_path,
        version,
        [{"id": f"row-{index}", **row} for index, row in enumerate(rows)],
        document_class="manual",
    )
    release = _release(tmp_path)
    pages = witness.corpus_document_pages(release)(_page(document, 4))
    assert pages == TITLE_PAGES
    source = f"{_title(LAST)}\n\n{BODY}"
    citation = _page(document, LAST)
    assert witness.running_header_items(source, corpus_citation_path=citation) == ()
    with _authoritative_corpus_scope(release):
        items = witness.running_header_items(source, corpus_citation_path=citation)
    assert [item.text for item in items] == [_title(LAST)]


def test_eval_prompt_runs_bind_the_release_pages(tmp_path, monkeypatch):
    """The prompt's coverage index reads the same pages as the validator."""

    from axiom_encode.harness import evals

    seen = []

    def capture(**_kwargs):
        seen.append(witness._DOCUMENT_PAGES_PROVIDER.get())
        return "sentinel"

    monkeypatch.setattr(evals, "resolve_corpus_source_unit", lambda *a: object())
    monkeypatch.setattr(evals, "_run_single_eval", capture)
    evals.run_model_eval(
        citations=["us/manual/agency/item-900/page-4"],
        runner_specs=["openai:gpt-5.4"],
        output_root=tmp_path,
        policy_path=tmp_path,
        runtime_axiom_rules_path=tmp_path,
        corpus_release=object(),
    )
    assert len(seen) == 1 and callable(seen[0])
    assert witness._DOCUMENT_PAGES_PROVIDER.get() is None


def test_source_eval_runs_bind_the_release_pages(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from axiom_encode.harness import evals

    seen = []

    def capture(**_kwargs):
        seen.append(witness._DOCUMENT_PAGES_PROVIDER.get())
        return "sentinel"

    monkeypatch.setattr(evals, "_validate_corpus_source_unit", lambda *a: None)
    monkeypatch.setattr(evals, "_source_metadata_with_attestation", lambda *a, **k: {})
    monkeypatch.setattr(evals, "_run_single_source_eval", capture)
    source_unit = SimpleNamespace(
        requested="us/manual/agency/item-900/page-4",
        body="text",
        amendment_request=None,
        provision_metadata=None,
        publisher_heading=None,
        witnessed_heading=None,
        amendment_documents=(),
    )
    evals.run_source_eval(
        source_unit=source_unit,
        runner_specs=["openai:gpt-5.4"],
        output_root=tmp_path,
        policy_path=tmp_path,
        local_corpus_release=object(),
        runtime_axiom_rules_path=tmp_path,
    )
    assert len(seen) == 1 and callable(seen[0])
    assert witness._DOCUMENT_PAGES_PROVIDER.get() is None


# -- only the page counter is released -----------------------------------------


def test_release_is_the_counter_total_and_path_numbers_only():
    source = f"{_title(LAST)}\n\n{BODY}"
    assert _released(source, _page(DOC, LAST), TITLE_PAGES) == ["900", "9", "9"]
    label = f"SAMPLE RULES\n\n500-6 (a) The office acts within 30 days.\n\n{BODY}"
    assert _released(label, _page(LABEL_DOC, 6), LABEL_PAGES) == ["500", "6"]


@pytest.mark.parametrize(
    ("line", "kept"),
    [
        pytest.param("SAMPLE MANUAL Rev. 5-1-2026 Page {n}", 2026.0, id="numeric-date"),
        pytest.param(
            "Standard utility allowance 451 - page {n}", 451.0, id="fixed-amount"
        ),
        pytest.param("Limit 451 Rev. 2026-05-01 pg. {n}", 451.0, id="iso-date"),
        pytest.param("Sample guide 451 p. {n}", 451.0, id="p-dot"),
    ],
)
def test_other_numbers_of_a_proven_line_keep_their_demand(line, kept):
    pages = {page: f"{line.format(n=page)}\n\nBody {page}." for page in range(1, 10)}
    source = f"{line.format(n=4)}\n\n{BODY}"
    citation = _page(DOC, 4)
    proven, view, typed = _readings(source, citation, pages)
    assert proven == [line.format(n=4)]
    assert _released(source, citation, pages) == ["4"]
    assert kept in view and kept in typed
    assert 4.0 not in view


def test_bottom_edge_head_token_is_released():
    pages = {
        page: f"Top line.\nSecond line.\nThird line.\n\nBody {page}.\n"
        + (f"500-{page}" if page == 2 else f"500-{page} Note {chr(64 + page)} text.")
        for page in range(1, 11)
    }
    source = f"Top line.\nSecond line.\nThird line.\n\n{BODY}\n500-6 Note F text."
    citation = _page(LABEL_DOC, 6)
    assert _readings(source, citation, pages)[0] == ["500-6"]
    assert _released(source, citation, pages) == ["500", "6"]


def test_provider_keeps_releases_apart(tmp_path):
    """Two releases with different pages of one document do not share pages."""

    from tests.test_corpus_resolver import _release, _write_rows, _write_selector

    document = "us/manual/agency/item-900"
    found = []
    for name, marker in (("a", "first"), ("b", "second")):
        root = tmp_path / name
        version = f"2026-01-01-{name}"
        _write_selector(
            root,
            [{"jurisdiction": "us", "document_class": "manual", "version": version}],
        )
        rows = [{"citation_path": document, "heading": "Item 900", "body": None}]
        rows += [
            {
                "citation_path": _page(document, page),
                "heading": f"Page {page}",
                "body": f"{marker} {page}",
            }
            for page in range(1, 4)
        ]
        _write_rows(
            root,
            version,
            [{"id": f"row-{index}", **row} for index, row in enumerate(rows)],
            document_class="manual",
        )
        found.append(witness.corpus_document_pages(_release(root))(_page(document, 1)))
    assert found[0] == {page: f"first {page}" for page in range(1, 4)}
    assert found[1] == {page: f"second {page}" for page in range(1, 4)}


def test_path_number_is_released_only_after_its_path_word():
    document = "us-zz/manual/agency/manual-2026/volume-1"
    line = "Volume 1 Rev. 1-1-2026 Page {n} of 20"
    pages = {page: f"{line.format(n=page)}\n\nBody {page}." for page in range(1, 21)}
    source = f"{line.format(n=7)}\n\n{BODY}"
    citation = _page(document, 7)
    assert _released(source, citation, pages) == ["1", "7", "20"]
    view = _readings(source, citation, pages)[1]
    assert 2026.0 in view

    document = "us-zz/manual/agency/section-130"
    line = "Section 130 Gross limit 130 Page {n}"
    pages = {page: f"{line.format(n=page)}\n\nBody {page}." for page in range(1, 10)}
    source = f"{line.format(n=7)}\n\n{BODY}"
    assert _released(source, _page(document, 7), pages) == ["130", "7"]


def test_counter_inside_a_numeric_date_proves_nothing():
    pages = {
        page: f"ITEM 900 bulletin Page {page}-1-2026\n\nBody {page}."
        for page in range(1, 10)
    }
    source = f"ITEM 900 bulletin Page 4-1-2026\n\n{BODY}"
    assert _readings(source, _page(DOC, 4), pages)[0] == []


def test_path_number_inside_a_numeric_date_keeps_its_demand():
    document = "us-zz/manual/agency/volume-1"
    line = "Volume 1/24 Page {n}"
    pages = {page: f"{line.format(n=page)}\n\nBody {page}." for page in range(1, 10)}
    source = f"{line.format(n=7)}\n\n{BODY}"
    assert _released(source, _page(document, 7), pages) == ["7"]


def test_units_outside_the_us_have_no_running_header_proof():
    source = f"{_title(4)}\n\n{BODY}"
    with witness.document_pages_scope(_provider(TITLE_PAGES)):
        assert (
            labels.running_header_discharges(
                source, corpus_citation_path="uk/manual/agency/item-900/page-4"
            )
            == ()
        )
        with sc._proven_running_header_scope(
            "uk/manual/agency/item-900/page-4", source
        ):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()


def test_unreadable_bucket_is_read_once_and_proves_nothing(monkeypatch):
    from axiom_encode import corpus_resolver

    calls = []

    def unreadable(*_args, **_kwargs):
        calls.append(1)
        raise corpus_resolver.CorpusResolutionError("unreadable bucket")

    monkeypatch.setattr(corpus_resolver, "iter_active_local_corpus_rows", unreadable)
    release = object.__new__(corpus_resolver.LocalCorpusRelease)
    for name, value in (
        ("name", "unreadable-test"),
        ("content_sha256", "0" * 64),
        ("root", "unreadable-root"),
    ):
        object.__setattr__(release, name, value)
    provider = witness.corpus_document_pages(release)
    citation = "us/manual/agency/item-900/page-4"
    assert provider(citation) is None
    assert provider(citation) is None
    assert calls == [1]


def test_designator_prefix_must_be_the_documents_own_number():
    document = "us-zz/regulation/rules-2024/chapter-500"
    pages = {page: f"2024-{page}\n\nBody {page}." for page in range(1, 10)}
    assert _readings(f"2024-4\n\n{BODY}", _page(document, 4), pages)[0] == []


def _footer_unit(footer: str, page: int) -> str:
    return f"Top {page}.\nSecond line.\nThird line.\n\n{DUTY}\n" + footer.format(n=page)


def test_proven_footer_date_is_not_a_division():
    footer = "Sample manual 10/24 Page {n}"
    pages = {page: _footer_unit(footer, page) for page in range(1, 10)}
    source = _footer_unit(footer, 4)
    citation = _page(DATE_DOC, 4)
    assert _arithmetic(source, citation, None)[0] is True
    assert _arithmetic(source, citation, pages)[0] is False


def test_footer_that_reads_as_arithmetic_keeps_its_reading():
    """Numeric recall releases the counter; the arithmetic reading stays."""

    footer = "Line 3 = line 1 - line 2   Page {n} of 9"
    pages = {page: _footer_unit(footer, page) for page in range(1, 10)}
    source = _footer_unit(footer, 4)
    citation = _page(DATE_DOC, 4)
    assert _released(source, citation, pages) == ["4", "9"]
    assert _arithmetic(source, citation, None)[0] is True
    assert _arithmetic(source, citation, pages)[0] is True


def test_scope_reads_the_stripped_unit_like_numeric_recall():
    source = f"\f{_title(4)}\n\n{BODY}\n"
    with witness.document_pages_scope(_provider(TITLE_PAGES)):
        assert _proven(source.strip(), _page(DOC, 4)) == [_title(4)]
        with sc._proven_running_header_scope(_page(DOC, 4), source):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ((_title(4), "line"),)


def test_a_year_in_the_document_path_is_never_released():
    document = "us-zz/guidance/agency/standards/2026"
    line = "Sample Assistance Standards 2026 Page {n} of 9"
    pages = {page: f"{line.format(n=page)}\n\nBody {page}." for page in range(1, 10)}
    source = f"{line.format(n=3)}\n\n{BODY}"
    citation = _page(document, 3)
    assert _released(source, citation, pages) == ["3", "9"]
    assert 2026.0 in _readings(source, citation, pages)[1]
    pages = {page: f"2026-{page}\n\nBody {page}." for page in range(1, 10)}
    assert _readings(f"2026-3\n\n{BODY}", citation, pages)[0] == []


def test_designator_prefix_from_an_earlier_path_segment_proves_nothing():
    document = "us-zz/regulation/title-7/chapter-500"
    pages = {page: f"7-{page}\n\nBody {page}." for page in range(1, 10)}
    assert _readings(f"7-4\n\n{BODY}", _page(document, 4), pages)[0] == []


def test_two_digit_fiscal_year_in_the_path_is_never_released():
    document = "us-zz/manual/agency/fy-26"
    line = "FY 26 Sample Standards Page {n} of 9"
    pages = {page: f"{line.format(n=page)}\n\nBody {page}." for page in range(1, 10)}
    source = f"{line.format(n=5)}\n\n{BODY}"
    assert _released(source, _page(document, 5), pages) == ["5", "9"]


def test_footer_that_states_an_operation_in_words_keeps_its_reading():
    footer = "Annual income divided by 12 Page {n}"
    pages = {page: _footer_unit(footer, page) for page in range(1, 10)}
    source = _footer_unit(footer, 4)
    citation = _page(DATE_DOC, 4)
    with witness.document_pages_scope(_provider(pages)):
        assert _proven(source, citation) == [footer.format(n=4)]
        with sc._proven_running_header_scope(citation, source):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()


def test_path_number_segment_after_its_word_is_released():
    """``.../bem/554``: the number segment follows its word segment."""

    document = "us-zz/manual/agency/bem/554"
    line = "BEM 554 {n} of 9 SAMPLE TOPIC"
    pages = {page: f"{line.format(n=page)}\n\nBody {page}." for page in range(1, 10)}
    source = f"{line.format(n=9)}\n\n{BODY}"
    assert _released(source, _page(document, 9), pages) == ["554", "9", "9"]
