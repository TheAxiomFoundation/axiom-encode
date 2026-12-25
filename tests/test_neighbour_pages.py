"""The pages before and after a page unit.

These tests pin three things: a page unit gets both pages whatever the page break
looks like, a neighbour page is labelled and never becomes text of the unit, and
pages that are not given are reported. Bodies are invented.
"""

import json

import pytest

from axiom_encode.harness import admission, evals
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from tests.test_surrounding_context import (
    CHILD_PATH,
    _context,
    _module,
    _release,
    _run,
    _workspace_files,
)

MANUAL = ("us-wv", "manual", "2026-01-01-manual")
DOCUMENT = "us-wv/manual/dhhr/income-manual"
CUT = "A student is not eligible. The worker counts the income of the student if"
REST = "the student lives with a parent. A loan of 75 dollars is not counted."


def _manual(*bodies, **fields) -> list[dict]:
    return [
        {"citation_path": DOCUMENT, "body": "", "heading": "Income Manual"},
        *(
            {
                "citation_path": f"{DOCUMENT}/page-{number}",
                "heading": f"Page {number}",
                "body": body,
                **fields,
            }
            for number, body in enumerate(bodies, start=1)
        ),
    ]


OTHER_PAGES = ("Rent is a cost.", "Heat is a cost.")


def _pages(tmp_path, *bodies, number, more=()):
    return _context(
        tmp_path,
        [*_manual(*bodies), *more],
        path=f"{DOCUMENT}/page-{number}",
        scope=MANUAL,
    )


def _sides(context) -> list[tuple[str, bool]]:
    return [
        (page.citation_path.rpartition("/")[2], page.after_unit)
        for page in context.neighbour_pages
    ]


def test_both_pages_are_given_around_the_unit(tmp_path):
    # Known bad: the condition of the last sentence is on the next page.
    context = _pages(tmp_path, *OTHER_PAGES, CUT, REST, "Fuel is one.", number=3)
    assert _sides(context) == [("page-2", False), ("page-4", True)]
    assert [page.body for page in context.neighbour_pages] == [OTHER_PAGES[1], REST]
    here = context.text.index("[the unit to encode stands here]")
    assert context.text.index(OTHER_PAGES[1]) < here < context.text.index(REST)
    assert CUT not in context.text
    assert context.unproven == ()


@pytest.mark.parametrize(
    ("unit", "after"),
    [
        ("Fuel is a cost.", "Except in summer."),
        ("Income limits", "Fuel is a cost."),
        ("The worker counts income.", "the student works."),
    ],
)
def test_no_form_of_the_break_hides_a_page(tmp_path, unit, after):
    """Known bad: an exception in a new sentence of the next page was not shown."""

    context = _pages(tmp_path, *OTHER_PAGES, unit, after, number=3)
    assert after in context.text


@pytest.mark.parametrize(
    ("number", "sides"), [(1, [("page-2", True)]), (2, [("page-1", False)])]
)
def test_the_first_and_the_last_page_have_one_neighbour(tmp_path, number, sides):
    assert _sides(_pages(tmp_path, *OTHER_PAGES, number=number)) == sides


def test_a_blank_neighbour_page_is_left_out(tmp_path):
    context = _pages(tmp_path, *OTHER_PAGES, CUT, " ", number=3)
    assert _sides(context) == [("page-2", False)]
    assert context.unproven == ()


def test_a_page_that_the_release_does_not_hold_gets_nothing(tmp_path):
    assert not _pages(tmp_path, *OTHER_PAGES, CUT, number=9)


def test_only_the_directly_next_page_counts(tmp_path):
    rows = [
        row
        for row in _manual(*OTHER_PAGES, CUT, REST, REST)
        if not row["citation_path"].endswith("page-4")
    ]
    context = _context(tmp_path, rows, path=f"{DOCUMENT}/page-3", scope=MANUAL)
    assert _sides(context) == [("page-2", False)]


def test_a_page_of_another_document_is_never_given(tmp_path):
    other = {"citation_path": f"{DOCUMENT}-2/page-4", "body": REST}
    under = {"citation_path": f"{DOCUMENT}/annex/page-4", "body": REST}
    context = _pages(tmp_path, *OTHER_PAGES, CUT, number=3, more=(other, under))
    assert _sides(context) == [("page-2", False)]


def test_a_page_from_another_source_file_is_never_given(tmp_path):
    rows = _manual(*OTHER_PAGES, CUT, REST, source_path="sources/one.pdf")
    path = f"{DOCUMENT}/page-3"
    given = _context(tmp_path / "same", rows, path=path, scope=MANUAL)
    assert _sides(given) == [("page-2", False), ("page-4", True)]
    rows[-1]["source_path"] = "sources/two.pdf"
    context = _context(tmp_path / "other", rows, path=path, scope=MANUAL)
    assert _sides(context) == [("page-2", False)]


def test_neighbour_pages_over_the_limit_are_reported(tmp_path, monkeypatch):
    rows = (*OTHER_PAGES, CUT, REST)
    size = len(OTHER_PAGES[1]) + len(REST)
    monkeypatch.setattr(sc, "PAGE_BLOCK_TEXT_LIMIT", size)
    assert len(_pages(tmp_path / "at", *rows, number=3).neighbour_pages) == 2
    monkeypatch.setattr(sc, "PAGE_BLOCK_TEXT_LIMIT", size - 1)
    context = _pages(tmp_path / "over", *rows, number=3)
    assert context.text == ""
    assert context.manifest_payload() == {
        "not_proven": [
            {"corpus_citation_path": f"{DOCUMENT}/{page}", "reason": sc.PAGES_TOO_LONG}
            for page in ("page-2", "page-4")
        ]
    }


def test_the_encoder_and_the_reviewer_get_the_same_page(tmp_path, monkeypatch):
    rows = _manual(*OTHER_PAGES, CUT, REST)
    release = _release(tmp_path, rows, MANUAL)
    path = f"{DOCUMENT}/page-3"
    workspace, prompt, result = _run(
        tmp_path, release, path, monkeypatch, jurisdiction="us-wv"
    )
    files = _workspace_files(workspace.root)
    context = sc.surrounding_context(path, release)

    assert context.text.rstrip() in prompt
    assert "Encode no rule, amount or" in prompt
    assert files["source.txt"].decode().strip() == rows[3]["body"]
    assert files[sc.SURROUNDING_CONTEXT_FILE_NAME].decode() == context.text
    _, record = json.loads(files["context-manifest.json"])["surrounding_context"][
        "neighbour_pages"
    ]
    assert record["corpus_citation_path"] == f"{DOCUMENT}/page-4"
    unit = evals.resolve_corpus_source_unit(f"{DOCUMENT}/page-4", release)
    assert record["body_sha256"] == unit.source_attestation["row"]["body_sha256"]
    assert result.source_attestation["requested_corpus_citation_path"] == path

    review = evals.generalist_review_source(
        rows[3]["body"], surrounding_context=context
    )
    assert context.text.rstrip() in review.context_after
    assert "an amount that only a neighbour page prints" in review.context_after
    assert "contain this source slice" not in review.context_after


def test_the_prompt_and_the_review_ask_for_the_same_limits(tmp_path):
    """The first review of the neighbour page: "belongs to that page" hid a
    condition. The measured run: a rule for a whole list knew half of it."""

    context = _pages(tmp_path, *OTHER_PAGES, CUT, REST, number=3)
    prompt = " ".join(sc.encoder_guidance(context).split())
    review = " ".join(sc.reviewer_guidance(context).split())
    for text in (prompt, review):
        assert '"all of the following", "any of", "unless", "except"' in text
        assert "sentence of its own" in text
        assert "same rule" in text
        assert "whole list" in text
        assert "another benefit, group" in text
    assert "Do not encode the other items" not in prompt


@pytest.mark.parametrize(("page", "accepted"), [("page-4", True), ("page-3", False)])
def test_the_neighbour_page_is_quoted_under_its_own_path_only(tmp_path, page, accepted):
    release = _release(tmp_path, _manual(*OTHER_PAGES, CUT, REST), MANUAL)
    path = f"{DOCUMENT}/page-3"
    atoms = ((path, CUT), (f"{DOCUMENT}/{page}", REST))
    texts = {
        cited: evals.resolve_corpus_source_unit(cited, release).body
        for cited, _excerpt in atoms
    }
    module = _module(*atoms).replace(CHILD_PATH, path)
    issues = validate_rulespec_proofs(module, source_texts=texts).issues
    assert [issue.partition(":")[0] for issue in issues] == (
        [] if accepted else ["Proof source evidence not found"]
    )


def test_admission_refuses_a_page_record_without_its_file(tmp_path):
    record = {"neighbour_pages": [{"corpus_citation_path": "x", "body_sha256": "y"}]}
    with pytest.raises(admission._FrozenContextError):
        admission._surrounding_context_artifact(tmp_path, record)
