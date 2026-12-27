"""The neighbour page of a page unit whose sentence or list a page break cuts.

These tests pin four things: only a break that is proven open gives text, the
running header and footer do not hide or fake a break, the neighbour page is
labelled and never becomes text of the unit, and a side that is not proven is
reported. Bodies are invented; their forms are those of stored manuals.
"""

import json
from types import SimpleNamespace

import pytest

from axiom_encode.harness import admission, evals
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.page_breaks import (
    CLOSED,
    NOT_PROVEN,
    OPEN,
    break_state,
    page_body,
)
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
HEAD = "Income Manual Chapter 4 Page {}"
FOOT = "Issued 7/2026 {}"
CUT = "A student is not eligible. The worker counts the income of the student if"
REST = "the student lives with a parent. A loan of 75 dollars is not counted."


@pytest.mark.parametrize(
    ("before", "after", "state"),
    [
        # A sentence.
        ("The worker counts income if", "the student works.", OPEN),
        ("The worker counts income if", "The student works.", NOT_PROVEN),
        ("The worker counts income.", "the student works.", NOT_PROVEN),
        ("The worker counts income.", "a. Loans.", CLOSED),
        ("The worker counts income.", "xii Chapter 18 Table", CLOSED),
        ("The worker counts income.", "The student works.", CLOSED),
        ("Is it counted?", "The student works.", CLOSED),
        ("Do not count it!", "The student works.", CLOSED),
        ('The worker says "no."', "The student works.", CLOSED),
        ("The worker counts (all income.)", "The student works.", CLOSED),
        ("Payment made", "xii Chapter 18 Table", NOT_PROVEN),
        ("Payment made", "i Chapter 11 Table", NOT_PROVEN),
        ("Payment made", "x-rays are a cost.", OPEN),
        ("Payment made", "ix. Loans.", OPEN),
        ("Payment made", "ill persons get it.", OPEN),
        # An open mark.
        ("These are excluded:", "Loans", OPEN),
        ("Loans, grants,", "Gifts", OPEN),
        ("Loans; and grants;", "Gifts", OPEN),
        # A list that goes on; the last item is a closed sentence.
        ("(1) Loans. (2) Grants.", "(3) Gifts.", OPEN),
        ("(1) Loans. (2) Grants.", "(4) Gifts.", CLOSED),
        ("(1) Loans. (2) Grants.", "3. Gifts.", CLOSED),
        ("1. Loans.\n2. Grants.", "3. Gifts.", OPEN),
        ("9. Loans.", "10. Gifts.", OPEN),
        ("a. Loans; and b. Grants.", "c. Gifts.", OPEN),
        ("A) Loans.", "B) Gifts.", OPEN),
        ("(z) Loans.", "({) Gifts.", CLOSED),
        ("(i) Loans. (ii) Grants.", "(iii) Gifts.", OPEN),
        ("(viii) Loans. (ix) Grants.", "(x) Gifts.", OPEN),
        ("(h) Loans.", "(i) Gifts.", OPEN),
        # The marker of a new list, a number in a sentence, a sub-list.
        ("(1) Loans. (2) Grants.", "(1) Gifts.", CLOSED),
        ("The limit is 2. It applies.", "3. Gifts.", CLOSED),
        ("(1) Loans. (2) Grants: (a) small. (b) large.", "(3) Gifts.", OPEN),
        ("(1) Loans. " + "(9) Other. " * 12, "(2) Gifts.", CLOSED),
        ("(1) Loans. " + "(9) Other. " * 11, "(2) Gifts.", OPEN),
        # Bullets.
        ("• Loans. • Grants.", "• Gifts.", OPEN),
        ("Loans and grants.", "• Gifts.", CLOSED),
        ("\uf0b7 Loans.", "\uf0b7 Gifts.", OPEN),
        # Nothing to read.
        ("", "the student works.", NOT_PROVEN),
        ("The worker counts income if", " ", NOT_PROVEN),
        ('"', "the student works.", NOT_PROVEN),
    ],
)
def test_the_state_of_a_break(before, after, state):
    assert break_state(before, after) == state


def _paper(*bodies: str, first: int = 1) -> dict[int, str]:
    return {
        number: f"{HEAD.format(number)}\n{body}\n{FOOT.format(number)}"
        for number, body in enumerate(bodies, start=first)
    }


FILL = [f"{word} rules stand here{end}" for word, end in zip("ABCDE", ".;!?:")]


def test_the_header_and_the_footer_are_left_out():
    pages = _paper(*FILL)
    assert [page_body(pages, number) for number in pages] == FILL


def test_an_edge_that_one_page_shares_is_text():
    """Two pages that end with the same words have no footer for that reason."""

    pages = {
        1: "A one, see below",
        2: "B two, see below",
        3: "C three is here.",
        4: "D four is there!",
    }
    assert page_body(pages, 2) == "B two, see below"
    pages[4] = "D four, see below"
    assert page_body(pages, 2) == "B two,"


def test_the_end_of_the_last_sentence_is_never_a_footer():
    # Known bad: three pages end with the same words before their footer.
    words = ["Rent is income.", "Heat is income.", "Fuel is income."]
    pages = _paper(*words)
    assert [page_body(pages, number) for number in pages] == words
    pages = _paper(*(f'{word[:-1]}.")' for word in words))
    assert page_body(pages, 2) == 'Heat is income.")'


@pytest.mark.parametrize("end", ["for SNAP.", "is $25.", "by it (SSA).", "of 5%."])
def test_no_token_with_an_end_mark_is_a_footer(end):
    pages = _paper(*(f"{word} stands {end}" for word in ("Rent", "Heat", "Fuel")))
    assert page_body(pages, 2) == f"Heat stands {end}"


@pytest.mark.parametrize("mark", ["•", "2.", "b)", "iv)"])
def test_a_list_marker_is_never_a_header(mark):
    # Known bad: near pages start with the same marker below their header.
    items = [f"{mark} {word} is a cost." for word in ("Rent", "Heat", "Fuel")]
    assert page_body(_paper(*items), 2) == items[1]


@pytest.mark.parametrize("label", ["MS 5420 ({})", "Term Definition Chapter(s) (s)"])
def test_a_header_can_end_in_brackets(label):
    """Known bad: a section page number "(3)" read as the item after "(2)"."""

    bodies = ["Rent counts.", "Enter", "this income as rent.", "Heat (a) counts."]
    pages = {
        number: f"{label.format(number)} {body}"
        for number, body in enumerate(bodies, start=1)
    }
    assert [page_body(pages, number) for number in pages] == bodies
    assert break_state(page_body(pages, 2), page_body(pages, 3)) == OPEN
    pages[2] = f"{label.format(2)} Rent counts (1) once, (2) in full."
    pages[3] = f"{label.format(3)} Heat counts."
    assert break_state(page_body(pages, 2), page_body(pages, 3)) == CLOSED


def test_a_document_of_two_pages_has_no_proven_header():
    pages = _paper(*FILL[:2])
    assert page_body(pages, 1) == pages[1]


def test_a_page_of_header_and_footer_only_has_no_body():
    pages = _paper(FILL[0], "", *FILL[2:])
    assert page_body(pages, 2) == ""


def test_a_page_that_says_only_what_its_neighbours_say_has_no_body():
    pages = dict.fromkeys(range(1, 6), "This page is left blank.")
    assert page_body(pages, 3) == ""
    assert page_body({3: " "}, 3) == ""


def test_pages_without_text_are_no_witness():
    pages = _paper(*FILL[:2]) | {3: " ", 4: ""}
    assert page_body(pages, 2) == pages[2]


def _manual(*bodies, first=1, **fields) -> list[dict]:
    return [
        {"citation_path": DOCUMENT, "body": "", "heading": "Income Manual"},
        *(
            {
                "citation_path": f"{DOCUMENT}/page-{number}",
                "heading": f"Page {number}",
                "body": body,
                **fields,
            }
            for number, body in _paper(*bodies, first=first).items()
        ),
    ]


CLOSED_PAGES = ("Rent is a cost.", "Heat is a cost.")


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


def test_the_next_page_is_given_where_a_sentence_runs_on(tmp_path):
    # Known bad: the condition of the last sentence is on the next page.
    context = _pages(tmp_path, *CLOSED_PAGES, CUT, REST, "Fuel is one.", number=3)
    assert _sides(context) == [("page-4", True)]
    [page] = context.neighbour_pages
    assert page.body == _manual(*CLOSED_PAGES, CUT, REST)[4]["body"]
    here = context.text.index("[the unit to encode stands here]")
    assert here < context.text.index(REST)
    assert CUT not in context.text
    assert context.unproven == ()


def test_the_previous_page_is_given_where_the_unit_starts_inside(tmp_path):
    context = _pages(tmp_path, *CLOSED_PAGES, CUT, REST, "Fuel is one.", number=4)
    assert _sides(context) == [("page-3", False)]
    here = context.text.index("[the unit to encode stands here]")
    assert context.text.index(CUT) < here
    assert REST not in context.text


def test_both_sides_can_be_open(tmp_path):
    context = _pages(
        tmp_path, "Rent.", CUT, "(1) the student works;", "(2) other.", number=3
    )
    assert _sides(context) == [("page-4", True)]
    context = _pages(
        tmp_path / "b", "Rent.", CUT, "the student works;", "or studies.", number=3
    )
    assert _sides(context) == [("page-2", False), ("page-4", True)]


def test_a_closed_break_gives_and_reports_nothing(tmp_path):
    """Its price: an exception in a new sentence of the next page is not shown."""

    context = _pages(
        tmp_path, *CLOSED_PAGES, "Fuel is a cost.", "Except in summer.", number=3
    )
    assert context == sc.SurroundingContext()


def test_a_break_that_is_not_proven_is_reported(tmp_path):
    context = _pages(
        tmp_path, *CLOSED_PAGES, "Income limits", "Fuel is a cost.", number=3
    )
    assert context.text == ""
    assert context.manifest_payload() == {
        "not_proven": [
            {
                "corpus_citation_path": f"{DOCUMENT}/page-4",
                "reason": sc.PAGE_BREAK_NOT_PROVEN,
            }
        ]
    }


def test_a_blank_neighbour_page_is_not_reported(tmp_path):
    rows = _manual(*CLOSED_PAGES, CUT, REST)
    rows[-1]["body"] = " "
    path = f"{DOCUMENT}/page-3"
    assert not _context(tmp_path, rows, path=path, scope=MANUAL)


def test_a_page_that_the_release_does_not_hold_gets_nothing(tmp_path):
    assert not _pages(tmp_path, *CLOSED_PAGES, CUT, number=9)


def test_only_the_page_that_follows_counts(tmp_path):
    rows = [
        row
        for row in _manual(*CLOSED_PAGES, CUT, REST, REST)
        if not row["citation_path"].endswith("page-4")
    ]
    path = f"{DOCUMENT}/page-3"
    assert not _context(tmp_path, rows, path=path, scope=MANUAL)


def _numbered(numbers, versions=("v1",) * 5):
    """The pages of a manual with the number that each one prints, by path."""

    bodies = (*CLOSED_PAGES, CUT, REST, "Fuel is one.")
    papers = zip(_paper(*bodies).items(), numbers, versions, strict=True)
    return {
        f"{DOCUMENT}/page-{at}": SimpleNamespace(
            row=SimpleNamespace(
                citation_path=f"{DOCUMENT}/page-{at}",
                source_path="manual.pdf",
                version=version,
                body_sha256="",
            ),
            body=body,
            heading=None,
            metadata={} if number is None else {"page_number": number},
        )
        for (at, body), number, version in papers
    }


@pytest.mark.parametrize(
    ("numbers", "versions", "given"),
    [
        ((1, 2, 3, 4, 5), ("v1",) * 5, True),
        ((None,) * 5, ("v1",) * 5, True),
        (("41", "42", "43", "44", "45"), ("v1",) * 5, True),
        # Known bad: a paper page is missing between two stored pages.
        ((1, 2, 3, 5, 6), ("v1",) * 5, False),
        ((1, 2, 3, 3, 4), ("v1",) * 5, False),
        # Only one of the two pages records its number.
        ((1, 2, 3, None, 5), ("v1",) * 5, False),
        ((1, 2, None, 4, 5), ("v1",) * 5, False),
        # The next page comes from another version of the corpus.
        ((1, 2, 3, 4, 5), ("v1", "v1", "v1", "v2", "v2"), False),
    ],
)
def test_a_page_must_be_the_next_one_in_print(numbers, versions, given):
    rows = _numbered(numbers, versions)
    for unit, other in ((3, 4), (4, 3)):
        context = sc.neighbour_pages(f"{DOCUMENT}/page-{unit}", rows)
        assert _sides(context) == ([(f"page-{other}", other > unit)] if given else [])
        refused = [(text.citation_path, text.reason) for text in context.unproven]
        path = f"{DOCUMENT}/page-{other}"
        assert ((path, sc.PAGE_NOT_NEXT_IN_PRINT) in refused) is not given


def test_a_page_of_another_document_is_never_given(tmp_path):
    other = {"citation_path": f"{DOCUMENT}-2/page-4", "body": REST}
    under = {"citation_path": f"{DOCUMENT}/annex/page-4", "body": REST}
    context = _pages(tmp_path, *CLOSED_PAGES, CUT, number=3, more=(other, under))
    assert context == sc.SurroundingContext()


def test_a_page_from_another_source_file_is_never_given(tmp_path):
    rows = _manual(*CLOSED_PAGES, CUT, REST, source_path="sources/one.pdf")
    path = f"{DOCUMENT}/page-3"
    given = _context(tmp_path / "same", rows, path=path, scope=MANUAL)
    assert _sides(given) == [("page-4", True)]
    rows[-1]["source_path"] = "sources/two.pdf"
    assert not _context(tmp_path / "other", rows, path=path, scope=MANUAL)


def test_neighbour_pages_over_the_limit_are_reported(tmp_path, monkeypatch):
    rows = (*CLOSED_PAGES, CUT, REST)
    size = len(_pages(tmp_path, *rows, number=3).neighbour_pages[0].body)
    monkeypatch.setattr(sc, "PAGE_BLOCK_TEXT_LIMIT", size)
    assert _pages(tmp_path / "at", *rows, number=3).neighbour_pages
    monkeypatch.setattr(sc, "PAGE_BLOCK_TEXT_LIMIT", size - 1)
    context = _pages(tmp_path / "over", *rows, number=3)
    assert context.text == ""
    assert [item.reason for item in context.unproven] == [sc.PAGES_TOO_LONG]


def test_the_encoder_and_the_reviewer_get_the_same_page(tmp_path, monkeypatch):
    rows = _manual(*CLOSED_PAGES, CUT, REST)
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
    [record] = json.loads(files["context-manifest.json"])["surrounding_context"][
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
    assert "an amount that only the neighbour page prints" in review.context_after
    assert "contain this source slice" not in review.context_after


def test_an_item_of_a_cut_list_that_the_rule_needs_is_asked_for(tmp_path):
    """The first review of this change: "belongs to that page" hid a condition."""

    lead = "The cost counts if all the following are true: • The home is owned."
    item = "• The home is not rented to others. • Report a rent of 75 dollars."
    context = _pages(tmp_path, *CLOSED_PAGES, lead, item, number=3)
    assert _sides(context) == [("page-4", True)]
    prompt = " ".join(sc.encoder_guidance(context).split())
    review = " ".join(sc.reviewer_guidance(context).split())
    for text in (prompt, review):
        assert '"all of the following", "any of", "unless"' in text
        assert "item of the cut list that is a rule of its own" in text
    assert "Do not encode the other items" not in prompt


def test_a_page_with_closed_breaks_is_byte_identical(tmp_path, monkeypatch):
    release = _release(tmp_path, _manual(*CLOSED_PAGES, "Fuel is one."), MANUAL)
    path = f"{DOCUMENT}/page-2"
    workspace, prompt, _ = _run(tmp_path, release, path, monkeypatch, "us-wv")
    files = _workspace_files(workspace.root)
    monkeypatch.setattr(sc, "surrounding_context", lambda *_: sc.SurroundingContext())
    before, prompt_before, _ = _run(tmp_path, release, path, monkeypatch, "us-wv")
    assert str(prompt) == str(prompt_before)
    assert files == _workspace_files(before.root)


@pytest.mark.parametrize(("page", "accepted"), [("page-4", True), ("page-3", False)])
def test_the_neighbour_page_is_quoted_under_its_own_path_only(tmp_path, page, accepted):
    release = _release(tmp_path, _manual(*CLOSED_PAGES, CUT, REST), MANUAL)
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
