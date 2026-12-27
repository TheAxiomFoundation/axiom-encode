"""Other text of the release that can limit a unit, beside the text above it.

A reader found limits that a clean module missed. Most stood beside the unit: in
another paragraph of the section, on the next page, or in the other part of the
manual. These tests pin which text is given, that a group is given whole or named
as left out, and that the encoder, the reviewer and the record get the same.
"""

import json

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import limiting_text as lt
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from tests.test_surrounding_context import (
    _module,
    _release,
    _run,
    _workspace_files,
)

REGULATION = ("us", "regulation", "2026-01-01-snap")
STATUTE = ("us", "statute", "2026-01-01-usc")
SECTION = "us/regulation/7/900/9"


def _section(section: str, paragraphs: dict[str, str]) -> list[dict]:
    """Rows of a section: each row holds its own text and all rows below it."""

    def body(path: str) -> str:
        below = [
            body(child) for child in paragraphs if child.rpartition("/")[0] == path
        ]
        return "\n\n".join([paragraphs[path], *below])

    top = [body(path) for path in paragraphs if "/" not in path]
    return [
        {"citation_path": section, "body": "\n\n".join(top), "heading": "Rules."},
        *(
            {"citation_path": f"{section}/{path}", "body": body(path)}
            for path in paragraphs
        ),
    ]


def _context(tmp_path, rows, path, scope=REGULATION):
    return sc.surrounding_context(path, _release(tmp_path, rows, scope))


def _given(context) -> list[str]:
    return [item.citation_path for item in context.limiting]


UNIT = "(1) A household with an old car gets the higher limit."
LIMIT = "(2) Paragraph (a)(1) of this section does not apply to a household on strike."
PARAGRAPHS = {
    "a": "(a) Limits. These limits apply:",
    "a/1": UNIT,
    "a/3": "(3) All other households get the lower limit.",
    "b": "(b) Other rules.",
    "b/1": "(1) The agency keeps a record.",
    "b/2": LIMIT,
    "c": "(c) A household files a report each month.",
}
UNIT_PATH = f"{SECTION}/a/1"


def test_a_paragraph_gets_its_siblings_and_the_paragraph_that_names_it(tmp_path):
    context = _context(tmp_path, _section(SECTION, PARAGRAPHS), UNIT_PATH)

    assert _given(context) == [f"{SECTION}/b/2", f"{SECTION}/a/3"]
    # Known bad: neither text was shown, and the module missed the limit.
    assert LIMIT.removeprefix("(2) ") in context.text
    assert context.text.index("[other text that can limit this unit]") < (
        context.text.index(f"--- {SECTION}/b/2 ---")
    )
    # A paragraph that is only near gives nothing.
    assert "keeps a record" not in context.text
    assert "report each month" not in context.text
    # The text above the unit stays as it was, once.
    assert [item.citation_path for item in context.ancestors] == [f"{SECTION}/a"]
    assert UNIT not in context.text


@pytest.mark.parametrize(
    ("words", "named"),
    [
        ("as defined in paragraph (c) of this section", True),
        ("as defined in paragraphs (b)(1) and (c) of this section", True),
        ("as defined in paragraph (b)(1), or (c), of this section", True),
        ("as defined in § 900.9(c)", True),
        ("as defined in paragraph (c) of § 271.2", False),
        ("as defined in paragraph (c) of part 271", False),
        ("as defined in § 271.2(c)", False),
        ("as defined in (c)", False),
    ],
)
def test_a_paragraph_that_the_unit_names_is_given(tmp_path, words, named):
    rows = _section(SECTION, PARAGRAPHS | {"a/1": f"(1) A household, {words}, pays."})
    given = _given(_context(tmp_path, rows, UNIT_PATH))
    assert (f"{SECTION}/c" in given) is named


def test_a_paragraph_that_names_a_paragraph_above_the_unit_is_given(tmp_path):
    rows = _section(
        SECTION, PARAGRAPHS | {"c": "(c) Paragraph (a) of this section ends in May."}
    )
    assert f"{SECTION}/c" in _given(_context(tmp_path, rows, UNIT_PATH))


def test_only_the_own_text_of_the_paragraph_that_names_the_unit_is_given(tmp_path):
    rows = _section(
        SECTION,
        PARAGRAPHS
        | {
            "c": "(c) Paragraph (a)(1) of this section applies only if:",
            "c/1": "(1) The car is red.",
        },
    )
    [item] = [
        item
        for item in _context(tmp_path, rows, UNIT_PATH).limiting
        if item.citation_path == f"{SECTION}/c"
    ]
    assert item.pieces == ("Paragraph (a)(1) of this section applies only if:",)
    assert item.body_sha256 is None


def test_a_relative_reference_of_a_statute_is_read_in_its_subsection(tmp_path):
    section = "us/statute/7/2016"
    rows = _section(
        section,
        {
            "h": "(h) Cards.",
            "h/1": "(1) The State pays the cost.",
            "h/2": "(2) Paragraph (1) ends in 2030.",
            "i": "(i) Notice.",
            "i/1": "(1) The State sends a notice.",
        },
    )
    context = _context(tmp_path, rows, f"{section}/i/1", STATUTE)
    assert context.limiting == ()
    context = _context(tmp_path / "h", rows, f"{section}/h/1", STATUTE)
    assert _given(context) == [f"{section}/h/2"]


def test_the_other_sections_of_a_part_are_no_siblings(tmp_path):
    rows = [
        *_section(SECTION, PARAGRAPHS),
        {"citation_path": "us/regulation/7/900", "body": "", "heading": "Part 900"},
        {"citation_path": "us/regulation/7/900/8", "body": "(a) Another section."},
    ]
    assert _context(tmp_path, rows, SECTION).limiting == ()
    given = _given(_context(tmp_path / "a", rows, f"{SECTION}/c"))
    assert given == [f"{SECTION}/a", f"{SECTION}/b"]


def test_a_row_inside_a_given_row_is_given_once(tmp_path):
    rows = _section(SECTION, PARAGRAPHS)
    context = _context(tmp_path, rows, f"{SECTION}/a")
    assert _given(context) == [f"{SECTION}/b", f"{SECTION}/c"]
    assert context.text.count("does not apply to a household on strike") == 1


def test_a_group_that_is_too_long_is_named_and_the_other_is_given(tmp_path):
    long = "(3) " + "a" * sc.CONTEXT_TEXT_LIMIT
    rows = _section(SECTION, PARAGRAPHS | {"a/3": long})
    context = _context(tmp_path, rows, UNIT_PATH)

    assert _given(context) == [f"{SECTION}/b/2"]
    [left] = context.left_out
    assert (left.group, left.citation_paths) == (lt.SIBLINGS, (f"{SECTION}/a/3",))
    assert left.characters > sc.CONTEXT_TEXT_LIMIT
    assert context.incomplete is None  # it does not stop the encode
    for guidance in (sc.encoder_guidance(context), sc.reviewer_guidance(context)):
        assert "NOT SHOWN" in guidance
        assert f"{SECTION}/a/3" in guidance
        assert "aaaa" not in guidance
    [record] = context.manifest_payload()["left_out"]
    assert record["limit"] == sc.CONTEXT_TEXT_LIMIT


def test_the_limit_counts_all_text_around_the_unit(tmp_path):
    def characters(size, root):
        rows = _section(SECTION, PARAGRAPHS | {"a/3": "(3) " + "a" * size})
        return _context(tmp_path / root, rows, UNIT_PATH)

    small = characters(10, "small")
    used = sum(len(p) for i in small.ancestors + small.limiting for p in i.pieces)
    room = sc.CONTEXT_TEXT_LIMIT - used + 10
    assert characters(room, "fits").left_out == ()
    assert characters(room + 1, "over").left_out != ()


# -- manuals ------------------------------------------------------------------

IL = ("us-il", "manual", "2026-01-01-manual")
AR = ("us-ar", "manual", "2026-01-01-manual")
MANUAL = "us-il/manual/dhs/csmm"
PDF = "us-ar/manual/dhs/snap"


def _page(number: str, heading: str, *bodies: str) -> list[dict]:
    source = {"source_path": f"sources/{number}.html"}
    return [
        {"citation_path": f"{MANUAL}/{number}", "heading": heading, "body": ""}
        | source,
        *(
            {
                "citation_path": f"{MANUAL}/{number}/block-{at}",
                "heading": heading,
                "body": body,
            }
            | source
            for at, body in enumerate(bodies, start=1)
        ),
    ]


ILLINOIS = [
    *_page("10", "PM 07-02-18: Funds", "Only funds in a separate account count."),
    *_page("11", "PM 07-02-18-a: Meals", "Meals are exempt."),
    *_page("12", "PM 07-02-18-b: Loans", "Loans are exempt."),
    *_page("13", "WAG 07-02-18-a: Meals", "Ask for the letter.", "Not for a boarder."),
    *_page("14", "WAG 07-02-18: Funds", "Keep the statement."),
]


def test_a_page_gets_the_other_part_and_the_page_above_by_number(tmp_path):
    context = _context(tmp_path, ILLINOIS, f"{MANUAL}/11/block-1", IL)
    assert _given(context) == [
        f"{MANUAL}/13/block-1",
        f"{MANUAL}/13/block-2",
        f"{MANUAL}/10/block-1",
    ]
    assert "Not for a boarder." in context.text
    # A page of another file is no neighbour: the release states no order.
    assert "Loans are exempt." not in context.text


def test_an_old_edition_and_another_manual_give_no_other_part(tmp_path):
    rows = [
        *ILLINOIS[:4],
        *_page("13--edition-2020-01", "WAG 07-02-18-a: Meals", "Old text."),
        *_page("15", "WAG 07-02-18-a-1: Meals", "Longer number."),
    ]
    context = _context(tmp_path, rows, f"{MANUAL}/11/block-1", IL)
    assert _given(context) == [f"{MANUAL}/10/block-1"]


def _pdf(*names: str, source="manual.pdf") -> list[dict]:
    return [
        {
            "citation_path": f"{PDF}/{name}",
            "heading": name,
            "body": f"Text of {name}.",
            "source_path": source,
        }
        for name in names
    ]


@pytest.mark.parametrize(
    ("unit", "given"),
    [
        ("page-9", ["page-8", "page-10"]),
        ("page-8", ["page-9"]),
        ("1820", ["1810", "1830"]),
        ("1830", ["1820"]),
    ],
)
def test_a_page_or_section_gets_the_ones_before_and_after(tmp_path, unit, given):
    """Pages by number, sections in the order of the file; the kinds do not mix."""

    rows = _pdf("page-8", "page-9", "page-10", "1810", "1820", "1830")
    rows += _pdf("page-7", "1840", source="other.pdf")
    context = _context(tmp_path, rows, f"{PDF}/{unit}", AR)
    assert _given(context) == [f"{PDF}/{name}" for name in given]


def test_a_block_gets_its_page_first_and_then_the_neighbour_pages(tmp_path):
    rows = [
        {"citation_path": f"{PDF}/{page}", "heading": page, "body": ""}
        for page in ("one", "two")
    ] + [
        {"citation_path": f"{PDF}/{page}/block-{at}", "body": f"Text {page} {at}."}
        for page in ("one", "two")
        for at in (1, 2)
    ]
    context = _context(tmp_path, rows, f"{PDF}/one/block-1", AR)
    assert [block.citation_path for block in context.page_blocks] == [
        f"{PDF}/one/block-2"
    ]
    assert _given(context) == [f"{PDF}/two/block-1", f"{PDF}/two/block-2"]
    assert context.shows_whole_page
    guidance = " ".join(sc.encoder_guidance(context).split())
    assert "and then other pages of the manual that can limit it" in guidance
    assert "to that block or part's path" in guidance


def test_a_page_that_stops_the_encode_gets_no_other_text(tmp_path):
    long = "a" * (sc.PAGE_BLOCK_TEXT_LIMIT + 1)
    rows = [*_page("11", "PM 07-02-18-a: Meals", "Unit.", long), *ILLINOIS[6:]]
    context = _context(tmp_path, rows, f"{MANUAL}/11/block-1", IL)
    assert context.incomplete is not None
    assert context.limiting == context.left_out == ()


# -- the encoder, the reviewer and the record ----------------------------------


def test_encoder_reviewer_and_record_get_the_same_text(tmp_path, monkeypatch):
    release = _release(tmp_path, _section(SECTION, PARAGRAPHS), REGULATION)
    workspace, prompt, _result = _run(tmp_path, release, UNIT_PATH, monkeypatch)
    files = _workspace_files(workspace.root)
    context = sc.surrounding_context(UNIT_PATH, release)

    assert files[sc.SURROUNDING_CONTEXT_FILE_NAME].decode() == context.text
    assert context.text.rstrip() in prompt
    assert context.text.rstrip() in sc.reviewer_guidance(
        evals.review_surrounding_context(UNIT_PATH, release)
    )
    assert LIMIT not in files["source.txt"].decode()
    record = json.loads(files["context-manifest.json"])["surrounding_context"]
    assert [item["corpus_citation_path"] for item in record["limiting_text"]] == [
        f"{SECTION}/b/2",
        f"{SECTION}/a/3",
    ]


def test_the_prompt_asks_for_every_limit_of_all_shown_text(tmp_path):
    """The line stands for each kind of text; without text there is no line."""

    line = "Carry every limit that the shown text puts on this unit"
    above = sc.SurroundingContext(ancestors=(sc.AncestorText("a", ("Text.",)),))
    page = sc.SurroundingContext(page_blocks=(sc.PageBlock("a", "", "Text.", False),))
    beside = _context(tmp_path, _section(SECTION, PARAGRAPHS), UNIT_PATH)
    for context in (above, page, beside):
        assert sc.encoder_guidance(context).count(line) == 1
    assert sc.encoder_guidance(sc.SurroundingContext()) == ""
    # The rules for the text beside the unit stand only where it is given.
    use = "do not encode those rules here"
    assert [use in sc.encoder_guidance(item) for item in (above, page, beside)] == [
        False,
        False,
        True,
    ]


def test_a_missed_limit_blocks_only_with_a_quote_and_a_case(tmp_path):
    context = _context(tmp_path, _section(SECTION, PARAGRAPHS), UNIT_PATH)
    [blocking] = [
        line
        for line in sc.reviewer_guidance(context).splitlines()
        if line.startswith("- BLOCKING")
    ]
    assert "contradicts the ancestor text" in blocking
    assert "Also blocking: a part under that label excepts" in blocking
    assert "must quote the words of the limit and give one concrete case" in blocking


@pytest.mark.parametrize(
    ("path", "accepted"), [(f"{SECTION}/b/2", True), (UNIT_PATH, False)]
)
def test_the_limit_is_quoted_under_its_own_path_only(tmp_path, path, accepted):
    release = _release(tmp_path, _section(SECTION, PARAGRAPHS), REGULATION)
    [quote] = [
        item.pieces[0]
        for item in sc.surrounding_context(UNIT_PATH, release).limiting
        if item.citation_path.endswith("/b/2")
    ]
    atoms = ((UNIT_PATH, UNIT), (path, quote))
    module = _module(*atoms).replace(f"{SECTION}/c/9", UNIT_PATH)
    module = module.replace("900.9(c)(9)", "900.9(a)(1)")
    texts = {
        cited: evals.resolve_corpus_source_unit(cited, release).body
        for cited, _excerpt in atoms
    }
    issues = validate_rulespec_proofs(module, source_texts=texts).issues
    assert (issues == []) is accepted, issues
