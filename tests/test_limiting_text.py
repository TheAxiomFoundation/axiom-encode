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
        ("as defined in paragraphs (b)(1) and (c) of § 271.2", False),
        ("as defined in paragraph (c)(1) of § 271.2", False),
        ("as defined in paragraph (c) of 7 CFR 271.2", False),
        ("as defined in paragraph (c) of the Food and Nutrition Act", False),
        ("as defined in paragraph (c) of that section", False),
        ("as defined in paragraph (c) of such section", False),
        ("as defined in paragraph (c) of such subsection (b)", False),
        # Known bad: "under subsection (a) to such individual" was no reference.
        ("as paragraph (c) gives to such individual", True),
        ("as allowed under paragraph (c) to such individual", True),
        ("as shown under paragraph (c) in that month", True),
        ("as defined in paragraph (c), § 271.2", False),
        ("as defined in paragraph (c) of § 900.9", True),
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


def test_a_clause_of_a_statute_is_no_subsection(tmp_path):
    """Known bad: "clause (i)" in 2014(e)(1)(A) gave the unit all of 2014(i)."""

    section = "us/statute/7/2014"
    paragraphs = {
        "e": "(e) Deductions.",
        "e/1": "(1) Standard deduction.",
        "e/1/A": "(A) Notwithstanding clause (i), the deduction is indexed.",
        "i": "(i) Another subject.",
    }
    unit = f"{section}/e/1"
    rows = _section(section, paragraphs)
    assert _context(tmp_path / "a", rows, unit, STATUTE).limiting == ()
    below = _section(section, paragraphs | {"e/1/A/i": "(i) A limit."})
    assert _context(tmp_path / "b", below, unit, STATUTE).limiting == ()
    named = paragraphs | {"e/1/A": "(A) Subject to subsection (i), it is indexed."}
    context = _context(tmp_path / "c", _section(section, named), unit, STATUTE)
    assert _given(context) == [f"{section}/i"]


def test_a_section_without_subsections_counts_from_paragraph(tmp_path):
    section = "us/statute/42/1382"
    rows = _section(
        section,
        {
            "1": "(1) The rate is paid.",
            "2": "(2) Notice.",
            "2/A": "(A) Paragraph (1) does not apply in May.",
        },
    )
    given = _given(_context(tmp_path, rows, f"{section}/1", STATUTE))
    # The sibling (2) is given whole, so the row (2)(A) inside it is given once.
    assert given == [f"{section}/2"]
    # "Paragraph (1)" is the first level here, so it names what holds (1)(A).
    rows = _section(
        section,
        {
            "1": "(1) The rate is paid.",
            "1/A": "(A) It is paid each month.",
            "2": "(2) Notice.",
            "2/A": "(A) Paragraph (1) does not apply in May.",
        },
    )
    context = _context(tmp_path / "below", rows, f"{section}/1/A", STATUTE)
    assert _given(context) == [f"{section}/2/A"]


@pytest.mark.parametrize(
    ("words", "names_unit"),
    [
        ("Paragraphs (a)(3) and (1) of this section end in May.", True),
        ("Paragraphs (a)(0) through (a)(3) of this section end in May.", True),
        ("Paragraphs (a)(0) and (3) of this section end in May.", False),
    ],
)
def test_short_forms_and_ranges_of_a_list_are_read(tmp_path, words, names_unit):
    rows = _section(
        SECTION,
        {
            "a": "(a) Limits.",
            "a/0": "(0) First.",
            "a/1": UNIT,
            "a/3": "(3) Last.",
            "c": f"(c) {words}",
        },
    )
    given = _given(_context(tmp_path, rows, UNIT_PATH))
    assert (f"{SECTION}/c" in given) is names_unit


def test_siblings_stand_in_document_order(tmp_path):
    rows = _section(
        SECTION,
        {"a": "(a) List."} | {f"a/{at}": f"({at}) Item {at}." for at in range(1, 12)},
    )
    given = _given(_context(tmp_path, rows, UNIT_PATH))
    assert given == [f"{SECTION}/a/{at}" for at in range(2, 12)]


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


def test_a_paragraph_given_by_its_lead_in_only_is_named_when_the_rest_is_missing(
    tmp_path,
):
    rows = _section(
        SECTION,
        PARAGRAPHS
        | {
            "a/3": "(3) Paragraph (a)(1) of this section holds only if:",
            "a/3/i": "(i) " + "a" * sc.CONTEXT_TEXT_LIMIT,
        },
    )
    context = _context(tmp_path, rows, UNIT_PATH)
    assert f"{SECTION}/a/3" in _given(context)
    [left] = context.left_out
    assert left.citation_paths == (f"{SECTION}/a/3",)


def test_a_paragraph_whose_own_text_is_not_proven_is_named(tmp_path):
    rows = _section(SECTION, PARAGRAPHS)
    # The row of (b)(2) prints words that its parent's text does not have, so the
    # own text of (b), which names the unit, is not proven.
    for row in rows:
        if row["citation_path"] == f"{SECTION}/b":
            row["body"] = "(b) Paragraph (a)(1) of this section ends in May."
    context = _context(tmp_path, rows, UNIT_PATH)
    left = [item for item in context.left_out if item.group == lt.NAMING]
    assert [item.citation_paths for item in left] == [(f"{SECTION}/b",)]
    assert f"{SECTION}/b)" in sc.encoder_guidance(context)
    assert "limit" not in context.manifest_payload()["left_out"][0]


def test_the_proven_part_of_a_paragraph_is_given_and_marked(tmp_path):
    """The words that name the unit stand in the part that is not proven."""

    rows = _section(
        SECTION,
        PARAGRAPHS
        | {
            "c": "(c) A report is due.",
            "c/1": "(1) The report is short.",
        },
    )
    for row in rows:
        if row["citation_path"] == f"{SECTION}/c":
            # No row holds this (2), so its text is not proven to be (c)'s own.
            row["body"] += "\n\n(2) Paragraph (a)(1) of this section ends in May."
    context = _context(tmp_path, rows, UNIT_PATH)
    [item] = [i for i in context.limiting if i.citation_path == f"{SECTION}/c"]
    assert item.partial
    assert item.pieces == ("A report is due.",)
    assert "ends in May" not in context.text


def test_text_that_another_group_gives_whole_is_not_named_as_left_out(tmp_path):
    """Known bad: 273.2(i)(3) stood in the NOT SHOWN list and in the text."""

    long = "a" * sc.CONTEXT_TEXT_LIMIT
    rows = _section(
        SECTION,
        PARAGRAPHS
        | {
            "a/1": "(1) A household in paragraph (a)(3) or (d) of this section pays.",
            "d": f"(d) {long}",
            "a/2": "(2) Short.",
        },
    )
    # The unit names (a)(3) and (d): too long. The siblings, with (a)(3), fit.
    context = _context(tmp_path, rows, UNIT_PATH)
    assert f"{SECTION}/a/3" in _given(context)
    assert f"{SECTION}/d" not in _given(context)
    assert [item.citation_paths for item in context.left_out] == [(f"{SECTION}/d",)]


def test_a_sibling_whose_own_text_is_all_its_text_is_not_named_as_left_out(tmp_path):
    """Known bad: 415(a)(3) stood in the NOT SHOWN list and in the text."""

    rows = _section(
        SECTION,
        PARAGRAPHS
        | {
            "a/3": "(3) Paragraph (a)(1) of this section ends in May.",
            "a/4": "(4) " + "a" * sc.CONTEXT_TEXT_LIMIT,
        },
    )
    context = _context(tmp_path, rows, UNIT_PATH)
    assert f"{SECTION}/a/3" in _given(context)
    assert [item.citation_paths for item in context.left_out] == [(f"{SECTION}/a/4",)]


def test_a_left_out_group_is_named_when_there_is_no_other_text(tmp_path):
    rows = _section(SECTION, {"a": "(a) Unit.", "b": "(b) " + "a" * 50_000})
    context = _context(tmp_path, rows, f"{SECTION}/a")
    assert context.text == ""
    assert f"{SECTION}/b" in sc.encoder_guidance(context)
    assert f"{SECTION}/b" in sc.reviewer_guidance(context)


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
    # As in the release: one stored bundle for nearly all pages.
    source = {"source_path": "sources/bundle.json"}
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


def test_a_page_gets_the_other_part_and_the_page_above_by_number(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "SUBJECT_TEXT_LIMIT", 0)
    context = _context(tmp_path, ILLINOIS, f"{MANUAL}/11/block-1", IL)
    assert _given(context) == [
        f"{MANUAL}/13/block-1",
        f"{MANUAL}/13/block-2",
        f"{MANUAL}/10/block-1",
        f"{MANUAL}/14/block-1",
    ]
    assert "Not for a boarder." in context.text
    # No row holds the pages together, so the release states no order of them.
    assert "Loans are exempt." not in context.text


def test_a_page_with_a_printed_number_gets_more_pages_in_a_fixed_order(tmp_path):
    """Known bad: 11 held Illinois units; the page with the limit was not shown."""

    rows = [
        *_page("11", "PM 07-02-18-a: Meals", "Meals are exempt. See WAG: 03-05-00."),
        *_page("13", "WAG 07-02-18-a: Meals", "Ask as in PM 09-01-02-a-1."),
        *_page("10", "PM 07-02-18: Funds", "Separate."),
        *_page("12", "PM 07-02-18-b: Loans", "Loans."),
        *_page("16", "PM 07-02-18-c: Boarders", "Meals of boarders count."),
        *_page("17", "PM 07-02-05: Cars", "Cars."),
        *_page("18", "WAG 03-05-00: Caretaker", "Section."),
        *_page("19", "WAG 03-05-03: Child", "At school."),
        *_page("22", "PM 09-01-02-a-1: Letters", "Letters."),
        *_page("23", "MR 26.1: News", "Exempt meals changed."),
        *_page("24", "PM 11-01-01: Rent", "Rent."),
    ]
    context = _context(tmp_path, rows, f"{MANUAL}/11/block-1", IL)
    assert [path.split("/")[-2] for path in _given(context)] == [
        # the other part, and the page above
        "13",
        "10",
        # cited by the page, and by its other part
        "18",
        "22",
        # the same number except the last step; more shared words first
        "16",
        "12",
        # under the cited section, and in the same section
        "19",
        "17",
        # by words only; a page that shares no word is not given
        "23",
    ]
    assert context.left_out == ()


def test_pages_on_the_subject_are_whole_or_named_with_their_heading(
    tmp_path, monkeypatch
):
    rows = [
        *ILLINOIS[:4],
        *_page("16", "PM 07-02-18-c: Boarders", "Meals. " * 40, "Of boarders."),
        *_page("17", "PM 07-02-18-d: Guests", "Guests."),
    ]
    unit = f"{MANUAL}/11/block-1"
    monkeypatch.setattr(sc, "SUBJECT_TEXT_LIMIT", 200)
    context = _context(tmp_path / "short", rows, unit, IL)
    # A page that is too long does not stop a shorter page after it.
    assert f"{MANUAL}/17/block-1" in _given(context)
    assert not any("/16/" in path for path in _given(context))
    [left_out] = context.left_out
    assert (left_out.group, left_out.citation_paths) == (lt.SUBJECT, (f"{MANUAL}/16",))
    assert left_out.limit == 200 < left_out.characters
    name = f"{MANUAL}/16 (PM 07-02-18-c: Boarders)"
    assert name in sc.encoder_guidance(context)
    assert name in sc.reviewer_guidance(context)
    record = json.loads(json.dumps(context.manifest_payload()))
    assert record["left_out"][0]["limit"] == 200

    # 0 switches these pages off and changes nothing else.
    monkeypatch.setattr(sc, "SUBJECT_TEXT_LIMIT", 0)
    context = _context(tmp_path / "off", rows, unit, IL)
    assert [path.split("/")[-2] for path in _given(context)] == ["10"]
    assert context.left_out == ()


def test_the_pages_of_the_other_groups_count_and_twelve_come_by_words(
    tmp_path, monkeypatch
):
    words = [
        row
        for number in range(40, 60)
        for row in _page(str(number), f"PM 11-{number}-01: Meals", "Meals.")
    ]
    rows = [*ILLINOIS[2:4], *_page("13", "WAG 07-02-18-a: Food", "x" * 190), *words]
    unit = f"{MANUAL}/11/block-1"
    assert len(_given(_context(tmp_path / "all", rows, unit, IL))) == 1 + 12
    # "Meals." has 6 characters: with the 190 of the other part, one page fits.
    monkeypatch.setattr(sc, "SUBJECT_TEXT_LIMIT", 200)
    assert len(_given(_context(tmp_path / "cap", rows, unit, IL))) == 1 + 1


def test_a_manual_without_printed_page_numbers_gets_no_pages_on_the_subject(tmp_path):
    rows = [*_page("31", "Meals", "Meals."), *_page("32", "Meals", "Meals.")]
    assert _given(_context(tmp_path, rows, f"{MANUAL}/31/block-1", IL)) == []


def test_the_newest_edition_of_a_page_is_given(tmp_path, monkeypatch):
    rows = [
        *ILLINOIS[:4],
        *_page("13", "WAG 07-02-18-a: Meals", "Old amount."),
        *_page("13--edition-2026-10", "WAG 07-02-18-a: Meals", "New amount."),
        *_page("15", "WAG 07-02-18-a-1: Meals", "Longer number."),
    ]
    monkeypatch.setattr(sc, "SUBJECT_TEXT_LIMIT", 0)
    context = _context(tmp_path, rows, f"{MANUAL}/11/block-1", IL)
    assert _given(context) == [
        f"{MANUAL}/13--edition-2026-10/block-1",
        f"{MANUAL}/10/block-1",
    ]
    # A unit on an edition gets the other part too, and no other edition of itself.
    context = _context(
        tmp_path / "edition", rows, f"{MANUAL}/13--edition-2026-10/block-1", IL
    )
    assert _given(context) == [f"{MANUAL}/11/block-1", f"{MANUAL}/10/block-1"]


@pytest.mark.parametrize(
    "heading",
    ["PM 03-16-00: Work", "PM-03-16-00: Work", "PM: 03-16-00", "IDHS: PM 03-16-00"],
)
def test_the_page_that_opens_a_chapter_part_stands_above(tmp_path, heading):
    rows = [*_page("20", heading, "Ages 16 to 59."), *_page("21", "PM 03-16-04", "X.")]
    context = _context(tmp_path, rows, f"{MANUAL}/21/block-1", IL)
    assert _given(context) == [f"{MANUAL}/20/block-1"]


def test_a_block_gets_the_page_above_its_page_by_path(tmp_path):
    above = "us-mo/manual/dss/magi/1840-010"
    rows = [
        {"citation_path": above, "body": ""},
        {"citation_path": f"{above}/block-1", "body": "Only for a child."},
        {"citation_path": f"{above}/1840-010-05", "body": ""},
        {"citation_path": f"{above}/1840-010-05/block-1", "body": "The unit."},
    ]
    context = _context(
        tmp_path,
        rows,
        f"{above}/1840-010-05/block-1",
        ("us-mo", "manual", "2026-01-01-manual"),
    )
    assert _given(context) == [f"{above}/block-1"]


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
        ("9820", ["9810", "10100"]),
        ("10100", ["9820"]),
        ("9810", ["9820"]),
    ],
)
def test_a_page_or_section_gets_the_ones_before_and_after(tmp_path, unit, given):
    """By number and not by letters: 10100 follows 9820. The kinds do not mix."""

    rows = [{"citation_path": PDF, "heading": "Manual", "body": ""}]
    rows += _pdf("page-8", "page-9", "page-10", "10100", "9810", "9820")
    rows += _pdf("page-7", source="other.pdf")
    context = _context(tmp_path, rows, f"{PDF}/{unit}", AR)
    assert _given(context) == [f"{PDF}/{name}" for name in given]


def test_sections_without_numbers_stand_in_the_order_of_the_file(tmp_path):
    rows = [
        {"citation_path": PDF, "heading": "Manual", "body": ""},
        *_pdf("scope", "income", "appendix"),
    ]
    assert _given(_context(tmp_path, rows, f"{PDF}/income", AR)) == [
        f"{PDF}/scope",
        f"{PDF}/appendix",
    ]
    # Without a row for the document, the release states no order.
    context = _context(tmp_path / "none", rows[1:], f"{PDF}/income", AR)
    assert context.limiting == ()


def test_web_pages_that_were_stored_one_by_one_have_no_order(tmp_path):
    """Known bad: a jobs page got the medical expense page of another file."""

    def rows(*names):
        return [
            {"citation_path": PDF, "heading": "Manual", "body": ""},
            *(row for name in names for row in _pdf(name, source=f"{name}.html")),
        ]

    pages = rows("expenses", "jobs", "wages")
    assert _context(tmp_path, pages, f"{PDF}/jobs", AR).limiting == ()
    # A number in each name states the order, also with one source for each page.
    pages = rows("1802-005-00", "1802-010-00-a", "1802-020-00")
    context = _context(tmp_path / "n", pages, f"{PDF}/1802-010-00-a", AR)
    assert _given(context) == [f"{PDF}/1802-005-00", f"{PDF}/1802-020-00"]


def test_a_page_of_a_regulation_document_gets_its_neighbours(tmp_path):
    document = "us-xx/regulation/snap-rules"
    rows = [
        {
            "citation_path": f"{document}/page-{at}",
            "body": f"Page {at}.",
            "source_path": "rules.pdf",
        }
        for at in (1, 2, 3, 4)
    ]
    scope = ("us-xx", "regulation", "2026-01-01-rules")
    context = _context(tmp_path, rows, f"{document}/page-2", scope)
    assert _given(context) == [f"{document}/page-1", f"{document}/page-3"]


def test_a_block_gets_its_page_first_and_then_the_neighbour_pages(tmp_path):
    rows = [
        {"citation_path": path, "heading": path, "body": ""}
        for path in (PDF, f"{PDF}/one", f"{PDF}/two")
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
    assert "and then other pages of the manual that can limit this unit" in guidance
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


def test_the_prompt_says_refer_to_a_limit_for_all_shown_text(tmp_path):
    """The line stands for each kind of text; without text there is no line."""

    line = "- Refer to a limit. Do not restate it."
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
    assert "a duty of staff (what to ask for, record or send)" in blocking


def test_a_limit_outside_its_own_cases_blocks_with_a_quote_and_a_case(tmp_path):
    """Known bad: a condition for some cases was required of every case."""

    line = "- Cases of a limit. "
    above = sc.SurroundingContext(ancestors=(sc.AncestorText("a", ("Text.",)),))
    page = sc.SurroundingContext(page_blocks=(sc.PageBlock("a", "", "Text.", False),))
    beside = _context(tmp_path, _section(SECTION, PARAGRAPHS), UNIT_PATH)
    for marked in (False, True):
        given = [sc.reviewer_guidance(c, marked=marked) for c in (above, page, beside)]
        # The text above a unit governs the unit, so it gets no such question.
        assert [text.count(line) for text in given] == [0, 1, 1]
    guidance = sc.reviewer_guidance(beside)
    for words in (
        # This unit has text above it too, and the point leaves that text out.
        "not about the text of the units that contain the slice",
        "ALSO BLOCKING: the RuleSpec lets the part change the slice's result where",
        # Each form has evidence of its own.
        "for (1), which cases the part covers, or, for (2), which question it answers",
        "one concrete case, the value of the input in that case",
        # An encoder tests both values, so a test alone does not clear a module.
        "A test shows the value only when its name or its other inputs put the case",
        "grants, permits or allows something",
        "is false in a case that the part does not cover",
        "A part that defines a word of the slice decides its result in the cases",
        "cases that the definition covers.",
        "the name leaves the value open in that case",
        "the outcome is an import whose rule is not shown",
        "the slice itself makes its rule subject to the part",
        "This point never excuses a missed limit",
    ):
        assert words in guidance
    # The question is the reviewer's; the encoder input stays as it is.
    assert line not in sc.encoder_guidance(beside)


def test_the_encoder_refers_to_a_limit_and_does_not_restate_it(tmp_path):
    """Known bad: "names the real fact, never the paragraph" gave copies of the rule."""

    context = _context(tmp_path, _section(SECTION, PARAGRAPHS), UNIT_PATH)
    guidance = " ".join(sc.encoder_guidance(context).split())
    for words in (
        "Import the exact output of that rule when the context has it.",
        "its name says the outcome in the text's own words and then the place",
        "one more source proof atom quotes the limit under the path of the part",
        "two test cases differ only in this input",
        "No fact, amount, comparison, list item or step of the other rule comes",
        "One input never stands for this unit's own rule",
        "or is encoded without an output for this limit",
        "lists a name for exactly this outcome, the input has that name",
        "`credit_allowed_before_subsection_c_limit`",
        "a duty of staff, a later calculation that uses this unit's result",
    ):
        assert words in guidance
    # No line may say the opposite.
    assert "never the paragraph" not in guidance
    assert "never the block" not in guidance
    assert "do not require an import" not in guidance


def test_the_reviewer_does_not_ask_for_the_content_of_the_other_rule(tmp_path):
    context = _context(tmp_path, _section(SECTION, PARAGRAPHS), UNIT_PATH)
    guidance = sc.reviewer_guidance(context)
    assert "whose name gives the outcome and the place of the limit" in guidance
    assert "or is the name that a module outside the import targets gives" in guidance
    assert "a name such as `paragraph_h_applies` or" in guidance
    assert "Do not ask for the facts, amounts or steps of that other rule" in guidance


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
