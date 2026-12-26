"""Block-anchored paragraph slicing for eCFR section bodies.

The fixture ``cfr_block_slicer/part_273_skeleton.json`` keeps the block and
designation structure of seven pinned 7 CFR part 273 section bodies (release
``us-rulespec-2026-10-29-ecfr-section-text``) with prose replaced by numbered
placeholders. Its expected span digests come from the publisher-confirmed
eCFR paragraph splitter, transported onto the skeleton, not from this slicer.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path

import pytest

from axiom_encode import corpus_resolver
from axiom_encode.cfr_block_outline import (
    CfrBlockSliceRefusal,
    CfrNoBlockReading,
    cfr_block_outline,
    cfr_section_note_start,
    slice_cfr_block_path,
)
from axiom_encode.corpus_resolver import (
    CorpusSourceSliceError,
    slice_corpus_source_text,
)
from tests.environment_assertions import environment_variable

FIXTURE = (
    Path(__file__).parent / "fixtures" / "cfr_block_slicer" / "part_273_skeleton.json"
)
PART = "us/regulation/7/273"
NOTE_END = "trailing note-like text is cut"
SECTION = f"{PART}/1"


def _skeleton() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["sections"]


def _slice(body: str, path: str, parent: str = SECTION) -> str:
    return slice_corpus_source_text(body, target_identifier=f"{parent}/{path}")


def _true_or_refused(body: str, path: str, truth: str) -> None:
    """The slice is exactly ``truth`` or a refusal (never another span)."""

    try:
        got = _slice(body, path)
    except CorpusSourceSliceError:
        return
    assert got == truth


def _true_or_refused_endswith(body: str, path: str, tail: str) -> None:
    try:
        got = _slice(body, path)
    except CorpusSourceSliceError:
        return
    assert got.endswith(tail)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Publisher parity on the pinned part 273 structure                            #
# --------------------------------------------------------------------------- #


def _parity_cases() -> list[tuple[str, str, str]]:
    return [
        (section, rel, digest)
        for section, data in _skeleton().items()
        for rel, digest in data["skeleton_span_sha256"].items()
    ]


@pytest.mark.parametrize(("section", "rel", "digest"), _parity_cases())
def test_part_273_skeleton_matches_publisher_confirmed_spans(section, rel, digest):
    body = _skeleton()[section]["skeleton_body"]

    try:
        sliced = _slice(body, rel, parent=section)
    except CorpusSourceSliceError:
        return  # a refusal is safe; the count below bounds how many refuse
    assert _sha(sliced) == digest


def test_part_273_skeleton_refusals_stay_few():
    exact = refused = 0
    for section, rel, digest in _parity_cases():
        body = _skeleton()[section]["skeleton_body"]
        try:
            sliced = _slice(body, rel, parent=section)
        except CorpusSourceSliceError:
            refused += 1
            continue
        assert _sha(sliced) == digest
        exact += 1
    assert exact >= 305 and refused <= 21


# Arizona SNAP clean-form targets: exact first and last blocks of each slice.
ARIZONA_TARGETS = [
    ("1/a", "(a) Text 1.", "(3) Text 4."),
    ("1/b", "(b) Special household requirements—(1) Text 5.", "(xii) Text 35."),
    ("2/j", "(j) Text 190.", "(5) Text 262."),
    ("9/a", "(a) Text 1.", "(4) Text 13."),
    ("9/b", "(b) Text 14.", "(ii) Text 32."),
    ("9/c", "(c) Text 33.", "(iii) Text 130."),
    ("9/d", "(d) Text 131.", "(H) Text 188."),
    ("9/d/6/iii", "(iii) Standard utility allowances. (A) Text 161.", "(H) Text 188."),
    (
        "10/e",
        "(e) Calculating net income and benefit levels—(1) Net monthly income. "
        "(i) Text 31.",
        "(ii) Text 86.",
    ),
    ("10/e/2/ii", "(ii)(A) Text 49.", "(C) Text 53."),
    ("11/c", "(c) Text 25.", "(ii) Text 59."),
    ("11/c/1", "(1) Text 26.", "(D) Text 32."),
    ("11/c/1/ii/D", "(D) Text 32.", "(D) Text 32."),
    ("11/c/2", "(2) Text 33.", "(D) Text 41."),
    ("11/c/3", "(3) Text 42.", "(v) Text 56."),
    ("11/c/4", "(4) Text 57.", "(ii) Text 59."),
    ("11/c/4/ii", "(ii) Text 59.", "(ii) Text 59."),
]


@pytest.mark.parametrize(("target", "first", "last"), ARIZONA_TARGETS)
def test_arizona_part_273_targets_slice_exact_blocks(target, first, last):
    section = f"{PART}/{target.split('/')[0]}"
    rel = target.split("/", 1)[1]
    body = _skeleton()[section]["skeleton_body"]

    sliced = _slice(body, rel, parent=section)

    assert sliced.split("\n\n")[0] == first
    assert sliced.split("\n\n")[-1] == last


@pytest.mark.parametrize(
    ("target", "next_block"),
    [
        # Former refusal: "(c)" after "(b)(3)(v)" was read as Roman 100.
        ("11/c", "(d) Treatment of income and resources of other nonhousehold"),
        # Former refusal: "(c)" after "(b)(5)(ii)" was read as Roman 100 and a
        # run-in "(i)" as a letter, so "(d)" was never assigned.
        ("9/c", "(d) Text 131."),
        # Former refusal: "(d)" after "(c)(3)(iii)" was read as Roman 500.
        ("10/e", "(f) Text 87."),
        # Former overrun: "(b)" ran into "(c) Income exclusions".
        ("9/b", "(c) Text 33."),
    ],
)
def test_former_refusals_and_overruns_stop_at_the_next_sibling(target, next_block):
    section = f"{PART}/{target.split('/')[0]}"
    body = _skeleton()[section]["skeleton_body"]

    sliced = _slice(body, target.split("/", 1)[1], parent=section)

    following = body[body.index(sliced) + len(sliced) :].lstrip("\n")
    assert following.startswith(next_block)
    assert next_block.split(" ")[0] not in sliced.split("\n\n")[-1]


def test_last_part_273_9_paragraph_runs_to_the_end_of_the_section():
    body = _skeleton()[f"{PART}/9"]["skeleton_body"]

    assert body.endswith(_slice(body, "d", parent=f"{PART}/9"))


def test_part_273_run_in_label_without_punctuation_is_refused():
    # 273.2(f)(8)(i)(A) is printed run-in after "Recertification" with no
    # heading punctuation; eCFR publishes it, but the stored text cannot
    # prove where it starts.
    body = _skeleton()[f"{PART}/2"]["skeleton_body"]

    with pytest.raises(CorpusSourceSliceError, match="missing structural marker"):
        _slice(body, "f/8/i/A", parent=f"{PART}/2")
    assert _slice(body, "f/8/i/B", parent=f"{PART}/2").startswith("(B) ")


def test_part_273_section_note_stays_outside_the_last_paragraph():
    body = _skeleton()[f"{PART}/11"]["skeleton_body"]

    # The note is cut, and a span that would end at the cut is refused: no
    # wording proves the note is not text that the paragraph introduces.
    for path in ("s", "s/3"):
        with pytest.raises(CorpusSourceSliceError, match=NOTE_END):
            _slice(body, path, parent=f"{PART}/11")
    assert _slice(body, "s/2", parent=f"{PART}/11").startswith("(2)")


@pytest.mark.parametrize("path", ["c", "d", "e"])
def test_part_273_claim_paragraphs_have_exact_boundaries(path):
    section = f"{PART}/18"
    data = _skeleton()[section]
    sliced = _slice(data["skeleton_body"], path, parent=section)
    assert _sha(sliced) == data["skeleton_span_sha256"][path]


def test_ordered_table_before_next_letter_proves_only_the_outer_span():
    paragraph = (
        "(a) Counts.\n\n(1) Items.\n\n(i) Summer.\n\n(ii) Winter."
        "\n\nStock.\n(A) Apples.\n(B) Pears."
    )
    body = paragraph + "\n\n(b) Sales."
    assert _slice(body, "a") == paragraph
    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a/1/ii")


@pytest.mark.parametrize("last", ["(C) Gap.", "(A) Repeat.", "(b) Next.", "More."])
def test_unproven_table_still_shadows_the_outer_span(last):
    body = (
        "(a) Counts.\n\n(1) Items.\n\n(i) Summer.\n\n(ii) Winter."
        f"\n\nStock.\n(A) Apples.\n{last}\n\n(b) Sales."
    )
    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a")


@pytest.mark.parametrize(
    "rest",
    [
        # The unlabeled text prints a run-in designation of its own.
        "Winter.\n\nStock. (1) Kinds.\n(A) Apples.\n(B) Pears.\n\n(b) Sales.",
        # The unlabeled text starts inside a quotation.
        "“Winter.\n\nStock.\n(A) Apples.”\n(B) Pears.\n\n(b) Sales.",
        # The next letter follows a row that does not end a sentence.
        "Winter.\n\nStock.\n(A) Apples\n(B) Pears\n\n(b) Sales.\n\n(c) End.",
        # The next block is a Roman item, not the next letter.
        "Winter.\n\nStock.\n(A) Apples.\n(B) Pears.\n\n(iii) Spring.\n\n(b) Sales.",
        # The next block has no designation, or there is none.
        "Winter.\n\nStock.\n(A) Apples.\n(B) Pears.\n\nEnd.\n\n(b) Sales.",
        "Winter.\n\nStock.\n(A) Apples.\n(B) Pears.",
        # One row shows no order.
        "Winter.\n\nStock.\n(A) Apples.\n\n(b) Sales.",
        # A row opens with two designations.
        "Winter.\n\nStock.\n(A)(1) Apples.\n(B) Pears.\n\n(b) Sales.",
        # The table does not follow a Roman item.
        "Winter.\n\n(2) Nuts.\n\nStock.\n(A) Apples.\n(B) Pears.\n\n(b) Sales.",
    ],
)
def test_ordered_table_without_a_certain_next_letter_proves_nothing(rest):
    body = f"(a) Counts.\n\n(1) Items.\n\n(i) Summer.\n\n(ii) {rest}"
    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a")


@pytest.mark.parametrize("parent", ["c/1", "e/2"])
def test_part_273_table_may_end_the_roman_item(parent):
    section = f"{PART}/18"
    body = _skeleton()[section]["skeleton_body"]

    # The next Roman label may open a sibling or just label a row.
    assert "\n(ii) Row" in _slice(body, parent, parent=section)
    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(body, f"{parent}/i", parent=section)
    for path in ("ii", "ii/A", "ii/B", "i/A"):
        with pytest.raises(CorpusSourceSliceError, match="missing structural marker"):
            _slice(body, f"{parent}/{path}", parent=section)


@pytest.mark.parametrize(
    "second",
    [
        "(ii) Dried.\nname | price\n(A) Apples.\n(B) Pears.",
        "(ii) Dried.\nname | price\nPears | low",
        "(ii) Dried.",
    ],
)
def test_next_roman_line_below_table_rows_can_end_the_item(second):
    item = f"(i) Fresh.\nname | price\nApples | high\n{second}"
    body = f"(a) Fruit.\n\n(1) Types.\n\n{item}\n\n(2) Nuts.\n\n(b) Prices."
    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(body, "a/1/i")
    assert _slice(body, "a/1") == f"(1) Types.\n\n{item}"


def test_next_roman_line_below_a_child_can_end_the_item():
    items = "(1) Types.\n\n(i) Ripe.\n\n(ii)(A) Fresh.\n(iii) Dried."
    body = f"(a) Fruit.\n\n{items}\n\n(b) Prices."
    for path in ("a/1/ii", "a/1/ii/A"):
        with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
            _slice(body, path)
    assert _slice(body, "a/1") == items


def test_single_newline_roman_successor_with_children_can_end_item():
    first = "(a) Fruit.\n\n(1) Types.\n\n(i) Fresh.\n\n"
    item = "(ii) Dried.\n(iii) Other.\n(A) Apples.\n(B) Pears."
    body = first + item + "\n\n(b) Prices."
    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(body, "a/1/ii")
    assert _slice(body, "a/1") == body[body.index("(1)") : body.index("\n\n(b)")]
    rows = item.replace("(iii)", "(v)")
    assert _slice(first + rows, "a/1/ii") == rows


ENV_BODIES = "AXIOM_ENCODE_CFR_273_SECTION_BODIES"


@pytest.mark.skipif(
    not os.environ.get(ENV_BODIES),
    reason=f"{ENV_BODIES} names a JSON file of pinned part 273 section bodies",
)
def test_pinned_part_273_section_bodies_match_publisher_spans():
    bodies = json.loads(
        Path(environment_variable(ENV_BODIES)).read_text(encoding="utf-8")
    )
    checked = 0
    for section, data in _skeleton().items():
        body = bodies[section]
        assert _sha(body) == data["source_body_sha256"]
        for rel, digest in data["source_span_sha256"].items():
            arizona_target = not section.endswith("/273/1") or rel in {"a", "b"}
            try:
                sliced = _slice(body, rel, parent=section)
            except CorpusSourceSliceError:
                # Subparagraphs of 273.1(a) and (b) may refuse; the 45
                # Arizona targets themselves must resolve.
                assert not arizona_target, rel
                continue
            assert _sha(sliced) == digest, rel
            checked += 1
    assert checked >= 45


# --------------------------------------------------------------------------- #
# Refuse rather than guess                                                      #
# --------------------------------------------------------------------------- #


def test_cross_reference_is_not_a_marker():
    body = (
        "(a) Heading. As provided in paragraph (c) of this section, see "
        "paragraphs (b)(1) and (d).\n\n(b) Second.\n\n(1) One.\n\n(c) Third."
    )

    assert _slice(body, "a").endswith("paragraphs (b)(1) and (d).")
    assert _slice(body, "b") == "(b) Second.\n\n(1) One."


LETTERS_A_TO_G = "".join(f"({letter}) Letter.\n\n" for letter in "abcdefg")


def test_trailing_letter_or_roman_designation_is_ambiguous():
    body = LETTERS_A_TO_G + "(h) Eighth.\n\n(1) One.\n\n(i) Ninth or first item."
    assert cfr_block_outline(body) is not None

    for path in ("h", "h/1", "i", "h/1/i"):
        with pytest.raises(CorpusSourceSliceError, match="ambiguous structural"):
            _slice(body, path)
    assert _slice(body, "g") == "(g) Letter."


def test_following_designation_resolves_letter_or_roman():
    roman = LETTERS_A_TO_G + (
        "(h) Eighth.\n\n(1) One.\n\n(i) First.\n\n(ii) Second.\n\n(i) Ninth."
    )
    letter = LETTERS_A_TO_G + "(h) Eighth.\n\n(1) One.\n\n(i) Ninth.\n\n(j) Tenth."
    assert cfr_block_outline(roman) is not None
    assert cfr_block_outline(letter) is not None

    assert _slice(roman, "h").endswith("(ii) Second.")
    assert _slice(roman, "h/1/ii") == "(ii) Second."
    assert _slice(roman, "i") == "(i) Ninth."
    assert _slice(letter, "h") == "(h) Eighth.\n\n(1) One."
    assert _slice(letter, "i") == "(i) Ninth."


def test_unconfirmed_run_in_child_is_refused_but_parent_is_kept():
    body = "(a) Heading. (1) Inline text.\n\n(b) Second."

    assert _slice(body, "a") == "(a) Heading. (1) Inline text."
    with pytest.raises(CorpusSourceSliceError, match="ambiguous structural"):
        _slice(body, "a/1")


def test_confirmed_run_in_child_is_sliced():
    body = "(a) Heading—(1) First.\n\n(2) Second.\n\n(b) Next."

    _true_or_refused(body, "a/1", "(1) First.")
    _true_or_refused(body, "a/2", "(2) Second.")


def test_inline_sibling_designation_refuses_the_paragraph_it_could_end():
    body = "(a) First.\n\n(1) One; (2) two; or (3) three.\n\n(b) Second."

    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(body, "a/1")
    assert _slice(body, "b") == "(b) Second."


def test_repeated_designation_is_refused():
    body = "(a) First.\n\n(1) One.\n\n(2) Two.\n\n(2) Two again.\n\n(3) Three."

    with pytest.raises(CorpusSourceSliceError, match="occurs 2 times"):
        _slice(body, "a/2")
    # The second "(2)" may be a misprinted "(3)", so "(3)" may be the fourth.
    with pytest.raises(CorpusSourceSliceError, match="misprinted repeat"):
        _slice(body, "a/3")
    assert _slice(body, "a/1") == "(1) One."


@pytest.mark.parametrize(
    "note",
    [
        "Editorial Note: Text of the note.",
        "Effective Date Note: At 1 FR 1, (b) was revised.",
        "For Federal Register citations affecting § 273.1, see the List.",
    ],
)
def test_section_notes_are_outside_every_paragraph(note):
    body = f"(a) First.\n\n(b) Second.\n\n{note}"

    assert _slice(body, "a") == "(a) First."
    with pytest.raises(CorpusSourceSliceError, match=NOTE_END):
        _slice(body, "b")


def test_absent_path_is_refused_without_legacy_guess():
    body = "(a) First.\n\n(1) One.\n\n(b) Second."

    with pytest.raises(CorpusSourceSliceError, match="in every block reading"):
        _slice(body, "c")


def test_outline_api_refuses_directly():
    body = "(a) First.\n\n(b) Second."
    outline = cfr_block_outline(body)

    assert outline is not None
    with pytest.raises(CfrBlockSliceRefusal):
        slice_cfr_block_path(body, ("c",), outline=outline)


# --------------------------------------------------------------------------- #
# Layouts the block walk does not own keep the older slicer                     #
# --------------------------------------------------------------------------- #


def test_single_block_body_follows_the_block_rules():
    body = "(a) First (1) one (2) two. (b) Second."

    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(body, "a")


def test_body_without_a_designated_block_is_refused():
    with pytest.raises(CorpusSourceSliceError, match="no designated block"):
        _slice("Intro text only.\n\nMore text.", "a")


def test_body_without_a_complete_reading_is_refused():
    body = "(a) Alpha.\n\n(c) Charlie.\n\nEditorial Note: This is not paragraph (c)."

    with pytest.raises(CfrNoBlockReading):
        cfr_block_outline(body)
    for path in ("a", "c"):
        with pytest.raises(CorpusSourceSliceError, match="no complete block reading"):
            _slice(body, path)


def test_confirmed_old_walk_body_keeps_old_walk_without_its_notes(monkeypatch):
    body = "(a) Alpha.\n\n(c) Charlie.\n\nEditorial Note: This is not paragraph (c)."
    monkeypatch.setattr(
        corpus_resolver,
        "_OLD_WALK_CONFIRMED_CFR_SECTION_SHA256",
        frozenset({_sha(body)}),
    )

    assert _slice(body, "a") == "(a) Alpha."
    with pytest.raises(CorpusSourceSliceError, match=NOTE_END):
        _slice(body, "c")


def test_old_walk_confirmed_list_holds_only_part_273_8():
    assert corpus_resolver._OLD_WALK_CONFIRMED_CFR_SECTION_SHA256 == frozenset(
        {"c56b9dc05eb4a908259ef34f52313a71690d76e9b822519ef8e55beae9252c3e"}
    )


def test_flattened_body_never_sees_the_section_note():
    body = "(a) Alpha.\n\nEditorial Note: This is not paragraph (a)."

    with pytest.raises(CorpusSourceSliceError, match=NOTE_END):
        _slice(body, "a")


# --------------------------------------------------------------------------- #
# Review round 1 inputs                                                         #
# --------------------------------------------------------------------------- #


def test_quoted_run_in_designation_is_refused():
    body = (
        "(a) The required notice reads “Heading. (1) Sample notice text.” Actual "
        "requirements. (1) Actual first requirement.\n\n(2) Actual second "
        "requirement.\n\n(b) Next."
    )

    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a/1")
    assert _slice(body, "a/2") == "(2) Actual second requirement."


def test_only_a_quoted_run_in_is_uncertain():
    body = (
        "(a) The notice reads “Heading. (1) Sample.” More.\n\n(2) Second.\n\n(b) Next."
    )

    with pytest.raises(CorpusSourceSliceError, match="quoted"):
        _slice(body, "a/1")


def test_run_in_and_block_claiming_one_path_is_refused():
    body = "(a) Heading. (1) Run-in text.\n\n(1) Block text.\n\n(b) Next."

    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a/1")
    assert _slice(body, "b") == "(b) Next."


def test_equally_minimal_defect_readings_must_agree():
    body = "\n\n".join(
        [f"({c}) {c}." for c in "abcdefgh"]
        + [
            "(1) Outer.",
            "(i) First Roman child.",
            "(i) Repeated Roman child.",
            "(i) Actual ninth paragraph.",
            "(j) Actual tenth paragraph.",
        ]
    )

    with pytest.raises(CorpusSourceSliceError, match="ambiguous structural"):
        _slice(body, "h")
    # A repeated "(i)" may be a misprinted "(j)", so "(j)" is not proven.
    _true_or_refused(body, "j", "(j) Actual tenth paragraph.")
    assert _slice(body, "g") == "(g) g."


def test_wrapped_cross_reference_block_stays_text():
    body = (
        "(a) First.\n\n(b) Second. Paragraph\n\n(c) of this section applies to "
        "this paragraph.\n\n(c) Actual third.\n\n(d) Fourth."
    )

    _true_or_refused(
        body,
        "b",
        ("(b) Second. Paragraph\n\n(c) of this section applies to this paragraph."),
    )
    _true_or_refused(body, "c", "(c) Actual third.")


def test_wrapped_cross_reference_that_needs_a_defect_is_refused():
    body = "(a) First. See paragraph\n\n(b) of this section.\n\n(c) Third."

    for path in ("a", "b"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)


def test_designation_led_table_row_is_not_a_paragraph():
    body = (
        "(a) The following table applies:\n\n(1) Apples | permitted\n"
        "(2) Pears | forbidden\n\n(b) Other rules."
    )

    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a/1")
    assert _slice(body, "a").endswith("(2) Pears | forbidden")
    assert _slice(body, "b") == "(b) Other rules."


UNICODE_SPACES = ["\u00a0", "\u2009", "\u202f", "\u3000"]


@pytest.mark.parametrize("space", UNICODE_SPACES)
def test_unicode_spaces_in_every_marker_pattern(space):
    # Inline sibling.
    inline = f"(a) Heading.\n\n(1) First.{space}(2) Second.\n\n(b) Next."
    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(inline, "a/1")
    # Run-in lead after a heading period.
    run_in = f"(a) Heading.{space}(1) First.\n\n(2) Second.\n\n(b) Next."
    _true_or_refused(run_in, "a/1", "(1) First.")
    # Spaced designation chain.
    chain = f"(a) X.\n\n(1) Y.\n\n(i){space}(A) First.\n\n(B) Second.\n\n(ii) Z."
    _true_or_refused(chain, "a/1/i/A", "(A) First.")
    # Section note.
    note = f"(a) A.\n\n(b) B.\n\nFor{space}Federal Register citations affecting §{space}273.1."
    _true_or_refused(note, "b", "(b) B.")
    # Table cell separator.
    table = f"(a) Rows:\n\n(1) Apples{space}|{space}permitted\n\n(b) Next."
    with pytest.raises(CorpusSourceSliceError):
        _slice(table, "a/1")


def test_statute_and_retained_parent_bodies_do_not_use_the_block_walk(monkeypatch):
    def fail(text):  # pragma: no cover - must not be called
        raise AssertionError("block walk used outside a CFR section parent")

    monkeypatch.setattr(corpus_resolver, "cfr_block_outline", fail)
    statute = "(a) First.\n\n(1) One.\n\n(b) Second."

    assert (
        slice_corpus_source_text(statute, target_identifier="us/statute/7/2014/a")
        == "(a) First.\n\n(1) One."
    )
    assert (
        corpus_resolver._slice_parent_body(
            "(1) One.\n\n(2) Two.",
            requested_path=f"{SECTION}/a/1",
            resolved_path=f"{SECTION}/a",
        )
        == "(1) One."
    )


def test_parenthesized_word_after_a_designation_is_text():
    body = "(a) First.\n\n(b) (Reserved).\n\n(c) (SSI) Third."
    assert cfr_block_outline(body) is not None

    assert _slice(body, "b") == "(b) (Reserved)."
    assert _slice(body, "c") == "(c) (SSI) Third."


def test_spaced_designation_chain_opens_nested_paragraphs():
    body = "(a) X.\n\n(1) Y.\n\n(i) (A) First.\n\n(B) Second.\n\n(ii) Z."

    assert _slice(body, "a/1/i/A") == "(A) First."
    assert _slice(body, "a/1/i") == "(i) (A) First.\n\n(B) Second."


def test_walk_bound_is_a_refusal_not_a_legacy_guess(monkeypatch):
    module = importlib.import_module("axiom_encode.cfr_block_outline")
    note = "\n\nFor Federal Register citations affecting § 273.1, see the List."
    body = (
        "\n\n".join(
            f"({letter}) Rule {letter}. It covers: (1) cash; and (2) checks."
            for letter in "abcdefghijkl"
        )
        + note
    )

    # Independent run-ins multiply readings but not graph states.
    assert cfr_block_outline(body).reading_count >= 2**12

    monkeypatch.setattr(module, "_MAX_EDGES", 8)
    module._cached_outline.cache_clear()
    try:
        with pytest.raises(CorpusSourceSliceError, match="too many block readings"):
            _slice(body, "h")
    finally:
        module._cached_outline.cache_clear()


@pytest.mark.parametrize(
    "first",
    [
        "(1) One text. (2)(i) Two text.",
        "(1) One “quoted.” (2) Two text.",
        "(1) One (see x). (2) Two text.",
    ],
)
def test_inline_sibling_after_quote_or_before_chain_refuses(first):
    body = f"(a) A.\n\n{first}\n\n(b) B."

    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(body, "a/1")


@pytest.mark.parametrize(
    "note",
    [
        "Editorial Notes: x.",
        "Note to § 273.1: x.",
        "Authority: 7 U.S.C. 2011.",
        "For Federal Register citations affecting § 273.1, see the List.",
    ],
)
def test_more_section_note_forms_stay_outside(note):
    body = f"(a) A.\n\n(b) B.\n\n{note}"

    assert cfr_section_note_start(body) == body.index(note)
    assert _slice(body, "a") == "(a) A."
    with pytest.raises(CorpusSourceSliceError, match=NOTE_END):
        _slice(body, "b")


@pytest.mark.parametrize(
    "trailer",
    [
        "Flush text that applies to all of paragraph (a).\n\n(b) B.",
        "[Amdt. 132, 43 FR 47889, Oct. 17, 1978]",
    ],
)
def test_unlabeled_text_after_a_last_child_is_refused(trailer):
    body = f"(a) A.\n\n(1) one.\n\n(2) two.\n\n{trailer}"

    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a/2")
    _true_or_refused(body, "a/1", "(1) one.")


def test_unlabeled_text_before_a_sibling_stays_with_the_paragraph():
    body = "(a) A.\n\n(1) one.\n\nMore of one.\n\n(2) two.\n\n(b) B."

    _true_or_refused(body, "a/1", "(1) one.\n\nMore of one.")


def test_table_after_a_lead_in_stays_with_the_paragraph():
    body = "(a) A.\n\n(1) The policy:\n\nIf . . . | Then . . .\n(A) x | y\n\n(b) B."

    _true_or_refused_endswith(body, "a/1", "(A) x | y")


def test_unprinted_intermediate_paragraph_makes_letter_or_roman_ambiguous():
    body = LETTERS_A_TO_G + (
        "(h) H.\n\n(i) Roman under an unprinted (1).\n\n(2) Second."
        "\n\n(i) Roman under (2)."
    )

    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "h")


def test_designation_inside_an_open_quotation_is_uncertain():
    body = (
        "(a) A.\n\n(1) The rule reads: “Sample\n\n(2) quoted item.”\n\n"
        "(2) Real second.\n\n(b) B."
    )

    # The quoted "(2)" may be text; read as text it needs no printed defect.
    _true_or_refused(body, "a/1", "(1) The rule reads: “Sample\n\n(2) quoted item.”")
    _true_or_refused(body, "a/2", "(2) Real second.")


def test_block_after_a_reference_lead_in_is_uncertain():
    body = "(a) First. See paragraph\n\n(b) Second."

    for path in ("a", "b"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)


# --------------------------------------------------------------------------- #
# Review round 2 inputs                                                         #
# --------------------------------------------------------------------------- #


def test_omitted_designation_reading_is_always_enumerated():
    body = "\n\n".join(
        [f"({c}) Paragraph {c}." for c in "abcdefgh"]
        + ["First numbered child; designation omitted.", "(i) Its first Roman child."]
    )

    for path in ("h", "i"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)
    _true_or_refused(body, "g", "(g) Paragraph g.")


def test_quotation_stays_open_across_blocks():
    body = (
        "(a) The required amendment reads: “\n\nIntroductory quoted text.\n\n"
        "(b) This paragraph belongs to the quotation.”\n\n(b) Actual second."
    )

    _true_or_refused_endswith(
        body, "a", "(b) This paragraph belongs to the quotation.”"
    )
    _true_or_refused(body, "b", "(b) Actual second.")


def test_cross_reference_wrapped_after_a_conjunction_stays_text():
    body = (
        "(a) First.\n\n(b) Paragraphs (a) and\n\n(c) apply here.\n\n"
        "(c) Actual third.\n\n(d) Fourth."
    )

    _true_or_refused(body, "b", "(b) Paragraphs (a) and\n\n(c) apply here.")
    _true_or_refused(body, "c", "(c) Actual third.")


def test_designation_after_an_unfinished_sentence_needs_structural_proof():
    # "(c) Third." follows a block with no sentence end; read as text, the
    # section is still complete, so both readings stand and (b) is refused.
    body = "(a) First.\n\n(b) Second, see www.example.gov\n\n(c) Third."

    for path in ("b", "c"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)
    # Read as text, "(2)" would leave "(3)" without a preceding "(2)", so no
    # text reading is complete and the designation is proven by structure.
    proven = (
        "(a) First.\n\n(1) One, see www.example.gov\n\n(2) Two.\n\n(3) Three.\n\n(b) B."
    )
    assert _slice(proven, "a/2") == "(2) Two."


def test_single_designated_block_with_flush_text_is_refused():
    body = "(a)(1) First child.\n\nFlush text belonging to (a)."

    for path in ("a/1", "a"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)


def test_note_like_text_inside_a_quotation_is_not_cut():
    body = (
        "(a) First.\n\n(b) The required notice reads: “Heading.\n\n"
        "Editorial Note: Sample notice.”\n\n(c) Real third."
    )

    _true_or_refused_endswith(body, "b", "Editorial Note: Sample notice.”")
    _true_or_refused(body, "c", "(c) Real third.")


def test_note_before_a_later_paragraph_is_not_cut():
    body = "(a) First.\n\nEditorial Note: not trailing.\n\n(b) Second."

    assert _slice(body, "b") == "(b) Second."
    assert cfr_section_note_start(body) is None


def test_old_walk_span_must_pass_the_block_rules(monkeypatch):
    # The older walk reads an inline "(2)" here; the block rules refuse it.
    body = "(a) Alpha.\n\n(c) Charlie (1) one. (2) two.\n\nEditorial Note: x."
    monkeypatch.setattr(
        corpus_resolver,
        "_OLD_WALK_CONFIRMED_CFR_SECTION_SHA256",
        frozenset({_sha(body)}),
    )

    with pytest.raises(CorpusSourceSliceError, match="older-walk span"):
        _slice(body, "c")


def test_designation_after_a_reference_word_is_suspect_even_when_proven():
    # Read as text, "(2)" would leave "(3)" unexplained, so the structure
    # proves it; but "See paragraph" may continue into it, so (1) is refused.
    body = (
        "(a) First.\n\n(1) One. See paragraph\n\n(2) Second item.\n\n"
        "(3) Third.\n\n(b) B."
    )

    with pytest.raises(CorpusSourceSliceError, match="may be quoted"):
        _slice(body, "a/1")
    assert _slice(body, "a/3") == "(3) Third."


# --------------------------------------------------------------------------- #
# Review round 3 inputs: refusal or the true span                               #
# --------------------------------------------------------------------------- #

ROUND_3 = [
    (
        "(a) The eligibility code\n\n(1) means eligible.\n\nFirst numbered "
        "requirement; designation omitted.\n\n(2) Second numbered requirement."
        "\n\n(b) Next.",
        {"a/1": "First numbered requirement; designation omitted.", "a/2": None},
    ),
    (
        "(a)(1)(i)(A) Upper paragraph.\n\nFirst italic numbered child; "
        "designation omitted.\n\n(2) Second italic numbered child.\n\n(b) Next.",
        {"a/2": None, "a/1": None},
    ),
    (
        "(a) Parent.\n\nFirst child heading—(i) Roman heading—(A) Upper heading."
        "\n\n(1) Italic child.\n\n(b) Next.",
        {"a/1": None, "a": None},
    ),
    (
        "(a) First.\n\n(b) Paragraphs (a),\n\n(c) of this section apply here."
        "\n\n(c) Actual third.\n\n(d) Fourth.",
        {"b": "(b) Paragraphs (a),\n\n(c) of this section apply here."},
    ),
    (
        "(a) The table following the list applies to all of paragraph (a).\n\n"
        "(1) First requirement.\n\n(2) Second requirement.\n\nCategory | Amount\n"
        "A | 5\n\n(b) Other rules.",
        {"a/2": "(2) Second requirement."},
    ),
    (
        "(a) First.\n\n(b) The notice must end with the following text:\n\n"
        "Authority: This agency may collect data.",
        {
            "b": "(b) The notice must end with the following text:\n\n"
            "Authority: This agency may collect data."
        },
    ),
]


@pytest.mark.parametrize(("body", "paths"), ROUND_3)
def test_round_3_inputs_refuse_or_give_the_true_span(body, paths):
    for path, truth in paths.items():
        if truth is None:
            with pytest.raises(CorpusSourceSliceError):
                _slice(body, path)
        else:
            _true_or_refused(body, path, truth)


def test_trailing_note_introduced_by_a_colon_is_not_cut():
    body = (
        "(a) First.\n\n(b) The notice must end with the following text:\n\n"
        "Authority: This agency may collect data."
    )

    assert cfr_section_note_start(body) is None


def test_designation_inside_a_quotation_is_never_a_paragraph():
    body = "(a) The amendment reads as follows: “Text.\n\n(1) Quoted item.”\n\n(b) B."

    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a/1")
    _true_or_refused(
        body, "a", "(a) The amendment reads as follows: “Text.\n\n(1) Quoted item.”"
    )


# --------------------------------------------------------------------------- #
# Review round 4 inputs: refusal or the true span                               #
# --------------------------------------------------------------------------- #

ROUND_4 = [
    (
        "(a)(1) First numbered child.\n\n(2)(i)(A)(1)(i) First italic Roman.\n\n"
        "Second italic numbered child; designation omitted.\n\n(i) Its Roman "
        "child.\n\n(3) Third italic numbered child.\n\n(b) Next.",
        {"a/3": None, "a/2": None},
    ),
    (
        "(a) Heading— (1)(i)(A) Upper.\n\n(1) Italic first.\n\n(2) Italic second."
        "\n\n(b) Next.",
        {
            "a/1": "(1)(i)(A) Upper.\n\n(1) Italic first.\n\n(2) Italic second.",
            "a/2": None,
        },
    ),
    (
        "(a)  (1)(i)(A) Upper.\n\n(1) Italic first.\n\n(2) Italic second.\n\n(b) Next.",
        {
            "a/1": "(1)(i)(A) Upper.\n\n(1) Italic first.\n\n(2) Italic second.",
            "a/2": None,
        },
    ),
    (
        "(a) First.\n\n(b) The notice must end with the following text—\n\n"
        "Authority: This agency may collect data.",
        {
            "b": "(b) The notice must end with the following text—\n\n"
            "Authority: This agency may collect data."
        },
    ),
    (
        "(a) First.\n\n(b) The notice must end with the following text.\n\n"
        "Authority: This agency may collect data.",
        {
            "b": "(b) The notice must end with the following text.\n\n"
            "Authority: This agency may collect data."
        },
    ),
    (
        "(a) Requirements.\n\n(1) First requirement.\n\nEditorial Note: The "
        "following publication instructions apply.\n\n(2) Remove the obsolete "
        "appendix.",
        {"a": None, "a/2": None},
    ),
    (
        "(a) Replace the notice with ‘Applicants must apply.\n\n(b) The agency "
        "must answer.’\n\n(b) Actual second paragraph.\n\n(c) Actual third "
        "paragraph.",
        {
            "b": "(b) Actual second paragraph.",
            "a": "(a) Replace the notice with ‘Applicants must apply.\n\n(b) The "
            "agency must answer.’",
        },
    ),
    (
        "(a) Replace the notice with 'Applicants must apply.\n\n(b) The agency "
        "must answer.'\n\n(b) Actual second paragraph.\n\n(c) Actual third "
        "paragraph.",
        {
            "b": "(b) Actual second paragraph.",
            "a": "(a) Replace the notice with 'Applicants must apply.\n\n(b) The "
            "agency must answer.'",
        },
    ),
    (
        "(a) First.\n\n(b) PARAGRAPHS (a),\n\n(c) OF THIS SECTION APPLY HERE.\n\n"
        "(c) Actual third.\n\n(d) Fourth.",
        {"b": "(b) PARAGRAPHS (a),\n\n(c) OF THIS SECTION APPLY HERE."},
    ),
]


@pytest.mark.parametrize(("body", "paths"), ROUND_4)
def test_round_4_inputs_refuse_or_give_the_true_span(body, paths):
    for path, truth in paths.items():
        if truth is None:
            with pytest.raises(CorpusSourceSliceError):
                _slice(body, path)
        else:
            _true_or_refused(body, path, truth)


def test_unlabeled_block_leaves_the_whole_top_level_paragraph_unproven():
    body = "(a) A.\n\n(1) One.\n\n(i) Deep.\n\nUnlabeled.\n\n(2) Two.\n\n(b) B."

    for path in ("a", "a/1", "a/1/i", "a/2"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)
    assert _slice(body, "b") == "(b) B."


def test_trailing_note_after_a_lead_in_is_not_cut():
    for ending in ("text—", "text:", "the following text."):
        body = f"(a) A.\n\n(b) It ends with {ending}\n\nAuthority: 7 U.S.C. 2011."
        assert cfr_section_note_start(body) is None
    plain = "(a) A.\n\n(b) B.\n\nAuthority: 7 U.S.C. 2011."
    assert cfr_section_note_start(plain) is not None
    with pytest.raises(CorpusSourceSliceError, match=NOTE_END):
        _slice(plain, "b")


def test_apostrophes_do_not_open_quotations():
    body = "(a) The household's members' income.\n\n(b) The State's rule.\n\n(c) C."

    assert _slice(body, "b") == "(b) The State's rule."


def test_quotation_across_blocks_inside_a_top_level_paragraph():
    # The quoted "(2)" is text. Its own designation is unproven and the whole
    # top-level paragraph that holds the open quotation is not in the strict
    # form, so both are refused.
    body = "(a) A.\n\n(1) The rule reads “X.\n\n(2) Y.”\n\n(b) B."

    for path in ("a/1", "a"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)
    assert _slice(body, "b") == "(b) B."


def test_quoted_designation_never_opens_a_top_level_paragraph():
    body = "(a) Replace with ‘X.\n\n(b) Y.’\n\n(c) Z."

    for path in ("a", "b"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)
    _true_or_refused(body, "c", "(c) Z.")


# --------------------------------------------------------------------------- #
# Review round 5: each input returned a wrong span; each must now return the
# true span or refuse, and so must its siblings.
# --------------------------------------------------------------------------- #

ROUND_5_DEFECTS = (
    "(a)(1)(i)(A) First upper.\n\n(B) Second upper.\n\n"
    "(2) Second italic numbered paragraph (first absent).\n\n"
    "(i) Repeated Roman paragraph.\n\n(A) Its first upper child."
)


@pytest.mark.parametrize(
    "body",
    [
        ROUND_5_DEFECTS,
        # Three defects: one more repeat.
        ROUND_5_DEFECTS.replace(
            "(i) Repeated Roman paragraph.",
            "(i) Repeated Roman paragraph.\n\n(i) Repeated again.",
        ),
    ],
)
def test_round_5_a_reading_that_needs_more_defects_still_counts(body):
    # The true reading (an italic "(2)" with its first sibling absent, then a
    # repeated "(i)") needs two printed defects; the wrong one needs none.
    _true_or_refused(
        body,
        "a/1/i/B",
        "(B) Second upper.\n\n(2) Second italic numbered paragraph (first absent).",
    )
    for path in ("a/1/i/B", "a/2", "a/1"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)


@pytest.mark.parametrize(
    ("opening", "closing"),
    [
        ("‘The workers’ rights are protected.", "’"),  # review input
        ("'(a) Applicants must apply.", "'"),  # review input
        ("'The workers' rights are protected.", "'"),
        ('"Use a 5" pipe. Then', '"'),
        ("„Applicants must apply.", "“"),
        ("«Applicants must apply.", "»"),
        ("»Applicants must apply.", "«"),
        ("‘Use x′ here.", "’"),
        ("“Applicants must apply.", '"'),
        ("’Applicants must apply.", "’"),
        ("“[Applicants must apply.", "]”"),
    ],
)
def test_round_5_every_quotation_ambiguity_is_quoted_text(opening, closing):
    quoted = (
        f"(a) The prescribed notice reads: {opening}\n\n(b) They may appeal.{closing}"
    )
    body = quoted + "\n\n(b) Actual paragraph."

    _true_or_refused(body, "a", quoted)
    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a")


def test_round_5_a_plural_possessive_outside_a_quotation_costs_nothing():
    body = "(a) The workers’ rights.\n\n(b) The members' rights.\n\n(c) C."

    assert _slice(body, "a") == "(a) The workers’ rights."
    assert _slice(body, "b") == "(b) The members' rights."


@pytest.mark.parametrize(
    "heading",
    [
        "What must I report? ",  # review input
        "Report it! ",
        "Reports; ",
        "Reports – ",
        "Reports -- ",
        "“Reports.” ",
        "Reports (general) ",
        "Reports.",
        "Reports:",
        "Reports… ",
    ],
)
def test_round_5_any_run_in_heading_end_offers_a_run_in(heading):
    body = f"(a) {heading}(1)(i)(A) Income.\n\n(1) Wages.\n\n(2) Benefits.\n\n(b) Next."

    _true_or_refused(body, "a/1", "(1)(i)(A) Income.\n\n(1) Wages.\n\n(2) Benefits.")
    # "/a/2" does not exist in the printed hierarchy.
    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a/2")
    assert _slice(body, "b") == "(b) Next."


@pytest.mark.parametrize(
    ("lead", "wrap"),
    [
        (":", " and (c) of this section."),  # review input
        (";", " and (c) of this section."),
        (".", " and (c) of this section."),
        ("?", " and (c) of this section."),
        ("—", " and (c) of this section."),
        (":", " through (d) of this section."),
        (":", ", (c), and (d)."),
        (":", "–(d) of this section."),
        (":", " — (d) of this section."),
        (":", " And (c) of this section."),
        (":", " Of this section."),
        (":", " OF THIS SECTION."),
    ],
)
def test_round_5_a_cross_reference_wrap_is_suspect_after_any_lead_in(lead, wrap):
    head = f"(a) The applicable paragraphs are{lead}\n\n(b){wrap}"
    body = head + "\n\n(b) Actual next paragraph.\n\n(c) Actual third paragraph."

    _true_or_refused(body, "a", head)
    with pytest.raises(CorpusSourceSliceError):
        _slice(body, "a")


def test_round_5_a_sentence_case_heading_after_a_colon_stays_a_paragraph():
    body = "(a) The rules are:\n\n(1) In general. Text.\n\n(2) Other.\n\n(b) B."

    assert _slice(body, "a/1") == "(1) In general. Text."


@pytest.mark.parametrize(
    ("lead", "note"),
    [
        ("The notice must reproduce the text below.", "Authority: X."),  # review
        ("The notice must reproduce the text that follows.", "Authority: X."),
        ("The notice must reproduce this statement.", "Editorial Note: X."),
        ("The notice reads as shown.", "Effective Date Note: X."),
        (
            "The notice must end with the statement below.",
            "For Federal Register citations affecting § 273.1, see the List.",
        ),
    ],
)
def test_round_5_no_wording_proves_a_trailing_note(lead, note):
    body = f"(a) First.\n\n(b)(1) One.\n\n(2) {lead}\n\n{note}"

    for path, truth in (
        ("b", f"(b)(1) One.\n\n(2) {lead}\n\n{note}"),
        ("b/2", f"(2) {lead}\n\n{note}"),
    ):
        _true_or_refused(body, path, truth)
        with pytest.raises(CorpusSourceSliceError, match=NOTE_END):
            _slice(body, path)
    assert _slice(body, "b/1") == "(1) One."
    assert _slice(body, "a") == "(a) First."


@pytest.mark.parametrize("mark", ["?", "!"])
def test_round_5_an_inline_designation_after_any_sentence_end_is_a_sibling(mark):
    body = f"(a) First.\n\n(1) Is it one{mark} (2) Two.\n\n(b) Second."

    with pytest.raises(CorpusSourceSliceError, match="end is not proven"):
        _slice(body, "a/1")
    assert _slice(body, "b") == "(b) Second."


def test_round_5_an_inch_mark_does_not_close_a_quotation():
    body = '(a) The notice reads: "Use a 5" pipe.\n\n(1) Then call."\n\n(b) Next.'

    for path in ("a", "a/1"):
        with pytest.raises(CorpusSourceSliceError):
            _slice(body, path)
    assert _slice(body, "b") == "(b) Next."


# --------------------------------------------------------------------------- #
# Known limits (owner override 2026-12-06): review round 6 found six classes
# of constructed bodies for which the slicer can return a wrong span.  The
# owner accepted them for this PR.  Each test is a strict expected failure:
# it fails while the limit exists and flips once a fix lands.
# --------------------------------------------------------------------------- #


def _known_limit(reason: str):
    return pytest.mark.xfail(
        strict=True, reason=f"Known limit, owner override 2026-12-06: {reason}"
    )


def _refused(body: str, path: str) -> bool:
    try:
        _slice(body, path)
    except CorpusSourceSliceError:
        return True
    return False


@_known_limit("a parenthetical heading hides printed run-in ancestors")
def test_known_limit_parenthetical_heading_hides_run_in():
    body = (
        "(a) Required reports (annual)(1)(i)(A) Income.\n\n(1) Wages.\n\n"
        "(2) Benefits.\n\n(b) Next."
    )

    _true_or_refused(body, "a/1", "(1)(i)(A) Income.\n\n(1) Wages.\n\n(2) Benefits.")
    assert _refused(body, "a/2")


@_known_limit("a run-in that begins at the third child is not read")
def test_known_limit_run_in_at_the_third_child():
    body = (
        "(a) Requirements. (3)(i)(A) Upper paragraph.\n\n"
        "(1) First italic paragraph.\n\n(2) Second italic paragraph.\n\n(b) Next."
    )

    assert _refused(body, "a/1")
    assert _refused(body, "a/2")


@_known_limit("a nested quotation loses the still-open outer quotation")
def test_known_limit_nested_quotation_closes_the_outer_one():
    body = (
        "(a) The prescribed statement is: “The official said, ‘The term "
        "“eligible” includes you.’\n\n(1) You may appeal.”\n\n"
        "(b) Actual second paragraph."
    )

    assert _refused(body, "a/1")


@_known_limit("a curly measurement mark (12”, 5’) closes a quotation")
def test_known_limit_curly_measurement_mark_closes_a_quotation():
    body = (
        "(a) The notice reads: “The sign must be 12” high.\n\n"
        "(1) The sign must be displayed.”\n\n(b) Actual paragraph."
    )

    assert _refused(body, "a/1")


@_known_limit("a wrapped cross-reference after a colon (above, below, hereof)")
def test_known_limit_other_cross_reference_wrap_after_a_colon():
    head = (
        "(a) Among the paragraphs discussed above:\n\n"
        "(b) applies to applications received before January 1."
    )
    body = head + "\n\n(b) Actual second paragraph.\n\n(c) Third paragraph."

    _true_or_refused(body, "a", head)


@_known_limit("a table whose first row has one cell reads as a paragraph")
def test_known_limit_table_with_a_one_cell_first_row():
    body = (
        "(a) The following table applies:\n\n(1) Fruit categories.\n"
        "(2) Apples | permitted.\n(3) Pears | forbidden.\n\n(b) Other rules."
    )

    assert _refused(body, "a/1")
