"""A manual section gets the text of the sections above it.

A manual that is cut at its printed sections keeps the words before the first
subsection in the row of the section only, and those words can limit every
subsection. These tests pin what counts as a section above, that a table of
contents does not, that nothing is cut silently, and that the encoder and the
reviewer read the same text.
"""

import json

import pytest

from axiom_encode import cli
from axiom_encode.corpus_resolver import iter_active_local_corpus_rows
from axiom_encode.harness import evals
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.pre_encode_gate import GateSource, evaluate_pre_encode_gate
from axiom_encode.harness.validator_pipeline import (
    find_ungrounded_numeric_issues_scoped,
)
from tests.test_surrounding_context import _given, _module, _reasons, _release, _run

MANUAL = ("us-wv", "manual", "2026-01-01-manual")
DOCUMENT = "us-wv/manual/bfa/income-manual"
CHAPTER = f"{DOCUMENT}/chapter-4"
URL = "https://example.org/manual.pdf"
LIMIT = "This provision applies only to migrant or seasonal farm worker AGs."
UNIT_TEXT = "Count only the income received before the date of application."
UNIT = f"{CHAPTER}/4.4.4.C.3"


def _row(path: str, body: str, heading: str = "", **fields) -> dict:
    return {
        "citation_path": path,
        "body": body,
        "heading": heading,
        "source_url": URL,
        **fields,
    }


def _rows(*extra: dict, limit: str = LIMIT, **parent) -> list[dict]:
    return [
        _row(DOCUMENT, ""),
        _row(f"{CHAPTER}/4.4", "Income rules for SNAP.", "4.4 SNAP INCOME"),
        _row(
            f"{CHAPTER}/4.4.4.C",
            limit,
            **{"heading": "4.4.4.C Destitute AGs", **parent},
        ),
        _row(UNIT, UNIT_TEXT, "Income before application"),
        *extra,
    ]


def _context(tmp_path, rows, path=UNIT):
    return sc.surrounding_context(path, _release(tmp_path, rows, MANUAL))


# -- which text is given ------------------------------------------------------


def test_the_sections_above_by_printed_number_are_given_outermost_first(tmp_path):
    context = _context(tmp_path, _rows())
    assert list(_given(context).items()) == [
        (f"{CHAPTER}/4.4", ("Income rules for SNAP.",)),
        (f"{CHAPTER}/4.4.4.C", (LIMIT,)),
    ]
    assert context.parent_sections
    assert f"--- {CHAPTER}/4.4.4.C ---\n[heading: 4.4.4.C Destitute AGs]\n{LIMIT}" in (
        context.text
    )


def test_a_lettered_item_gets_the_words_before_its_list(tmp_path):
    section = f"{DOCUMENT}/part-x/a/5"
    lead = "Medical expenses over $35 a month are allowed as follows:"
    rows = [
        _row(section, lead, "5. Medical Expenses"),
        _row(f"{section}/a", "Hospital care.", metadata={"section_lead_in": lead}),
        _row(f"{section}/b", "Dental care.", metadata={"section_lead_in": lead}),
    ]
    assert _given(_context(tmp_path, rows, f"{section}/b")) == {section: (lead,)}


def test_a_number_can_start_with_one_letter(tmp_path):
    folder = f"{DOCUMENT}/chapter-5"
    rows = [_row(f"{folder}/C.4", LIMIT), _row(f"{folder}/C.4.1", UNIT_TEXT)]
    context = _context(tmp_path, rows, f"{folder}/C.4.1")
    assert _given(context) == {f"{folder}/C.4": (LIMIT,)}


def test_a_last_step_can_end_in_a_letter_of_its_own(tmp_path):
    folder = f"{DOCUMENT}/chapter-400"
    rows = [
        _row(f"{folder}/400.12", "Deeming budgets."),
        _row(f"{folder}/400.12.04", LIMIT),
        _row(f"{folder}/400.12.04A", UNIT_TEXT),
        _row(f"{folder}/400.12.04B", "Another rule."),
    ]
    context = _context(tmp_path, rows, f"{folder}/400.12.04A")
    assert list(_given(context)) == [f"{folder}/400.12", f"{folder}/400.12.04"]


def test_a_heading_that_the_parent_text_prints_is_not_given_twice(tmp_path):
    context = _context(tmp_path, _rows(limit=f"4.4.4.C Destitute AGs\n{LIMIT}"))
    assert context.text.count("Destitute AGs") == 1


def test_a_parent_without_a_word_is_not_given(tmp_path):
    context = _context(tmp_path, _rows(limit="* * *", heading="Destitute AGs"))
    assert list(_given(context)) == [f"{CHAPTER}/4.4"]


def test_a_section_that_has_only_a_heading_gives_its_heading(tmp_path):
    heading = "4.4 SUPPLEMENTAL NUTRITION ASSISTANCE PROGRAM (SNAP)"
    unit = f"{CHAPTER}/4.4.1.B"
    rows = [
        _row(DOCUMENT, "", "Income Maintenance Manual"),
        _row(CHAPTER, "", "Income Maintenance Manual, Chapter 4: Income"),
        _row(f"{CHAPTER}/4.4", "", heading),
        _row(unit, UNIT_TEXT, "4.4.1.B Exclusions"),
    ]
    context = _context(tmp_path, rows, unit)
    # Not the titles of the manual and the chapter, and not the unit's own
    # heading, which has its place in the metadata file.
    assert context.text == f"--- {CHAPTER}/4.4 ---\n[heading: {heading}]\n\n"
    assert "cannot be quoted" in " ".join(sc.encoder_guidance(context).split())
    review = evals.generalist_review_source(UNIT_TEXT, surrounding_context=context)
    assert heading in review.context_after
    # The heading is no text of the row, so it is not recorded as one.
    assert context.manifest_payload()["ancestors"] == [
        {"corpus_citation_path": f"{CHAPTER}/4.4", "own_text": []}
    ]


@pytest.mark.parametrize(
    ("segment", "heading"),
    [
        ("4.4", "SNAP INCOME"),
        ("4.4", "4.4"),
        ("4.4", "4.40 SNAP INCOME"),
        ("4.4", "4.4 (RESERVED)"),
        ("4", "Section 4"),
        ("4", "4 Page 4"),
        ("part-x", "Part X of the manual"),
    ],
)
def test_a_heading_that_is_not_shown_to_be_printed_is_not_given(
    tmp_path, segment, heading
):
    above = f"{DOCUMENT}/{segment}"
    rows = [_row(above, "", heading), _row(f"{above}/b", UNIT_TEXT)]
    assert not _context(tmp_path / "only", rows, f"{above}/b")
    rows[0] = _row(above, LIMIT, heading)
    context = _context(tmp_path / "text", rows, f"{above}/b")
    assert _given(context) == {above: (LIMIT,)}
    assert "[heading:" not in context.text


@pytest.mark.parametrize(
    "path",
    [
        # 4.40 does not stand below 4.4, nor does the same number of another
        # chapter; a name with a dot that is no number has no number above it.
        f"{CHAPTER}/4.40.1",
        f"{DOCUMENT}/chapter-5/4.4.1",
        f"{CHAPTER}/form-4.4.a",
        f"{CHAPTER}/Form.a",
    ],
)
def test_a_section_below_no_section_with_text_gets_nothing(tmp_path, path):
    named = (_row(f"{CHAPTER}/{name}", LIMIT) for name in ("form-4.4", "Form"))
    rows = _rows(*named, _row(path, "Another rule."))
    assert not _context(tmp_path, rows, path)


@pytest.mark.parametrize(
    "parent",
    [
        # Known bad: the contents page of the Arizona manual stands above every
        # section by path, and it is a document of its own.
        {"source_url": "https://example.org/contents.html"},
        {"source_url": None},
        {"source_path": "sources/us-wv/manual/other.pdf"},
        {"metadata": {"unit_kind": "contents"}},
    ],
)
def test_a_row_that_is_no_section_of_the_same_document_is_not_given(tmp_path, parent):
    context = _context(tmp_path, _rows(**parent))
    assert list(_given(context)) == [f"{CHAPTER}/4.4"]
    assert not context.unproven


def test_rows_without_a_url_are_not_the_same_document(tmp_path):
    rows = [{**row, "source_url": None} for row in _rows()]
    assert not _context(tmp_path, rows)


def test_a_parent_that_prints_a_section_below_it_is_reported(tmp_path):
    rows = _rows(limit=f"{LIMIT}\n\n{UNIT_TEXT}")
    context = _context(tmp_path, rows)
    assert list(_given(context)) == [f"{CHAPTER}/4.4"]
    assert _reasons(context) == {f"{CHAPTER}/4.4.4.C": sc.CHILD_TEXT_PRINTED}


def test_a_parent_that_prints_a_section_beside_the_unit_is_reported_too(tmp_path):
    beside = "Count the income of the month after the application in full."
    rows = _rows(_row(f"{CHAPTER}/4.4.4.C.4", beside), limit=f"{LIMIT}\n\n{beside}")
    context = _context(tmp_path, rows)
    assert _reasons(context) == {f"{CHAPTER}/4.4.4.C": sc.CHILD_TEXT_PRINTED}


@pytest.mark.parametrize("name", ["page-7", "block-2"])
def test_a_page_and_a_block_have_no_parent_section(tmp_path, name):
    path = f"{DOCUMENT}/{name}"
    rows = [_row(DOCUMENT, LIMIT), _row(path, UNIT_TEXT)]
    release = _release(tmp_path, rows, MANUAL)
    assert not sc.surrounding_context(path, release)
    # The readers' packets ask this function without the choice before it.
    stored = {
        row.row.citation_path: row
        for row in iter_active_local_corpus_rows(release, include_bodyless=True)
    }
    assert set(stored) == {DOCUMENT, path}
    assert not sc.parent_sections(path, stored)


@pytest.mark.parametrize("document_class", ["policy", "guidance"])
def test_only_manuals_have_parent_sections(tmp_path, document_class):
    rows = [
        {**row, "citation_path": row["citation_path"].replace("manual", document_class)}
        for row in _rows()
    ]
    scope = (MANUAL[0], document_class, MANUAL[2])
    release = _release(tmp_path, rows, scope)
    path = UNIT.replace("manual", document_class)
    assert not sc.surrounding_context(path, release)


# -- the size bound -----------------------------------------------------------


def test_parents_at_the_limit_are_given_and_one_character_more_is_not(tmp_path):
    other = len("Income rules for SNAP.")
    fits = "a" * (sc.PARENT_SECTION_TEXT_LIMIT - other)
    context = _context(tmp_path / "fits", _rows(limit=fits))
    assert context.incomplete is None
    assert len(context.ancestors) == 2

    over = _context(tmp_path / "over", _rows(limit=fits + "b"))
    # Neither parent is given, also not the short one: a part looks like all.
    assert over.text == ""
    assert over.manifest_payload() == {
        "context_incomplete": {
            "page": f"{CHAPTER}/4.4.4.C",
            "characters": sc.PARENT_SECTION_TEXT_LIMIT + 1,
            "limit": sc.PARENT_SECTION_TEXT_LIMIT,
        }
    }


def test_parents_that_are_too_long_stop_the_encode_and_are_named(tmp_path):
    long = "a" * sc.PARENT_SECTION_TEXT_LIMIT
    release = _release(tmp_path, _rows(limit=long), MANUAL)
    context = sc.surrounding_context(UNIT, release)
    gate = evaluate_pre_encode_gate(
        GateSource.from_source_unit(evals.resolve_corpus_source_unit(UNIT, release)),
        mode="enforce",
        incomplete_context=context.incomplete,
    )
    assert gate.blocked
    [finding] = gate.findings
    assert finding.check == "context_incomplete"
    assert "the sections above this unit have 12022 characters" in finding.reason
    review = evals.generalist_review_source(UNIT_TEXT, surrounding_context=context)
    for text in (sc.encoder_guidance(context), review.context_after):
        assert "Surrounding context: NOT SHOWN" in text
        assert "parent sections" in text
        assert "page" not in text
        assert long[:50] not in text


def test_the_stop_names_a_parent_with_text(tmp_path):
    long = "a" * (sc.PARENT_SECTION_TEXT_LIMIT + 1)
    unit = f"{UNIT}.a"
    rows = [
        _row(f"{CHAPTER}/4.4.4.C", long, "4.4.4.C Destitute AGs"),
        _row(UNIT, "", "4.4.4.C.3 Income before application"),
        _row(unit, UNIT_TEXT, "Exclusions"),
    ]
    context = _context(tmp_path, rows, unit)
    assert context.incomplete.page == f"{CHAPTER}/4.4.4.C"


# -- the encoder and the reviewer ---------------------------------------------


def test_the_encoder_gets_the_parent_text_apart_from_the_source(tmp_path, monkeypatch):
    release = _release(tmp_path, _rows(), MANUAL)
    workspace, prompt, _result = _run(
        tmp_path, release, UNIT, monkeypatch, jurisdiction="us-wv"
    )
    assert LIMIT in prompt
    assert "the own text of the manual sections above this unit" in prompt
    assert (workspace.root / "source.txt").read_text() == UNIT_TEXT
    manifest = json.loads((workspace.root / "context-manifest.json").read_text())
    assert manifest["surrounding_context"]["ancestors"][-1] == {
        "corpus_citation_path": f"{CHAPTER}/4.4.4.C",
        "own_text": [LIMIT],
    }


def test_the_reviewer_reads_the_same_text_and_does_not_call_it_invented(tmp_path):
    release = _release(tmp_path, _rows(), MANUAL)
    unit = evals.resolve_corpus_source_unit(UNIT, release)
    context = cli._review_surrounding_context(unit.source_attestation, release)
    assert context == sc.surrounding_context(UNIT, release)
    review = evals.generalist_review_source(UNIT_TEXT, surrounding_context=context)
    assert review.text == UNIT_TEXT
    assert LIMIT in review.context_after
    assert "is in the source, not invented" in review.context_after
    assert "contradicts the ancestor text" not in review.context_after


def test_a_parent_heading_blocks_only_when_it_states_a_scope(tmp_path):
    context = _context(tmp_path, _rows())
    encoder = " ".join(sc.encoder_guidance(context).split())
    assert "Most headings name only a subject" in encoder
    assert "Make no input that says which program a case is in" in encoder
    review = sc.reviewer_guidance(context)
    [rule] = [x for x in review.splitlines() if x.startswith("- The heading of a pa")]
    # The rule for the unit's own heading, word for word, and one concrete case.
    assert sc._SCOPE_OR_SUBJECT in rule
    assert "one concrete case outside it" in rule
    assert "is a stage only when the shown text or a shown heading" in rule
    # A program, from the text or from a heading, needs its name only.
    [text_rule] = [x for x in review.splitlines() if x.startswith("- BLOCKING: a par")]
    assert "in a rule name or a label carries a program scope" in text_rule
    assert "do not ask for an input that says which program a case is in" in text_rule


# -- numbers that only the parent states --------------------------------------

LEAD_INS = [
    ("Expenses of more than $35 a month are allowed:", "35"),
    ("The cost above 50 percent of income is allowed:", "0.5"),
    ("The agency must act within 10 days of a report:", "10"),
    ("A plan covers up to 12 months of expenses:", "12"),
]


@pytest.mark.parametrize(
    ("section", "unit"),
    [
        (f"{DOCUMENT}/part-x/a/5", f"{DOCUMENT}/part-x/a/5/b"),
        (f"{CHAPTER}/4.4.4.C", UNIT),
        ("us-ms/manual/dom/400.12.04", "us-ms/manual/dom/400.12.04A"),
    ],
)
@pytest.mark.parametrize(("lead", "number"), LEAD_INS)
def test_a_parent_number_stands_only_on_a_quote_of_the_parent(
    lead, number, section, unit
):

    def issues(*atoms):
        module = _module(*atoms).replace(
            f"corpus_citation_path: {'us/regulation/7/900/9/c/9'}\nrules",
            f"corpus_citation_path: {unit}\nrules",
        )
        module = module.replace("formula: moneys_withheld", f"formula: cost > {number}")
        return find_ungrounded_numeric_issues_scoped(
            module,
            module_source_text=UNIT_TEXT,
            module_citation_path=unit,
            proof_source_texts={unit: UNIT_TEXT, section: lead},
        )

    own = (unit, UNIT_TEXT)
    assert issues(own, (section, lead)) == []
    # Without a quote: no atom, the parent's words under the unit's path, or an
    # atom that names the parent only.
    for atoms in ((own,), (own, (unit, lead)), ((section, None),)):
        [issue] = issues(*atoms)
        assert issue.startswith("Ungrounded generated numeric literal")
