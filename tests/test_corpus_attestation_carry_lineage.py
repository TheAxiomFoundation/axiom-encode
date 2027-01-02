"""Which rows stand near a text that the corpus attestation carry compares.

A row stands above another by the steps of its path, by its number (a flat
list) or because the lower row names it as its parent. A changed row above
or below a text refuses, and so does another source document of such a row. All
texts are made up.
"""

from __future__ import annotations

import dataclasses

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import CarryStatus, SuccessorRefusal
from tests.test_corpus_attestation_carry import _real_attestation, _write_rows
from tests.test_corpus_attestation_carry_cited import (
    CITED,
    MANUAL,
    SECTION,
    STATUTES,
    STATUTES_NEXT,
    UNIT,
    _assert_refused,
    _classify,
    _codes,
    _file,
    _rows,
    _source,
    _statutes,
    _world,
)

RULES = ("us-co", "regulation", "2026-01-01-rules")
RULES_NEXT = ("us-co", "regulation", "2026-02-01-rules-next")
MORE = ("us-co", "regulation", "2026-01-02-more")
MORE_NEXT = ("us-co", "regulation", "2026-02-02-more-next")
LIST = "us-co/regulation/1-ccr-1"
UPPER, LOWER = f"{LIST}/4.407", f"{LIST}/4.407.3"
# A list whose rows print no number: the last part of the path is all there is.
BOOK = "us-co/regulation/3-ccr-3"
PATH_UPPER, PATH_LOWER = f"{BOOK}/4.407", f"{BOOK}/4.407.3"
PART = "us-co/regulation/2-ccr-2"
SUBPART, RULE = f"{PART}/subpart-A", f"{PART}/5"
CHAPTER = f"{PART}/chapter-1"
TITLE, PLAIN = f"{PART}/title-2", f"{PART}/2-101"


def _numbered(number: str, body: str) -> dict:
    return {"body": body, "metadata": {"section_label": number}}


def _in_book(body: str) -> dict:
    """A row that prints no number and names the whole book as its parent."""

    metadata = {"section": "a name that no one reads"}
    return {"body": body, "metadata": metadata, "parent_citation_path": BOOK}


def _texts(**changes) -> dict:
    """Two flat lists, and a rule that names the subpart above it as its parent."""

    texts = {
        f"{LIST}/4.40": _numbered("4.40", "The costs of a household."),
        UPPER: _numbered("4.407", "These costs are excluded from income:"),
        LOWER: _numbered("4.407.3", "Shelter costs of $30 a month."),
        LOWER + ".1": _numbered("4.407.3.1", "Rent costs."),
        LOWER + "/note": "Heating costs are shelter costs.",
        f"{LIST}/4.407.4": _numbered("4.407.4", "Medical costs."),
        f"{LIST}/4.4071": _numbered("4.4071", "Travel costs."),
        BOOK: {"body": None, "heading": "Rules on costs"},
        f"{BOOK}/4.40": _in_book("The costs of a household."),
        PATH_UPPER: _in_book("These costs are excluded from income:"),
        PATH_LOWER: _in_book("Shelter costs of $30 a month."),
        PATH_LOWER + ".1": _in_book("Rent costs."),
        PATH_LOWER + "/note": "Heating costs are shelter costs.",
        f"{BOOK}/4.4071": _in_book("Travel costs."),
        CHAPTER: "Costs in general.",
        SUBPART: {"body": "Costs of a business:", "parent_citation_path": CHAPTER},
        RULE: {"body": "Costs of tools.", "parent_citation_path": SUBPART},
        RULE + "/a": "The costs of a hammer.",
        f"{PART}/6": {"body": "Costs of paint.", "parent_citation_path": SUBPART},
        TITLE: "Costs of a farm:",
        PLAIN: {"body": "Costs of seed.", "parent_citation_path": TITLE + "/part-1"},
    }
    return {**texts, **changes}


def _change(path: str, change: str) -> dict:
    """The texts with one row changed, or without it."""

    texts = _texts()
    row = texts[path] if isinstance(texts[path], dict) else {"body": texts[path]}
    metadata = {**row.get("metadata", {}), "effective_date": "2027-01-01"}
    changed = {
        "a word": {**row, "body": row["body"].replace("osts", "harges")},
        "a start day": {**row, "metadata": metadata},
        "a heading": {**row, "heading": "Another heading"},
        "gone": None,
    }[change]
    assert changed != row
    texts[path] = changed
    return {path: row for path, row in texts.items() if row is not None}


def _moved(root, cited, next_texts, *, unit=UNIT, texts=None):
    """The rules move to a new set; ``unit`` cites one of their texts."""

    _write_rows(root, MANUAL, _rows(MANUAL, {UNIT: "Use the costs in the rules."}))
    _write_rows(root, RULES, _rows(RULES, _texts() if texts is None else texts))
    _write_rows(root, RULES_NEXT, _rows(RULES_NEXT, next_texts))
    old = [MANUAL, RULES]
    return _classify(
        root,
        _real_attestation(root, old, unit),
        old=old,
        new=[MANUAL, RULES_NEXT],
        cited_paths=sorted({unit, cited}),
    )


# (the cited text, the row above or below it)
NEAR = {
    "number, above": (LOWER, UPPER),
    "number, below": (UPPER, LOWER),
    "number, two steps above": (LOWER + ".1", UPPER),
    "number, above a step of the path": (LOWER + "/note", UPPER),
    "number, below by a step of the path": (UPPER, LOWER + "/note"),
    "number of the path, above": (PATH_LOWER, PATH_UPPER),
    "number of the path, below": (PATH_UPPER, PATH_LOWER),
    "number of the path, two steps above": (PATH_LOWER + ".1", PATH_UPPER),
    "number of the path, above a step": (PATH_LOWER + "/note", PATH_UPPER),
    "parent, above": (RULE, SUBPART),
    "parent, below": (SUBPART, RULE),
    "parent, above a step of the path": (RULE + "/a", SUBPART),
    "parent, below by a step of the path": (SUBPART, RULE + "/a"),
    "a step above the parent, above": (PLAIN, TITLE),
    "a step above the parent, below": (TITLE, PLAIN),
    "parent of the parent, above": (RULE, CHAPTER),
    "parent of the parent, below": (CHAPTER, RULE),
}


@pytest.mark.parametrize("change", ["a word", "a start day", "a heading", "gone"])
@pytest.mark.parametrize("place", sorted(NEAR))
def test_a_changed_row_above_or_below_a_cited_text_refuses(tmp_path, place, change):
    cited, row = NEAR[place]
    verdict = _moved(tmp_path, cited, _change(row, change))
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


@pytest.mark.parametrize("change", ["a word", "a start day", "a heading", "gone"])
@pytest.mark.parametrize(
    "place", ["number, above", "number of the path, above", "parent, above"]
)
def test_a_changed_row_above_the_units_own_text_refuses(tmp_path, place, change):
    unit, row = NEAR[place]
    verdict = _moved(tmp_path, unit, _change(row, change), unit=unit)
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


@pytest.mark.parametrize("cited", sorted({cited for cited, _row in NEAR.values()}))
def test_the_same_texts_carry(tmp_path, cited):
    verdict = _moved(tmp_path, cited, _texts())
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


BESIDE = {
    "4.40 is not above 4.407": (UPPER, f"{LIST}/4.40"),
    "4.40 is not above 4.407.3": (LOWER, f"{LIST}/4.40"),
    "4.4071 is not below 4.407": (UPPER, f"{LIST}/4.4071"),
    "4.407.4 stands beside 4.407.3": (LOWER, f"{LIST}/4.407.4"),
    "4.40 is not above 4.407, without a label": (PATH_UPPER, f"{BOOK}/4.40"),
    "4.40 is not above 4.407.3, without a label": (PATH_LOWER, f"{BOOK}/4.40"),
    "4.4071 is not below 4.407, without a label": (PATH_UPPER, f"{BOOK}/4.4071"),
    "a rule beside another of the subpart": (RULE, f"{PART}/6"),
}


@pytest.mark.parametrize("change", ["a word", "a start day", "a heading", "gone"])
@pytest.mark.parametrize("place", sorted(BESIDE))
def test_a_changed_row_that_is_not_above_or_below_carries(tmp_path, place, change):
    cited, row = BESIDE[place]
    verdict = _moved(tmp_path, cited, _change(row, change))
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def _beside_the_rules(root, more, more_next, cited):
    """The rules stay, and a second set of the same kind is replaced."""

    _write_rows(root, MANUAL, _rows(MANUAL, {UNIT: "Use the costs in the rules."}))
    texts = {path: row for path, row in _texts().items() if path not in more}
    for scope, rows in ((RULES, texts), (MORE, more), (MORE_NEXT, more_next)):
        _write_rows(root, scope, _rows(scope, {**rows, f"{PART}/{scope[2]}": "x"}))
    old = [MANUAL, RULES, MORE]
    return _classify(
        root,
        _real_attestation(root, old, UNIT),
        old=old,
        new=[MANUAL, RULES, MORE_NEXT],
        cited_paths=[UNIT, cited],
    )


def test_a_new_row_that_names_a_cited_text_as_its_parent_refuses(tmp_path):
    row = {f"{PART}/7": {"body": "More costs.", "parent_citation_path": RULE}}
    verdict = _beside_the_rules(tmp_path, {}, row, RULE)
    _assert_refused(verdict)
    near = "changed and holds rows near a reference in B: "
    assert verdict.reasons == (f"{_file(MORE_NEXT)} {near}{PART}/7",)


def test_a_replaced_file_with_the_named_parent_of_a_text_that_stays_refuses(tmp_path):
    """The lower row stays in its file, and that file alone names the parent."""

    parent = {SUBPART: _texts()[SUBPART]}
    verdict = _beside_the_rules(tmp_path, parent, parent, RULE)
    _assert_refused(verdict)
    near = "changed and holds rows near a reference in"
    assert verdict.reasons == (
        f"{_file(MORE)} {near} A: {SUBPART}",
        f"{_file(MORE_NEXT)} {near} B: {SUBPART}",
    )


def test_a_link_that_stands_in_a_third_file_counts(tmp_path):
    """The rule stays, its subpart stays elsewhere, and the chapter is replaced."""

    third = ("us-co", "regulation", "2026-01-03-third")
    texts = _texts()
    parts = {
        MANUAL: {UNIT: "Use the costs in the rules."},
        RULES: {RULE: texts[RULE]},
        third: {SUBPART: texts[SUBPART]},
        MORE: {CHAPTER: "Costs in general."},
        MORE_NEXT: {CHAPTER: "Costs in general."},
    }
    for scope, rows in parts.items():
        _write_rows(tmp_path, scope, _rows(scope, rows))
    old = [MANUAL, RULES, third, MORE]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, UNIT),
        old=old,
        new=[MANUAL, RULES, third, MORE_NEXT],
        cited_paths=[UNIT, RULE],
    )
    _assert_refused(verdict)
    near = "changed and holds rows near a reference in"
    assert verdict.reasons == (
        f"{_file(MORE)} {near} A: {CHAPTER}",
        f"{_file(MORE_NEXT)} {near} B: {CHAPTER}",
    )


# --- the links between the rows of one file --------------------------------------


def _record(path: str, **fields) -> dict:
    row = {"citation_path": path, "document_class": "regulation", "version": "v"}
    return {**row, "source_path": "sources/s.xml", **fields}


def _label(number: str) -> dict:
    return {"metadata": {"section_label": number}}


def test_only_a_row_that_no_step_shows_is_a_link():
    rows = [
        _record(UPPER, **_label("4.407"), parent_citation_path=LIST),
        _record(LOWER, **_label("4.407.3"), parent_citation_path=UPPER),
        _record(LOWER + "/a", parent_citation_path=LOWER),
        _record(RULE, parent_citation_path=SUBPART),
        _record(f"{PART}/6", parent_citation_path=None, metadata=None),
    ]
    assert carry._row_links(rows, "v") == {
        LOWER: frozenset({UPPER}),
        RULE: frozenset({SUBPART}),
    }


@pytest.mark.parametrize("first", ["the row that is read", "the other row"])
def test_the_number_is_that_of_the_row_that_the_release_reads(first):
    """A row of another set at the same path has no say in the printed number."""

    twice = [_record(UPPER, **_label("4.407")), _record(UPPER, version="other")]
    rows = twice if first == "the row that is read" else twice[::-1]
    links = carry._row_links([*rows, _record(LOWER, **_label("4.407.3"))], "v")
    assert links == {LOWER: frozenset({UPPER})}


@pytest.mark.parametrize(
    ("upper", "lower", "linked"),
    [
        ({}, {}, True),
        ({"metadata": None}, {"metadata": {"section_label": ""}}, True),
        (_label("4.407"), {}, True),
        ({}, _label("4.407.3"), True),
        (_label("Sec. 4.407"), {}, False),
        ({}, _label("4.408"), False),
        ({"source_path": "sources/t.xml"}, {}, False),
        ({"document_class": "statute"}, {"document_class": "statute"}, False),
    ],
)
def test_the_path_gives_the_number_only_when_the_row_prints_none(upper, lower, linked):
    rows = [_record(PATH_UPPER, **upper), _record(PATH_LOWER, **lower)]
    expected = {PATH_LOWER: frozenset({PATH_UPPER})} if linked else {}
    assert carry._row_links(rows, "v") == expected


@pytest.mark.parametrize(
    "last", ["r-4.407.3", "4.407.3a", "4.407.3(a)", "4.407.", "4-407.3"]
)
def test_a_last_part_with_more_than_digits_and_dots_is_no_number(last):
    above = last.rpartition(".")[0]
    rows = [_record(f"{BOOK}/{above}"), _record(f"{BOOK}/{last}")]
    assert carry._row_links(rows, "v") == {}


def test_rows_that_name_each_other_as_parent_end():
    links = {"a/1": {"a/2"}, "a/2": {"a/1"}}
    lineage = carry._Lineage(["a/1"], links)
    assert [row in lineage for row in ("a", "a/1", "a/2", "a/2/x", "a/3", None)] == [
        *[True] * 4,
        False,
        False,
    ]


def test_a_file_whose_rows_cannot_be_read_for_links_refuses(tmp_path, monkeypatch):
    view_of = carry._view_of

    def broken(local):
        def fail(path):
            raise ValueError(f"unreadable: {path}")

        return dataclasses.replace(view_of(local), row_links=fail)

    monkeypatch.setattr(carry, "_view_of", broken)
    verdict = _moved(tmp_path, LOWER, _texts())
    _assert_refused(verdict)
    assert any("its rows cannot be read: unreadable" in r for r in verdict.reasons)


# --- the source document of a row above or below -----------------------------------


def _with_second_document(scope, path) -> dict:
    row = _statutes()[path]
    row = row if isinstance(row, dict) else {"body": row}
    source = "sources/{}/{}/{}/second.txt".format(*scope)
    return _statutes(texts={path: {**row, "source_path": source}})


@pytest.mark.parametrize("bytes_", ["the same", "others", "none"])
@pytest.mark.parametrize(
    ("cited", "row"), [(RULE, SUBPART), (SUBPART, RULE)], ids=["above", "below"]
)
def test_the_source_document_of_a_row_linked_by_a_named_parent(
    tmp_path, cited, row, bytes_
):
    if bytes_ != "none":
        _source(tmp_path, RULES, "second.txt", "one document\n")
        text = "one document\n" if bytes_ == "the same" else "another document\n"
        _source(tmp_path, RULES_NEXT, "second.txt", text)
    old, new = (
        _texts(
            **{row: {**_texts()[row], "source_path": f"sources/{folder}/second.txt"}}
        )
        for folder in ("/".join(RULES), "/".join(RULES_NEXT))
    )
    verdict = _moved(tmp_path, cited, new, texts=old)
    if bytes_ == "the same":
        assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    else:
        _assert_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)
        assert _codes(verdict) == {SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS.value}


@pytest.mark.parametrize("path", [SECTION, CITED + "/1"], ids=["above", "below"])
@pytest.mark.parametrize("bytes_", ["the same", "others", "none"])
def test_the_source_document_of_a_row_above_or_below(tmp_path, path, bytes_):
    if bytes_ != "none":
        _source(tmp_path, STATUTES, "second.txt", "one document\n")
        text = "one document\n" if bytes_ == "the same" else "another document\n"
        _source(tmp_path, STATUTES_NEXT, "second.txt", text)
    attestation = _world(
        tmp_path,
        _with_second_document(STATUTES, path),
        _with_second_document(STATUTES_NEXT, path),
    )
    verdict = _classify(tmp_path, attestation)
    if bytes_ == "the same":
        assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    else:
        _assert_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)
        assert _codes(verdict) == {SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS.value}
