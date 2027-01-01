"""Rule 5 of the corpus attestation carry, for a text that a module cites.

The unit's own provisions file stays; the file that holds a cited text is
replaced by a successor that keeps the text. The shape is that of a manual
block that cites one subsection of a statute whose file is issued again
without some sections of another title. Synthetic text only.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import (
    CarryStatus,
    ResolvedCitationEvidence,
    SuccessorRefusal,
    classify_attestation_carry,
    corpus_view,
)
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    bind_test_corpus_release,
)
from tests.test_corpus_attestation_carry import (
    _amendment_rows,
    _bind,
    _manifest_repo,
    _provisions_path,
    _real_attestation,
    _release_file,
    _signed,
    _write_rows,
)
from tests.test_corpus_attestation_carry_guard import (
    SWITCH,
    TOOLCHAIN,
    WORKFLOW,
    _filesystem_head,
    _git_show,
    _release,
    _toolchain,
)

MANUAL = ("us", "manual", "2026-01-01-manual")
MANUAL_NEXT = ("us", "manual", "2026-02-01-manual-next")
STATUTES = ("us", "statute", "2026-01-01-statutes")
STATUTES_NEXT = ("us", "statute", "2026-02-01-statutes-next")
SECOND = ("us", "statute", "2026-01-02-second")
SECOND_NEXT = ("us", "statute", "2026-02-02-second-next")
AMENDING = ("us", "statute", "2026-01-03-amending")
THIRD = ("us", "statute", "2026-01-20-third")
THIRD_NEXT = ("us", "statute", "2026-02-20-third-next")
AMENDING_NEXT = ("us", "statute", "2026-02-03-amending-next")
UNIT = "us/manual/ssa/poms/si/1/block-14"
SECTION = "us/statute/8/1641"
CITED = SECTION + "/b"
OTHER = "us/statute/8/1612"
DROPPED = "us/statute/26/32"
AMENDED_UNIT = "us/statute/7/2016"
NINTH = "us/statute/9/1"


def _file(scope) -> str:
    return "data/corpus/provisions/{}/{}/{}.jsonl".format(*scope)


def _rows(scope, texts, source="fixture-source.txt"):
    """Rows of one file: citation path to body, or to a dict of row fields."""

    root = "sources/{}/{}/{}/".format(*scope)
    return [
        {
            "source_path": root + source,
            "citation_path": path,
            **(value if isinstance(value, dict) else {"body": value}),
        }
        for path, value in texts.items()
    ]


def _statutes(**changes) -> dict:
    texts = {
        SECTION: {"body": None, "heading": "Definitions"},
        SECTION + "/a": "(a) In general.",
        CITED: "(b) A qualified person is one of (1) and (2).",
        CITED + "/1": "(1) a permanent resident,",
        CITED + "/2": "(2) a refugee.",
        OTHER: "Another section.",
    }
    texts.update(changes.pop("texts", {}))
    for path in changes.pop("without", ()):
        del texts[path]
    return texts


def _source(root: Path, scope, name="fixture-source.txt", text="another document\n"):
    path = root / "data/corpus/sources" / "/".join(scope) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _world(root: Path, texts=None, next_texts=None) -> dict:
    """The attestation of UNIT in A, and the successor of the cited file."""

    texts = _statutes() if texts is None else texts
    _write_rows(root, MANUAL, _rows(MANUAL, {UNIT: "Use the list in the statute."}))
    _write_rows(root, STATUTES, _rows(STATUTES, {**texts, DROPPED: "Old text."}))
    attestation = _real_attestation(root, [MANUAL, STATUTES], UNIT)
    _write_rows(
        root,
        STATUTES_NEXT,
        _rows(STATUTES_NEXT, texts if next_texts is None else next_texts),
    )
    return attestation


def _classify(
    root, attestation, new=(MANUAL, STATUTES_NEXT), old=(MANUAL, STATUTES), **options
):
    a = _signed(root, "rel-a", list(old))
    b = _signed(options.pop("root_b", root), "rel-b", list(new))
    views = {
        "view_a": corpus_view(root, a, [TEST_RELEASE_PUBLIC_KEY]),
        "view_b": corpus_view(
            options.pop("view_root", root), b, [TEST_RELEASE_PUBLIC_KEY]
        ),
    }
    if not options.pop("views", True):
        views = {}
    options.setdefault("cited_paths", [UNIT, CITED])
    return classify_attestation_carry(
        attestation, target=b, attested_releases=[a], **{**views, **options}
    )


def _codes(verdict) -> set[str]:
    return {reason.split(":", 1)[0] for reason in verdict.reasons}


def _assert_refused(verdict, code: SuccessorRefusal | None = None):
    assert verdict.status is CarryStatus.CONTEXT_CHANGED, verdict
    assert verdict.cited_successor_files == ()
    if code is not None:
        assert code.value in _codes(verdict), verdict.reasons


# --- what carries ------------------------------------------------------------


def test_a_cited_text_that_only_moved_to_a_new_file_carries(tmp_path):
    verdict = _classify(tmp_path, _world(tmp_path))
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.resolution_checked is True
    assert verdict.successor_file is None
    assert verdict.cited_successor_files == ((_file(STATUTES), _file(STATUTES_NEXT)),)


def test_two_cited_texts_of_one_moved_file_name_it_once(tmp_path):
    verdict = _classify(tmp_path, _world(tmp_path), cited_paths=[UNIT, CITED, OTHER])
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.cited_successor_files == ((_file(STATUTES), _file(STATUTES_NEXT)),)


def test_a_cited_section_composed_of_several_rows_carries(tmp_path):
    verdict = _classify(tmp_path, _world(tmp_path), cited_paths=[UNIT, SECTION])
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def _cut_out(beside) -> dict:
    """CITED without a row of its own.

    Its text is cut out of the section, which is put together from the rows
    below it: ``beside``, and the row that holds the text.
    """

    return {
        SECTION: {"body": None, "heading": "Definitions"},
        SECTION + "/first": beside,
        SECTION + "/second": "(b) A qualified person. (c) Other.",
    }


def test_a_cited_text_cut_out_of_a_section_that_only_moved_carries(tmp_path):
    texts = _cut_out({"body": "(a) In general.", "heading": "One"})
    verdict = _classify(tmp_path, _world(tmp_path, texts, texts))
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def _two_moved_files(root: Path, first=None, second=None):
    """Two cited texts, each in a file of its own; both files move."""

    _world(root, next_texts=_statutes(texts=first or {}))
    rows = {NINTH: "Title 9.", NINTH + "/a": "(a) One."}
    _write_rows(root, SECOND, _rows(SECOND, rows))
    _write_rows(root, SECOND_NEXT, _rows(SECOND_NEXT, {**rows, **(second or {})}))
    old = (MANUAL, STATUTES, SECOND)
    return _classify(
        root,
        _real_attestation(root, list(old), UNIT),
        old=old,
        new=(MANUAL, STATUTES_NEXT, SECOND_NEXT),
        cited_paths=[UNIT, CITED, NINTH],
    )


def test_two_cited_texts_of_two_moved_files_carry_and_name_both(tmp_path):
    verdict = _two_moved_files(tmp_path)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.cited_successor_files == (
        (_file(STATUTES), _file(STATUTES_NEXT)),
        (_file(SECOND), _file(SECOND_NEXT)),
    )


def _own_set(root: Path, texts, next_texts, more=()):
    """The unit (OTHER) and the cited text stand in one file, which moves."""

    _write_rows(root, STATUTES, _rows(STATUTES, texts))
    _write_rows(root, STATUTES_NEXT, _rows(STATUTES_NEXT, next_texts))
    old, new = [STATUTES, *more], [STATUTES_NEXT, *more]
    attestation = _real_attestation(root, old, OTHER)
    return _classify(root, attestation, old=old, new=new, cited_paths=[OTHER, CITED])


@pytest.mark.parametrize("cut_out", [False, True])
def test_a_cited_text_in_the_units_own_file_moves_with_it(tmp_path, cut_out):
    texts = {**_cut_out("(a) In general."), OTHER: "The unit."}
    texts = texts if cut_out else _statutes()
    verdict = _own_set(tmp_path, texts, texts)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.successor_file == _file(STATUTES_NEXT)
    assert verdict.cited_successor_files == ()


def test_a_row_of_a_set_that_both_releases_have_does_not_matter(tmp_path):
    texts = _statutes(texts={NINTH: {"body": "Title 9.", "version": SECOND[2]}})
    _world(tmp_path, texts, texts)
    _write_rows(tmp_path, SECOND, _rows(SECOND, {NINTH + "/a": "(a) One."}))
    old = [MANUAL, STATUTES, SECOND]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, UNIT),
        old=old,
        new=[MANUAL, STATUTES_NEXT, SECOND],
    )
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_the_new_release_may_lie_in_a_folder_without_the_old_file(tmp_path):
    root, other = tmp_path / "a", tmp_path / "b"
    attestation = _world(root)
    for scope in (MANUAL, STATUTES_NEXT):
        target = _provisions_path(other, scope)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_provisions_path(root, scope), target)
    verdict = _classify(root, attestation, root_b=other, view_root=other)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_a_moved_unit_and_a_moved_cited_text_carry_together(tmp_path):
    attestation = _world(tmp_path)
    _write_rows(
        tmp_path,
        MANUAL_NEXT,
        _rows(MANUAL_NEXT, {UNIT: "Use the list in the statute."}),
    )
    verdict = _classify(tmp_path, attestation, new=(MANUAL_NEXT, STATUTES_NEXT))
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.successor_file == _file(MANUAL_NEXT)
    assert verdict.cited_successor_files == ((_file(STATUTES), _file(STATUTES_NEXT)),)


def test_a_changed_row_beside_the_cited_text_does_not_matter(tmp_path):
    """Neither the text, nor above it, nor below it: as for the unit's file."""

    changed = _statutes(texts={SECTION + "/a": "(a) Something else.", OTHER: "New."})
    verdict = _classify(tmp_path, _world(tmp_path, next_texts=changed))
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


# --- what must refuse --------------------------------------------------------


def test_another_word_in_the_cited_text_refuses(tmp_path):
    changed = _statutes(texts={CITED: "(b) A qualified person is one of (1) or (2)."})
    verdict = _classify(tmp_path, _world(tmp_path, next_texts=changed))
    _assert_refused(verdict, SuccessorRefusal.TEXT_DIFFERS)
    assert f"{CITED} resolves differently in the two releases" in verdict.reasons


@pytest.mark.parametrize(
    "changed",
    [
        _statutes(texts={CITED + "/3": "(3) an asylee."}),
        _statutes(without=[CITED + "/2"]),
        _statutes(texts={CITED + "/2": "(2) a refugee or an asylee."}),
        _statutes(texts={SECTION: {"body": None, "heading": "Definitions, revised"}}),
        _statutes(without=[SECTION]),
    ],
    ids=["more below", "less below", "changed below", "changed above", "less above"],
)
def test_a_row_above_or_below_the_cited_text_without_a_twin_refuses(tmp_path, changed):
    verdict = _classify(tmp_path, _world(tmp_path, next_texts=changed))
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


@pytest.mark.parametrize(
    "changed",
    [
        {"metadata": {"effective_date": "2027-01-01"}},
        {"metadata": {"amendment_targets": [OTHER]}},
        {"metadata": {"document_type": "amendment"}},
        {"expression_date": "2027-01-01"},
        {"source_as_of": "2027-01-01"},
        {"heading": "Other"},
        {"status": "repealed"},
    ],
    ids=["effective", "targets", "type", "expression", "as of", "heading", "status"],
)
def test_another_day_or_note_on_the_cited_row_refuses(tmp_path, changed):
    row = {"body": _statutes()[CITED]}
    attestation = _world(
        tmp_path,
        _statutes(texts={CITED: row}),
        _statutes(texts={CITED: {**row, **changed}}),
    )
    _assert_refused(_classify(tmp_path, attestation))


def test_a_row_below_the_cited_text_that_stands_twice_refuses(tmp_path):
    attestation = _world(tmp_path)
    rows = _rows(STATUTES_NEXT, _statutes())
    (below,) = (row for row in rows if row["citation_path"] == CITED + "/1")
    _write_rows(tmp_path, STATUTES_NEXT, [*rows, dict(below)])
    _assert_refused(
        _classify(tmp_path, attestation), SuccessorRefusal.LINEAGE_ROWS_DIFFER
    )


@pytest.mark.parametrize(
    "changed",
    [
        {"first": {CITED + "/1": "(1) a citizen,"}},
        {"second": {NINTH + "/a": "(a) Two."}},
    ],
    ids=["first", "second"],
)
def test_a_changed_row_below_either_of_two_moved_texts_refuses(tmp_path, changed):
    _assert_refused(
        _two_moved_files(tmp_path, **changed), SuccessorRefusal.LINEAGE_ROWS_DIFFER
    )


def test_another_word_beside_a_text_cut_out_of_a_section_refuses(tmp_path):
    """The cited text is the same, but the reading takes the other row too."""

    attestation = _world(
        tmp_path, _cut_out("(a) In general."), _cut_out("(a) In particular.")
    )
    _assert_refused(_classify(tmp_path, attestation), SuccessorRefusal.TEXT_DIFFERS)


@pytest.mark.parametrize(
    "changed",
    [{"heading": "Two"}, {"metadata": {"effective_date": "2027-01-01"}}],
    ids=["heading", "note"],
)
def test_another_heading_or_note_beside_a_text_cut_out_refuses(tmp_path, changed):
    """As for the unit's own text: every row that is read is a reference."""

    row = {"body": "(a) In general.", "heading": "One"}
    attestation = _world(tmp_path, _cut_out(row), _cut_out({**row, **changed}))
    _assert_refused(
        _classify(tmp_path, attestation), SuccessorRefusal.LINEAGE_ROWS_DIFFER
    )


def test_another_source_document_refuses(tmp_path):
    _source(tmp_path, STATUTES_NEXT)
    verdict = _classify(tmp_path, _world(tmp_path))
    _assert_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)


def test_another_source_document_of_a_composed_row_refuses(tmp_path):
    """Every row that the reading takes from the file is proven, not the first."""

    def texts(scope):
        return {
            **_statutes(),
            SECTION + "/a": {
                "body": "(a) In general.",
                "source_path": "sources/{}/{}/{}/second.txt".format(*scope),
            },
        }

    _source(tmp_path, STATUTES, "second.txt", "one document\n")
    _source(tmp_path, STATUTES_NEXT, "second.txt", "another document\n")
    attestation = _world(tmp_path, texts(STATUTES), texts(STATUTES_NEXT))
    verdict = _classify(tmp_path, attestation, cited_paths=[UNIT, SECTION])
    _assert_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)
    verdict = _classify(tmp_path, attestation)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def _resolving_only(root: Path, full, resolving) -> carry.CorpusView:
    """A view of ``full`` that resolves as the release of ``resolving`` does.

    The conditions on the two files count whatever the resolver picks.
    """

    rows = corpus_view(root, full, [TEST_RELEASE_PUBLIC_KEY])
    picks = corpus_view(
        root, _signed(root, "rel-picks", list(resolving)), [TEST_RELEASE_PUBLIC_KEY]
    )
    return carry.CorpusView(
        unit=picks.unit,
        citation=picks.citation,
        row_scopes=rows.row_scopes,
        row_citations=rows.row_citations,
        repealed=picks.repealed,
        row_records=rows.row_records,
    )


def _classify_picking(root, attestation, old, new, picks_a, picks_b):
    a, b = _signed(root, "rel-a", old), _signed(root, "rel-b", new)
    return classify_attestation_carry(
        attestation,
        target=b,
        attested_releases=[a],
        cited_paths=[UNIT, CITED],
        view_a=_resolving_only(root, a, picks_a),
        view_b=_resolving_only(root, b, picks_b),
    )


def test_a_second_file_that_holds_the_cited_text_refuses(tmp_path):
    """The second holder is in both releases, so no other rule looks at it."""

    _world(tmp_path)
    _write_rows(tmp_path, SECOND, _rows(SECOND, {CITED: "The same path."}))
    attestation = _real_attestation(tmp_path, [MANUAL, STATUTES, SECOND], UNIT)
    verdict = _classify_picking(
        tmp_path,
        attestation,
        [MANUAL, STATUTES, SECOND],
        [MANUAL, STATUTES_NEXT, SECOND],
        [MANUAL, STATUTES],
        [MANUAL, STATUTES_NEXT],
    )
    _assert_refused(verdict, SuccessorRefusal.AMBIGUOUS)


@pytest.mark.parametrize("held", [True, False], ids=["in both releases", "new"])
def test_a_file_of_another_class_is_no_second_holder(tmp_path, held):
    """A path is looked up in the files of its own jurisdiction and class."""

    guidance = ("us", "guidance", "2026-01-01-guidance")
    attestation = _world(tmp_path)
    _write_rows(tmp_path, guidance, _rows(guidance, {CITED: "The same path."}))
    old = [MANUAL, STATUTES, *([guidance] if held else [])]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, UNIT) if held else attestation,
        old=old,
        new=[MANUAL, STATUTES_NEXT, guidance],
    )
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.cited_successor_files == ((_file(STATUTES), _file(STATUTES_NEXT)),)


def test_a_cited_file_that_the_new_release_still_holds_refuses(tmp_path):
    verdict = _classify_picking(
        tmp_path,
        _world(tmp_path),
        [MANUAL, STATUTES],
        [MANUAL, STATUTES, STATUTES_NEXT],
        [MANUAL, STATUTES],
        [MANUAL, STATUTES_NEXT],
    )
    _assert_refused(verdict, SuccessorRefusal.NOT_IN_LINEAGE)
    assert any("still in the new release" in reason for reason in verdict.reasons)


def test_a_cited_text_in_a_file_that_the_old_release_held_refuses(tmp_path):
    """SECOND is in both releases, and only its new bytes hold the text."""

    root_a, root_b = tmp_path / "a", tmp_path / "b"
    _world(root_a)
    _write_rows(root_a, SECOND, _rows(SECOND, {"us/statute/9/1": "Title 9."}))
    _write_rows(root_b, MANUAL, _rows(MANUAL, {UNIT: "Use the list in the statute."}))
    _write_rows(
        root_b, SECOND, _rows(SECOND, {"us/statute/9/1": "Title 9.", **_statutes()})
    )
    attestation = _real_attestation(root_a, [MANUAL, STATUTES, SECOND], UNIT)
    verdict = _classify(
        root_a,
        attestation,
        old=(MANUAL, STATUTES, SECOND),
        new=(MANUAL, SECOND),
        root_b=root_b,
        view_root=root_b,
    )
    _assert_refused(verdict, SuccessorRefusal.NOT_IN_LINEAGE)
    assert any("already in the attested release" in item for item in verdict.reasons)


def test_cited_texts_of_one_file_that_went_to_two_files_refuse(tmp_path):
    attestation = _world(tmp_path, next_texts=_statutes(without=[OTHER]))
    _write_rows(tmp_path, SECOND_NEXT, _rows(SECOND_NEXT, {OTHER: "Another section."}))
    verdict = _classify(
        tmp_path,
        attestation,
        new=(MANUAL, STATUTES_NEXT, SECOND_NEXT),
        cited_paths=[UNIT, CITED, OTHER],
    )
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


def test_another_replaced_file_near_the_cited_text_still_refuses(tmp_path):
    _world(tmp_path)
    _write_rows(tmp_path, SECOND, _rows(SECOND, {CITED + "/9": "(9) one"}))
    _write_rows(tmp_path, SECOND_NEXT, _rows(SECOND_NEXT, {CITED + "/9": "(9) two"}))
    attestation = _real_attestation(tmp_path, [MANUAL, STATUTES, SECOND], UNIT)
    verdict = _classify(
        tmp_path,
        attestation,
        old=(MANUAL, STATUTES, SECOND),
        new=(MANUAL, STATUTES_NEXT, SECOND_NEXT),
    )
    _assert_refused(verdict)
    assert any(
        f"{_file(SECOND_NEXT)} changed and holds rows near a reference" in reason
        for reason in verdict.reasons
    )


def _dormant_reason(scope, *others) -> str:
    return (
        f"{_file(scope)} holds rows of a scope that only one of the releases has: "
        + ", ".join("/".join(other) for other in others)
    )


@pytest.mark.parametrize("unit", [UNIT, CITED], ids=["cited", "own text"])
@pytest.mark.parametrize(
    "place", [CITED + "/9", "us/statute/8", NINTH], ids=["below", "above", "elsewhere"]
)
@pytest.mark.parametrize("wakes", [True, False], ids=["wakes", "falls asleep"])
def test_a_row_of_a_third_set_in_a_moved_file_refuses(tmp_path, wakes, place, unit):
    """The row is the same in both files, but only one release reads it."""

    texts = _statutes(texts={place: {"body": "Another row.", "version": THIRD[2]}})
    _world(tmp_path, texts, texts)
    _write_rows(tmp_path, THIRD, _rows(THIRD, {"us/statute/10/1": "Title 10."}))
    old, new = [MANUAL, STATUTES], [MANUAL, STATUTES_NEXT]
    (new if wakes else old).append(THIRD)
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, unit),
        old=old,
        new=new,
        cited_paths=[unit, CITED],
    )
    _assert_refused(verdict)
    assert verdict.reasons == (_dormant_reason(STATUTES_NEXT, THIRD),)


@pytest.mark.parametrize("named", [STATUTES, STATUTES_NEXT], ids=["left", "came"])
@pytest.mark.parametrize("place", [CITED + "/9", NINTH], ids=["below", "elsewhere"])
def test_a_file_that_stays_with_a_row_of_a_set_that_moved_refuses(
    tmp_path, place, named
):
    """The moved scope is what decides whether the unchanged row is read."""

    _world(tmp_path)
    row = {"body": "Another row.", "version": named[2]}
    _write_rows(tmp_path, SECOND, _rows(SECOND, {place: row}))
    old = [MANUAL, STATUTES, SECOND]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, UNIT),
        old=old,
        new=[MANUAL, STATUTES_NEXT, SECOND],
    )
    _assert_refused(verdict)
    assert verdict.reasons == (_dormant_reason(SECOND, named),)


def test_a_sleeping_row_far_from_every_text_in_a_changed_file_does_not_matter(tmp_path):
    """SECOND has other bytes under its name; only the new release has THIRD."""

    root_a, root_b = tmp_path / "a", tmp_path / "b"
    for root, words in ((root_a, "Title 9."), (root_b, "New.")):
        _world(root)
        far = {NINTH: words, NINTH + "/a": {"body": "Row.", "version": THIRD[2]}}
        _write_rows(root, SECOND, _rows(SECOND, far))
        _write_rows(root, THIRD, _rows(THIRD, {"us/statute/10/1": "Title 10."}))
    old = [MANUAL, STATUTES, SECOND]
    verdict = _classify(
        root_a,
        _real_attestation(root_a, old, UNIT),
        old=old,
        new=[*old, THIRD],
        root_b=root_b,
        view_root=root_b,
    )
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_without_both_corpora_a_moved_cited_text_is_not_followed(tmp_path):
    verdict = _classify(tmp_path, _world(tmp_path), views=False)
    _assert_refused(verdict)
    assert verdict.resolution_checked is False


def test_no_source_document_in_either_release_refuses(tmp_path):
    def texts(scope):
        source = "sources/{}/{}/{}/none.xml".format(*scope)
        return _statutes(
            texts={CITED: {"body": _statutes()[CITED], "source_path": source}}
        )

    attestation = _world(tmp_path, texts(STATUTES), texts(STATUTES_NEXT))
    _assert_refused(
        _classify(tmp_path, attestation), SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS
    )


def test_another_source_document_of_the_section_itself_refuses(tmp_path):
    """The row a composed reading resolved to is proven, not only those below."""

    def texts(scope):
        source = "sources/{}/{}/{}/second.txt".format(*scope)
        row = {"body": None, "heading": "Definitions", "source_path": source}
        return _statutes(texts={SECTION: row})

    _source(tmp_path, STATUTES, "second.txt", "one document\n")
    _source(tmp_path, STATUTES_NEXT, "second.txt", "another document\n")
    attestation = _world(tmp_path, texts(STATUTES), texts(STATUTES_NEXT))
    verdict = _classify(tmp_path, attestation, cited_paths=[UNIT, SECTION])
    _assert_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)


def test_another_heading_beside_a_cut_out_text_in_the_units_file_refuses(tmp_path):
    row = {"body": "(a) In general.", "heading": "One"}
    unit = {OTHER: "The unit."}
    verdict = _own_set(
        tmp_path,
        {**_cut_out(row), **unit},
        {**_cut_out({**row, "heading": "Two"}), **unit},
    )
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


def test_another_source_document_of_a_text_in_the_units_file_refuses(tmp_path):
    def texts(scope):
        source = "sources/{}/{}/{}/second.txt".format(*scope)
        row = {"body": _statutes()[CITED], "source_path": source}
        return _statutes(texts={CITED: row})

    _source(tmp_path, STATUTES, "second.txt", "one document\n")
    _source(tmp_path, STATUTES_NEXT, "second.txt", "another document\n")
    verdict = _own_set(tmp_path, texts(STATUTES), texts(STATUTES_NEXT))
    _assert_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)


def test_a_second_file_that_holds_a_text_in_the_units_file_refuses(tmp_path):
    second = {CITED: {"body": "The same path.", "version": "2026-01-30-nowhere"}}
    _write_rows(tmp_path, SECOND, _rows(SECOND, second))
    verdict = _own_set(tmp_path, _statutes(), _statutes(), more=[SECOND])
    _assert_refused(verdict, SuccessorRefusal.AMBIGUOUS)


# --- the readings that get no such proof ---------------------------------------


def test_a_moved_import_candidate_still_refuses(tmp_path):
    attestation = _world(tmp_path)
    for cited in ([UNIT], [UNIT, CITED]):
        verdict = _classify(
            tmp_path, attestation, cited_paths=cited, dependency_paths=[CITED]
        )
        assert verdict.status is CarryStatus.CONTEXT_CHANGED, verdict
        assert f"{CITED} resolves differently in the two releases" in verdict.reasons


def test_a_changed_row_above_an_import_candidate_that_stays_refuses(tmp_path):
    """The candidate's file stays; the moved file holds the section above it."""

    stays = SECTION + "/z"
    revised = {SECTION: {"body": None, "heading": "Definitions, revised"}}
    _world(tmp_path, next_texts=_statutes(texts=revised))
    _write_rows(tmp_path, SECOND, _rows(SECOND, {stays: "(z) stays."}))
    old = [MANUAL, STATUTES, SECOND]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, UNIT),
        old=old,
        new=[MANUAL, STATUTES_NEXT, SECOND],
        cited_paths=[UNIT, OTHER],
        dependency_paths=[stays],
    )
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


def test_a_probe_path_in_the_moved_file_still_refuses(tmp_path):
    attestation = _world(tmp_path)
    verdict = _classify(tmp_path, attestation, probe_paths=(OTHER,))
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert verdict.reasons == (f"{OTHER} reads differently in the two releases",)


def _amended_world(root: Path) -> dict:
    """A statute unit with an amendment document, and the cited text's file."""

    unit = {AMENDED_UNIT: "The amount is $100."}
    _write_rows(root, SECOND, _rows(SECOND, unit))
    _write_rows(root, STATUTES, _rows(STATUTES, _statutes()))
    _write_rows(root, STATUTES_NEXT, _rows(STATUTES_NEXT, _statutes()))
    (document,) = _amendment_rows("Strike $100, insert $500.")
    law = {key: document[key] for key in ("body", "metadata")}
    for scope in (AMENDING, AMENDING_NEXT):
        # Located in its own file, so that only its role can refuse a move.
        _write_rows(root, scope, _rows(scope, {document["citation_path"]: law}))
    return unit


def test_an_amendment_of_the_unit_in_one_release_alone_refuses(tmp_path):
    _amended_world(tmp_path)
    without = [SECOND, STATUTES]
    attestation = _real_attestation(tmp_path, without, AMENDED_UNIT)
    for old, new, carried in (
        (without, [SECOND, STATUTES_NEXT], True),
        (without, [SECOND, STATUTES_NEXT, AMENDING], False),
    ):
        verdict = _classify(
            tmp_path, attestation, old=old, new=new, cited_paths=[AMENDED_UNIT, CITED]
        )
        assert (verdict.status is CarryStatus.CARRIED) is carried, verdict


def test_an_amendment_document_that_moved_still_refuses(tmp_path):
    """Also when a module file cites the document itself."""

    _amended_world(tmp_path)
    old = [SECOND, STATUTES, AMENDING]
    attestation = _real_attestation(tmp_path, old, AMENDED_UNIT)
    document = "us/statute/pl-119-99/sec-5"
    stays = _classify(
        tmp_path,
        attestation,
        old=old,
        new=[SECOND, STATUTES_NEXT, AMENDING],
        cited_paths=[AMENDED_UNIT, CITED, document],
    )
    assert stays.status is CarryStatus.CARRIED, stays.reasons
    moved = _classify(
        tmp_path,
        attestation,
        old=old,
        new=[SECOND, STATUTES_NEXT, AMENDING_NEXT],
        cited_paths=[AMENDED_UNIT, CITED, document],
    )
    _assert_refused(moved)
    assert f"{document} resolves differently in the two releases" in moved.reasons
    assert not _codes(moved) & {code.value for code in SuccessorRefusal}


def test_a_changed_row_above_an_amendment_document_that_stays_refuses(tmp_path):
    _amended_world(tmp_path)
    for scope, heading in ((STATUTES, "A law"), (STATUTES_NEXT, "Another law")):
        law = {"us/statute/pl-119-99": {"body": None, "heading": heading}}
        _write_rows(tmp_path, scope, _rows(scope, _statutes(texts=law)))
    old = [SECOND, STATUTES, AMENDING]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, AMENDED_UNIT),
        old=old,
        new=[SECOND, STATUTES_NEXT, AMENDING],
        cited_paths=[AMENDED_UNIT, CITED],
    )
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


# --- a replaced file that holds only titles above a reference -------------------

TITLE = "us/statute/8"
CHAPTER = TITLE + "/1641"


def _title(**fields) -> dict:
    return {TITLE: {"body": None, "heading": "Aliens and nationality", **fields}}


def _titles(
    root: Path,
    first=None,
    second=None,
    *,
    old=(),
    new=(),
    unit=UNIT,
    cited_moves=True,
    **options,
):
    """The title of the cited section stands in a file of its own, SECOND.

    SECOND is replaced by SECOND_NEXT. The file of the cited text is replaced
    too, or stays. ``old`` and ``new`` are further files of the two releases.
    """

    _world(root)
    first = _title() if first is None else first
    _write_rows(root, SECOND, _rows(SECOND, {**first, NINTH: "Title 9."}))
    second = first if second is None else second
    _write_rows(root, SECOND_NEXT, _rows(SECOND_NEXT, {**second, NINTH: "New."}))
    held = [MANUAL, STATUTES, SECOND, *old]
    statutes = STATUTES_NEXT if cited_moves else STATUTES
    return _classify(
        root,
        _real_attestation(root, held, unit),
        old=held,
        new=[MANUAL, statutes, SECOND_NEXT, *new],
        **options,
    )


def _rows_above_staying(root: Path, titles: dict, below: dict, stays: dict):
    """SECOND with ``titles`` is replaced, and the cited texts ``below`` stay."""

    _write_rows(root, MANUAL, _rows(MANUAL, {UNIT: "Use the list in the statute."}))
    held = {THIRD_NEXT: below, **stays}
    for scope, texts in {SECOND: titles, SECOND_NEXT: titles, **held}.items():
        _write_rows(root, scope, _rows(scope, texts))
    old = [MANUAL, SECOND, *held]
    return _classify(
        root,
        _real_attestation(root, old, UNIT),
        old=old,
        new=[MANUAL, SECOND_NEXT, *held],
        cited_paths=[UNIT, *below],
    )


def _rows_above(root: Path, old: dict, new: dict, below: dict | None = None):
    """The cited texts, ``below``, move from THIRD to THIRD_NEXT.

    ``old`` and ``new`` are the other files of the two releases, by scope.
    """

    _write_rows(root, MANUAL, _rows(MANUAL, {UNIT: "Use the list in the statute."}))
    below = below or {CITED: "(b) A qualified person."}
    for scope, texts in {THIRD: below, THIRD_NEXT: below, **old, **new}.items():
        _write_rows(root, scope, _rows(scope, texts))
    held = [MANUAL, THIRD, *old]
    return _classify(
        root,
        _real_attestation(root, held, UNIT),
        old=held,
        new=[MANUAL, THIRD_NEXT, *new],
        cited_paths=[UNIT, *below],
    )


def _near(scope) -> str:
    return f"{_file(scope)} changed and holds rows near a reference in "


def _assert_title_refused(verdict, code: SuccessorRefusal):
    """The proof gives its reason, and the rule for replaced files stands."""

    _assert_refused(verdict, code)
    assert any(reason.startswith(_near(SECOND)) for reason in verdict.reasons)


def _assert_title_carried(verdict, *others):
    """The title's file has a successor, besides ``others``, and nothing refuses."""

    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.resolution_checked is True
    title = (_file(SECOND), _file(SECOND_NEXT))
    assert verdict.cited_successor_files == (*others, title)


def _assert_only_near(verdict):
    """No proof is tried: the rule for replaced files decides."""

    _assert_refused(verdict)
    assert verdict.reasons == (
        f"{_near(SECOND)}A: {TITLE}",
        f"{_near(SECOND_NEXT)}B: {TITLE}",
    )


def test_a_title_above_a_cited_text_moves_with_it(tmp_path):
    verdict = _titles(tmp_path)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.resolution_checked is True
    assert verdict.successor_file is None
    assert verdict.cited_successor_files == (
        (_file(STATUTES), _file(STATUTES_NEXT)),
        (_file(SECOND), _file(SECOND_NEXT)),
    )


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
@pytest.mark.parametrize(
    "row",
    [
        {"body": "Persons who are not listed here are excluded."},
        {"body": "Persons who are not listed here are excluded.", "heading": None},
        {"body": None, "heading": None},
        {"body": "", "heading": " "},
        {"body": None, "heading": 1101},
    ],
    ids=["words of its own", "words, no heading", "nothing", "blank", "no text"],
)
def test_a_row_above_a_cited_text_that_is_no_title_refuses(tmp_path, row, cited_moves):
    """A title has a heading and no text; any other row above refuses."""

    first = {TITLE: {**_title()[TITLE], **row}}
    _assert_only_near(_titles(tmp_path, first, first, cited_moves=cited_moves))


def test_an_empty_text_makes_no_difference_to_a_title(tmp_path):
    first = {TITLE: {**_title()[TITLE], "body": ""}}
    verdict = _titles(tmp_path, first, first)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_a_title_beside_a_row_above_with_words_refuses(tmp_path):
    """Every row of the replaced file near a text has to be a title."""

    words = {**_title(), CHAPTER: {"body": "Terms used here.", "heading": "Terms"}}
    verdict = _rows_above(tmp_path, {SECOND: words}, {SECOND_NEXT: words})
    _assert_refused(verdict)
    assert f"{_near(SECOND)}A: {TITLE}, {CHAPTER}" in verdict.reasons


def test_a_title_above_a_cited_text_that_stays_carries(tmp_path):
    _assert_title_carried(_titles(tmp_path, cited_moves=False))


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
@pytest.mark.parametrize(
    "cited", [[], [CITED], [CITED, OTHER]], ids=["none", "alone", "and more"]
)
def test_a_title_above_the_units_own_text_carries(tmp_path, cited, cited_moves):
    """A module cites its own text too, and can cite another below the title."""

    verdict = _titles(tmp_path, unit=CITED, cited_moves=cited_moves, cited_paths=cited)
    _assert_title_carried(verdict)
    assert verdict.successor_file == (_file(STATUTES_NEXT) if cited_moves else None)


def test_a_title_above_a_text_that_moved_and_one_that_stays_carries(tmp_path):
    stays = {"us/statute/8/1101": "A text in a file that stays."}
    _write_rows(tmp_path, THIRD, _rows(THIRD, stays))
    cited = [UNIT, CITED, *stays]
    verdict = _titles(tmp_path, old=[THIRD], new=[THIRD], cited_paths=cited)
    _assert_title_carried(verdict, (_file(STATUTES), _file(STATUTES_NEXT)))


@pytest.mark.parametrize("below", [False, True], ids=["above", "above and below"])
def test_a_row_between_two_cited_texts_that_moved_refuses(tmp_path, below):
    """A row above one text and below another is no title."""

    cited = {CITED + "/1": "(1) A person who came here."}
    if below:
        cited[SECTION] = "The words of this section."
    row = {CITED: {"body": None, "heading": "Qualified persons"}}
    verdict = _rows_above(tmp_path, {SECOND: row}, {SECOND_NEXT: row}, cited)
    if below:
        _assert_refused(verdict)
        assert f"{_near(SECOND)}A: {CITED}" in verdict.reasons
    else:
        assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_a_title_above_an_import_candidate_too_carries(tmp_path):
    stays = {"us/statute/8/1101": "A text in a file that stays."}
    _write_rows(tmp_path, THIRD, _rows(THIRD, stays))
    options = {"dependency_paths": [*stays]}
    verdict = _titles(tmp_path, old=[THIRD], new=[THIRD], **options)
    _assert_title_carried(verdict, (_file(STATUTES), _file(STATUTES_NEXT)))


@pytest.mark.parametrize("how", ["cited", "import candidate"])
@pytest.mark.parametrize("stays", [True, False], ids=["stays", "moves too"])
def test_words_above_one_row_of_a_composed_text_refuse(tmp_path, how, stays):
    """Paragraph b names its parent in the file of the title, and that row changed."""

    chapter = "us/statute/50"
    below = {
        SECTION: {"body": None, "heading": "Definitions"},
        SECTION + "/a": "(a) In general.",
        CITED: {"body": "(b) Persons.", "parent_citation_path": chapter},
    }
    title = {TITLE: {"body": None, "heading": "Aliens and nationality"}}
    _write_rows(tmp_path, MANUAL, _rows(MANUAL, {UNIT: "Use the list."}))
    texts = {THIRD: below, THIRD_NEXT: below}
    texts |= {SECOND: {**title, chapter: "No alien."}}
    texts |= {SECOND_NEXT: {**title, chapter: "Any alien."}}
    for scope, rows in texts.items():
        _write_rows(tmp_path, scope, _rows(scope, rows))
    cited = how == "cited"
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, [MANUAL, THIRD, SECOND], UNIT),
        old=[MANUAL, THIRD, SECOND],
        new=[MANUAL, THIRD if stays else THIRD_NEXT, SECOND_NEXT],
        cited_paths=[UNIT, SECTION] if cited else [UNIT],
        dependency_paths=[] if cited else [SECTION],
    )
    _assert_refused(verdict)
    if stays:
        assert any(chapter in reason for reason in verdict.reasons), verdict.reasons


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
@pytest.mark.parametrize(
    "changed",
    [
        {"body": "Title 8. Immigration and nationality."},
        {"heading": "Another heading"},
        {"metadata": {"effective_date": "2027-01-01"}},
        {"status": "repealed"},
    ],
    ids=["word", "heading", "day", "status"],
)
def test_a_changed_title_above_a_cited_text_refuses(tmp_path, changed, cited_moves):
    verdict = _titles(tmp_path, second=_title(**changed), cited_moves=cited_moves)
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
@pytest.mark.parametrize("side", ["old", "new"])
@pytest.mark.parametrize(
    "note",
    [
        {"amendment_targets": [CITED]},
        {"amends": [CITED]},
        {"document_type": "amendment"},
    ],
    ids=["targets", "amends", "type"],
)
def test_an_amendment_on_one_side_of_the_title_refuses(
    tmp_path, note, side, cited_moves
):
    marked, plain = _title(metadata=note), _title(metadata={})
    first, second = (marked, plain) if side == "old" else (plain, marked)
    verdict = _titles(tmp_path, first, second, cited_moves=cited_moves)
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
def test_a_title_that_the_new_release_lacks_refuses(tmp_path, cited_moves):
    verdict = _titles(tmp_path, second={}, cited_moves=cited_moves)
    _assert_title_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)
    assert any(f"{TITLE}, above a reference, is in no" in r for r in verdict.reasons)


def test_one_of_two_rows_above_that_the_new_file_lacks_refuses(tmp_path):
    chapter = {**_title(), CHAPTER: {"body": None, "heading": "Definitions"}}
    verdict = _rows_above(tmp_path, {SECOND: chapter}, {SECOND_NEXT: _title()})
    _assert_title_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


def test_two_rows_above_that_go_to_two_new_files_refuse(tmp_path):
    """Each row has one new holder, but no single file follows the old one."""

    chapter = {CHAPTER: {"body": None, "heading": "Definitions"}}
    verdict = _rows_above(
        tmp_path,
        {SECOND: {**_title(), **chapter}},
        {SECOND_NEXT: _title(), STATUTES_NEXT: chapter},
    )
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


def test_a_row_above_that_only_the_new_file_has_refuses(tmp_path):
    chapter = {**_title(), CHAPTER: {"body": None, "heading": "Definitions"}}
    verdict = _rows_above(tmp_path, {SECOND: _title()}, {SECOND_NEXT: chapter})
    _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
def test_a_second_file_that_holds_the_title_refuses(tmp_path, cited_moves):
    """The second holder is in both releases, so no other rule looks at it."""

    _write_rows(tmp_path, THIRD, _rows(THIRD, _title()))
    verdict = _titles(tmp_path, old=[THIRD], new=[THIRD], cited_moves=cited_moves)
    _assert_title_refused(verdict, SuccessorRefusal.AMBIGUOUS)


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
def test_a_title_in_two_new_files_refuses(tmp_path, cited_moves):
    """Each of the two has the same row, and no one of them follows the old file."""

    _write_rows(tmp_path, THIRD_NEXT, _rows(THIRD_NEXT, _title()))
    verdict = _titles(tmp_path, new=[THIRD_NEXT], cited_moves=cited_moves)
    _assert_title_refused(verdict, SuccessorRefusal.AMBIGUOUS)


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
def test_a_title_with_other_words_beside_it_refuses(tmp_path, cited_moves):
    """A row with words above the text stands in the title's file, old and new."""

    words = {**_title(), SECTION: {"body": "Terms used here.", "heading": "Terms"}}
    verdict = _titles(tmp_path, words, words, cited_moves=cited_moves)
    _assert_refused(verdict)
    assert f"{_near(SECOND)}A: {TITLE}, {SECTION}" in verdict.reasons


def test_words_beside_the_title_above_the_text_by_name_alone_refuse(tmp_path):
    """The text names the row with words as its parent; no path shows it."""

    part, text = "us/statute/50", "us/statute/8/1101"
    stays = {text: {"body": "A text that stays.", "parent_citation_path": part}}
    _write_rows(tmp_path, THIRD, _rows(THIRD, stays))
    for words in (False, True):
        rows = {**_title(), part: {"body": "A rule." if words else None}}
        rows[part]["heading"] = "War"
        verdict = _titles(
            tmp_path,
            rows,
            rows,
            old=[THIRD],
            new=[THIRD],
            cited_moves=False,
            cited_paths=[UNIT, text],
        )
        if words:
            _assert_refused(verdict)
            assert f"{_near(SECOND)}A: {part}, {TITLE}" in verdict.reasons
        else:
            _assert_title_carried(verdict)


def test_one_title_of_two_files_that_went_to_one_carries(tmp_path):
    """Both rows are proven equal to the one that took their place."""

    _write_rows(tmp_path, THIRD, _rows(THIRD, _title()))
    verdict = _titles(tmp_path, old=[THIRD], cited_moves=False)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.cited_successor_files == (
        (_file(SECOND), _file(SECOND_NEXT)),
        (_file(THIRD), _file(SECOND_NEXT)),
    )


@pytest.mark.parametrize("held_twice", [TITLE, SECTION])
def test_each_of_two_titles_of_one_file_needs_the_proof(tmp_path, held_twice):
    titles = {**_title(), SECTION: {"body": None, "heading": "Definitions"}}
    below = {CITED + "/1": "(1) A person who came here."}
    for stays in ({}, {THIRD: {held_twice: titles[held_twice]}}):
        verdict = _rows_above_staying(tmp_path, titles, below, stays)
        if stays:
            _assert_title_refused(verdict, SuccessorRefusal.AMBIGUOUS)
        else:
            _assert_title_carried(verdict)


@pytest.mark.parametrize("cited_moves", [False, True], ids=["stays", "moves too"])
def test_another_source_document_of_the_title_refuses(tmp_path, cited_moves):
    _source(tmp_path, SECOND_NEXT)
    verdict = _titles(tmp_path, cited_moves=cited_moves)
    _assert_title_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)


def test_every_row_above_a_cited_text_needs_its_source_document(tmp_path):
    """The second row above comes from a document of its own."""

    def texts(scope):
        source = "sources/{}/{}/{}/second.txt".format(*scope)
        row = {"body": None, "heading": "Definitions", "source_path": source}
        return {**_title(), CHAPTER: row}

    _source(tmp_path, SECOND, "second.txt", "one document\n")
    _source(tmp_path, SECOND_NEXT, "second.txt", "another document\n")
    verdict = _rows_above(
        tmp_path, {SECOND: texts(SECOND)}, {SECOND_NEXT: texts(SECOND_NEXT)}
    )
    _assert_title_refused(verdict, SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS)


def test_a_changed_title_above_the_units_own_text_refuses(tmp_path):
    for changed in ({"heading": "Another heading"}, {"body": "Words."}):
        second = _title(**changed)
        for cited_moves in (False, True):
            verdict = _titles(
                tmp_path,
                second=second,
                unit=CITED,
                cited_moves=cited_moves,
                cited_paths=[CITED],
            )
            _assert_refused(verdict, SuccessorRefusal.LINEAGE_ROWS_DIFFER)


def test_a_row_of_another_class_at_the_title_s_path_does_not_matter(tmp_path):
    """The new file of another class sorts before the one that took the title."""

    guidance = ("us", "guidance", "2026-02-01-guidance")
    _write_rows(tmp_path, guidance, _rows(guidance, _title()))
    verdict = _titles(tmp_path, new=[guidance])
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


@pytest.mark.parametrize("known", [True, False], ids=["unreadable", "no reader"])
@pytest.mark.parametrize("side", ["view_a", "view_b"])
def test_a_file_above_a_cited_text_that_cannot_be_read_refuses(tmp_path, side, known):
    """The rows are read for the proof, and then for every other rule."""

    def unreadable(path):
        raise ValueError(f"not readable: {path}")

    _titles(tmp_path)
    held = [MANUAL, STATUTES, SECOND]
    a = _signed(tmp_path, "rel-a", held)
    b = _signed(tmp_path, "rel-b", [MANUAL, STATUTES_NEXT, SECOND_NEXT])
    keys = [TEST_RELEASE_PUBLIC_KEY]
    views = {"view_a": corpus_view(tmp_path, a, keys)}
    views["view_b"] = corpus_view(tmp_path, b, keys)
    reader = unreadable if known else None
    views[side] = dataclasses.replace(views[side], row_records=reader)
    verdict = classify_attestation_carry(
        _real_attestation(tmp_path, held, UNIT),
        target=b,
        attested_releases=[a],
        cited_paths=[UNIT, CITED],
        **views,
    )
    _assert_refused(verdict)
    words = "not readable" if known else "cannot be read"
    assert any(words in reason for reason in verdict.reasons)


def test_a_title_in_a_file_that_the_old_release_held_refuses(tmp_path):
    """THIRD is in both releases, and only its new bytes hold the title."""

    root_a, root_b = tmp_path / "a", tmp_path / "b"
    for root in (root_a, root_b):
        _world(root)
    _write_rows(root_a, SECOND, _rows(SECOND, _title()))
    _write_rows(root_a, THIRD, _rows(THIRD, {NINTH: "Title 9."}))
    _write_rows(root_b, THIRD, _rows(THIRD, {NINTH: "Title 9.", **_title()}))
    old = [MANUAL, STATUTES, SECOND, THIRD]
    verdict = _classify(
        root_a,
        _real_attestation(root_a, old, UNIT),
        old=old,
        new=[MANUAL, STATUTES_NEXT, THIRD],
        root_b=root_b,
        view_root=root_b,
    )
    _assert_title_refused(verdict, SuccessorRefusal.NOT_IN_LINEAGE)
    assert any("already in the attested release" in item for item in verdict.reasons)


def test_a_title_in_a_file_with_other_bytes_under_the_same_name_refuses(tmp_path):
    """The old file has not left: this is no successor, as today."""

    root_a, root_b = tmp_path / "a", tmp_path / "b"
    for root, other in ((root_a, "Title 9."), (root_b, "New.")):
        _world(root)
        _write_rows(root, SECOND, _rows(SECOND, {**_title(), NINTH: other}))
    held = [MANUAL, STATUTES, SECOND]
    verdict = _classify(
        root_a,
        _real_attestation(root_a, held, UNIT),
        old=held,
        new=held,
        root_b=root_b,
        view_root=root_b,
    )
    _assert_refused(verdict)
    assert verdict.reasons == (
        f"{_near(SECOND)}A: {TITLE}",
        f"{_near(SECOND)}B: {TITLE}",
    )


def test_a_title_that_stays_and_stands_in_a_new_file_too_refuses(tmp_path):
    _world(tmp_path)
    for scope in (SECOND, SECOND_NEXT):
        _write_rows(tmp_path, scope, _rows(scope, _title()))
    old = [MANUAL, STATUTES, SECOND]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, UNIT),
        old=old,
        new=[MANUAL, STATUTES_NEXT, SECOND, SECOND_NEXT],
    )
    _assert_refused(verdict)
    assert verdict.reasons == (f"{_near(SECOND_NEXT)}B: {TITLE}",)


def test_the_title_of_an_import_candidate_alone_carries(tmp_path):
    options = {"cited_paths": [UNIT], "dependency_paths": [CITED]}
    _assert_title_carried(_titles(tmp_path, cited_moves=False, **options))


def test_a_title_that_is_itself_an_import_candidate_refuses(tmp_path):
    """It has no text, so that it resolves in neither release."""

    options = {"cited_paths": [UNIT, CITED], "dependency_paths": [TITLE]}
    verdict = _titles(tmp_path, cited_moves=False, **options)
    _assert_refused(verdict)
    assert f"{TITLE} does not resolve in both releases" in verdict.reasons


def test_the_title_of_an_amendment_document_alone_carries(tmp_path):
    _amended_world(tmp_path)
    law = {"us/statute/pl-119-99": {"body": None, "heading": "A law"}}
    for scope in (THIRD, SECOND_NEXT):
        _write_rows(tmp_path, scope, _rows(scope, law))
    old = [SECOND, STATUTES, AMENDING, THIRD]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, AMENDED_UNIT),
        old=old,
        new=[SECOND, STATUTES, AMENDING, SECOND_NEXT],
        cited_paths=[AMENDED_UNIT, CITED],
    )
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.cited_successor_files == ((_file(THIRD), _file(SECOND_NEXT)),)


@pytest.mark.parametrize("beside", [{}, _title()], ids=["alone", "with the title"])
def test_a_row_below_a_cited_text_in_another_file_still_refuses(tmp_path, beside):
    """Such a row could be read with the text: no proof for it, as today."""

    verdict = _titles(tmp_path, first={**beside, CITED + "/9": "(9) one more."})
    _assert_refused(verdict)
    assert not _codes(verdict) & {code.value for code in SuccessorRefusal}
    assert any(reason.startswith(_near(SECOND_NEXT)) for reason in verdict.reasons)


def test_a_row_above_one_cited_text_and_below_another_still_refuses(tmp_path):
    """The section has its own words, so no reading takes the row between."""

    section = {SECTION: "The section.", CITED + "/1": "(1) a permanent resident,"}
    _world(tmp_path)
    _write_rows(tmp_path, THIRD, _rows(THIRD, section))
    for scope in (SECOND, SECOND_NEXT):
        _write_rows(tmp_path, scope, _rows(scope, {CITED: "(b) A person."}))
    old = [MANUAL, THIRD, SECOND]
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, old, UNIT),
        old=old,
        new=[MANUAL, THIRD, SECOND_NEXT],
        cited_paths=[UNIT, SECTION, CITED + "/1"],
    )
    _assert_refused(verdict)
    assert verdict.reasons == (
        f"{_near(SECOND)}A: {CITED}",
        f"{_near(SECOND_NEXT)}B: {CITED}",
    )


def test_a_row_of_a_third_set_beside_a_moved_title_refuses(tmp_path):
    texts = {**_title(), "us/statute/9/2": {"body": "Row.", "version": THIRD[2]}}
    _write_rows(tmp_path, THIRD, _rows(THIRD, {"us/statute/10/1": "Title 10."}))
    verdict = _titles(tmp_path, first=texts, new=[THIRD])
    _assert_refused(verdict)
    assert verdict.reasons == (_dormant_reason(SECOND_NEXT, THIRD),)


# --- one reading, condition by condition ---------------------------------------

_A = (_file(STATUTES), "1" * 64)
_B = (_file(STATUTES_NEXT), "2" * 64)
_STAYS = (_file(SECOND), "3" * 64)


def _read(file, path=CITED) -> dict:
    version = file[0].rsplit("/", 1)[1].removesuffix(".jsonl")
    return {
        "provision_file": file[0],
        "provision_file_sha256": file[1],
        "version": version,
        "source_path": f"sources/us/statute/{version}/s.xml",
        "citation_path": path,
        "body_sha256": "c" * 64,
    }


def _reading(*rows) -> ResolvedCitationEvidence:
    files = {(row["provision_file"], row["provision_file_sha256"]) for row in rows}
    return ResolvedCitationEvidence(
        files=tuple(sorted(files)),
        route=(CITED, json.dumps([rows[0], list(rows[1:])], sort_keys=True), "False"),
        text_sha256="c" * 64,
        repealed=False,
    )


class _Release:
    def __init__(self, *files):
        self.artifacts = [
            type("Artifact", (), {"path": path, "sha256": "5" * 64})
            for path in ("data/corpus/" + _read(file)["source_path"] for file in files)
        ]


def _prove(reading_a, reading_b, old=(_A, _STAYS), new=(_B, _STAYS)):
    held = [json.loads(reading_b.route[1])[0], *json.loads(reading_b.route[1])[1]]
    by_file: dict[str, list[dict]] = {}
    for row in held:
        by_file.setdefault(row["provision_file"], []).append(row)
    return carry._cited_successor(
        reading_a,
        reading_b,
        attested=_Release(*old),
        target=_Release(*new),
        old_files=dict(old),
        new_files=dict(new),
        view_b=carry.CorpusView(
            unit=None,
            citation=None,
            row_scopes=None,
            row_citations=lambda path: frozenset(
                row["citation_path"] for row in by_file.get(path, [])
            ),
            row_records=lambda path: tuple(by_file.get(path, [])),
        ),
    )


def test_a_reading_beside_a_file_that_stays_is_proven():
    """The row of the file that stays needs no proof here: its bytes are equal."""

    beside = _read(_STAYS, CITED + "/1")
    found = _prove(_reading(_read(_A), beside), _reading(_read(_B), beside))
    assert found == carry._SuccessorPair(_A, _B)


def test_a_reading_that_leaves_two_files_refuses():
    two = (_file(("us", "statute", "2026-01-09-two")), "8" * 64)
    found = _prove(
        _reading(_read(_A), _read(two, CITED + "/1")),
        _reading(_read(_B), _read(_B, CITED + "/1")),
        old=(_A, two),
        new=(_B,),
    )
    assert found.startswith(SuccessorRefusal.NOT_IN_LINEAGE.value)
    assert "leaves 2 file(s) for 1" in found


def test_a_reading_that_goes_to_two_files_refuses():
    two = (_file(("us", "statute", "2026-02-09-two")), "8" * 64)
    found = _prove(
        _reading(_read(_A), _read(_A, CITED + "/1")),
        _reading(_read(_B), _read(two, CITED + "/1")),
        old=(_A,),
        new=(_B, two),
    )
    assert found.startswith(SuccessorRefusal.NOT_IN_LINEAGE.value)
    assert "leaves 1 file(s) for 2" in found


def test_the_source_document_must_have_the_same_place_in_both_folders():
    """The bytes are the same, and the name of the document is another one."""

    renamed = {**_read(_B), "source_path": _read(_B)["source_path"] + ".old"}
    target = _Release(_B)
    target.artifacts[0].path += ".old"
    refused = carry._successor_pair(
        carry._row_evidence(_read(_A)),
        carry._row_evidence(renamed),
        attested=_Release(_A),
        target=target,
        old_files=dict([_A]),
        new_files=dict([_B]),
        view_b=carry.CorpusView(None, None, None),
        unit_file=_A,
    )
    assert refused[1].startswith(SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS.value)


# --- the callers -------------------------------------------------------------


def _repo(root: Path, attestation: dict) -> tuple[Path, dict]:
    """A checkout with one module that cites the statute, and its manifest."""

    repo = root / "rulespec-us"
    lines = ["format: rulespec/v1", "module:", "  source_verification:"]
    lines.append(f"    corpus_citation_path: {UNIT}")
    lines.append("  interpretation:")
    lines.append(f"    corpus_citation_paths: [{CITED}]")
    module = _bind(repo, "us/block-14.yaml", ("\n".join(lines) + "\n").encode())
    return repo, {"source_attestation": attestation, "applied_files": [module]}


def test_the_dry_run_names_the_file_that_a_cited_text_moved_to(tmp_path, capsys):
    repo, manifest = _repo(tmp_path, _world(tmp_path))
    _manifest_repo(tmp_path, {"block-14.json": manifest})
    old = _signed(tmp_path, "rel-a", [MANUAL, STATUTES])
    new = _signed(tmp_path, "rel-b", [MANUAL, STATUTES_NEXT])
    arguments = ["--rulespec-repo", str(repo), "--corpus-path", str(tmp_path)]
    arguments += ["--from-release", str(_release_file(tmp_path, old))]
    arguments += ["--to-release", str(_release_file(tmp_path, new))]
    arguments += ["--public-key", TEST_RELEASE_PUBLIC_KEY]
    assert carry.run_corpus_attestation_carry([*arguments, "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)["manifests"]
    assert row["status"] == "carried"
    assert row["cited_successor_files"] == [[_file(STATUTES), _file(STATUTES_NEXT)]]
    assert carry.run_corpus_attestation_carry(arguments) == 0
    assert f"cited_successor_file: {_file(STATUTES_NEXT)}" in capsys.readouterr().out


def test_the_dry_run_reads_the_two_releases_from_two_folders(tmp_path, capsys):
    root, other = tmp_path / "a", tmp_path / "b"
    repo, manifest = _repo(tmp_path, _world(root))
    _manifest_repo(tmp_path, {"block-14.json": manifest})
    for scope in (MANUAL, STATUTES_NEXT):
        target = _provisions_path(other, scope)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_provisions_path(root, scope), target)
    old = _signed(root, "rel-a", [MANUAL, STATUTES])
    new = _signed(other, "rel-b", [MANUAL, STATUTES_NEXT])
    arguments = ["--rulespec-repo", str(repo), "--corpus-path", str(other)]
    arguments += ["--from-corpus-path", str(root)]
    arguments += ["--from-release", str(_release_file(root, old))]
    arguments += ["--to-release", str(_release_file(other, new))]
    arguments += ["--public-key", TEST_RELEASE_PUBLIC_KEY, "--json"]
    assert carry.run_corpus_attestation_carry(arguments) == 0
    (row,) = json.loads(capsys.readouterr().out)["manifests"]
    assert row["status"] == "carried", row["reasons"]
    assert row["cited_successor_files"] == [[_file(STATUTES), _file(STATUTES_NEXT)]]


@pytest.mark.parametrize("case", ["same", "changed", "wakes"])
def test_the_guard_carries_only_a_cited_text_with_its_twins(tmp_path, case):
    carried = case == "same"
    third = {CITED + "/9": {"body": "(9) one more.", "version": THIRD[2]}}
    texts = _statutes(texts=third if case == "wakes" else {})
    words = {CITED: "(b) Other words."} if case == "changed" else {}
    attestation = _world(tmp_path, texts, {**texts, **words})
    _write_rows(tmp_path, THIRD, _rows(THIRD, {NINTH: "Title 9."}))
    repo, manifest = _repo(tmp_path, attestation)
    old = bind_test_corpus_release(tmp_path, "rel-a", [MANUAL, STATUTES])
    later = "2026-08-01T00:00:00Z"
    new = _release(tmp_path, "rel-b", [MANUAL, STATUTES_NEXT, THIRD], later)
    base = {WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}
    opened, report = carry.open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show(base),
    )
    assert opened is not None, report
    opened.head_blob = _filesystem_head(repo)
    (repo / "block-14.json").write_text(json.dumps(manifest), encoding="utf-8")
    with carry.active_guard_carry(opened):
        accepted = carry.guard_carry_accepts(
            attestation, manifest, manifest_label="block-14.json"
        )
    assert accepted is carried, report
    assert report["carried"] == (["block-14.json"] if carried else [])
    refused = {"block-14.json": CarryStatus.CONTEXT_CHANGED.value}
    assert report["refused"] == ({} if carried else refused)
