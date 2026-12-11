"""Rule 5 of the corpus attestation carry: a unit whose provisions file left B.

The fixtures reproduce the shapes of the 2026-12 re-pin (a regulation
section file replaced by a successor that adds paragraph rows elsewhere; a
state manual file replaced by a successor in which the unit row moves and
gets another record id) with synthetic text only.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import (
    CarryStatus,
    ResolvedCitationEvidence,
    ResolvedUnitEvidence,
    SuccessorRefusal,
    classify_attestation_carry,
    corpus_view,
)
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.test_corpus_attestation_carry import (
    _real_attestation,
    _signed,
    _write_rows,
)

SECTIONS = ("us", "regulation", "2026-01-01-sections")
SUCCESSOR = ("us", "regulation", "2026-02-01-reissued")
SECOND = ("us", "regulation", "2026-02-02-second")
OTHER = ("us", "regulation", "2026-01-03-other")
MANUAL = ("us-co", "regulation", "2026-01-01-manual")
MANUAL_NEXT = ("us-co", "regulation", "2026-02-01-manual-next")
UNIT = "us/regulation/42/457/1005"
NEIGHBOR = "us/regulation/42/457/1100"
MANUAL_ROOT = "us-co/regulation/9-ccr-2503-6"
MANUAL_UNIT = MANUAL_ROOT + "/3.600.32"
BODY = "(a) A state must apply the limit.\n(b) The limit is 5 percent."


def _rows(scope, rows):
    version_root = "sources/{}/{}/{}/".format(*scope)
    return [{"source_path": version_root + "fixture-source.txt", **row} for row in rows]


def _sections(scope, body=BODY, extra=()):
    return _rows(
        scope,
        [
            {"citation_path": UNIT, "body": body, "heading": "Sec. 1005"},
            {"citation_path": NEIGHBOR, "body": "Neighbor text.", "heading": "1100"},
            *extra,
        ],
    )


def _classify(root: Path, attestation, a_scopes, b_scopes, *, views=True, cited=()):
    old = _signed(root, "rel-a", a_scopes)
    new = _signed(root, "rel-b", b_scopes)
    kwargs = {}
    if views:
        kwargs = {
            "view_a": corpus_view(root, old, [TEST_RELEASE_PUBLIC_KEY]),
            "view_b": corpus_view(root, new, [TEST_RELEASE_PUBLIC_KEY]),
        }
    return classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        cited_paths=cited,
        **kwargs,
    )


def _codes(verdict) -> set[str]:
    return {reason.split(":", 1)[0] for reason in verdict.reasons}


def _section_case(tmp_path: Path, successor_rows):
    _write_rows(tmp_path, SECTIONS, _sections(SECTIONS))
    _write_rows(tmp_path, OTHER, _rows(OTHER, [{"citation_path": "us/regulation/7/1"}]))
    attestation = _real_attestation(tmp_path, [SECTIONS, OTHER], UNIT)
    _write_rows(tmp_path, SUCCESSOR, successor_rows)
    return attestation


# --- the four real cases, by shape -------------------------------------------


def test_identical_unit_in_a_successor_file_carries(tmp_path):
    """42 CFR 457 shape: the section file is replaced by a successor that adds
    paragraph rows of other sections; the unit row is byte-identical."""

    attestation = _section_case(
        tmp_path,
        _sections(
            SUCCESSOR,
            extra=[{"citation_path": "us/regulation/7/273/4/a", "body": "(a) x"}],
        ),
    )
    verdict = _classify(
        tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER], cited=[UNIT]
    )
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.resolution_checked is True
    assert verdict.successor_file == "data/corpus/provisions/{}/{}/{}.jsonl".format(
        *SUCCESSOR
    )


def test_moved_row_with_a_new_record_id_and_ancestor_carries(tmp_path):
    """CO 9 CCR 2503-6 shape: the unit row moves to another line of the
    successor, under an identical container row, with new record ids."""

    rows = [
        {"citation_path": MANUAL_ROOT, "body": None, "heading": "Manual"},
        {"citation_path": MANUAL_ROOT + "/3.600.31", "body": "Earlier rule."},
        {"citation_path": MANUAL_UNIT, "body": "The grant is $10.", "heading": "32"},
    ]
    _write_rows(tmp_path, MANUAL, _rows(MANUAL, rows))
    attestation = _real_attestation(tmp_path, [MANUAL], MANUAL_UNIT)
    _write_rows(
        tmp_path,
        MANUAL_NEXT,
        _rows(MANUAL_NEXT, [rows[0], rows[2], rows[1]]),
    )
    verdict = _classify(tmp_path, attestation, [MANUAL], [MANUAL_NEXT])
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.successor_file.endswith(MANUAL_NEXT[2] + ".jsonl")


# --- known-bad cases that must refuse ----------------------------------------


def test_one_changed_character_refuses(tmp_path):
    attestation = _section_case(
        tmp_path, _sections(SUCCESSOR, body=BODY.replace("5 percent", "6 percent"))
    )
    verdict = _classify(tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER])
    assert verdict.status is CarryStatus.UNIT_CHANGED
    assert SuccessorRefusal.TEXT_DIFFERS.value in _codes(verdict)


def test_moved_and_changed_unit_refuses(tmp_path):
    """7 CFR 273.4 shape: the file is replaced and a footnote marker changes."""

    attestation = _section_case(
        tmp_path, _sections(SUCCESSOR, body=BODY.replace("(b) The", "(b) [1] The"))
    )
    verdict = _classify(tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER])
    assert verdict.status is CarryStatus.UNIT_CHANGED
    assert SuccessorRefusal.TEXT_DIFFERS.value in _codes(verdict)
    assert verdict.successor_file is None


def test_same_text_under_another_citation_path_refuses(tmp_path):
    attestation = _section_case(
        tmp_path,
        _rows(
            SUCCESSOR,
            [{"citation_path": "us/regulation/42/457/1006", "body": BODY}],
        ),
    )
    verdict = _classify(tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER])
    assert verdict.status is CarryStatus.UNIT_MISSING
    assert verdict.successor_file is None


def test_two_candidate_units_refuse(tmp_path):
    attestation = _section_case(tmp_path, _sections(SUCCESSOR))
    _write_rows(
        tmp_path, SECOND, _rows(SECOND, [{"citation_path": UNIT, "body": BODY}])
    )
    verdict = _classify(
        tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, SECOND, OTHER]
    )
    assert verdict.status is not CarryStatus.CARRIED
    assert verdict.successor_file is None


def test_two_candidate_files_refuse_with_their_code(tmp_path, monkeypatch):
    """The candidate count is its own condition, whatever the resolver picks."""

    attestation = _section_case(tmp_path, _sections(SUCCESSOR))
    _write_rows(tmp_path, SECOND, _rows(SECOND, [{"citation_path": UNIT, "body": "x"}]))
    old = _signed(tmp_path, "rel-a", [SECTIONS, OTHER])
    new = _signed(tmp_path, "rel-b", [SUCCESSOR, SECOND, OTHER])
    view_b = corpus_view(tmp_path, new, [TEST_RELEASE_PUBLIC_KEY])
    only_successor = corpus_view(
        tmp_path,
        _signed(tmp_path, "rel-c", [SUCCESSOR, OTHER]),
        [TEST_RELEASE_PUBLIC_KEY],
    )
    # B resolves the unit to the successor (as rel-c does), yet SECOND also
    # holds the citation.
    view_b = carry.CorpusView(
        unit=only_successor.unit,
        citation=only_successor.citation,
        row_scopes=view_b.row_scopes,
        row_citations=view_b.row_citations,
        repealed=only_successor.repealed,
        row_records=view_b.row_records,
    )
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        view_a=corpus_view(tmp_path, old, [TEST_RELEASE_PUBLIC_KEY]),
        view_b=view_b,
    )
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert SuccessorRefusal.AMBIGUOUS.value in _codes(verdict)


def test_unit_in_a_file_the_attested_release_held_is_not_a_successor(tmp_path):
    """The unit appears in OTHER, a file A already held (other bytes in B)."""

    root_a, root_b = tmp_path / "a", tmp_path / "b"
    other_a = _rows(OTHER, [{"citation_path": "us/regulation/7/1"}])
    _write_rows(root_a, SECTIONS, _sections(SECTIONS))
    _write_rows(root_a, OTHER, other_a)
    attestation = _real_attestation(root_a, [SECTIONS, OTHER], UNIT)
    old = _signed(root_a, "rel-a", [SECTIONS, OTHER])
    _write_rows(root_b, OTHER, [*other_a, *_sections(OTHER)[:1]])
    new = _signed(root_b, "rel-b", [OTHER])
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        view_a=corpus_view(root_a, old, [TEST_RELEASE_PUBLIC_KEY]),
        view_b=corpus_view(root_b, new, [TEST_RELEASE_PUBLIC_KEY]),
    )
    assert verdict.status is CarryStatus.UNIT_MISSING
    assert SuccessorRefusal.NOT_IN_LINEAGE.value in _codes(verdict)


def test_signed_input_digest_that_differs_refuses(tmp_path):
    attestation = _section_case(tmp_path, _sections(SUCCESSOR))
    attestation["generation_input_sha256"] = "0" * 64
    verdict = _classify(tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER])
    assert verdict.status is not CarryStatus.CARRIED


def test_source_document_that_differs_refuses(tmp_path):
    source = (
        tmp_path / "data/corpus/sources" / "/".join(SUCCESSOR) / "fixture-source.txt"
    )
    source.parent.mkdir(parents=True)
    source.write_text("another official document\n", encoding="utf-8")
    attestation = _section_case(tmp_path, _sections(SUCCESSOR))
    verdict = _classify(tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER])
    assert verdict.status is CarryStatus.UNIT_MISSING
    assert SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS.value in _codes(verdict)


def test_new_child_row_of_the_unit_refuses_by_the_lineage_rule(tmp_path):
    attestation = _section_case(
        tmp_path,
        _sections(SUCCESSOR, extra=[{"citation_path": UNIT + "/a", "body": "(a) A"}]),
    )
    verdict = _classify(tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER])
    assert verdict.status is not CarryStatus.CARRIED
    assert verdict.successor_file is None


def test_changed_ancestor_row_refuses_by_the_lineage_rule(tmp_path):
    rows = [
        {"citation_path": MANUAL_ROOT, "body": None, "heading": "Manual"},
        {"citation_path": MANUAL_UNIT, "body": "The grant is $10.", "heading": "32"},
    ]
    _write_rows(tmp_path, MANUAL, _rows(MANUAL, rows))
    attestation = _real_attestation(tmp_path, [MANUAL], MANUAL_UNIT)
    changed = [{**rows[0], "heading": "Manual, revised"}, rows[1]]
    _write_rows(tmp_path, MANUAL_NEXT, _rows(MANUAL_NEXT, changed))
    verdict = _classify(tmp_path, attestation, [MANUAL], [MANUAL_NEXT])
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert SuccessorRefusal.LINEAGE_ROWS_DIFFER.value in _codes(verdict)


def test_other_replaced_file_near_the_unit_still_refuses(tmp_path):
    """PR 2498's rule holds for every replaced file outside the pair."""

    _write_rows(tmp_path, SECTIONS, _sections(SECTIONS))
    _write_rows(
        tmp_path, OTHER, _rows(OTHER, [{"citation_path": UNIT + "/b", "body": "x"}])
    )
    attestation = _real_attestation(tmp_path, [SECTIONS, OTHER], UNIT)
    old = _signed(tmp_path, "rel-a", [SECTIONS, OTHER])
    _write_rows(tmp_path, SUCCESSOR, _sections(SUCCESSOR))
    _write_rows(
        tmp_path, SECOND, _rows(SECOND, [{"citation_path": UNIT + "/b", "body": "y"}])
    )
    new = _signed(tmp_path, "rel-b", [SUCCESSOR, SECOND])
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        view_a=corpus_view(tmp_path, old, [TEST_RELEASE_PUBLIC_KEY]),
        view_b=corpus_view(tmp_path, new, [TEST_RELEASE_PUBLIC_KEY]),
    )
    assert verdict.status is not CarryStatus.CARRIED


def test_without_both_corpora_a_successor_is_not_followed(tmp_path):
    attestation = _section_case(tmp_path, _sections(SUCCESSOR))
    verdict = _classify(
        tmp_path, attestation, [SECTIONS, OTHER], [SUCCESSOR, OTHER], views=False
    )
    assert verdict.status is CarryStatus.UNIT_MISSING
    assert SuccessorRefusal.NEEDS_BOTH_CORPORA.value in _codes(verdict)
    assert verdict.resolution_checked is False


# --- each digest condition on its own -----------------------------------------

_A = ("data/corpus/provisions/us/regulation/a.jsonl", "1" * 64)
_B = ("data/corpus/provisions/us/regulation/b.jsonl", "2" * 64)


def _own(file, **overrides):
    path, sha = file
    version = path.rsplit("/", 1)[1].removesuffix(".jsonl")
    row = {
        "provision_file": path,
        "provision_file_sha256": sha,
        "version": version,
        "source_path": f"sources/us/regulation/{version}/s.xml",
        "line_number": 3 if file == _A else 9,
        "record_id": f"{version}-id",
        "citation_path": UNIT,
        "jurisdiction": "us",
        "document_class": "regulation",
        "body_sha256": "c" * 64,
    }
    attestation = {
        "requested_corpus_citation_path": UNIT,
        "resolved_corpus_citation_path": UNIT,
        "provision_file": path,
        "provision_file_sha256": sha,
        "row": row,
        "resolved_text_sha256": "c" * 64,
        "source_sha256": "c" * 64,
        "expression_date": "2026-01-01",
    }
    for key, value in overrides.items():
        attestation[key] = value
    return attestation


def _evidence(file, input_sha="d" * 64, digest="e" * 64, **overrides):
    return ResolvedUnitEvidence(
        attestation=_own(file, **overrides),
        generation_input_sha256=input_sha,
        has_amendment_context=False,
        relocated_unit_digest=digest,
    )


def _changes(a, b, signed_input="d" * 64):
    signed = {**_own(_A), "generation_input_sha256": signed_input}
    return carry._successor_unit_changes(signed, a, b, carry._SuccessorPair(_A, _B))


def test_identical_evidence_has_no_change():
    assert _changes(_evidence(_A), _evidence(_B)) == []


def test_input_digest_condition_has_its_code():
    reasons = _changes(_evidence(_A), _evidence(_B, input_sha="f" * 64))
    assert {r.split(":")[0] for r in reasons} == {
        SuccessorRefusal.INPUT_DIGEST_DIFFERS.value
    }
    reasons = _changes(_evidence(_A), _evidence(_B), signed_input="f" * 64)
    assert {r.split(":")[0] for r in reasons} == {
        SuccessorRefusal.INPUT_DIGEST_DIFFERS.value
    }


def test_attestation_field_outside_the_location_has_its_code():
    reasons = _changes(_evidence(_A), _evidence(_B, expression_date="2026-02-02"))
    assert {r.split(":")[0] for r in reasons} == {
        SuccessorRefusal.UNIT_OBJECT_DIFFERS.value
    }


def test_unit_object_digest_condition_has_its_code():
    reasons = _changes(_evidence(_A), _evidence(_B, digest="9" * 64))
    assert {r.split(":")[0] for r in reasons} == {
        SuccessorRefusal.UNIT_OBJECT_DIFFERS.value
    }


def test_citation_condition_has_its_code():
    reasons = _changes(
        _evidence(_A), _evidence(_B, resolved_corpus_citation_path=NEIGHBOR)
    )
    assert SuccessorRefusal.CITATION_DIFFERS.value in {r.split(":")[0] for r in reasons}


@pytest.mark.parametrize(
    "key", ["version", "source_path", "provision_file", "provision_file_sha256"]
)
def test_a_location_that_is_not_self_consistent_is_compared(key):
    """Only a location in the row's own file is masked; anything else counts."""

    row = dict(_own(_B)["row"])
    row[key] = {
        "version": "elsewhere",
        "source_path": "sources/us/regulation/elsewhere/s.xml",
        "provision_file": _A[0],
        "provision_file_sha256": _A[1],
    }[key]
    reasons = _changes(_evidence(_A), _evidence(_B, row=row))
    assert SuccessorRefusal.UNIT_OBJECT_DIFFERS.value in {
        r.split(":")[0] for r in reasons
    }


def test_relocated_digest_masks_only_the_own_location():
    class Unit:
        def __init__(self, file, body):
            self.body = body
            self.source_attestation = _own(file)
            self.resolved_source = {"row": dict(_own(file)["row"])}

    a = carry.relocated_unit_object_digest(Unit(_A, "x"), *_A)
    assert a == carry.relocated_unit_object_digest(Unit(_B, "x"), *_B)
    assert a != carry.relocated_unit_object_digest(Unit(_B, "y"), *_B)
    assert a != carry.relocated_unit_object_digest(Unit(_B, "x"), *_A)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", "elsewhere"),
        ("source_path", "sources/us/regulation/elsewhere/s.xml"),
        ("provision_file", _A[0]),
    ],
)
def test_a_unit_row_outside_its_own_file_is_a_location_refusal(key, value):
    row = {**_own(_B)["row"], key: value}
    refused = carry._successor_pair(
        _evidence(_A),
        _evidence(_B, row=row),
        attested=None,
        target=None,
        old_files={_A[0]: _A[1]},
        new_files={_B[0]: _B[1]},
        view_b=None,
        unit_file=_A,
    )
    assert refused[0] is CarryStatus.UNIT_MISSING
    assert refused[1].startswith(SuccessorRefusal.LOCATION_INCONSISTENT.value)


# --- review follow-ups: each backed check on its own ---------------------------

_PAIR = carry._SuccessorPair(_A, _B)


def _reading(file, **overrides):
    path, sha = file
    version = path.rsplit("/", 1)[1].removesuffix(".jsonl")
    row = {
        "provision_file": path,
        "provision_file_sha256": sha,
        "version": version,
        "line_number": 4 if file == _A else 7,
        "citation_path": NEIGHBOR,
        "body_sha256": "c" * 64,
    }
    row.update(overrides.pop("row", {}))
    values = {
        "files": (file,),
        "route": (NEIGHBOR, json.dumps([row, []], sort_keys=True), "False"),
        "text_sha256": "c" * 64,
        "repealed": False,
    }
    values.update(overrides)
    return ResolvedCitationEvidence(**values)


def test_a_reading_from_the_successor_at_the_same_place_is_the_same():
    assert carry._same_reading(_reading(_A), _reading(_B), _PAIR)
    assert not carry._same_reading(_reading(_A), _reading(_B), None)


@pytest.mark.parametrize(
    "overrides",
    [
        {"text_sha256": "d" * 64},
        {"repealed": True},
        {"route": (NEIGHBOR + "/a", "[]", "False")},
        {"row": {"citation_path": UNIT}},
        {"row": {"body_sha256": "d" * 64}},
        {"files": (_B, ("data/corpus/provisions/us/regulation/c.jsonl", "3" * 64))},
    ],
)
def test_each_part_of_a_successor_reading_is_compared(overrides):
    assert not carry._same_reading(_reading(_A), _reading(_B, **overrides), _PAIR)


def test_a_successor_reading_route_flag_is_compared():
    changed = _reading(_B)
    changed = ResolvedCitationEvidence(
        files=changed.files,
        route=(changed.route[0], changed.route[1], "True"),
        text_sha256=changed.text_sha256,
        repealed=changed.repealed,
    )
    assert not carry._same_reading(_reading(_A), changed, _PAIR)


def _probe_case(tmp_path, neighbor_body):
    attestation = _section_case(
        tmp_path,
        _rows(
            SUCCESSOR,
            [
                {"citation_path": UNIT, "body": BODY, "heading": "Sec. 1005"},
                {"citation_path": NEIGHBOR, "body": neighbor_body, "heading": "1100"},
            ],
        ),
    )
    old = _signed(tmp_path, "rel-a", [SECTIONS, OTHER])
    new = _signed(tmp_path, "rel-b", [SUCCESSOR, OTHER])
    return classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        view_a=corpus_view(tmp_path, old, [TEST_RELEASE_PUBLIC_KEY]),
        view_b=corpus_view(tmp_path, new, [TEST_RELEASE_PUBLIC_KEY]),
        probe_paths=(NEIGHBOR,),
    )


def test_a_probe_row_changed_in_the_successor_refuses(tmp_path):
    verdict = _probe_case(tmp_path, "Neighbor text, changed.")
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert verdict.reasons == (f"{NEIGHBOR} reads differently in the two releases",)


def test_an_unchanged_probe_row_in_the_successor_carries(tmp_path):
    verdict = _probe_case(tmp_path, "Neighbor text.")
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_a_cited_neighbor_in_the_successor_carries(tmp_path):
    """The successor file is skipped by the byte-identity check of cited
    paths only because the pair proved it row by row."""

    attestation = _section_case(tmp_path, _sections(SUCCESSOR))
    verdict = _classify(
        tmp_path,
        attestation,
        [SECTIONS, OTHER],
        [SUCCESSOR, OTHER],
        cited=[UNIT, NEIGHBOR],
    )
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_parent_id_is_masked_only_beside_a_parent_citation_path():
    named = {"parent_id": "p-1", "parent_citation_path": MANUAL_ROOT}
    carry._relocate_row(named, *_B)
    assert named["parent_id"] == carry._RELOCATED
    assert named["parent_citation_path"] == MANUAL_ROOT
    bare = {"parent_id": "p-1"}
    carry._relocate_row(bare, *_B)
    assert bare["parent_id"] == "p-1"


def _parent_case(tmp_path, *, with_path):
    def row(parent):
        value = {
            "citation_path": MANUAL_UNIT,
            "body": "The grant is $10.",
            "parent_id": parent,
        }
        if with_path:
            value["parent_citation_path"] = MANUAL_ROOT
        return value

    _write_rows(tmp_path, MANUAL, _rows(MANUAL, [row("parent-in-a")]))
    attestation = _real_attestation(tmp_path, [MANUAL], MANUAL_UNIT)
    _write_rows(tmp_path, MANUAL_NEXT, _rows(MANUAL_NEXT, [row("parent-in-b")]))
    return _classify(tmp_path, attestation, [MANUAL], [MANUAL_NEXT])


def test_a_new_parent_id_without_a_parent_path_refuses(tmp_path):
    verdict = _parent_case(tmp_path, with_path=False)
    assert verdict.status is not CarryStatus.CARRIED
    assert SuccessorRefusal.LINEAGE_ROWS_DIFFER.value in _codes(verdict)


def test_a_new_parent_id_under_the_same_parent_path_carries(tmp_path):
    verdict = _parent_case(tmp_path, with_path=True)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def _pair_args(**overrides):
    args = {
        "attested": None,
        "target": None,
        "old_files": {_A[0]: _A[1]},
        "new_files": {_B[0]: _B[1]},
        "view_b": None,
        "unit_file": _A,
    }
    args.update(overrides)
    return args


def test_a_successor_in_another_pair_is_not_in_lineage():
    other = ("data/corpus/provisions/us/statute/b.jsonl", _B[1])
    own = _own(other, row={**_own(other)["row"], "provision_file": other[0]})
    refused = carry._successor_pair(
        _evidence(_A),
        ResolvedUnitEvidence(
            attestation=own,
            generation_input_sha256="d" * 64,
            has_amendment_context=False,
        ),
        **_pair_args(new_files={other[0]: other[1]}),
    )
    assert refused[1].startswith(SuccessorRefusal.NOT_IN_LINEAGE.value)
    assert "another (jurisdiction, document class) pair" in refused[1]


def test_a_successor_at_another_sha256_is_not_in_lineage():
    refused = carry._successor_pair(
        _evidence(_A), _evidence(_B), **_pair_args(new_files={_B[0]: "9" * 64})
    )
    assert refused[1].startswith(SuccessorRefusal.NOT_IN_LINEAGE.value)
    assert "at the resolved sha256" in refused[1]


def _releases():
    def release(file):
        version = file[0].rsplit("/", 1)[1].removesuffix(".jsonl")
        source = f"data/corpus/sources/us/regulation/{version}/s.xml"
        return SimpleNamespace(
            artifacts=[SimpleNamespace(path=source, sha256="5" * 64)]
        )

    return release(_A), release(_B)


def _rows_view(records, holders=(_B[0],)):
    return carry.CorpusView(
        unit=None,
        citation=None,
        row_scopes=None,
        row_citations=lambda path: (
            frozenset({UNIT}) if path in holders else frozenset()
        ),
        row_records=lambda path: tuple(records),
    )


def test_the_successor_must_hold_the_citation_once():
    attested, target = _releases()
    args = _pair_args(attested=attested, target=target)
    once = carry._successor_pair(
        _evidence(_A),
        _evidence(_B),
        **{**args, "view_b": _rows_view([{"citation_path": UNIT}])},
    )
    assert once == _PAIR
    twice = carry._successor_pair(
        _evidence(_A),
        _evidence(_B),
        **{**args, "view_b": _rows_view([{"citation_path": UNIT}] * 2)},
    )
    assert twice[0] is CarryStatus.CONTEXT_CHANGED
    assert twice[1].startswith(SuccessorRefusal.AMBIGUOUS.value)


def test_a_changed_repealed_status_has_its_code():
    a = _evidence(_A)
    b = ResolvedUnitEvidence(
        attestation=_own(_B),
        generation_input_sha256="d" * 64,
        has_amendment_context=False,
        relocated_unit_digest="e" * 64,
        repealed=True,
    )
    reasons = _changes(a, b)
    assert reasons == [
        SuccessorRefusal.UNIT_OBJECT_DIFFERS.value
        + ": the repealed status differ(s) beyond the row's location"
    ]


def test_the_lineage_rows_are_compared_as_sets():
    rows_a = [
        {"citation_path": UNIT, "body": "x", "version": "a"},
        {"citation_path": UNIT + "/a", "body": "y", "version": "a"},
    ]
    rows_b = [{**row, "version": "b"} for row in reversed(rows_a)]

    def views(b_rows):
        return {
            "view_a": carry.CorpusView(None, None, None, row_records=lambda p: rows_a),
            "view_b": carry.CorpusView(None, None, None, row_records=lambda p: b_rows),
        }

    assert (
        carry._successor_lineage_reasons(_PAIR, references=[UNIT], **views(rows_b))
        == []
    )
    changed = [rows_b[0], {**rows_b[1], "body": "z"}]
    reasons = carry._successor_lineage_reasons(
        _PAIR, references=[UNIT], **views(changed)
    )
    assert reasons and reasons[0].startswith(SuccessorRefusal.LINEAGE_ROWS_DIFFER.value)
