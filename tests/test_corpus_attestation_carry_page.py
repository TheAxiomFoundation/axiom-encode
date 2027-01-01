"""The other blocks of a manual page belong to what a signed block rests on.

A manual page is stored as one row per heading. The encoder and the reviewer of
one block read the page's other blocks beside it, so the attestation carry
compares them, word for word. All texts are made up.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import CarryStatus
from axiom_encode.harness import surrounding_context
from axiom_encode.harness.evals import resolve_corpus_source_unit
from tests import test_corpus_attestation_carry_earlier as earlier
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_corpus_attestation_carry import (
    _bind,
    _real_attestation,
    _write_rows,
)
from tests.test_corpus_attestation_carry_cited import _classify, _file, _rows
from tests.test_corpus_attestation_carry_guard import (
    SWITCH,
    TOOLCHAIN,
    WORKFLOW,
    _toolchain,
)
from tests.test_corpus_attestation_carry_restates import _open

BOOK = ("us-vt", "manual", "2026-01-01-book")
BOOK_NEXT = ("us-vt", "manual", "2026-02-01-book-next")
MORE = ("us-vt", "manual", "2026-01-02-more")
MORE_NEXT = ("us-vt", "manual", "2026-02-02-more-next")
CHAPTER = "us-vt/manual/rules/24"
PAGE = f"{CHAPTER}/reports"
UNIT = f"{PAGE}/block-2"
WHERE = f"{PAGE}/block-11"
TITLE = {"body": None, "heading": "Reports of a change"}
# The signed block when its text stands in the rows below it.
IN_PARTS = {
    UNIT: {"heading": "When", "body": None},
    f"{UNIT}/a": "Report a move within ten days.",
    f"{UNIT}/b": "Report a birth within a month.",
}


def _page(**changes) -> dict:
    """A page of four blocks; ``changes`` gives a block other fields, or None."""

    texts = {
        "1": {"heading": "Who reports", "body": "A household of farm workers."},
        "2": {"heading": "When", "body": "Report a move within ten days."},
        "3": {"heading": "How", "body": "By telephone or in person."},
        "11": {"heading": "Where", "body": "At the office of the district."},
    }
    texts.update({number[1:]: fields for number, fields in changes.items()})
    return {
        f"{PAGE}/block-{number}": fields
        for number, fields in texts.items()
        if fields is not None
    }


def _with(number: str, **fields) -> dict:
    return _page(**{f"b{number}": {**_page()[f"{PAGE}/block-{number}"], **fields}})


# What changes on the page, and the blocks that the reason names.
CHANGES = {
    "a word": (_with("1", body="A household of office workers."), ["1"]),
    "a word, in the last block": (_with("11", body="At any office."), ["11"]),
    "a heading": (_with("3", heading="How, in summer"), ["3"]),
    "a word goes from the text to the heading": (
        _with("3", heading="How By", body="telephone or in person."),
        ["3"],
    ),
    "a letter goes from the text to the heading": (
        _with("3", heading="HowB", body="y telephone or in person."),
        ["3"],
    ),
    "a block more": (
        _page(b4={"heading": "Exceptions", "body": "No report in May."}),
        ["4"],
    ),
    "a block less": (_page(b3=None), ["3"]),
    "a block under another number": (
        _page(b3=None, b5=_page()[f"{PAGE}/block-3"]),
        ["3", "5"],
    ),
    "two blocks in the other order": (
        _page(b3=_page()[WHERE], b11=_page()[f"{PAGE}/block-3"]),
        ["11", "3"],
    ),
}


def _moves(root, next_texts, *, texts=None):
    """The whole page moves to a new set, with the signed block."""

    texts = {PAGE: TITLE, **(texts or _page())}
    _write_rows(root, BOOK, _rows(BOOK, texts))
    _write_rows(root, BOOK_NEXT, _rows(BOOK_NEXT, {PAGE: TITLE, **next_texts}))
    return _classify(
        root,
        _real_attestation(root, [BOOK], UNIT),
        old=[BOOK],
        new=[BOOK_NEXT],
        cited_paths=[UNIT],
    )


def _in_two_sets(root, next_texts, *, title=False, stays=False, unit=None):
    """The signed block stays in its set; the page's other blocks are in MORE.

    MORE is replaced. ``title`` puts the row of the page in it too. With ``stays``
    the last block is in the set that stays. ``unit`` is the signed block in
    other rows.
    """

    own = unit or {UNIT: _page()[UNIT]}
    if stays:
        own = {**own, WHERE: _page()[WHERE]}
    above = {PAGE: TITLE} if title else {}
    _write_rows(root, BOOK, _rows(BOOK, own))
    for scope, texts in ((MORE, _page()), (MORE_NEXT, next_texts)):
        rest = {path: row for path, row in texts.items() if path not in own}
        _write_rows(root, scope, _rows(scope, {**above, **rest}))
    return _classify(
        root,
        _real_attestation(root, [BOOK, MORE], UNIT),
        old=[BOOK, MORE],
        new=[BOOK, MORE_NEXT],
        cited_paths=[UNIT],
    )


def _reason(numbers) -> str:
    return (
        "other blocks of the unit's manual page differ between the releases: "
        + ", ".join(f"{PAGE}/block-{number}" for number in numbers)
    )


def _assert_named(verdict, numbers):
    assert verdict.status is CarryStatus.CONTEXT_CHANGED, verdict
    assert verdict.resolution_checked is True
    assert verdict.reasons == (_reason(numbers),)


# --- what stops a file ----------------------------------------------------------


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_a_page_that_moves_and_differs_in_another_block_refuses(tmp_path, change):
    texts, numbers = CHANGES[change]
    _assert_named(_moves(tmp_path, texts), numbers)


@pytest.mark.parametrize("title", [False, True], ids=["without", "with the page's row"])
@pytest.mark.parametrize("change", sorted(CHANGES))
def test_another_set_with_the_rest_of_the_page_differs(tmp_path, change, title):
    texts, numbers = CHANGES[change]
    _assert_named(_in_two_sets(tmp_path, texts, title=title), numbers)


@pytest.mark.parametrize("change", [None, *sorted(CHANGES)])
def test_a_signed_block_in_parts_is_compared_too(tmp_path, change):
    """Its text is put together from the rows below it."""

    texts, numbers = CHANGES[change] if change else (_page(), [])
    verdict = _in_two_sets(tmp_path, texts, unit=IN_PARTS)
    if change:
        _assert_named(verdict, numbers)
    else:
        assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_a_set_that_brings_a_first_other_block_refuses(tmp_path):
    """The page had one block only, so there was nothing beside it."""

    alone = {UNIT: _page()[UNIT]}
    first = {**alone, f"{PAGE}/block-1": _page()[f"{PAGE}/block-1"]}
    _assert_named(_moves(tmp_path / "a", first, texts=alone), ["1"])
    _assert_named(_moves(tmp_path / "b", alone, texts=first), ["1"])


@pytest.mark.parametrize("same", [True, False], ids=["same", "one letter"])
def test_a_page_too_long_to_show_is_compared_too(tmp_path, same):
    """The blocks differ in one letter; their length is equal."""

    long = "a" * (surrounding_context.PAGE_BLOCK_TEXT_LIMIT + 1)
    texts = _with("3", body=long)
    release = {path: row["body"] for path, row in texts.items() if path != UNIT}
    assert sum(map(len, release.values())) > surrounding_context.PAGE_BLOCK_TEXT_LIMIT
    verdict = _moves(
        tmp_path, texts if same else _with("3", body=long[1:] + "b"), texts=texts
    )
    if same:
        assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    else:
        _assert_named(verdict, ["3"])


# --- what carries ------------------------------------------------------------------


def _reversed(texts) -> dict:
    return dict(reversed(texts.items()))


ALIKE = {
    "the same": _page(),
    "the rows in another order": _reversed(_page()),
}


@pytest.mark.parametrize("case", sorted(ALIKE))
def test_a_page_that_moves_and_reads_the_same_carries(tmp_path, case):
    verdict = _moves(tmp_path, ALIKE[case])
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons
    assert verdict.successor_file == _file(BOOK_NEXT)


@pytest.mark.parametrize("stays", [False, True], ids=["one set", "both sets"])
@pytest.mark.parametrize("case", sorted(ALIKE))
def test_a_page_in_two_sets_that_reads_the_same_carries(tmp_path, case, stays):
    verdict = _in_two_sets(tmp_path, ALIKE[case], stays=stays)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_the_heading_of_the_same_page_moves_along(tmp_path):
    verdict = _in_two_sets(tmp_path, _page(), title=True)
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def test_a_page_in_two_sets_differs_in_the_set_that_was_replaced(tmp_path):
    texts, numbers = CHANGES["a word"]
    _assert_named(_in_two_sets(tmp_path, texts, stays=True), numbers)


@pytest.mark.parametrize(
    ("scope", "scope_next", "unit"),
    [
        (BOOK, BOOK_NEXT, f"{CHAPTER}/section-2"),
        (BOOK, BOOK_NEXT, PAGE),
        (("us", "statute", "2026-a"), ("us", "statute", "2026-b"), "us/statute/7/1"),
    ],
    ids=["a section of a manual", "a whole page", "a statute"],
)
def test_a_unit_that_is_no_block_has_no_other_blocks(tmp_path, scope, scope_next, unit):
    texts = {**_page(), unit: "The unit."}
    for item in (scope, scope_next):
        _write_rows(
            tmp_path,
            item,
            _rows(item, texts if "manual" in item else {unit: "The unit."}),
        )
    release = bind_test_corpus_release(tmp_path, "rel-a", [scope])
    assert carry._view_of(release).unit(unit).page_blocks == ()
    verdict = _classify(
        tmp_path,
        _real_attestation(tmp_path, [scope], unit),
        old=[scope],
        new=[scope_next],
        cited_paths=[unit],
    )
    assert verdict.status is CarryStatus.CARRIED, verdict.reasons


def _numbers(release, unit) -> list[str]:
    """The numbers of the unit's other blocks; all stand on its own page."""

    found = [path.rpartition("/block-") for path, _ in _read(release, unit)]
    assert {page for page, _, _ in found} <= {unit.rpartition("/block-")[0]}
    return [number for _, _, number in found]


def _read(release, unit):
    return carry._view_of(release).unit(unit).page_blocks


def test_a_page_below_has_its_own_blocks(tmp_path):
    below = {
        f"{PAGE}/farms/block-{number}": f"Farms, part {number}."
        for number in ("1", "2", "4")
    }
    _write_rows(tmp_path, BOOK, _rows(BOOK, {**_page(), **below}))
    release = bind_test_corpus_release(tmp_path, "rel-a", [BOOK])
    assert _numbers(release, UNIT) == ["1", "3", "11"]
    assert _numbers(release, f"{PAGE}/farms/block-2") == ["1", "4"]


@pytest.mark.parametrize("unit", [{}, IN_PARTS], ids=["one row", "in parts"])
def test_the_blocks_are_those_that_the_encoder_reads(tmp_path, unit):
    """The same paths in the same order as in the encoder's own input."""

    texts = {PAGE: TITLE, **_reversed({**_page(), **unit})}
    _write_rows(tmp_path, BOOK, _rows(BOOK, texts))
    release = bind_test_corpus_release(tmp_path, "rel-a", [BOOK])
    given = surrounding_context.surrounding_context(UNIT, release).page_blocks
    read = [path for path, _digest in _read(release, UNIT)]
    assert read == [block.citation_path for block in given]
    assert _numbers(release, UNIT) == ["1", "3", "11"]


# --- the guard ---------------------------------------------------------------------

MODULE_FILE = "us-vt/policies/rules/24/reports/block-2.yaml"
MODULE = (
    "format: rulespec/v1\nmodule:\n  source_verification:\n"
    f"    corpus_citation_path: {UNIT}\nrules: []\n"
).encode()


def _signed_page(root, next_texts):
    """A signed module on the block, and the guard's carry to the new set."""

    for scope, texts in ((BOOK, _page()), (BOOK_NEXT, next_texts)):
        _write_rows(root, scope, _rows(scope, {PAGE: TITLE, **texts}))
    repo = root / "rulespec-us"
    applied = _bind(repo, MODULE_FILE, MODULE)
    attestation = _real_attestation(root, [BOOK], UNIT)
    attestation["rulespec_root"] = "rulespec-us/us-vt"
    holder = {"source_attestation": attestation, "applied_files": [applied]}
    (repo / "block-2.json").write_text(json.dumps(holder), encoding="utf-8")
    opened, report = _open(root, repo, [BOOK_NEXT], rows=[BOOK])
    assert opened is not None, report
    return opened, report, holder


@pytest.mark.parametrize("change", [None, "a word"])
def test_the_guard_compares_the_page(tmp_path, change):
    texts = CHANGES[change][0] if change else _page()
    opened, report, holder = _signed_page(tmp_path, texts)
    with carry.active_guard_carry(opened):
        accepted = carry.guard_carry_accepts(
            holder["source_attestation"], holder, manifest_label="block-2.json"
        )
    assert accepted is (change is None)
    status = CarryStatus.CONTEXT_CHANGED.value
    assert report["refused"] == ({"block-2.json": status} if change else {})


@pytest.mark.parametrize("change", [None, "a word"])
def test_the_comparison_of_two_pins_compares_the_page(tmp_path, change):
    """The manifest names a release that is neither pin."""

    texts = CHANGES[change][0] if change else _page()
    opened, _report, holder = _signed_page(tmp_path, texts)
    attestation = {**holder["source_attestation"], "corpus_release": "rel-r"}
    with carry.active_guard_carry(opened):
        issues = carry.guard_pin_move_issues(
            attestation, holder, manifest_label="block-2.json"
        )
    assert len(issues) == (change is not None)
    assert all(_reason(["1"]) in str(issue) for issue in issues)


@pytest.mark.parametrize("change", [None, "a word"])
def test_the_carry_from_an_earlier_release_compares_the_page(tmp_path, change):
    """Signed on R; the base pin A holds the same set, and the new pin the next one."""

    corpus, repo = tmp_path / "axiom-corpus", tmp_path / "rulespec-us"
    texts = CHANGES[change][0] if change else _page()
    for scope, rows in ((BOOK, _page()), (BOOK_NEXT, texts)):
        _write_rows(corpus, scope, _rows(scope, {PAGE: TITLE, **rows}))
    releases = {
        name: earlier._local(corpus, f"rel-{name}", [scope], time)
        for name, scope, time in (
            ("r", BOOK, earlier.EARLIER),
            ("a", BOOK, earlier.OLD),
            ("b", BOOK_NEXT, earlier.NEW),
        )
    }
    applied = _bind(repo, MODULE_FILE, MODULE)
    unit = resolve_corpus_source_unit(UNIT, releases["r"])
    attestation = {
        **unit.source_attestation,
        "generation_input_sha256": hashlib.sha256(unit.body.encode()).hexdigest(),
        "rulespec_root": "rulespec-us/us-vt",
    }
    holder = {"source_attestation": attestation, "applied_files": [applied]}
    manifest = repo / earlier.LABEL
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(holder))
    world = {
        "corpus": corpus,
        "repo": repo,
        "new": releases["b"],
        "holder": holder,
        "selectors": {
            f"manifests/releases/{name}.json": earlier._selector(name, [BOOK], text)
            for name, text in (
                ("rel-a", "Successor to rel-r on the pin line."),
                ("rel-r", "First cut."),
            )
        },
        "base_files": {
            WORKFLOW: SWITCH.encode(),
            TOOLCHAIN: _toolchain(releases["a"]),
            earlier.LABEL: manifest.read_bytes(),
        },
    }
    opened, report = earlier._open(world)
    assert earlier._accepts(opened, world) is (change is None)
    assert earlier._only(report["earlier_releases"])["release"] == "rel-r"
    status = CarryStatus.CONTEXT_CHANGED.value
    assert report["refused"] == ({earlier.LABEL: status} if change else {})
