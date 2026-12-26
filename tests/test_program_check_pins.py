"""New import pins in a file that the encoder didn't make (program_check.rule_files).

Each test starts from a whole signed replacement, as the encoder's own tests make it:
one page is replaced, and the files that pin it get the new pin and a record of it.
"""

from __future__ import annotations

import pytest

from axiom_encode import reviewed_replacement_pin_cascade as cascade
from axiom_encode.program_check.__main__ import refusals
from axiom_encode.program_check.change import changes
from tests import test_reviewed_replacement_pin_cascade as cascade_case
from tests import test_reviewed_replacement_pin_cascade_publication as publication
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64

REPLACED, OTHER = publication.PRIMARY, publication.IMPORTED
#: Handmade, without any record, and one that pins a file which pins the page.
HANDMADE, NO_RECORD, SECOND = publication.US, publication.NY, publication.DEEP
PINS = {
    HANDMADE: ("us_amount", REPLACED, publication.TABLE_NAME, {0: "manual"}),
    NO_RECORD: ("ny_amount", REPLACED, publication.TABLE_NAME, {}),
    SECOND: ("deep_amount", HANDMADE, "us_amount", {0: "openai", 1: "manual"}),
}
TEST_FILE = publication.US_COMPANION
ONLY_PINS = "the encoder didn't make this file, so only its import pins may change"


@pytest.fixture(autouse=True)
def lane_on(monkeypatch):
    for switch in (*publication.SWITCHES, publication.F5):
        monkeypatch.setattr(*switch, True)


def refused(landing, base: str | None = None) -> list[str]:
    """What the check says to the change from ``base`` to the files on the disk."""
    base = base or landing.base
    tree = f"{landing.commit('change')}^{{tree}}"
    merge = ("commit-tree", tree, "-p", base, "-p", "HEAD", "-m", "merge")
    head = publication.git(landing.repo, *merge)
    (step,) = changes(landing.repo, head, base)
    return refusals(step, TEST_APPLY_PUBLIC_KEY_B64)


def one(points: list[str]) -> str:
    assert len(points) == 1, points
    return points[0]


def with_one_more_byte(item):
    return publication.edited(item, item.after + b"\n")


def test_new_pins_pass_with_the_replacement(tmp_path) -> None:
    landing = publication.Landing(tmp_path, PINS)
    prior = {
        path: record[cascade.PIN_REFRESH_FIELD]["prior_owner_class"]
        for path, record in landing.refreshes.items()
    }
    assert set(prior.values()) == {cascade.OWNER_NOT_GENERATED, cascade.OWNER_NONE}
    assert refused(landing) == []


@pytest.mark.parametrize("path", [HANDMADE, NO_RECORD])
def test_a_pin_and_one_byte_are_refused(tmp_path, path) -> None:
    """The record is signed for this very content."""
    one_pin = {path: PINS[path]}
    landing = publication.Landing(tmp_path, one_pin, edit={path: with_one_more_byte})
    said = one(refused(landing))
    assert said.startswith(f"{path}: {ONLY_PINS}") and "do not replay" in said


def test_a_byte_after_signing_is_refused(tmp_path) -> None:
    landing = publication.Landing(tmp_path, PINS)
    landing.write(NO_RECORD, landing.read(NO_RECORD) + b"\n")
    assert f"{NO_RECORD}: no signed record names it" in one(refused(landing))


def test_a_new_pin_without_a_record_is_refused(tmp_path) -> None:
    landing = publication.Landing(tmp_path, PINS)
    (landing.repo / publication.canonical(NO_RECORD)).unlink()
    assert f"{NO_RECORD}: no signed record names it" in one(refused(landing))


@pytest.mark.parametrize("changed", [False, True])
def test_a_pin_to_a_file_outside_the_replacement_is_refused(tmp_path, changed) -> None:
    """Also if that file changes in the same pull request, with a record of its own."""
    old, new = (cascade_case.module([(name, [])]) for name in ("snap_j", "snap_k"))
    pins = [cascade_case.pin(raw) for raw in (old, new)]
    target = f"{publication.reference(OTHER)}#snap_j"
    before = cascade_case.module([("ny_other", [(target, pins[0])])])
    after = before.replace(pins[0].encode(), pins[1].encode())
    landing = publication.Landing(
        tmp_path, {HANDMADE: PINS[HANDMADE]}, late={NO_RECORD: before}
    )
    line = before[: before.index(pins[0].encode())].count(b"\n") + 1
    rewrite = {
        "line": line,
        "target": target,
        "target_path": OTHER,
        "old_hash": pins[0],
        "new_hash": pins[1],
    }
    binding = {
        **landing.refreshes[HANDMADE][cascade.PIN_REFRESH_FIELD],
        "pinner_path": NO_RECORD,
        "before_sha256": publication.sha(before),
        "after_sha256": publication.sha(after),
        "companion_sha256": None,
        "rewrites": [rewrite],
        "superseded_manifests": [],
        "prior_owner_class": cascade.OWNER_NONE,
    }
    signed = landing.sign(
        {cascade.PIN_REFRESH_FIELD: binding},
        tool=cascade.PIN_REFRESH_TOOL,
        files={NO_RECORD: publication.sha(after)},
    )
    landing.write(NO_RECORD, after)
    landing.put(publication.canonical(NO_RECORD), signed)
    if changed:
        landing.write(OTHER, new)
        run = landing.sign(
            {"backend": "codex"},
            tool=publication.cli.APPLIED_ENCODING_MODEL_TOOL,
            files={OTHER: publication.sha(new)},
        )
        landing.put(publication.OTHER_OWNER, run)
    said = one(refused(landing))
    assert said.startswith(f"{NO_RECORD}: {ONLY_PINS}")
    why = "is not listed" if changed else f"isn't the one of {OTHER}"
    assert why in said


def test_the_replacement_has_to_come_in_the_same_change(tmp_path) -> None:
    landing = publication.Landing(tmp_path, PINS)
    mine = (NO_RECORD, publication.canonical(NO_RECORD))
    now = {path: landing.read(path) for path in mine}
    landing.write(NO_RECORD, landing.files[NO_RECORD])
    (landing.repo / mine[1]).unlink()
    main = landing.commit("all but one file")
    for path, raw in now.items():
        landing.write(path, raw)
    assert f"no signed replacement of {REPLACED}" in one(refused(landing, main))


def test_a_file_that_pins_it_through_another_needs_that_one_too(tmp_path) -> None:
    landing = publication.Landing(tmp_path, PINS)
    landing.write(HANDMADE, landing.files[HANDMADE])
    assert f"isn't the one of {HANDMADE}" in one(refused(landing))


def test_a_changed_companion_test_is_more_than_pins(tmp_path) -> None:
    landing = publication.Landing(tmp_path, {HANDMADE: PINS[HANDMADE]})
    landing.files[TEST_FILE] = b"[]  # more\n"
    landing.write(TEST_FILE, landing.files[TEST_FILE])
    landing.put(publication.canonical(HANDMADE), landing.refresh(HANDMADE))
    said = one(refused(landing))
    assert said.startswith(f"{TEST_FILE}: {ONLY_PINS}")
    assert f"renews pins in {HANDMADE} only" in said


def test_the_record_has_to_be_the_one_that_the_replacement_lists(tmp_path) -> None:
    landing = publication.Landing(tmp_path, {HANDMADE: PINS[HANDMADE]})
    signed = landing.refresh(HANDMADE, pr=43)
    landing.put(publication.canonical(HANDMADE), signed)
    assert "is not listed" in one(refused(landing))


def test_an_unsigned_replacement_carries_no_pins(tmp_path) -> None:
    landing = publication.Landing(tmp_path, {NO_RECORD: PINS[NO_RECORD]})
    unsigned = {k: v for k, v in landing.receipt.items() if k != "signature"}
    landing.put(publication.CANONICAL, unsigned)
    points = refused(landing)
    assert any(f"no signed replacement of {REPLACED}" in point for point in points)
    assert any(point.startswith(f"{REPLACED}: no signed record") for point in points)


def test_a_new_pin_in_a_file_that_the_encoder_made_passes(tmp_path) -> None:
    pins = {HANDMADE: ("us_amount", REPLACED, publication.TABLE_NAME, {0: "openai"})}
    landing = publication.Landing(tmp_path, pins)
    prior = landing.refreshes[HANDMADE][cascade.PIN_REFRESH_FIELD]["prior_owner_class"]
    assert prior == cascade.OWNER_GENERATED
    assert refused(landing) == []
