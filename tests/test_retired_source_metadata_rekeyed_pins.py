"""A stale proof pin that the cascade keeps is the same finding with a new key.

The cascade rewrites only pins that are current on the base. A pin that is
already stale keeps its bytes, and when the migration changes the target
module the validator names the target's new hash as the expected value. The
finding gate accepts that, and only that, as an unchanged finding.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from axiom_encode.harness.validator_pipeline import (
    find_proof_import_hash_consistency_issues,
)
from axiom_encode.retired_source_metadata import (
    CASCADE_REKEYED_REASON,
    RetiredSourceMetadataError,
    build_migration,
    cascade_rekeyed_findings,
    require_no_new_finding,
)
from tests.test_retired_source_metadata import (
    PRIMARY,
    TREE,
    _hash,
    _importer,
    _plan,
    _values_module,
)

MIDDLE = "us/statutes/26/importer.yaml"
STALE = "us/statutes/26/stale.yaml"
OTHER = "us/statutes/26/other.yaml"
STALE_PIN = "sha256:" + "0" * 64
# sha256 of the receipt bytes of the plain plan below, computed on main before
# this change (the build path is unchanged).
RECEIPT_SHA256 = "94d5fcfced0319eaf4d30da69a148752ccf470597d48fad84d90c8315aaacdcc"


def _stale_importer(middle: bytes) -> bytes:
    """Pins the leaf at a hash that is stale on the base, and the middle module
    at its current hash (so the cascade rewrites this file)."""

    return f"""format: rulespec/v1
imports:
  - us:statutes/26/example#amount
  - us:statutes/26/importer#result
rules:
  - name: result
    metadata:
      proof:
        atoms:
          - kind: import
            import:
              target: us:statutes/26/example#amount
              hash: {STALE_PIN}
          - kind: import
            import:
              target: us:statutes/26/importer#result
              hash: sha256:{_hash(middle)}
    versions: []
""".encode()


def _fixture():
    leaf = _values_module({"amount": 42})
    middle = _importer("us:statutes/26/example", leaf)
    base = {PRIMARY: leaf, MIDDLE: middle, STALE: _stale_importer(middle)}
    migration = build_migration(_plan(), base_tree=TREE, base_files=base)
    after = {**base, **{item.path.as_posix(): item.after for item in migration.files}}
    return migration, base, after


def _validator_findings(tmp_path: Path, tree: dict[str, bytes], label: str, path: str):
    """The validator's own findings for ``path`` on ``tree``, as gate records."""

    repo = tmp_path / label / "rulespec-us"
    for relative, raw in tree.items():
        file = repo / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
    issues = find_proof_import_hash_consistency_issues(
        tree[path].decode(), rules_file=repo / path, policy_repo_path=repo / "us"
    )
    return [
        {
            "mode": "blocking",
            "check": None,
            "subject": {},
            "expected": None,
            "message": issue,
        }
        for issue in issues
    ]


def _untyped(message: str) -> dict:
    return {
        "mode": "blocking",
        "check": None,
        "subject": {},
        "expected": None,
        "message": message,
    }


def _gate(migration, table):
    def findings(path, side):
        return table.get((path, side), [])

    return require_no_new_finding(migration, findings=findings)


@pytest.fixture
def stale(tmp_path):
    migration, base, after = _fixture()
    before_findings = _validator_findings(tmp_path, base, "base", STALE)
    after_findings = _validator_findings(tmp_path, after, "after", STALE)
    return migration, base, after, before_findings, after_findings


def test_the_fixture_is_the_ny_shape(stale):
    migration, base, after, before_findings, after_findings = stale
    # The stale file changes only through the cascade, and is no primary.
    assert sorted(item.path.as_posix() for item in migration.files) == sorted(
        [PRIMARY, MIDDLE, STALE]
    )
    assert [record["path"] for record in migration.receipt["primaries"]] == [PRIMARY]
    # Its stale pin keeps its bytes.
    assert STALE_PIN.encode() in after[STALE]
    # One finding on each side; the validator's own text, expected hash moved.
    assert len(before_findings) == len(after_findings) == 1
    leaf_base = "sha256:" + hashlib.sha256(base[PRIMARY]).hexdigest()
    leaf_after = "sha256:" + hashlib.sha256(after[PRIMARY]).hexdigest()
    assert before_findings[0]["message"].endswith(f"expected `{leaf_base}`.")
    assert after_findings[0]["message"].endswith(f"expected `{leaf_after}`.")
    assert before_findings[0]["message"].startswith("Proof import hash mismatch: ")
    # The receipt records that pair for the leaf (rewrite of the middle module).
    assert {
        (record["target_path"], record["base_target_hash"], record["replacement_hash"])
        for record in migration.receipt["cascade_rewrites"]
        if record["target_path"] == PRIMARY
    } == {(PRIMARY, leaf_base, leaf_after)}


def test_a_stale_pin_re_keyed_by_the_receipt_pair_is_the_same_finding(stale):
    migration, _, _, before_findings, after_findings = stale
    report = _gate(
        migration,
        {(STALE, "before"): before_findings, (STALE, "after"): after_findings},
    )
    entry = next(item for item in report if item["path"] == STALE)
    assert (entry["findings_before"], entry["findings_after"]) == (1, 1)
    assert [item["reason"] for item in entry["removed_findings"]] == [
        CASCADE_REKEYED_REASON
    ]


def _swap(message: str, old: str, new: str) -> str:
    assert message.count(old) == 1, (message, old)
    return message.replace(old, new)


def test_a_changed_declared_hash_is_refused(stale):
    migration, _, _, before_findings, after_findings = stale
    changed = _untyped(
        _swap(after_findings[0]["message"], STALE_PIN, "sha256:" + "1" * 64)
    )
    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _gate(
            migration, {(STALE, "before"): before_findings, (STALE, "after"): [changed]}
        )


def test_an_expected_hash_that_is_no_receipt_pair_is_refused(stale):
    migration, _, after, before_findings, after_findings = stale
    leaf_after = "sha256:" + hashlib.sha256(after[PRIMARY]).hexdigest()
    elsewhere = _untyped(
        _swap(after_findings[0]["message"], leaf_after, "sha256:" + "2" * 64)
    )
    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _gate(
            migration,
            {(STALE, "before"): before_findings, (STALE, "after"): [elsewhere]},
        )


def test_the_pair_of_another_target_is_refused(stale):
    """The expected hash moves along the middle module's pair, but the finding
    names the leaf."""

    migration, base, after, _, _ = stale
    middle_base = "sha256:" + hashlib.sha256(base[MIDDLE]).hexdigest()
    middle_after = "sha256:" + hashlib.sha256(after[MIDDLE]).hexdigest()
    template = (
        "Proof import hash mismatch: `result` proof atom 0 imports "
        f"`us:statutes/26/example#amount` with `hash: {STALE_PIN}`, expected `{{}}`."
    )
    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _gate(
            migration,
            {
                (STALE, "before"): [_untyped(template.format(middle_base))],
                (STALE, "after"): [_untyped(template.format(middle_after))],
            },
        )


@pytest.mark.parametrize("side", ["extra", "missing"])
def test_one_extra_or_one_missing_finding_is_refused(stale, side):
    migration, _, _, before_findings, after_findings = stale
    kept = _untyped("Rule `result` cites a unit that the release does not hold.")
    if side == "extra":
        table = {
            (STALE, "before"): before_findings,
            (STALE, "after"): [*after_findings, kept],
        }
        match = "2 gained, 1 gone"
    else:
        table = {
            (STALE, "before"): [*before_findings, kept],
            (STALE, "after"): after_findings,
        }
        match = "1 gained, 2 gone"
    with pytest.raises(RetiredSourceMetadataError, match=match):
        _gate(migration, table)


def test_a_re_keyed_finding_that_is_not_a_hash_finding_is_refused(stale):
    migration, base, after, _, _ = stale
    leaf_base = "sha256:" + hashlib.sha256(base[PRIMARY]).hexdigest()
    leaf_after = "sha256:" + hashlib.sha256(after[PRIMARY]).hexdigest()
    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _gate(
            migration,
            {
                (STALE, "before"): [_untyped(f"Pin of the leaf is {leaf_base}.")],
                (STALE, "after"): [_untyped(f"Pin of the leaf is {leaf_after}.")],
            },
        )


def test_a_typed_finding_is_never_re_keyed(stale):
    """A typed finding names its expected value in ``expected``; the rule
    masks only the validator's untyped message."""

    migration, base, after, before_findings, after_findings = stale
    leaf_base = "sha256:" + hashlib.sha256(base[PRIMARY]).hexdigest()
    leaf_after = "sha256:" + hashlib.sha256(after[PRIMARY]).hexdigest()

    def typed(finding, expected):
        return {**finding, "check": "proof:import/hash", "expected": expected}

    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _gate(
            migration,
            {
                (STALE, "before"): [typed(before_findings[0], leaf_base)],
                (STALE, "after"): [typed(after_findings[0], leaf_after)],
            },
        )


def test_a_primary_is_never_explained_by_a_re_keyed_pin(stale):
    """The rule reads only pure cascade importers; a primary stays strict."""

    migration, _, _, before_findings, after_findings = stale
    with pytest.raises(RetiredSourceMetadataError, match="^" + PRIMARY):
        _gate(
            migration,
            {(PRIMARY, "before"): before_findings, (PRIMARY, "after"): after_findings},
        )


def test_a_target_with_two_different_pairs_is_refused(stale):
    """Either pair alone would explain one of the two findings below; with
    both recorded for the target, neither is taken."""

    migration, base, after, before_findings, after_findings = stale
    leaf_base = "sha256:" + hashlib.sha256(base[PRIMARY]).hexdigest()
    leaf_after = "sha256:" + hashlib.sha256(after[PRIMARY]).hexdigest()
    second = "sha256:" + "3" * 64
    rewrites = [
        *migration.receipt["cascade_rewrites"],
        {
            "target_path": PRIMARY,
            "base_target_hash": leaf_base,
            "replacement_hash": second,
        },
    ]
    moved_to_second = [
        _untyped(_swap(after_findings[0]["message"], leaf_after, second))
    ]
    assert cascade_rekeyed_findings(before_findings, after_findings, rewrites) is None
    assert cascade_rekeyed_findings(before_findings, moved_to_second, rewrites) is None
    assert (
        cascade_rekeyed_findings(
            before_findings, after_findings, migration.receipt["cascade_rewrites"]
        )
        == before_findings
    )


def test_the_gate_writes_nothing_into_the_receipt(stale):
    migration, _, _, before_findings, after_findings = stale
    receipt_bytes = migration.receipt_bytes
    _gate(
        migration,
        {(STALE, "before"): before_findings, (STALE, "after"): after_findings},
    )
    assert migration.receipt_bytes == receipt_bytes


def test_the_receipt_of_a_plan_without_a_stale_pin_is_unchanged():
    """Pinned bytes: this change adds no receipt field and no operation."""

    leaf = _values_module({"amount": 42})
    base = {PRIMARY: leaf, MIDDLE: _importer("us:statutes/26/example", leaf)}
    migration = build_migration(_plan(), base_tree=TREE, base_files=base)
    assert hashlib.sha256(migration.receipt_bytes).hexdigest() == RECEIPT_SHA256


def _mismatch(atom: int, target: str, expected: str, rule: str = "result") -> dict:
    return _untyped(
        f"Proof import hash mismatch: `{rule}` proof atom {atom} imports "
        f"`{target}` with `hash: {STALE_PIN}`, expected `{expected}`."
    )


def _hashes(base, after, path):
    return (
        "sha256:" + hashlib.sha256(base[path]).hexdigest(),
        "sha256:" + hashlib.sha256(after[path]).hexdigest(),
    )


@pytest.mark.parametrize("second", ["no pair", "two pairs", "not the replacement"])
def test_a_second_stale_pin_must_move_along_its_own_pair(stale, second):
    """One valid re-key does not carry a second stale pin in the same file."""

    migration, base, after, _, _ = stale
    leaf_base, leaf_after = _hashes(base, after, PRIMARY)
    middle_base, middle_after = _hashes(base, after, MIDDLE)
    rewrites = list(migration.receipt["cascade_rewrites"])
    elsewhere = "sha256:" + "5" * 64
    if second == "no pair":
        target, old, new = (
            "us:statutes/26/other#amount",
            elsewhere,
            "sha256:" + "6" * 64,
        )
    elif second == "two pairs":
        target, old, new = (
            "us:statutes/26/other#amount",
            elsewhere,
            "sha256:" + "6" * 64,
        )
        rewrites += [
            {"target_path": OTHER, "base_target_hash": old, "replacement_hash": new},
            {
                "target_path": OTHER,
                "base_target_hash": old,
                "replacement_hash": leaf_after,
            },
        ]
    else:
        target, old, new = "us:statutes/26/importer#result", middle_base, elsewhere
        assert middle_base != middle_after
    before = [
        _mismatch(0, "us:statutes/26/example#amount", leaf_base),
        _mismatch(1, target, old),
    ]
    after_findings = [
        _mismatch(0, "us:statutes/26/example#amount", leaf_after),
        _mismatch(1, target, new),
    ]
    assert cascade_rekeyed_findings(before, after_findings, rewrites) is None
    # The first pin alone is accepted.
    assert cascade_rekeyed_findings(before[:1], after_findings[:1], rewrites) == [
        before[0]
    ]


def test_the_base_expected_hash_must_be_the_pair_base(stale):
    migration, base, after, _, _ = stale
    _, leaf_after = _hashes(base, after, PRIMARY)
    before = [_mismatch(0, "us:statutes/26/example#amount", "sha256:" + "4" * 64)]
    after_findings = [_mismatch(0, "us:statutes/26/example#amount", leaf_after)]
    assert (
        cascade_rekeyed_findings(
            before, after_findings, migration.receipt["cascade_rewrites"]
        )
        is None
    )
    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _gate(migration, {(STALE, "before"): before, (STALE, "after"): after_findings})


@pytest.mark.parametrize("wrap", ["Note: {}", "{} See the importer."])
def test_a_message_that_only_contains_the_hash_finding_is_refused(stale, wrap):
    migration, _, _, before_findings, after_findings = stale
    before = [_untyped(wrap.format(before_findings[0]["message"]))]
    after_findings = [_untyped(wrap.format(after_findings[0]["message"]))]
    assert (
        cascade_rekeyed_findings(
            before, after_findings, migration.receipt["cascade_rewrites"]
        )
        is None
    )
    with pytest.raises(RetiredSourceMetadataError, match="1 gained, 1 gone"):
        _gate(migration, {(STALE, "before"): before, (STALE, "after"): after_findings})
