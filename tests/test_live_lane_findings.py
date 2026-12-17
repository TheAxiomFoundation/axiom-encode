"""Guard regressions for the live signing lane.

Finding 10: rollback replay of an older signed owner manifest.
Finding 11: a stale old-layout owner beside a module the change touches.

Each case runs ``guard_generated_change_issues`` over a real two-commit Git
fixture (base = current main, head = the pull request in the working tree).
The fixtures reuse the ``TestGuardGenerated`` setup without inheriting its
tests.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli as _encode_cli
from tests import test_cli as _cli_tests
from tests.test_cli import (
    APPLIED_ENCODING_MANIFEST_SCHEMA,
    APPLIED_ENCODING_SIGNING_PUBLIC_KEY_ENV,
    TEST_APPLY_PUBLIC_KEY_B64,
    TEST_APPLY_SIGNING_BROKER,
    TEST_PINNED_ENCODER_IDENTITY,
    _git,
    _sha256_file,
    _sign_applied_encoding_manifest,
    _signed_manifest_payload,
    guard_generated_change_issues,
)
from tests.test_cli import (
    TEST_PINNED_ENCODER_IDENTITY as _PINNED,
)

RULE = "us/regulations/example.yaml"
COMPANION = "us/regulations/example.test.yaml"
MANIFEST = ".axiom/encoding-manifests/us/regulations/example.json"
OTHER_MANIFEST = ".axiom/encoding-manifests/us/regulations/example-copy.json"
HISTORICAL_ROOT_MANIFEST = ".axiom/encoding-manifests/regulations/example.json"
T1 = "2026-11-01T00:00:00+00:00"
T2 = "2026-11-02T00:00:00+00:00"
T3 = "2026-11-03T00:00:00+00:00"
ROOTS = tuple(sorted(_encode_cli.RULESPEC_ATOMIC_MODULE_ROOTS))


class _GuardFixtures:
    """The ``TestGuardGenerated`` fixtures and helpers, without its tests."""

    tmp_path = _cli_tests.TestGuardGenerated.tmp_path
    _rulespec_toolchain = _cli_tests.TestGuardGenerated._rulespec_toolchain
    _source_backed_rule = _cli_tests.TestGuardGenerated._source_backed_rule
    _attestation = _cli_tests.TestGuardGenerated._attestation

    def _pair(
        self,
        repo: Path,
        marker: str,
        *,
        generated_at: str | None = None,
        manifest: str = MANIFEST,
        additional_files: tuple[str, ...] = (),
    ) -> bytes:
        rule = repo / RULE
        self._source_backed_rule(rule)
        rule.write_text(rule.read_text() + f"# {marker}\n")
        target = repo / manifest
        target.parent.mkdir(parents=True, exist_ok=True)
        unsigned: dict[str, object] = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "backend": "codex",
            "source_attestation": self._attestation(),
            "applied_files": [
                {"path": path, "sha256": _sha256_file(repo / path)}
                for path in (RULE, *additional_files)
            ],
        }
        if generated_at is not None:
            unsigned["generated_at"] = generated_at
        target.write_text(json.dumps(_signed_manifest_payload(unsigned)) + "\n")
        return target.read_bytes()

    def _commit(self, repo: Path, message: str) -> str:
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", message)
        return _git(repo, "rev-parse", "HEAD").stdout.strip()

    def _guard(self, repo: Path, base_ref: str, changed: list[str]) -> list[str]:
        with (
            patch.dict(
                os.environ,
                {APPLIED_ENCODING_SIGNING_PUBLIC_KEY_ENV: TEST_APPLY_PUBLIC_KEY_B64},
            ),
            patch(
                "axiom_encode.cli._applied_encoding_manifest_verifier",
                return_value=TEST_APPLY_SIGNING_BROKER,
            ),
            patch(
                "axiom_encode.cli._read_only_guard_encoder_execution_identity",
                return_value=TEST_PINNED_ENCODER_IDENTITY,
            ),
        ):
            return guard_generated_change_issues(
                repo,
                corpus_path=self.corpus_path,
                base_ref=base_ref,
                changed_files=changed,
            )


class TestRollbackReplay(_GuardFixtures):
    """Finding 10: an older signed owner must not replace a verified one."""

    def _history(self, repo: Path, *, t1: str | None, t2: str | None):
        old_manifest = self._pair(repo, "A", generated_at=t1)
        old_rule = (repo / RULE).read_bytes()
        self._commit(repo, "pair A with M1")
        self._pair(repo, "B", generated_at=t2)
        main = self._commit(repo, "pair B with M2 (current main)")
        return main, old_rule, old_manifest

    def test_main_itself_is_accepted(self, tmp_path):
        main, _, _ = self._history(tmp_path, t1=T1, t2=T2)
        assert self._guard(tmp_path, main, [RULE, MANIFEST]) == []

    def test_restoring_an_older_signed_pair_is_refused(self, tmp_path):
        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=T1, t2=T2)
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert issues == [
            f"{MANIFEST} does not supersede the verified base owner {MANIFEST}: "
            "its signed generated_at is not later than the owner's; restoring "
            "an older signed owner needs a fresh signature"
        ]

    def test_restoring_a_pair_signed_at_the_same_time_is_refused(self, tmp_path):
        """The hand-over reproduction: both owners carry the same timestamp."""

        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=None, t2=None)
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert any("does not supersede the verified base owner" in i for i in issues)

    def test_older_owner_copied_to_another_manifest_path_is_refused(self, tmp_path):
        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=T1, t2=T2)
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).unlink()
        (repo / OTHER_MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST, OTHER_MANIFEST])
        assert any(
            i.startswith(f"{OTHER_MANIFEST} does not supersede the verified base owner")
            for i in issues
        )

    def test_older_owner_added_beside_the_unchanged_owner_is_refused(self, tmp_path):
        """The owner stays; the older manifest is added at another path."""

        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=T1, t2=T2)
        (repo / RULE).write_bytes(old_rule)
        for target in (OTHER_MANIFEST, HISTORICAL_ROOT_MANIFEST):
            copy = repo / target
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(old_manifest)
            issues = self._guard(repo, main, [RULE, target])
            assert (
                f"{target} does not supersede the verified base owner {MANIFEST}: "
                "its signed generated_at is not later than the owner's; restoring "
                "an older signed owner needs a fresh signature"
            ) in issues
            copy.unlink()

    def test_fresh_reencode_over_the_owner_is_accepted(self, tmp_path):
        repo = tmp_path
        main, _, _ = self._history(repo, t1=T1, t2=T2)
        self._pair(repo, "C", generated_at=T3)
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_fresh_signature_over_the_restored_bytes_is_accepted(self, tmp_path):
        """A deliberate revert: the old bytes with a new, later signature."""

        repo = tmp_path
        main, old_rule, _ = self._history(repo, t1=T1, t2=T2)
        self._pair(repo, "A", generated_at=T3)
        assert (repo / RULE).read_bytes() == old_rule
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_manifest_only_refresh_over_the_same_bytes_is_accepted(self, tmp_path):
        repo = tmp_path
        main, _, _ = self._history(repo, t1=T1, t2=T2)
        self._pair(repo, "B", generated_at=T3)
        assert self._guard(repo, main, [MANIFEST]) == []

    def test_new_manifest_signed_in_the_same_second_is_accepted(self, tmp_path):
        """Whole-second writers can tie; history shows the bytes are new."""

        repo = tmp_path
        main, _, _ = self._history(repo, t1=T1, t2=T2)
        self._pair(repo, "C", generated_at=T2)
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_tie_in_a_shallow_clone_fails_closed(self, tmp_path):
        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=T2, t2=T2)
        shallow = tmp_path.parent / "shallow" / "rulespec-us"
        shallow.parent.mkdir()
        subprocess.run(
            ["git", "clone", "-q", "--depth", "1", repo.as_uri(), str(shallow)],
            check=True,
        )
        (shallow / RULE).write_bytes(old_rule)
        (shallow / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(shallow, main, [RULE, MANIFEST])
        assert (
            f"{MANIFEST} cannot prove from complete Git history that it is not "
            "an earlier owner signed at the same time"
        ) in issues

    def test_unchanged_owner_is_not_compared(self, tmp_path):
        repo = tmp_path
        main, _, _ = self._history(repo, t1=T1, t2=T2)
        assert self._guard(repo, main, [MANIFEST]) == []


JURISDICTION_OWNER = "us/.axiom/encoding-manifests/regulations/example.json"
OTHER_RULE = "us-ca/regulations/example.yaml"


def _v1_owner(paths: list[str]) -> str:
    return (
        json.dumps(
            {
                "schema_version": "axiom-encode/applied-rulespec/v1",
                "backend": "manual",
                "tool": "axiom-encode sign-applied-files",
                "applied_files": [{"path": path, "sha256": "e" * 64} for path in paths],
            }
        )
        + "\n"
    )


class TestOldLayoutOwner(_GuardFixtures):
    """Finding 11: a second owner record must not survive a promotion."""

    def _base_with(self, repo: Path, files: dict[str, str]) -> str:
        for relative, text in files.items():
            target = repo / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        return self._commit(repo, "main")

    def test_jurisdiction_layout_owner_beside_a_new_module_is_refused(self, tmp_path):
        repo = tmp_path
        main = self._base_with(
            repo, {JURISDICTION_OWNER: _v1_owner(["regulations/example.yaml"])}
        )
        self._pair(repo, "new", generated_at=T1)
        assert self._guard(repo, main, [RULE, MANIFEST]) == [
            f"{RULE} has a second owner manifest {JURISDICTION_OWNER} in the "
            f"jurisdiction layout that covers {RULE}; delete the stale owner in "
            "the same change"
        ]

    def test_historical_root_owner_beside_a_new_module_is_refused(self, tmp_path):
        repo = tmp_path
        main = self._base_with(
            repo,
            {HISTORICAL_ROOT_MANIFEST: _v1_owner(["regulations/example.yaml"])},
        )
        self._pair(repo, "new", generated_at=T1)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert issues == [
            f"{RULE} has a second owner manifest {HISTORICAL_ROOT_MANIFEST} in "
            f"the historical-root layout that covers {RULE}; delete the stale "
            "owner in the same change"
        ]

    def test_reencode_of_a_module_with_a_stale_owner_is_refused(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at=T1)
        owner = repo / JURISDICTION_OWNER
        owner.parent.mkdir(parents=True)
        owner.write_text(_v1_owner(["regulations/example.test.yaml"]))
        main = self._commit(repo, "main with a stale companion owner")
        self._pair(repo, "B", generated_at=T2)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert any("us/regulations/example.test.yaml" in i for i in issues)

    def test_manifest_only_refresh_of_a_module_with_a_stale_owner_is_refused(
        self, tmp_path
    ):
        repo = tmp_path
        self._pair(repo, "A", generated_at=T1)
        owner = repo / JURISDICTION_OWNER
        owner.parent.mkdir(parents=True)
        owner.write_text(_v1_owner(["regulations/example.yaml"]))
        main = self._commit(repo, "main with a stale owner")
        self._pair(repo, "A", generated_at=T2)
        issues = self._guard(repo, main, [MANIFEST])
        assert any(i.startswith(f"{RULE} has a second owner manifest") for i in issues)

    def test_historical_root_owner_of_another_jurisdiction_is_unrelated(self, tmp_path):
        repo = tmp_path
        main = self._base_with(
            repo,
            {
                OTHER_RULE: "format: rulespec/v1\nrules: []\n",
                HISTORICAL_ROOT_MANIFEST: _v1_owner(["regulations/example.yaml"]),
            },
        )
        self._pair(repo, "new", generated_at=T1)
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_deleted_and_unrelated_entries_do_not_cover(self, tmp_path):
        repo = tmp_path
        owner = json.loads(_v1_owner(["regulations/other.yaml"]))
        owner["applied_files"].append(
            {"path": "regulations/example.yaml", "deleted": True}
        )
        main = self._base_with(repo, {JURISDICTION_OWNER: json.dumps(owner)})
        self._pair(repo, "new", generated_at=T1)
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_unreadable_old_layout_owner_fails_closed(self, tmp_path):
        repo = tmp_path
        main = self._base_with(repo, {JURISDICTION_OWNER: "{not json\n"})
        self._pair(repo, "new", generated_at=T1)
        assert self._guard(repo, main, [RULE, MANIFEST]) == [
            f"{RULE} has an owner manifest {JURISDICTION_OWNER} in the "
            "jurisdiction layout that cannot be read for coverage"
        ]

    def test_untouched_module_with_a_stale_owner_is_not_refused(self, tmp_path):
        repo = tmp_path
        main = self._base_with(
            repo,
            {
                "us/.axiom/encoding-manifests/regulations/other.json": _v1_owner(
                    ["regulations/other.yaml"]
                ),
                "us/regulations/other.yaml": "format: rulespec/v1\nrules: []\n",
            },
        )
        self._pair(repo, "new", generated_at=T1)
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_deleting_the_stale_jurisdiction_owner_in_the_same_change_passes(
        self, tmp_path
    ):
        repo = tmp_path
        main = self._base_with(
            repo, {JURISDICTION_OWNER: _v1_owner(["regulations/example.yaml"])}
        )
        self._pair(repo, "new", generated_at=T1)
        (repo / JURISDICTION_OWNER).unlink()
        assert self._guard(repo, main, [RULE, MANIFEST, JURISDICTION_OWNER]) == []

    def test_deleting_the_stale_historical_root_owner_in_the_same_change_passes(
        self, tmp_path
    ):
        repo = tmp_path
        main = self._base_with(
            repo,
            {HISTORICAL_ROOT_MANIFEST: _v1_owner(["regulations/example.yaml"])},
        )
        self._pair(repo, "new", generated_at=T1)
        (repo / HISTORICAL_ROOT_MANIFEST).unlink()
        changed = [RULE, MANIFEST, HISTORICAL_ROOT_MANIFEST]
        assert self._guard(repo, main, changed) == []

    def test_cleanup_of_a_stale_historical_root_owner_alone_passes(self, tmp_path):
        """The cleanup path for a module already on main with two owners."""

        repo = tmp_path
        self._pair(repo, "A", generated_at=T1)
        stale = repo / HISTORICAL_ROOT_MANIFEST
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text(_v1_owner(["regulations/example.yaml"]))
        main = self._commit(repo, "main with two owner records")
        stale.unlink()
        assert self._guard(repo, main, [HISTORICAL_ROOT_MANIFEST]) == []

    def test_historical_root_deletion_without_canonical_coverage_is_refused(
        self, tmp_path
    ):
        repo = tmp_path
        rule = repo / RULE
        self._source_backed_rule(rule)
        stale = repo / HISTORICAL_ROOT_MANIFEST
        stale.parent.mkdir(parents=True)
        stale.write_text(_v1_owner(["regulations/example.yaml"]))
        main = self._commit(repo, "main: the old owner is the only owner")
        stale.unlink()
        assert self._guard(repo, main, [HISTORICAL_ROOT_MANIFEST]) != []

    def test_historical_root_deletion_naming_another_module_is_refused(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at=T1)
        other = repo / "us/regulations/other.yaml"
        self._source_backed_rule(other)
        stale = repo / HISTORICAL_ROOT_MANIFEST
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text(
            _v1_owner(["regulations/example.yaml", "regulations/other.yaml"])
        )
        main = self._commit(repo, "main: the old owner also names another module")
        stale.unlink()
        assert self._guard(repo, main, [HISTORICAL_ROOT_MANIFEST]) != []

    def test_historical_root_deletion_with_a_stale_canonical_digest_is_refused(
        self, tmp_path
    ):
        repo = tmp_path
        self._pair(repo, "A", generated_at=T1)
        stale = repo / HISTORICAL_ROOT_MANIFEST
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text(_v1_owner(["regulations/example.yaml"]))
        rule = repo / RULE
        main = self._commit(repo, "main with two owner records")
        stale.unlink()
        # Changing the bytes without a new canonical signature: the canonical
        # owner no longer covers the current bytes.
        rule.write_text(rule.read_text() + "# drift\n")
        assert self._guard(repo, main, [HISTORICAL_ROOT_MANIFEST]) != []


def _reserialized(raw: bytes, variant: str) -> bytes:
    """The same signed manifest in another byte form (signature still valid)."""

    payload = json.loads(raw)
    if variant == "whitespace":
        return (json.dumps(payload, indent=4) + "\n").encode()
    if variant == "key-order":
        reordered = dict(reversed(list(payload.items())))
        return (json.dumps(reordered, separators=(",", ":")) + "\n").encode()
    if variant == "duplicate-key":
        # A parser keeps the last value: the earlier, later-looking time is
        # not what the signature binds.
        return b'{"generated_at": "2099-01-01T00:00:00+00:00", ' + raw.lstrip()[1:]
    if variant == "unicode-escape":
        return raw.replace(b"/", b"\\/").replace(b"codex", b"\\u0063odex")
    raise AssertionError(variant)


VARIANTS = ["whitespace", "key-order", "duplicate-key", "unicode-escape"]


class TestReserializedReplay(_GuardFixtures):
    """A re-serialized old owner keeps its signature; it must still be refused."""

    _history = TestRollbackReplay._history

    @pytest.mark.parametrize("variant", VARIANTS)
    @pytest.mark.parametrize("times", ["older", "equal"])
    def test_reserialized_old_owner_is_refused(self, tmp_path, variant, times):
        repo = tmp_path
        t1 = T1 if times == "older" else T2
        main, old_rule, old_manifest = self._history(repo, t1=t1, t2=T2)
        variant_bytes = _reserialized(old_manifest, variant)
        assert variant_bytes != old_manifest
        assert json.loads(variant_bytes) == json.loads(old_manifest)
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(variant_bytes)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert (
            f"{MANIFEST} does not supersede the verified base owner {MANIFEST}: "
            "its signed generated_at is not later than the owner's; restoring "
            "an older signed owner needs a fresh signature"
        ) in issues

    @pytest.mark.parametrize("variant", VARIANTS)
    def test_reserialized_old_owner_at_another_path_is_refused(self, tmp_path, variant):
        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=T2, t2=T2)
        (repo / RULE).write_bytes(old_rule)
        copy = repo / OTHER_MANIFEST
        copy.write_bytes(_reserialized(old_manifest, variant))
        issues = self._guard(repo, main, [RULE, OTHER_MANIFEST])
        assert any(
            i.startswith(f"{OTHER_MANIFEST} does not supersede the verified base owner")
            for i in issues
        )

    @pytest.mark.parametrize("variant", ["whitespace", "key-order"])
    def test_reserialized_current_owner_is_accepted(self, tmp_path, variant):
        """The same signed owner in another byte form gains no authority."""

        repo = tmp_path
        main, _, _ = self._history(repo, t1=T1, t2=T2)
        current = (repo / MANIFEST).read_bytes()
        (repo / MANIFEST).write_bytes(_reserialized(current, variant))
        assert self._guard(repo, main, [MANIFEST]) == []


class TestOldLayoutDuplicateKeys(_GuardFixtures):
    _base_with = TestOldLayoutOwner._base_with

    def test_duplicate_key_owner_fails_closed(self, tmp_path):
        repo = tmp_path
        covering = json.loads(_v1_owner(["regulations/example.yaml"]))
        text = json.dumps(covering)[:-1] + ', "applied_files": []}\n'
        main = self._base_with(repo, {JURISDICTION_OWNER: text})
        self._pair(repo, "new", generated_at=T1)
        assert self._guard(repo, main, [RULE, MANIFEST]) == [
            f"{RULE} has an owner manifest {JURISDICTION_OWNER} in the "
            "jurisdiction layout that cannot be read for coverage"
        ]

    def test_duplicate_key_historical_root_owner_is_not_deletable(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at=T1)
        stale = repo / HISTORICAL_ROOT_MANIFEST
        stale.parent.mkdir(parents=True, exist_ok=True)
        text = _v1_owner(["regulations/example.yaml"]).rstrip()
        stale.write_text(text[:-1] + ', "applied_files": []}\n')
        main = self._commit(repo, "main with a duplicate-key stale owner")
        stale.unlink()
        assert self._guard(repo, main, [HISTORICAL_ROOT_MANIFEST]) != []


SUPERSEDE = (
    "does not supersede the verified base owner {owner}: its signed "
    "generated_at is not later than the owner's; restoring an older signed "
    "owner needs a fresh signature"
)


class TestRetainedCompanion(_GuardFixtures):
    @pytest.mark.parametrize(
        ("signed_at", "list_companion", "companion_only_owner", "expected"),
        [
            pytest.param(T3, True, False, [], id="fresh-signature"),
            pytest.param(
                T1,
                True,
                False,
                [f"{MANIFEST} " + SUPERSEDE.format(owner=MANIFEST)],
                id="older-signature",
            ),
            pytest.param(
                T3,
                False,
                False,
                [f"{COMPANION} loses verified provenance from a changed base receipt"],
                id="omitted-companion",
            ),
            pytest.param(
                T1,
                True,
                True,
                [
                    f"{MANIFEST} " + SUPERSEDE.format(owner=OTHER_MANIFEST),
                    f"{MANIFEST} " + SUPERSEDE.format(owner=MANIFEST),
                ],
                id="older-signature-companion-only-base-owner",
            ),
        ],
    )
    def test_reencode_with_retained_companion(
        self, tmp_path, signed_at, list_companion, companion_only_owner, expected
    ):
        companion = tmp_path / COMPANION
        companion.parent.mkdir(parents=True)
        companion_bytes = b"[]\n"
        companion.write_bytes(companion_bytes)
        base_manifest = self._pair(
            tmp_path, "base", generated_at=T2, additional_files=(COMPANION,)
        )
        other_owner = tmp_path / OTHER_MANIFEST
        if companion_only_owner:
            # This base owner overlaps the re-encode only through the companion.
            payload = json.loads(base_manifest)
            payload["applied_files"] = [
                {"path": COMPANION, "sha256": _sha256_file(companion)}
            ]
            _sign_applied_encoding_manifest(payload, TEST_APPLY_SIGNING_BROKER)
            other_owner.write_text(json.dumps(payload) + "\n")
        main = self._commit(tmp_path, "base with a signed rule and companion")

        self._pair(
            tmp_path,
            "re-encode",
            generated_at=signed_at,
            additional_files=(COMPANION,) if list_companion else (),
        )
        changed = [RULE, MANIFEST]
        if companion_only_owner:
            other_owner.unlink()
            changed.append(OTHER_MANIFEST)
        assert companion.read_bytes() == companion_bytes
        assert self._guard(tmp_path, main, changed) == expected


class TestOwnerIndexAndSingleOwner(_GuardFixtures):
    """Review of #2413: owners at any manifest path, one signed owner per file."""

    _history = TestRollbackReplay._history

    def test_pure_move_then_restore_in_a_second_change_is_refused(self, tmp_path):
        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=T1, t2=T2)
        current = (repo / MANIFEST).read_bytes()
        (repo / MANIFEST).unlink()
        (repo / OTHER_MANIFEST).write_bytes(current)
        assert self._guard(repo, main, [MANIFEST, OTHER_MANIFEST]) == []
        moved = self._commit(repo, "owner moved, same signed bytes")
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, moved, [RULE, MANIFEST])
        assert f"{MANIFEST} " + SUPERSEDE.format(owner=OTHER_MANIFEST) in issues

    def test_move_and_restore_in_one_change_is_refused(self, tmp_path):
        repo = tmp_path
        main, old_rule, old_manifest = self._history(repo, t1=T1, t2=T2)
        (repo / OTHER_MANIFEST).write_bytes((repo / MANIFEST).read_bytes())
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST, OTHER_MANIFEST])
        assert f"{MANIFEST} " + SUPERSEDE.format(owner=MANIFEST) in issues

    def test_restore_over_an_owner_at_a_noncanonical_path_is_refused(self, tmp_path):
        repo = tmp_path
        old_manifest = self._pair(repo, "A", generated_at=T1)
        old_rule = (repo / RULE).read_bytes()
        self._commit(repo, "A at the canonical path")
        (repo / MANIFEST).unlink()
        self._pair(repo, "B", generated_at=T2, manifest=OTHER_MANIFEST)
        main = self._commit(repo, "B owned at another path")
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert f"{MANIFEST} " + SUPERSEDE.format(owner=OTHER_MANIFEST) in issues

    def test_newer_second_owner_beside_the_canonical_owner_is_refused(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "B", generated_at=T2)
        main = self._commit(repo, "main")
        canonical = (repo / MANIFEST).read_bytes()
        self._pair(repo, "C", generated_at=T3, manifest=OTHER_MANIFEST)
        (repo / MANIFEST).write_bytes(canonical)
        issues = self._guard(repo, main, [RULE, OTHER_MANIFEST])
        assert (
            f"{RULE} is claimed by more than one signed owner manifest "
            f"({OTHER_MANIFEST}, {MANIFEST}); keep exactly one"
        ) in issues

    def test_copy_of_the_current_owner_beside_it_is_refused(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "B", generated_at=T2)
        main = self._commit(repo, "main")
        (repo / OTHER_MANIFEST).write_bytes((repo / MANIFEST).read_bytes())
        issues = self._guard(repo, main, [OTHER_MANIFEST])
        assert any("more than one signed owner manifest" in i for i in issues)

    def test_fresh_owner_at_another_path_in_the_same_second_is_accepted(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at=T2)
        main = self._commit(repo, "owner at t2")
        (repo / MANIFEST).unlink()
        self._pair(repo, "C", generated_at=T2, manifest=OTHER_MANIFEST)
        issues = self._guard(repo, main, [RULE, MANIFEST, OTHER_MANIFEST])
        assert not any("does not supersede" in i for i in issues)


class TestSigningTimeBounds(_GuardFixtures):
    _history = TestRollbackReplay._history

    def test_microsecond_owner_then_whole_second_claimant_is_a_tie(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at="2026-11-02T00:00:00.700000+00:00")
        main = self._commit(repo, "owner")
        self._pair(repo, "B", generated_at="2026-11-02T00:00:00+00:00")
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_whole_second_owner_then_microsecond_claimant_is_a_tie(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at="2026-11-02T00:00:00+00:00")
        main = self._commit(repo, "owner")
        self._pair(repo, "B", generated_at="2026-11-02T00:00:00.400000+00:00")
        assert self._guard(repo, main, [RULE, MANIFEST]) == []

    def test_replay_within_the_same_second_is_refused(self, tmp_path):
        repo = tmp_path
        # A whole-second record and a microsecond record in the same second
        # tie; history shows the claimant stood at the path before.
        main, old_rule, old_manifest = self._history(
            repo,
            t1="2026-11-02T00:00:00+00:00",
            t2="2026-11-02T00:00:00.100000+00:00",
        )
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert f"{MANIFEST} " + SUPERSEDE.format(owner=MANIFEST) in issues

    def test_claimant_in_the_next_second_is_compared_strictly(self, tmp_path):
        repo = tmp_path
        main, old_rule, old_manifest = self._history(
            repo,
            t1="2026-11-02T00:00:00.900000+00:00",
            t2="2026-11-02T00:00:01+00:00",
        )
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert f"{MANIFEST} " + SUPERSEDE.format(owner=MANIFEST) in issues

    def test_new_owner_signed_in_the_future_is_refused(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at="2099-01-01T00:00:00+00:00")
        issues = self._guard(
            repo,
            _git(repo, "rev-parse", "HEAD").stdout.strip(),
            [
                RULE,
                MANIFEST,
            ],
        )
        assert issues == [
            f"{MANIFEST} is signed in the future (generated_at "
            "2099-01-01T00:00:00+00:00); a new owner may not be dated more than "
            "one hour after the guard's clock"
        ]


class TestCleanupAfterPinMoves(_GuardFixtures):
    """Rollout: the canonical owner was signed by an encoder before the pin."""

    def _two_owner_main(self, repo: Path) -> str:
        self._pair(repo, "A", generated_at=T1)
        stale = repo / HISTORICAL_ROOT_MANIFEST
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text(_v1_owner(["regulations/example.yaml"]))
        return self._commit(repo, "main with two owner records")

    def _guard_moved_pin(self, repo: Path, base: str, changed: list[str]):
        moved = dict(_PINNED, commit="c" * 40)
        with patch("tests.test_live_lane_findings.TEST_PINNED_ENCODER_IDENTITY", moved):
            return self._guard(repo, base, changed)

    def test_cleanup_passes_after_the_pin_moved(self, tmp_path):
        repo = tmp_path
        main = self._two_owner_main(repo)
        (repo / HISTORICAL_ROOT_MANIFEST).unlink()
        assert self._guard_moved_pin(repo, main, [HISTORICAL_ROOT_MANIFEST]) == []

    def test_cleanup_with_drifted_bytes_is_refused_after_the_pin_moved(self, tmp_path):
        repo = tmp_path
        main = self._two_owner_main(repo)
        (repo / HISTORICAL_ROOT_MANIFEST).unlink()
        rule = repo / RULE
        rule.write_text(rule.read_text() + "# drift\n")
        assert self._guard_moved_pin(repo, main, [HISTORICAL_ROOT_MANIFEST]) == [
            f"{HISTORICAL_ROOT_MANIFEST} at the immutable base is not an "
            "encoder apply manifest"
        ]

    def test_cleanup_with_a_tampered_canonical_owner_is_refused(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "A", generated_at=T1)
        payload = json.loads((repo / MANIFEST).read_text())
        payload["model"] = "changed after signing"
        (repo / MANIFEST).write_text(json.dumps(payload) + "\n")
        stale = repo / HISTORICAL_ROOT_MANIFEST
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text(_v1_owner(["regulations/example.yaml"]))
        main = self._commit(repo, "main: canonical owner does not verify")
        stale.unlink()
        assert self._guard_moved_pin(repo, main, [HISTORICAL_ROOT_MANIFEST]) != []


class TestReviewRound2(_GuardFixtures):
    """Review round 2 of #2413."""

    _history = TestRollbackReplay._history
    _base_with = TestOldLayoutOwner._base_with

    def test_rule2_ignores_shared_metadata_listed_by_two_replacements(self, tmp_path):
        """Rule level: two signed replacement manifests list the waiver file.

        A complete legacy-replacement fixture is not built here; the rule is
        called as the guard calls it once nothing else refused.
        """

        repo = tmp_path
        waivers = repo / "known-validation-gaps.yaml"
        waivers.write_text("gaps: []\n")

        def replacement(manifest: str, rule: str, generated_at: str) -> None:
            target = repo / rule
            self._source_backed_rule(target)
            out = repo / manifest
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(
                    _signed_manifest_payload(
                        {
                            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
                            "tool": (
                                "axiom-encode encode --apply "
                                "--replace-legacy-rulespec-path"
                            ),
                            "generated_at": generated_at,
                            "applied_files": [
                                {"path": rule, "sha256": _sha256_file(target)},
                                {
                                    "path": "known-validation-gaps.yaml",
                                    "sha256": _sha256_file(waivers),
                                },
                            ],
                        }
                    )
                )
                + "\n"
            )

        replacement(
            ".axiom/encoding-manifests/us/regulations/a.json",
            "us/regulations/a.yaml",
            T1,
        )
        waivers.write_text("gaps: [x]\n")
        replacement(
            ".axiom/encoding-manifests/us/regulations/b.json",
            "us/regulations/b.yaml",
            T2,
        )
        changed = [
            "us/regulations/b.yaml",
            ".axiom/encoding-manifests/us/regulations/b.json",
            "known-validation-gaps.yaml",
        ]
        with patch(
            "axiom_encode.cli._applied_encoding_manifest_verifier",
            return_value=TEST_APPLY_SIGNING_BROKER,
        ):
            assert (
                _encode_cli._guard_single_signed_owner_issues(
                    repo, changed=changed, roots=ROOTS
                )
                == []
            )

    def test_rule2_ignores_a_v1_record_of_the_same_file(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "C", generated_at=T3)
        (repo / OTHER_MANIFEST).write_text(_v1_owner([RULE]))
        with patch(
            "axiom_encode.cli._applied_encoding_manifest_verifier",
            return_value=TEST_APPLY_SIGNING_BROKER,
        ):
            assert (
                _encode_cli._guard_single_signed_owner_issues(
                    repo, changed=[RULE, MANIFEST, OTHER_MANIFEST], roots=ROOTS
                )
                == []
            )

    def test_rule2_ignores_a_record_signed_with_another_key(self, tmp_path):
        """No retired-key fixture exists; a record signed with an unknown
        Ed25519 key fails the current key in exactly the same way."""

        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        repo = tmp_path
        self._pair(repo, "B", generated_at=T2)
        main = self._commit(repo, "main")
        other = json.loads((repo / MANIFEST).read_text())
        unsigned = dict(other)
        unsigned.pop("signature")
        key = Ed25519PrivateKey.generate()
        value = key.sign(
            _encode_cli._unsigned_applied_encoding_manifest_bytes(unsigned)
        )
        other["signature"] = dict(
            other["signature"],
            value=base64.b64encode(value).decode("ascii"),
        )
        (repo / OTHER_MANIFEST).write_text(json.dumps(other) + "\n")
        with patch(
            "axiom_encode.cli._applied_encoding_manifest_verifier",
            return_value=TEST_APPLY_SIGNING_BROKER,
        ):
            assert (
                _encode_cli._guard_single_signed_owner_issues(
                    repo, changed=[OTHER_MANIFEST], roots=ROOTS
                )
                == []
            )
        del main

    def test_rule2_refuses_two_signed_owners_with_the_rule_message(self, tmp_path):
        repo = tmp_path
        self._pair(repo, "B", generated_at=T2)
        main = self._commit(repo, "main")
        (repo / OTHER_MANIFEST).write_bytes((repo / MANIFEST).read_bytes())
        assert self._guard(repo, main, [OTHER_MANIFEST]) == [
            f"{RULE} is claimed by more than one signed owner manifest "
            f"({OTHER_MANIFEST}, {MANIFEST}); keep exactly one"
        ]

    def test_tie_needs_a_whole_second_record(self, tmp_path):
        """Both records carry fractions: compared strictly (the third-path case).

        M1 stood only at another path, so history at the two compared paths
        would not have caught it.
        """

        repo = tmp_path
        old_manifest = self._pair(
            repo,
            "A",
            generated_at="2026-11-02T00:00:00.100000+00:00",
            manifest=OTHER_MANIFEST,
        )
        old_rule = (repo / RULE).read_bytes()
        self._commit(repo, "M1 at another path")
        (repo / OTHER_MANIFEST).unlink()
        self._pair(repo, "B", generated_at="2026-11-02T00:00:00.900000+00:00")
        main = self._commit(repo, "M2 at the canonical path")
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        issues = self._guard(repo, main, [RULE, MANIFEST])
        assert f"{MANIFEST} " + SUPERSEDE.format(owner=MANIFEST) in issues

    def test_unverifiable_signed_label_owner_is_refused_by_rule_1(self, tmp_path):
        repo = tmp_path
        main0, old_rule, old_manifest = self._history(repo, t1=T1, t2=T2)
        current = json.loads((repo / MANIFEST).read_text())
        current.pop("backend", None)
        current["tool"] = _encode_cli.RETIRED_SOURCE_METADATA_TOOL
        current["generated_at"] = T3
        _sign_applied_encoding_manifest(current, TEST_APPLY_SIGNING_BROKER)
        (repo / MANIFEST).write_text(json.dumps(current) + "\n")
        main = self._commit(repo, "owner with a contract the base reader refuses")
        (repo / RULE).write_bytes(old_rule)
        (repo / MANIFEST).write_bytes(old_manifest)
        with patch(
            "axiom_encode.cli._applied_encoding_manifest_verifier",
            return_value=TEST_APPLY_SIGNING_BROKER,
        ):
            issues = _encode_cli._guard_owner_rollback_issues(
                repo,
                changed=[RULE, MANIFEST],
                base_ref=main,
                head_ref="HEAD",
                historical_head_ref="HEAD",
                retrospective=False,
                base_tree_cache={},
                roots=ROOTS,
            )
        assert issues == [
            f"{MANIFEST} displaces the base owner {MANIFEST}, whose signature or "
            "contract cannot be verified; it cannot be ordered, so the change "
            "is refused"
        ]
        del main0


class TestFutureBound(_GuardFixtures):
    def _at(self, repo: Path, minutes: int) -> list[str]:
        from datetime import datetime, timedelta, timezone

        when = (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()
        self._pair(repo, "A", generated_at=when)
        head = _git(repo, "rev-parse", "HEAD").stdout.strip()
        return self._guard(repo, head, [RULE, MANIFEST])

    def test_owner_dated_59_minutes_ahead_is_accepted(self, tmp_path):
        assert self._at(tmp_path, 59) == []

    def test_owner_dated_61_minutes_ahead_is_refused(self, tmp_path):
        issues = self._at(tmp_path, 61)
        assert len(issues) == 1 and issues[0].startswith(
            f"{MANIFEST} is signed in the future"
        )
