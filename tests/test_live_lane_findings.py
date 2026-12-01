"""Guard regressions for the live signing lane: rollback replay (finding 10).

Each case runs ``guard_generated_change_issues`` over a real two-commit Git
fixture (base = current main, head = the pull request in the working tree).
The fixtures reuse the ``TestGuardGenerated`` setup without inheriting its
tests.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

from tests import test_cli as _cli_tests
from tests.test_cli import (
    APPLIED_ENCODING_MANIFEST_SCHEMA,
    APPLIED_ENCODING_SIGNING_PUBLIC_KEY_ENV,
    TEST_APPLY_PUBLIC_KEY_B64,
    TEST_APPLY_SIGNING_BROKER,
    TEST_PINNED_ENCODER_IDENTITY,
    _git,
    _sha256_file,
    _signed_manifest_payload,
    guard_generated_change_issues,
)

RULE = "us/regulations/example.yaml"
MANIFEST = ".axiom/encoding-manifests/us/regulations/example.json"
OTHER_MANIFEST = ".axiom/encoding-manifests/us/regulations/example-copy.json"
HISTORICAL_ROOT_MANIFEST = ".axiom/encoding-manifests/regulations/example.json"
T1 = "2026-11-01T00:00:00+00:00"
T2 = "2026-11-02T00:00:00+00:00"
T3 = "2026-11-03T00:00:00+00:00"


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
            "applied_files": [{"path": RULE, "sha256": _sha256_file(rule)}],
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
