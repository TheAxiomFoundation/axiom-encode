"""What the signed-file guard counts as a regular file, a module and a manifest."""

import subprocess
from pathlib import Path

import pytest

from axiom_encode import cli
from tests.test_cli import (
    TEST_PINNED_ENCODER_IDENTITY,
    _test_eval_evidence_keys,  # noqa: F401 -- installs the signed fixture keys
)
from tests.test_cli import TestGuardGenerated as GuardFixture

ROOTS = tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS))
MANIFESTS = cli.APPLIED_ENCODING_MANIFEST_DIR.as_posix()
KINDS = {"link": "symbolic link", "submodule": "submodule"}
PROTECTED = (
    "us",
    "us-xx",
    "us/policies",
    "us/policies/part",
    "us/policies/part/rule.yaml",
    "us/notes/part",
    "policies",
    "policies/part",
)
STEMS = ("rule", "rule.v2", "Rule 1", "", ".", ".rule")


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repo: Path) -> str:
    _git(repo, "commit", "--allow-empty", "-m", "state")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    checkout = tmp_path / "rulespec-us"
    checkout.mkdir()
    _git(checkout, "init")
    _git(checkout, "config", "user.email", "test@example.com")
    _git(checkout, "config", "user.name", "Test User")
    (checkout / "README.md").write_text("made-up checkout\n")
    _git(checkout, "add", "README.md")
    _commit(checkout)
    return checkout


def _track(repo: Path, relative: str, kind: str) -> None:
    target = repo / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if kind == "link":
        target.symlink_to("elsewhere")
        _git(repo, "add", "--", relative)
        return
    target.mkdir()
    commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{commit},{relative}")


def _modes(base: str) -> dict[str, dict[str, object]]:
    return {
        "against a base": {"base_ref": base},
        "listed files": {"changed_files": ["README.md"]},
        "listed files against a base": {
            "base_ref": base,
            "changed_files": ["README.md"],
        },
        "all": {"all_files": True},
        "all against a base": {"all_files": True, "base_ref": base},
    }


@pytest.mark.parametrize("relative", PROTECTED)
@pytest.mark.parametrize("kind", KINDS)
def test_a_link_or_submodule_in_a_protected_folder_is_refused(repo, relative, kind):
    base = _git(repo, "rev-parse", "HEAD")
    _track(repo, relative, kind)
    _commit(repo)

    for mode, arguments in _modes(base).items():
        issues = cli.guard_generated_change_issues(
            repo, corpus_path=repo / "corpus", **arguments
        )
        assert [issue for issue in issues if "in the head;" in issue] == [
            f"{relative} is a {KINDS[kind]} in the head; "
            "protected folders must hold regular files only"
        ], (mode, issues)


@pytest.mark.parametrize("kind", KINDS)
def test_a_staged_link_or_submodule_is_refused(repo, kind):
    _track(repo, "us/policies/part", kind)

    issues = cli._guard_provenance_inventory_git_issues(
        repo, base_ref=None, head_ref="HEAD"
    )

    assert issues == [
        f"us/policies/part is a {KINDS[kind]} in the index; "
        "protected folders must hold regular files only"
    ]
    assert [issue.check for issue in issues] == ["guard:files/regular-only"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_link_or_submodule_that_the_head_removes_is_no_issue(repo, kind):
    _track(repo, "us/policies/part", kind)
    base = _commit(repo)
    _git(repo, "rm", "--cached", "--", "us/policies/part")
    _commit(repo)

    assert (
        cli._guard_provenance_inventory_git_issues(repo, base_ref=base, head_ref="HEAD")
        == []
    )


@pytest.mark.parametrize("relative", ["docs/part", "README.link", "uscode/part"])
@pytest.mark.parametrize("kind", KINDS)
def test_other_folders_may_hold_links_and_submodules(repo, relative, kind):
    _track(repo, relative, kind)
    _commit(repo)

    assert (
        cli._guard_provenance_inventory_git_issues(repo, base_ref=None, head_ref="HEAD")
        == []
    )


@pytest.mark.parametrize("stem", STEMS)
def test_the_end_of_the_name_decides_what_a_file_is(stem):
    module = Path("us/policies") / f"{stem}.yaml"
    old_module = Path("us/policies") / f"{stem}.yml"
    manifest = Path(MANIFESTS, "us/policies") / f"{stem}.json"

    assert cli._is_protected_rulespec_yaml_path(module, roots=ROOTS)
    assert cli._is_noncanonical_rulespec_yml_path(old_module, roots=ROOTS)
    assert cli._is_applied_encoding_manifest_path(manifest, roots=ROOTS)
    for directory in (
        cli.APPLIED_ENCODING_PATH_MIGRATION_RECEIPT_DIR,
        cli.APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_DIR,
    ):
        assert cli._is_auxiliary_provenance_receipt_path(directory / f"{stem}.json")
    assert cli._guard_provenance_path_case_issue(manifest) is None
    assert "canonical case" in cli._guard_provenance_path_case_issue(
        manifest.with_name(f"{stem}.JSON")
    )
    for path in (module, manifest):
        other = path.with_name(path.name + ".txt")
        assert not cli._is_protected_rulespec_yaml_path(other, roots=ROOTS)
        assert not cli._is_applied_encoding_manifest_path(other, roots=ROOTS)


def test_listing_by_folder_and_by_path_agree(repo):
    names = [stem + end for stem in STEMS for end in (".yaml", ".yml", ".json", ".txt")]
    folders = ("us/policies", "policies/part", "us/notes", f"{MANIFESTS}/us/policies")
    paths = sorted(f"{folder}/{name}" for folder in folders for name in names)
    for path in paths:
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text("made-up\n")

    for listing, by_path, count in (
        (
            cli._all_protected_rulespec_yaml_paths,
            cli._is_protected_rulespec_yaml_path,
            2 * len(STEMS),
        ),
        (
            cli._all_noncanonical_rulespec_yml_paths,
            cli._is_noncanonical_rulespec_yml_path,
            2 * len(STEMS),
        ),
        (
            cli._all_applied_encoding_manifest_paths,
            cli._is_applied_encoding_manifest_path,
            len(STEMS),
        ),
    ):
        listed = listing(repo, roots=ROOTS)
        assert listed == [path for path in paths if by_path(Path(path), roots=ROOTS)]
        assert len(listed) == count


class TestEveryNameIsChecked:
    tmp_path = GuardFixture.tmp_path
    _rulespec_toolchain = GuardFixture._rulespec_toolchain
    _source_backed_rule = GuardFixture._source_backed_rule
    _attestation = GuardFixture._attestation
    _model_manifest = GuardFixture._model_manifest
    _receipt_only_manifest = GuardFixture._receipt_only_manifest

    @pytest.fixture(autouse=True)
    def _guard_identity(self, monkeypatch):
        monkeypatch.setattr(
            cli,
            "_read_only_guard_encoder_execution_identity",
            lambda *_: TEST_PINNED_ENCODER_IDENTITY,
        )

    def _issues(self, repo, paths):
        for mode in ({"changed_files": paths}, {"all_files": True}):
            yield cli.guard_generated_change_issues(
                repo, corpus_path=self.corpus_path, **mode
            )

    @pytest.mark.parametrize("stem", STEMS)
    def test_a_manifest_without_a_signature_is_refused(self, tmp_path, stem):
        _, manifest = self._receipt_only_manifest(
            tmp_path,
            fault="unsigned",
            manifest_relative=f"{MANIFESTS}/us/regulations/{stem}.json",
        )

        for issues in self._issues(tmp_path, [manifest]):
            assert any(
                manifest in issue and "manifest signature" in issue for issue in issues
            ), issues

    @pytest.mark.parametrize("stem", STEMS)
    def test_a_module_without_a_manifest_is_refused(self, tmp_path, stem):
        self._receipt_only_manifest(tmp_path)
        module = f"us/regulations/{stem}.yaml"
        self._source_backed_rule(tmp_path / module)

        for issues in self._issues(tmp_path, [module]):
            assert any(
                issue.startswith(
                    (
                        f"{module} changed without a matching",
                        f"{module} is missing a matching",
                    )
                )
                for issue in issues
            ), issues
