"""I6: the signed class admits only one whole deterministic migration."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from base64 import b64encode
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import axiom_encode.cli as cli
from axiom_encode import __version__
from axiom_encode.corpus_resolver import CorpusResolutionError
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA,
    RECEIPT_DIR,
    RETIRED_LAYOUT_FINDINGS,
    RetiredSourceMetadataError,
    canonical_json_bytes,
    receipt_identity_sha256,
)
from scripts.provision_verification_supervisor import _install_trusted_git_wrapper
from tests.environment_assertions import (
    Names,
    environment_variable,
    hides_environment,
    raising,
)
from tests.signing_broker_fixtures import SigningBrokerFixture
from tests.test_cli import (
    TEST_VALIDATION_WAIVER_SHA256,
    _bind_test_corpus_release,
)
from tests.test_cli import TestGuardGenerated as _GuardFixtures

PRIMARY = "us/statutes/26/25A.yaml"
COMPANION = "us/statutes/26/25A.test.yaml"
IMPORTER = "us/policies/importer.yaml"
WAIVER = TEST_VALIDATION_WAIVER_SHA256
ENCODER = {
    "repository": cli.APPLIED_ENCODING_OFFICIAL_REPOSITORY,
    "commit": "a" * 40,
    "version": __version__,
}
PROVENANCE = {
    "root": "/repo/axiom-encode",
    "commit": ENCODER["commit"],
    "dirty_tracked": False,
    "version": __version__,
    "version_commit": "b" * 40,
    "identity_source": "git",
}
PRIVATE = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
BROKER = SigningBrokerFixture(
    apply_private_key=b64encode(bytes(range(32))).decode(),
    apply_public_key=b64encode(
        PRIVATE.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    ).decode(),
)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=Names(cli._rulespec_migration_git_environment()),
    ).stdout.strip()


@pytest.fixture(params=["clean", "foreign", "missing"])
def ambient_git(tmp_path, monkeypatch, request):
    for name in tuple(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name, raising=False)
    if request.param == "clean":
        return
    foreign = tmp_path / "foreign"
    if request.param == "foreign":
        foreign.mkdir()
        git(foreign, "init")
        git(
            foreign,
            "-c",
            "user.name=Foreign checkout",
            "-c",
            "user.email=foreign@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "foreign history",
        )
    monkeypatch.setenv("GIT_DIR", str(foreign / ".git"))


@pytest.mark.parametrize("all_files", [False, True], ids=["explicit_files", "all"])
def test_guard_gitless_default_refs_run_worktree_verification(
    checkout, monkeypatch, ambient_git, all_files
):
    shutil.rmtree(checkout.repo / ".git")
    calls = []
    real_run = subprocess.run

    @hides_environment
    def capture(command, **kwargs):
        calls.append(command)
        return real_run(command, **kwargs)

    monkeypatch.setattr(cli.subprocess, "run", capture)
    assert (
        cli.guard_generated_change_issues(
            checkout.repo,
            corpus_path=checkout.args.corpus_path,
            changed_files=[],
            all_files=all_files,
        )
        == []
    )
    assert not any(command[-1] == "HEAD^{commit}" for command in calls), calls


@pytest.mark.parametrize("argument", ["base_ref", "head_ref"])
def test_guard_gitless_explicit_refs_are_refused(checkout, ambient_git, argument):
    shutil.rmtree(checkout.repo / ".git")
    ref = "HEAD" if argument == "base_ref" else "reviewed-head"
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=[],
        **{argument: ref},
    )
    assert issues == [
        f"Cannot resolve guard {argument} {ref!r} without a Git repository"
    ]


def test_guard_gitless_retrospective_is_refused(checkout, ambient_git):
    shutil.rmtree(checkout.repo / ".git")
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=[],
        retrospective=True,
    )
    assert issues == ["Retrospective guard requires a Git repository to freeze history"]


@pytest.mark.parametrize("git_entry", ["malformed", "dangling_symlink"])
def test_guard_damaged_git_metadata_does_not_enable_gitless_fallback(
    tmp_path, git_entry
):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    if git_entry == "malformed":
        (repo / ".git").write_text("gitdir: missing\n")
    else:
        (repo / ".git").symlink_to(repo / "missing")
    issues = cli.guard_generated_change_issues(
        repo, corpus_path=tmp_path / "corpus", changed_files=[]
    )
    assert len(issues) == 1
    assert issues[0].startswith("Cannot inspect guard Git repository:"), issues


def test_guard_git_probe_refusal_does_not_enable_gitless_fallback(
    tmp_path, monkeypatch
):
    @hides_environment
    def refuse(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 128, b"", b"fatal: detected dubious ownership in repository"
        )

    monkeypatch.setattr(cli.subprocess, "run", refuse)
    issues = cli.guard_generated_change_issues(
        tmp_path, corpus_path=tmp_path / "corpus", changed_files=[]
    )
    assert issues == [
        "Cannot inspect guard Git repository: "
        "fatal: detected dubious ownership in repository"
    ]


@pytest.mark.parametrize("git_checkout", [False, True], ids=["gitless", "git"])
@pytest.mark.parametrize("all_files", [False, True], ids=["diff", "all_with_base"])
@pytest.mark.parametrize("argument", ["base_ref", "head_ref"])
@pytest.mark.parametrize(
    "ref",
    ["--output=guard-output", "-p", "--ext-diff", "--no-index"]
    + [f"HEAD{control}" for control in ("\x00", "\n", "\r", "\t", "\x7f", "\x85")],
)
def test_guard_ref_arguments_cannot_be_git_options(
    checkout, monkeypatch, git_checkout, all_files, argument, ref
):
    if not git_checkout:
        shutil.rmtree(checkout.repo / ".git")
    calls = []
    real_run = subprocess.run

    @hides_environment
    def capture(command, **kwargs):
        calls.append(command)
        return real_run(command, **kwargs)

    monkeypatch.setattr(cli.subprocess, "run", capture)
    options = {"base_ref": checkout.base, "head_ref": "HEAD"}
    options[argument] = ref
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=all_files,
        **options,
    )
    assert any(f"Invalid guard {argument}" in issue for issue in issues), issues
    assert not (checkout.repo / "guard-output").exists()
    assert all(
        not any(
            value == ref or value.startswith((ref + "^", ref + ":"))
            for value in command
        )
        for command in calls
    ), calls


@pytest.mark.parametrize("all_files", [False, True], ids=["diff", "all_with_base"])
def test_guard_freezes_symbolic_refs_before_transaction_queries(
    checkout, capsys, monkeypatch, ambient_git, all_files
):
    migrate(checkout, capsys)
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "signed migration")
    head = git(checkout.repo, "rev-parse", "HEAD")
    git(checkout.repo, "branch", "guard-base", checkout.base)
    git(checkout.repo, "tag", "-a", "guard-head", "-m", "migration head")
    calls = []
    real_run = subprocess.run

    @hides_environment
    def capture(command, **kwargs):
        calls.append(command)
        result = real_run(command, **kwargs)
        if command[-1] == "guard-head^{commit}":
            # Both names move after resolution; queries must use the snapshot.
            git(checkout.repo, "update-ref", "refs/heads/guard-base", head)
            git(checkout.repo, "update-ref", "refs/tags/guard-head", checkout.base)
        return result

    monkeypatch.setattr(cli.subprocess, "run", capture)
    assert (
        cli.guard_generated_change_issues(
            checkout.repo,
            corpus_path=checkout.args.corpus_path,
            base_ref="guard-base",
            head_ref="guard-head",
            all_files=all_files,
        )
        == []
    )
    resolutions = [command for command in calls if "rev-parse" in command]
    for name in ("guard-base", "guard-head"):
        assert sum(command[-1] == f"{name}^{{commit}}" for command in resolutions) == 1
        assert all(
            command[-4:]
            == ["rev-parse", "--verify", "--end-of-options", f"{name}^{{commit}}"]
            for command in resolutions
            if command[-1] == f"{name}^{{commit}}"
        )
    diffs = [command for command in calls if "diff" in command]
    assert diffs
    for command in diffs:
        boundary = command.index("--end-of-options")
        assert command[-1] == "--"
        assert command[boundary + 1 : -1] in ([checkout.base, head], [head])


def test_guard_resolves_identical_base_and_head_once(checkout, monkeypatch):
    calls = []
    real_run = subprocess.run

    @hides_environment
    def capture(command, **kwargs):
        calls.append(command)
        return real_run(command, **kwargs)

    monkeypatch.setattr(cli.subprocess, "run", capture)
    assert (
        cli.guard_generated_change_issues(
            checkout.repo,
            corpus_path=checkout.args.corpus_path,
            base_ref="HEAD",
            head_ref="HEAD",
        )
        == []
    )
    resolutions = [command for command in calls if command[-1] == "HEAD^{commit}"]
    assert len(resolutions) == 1
    assert resolutions[0][-4:] == [
        "rev-parse",
        "--verify",
        "--end-of-options",
        "HEAD^{commit}",
    ]


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.name", "Migration test")
    git(repo, "config", "user.email", "migration@example.com")
    corpus = tmp_path / "axiom-corpus"
    release = _bind_test_corpus_release(repo, corpus, body="test source\n")
    fixtures = _GuardFixtures()
    fixtures.source_attestation = resolve_corpus_source_unit(
        "us/statute/26/1", release
    ).source_attestation
    fixtures.source_attestation["generation_input_sha256"] = (
        fixtures.source_attestation["resolved_text_sha256"]
    )
    fixtures.source_attestation["rulespec_root"] = "rulespec-us/us"
    source_sha256 = fixtures.source_attestation["source_sha256"]
    source = repo / PRIMARY
    source.parent.mkdir(parents=True)
    source.write_text(f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/statute/26/1
    source_sha256: {source_sha256}
    values:
      rate: 0.2
rules: []
""")
    (repo / COMPANION).write_text("tests: []\n")
    importer = repo / IMPORTER
    importer.parent.mkdir(parents=True)
    importer.write_text(f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/statute/26/1
    source_sha256: {source_sha256}
rules:
  - name: imported
    metadata:
      proof:
        atoms:
          - kind: import
            import:
              target: us:statutes/26/25A#amount
              hash: sha256:{hashlib.sha256(source.read_bytes()).hexdigest()}
""")
    owners = {}
    for relative, files in (
        (PRIMARY, [PRIMARY, COMPANION]),
        (IMPORTER, [IMPORTER]),
    ):
        payload = fixtures._model_manifest(
            [
                {
                    "path": path,
                    "sha256": hashlib.sha256((repo / path).read_bytes()).hexdigest(),
                }
                for path in files
            ]
        )
        cli._sign_applied_encoding_manifest(payload, BROKER)
        owner = repo / cli._applied_encoding_manifest_path(Path(relative))
        owner.parent.mkdir(parents=True, exist_ok=True)
        owner.write_text(json.dumps(payload) + "\n")
        owners[relative] = owner.read_bytes()
    git(repo, "add", ".")
    git(repo, "commit", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {"schema_version": PLAN_SCHEMA, "base_commit": base, "modules": [PRIMARY]}
        )
    )
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: release)
    monkeypatch.setattr(cli, "verify_rulespec_validation_waiver_set", lambda *_: WAIVER)
    monkeypatch.setattr(
        cli, "_require_applied_encoding_manifest_signer", lambda: BROKER
    )
    monkeypatch.setattr(
        cli, "_applied_encoding_manifest_verifier", lambda: PRIVATE.public_key()
    )
    monkeypatch.setattr(
        cli, "_current_guard_encoder_execution_identity", lambda: ENCODER
    )
    monkeypatch.setattr(
        cli, "_read_only_guard_encoder_execution_identity", lambda *_: ENCODER
    )
    monkeypatch.setattr(
        cli, "_require_clean_axiom_encode_git_provenance", lambda: PROVENANCE
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    return SimpleNamespace(
        repo=repo,
        base=base,
        generator_base=base,
        owners=owners,
        args=SimpleNamespace(
            policy_repo_path=repo, corpus_path=corpus, plan=plan, dry_run=False
        ),
    )


def migrate(checkout, capsys):
    cli.cmd_migrate_retired_source_metadata(checkout.args)
    return json.loads(capsys.readouterr().out)


def changed(report):
    return sorted(
        [
            report["receipt_path"],
            *report["manifest_paths"],
            *(item["path"] for item in report["files"]),
        ]
    )


def guard(checkout, paths):
    return cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=paths,
        base_ref=checkout.base,
    )


def repository_bytes(repo):
    """Capture all transaction-visible bytes, including newly created artifacts."""

    return {
        path.relative_to(repo).as_posix(): path.read_bytes()
        for path in repo.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(repo).parts
    }


def set_owner_kind(checkout, relative, kind):
    owner_path = cli._applied_encoding_manifest_path(Path(relative))
    owner = checkout.repo / owner_path
    payload = json.loads(checkout.owners[relative])
    if kind == "none":
        owner.unlink()
        return
    if kind == "wrong_location":
        relocated = checkout.repo / cli._applied_encoding_manifest_path(
            Path("us/policies/relocated-owner.yaml")
        )
        relocated.parent.mkdir(parents=True, exist_ok=True)
        owner.rename(relocated)
        return
    if kind == "bad_signature":
        payload["signature"]["value"] = "invalid-signature"
        owner.write_text(json.dumps(payload) + "\n")
        return
    if kind == "v1":
        payload["schema_version"] = "axiom-encode/applied-rulespec/v1"
    elif kind == "manual":
        payload["backend"] = "manual"
    elif kind == "stale_hash":
        payload["applied_files"][0]["sha256"] = "0" * 64
    elif kind in {"duplicate", "duplicate_escaped"}:
        duplicate = checkout.repo / cli._applied_encoding_manifest_path(
            Path("us/policies/duplicate.yaml")
        )
        duplicate.parent.mkdir(parents=True, exist_ok=True)
        raw = owner.read_bytes()
        if kind == "duplicate_escaped":
            raw = raw.replace(PRIMARY.encode(), PRIMARY.replace("/", "\\/").encode())
        duplicate.write_bytes(raw)
    else:
        assert kind == "generator"
    cli._sign_applied_encoding_manifest(payload, BROKER)
    owner.write_text(json.dumps(payload) + "\n")


def commit_owner_changes(checkout):
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "--allow-empty", "-m", "owner assignment")
    checkout.base = git(checkout.repo, "rev-parse", "HEAD")
    plan = json.loads(checkout.args.plan.read_text())
    plan["base_commit"] = checkout.base
    checkout.args.plan.write_text(json.dumps(plan))


@pytest.mark.parametrize(
    ("relative", "kind"),
    [
        (PRIMARY, "none"),
        (PRIMARY, "v1"),
        (PRIMARY, "manual"),
        (IMPORTER, "none"),
        (PRIMARY, "duplicate"),
        (PRIMARY, "duplicate_escaped"),
        (PRIMARY, "wrong_location"),
        (PRIMARY, "bad_signature"),
        (PRIMARY, "stale_hash"),
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_H1_unowned_or_nongenerator_base_is_refused_before_write_or_signing(
    checkout, monkeypatch, relative, kind, dry_run
):
    set_owner_kind(checkout, relative, kind)
    commit_owner_changes(checkout)
    checkout.args.dry_run = dry_run
    before = repository_bytes(checkout.repo)
    signer_requests = []

    def signer():
        signer_requests.append(True)
        return BROKER

    monkeypatch.setattr(cli, "_require_applied_encoding_manifest_signer", signer)
    with pytest.raises(SystemExit, match="manifest ownership"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert signer_requests == []
    assert repository_bytes(checkout.repo) == before


@pytest.mark.parametrize("mutation", ["typed", "content"])
def test_H1_embedded_prior_manifest_cannot_differ_from_base_owner(
    checkout, capsys, mutation
):
    report = migrate(checkout, capsys)
    manifest_path = cli._applied_encoding_manifest_path(Path(PRIMARY))
    payload = json.loads((checkout.repo / manifest_path).read_bytes())
    prior = payload["prior_manifest"]["manifest"]
    if mutation == "typed":
        # Python equality treats False and 0 alike, but signed JSON does not.
        assert prior["axiom_encode_git"]["dirty_tracked"] is False
        prior["axiom_encode_git"]["dirty_tracked"] = 0
    else:
        prior["generation_prompt_sha256"] = "0" * 64
    cli._sign_applied_encoding_manifest(payload, BROKER)
    (checkout.repo / manifest_path).write_text(json.dumps(payload) + "\n")
    assert guard(checkout, changed(report))
    with pytest.raises(RetiredSourceMetadataError, match="prior|replay"):
        cli.retired_source_metadata_change_set(
            checkout.repo, Path(report["receipt_path"])
        )


def test_I4_ambiguous_rewrite_refusal_is_pure_and_never_requests_signer(
    checkout, monkeypatch
):
    source = checkout.repo / PRIMARY
    source.write_text("""format: rulespec/v1
module:
  source_verification:
    corpus_citation_paths:
      - us/statute/26/1
      - us/statute/26/2
    values:
      rate: 0.2
rules: []
""")
    owner_path = cli._applied_encoding_manifest_path(Path(PRIMARY))
    payload = json.loads((checkout.repo / owner_path).read_bytes())
    for entry in payload["applied_files"]:
        if entry["path"] == PRIMARY:
            entry["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    cli._sign_applied_encoding_manifest(payload, BROKER)
    (checkout.repo / owner_path).write_text(json.dumps(payload) + "\n")
    commit_owner_changes(checkout)
    before = repository_bytes(checkout.repo)
    signer_requests = []

    def signer():
        signer_requests.append(True)
        return BROKER

    monkeypatch.setattr(cli, "_require_applied_encoding_manifest_signer", signer)
    with pytest.raises(SystemExit, match="exactly one ancestor"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert signer_requests == []
    assert repository_bytes(checkout.repo) == before


@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    owners=st.tuples(
        st.sampled_from(["none", "v1", "manual", "generator", "duplicate"]),
        st.sampled_from(["none", "v1", "manual", "generator", "duplicate"]),
    )
)
def test_H1_every_planned_file_requires_exactly_one_generator_owner(
    checkout, capsys, owners
):
    initial_base = checkout.generator_base
    # Hypothesis reuses fixture instances; restore the immutable generator base.
    git(checkout.repo, "reset", "--hard", initial_base)
    git(checkout.repo, "clean", "-fd")
    for relative, kind in zip((PRIMARY, IMPORTER), owners, strict=True):
        set_owner_kind(checkout, relative, kind)
    commit_owner_changes(checkout)
    before = repository_bytes(checkout.repo)
    if owners == ("generator", "generator"):
        report = migrate(checkout, capsys)
        assert guard(checkout, changed(report)) == []
    else:
        with pytest.raises(SystemExit, match="manifest ownership"):
            cli.cmd_migrate_retired_source_metadata(checkout.args)
        assert repository_bytes(checkout.repo) == before
    # Keep the next example's plan rooted at the same genuine encoder base.
    plan = json.loads(checkout.args.plan.read_text())
    plan["base_commit"] = initial_base
    checkout.args.plan.write_text(json.dumps(plan))


def test_H1_replay_checks_bound_owner_bytes_at_the_receipt_base(checkout, capsys):
    report = migrate(checkout, capsys)
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_bytes())
    owner_path = cli._applied_encoding_manifest_path(Path(PRIMARY))
    (checkout.repo / owner_path).write_bytes(checkout.owners[PRIMARY] + b"\n")
    git(checkout.repo, "add", owner_path.as_posix())
    git(checkout.repo, "commit", "-m", "different base owner bytes")
    base = git(checkout.repo, "rev-parse", "HEAD")
    receipt["base_commit"] = base
    receipt["base_tree"] = git(checkout.repo, "rev-parse", f"{base}^{{tree}}")
    receipt["plan"]["base_commit"] = base
    receipt["plan_sha256"] = hashlib.sha256(
        canonical_json_bytes(receipt["plan"])
    ).hexdigest()
    identity = receipt_identity_sha256(receipt)
    receipt["identity_sha256"] = identity
    relative = RECEIPT_DIR / f"{identity}.json"
    (checkout.repo / relative).write_bytes(canonical_json_bytes(receipt) + b"\n")
    with pytest.raises(RetiredSourceMetadataError, match="owner|replay"):
        cli._retired_source_metadata_replay(checkout.repo, relative)


def test_M1_receipt_without_protected_base_fails_closed(checkout, capsys):
    report = migrate(checkout, capsys)
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=changed(report),
        base_ref=None,
    )
    assert any("protected base" in issue for issue in issues)


def test_M1_all_rejects_committed_migration_replayed_onto_unowned_base(
    checkout, capsys
):
    report = migrate(checkout, capsys)
    artifacts = {path: (checkout.repo / path).read_bytes() for path in changed(report)}
    git(checkout.repo, "reset", "--hard", checkout.generator_base)
    git(checkout.repo, "clean", "-fd")
    for relative in (PRIMARY, IMPORTER):
        (checkout.repo / cli._applied_encoding_manifest_path(Path(relative))).unlink()
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "protected base has no encoder owners")
    protected_base = git(checkout.repo, "rev-parse", "HEAD")
    for path, raw in artifacts.items():
        target = checkout.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "replay valid signed migration artifacts")

    explicit_issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
        base_ref=protected_base,
    )
    assert any(
        "base_commit does not match the protected base" in issue
        for issue in explicit_issues
    )
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
    )
    assert any(
        report["receipt_path"] in issue and "protected base" in issue
        for issue in issues
    )


def test_M1_all_rejects_committed_migration_with_restored_cascade(checkout, capsys):
    original_importer = (checkout.repo / IMPORTER).read_bytes()
    report = migrate(checkout, capsys)
    (checkout.repo / IMPORTER).write_bytes(original_importer)
    (checkout.repo / cli._applied_encoding_manifest_path(Path(IMPORTER))).write_bytes(
        checkout.owners[IMPORTER]
    )
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "retain migration primary and old cascade")

    explicit_issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
        base_ref=checkout.base,
    )
    assert any(
        f"migration live postimage differs from replay: {IMPORTER}" in issue
        for issue in explicit_issues
    )
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
    )
    assert any(
        report["receipt_path"] in issue and "protected base" in issue
        for issue in issues
    )


@pytest.mark.parametrize("mode", ["diff", "all_with_base", "changed_files"])
def test_M1_entry_modes_reject_transaction_with_unrelated_actual_change(
    checkout, capsys, mode
):
    report = migrate(checkout, capsys)
    (checkout.repo / "README.md").write_text("outside the migration transaction\n")
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "migration mixed with unrelated change")
    actual_changed = git(
        checkout.repo, "diff", "--name-only", checkout.base, "HEAD"
    ).splitlines()
    assert set(actual_changed) == {*changed(report), "README.md"}
    options = {"base_ref": checkout.base}
    if mode == "all_with_base":
        options["all_files"] = True
    elif mode == "changed_files":
        # A caller-controlled inventory cannot conceal the committed extra file.
        options["changed_files"] = changed(report)
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        **options,
    )
    assert issues


@pytest.mark.parametrize("mode", ["diff", "all_with_base", "changed_files"])
@pytest.mark.parametrize("alternate_has_migration", [False, True])
def test_M1_actual_transaction_scope_ignores_ambient_git_checkout(
    checkout, capsys, tmp_path, monkeypatch, mode, alternate_has_migration
):
    report = migrate(checkout, capsys)
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "commit genuine signed migration")
    alternate = tmp_path / "alternate-rulespec-us"
    shutil.copytree(checkout.repo, alternate)
    if not alternate_has_migration:
        git(alternate, "reset", "--hard", checkout.base)
    with (alternate / ".git" / "info" / "exclude").open("a") as handle:
        handle.write("\nREADME.md\n")
    (checkout.repo / "README.md").write_text("outside the migration transaction\n")
    git(checkout.repo, "add", "README.md")
    git(checkout.repo, "commit", "-m", "add unrelated change only in real checkout")
    monkeypatch.setenv("GIT_DIR", str(alternate / ".git"))
    # Keep checkout routing valid while foreign Git metadata conceals README.
    monkeypatch.setenv("GIT_WORK_TREE", str(checkout.repo))
    monkeypatch.setenv("GIT_INDEX_FILE", str(alternate / ".git" / "index"))
    redirected = set(
        cli._git_changed_files(checkout.repo, base_ref=checkout.base, head_ref="HEAD")
    ) | set(cli._git_changed_files(checkout.repo, base_ref=None, head_ref="HEAD"))
    assert redirected == set(changed(report))
    options = {"base_ref": checkout.base}
    if mode == "all_with_base":
        options["all_files"] = True
    elif mode == "changed_files":
        options["changed_files"] = changed(report)
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        **options,
    )
    assert any("README.md" in issue for issue in issues), issues


def test_M1_all_settles_receipt_already_present_at_protected_base(checkout, capsys):
    """An unchanged receipt in the protected base is settled history (#1942).

    Editing it is still refused; see
    tests/test_retired_source_metadata_settled_history.py for later trees.
    """

    report = migrate(checkout, capsys)
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "land complete signed migration")
    protected_base = git(checkout.repo, "rev-parse", "HEAD")
    assert git(checkout.repo, "diff", "--name-only", protected_base, "HEAD") == ""
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
        base_ref=protected_base,
    )
    assert issues == []
    receipt = checkout.repo / report["receipt_path"]
    receipt.write_bytes(receipt.read_bytes() + b"\n")
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
        base_ref=protected_base,
    )
    assert any(
        report["receipt_path"] in issue
        and "historical migration receipts cannot be edited or removed" in issue
        for issue in issues
    )


@settings(
    max_examples=80,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    mode=st.sampled_from(
        [
            "diff_with_base",
            "diff_without_base",
            "all_with_base",
            "all_without_base",
            "changed_files_with_base",
            "changed_files_without_base",
        ]
    ),
    receipt_present=st.booleans(),
    base_owners_present=st.booleans(),
    cascade_restored=st.booleans(),
)
def test_M1_every_entry_mode_requires_full_protected_receipt_admission(
    checkout, capsys, mode, receipt_present, base_owners_present, cascade_restored
):
    if not hasattr(checkout, "admission_artifacts"):
        checkout.original_importer = (checkout.repo / IMPORTER).read_bytes()
        checkout.admission_report = migrate(checkout, capsys)
        checkout.admission_artifacts = {
            path: (checkout.repo / path).read_bytes()
            for path in changed(checkout.admission_report)
        }
    report = checkout.admission_report
    # Each example starts from the genuine generator base, even after a failure.
    git(checkout.repo, "reset", "--hard", checkout.generator_base)
    git(checkout.repo, "clean", "-fd")
    if not base_owners_present:
        for relative in (PRIMARY, IMPORTER):
            (
                checkout.repo / cli._applied_encoding_manifest_path(Path(relative))
            ).unlink()
        git(checkout.repo, "add", ".")
        git(checkout.repo, "commit", "-m", "remove protected encoder owners")
    protected_base = git(checkout.repo, "rev-parse", "HEAD")
    for path, raw in checkout.admission_artifacts.items():
        if not receipt_present and path == report["receipt_path"]:
            continue
        target = checkout.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    if cascade_restored:
        (checkout.repo / IMPORTER).write_bytes(checkout.original_importer)
        (
            checkout.repo / cli._applied_encoding_manifest_path(Path(IMPORTER))
        ).write_bytes(checkout.owners[IMPORTER])
    git(checkout.repo, "add", ".")
    if mode != "diff_without_base":
        git(checkout.repo, "commit", "-m", "commit candidate migration tree")
    discovered_paths = git(
        checkout.repo, "diff", "--name-only", protected_base
    ).splitlines()
    if mode == "diff_without_base":
        assert (
            cli._applied_encoding_manifest_path(Path(PRIMARY)).as_posix()
            in discovered_paths
        )
    options = {}
    if mode in {"diff_with_base", "all_with_base", "changed_files_with_base"}:
        options["base_ref"] = protected_base
    if mode.startswith("all_"):
        options["all_files"] = True
    elif mode.startswith("changed_files_"):
        options["changed_files"] = discovered_paths
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        **options,
    )
    admitted = (
        "base_ref" in options
        and receipt_present
        and base_owners_present
        and not cascade_restored
    )
    assert (issues == []) is admitted, (
        mode,
        receipt_present,
        base_owners_present,
        cascade_restored,
        issues,
    )


@pytest.mark.parametrize("operation", ["modify", "delete"])
def test_L4_historical_receipt_edit_has_clear_refusal(checkout, capsys, operation):
    report = migrate(checkout, capsys)
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "land migration")
    checkout.base = git(checkout.repo, "rev-parse", "HEAD")
    receipt = checkout.repo / report["receipt_path"]
    if operation == "modify":
        receipt.write_bytes(receipt.read_bytes() + b"\n")
    else:
        receipt.unlink()
    issues = guard(checkout, [report["receipt_path"]])
    assert any(
        "historical migration receipts cannot be edited or removed" in issue
        for issue in issues
    )


def test_signed_replay_class_and_complete_guard_round_trip(checkout, capsys):
    for relative in (PRIMARY, IMPORTER):
        payload, _root, _digest, issues = (
            cli._load_verified_applied_encoding_manifest_payload(
                checkout.repo,
                cli._applied_encoding_manifest_path(Path(relative)).as_posix(),
                signing_broker=PRIVATE.public_key(),
                expected_waiver_set_sha256=WAIVER,
                expected_encoder_identity=ENCODER,
                local_corpus_release=cli.load_rulespec_local_corpus_release(
                    checkout.repo, checkout.args.corpus_path
                ),
            )
        )
        assert issues == []
        assert payload is not None and payload["backend"] == "codex"
    report = migrate(checkout, capsys)
    assert guard(checkout, changed(report)) == []
    assert len(report["files"]) == 2
    assert len(report["cascade_rewrites"]) == 1
    primary_manifest = json.loads(
        (checkout.repo / cli._applied_encoding_manifest_path(Path(PRIMARY))).read_text()
    )
    assert primary_manifest["axiom_encode_git"] == PROVENANCE
    for item in report["files"]:
        owner_path = cli._applied_encoding_manifest_path(Path(item["path"]))
        owner_raw = checkout.owners[item["path"]]
        binding = {
            "path": owner_path.as_posix(),
            "sha256": hashlib.sha256(owner_raw).hexdigest(),
        }
        receipt = json.loads((checkout.repo / report["receipt_path"]).read_bytes())
        receipt_file = next(
            entry for entry in receipt["files"] if entry["path"] == item["path"]
        )
        assert receipt_file["prior_manifest"] == binding
        manifest = json.loads((checkout.repo / owner_path).read_bytes())
        assert manifest["prior_manifest"] == {
            **binding,
            "manifest": json.loads(owner_raw),
        }
    assert "source_attestation" not in primary_manifest
    assert primary_manifest["applied_files"] == sorted(
        [
            {
                "path": PRIMARY,
                "sha256": hashlib.sha256(
                    (checkout.repo / PRIMARY).read_bytes()
                ).hexdigest(),
            },
            {
                "path": COMPANION,
                "sha256": hashlib.sha256(
                    (checkout.repo / COMPANION).read_bytes()
                ).hexdigest(),
            },
        ],
        key=lambda item: item["path"],
    )
    inventory = cli.retired_source_metadata_change_set(
        checkout.repo, Path(report["receipt_path"])
    )
    assert inventory["changed_paths"] == changed(report)
    assert COMPANION not in inventory["changed_paths"]


def test_signed_cli_runs_through_production_trusted_git_allowlist(
    checkout, capsys, monkeypatch, tmp_path
):
    trusted_git = shutil.which("git")
    assert trusted_git is not None
    tools = tmp_path / "trusted-tools"
    tools.mkdir()
    _install_trusted_git_wrapper(
        tools, Path(sys.executable).resolve(), Path(trusted_git).resolve()
    )
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + environment_variable("PATH"))
    report = migrate(checkout, capsys)
    assert guard(checkout, changed(report)) == []


def test_prior_owner_uses_the_callers_verification_context(
    checkout, capsys, monkeypatch
):
    report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()

    def forbidden():
        raise AssertionError("explicit verifier must not use ambient signing context")

    monkeypatch.setattr(cli, "_applied_encoding_manifest_verifier", forbidden)
    payload, _, _, issues = cli._load_verified_applied_encoding_manifest_payload(
        checkout.repo,
        report["manifest_paths"][0],
        signing_broker=BROKER,
        expected_waiver_set_sha256=WAIVER,
        expected_encoder_identity=ENCODER,
    )
    assert issues == []
    assert payload is not None


def test_dry_run_never_requests_signing_and_replays(checkout, capsys, monkeypatch):
    checkout.args.dry_run = True

    def forbidden():
        raise AssertionError("dry run requested signer")

    monkeypatch.setattr(cli, "_require_applied_encoding_manifest_signer", forbidden)
    report = migrate(checkout, capsys)
    assert report["dry_run"] is True
    assert report["manifest_paths"] == []
    replay, _ = cli._retired_source_metadata_replay(
        checkout.repo, Path(report["receipt_path"])
    )
    assert all(
        (checkout.repo / item.path).read_bytes() == item.after for item in replay.files
    )
    assert all(
        (checkout.repo / cli._applied_encoding_manifest_path(Path(path))).read_bytes()
        == raw
        for path, raw in checkout.owners.items()
    )


@pytest.mark.parametrize("tamper", ["primary", "cascade", "receipt", "companion"])
def test_I6_postimage_and_receipt_tampering_refused(checkout, capsys, tamper):
    report = migrate(checkout, capsys)
    relative = {
        "primary": PRIMARY,
        "cascade": IMPORTER,
        "receipt": report["receipt_path"],
        "companion": COMPANION,
    }[tamper]
    with (checkout.repo / relative).open("ab") as handle:
        handle.write(b"\n# changed\n")
    assert guard(checkout, changed(report))


@pytest.mark.parametrize(
    "split",
    [
        "receipt_only",
        "without_receipt",
        "without_primary",
        "without_cascade",
        "without_manifest",
        "unrelated",
    ],
)
def test_I6_receipt_and_exact_change_set_cannot_be_split(checkout, capsys, split):
    report = migrate(checkout, capsys)
    paths = changed(report)
    if split == "receipt_only":
        paths = [report["receipt_path"]]
    elif split == "without_receipt":
        paths.remove(report["receipt_path"])
    elif split == "without_primary":
        paths.remove(PRIMARY)
    elif split == "without_cascade":
        paths.remove(IMPORTER)
    elif split == "without_manifest":
        paths.remove(report["manifest_paths"][0])
    else:
        paths.append("README.md")
    assert guard(checkout, paths)


def test_I6_class_cannot_be_claimed_without_receipt(checkout, capsys):
    report = migrate(checkout, capsys)
    manifest_path = report["manifest_paths"][0]
    payload = json.loads((checkout.repo / manifest_path).read_text())
    del payload["retired_source_metadata"]
    cli._sign_applied_encoding_manifest(payload, BROKER)
    (checkout.repo / manifest_path).write_text(json.dumps(payload))
    assert guard(checkout, changed(report))
    assert cli._applied_manifest_exact_schema_issues(
        payload, manifest_label=manifest_path
    )


def test_I6_receipt_digest_and_encoder_pin_required(checkout, capsys):
    report = migrate(checkout, capsys)
    path = report["manifest_paths"][0]
    payload = json.loads((checkout.repo / path).read_text())
    payload["retired_source_metadata"]["receipt_sha256"] = "0" * 64
    cli._sign_applied_encoding_manifest(payload, BROKER)
    (checkout.repo / path).write_text(json.dumps(payload))
    assert guard(checkout, changed(report))
    payload = copy.deepcopy(payload)
    payload["axiom_encode_git"]["commit"] = "f" * 40
    assert cli._applied_manifest_tool_execution_issues(
        payload, manifest_label=path, expected_encoder_identity=ENCODER
    )


def test_I6_stale_receipt_cannot_be_transplanted_to_another_protected_base(
    checkout, capsys
):
    report = migrate(checkout, capsys)
    assert (
        cli.guard_generated_change_issues(
            checkout.repo,
            corpus_path=checkout.args.corpus_path,
            changed_files=changed(report),
            base_ref=checkout.base,
        )
        == []
    )
    (checkout.repo / "README.md").write_text("intervening base commit\n")
    git(checkout.repo, "add", "README.md")
    git(checkout.repo, "commit", "-m", "intervening base")
    new_base = git(checkout.repo, "rev-parse", "HEAD")
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=changed(report),
        base_ref=new_base,
    )
    assert any(
        "base_commit does not match the protected base" in issue for issue in issues
    )


def test_dry_run_refusal_and_wrong_base_leave_bytes_unchanged(checkout):
    original = (checkout.repo / PRIMARY).read_bytes()
    payload = json.loads(checkout.args.plan.read_text())
    payload["base_commit"] = "f" * 40
    checkout.args.plan.write_text(json.dumps(payload))
    checkout.args.dry_run = True
    with pytest.raises(SystemExit, match="does not match RuleSpec HEAD"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert (checkout.repo / PRIMARY).read_bytes() == original
    assert not (checkout.repo / RECEIPT_DIR).exists()


def test_install_receipt_allowlist_is_one_digest_json(checkout):
    assert cli._is_canonical_apply_transaction_target(
        checkout.repo, RECEIPT_DIR / ("a" * 64 + ".json")
    )
    for tail in ("history.json", "a" * 64 + ".yaml", "nested/" + "a" * 64 + ".json"):
        assert not cli._is_canonical_apply_transaction_target(
            checkout.repo, RECEIPT_DIR / tail
        )


@pytest.mark.parametrize("owner", ["overlapping", "shrinking"])
def test_migration_refuses_stale_or_shrinking_existing_v5_ownership(checkout, owner):
    other = "us/policies/other.yaml"
    owner_primary = PRIMARY if owner == "shrinking" else other
    path = cli._applied_encoding_manifest_path(Path(owner_primary))
    target = checkout.repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    covered = [PRIMARY, COMPANION]
    if owner == "shrinking":
        (checkout.repo / other).write_bytes((checkout.repo / PRIMARY).read_bytes())
        covered.append(other)
    fixtures = _GuardFixtures()
    fixtures.source_attestation = json.loads(checkout.owners[PRIMARY])[
        "source_attestation"
    ]
    payload = fixtures._model_manifest(
        [
            {
                "path": relative,
                "sha256": hashlib.sha256(
                    (checkout.repo / relative).read_bytes()
                ).hexdigest(),
            }
            for relative in covered
        ]
    )
    cli._sign_applied_encoding_manifest(payload, BROKER)
    target.write_text(json.dumps(payload) + "\n")
    commit_owner_changes(checkout)
    verified, _root, _digest, issues = (
        cli._load_verified_applied_encoding_manifest_payload(
            checkout.repo,
            path.as_posix(),
            signing_broker=PRIVATE.public_key(),
            expected_waiver_set_sha256=WAIVER,
            expected_encoder_identity=ENCODER,
            local_corpus_release=cli.load_rulespec_local_corpus_release(
                checkout.repo, checkout.args.corpus_path
            ),
            base_commit=checkout.base,
        )
    )
    assert issues == []
    assert verified is not None and verified["backend"] == "codex"
    before = repository_bytes(checkout.repo)
    original = (checkout.repo / PRIMARY).read_bytes()
    with pytest.raises(SystemExit, match="manifest ownership"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert (checkout.repo / PRIMARY).read_bytes() == original
    assert repository_bytes(checkout.repo) == before
    assert not (checkout.repo / RECEIPT_DIR).exists()


def test_receipt_postcheck_failure_rolls_back_every_file(checkout, monkeypatch):
    before = repository_bytes(checkout.repo)

    def fail(*_args, **_kwargs):
        raise RuntimeError("injected replay refusal")

    monkeypatch.setattr(cli, "_retired_source_metadata_replay", fail)
    with pytest.raises(RuntimeError, match="injected replay refusal"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert repository_bytes(checkout.repo) == before
    assert not (checkout.repo / RECEIPT_DIR).exists()
    assert not (checkout.repo / ".axiom/.apply-transaction").exists()


V3_MODULE = "us/statutes/26/30.yaml"


def v3_checkout(checkout, verification: str):
    """Add one owned module and plan its schema v3 migration."""

    from axiom_encode.retired_source_metadata import PLAN_SCHEMA_V3

    repo = checkout.repo
    release = cli.load_rulespec_local_corpus_release(repo, checkout.args.corpus_path)
    fixtures = _GuardFixtures()
    fixtures.source_attestation = resolve_corpus_source_unit(
        "us/statute/26/1", release
    ).source_attestation
    fixtures.source_attestation["generation_input_sha256"] = (
        fixtures.source_attestation["resolved_text_sha256"]
    )
    fixtures.source_attestation["rulespec_root"] = "rulespec-us/us"
    verification = verification.replace(
        "SOURCE_SHA256", fixtures.source_attestation["source_sha256"]
    )
    (repo / V3_MODULE).write_text(
        "format: rulespec/v1\nmodule:\n  source_verification:\n" + verification
    )
    payload = fixtures._model_manifest(
        [
            {
                "path": V3_MODULE,
                "sha256": hashlib.sha256((repo / V3_MODULE).read_bytes()).hexdigest(),
            }
        ]
    )
    cli._sign_applied_encoding_manifest(payload, BROKER)
    owner = repo / cli._applied_encoding_manifest_path(Path(V3_MODULE))
    owner.parent.mkdir(parents=True, exist_ok=True)
    owner.write_text(json.dumps(payload) + "\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "v3 base")
    checkout.base = checkout.generator_base = git(repo, "rev-parse", "HEAD")
    checkout.args.plan.write_text(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": checkout.base,
                "modules": [V3_MODULE],
            }
        )
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    return release


V3_VALUES = """    corpus_citation_path: us/statute/26/1
    source_sha256: SOURCE_SHA256
    values:
      rate: 0.2
rules:
  - name: rate
    kind: parameter
    versions:
      - effective_from: '2025-01-01'
        formula: '0.20'
"""
V3_PLURAL = """    corpus_citation_paths:
      - us/statute/26/1/a
      - us/statute/26/2
rules:
  - name: cited_rule
    kind: derived
    metadata:
      proof:
        atoms:
          - source:
              corpus_citation_path: us/statute/26/1/a
"""


def test_signed_v3_migration_records_the_corpus_release_in_the_receipt(
    checkout, capsys, monkeypatch
):
    """The command binds the release; the guard admits the bound receipt."""

    release = v3_checkout(checkout, V3_VALUES)
    report = migrate(checkout, capsys)
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_bytes())
    assert receipt["corpus_binding"] == {
        "release_name": release.name,
        "release_content_sha256": release.content_sha256,
        "release_selector_sha256": release.selector_sha256,
        "primaries": [],
    }
    assert receipt["primaries"][0]["removed_values_versions"] == {"rate": "2025-01-01"}
    # The complete comparison ran: the one finding that goes is the one about
    # the removed ``values`` entry, and the command prints it.
    assert report["validator_finding_changes"] == [
        {
            "path": V3_MODULE,
            "findings_before": 3,
            "findings_after": 2,
            "removed_findings": [
                {
                    "check": "untyped",
                    "fingerprint": report["validator_finding_changes"][0][
                        "removed_findings"
                    ][0]["fingerprint"],
                    "message": "Source verification value missing: "
                    "`us/statute/26/1` does not contain `rate` = 0.2.",
                    "reason": "removed-values",
                }
            ],
        }
    ]
    assert guard(checkout, changed(report)) == []
    # The guard compares the recorded release with the pin of the base commit.
    pinned = cli.parse_rulespec_toolchain_bytes
    for field in ("corpus_release", "corpus_release_content_sha256"):

        def another(raw, *, root, field=field):
            toolchain = pinned(raw, root=root)
            return SimpleNamespace(
                **{
                    "corpus_release": toolchain.corpus_release,
                    "corpus_release_content_sha256": (
                        toolchain.corpus_release_content_sha256
                    ),
                    field: "f" * 64,
                }
            )

        monkeypatch.setattr(cli, "parse_rulespec_toolchain_bytes", another)
        cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
        issues = guard(checkout, changed(report))
        assert any("names another release than the pin" in i for i in issues), issues
        with pytest.raises(RetiredSourceMetadataError, match="another release"):
            cli.retired_source_metadata_change_set(
                checkout.repo, Path(report["receipt_path"])
            )


def test_guard_refuses_a_signed_v3_receipt_without_a_corpus_binding(
    checkout, capsys, monkeypatch
):
    """A manifest may not bind a v3 receipt that names no corpus release."""

    v3_checkout(checkout, V3_VALUES)
    with monkeypatch.context() as patch:
        patch.setattr(
            cli,
            "bind_retired_source_metadata_primaries_to_corpus",
            lambda *_, **__: None,
        )
        patch.setattr(
            cli, "require_retired_source_metadata_corpus_binding", lambda _: None
        )
        report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = guard(checkout, changed(report))
    assert any("no corpus release binding" in issue for issue in issues), issues
    with pytest.raises(RetiredSourceMetadataError, match="no corpus release binding"):
        cli.retired_source_metadata_change_set(
            checkout.repo, Path(report["receipt_path"])
        )
    # Each of the two readers refuses on its own.
    (manifest_path,) = report["manifest_paths"]
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    assert any(
        "no corpus release binding" in issue
        for issue in cli._retired_source_metadata_manifest_issues(
            json.loads((checkout.repo / manifest_path).read_bytes()),
            repo_path=checkout.repo,
            manifest_label=manifest_path,
        )
    )


def test_signed_v3_migration_resolves_a_promoted_primary_as_an_exact_row(
    checkout, monkeypatch
):
    """The command asks the resolver for the exact row and refuses a miss.

    A generator-owned module cannot hold a plural list, so the owner lookup is
    replaced here. The owner rules are not the subject of this test.
    """

    v3_checkout(checkout, V3_PLURAL)
    owner_path = cli._applied_encoding_manifest_path(Path(V3_MODULE))
    owner_raw = (checkout.repo / owner_path).read_bytes()
    monkeypatch.setattr(
        cli,
        "_retired_source_metadata_prior_owners",
        lambda *_, **__: {
            V3_MODULE: {
                "path": owner_path.as_posix(),
                "sha256": hashlib.sha256(owner_raw).hexdigest(),
                "manifest": json.loads(owner_raw),
            }
        },
    )
    calls = []
    resolve = cli.resolve_local_corpus_source

    def recorded(citation, release, **options):
        calls.append((citation, options))
        return resolve(citation, release, **options)

    monkeypatch.setattr(cli, "resolve_local_corpus_source", recorded)
    before = repository_bytes(checkout.repo)
    with pytest.raises(SystemExit, match="Cannot bind migrated citations"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert calls == [("us/statute/26/1/a", {"_exact_only": True})]
    assert repository_bytes(checkout.repo) == before


def test_signed_v3_migration_runs_the_numeric_grounding_check_on_the_release(
    checkout, monkeypatch
):
    """The command gives the check the base bytes and the text of the release.

    The owner lookup is replaced as in the test above. The check itself is
    tested on its own; here it is recorded and made to refuse.
    """

    release = v3_checkout(
        checkout, V3_PLURAL.replace("us/statute/26/1/a", "us/statute/26/1")
    )
    owner_path = cli._applied_encoding_manifest_path(Path(V3_MODULE))
    owner_raw = (checkout.repo / owner_path).read_bytes()
    monkeypatch.setattr(
        cli,
        "_retired_source_metadata_prior_owners",
        lambda *_, **__: {
            V3_MODULE: {
                "path": owner_path.as_posix(),
                "sha256": hashlib.sha256(owner_raw).hexdigest(),
                "manifest": json.loads(owner_raw),
            }
        },
    )
    seen = {}

    def refuse(migration, *, base_files, source_text):
        seen["binding"] = migration.receipt["corpus_binding"]["primaries"]
        seen["base"] = base_files[V3_MODULE]
        seen["text"] = (source_text("us/statute/26/1"), source_text("us/statute/26/2"))
        raise RetiredSourceMetadataError("2 numeric finding(s) appear")

    monkeypatch.setattr(
        cli, "require_retired_source_metadata_numeric_grounding", refuse
    )
    before = repository_bytes(checkout.repo)
    with pytest.raises(SystemExit, match="numeric finding"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert repository_bytes(checkout.repo) == before
    assert seen["base"] == (checkout.repo / V3_MODULE).read_bytes()
    assert seen["binding"][0]["corpus_citation_path"] == "us/statute/26/1"
    assert seen["text"] == (
        cli.resolve_local_corpus_source("us/statute/26/1", release).body,
        None,
    )


# ---- no changed module may gain or lose a validator finding unseen ----

LIMITED_BODY = (
    "(a) In general. A credit is allowed for the taxable year.\n"
    "(b) Limitation. The credit amount shall not exceed 500 dollars.\n"
)
V3_LIMITED = """    corpus_citation_paths:
      - us/statute/26/1
      - us/statute/26/2
rules:
  - name: credit_amount
    kind: derived
    dtype: Money
    source: 26 USC 1
    metadata:
      proof:
        atoms:
          - source:
              corpus_citation_path: us/statute/26/1
    versions:
      - effective_from: '2025-01-01'
        formula: base_amount
"""


def _plural_owner(checkout, monkeypatch):
    """Stand in for the owner lookup: no generator owns a plural module."""

    owner_path = cli._applied_encoding_manifest_path(Path(V3_MODULE))
    owner_raw = (checkout.repo / owner_path).read_bytes()
    monkeypatch.setattr(
        cli,
        "_retired_source_metadata_prior_owners",
        lambda *_, **__: {
            V3_MODULE: {
                "path": owner_path.as_posix(),
                "sha256": hashlib.sha256(owner_raw).hexdigest(),
                "manifest": json.loads(owner_raw),
            }
        },
    )


def _limited_checkout(checkout, tmp_path, monkeypatch, body=LIMITED_BODY):
    release = _bind_test_corpus_release(checkout.repo, tmp_path / "corpus-2", body=body)
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: release)
    v3_checkout(checkout, V3_LIMITED)
    _plural_owner(checkout, monkeypatch)
    return release


def _spy_on_the_comparison(monkeypatch):
    """Record what the complete comparison returns or raises."""

    seen = {}
    real = cli.require_retired_source_metadata_no_new_finding

    def spy(migration, *, findings, source_text):
        try:
            seen["report"] = real(migration, findings=findings, source_text=source_text)
        except RetiredSourceMetadataError as exc:
            seen["refusal"] = str(exc)
            raise
        return seen["report"]

    monkeypatch.setattr(cli, "require_retired_source_metadata_no_new_finding", spy)
    return seen


def test_signed_v3_migration_refuses_a_module_that_gains_a_source_text_finding(
    checkout, tmp_path, monkeypatch
):
    """The known-bad module of confirm round 2, through the real validator.

    The module has no number, so the numeric check passes. Its one rule is a
    final amount that ignores the limit in the text of the first listed unit.
    The validator reads no source text from the plural list and is silent on
    the base bytes; with the primary it reports the limit. The plan is refused
    and no byte of the checkout changes.
    """

    from axiom_encode.harness import validator_pipeline

    _limited_checkout(checkout, tmp_path, monkeypatch)
    seen = _spy_on_the_comparison(monkeypatch)
    numeric = []
    real_numeric = cli.require_retired_source_metadata_numeric_grounding
    monkeypatch.setattr(
        cli,
        "require_retired_source_metadata_numeric_grounding",
        lambda *a, **k: numeric.append(real_numeric(*a, **k)),
    )

    monkeypatch.setattr(
        validator_pipeline,
        "run_rulespec_compile",
        raising(AssertionError("the comparison must not run the rules engine")),
    )
    before = repository_bytes(checkout.repo)
    with pytest.raises(SystemExit) as refusal:
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    message = str(refusal.value)
    assert numeric == [None]
    assert "Cannot bind migrated citations" in message
    assert V3_MODULE + ": the migration changes the module's validator findings" in (
        message
    )
    assert "1 gained, 0 gone" in message and "checks: untyped" in message
    assert "Source limitation not applied: `credit_amount`" in message
    assert seen["refusal"] in message and "report" not in seen
    assert repository_bytes(checkout.repo) == before


def test_signed_v3_migration_compares_the_whole_static_ci_stage(
    checkout, tmp_path, monkeypatch
):
    """With no limit in the text, only the retired layout's findings go.

    The texts of ``RETIRED_LAYOUT_FINDINGS`` are compared here with what the
    validator itself reports for a plural module.
    """

    _limited_checkout(
        checkout,
        tmp_path,
        monkeypatch,
        body="(a) In general. A credit is allowed for the taxable year.\n",
    )
    release = cli.load_rulespec_local_corpus_release(checkout.repo, None)
    base = cli.static_ci_findings(
        checkout.repo / V3_MODULE,
        policy_repo_path=checkout.repo / "us",
        local_corpus_release=release,
    )
    # Blocking and report-mode findings are both in the list.
    assert [item["message"] for item in base if item["mode"] == "blocking"].count(
        RETIRED_LAYOUT_FINDINGS[0]
    ) == 2
    assert [
        (item["check"], item["subject"], item["expected"])
        for item in base
        if item["mode"] == "report"
    ] == [
        (
            "proof:source-evidence/excerpt-required",
            {"rule": "credit_amount"},
            "verbatim excerpt of the module unit",
        )
    ]
    seen = _spy_on_the_comparison(monkeypatch)
    try:
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    except SystemExit as exc:
        # The stand-in owner is not a subject of this test.
        assert "validator findings" not in str(exc), exc
    (record,) = seen["report"]
    assert record["path"] == V3_MODULE
    assert record["findings_before"] - record["findings_after"] == 3
    assert sorted(
        (item["message"], item["reason"]) for item in record["removed_findings"]
    ) == sorted(
        [
            (RETIRED_LAYOUT_FINDINGS[0], "retired-layout"),
            (RETIRED_LAYOUT_FINDINGS[0], "retired-layout"),
            (RETIRED_LAYOUT_FINDINGS[1], "retired-layout"),
        ]
    )


EXCEPTION_BODY = "A person is eligible unless the person is excluded.\n"
V3_EXCEPTION = """    corpus_citation_paths:
      - us/statute/26/1
      - us/statute/26/2
rules:
  - name: person_is_eligible
    kind: derived
    entity: Person
    dtype: Judgment
    period: Year
    source: 26 USC 1
    metadata:
      proof:
        atoms:
          - source:
              corpus_citation_path: us/statute/26/1
    versions:
      - effective_from: '2025-01-01'
        formula: not person_exclusion_applies
"""
V3_COMPANION = V3_MODULE.removesuffix(".yaml") + ".test.yaml"
POSITIVE_CASE = """- name: eligible
  period: 2025
  input:
    us:statutes/26/30#input.person_exclusion_applies: false
  output:
    us:statutes/26/30#person_is_eligible: holds
"""
EXCEPTION_FINDING = "Exception test coverage missing: `person_is_eligible`"


def _exception_checkout(checkout, tmp_path, monkeypatch):
    (checkout.repo / V3_COMPANION).write_text(POSITIVE_CASE)
    release = _bind_test_corpus_release(
        checkout.repo, tmp_path / "corpus-2", body=EXCEPTION_BODY
    )
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: release)
    v3_checkout(checkout, V3_EXCEPTION)
    _plural_owner(checkout, monkeypatch)
    return release


def test_signed_v3_migration_refuses_a_module_that_gains_a_companion_case_finding(
    checkout, tmp_path, monkeypatch
):
    """The known-bad module of review round 3: a check of the companion cases.

    The rule negates an exception that the text of the first listed unit
    states ("unless"), and the companion file has one positive case. The
    exception coverage check reads the module source text, which a plural
    list does not give: silent on the base bytes, one finding on the migrated
    bytes. ``validate`` runs that check only when the module compiles; the
    comparison has no artifact and must run it all the same.
    """

    from axiom_encode.harness import validator_pipeline

    release = _exception_checkout(checkout, tmp_path, monkeypatch)
    base = cli.static_ci_findings(
        checkout.repo / V3_MODULE,
        policy_repo_path=checkout.repo / "us",
        local_corpus_release=release,
    )
    assert not any(EXCEPTION_FINDING in item["message"] for item in base)
    seen = _spy_on_the_comparison(monkeypatch)
    monkeypatch.setattr(
        validator_pipeline,
        "run_rulespec_compile",
        raising(AssertionError("the comparison must not run the rules engine")),
    )
    before = repository_bytes(checkout.repo)
    with pytest.raises(SystemExit) as refusal:
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    message = str(refusal.value)
    assert V3_MODULE + ": the migration changes the module's validator findings" in (
        message
    )
    assert "1 gained, 0 gone" in message and "checks: untyped" in message
    assert EXCEPTION_FINDING + " negates `person_exclusion_applies`" in message
    assert seen["refusal"] in message and "report" not in seen
    assert repository_bytes(checkout.repo) == before


def test_validate_runs_no_companion_case_check_without_a_compiled_artifact():
    """Only the comparison runs the case checks with no artifact.

    In ``validate`` a module that does not compile is blocked by the compile
    finding, and its cases are checked when it compiles.
    """

    from axiom_encode.harness import validator_pipeline

    assert (
        validator_pipeline.ValidatorPipeline._uncompiled_companion_test_payload_issues(
            object(), "", [{}], rules_file=Path("x.yaml"), strict_layout_checks=True
        )
        == []
    )


def test_static_ci_findings_raise_when_the_stage_does_not_run(checkout):
    """A module that the stage cannot read is an error, never a clean list."""

    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )
    broken = checkout.repo / "us" / "statutes" / "26" / "broken.yaml"
    broken.write_text("format: rulespec/v1\nmodule: [unclosed\n")
    with pytest.raises(RuntimeError, match="static CI stage did not run its checks"):
        cli.static_ci_findings(
            broken, policy_repo_path=checkout.repo / "us", local_corpus_release=release
        )
    # The release is checked before any work: a path or a mapping is refused.
    for not_a_release in (None, checkout.args.corpus_path, {"name": "release"}):
        with pytest.raises(
            CorpusResolutionError,
            match="^static CI findings require a bound LocalCorpusRelease$",
        ):
            cli.static_ci_findings(
                checkout.repo / PRIMARY,
                policy_repo_path=checkout.repo / "us",
                local_corpus_release=not_a_release,
            )
    findings = cli.static_ci_findings(
        checkout.repo / PRIMARY,
        policy_repo_path=checkout.repo / "us",
        local_corpus_release=release,
    )
    assert findings and all(
        set(item) == {"mode", "check", "subject", "expected", "message"}
        for item in findings
    )
    # The stand-in compile finding is not a finding of the module.
    assert not any("rules engine" in item["message"] for item in findings)


def test_static_ci_findings_keep_every_kind_of_finding_and_its_typed_fields(
    checkout, monkeypatch
):
    """Each list of the stage's result is in the findings, with its fields."""

    from axiom_encode.checks import IssueSubject, ValidationIssue
    from axiom_encode.harness import validator_pipeline as vp

    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )
    stand_in = vp._rules_engine_compile_failed_issue(vp._STATIC_CI_NO_ENGINE, PRIMARY)
    typed = ValidationIssue(
        "Rule `rate` cites a unit that the release does not hold.",
        check=vp.CHECK_RULES_ENGINE_COMPILE_CRASHED,
        subject=IssueSubject(module=PRIMARY, line=7),
        expected="a unit of the release",
        found="none",
    )
    advisory = ValidationIssue(
        "Rule `rate` could quote its text.",
        check=vp.CHECK_RULES_ENGINE_COMPILE_CRASHED,
        subject=IssueSubject(module=PRIMARY, line=9),
        expected="an excerpt",
        found="none",
    )
    statement = {
        "check": "proof:source-evidence/excerpt-required",
        "subject": {"rule": "rate"},
        "expected": "verbatim excerpt of the module unit",
        "message": "Rule `rate` quotes no text. ",
        "message_sha256": "abc123",
    }
    interface = {
        "check": "import:interface/changed",
        "subject": {"rule": "other"},
        "expected": "one interface",
        "message": "Importer reads `rate`.",
    }
    details = {
        "source_statement_report": [statement],
        "importer_interface_report": [interface, ["not", "a", "record"]],
        "source_statement_report_truncated": {"kept": 1, "total": 3},
        "source_statement_report_error": "report stopped",
    }

    def result(*_):
        return vp.ValidationResult(
            validator_name="ci",
            passed=False,
            issues=[stand_in, typed, "An untyped finding."],
            details=details,
            advisory_issues=[advisory],
        )

    monkeypatch.setattr(vp._StaticCiPipeline, "_run_ci", result)
    findings = cli.static_ci_findings(
        checkout.repo / PRIMARY,
        policy_repo_path=checkout.repo / "us",
        local_corpus_release=release,
    )
    subject = {"module": PRIMARY, "line": 7}
    assert typed.subject.to_dict() == subject
    assert findings == [
        {
            "mode": "blocking",
            "check": vp.CHECK_RULES_ENGINE_COMPILE_CRASHED.id,
            "subject": subject,
            "expected": "a unit of the release",
            "message": str(typed),
        },
        {
            "mode": "blocking",
            "check": None,
            "subject": {},
            "expected": None,
            "message": "An untyped finding.",
        },
        {
            "mode": "advisory",
            "check": vp.CHECK_RULES_ENGINE_COMPILE_CRASHED.id,
            "subject": {"module": PRIMARY, "line": 9},
            "expected": "an excerpt",
            "message": str(advisory),
        },
        {
            "mode": "report",
            "check": "proof:source-evidence/excerpt-required",
            "subject": {"rule": "rate"},
            "expected": "verbatim excerpt of the module unit",
            "message": "Rule `rate` quotes no text. abc123",
        },
        {
            "mode": "report",
            "check": "import:interface/changed",
            "subject": {"rule": "other"},
            "expected": "one interface",
            "message": "Importer reads `rate`.",
        },
        {
            "mode": "report",
            "check": None,
            "subject": {},
            "expected": None,
            "message": '["not", "a", "record"]',
        },
        {
            "mode": "report",
            "check": None,
            "subject": {},
            "expected": None,
            "message": 'source_statement_report_truncated: {"kept": 1, "total": 3}',
        },
        {
            "mode": "report",
            "check": None,
            "subject": {},
            "expected": None,
            "message": 'source_statement_report_error: "report stopped"',
        },
    ]
    # Each kind is a finding of the comparison: gained, it refuses the plan.
    from axiom_encode.retired_source_metadata import finding_changes

    for index in range(len(findings)):
        gained, removed = finding_changes(
            findings[:index] + findings[index + 1 :], findings
        )
        assert [item["message"] for item in gained] == [findings[index]["message"]]
        assert removed == []


_START_BASIS_CHECKS = {
    "complete-source-unit:effective-date/start-without-basis",
    "complete-source-unit:effective-date/snapshot-start-with-stated-date",
}


def _unsupported_start_module(source_sha256: str) -> str:
    # The shape of an existing module of main such as 7 CFR 273.7: starts
    # that nothing in the unit prints, states or snapshots.
    return f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/statute/26/1
    source_sha256: {source_sha256}
rules:
  - name: rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2025-07-04'
        formula: '0.2'
      - effective_from: '2025-10-01'
        formula: '0.2'
"""


def test_migration_static_ci_never_applies_the_new_candidate_start_rule(checkout):
    """Migration and re-sign validate without an attestation: no start rule.

    The v1-to-v5 migration (``migrate-retired-source-metadata``) compares
    `static_ci_findings` of each module before and after; the waiver audit and
    the cascade fingerprint run `validate`. None of them passes a source
    attestation, so the start-basis rule of a new candidate (#2212) never
    refuses an existing module of main that it re-signs. The same bytes with
    an attestation (a new candidate) are refused.
    """

    from axiom_encode.harness import validator_pipeline as vp

    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )
    module = checkout.repo / PRIMARY
    source_sha256 = module.read_text().split("source_sha256: ")[1].split()[0]
    module.write_text(_unsupported_start_module(source_sha256))

    # The migration's own measurement: no start-basis finding.
    findings = cli.static_ci_findings(
        module, policy_repo_path=checkout.repo / "us", local_corpus_release=release
    )
    assert not {item["check"] for item in findings} & _START_BASIS_CHECKS
    unit = resolve_corpus_source_unit("us/statute/26/1", release)

    def refused(source_metadata):
        # `validate --require-complete-source-unit` (no attestation) and a new
        # candidate (an attestation) differ only in `source_metadata`.
        pipeline = vp._StaticCiPipeline(
            policy_repo_path=checkout.repo / "us",
            axiom_rules_path=checkout.repo / "us",
            local_corpus_release=release,
            enable_oracles=False,
            require_complete_source_unit=True,
            source_metadata=source_metadata,
        )
        evidence = pipeline._complete_source_start_date_evidence("us/statute/26/1")
        with cli._rulespec_resolution_cache_scope():
            result = pipeline._run_ci(module)
        return evidence.basis_rule, {
            (issue.check, issue.found)
            for issue in result.issues
            if getattr(issue, "check", None) in _START_BASIS_CHECKS
        }

    assert refused(None) == (False, set())
    assert refused({"source_attestation": unit.source_attestation}) == (
        True,
        {
            ("complete-source-unit:effective-date/start-without-basis", "2025-07-04"),
            ("complete-source-unit:effective-date/start-without-basis", "2025-10-01"),
        },
    )


def test_migration_signs_a_module_whose_starts_have_no_basis(
    checkout, capsys, monkeypatch
):
    """The real migration re-signs an existing module with unsupported starts.

    The module of main keeps two starts that nothing in its unit prints,
    states or snapshots (the 7 CFR 273.7 shape) and still carries v1
    ``source_verification.values``. `migrate-retired-source-metadata` runs its
    complete static CI comparison on it, migrates it and signs it as on base.
    Every static CI pipeline it builds has no source metadata, so the
    start-basis rule of a new candidate never runs.
    """

    from axiom_encode.harness import validator_pipeline as vp

    v3_checkout(
        checkout,
        V3_VALUES.replace(
            """      - effective_from: '2025-01-01'
        formula: '0.20'
""",
            """      - effective_from: '2025-07-04'
        formula: '0.20'
      - effective_from: '2025-10-01'
        formula: '0.20'
""",
        ),
    )
    built = []
    real_init = vp._StaticCiPipeline.__init__

    def spy(self, *args, **kwargs):
        built.append(kwargs.get("source_metadata"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(vp._StaticCiPipeline, "__init__", spy)
    report = migrate(checkout, capsys)

    # Base and migrated tree, at least one module each; none with metadata.
    assert len(built) >= 2 and all(metadata is None for metadata in built)
    assert all(
        not {item["check"] for item in change.get("removed_findings", [])}
        & _START_BASIS_CHECKS
        for change in report["validator_finding_changes"]
    )
    assert V3_MODULE in {item["path"] for item in report["files"]}
    assert guard(checkout, changed(report)) == []
    migrated = (checkout.repo / V3_MODULE).read_text()
    assert "values:" not in migrated
    assert "effective_from: '2025-07-04'" in migrated
    assert "effective_from: '2025-10-01'" in migrated
    for path in report["manifest_paths"]:
        payload = json.loads((checkout.repo / path).read_bytes())
        assert not cli._applied_encoding_manifest_signature_issue(payload, BROKER)


def test_the_scratch_root_is_cut_from_every_finding_message(checkout, monkeypatch):
    """Two copies of the checkout must give one message for one finding."""

    from axiom_encode.retired_source_metadata import build_migration, load_plan_bytes

    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )
    commit, tree = cli._rulespec_migration_base_identity(checkout.repo)
    migration = build_migration(
        load_plan_bytes(checkout.args.plan.read_bytes()),
        base_tree=tree,
        base_files=cli._retired_source_metadata_base_files(checkout.repo, commit),
    )
    seen = []

    def fake(module, *, policy_repo_path, local_corpus_release):
        seen.append((module, policy_repo_path))
        assert local_corpus_release is release
        return [
            {
                "mode": "blocking",
                "check": None,
                "subject": {},
                "expected": None,
                "message": f"{module} does not parse (root {policy_repo_path}).",
            }
        ]

    monkeypatch.setattr(cli, "static_ci_findings", fake)
    with cli._retired_source_metadata_finding_trees(
        checkout.repo, migration, release
    ) as findings:
        before, after = findings(PRIMARY, "before"), findings(PRIMARY, "after")
        roots = [module.parents[len(Path(PRIMARY).parts) - 1] for module, _ in seen]
        assert roots[0] != roots[1] and all(root.is_dir() for root in roots)
        assert (roots[1] / PRIMARY).read_bytes() != (
            checkout.repo / PRIMARY
        ).read_bytes()
        assert (roots[0] / PRIMARY).read_bytes() == (
            checkout.repo / PRIMARY
        ).read_bytes()
    assert before == after
    assert [item["message"] for item in before] == [
        f"<checkout>/{PRIMARY} does not parse (root <checkout>/us)."
    ]


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "plan-v1"])
def test_a_dry_run_and_an_earlier_plan_schema_are_not_compared(
    checkout, capsys, monkeypatch, dry_run
):
    def never(*_, **__):
        raise AssertionError("not a signed v3 plan: nothing is compared")

    monkeypatch.setattr(cli, "require_retired_source_metadata_no_new_finding", never)
    checkout.args.dry_run = dry_run
    assert migrate(checkout, capsys)["validator_finding_changes"] is None
