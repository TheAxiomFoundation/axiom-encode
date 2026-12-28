# ruff: noqa: F811  (the imported `checkout` fixture is a test parameter)
"""A landed migration receipt survives later pin and waiver ledger changes.

A receipt binds the toolchain and the waiver ledger of its own transaction.
``guard-generated --all`` compared the live files with them, so the first
later change of either file refused every tree. A receipt that the protected
base already holds, unchanged, is now verified in the tree in which it landed,
which the guard reads from the protected base's first-parent history. Every
other receipt keeps the live check. Each known-bad case below must stay
refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

import axiom_encode.cli as cli
from axiom_encode import validation_waiver_migration as transition_rules
from axiom_encode.validation_waivers import (
    build_file_waiver_bindings,
    load_validation_waivers_bytes,
)
from scripts.provision_verification_supervisor import _install_trusted_git_wrapper
from tests.environment_assertions import environment_variable
from tests.test_cli import _bind_test_corpus_release
from tests.test_retired_source_metadata_cli import (  # noqa: F401
    BROKER,
    COMPANION,
    IMPORTER,
    PRIMARY,
    checkout,
    git,
    migrate,
)
from tests.test_retired_source_metadata_legacy_owner import (
    HISTORICAL_ROOT_OWNER,
    PLAN_SCHEMA_V3,
    SECOND_PRIMARY,
    build_checkout,
    plural_checkout,
    write_owner,
)
from tests.test_retired_source_metadata_waiver_transition import (
    BASE_FP,
    LEDGER,
    OTHER,
    OTHER_FP,
    TOOLCHAIN,
    default_entries,
    ledger_text,
    record,
    waiver_checkout,
)

CONTEXT = "prior owner verification context differs from base"
REPLAY = "retired source metadata replay failed"
ATTESTED = "its prior owner attests the source text of an earlier release"


@pytest.fixture(params=["generator_owner", "waiver_transition"])
def migrated(request, tmp_path, monkeypatch):
    """A checkout before its migration, with and without a ledger transition."""

    if request.param == "generator_owner":
        built = attested_checkout(request.getfixturevalue("checkout"), monkeypatch)
    else:
        built = waiver_checkout(tmp_path, monkeypatch)
    git(built.repo, "branch", "-M", "main")
    return built


def attested_checkout(built, monkeypatch, *, per_file=False):
    """Generator owners that bind a real ledger, by its digest or per file."""

    repo = built.repo
    entries = {
        PRIMARY: record("active", BASE_FP),
        OTHER: record("active", OTHER_FP),
    }
    raw = ledger_text(entries).encode()
    (repo / LEDGER).write_bytes(raw)
    (repo / OTHER).write_text("format: rulespec/v1\nrules: []\n")
    toolchain = repo / TOOLCHAIN
    toolchain.write_bytes(
        transition_rules.toolchain_postimage(toolchain.read_bytes(), raw)
    )
    waivers = load_validation_waivers_bytes(raw)
    for relative, owner_bytes in built.owners.items():
        payload = json.loads(owner_bytes)
        digest = hashlib.sha256(raw).hexdigest()
        policy = payload["validation_execution"]["policy_pre_apply"]
        policy["validation_waiver_set_sha256"] = digest
        if per_file:
            payload.pop(cli.VALIDATION_WAIVER_SET_SHA256_FIELD)
            payload[cli.VALIDATION_WAIVER_BINDINGS_FIELD] = build_file_waiver_bindings(
                waivers, {entry["path"] for entry in payload["applied_files"]}
            )
            payload["codex_cli_version"] = "codex-cli 0.0.0"
            payload["codex_cli_sha256"] = "c" * 64
        else:
            payload[cli.VALIDATION_WAIVER_SET_SHA256_FIELD] = digest
        cli._sign_applied_encoding_manifest(payload, BROKER)
        owner = repo / cli._applied_encoding_manifest_path(Path(relative))
        owner.write_text(json.dumps(payload) + "\n")
    monkeypatch.setattr(
        cli,
        "verify_rulespec_validation_waiver_set",
        lambda root: hashlib.sha256((Path(root) / LEDGER).read_bytes()).hexdigest(),
    )
    built.base = commit(repo, "owners bind the ledger")
    plan = json.loads(built.args.plan.read_text())
    plan["base_commit"] = built.base
    built.args.plan.write_text(json.dumps(plan))
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    cli._RETIRED_SOURCE_METADATA_BASE_BLOB_CACHE.clear()
    return built


def commit(repo: Path, message: str) -> str:
    git(repo, "add", "--all")
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def merge(repo: Path, branch: str) -> str:
    """Merge a pull request branch: main moves only by the merge commit."""

    git(repo, "checkout", "main")
    git(repo, "merge", "--no-ff", "-m", f"Merge {branch}", branch)
    return git(repo, "rev-parse", "HEAD")


def land(built, capsys, *, extra=None) -> dict:
    git(built.repo, "checkout", "-b", "migration")
    report = migrate(built, capsys)
    if extra is not None:
        extra(built.repo, report)
    built.side = commit(built.repo, "migrate")
    built.landing = merge(built.repo, "migration")
    built.receipt = report["receipt_path"]
    return report


def move_pin(repo: Path) -> None:
    toolchain = repo / TOOLCHAIN
    before = toolchain.read_text()
    lines = [
        'axiom_corpus_release_content_sha256 = "' + "9" * 64 + '"'
        if line.startswith("axiom_corpus_release_content_sha256")
        else line
        for line in before.splitlines()
    ]
    toolchain.write_text("\n".join(lines) + "\n")
    assert toolchain.read_text() != before


def move_ledger(repo: Path) -> None:
    """A later waiver landing: one entry outside the migration retires."""

    retire_waiver(repo, OTHER, default_entries()[OTHER])


def retire_waiver(repo: Path, path: str, entry: str) -> None:
    ledger = repo / LEDGER
    raw = ledger.read_bytes()
    after = raw.replace(f'  "{path}":\n{entry}'.encode(), b"")
    assert after != raw
    ledger.write_bytes(after)
    toolchain = repo / TOOLCHAIN
    toolchain.write_bytes(
        transition_rules.toolchain_postimage(toolchain.read_bytes(), after)
    )


def guard(built, base: str, **kwargs) -> list[str]:
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    kwargs.setdefault("all_files", True)
    return cli.guard_generated_change_issues(
        built.repo, corpus_path=built.args.corpus_path, base_ref=base, **kwargs
    )


def manifest_statements(built, issues) -> set[str]:
    """The issues without the lines that name the files of a refused manifest.

    A full-tree guard adds one line for each file that a refused manifest
    lists. Those lines must be exactly the files of the manifests that the
    other issues name.
    """

    lines = {str(i) for i in issues if " could not be verified, so " in str(i)}
    others = {str(i) for i in issues} - lines
    expected = set()
    for owner in {issue.split(" ", 1)[0] for issue in others}:
        payload = json.loads((built.repo / owner).read_bytes())
        expected |= {
            f"{owner} could not be verified, so {item['path']} has no verified manifest"
            for item in payload["applied_files"]
        }
    assert lines == expected
    return others


def migration_issues(built, issues) -> list[str]:
    """Issues about the receipt or its replay.

    Two others are statements about a manifest, not about the receipt: a
    whole-ledger digest is stale after any ledger change (a standing issue of
    the ordinary rules), and ``attested_issues``.
    """

    return [
        str(issue)
        for issue in issues
        if (built.receipt in str(issue) or REPLAY in str(issue))
        and ATTESTED not in str(issue)
    ]


def attested_issues(issues) -> set[str]:
    """Manifests whose source text a new corpus release may have changed."""

    return {str(issue).split(" ", 1)[0] for issue in issues if ATTESTED in str(issue)}


def has_attested_owners(built) -> bool:
    return hasattr(built, "owners") and bool(built.owners)


MOVES = {
    "pin": (move_pin,),
    "ledger": (move_ledger,),
    "both": (move_pin, move_ledger),
}


@pytest.mark.parametrize("moves", MOVES)
def test_a_later_context_change_keeps_the_landed_receipt(migrated, capsys, moves):
    """The change itself, and each tree after it, replay in the landing tree."""

    land(migrated, capsys)
    for move in MOVES[moves]:
        move(migrated.repo)
    second = commit(migrated.repo, "later context change")
    assert migration_issues(migrated, guard(migrated, migrated.landing)) == []

    move_pin_again = migrated.repo / TOOLCHAIN
    move_pin_again.write_text(
        move_pin_again.read_text().replace("9" * 64, "8" * 64) + "\n"
    )
    commit(migrated.repo, "the next change on top")
    assert migration_issues(migrated, guard(migrated, second)) == []
    # The base audit of a pin change runs with the base as its own head.
    git(migrated.repo, "checkout", "--detach", second)
    assert migration_issues(migrated, guard(migrated, second, head_ref=second)) == []


def test_a_pin_only_change_adds_no_receipt_issue(migrated, capsys):
    """The pin ratchet of repository CI: no issue the base does not have.

    A generator owner attests the old release. Nothing in the guard shows that
    the new one holds the same text, so exactly those manifests are refused.
    """

    report = land(migrated, capsys)
    before = set(guard(migrated, migrated.landing))
    assert attested_issues(before) == set()
    move_pin(migrated.repo)
    second = commit(migrated.repo, "re-pin")
    added = manifest_statements(
        migrated, set(guard(migrated, migrated.landing)) - before
    )
    attested = attested_issues(added)
    assert len(added) == len(attested)
    assert attested == (
        set(report["manifest_paths"]) if has_attested_owners(migrated) else set()
    )
    # The refusal stands until a new encoding; it does not go away on main.
    assert attested_issues(guard(migrated, second)) == attested


def test_a_new_encoding_before_the_re_pin_answers_the_refusal(
    checkout, capsys, monkeypatch
):
    """The module's manifest is then no migration manifest any more."""

    built = attested_checkout(checkout, monkeypatch)
    git(built.repo, "branch", "-M", "main")
    report = land(built, capsys)
    first, *others = report["manifest_paths"]
    path = built.repo / first
    payload = json.loads(path.read_bytes())
    encoded = {
        **payload["prior_manifest"]["manifest"],
        "applied_files": payload["applied_files"],
    }
    cli._sign_applied_encoding_manifest(encoded, BROKER)
    path.write_text(json.dumps(encoded) + "\n")
    base = commit(built.repo, "encode the module again on the present release")
    before = set(guard(built, built.landing))
    assert migration_issues(built, before) == []
    move_pin(built.repo)
    commit(built.repo, "re-pin")
    added = set(guard(built, base)) - before
    assert migration_issues(built, added) == []
    assert attested_issues(added) == set(others)
    # What remains for the module is the ordinary attestation question.
    assert any(first in i and "source_attestation.corpus_release" in i for i in added)


@pytest.mark.parametrize("row", ["same", "body", "gone"])
def test_a_bound_corpus_row_must_be_in_the_new_release(
    tmp_path, monkeypatch, capsys, row
):
    """The receipt of a plural promotion states the text of its primary."""

    citation = "us/statute/26/1"
    built = plural_checkout(tmp_path, monkeypatch, citation, primary_owner="legacy")
    git(built.repo, "branch", "-M", "main")
    report = land(built, capsys)
    bound = json.loads((built.repo / built.receipt).read_bytes())["corpus_binding"]
    assert [record["path"] for record in bound["primaries"]] == [PRIMARY]
    release = cli.load_rulespec_local_corpus_release(built.repo, None)
    text = cli.resolve_local_corpus_source(citation, release, _exact_only=True).body
    before = set(guard(built, built.landing))
    other = tmp_path / "other" / "rulespec-us"
    other.mkdir(parents=True)
    kwargs = {
        "same": {"body": text, "metadata": {"note": "a later release"}},
        "body": {"body": "the statute says something else\n"},
        "gone": {"citation_path": "us/statute/26/2", "body": text},
    }[row]
    later = _bind_test_corpus_release(other, tmp_path / "other-corpus", **kwargs)
    assert later.content_sha256 != release.content_sha256
    (built.repo / TOOLCHAIN).write_bytes((other / TOOLCHAIN).read_bytes())
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: later)
    commit(built.repo, "re-pin")
    added = manifest_statements(built, set(guard(built, built.landing)) - before)
    message = {
        "same": None,
        "body": "has another text in the new release",
        "gone": "is not in the new release",
    }[row]
    owner = cli._applied_encoding_manifest_path(Path(PRIMARY)).as_posix()
    assert owner in report["manifest_paths"]
    assert [i for i in added if "bound corpus row" in i] == list(added)
    assert len(added) == (0 if message is None else 1), added
    assert all(i.startswith(owner) and message in i for i in added)
    # A caller that brings no release cannot answer the question.
    with cli._settled_migration_contexts():
        assert not cli._retired_source_metadata_change_set_issues(
            built.repo, [TOOLCHAIN], base_ref=built.landing, all_files=True
        )
        issues = cli._retired_source_metadata_manifest_issues(
            json.loads((built.repo / owner).read_bytes()),
            repo_path=built.repo,
            manifest_label=owner,
        )
    assert any("cannot read the bound corpus row" in issue for issue in issues), issues


def test_a_parent_row_does_not_answer_for_a_bound_unit(checkout, tmp_path, monkeypatch):
    """A lookup that is not exact finds the unit's text in its parent row."""

    unit = "us/statute/26/1/a"
    text = "(a) the text of unit a\n"
    landed = cli._RetiredSourceMetadataLandedContext(
        commit=checkout.base,
        toolchain_raw=(checkout.repo / TOOLCHAIN).read_bytes(),
        ledger_raw=(checkout.repo / LEDGER).read_bytes(),
    )
    releases = {}
    for citation in (unit, "us/statute/26/1"):
        root = tmp_path / citation.replace("/", "-") / "rulespec-us"
        root.mkdir(parents=True)
        release = _bind_test_corpus_release(
            root, root.parent / "corpus", citation_path=citation, body=text
        )
        releases[citation] = (release, (root / TOOLCHAIN).read_bytes())
    own = cli.resolve_local_corpus_source(unit, releases[unit][0], _exact_only=True)
    inexact = cli.resolve_local_corpus_source(unit, releases["us/statute/26/1"][0])
    assert inexact.stored_body_sha256 == own.stored_body_sha256
    row = {
        "path": PRIMARY,
        "corpus_citation_path": unit,
        "source_sha256": own.stored_body_sha256,
    }
    monkeypatch.setattr(cli, "_migration_lineage_corpus_rows", lambda *_: [row])

    def require(citation):
        release, toolchain = releases[citation]
        (checkout.repo / TOOLCHAIN).write_bytes(toolchain)
        cli._require_current_migration_source(checkout.repo, {}, landed, release)

    require(unit)
    with pytest.raises(cli.RetiredSourceMetadataError, match="is not in the new"):
        require("us/statute/26/1")


def _plan(built, module: str) -> None:
    built.base = git(built.repo, "rev-parse", "HEAD")
    built.args.plan.write_text(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": built.base,
                "modules": [module],
            }
        )
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    cli._RETIRED_SOURCE_METADATA_BASE_BLOB_CACHE.clear()


@pytest.mark.parametrize("importer_owner", ["absent", "legacy", "legacy_tool_name"])
@pytest.mark.parametrize("body", ["same", "changed"])
def test_a_later_migration_keeps_the_bound_corpus_row(
    tmp_path, monkeypatch, capsys, importer_owner, body
):
    """The second receipt rewrites the module and binds no row for it."""

    citation = "us/statute/26/1"
    built = build_checkout(
        tmp_path, monkeypatch, second_primary=True, importer_owner="absent"
    )
    git(built.repo, "branch", "-M", "main")
    importer = built.repo / IMPORTER
    text = re.sub(
        r"    corpus_citation_path: .*\n    source_sha256: .*\n",
        f"    corpus_citation_paths:\n      - {citation}\n      - us/statute/26/2\n",
        importer.read_text(),
        count=1,
    ).replace(
        "        atoms:\n",
        "        atoms:\n          - source:\n"
        f"              corpus_citation_path: {citation}\n",
        1,
    )
    importer.write_text(text)
    if importer_owner != "absent":
        write_owner(built.repo, IMPORTER, [IMPORTER], "legacy", None)
    if importer_owner == "legacy_tool_name":
        # A v1 record with the migration's tool name is still a v1 record.
        owner = built.repo / cli._applied_encoding_manifest_path(Path(IMPORTER))
        payload = json.loads(owner.read_bytes())
        payload["tool"] = cli.RETIRED_SOURCE_METADATA_TOOL
        owner.write_text(json.dumps(payload) + "\n")
    commit(built.repo, "an importer with a plural citation")
    bound = []
    for number, module in enumerate((IMPORTER, SECOND_PRIMARY)):
        _plan(built, module)
        git(built.repo, "checkout", "-b", f"migration-{number}")
        report = migrate(built, capsys)
        commit(built.repo, "migrate")
        built.landing = merge(built.repo, f"migration-{number}")
        assert IMPORTER in {item["path"] for item in report["files"]}
        receipt = json.loads((built.repo / report["receipt_path"]).read_bytes())
        bound.append([row["path"] for row in receipt["corpus_binding"]["primaries"]])
    assert bound == [[IMPORTER], []]
    release = cli.load_rulespec_local_corpus_release(built.repo, None)
    row = cli.resolve_local_corpus_source(citation, release, _exact_only=True)
    before = set(guard(built, built.landing))
    other = tmp_path / "other" / "rulespec-us"
    other.mkdir(parents=True)
    later = _bind_test_corpus_release(
        other,
        tmp_path / "other-corpus",
        body=row.body if body == "same" else "the statute says something else\n",
        metadata={"note": "a later release"},
    )
    (built.repo / TOOLCHAIN).write_bytes((other / TOOLCHAIN).read_bytes())
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: later)
    commit(built.repo, "re-pin")
    added = manifest_statements(built, set(guard(built, built.landing)) - before)
    assert len(added) == (0 if body == "same" else 1), added
    assert all("has another text in the new release" in issue for issue in added)


def test_a_receipt_that_cannot_settle_does_not_hide_a_pin_change(migrated, capsys):
    """CI compares issue texts; the guard stops at this one."""

    land(migrated, capsys, extra=_unrelated)
    move_ledger(migrated.repo)
    second = commit(migrated.repo, "a later waiver landing")
    before = set(guard(migrated, second, head_ref=second))
    assert any("did not land with its exact change set" in i for i in before)
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")
    assert set(guard(migrated, second)) - before


def test_a_ledger_change_needs_no_new_encoding(migrated, capsys):
    """A waiver landing keeps the corpus release that the owners attest."""

    land(migrated, capsys)
    move_ledger(migrated.repo)
    second = commit(migrated.repo, "a later waiver landing")
    for base in (migrated.landing, second):
        issues = guard(migrated, base)
        assert attested_issues(issues) == set()
        assert migration_issues(migrated, issues) == []
        # The guard went past its first rules, to the manifests.
        stale = [i for i in issues if cli.VALIDATION_WAIVER_SET_SHA256_FIELD in i]
        assert bool(stale) == (base == second), issues


def test_a_per_file_owner_whose_own_record_moved_replays(checkout, capsys, monkeypatch):
    """Its bindings are checked with the ledger of the plan's base."""

    built = attested_checkout(checkout, monkeypatch, per_file=True)
    git(built.repo, "branch", "-M", "main")
    land(built, capsys)
    retire_waiver(built.repo, PRIMARY, record("active", BASE_FP))
    commit(built.repo, "the module passes now")
    issues = guard(built, built.landing)
    assert migration_issues(built, issues) == []


@pytest.fixture
def ci_git(tmp_path, monkeypatch):
    """The Git broker of the protected verification runtime, first on PATH."""

    trusted_git = shutil.which("git")
    assert trusted_git is not None

    def install():
        tools = tmp_path / "trusted-tools"
        tools.mkdir()
        _install_trusted_git_wrapper(
            tools, Path(sys.executable).resolve(), Path(trusted_git).resolve()
        )
        monkeypatch.setenv(
            "PATH", str(tools) + os.pathsep + environment_variable("PATH")
        )

    return install


@pytest.mark.parametrize("move", [move_pin, move_ledger])
def test_the_ci_git_broker_admits_every_query(migrated, capsys, ci_git, move):
    """CI runs the guard with a Git that refuses unlisted argument shapes."""

    land(migrated, capsys)
    move(migrated.repo)
    commit(migrated.repo, "later context change")
    expected = guard(migrated, migrated.landing)
    ci_git()
    issues = guard(migrated, migrated.landing)
    assert issues == expected
    assert migration_issues(migrated, issues) == []


def test_the_ci_git_broker_admits_the_superseded_owner_query(
    tmp_path, monkeypatch, capsys, ci_git
):
    built = build_checkout(tmp_path, monkeypatch, old_layout=("historical-root",))
    git(built.repo, "branch", "-M", "main")
    land(built, capsys)
    move_pin(built.repo)
    commit(built.repo, "re-pin")
    ci_git()
    assert migration_issues(built, guard(built, built.landing)) == []


def test_the_landing_lookup_agrees_with_git(migrated, capsys):
    """The batch lookup returns what rev-list returns for the path."""

    land(migrated, capsys)
    repo, receipt = migrated.repo, migrated.repo / migrated.receipt
    raw = receipt.read_bytes()
    (receipt.parent / "0-another.json").write_text("{}\n")
    commit(repo, "a sibling, not the receipt")
    for step in (
        receipt.unlink,
        lambda: receipt.write_bytes(raw),
        lambda: receipt.write_bytes(raw + b"\n"),
        lambda: receipt.chmod(0o755),
    ):
        step()
        commit(repo, "receipt removed, added, edited or made executable")
    git(repo, "checkout", "-b", "side")
    receipt.unlink()
    commit(repo, "removed on a side branch")
    receipt.write_bytes(raw + b"\n")
    receipt.chmod(0o755)
    commit(repo, "added on a side branch")
    tip = merge(repo, "side")
    found = cli._first_parent_commits_changing_path(repo, tip, Path(migrated.receipt))
    assert found == (
        git(repo, "rev-list", "--first-parent", tip, "--", migrated.receipt).split()
    )
    assert len(found) == 5


def test_a_prior_owner_does_not_reach_the_attestation_carry(
    migrated, capsys, monkeypatch
):
    """The carry decides on live manifests; a prior owner is not one."""

    report = land(migrated, capsys)
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")
    asked = []
    for name in ("guard_carry_accepts", "guard_pin_move_issues"):
        monkeypatch.setattr(
            cli._attestation_carry,
            name,
            lambda *_, manifest_label, **__: asked.append(manifest_label) or [],
        )
    guard(migrated, migrated.landing)
    assert set(asked) & set(report["manifest_paths"]) == set()


def test_the_landed_context_ends_with_the_guard_call(migrated, capsys):
    """Outside a guard call no lane may use a landed context."""

    report = land(migrated, capsys)
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")
    assert migration_issues(migrated, guard(migrated, migrated.landing)) == []
    assert cli._SETTLED_MIGRATION_CONTEXTS.get() is None
    manifest = report["manifest_paths"][0]
    issues = cli._retired_source_metadata_manifest_issues(
        json.loads((migrated.repo / manifest).read_bytes()),
        repo_path=migrated.repo,
        manifest_label=manifest,
    )
    assert any(CONTEXT in issue for issue in issues), issues


def test_a_landed_replay_does_not_answer_a_live_replay(migrated, capsys):
    """The replay cache keeps the landed and the live files apart."""

    land(migrated, capsys)
    move_pin(migrated.repo)
    second = commit(migrated.repo, "re-pin")
    receipt = Path(migrated.receipt)
    landed = cli._retired_source_metadata_landed_context(
        migrated.repo, receipt, base_ref=second
    )
    assert landed.commit == migrated.landing
    # The lane that made the receipt left its own live verdict in the cache.
    assert cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE
    cli._retired_source_metadata_replay(migrated.repo, receipt, landed_context=landed)
    with pytest.raises(cli.RetiredSourceMetadataError, match=CONTEXT):
        cli._retired_source_metadata_replay(migrated.repo, receipt)


def test_a_manifest_read_at_a_base_commit_keeps_the_live_check(migrated, capsys):
    """A guard proof covers the live manifests, not an owner of another plan."""

    report = land(migrated, capsys)
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")
    manifest = report["manifest_paths"][0]
    payload = json.loads((migrated.repo / manifest).read_bytes())
    arguments = {"repo_path": migrated.repo, "manifest_label": manifest}
    with cli._settled_migration_contexts():
        assert not cli._retired_source_metadata_change_set_issues(
            migrated.repo, [TOOLCHAIN], base_ref=migrated.landing, all_files=True
        )
        check = cli._retired_source_metadata_manifest_issues
        assert not [i for i in check(payload, **arguments) if ATTESTED not in i]
        issues = check(payload, base_commit=migrated.landing, **arguments)
    assert any(CONTEXT in issue for issue in issues), issues


def test_a_prior_owner_is_not_checked_against_the_new_corpus_release(
    checkout, capsys, tmp_path, monkeypatch
):
    """The signed prior owner attests the release of its own tree."""

    git(checkout.repo, "branch", "-M", "main")
    report = land(checkout, capsys)
    before = set(guard(checkout, checkout.landing))
    other = tmp_path / "other" / "rulespec-us"
    other.mkdir(parents=True)
    release = _bind_test_corpus_release(
        other, tmp_path / "other-corpus", body="another release\n"
    )
    (checkout.repo / TOOLCHAIN).write_bytes((other / TOOLCHAIN).read_bytes())
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: release)
    commit(checkout.repo, "re-pin to another signed release")
    added = manifest_statements(
        checkout, set(guard(checkout, checkout.landing)) - before
    )
    # The receipt still replays. The text of the module's source did change,
    # and the guard says so for each attested manifest.
    assert migration_issues(checkout, added) == []
    assert attested_issues(added) == set(report["manifest_paths"])
    assert len(added) == len(report["manifest_paths"])


# --- known-bad cases ------------------------------------------------------


@pytest.mark.parametrize("operation", ["modify", "delete"])
def test_a_changed_or_deleted_receipt_is_refused(migrated, capsys, operation):
    land(migrated, capsys)
    move_pin(migrated.repo)
    receipt = migrated.repo / migrated.receipt
    if operation == "modify":
        receipt.write_bytes(receipt.read_bytes() + b"\n")
    else:
        receipt.unlink()
    commit(migrated.repo, "touch the receipt")
    issues = guard(migrated, migrated.landing)
    assert any(
        migrated.receipt in issue and "cannot be edited or removed" in issue
        for issue in issues
    ), issues


@pytest.mark.parametrize("move", [move_pin, move_ledger])
@pytest.mark.parametrize("all_files", [True, False], ids=["all", "diff"])
def test_a_receipt_added_in_the_change_keeps_the_live_check(
    migrated, capsys, move, all_files
):
    """A new receipt whose tree holds another pin or ledger is not history."""

    report = migrate(migrated, capsys)
    migrated.receipt = report["receipt_path"]
    move(migrated.repo)
    commit(migrated.repo, "migrate and move the context")
    issues = guard(migrated, migrated.base, all_files=all_files)
    assert any(migrated.receipt in issue and CONTEXT in issue for issue in issues), (
        issues
    )


@pytest.mark.parametrize("move", [move_pin, move_ledger])
def test_a_landing_tree_with_another_context_is_refused(migrated, capsys, move):
    """The receipt reached the base beside a pin or ledger it does not bind."""

    land(migrated, capsys, extra=lambda repo, _report: move(repo))
    issues = guard(migrated, migrated.landing)
    assert any(migrated.receipt in issue and CONTEXT in issue for issue in issues), (
        issues
    )


def test_a_landing_without_its_ledger_is_refused(tmp_path, monkeypatch, capsys):
    """The base ledger beside a receipt that binds a transition is not enough."""

    def keep_base_ledger(repo, _report):
        git(repo, "checkout", "HEAD", "--", LEDGER, TOOLCHAIN)

    built = waiver_checkout(tmp_path, monkeypatch)
    git(built.repo, "branch", "-M", "main")
    land(built, capsys, extra=keep_base_ledger)
    move_pin(built.repo)
    commit(built.repo, "re-pin")
    issues = guard(built, built.landing)
    assert any(
        built.receipt in issue
        and "did not land with its exact change set (missing=" in issue
        for issue in issues
    ), issues


def _unrelated(repo, _report):
    (repo / "README.md").write_text("beside the migration\n")


def _missing_manifest(repo, report):
    (repo / report["manifest_paths"][0]).unlink()


def _foreign_manifest(repo, report):
    manifest = repo / report["manifest_paths"][0]
    payload = json.loads(manifest.read_bytes())
    payload["retired_source_metadata"]["receipt_sha256"] = "0" * 64
    manifest.write_text(json.dumps(payload) + "\n")


def _other_module_bytes(repo, _report):
    module = repo / PRIMARY
    module.write_text(module.read_text() + "# not the replayed bytes\n")


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (_unrelated, "did not land with its exact change set"),
        # An absent owner manifest is missing from the diff; a deleted generator
        # manifest is in the diff but not in the tree.
        (
            _missing_manifest,
            r"(did not land with its exact change set|does not contain exactly one)",
        ),
        (_foreign_manifest, "landing tree of the receipt differs from its replay"),
        (_other_module_bytes, "landing tree of the receipt differs from its replay"),
    ],
)
def test_a_landing_that_is_not_the_whole_transaction_is_refused(
    migrated, capsys, extra, message
):
    land(migrated, capsys, extra=extra)
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")
    issues = guard(migrated, migrated.landing)
    assert any(
        migrated.receipt in issue and re.search(message, issue) for issue in issues
    ), issues


@pytest.mark.parametrize("kept", [False, True], ids=["deleted", "rewritten"])
def test_a_superseded_owner_must_be_gone_from_the_landing_tree(
    tmp_path, monkeypatch, capsys, kept
):
    """A rewritten record is in the landing diff but still claims the module."""

    def rewrite(repo, _report):
        assert not (repo / HISTORICAL_ROOT_OWNER).exists()
        if kept:
            (repo / HISTORICAL_ROOT_OWNER).write_text("{}\n")

    built = build_checkout(tmp_path, monkeypatch, old_layout=("historical-root",))
    git(built.repo, "branch", "-M", "main")
    land(built, capsys, extra=rewrite)
    move_pin(built.repo)
    commit(built.repo, "re-pin")
    found = migration_issues(built, guard(built, built.landing))
    if kept:
        assert any("keeps a superseded owner" in issue for issue in found), found
    else:
        assert found == []


def test_a_receipt_that_landed_on_another_base_is_refused(migrated, capsys):
    """The landing commit's first parent must be the receipt's base commit."""

    git(migrated.repo, "checkout", "-b", "migration")
    migrated.receipt = migrate(migrated, capsys)["receipt_path"]
    commit(migrated.repo, "migrate")
    git(migrated.repo, "checkout", "main")
    (migrated.repo / "README.md").write_text("main moved first\n")
    commit(migrated.repo, "main moved")
    landing = merge(migrated.repo, "migration")
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")
    issues = guard(migrated, landing)
    assert any(
        migrated.receipt in issue and "first parent is not" in issue for issue in issues
    ), issues


@pytest.mark.parametrize("path", [PRIMARY, COMPANION, IMPORTER, "manifest"])
def test_a_change_of_a_migrated_file_with_the_pin_is_refused(migrated, capsys, path):
    report = land(migrated, capsys)
    move_pin(migrated.repo)
    if path == "manifest":
        # Another signed owner: the migration's manifest is gone from the head.
        target = migrated.repo / report["manifest_paths"][0]
        payload = json.loads(target.read_bytes())
        payload["tool"] = "another tool"
        payload.pop("retired_source_metadata")
        cli._sign_applied_encoding_manifest(payload, BROKER)
        target.write_text(json.dumps(payload) + "\n")
    else:
        target = migrated.repo / path
        target.write_text(target.read_text() + "# changed with the pin\n")
    commit(migrated.repo, "re-pin and change a migrated file")
    issues = guard(migrated, migrated.landing)
    assert any(
        migrated.receipt in issue
        and CONTEXT in issue
        and "also touches files of the landed migration" in issue
        for issue in issues
    ), issues


def test_a_landing_commit_outside_the_protected_history_is_not_used(migrated, capsys):
    """Only the protected base's first-parent history names the landing commit.

    The receipt first reached the base in a commit that is not its
    transaction. The head's first-parent history holds a commit that is: a
    branch from the receipt's own base with the exact change set.
    """

    git(migrated.repo, "checkout", "-b", "genuine")
    migrated.receipt = migrate(migrated, capsys)["receipt_path"]
    genuine = commit(migrated.repo, "the exact transaction")
    git(migrated.repo, "checkout", "main")
    git(migrated.repo, "checkout", genuine, "--", ".")
    (migrated.repo / "README.md").write_text("landed with something else\n")
    for path in git(
        migrated.repo, "diff", "--name-only", "--diff-filter=D", migrated.base, genuine
    ).splitlines():
        (migrated.repo / path).unlink(missing_ok=True)
    base = commit(migrated.repo, "a landing that is not the transaction")
    # The head's own first-parent history adds the receipt in the genuine commit.
    git(migrated.repo, "checkout", "-b", "change", genuine)
    git(migrated.repo, "merge", "--no-ff", "-m", "bring main in", "main")
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")

    issues = guard(migrated, base)

    assert any(
        migrated.receipt in issue and "did not land with its exact change set" in issue
        for issue in issues
    ), issues


def test_a_receipt_that_was_removed_and_added_again_is_refused(migrated, capsys):
    """One path with two landings has no single landing tree."""

    land(migrated, capsys)
    receipt = migrated.repo / migrated.receipt
    raw = receipt.read_bytes()
    receipt.unlink()
    commit(migrated.repo, "receipt removed")
    receipt.write_bytes(raw)
    base = commit(migrated.repo, "receipt added again")
    move_pin(migrated.repo)
    commit(migrated.repo, "re-pin")
    issues = guard(migrated, base)
    assert any(
        migrated.receipt in issue and "in exactly one commit (found 3)" in issue
        for issue in issues
    ), issues


@pytest.mark.parametrize(
    ("base_commit", "message"),
    [
        (False, "Cannot inspect RuleSpec Git identity (rev-parse"),
        (True, "first parent is not"),
    ],
    ids=["no_base_commit", "cut_history"],
)
def test_an_unknown_landing_history_is_refused(
    migrated, capsys, tmp_path, base_commit, message
):
    """A shallow clone cannot prove the landing, so it does not settle one."""

    land(migrated, capsys)
    move_pin(migrated.repo)
    second = commit(migrated.repo, "re-pin")
    git(migrated.repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    origin = migrated.repo.as_uri()
    shallow = tmp_path / "shallow" / "rulespec-us"
    # Two commits: the re-pin and the landing, without the landing's parents.
    git(tmp_path, "clone", "--depth", "2", "--branch", "main", origin, str(shallow))
    if base_commit:
        git(shallow, "fetch", "--depth", "1", "origin", migrated.base)
    migrated.repo = shallow
    issues = guard(migrated, second)
    assert any(migrated.receipt in i and message in i for i in issues), issues


def test_a_superseded_owner_that_comes_back_with_the_pin_is_refused(
    tmp_path, monkeypatch, capsys
):
    built = build_checkout(tmp_path, monkeypatch, old_layout=("historical-root",))
    git(built.repo, "branch", "-M", "main")
    land(built, capsys)
    move_pin(built.repo)
    git(built.repo, "checkout", built.base, "--", HISTORICAL_ROOT_OWNER)
    commit(built.repo, "re-pin and restore the old record")
    issues = guard(built, built.landing)
    assert any(
        built.receipt in issue and "also touches files of the landed" in issue
        for issue in issues
    ), issues
