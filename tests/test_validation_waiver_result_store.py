"""A stored waiver result is reused only under an equal key from a permitted writer.

A green full audit on protected main may store ``{key, result, trace}`` per
waiver. A later incremental audit reuses a waiver's stored result only when
the store was written by a permitted writer, the key computed now equals the
stored key, the waiver has not expired, and the selection did not select the
waiver. Otherwise the waiver is audited live.

Known-bad cases, each of which must refuse reuse:

- verifier ``main`` drift: the mode is ``main`` both times, but the resolved
  commit moved from A to B (a key over the string ``main`` would reuse);
- a moved verifier hold;
- environment drift: a Python patch version, one installed distribution
  version, the rustc version;
- a forged store: metadata of a pull_request or merge_group run, or of a ref
  other than protected main;
- a changed import, a changed corpus pin, a waiver record edit, and a new
  sibling module.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli
from axiom_encode import validation_waiver_result_store as store
from axiom_encode.validation_waiver_result_store import (
    RESULT_STORE_WRITER,
    ResultKeyContext,
    entry_material,
    open_result_store,
    result_keys,
    reuse_issue,
    write_result_store,
)
from axiom_encode.validation_waiver_scope import WaiverAuditScope
from axiom_encode.validation_waivers import WaiverEntry, WaiverMetadata
from tests.test_validation_waiver_audit_cli import _audit_args, _waiver_set
from tests.test_validation_waiver_incremental_cli import _run_audit
from tests.test_validation_waiver_incremental_cli import (
    audit_repo as _incremental_audit_repo,
)
from tests.test_validation_waiver_scope_rule_lookup import _rules, _write

audit_repo = _incremental_audit_repo

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40
WAIVED = "us/statutes/7/2015/a.yaml"
IMPORTED = "us/statutes/7/2016/b.yaml"
TODAY = date(2026, 12, 19)
PERMITTED = {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/main"}


def _context(**changes) -> ResultKeyContext:
    context = ResultKeyContext(
        verifier_commit=COMMIT_A,
        verifier_mode="main",
        engine_commit="e" * 40,
        composer_commit="f" * 40,
        artifact_engine_commit="d" * 40,
        corpus_release="us-rulespec-test",
        corpus_release_sha256="1" * 64,
        corpus_trust_roots_sha256="2" * 64,
        checkout="rulespec-us",
        python_version="3.14.3 (main, Feb  3 2026, 00:00:00) [Clang 17.0.0]",
        uv_lock_sha256="3" * 64,
        site_packages_sha256="4" * 64,
        runner_image="ubuntu24 20261214.1",
        rustc_version="rustc 1.92.0 (abcdef 2026-12-01)",
        flags={"rulespec_dependency_roots": [], "verifier_restate": False},
    )
    return replace(context, **changes)


def _entry(**changes) -> WaiverEntry:
    metadata = {
        "fingerprint": "sha256:" + "5" * 64,
        "owner": "@owner",
        "issue": "https://example.invalid/issues/1",
        "expires": "2027-03-01",
    }
    metadata.update(changes)
    return WaiverEntry(path=WAIVED, active=WaiverMetadata(**metadata))


TRACE = {
    "opened": [WAIVED, IMPORTED, ".axiom/toolchain.toml"],
    "opened_index_only": [],
    "probed": ["us/statutes/7/2024"],
    "listed": [],
    "listed_modeled": {"sibling": ["us/statutes/7/2015"]},
    "unhooked": {},
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = (tmp_path / "rulespec-us").resolve()
    _write(root, WAIVED, _rules(("snap_rate", "0.1")))
    _write(root, IMPORTED, _rules(("imported_rate", "0.2")))
    _write(root, ".axiom/toolchain.toml", "[toolchain]\n")
    _write(root, "known-validation-gaps.yaml", "validate_failures: {}\n")
    return root


def _key(root: Path, *, context=None, entry=None, trace=None) -> tuple[str, str]:
    keys = result_keys(
        root,
        waivers={
            WAIVED: (
                "active",
                entry_material(entry or _entry()),
                trace or TRACE,
            )
        },
        context=context or _context(),
    )
    return keys[WAIVED]


def test_the_key_is_stable_for_the_same_inputs(root: Path):
    first = _key(root)
    assert first[0] == "key"
    assert first == _key(root)


# Known-bad: the verifier mode stays `main`; its resolved commit moves.
def test_verifier_main_drift_changes_the_key(root: Path):
    assert _key(root, context=_context(verifier_commit=COMMIT_B)) != _key(root)


def test_the_string_main_is_never_a_verifier_commit(root: Path):
    status, reason = _key(root, context=_context(verifier_commit="main"))

    assert status == "unavailable"
    assert "verifier_commit" in reason


# Known-bad: a moved hold.
def test_a_moved_verifier_hold_changes_the_key(root: Path):
    held = _key(root, context=_context(verifier_mode="hold"))
    moved = _key(root, context=_context(verifier_mode="hold", verifier_commit=COMMIT_B))

    assert held[0] == moved[0] == "key"
    assert held != moved


# Known-bad: environment drift.
@pytest.mark.parametrize(
    "drift",
    [
        {"python_version": "3.14.4 (main, Mar  3 2026, 00:00:00) [Clang 17.0.0]"},
        {"rustc_version": "rustc 1.92.1 (fedcba 2026-12-08)"},
        {"uv_lock_sha256": "6" * 64},
        {"runner_image": "ubuntu24 20261221.1"},
    ],
)
def test_environment_drift_changes_the_key(root: Path, drift):
    assert _key(root, context=_context(**drift)) != _key(root)


class _Distribution:
    def __init__(self, name: str, version: str):
        self.metadata = {"Name": name}
        self.version = version


def test_one_installed_distribution_version_changes_the_freeze_digest():
    installed = [_Distribution("PyYAML", "6.0.2"), _Distribution("ruamel", "1")]
    with patch.object(store.importlib.metadata, "distributions", lambda: installed):
        before = store.site_packages_sha256()
        installed[0] = _Distribution("PyYAML", "6.0.3")
        after = store.site_packages_sha256()

    assert before != after


def test_the_freeze_digest_of_this_process_is_in_the_key_material():
    assert len(store.site_packages_sha256()) == 64
    assert store.python_version() == __import__("sys").version


# Known-bad: a changed import of the waived module.
def test_a_changed_import_changes_the_key(root: Path):
    before = _key(root)
    _write(root, IMPORTED, _rules(("imported_rate", "0.3")))

    assert _key(root) != before


# Known-bad: a changed corpus pin.
def test_a_changed_corpus_pin_changes_the_key(root: Path):
    assert _key(root, context=_context(corpus_release_sha256="7" * 64)) != _key(root)
    assert _key(root, context=_context(corpus_release="other")) != _key(root)


def test_the_corpus_pin_is_read_from_the_checked_toolchain(root: Path, tmp_path):
    class Release:
        public_key = "test-key"

    args = type("Args", (), {"corpus_path": tmp_path, "verifier_commit": COMMIT_A})()
    with patch.object(cli, "load_rulespec_local_corpus_release", lambda *a: Release()):
        _write(
            root,
            ".axiom/toolchain.toml",
            '[toolchain]\naxiom_corpus_release = "r1"\n'
            f'axiom_corpus_release_content_sha256 = "{"8" * 64}"\n',
        )
        first = cli._result_key_context(args, root)
        _write(
            root,
            ".axiom/toolchain.toml",
            '[toolchain]\naxiom_corpus_release = "r1"\n'
            f'axiom_corpus_release_content_sha256 = "{"9" * 64}"\n',
        )
        second = cli._result_key_context(args, root)

    assert first.corpus_release_sha256 == "8" * 64
    assert second.corpus_release_sha256 == "9" * 64
    assert first.corpus_trust_roots_sha256 == store.trust_roots_sha256("test-key")


# Known-bad: a waiver record edit.
@pytest.mark.parametrize(
    "edit",
    [
        {"fingerprint": "sha256:" + "0" * 64},
        {"owner": "@someone-else"},
        {"issue": "https://example.invalid/issues/2"},
        {"expires": "2027-03-02"},
    ],
)
def test_a_waiver_record_edit_changes_the_key(root: Path, edit):
    assert _key(root, entry=_entry(**edit)) != _key(root)


# Known-bad: a new sibling module.
def test_a_new_sibling_module_changes_the_key(root: Path):
    before = _key(root)
    _write(root, "us/statutes/7/2015/b.yaml", _rules(("sibling_rate", "0.4")))

    assert _key(root) != before


def test_a_probed_path_that_appears_changes_the_key(root: Path):
    before = _key(root)
    _write(root, "us/statutes/7/2024/e.yaml", _rules(("new_rate", "0.5")))

    assert _key(root) != before


def test_a_module_with_a_shared_rule_pair_changes_the_index_lookups(root: Path):
    trace = dict(TRACE, opened_index_only=["us/statutes/26/1/x.yaml"])
    before = _key(root, trace=trace)
    _write(root, "us/statutes/26/1/x.yaml", _rules(("snap_rate", "0.1")))

    assert _key(root, trace=trace) != before


def test_an_index_only_file_without_a_shared_pair_keeps_the_key(root: Path):
    trace = dict(TRACE, opened_index_only=["us/statutes/26/1/x.yaml"])
    _write(root, "us/statutes/26/1/x.yaml", _rules(("far_rate", "0.1")))
    before = _key(root, trace=trace)
    _write(root, "us/statutes/26/1/x.yaml", _rules(("far_rate", "0.2")))

    assert _key(root, trace=trace) == before


def test_an_unhooked_existence_test_makes_the_key_unavailable(root: Path):
    status, reason = _key(root, trace=dict(TRACE, unhooked={"os.access": 1}))

    assert status == "unavailable"
    assert "unhooked" in reason


def test_git_head_object_id_and_checkout_credentials_are_not_in_the_key():
    head = store._git_metadata_bytes
    assert head(".git/HEAD", b"a" * 40 + b"\n") == head(".git/HEAD", b"b" * 40)
    assert head(".git/HEAD", b"ref: refs/heads/main\n") != head(
        ".git/HEAD", b"ref: refs/heads/other\n"
    )
    config = b'[core]\n\tbare = false\n[http "https://github.com/"]\n'
    assert head(".git/config", config + b"\textraheader = AUTHORIZATION: x\n") == (
        head(".git/config", config + b"\tExtraHeader = AUTHORIZATION: y\n")
    )
    assert head(".git/config", config) != head(".git/config", config + b"[a]\n")


def _rulespec_executable_index_for_roots(paths: list[Path]) -> None:
    """Stands in for the placement index of the same name."""

    for path in paths:
        path.read_bytes()


def test_the_trace_marks_files_that_only_the_placement_index_opened(
    root: Path, monkeypatch
):
    from axiom_encode import validation_waiver_read_trace as read_trace
    from tests.test_validation_waiver_existence_trace import _traced

    monkeypatch.setitem(
        read_trace.MODELED_LISTINGS,
        (
            "tests/test_validation_waiver_result_store.py",
            "_rulespec_executable_index_for_roots",
        ),
        "index",
    )

    def step() -> None:
        _rulespec_executable_index_for_roots([root / WAIVED, root / IMPORTED])
        (root / WAIVED).read_bytes()

    segment = _traced(root, {WAIVED: step})[WAIVED]

    assert segment["opened"] == sorted([WAIVED, IMPORTED])
    assert segment["opened_index_only"] == [IMPORTED]


# The store: writer identity and reuse.


def _stored(tmp_path: Path, root: Path, environ, *, key=None, success=True):
    directory = tmp_path / "store"
    status, value = _key(root)
    assert status == "key"
    write_result_store(
        directory,
        environ=environ,
        verifier_commit=COMMIT_A,
        records={
            WAIVED: {
                "path": WAIVED,
                "key": key or value,
                "result": {"success": success, "kind": "active"},
                "trace": TRACE,
            }
        },
    )
    return directory, value


def test_the_writer_identity_is_one_constant():
    assert RESULT_STORE_WRITER.events == ("push", "schedule")
    assert RESULT_STORE_WRITER.ref == "refs/heads/main"


@pytest.mark.parametrize("event", ["push", "schedule"])
def test_a_permitted_store_is_reused_under_an_equal_key(tmp_path, root, event):
    environ = dict(PERMITTED, GITHUB_EVENT_NAME=event)
    directory, key = _stored(tmp_path, root, environ)

    opened = open_result_store(directory)

    assert reuse_issue(opened, WAIVED, key=key, entry=_entry(), today=TODAY) is None
    assert opened.metadata["writer"]["event"] == event


@pytest.mark.parametrize(
    "environ",
    [
        {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_REF": "refs/pull/1/merge"},
        {"GITHUB_EVENT_NAME": "merge_group", "GITHUB_REF": "refs/heads/gh-readonly"},
        {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/feature"},
        {"GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF": "refs/heads/main"},
        {},
    ],
)
def test_a_store_is_never_written_by_another_writer(tmp_path, root, environ):
    with pytest.raises(ValueError, match="not permitted"):
        _stored(tmp_path, root, environ)
    assert not (tmp_path / "store" / "metadata.json").exists()


# Known-bad: a forged store whose metadata names a pull_request or merge_group
# run, or a ref other than protected main.
@pytest.mark.parametrize(
    ("event", "ref"),
    [
        ("pull_request", "refs/heads/main"),
        ("merge_group", "refs/heads/main"),
        ("push", "refs/heads/feature"),
        ("schedule", "refs/tags/v1"),
    ],
)
def test_a_forged_store_is_never_read(tmp_path, root, event, ref):
    directory, _key_value = _stored(tmp_path, root, PERMITTED)
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["writer"].update(event=event, ref=ref)
    (directory / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="not written by a permitted writer"):
        open_result_store(directory)


def test_reuse_is_refused_for_a_different_key(tmp_path, root):
    directory, key = _stored(tmp_path, root, PERMITTED)
    opened = open_result_store(directory)
    drifted = _key(root, context=_context(verifier_commit=COMMIT_B))[1]

    assert reuse_issue(opened, WAIVED, key=drifted, entry=_entry(), today=TODAY) == (
        "key differs from the stored key"
    )


def test_an_expired_waiver_is_audited_live_even_under_an_equal_key(tmp_path, root):
    directory, key = _stored(tmp_path, root, PERMITTED)
    opened = open_result_store(directory)

    refusal = reuse_issue(
        opened, WAIVED, key=key, entry=_entry(), today=date(2027, 3, 1)
    )

    assert refusal == "waiver has expired"


def test_a_stored_result_that_is_not_green_is_not_reused(tmp_path, root):
    directory, key = _stored(tmp_path, root, PERMITTED, success=False)

    refusal = reuse_issue(
        open_result_store(directory), WAIVED, key=key, entry=_entry(), today=TODAY
    )

    assert refusal == "stored result is not a green audit result"


# The audit command.


def _key_inputs(tmp_path: Path, **changes) -> dict:
    lock = tmp_path / "uv.lock"
    lock.write_text("version = 1\n")
    inputs = {
        "verifier_commit": COMMIT_A,
        "verifier_mode": "main",
        "engine_commit": "e" * 40,
        "composer_commit": "f" * 40,
        "artifact_engine_commit": "d" * 40,
        "runner_image": "ubuntu24 20261214.1",
        "rustc_version": "rustc 1.92.0",
        "verifier_uv_lock": lock,
    }
    inputs.update(changes)
    return inputs


class _Release:
    public_key = "test-key"


@pytest.fixture
def keyed_repo(audit_repo, monkeypatch):
    audit_repo.waivers = _waiver_set(
        {
            path: WaiverEntry(
                path=path,
                active=WaiverMetadata(
                    fingerprint=entry.active.fingerprint,
                    owner="@owner",
                    issue="https://example.invalid/issues/1",
                    expires="2027-03-01",
                ),
            )
            for path, entry in audit_repo.waivers.entries.items()
        }
    )
    (audit_repo.root / ".axiom").mkdir(parents=True, exist_ok=True)
    (audit_repo.root / ".axiom" / "toolchain.toml").write_text(
        f'[toolchain]\naxiom_corpus_release = "r"\n'
        f'axiom_corpus_release_content_sha256 = "{"8" * 64}"\n'
    )
    monkeypatch.setattr(
        cli, "load_rulespec_local_corpus_release", lambda *args: _Release()
    )
    return audit_repo


def _audit(repo, capsys, inputs, *, scope=None, head=None, changed=(), passed=True):
    """Run the audit command; each audited waiver leaves a worker trace record."""

    repo.changed_file.write_text("".join(f"{path}\n" for path in changed))
    args = _audit_args(
        repo.root, repo.base_file, repo.changed_file, repo.root / "corpus"
    )
    for name, value in inputs.items():
        setattr(args, name, value)
    if scope is not None:
        args.scope = scope
    executed: list[str] = []

    def fingerprint(paths, **kwargs):
        rows = []
        for path in paths:
            relative = path.as_posix()
            executed.append(relative)
            cli._waiver_read_trace.record_waiver(
                relative,
                {
                    "opened": [relative],
                    "opened_index_only": [],
                    "probed": [],
                    "listed": [],
                    "listed_modeled": {},
                    "unhooked": {},
                },
            )
            rows.append(
                {
                    "path": relative,
                    "passed": False,
                    "fingerprint": repo.waivers.entries[relative].active.fingerprint
                    if passed
                    else "sha256:drifted",
                    "outcome": {},
                }
            )
        return rows

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[head or repo.waivers, repo.waivers],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch.object(
            cli,
            "_fingerprint_validation_waiver_modules_parallel",
            side_effect=fingerprint,
        ),
        patch.object(
            cli, "_fingerprint_validation_waiver_modules", side_effect=fingerprint
        ),
    ):
        code = cli._cmd_validation_waivers_audit(args)
    report = json.loads(capsys.readouterr().out)
    return code, report, executed


def _write_store(repo, capsys, tmp_path, monkeypatch, *, environ=PERMITTED, **kw):
    for name in ("GITHUB_EVENT_NAME", "GITHUB_REF"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    directory = tmp_path / "store"
    inputs = dict(_key_inputs(tmp_path), write_result_store=directory)
    code, report, executed = _audit(repo, capsys, inputs, **kw)
    return directory, code, report, executed


def test_a_green_full_audit_on_main_writes_one_record_per_waiver(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory, code, report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch
    )

    assert code == 0 and report["success"]
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["writer"]["event"] == "push"
    assert metadata["waivers"] == len(keyed_repo.paths)
    records = [
        json.loads(path.read_text()) for path in (directory / "waivers").iterdir()
    ]
    assert sorted(record["path"] for record in records) == sorted(keyed_repo.paths)
    assert all(record["key"].startswith("sha256:") for record in records)


@pytest.mark.parametrize("event", ["pull_request", "merge_group"])
def test_a_pull_request_or_merge_group_run_writes_no_store(
    keyed_repo, capsys, tmp_path, monkeypatch, event
):
    directory, code, _report, _executed = _write_store(
        keyed_repo,
        capsys,
        tmp_path,
        monkeypatch,
        environ={"GITHUB_EVENT_NAME": event, "GITHUB_REF": "refs/heads/main"},
    )

    assert code == 0
    assert not directory.exists()


def test_a_failing_full_audit_writes_no_store(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory, code, report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch, passed=False
    )

    assert code == 1 and not report["success"]
    assert not directory.exists()


def _select_nothing(paths, **kwargs):
    return WaiverAuditScope("incremental", (), {})


def test_an_incremental_audit_reuses_only_what_the_store_vouches_for(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory, _code, _report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch
    )
    for name in PERMITTED:
        monkeypatch.setenv(name, "")
    reader = dict(_key_inputs(tmp_path), read_result_store=directory)

    with patch.object(cli, "select_validation_waiver_scope", _select_nothing):
        code, report, executed = _audit(
            keyed_repo,
            capsys,
            reader,
            scope="incremental",
            changed=[keyed_repo.paths[0]],
        )
    assert code == 0
    assert executed == []
    assert report["result_store"]["reused"] == sorted(keyed_repo.paths)

    # Known-bad: the verifier mode is still `main`, its commit moved.
    drifted = dict(reader, verifier_commit=COMMIT_B)
    with patch.object(cli, "select_validation_waiver_scope", _select_nothing):
        code, report, executed = _audit(
            keyed_repo,
            capsys,
            drifted,
            scope="incremental",
            changed=[keyed_repo.paths[0]],
        )
    assert code == 0
    assert sorted(executed) == sorted(keyed_repo.paths)
    assert report["result_store"]["reused"] == []
    assert report["selection_reasons"][keyed_repo.paths[0]] == [
        "result store cannot vouch: key differs from the stored key"
    ]


def test_a_forged_store_makes_the_incremental_audit_audit_everything(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory, _code, _report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch
    )
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["writer"]["event"] = "merge_group"
    (directory / "metadata.json").write_text(json.dumps(metadata))
    reader = dict(_key_inputs(tmp_path), read_result_store=directory)

    with patch.object(cli, "select_validation_waiver_scope", _select_nothing):
        _code, report, executed = _audit(
            keyed_repo,
            capsys,
            reader,
            scope="incremental",
            changed=[keyed_repo.paths[0]],
        )

    assert sorted(executed) == sorted(keyed_repo.paths)
    assert (
        "not written by a permitted writer" in report["result_store"]["store_refusal"]
    )


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        (
            {"write_result_store": "store", "scope": "incremental"},
            "requires --scope full",
        ),
        ({"read_result_store": "store"}, "requires --scope incremental"),
        (
            {"write_result_store": "store", "verifier_commit": "main"},
            "--verifier-commit",
        ),
    ],
)
def test_store_options_need_their_scope_and_a_resolved_commit(
    audit_repo, capsys, tmp_path, inputs, message
):
    arguments = dict(_key_inputs(tmp_path))
    arguments.update(
        {
            name: tmp_path / value if name.endswith("_store") else value
            for name, value in inputs.items()
        }
    )

    with pytest.raises(ValueError, match=message):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


def test_the_store_is_never_written_inside_the_checkout(audit_repo, capsys, tmp_path):
    arguments = dict(
        _key_inputs(tmp_path), write_result_store=audit_repo.root / "store"
    )

    with pytest.raises(ValueError, match="--write-result-store"):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)
