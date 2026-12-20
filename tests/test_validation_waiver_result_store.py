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
  other than protected main; a self-attested store read without the run id
  and head commit that the caller verified, or with others;
- a changed import, a changed corpus pin, a waiver record edit, and a new
  sibling module;
- a changed file that the parent process read for every waiver, a changed
  dependency root, a changed engine binary or composer, and a changed import
  that Python never opened.
"""

from __future__ import annotations

import json
import os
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
RUN_ID = "4242"
HEAD_SHA = "c" * 40
REPOSITORY = "TheAxiomFoundation/rulespec-us"
PERMITTED = {
    "GITHUB_EVENT_NAME": "push",
    "GITHUB_REF": "refs/heads/main",
    "GITHUB_REF_PROTECTED": "true",
    "GITHUB_RUN_ID": RUN_ID,
    "GITHUB_SHA": HEAD_SHA,
    "GITHUB_REPOSITORY": REPOSITORY,
    "GITHUB_REPOSITORY_OWNER": "TheAxiomFoundation",
}
# Owner decision 2026-12-20: each writer that the rule refuses.
REFUSED_WRITERS = {
    "pull_request": dict(
        PERMITTED, GITHUB_EVENT_NAME="pull_request", GITHUB_REF="refs/pull/1/merge"
    ),
    "merge_group": dict(
        PERMITTED,
        GITHUB_EVENT_NAME="merge_group",
        GITHUB_REF="refs/heads/gh-readonly-queue/main/pr-1-" + "e" * 40,
    ),
    "workflow_dispatch on main": dict(PERMITTED, GITHUB_EVENT_NAME="workflow_dispatch"),
    "fork": dict(
        PERMITTED,
        GITHUB_REPOSITORY="someone/rulespec-us",
        GITHUB_REPOSITORY_OWNER="someone",
    ),
    "fork owner with the canonical repository name": dict(
        PERMITTED, GITHUB_REPOSITORY_OWNER="someone"
    ),
    "canonical owner with a fork repository": dict(
        PERMITTED, GITHUB_REPOSITORY="someone/rulespec-us"
    ),
    "push to a non-main ref": dict(PERMITTED, GITHUB_REF="refs/heads/feature"),
    "main without protection": {
        k: v for k, v in PERMITTED.items() if k != "GITHUB_REF_PROTECTED"
    },
    "main marked unprotected": dict(PERMITTED, GITHUB_REF_PROTECTED="false"),
    # Variant spellings: the rule compares exact values.
    "event spelled Push": dict(PERMITTED, GITHUB_EVENT_NAME="Push"),
    "event with a trailing space": dict(PERMITTED, GITHUB_EVENT_NAME="push "),
    "ref with a trailing space": dict(PERMITTED, GITHUB_REF="refs/heads/main "),
    "protection spelled True": dict(PERMITTED, GITHUB_REF_PROTECTED="True"),
    "protection spelled 1": dict(PERMITTED, GITHUB_REF_PROTECTED="1"),
    "protection empty": dict(PERMITTED, GITHUB_REF_PROTECTED=""),
    "owner in lowercase": dict(
        PERMITTED,
        GITHUB_REPOSITORY_OWNER="theaxiomfoundation",
        GITHUB_REPOSITORY="theaxiomfoundation/rulespec-us",
    ),
    "owner variable in lowercase": dict(
        PERMITTED, GITHUB_REPOSITORY_OWNER="theaxiomfoundation"
    ),
    "repository owner part in lowercase": dict(
        PERMITTED, GITHUB_REPOSITORY="theaxiomfoundation/rulespec-us"
    ),
    "repository without a name": dict(
        PERMITTED, GITHUB_REPOSITORY="TheAxiomFoundation"
    ),
}
# The command's options; the reader's repository comes from its environment.
TRUSTED = {"trusted_run_id": RUN_ID, "trusted_head_sha": HEAD_SHA}
OPEN = dict(TRUSTED, trusted_repository=REPOSITORY)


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
        engine_binaries_sha256="9" * 64,
        composer_sha256="0" * 64,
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
SHARED = {
    "opened": ["known-validation-gaps.yaml"],
    "probed": [],
    "listed": [],
    "listed_modeled": {},
    "unhooked": {},
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = (tmp_path / "rulespec-us").resolve()
    _write(
        root,
        WAIVED,
        _rules(("snap_rate", "0.1")).replace(
            "rules:", "imports:\n  - us:statutes/7/2016/b#imported_rate\nrules:", 1
        ),
    )
    _write(root, IMPORTED, _rules(("imported_rate", "0.2")))
    _write(root, ".axiom/toolchain.toml", "[toolchain]\n")
    _write(root, "known-validation-gaps.yaml", "validate_failures: {}\n")
    return root


def _key(
    root: Path, *, context=None, entry=None, trace=None, shared=SHARED
) -> tuple[str, str]:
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
        shared_trace=shared,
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


# Known-bad: a malformed store record is refused, not a crash.
@pytest.mark.parametrize("unhooked", [["os.access"], {"os.access": "1"}, "x"])
def test_malformed_unhooked_counts_make_the_key_unavailable(root: Path, unhooked):
    status, reason = _key(root, trace=dict(TRACE, unhooked=unhooked))

    assert status == "unavailable"
    assert "malformed" in reason


_UNTRACED = dict(TRACE, opened=[WAIVED, IMPORTED])


# Known-bad: an engine-pin change voids the key even when no trace saw the
# pin file and the claimed engine commit is stale.
@pytest.mark.parametrize(
    "shared_input", [".axiom/toolchain.toml", "known-validation-gaps.yaml"]
)
def test_a_changed_shared_dependency_changes_the_key(root: Path, shared_input):
    shared = dict(SHARED, opened=[])
    before = _key(root, trace=_UNTRACED, shared=shared)
    (root / shared_input).write_text((root / shared_input).read_text() + "# x\n")

    after = _key(root, trace=_UNTRACED, shared=shared)

    assert before[0] == after[0] == "key"
    assert before != after


def test_the_shared_dependencies_name_no_local_path(root: Path):
    from axiom_encode.validation_waiver_scope import _ReadSets

    paths = _ReadSets(root, ()).shared_dependencies()
    material = store._shared_dependency_material(root, sorted(paths))

    assert material[".axiom/toolchain.toml"] != "absent"
    assert all(str(root.parent) not in label for label in material)
    assert "../.git" in material
    # Another file outside the checkout is keyed by its digest alone.
    other = store._shared_dependency_material(root, [root.parent / "elsewhere"])
    assert other == {"outside": ["absent"]}


def test_the_selectors_read_sets_are_reused(root: Path, monkeypatch):
    from axiom_encode import validation_waiver_scope as scope

    reader = scope._ReadSets(root, ())
    expected = _key(root)
    calls = []
    original = scope._ReadSets.__init__

    def counted(self, *args, **kwargs):
        calls.append(args)
        original(self, *args, **kwargs)

    monkeypatch.setattr(scope._ReadSets, "__init__", counted)
    keys = result_keys(
        root,
        waivers={WAIVED: ("active", entry_material(_entry()), TRACE)},
        context=_context(),
        shared_trace=SHARED,
        read_sets=reader,
    )

    assert keys[WAIVED] == expected
    assert calls == []
    # Read sets of another root are not reused.
    other = (root.parent / "other" / "rulespec-us").resolve()
    _write(other, IMPORTED, _rules(("imported_rate", "0.2")))
    result_keys(
        root,
        waivers={WAIVED: ("active", entry_material(_entry()), TRACE)},
        context=_context(),
        shared_trace=SHARED,
        read_sets=scope._ReadSets(other, ()),
    )
    assert len(calls) == 2
    # Read sets of other dependency roots are not reused.
    dependency = (root.parent / "deps" / "rulespec-us").resolve()
    _write(dependency, "us/statutes/1.yaml", _rules(("federal_rate", "0.1")))
    result_keys(
        root,
        waivers={WAIVED: ("active", entry_material(_entry()), TRACE)},
        context=_context(),
        shared_trace=SHARED,
        read_sets=scope._ReadSets(root, (dependency,)),
    )
    assert len(calls) == 4


# The scans whose listings the key holds, and those it leaves to other parts.
@pytest.mark.parametrize(
    ("scan", "keyed"),
    [
        ("sibling", True),
        ("child", True),
        ("section", True),
        # Admission rejects any symlink: no waiver outcome depends on entries.
        ("admission", False),
        # The index's own listings are keyed by the index lookups.
        ("index", False),
    ],
)
def test_a_scan_listing_is_keyed_only_for_its_scan(root: Path, scan, keyed):
    _write(root, "us/statutes/26/1.yaml", _rules(("far_rate", "0.1")))
    trace = dict(TRACE, listed_modeled={scan: ["us/statutes/26"]})
    before = _key(root, trace=trace)
    (root / "us" / "statutes" / "26" / "notes.txt").write_text("x\n")

    after = _key(root, trace=trace)

    assert before[0] == after[0] == "key"
    assert (before != after) is keyed


# A directory that validation opened (no bytes) is keyed by its state.
def test_an_opened_directory_is_keyed_by_its_state(root: Path):
    trace = dict(TRACE, opened=[*TRACE["opened"], ".axiom"])
    status, _value = _key(root, trace=trace)

    assert status == "key"
    assert store._file_digest(root / ".axiom", ".axiom") == "directory"


def test_only_an_ancestor_git_marker_is_named_by_depth(tmp_path):
    checkout = tmp_path / "x" / "y" / "rulespec-us"
    ancestor = tmp_path / "x" / ".git"
    # As far above the checkout as the ancestor, but beside it.
    stranger = tmp_path / "elsewhere" / ".git"
    stranger.mkdir(parents=True)

    material = store._shared_dependency_material(checkout, [ancestor, stranger])

    assert material["../../.git"] == "absent"
    assert material["outside"] == ["directory"]


def test_git_head_object_id_and_branch_are_not_in_the_key():
    head = store._git_metadata_bytes
    assert head(".git/HEAD", b"a" * 40 + b"\n") == head(".git/HEAD", b"b" * 40)
    assert head(".git/HEAD", b"ref: refs/heads/main\n") == head(
        ".git/HEAD", b"ref: refs/heads/other\n"
    )
    assert head(".git/HEAD", b"ref: refs/tags/v1\n") != head(".git/HEAD", b"a" * 40)
    assert head(".git/HEAD", b"ref: refs/heads/main\n", keep_head=True) != head(
        ".git/HEAD", b"ref: refs/heads/other\n", keep_head=True
    )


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


# Known-bad: what the parent process read for every waiver changes.
def test_a_changed_shared_input_changes_the_key(root: Path):
    before = _key(root)
    _write(root, "known-validation-gaps.yaml", "validate_failures: {x: 1}\n")

    assert _key(root) != before


def test_without_the_shared_segment_the_key_is_unavailable(root: Path):
    status, reason = _key(root, shared=None)

    assert status == "unavailable"
    assert "shared segment" in reason


def test_a_shared_unhooked_existence_test_makes_the_key_unavailable(root: Path):
    status, reason = _key(root, shared=dict(SHARED, unhooked={"os.access": 1}))

    assert status == "unavailable"
    assert "unhooked" in reason


# Known-bad: an import that Python never opened (the trace lacks it).
def test_a_changed_import_outside_the_trace_changes_the_key(root: Path):
    trace = dict(TRACE, opened=[WAIVED])
    before = _key(root, trace=trace)
    _write(root, IMPORTED, _rules(("imported_rate", "0.9")))

    assert _key(root, trace=trace) != before


# Known-bad: the engine binary or the composer changes under the same commit.
@pytest.mark.parametrize(
    "drift", [{"engine_binaries_sha256": "7" * 64}, {"composer_sha256": "8" * 64}]
)
def test_a_changed_engine_or_composer_binary_changes_the_key(root: Path, drift):
    assert _key(root, context=_context(**drift)) != _key(root)


@pytest.mark.parametrize("missing", ["engine_binaries_sha256", "composer_sha256"])
def test_without_a_binary_digest_the_key_is_unavailable(root: Path, missing):
    status, _reason = _key(root, context=_context(**{missing: None}))

    assert status == "unavailable"


def test_the_engine_digest_covers_every_candidate_binary(tmp_path: Path):
    engine = tmp_path / "axiom-rules-engine"
    _write(engine, "target/release/axiom-rules-engine", "release-1")
    first = store.engine_binaries_sha256(engine)
    _write(engine, "target/debug/axiom-rules-engine", "debug-1")
    second = store.engine_binaries_sha256(engine)
    _write(engine, "target/release/axiom-rules-engine", "release-2")

    assert len({first, second, store.engine_binaries_sha256(engine)}) == 3
    assert store.engine_binaries_sha256(tmp_path / "none") is None
    assert store.engine_binaries_sha256(None) is None


# Known-bad: a dependency root changes under the same name.
def test_a_changed_dependency_root_changes_the_key_context(root: Path, tmp_path):
    dependency = tmp_path / "rulespec-us-federal"
    _write(dependency, "us/statutes/1.yaml", _rules(("federal_rate", "0.1")))
    args = type(
        "Args",
        (),
        {"corpus_path": tmp_path, "rulespec_dependency_root": [dependency]},
    )()
    first = cli._result_key_context(args, root)
    _write(dependency, "us/statutes/1.yaml", _rules(("federal_rate", "0.2")))
    second = cli._result_key_context(args, root)

    assert (
        first.flags["rulespec_dependency_roots"]
        != (second.flags["rulespec_dependency_roots"])
    )
    assert _key(root, context=_context(flags=first.flags)) != _key(
        root, context=_context(flags=second.flags)
    )


# Known-bad: the composition digest of every YAML file of the checkout.
def test_a_composition_key_covers_every_yaml_file(root: Path):
    material = store.composition_digest(root)
    _write(root, "us-ca/statutes/unrelated.yaml", _rules(("ca_rate", "0.1")))

    assert store.composition_digest(root) != material
    trace = dict(TRACE)
    base = dict(
        path=WAIVED,
        root=root,
        kind="active",
        entry=entry_material(_entry()),
        trace=trace,
        context=_context(),
        search_roots=(),
        index=store.IndexLookups(pairs={}, unknown={}),
        closure={},
        shared={},
    )
    assert store.waiver_result_key(**base, composition_sha256="1" * 64) != (
        store.waiver_result_key(**base, composition_sha256="2" * 64)
    )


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
        shared_trace=SHARED,
    )
    return directory, value


def test_the_writer_identity_is_one_constant():
    assert RESULT_STORE_WRITER.events == ("push", "schedule")
    assert RESULT_STORE_WRITER.ref == "refs/heads/main"
    assert RESULT_STORE_WRITER.protected_ref is True
    assert RESULT_STORE_WRITER.repository_owner == "TheAxiomFoundation"


@pytest.mark.parametrize("writer", sorted(REFUSED_WRITERS))
def test_the_rule_refuses_each_other_writer(writer):
    assert store.writer_identity_issue(REFUSED_WRITERS[writer]) is not None


# The owner check itself needs the full owner/name form.
def test_a_repository_without_a_name_fails_the_owner_check():
    issue = store.writer_identity_issue(
        dict(PERMITTED, GITHUB_REPOSITORY="TheAxiomFoundation")
    )

    assert issue is not None and "is not owned by" in issue


@pytest.mark.parametrize("event", ["push", "schedule"])
def test_the_rule_permits_push_and_schedule_on_protected_main(event):
    assert store.writer_identity_issue(dict(PERMITTED, GITHUB_EVENT_NAME=event)) is None


# Known-bad: a store whose recorded writer fields break the rule.
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ref_protected", "false"),
        ("ref_protected", None),
        ("repository_owner", "someone"),
        ("repository", "someone/rulespec-us"),
    ],
)
def test_a_store_whose_writer_breaks_the_rule_is_never_read(
    tmp_path, root, field, value
):
    directory, _key_value = _stored(tmp_path, root, PERMITTED)
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["writer"][field] = value
    (directory / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="not written by a permitted writer"):
        open_result_store(directory, **OPEN)


@pytest.mark.parametrize("event", ["push", "schedule"])
def test_a_permitted_store_is_reused_under_an_equal_key(tmp_path, root, event):
    environ = dict(PERMITTED, GITHUB_EVENT_NAME=event)
    directory, key = _stored(tmp_path, root, environ)

    opened = open_result_store(directory, **OPEN)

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
        {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/main"},
        dict(PERMITTED, GITHUB_SHA="main"),
        {k: v for k, v in PERMITTED.items() if k != "GITHUB_REPOSITORY"},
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
        open_result_store(directory, **OPEN)


# Known-bad (blocker): the writer's environment is only a claim. A store whose
# metadata says push on main is not read without the run id and head commit
# that the caller verified through the API, nor with other ones.
@pytest.mark.parametrize(
    ("trusted", "message"),
    [
        ({"trusted_run_id": None, "trusted_head_sha": HEAD_SHA}, "--trusted-run-id"),
        ({"trusted_run_id": RUN_ID, "trusted_head_sha": None}, "--trusted-head-sha"),
        ({"trusted_run_id": "4243", "trusted_head_sha": HEAD_SHA}, "verified run"),
        ({"trusted_run_id": RUN_ID, "trusted_head_sha": "d" * 40}, "verified head"),
    ],
)
def test_a_self_attested_store_needs_the_verified_run(tmp_path, root, trusted, message):
    directory, _key_value = _stored(tmp_path, root, PERMITTED)

    with pytest.raises(ValueError, match=message):
        open_result_store(directory, **trusted, trusted_repository=REPOSITORY)


# Known-bad: a store of the same run id and head in another repository.
@pytest.mark.parametrize(
    ("repository", "message"),
    [(None, "GITHUB_REPOSITORY"), ("other/rulespec-us", "names repository")],
)
def test_a_store_of_another_repository_is_never_read(
    tmp_path, root, repository, message
):
    directory, _key_value = _stored(tmp_path, root, PERMITTED)

    with pytest.raises(ValueError, match=message):
        open_result_store(directory, **TRUSTED, trusted_repository=repository)


def test_reuse_is_refused_for_a_different_key(tmp_path, root):
    directory, key = _stored(tmp_path, root, PERMITTED)
    opened = open_result_store(directory, **OPEN)
    drifted = _key(root, context=_context(verifier_commit=COMMIT_B))[1]

    assert reuse_issue(opened, WAIVED, key=drifted, entry=_entry(), today=TODAY) == (
        "key differs from the stored key"
    )


def test_an_expired_waiver_is_audited_live_even_under_an_equal_key(tmp_path, root):
    directory, key = _stored(tmp_path, root, PERMITTED)
    opened = open_result_store(directory, **OPEN)

    refusal = reuse_issue(
        opened, WAIVED, key=key, entry=_entry(), today=date(2027, 3, 1)
    )

    assert refusal == "waiver has expired"


def test_a_stored_result_that_is_not_green_is_not_reused(tmp_path, root):
    directory, key = _stored(tmp_path, root, PERMITTED, success=False)

    refusal = reuse_issue(
        open_result_store(directory, **OPEN),
        WAIVED,
        key=key,
        entry=_entry(),
        today=TODAY,
    )

    assert refusal == "stored result is not a green audit result"


# The audit command.


def _key_inputs(tmp_path: Path, **changes) -> dict:
    lock = tmp_path / "uv.lock"
    lock.write_text("version = 1\n")
    engine = tmp_path / "axiom-rules-engine"
    _write(engine, "target/release/axiom-rules-engine", "engine")
    composer = tmp_path / "axiom-compose"
    composer.write_text("composer")
    composer.chmod(0o755)
    inputs = {
        "verifier_commit": COMMIT_A,
        "verifier_mode": "main",
        "engine_commit": "e" * 40,
        "composer_commit": "f" * 40,
        "artifact_engine_commit": "d" * 40,
        "runner_image": "ubuntu24 20261214.1",
        "rustc_version": "rustc 1.92.0",
        "verifier_uv_lock": lock,
        "axiom_rules_path": engine,
        "axiom_compose_path": composer,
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
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_A)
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
    for name in PERMITTED:
        monkeypatch.delenv(name, raising=False)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    directory = tmp_path / "store"
    inputs = dict(_key_inputs(tmp_path), write_result_store=directory)
    code, report, executed = _audit(repo, capsys, inputs, **kw)
    return directory, code, report, executed


@pytest.mark.parametrize("event", ["push", "schedule"])
def test_a_green_full_audit_on_main_writes_one_record_per_waiver(
    keyed_repo, capsys, tmp_path, monkeypatch, event
):
    directory, code, report, _executed = _write_store(
        keyed_repo,
        capsys,
        tmp_path,
        monkeypatch,
        environ=dict(PERMITTED, GITHUB_EVENT_NAME=event),
    )

    assert code == 0 and report["success"]
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["writer"]["event"] == event
    assert metadata["writer"]["ref_protected"] == "true"
    assert metadata["writer"]["repository_owner"] == "TheAxiomFoundation"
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


@pytest.mark.parametrize("writer", sorted(REFUSED_WRITERS))
def test_a_refused_writer_writes_no_store_after_a_green_audit(
    keyed_repo, capsys, tmp_path, monkeypatch, writer
):
    for name in REFUSED_WRITERS[writer]:
        monkeypatch.delenv(name, raising=False)
    directory, code, report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch, environ=REFUSED_WRITERS[writer]
    )

    assert code == 0 and report["success"]
    assert not directory.exists()


# Known-bad: a partial audit, at the report gate (the argument check that
# --write-result-store requires --scope full is tested below).
def test_an_incremental_report_writes_no_store(root, tmp_path, monkeypatch, capsys):
    for name, value in PERMITTED.items():
        monkeypatch.setenv(name, value)
    directory = tmp_path / "store"

    cli._write_validation_waiver_result_store(
        None,
        root,
        directory,
        report={"scope": "incremental", "success": True, "results": []},
        segments=({}, {}),
        head=None,
        base=None,
    )

    assert not directory.exists()
    assert "not a green full audit" in capsys.readouterr().err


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
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    reader = dict(_key_inputs(tmp_path), read_result_store=directory, **TRUSTED)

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
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_B)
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
    reader = dict(_key_inputs(tmp_path), read_result_store=directory, **TRUSTED)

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


# Known-bad (blocker), through the command: no verified run id, no reuse.
def test_an_incremental_audit_without_a_verified_run_reuses_nothing(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory, _code, _report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch
    )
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
    assert report["result_store"]["reused"] == []
    assert "--trusted-run-id" in report["result_store"]["store_refusal"]


# The writer skips a run whose own process made an unhooked existence test.
def test_a_shared_unhooked_existence_test_writes_no_store(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    original = cli._waiver_read_trace.waiver_segments

    def segments():
        shared, waivers = original()
        return dict(shared, unhooked={"os.access": 1}), waivers

    monkeypatch.setattr(cli._waiver_read_trace, "waiver_segments", segments)

    directory, code, _report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch
    )

    assert code == 0
    assert not directory.exists()


# A run without its repository skips the write after a green audit.
def test_a_run_without_its_repository_writes_no_store(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    environ = {k: v for k, v in PERMITTED.items() if k != "GITHUB_REPOSITORY"}

    directory, code, _report, _executed = _write_store(
        keyed_repo, capsys, tmp_path, monkeypatch, environ=environ
    )

    assert code == 0
    assert not directory.exists()


def test_the_writer_refuses_a_claimed_commit_that_is_not_the_running_code(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_B)

    with pytest.raises(ValueError, match="not the commit of the running encoder"):
        _write_store(keyed_repo, capsys, tmp_path, monkeypatch)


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
    audit_repo, capsys, tmp_path, inputs, message, monkeypatch
):
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_A)
    arguments = dict(_key_inputs(tmp_path))
    arguments.update(
        {
            name: tmp_path / value if name.endswith("_store") else value
            for name, value in inputs.items()
        }
    )

    with pytest.raises(ValueError, match=message):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


def test_the_store_is_never_written_inside_the_checkout(
    audit_repo, capsys, tmp_path, monkeypatch
):
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_A)
    arguments = dict(
        _key_inputs(tmp_path), write_result_store=audit_repo.root / "store"
    )

    with pytest.raises(ValueError, match="--write-result-store"):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


def test_an_unreadable_dependency_root_makes_the_key_unavailable(root, tmp_path):
    args = type(
        "Args",
        (),
        {"corpus_path": tmp_path, "rulespec_dependency_root": [tmp_path / "absent"]},
    )()
    context = cli._result_key_context(args, root)

    status, reason = _key(root, context=_context(flags=context.flags))

    assert context.flags["rulespec_dependency_roots"] is None
    assert status == "unavailable"
    assert "flag input" in reason


# Known-bad: a claimed verifier commit that is not the running code's.
@pytest.mark.parametrize("running", [COMMIT_B, None])
def test_a_claimed_commit_that_is_not_running_leaves_no_key(
    root, tmp_path, monkeypatch, running
):
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: running)
    args = type("Args", (), {"corpus_path": tmp_path, "verifier_commit": COMMIT_A})()

    context = cli._result_key_context(args, root)

    assert context.verifier_commit is None
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_A)
    assert cli._result_key_context(args, root).verifier_commit == COMMIT_A


# A real Git checkout: the Git identity inputs include the global and system
# configurations, outside the checkout.


def _git(root: Path, *arguments: str) -> None:
    import subprocess

    subprocess.run(
        ["git", "-C", str(root), *arguments], check=True, capture_output=True
    )


_ORIGIN = "https://github.com/TheAxiomFoundation/rulespec-us"


def _actions_checkout(
    root: Path, home: Path, temp: Path, *, branch: str, token: str, run: str
) -> None:
    """The Git files that actions/checkout leaves for one run of one tree."""

    head = f"ref: refs/heads/{branch}\n" if branch else "e" * 40 + "\n"
    (root / ".git" / "HEAD").write_text(head)
    credentials = temp / f"git-credentials-{run}.config"
    credentials.write_text(
        f'[http "https://github.com/"]\n\textraheader = AUTHORIZATION: basic {token}\n'
    )
    for stale in temp.glob("git-credentials-*.config"):
        if stale != credentials:
            stale.unlink()
    config = (
        "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n"
        "\tbare = false\n\tlogallrefupdates = true\n"
        f'[remote "origin"]\n\turl = {_ORIGIN}\n'
        "\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
        f'[includeIf "gitdir:{root}/.git"]\n\tpath = {credentials}\n'
        f'[http "https://github.com/"]\n\textraheader = AUTHORIZATION: basic {token}\n'
    )
    if branch:
        config += (
            f'[branch "{branch}"]\n\tremote = origin\n\tmerge = refs/heads/{branch}\n'
        )
    (root / ".git" / "config").write_text(config)
    (home / ".gitconfig").write_text(
        f"[safe]\n\tdirectory = {root}\n"
        f'[http "https://github.com/"]\n\textraheader = AUTHORIZATION: basic {token}\n'
    )


@pytest.fixture
def git_root(root: Path, tmp_path: Path, monkeypatch) -> tuple[Path, Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    temp = tmp_path / "runner-temp"
    temp.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("GIT_CONFIG_GLOBAL", raising=False)
    monkeypatch.delenv("GIT_CONFIG_SYSTEM", raising=False)
    _git(root, "init", "-q")
    return root, home, temp


def test_a_real_git_checkout_has_a_key(git_root):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")

    status, value = _key(root)

    assert status == "key", value
    from axiom_encode.validation_waiver_scope import _ReadSets

    reader = _ReadSets(root, ())
    material = store._shared_dependency_material(
        root,
        sorted(reader.shared_dependencies()),
        config_inputs=reader.git_config_inputs,
    )
    # Git configuration files are keyed by Git's listing, not by bytes.
    assert ".git/config" not in material and ".git/HEAD" in material
    assert material["outside"] == []
    assert all(str(root.parent) not in label for label in material)
    config = store._git_config_material(root)
    keys = [key for _label, key, _value in config["entries"]]
    assert "remote.origin.url" in keys
    assert not any(key.lower().endswith(".extraheader") for key in keys)
    assert not any(key.startswith("branch.") or key == "safe.directory" for key in keys)
    labels = {label for label, _key, _value in config["entries"]}
    assert all(str(root.parent) not in label for label in labels)


def test_push_and_merge_group_checkouts_of_one_tree_have_the_same_key(git_root):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    push = _key(root)
    queue = "gh-readonly-queue/main/pr-12-" + "e" * 40
    _actions_checkout(root, home, temp, branch=queue, token="two", run="2")
    merge_group = _key(root)
    _actions_checkout(root, home, temp, branch="", token="three", run="3")
    detached = _key(root)

    assert push[0] == "key"
    assert push == merge_group == detached


# Known-bad: a global configuration can rewrite the origin.
def test_a_changed_global_git_config_changes_the_key(git_root):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    before = _key(root)
    with (home / ".gitconfig").open("a") as config:
        config.write(
            '[url "https://example.invalid/"]\n\tinsteadOf = https://github.com/\n'
        )

    assert before != _key(root)


# Known-bad: an included configuration file outside the checkout.
def test_a_changed_included_git_config_changes_the_key(git_root):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    before = _key(root)
    with next(temp.glob("git-credentials-*.config")).open("a") as config:
        config.write("[core]\n\tworktree = /elsewhere\n")

    assert before != _key(root)


# Known-bad: Git loads includes in order, and the last origin wins. Swapping
# the contents of two included files changes the effective origin.
def test_swapped_included_git_configs_change_the_key(git_root):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    first, second = temp / "a.config", temp / "b.config"
    with (root / ".git" / "config").open("a") as config:
        config.write(f"[include]\n\tpath = {first}\n\tpath = {second}\n")
    origin = '[remote "origin"]\n\turl = https://github.com/TheAxiomFoundation/{}\n'
    first.write_text(origin.format("rulespec-us"))
    second.write_text(origin.format("rulespec-zz"))
    before = _key(root)
    first.write_text(origin.format("rulespec-zz"))
    second.write_text(origin.format("rulespec-us"))
    after = _key(root)

    assert before[0] == after[0] == "key"
    assert before != after


# Known-bad: a Git probe error (a custom global configuration) is not a crash.
def test_a_git_probe_error_makes_every_key_unavailable(git_root, monkeypatch):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))

    status, reason = _key(root)

    assert status == "unavailable"
    assert "Custom Git configuration" in reason


def test_the_writer_skips_waivers_whose_git_probe_fails(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    from axiom_encode import validation_waiver_scope as scope
    from axiom_encode.repo_routing import _GitProbeError

    def probe_fails(self):
        raise _GitProbeError("Custom Git configuration environment observed")

    monkeypatch.setattr(scope._ReadSets, "shared_dependencies", probe_fails)
    directory = tmp_path / "store"
    for name, value in PERMITTED.items():
        monkeypatch.setenv(name, value)
    inputs = dict(_key_inputs(tmp_path), write_result_store=directory)

    code, report, _executed = _audit(keyed_repo, capsys, inputs)

    assert code == 0 and report["success"]
    assert not list((directory / "waivers").iterdir())


# Known-bad: Git's value parser, not a hand parser, decides which file an
# include names: an inline or trailing comment, a continued value, a key on
# the section line. Swapping the two targets' contents swaps the origin.
@pytest.mark.parametrize(
    "includes",
    [
        "[include]\n\tpath = {a} ; x\n\tpath = {b} ; x\n",
        "[include]\n\tpath = {a}#x\n\tpath = {b}#x\n",
        "[include]\n\tpath = \\\n{a}\n\tpath = \\\n{b}\n",
        "[include] path = {a}\n[include] path = {b}\n",
    ],
)
def test_swapped_includes_change_the_key_however_git_spells_them(git_root, includes):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    first, second = temp / "a.config", temp / "b.config"
    with (root / ".git" / "config").open("a") as config:
        config.write(includes.format(a=first, b=second))
    origin = '[remote "origin"]\n\turl = https://github.com/TheAxiomFoundation/{}\n'
    first.write_text(origin.format("rulespec-us"))
    second.write_text(origin.format("rulespec-zz"))
    before = _key(root)
    first.write_text(origin.format("rulespec-zz"))
    second.write_text(origin.format("rulespec-us"))
    after = _key(root)

    assert before[0] == after[0] == "key"
    assert before != after


# The scope reads which file each entry comes from (its Git inputs), so an
# entry that moves to another file, in the same load order, changes the key.
def test_the_origin_of_each_git_config_entry_is_in_the_key(git_root):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    moved = temp / "moved.config"
    moved.write_text("")
    with (root / ".git" / "config").open("a") as config:
        config.write(f"[include]\n\tpath = {moved}\n[core]\n\tabbrev = 12\n")
    before = _key(root)
    text = (root / ".git" / "config").read_text()
    (root / ".git" / "config").write_text(text.replace("[core]\n\tabbrev = 12\n", ""))
    moved.write_text("[core]\n\tabbrev = 12\n")

    after = _key(root)

    assert before[0] == after[0] == "key"
    assert before != after


# Known-bad: an onbranch include in any configuration file loads entries by
# branch name, so the branch in HEAD stays in the key.
@pytest.mark.parametrize("where", ["local", "included", "global"])
def test_an_onbranch_include_keeps_the_raw_head(git_root, where):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    onbranch = '[includeIf "onbranch:main"]\n\tpath = branch.config\n'
    target = {
        "local": root / ".git" / "config",
        "included": next(temp.glob("git-credentials-*.config")),
        "global": home / ".gitconfig",
    }[where]
    with target.open("a") as config:
        config.write(onbranch)
    on_main = _key(root, trace=dict(TRACE, opened=[*TRACE["opened"], ".git/HEAD"]))
    (root / ".git" / "HEAD").write_text("ref: refs/heads/other\n")
    on_other = _key(root, trace=dict(TRACE, opened=[*TRACE["opened"], ".git/HEAD"]))

    assert on_main[0] == on_other[0] == "key"
    assert on_main != on_other


# Known-bad: a global configuration that is a FIFO would hang Git's reading.
def test_a_git_config_that_is_not_a_plain_file_is_refused(root: Path, tmp_path):
    fifo = tmp_path / "gitconfig-fifo"
    os.mkfifo(fifo)

    with pytest.raises(store.ResultKeyUnavailable, match="not plain"):
        store._shared_dependency_material(root, [fifo], config_inputs=[fifo])


# Known-bad: a configuration that includes itself; Git refuses the cycle.
def test_a_self_including_git_config_makes_the_key_unavailable(git_root):
    root, home, temp = git_root
    _actions_checkout(root, home, temp, branch="main", token="one", run="1")
    with (root / ".git" / "config").open("a") as config:
        config.write("[include]\n\tpath = config\n")

    status, _reason = _key(root)

    assert status == "unavailable"
    # Git refuses the cycle (include depth); so does the checkout probe.
    with pytest.raises(store.ResultKeyUnavailable, match="Git configuration"):
        store._git_config_material(root)


# Known-bad: a Git probe error for one waiver's read set is not a crash.
def test_a_git_probe_error_for_one_waiver_leaves_its_key_unavailable(root, monkeypatch):
    from axiom_encode import validation_waiver_scope as scope
    from axiom_encode.repo_routing import _GitProbeError

    def probe_fails(self, path):
        raise _GitProbeError("Git identity could not be checked")

    monkeypatch.setattr(scope._ReadSets, "waiver", probe_fails)

    status, reason = _key(root)

    assert status == "unavailable"
    assert "read set unknown" in reason
