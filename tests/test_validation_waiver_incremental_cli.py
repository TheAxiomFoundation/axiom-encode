"""Incremental audit CLI reports, defaults, partitioning, and strict transitions."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from axiom_encode import cli, gate_lane
from axiom_encode.validation_waiver_scope import WaiverAuditScope
from tests.signing_lane_patch import patch_cli_and_lane
from tests.test_validation_waiver_audit_cli import (
    _audit_args,
    _entry,
    _metadata,
    _waiver_set,
)
from tests.test_validation_waiver_scope import _module


@pytest.fixture
def audit_repo(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    paths = (
        "us-ca/statutes/a.yaml",
        "us-ca/statutes/b.yaml",
        "us-ca/statutes/c.yaml",
        "us-ny/statutes/z.yaml",
    )
    for path in paths:
        _module(root, path)
    (root / "known-validation-gaps.yaml").write_text("validate_failures: {}\n")
    base_file = tmp_path / "protected-base.yaml"
    base_file.write_text("validate_failures: {}\n")
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text("")
    entries = {
        path: _entry(path, active=_metadata(f"sha256:{index}"))
        for index, path in enumerate(paths)
    }
    return SimpleNamespace(
        root=root,
        paths=paths,
        base_file=base_file,
        changed_file=changed_file,
        waivers=_waiver_set(entries),
    )


def _run_audit(
    repo,
    capsys,
    *,
    changed=(),
    scope=None,
    partition_key=None,
    head=None,
    transition_issues=(),
    as_json=True,
    execution_inputs=None,
):
    repo.changed_file.write_text("".join(f"{path}\n" for path in changed))
    args = _audit_args(
        repo.root, repo.base_file, repo.changed_file, repo.root / "corpus"
    )
    for name, value in (execution_inputs or {}).items():
        setattr(args, name, value)
    if scope is not None:
        args.scope = scope
    if partition_key is not None:
        args.partition_key = partition_key
        args.partition_keys_json = '["shard-b", "shard-a"]'
    args.json = as_json
    executed = []

    def fingerprint(paths, **kwargs):
        executed.extend(path.as_posix() for path in paths)
        return [
            {
                "path": path.as_posix(),
                "passed": False,
                "fingerprint": repo.waivers.entries[path.as_posix()].active.fingerprint,
                "outcome": {},
            }
            for path in paths
        ]

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[head or repo.waivers, repo.waivers],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=transition_issues,
        ),
        patch_cli_and_lane(
            "_fingerprint_validation_waiver_modules_parallel",
            side_effect=fingerprint,
        ),
    ):
        code = gate_lane._cmd_validation_waivers_audit(args)
    output = capsys.readouterr()
    report = json.loads(output.out) if as_json else output.out
    return code, report, executed


def test_default_full_report_keeps_existing_payload_and_audits_every_path(
    audit_repo,
    capsys,
):
    with patch_cli_and_lane(
        "select_validation_waiver_scope",
        side_effect=AssertionError("full mode must not select incrementally"),
    ):
        code, report, executed = _run_audit(audit_repo, capsys, changed=["README.md"])

    assert code == 0
    assert executed == list(audit_repo.paths)
    assert report.pop("scope") == "full"
    assert report == {
        "success": True,
        "root": str(audit_repo.root),
        "waivers": "known-validation-gaps.yaml",
        "checked": 4,
        "results": [
            {
                "path": path,
                "kind": "active",
                "passed": False,
                "fingerprint": f"sha256:{index}",
                "outcome": {},
                "expected_fingerprint": f"sha256:{index}",
                "success": True,
            }
            for index, path in enumerate(audit_repo.paths)
        ],
        "errors": [],
    }


def test_explicit_full_and_default_reports_are_identical(audit_repo, capsys):
    default = _run_audit(audit_repo, capsys, changed=[audit_repo.paths[0]])
    explicit = _run_audit(
        audit_repo, capsys, changed=[audit_repo.paths[0]], scope="full"
    )

    assert default == explicit


def test_incremental_empty_change_set_audits_every_waiver(audit_repo, capsys):
    code, report, executed = _run_audit(
        audit_repo, capsys, changed=[], scope="incremental"
    )

    assert code == 0
    assert executed == list(audit_repo.paths)
    assert report["scope"] == "full"
    assert report["checked"] == report["selected"] == report["total_waivers"] == 4
    assert report["fallback_reason"] == "no changed path was given"


def test_incremental_audits_everything_when_the_ledger_left_the_protected_base(
    audit_repo, capsys
):
    """The head ledger drops an active waiver whose module still fails.

    The protected base keeps the record and the caller's changed paths name
    only a document. The full scope fails on the dropped waiver; the
    incremental scope must not pass with nothing checked.
    """

    dropped = audit_repo.paths[2]
    head = _waiver_set(
        {
            path: entry
            for path, entry in audit_repo.waivers.entries.items()
            if path != dropped
        }
    )
    (audit_repo.root / "README.md").write_text("# Notes\n", encoding="utf-8")

    def recheck(paths, **kwargs):
        # The isolated recheck of a discrepancy confirms the same failure.
        return [
            {
                "path": path.as_posix(),
                "passed": False,
                "fingerprint": audit_repo.waivers.entries[
                    path.as_posix()
                ].active.fingerprint,
                "outcome": {},
            }
            for path in paths
        ]

    reports = {}
    for scope in ("full", "incremental"):
        with patch_cli_and_lane(
            "_fingerprint_validation_waiver_modules", side_effect=recheck
        ):
            code, reports[scope], executed = _run_audit(
                audit_repo, capsys, changed=["README.md"], scope=scope, head=head
            )
        assert code == 1
        assert executed == list(audit_repo.paths)
        assert reports[scope]["errors"] == [
            f"{dropped}: removed active waiver still has a failing module"
        ]

    incremental = reports["incremental"]
    assert incremental["scope"] == "full"
    assert incremental["checked"] == incremental["selected"] == 4
    assert incremental["fallback_reason"] == (
        "known-validation-gaps.yaml differs from the protected base ledger and "
        "is not among the changed paths"
    )
    assert sorted(incremental["selection_reasons"]) == list(audit_repo.paths)


def test_incremental_compares_ledger_bytes_as_well_as_records(audit_repo, capsys):
    (audit_repo.root / "README.md").write_text("# Notes\n", encoding="utf-8")
    # Same parsed records (the loader is the fixture's), different bytes.
    (audit_repo.root / "known-validation-gaps.yaml").write_text(
        "validate_failures: {}\n# edited\n", encoding="utf-8"
    )

    code, report, executed = _run_audit(
        audit_repo, capsys, changed=["README.md"], scope="incremental"
    )

    assert code == 0
    assert report["scope"] == "full"
    assert executed == list(audit_repo.paths)
    assert "differs from the protected base ledger" in report["fallback_reason"]


def test_incremental_unreadable_ledger_file_counts_as_a_difference(audit_repo, capsys):
    (audit_repo.root / "README.md").write_text("# Notes\n", encoding="utf-8")
    audit_repo.base_file.unlink()

    code, report, executed = _run_audit(
        audit_repo, capsys, changed=["README.md"], scope="incremental"
    )

    assert code == 0
    assert report["scope"] == "full"
    assert executed == list(audit_repo.paths)


def test_ledger_guard_keeps_each_partition_to_what_it_owns(audit_repo, capsys):
    (audit_repo.root / "README.md").write_text("# Notes\n", encoding="utf-8")
    (audit_repo.root / "known-validation-gaps.yaml").write_text(
        "validate_failures: {}\n# edited\n", encoding="utf-8"
    )

    code, report, executed = _run_audit(
        audit_repo,
        capsys,
        changed=["README.md"],
        scope="incremental",
        partition_key="shard-b",
    )

    assert code == 0
    assert report["scope"] == "full"
    assert executed == [audit_repo.paths[1], audit_repo.paths[3]]
    assert report["selected"] == 2


def test_unchanged_ledger_keeps_the_incremental_scope(audit_repo, capsys):
    (audit_repo.root / "README.md").write_text("# Notes\n", encoding="utf-8")

    code, report, executed = _run_audit(
        audit_repo, capsys, changed=["README.md"], scope="incremental"
    )

    assert code == 0
    assert report["scope"] == "incremental"
    assert executed == []
    assert "fallback_reason" not in report


@pytest.mark.parametrize("changed", [["README.md"], ["docs/guide.md"]])
def test_incremental_inert_changes_report_zero_without_fingerprinting(
    audit_repo,
    capsys,
    changed,
):
    for relative in changed:
        document = audit_repo.root / relative
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text("# Documentation\n", encoding="utf-8")
    code, report, executed = _run_audit(
        audit_repo, capsys, changed=changed, scope="incremental"
    )

    assert code == 0
    assert executed == []
    assert report["scope"] == "incremental"
    assert report["checked"] == report["selected"] == 0
    assert report["total_waivers"] == 4
    assert report["selection_reasons"] == {}
    assert "fallback_reason" not in report


@pytest.mark.parametrize(
    "input_argument", ["corpus_path", "axiom_rules_path", "axiom_compose_path"]
)
def test_incremental_configured_execution_input_change_reports_full_fallback(
    audit_repo, capsys, input_argument
):
    changed = "docs/execution/compose.md"
    candidate = audit_repo.root / changed
    candidate.parent.mkdir(parents=True)
    candidate.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    candidate.chmod(0o700)
    configured = (
        candidate if input_argument == "axiom_compose_path" else candidate.parent
    )

    code, report, executed = _run_audit(
        audit_repo,
        capsys,
        changed=[changed],
        scope="incremental",
        execution_inputs={input_argument: str(configured)},
    )

    assert code == 0
    assert executed == list(audit_repo.paths)
    assert report["scope"] == "full"
    assert report["selected"] == report["checked"] == report["total_waivers"] == 4
    assert report["fallback_reason"] == f"configured execution input changed: {changed}"
    assert set(report["selection_reasons"]) == set(audit_repo.paths)


@pytest.mark.parametrize(
    "input_argument", ["corpus_path", "axiom_rules_path", "axiom_compose_path"]
)
def test_incremental_execution_input_case_alias_reports_full_fallback(
    audit_repo, capsys, input_argument
):
    changed = "docs/execution/compose.md"
    actual = audit_repo.root / changed
    actual.parent.mkdir(parents=True)
    actual.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    actual.chmod(0o700)
    configured = audit_repo.root / "docs/EXECUTION"
    if input_argument == "axiom_compose_path":
        configured /= "COMPOSE.md"
        if not configured.exists():
            # The composer path must name an existing executable. Only a
            # case-insensitive filesystem makes the upper-case spelling name
            # the changed file; on a case-sensitive one it names nothing.
            pytest.skip("case-sensitive filesystem: the alias names no executable")

    code, report, executed = _run_audit(
        audit_repo,
        capsys,
        changed=[changed],
        scope="incremental",
        execution_inputs={input_argument: str(configured)},
    )

    assert code == 0
    assert executed == list(audit_repo.paths)
    assert report["scope"] == "full"
    assert report["selected"] == report["checked"] == report["total_waivers"] == 4
    assert report["fallback_reason"] == f"configured execution input changed: {changed}"
    assert set(report["selection_reasons"]) == set(audit_repo.paths)


def test_incremental_ignores_mock_execution_arguments_and_does_not_admit_unused_inputs(
    audit_repo, capsys
):
    document = audit_repo.root / "docs/guide.md"
    document.parent.mkdir()
    document.write_text("# Documentation\n", encoding="utf-8")
    with patch_cli_and_lane(
        "_resolve_optional_axiom_compose_path",
        side_effect=AssertionError("empty audit must not admit or execute a composer"),
    ):
        code, report, executed = _run_audit(
            audit_repo,
            capsys,
            changed=["docs/guide.md"],
            scope="incremental",
            execution_inputs={
                "corpus_path": None,
                "axiom_rules_path": Mock(),
                "axiom_compose_path": Mock(),
            },
        )

    assert code == 0
    assert executed == []
    assert report["scope"] == "incremental"
    assert report["selected"] == 0
    assert "fallback_reason" not in report


def test_incremental_companion_change_reports_selection_reason(audit_repo, capsys):
    companion = audit_repo.paths[0].removesuffix(".yaml") + ".test.yaml"
    (audit_repo.root / companion).write_text("cases: []\n", encoding="utf-8")
    code, report, executed = _run_audit(
        audit_repo, capsys, changed=[companion], scope="incremental"
    )

    assert code == 0
    assert executed == [audit_repo.paths[0]]
    assert report["scope"] == "incremental"
    assert report["selected"] == report["checked"] == 1
    assert report["total_waivers"] == 4
    assert set(report["selection_reasons"]) == {audit_repo.paths[0]}
    assert companion in "; ".join(report["selection_reasons"][audit_repo.paths[0]])


def test_partitioning_uses_complete_ledger_and_is_exhaustive(audit_repo, capsys):
    reports = []
    executed_parts = []
    for key in ("shard-a", "shard-b"):
        code, report, executed = _run_audit(
            audit_repo,
            capsys,
            changed=[audit_repo.paths[0]],
            scope="incremental",
            partition_key=key,
        )
        assert code == 0
        assert report["scope"] == "incremental"
        assert report["selected"] == len(executed) == report["checked"]
        assert report["total_waivers"] == 4
        assert report["partition"]["total_paths"] == 4
        assert set(report["selection_reasons"]) == set(executed)
        reports.append(report)
        executed_parts.append(set(executed))

    assert reports[0]["selected"] == 2
    assert reports[1]["selected"] == 1
    assert executed_parts[0].isdisjoint(executed_parts[1])
    assert set.union(*executed_parts) == set(audit_repo.paths[:3])


def _signed_change(repo, module: str) -> list[str]:
    _module(repo.root, module)
    companion = module.removesuffix(".yaml") + ".test.yaml"
    (repo.root / companion).write_text("[]\n", encoding="utf-8")
    manifest = f".axiom/encoding-manifests/{module.removesuffix('.yaml')}.json"
    (repo.root / manifest).parent.mkdir(parents=True, exist_ok=True)
    (repo.root / manifest).write_text("{}\n", encoding="utf-8")
    return [module, companion, manifest]


def test_signed_pull_request_change_audits_only_its_jurisdiction(audit_repo, capsys):
    changed = _signed_change(audit_repo, "us-ny/statutes/new.yaml")

    code, report, executed = _run_audit(
        audit_repo, capsys, changed=changed, scope="incremental"
    )

    assert code == 0
    assert executed == ["us-ny/statutes/z.yaml"]
    assert report["scope"] == "incremental"
    assert "fallback_reason" not in report
    assert report["selected"] == report["checked"] == 1
    assert report["total_waivers"] == 4
    assert report["selection_reasons"] == {
        "us-ny/statutes/z.yaml": [
            "validation searches changed module: us-ny/statutes/new.yaml"
        ]
    }


@pytest.mark.parametrize(
    "extra",
    [
        ".axiom/toolchain.toml",
        ".axiom/workflow-toolchain.toml",
        ".axiom/pending-validation-fingerprints.json",
        ".axiom/encoding-manifests/statutes/26/1.json",
        "known-validation-gaps.yaml",
    ],
)
def test_signed_change_with_a_shared_axiom_path_still_audits_everything(
    audit_repo, capsys, extra
):
    changed = [*_signed_change(audit_repo, "us-ny/statutes/new.yaml"), extra]

    code, report, executed = _run_audit(
        audit_repo, capsys, changed=changed, scope="incremental"
    )

    assert code == 0
    assert executed == list(audit_repo.paths)
    assert report["scope"] == "full"
    assert report["fallback_reason"] == (
        f"unclassified or shared validation input changed: {extra}"
    )


def test_each_partition_selects_only_among_the_waivers_it_owns(audit_repo, capsys):
    changed = _signed_change(audit_repo, "us-ca/statutes/new.yaml")
    seen: dict[str, list[str]] = {}
    original = gate_lane.select_validation_waiver_scope

    def spy(paths, **kwargs):
        seen[key] = list(paths)
        return original(paths, **kwargs)

    reports = {}
    with patch_cli_and_lane("select_validation_waiver_scope", side_effect=spy):
        for key in ("shard-a", "shard-b"):
            code, reports[key], executed = _run_audit(
                audit_repo,
                capsys,
                changed=changed,
                scope="incremental",
                partition_key=key,
            )
            assert code == 0
            assert executed == sorted(reports[key]["selection_reasons"])

    # Round-robin ownership over the sorted complete ledger.
    assert seen == {
        "shard-a": [audit_repo.paths[0], audit_repo.paths[2]],
        "shard-b": [audit_repo.paths[1], audit_repo.paths[3]],
    }
    assert set(reports["shard-a"]["selection_reasons"]) == {
        audit_repo.paths[0],
        audit_repo.paths[2],
    }
    assert set(reports["shard-b"]["selection_reasons"]) == {audit_repo.paths[1]}
    code, whole, _executed = _run_audit(
        audit_repo, capsys, changed=changed, scope="incremental"
    )
    assert code == 0
    assert whole["selection_reasons"] == {
        **reports["shard-a"]["selection_reasons"],
        **reports["shard-b"]["selection_reasons"],
    }


def test_selection_can_never_widen_the_partition_a_job_owns(audit_repo, capsys):
    everything = WaiverAuditScope(
        "full",
        tuple(audit_repo.paths),
        {path: ["full audit fallback: uncertain"] for path in audit_repo.paths},
        "uncertain",
    )
    with patch_cli_and_lane("select_validation_waiver_scope", return_value=everything):
        code, report, executed = _run_audit(
            audit_repo,
            capsys,
            changed=[audit_repo.paths[0]],
            scope="incremental",
            partition_key="shard-b",
        )

    owned = [audit_repo.paths[1], audit_repo.paths[3]]
    assert code == 0
    assert executed == owned
    assert report["selected"] == report["checked"] == 2
    assert sorted(report["selection_reasons"]) == owned


def test_unreadable_waiver_is_audited_by_its_own_partition_only(audit_repo, capsys):
    broken = audit_repo.paths[3]
    (audit_repo.root / broken).write_text(
        "format: rulespec/v1\nimports:\n  - data/terminal#value\nrules: []\n",
        encoding="utf-8",
    )
    (audit_repo.root / "README.md").write_text("# Notes\n", encoding="utf-8")

    reports = {}
    executed = {}
    for key in ("shard-a", "shard-b"):
        code, reports[key], executed[key] = _run_audit(
            audit_repo,
            capsys,
            changed=["README.md"],
            scope="incremental",
            partition_key=key,
        )
        assert code == 0
        assert reports[key]["scope"] == "incremental"
        assert "fallback_reason" not in reports[key]

    assert executed == {"shard-a": [], "shard-b": [broken]}
    assert reports["shard-a"]["selected"] == 0
    assert reports["shard-b"]["selected"] == 1
    assert reports["shard-b"]["selection_reasons"][broken][0].startswith(
        "validation read set could not be established: unclassifiable import"
    )


def test_partition_arguments_are_checked_before_selection(audit_repo):
    audit_repo.changed_file.write_text("")
    args = _audit_args(
        audit_repo.root,
        audit_repo.base_file,
        audit_repo.changed_file,
        audit_repo.root / "corpus",
    )
    args.scope = "incremental"
    args.partition_key = "shard-a"
    args.partition_keys_json = None
    with (
        patch_cli_and_lane("select_validation_waiver_scope") as selector,
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[audit_repo.waivers, audit_repo.waivers],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        pytest.raises(ValueError, match="must be provided together"),
    ):
        gate_lane._cmd_validation_waivers_audit(args)

    selector.assert_not_called()


@pytest.mark.parametrize(
    "changed",
    [
        "known-validation-gaps.yaml",
        ".axiom/toolchain.toml",
        ".github/workflows/validate.yml",
        "corpus.lock",
        "programs/us/snap/program.yaml",
        "unknown.txt",
    ],
)
def test_incremental_full_fallback_keeps_all_paths_and_explains_why(
    audit_repo,
    capsys,
    changed,
):
    code, report, executed = _run_audit(
        audit_repo, capsys, changed=[changed], scope="incremental"
    )

    assert code == 0
    assert executed == list(audit_repo.paths)
    assert report["scope"] == "full"
    assert report["selected"] == report["checked"] == report["total_waivers"] == 4
    assert changed in report["fallback_reason"]
    assert set(report["selection_reasons"]) == set(audit_repo.paths)


def test_full_fallback_still_partitions(audit_repo, capsys):
    code, report, executed = _run_audit(
        audit_repo,
        capsys,
        changed=["known-validation-gaps.yaml"],
        scope="incremental",
        partition_key="shard-b",
    )

    assert code == 0
    assert report["scope"] == "full"
    assert report["selected"] == 2
    assert report["total_waivers"] == report["partition"]["total_paths"] == 4
    assert executed == [audit_repo.paths[1], audit_repo.paths[3]]


def test_incremental_cannot_skip_protected_base_transition_checks(audit_repo, capsys):
    code, report, executed = _run_audit(
        audit_repo,
        capsys,
        changed=["docs/guide.md"],
        scope="incremental",
        transition_issues=("unapproved active waiver mutation",),
    )

    assert code == 1
    assert executed == []
    assert report["success"] is False
    assert report["checked"] == 0
    assert report["errors"] == ["unapproved active waiver mutation"]


def test_deleted_removed_waiver_is_reported_without_fingerprinting(audit_repo, capsys):
    deleted = audit_repo.paths[0]
    (audit_repo.root / deleted).unlink()
    remaining = _waiver_set(
        {
            path: entry
            for path, entry in audit_repo.waivers.entries.items()
            if path != deleted
        }
    )

    code, report, executed = _run_audit(
        audit_repo,
        capsys,
        changed=[deleted],
        scope="incremental",
        head=remaining,
    )

    assert code == 0
    assert report["scope"] == "full"
    assert report["selected"] == report["total_waivers"] == 4
    assert report["checked"] == 4
    assert executed == list(audit_repo.paths[1:])
    assert deleted in report["fallback_reason"]
    assert report["total_waivers"] == 4
    assert deleted not in executed
    assert deleted in report["selection_reasons"]
    assert next(item for item in report["results"] if item["path"] == deleted) == {
        "path": deleted,
        "kind": "removed",
        "success": True,
        "module_deleted": True,
    }


def test_incremental_text_report_includes_scope_counts_and_reason(audit_repo, capsys):
    changed = ".axiom/toolchain.toml"
    code, text_report, _ = _run_audit(
        audit_repo,
        capsys,
        changed=[changed],
        scope="incremental",
        as_json=False,
    )

    assert code == 0
    assert "scope: full" in text_report.lower()
    assert "4" in text_report
    assert changed in text_report
    assert "fallback" in text_report.lower()


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize(
    ("changed", "expected_scope", "expected_paths"),
    [
        (
            "us-ca/statutes/a.yaml",
            "incremental",
            ["us-ca/statutes/b.yaml"],
        ),
        (
            ".axiom/toolchain.toml",
            "full",
            ["us-ca/statutes/b.yaml", "us-ny/statutes/z.yaml"],
        ),
    ],
)
def test_fingerprint_exception_preserves_partitioned_selection_report(
    audit_repo,
    capsys,
    changed,
    expected_scope,
    expected_paths,
    as_json,
):
    audit_repo.changed_file.write_text(f"{changed}\n", encoding="utf-8")
    args = _audit_args(
        audit_repo.root,
        audit_repo.base_file,
        audit_repo.changed_file,
        audit_repo.root / "corpus",
    )
    args.validation_waivers_command = "audit"
    args.scope = "incremental"
    args.partition_key = "shard-b"
    args.partition_keys_json = '["shard-b", "shard-a"]'
    args.json = as_json

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            return_value=audit_repo.waivers,
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch_cli_and_lane(
            "_fingerprint_validation_waiver_modules_parallel",
            side_effect=RuntimeError("fingerprint worker failed"),
        ) as fingerprint,
        pytest.raises(SystemExit) as exc_info,
    ):
        gate_lane.cmd_validation_waivers(args)

    assert exc_info.value.code == 2
    assert [path.as_posix() for path in fingerprint.call_args.args[0]] == expected_paths
    output = capsys.readouterr()
    if as_json:
        report = json.loads(output.out)
        assert report["success"] is False
        assert report["errors"] == ["fingerprint worker failed"]
        assert report["scope"] == expected_scope
        assert report["selected"] == len(expected_paths)
        assert report["total_waivers"] == 4
        assert set(report["selection_reasons"]) == set(expected_paths)
        for path in expected_paths:
            assert changed in "; ".join(report["selection_reasons"][path])
        if expected_scope == "full":
            assert changed in report["fallback_reason"]
        else:
            assert "fallback_reason" not in report
    else:
        assert output.out == ""
        assert (
            f"Audit scope: {expected_scope}; selected {len(expected_paths)} "
            "of 4 waiver path(s)"
        ) in output.err
        assert "fingerprint worker failed" in output.err
        assert changed in output.err
        for path in expected_paths:
            assert path in output.err
        assert ("Full audit fallback:" in output.err) == (expected_scope == "full")


def test_error_report_names_only_the_partition_even_if_selection_named_more(
    audit_repo, capsys
):
    audit_repo.changed_file.write_text(f"{audit_repo.paths[0]}\n", encoding="utf-8")
    args = _audit_args(
        audit_repo.root,
        audit_repo.base_file,
        audit_repo.changed_file,
        audit_repo.root / "corpus",
    )
    args.validation_waivers_command = "audit"
    args.scope = "incremental"
    args.partition_key = "shard-b"
    args.partition_keys_json = '["shard-b", "shard-a"]'
    args.json = True
    everything = WaiverAuditScope(
        "full",
        tuple(audit_repo.paths),
        {path: ["full audit fallback: uncertain"] for path in audit_repo.paths},
        "uncertain",
    )

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            return_value=audit_repo.waivers,
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch_cli_and_lane("select_validation_waiver_scope", return_value=everything),
        patch_cli_and_lane(
            "_fingerprint_validation_waiver_modules_parallel",
            side_effect=RuntimeError("fingerprint worker failed"),
        ),
        pytest.raises(SystemExit),
    ):
        gate_lane.cmd_validation_waivers(args)

    report = json.loads(capsys.readouterr().out)
    owned = [audit_repo.paths[1], audit_repo.paths[3]]
    assert report["errors"] == ["fingerprint worker failed"]
    assert report["selected"] == 2
    assert sorted(report["selection_reasons"]) == owned


def test_reused_args_default_full_clears_incremental_exception_metadata(
    audit_repo, capsys
):
    audit_repo.changed_file.write_text(".axiom/toolchain.toml\n", encoding="utf-8")
    args = _audit_args(
        audit_repo.root,
        audit_repo.base_file,
        audit_repo.changed_file,
        audit_repo.root / "corpus",
    )
    args.validation_waivers_command = "audit"
    args.scope = "incremental"

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            return_value=audit_repo.waivers,
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch_cli_and_lane(
            "_fingerprint_validation_waiver_modules_parallel",
            side_effect=RuntimeError("fingerprint worker failed"),
        ),
    ):
        with pytest.raises(SystemExit) as incremental_exit:
            gate_lane.cmd_validation_waivers(args)
        assert incremental_exit.value.code == 2
        incremental_report = json.loads(capsys.readouterr().out)
        assert incremental_report["selected"] == 4
        assert incremental_report["selection_reasons"]
        assert ".axiom/toolchain.toml" in incremental_report["fallback_reason"]

        del args.scope
        with pytest.raises(SystemExit) as full_exit:
            gate_lane.cmd_validation_waivers(args)

    assert full_exit.value.code == 2
    assert not hasattr(args, "_validation_waiver_audit_selection")
    assert json.loads(capsys.readouterr().out) == {
        "success": False,
        "errors": ["fingerprint worker failed"],
        "scope": "full",
    }


@pytest.mark.parametrize("scope", [None, "full", "incremental"])
def test_cli_registers_scope_and_preserves_full_default(tmp_path: Path, scope):
    argv = [
        "axiom-encode",
        "validation-waivers",
        "audit",
        "--root",
        str(tmp_path),
        "--protected-base",
        str(tmp_path / "base.yaml"),
        "--changed-paths",
        str(tmp_path / "changed.txt"),
        "--corpus-path",
        str(tmp_path),
        "--axiom-rules-engine-path",
        str(tmp_path / "engine"),
    ]
    if scope is not None:
        argv.extend(["--scope", scope])
    with (
        patch("sys.argv", argv),
        patch_cli_and_lane("cmd_validation_waivers") as command,
    ):
        cli.main()

    assert command.call_args.args[0].scope == (scope or "full")


def test_cli_rejects_unknown_scope(tmp_path: Path):
    argv = [
        "axiom-encode",
        "validation-waivers",
        "audit",
        "--root",
        str(tmp_path),
        "--protected-base",
        str(tmp_path / "base.yaml"),
        "--changed-paths",
        str(tmp_path / "changed.txt"),
        "--corpus-path",
        str(tmp_path),
        "--axiom-rules-engine-path",
        str(tmp_path / "engine"),
        "--scope",
        "changed",
    ]
    with patch("sys.argv", argv), pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
