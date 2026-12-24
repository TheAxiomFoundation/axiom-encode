"""Focused tests for the strict validation-waiver CLI."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from axiom_encode import cli
from tests.environment_assertions import hides_environment
from tests.release_object_fixtures import bind_test_corpus_release

TEST_CORPUS_RELEASE = "validation-waiver-test-release"


# A waiver expiry that stays in the future whenever the suite runs (a fixed
# date expired on 2026-12-21 and turned every run red).
_FUTURE_EXPIRY = (date.today() + timedelta(days=60)).isoformat()


def _validator(*, passed: bool, issues=(), error=None):
    return SimpleNamespace(
        passed=passed,
        issues=list(issues),
        error=error,
        duration_ms=999,
        raw_output="volatile raw output",
        score=0.123,
    )


def _pipeline_result(*, passed: bool, issues=("broken",), error="broken"):
    return SimpleNamespace(
        all_passed=passed,
        results={
            "compile": _validator(
                passed=passed,
                issues=() if passed else issues,
                error=None if passed else error,
            ),
            "ci": _validator(passed=True),
        },
    )


class _FakePipeline:
    instances = []
    result = _pipeline_result(passed=False)
    validate_error = None

    def __init__(
        self,
        *,
        policy_repo_path,
        axiom_rules_path,
        axiom_compose_path=None,
        enable_oracles,
        local_corpus_release,
        rulespec_dependency_roots=(),
    ):
        self.policy_repo_path = Path(policy_repo_path)
        self.axiom_rules_path = Path(axiom_rules_path)
        self.axiom_compose_path = axiom_compose_path
        self.enable_oracles = enable_oracles
        self.local_corpus_release = local_corpus_release
        self.rulespec_dependency_roots = tuple(rulespec_dependency_roots)
        self.validated = []
        type(self).instances.append(self)

    def _axiom_rules_binary(self):
        return self.axiom_rules_path / "axiom-rules-engine"

    def _rulespec_compile_roots(self):
        return (
            self.policy_repo_path.parent.resolve(),
            *(path.resolve() for path in self.rulespec_dependency_roots),
        )

    def _rulespec_engine_env(self):
        return {
            "AXIOM_CORPUS_REPO": str(self.policy_repo_path.parent / "axiom-corpus"),
        }

    def validate(self, module, *, skip_reviewers):
        self.validated.append((Path(module), skip_reviewers))
        if self.validate_error is not None:
            raise self.validate_error
        return self.result


@pytest.fixture(autouse=True)
def _reset_fake_pipeline():
    _FakePipeline.instances = []
    _FakePipeline.result = _pipeline_result(passed=False)
    _FakePipeline.validate_error = None


@pytest.fixture(autouse=True)
def _serial_waiver_audit(monkeypatch):
    # These tests fake the validator pipeline in-process; worker processes
    # cannot see those patches, so pin the audit to its serial code path.
    monkeypatch.setenv(cli._WAIVER_AUDIT_WORKERS_ENV, "1")


def _engine(tmp_path: Path) -> Path:
    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / "axiom-rules-engine").write_text("")
    return engine


def _bound_corpus(tmp_path: Path, rulespec_root: Path) -> Path:
    waiver = rulespec_root / "known-validation-gaps.yaml"
    if not waiver.exists():
        waiver.parent.mkdir(parents=True, exist_ok=True)
        waiver.write_text("validate_failures: {}\n", encoding="utf-8")
    waiver_sha256 = hashlib.sha256(waiver.read_bytes()).hexdigest()
    corpus = tmp_path / "axiom-corpus"
    provision = corpus / "data/corpus/provisions/us/statute/test-version.jsonl"
    provision.parent.mkdir(parents=True, exist_ok=True)
    provision.write_text(
        json.dumps(
            {
                "id": "test:us/statute/1",
                "citation_path": "us/statute/1",
                "body": "authoritative source",
                "jurisdiction": "us",
                "document_class": "statute",
                "version": "test-version",
                "source_path": "sources/us/statute/test",
                "source_as_of": "2026-01-01",
                "expression_date": "2026-01-01",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    selector = corpus / "manifests" / "releases" / f"{TEST_CORPUS_RELEASE}.json"
    selector.parent.mkdir(parents=True, exist_ok=True)
    selector.write_text(
        json.dumps(
            {
                "name": TEST_CORPUS_RELEASE,
                "scopes": [
                    {
                        "jurisdiction": "us",
                        "document_class": "statute",
                        "version": "test-version",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    release = bind_test_corpus_release(
        corpus,
        TEST_CORPUS_RELEASE,
        [("us", "statute", "test-version")],
    )
    toolchain = rulespec_root / ".axiom" / "toolchain.toml"
    toolchain.parent.mkdir(parents=True, exist_ok=True)
    toolchain.write_text(
        "[toolchain]\n"
        f'axiom_corpus_release = "{TEST_CORPUS_RELEASE}"\n'
        f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
        f'validation_waiver_set_sha256 = "{waiver_sha256}"\n',
        encoding="utf-8",
    )
    return corpus


def test_validate_outcome_keeps_all_failed_issues_and_excludes_volatile_fields():
    result = SimpleNamespace(
        all_passed=False,
        results={
            "compile": _validator(
                passed=False,
                issues=("first", "second"),
                error="compile error",
            ),
            "ci": _validator(passed=True),
        },
    )

    outcome = cli._validation_waiver_validate_outcome(result)

    assert outcome == {
        "passed": False,
        "validators": {
            "compile": {
                "passed": False,
                "issues": ["first", "second"],
                "error": "compile error",
            }
        },
    }
    assert "duration_ms" not in json.dumps(outcome)
    assert "raw_output" not in json.dumps(outcome)
    assert "score" not in json.dumps(outcome)


def test_inconsistent_pipeline_aggregate_is_fatal_infrastructure_error():
    result = SimpleNamespace(
        all_passed=False,
        results={"ci": _validator(passed=True)},
    )

    with pytest.raises(RuntimeError, match="inconsistent aggregate"):
        cli._validation_waiver_validate_outcome(result)


def test_fingerprint_reuses_pipeline_and_marks_missing_companion_explicit(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    content_root = root / "us/statutes"
    content_root.mkdir(parents=True)
    for name in ("b.yaml", "a.yaml"):
        (content_root / name).write_text("format: rulespec/v1\n")
    engine = _engine(tmp_path)

    with patch.object(cli, "ValidatorPipeline", _FakePipeline):
        results = cli._fingerprint_validation_waiver_modules(
            [Path("us/statutes/b.yaml"), Path("us/statutes/a.yaml")],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=engine,
        )

    assert len(_FakePipeline.instances) == 1
    assert [result["path"] for result in results] == [
        "us/statutes/a.yaml",
        "us/statutes/b.yaml",
    ]
    validation_pipelines = [
        pipeline for pipeline in _FakePipeline.instances if pipeline.validated
    ]
    assert len(validation_pipelines) == 1
    assert [path.name for path, skip in validation_pipelines[0].validated] == [
        "a.yaml",
        "b.yaml",
    ]
    assert all(skip is True for _, skip in validation_pipelines[0].validated)
    assert all(result["outcome"]["companion"]["present"] is False for result in results)
    assert all(result["outcome"]["companion"]["passed"] is True for result in results)
    assert all(result["fingerprint"].startswith("sha256:") for result in results)


def test_fingerprint_boundary_reuses_nested_pipeline_admissions(tmp_path: Path):
    from axiom_encode.harness import validator_pipeline

    root = tmp_path / "rulespec-us"
    modules = []
    for index in range(3):
        relative = Path(f"us/statutes/{index}.yaml")
        module = root / relative
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("format: rulespec/v1\nrules: []\n", encoding="utf-8")
        modules.append(relative)
    engine = _engine(tmp_path)
    walked_roots = []
    original_walk = os.walk

    def counting_walk(checkout, *walk_args, **walk_kwargs):
        walked_roots.append(Path(checkout))
        return original_walk(checkout, *walk_args, **walk_kwargs)

    class AdmissionPipeline(validator_pipeline.ValidatorPipeline):
        def _axiom_rules_binary(self):
            return self.axiom_rules_path / "axiom-rules-engine"

        def _validate_with_authoritative_roots(
            self,
            rulespec_file,
            skip_reviewers=False,
        ):
            validator_pipeline._rulespec_checkout_root_for_active_path(
                self.policy_repo_path
            )
            return _pipeline_result(passed=False)

    with (
        patch.object(cli, "ValidatorPipeline", AdmissionPipeline),
        patch.object(validator_pipeline.os, "walk", side_effect=counting_walk),
    ):
        results = cli._fingerprint_validation_waiver_modules(
            modules,
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=engine,
        )

    assert len(results) == 3
    # One symlink-audit walk up front plus one per module: each module's
    # validate opens a FRESH resolution scope (the shared batch scope leaked
    # per-module resolution state between neighbors and made waiver
    # fingerprints partition-dependent; observed on rulespec-us as 5/3,099
    # fingerprints changing between chunk layouts). This walk count pins the
    # per-module resolution audits; the wrapper's routing-only scope is
    # pinned directly by test_fingerprint_batch_holds_no_shared_resolution_scope.
    assert set(walked_roots) == {root}
    assert len(walked_roots) == 1 + len(results)


def test_fingerprint_passes_explicit_rulespec_dependency_roots(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    module = root / "us/statutes/a.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    dependency_root = tmp_path / "rulespec-uk"
    dependency_root.mkdir()

    with patch.object(cli, "ValidatorPipeline", _FakePipeline):
        cli._fingerprint_validation_waiver_modules(
            [Path("us/statutes/a.yaml")],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=_engine(tmp_path),
            rulespec_dependency_roots=(dependency_root,),
        )

    assert _FakePipeline.instances[0].rulespec_dependency_roots == (dependency_root,)


def test_validation_and_fingerprint_use_exact_content_roots(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    modules = []
    for relative in ("us/statutes/1.yaml", "us-ca/regulations/1.yaml"):
        module = root / relative
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("format: rulespec/v1\n")
        modules.append(Path(relative))
    engine = _engine(tmp_path)

    with patch.object(cli, "ValidatorPipeline", _FakePipeline):
        cli._fingerprint_validation_waiver_modules(
            modules,
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=engine,
        )

    assert (
        cli._resolve_validation_repo_roots(root / modules[0], engine)[0] == root / "us"
    )
    assert (
        cli._resolve_validation_repo_roots(root / modules[1], engine)[0]
        == root / "us-ca"
    )
    assert {pipeline.policy_repo_path for pipeline in _FakePipeline.instances} == {
        root / "us",
        root / "us-ca",
    }


def test_validation_rejects_legacy_flat_checkout_layout(tmp_path: Path):
    module = tmp_path / "rulespec-us-ca/regulations/1.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")

    with pytest.raises(ValueError, match="canonical country checkout"):
        cli._canonical_validation_checkout_root(module)


def test_validation_accepts_jurisdiction_in_composition_checkout(tmp_path: Path):
    checkout = tmp_path / "rulespec-us"
    module = checkout / "us/statutes/1.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    (checkout / "programs/us/snap").mkdir(parents=True)

    assert cli._canonical_validation_checkout_root(module) == checkout


def test_validation_rejects_missing_explicit_engine_checkout(tmp_path: Path):
    module = tmp_path / "rulespec-us/us/statutes/1.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")

    with pytest.raises(ValueError, match="does not exist"):
        cli._resolve_validation_repo_roots(
            module,
            tmp_path / "missing-axiom-rules-engine",
        )


def test_validation_rejects_symlinked_explicit_engine_checkout(tmp_path: Path):
    module = tmp_path / "rulespec-us/us/statutes/1.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    engine = _engine(tmp_path)
    symlink = tmp_path / "engine-link"
    symlink.symlink_to(engine, target_is_directory=True)

    with pytest.raises(ValueError, match="contains a symlink"):
        cli._resolve_validation_repo_roots(module, symlink)


def test_independent_companion_matches_shared_test_command_root(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    module = root / "us-ca/regulations/1.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    module.with_name("1.test.yaml").write_text("cases: []\n")
    engine = _engine(tmp_path)
    companion_policy_roots = []

    @hides_environment
    def execute(*args, **kwargs):
        companion_policy_roots.append(kwargs["policy_repo_path"])
        return {"cases": 0, "compiled": 1, "failures": []}

    with (
        patch.object(cli, "ValidatorPipeline", _FakePipeline),
        patch.object(cli, "_execute_rulespec_test_file", side_effect=execute),
    ):
        cli._fingerprint_validation_waiver_modules(
            [Path("us-ca/regulations/1.yaml")],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=engine,
        )

    # Validation, the ordinary companion command, and the independent audit
    # share the exact jurisdiction content root as their policy root.
    assert companion_policy_roots == [root / "us-ca"]


def test_fingerprint_rejects_symlinked_companion(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    module = root / "us/statutes/module.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    target = module.with_name("target.test.yaml")
    target.write_text("cases: []\n")
    module.with_name("module.test.yaml").symlink_to(target.name)

    with (
        patch.object(cli, "ValidatorPipeline", _FakePipeline),
        pytest.raises(ValueError, match="must not be a symlink"),
    ):
        cli._fingerprint_validation_waiver_modules(
            [Path("us/statutes/module.yaml")],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=_engine(tmp_path),
        )


def test_companion_parse_failure_is_deterministic_and_paths_are_normalized(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    module = root / "us/statutes/module.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    module.with_name("module.test.yaml").write_text("not: valid cases\n")
    engine = _engine(tmp_path)
    _FakePipeline.result = _pipeline_result(passed=True)

    @hides_environment
    def fail_parse(*args, **kwargs):
        raise ValueError(
            f"bad test under {root}; engine={engine}; tmp={kwargs['tmp_path']}"
        )

    with (
        patch.object(cli, "ValidatorPipeline", _FakePipeline),
        patch.object(cli, "_execute_rulespec_test_file", side_effect=fail_parse),
    ):
        result = cli._fingerprint_validation_waiver_modules(
            [Path("us/statutes/module.yaml")],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=engine,
        )[0]

    serialized = json.dumps(result["outcome"])
    assert result["passed"] is False
    assert "ValueError: bad test" in serialized
    assert str(root) not in serialized
    assert str(engine) not in serialized
    assert "<repo>" in serialized
    assert "<engine>" in serialized
    assert "<tmp>" in serialized


def test_unexpected_pipeline_exception_is_not_fingerprintable(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    module = root / "us/statutes/module.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    engine = _engine(tmp_path)
    _FakePipeline.validate_error = RuntimeError("validator infrastructure broke")

    with (
        patch.object(cli, "ValidatorPipeline", _FakePipeline),
        pytest.raises(RuntimeError, match="infrastructure broke"),
    ):
        cli._fingerprint_validation_waiver_modules(
            [Path("us/statutes/module.yaml")],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=engine,
        )


def test_audit_times_failed_module_without_swallowing_exception(tmp_path, capsys):
    import re

    root = tmp_path / "rulespec-us"
    module = root / "us/statutes/module.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    engine = _engine(tmp_path)
    _FakePipeline.validate_error = RuntimeError("validator infrastructure broke")
    with (
        patch.object(cli, "ValidatorPipeline", _FakePipeline),
        pytest.raises(RuntimeError, match="infrastructure broke"),
    ):
        cli._fingerprint_validation_waiver_modules(
            [Path("us/statutes/module.yaml")],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=engine,
            log_timings=True,
        )
    output = capsys.readouterr()
    assert output.out == ""
    assert re.fullmatch(
        r"validation-waivers audit: us/statutes/module.yaml \d+\.\d{3}s\n",
        output.err,
    )


@pytest.mark.parametrize(
    "module_path",
    [
        "module.yaml",
        "us/statutes/module.yml",
        "us/statutes/module.test.yaml",
    ],
)
def test_fingerprint_rejects_paths_the_waiver_schema_cannot_store(
    tmp_path: Path,
    module_path: str,
):
    root = tmp_path / "rulespec-us"
    module = root / module_path
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text("format: rulespec/v1\n")

    with pytest.raises(
        cli._validation_waivers.WaiverSchemaError,
        match="unsafe validate_failures path",
    ):
        cli._fingerprint_validation_waiver_modules(
            [Path(module_path)],
            root=root,
            corpus_path=_bound_corpus(tmp_path, root),
            axiom_rules_path=_engine(tmp_path),
        )


def _metadata(fingerprint: str):
    return SimpleNamespace(fingerprint=fingerprint)


def _entry(path: str, *, active=None, pending=None):
    return SimpleNamespace(path=path, active=active, pending=pending)


def _waiver_set(entries):
    return SimpleNamespace(
        entries=entries,
        active_paths={path for path, entry in entries.items() if entry.active},
        pending_paths={path for path, entry in entries.items() if entry.pending},
    )


def _audit_args(
    root: Path,
    protected_base: Path,
    changed_paths: Path,
    corpus_path: Path,
):
    return SimpleNamespace(
        root=root,
        corpus_path=corpus_path,
        waivers=None,
        protected_base=protected_base,
        changed_paths=changed_paths,
        axiom_rules_path=None,
        json=True,
    )


@pytest.mark.parametrize(
    "value",
    [
        "us/statutes/a.yaml\nsecond",
        "us/statutes/\x7fa.yaml",
        "us/statutes/\u202ea.yaml",
        "us/statutes/\u2028a.yaml",
    ],
)
def test_transition_paths_reject_control_characters(value: str):
    with pytest.raises(ValueError, match="control characters"):
        cli._validation_waiver_repo_relative_path(value, label="changed path")


def test_changed_paths_rejects_unicode_separator_before_deduplication(
    tmp_path: Path,
):
    changed_paths = tmp_path / "changed.txt"
    changed_paths.write_text(
        "known-validation-gaps.yaml\nknown-validation-gaps.yaml\u2028\n"
    )

    with pytest.raises(ValueError, match="control characters"):
        cli._validation_waiver_changed_paths(changed_paths)


def test_audit_checks_active_pending_and_removed_waivers(tmp_path: Path, capsys):
    root = tmp_path / "rulespec-us"
    root.mkdir()
    (root / "known-validation-gaps.yaml").write_text("validate_failures: {}\n")
    for path in ("active.yaml", "both.yaml", "pending.yaml", "removed.yaml"):
        (root / path).write_text("format: rulespec/v1\n")
    base_file = tmp_path / "base.yaml"
    base_file.write_text("validate_failures: {}\n")
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text("known-validation-gaps.yaml\n")

    head = _waiver_set(
        {
            "active.yaml": _entry("active.yaml", active=_metadata("sha256:active")),
            "both.yaml": _entry(
                "both.yaml",
                active=_metadata("sha256:both"),
                pending=_metadata("sha256:future"),
            ),
            "pending.yaml": _entry("pending.yaml", pending=_metadata("sha256:pending")),
        }
    )
    base = _waiver_set(
        {
            "active.yaml": _entry("active.yaml", active=_metadata("sha256:active")),
            "both.yaml": _entry("both.yaml", active=_metadata("sha256:both")),
            "removed.yaml": _entry("removed.yaml", active=_metadata("sha256:removed")),
        }
    )
    executed = [
        {
            "path": "active.yaml",
            "passed": False,
            "fingerprint": "sha256:active",
            "outcome": {},
        },
        {
            "path": "both.yaml",
            "passed": False,
            "fingerprint": "sha256:both",
            "outcome": {},
        },
        {
            "path": "pending.yaml",
            "passed": True,
            "fingerprint": "sha256:passing",
            "outcome": {},
        },
        {
            "path": "removed.yaml",
            "passed": True,
            "fingerprint": "sha256:passing",
            "outcome": {},
        },
    ]

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[head, base],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch.object(
            cli,
            "_fingerprint_validation_waiver_modules",
            return_value=executed,
        ),
    ):
        exit_code = cli._cmd_validation_waivers_audit(
            _audit_args(
                root,
                base_file,
                changed_file,
                _bound_corpus(tmp_path, root),
            )
        )

    report = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert report["success"] is True
    assert {item["kind"] for item in report["results"]} == {
        "active",
        "pending",
        "removed",
    }
    both = next(item for item in report["results"] if item["path"] == "both.yaml")
    assert both["expected_fingerprint"] == "sha256:both"


@pytest.mark.parametrize(
    ("kind", "passed", "actual_fingerprint", "expected_error"),
    [
        ("active", True, "sha256:passing", "active validation waiver is stale"),
        ("active", False, "sha256:changed", "failure fingerprint drifted"),
        ("pending", False, "sha256:failing", "pending waiver requires"),
    ],
)
def test_audit_rejects_invalid_runtime_waiver_state(
    tmp_path: Path,
    capsys,
    kind: str,
    passed: bool,
    actual_fingerprint: str,
    expected_error: str,
):
    root = tmp_path / "rulespec-us"
    module_path = "us/statutes/module.yaml"
    module = root / module_path
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")
    (root / "known-validation-gaps.yaml").write_text("validate_failures: {}\n")
    base_file = tmp_path / "base.yaml"
    base_file.write_text("validate_failures: {}\n")
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text("")

    expected_fingerprint = "sha256:expected"
    entry = _entry(
        module_path,
        active=_metadata(expected_fingerprint) if kind == "active" else None,
        pending=_metadata(expected_fingerprint) if kind == "pending" else None,
    )
    waivers = _waiver_set({module_path: entry})
    executed = [
        {
            "path": module_path,
            "passed": passed,
            "fingerprint": actual_fingerprint,
            "outcome": {},
        }
    ]

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[waivers, waivers],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch.object(
            cli,
            "_fingerprint_validation_waiver_modules",
            return_value=executed,
        ),
    ):
        exit_code = cli._cmd_validation_waivers_audit(
            _audit_args(
                root,
                base_file,
                changed_file,
                _bound_corpus(tmp_path, root),
            )
        )

    report = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert report["success"] is False
    assert len(report["errors"]) == 1
    assert expected_error in report["errors"][0]


def test_removed_waiver_must_pass_unless_module_was_deleted(tmp_path: Path, capsys):
    root = tmp_path / "rulespec-us"
    root.mkdir()
    (root / "known-validation-gaps.yaml").write_text("validate_failures: {}\n")
    (root / "still-broken.yaml").write_text("format: rulespec/v1\n")
    base_file = tmp_path / "base.yaml"
    base_file.write_text("validate_failures: {}\n")
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text("known-validation-gaps.yaml\n")
    head = _waiver_set({})
    base = _waiver_set(
        {
            "still-broken.yaml": _entry(
                "still-broken.yaml", active=_metadata("sha256:old")
            ),
            "deleted.yaml": _entry("deleted.yaml", active=_metadata("sha256:deleted")),
        }
    )
    executed = [
        {
            "path": "still-broken.yaml",
            "passed": False,
            "fingerprint": "sha256:old",
            "outcome": {},
        }
    ]
    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[head, base],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch.object(
            cli,
            "_fingerprint_validation_waiver_modules",
            return_value=executed,
        ),
    ):
        exit_code = cli._cmd_validation_waivers_audit(
            _audit_args(
                root,
                base_file,
                changed_file,
                _bound_corpus(tmp_path, root),
            )
        )

    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert exit_code == 1
    assert any("still-broken.yaml" in error for error in report["errors"])
    # The plan line counts what will execute, not what was selected: a deleted
    # module prints no timing line, so audit-costs must not expect one.
    assert (
        "validation-waivers audit plan: audit owns all 2 waiver path(s); "
        "2 selected, 1 to execute"
    ) in captured.err.splitlines()
    deleted = next(item for item in report["results"] if item["path"] == "deleted.yaml")
    assert deleted == {
        "path": "deleted.yaml",
        "kind": "removed",
        "success": True,
        "module_deleted": True,
    }


def test_active_paths_emits_active_entries_only(tmp_path: Path, capsys):
    waivers = SimpleNamespace(
        active_paths=frozenset({"us/statutes/26/1.yaml", "us/statutes/26/2.yaml"}),
        pending_paths=frozenset({"us/statutes/26/3.yaml"}),
    )
    args = SimpleNamespace(root=tmp_path, waivers=None, json=False)

    with patch.object(
        cli._validation_waivers,
        "load_validation_waivers",
        return_value=waivers,
    ) as loader:
        exit_code = cli._cmd_validation_waivers_active_paths(args)

    assert exit_code == 0
    assert loader.call_args.args[0] == tmp_path / "known-validation-gaps.yaml"
    assert capsys.readouterr().out.splitlines() == [
        "us/statutes/26/1.yaml",
        "us/statutes/26/2.yaml",
    ]


def test_audit_requires_protected_base_and_changed_paths(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    root.mkdir()
    (root / "known-validation-gaps.yaml").write_text("validate_failures: {}\n")
    args = SimpleNamespace(
        root=root,
        corpus_path=_bound_corpus(tmp_path, root),
        protected_base=None,
        changed_paths=None,
        axiom_rules_path=None,
        json=True,
    )

    with pytest.raises(ValueError, match="are required"):
        cli._cmd_validation_waivers_audit(args)


def test_audit_cli_registers_partition_pair(tmp_path: Path):
    with (
        patch(
            "sys.argv",
            [
                "axiom-encode",
                "validation-waivers",
                "audit",
                "--root",
                str(tmp_path),
                "--corpus-path",
                str(tmp_path),
                "--protected-base",
                str(tmp_path / "base.yaml"),
                "--changed-paths",
                str(tmp_path / "changed.txt"),
                "--axiom-rules-engine-path",
                str(tmp_path),
                "--partition-key",
                "us-ak",
                "--partition-keys-json",
                '["us", "us-ak"]',
            ],
        ),
        patch.object(cli, "cmd_validation_waivers") as command,
    ):
        cli.main()

    args = command.call_args.args[0]
    assert args.partition_key == "us-ak"
    assert args.partition_keys_json == '["us", "us-ak"]'


@pytest.mark.parametrize(
    "argv",
    [
        ["validation-waivers", "audit"],
        ["validation-waivers", "active-paths", "--waivers", "alternate.yaml"],
    ],
)
def test_cli_rejects_missing_transition_inputs_and_alternate_waiver_files(
    argv: list[str],
):
    with (
        patch("sys.argv", ["axiom-encode", *argv]),
        pytest.raises(SystemExit) as exc_info,
    ):
        cli.main()

    assert exc_info.value.code == 2


def test_main_registers_validation_waiver_subcommands(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    root.mkdir()
    corpus = _bound_corpus(tmp_path, root)
    with (
        patch(
            "sys.argv",
            [
                "axiom-encode",
                "validation-waivers",
                "fingerprint",
                "module.yaml",
                "--root",
                str(root),
                "--corpus-path",
                str(corpus),
                "--axiom-rules-engine-path",
                str(tmp_path / "axiom-rules-engine"),
                "--json",
            ],
        ),
        patch.object(cli, "cmd_validation_waivers") as command,
    ):
        cli.main()

    args = command.call_args.args[0]
    assert args.validation_waivers_command == "fingerprint"
    assert args.modules == [Path("module.yaml")]
    assert args.root == root
    assert args.corpus_path == corpus
    assert args.axiom_rules_path == tmp_path / "axiom-rules-engine"
    assert args.json is True


def _restate_audit(tmp_path: Path, *, observed: str, changed: str, **overrides):
    root = tmp_path / "rulespec-us"
    root.mkdir(parents=True)
    (root / "known-validation-gaps.yaml").write_text("validate_failures: {}\n")
    for path in ("restated.yaml", "removed.yaml"):
        (root / path).write_text("format: rulespec/v1\n")
    base_file = tmp_path / "base.yaml"
    base_file.write_text("validate_failures: {}\n")
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text(changed)
    from axiom_encode.validation_waivers import (
        ValidationWaiverSet,
        WaiverEntry,
        WaiverMetadata,
    )

    def real(fingerprint: str) -> WaiverMetadata:
        return WaiverMetadata(
            fingerprint=fingerprint,
            owner="@owner",
            issue="https://github.com/TheAxiomFoundation/rulespec-us/issues/1",
            expires=_FUTURE_EXPIRY,
        )

    head = ValidationWaiverSet(
        {"restated.yaml": WaiverEntry("restated.yaml", active=real("sha256:new"))}
    )
    base = ValidationWaiverSet(
        {
            "restated.yaml": WaiverEntry("restated.yaml", active=real("sha256:old")),
            "removed.yaml": WaiverEntry("removed.yaml", active=real("sha256:gone")),
        }
    )
    executed = [
        {
            "path": "restated.yaml",
            "passed": False,
            "fingerprint": observed,
            "outcome": {},
        },
        {
            "path": "removed.yaml",
            "passed": overrides.pop("removed_passes", True),
            "fingerprint": "sha256:x",
            "outcome": {},
        },
    ]
    args = _audit_args(root, base_file, changed_file, _bound_corpus(tmp_path, root))
    for key, value in overrides.items():
        setattr(args, key, value)
    with (
        patch.object(
            cli._validation_waivers, "load_validation_waivers", side_effect=[head, base]
        ),
        patch.object(
            cli, "_fingerprint_validation_waiver_modules", return_value=executed
        ),
    ):
        return cli._cmd_validation_waivers_audit(args)


_RESTATE_CHANGED = (
    "known-validation-gaps.yaml\n.axiom/toolchain.toml\n"
    ".axiom/workflow-toolchain.toml\n"
)


def test_verifier_restate_audit_requires_the_observed_fingerprint(tmp_path, capsys):
    # The real transition check runs: only the flag admits the restate.
    assert (
        _restate_audit(
            tmp_path / "ok",
            observed="sha256:new",
            changed=_RESTATE_CHANGED,
            verifier_restate=True,
        )
        == 0
    ) or pytest.fail(capsys.readouterr().out)
    capsys.readouterr()
    assert (
        _restate_audit(
            tmp_path / "drift",
            observed="sha256:other",
            changed=_RESTATE_CHANGED,
            verifier_restate=True,
        )
        == 1
    )
    assert "failure fingerprint drifted" in capsys.readouterr().out
    assert (
        _restate_audit(
            tmp_path / "still-fails",
            observed="sha256:new",
            changed=_RESTATE_CHANGED,
            verifier_restate=True,
            removed_passes=False,
        )
        == 1
    )
    assert "removed active waiver still has a failing module" in capsys.readouterr().out
    assert (
        _restate_audit(
            tmp_path / "no-flag", observed="sha256:new", changed=_RESTATE_CHANGED
        )
        == 1
    )
    assert "must exactly consume" in capsys.readouterr().out


def _activation_audit(
    tmp_path: Path,
    *,
    observed: str,
    passed: bool = False,
    expires: str = _FUTURE_EXPIRY,
    **overrides,
):
    # The protected base holds only an owner-approved pending record for a
    # module; the head activates exactly that record.
    root = tmp_path / "rulespec-us"
    root.mkdir(parents=True)
    (root / "known-validation-gaps.yaml").write_text("validate_failures: {}\n")
    (root / "approved.yaml").write_text("format: rulespec/v1\n")
    base_file = tmp_path / "base.yaml"
    base_file.write_text("validate_failures: {}\n")
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text(_RESTATE_CHANGED)
    from axiom_encode.validation_waivers import (
        ValidationWaiverSet,
        WaiverEntry,
        WaiverMetadata,
    )

    approval = WaiverMetadata(
        fingerprint="sha256:approved",
        owner="@owner",
        issue="https://github.com/TheAxiomFoundation/rulespec-us/issues/1",
        expires=expires,
    )
    head = ValidationWaiverSet(
        {"approved.yaml": WaiverEntry("approved.yaml", active=approval)}
    )
    base = ValidationWaiverSet(
        {"approved.yaml": WaiverEntry("approved.yaml", pending=approval)}
    )
    executed = [
        {
            "path": "approved.yaml",
            "passed": passed,
            "fingerprint": observed,
            "outcome": {},
        }
    ]
    args = _audit_args(root, base_file, changed_file, _bound_corpus(tmp_path, root))
    for key, value in overrides.items():
        setattr(args, key, value)
    with (
        patch.object(
            cli._validation_waivers, "load_validation_waivers", side_effect=[head, base]
        ),
        patch.object(
            cli, "_fingerprint_validation_waiver_modules", return_value=executed
        ),
    ):
        return cli._cmd_validation_waivers_audit(args)


@pytest.mark.parametrize("days", [0, -1], ids=["today", "yesterday"])
def test_activation_refuses_an_expired_pending_approval(tmp_path, capsys, days):
    # The fixtures' expiry moves with the clock; an approval that expires today
    # or earlier is still refused.
    expired = (date.today() + timedelta(days=days)).isoformat()
    assert (
        _activation_audit(
            tmp_path,
            observed="sha256:approved",
            verifier_restate=True,
            expires=expired,
        )
        == 1
    )
    assert "pending approval expired" in capsys.readouterr().out


def test_verifier_restate_activation_requires_the_observed_finding_set(
    tmp_path, capsys
):
    # Exactly the approved fingerprint: the activation passes.
    assert (
        _activation_audit(
            tmp_path / "ok", observed="sha256:approved", verifier_restate=True
        )
        == 0
    ) or pytest.fail(capsys.readouterr().out)
    capsys.readouterr()
    # A superset or a subset of the approved findings has another fingerprint.
    for name in ("superset", "subset"):
        assert (
            _activation_audit(
                tmp_path / name, observed=f"sha256:{name}", verifier_restate=True
            )
            == 1
        )
        assert "failure fingerprint drifted" in capsys.readouterr().out
    # The module passes under the running verifier (an empty finding set):
    # nothing to waive, so the activation is refused, not taken.
    assert (
        _activation_audit(
            tmp_path / "passes",
            observed="sha256:approved",
            passed=True,
            verifier_restate=True,
        )
        == 1
    )
    assert "stale; module now passes" in capsys.readouterr().out
    # Outside a verifier switch the activation is an ordinary consumption,
    # and a module that passes is still refused.
    assert (
        _activation_audit(
            tmp_path / "no-switch", observed="sha256:approved", passed=True
        )
        == 1
    )


def test_verifier_restate_audit_needs_a_mode_change_and_the_full_scope(tmp_path):
    with pytest.raises(ValueError, match="requires a change of"):
        _restate_audit(
            tmp_path / "a",
            observed="sha256:new",
            changed="known-validation-gaps.yaml\n.axiom/toolchain.toml\n",
            verifier_restate=True,
        )
    with pytest.raises(ValueError, match="requires --scope full"):
        _restate_audit(
            tmp_path / "b",
            observed="sha256:new",
            changed=_RESTATE_CHANGED,
            verifier_restate=True,
            scope="incremental",
        )


def test_the_crash_report_is_opt_in_and_leaves_the_fingerprint_alone(tmp_path):
    """Only the waiver migration lane asks which validators crashed.

    The list comes from the structural detail, never from the message, and it
    is no part of the outcome: the fingerprint is the same with and without it.
    """

    from axiom_encode.harness.validator_pipeline import VALIDATOR_CRASHED_DETAIL

    root = tmp_path / "rulespec-us"
    content_root = root / "us/statutes"
    content_root.mkdir(parents=True)
    (content_root / "a.yaml").write_text("format: rulespec/v1\n")
    engine = _engine(tmp_path)
    corpus = _bound_corpus(tmp_path, root)
    crashed_ci = _validator(passed=False, issues=("raised",), error="raised")
    crashed_ci.details = {VALIDATOR_CRASHED_DETAIL: True}
    finding_compile = _validator(passed=False, issues=("raised",), error="raised")
    finding_compile.details = {VALIDATOR_CRASHED_DETAIL: "yes"}
    _FakePipeline.result = SimpleNamespace(
        all_passed=False,
        results={
            "ci": crashed_ci,
            "compile": finding_compile,
            "oracle": _validator(passed=True),
        },
    )

    def rows(**flag):
        with patch.object(cli, "ValidatorPipeline", _FakePipeline):
            return cli._fingerprint_validation_waiver_modules(
                [Path("us/statutes/a.yaml")],
                root=root,
                corpus_path=corpus,
                axiom_rules_path=engine,
                **flag,
            )

    (plain,) = rows()
    (reported,) = rows(report_crashed_validators=True)
    assert "crashed_validators" not in plain
    # Only a detail that is exactly ``True`` marks a crash.
    assert reported.pop("crashed_validators") == ["ci"]
    assert reported == plain


def test_an_engine_that_could_not_run_inside_ci_is_reported_as_a_crash(tmp_path):
    """The CI step reports its own engine crash as one CI issue (error ==
    issues[0], no detail). The typed check marks it, never the message."""

    from axiom_encode.checks import ValidationIssue
    from axiom_encode.harness.validator_pipeline import (
        CHECK_RULES_ENGINE_COMPILE_CRASHED,
        _rules_engine_compile_crashed_issue,
    )

    root = tmp_path / "rulespec-us"
    content_root = root / "us/statutes"
    content_root.mkdir(parents=True)
    (content_root / "a.yaml").write_text("format: rulespec/v1\n")
    engine = _engine(tmp_path)
    corpus = _bound_corpus(tmp_path, root)
    crashed = _rules_engine_compile_crashed_issue(
        TimeoutError("engine timed out"), "us/statutes/a"
    )
    assert crashed.check == CHECK_RULES_ENGINE_COMPILE_CRASHED.id
    same_text = ValidationIssue(str(crashed), check="ci:some-other-check")
    for issue, expected in ((crashed, ["ci"]), (same_text, []), (str(crashed), [])):
        ci = _validator(passed=False, issues=(issue,), error=str(issue))
        ci.details = {}
        _FakePipeline.result = SimpleNamespace(
            all_passed=False, results={"ci": ci, "compile": _validator(passed=True)}
        )
        with patch.object(cli, "ValidatorPipeline", _FakePipeline):
            (row,) = cli._fingerprint_validation_waiver_modules(
                [Path("us/statutes/a.yaml")],
                root=root,
                corpus_path=corpus,
                axiom_rules_path=engine,
                report_crashed_validators=True,
            )
        assert row["crashed_validators"] == expected, issue
