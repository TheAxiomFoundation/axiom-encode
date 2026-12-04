"""A replacement encode run as a local trial (``encode --replacement-trial``).

All fixtures are synthetic. The command-level tests live in
``tests/test_cli.py`` (``TestCmdEncode``); these cover the request checks, the
marker, the outcome and the refusals that keep a trial result away from an
apply.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from axiom_encode import replacement_trial as trial
from axiom_encode.cli import (
    _load_initial_validation_retry_candidate,
    _resolve_encode_replacement_target,
)


def _args(tmp_path: Path, **overrides) -> SimpleNamespace:
    checkout = tmp_path / "rulespec-us"
    checkout.mkdir(exist_ok=True)
    values = {
        "replacement_trial": True,
        "replace_rulespec_path": Path("us/policies/agency/table.yaml"),
        "citation": "us/guidance/agency/table/page-1",
        "mode": "repo-augmented",
        "policy_repo_path": checkout,
        "output": tmp_path / "out",
        "db": tmp_path / "encodings.db",
        "sync": False,
        "apply": False,
        "replace_legacy_rulespec_path": None,
        "legacy_dependent_rulespec_path": [],
        "legacy_exact_dependent_rulespec_path": [],
        "legacy_retained_successor_rulespec_path": [],
        "scheduled_dependent_rulespec_path": [],
        "apply_target_only": False,
        "allow_shrink": False,
        "emit_final_rejected_candidate": None,
        "require_review": False,
        "producer_review_guidance_ref": None,
        "repair_candidate_tests_only": False,
        "preserve_repair_companion": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_not_a_trial_is_left_alone(tmp_path):
    args = _args(tmp_path, replacement_trial=False, apply=True)
    trial.check_replacement_trial_request(args)
    assert not (tmp_path / "out").exists()
    outcome = {"status": "standalone_validated", "final_success": True}
    trial.mark_replacement_trial_outcome(args, outcome)
    assert outcome == {"status": "standalone_validated", "final_success": True}


def test_a_magicmock_attribute_is_not_a_trial():
    # Programmatic callers that predate the option are not trials.
    from unittest.mock import MagicMock

    assert trial.is_replacement_trial(MagicMock()) is False


def test_valid_trial_writes_the_marker_in_the_output_root(tmp_path):
    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)

    marker = json.loads(
        (tmp_path / "out" / trial.REPLACEMENT_TRIAL_MARKER_FILE).read_text()
    )
    assert marker["schema"] == trial.REPLACEMENT_TRIAL_SCHEMA
    assert marker["replace_rulespec_path"] == "us/policies/agency/table.yaml"
    assert marker["applies"] is False
    assert marker["authorizes_signing"] is False


def test_trial_requires_the_replacement_path(tmp_path):
    args = _args(tmp_path, replace_rulespec_path=None)
    with pytest.raises(ValueError, match="requires --replace-rulespec-path"):
        trial.check_replacement_trial_request(args)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("attribute", "value", "flag"),
    [
        ("apply", True, "--apply"),
        ("replace_legacy_rulespec_path", Path("us/x.yaml"), "--replace-legacy"),
        ("legacy_dependent_rulespec_path", [Path("us/x.yaml")], "--legacy-dependent"),
        (
            "legacy_exact_dependent_rulespec_path",
            [Path("us/x.yaml")],
            "--legacy-exact-dependent",
        ),
        (
            "legacy_retained_successor_rulespec_path",
            [Path("us/x.yaml")],
            "--legacy-retained-successor",
        ),
        (
            "scheduled_dependent_rulespec_path",
            [Path("us/x.yaml")],
            "--scheduled-dependent",
        ),
        ("apply_target_only", True, "--apply-target-only"),
        ("allow_shrink", True, "--allow-shrink"),
        ("emit_final_rejected_candidate", Path("/elsewhere"), "--emit-final"),
        ("require_review", True, "--require-review"),
        ("producer_review_guidance_ref", "descriptor", "--producer-review"),
        ("repair_candidate_tests_only", True, "--repair-candidate-tests-only"),
        ("preserve_repair_companion", True, "--preserve-repair-companion"),
    ],
)
def test_trial_refuses_apply_signing_and_repair_options(
    tmp_path, attribute, value, flag
):
    args = _args(tmp_path, **{attribute: value})
    with pytest.raises(ValueError, match=f"cannot be used with {flag}"):
        trial.check_replacement_trial_request(args)
    assert not (tmp_path / "out").exists()


def test_trial_requires_repo_augmented_mode(tmp_path):
    args = _args(tmp_path, mode="cold")
    with pytest.raises(ValueError, match="requires --mode repo-augmented"):
        trial.check_replacement_trial_request(args)


def test_trial_refuses_an_output_inside_the_checkout(tmp_path):
    args = _args(tmp_path)
    args.output = args.policy_repo_path / "us" / "out"
    with pytest.raises(ValueError, match="--output directory outside"):
        trial.check_replacement_trial_request(args)
    assert not args.output.exists()


def test_trial_refuses_a_checkout_inside_the_output(tmp_path):
    args = _args(tmp_path, output=tmp_path)
    with pytest.raises(ValueError, match="--output directory outside"):
        trial.check_replacement_trial_request(args)


def test_trial_refuses_a_database_inside_the_checkout(tmp_path):
    args = _args(tmp_path)
    args.db = args.policy_repo_path / "encodings.db"
    with pytest.raises(ValueError, match="--db file outside"):
        trial.check_replacement_trial_request(args)
    assert not (tmp_path / "out").exists()


def test_trial_outcome_is_never_a_landing_result(tmp_path, capsys):
    args = _args(tmp_path)
    outcome = {
        "status": "standalone_validated",
        "final_success": True,
        "standalone_validation_success": True,
    }
    trial.mark_replacement_trial_outcome(args, outcome)

    assert outcome["status"] == trial.REPLACEMENT_TRIAL_STATUS
    assert outcome["final_success"] is False
    assert outcome["standalone_validation_success"] is True
    assert outcome["replacement_trial"] == {
        "schema": trial.REPLACEMENT_TRIAL_SCHEMA,
        "replace_rulespec_path": "us/policies/agency/table.yaml",
        "validation_status": "standalone_validated",
        "applies": False,
    }
    assert "replacement_trial=not_applied" in capsys.readouterr().out


def _repair_args(root: Path, rulespec: bytes, tests: bytes) -> SimpleNamespace:
    import hashlib

    return SimpleNamespace(
        repair_candidate_root=root,
        repair_candidate_path="us/policies/agency/table.yaml",
        repair_candidate_rulespec_sha256=hashlib.sha256(rulespec).hexdigest(),
        repair_candidate_tests_sha256=hashlib.sha256(tests).hexdigest(),
    )


def _write_candidate(root: Path) -> tuple[bytes, bytes]:
    rulespec = b"format: rulespec/v1\nrules: []\n"
    tests = b"[]\n"
    module = root / "us/policies/agency/table.yaml"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_bytes(rulespec)
    module.with_name("table.test.yaml").write_bytes(tests)
    return rulespec, tests


def test_a_trial_output_cannot_seed_an_apply(tmp_path):
    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)
    # The candidate lies below the marker, as under <output>/<runner>/.
    seed_root = tmp_path / "out" / "codex-test-model"
    rulespec, tests = _write_candidate(seed_root)

    with pytest.raises(ValueError, match="replacement trial"):
        _load_initial_validation_retry_candidate(
            _repair_args(seed_root, rulespec, tests)
        )


def test_an_ordinary_output_still_seeds_a_repair(tmp_path):
    seed_root = tmp_path / "ordinary" / "codex-test-model"
    rulespec, tests = _write_candidate(seed_root)

    candidate = _load_initial_validation_retry_candidate(
        _repair_args(seed_root, rulespec, tests)
    )

    assert candidate is not None
    assert candidate.rulespec == rulespec.decode()


def _replacement_fixture(tmp_path: Path):
    checkout = tmp_path / "rulespec-us"
    content_root = checkout / "us"
    target = content_root / "policies" / "agency" / "table-by-another-name.yaml"
    target.parent.mkdir(parents=True)
    target.write_text(
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        "    corpus_citation_path: us/guidance/agency/table/page-1\n"
        "rules: []\n"
    )
    resolved_source = object()
    source_unit = SimpleNamespace(
        requested="us/guidance/agency/table/page-1",
        citation_path="us/guidance/agency/table/page-1",
        body="official source",
        resolved_source=resolved_source,
    )
    return checkout, content_root, target, source_unit


def test_trial_resolves_an_existing_target_at_a_non_default_path(tmp_path):
    checkout, content_root, target, source_unit = _replacement_fixture(tmp_path)
    args = SimpleNamespace(
        replace_rulespec_path=Path("us/policies/agency/table-by-another-name.yaml"),
        apply=False,
        replacement_trial=True,
        mode="repo-augmented",
    )

    with patch("axiom_encode.cli.resolve_corpus_source_unit", return_value=source_unit):
        resolved = _resolve_encode_replacement_target(
            args,
            policy_checkout_path=checkout,
            policy_repo_path=content_root,
            source_unit=source_unit,
            corpus_release=SimpleNamespace(),
        )

    assert resolved is not None
    assert resolved.relative_output == Path(
        "policies/agency/table-by-another-name.yaml"
    )
    assert resolved.context_paths == (target,)
    assert resolved.legacy_replacement is None


def test_without_the_trial_flag_the_old_refusal_is_unchanged(tmp_path):
    checkout, content_root, _target, source_unit = _replacement_fixture(tmp_path)
    args = SimpleNamespace(
        replace_rulespec_path=Path("us/policies/agency/table-by-another-name.yaml"),
        apply=False,
        mode="repo-augmented",
    )

    with pytest.raises(
        ValueError, match=r"^encode --replace-rulespec-path requires --apply$"
    ):
        _resolve_encode_replacement_target(
            args,
            policy_checkout_path=checkout,
            policy_repo_path=content_root,
            source_unit=source_unit,
            corpus_release=SimpleNamespace(),
        )


def test_trial_requires_no_sync(tmp_path):
    args = _args(tmp_path, sync=True)
    with pytest.raises(ValueError, match="requires --no-sync"):
        trial.check_replacement_trial_request(args)
    assert not (tmp_path / "out").exists()


def test_trial_refuses_a_non_empty_output(tmp_path):
    # For example the shared default output of earlier ordinary encodes.
    args = _args(tmp_path)
    (tmp_path / "out" / "codex-test-model").mkdir(parents=True)
    with pytest.raises(ValueError, match="new or empty --output"):
        trial.check_replacement_trial_request(args)
    assert not (tmp_path / "out" / trial.REPLACEMENT_TRIAL_MARKER_FILE).exists()


def test_a_symlinked_alias_of_a_trial_output_cannot_seed_an_apply(tmp_path):
    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)
    seed_root = tmp_path / "out" / "codex-test-model"
    rulespec, tests = _write_candidate(seed_root)
    alias_parent = tmp_path / "elsewhere"
    alias_parent.mkdir()
    (alias_parent / "alias").symlink_to(seed_root)

    with pytest.raises(ValueError, match="replacement trial"):
        _load_initial_validation_retry_candidate(
            _repair_args(alias_parent / "alias", rulespec, tests)
        )
