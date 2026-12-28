"""A replacement encode run as a local trial (``encode --replacement-trial``).

All fixtures are synthetic. The command-level tests live in
``tests/test_cli.py`` (``TestCmdEncode``); these cover the request checks, the
marker, the outcome and the refusals that keep a trial result away from an
apply.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from axiom_encode import replacement_trial as trial
from axiom_encode.cli import (
    _load_initial_validation_retry_candidate,
    _resolve_encode_replacement_target,
)
from tests.environment_assertions import environment_variable


@pytest.fixture(autouse=True)
def _trial_process_state(monkeypatch):
    # A trial pins process state (environment, tempfile.tempdir, its database
    # registry); restore all of it after each test.
    import tempfile

    monkeypatch.delenv("AXIOM_ENCODE_RUN_LOG_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    monkeypatch.setattr(trial, "_TRIAL_DATABASES", {})
    # The supervised runtime runs with PYTHONDONTWRITEBYTECODE=1.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    with patch.dict(os.environ):
        yield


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


def test_valid_trial_check_writes_nothing(tmp_path):
    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "encodings.db").exists()
    assert environment_variable("AXIOM_ENCODE_RUN_LOG_DIR") == str(
        Path(os.path.realpath(tmp_path)) / "out" / "run-logs"
    )


def test_valid_trial_writes_the_marker_in_the_output_root(tmp_path):
    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)
    trial.write_replacement_trial_marker(args)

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
    with pytest.raises(ValueError, match="--db file inside"):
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
    trial.write_replacement_trial_marker(args)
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
    trial.write_replacement_trial_marker(args)
    seed_root = tmp_path / "out" / "codex-test-model"
    rulespec, tests = _write_candidate(seed_root)
    alias_parent = tmp_path / "elsewhere"
    alias_parent.mkdir()
    (alias_parent / "alias").symlink_to(seed_root)

    with pytest.raises(ValueError, match="replacement trial"):
        _load_initial_validation_retry_candidate(
            _repair_args(alias_parent / "alias", rulespec, tests)
        )


# -- path resolution (one resolution, used by guard and writers) --------------


def test_symlink_then_dotdot_into_the_checkout_is_refused(tmp_path):
    # link -> <checkout>/child, so link/../trial is <checkout>/trial on disk,
    # although the lexical normalization says <tmp>/scratch/trial.
    args = _args(tmp_path)
    child = args.policy_repo_path / "child"
    child.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "link").symlink_to(child)
    args.output = Path(f"{scratch}/link/../trial")

    with pytest.raises(ValueError, match="--output directory outside"):
        trial.check_replacement_trial_request(args)
    assert not (args.policy_repo_path / "trial").exists()


def test_paths_are_replaced_by_their_resolved_form(tmp_path):
    # On macOS /var is a symlink to /private/var: the guard and the writers
    # must see the same /private/... path. A symlinked alias stands in for it
    # on other systems.
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(real)
    args = _args(alias)
    args.output = alias / "out"

    trial.check_replacement_trial_request(args)

    resolved_real = Path(os.path.realpath(real))
    assert args.policy_repo_path == resolved_real / "rulespec-us"
    assert args.output == resolved_real / "out"
    assert args.db == resolved_real / "encodings.db"
    trial.write_replacement_trial_marker(args)
    assert (real / "out" / trial.REPLACEMENT_TRIAL_MARKER_FILE).is_file()


def test_var_and_private_var_are_one_path(tmp_path):
    if not Path("/var").is_symlink():
        pytest.skip("needs the macOS /var -> /private/var symlink")
    lexical_var = Path("/var") / Path(os.path.realpath(tmp_path)).relative_to(
        "/private/var"
    )
    args = _args(tmp_path)
    args.policy_repo_path = lexical_var / "rulespec-us"
    args.output = Path(os.path.realpath(tmp_path)) / "rulespec-us" / "out"

    with pytest.raises(ValueError, match="--output directory outside"):
        trial.check_replacement_trial_request(args)


def test_a_quoted_home_checkout_path_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    args = _args(tmp_path)
    args.policy_repo_path = "~/rulespec-us"
    args.output = tmp_path / "rulespec-us" / "out"

    with pytest.raises(ValueError, match="--output directory outside"):
        trial.check_replacement_trial_request(args)
    assert not (tmp_path / "rulespec-us" / "out").exists()


# -- auxiliary write destinations ---------------------------------------------


def test_a_run_log_directory_inside_the_checkout_is_refused(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setenv(
        "AXIOM_ENCODE_RUN_LOG_DIR", str(args.policy_repo_path / ".axiom" / "logs")
    )
    with pytest.raises(ValueError, match="AXIOM_ENCODE_RUN_LOG_DIR inside"):
        trial.check_replacement_trial_request(args)


def test_run_logs_go_under_the_output_also_from_inside_the_checkout(
    tmp_path, monkeypatch
):
    from axiom_encode.run_log import run_log_dir

    args = _args(tmp_path)
    monkeypatch.chdir(args.policy_repo_path)
    trial.check_replacement_trial_request(args)
    assert run_log_dir(None) == args.output / "run-logs"


def test_a_temporary_directory_inside_the_checkout_is_refused_without_probing(
    tmp_path, monkeypatch
):
    import tempfile

    args = _args(tmp_path)
    inside = args.policy_repo_path / "tmp"
    inside.mkdir()
    monkeypatch.setenv("TMPDIR", str(inside))
    monkeypatch.setattr(tempfile, "tempdir", None)
    with patch("tempfile.gettempdir", side_effect=AssertionError("probe")):
        with pytest.raises(ValueError, match="temporary directory inside"):
            trial.check_replacement_trial_request(args)
    assert list(inside.iterdir()) == []


def test_the_temporary_directory_is_pinned_to_its_resolved_form(tmp_path, monkeypatch):
    import tempfile

    outside = tmp_path / "tmp-real"
    outside.mkdir()
    (tmp_path / "tmp-link").symlink_to(outside)
    args = _args(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp-link"))
    monkeypatch.setattr(tempfile, "tempdir", None)
    trial.check_replacement_trial_request(args)
    assert environment_variable("TMPDIR") == os.path.realpath(outside)


@pytest.mark.parametrize(
    "name",
    [
        "CARGO_HOME",
        "CARGO_TARGET_DIR",
        "RUSTUP_HOME",
        "XDG_CACHE_HOME",
        "UV_CACHE_DIR",
        "PIP_CACHE_DIR",
        "GOCACHE",
        "CODEX_HOME",
    ],
)
def test_a_cache_location_inside_the_checkout_is_refused(tmp_path, monkeypatch, name):
    args = _args(tmp_path)
    monkeypatch.setenv(name, str(args.policy_repo_path / ".cache"))
    with pytest.raises(ValueError, match=f"refuses {name} inside"):
        trial.check_replacement_trial_request(args)
    refuse_engine_build = os.environ.get(trial.REFUSE_ENGINE_BUILD_ENV)
    assert refuse_engine_build is None


def test_a_home_directory_inside_the_checkout_is_refused(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setenv("HOME", str(args.policy_repo_path / "home"))
    with pytest.raises(ValueError, match="home directory inside"):
        trial.check_replacement_trial_request(args)


@pytest.mark.parametrize(
    ("attribute", "flag", "as_list"),
    [
        ("corpus_path", "--corpus-path", False),
        ("axiom_rules_path", "--axiom-rules-engine-path", False),
        ("axiom_compose_path", "--axiom-compose-path", False),
        ("rulespec_dependency_root", "--rulespec-dependency-root", True),
    ],
)
def test_writable_checkouts_inside_the_rulespec_checkout_are_refused(
    tmp_path, attribute, flag, as_list
):
    args = _args(tmp_path)
    nested = args.policy_repo_path / "nested"
    setattr(args, attribute, [nested] if as_list else nested)
    with pytest.raises(ValueError, match=f"refuses {flag} inside"):
        trial.check_replacement_trial_request(args)


# -- database -----------------------------------------------------------------


def test_an_existing_database_is_refused(tmp_path):
    args = _args(tmp_path)
    (tmp_path / "encodings.db").write_bytes(b"")
    with pytest.raises(ValueError, match="--db path that does not exist"):
        trial.check_replacement_trial_request(args)


def test_a_hard_link_to_a_checkout_database_is_refused(tmp_path):
    args = _args(tmp_path)
    inside = args.policy_repo_path / "history.db"
    sqlite3.connect(inside).close()
    os.link(inside, tmp_path / "encodings.db")
    before = inside.read_bytes()
    with pytest.raises(ValueError, match="--db path that does not exist"):
        trial.check_replacement_trial_request(args)
    assert inside.read_bytes() == before


def test_a_database_symlink_into_the_checkout_is_refused(tmp_path):
    args = _args(tmp_path)
    (tmp_path / "encodings.db").symlink_to(args.policy_repo_path / "new.db")
    with pytest.raises(ValueError, match="--db file inside"):
        trial.check_replacement_trial_request(args)


# -- sync consumers -----------------------------------------------------------


def _trial_run(**outcome):
    from axiom_encode.harness.encoding_db import EncodingRun

    run = EncodingRun(citation="us/guidance/agency/table/page-1")
    run.outcome = outcome
    return run


def test_trial_identity_is_read_from_the_outcome():
    assert trial.is_replacement_trial_run(
        _trial_run(status="replacement_trial", final_success=False)
    )
    assert trial.is_replacement_trial_run(
        _trial_run(status="pre_encode_blocked", replacement_trial={"applies": False})
    )
    # An encode of one paragraph of a split keeps the status of its own result.
    assert trial.is_replacement_trial_run(
        _trial_run(status="standalone_failed", split_offer={"offered": []})
    )
    assert not trial.is_replacement_trial_run(_trial_run(status="standalone_failed"))
    assert not trial.is_replacement_trial_run(SimpleNamespace(outcome=None))


def test_supabase_bulk_sync_skips_trial_runs(tmp_path):
    from unittest.mock import MagicMock

    from axiom_encode import supabase_sync
    from axiom_encode.harness.encoding_db import EncodingDB

    db = EncodingDB(tmp_path / "encodings.db")
    trial_run = _trial_run(
        status="replacement_trial",
        final_success=False,
        replacement_trial={"applies": False},
    )
    db.log_run(trial_run)
    with patch.object(supabase_sync, "upsert_encoding_run_payload") as upsert:
        stats = supabase_sync.sync_all_runs(
            tmp_path / "encodings.db", "reviewer_agent", client=MagicMock()
        )
        assert (
            supabase_sync.sync_run_to_supabase(
                trial_run, "reviewer_agent", client=MagicMock()
            )
            is False
        )
    upsert.assert_not_called()
    assert stats["synced"] == 0
    assert stats["skipped_replacement_trials"] == 1


def test_local_run_sync_builds_no_row_for_a_trial():
    from axiom_encode.local_run_sync import build_row

    run = _trial_run(status="replacement_trial", replacement_trial={})
    run.timestamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
    assert (
        build_row(
            "trial",
            {"finished_at": "2026-12-04T00:00:00+00:00"},
            run,
            synced_at=datetime(2026, 12, 4, tzinfo=timezone.utc),
        )
        is None
    )


# -- auxiliary arguments (round 2) --------------------------------------------


@pytest.mark.parametrize(
    "attribute",
    ["axiom_rules_path", "corpus_path", "axiom_compose_path"],
)
def test_symlink_then_dotdot_auxiliary_path_into_the_checkout_is_refused(
    tmp_path, attribute
):
    # <checkout>/link -> <tmp>/scratch/child. The lexical form of
    # <checkout>/link/../engine is <checkout>/engine, its real form is
    # <tmp>/scratch/engine. The trial checks and passes on the real form.
    args = _args(tmp_path)
    child = tmp_path / "scratch" / "child"
    child.mkdir(parents=True)
    (tmp_path / "scratch" / "engine").mkdir()
    (args.policy_repo_path / "link").symlink_to(child)
    (args.policy_repo_path / "engine").mkdir()
    setattr(args, attribute, Path(f"{args.policy_repo_path}/link/../engine"))

    trial.check_replacement_trial_request(args)

    # The value a later component reads is the checked one, outside.
    assert getattr(args, attribute) == Path(
        os.path.realpath(tmp_path / "scratch" / "engine")
    )


@pytest.mark.parametrize(
    "attribute",
    ["axiom_rules_path", "corpus_path", "axiom_compose_path"],
)
def test_auxiliary_path_resolving_into_the_checkout_is_refused(tmp_path, attribute):
    # <tmp>/scratch/link -> <checkout>/child: link/../engine is
    # <checkout>/engine on disk although it reads as <tmp>/scratch/engine.
    args = _args(tmp_path)
    child = args.policy_repo_path / "child"
    child.mkdir()
    (args.policy_repo_path / "engine").mkdir()
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "link").symlink_to(child)
    setattr(args, attribute, Path(f"{tmp_path}/scratch/link/../engine"))

    with pytest.raises(ValueError, match="inside the RuleSpec checkout"):
        trial.check_replacement_trial_request(args)


def test_dependency_roots_are_replaced_by_their_resolved_form(tmp_path):
    real = tmp_path / "rulespec-uk"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real)
    args = _args(tmp_path, rulespec_dependency_root=[tmp_path / "alias"])
    trial.check_replacement_trial_request(args)
    assert args.rulespec_dependency_root == [Path(os.path.realpath(real))]


def test_a_trial_never_starts_a_pinned_engine_build(tmp_path):
    from axiom_encode import engine_binding

    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)
    assert environment_variable(trial.REFUSE_ENGINE_BUILD_ENV) == "1"

    engine = tmp_path / "engine"
    engine.mkdir()
    (engine / ".git").mkdir()
    pin = engine_binding.EnginePin(sha="a" * 40, source=Path("<test>"))
    with (
        patch.object(engine_binding, "_git_output", side_effect=["a" * 40, ""]),
        patch.object(engine_binding, "_build_pinned_release_binary") as build,
        patch("subprocess.run") as run,
    ):
        with pytest.raises(engine_binding.EngineBindingError, match="disabled"):
            engine_binding.resolve_pinned_engine_binary(engine, pin)
    build.assert_not_called()
    run.assert_not_called()


# -- database identity at the first insert (round 2) --------------------------


def test_a_trial_run_carries_its_identity_from_the_first_insert(tmp_path):
    from unittest.mock import MagicMock

    from axiom_encode import supabase_sync
    from axiom_encode.harness.encoding_db import EncodingDB, EncodingRun

    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)
    db = EncodingDB(args.db)
    # The first insert, before any outcome is recorded (as in a crash or a
    # bulk sync between log_run and the outcome update).
    run = EncodingRun(citation="us/guidance/agency/table/page-1")
    db.log_run(run)
    stored = db.get_recent_runs(limit=1)[0]
    assert trial.is_replacement_trial_run(stored)
    with patch.object(supabase_sync, "upsert_encoding_run_payload") as upsert:
        stats = supabase_sync.sync_all_runs(
            args.db, "reviewer_agent", client=MagicMock()
        )
    upsert.assert_not_called()
    assert stats["skipped_replacement_trials"] == 1
    # A later outcome update without the key keeps the identity.
    db.update_run_outcome(stored.id, {"status": "standalone_validated"})
    assert trial.is_replacement_trial_run(db.get_recent_runs(limit=1)[0])


def test_an_ordinary_database_is_not_stamped(tmp_path):
    from axiom_encode.harness.encoding_db import EncodingDB, EncodingRun

    args = _args(tmp_path)
    trial.check_replacement_trial_request(args)
    other = EncodingDB(tmp_path / "ordinary.db")
    other.log_run(EncodingRun(citation="us/statute/1"))
    assert not trial.is_replacement_trial_run(other.get_recent_runs(limit=1)[0])


# -- round 3: bytecode and the pinned temporary directory ---------------------


def test_a_process_that_writes_bytecode_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    args = _args(tmp_path)
    with pytest.raises(ValueError, match="PYTHONDONTWRITEBYTECODE=1"):
        trial.check_replacement_trial_request(args)
    refuse_engine_build = os.environ.get(trial.REFUSE_ENGINE_BUILD_ENV)
    assert refuse_engine_build is None


def test_a_process_without_bytecode_writes_is_accepted(tmp_path):
    assert sys.dont_write_bytecode is True
    trial.check_replacement_trial_request(_args(tmp_path))


def test_no_writable_temporary_directory_refuses_instead_of_the_cwd(
    tmp_path, monkeypatch
):
    # Reviewer case: tempfile.tempdir unset, cwd inside the checkout, every
    # configured and system temporary directory unwritable. The stdlib would
    # fall back to the cwd and probe-write there; the trial refuses.
    import tempfile

    args = _args(tmp_path)
    configured = tmp_path / "configured-tmp"
    configured.mkdir()
    monkeypatch.setenv("TMPDIR", str(configured))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.chdir(args.policy_repo_path)
    real_access = os.access

    def access(path, mode, *rest, **kwargs):
        if mode & os.W_OK:
            return False
        return real_access(path, mode, *rest, **kwargs)

    before = sorted(args.policy_repo_path.rglob("*"))
    with (
        patch("os.access", side_effect=access),
        patch("tempfile.gettempdir", side_effect=AssertionError("probe")),
    ):
        with pytest.raises(ValueError, match="no existing writable temporary"):
            trial.check_replacement_trial_request(args)
    assert tempfile.tempdir is None
    assert sorted(args.policy_repo_path.rglob("*")) == before


def test_the_temporary_directory_is_always_pinned_in_tempfile(tmp_path, monkeypatch):
    import tempfile

    outside = tmp_path / "tmp-outside"
    outside.mkdir()
    args = _args(tmp_path)
    monkeypatch.setenv("TMPDIR", str(outside))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.chdir(args.policy_repo_path)

    trial.check_replacement_trial_request(args)

    assert tempfile.tempdir == os.path.realpath(outside)
    assert tempfile.gettempdir() == os.path.realpath(outside)
