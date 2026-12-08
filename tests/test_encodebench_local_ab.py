"""EncodeBench local A/B input: record schema, validator, fold and facts.

The fold tests run over both input paths (signed ``eval-suite`` outputs and
unsigned local attempt records) so every guard of the twelve review rounds
of the encoder track holds on the local path too.
"""

from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path

import pytest

from axiom_encode.harness import encodebench_cli, encodebench_local_ab
from axiom_encode.harness.encodebench_encoder_track import (
    EncoderTrackError,
    fold_encoder_track,
    render_encoder_track_markdown,
)
from axiom_encode.harness.encodebench_local_ab import (
    LOCAL_ATTEMPT_SCHEMA,
    LOCAL_ATTEMPT_SCHEMA_RESOURCE,
    RECORD_OBJECT_KEYS,
    LocalAttemptError,
    local_attempt_facts,
    read_local_run,
    site_run_record,
    validate_local_attempt,
)
from axiom_encode.harness.encodebench_report import ops_summary_row, slice_rates
from axiom_encode.harness.encodebench_tags import compute_tags
from axiom_encode.harness.eval_board import EvalBoardError
from tests import test_eval_board as board_tests
from tests.test_encodebench import (
    _arm,
    _cases,
    _with_manifest_digest,
)
from tests.test_eval_board import _execution_identity


def fold_local_encoder_track(*args, **kwargs):
    """The local fold; tests without a manifest say so explicitly."""
    kwargs.setdefault("allow_no_suite_manifest", "suite_manifest" not in kwargs)
    return encodebench_local_ab.fold_local_encoder_track(*args, **kwargs)


COMMIT_A = "1" * 40
COMMIT_B = "9" * 40
CLI_SHA = "c1" * 32


def _tag(citation, _record):
    return compute_tags(citation, None)


# -- record builders -----------------------------------------------------------


def _unit(i: int) -> dict:
    return {
        "citation": f"uk/statute/ukpga/2007/3/{i}",
        "case_index": i,
        "case_name": f"case{i}",
        "source_sha256": f"{i:02x}" * 32,
        "generation_context_sha256": "5a" * 32,
    }


def _context(**overrides) -> dict:
    context = {
        "corpus_release": "uk-rulespec-2026-07-14",
        "corpus_sha256": "ab" * 32,
        "rules_engine_commit": "e" * 40,
        "policy_repo_commit": "f" * 40,
        "mode": "cold",
        "oracle": "none",
        "require_complete_source_unit": True,
        "skip_reviewers": False,
        "reasoning_effort": "high",
        "attempt_budget": 1,
        "case_timeout_seconds": 1800,
    }
    context.update(overrides)
    return context


def _validation(*, clean=True, ci_issues=None, ungrounded=None, **overrides) -> dict:
    issues = (
        ci_issues
        if ci_issues is not None
        else (
            []
            if clean
            else [
                {
                    "message": "Ungrounded generated numeric literal 42 in rule x",
                    "check": None,
                }
            ]
        )
    )
    validation = {
        "compile_pass": True,
        "compile_issues": [],
        "ci_pass": clean and not issues,
        "ci_issues": issues,
        "ungrounded_numeric_count": (0 if clean else 1)
        if ungrounded is None
        else ungrounded,
        "source_numeric_occurrence_count": 10,
        "missing_source_numeric_occurrence_count": 0,
        "source_statement_report": [],
        "importer_interface_report": [],
        "companion_tests": {"present": True, "case_count": 4},
        "reviewer": {"status": "pass", "score": 8.5},
        "oracle": {"status": "not_measured", "score": None},
    }
    validation.update(overrides)
    return validation


def _record(
    i: int = 1,
    *,
    outcome=True,
    run_id="run-a1",
    arm="A",
    commit=COMMIT_A,
    attempt=1,
    model="gpt-6.1-sol",
    runner="sol",
    backend="codex",
    cli=(("0.99.0", CLI_SHA)),
    context=None,
    unit=None,
    validation=None,
) -> dict:
    """``outcome``: True (gate pass), False (refused), "timeout",
    "error-artifact", "infra" or "note"."""
    record = {
        "schema": LOCAL_ATTEMPT_SCHEMA,
        "evidence": "local-unsigned",
        "kind": "note" if outcome == "note" else "attempt",
        "suite": {"name": "encodebench_test_v0", "manifest_sha256": "77" * 32},
        "arm": arm,
        "run_id": run_id,
        "unit": unit or _unit(i),
        "attempt": None if outcome == "note" else attempt,
        "note": "not run: rate limit window" if outcome == "note" else None,
        "encoder": {"commit": commit, "version": "0.2.2418", "worktree_clean": True},
        "runner": {
            "name": runner,
            "backend": backend,
            "model": model,
            "cli_version": cli[0] if cli else None,
            "cli_sha256": cli[1] if cli else None,
        },
        "context": context or _context(),
    }
    if outcome == "note":
        return record
    status, error, infra, artifact = {
        True: ("ok", None, None, True),
        False: ("refused", None, None, True),
        "timeout": ("timeout", "encoder timed out after 1800s", None, False),
        "error-artifact": ("error", "exit 1 after artifact written", None, True),
        "infra": ("infra", "codex rate limited", "rate_limited", False),
    }[outcome]
    if validation is None and artifact:
        validation = _validation(clean=outcome in (True, "error-artifact"))
    record.update(
        {
            "exit": {
                "status": status,
                "code": 0 if status == "ok" else (None if status == "timeout" else 1),
                "error": error,
                "infra_kind": infra,
            },
            "artifact": {
                "rulespec_sha256": f"{i:02x}" * 31 + "ee" if artifact else None,
                "tests_sha256": (
                    "dd" * 32
                    if artifact and validation["companion_tests"]["present"]
                    else None
                ),
            },
            "validation": validation if artifact else None,
            "timing": {"started_at": "2026-12-06T10:00:00Z", "wall_seconds": 312.5},
            "tokens": {"input": 1000, "output": 200, "cache_read": 500},
        }
    )
    return record


def _write(tmp_path: Path, name: str, records: list[dict]) -> Path:
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


# -- both input paths ----------------------------------------------------------

#: Options a scenario can vary; each path maps them onto its own inputs.
#: units: number of units; model; toolchain: change the rules engine;
#: context: change the generation context (manifest bytes / context digest);
#: binary: "same", "other" or "none"; other_units: shift the canonical units.


def _eval_arm(tmp_path, name, passes, commit, **opts):
    cases = _cases(opts.get("units", len(passes)))
    if opts.get("other_units"):
        cases = copy.deepcopy(cases)
        for case in cases:
            case["corpus_citation_path"] += "/a"
    identity = None
    if opts.get("toolchain"):
        identity = _execution_identity(encoder_commit=commit)
        identity["axiom_rules_engine"] = copy.deepcopy(identity["axiom_rules_engine"])
        identity["axiom_rules_engine"]["commit"] = "4" * 40
    mutate = None
    if opts.get("context"):
        mutate = _with_manifest_digest("78" * 32)
    binary = opts.get("binary", "same")
    if binary != "same":

        def mutate(payload, binary=binary):
            for row in payload["results"]:
                if binary == "other":
                    row["codex_cli_sha256"] = "c2" * 32
                else:
                    row.pop("codex_cli_sha256")
            board_tests._rebind_payload_results(payload)

    return _arm(
        tmp_path,
        name,
        passes,
        encoder_commit=commit,
        model=opts.get("model", "gpt-5.6-terra"),
        identity=identity,
        complete=None not in passes,
        cases=cases,
        mutate=mutate,
    )


def _local_arm(tmp_path, name, passes, commit, **opts):
    arm = "A" if commit == COMMIT_A else "B"
    context = _context()
    if opts.get("toolchain"):
        context["rules_engine_commit"] = "4" * 40
    binary = opts.get("binary", "same")
    cli = {"same": ("0.99.0", CLI_SHA), "other": ("0.99.0", "c2" * 32), "none": None}[
        binary
    ]
    records = []
    for i, ok in enumerate(passes, start=1):
        unit = _unit(i)
        if opts.get("other_units"):
            unit["citation"] += "/a"
        if opts.get("context"):
            unit["generation_context_sha256"] = "78" * 32
        records.append(
            _record(
                i,
                outcome="note" if ok is None else ok,
                run_id=f"run-{name}",
                arm=arm,
                commit=commit,
                model=opts.get("model", "gpt-6.1-sol"),
                cli=cli,
                context=context,
                unit=unit,
            )
        )
    return _write(tmp_path, name, records)


ARM_BUILDERS = {"eval-suite": _eval_arm, "local": _local_arm}


def _fold(kind, base, treat, **kwargs):
    if kind == "eval-suite":
        return fold_encoder_track(base, treat, **kwargs)
    return fold_local_encoder_track(base, treat, **kwargs)


@pytest.fixture(params=sorted(ARM_BUILDERS))
def path_kind(request):
    return request.param


def _arm_of(kind):
    return ARM_BUILDERS[kind]


def test_both_paths_pair_units_the_same_way(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [True, False, False], COMMIT_A)
    treat = arm(tmp_path, "b.json", [True, True, False], COMMIT_B)
    data = _fold(path_kind, [base], [treat]).to_json()
    assert (data["both_pass"], data["fixed"], data["broken"], data["both_fail"]) == (
        1,
        1,
        0,
        1,
    )
    assert data["units"] == 3 and data["difference_ci95"] is None
    expected = "local-unsigned" if path_kind == "local" else "signed-eval-suite"
    assert data["evidence"] == expected


def test_both_paths_refuse_the_same_encoder(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [True] * 3, COMMIT_A)
    treat = arm(tmp_path, "b.json", [True] * 3, COMMIT_A)
    with pytest.raises(EncoderTrackError, match="same (encoder identity|arm label)"):
        _fold(path_kind, [base], [treat])


def test_both_paths_refuse_a_different_model(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [True] * 3, COMMIT_A)
    treat = arm(tmp_path, "b.json", [True] * 3, COMMIT_B, model="other-model")
    with pytest.raises(EncoderTrackError, match="model fixed"):
        _fold(path_kind, [base], [treat])


def test_both_paths_refuse_any_other_toolchain_difference(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [True] * 3, COMMIT_A)
    treat = arm(tmp_path, "b.json", [True] * 3, COMMIT_B, toolchain=True)
    with pytest.raises(EncoderTrackError, match="only the encoder may differ"):
        _fold(path_kind, [base], [treat])


def test_both_paths_refuse_a_different_generation_context(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [True] * 6, COMMIT_A)
    treat = arm(tmp_path, "b.json", [True] * 6, COMMIT_B, context=True)
    with pytest.raises(EncoderTrackError, match="manifest bytes|generation context"):
        _fold(path_kind, [base], [treat])


def test_both_paths_refuse_different_unit_sets(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [False] * 6, COMMIT_A)
    treat = arm(tmp_path, "b.json", [True] * 6, COMMIT_B, other_units=True)
    with pytest.raises(EncoderTrackError, match="case identities|unit set"):
        _fold(path_kind, [base], [treat])


def test_both_paths_refuse_a_repeated_input(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [True, False, False], COMMIT_A)
    treat = arm(tmp_path, "b.json", [True, True, False], COMMIT_B)
    with pytest.raises(EncoderTrackError, match="separate run"):
        _fold(path_kind, [base, base], [treat, treat])


def test_both_paths_refuse_unequal_reps(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = [arm(tmp_path, f"a{r}.json", [True] * 3, COMMIT_A) for r in range(2)]
    treat = [arm(tmp_path, "b0.json", [True] * 3, COMMIT_B)]
    with pytest.raises(EncoderTrackError, match="repetition counts"):
        _fold(path_kind, base, treat)


def test_both_paths_count_timeouts_and_errors_as_failures(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [True, True, True, False], COMMIT_A)
    treat = arm(tmp_path, "b.json", ["timeout", "error-artifact", True, True], COMMIT_B)
    data = _fold(path_kind, [base], [treat]).to_json()
    assert data["units"] == 4
    assert data["broken"] == 2 and data["fixed"] == 1 and data["both_pass"] == 1
    assert data["no_artifact_cells"] == {"baseline": 0, "treatment": 1}
    assert data["conditional_on_artifact"]["n"] == 3


def test_both_paths_list_missing_cells(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [None, False, "timeout"], COMMIT_A)
    treat = arm(tmp_path, "b.json", [True, True, True], COMMIT_B)
    with pytest.raises(EvalBoardError, match="allow.partial"):
        _fold(path_kind, [base], [treat])
    result = _fold(path_kind, [base], [treat], allow_partial=True)
    data = result.to_json()
    assert data["units"] == 2 and data["fixed"] == 2
    assert len(data["unpaired"]) == 1 and "missing" in data["unpaired"][0]
    headline = render_encoder_track_markdown(result).splitlines()
    assert any("unpaired (excluded): 1 (PARTIAL RUN)" in line for line in headline[:6])


def test_both_paths_guard_the_runner_binary(tmp_path, path_kind):
    arm = _arm_of(path_kind)
    base = arm(tmp_path, "a.json", [False] * 3, COMMIT_A)
    other = arm(tmp_path, "b.json", [True] * 3, COMMIT_B, binary="other")
    with pytest.raises(EncoderTrackError, match="different CLI binaries"):
        _fold(path_kind, [base], [other])
    none = arm(tmp_path, "c.json", [True] * 3, COMMIT_B, binary="none")
    with pytest.raises(EncoderTrackError, match="not recorded"):
        _fold(path_kind, [base], [none])
    data = _fold(
        path_kind, [base], [none], allow_unrecorded_runner_binary=True
    ).to_json()
    assert any("not recorded" in item for item in data["unverified_inputs"])


def test_both_paths_give_the_same_statistics(tmp_path):
    outcomes_a = [False, False, False, True, True, False, True]
    outcomes_b = [True, True, True, True, True, False, False]
    results = {}
    for kind, arm in ARM_BUILDERS.items():
        root = tmp_path / kind
        root.mkdir()
        base = arm(root, "a.json", outcomes_a, COMMIT_A)
        treat = arm(root, "b.json", outcomes_b, COMMIT_B)
        results[kind] = _fold(kind, [base], [treat]).to_json()
    keys = (
        "units",
        "both_pass",
        "fixed",
        "broken",
        "both_fail",
        "difference",
        "difference_ci95",
        "mcnemar_exact_p",
        "unit_sign_test",
    )
    for key in keys:
        assert results["local"][key] == results["eval-suite"][key], key


# -- local-only guards ---------------------------------------------------------


def test_local_duplicate_units_are_refused(tmp_path):
    first = _record(1)
    other_identity = _record(1)
    other_identity["unit"]["source_sha256"] = "99" * 32
    path = _write(tmp_path, "a.json", [first, other_identity])
    with pytest.raises(LocalAttemptError, match="two identities"):
        read_local_run(path)
    second = _record(2)
    second["unit"]["case_index"] = 1
    path = _write(tmp_path, "b.json", [first, second])
    with pytest.raises(LocalAttemptError, match="names two units"):
        read_local_run(path)


def test_local_attempt_ordinals_pick_the_last_and_refuse_gaps(tmp_path):
    budget2 = _context(attempt_budget=2)
    base_records = [
        _record(1, outcome=False, attempt=1, context=budget2),
        _record(1, outcome=True, attempt=2, context=budget2),
    ]
    base = _write(tmp_path, "a.json", base_records)
    treat = _write(
        tmp_path,
        "b.json",
        [
            _record(
                1,
                outcome=False,
                run_id="run-b1",
                arm="B",
                commit=COMMIT_B,
                attempt=n,
                context=budget2,
            )
            for n in (1, 2)
        ],
    )
    data = fold_local_encoder_track([base], [treat]).to_json()
    assert data["broken"] == 1  # the last attempt of the baseline passed
    gap = _write(
        tmp_path, "c.json", [_record(1, attempt=2, run_id="run-c", context=budget2)]
    )
    with pytest.raises(LocalAttemptError, match="expected 1"):
        read_local_run(gap)
    twice = _write(
        tmp_path,
        "d.json",
        [_record(1, outcome=False, run_id="run-d", context=budget2)] * 2,
    )
    with pytest.raises(LocalAttemptError, match="expected 2"):
        read_local_run(twice)
    run = read_local_run(base)
    rows = local_attempt_facts(run, _tag)
    assert [r["model_attempt_index"] for r in rows] == [1, 2]
    row = ops_summary_row(rows, suite="s", arm="A")
    assert row["encode_invocations_total"] == 2
    assert row["evidence"] == ["local-unsigned"]


@pytest.mark.parametrize("after", ["infra", False, True, "timeout"])
def test_review_p1_no_attempt_may_follow_a_pass(tmp_path, after):
    budget3 = _context(attempt_budget=3)
    records = [
        _record(1, context=budget3),
        _record(1, attempt=2, outcome=after, context=budget3),
    ]
    with pytest.raises(LocalAttemptError, match="a pass ends the unit"):
        read_local_run(_write(tmp_path, "a.json", records))


def _arm_records(arm, commit, run_id, outcomes_per_unit, budget):
    """Records of units 1..n; each unit's outcomes in invocation order.

    Measured attempts are numbered 1..k; an infra attempt carries the number
    of the measured attempt it was trying to make.
    """
    context = _context(attempt_budget=budget)
    records = []
    for unit, outcomes in enumerate(outcomes_per_unit, start=1):
        measured = 0
        for outcome in outcomes:
            records.append(
                _record(
                    unit,
                    outcome=outcome,
                    run_id=run_id,
                    arm=arm,
                    commit=commit,
                    attempt=measured + 1,
                    context=context,
                )
            )
            if outcome not in ("infra", "note"):
                measured += 1
    return records


def test_review2_p1_infra_uses_no_budget_and_short_units_are_partial(tmp_path):
    # Reproduction: budget 3; baseline refused, refused, ok on every unit;
    # treatment refused then two rate-limit failures. That is no regression.
    base = _write(
        tmp_path,
        "a.json",
        _arm_records("A", COMMIT_A, "a", [[False, False, True]] * 5, budget=3),
    )
    treat = _write(
        tmp_path,
        "b.json",
        _arm_records("B", COMMIT_B, "b", [[False, "infra", "infra"]] * 5, budget=3),
    )
    with pytest.raises(EncoderTrackError, match="partial"):
        fold_local_encoder_track([base], [treat])
    with pytest.raises(EncoderTrackError, match="no measured unit"):
        fold_local_encoder_track([base], [treat], allow_partial=True)
    # Infra retried within the budget: the measured attempts still count.
    retried = _write(
        tmp_path,
        "c.json",
        _arm_records(
            "B", COMMIT_B, "c", [[False, "infra", False, False]] * 5, budget=3
        ),
    )
    data = fold_local_encoder_track([base], [retried]).to_json()
    assert data["broken"] == 5 and data["unpaired"] == []


def test_review2_p1_early_stop_is_partial_not_a_failure(tmp_path):
    base = _write(
        tmp_path,
        "a.json",
        _arm_records(
            "A", COMMIT_A, "a", [[False]] + [[False, False, False]] * 4, budget=3
        ),
    )
    treat = _write(
        tmp_path,
        "b.json",
        _arm_records("B", COMMIT_B, "b", [[False, False, True]] * 5, budget=3),
    )
    with pytest.raises(EncoderTrackError, match="partial"):
        fold_local_encoder_track([base], [treat])
    result = fold_local_encoder_track([base], [treat], allow_partial=True)
    assert result.unpaired == [
        f"rep 1 unit {_unit(1)['citation']} (baseline incomplete)"
    ]
    assert result.to_json()["fixed"] == 4


def test_review2_p2_budget_one_can_retry_an_infra_attempt(tmp_path):
    records = _arm_records("A", COMMIT_A, "a", [["infra", True]], budget=1)
    run = read_local_run(_write(tmp_path, "a.json", records))
    assert [r["attempt"] for r in run.records] == [1, 1]
    treat = _write(
        tmp_path, "b.json", _arm_records("B", COMMIT_B, "b", [[False]], budget=1)
    )
    data = fold_local_encoder_track(
        [_write(tmp_path, "c.json", records)], [treat]
    ).to_json()
    assert data["broken"] == 1


def test_review_p1_cell_is_the_last_non_infra_attempt(tmp_path):
    base = _write(
        tmp_path,
        "a.json",
        _arm_records(
            "A", COMMIT_A, "a", [[False, "infra", False], [True], [True]], budget=2
        ),
    )
    treat = _write(
        tmp_path, "b.json", _arm_records("B", COMMIT_B, "b", [[True]] * 3, budget=2)
    )
    data = fold_local_encoder_track([base], [treat]).to_json()
    assert data["units"] == 3 and data["fixed"] == 1 and data["unpaired"] == []
    only = _write(
        tmp_path,
        "c.json",
        _arm_records("A", COMMIT_A, "c", [["infra"], [True], [True]], budget=2),
    )
    with pytest.raises(EncoderTrackError, match="partial"):
        fold_local_encoder_track([only], [treat])
    data = fold_local_encoder_track([only], [treat], allow_partial=True).to_json()
    assert data["units"] == 2
    assert data["unpaired"] == [f"rep 1 unit {_unit(1)['citation']} (baseline infra)"]


def test_review_p2_note_only_cells_make_a_partial_run(tmp_path):
    base = _write(tmp_path, "a.json", [_record(i) for i in range(1, 6)])
    treat = _write(
        tmp_path,
        "b.json",
        [
            _record(
                i,
                run_id="run-b",
                arm="B",
                commit=COMMIT_B,
                outcome="note" if i > 2 else True,
            )
            for i in range(1, 6)
        ],
    )
    with pytest.raises(EncoderTrackError, match="partial"):
        fold_local_encoder_track([base], [treat])
    result = fold_local_encoder_track([base], [treat], allow_partial=True)
    assert result.to_json()["units"] == 2 and len(result.unpaired) == 3
    assert "unpaired (excluded): 3 (PARTIAL RUN)" in render_encoder_track_markdown(
        result
    )


def test_local_notes_are_not_attempts(tmp_path):
    records = [_record(1, outcome="note"), _record(2)]
    run = read_local_run(_write(tmp_path, "a.json", records))
    rows = local_attempt_facts(run, _tag)
    assert [r["unit"] for r in rows] == [_unit(2)["citation"]]
    assert ops_summary_row(rows, suite="s", arm="A")["encode_invocations_total"] == 1


def test_local_infra_is_excluded_and_listed(tmp_path):
    base = _write(tmp_path, "a.json", [_record(1, outcome="infra"), _record(2)])
    treat = _write(
        tmp_path,
        "b.json",
        [
            _record(i, run_id="run-b", arm="B", commit=COMMIT_B, outcome=False)
            for i in (1, 2)
        ],
    )
    data = fold_local_encoder_track([base], [treat], allow_partial=True).to_json()
    assert data["units"] == 1 and data["broken"] == 1
    assert data["unpaired"] == [f"rep 1 unit {_unit(1)['citation']} (baseline infra)"]
    rows = local_attempt_facts(read_local_run(base), _tag)
    assert rows[0]["stage_infra"] == "fail" and rows[0]["outcome"] == "infra"
    [cell] = slice_rates(rows, (), "gate_pass", min_n=1)
    assert (cell.successes, cell.n) == (1, 1)  # infra is not in the denominator


def test_local_dirty_worktree_and_mixed_encoders_are_refused(tmp_path):
    dirty = _record(1)
    dirty["encoder"]["worktree_clean"] = False
    base = _write(tmp_path, "a.json", [dirty])
    treat = _write(
        tmp_path, "b.json", [_record(1, run_id="b", arm="B", commit=COMMIT_B)]
    )
    with pytest.raises(EncoderTrackError, match="uncommitted"):
        fold_local_encoder_track([base], [treat])
    mixed = _write(
        tmp_path,
        "c.json",
        [_record(1, run_id="c"), _record(2, run_id="c", commit="2" * 40)],
    )
    treat2 = _write(
        tmp_path,
        "d.json",
        [_record(i, run_id="d", arm="B", commit=COMMIT_B) for i in (1, 2)],
    )
    with pytest.raises(EncoderTrackError, match="mixes encoder identities"):
        fold_local_encoder_track([mixed], [treat2])


def test_local_several_runners_need_one_named_runner(tmp_path):
    def run(name, arm, commit, ok):
        return _write(
            tmp_path,
            name,
            [
                _record(
                    i,
                    outcome=ok,
                    run_id=name,
                    arm=arm,
                    commit=commit,
                    runner=r,
                    model=m,
                )
                for i in (1, 2, 3)
                for r, m in (("sol", "gpt-6.1-sol"), ("terra", "gpt-5.6-terra"))
            ],
        )

    base = run("a.json", "A", COMMIT_A, False)
    treat = run("b.json", "B", COMMIT_B, True)
    with pytest.raises(EncoderTrackError, match="name one with runner"):
        fold_local_encoder_track([base], [treat])
    data = fold_local_encoder_track([base], [treat], runner="terra").to_json()
    assert data["runner"]["name"] == "terra" and data["fixed"] == 3


# -- skipped steps, short circuits, check ids on the local facts path ---------


def _facts_of(tmp_path, validation, *, context=None, outcome=False):
    record = _record(1, outcome=outcome, validation=validation, context=context)
    run = read_local_run(_write(tmp_path, "r.json", [record]))
    [row] = local_attempt_facts(run, _tag)
    return row


def test_local_skipped_reviews_are_not_passes(tmp_path):
    row = _facts_of(
        tmp_path,
        _validation(clean=True, reviewer={"status": "skipped", "score": None}),
        context=_context(skip_reviewers=True),
        outcome=True,
    )
    assert row["reviewer"] == "skipped" and row["stage_reviewer"] == "not_measured"
    assert slice_rates([row], (), "reviewer_pass", min_n=1) == []


def test_local_short_circuit_with_an_appended_finding(tmp_path):
    validation = _validation(
        clean=False,
        compile_pass=True,
        ci_issues=[
            {"message": "RuleSpec YAML artifacts are required.", "check": None},
            {
                "message": "Source numeric value 42 appears 1 time(s), but only 0 "
                "named scalar definition(s) with that value were found.",
                "check": None,
            },
        ],
        ungrounded=0,
        missing_source_numeric_occurrence_count=1,
    )
    row = _facts_of(tmp_path, validation)
    assert row["stage_values"] == "fail"
    assert row["stage_source_bound"] == "not_measured"
    assert row["stage_stating_text"] == "not_measured"


def test_local_check_ids_place_findings_but_not_over_not_run_patterns(tmp_path):
    validation = _validation(
        clean=False,
        ci_issues=[
            {"message": "an untyped refusal text", "check": "source-binding/unbound"},
            {
                "message": "RuleSpec tests must be a YAML list of cases.",
                "check": "source-binding/unbound",
            },
        ],
        ungrounded=0,
    )
    row = _facts_of(tmp_path, validation)
    assert row["stage_source_bound"] == "fail"
    assert row["stage_tests"] == "fail"  # the not-run pattern wins
    assert row["unmapped_keys"] == []


def test_local_companion_presence_measures_tests_outside_the_lane(tmp_path):
    validation = _validation(clean=False)
    context = _context(require_complete_source_unit=False)
    row = _facts_of(tmp_path, validation, context=context)
    assert row["stage_tests"] == "pass"  # the companion was recorded present
    absent = _validation(
        clean=False, companion_tests={"present": False, "case_count": None}
    )
    row = _facts_of(tmp_path, absent, context=context)
    assert row["stage_tests"] == "not_measured"


def test_local_scoreless_oracle_cannot_be_recorded_as_a_verdict():
    record = _record(1, context=_context(oracle="policyengine"))
    record["validation"]["oracle"] = {"status": "fail", "score": None}
    with pytest.raises(LocalAttemptError, match="oracle.score"):
        validate_local_attempt(record)


# -- schema and validator ------------------------------------------------------


def test_valid_records_pass_the_validator():
    for outcome in (True, False, "timeout", "error-artifact", "infra", "note"):
        validate_local_attempt(_record(1, outcome=outcome))


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda r: r.update(evidence="signed"), "evidence"),
        (lambda r: r.update(schema="v0"), "schema"),
        (lambda r: r.pop("tokens"), "lacks"),
        (lambda r: r.update(extra=1), "unknown fields"),
        (lambda r: r["unit"].update(source_sha256="XYZ"), "source_sha256"),
        (lambda r: r["encoder"].update(commit="abc"), "encoder.commit"),
        (lambda r: r["runner"].update(cli_version=None), "recorded together"),
        (lambda r: r.update(attempt=4), "attempt_budget"),
        (lambda r: r.update(attempt=0), "attempt"),
        (lambda r: r["exit"].update(status="done"), "exit.status"),
        (lambda r: r["exit"].update(error="x"), "exit.error"),
        (lambda r: r["exit"].update(infra_kind="x"), "infra_kind"),
        (lambda r: r.update(validation=None), "validation"),
        (
            lambda r: r["artifact"].update(rulespec_sha256=None),
            "tests_sha256|validation",
        ),
        (lambda r: r["validation"].update(ci_pass=False), "'ok' needs"),
        (
            lambda r: r["validation"].update(ungrounded_numeric_count=2),
            "ci_pass",
        ),
        (
            lambda r: r["validation"].update(
                compile_issues=[{"message": "x", "check": None}]
            ),
            "compile_issues",
        ),
        (
            lambda r: r["validation"]["reviewer"].update(score=None),
            "reviewer.score",
        ),
        (
            lambda r: r["validation"].update(
                reviewer={"status": "skipped", "score": None}
            ),
            "skip_reviewers",
        ),
        (
            lambda r: r["validation"].update(oracle={"status": "pass", "score": 1.0}),
            "oracle",
        ),
        (
            lambda r: r["validation"]["companion_tests"].update(present=False),
            "tests_sha256",
        ),
        (lambda r: r["context"].update(attempt_budget=0), "attempt_budget"),
        (lambda r: r["tokens"].update(input=-1), "tokens.input"),
        (lambda r: r.update(note="x"), "note"),
    ],
)
def test_validator_refuses_malformed_records(mutate, match):
    record = _record(1)
    mutate(record)
    with pytest.raises(LocalAttemptError, match=match):
        validate_local_attempt(record)


def test_refused_needs_a_refusal_and_note_has_no_attempt():
    record = _record(1, outcome=False)
    record["validation"] = _validation(clean=True)
    with pytest.raises(LocalAttemptError, match="'refused' needs"):
        validate_local_attempt(record)
    note = _record(1, outcome="note")
    note["attempt"] = 1
    with pytest.raises(LocalAttemptError, match="null on a note"):
        validate_local_attempt(note)


def test_json_schema_matches_the_validator_key_sets():
    schema = json.loads(
        resources.files("axiom_encode")
        .joinpath(LOCAL_ATTEMPT_SCHEMA_RESOURCE)
        .read_text(encoding="utf-8")
    )
    defs = schema["$defs"]
    for name, keys in RECORD_OBJECT_KEYS.items():
        if name in ("attempt", "note"):
            [variant] = [v for v in schema["oneOf"] if v["title"] == name]
            assert set(variant["required"]) == keys, name
            assert set(variant["properties"]) == keys, name
            continue
        definition = defs[name] if name in defs else None
        if definition is None:
            definition = defs["validation"]["properties"][name]
        assert set(definition["required"]) == keys, name
        assert definition["additionalProperties"] is False, name
    assert schema["$id"] == LOCAL_ATTEMPT_SCHEMA


def test_a_run_file_is_one_run_of_one_arm(tmp_path):
    mixed = _write(tmp_path, "a.json", [_record(1), _record(2, run_id="other")])
    with pytest.raises(LocalAttemptError, match="mixes runs"):
        read_local_run(mixed)
    arms = _write(tmp_path, "b.json", [_record(1), _record(2, arm="B")])
    with pytest.raises(LocalAttemptError, match="mixes arms"):
        read_local_run(arms)
    bad = _write(tmp_path, "c.json", [_record(1, outcome="timeout") | {"exit": {}}])
    with pytest.raises(LocalAttemptError, match=r"c.json:1"):
        read_local_run(bad)


# -- evidence level: output, report, site run file -----------------------------


def test_local_evidence_is_shown_and_not_published_by_default(tmp_path):
    base = _local_arm(tmp_path, "a.json", [False] * 3, COMMIT_A)
    treat = _local_arm(tmp_path, "b.json", [True] * 3, COMMIT_B)
    result = fold_local_encoder_track([base], [treat])
    assert result.to_json()["evidence"] == "local-unsigned"
    assert (
        "local-unsigned (unsigned local measurement"
        in render_encoder_track_markdown(result)
    )
    with pytest.raises(EncoderTrackError, match="publish_local_unsigned"):
        site_run_record(result, allow_no_suite_manifest=True)
    with pytest.raises(EncoderTrackError, match="suite manifest"):
        site_run_record(result, publish_local_unsigned=True)
    record = site_run_record(
        result, publish_local_unsigned=True, allow_no_suite_manifest=True
    )
    assert record["evidence"] == "local-unsigned"
    assert record["label"].startswith("local run")
    signed = fold_encoder_track(
        [_eval_arm(tmp_path, "c.json", [False] * 3, COMMIT_A)],
        [_eval_arm(tmp_path, "d.json", [True] * 3, COMMIT_B)],
    )
    assert site_run_record(signed)["evidence"] == "signed-eval-suite"


def test_cli_local_track_facts_and_report(tmp_path):
    base = _local_arm(tmp_path, "a.json", [False] * 3, COMMIT_A)
    treat = _local_arm(tmp_path, "b.json", [True] * 3, COMMIT_B)
    out = tmp_path / "track.json"
    site = tmp_path / "site.json"
    code = encodebench_cli.main(
        [
            "encoder-track",
            "--input",
            "local",
            "--no-suite-manifest",
            "--baseline",
            str(base),
            "--treatment",
            str(treat),
            "--json-out",
            str(out),
            "--site-run-out",
            str(site),
        ]
    )
    assert code == 2 and not site.exists()  # refused without the switch
    code = encodebench_cli.main(
        [
            "encoder-track",
            "--input",
            "local",
            "--no-suite-manifest",
            "--baseline",
            str(base),
            "--treatment",
            str(treat),
            "--json-out",
            str(out),
            "--site-run-out",
            str(site),
            "--publish-local-unsigned",
        ]
    )
    assert code == 0
    assert json.loads(out.read_text())["evidence"] == "local-unsigned"
    assert json.loads(site.read_text())["label"].startswith("local run")
    facts = tmp_path / "facts.jsonl"
    assert (
        encodebench_cli.main(
            ["facts", "--local-attempts", str(base), str(treat), "--out", str(facts)]
        )
        == 0
    )
    report = tmp_path / "report.md"
    assert (
        encodebench_cli.main(["report", "--facts", str(facts), "--out", str(report)])
        == 0
    )
    assert "Evidence: local-unsigned" in report.read_text()


# -- review of the local path: exit codes, schema authority, P3 guards ---------


@pytest.mark.parametrize(
    "outcome, code, accepted",
    [
        (True, 0, True),
        (True, 1, False),
        (True, None, False),
        (False, 1, True),  # the local wrapper's refusal
        (False, 2, True),  # the signing supervisor's refusal
        (False, 0, False),
        (False, None, False),
        ("error-artifact", 1, True),
        ("error-artifact", 0, False),
        ("error-artifact", None, True),
        ("timeout", None, True),
        ("timeout", 0, False),
        ("infra", 0, False),
        (True, 2**40, False),
    ],
)
def test_review_p2_exit_code_matches_the_status(outcome, code, accepted):
    record = _record(1, outcome=outcome)
    record["exit"]["code"] = code
    if accepted:
        validate_local_attempt(record)
    else:
        with pytest.raises(LocalAttemptError, match="exit.code"):
            validate_local_attempt(record)


def _schema():
    return json.loads(
        resources.files("axiom_encode")
        .joinpath(LOCAL_ATTEMPT_SCHEMA_RESOURCE)
        .read_text(encoding="utf-8")
    )


def _schema_errors(instance, node=None, root=None, path="$"):
    """Errors of ``instance`` against the record schema (no dependency).

    Implements the draft 2020-12 keywords the schema uses: $ref (local),
    type, const, enum, pattern, minLength, minimum, maximum,
    exclusiveMinimum, required, properties, additionalProperties false,
    items, oneOf, allOf, not, if/then/else.
    """
    import re as _re

    root = root or _schema()
    node = root if node is None else node
    errors: list[str] = []
    if "$ref" in node:
        target = root
        for part in node["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        errors += _schema_errors(instance, target, root, path)
    kinds = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if "type" in node:
        types = node["type"] if isinstance(node["type"], list) else [node["type"]]
        if not any(kinds[t](instance) for t in types):
            return [f"{path}: type"]
    if "const" in node and instance != node["const"]:
        errors.append(f"{path}: const")
    if "enum" in node and instance not in node["enum"]:
        errors.append(f"{path}: enum")
    if isinstance(instance, str):
        if "pattern" in node and not _re.search(node["pattern"], instance):
            errors.append(f"{path}: pattern")
        if len(instance) < node.get("minLength", 0):
            errors.append(f"{path}: minLength")
    if kinds["number"](instance):
        if "minimum" in node and instance < node["minimum"]:
            errors.append(f"{path}: minimum")
        if "maximum" in node and instance > node["maximum"]:
            errors.append(f"{path}: maximum")
        if "exclusiveMinimum" in node and instance <= node["exclusiveMinimum"]:
            errors.append(f"{path}: exclusiveMinimum")
    if isinstance(instance, dict):
        for key in node.get("required", []):
            if key not in instance:
                errors.append(f"{path}: required {key}")
        properties = node.get("properties", {})
        for key, value in instance.items():
            if key in properties:
                errors += _schema_errors(value, properties[key], root, f"{path}.{key}")
            elif node.get("additionalProperties") is False:
                errors.append(f"{path}: additional {key}")
    if isinstance(instance, list) and "items" in node:
        for index, item in enumerate(instance):
            errors += _schema_errors(item, node["items"], root, f"{path}[{index}]")
    if "oneOf" in node:
        valid = [
            b for b in node["oneOf"] if not _schema_errors(instance, b, root, path)
        ]
        if len(valid) != 1:
            errors.append(f"{path}: oneOf ({len(valid)} match)")
    for branch in node.get("allOf", []):
        errors += _schema_errors(instance, branch, root, path)
    if "not" in node and not _schema_errors(instance, node["not"], root, path):
        errors.append(f"{path}: not")
    if "if" in node:
        if not _schema_errors(instance, node["if"], root, path):
            if "then" in node:
                errors += _schema_errors(instance, node["then"], root, path)
        elif "else" in node:
            errors += _schema_errors(instance, node["else"], root, path)
    return errors


SCHEMA_ACCEPTS_VALIDATOR_REFUSES = {
    "ok with an unclean validation": lambda r: r["validation"].update(ci_pass=False),
    "attempt over budget": lambda r: r.update(attempt=5),
    "skipped review without the switch": lambda r: r["validation"].update(
        reviewer={"status": "skipped", "score": None}
    ),
    "reviewer score above 10": lambda r: r["validation"]["reviewer"].update(score=11),
    "padded run id": lambda r: r.update(run_id=" run-a1"),
    "started_at not a time": lambda r: r["timing"].update(started_at="yesterday"),
}


@pytest.mark.parametrize("case", sorted(SCHEMA_ACCEPTS_VALIDATOR_REFUSES))
def test_review_p2_the_validator_is_the_authority(case):
    record = _record(1)
    SCHEMA_ACCEPTS_VALIDATOR_REFUSES[case](record)
    assert not _schema_errors(record)
    with pytest.raises(LocalAttemptError):
        validate_local_attempt(record)


def test_review_p2_schema_states_the_validator_is_the_authority():
    schema = json.loads(
        resources.files("axiom_encode")
        .joinpath(LOCAL_ATTEMPT_SCHEMA_RESOURCE)
        .read_text(encoding="utf-8")
    )
    assert schema["description"].startswith("STRUCTURAL")
    assert "validate_local_attempt" in schema["description"]
    for case in SCHEMA_ACCEPTS_VALIDATOR_REFUSES.values():
        record = _record(1)
        case(record)
        with pytest.raises(LocalAttemptError):
            validate_local_attempt(record)


@pytest.mark.parametrize(
    "citation",
    [" ", " uk/statute/x", "uk/statute/x ", "uk/statute/x  y", "uk/statute/x\ty"],
)
def test_review_p3_whitespace_citations_are_refused(citation):
    record = _record(1)
    record["unit"]["citation"] = citation
    with pytest.raises(LocalAttemptError, match="unit.citation"):
        validate_local_attempt(record)


def test_review_p3_one_source_digest_or_case_name_is_one_unit(tmp_path):
    second = _unit(2)
    second["source_sha256"] = _unit(1)["source_sha256"]
    path = _write(tmp_path, "a.json", [_record(1), _record(2, unit=second)])
    with pytest.raises(LocalAttemptError, match="source digest"):
        read_local_run(path)
    named = _unit(2)
    named["case_name"] = _unit(1)["case_name"]
    path = _write(tmp_path, "b.json", [_record(1), _record(2, unit=named)])
    with pytest.raises(LocalAttemptError, match="case name"):
        read_local_run(path)


def test_review_p3_tests_digest_needs_the_artifact_digest():
    record = _record(1, outcome="timeout")
    record["artifact"]["tests_sha256"] = "dd" * 32
    with pytest.raises(LocalAttemptError, match="tests_sha256"):
        validate_local_attempt(record)


def _manifest_records(tmp_path, manifest_path, positions, arm, commit, run_id):
    from axiom_encode.harness.evals import load_eval_suite_manifest

    manifest = load_eval_suite_manifest(manifest_path)
    digest = __import__("hashlib").sha256(manifest_path.read_bytes()).hexdigest()
    records = []
    for position in positions:
        case = manifest.cases[position - 1]
        unit = _unit(position)
        unit.update(
            citation=case.corpus_citation_path or case.citation,
            case_index=position,
            case_name=case.name,
        )
        record = _record(position, run_id=run_id, arm=arm, commit=commit, unit=unit)
        record["suite"] = {"name": manifest.name, "manifest_sha256": digest}
        records.append(record)
    return _write(tmp_path, f"{run_id}.json", records)


def test_review_p3_suite_manifest_checks_bytes_and_units(tmp_path):
    manifest = Path(__file__).resolve().parents[1] / "benchmarks/encodebench_us_v0.yaml"
    base = _manifest_records(tmp_path, manifest, [1, 2], "A", COMMIT_A, "a")
    treat = _manifest_records(tmp_path, manifest, [1, 2], "B", COMMIT_B, "b")
    with pytest.raises(EncoderTrackError, match="partial"):
        fold_local_encoder_track([base], [treat], suite_manifest=manifest)
    data = fold_local_encoder_track(
        [base], [treat], suite_manifest=manifest, allow_partial=True
    ).to_json()
    assert data["units"] == 2
    assert sum("no record in any run" in u for u in data["unpaired"]) == 147
    other = tmp_path / "other.yaml"
    other.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(EncoderTrackError, match="does not match"):
        fold_local_encoder_track(
            [base], [treat], suite_manifest=other, allow_partial=True
        )
    wrong = _manifest_records(tmp_path, manifest, [1, 2], "A", COMMIT_A, "c")
    rows = [json.loads(line) for line in wrong.read_text().splitlines()]
    rows[1]["unit"]["case_index"] = 3
    rows[1]["unit"]["case_name"] = "renamed"
    wrong.write_text("".join(json.dumps(r) + "\n" for r in rows))
    treat_wrong = _manifest_records(tmp_path, manifest, [1, 2], "B", COMMIT_B, "d")
    rows = [json.loads(line) for line in treat_wrong.read_text().splitlines()]
    rows[1]["unit"]["case_index"] = 3
    rows[1]["unit"]["case_name"] = "renamed"
    treat_wrong.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(EncoderTrackError, match="the manifest says"):
        fold_local_encoder_track(
            [wrong], [treat_wrong], suite_manifest=manifest, allow_partial=True
        )


def test_review_p3_local_rows_are_never_pooled_with_other_evidence(tmp_path):
    base = _local_arm(tmp_path, "a.json", [False] * 3, COMMIT_A)
    queue = tmp_path / "queue.jsonl"
    queue.write_text("")
    code = encodebench_cli.main(
        [
            "facts",
            "--local-attempts",
            str(base),
            "--eval-suite",
            str(_eval_arm(tmp_path, "c.json", [True] * 3, COMMIT_A)),
            "--out",
            str(tmp_path / "f.jsonl"),
        ]
    )
    assert code == 2
    local_rows = local_attempt_facts(read_local_run(base), _tag)
    mixed = local_rows + [{**local_rows[0], "evidence": None, "input": "eval-suite"}]
    with pytest.raises(ValueError, match="never pooled"):
        ops_summary_row(mixed, suite="s", arm="A")
    facts = tmp_path / "mixed.jsonl"
    facts.write_text("".join(json.dumps(r) + "\n" for r in mixed))
    assert (
        encodebench_cli.main(
            ["report", "--facts", str(facts), "--out", str(tmp_path / "r.md")]
        )
        == 2
    )


def test_review_p2_schema_accepts_every_valid_record_and_its_if_then_rules():
    for outcome in (True, False, "timeout", "error-artifact", "infra", "note"):
        assert not _schema_errors(_record(1, outcome=outcome)), outcome
    record = _record(1)
    record["exit"]["code"] = 1
    assert _schema_errors(record)
    record = _record(1, outcome="timeout")
    record["artifact"]["tests_sha256"] = "dd" * 32
    assert _schema_errors(record)


def test_the_schema_evaluator_agrees_with_jsonschema_when_installed():
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(_schema())
    cases = [_record(1, outcome=o) for o in (True, False, "timeout", "infra", "note")]
    for mutate in SCHEMA_ACCEPTS_VALIDATOR_REFUSES.values():
        record = _record(1)
        mutate(record)
        cases.append(record)
    bad = _record(1)
    bad["exit"]["code"] = 1
    cases.append(bad)
    for record in cases:
        assert bool(_schema_errors(record)) == bool(list(validator.iter_errors(record)))


# -- re-review: manifest requirement, oracle refusal, invisible characters ----


def test_review2_p2_the_suite_manifest_is_required_unless_waived(tmp_path):
    base = _local_arm(tmp_path, "a.json", [False] * 3, COMMIT_A)
    treat = _local_arm(tmp_path, "b.json", [True] * 3, COMMIT_B)
    with pytest.raises(EncoderTrackError, match="needs the suite manifest"):
        encodebench_local_ab.fold_local_encoder_track([base], [treat])
    result = encodebench_local_ab.fold_local_encoder_track(
        [base], [treat], allow_no_suite_manifest=True
    )
    assert result.to_json()["suite_manifest_checked"] is False
    headline = render_encoder_track_markdown(result).splitlines()[:6]
    assert any(
        "units NOT checked against a suite manifest" in line for line in headline
    )
    code = encodebench_cli.main(
        [
            "encoder-track",
            "--input",
            "local",
            "--baseline",
            str(base),
            "--treatment",
            str(treat),
        ]
    )
    assert code == 2


def test_review2_p3_a_required_oracle_refusal_is_refused_not_ok(tmp_path):
    oracle = _context(oracle="policyengine")
    refused = _record(
        1, outcome=False, context=oracle, validation=_validation(clean=True)
    )
    refused["validation"]["oracle"] = {"status": "fail", "score": 0.4}
    validate_local_attempt(refused)  # clean compile/CI, oracle did not pass
    run = read_local_run(_write(tmp_path, "a.json", [refused]))
    [row] = local_attempt_facts(run, _tag)
    assert row["gate_pass"] is False and row["outcome"] == "refused"
    ok = _record(1, context=oracle)
    ok["validation"]["oracle"] = {"status": "not_measured", "score": None}
    with pytest.raises(LocalAttemptError, match="'ok' needs"):
        validate_local_attempt(ok)
    ok["validation"]["oracle"] = {"status": "pass", "score": 0.9}
    validate_local_attempt(ok)
    plain = _record(1, outcome=False, validation=_validation(clean=True))
    with pytest.raises(LocalAttemptError, match="'refused' needs"):
        validate_local_attempt(plain)


@pytest.mark.parametrize(
    "citation",
    [
        "uk/statute/ukpga/2007/3/1​",  # zero-width space (Cf)
        "uk/statute/ukpga/2007/3/ 1",  # no-break space (Zs)
        "uk/statute/ukpga/2007/3/1\u0007",  # control (Cc)
        "uk/statute/ukpga/2007/3/‮1",  # right-to-left override (Cf)
        "uk/statute/café/1",  # e + combining acute: not NFC
    ],
)
def test_review2_p3_invisible_or_unnormalized_citations_are_refused(citation):
    record = _record(1)
    record["unit"]["citation"] = citation
    with pytest.raises(LocalAttemptError, match="unit.citation"):
        validate_local_attempt(record)
    run_id = _record(1)
    run_id["run_id"] = "run​-a1"
    with pytest.raises(LocalAttemptError, match="run_id"):
        validate_local_attempt(run_id)


def test_review3_every_us_v0_citation_is_recordable_and_matchable(tmp_path):
    from axiom_encode.harness.evals import load_eval_suite_manifest

    manifest = Path(__file__).resolve().parents[1] / "benchmarks/encodebench_us_v0.yaml"
    cases = load_eval_suite_manifest(manifest).cases
    assert any(" " in (c.corpus_citation_path or "") for c in cases)
    positions = list(range(1, len(cases) + 1))
    base = _manifest_records(tmp_path, manifest, positions, "A", COMMIT_A, "a")
    treat = _manifest_records(tmp_path, manifest, positions, "B", COMMIT_B, "b")
    data = fold_local_encoder_track([base], [treat], suite_manifest=manifest).to_json()
    assert data["units"] == len(cases) == 149
    assert data["unpaired"] == [] and data["suite_manifest_checked"] is True


@pytest.mark.parametrize(
    "message",
    [
        "Nonnegative amount reduction missing floor: `sapn_benefit` subtracts an "
        "income/contribution-style reduction from a maximum amount but does not "
        "floor the result at zero.",
        "Nonnegative amount income base missing floor: `n` uses an income, "
        "earnings, or wages base inside `min(...)` without flooring that base.",
    ],
)
def test_review3_zero_floor_findings_are_located_in_structure(message):
    from axiom_encode.harness.encodebench_stages import stage_for_message

    assert stage_for_message(message) == "structure"


def test_review3_p2_excluding_incomplete_cells_reports_the_worst_case(tmp_path):
    # Reproduction: budget 3. Baseline passes units 1-3 and exhausts 4-5;
    # treatment refuses once and hits infra on units 1, 2, 3 and 5, passes 4.
    a = _arm_records(
        "A",
        COMMIT_A,
        "a",
        [[True], [True], [True], [False] * 3, [False] * 3],
        budget=3,
    )
    b = _arm_records(
        "B",
        COMMIT_B,
        "b",
        [[False, "infra"]] * 3 + [[True]] + [[False, "infra"]],
        budget=3,
    )
    base, treat = _write(tmp_path, "a.json", a), _write(tmp_path, "b.json", b)
    with pytest.raises(EncoderTrackError, match="partial"):
        fold_local_encoder_track([base], [treat])
    result = fold_local_encoder_track([base], [treat], allow_partial=True)
    data = result.to_json()
    assert (data["units"], data["fixed"], data["broken"]) == (1, 1, 0)
    worst = data["worst_case_incomplete_as_fail"]
    assert worst["incomplete_cells"] == 4
    # Had the treatment finished failing: fixed 1 (unit 4), broken 3 (1-3).
    assert (worst["units"], worst["fixed"], worst["broken"]) == (5, 1, 3)
    assert worst["difference"] == pytest.approx(-0.4)
    assert worst["unit_sign_test"]["wins"] == 1
    assert worst["unit_sign_test"]["losses"] == 3
    headline = render_encoder_track_markdown(result).splitlines()[:8]
    assert any("favours the arm that has them" in line for line in headline)
    assert any(line.startswith("- Worst case, incomplete counted") for line in headline)
    # infra and missing cells carry no outcome: no worst case for them.
    only_infra = _arm_records("B", COMMIT_B, "c", [["infra"]] + [[True]] * 4, budget=3)
    data = fold_local_encoder_track(
        [base], [_write(tmp_path, "c.json", only_infra)], allow_partial=True
    ).to_json()
    assert data["worst_case_incomplete_as_fail"] is None
