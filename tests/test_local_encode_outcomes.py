"""How the local encode runner reads a stop of the pre-encode gate.

The gate stops a manual block whose page is too long to show. No model was
called, so the unit must be final, use no attempt, and never look like an
unknown result or an infrastructure error.
"""

import importlib.util
import json
import re
import sqlite3
import sys
import types
from pathlib import Path

import pytest

from axiom_encode.delivery.attempts import NOTE_OUTCOMES
from axiom_encode.harness.encodebench_facts import (
    QUEUE_ATTEMPT_SCHEMA,
    QUEUE_OUTCOME_CLASSES,
    read_queue_records,
)

FOLDER = Path(__file__).resolve().parents[1] / "scripts" / "local_encode_runner"
CITATION = "us-tx/manual/hhs/handbook/a-100/block-2"
REASON = "the other blocks of this unit's page have 91000 characters"
CONSOLE = "  run_id=abc123\n  outcome=pre_encode_blocked final_success=False\n"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location(
        "local_encode_serial", FOLDER / "runner.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name)


def _row(*, status="pre_encode_blocked", check="context_incomplete", enforce=True):
    return {
        "generation_attempt_count": 0,
        "outcome": {
            "status": status,
            "final_success": False,
            "primary_error": f"Pre-encode gate blocked the target: {REASON}",
            "pre_encode_gate": {
                "findings": [{"check": check, "enforce": enforce, "reason": REASON}]
            },
        },
    }


def _classify(runner, tmp_path, db_row, *, exit_code=1, console=CONSOLE):
    return runner.classify(
        timed_out=False,
        interrupted=False,
        exit_code=exit_code,
        console_text=console,
        db_row=db_row,
        issues=None,
        attempt_dir=tmp_path,
        tail="policies/x/block-2.yaml",
    )


def _state(runner, *outcomes, scope=None):
    rows = [{"outcome": item, "invocation_id": "now"} for item in outcomes]
    return runner.unit_state(rows, 2, 3, scope)


def test_a_page_too_long_is_final_and_uses_no_attempt(runner, tmp_path):
    result = _classify(runner, tmp_path, _row())
    assert result["outcome"] == "context_incomplete"
    assert result["outcome_detail"] == REASON
    assert result["infra_kind"] is None
    assert "context_incomplete" not in runner.MODEL_OUTCOMES
    assert "context_incomplete" not in runner.NO_RESULT_OUTCOMES

    state = _state(runner, "context_incomplete")
    assert (state["terminal"], state["result"]) == (True, "context_incomplete")
    assert state["model_attempts"] == state["infra_attempts"] == 0
    # An infrastructure error before the stop changes nothing.
    assert _state(runner, "infra_error", "context_incomplete")["terminal"] is True
    # A retry in a new invocation starts again, for example after a page split.
    assert _state(runner, "context_incomplete", scope="later")["terminal"] is False


def _without(row, key):
    return {name: value for name, value in row.items() if name != key}


@pytest.mark.parametrize(
    "db_row",
    [
        _row(status="standalone_blocked"),
        _row(check="repealed_target"),
        _row(enforce=False),
        {**_row(), "generation_attempt_count": 1},
        {**_row(), "generation_attempt_count": None},
        _without(_row(), "generation_attempt_count"),
        {"generation_attempt_count": 0, "outcome": {"status": "pre_encode_blocked"}},
    ],
)
def test_any_missing_proof_stays_unknown(runner, tmp_path, db_row):
    assert _classify(runner, tmp_path, db_row)["outcome"] == "unknown"


def test_the_stop_is_never_read_from_a_run_that_exits_clean(runner, tmp_path):
    result = _classify(runner, tmp_path, _row(), exit_code=0)
    assert result["outcome"] == "unknown"


def test_the_encoder_prints_the_run_id_that_finds_the_row(runner, tmp_path):
    """Without a run id the runner reads a failed start, which it repeats."""

    db = tmp_path / "encodings.db"
    con = sqlite3.connect(db)
    con.execute(
        "create table encoding_runs (id text, outcome_json text, "
        "iterations_json text, generation_attempt_count integer)"
    )
    con.execute(
        "insert into encoding_runs values ('abc123', ?, '[]', 0)",
        (json.dumps(_row()["outcome"]),),
    )
    con.commit()
    con.close()
    run_id = runner.parse_console(CONSOLE)["run_id"]
    db_row = runner.read_db_row(db, run_id)
    assert _classify(runner, tmp_path, db_row)["outcome"] == "context_incomplete"


def test_the_parallel_runner_moves_no_counter_on_the_stop():
    """The stop is no unknown result and no proof that the login works."""

    text = (FOLDER / "runner_parallel.py").read_text(encoding="utf-8")
    body = text[text.index("def handle_result(") :]
    stop = body.index("if outcome == R.CONTEXT_INCOMPLETE:")
    assert stop < body.index("self.consecutive_infra = 0")
    branch = body[stop : body.index("return None, None", stop)]
    assert "self.log(" in branch
    assert " = " not in branch and "+=" not in branch


def test_every_runner_outcome_is_classified_by_its_readers(runner, tmp_path):
    """The fact table refuses a whole results file for one unknown outcome."""

    outcomes = {
        value
        for name, value in vars(runner).items()
        if name.isupper() and isinstance(value, str) and re.fullmatch(r"[a-z_]+", value)
    }
    # Results of a unit or of a retry; no record has them as its outcome.
    outcomes -= {
        runner.INFRA_GAVE_UP,
        runner.REVIEW_REPLACED,
        runner.REVIEW_NOT_BETTER,
    }
    assert {"clean_candidate", "context_incomplete"} <= outcomes
    assert outcomes <= set(QUEUE_OUTCOME_CLASSES)
    no_call = {*runner.NOTE_OUTCOMES, runner.CONTEXT_INCOMPLETE}
    assert no_call == NOTE_OUTCOMES
    assert no_call == {k for k, v in QUEUE_OUTCOME_CLASSES.items() if v == "note"}

    results = tmp_path / "results.jsonl"
    record = {
        "schema": QUEUE_ATTEMPT_SCHEMA,
        "run_name": "r",
        "citation": CITATION,
        "attempt": 1,
    }
    results.write_text(json.dumps({**record, "outcome": "context_incomplete"}) + "\n")
    notes = []
    assert read_queue_records([results], notes=notes) == []
    assert [note["outcome"] for note in notes] == ["context_incomplete"]


def test_the_serial_runner_moves_no_counter_on_the_stop(runner, tmp_path, monkeypatch):
    """An infrastructure error before and after the stop are two in a row."""

    outcomes = {"a": "infra_error", "b": "context_incomplete", "c": "infra_error"}
    for name, value in {
        "load_worklist": [],
        "select_units": [{"citation_path": unit} for unit in outcomes],
        "main_module_info": {},
        "scan_citing_modules": {},
        "validate_runtime_prefix": ("0", []),
        "forbidden_env_names": [],
        "sha256_file": "0",
    }.items():
        monkeypatch.setattr(runner, name, lambda *_args, _value=value: _value)
    monkeypatch.setattr(runner.signal, "signal", lambda *_args: None)
    done = {}

    class Serial(runner.Runner):
        def __init__(self):
            self.cfg = {
                "worklist": "w",
                "selection": None,
                "policy_repo_path": str(tmp_path),
                "runtime_prefix": "p",
                "include_cited": False,
                "run_name": "r",
                "auth_check_every_units": 0,
                "abort_after_consecutive_infra": 2,
                "gap_seconds": 0,
            }
            self.args = types.SimpleNamespace(only=None, dry_run=False, max_units=0)
            self.root, self.invocation_id = tmp_path, "now"
            self.pins, self.fake, self.interrupted = {}, True, False

        def state_for(self, unit):
            result = done.get(unit, "pending")
            return {
                "terminal": unit in done,
                "result": result,
                "review_feedback": False,
            }

        def run_attempt(self, row):
            done[row["citation_path"]] = outcomes[row["citation_path"]]
            return {
                "outcome": outcomes[row["citation_path"]],
                "outcome_detail": "",
                "infra_kind": "network",
                "attempt": 1,
                "policy_repo_clean_after": True,
            }

        def auth_check(self, _when):
            return {"ok": True, "problems": []}

        def abort(self, reason):
            return reason

    for name in (
        "acquire_lock",
        "other_supervisor_pids",
        "load_rows",
        "preflight",
        "help_preflight",
        "discard_orphans",
        "record_review_note",
        "write_summary",
        "stop_reason",
        "sleep",
        "log",
    ):
        monkeypatch.setattr(Serial, name, lambda *_args, **_kwargs: None)
    assert "2 consecutive infrastructure failures" in str(Serial().run())
    assert list(done) == ["a", "b", "c"]


_DEFERRED_ONLY_MODULE = """format: rulespec/v1
module:
  summary: The amount is set by the State agency.
  deferred_outputs:
    - name: state_amount
      reason: the source names no value
rules: []
"""


def _deferred_only(runner, tmp_path, *, final_success, write=True):
    if write:
        folder = tmp_path / "generated" / "rulespec-us" / "policies" / "x"
        folder.mkdir(parents=True)
        (folder / "block-2.yaml").write_text(_DEFERRED_ONLY_MODULE)
    console = "  run_id=abc123\n  success=True\n  compile=yes ci=yes\n"
    row = {
        "outcome": {
            "status": "standalone_deferred_only",
            "final_success": final_success,
            "primary_error": None,
        }
    }
    return _classify(runner, tmp_path, row, exit_code=0, console=console)


def test_a_deferral_only_encode_is_a_deferred_module(runner, tmp_path):
    """A stored `standalone_deferred_only` result is final, never `unknown`.

    `unknown` uses the unit's attempt; under one attempt per unit a
    deferral-only module would be recorded as an unexplained failure.
    """

    result = _deferred_only(runner, tmp_path, final_success=True)
    assert result["outcome"] == runner.DEFERRED
    assert "standalone_deferred_only" in result["outcome_detail"]
    state = runner.unit_state([{"outcome": result["outcome"]}], 1, 3)
    assert state["terminal"] and state["result"] == runner.DEFERRED


def test_a_deferral_only_status_without_its_module_stays_unknown(runner, tmp_path):
    result = _deferred_only(runner, tmp_path, final_success=True, write=False)
    assert result["outcome"] == runner.UNKNOWN


def test_a_deferral_only_status_without_final_success_stays_unknown(runner, tmp_path):
    result = _deferred_only(runner, tmp_path, final_success=False)
    assert result["outcome"] == runner.UNKNOWN


def test_a_deferral_only_status_on_a_module_with_rules_stays_unknown(runner, tmp_path):
    folder = tmp_path / "generated" / "rulespec-us" / "policies" / "x"
    folder.mkdir(parents=True)
    (folder / "block-2.yaml").write_text(
        _DEFERRED_ONLY_MODULE.replace("rules: []", "rules:\n  - name: a")
    )
    result = _deferred_only(runner, tmp_path, final_success=True, write=False)
    assert result["outcome"] == runner.UNKNOWN


def _non_computational(runner, tmp_path, *, gate=True, write=True):
    if write:
        folder = tmp_path / "generated" / "rulespec-us" / "policies" / "x"
        folder.mkdir(parents=True)
        (folder / "block-2.yaml").write_text("format: rulespec/v1\nrules: []\n")
    row = {
        "outcome": {
            "status": "standalone_non_computational",
            "outcome": "non_computational",
            "final_success": False,
            "standalone_validation_success": gate,
            "primary_error": None,
        }
    }
    console = "  run_id=abc123\n  success=False\n  compile=yes ci=yes\n"
    return _classify(runner, tmp_path, row, exit_code=1, console=console)


def test_a_proven_non_computational_encode_is_final_not_unknown(runner, tmp_path):
    """The encoder exits 1 for it (not a pass) and records no validation finding."""

    result = _non_computational(runner, tmp_path)
    assert result["outcome"] == runner.NON_COMPUTATIONAL
    state = runner.unit_state([{"outcome": result["outcome"]}], 1, 3)
    assert state["terminal"] and state["result"] == runner.NON_COMPUTATIONAL


@pytest.mark.parametrize(("gate", "write"), [(False, True), (True, False)])
def test_a_non_computational_status_without_its_proof_stays_unknown(
    runner, tmp_path, gate, write
):
    result = _non_computational(runner, tmp_path, gate=gate, write=write)
    assert result["outcome"] == runner.UNKNOWN


def test_the_runner_reads_the_encoders_deferral_only_status(runner):
    from axiom_encode.harness.non_computational import (
        DEFERRED_ONLY_STATUS,
        NON_COMPUTATIONAL_STATUS,
    )

    assert runner.DEFERRED_ONLY_STATUSES == (DEFERRED_ONLY_STATUS,)
    assert runner.NON_COMPUTATIONAL_STATUSES == (NON_COMPUTATIONAL_STATUS,)
