"""How the local encode runner reads a stop of the pre-encode gate.

The gate stops a manual block whose page is too long to show. No model was
called, so the unit must be final, use no attempt, and never look like an
unknown result or an infrastructure error.
"""

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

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
