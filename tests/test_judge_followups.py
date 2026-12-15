"""Exercise judge prompts, failed calls, and grid cell output without a provider."""

import argparse
import json
from types import SimpleNamespace

import pytest

from axiom_encode.judges import (
    Disposition,
    JudgeCall,
    JudgeError,
    TokenCounts,
    Verdict,
    cli_commands,
    disposition,
    grid_adequacy,
)
from axiom_encode.run_log import iter_events


class FakeClient:
    provision_chars = 1000
    generator_model = "generator"

    def __init__(self, payload=None, *, error=None):
        self.result = JudgeCall(
            payload=payload,
            model="judge",
            escalated=False,
            tokens=TokenCounts(12, 4),
            error=error,
            request_shape="plain",
        )

    def call(self, **kwargs):
        return self.result


@pytest.fixture
def claim():
    return Disposition(
        "d",
        "rounding",
        residual=42,
        records=[{"engine_value": 100, "oracle_value": 142} for _ in range(3)],
    )


def test_disposition_prompt_specifies_boolean(claim):
    prompt = disposition.build_prompt(claim, disposition.check_arithmetic(claim))
    assert "consistent must be true or false" in prompt


def test_grid_prompt_specifies_list_of_objects():
    prompt = grid_adequacy.build_prompt("provision", [], suite_name=None)
    assert "gaps must be a list of objects" in prompt


def test_disposition_failed_call_keeps_error(claim):
    error = JudgeError("refusal", "request refused")
    event = disposition.run(claim, client=FakeClient(error=error))
    assert event.verdict == Verdict.ERROR
    assert event.judge_error == error
    assert "request_shape" not in event.extra
    assert event.extra["arithmetic"] == disposition.check_arithmetic(claim)


def test_grid_failed_call_keeps_error():
    error = JudgeError("server_error", "service unavailable")
    event = grid_adequacy.run("provision", [], client=FakeClient(error=error))
    assert event.verdict == Verdict.ERROR
    assert event.judge_error == error
    assert "request_shape" not in event.extra
    assert grid_adequacy.gaps_to_cells(event) == []


@pytest.fixture
def grid_args(tmp_path, monkeypatch):
    source = SimpleNamespace(
        body="provision", to_attestation=lambda: {"source": "test"}
    )
    monkeypatch.setattr(cli_commands, "_load_bound_source", lambda args, path: source)
    suite = tmp_path / "cases.json"
    suite.write_text('[{"agi": 1000}]', encoding="utf-8")
    return argparse.Namespace(
        corpus_citation_path="us/statute/26/32",
        suite_file=suite,
        suite_name="eitc",
        emit_cells=True,
        json=False,
        run_id="grid",
        log_dir=tmp_path / "logs",
    )


@pytest.mark.parametrize(
    "client, error",
    [
        (
            FakeClient(error=JudgeError("server_error", "service unavailable")),
            JudgeError("server_error", "service unavailable"),
        ),
        (
            FakeClient({"confidence": 0.7, "gaps": [None]}),
            JudgeError("schema_error", "gaps must be a list of objects"),
        ),
    ],
    ids=["failed-call", "malformed-answer"],
)
def test_emit_cells_reports_and_logs_errors(
    grid_args, monkeypatch, capsys, client, error
):
    monkeypatch.setattr(grid_adequacy, "JudgeClient", lambda: client)
    assert cli_commands.cmd_judge_grid(grid_args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == f"judge_error: {error.type}: {error.message}\n"
    (event,) = iter_events(grid_args.log_dir / "grid.jsonl")
    assert event.attrs["judge_error"] == error.to_dict()
    assert event.attrs["source_attestation"] == {"source": "test"}


@pytest.mark.parametrize("regions", [[], ["lower edge", "upper edge"]])
def test_emit_cells_logs_valid_event_and_prints_cells(
    grid_args, monkeypatch, capsys, regions
):
    gaps = [{"region": region, "explanation": "untested"} for region in regions]
    client = FakeClient({"confidence": 0.9, "gaps": gaps})
    monkeypatch.setattr(grid_adequacy, "JudgeClient", lambda: client)
    assert cli_commands.cmd_judge_grid(grid_args) == 0
    captured = capsys.readouterr()
    cells = [
        {"region": r, "boundary": None, "clause_ref": None, "suggested_case": {}}
        for r in regions
    ]
    assert captured.out == "".join(json.dumps(cell) + "\n" for cell in cells)
    assert captured.err == ""
    (event,) = iter_events(grid_args.log_dir / "grid.jsonl")
    assert event.attrs["cells"] == cells
    assert event.attrs["verdict"] == ("flag" if regions else "pass")
