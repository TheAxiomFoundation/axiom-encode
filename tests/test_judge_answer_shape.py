"""Check the answers that determine grid and disposition verdicts."""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from axiom_encode.judges import (
    Disposition,
    Finding,
    JudgeCall,
    JudgeError,
    JudgeEvent,
    JudgeStage,
    TokenCounts,
    Verdict,
    disposition,
    grid_adequacy,
)

_GAP = {
    "region": "35% band",
    "boundary": "phase-out start",
    "clause_ref": "26 USC 32(b)(2)",
    "suggested_case": {"agi": 20000},
    "explanation": "no case in band",
}


class FakeClient:
    provision_chars = 1000
    generator_model = "generator"

    def __init__(self, payload, *, escalation_error=None):
        self.result = JudgeCall(
            payload={"confidence": 0.7, **payload},
            model="judge",
            tokens=TokenCounts(12, 4),
            escalated=escalation_error is None,
            request_shape="plain",
            escalation_error=escalation_error,
        )

    def call(self, **kwargs) -> JudgeCall:
        return self.result


@pytest.fixture
def expected_call():
    """Hold the clock fixed to compare every field of a valid event."""
    with patch("axiom_encode.judges.run_log.datetime") as clock:
        clock.now.return_value = datetime(2026, 1, 1, tzinfo=UTC)
        yield {
            "confidence": 0.7,
            "model": "judge",
            "generator_model": "generator",
            "escalated": True,
            "tokens": TokenCounts(12, 4),
            "run_id": "run",
            "created_at": "2026-01-01T00:00:00+00:00",
        }


def _grid(gaps, *, escalation_error=None):
    return grid_adequacy.run(
        "provision",
        [{"agi": 1000}],
        suite_name="eitc",
        run_id="run",
        client=FakeClient({"gaps": gaps}, escalation_error=escalation_error),
    )


def _claim(residual=42.0):
    return Disposition(
        "d",
        "rounding",
        residual=residual,
        variable="credit",
        records=[{"engine_value": 100, "oracle_value": 142} for _ in range(3)],
    )


def _referee(claim, consistent, *, escalation_error=None):
    return disposition.run(
        claim,
        run_id="run",
        client=FakeClient(
            {"consistent": consistent, "explanation": "rounding cannot explain it"},
            escalation_error=escalation_error,
        ),
    )


def _assert_schema_error(event, stage, subject, message):
    assert event.stage == stage
    assert event.verdict == Verdict.ERROR
    assert event.advisory
    assert event.confidence is None
    assert event.judge_error == JudgeError("schema_error", message)
    assert event.findings == [Finding(subject, subject, "judge_error", message)]
    assert event.model == "judge"
    assert event.generator_model == "generator"
    assert event.tokens == TokenCounts(12, 4)
    assert event.escalated
    assert event.run_id == "run"
    assert event.subject_ref == subject
    assert event.extra["request_shape"] == "plain"


@pytest.mark.parametrize(
    "gaps",
    [
        [None],
        ["35% band"],
        "35% band",
        {},
        {"region": "r"},
        [_GAP, None],
        None,
        7,
        True,
    ],
)
def test_malformed_gaps_produce_no_cells(gaps):
    event = _grid(gaps)
    _assert_schema_error(
        event, JudgeStage.GRID_ADEQUACY, "eitc", "gaps must be a list of objects"
    )
    assert grid_adequacy.gaps_to_cells(event) == []


@pytest.mark.parametrize("consistent", ["false", "true", 1, 2.0, ["no"], 0, None, []])
@pytest.mark.parametrize("residual", [42.0, 43.0], ids=["matches", "mismatch"])
def test_malformed_consistency_keeps_arithmetic(consistent, residual):
    claim = _claim(residual)
    event = _referee(claim, consistent)
    _assert_schema_error(
        event, JudgeStage.DISPOSITION, "d", "consistent must be a boolean"
    )
    assert event.extra["arithmetic"] == disposition.check_arithmetic(claim)
    assert "claim_consistent" not in event.extra


def test_schema_errors_keep_failed_escalation():
    error = JudgeError("server_error", "escalation failed")
    grid = _grid([None], escalation_error=error)
    referee = _referee(_claim(), "false", escalation_error=error)
    for event in (grid, referee):
        assert event.verdict == Verdict.ERROR
        assert not event.escalated
        assert event.extra["request_shape"] == "plain"
        assert event.extra["escalation_error"] == error.to_dict()


@pytest.mark.parametrize(
    "gaps, verdict, findings, cells",
    [
        ([], Verdict.PASS, [], []),
        (
            [_GAP],
            Verdict.FLAG,
            [
                Finding(
                    "26 USC 32(b)(2)",
                    "eitc",
                    "untested_region",
                    "35% band [phase-out start]: no case in band",
                )
            ],
            [
                {
                    "region": "35% band",
                    "boundary": "phase-out start",
                    "clause_ref": "26 USC 32(b)(2)",
                    "suggested_case": {"agi": 20000},
                }
            ],
        ),
    ],
)
def test_valid_grid_event(gaps, verdict, findings, cells, expected_call):
    event = _grid(gaps)
    assert event == JudgeEvent(
        stage=JudgeStage.GRID_ADEQUACY,
        verdict=verdict,
        findings=findings,
        subject_ref="eitc",
        extra={"cells": cells, "request_shape": "plain"},
        **expected_call,
    )
    assert grid_adequacy.gaps_to_cells(event) == cells


@pytest.mark.parametrize(
    "consistent, verdict, findings",
    [
        (True, Verdict.PASS, []),
        (
            False,
            Verdict.FLAG,
            [
                Finding(
                    "credit",
                    "d",
                    "claim_mismatch",
                    "claim not consistent with the arithmetic: rounding cannot explain it",
                )
            ],
        ),
    ],
)
def test_valid_disposition_event(consistent, verdict, findings, expected_call):
    event = _referee(_claim(), consistent)
    arithmetic = {
        "records": [
            {
                "record_id": None,
                "engine_value": 100,
                "oracle_value": 142,
                "observed_residual": 42.0,
                "claimed_residual": 42.0,
                "matches": True,
            }
            for _ in range(3)
        ],
        "n_records": 3,
        "reproduced": 3,
        "tolerance": 0.01,
        "min_records": 3,
        "arithmetic_ok": True,
    }
    assert event == JudgeEvent(
        stage=JudgeStage.DISPOSITION,
        verdict=verdict,
        findings=findings,
        subject_ref="d",
        extra={
            "arithmetic": arithmetic,
            "claim_consistent": consistent,
            "request_shape": "plain",
        },
        **expected_call,
    )
