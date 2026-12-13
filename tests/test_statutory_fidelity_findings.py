"""Check findings returned by the statutory-fidelity referee."""

import pytest

from axiom_encode.judges import (
    Finding,
    JudgeCall,
    JudgeError,
    TokenCounts,
    Verdict,
    statutory_fidelity,
)

_FINDING = {
    "clause_ref": "a",
    "rule_path": "amount",
    "kind": "amount_mismatch",
    "explanation": "Amounts differ",
}


class FakeClient:
    provision_chars = 1000
    generator_model = "generator"

    def __init__(self, result: JudgeCall):
        self.result = result

    def call(self, **kwargs) -> JudgeCall:
        return self.result


def _run(findings, *, verdict="pass", escalated=False, escalation_error=None):
    call = JudgeCall(
        payload={"verdict": verdict, "confidence": 0.9, "findings": findings},
        model="judge",
        tokens=TokenCounts(12, 4),
        escalated=escalated,
        request_shape="plain",
        escalation_error=escalation_error,
    )
    return statutory_fidelity.run(
        "provision",
        "artifact",
        citation="citation",
        rule_path="rule",
        run_id="run",
        client=FakeClient(call),
    )


@pytest.mark.parametrize(
    "findings",
    [
        pytest.param([None], id="null-member"),
        None,
        "one finding",
        1,
        {"kind": "amount_mismatch"},
        {},
        "",
        ["one finding"],
        [_FINDING, None],
    ],
)
def test_malformed_findings_require_review(findings):
    event = _run(findings, escalated=True)

    assert event.verdict == Verdict.ERROR
    assert event.advisory
    assert event.judge_error is not None
    assert event.judge_error.type == "schema_error"
    assert "findings" in event.judge_error.message
    assert [finding.kind for finding in event.findings] == ["judge_error"]
    assert statutory_fidelity.needs_review_label(event) == "needs-review"
    assert event.model == "judge"
    assert event.generator_model == "generator"
    assert event.tokens == TokenCounts(12, 4)
    assert event.run_id == "run"
    assert event.subject_ref == "citation"
    assert event.escalated
    assert event.extra["request_shape"] == "plain"


def test_malformed_flag_preserves_failed_escalation():
    error = JudgeError(type="server_error", message="Escalation failed")
    event = _run([False, _FINDING], verdict="flag", escalation_error=error)

    assert event.verdict == Verdict.ERROR
    assert event.judge_error is not None
    assert "flag" in event.judge_error.message
    assert event.extra["escalation_error"] == error.to_dict()
    assert statutory_fidelity.needs_review_label(event) == "needs-review"


def test_unrecognized_verdict_is_reported_before_malformed_findings():
    event = _run(None, verdict="maybe")

    assert event.judge_error is not None
    assert event.judge_error.type == "unrecognized_verdict"


def test_empty_findings_allow_pass():
    event = _run([])

    assert event.verdict == Verdict.PASS
    assert event.findings == []
    assert statutory_fidelity.needs_review_label(event) is None


@pytest.mark.parametrize("verdict", ["pass", "flag"])
def test_populated_findings_flag_and_keep_field_coercions(verdict):
    event = _run([_FINDING, {"clause_ref": 2, "kind": "unknown"}], verdict=verdict)

    assert event.verdict == Verdict.FLAG
    assert event.advisory
    assert event.findings == [
        Finding(**_FINDING),
        Finding(
            clause_ref="2", rule_path="rule", kind="untraceable_branch", explanation=""
        ),
    ]
    assert statutory_fidelity.needs_review_label(event) == "needs-review"
