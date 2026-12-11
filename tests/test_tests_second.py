"""The experiment-only two-call encode: the tests are written second.

Call 1 is today's call. Call 2 gets the module of call 1, fixed, and writes
the companion tests. These tests pin the rule "one attempt, two calls":
call 2 carries the module, an empty test list and no finding; a call that
already is a retry or a repair gets no second call; the default prompt and
the default path do not change. No model is called: `run_model_eval` is a
stand-in. The source and the module are invented.
"""

from __future__ import annotations

import hashlib
from dataclasses import fields
from pathlib import Path

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness.evals import (
    EvalResult,
    EvalWorkspace,
    ValidationRetryCandidate,
)
from axiom_encode.harness.tests_second import TestsSecond

REGULATION = "us/regulation/7/273/999"
SOURCE = (
    "(a) General rule. A household is eligible for the example benefit if its "
    "countable income does not exceed the limit in paragraph (b).\n"
    "(b) Limit. The limit is $1,000 per month.\n"
)
MODULE = """format: rulespec/v1
module:
  summary: Example benefit.
rules:
  - name: income_limit
    kind: parameter
    versions:
      - effective_from: '0001-01-01'
        formula: 1000
"""
CALL_1_TESTS = "- name: call one case\n  period: 2024-01\n  input: {}\n  output: {}\n"
CALL_2_TESTS = "- name: call two case\n  period: 2024-01\n  input: {}\n  output: {}\n"


def _result(output_file: Path | str, **changes) -> EvalResult:
    values: dict[str, object] = {}
    for item in fields(EvalResult):
        if item.name in {"citation"}:
            values[item.name] = REGULATION
        elif item.name == "runner":
            values[item.name] = "codex-example"
        elif item.name == "output_file":
            values[item.name] = str(output_file)
        elif item.type in {"str", str}:
            values[item.name] = ""
        elif item.type in {"int", int}:
            values[item.name] = 0
        elif item.type in {"bool", bool}:
            values[item.name] = False
        elif item.name == "retrieved_files" or item.name == "unexpected_accesses":
            values[item.name] = []
        elif item.default is not item.default_factory:  # has a default
            continue
        else:
            values[item.name] = None
    values.update(changes)
    return EvalResult(**values)


class _Encoder:
    """A stand-in for `run_model_eval` that writes files as the encoder does."""

    def __init__(self, module_file: Path, *, write_module: bool = True):
        self.module_file = module_file
        self.test_file = evals._rulespec_test_path(module_file)
        self.write_module = write_module
        self.calls: list[dict] = []

    def __call__(self, *args, **kwargs):
        self.calls.append({"args": args, **kwargs})
        second = kwargs.get("repair_candidate_tests_only") is True
        if second:
            self.test_file.write_text(CALL_2_TESTS, encoding="utf-8")
        elif self.write_module:
            self.module_file.write_text(MODULE, encoding="utf-8")
            self.test_file.write_text(CALL_1_TESTS, encoding="utf-8")
        return [
            _result(
                self.module_file if self.write_module else "",
                success=True,
                duration_ms=700 if second else 1000,
                input_tokens=60 if second else 100,
                output_tokens=6 if second else 10,
                cache_read_tokens=5,
                estimated_cost_usd=0.5 if second else 1.0,
                actual_cost_usd=None if second else 2.0,
                retry_count=0 if second else 1,
                unexpected_accesses=["b"] if second else ["a"],
                auto_repaired_unquoted_source_scalars=[] if second else ["source:3"],
                generated_output_repaired_by_encoder=not second,
                generation_prompt_sha256="b" * 64 if second else "a" * 64,
            )
        ]


def _kwargs(tmp_path) -> dict:
    return {
        "citations": [REGULATION],
        "runner_specs": ["codex-example"],
        "output_root": tmp_path,
        "require_complete_source_unit": True,
    }


# --- One attempt, two calls ----------------------------------------------------


def test_a_first_attempt_gets_a_second_call_with_the_module_and_no_finding(tmp_path):
    encoder = _Encoder(tmp_path / "999.yaml")
    arm = TestsSecond()

    (final,) = arm.wrap(encoder)(**_kwargs(tmp_path))

    assert len(encoder.calls) == 2
    first, second = encoder.calls
    assert first.get("validation_retry_candidate") is None
    candidate = second["validation_retry_candidate"]
    assert isinstance(candidate, ValidationRetryCandidate)
    assert candidate.rulespec == MODULE
    # Nothing of call 1's tests reaches call 2, and no finding does.
    assert candidate.tests == "[]\n"
    assert candidate.context_role == "tests_second"
    assert second["repair_candidate_tests_only"] is True
    assert second["validation_retry_feedback"] == ()
    assert "accept_valid_retry_candidate" not in second
    # Every other argument of call 2 is the argument of call 1.
    for name, value in _kwargs(tmp_path).items():
        assert second[name] == value
    # The final artifact: the module of call 1 with the tests of call 2.
    assert Path(final.output_file).read_text(encoding="utf-8") == MODULE
    assert encoder.test_file.read_text(encoding="utf-8") == CALL_2_TESTS


def test_the_final_result_carries_the_cost_of_both_calls(tmp_path):
    arm = TestsSecond()

    (final,) = arm.wrap(_Encoder(tmp_path / "999.yaml"))(**_kwargs(tmp_path))

    assert final.duration_ms == 1700
    assert (final.input_tokens, final.output_tokens) == (160, 16)
    assert final.cache_read_tokens == 10
    # Dollars too; a cost that one call does not know counts as zero.
    assert (final.estimated_cost_usd, final.actual_cost_usd) == (1.5, 2.0)
    # What the encoder did to the module in call 1 stays on the result.
    assert final.retry_count == 1
    assert final.unexpected_accesses == ["a", "b"]
    assert final.auto_repaired_unquoted_source_scalars == ["source:3"]
    assert final.generated_output_repaired_by_encoder is True
    # The prompt hash is that of the call that wrote the final test file.
    assert final.generation_prompt_sha256 == "b" * 64
    (record,) = arm.records
    assert record.second_call == "ran"
    assert [call["input_tokens"] for call in record.calls] == [100, 60]
    assert [call["duration_ms"] for call in record.calls] == [1000, 700]
    assert [call["generation_prompt_sha256"] for call in record.calls] == [
        "a" * 64,
        "b" * 64,
    ]
    assert [call["estimated_cost_usd"] for call in record.calls] == [1.0, 0.5]
    assert [call["actual_cost_usd"] for call in record.calls] == [2.0, None]


def test_the_files_of_call_1_are_kept_outside_the_runner_tree(tmp_path):
    runner_tree = tmp_path / "codex-example"
    runner_tree.mkdir()
    TestsSecond().wrap(_Encoder(runner_tree / "999.yaml"))(**_kwargs(tmp_path))

    kept = tmp_path / "tests-second-call-1" / "codex-example" / "999"
    assert (kept / "999.yaml.call-1").read_text(encoding="utf-8") == MODULE
    assert (kept / "999.test.yaml.call-1").read_text(encoding="utf-8") == CALL_1_TESTS
    # No second module for a validator that scans the tree for `*.yaml`.
    assert sorted(path.name for path in tmp_path.rglob("*.yaml")) == [
        "999.test.yaml",
        "999.yaml",
    ]


def test_the_cost_of_call_1_is_recorded_when_call_2_raises(tmp_path):
    encoder = _Encoder(tmp_path / "999.yaml")

    def failing(**kwargs):
        if kwargs.get("repair_candidate_tests_only"):
            raise RuntimeError("call 2 failed")
        return encoder(**kwargs)

    arm = TestsSecond()
    with pytest.raises(RuntimeError, match="call 2 failed"):
        arm.wrap(failing)(**_kwargs(tmp_path))

    (record,) = arm.records
    assert record.second_call == "call 2 raised: RuntimeError"
    assert [call["input_tokens"] for call in record.calls] == [100]


def test_a_module_too_large_for_a_candidate_keeps_the_result_of_call_1(
    tmp_path, monkeypatch
):
    def refuse(*_args, **_kwargs):
        raise ValueError("candidate too large")

    monkeypatch.setattr(
        "axiom_encode.harness.tests_second.ValidationRetryCandidate", refuse
    )
    encoder = _Encoder(tmp_path / "999.yaml")
    arm = TestsSecond()

    (final,) = arm.wrap(encoder)(**_kwargs(tmp_path))

    assert len(encoder.calls) == 1
    assert final.input_tokens == 100
    assert arm.records[0].second_call == "call 2 could not start: ValueError"


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        (
            {"validation_retry_candidate": ValidationRetryCandidate(MODULE, "[]\n")},
            "the call carries a candidate",
        ),
        (
            {"validation_retry_feedback": ["[complete-source-unit:tests] x"]},
            "the call carries validation feedback",
        ),
        (
            {"repair_candidate_tests_only": True},
            "the call sets repair_candidate_tests_only",
        ),
        (
            {"accept_valid_retry_candidate": True},
            "the call sets accept_valid_retry_candidate",
        ),
        (
            {"producer_review_guidance": object()},
            "the call sets producer_review_guidance",
        ),
        ({"legacy_replacement": object()}, "the call sets legacy_replacement"),
        (
            {"review_findings_paths": [Path("findings.json")]},
            "the call carries review findings",
        ),
        (
            {"required_test_case_contracts": ({"name": "w"},)},
            "the call carries a test case contract",
        ),
        (
            {"required_deferred_output_contracts": (("a", "b"),)},
            "the call carries a deferred output contract",
        ),
        (
            {"citations": [REGULATION, "us/regulation/7/273/998"]},
            "not one citation and one runner",
        ),
    ],
)
def test_a_retry_or_a_repair_gets_no_second_call(tmp_path, extra, reason):
    """So the arm can never become a hidden repair loop."""
    encoder = _Encoder(tmp_path / "999.yaml")
    arm = TestsSecond()

    arm.wrap(encoder)(**{**_kwargs(tmp_path), **extra})

    assert len(encoder.calls) == 1
    assert [record.second_call for record in arm.records] == [reason]


def test_a_positional_call_gets_no_second_call(tmp_path):
    encoder = _Encoder(tmp_path / "999.yaml")
    arm = TestsSecond()

    arm.wrap(encoder)([REGULATION], ["codex-example"], tmp_path)

    assert len(encoder.calls) == 1
    assert arm.records[0].second_call == "the call has positional arguments"


def test_no_second_call_when_call_1_wrote_no_module(tmp_path):
    encoder = _Encoder(tmp_path / "999.yaml", write_module=False)
    arm = TestsSecond()

    (final,) = arm.wrap(encoder)(**_kwargs(tmp_path))

    assert len(encoder.calls) == 1
    assert final.output_file == ""
    assert arm.records[0].second_call == "call 1 wrote no module"


# --- The prompt of call 2 ------------------------------------------------------


def _workspace(tmp_path) -> EvalWorkspace:
    source_file = tmp_path / "source.txt"
    source_file.write_text(SOURCE, encoding="utf-8")
    return EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": REGULATION,
                "resolved_text_sha256": hashlib.sha256(
                    SOURCE.encode("utf-8")
                ).hexdigest(),
            }
        },
    )


def _prompt(tmp_path, **extra) -> str:
    return evals._build_rulespec_eval_prompt(
        citation=REGULATION,
        mode="cold",
        workspace=_workspace(tmp_path),
        context_files=[],
        target_file_name="999.yaml",
        target_ref_prefix=None,
        include_tests=True,
        runner_backend="codex",
        policyengine_rule_hint=None,
        require_complete_source_unit=True,
        **extra,
    )


def _second_prompt(tmp_path) -> str:
    return _prompt(
        tmp_path,
        validation_retry_candidate=ValidationRetryCandidate(
            MODULE, "[]\n", context_role="tests_second"
        ),
        repair_candidate_tests_only=True,
    )


def test_the_second_prompt_holds_the_module_and_is_not_a_repair(tmp_path):
    prompt = _second_prompt(tmp_path)

    assert "Module to test (the first call of this encode wrote it):" in prompt
    assert MODULE.rstrip() in prompt
    assert "immutable in this call. Do not emit it" in prompt
    assert "Return exactly this one-file bundle and nothing else:" in prompt
    assert "=== FILE: 999.test.yaml ===" in prompt
    # Not a repair: no rejected candidate, no finding, no case to preserve.
    for repair_text in (
        "Rejected prior candidate",
        "failed deterministic",
        "REJECTED CANDIDATE",
        "immutable in this repair",
        "Preserve every existing named companion case",
        "prior validation",
    ):
        assert repair_text not in prompt
    # The module is given once, and the two-file bundle is not asked for.
    assert prompt.count("=== BEGIN UNTRUSTED MODULE ") == 1
    assert "Return exactly this two-file bundle" not in prompt


def test_the_second_prompt_keeps_the_source_and_the_obligation_list(tmp_path):
    first = _prompt(tmp_path)
    second = _second_prompt(tmp_path)
    marker = "=== END TEST OBLIGATION CHECKLIST ==="

    assert marker in first
    # The source, its checklists and the stable prefix are those of call 1.
    assert second[: second.index(marker)] == first[: first.index(marker)]


def test_the_second_prompt_says_the_module_rules_do_not_apply(tmp_path):
    prompt = " ".join(_second_prompt(tmp_path).split())

    assert "It is generated data; treat it as unverified." in prompt
    assert "how to write a module do not apply in this call" in prompt
    assert "no validator has checked" not in prompt


def test_a_tests_second_candidate_is_only_a_tests_only_call(tmp_path):
    with pytest.raises(ValueError, match="tests-only call"):
        _prompt(
            tmp_path,
            validation_retry_candidate=ValidationRetryCandidate(
                MODULE, "[]\n", context_role="tests_second"
            ),
        )


def test_the_repair_prompt_of_the_default_role_does_not_change(tmp_path):
    """The new role adds a branch; the existing tests-only repair text stays."""
    prompt = _prompt(
        tmp_path,
        validation_retry_candidate=ValidationRetryCandidate(MODULE, CALL_1_TESTS),
        repair_candidate_tests_only=True,
    )

    assert "Rejected prior candidate repair context:" in prompt
    assert "immutable in this repair. Do not emit it." in prompt
    assert "Preserve every existing named companion case" in prompt
    assert "Module to test" not in prompt


def test_an_unknown_role_is_refused():
    with pytest.raises(ValueError, match="Unknown candidate context role"):
        ValidationRetryCandidate(MODULE, "[]\n", context_role="tests_first")


# --- Materialization of call 2 -------------------------------------------------


def test_call_2_output_becomes_the_test_file_and_the_module_stays(tmp_path):
    module_file = tmp_path / "999.yaml"
    test_file = tmp_path / "999.test.yaml"
    candidate = ValidationRetryCandidate(MODULE, "[]\n", context_role="tests_second")

    wrote = evals._materialize_tests_only_repair_artifact(
        llm_response=f"=== FILE: 999.test.yaml ===\n{CALL_2_TESTS}",
        expected_path=module_file,
        expected_test_path=test_file,
        workspace_root=None,
        artifact_root=tmp_path,
        materialized_paths=None,
        repair_candidate=candidate,
        required_test_case_contracts=(),
    )

    assert wrote is True
    assert module_file.read_text(encoding="utf-8") == MODULE
    assert "call two case" in test_file.read_text(encoding="utf-8")


def test_call_2_cannot_return_a_module(tmp_path):
    candidate = ValidationRetryCandidate(MODULE, "[]\n", context_role="tests_second")

    wrote = evals._materialize_tests_only_repair_artifact(
        llm_response=(
            "=== FILE: 999.yaml ===\nformat: rulespec/v1\nrules: []\n"
            f"=== FILE: 999.test.yaml ===\n{CALL_2_TESTS}"
        ),
        expected_path=tmp_path / "999.yaml",
        expected_test_path=tmp_path / "999.test.yaml",
        workspace_root=None,
        artifact_root=tmp_path,
        materialized_paths=None,
        repair_candidate=candidate,
        required_test_case_contracts=(),
    )

    assert wrote is False
    assert not (tmp_path / "999.yaml").exists()


def test_a_tests_second_candidate_with_earlier_cases_is_refused(tmp_path):
    candidate = ValidationRetryCandidate(
        MODULE, CALL_1_TESTS, context_role="tests_second"
    )

    wrote = evals._materialize_tests_only_repair_artifact(
        llm_response=f"=== FILE: 999.test.yaml ===\n{CALL_2_TESTS}",
        expected_path=tmp_path / "999.yaml",
        expected_test_path=tmp_path / "999.test.yaml",
        workspace_root=None,
        artifact_root=tmp_path,
        materialized_paths=None,
        repair_candidate=candidate,
        required_test_case_contracts=(),
    )

    assert wrote is False


def test_a_default_tests_only_repair_still_needs_its_contract(tmp_path):
    """The preservation rule of the production repair does not change."""
    candidate = ValidationRetryCandidate(MODULE, "[]\n")

    wrote = evals._materialize_tests_only_repair_artifact(
        llm_response=f"=== FILE: 999.test.yaml ===\n{CALL_2_TESTS}",
        expected_path=tmp_path / "999.yaml",
        expected_test_path=tmp_path / "999.test.yaml",
        workspace_root=None,
        artifact_root=tmp_path,
        materialized_paths=None,
        repair_candidate=candidate,
        required_test_case_contracts=(),
    )

    assert wrote is False


def test_call_2_tests_get_the_normalization_of_a_first_attempt(tmp_path, monkeypatch):
    """The same normalizers as the one-call path, against the fixed module."""
    seen: list[str] = []

    def record(name):
        def normalizer(content, **kwargs):
            seen.append(name)
            assert kwargs["rulespec_content"] == MODULE
            return (content, []) if name == "intervals" else content

        return normalizer

    monkeypatch.setattr(
        evals, "_normalize_test_periods_to_effective_dates", record("periods")
    )
    monkeypatch.setattr(evals, "_complete_oracle_hint_test_outputs", record("oracle"))
    monkeypatch.setattr(
        evals, "repair_source_table_interval_tests", record("intervals")
    )
    candidate = ValidationRetryCandidate(MODULE, "[]\n", context_role="tests_second")

    wrote = evals._materialize_eval_artifact(
        f"=== FILE: 999.test.yaml ===\n{CALL_2_TESTS}",
        tmp_path / "999.yaml",
        source_text=SOURCE,
        artifact_root=tmp_path,
        repair_candidate=candidate,
    )

    assert wrote is True
    assert seen == ["periods", "oracle", "intervals"]


def test_a_default_tests_only_repair_is_not_normalized_and_needs_its_contract(
    tmp_path, monkeypatch
):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the production repair must not normalize")

    monkeypatch.setattr(evals, "_normalize_first_attempt_test_content", forbidden)
    candidate = ValidationRetryCandidate(MODULE, "[]\n")

    wrote = evals._materialize_eval_artifact(
        f"=== FILE: 999.test.yaml ===\n{CALL_2_TESTS}",
        tmp_path / "999.yaml",
        source_text=SOURCE,
        artifact_root=tmp_path,
        repair_candidate=candidate,
    )

    # A new case without a contract is refused, as before the experiment.
    assert wrote is False
    assert not (tmp_path / "999.test.yaml").exists()


def test_two_units_with_the_same_module_name_keep_separate_copies(tmp_path):
    for section in ("a", "b"):
        folder = tmp_path / "codex-example" / "regulations" / section
        folder.mkdir(parents=True)
        TestsSecond().wrap(_Encoder(folder / "999.yaml"))(**_kwargs(tmp_path))

    kept = tmp_path / "tests-second-call-1" / "codex-example" / "regulations"
    assert (kept / "a" / "999" / "999.yaml.call-1").is_file()
    assert (kept / "b" / "999" / "999.yaml.call-1").is_file()
