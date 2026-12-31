"""Scripted monthly payment repairs keep the earlier named cases."""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import evals
from tests import test_cli as cli_fixtures
from tests.test_generate_from_repair_candidate import _answer, _encode
from tests.test_repair_overlay_failure_is_retryable import (
    _bind_corpus,
    _make_workspace,
    _metrics,
)

PAYMENT = "- {name: monthly_payment, kind: parameter}\n"
MODULE = "format: rulespec/v1\nmodule:\n  summary: Monthly payments\nrules:\n" + PAYMENT
DUPLICATE = MODULE + PAYMENT
SHORT = "- name: again\n  period: 2026-01\n- name: short\n  period: 2026-02\n"
ALL = "- {name: cancel}\n" + SHORT + "- {name: not paid}\n"


def _retry(tmp_path, *, module=DUPLICATE, cases=ALL, answer=SHORT):
    args = cli_fixtures.TestCmdEncode()._make_args(
        tmp_path,
        citation="us/statute/26/1/j/2",
        model=None,
        backend="openai",
        sync=False,
        escalation_enabled=True,
    )
    code, prompts, staged = _encode(
        args,
        [_answer(module, cases), _answer(MODULE, answer), _answer(MODULE, "[]\n")],
        [("Invalid monthly payment",)],
    )
    assert code == 0
    return prompts, staged


def test_repair_keeps_all_four_cases_in_order(tmp_path):
    _, staged = _retry(tmp_path)
    checked = [yaml.safe_load(tests) for _, tests in staged]
    assert [len(cases) for cases in checked] == [4, 4, 4]
    assert checked == [yaml.safe_load(ALL)] * 3


def test_repair_logs_the_cases_it_puts_back(tmp_path, capsys):
    _retry(tmp_path)
    assert "  repair_candidate_companion_kept:cancel,not paid" in (
        capsys.readouterr().out.splitlines()
    )


def test_repair_replaces_again_once(tmp_path):
    changed = SHORT.replace("2026-01", "2026-03")
    _, staged = _retry(tmp_path, answer=changed)
    for _, tests in staged[1:]:
        assert yaml.safe_load(tests) == yaml.safe_load(ALL.replace(SHORT, changed))


def test_repair_removes_only_cancel(tmp_path):
    _, staged = _retry(
        tmp_path, answer="- {name: cancel, repair_remove: true}\n" + SHORT
    )
    for _, tests in staged[1:]:
        assert yaml.safe_load(tests) == yaml.safe_load(SHORT + "- {name: not paid}\n")


def test_repair_requires_another_try_after_a_passing_answer(tmp_path):
    prompts, staged = _retry(tmp_path)
    assert len(staged) == 3
    assert "Retained repair candidate is unusable" in prompts[2]


def _attempt(tmp_path, candidate, answer=SHORT, *, original=None):
    workspace = _make_workspace(tmp_path / "out" / "workspace")
    policy = tmp_path / "policy"
    policy.mkdir()
    rules = tmp_path / "rules"
    rules.mkdir()
    findings = tmp_path / "findings.txt"
    findings.write_text("Correct the monthly payment.\n")
    response = evals.EvalPromptResponse(text=_answer(MODULE, answer), duration_ms=1)
    with (
        patch.object(evals, "prepare_eval_workspace", return_value=workspace),
        patch.object(evals, "_run_prompt_eval", return_value=response),
        patch.object(evals, "_hydrate_eval_root"),
        patch.object(
            evals,
            "_evaluate_generated_artifact_with_repairs",
            return_value=_metrics(passed=True),
        ),
    ):
        result = evals.run_model_eval(
            citations=["us-ca/regulation/mpp/63-503"],
            runner_specs=["codex:gpt-5.5"],
            output_root=tmp_path / "out",
            policy_path=policy,
            runtime_axiom_rules_path=rules,
            corpus_release=_bind_corpus(tmp_path),
            mode="cold",
            include_tests=True,
            target_relative_output=Path("regulations/2.yaml"),
            validation_retry_candidate=candidate,
            generate_from_candidate=original,
            review_findings_paths=[findings] if original else [],
        )[0]
    output = Path(result.output_file)
    return result, output.read_text(), output.with_suffix(".test.yaml").read_text()


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (
            SHORT + "- name: again\n",
            "generated companion tests contains duplicate name `again`",
        ),
        ("cases: []\n", "repair overlay cannot change companion test container"),
    ],
)
def test_refused_cases_restore_the_retry_base(tmp_path, capsys, answer, reason):
    candidate = evals.ValidationRetryCandidate(DUPLICATE, ALL)
    result, module, cases = _attempt(tmp_path, candidate, answer)
    assert not result.success
    assert reason in capsys.readouterr().out
    assert (module, cases) == (DUPLICATE, ALL)
    following = tmp_path / "next"
    _, _, kept = _attempt(following, evals.ValidationRetryCandidate(module, cases))
    assert yaml.safe_load(kept) == yaml.safe_load(ALL)


def test_unreadable_module_keeps_readable_cases(tmp_path):
    candidate = evals.ValidationRetryCandidate("rules: [\n", ALL)
    result, module, cases = _attempt(tmp_path, candidate)
    assert not result.success
    assert module == MODULE
    assert yaml.safe_load(cases) == yaml.safe_load(ALL)


@pytest.mark.parametrize("tests", ["cases: [\n", None])
def test_without_readable_cases_the_answer_stands_alone(tmp_path, tests):
    candidate = evals.ValidationRetryCandidate("rules: [\n", tests)
    result, module, cases = _attempt(tmp_path, candidate)
    assert not result.success
    assert (module, cases) == (MODULE, SHORT)


def test_generation_from_an_unusable_candidate_restores_the_original(tmp_path):
    candidate = evals.ValidationRetryCandidate(DUPLICATE, ALL)
    original = evals.ValidationRetryCandidate(MODULE, ALL)
    result, module, cases = _attempt(tmp_path, candidate, original=original)
    assert not result.success
    assert (module, cases) == (MODULE, ALL)


def _instruction(module, cases):
    prompt = evals._format_validation_retry_candidate(
        evals.ValidationRetryCandidate(module, cases), target_file_name="2.yaml"
    )
    return prompt.split("source and release-bound corpus evidence in this prompt.\n")[
        1
    ].split("\n\n=== BEGIN")[0]


def test_usable_base_allows_partial_repairs():
    assert _instruction(MODULE, ALL) == (
        "- Return syntactically complete RuleSpec and companion test YAML, but "
        "you may omit unchanged named units, named inputs, named rules, imports, deferred "
        "outputs, `module.interpretations` entries, and named companion cases. "
        "The encoder overlays those omitted items from the hash-bound candidate "
        "before validation. "
        "A retained `module.proof_validation.required: true` is restored when "
        "omitted and cannot be disabled by the repair. Re-emit "
        "the complete item only when changing or replacing it. To remove an "
        "obsolete named unit, input, rule, or companion case from this rejected "
        "candidate, emit an exact YAML item containing only "
        "`name: <existing name>` and `repair_remove: true`; input removal is "
        "accepted only after no repaired rule or companion case references "
        "it as an input. A same-named derived or parameter rule is not an "
        "input reference, but companion `#input.<name>` assignments must "
        "still be replaced with factual inputs. "
        "To remove an interpretation, emit an item containing only "
        "`id: <existing id>` and `repair_remove: true`. To rename one, emit it "
        "under the new id and remove the old id. When you change a rule, check "
        "each interpretation whose `affects` names it, and re-emit or remove an "
        "entry that the rule no longer follows. The encoder cannot restore an "
        "entry whose `id` is missing, not text or shared by different entries: "
        "re-emit each such entry, complete and with its own id, or remove it by "
        "its id; otherwise the repair is refused. A marker for a shared id "
        "removes every entry that has it. "
        "To remove an obsolete deferred output, emit an exact YAML item "
        "containing only `output: <existing output>` and "
        "`repair_remove: true`. Other deferred-output records may contain "
        "only `output`, `reason`, `blocked_by`, and `source_values`. "
        "Source completeness still applies after removal. "
        "The encoder removes accepted markers before validation. Never emit "
        "prose or patch syntax."
    )


def test_unusable_module_requires_a_complete_module():
    assert _instruction(DUPLICATE, ALL) == (
        "- Return the complete RuleSpec because the earlier module cannot be used "
        "for repair: preserved rules contains duplicate name `monthly_payment`. "
        "You may omit unchanged named companion cases. Return each changed "
        "case in full. To remove a case, emit only `name: <existing name>` "
        "and `repair_remove: true`."
    )


def test_unreadable_companion_requires_both_files_in_full():
    assert _instruction(DUPLICATE, "cases: [\n") == (
        "- Return the complete RuleSpec because the earlier module cannot be used "
        "for repair: preserved rules contains duplicate name `monthly_payment`. "
        "Return the complete companion test file. Omit nothing."
    )
