"""Replacement review context and binding (slice 4, inactive): known-bad cases refuse."""

from __future__ import annotations

import copy
import hashlib

import pytest

from axiom_encode import reviewed_replacement_review as review
from axiom_encode.generalist_review_record import (
    GeneralistReviewState,
    applied_pair,
    build_generalist_review_record,
    companion_test_manifest_path,
    review_evidence_digests,
)
from axiom_encode.replacement_check import check_replacement
from tests.generalist_review_fixtures import whole_review_coverage
from tests.surrounding_context_fixtures import no_surrounding_context
from tests.test_replacement_check import (  # noqa: F401 - the fixture is used by name
    OLD,
    candidate,
    old_rules,
    raised_rate,
    record,
    repo,
)

BASE = "a" * 40
NEW_TEST = (
    b"- name: within limit\n  period: 2026-01\n  output:\n    within_limit: true\n"
)
OLD_TEST = b"- name: old case\n  period: 2026-01\n  output:\n    within_limit: true\n"
PROMPT_SHA = "b" * 64
GENERATOR = {"backend": "codex", "model": "gpt-test", "evidence_sha256": "d" * 64}


def _review_record(new, new_test, *, path=OLD, **state_overrides):
    evidence = {
        **review_evidence_digests(new, new_test),
        "rulespec_complete": True,
        "test_complete": True,
        "source_complete": True,
        "coverage": whole_review_coverage(new, new_test),
        "explicit_passed": True,
        "reviewer_backend": "codex",
        "reviewer_model": "gpt-test",
    }
    values = {
        "metrics_pass": True,
        "score": 8.5,
        "issue_count": 0,
        "prompt_sha256": PROMPT_SHA,
        "evidence": evidence,
        "required": True,
    }
    values.update(state_overrides)
    return build_generalist_review_record(
        GeneralistReviewState(**values),
        [applied_pair(new, new_test, rulespec_path=path)],
        reviewed_rulespec_path=path,
    )


@pytest.fixture
def case(repo, tmp_path):  # noqa: F811 - pytest fixture injection
    old = (repo / OLD).read_bytes()
    behaviour = record(tmp_path, declared=[("limit_rate", "2026-03-01")])
    new_file = candidate(tmp_path, [raised_rate(), *old_rules()[1:]])
    new = new_file.read_bytes()
    report = check_replacement(repo, OLD, {OLD: new_file}, behaviour)
    assert report["passed"] is True
    import yaml

    behaviour_record = yaml.safe_load(behaviour.read_text())
    inputs = {
        "rulespec_path": OLD,
        "base_commit": BASE,
        "old_rulespec": old,
        "old_companion": OLD_TEST,
        "new_rulespec": new,
        "new_companion": NEW_TEST,
        "check_report": report,
        "behavior_change_record": behaviour_record,
        "generator": GENERATOR,
        "review_record": _review_record(new, NEW_TEST),
    }
    return inputs


def test_a_true_replacement_review_binds_and_is_deterministic(case):
    binding = review.build_binding(**case)
    assert set(binding) == review.BINDING_FIELDS
    assert review.binding_problems(binding, **case) == []
    assert review.build_binding(**case) == binding
    review.require_bound_replacement_review(binding, **case)


def test_the_context_carries_the_whole_old_module_and_the_difference(case):
    context = review.replacement_review_context(
        rulespec_path=OLD,
        old_rulespec=case["old_rulespec"],
        old_companion=case["old_companion"],
        check_report=case["check_report"],
    )
    # A changed rule that another module reads often has no wrong result to show.
    assert (
        "is a blocking finding unless the source text no longer states it.\n"
        "- This last finding blocks also when you cannot give a case (rule A): "
        "name the rule and what changed.\n"
    ) in context
    assert case["old_rulespec"].decode().rstrip("\n") in context
    assert OLD_TEST.decode().rstrip("\n") in context
    assert '"name": "limit_rate"' in context  # the behaviour change
    assert "readers of limit_rate: " in context
    assert review.CONTEXT_SCHEMA in context


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("old_rulespec", b"format: rulespec/v1\n", "old module digest differs"),
        ("old_companion", None, "old companion digest differs"),
        ("new_companion", NEW_TEST + b"# x\n", "new companion digest differs"),
        ("base_commit", "c" * 40, "another base commit"),
    ],
)
def test_each_bound_input_that_changes_refuses(case, key, value, message):
    binding = review.build_binding(**case)
    changed = {**case, key: value}
    issues = review.binding_problems(binding, **changed)
    assert any(message in issue for issue in issues), issues


def test_a_new_module_that_is_not_the_reviewed_one_refuses(case):
    binding = review.build_binding(**case)
    other = case["new_rulespec"] + b"\n# changed after review\n"
    issues = review.binding_problems(binding, **{**case, "new_rulespec": other})
    assert any("new module digest differs" in issue for issue in issues)
    assert any("report was made for other bytes" in issue for issue in issues)
    assert any("did not read the new module" in issue for issue in issues)


def test_a_failed_replacement_check_refuses(repo, tmp_path, case):  # noqa: F811
    new_file = candidate(tmp_path, [raised_rate(), *old_rules()[1:]], name="nd.yaml")
    report = check_replacement(repo, OLD, {OLD: new_file})  # undeclared change
    assert report["passed"] is False
    with pytest.raises(review.ReplacementReviewError, match="did not pass"):
        review.build_binding(
            **{**case, "check_report": report, "behavior_change_record": None}
        )


def test_a_split_report_refuses(case):
    report = copy.deepcopy(case["check_report"])
    report["form"] = "split_or_move"
    with pytest.raises(review.ReplacementReviewError, match="same-path"):
        review.build_binding(**{**case, "check_report": report})


def test_a_swapped_check_report_refuses(case):
    binding = review.build_binding(**case)
    report = copy.deepcopy(case["check_report"])
    report["not_checked"] = [*report["not_checked"], "something"]
    issues = review.binding_problems(binding, **{**case, "check_report": report})
    assert any("another replacement check report" in issue for issue in issues)


@pytest.mark.parametrize("record_value", [None, {"schema": "other"}])
def test_a_dropped_or_swapped_behaviour_record_refuses(case, record_value):
    binding = review.build_binding(**case)
    issues = review.binding_problems(
        binding, **{**case, "behavior_change_record": record_value}
    )
    assert any("another behaviour-change record" in issue for issue in issues)


@pytest.mark.parametrize(
    "overrides",
    [
        {"metrics_pass": False},
        {"score": 5.0},
    ],
)
def test_a_review_that_did_not_pass_refuses(case, overrides):
    failed = _review_record(case["new_rulespec"], NEW_TEST, **overrides)
    with pytest.raises(review.ReplacementReviewError, match="did not pass"):
        review.build_binding(**{**case, "review_record": failed})


def test_a_review_of_another_path_refuses(case):
    other_path = "us-az/policies/des/ece/other.yaml"
    elsewhere = _review_record(case["new_rulespec"], NEW_TEST, path=other_path)
    with pytest.raises(review.ReplacementReviewError, match="did not read the new"):
        review.build_binding(**{**case, "review_record": elsewhere})


def test_a_review_without_the_companion_refuses(case):
    no_test = _review_record(case["new_rulespec"], None)
    with pytest.raises(review.ReplacementReviewError, match="companion"):
        review.build_binding(**{**case, "review_record": no_test})


def test_a_swapped_review_record_refuses(case):
    binding = review.build_binding(**case)
    other = _review_record(case["new_rulespec"], NEW_TEST, score=9.5)
    issues = review.binding_problems(binding, **{**case, "review_record": other})
    assert issues == ["replacement review binding names another review record"]


def test_the_reviewer_saw_another_context_refuses(case):
    binding = review.build_binding(**case)
    binding["context_sha256"] = hashlib.sha256(b"another context").hexdigest()
    issues = review.binding_problems(binding, **case)
    assert issues == ["the reviewer saw another replacement context"]


@pytest.mark.parametrize("mutation", ["extra", "missing", "schema", "pair"])
def test_a_malformed_binding_refuses(case, mutation):
    binding = review.build_binding(**case)
    if mutation == "extra":
        binding["note"] = "x"
    elif mutation == "missing":
        del binding["context_schema"]
    elif mutation == "schema":
        binding["schema"] = "axiom-encode/replacement-review-binding/v0"
    else:
        binding["old"] = {**binding["old"], "extra": None}
    assert review.binding_problems(binding, **case)


def test_a_context_over_the_bound_refuses_and_is_never_cut(case, monkeypatch):
    monkeypatch.setattr(review, "MAX_CONTEXT_CHARS", 200)
    with pytest.raises(review.ReplacementReviewError, match="never cut"):
        review.build_binding(**case)


def test_a_byte_equal_candidate_refuses(case):
    with pytest.raises(review.ReplacementReviewError):
        review.build_binding(**{**case, "new_rulespec": case["old_rulespec"]})


def test_a_candidate_without_a_companion_refuses(case):
    with pytest.raises(review.ReplacementReviewError, match="no companion"):
        review.build_binding(
            **{
                **case,
                "new_companion": None,
                "review_record": _review_record(case["new_rulespec"], None),
            }
        )


def test_old_bytes_that_hold_a_fence_get_a_longer_fence(case):
    old = case["old_rulespec"] + b"# ````` not a fence\n"
    report = copy.deepcopy(case["check_report"])
    report["old"]["sha256"] = hashlib.sha256(old).hexdigest()
    context = review.replacement_review_context(
        rulespec_path=OLD, old_rulespec=old, old_companion=None, check_report=report
    )
    assert "``````yaml" in context
    assert (
        f"Old companion test {companion_test_manifest_path(OLD)}: none on main."
        in context
    )


def test_old_bytes_that_are_not_text_refuse(case):
    old = b"\xff\xfe"
    report = copy.deepcopy(case["check_report"])
    report["old"]["sha256"] = hashlib.sha256(old).hexdigest()
    with pytest.raises(review.ReplacementReviewError, match="UTF-8"):
        review.replacement_review_context(
            rulespec_path=OLD, old_rulespec=old, old_companion=None, check_report=report
        )


@pytest.mark.parametrize("generator", [{}, {**GENERATOR, "evidence_sha256": "e" * 64}])
def test_a_missing_or_swapped_generator_refuses(case, generator):
    binding = review.build_binding(**case)
    issues = review.binding_problems(binding, **{**case, "generator": generator})
    assert any("generator" in issue for issue in issues), issues


# --- No live prompt changes (F6 measured at activation) ---------------------
#
# Slice 4 left the reviewer prompt of every existing mode byte-identical to main
# at its merge base (ec99a2a6b): the new-module promotion review
# (``promote-reviewed-candidate --require-review``) and ``review-record
# create`` without ``--replacement-base``. Question 13 of the generalist
# reviewer (axiom-encode#3203) and question 14 came since, and then the
# counterexample contract (axiom-encode#2888); both digests are of the prompts
# with them. The replacement-mode prompt is measured on EncodeBench at
# activation (decision F6).
#
# A new digest here means that the signing-lane reviewer reads a new prompt:
# measure it before the merge.

PROMOTION_PROMPT_SHA256 = (
    "545cd931d8b330f10d487df1096d88fb35e5f030b17fa8afe229386e7730c69c"
)
CREATE_PROMPT_SHA256 = (
    "6d6de2caf5ad07c11903e14810cc0724623b5b9eba45e2451fd56e3604d89c1d"
)


def _promotion_prompt(tmp_path) -> str:
    from pathlib import Path
    from unittest.mock import patch

    from axiom_encode import cli
    from tests.test_candidate_review_record import COMPANION, PASS, RULE, RULE_PATH

    prompts: list[str] = []

    def reviewer(prompt, **_kwargs):
        prompts.append(prompt)
        return (PASS, 0)

    relative = Path(RULE_PATH)
    with patch(
        "axiom_encode.harness.validator_pipeline.run_claude_code",
        side_effect=reviewer,
    ):
        cli._promotion_generalist_review_record(
            source_text="Source text.\n",
            cwd=tmp_path,
            applied={relative: RULE, cli._rulespec_test_path(relative): COMPANION},
            rulespec_relative=relative,
        )
    assert len(prompts) == 1
    return prompts[0]


def _create_prompt(tmp_path, monkeypatch) -> str:
    import tests.test_review_record_calls as calls

    prompts: list[str] = []

    def capturing(output):
        def reviewer(prompt, **_kwargs):
            prompts.append(prompt)
            return (output, 0)

        return reviewer

    monkeypatch.setattr(calls, "scripted", capturing)
    monkeypatch.setattr(calls, "stub_surrounding_context", no_surrounding_context)
    promotion = calls._Promotion(tmp_path / "p")
    code = calls.run_create(
        tmp_path,
        promotion.repo,
        tmp_path / "record.json",
        output=calls.reply(),
        source_text="Source text.\n",
    )
    assert code == 0 and len(prompts) == 1
    return prompts[0]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_new_module_promotion_prompt_is_pinned(tmp_path):
    assert _sha(_promotion_prompt(tmp_path)) == PROMOTION_PROMPT_SHA256


def test_the_review_record_create_prompt_is_pinned(tmp_path, monkeypatch):
    assert _sha(_create_prompt(tmp_path, monkeypatch)) == CREATE_PROMPT_SHA256


def test_replacement_text_leaking_into_the_new_module_path_is_caught(
    tmp_path, monkeypatch
):
    # The digests see a context: the same paths with any advisory text fail.
    from axiom_encode.harness import evals

    real = evals.generalist_review_source

    def leaking(source_text, *, advisory_context="", **kwargs):
        return real(
            source_text, advisory_context=advisory_context + "old module", **kwargs
        )

    monkeypatch.setattr(evals, "generalist_review_source", leaking)
    (tmp_path / "a").mkdir()
    assert _sha(_promotion_prompt(tmp_path / "a")) != PROMOTION_PROMPT_SHA256
    (tmp_path / "b").mkdir()
    assert _sha(_create_prompt(tmp_path / "b", monkeypatch)) != CREATE_PROMPT_SHA256
