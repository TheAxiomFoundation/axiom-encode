"""`encode --apply` retired as a landing path (owner decision 2026-12-09)."""

import pytest

from axiom_encode import encode_apply_checks
from axiom_encode.encode_apply_checks import (
    apply_landing_path_refusal,
    apply_test_rewrite_refusals,
)

MISMATCH = (
    "statutes/26/3402/k.yaml: ci: Test case `auto_output_x` output "
    "`us:statutes/26/3402/k#x` expected Money 10, got Money 12."
)
JUDGMENT_MISMATCH = (
    "statutes/26/3402/k.yaml: ci: Test case case_1 output "
    "`us:statutes/26/3402/k#y` expected not_holds, got holds."
)
WRONG_TYPE = (
    "statutes/26/151.yaml: ci: Test case `zero` execution failed: type "
    "mismatch: right side of comparison is not numeric"
)


def test_the_switch_defaults_to_retired_and_names_the_kept_lane():
    assert encode_apply_checks.APPLY_LANDING_PATH_RETIRED is True
    assert encode_apply_checks.APPLY_HOSTED_SIGNING_LANE_KEPT is True


@pytest.mark.parametrize(
    ("apply", "require_review", "trusted_runtime", "refused"),
    [
        (True, False, False, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, False, False, False),
        (False, False, True, False),
    ],
)
def test_landing_refusal_truth_table(apply, require_review, trusted_runtime, refused):
    refusal = apply_landing_path_refusal(
        apply=apply, require_review=require_review, trusted_runtime=trusted_runtime
    )
    assert (refusal is not None) is refused
    if refused:
        assert refusal.startswith("[apply:landing-path-retired] ")


def test_turning_the_switch_off_restores_the_local_apply(monkeypatch):
    monkeypatch.setattr(encode_apply_checks, "APPLY_LANDING_PATH_RETIRED", False)
    assert (
        apply_landing_path_refusal(
            apply=True, require_review=False, trusted_runtime=False
        )
        is None
    )


def test_retiring_the_hosted_lane_too_refuses_it(monkeypatch):
    monkeypatch.setattr(encode_apply_checks, "APPLY_HOSTED_SIGNING_LANE_KEPT", False)
    refusal = apply_landing_path_refusal(
        apply=True, require_review=False, trusted_runtime=True
    )
    assert refusal is not None and refusal.startswith("[apply:landing-path-retired]")


@pytest.mark.parametrize("issue", [MISMATCH, JUDGMENT_MISMATCH])
def test_an_engine_output_mismatch_is_a_typed_refusal_with_a_hint(issue):
    refusals = apply_test_rewrite_refusals([issue, "other issue"], module_path="m.yaml")
    assert len(refusals) == 1
    assert refusals[0].check == "apply:test-expectation/engine-mismatch"
    assert issue in refusals[0]
    assert "Hint:" in refusals[0]
    assert "(1 mismatch(es))" in refusals[0]


def test_a_wrong_typed_input_is_a_typed_refusal_with_a_hint():
    refusals = apply_test_rewrite_refusals([WRONG_TYPE], module_path="m.yaml")
    assert [refusal.check for refusal in refusals] == ["apply:test-input/wrong-type"]
    assert WRONG_TYPE in refusals[0]
    assert "type default" in refusals[0]


def test_both_kinds_are_reported_and_other_issues_add_nothing():
    refusals = apply_test_rewrite_refusals(
        [MISMATCH, WRONG_TYPE, JUDGMENT_MISMATCH], module_path="m.yaml"
    )
    assert [refusal.check for refusal in refusals] == [
        "apply:test-expectation/engine-mismatch",
        "apply:test-input/wrong-type",
    ]
    assert "(2 mismatch(es))" in refusals[0]
    assert (
        apply_test_rewrite_refusals(
            ["Unused import `x`", "proof excerpt not found"], module_path="m.yaml"
        )
        == []
    )


def test_a_typed_refusal_is_not_relabelled_twice():
    first = apply_test_rewrite_refusals([WRONG_TYPE], module_path="m.yaml")
    again = apply_test_rewrite_refusals([*first, WRONG_TYPE], module_path="m.yaml")
    assert len([r for r in again if r.check == "apply:test-input/wrong-type"]) == 1


REMOVED = (
    "_try_repair_generated_wrong_typed_test_inputs_for_apply",
    "_try_repair_generated_imported_output_test_mismatches_for_apply",
    "_try_repair_generated_auto_output_test_mismatches_for_apply",
    "_try_repair_generated_conditional_vacuity_tests_for_apply",
    "_repair_imported_output_test_mismatches",
    "_repair_auto_output_test_mismatches",
    "_repair_conditional_vacuity_test_mismatches",
    "_wrong_typed_test_input_replacement",
    "_parse_generated_test_output_mismatch",
)


@pytest.mark.parametrize("name", REMOVED)
def test_the_engine_output_overwrites_are_gone(name):
    from axiom_encode import cli

    assert not hasattr(cli, name)


@pytest.mark.parametrize(
    ("marker", "expected"), [(None, False), ("1", True), ("0", False), ("", False)]
)
def test_the_protected_runtime_is_the_exact_marker_value(monkeypatch, marker, expected):
    from axiom_encode import cli
    from axiom_encode.runtime_attestation import TRUSTED_RUNTIME_ENV

    # The suite runs every apply test as the kept lane (conftest); undo that
    # here to test the real function.
    monkeypatch.undo()
    monkeypatch.delenv(TRUSTED_RUNTIME_ENV, raising=False)
    if marker is not None:
        monkeypatch.setenv(TRUSTED_RUNTIME_ENV, marker)
    assert cli._encode_apply_in_protected_signing_runtime() is expected


@pytest.mark.parametrize(
    "issue",
    [
        "ci: Test case `x` execution failed: type mismatch: left side is Text",
        "ci: Test case `x` input `a` is not numeric",
        "ci: Test case `x` input `a` must be a boolean",
        "ci: Test case `x` input `a`: expected money",
    ],
)
def test_each_wrong_type_message_is_recognised(issue):
    [refusal] = apply_test_rewrite_refusals([issue], module_path="m.yaml")
    assert refusal.check == "apply:test-input/wrong-type"
    assert refusal.found == issue


def test_the_refusals_carry_the_issue_and_the_module():
    [mismatch, wrong] = apply_test_rewrite_refusals(
        [MISMATCH, WRONG_TYPE], module_path="statutes/26/3402/k.yaml"
    )
    assert mismatch.found == MISMATCH
    assert wrong.found == WRONG_TYPE
    assert mismatch.subject.module == "statutes/26/3402/k.yaml"
    assert wrong.subject.module == "statutes/26/3402/k.yaml"
