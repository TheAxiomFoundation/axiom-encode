from __future__ import annotations

import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

NZ = "nz/statute/act/public/2025/0101/section/17"
US = "us/regulation/26/1/17"


def _analyze(source: str, citation: str = NZ, *, principal: bool = False):
    rules = []
    if principal:
        rules.append(
            {
                "name": "permit_is_valid",
                "kind": "derived",
                "dtype": "Boolean",
                "source": citation,
                "versions": [{"effective_from": "2025-01-01", "formula": "True"}],
            }
        )
    return sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
        source,
        corpus_citation_path=citation,
        test_cases=[
            {
                "name": "One case",
                "period": "2025-01-01",
                "input": {},
                "output": {"permit_is_valid": True},
            }
        ]
        if principal
        else None,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )


def test_nz_examples_stop_at_the_next_label_or_end_of_unit():
    source = (
        "1\nThe authority must pay $41.\n"
        "Example\nThe claimant receives $61.\n"
        "2\nThe authority must pay $43.\n"
        "Example 1—A worked award\n4 | The sample award is $73.\n"
        "Note: This example uses a provisional cap of $89."
    )
    assert set(_analyze(source).source_numeric_occurrence_values) & {
        41,
        43,
        61,
        73,
        89,
    } == {41, 43}
    assert {41, 43, 61, 73, 89} <= set(
        _analyze(source, US).source_numeric_occurrence_values
    )


def test_nz_examples_keep_obligations_when_the_end_is_ambiguous():
    prefix = "1\nThe authority must pay $41.\nExample\nThe claimant receives $61.\n"
    for ambiguous in (
        "3",
        "2\ndollars per day.\n",
        "(a)",
        "（2）",
        "2.",
        "2 The next provision applies.",
        "2 | The next payment is $71.",
        "abca",
        "Note: This example used a cap of $89.",
        "a\n$99 must be paid.",
    ):
        source = f"{prefix}{ambiguous}\nThe authority must pay $73."
        assert {41, 61, 73} <= set(_analyze(source).source_numeric_occurrence_values)
    definite = f"{prefix}2\nThe authority must pay $73."
    assert 61 not in _analyze(definite).source_numeric_occurrence_values
    unfinished_list = (
        "The following entries apply:\nExample\nThe authority must pay $73."
    )
    assert 73 in _analyze(unfinished_list).source_numeric_occurrence_values
    for predicate in ("means", "includes"):
        definition = f"Example\n{predicate} a permit that costs $71."
        assert 71 in _analyze(definition).source_numeric_occurrence_values


def test_nz_examples_do_not_require_formula_outputs():
    operative = "The award is calculated by multiplying the base by 30%."
    worked = "The sample award is calculated by multiplying the base by 45%."
    source = f"{operative}\nExample\n{worked}"

    def formula_issues(text: str, citation: str):
        return [
            issue
            for issue in _analyze(text, citation).issues
            if getattr(issue, "check", None)
            == sc.CHECK_FORMULA_BRANCH_WITHOUT_OUTPUT.id
        ]

    assert [issue.evidence for issue in formula_issues(source, NZ)] == [operative]
    assert any(worked in issue.evidence for issue in formula_issues(source, US))
    assert any(
        worked in issue.evidence
        for issue in formula_issues(source.replace("Example\n", "Example 1.\n"), US)
    )


def test_nz_examples_do_not_require_boundary_or_paired_cases():
    operative = "The permit is invalid if the balance is less than $41."
    worked = "The sample permit is invalid if the balance is less than $73."
    source = f"{operative}\nExample\n{worked}"

    def finding(citation: str, check: str):
        return next(
            issue
            for issue in _analyze(source, citation, principal=True).issues
            if getattr(issue, "check", None) == check
        )

    for check in (
        sc.CHECK_TESTS_BOUNDARY_UNEXERCISED.id,
        sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id,
    ):
        nz_issue = str(finding(NZ, check))
        assert "41" in nz_issue
        assert "73" not in nz_issue
        assert "73" in str(finding(US, check))


@settings(max_examples=20, deadline=None)
@example(before=301, after=302, worked=401, line_break="\n")
@given(
    before=st.integers(min_value=101, max_value=899),
    after=st.integers(min_value=101, max_value=899),
    worked=st.integers(min_value=101, max_value=899),
    line_break=st.sampled_from(["\n", "\r\n"]),
)
def test_nz_example_exclusion_keeps_every_operative_numeric_occurrence(
    before: int, after: int, worked: int, line_break: str
):
    baseline = (
        f"1\nThe authority must pay ${before}.\n2\nThe claimant must pay ${after}."
    )
    prefix, suffix = baseline.split("\n2\n")
    source = f"{prefix}\nExample\nThe trial award is ${worked}.\n2\n{suffix}"
    baseline_values = _analyze(
        baseline.replace("\n", line_break)
    ).source_numeric_occurrence_values
    actual_values = _analyze(
        source.replace("\n", line_break)
    ).source_numeric_occurrence_values
    assert actual_values.count(before) == baseline_values.count(before)
    assert actual_values.count(after) == baseline_values.count(after)
    assert actual_values.count(worked) == baseline_values.count(worked)
