"""All modules and the Lantern Act in these tests are fictional."""

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as pipeline

CHECK = "complete-source-unit:deferral/status-with-rules"
STATUSES = ("deferred", "entity_not_supported")
SOURCE = "Under the Lantern Act, FNS determines each State agency's payment error rate."
RULE = {"name": "lantern_payment_error_rate", "kind": "derived", "entity": "Household"}


def _issues(module, rules):
    content = yaml.safe_dump(
        {"format": "rulespec/v1", "module": module, "rules": rules}
    )
    return sc.analyze_complete_source_unit(
        content,
        SOURCE,
        corpus_citation_path="us/statute/999/123",
        test_cases=[],
        extract_numeric_occurrences=lambda text: [],
        extract_named_scalars=pipeline.extract_named_scalar_occurrences,
        numeric_value_is_grounded=pipeline.numeric_value_is_grounded,
    ).issues


@pytest.mark.parametrize("status", [*STATUSES, "  DeFeRRed ", " ENTITY_NOT_SUPPORTED "])
@pytest.mark.parametrize("count", [1, 4])
@pytest.mark.parametrize(
    "outputs",
    [
        {},
        {"deferred_outputs": None},
        {"deferred_outputs": []},
        {"deferred_outputs": {"output": "gap"}},
    ],
)
def test_requires_omitted_outputs(status, count, outputs):
    rules = [dict(RULE, name=f"lantern_rate_{i}") for i in range(count)]
    issues = _issues({"status": status, **outputs}, rules)
    (issue,) = [item for item in issues if getattr(item, "check", None) == CHECK]
    assert "exact missing dependency" in issue
    assert "remove `module.status` and encode the whole unit" in issue
    feedback = evals._format_validation_retry_feedback(issues)
    assert str(issue) in feedback
    assert (
        "Encode the whole unit and remove `module.status`. Only for a deferral ground"
        in " ".join(feedback.split())
    )
    assert CHECK in feedback


@pytest.mark.parametrize(
    "module", [{}, {"status": 42}, {"status": ["deferred"]}, {"status": "active"}]
)
def test_other_status_does_not_trigger(module):
    assert all(
        getattr(item, "check", None) != CHECK for item in _issues(module, [RULE])
    )


@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize(
    "rules, outputs",
    [
        ([], {}),
        ([], {"deferred_outputs": []}),
        ([], {"deferred_outputs": [{"output": "elsewhere#gap"}]}),
        ([RULE], {"deferred_outputs": [{"output": "gap", "reason": "unknown"}]}),
        ([RULE], {"deferred_outputs": [None]}),
        ({"name": "not_a_list"}, {}),
    ],
)
def test_existing_findings_unchanged(status, rules, outputs):
    assert _issues({"status": status, **outputs}, rules) == _issues(outputs, rules)


@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("rules", [[], [RULE]])
def test_aggregate_check_follows_rules(status, rules):
    content = yaml.safe_dump({"module": {"status": status}, "rules": rules})
    issues = evals.find_admin_agency_aggregate_entity_issues(content, SOURCE)
    if rules:
        assert len(issues) == 1
        assert "Unsupported administrative aggregate entity" in issues[0]
    else:
        assert issues == []


@pytest.mark.parametrize(
    "payload",
    [
        {"module": {"status": "deferred"}, "rules": {"name": "bad"}},
        {"module": {"status": "deferred"}},
        {"rules": [RULE]},
    ],
)
def test_coverage_ignores_missing_module_or_non_list_rules(payload):
    assert sc._deferred_coverage(
        payload,
        corpus_citation_path="us/statute/999/123",
        source_text=SOURCE,
        branches=[],
    ) == (set(), [])


def test_manual_fix_offers_only_encoding():
    issues = _issues({"status": "deferred"}, [RULE])
    feedback = evals._format_validation_retry_feedback(issues, manual_or_form_unit=True)
    assert (
        "Fix: Encode the whole unit and remove `module.status`. "
        "No deferral is credited in a manual or form unit."
    ) in feedback
