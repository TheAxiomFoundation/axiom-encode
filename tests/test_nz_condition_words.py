"""Condition cues and exception direction for English sources (#2970)."""

import pytest

from axiom_encode.harness import source_completeness as sc
from tests.test_nz_counterfactual_pair_obligations import NZ, _pair_findings
from tests.test_source_completeness import _analyze


@pytest.mark.parametrize("namespace", ["nz", "us", "us-ca", "ca", "ca-on"])
@pytest.mark.parametrize(
    "text",
    [
        "The tax year in which the relationship period falls.",
        "The amount falls below the limit.",
        "The payment falls due on Monday.",
        "Payment Falls Due\n(1) The fee is payable.",
    ],
)
def test_english_falls_needs_no_pair(namespace, text):
    assert not _pair_findings(text, f"{namespace}/statute/example")
    (finding,) = _pair_findings(
        "The rule applies if the day falls on Monday.", f"{namespace}/statute/example"
    )
    assert finding.found == "1 condition(s) unpaired"


def test_only_english_paths_discard_falls():
    text = "The payment falls due on Monday."
    assert not _pair_findings(text, NZ)
    assert _pair_findings(
        "Der Betrag steigt, falls der Antrag eingeht.", "de/statute/x"
    )
    assert _pair_findings(text, "")


@pytest.mark.parametrize("modal", ["should", "must", "may", "shall"])
@pytest.mark.parametrize(
    "exception",
    [
        "except for the purposes of determining the amount for the single day",
        "unless the calculation covers a single day",
    ],
)
def test_exception_enables_use(modal, exception):
    clause = f"The formula {modal} not be used to calculate an amount {exception}."
    assert sc._source_exception_effect_requirement(clause) == "enable"
    assert _pair_findings(clause)


@pytest.mark.parametrize("reverse", [False, True])
def test_only_the_enabling_pair_is_accepted(reverse):
    clause = (
        "The formula should not be used to calculate an amount except for "
        "the purposes of determining the amount for the single day."
    )
    formula = "not single_day" if reverse else "single_day"
    content = f"""format: rulespec/v1
rules:
  - name: formula_used
    kind: derived
    dtype: Boolean
    source: {NZ}
    versions:
      - formula: '{formula}'
"""
    cases = [
        {
            "name": str(day),
            "input": {"single_day": day},
            "output": {"formula_used": day != reverse},
        }
        for day in (False, True)
    ]
    result = _analyze(content, clause, corpus_citation_path=NZ, test_cases=cases)
    missing = any(
        getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        for issue in result.issues
    )
    assert missing == reverse, result.issues


def test_each_coordinated_exception_enables_use():
    clause = "The formula should not be used except for a single day or except for a holiday."
    (finding,) = _pair_findings(clause)
    assert finding.found == "2 condition(s) unpaired"
    assert str(finding).count("[enable]") == 2


def test_heading_does_not_reverse_the_numbered_exception():
    text = "Formula Should Not Be Used\n(1) The formula applies except for holidays."
    (finding,) = _pair_findings(text)
    assert "[exclude]" in str(finding)
    assert "[enable]" in str(
        _pair_findings("The formula should not be used except for holidays.")[0]
    )
