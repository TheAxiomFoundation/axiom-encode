from __future__ import annotations

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_bare_structure_nz_harness import (
    NESTED_COUNT_SOURCES,
    RATES_TABLE,
    REPLACEMENT_TABLE,
    S73,
    S220,
)

NZ = "nz/statute/act/public/2025/0101/section/17"
CF = (
    "The comparison rate is the rate that would be applicable "
    "if section 19(1) of the Act did not prohibit an award."
)
ACTUAL = "The authority grants an award if the claimant is resident."


def _pair_findings(source: str, citation: str = NZ) -> tuple[ValidationIssue, ...]:
    rule = {
        "name": "award_allowed",
        "kind": "derived",
        "dtype": "Boolean",
        "source": citation,
        "versions": [{"effective_from": "2025-01-01", "formula": "true"}],
    }
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]}),
        source,
        corpus_citation_path=citation,
        test_cases=[
            {
                "period": "2025-01-01",
                "input": {},
                "output": {"award_allowed": True},
            }
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return tuple(
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    )


@pytest.mark.parametrize("governor", ["would apply", "would be applicable"])
def test_negated_cited_provision_is_not_a_paired_test_condition(governor):
    source = CF.replace("would be applicable", governor)
    assert _pair_findings(source) == ()
    for citation in ("uk/uksi/2025/019/17", "us/regulation/26/1/17"):
        (finding,) = _pair_findings(source, citation)
        assert finding.found == "1 condition(s) unpaired"
        assert finding.evidence == source


@pytest.mark.parametrize(
    "predicate",
    ["did not apply.", "did not prevent the applicant from receiving an award;"],
)
def test_negated_provision_predicate_closes_the_condition(predicate):
    source = CF.replace("did not prohibit an award.", predicate)
    assert _pair_findings(source) == ()


def test_negated_provision_subject_requires_a_positive_ordinal():
    assert _pair_findings(CF.replace("section 19(1)", "section 1")) == ()
    assert _pair_findings(CF.replace("section 19(1)", "section 0"))


@pytest.mark.parametrize(
    "source",
    [
        CF.replace("would be applicable", "would apply").replace(
            "did not prohibit", "did prohibit"
        ),
        CF.replace(
            "if section 19(1) of the Act did not prohibit an award",
            "if the person is single",
        ),
        CF.replace(
            "section 19(1) of the Act", "the officer named in section 19(1) of the Act"
        ),
        CF.replace("would be applicable if", "would be applicable, if"),
        CF.replace("would be applicable if", "would be applicable only if"),
        CF.replace("would be applicable if", "could be applicable if"),
        CF.replace("would be applicable if", "would not be applicable if"),
        CF.removesuffix(".") + " and the claimant is resident.",
        CF.removesuffix(".") + " if the claimant is resident.",
        CF.replace("an award", "an award expires"),
        CF.replace("an award", "the applicant receiving an award receiving a grant"),
        CF.replace(" an award", ""),
        pytest.param(
            "The comparison rate is the rate that would apply "
            "if section 19 did not apply to the person.",
            id="apply-with-tail",
        ),
    ],
)
def test_counterfactual_near_misses_keep_base_pair_demand(source):
    (finding,) = _pair_findings(source)
    assert finding.found == "1 condition(s) unpaired"
    assert finding.evidence == source


def test_counterfactual_drops_only_its_own_condition_entry():
    (base,) = _pair_findings(ACTUAL)
    (finding,) = _pair_findings(f"{ACTUAL}\n{CF}")
    assert finding.subject == base.subject
    assert finding.evidence == base.evidence
    assert finding.found == base.found
    assert str(finding) == str(base)


def test_counterfactual_first_entry_keeps_the_surviving_finding_key():
    (finding,) = _pair_findings(f"{CF}\n{ACTUAL}")
    assert finding.subject.span == f"0:{len(CF)}"
    assert finding.evidence == ACTUAL
    assert finding.found == "1 condition(s) unpaired"
    assert ACTUAL in str(finding)
    assert CF not in str(finding)


def test_counterfactual_stays_in_producer_and_source_control_branches():
    producer = sc._source_exception_branches(
        CF,
        branches=(),
        active_branches=(),
        deferred_paths=set(),
        corpus_citation_path=NZ,
    )
    controls = sc._source_control_branches(
        CF,
        branches=(),
        active_branches=(),
        deferred_paths=set(),
        formula_branches=(),
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        corpus_citation_path=NZ,
    )
    assert (
        producer
        == controls
        == (
            sc.SourceStructureBranch(
                (), "exception-clause", "source unit", CF, 0, len(CF)
            ),
        )
    )


@pytest.mark.parametrize(
    "source",
    [
        "The rate is the rate in clauses 1 to 6AA that would apply to them "
        "if they were single (and their other circumstances were unchanged).",
        "The rate is the rate in clauses 1 to 6AA that would apply to them "
        "if they are single (and their other circumstances were unchanged).",
        "Although the ordinary rate would apply, the claimant was eligible only "
        "if the claimant was single (and their other circumstances were unchanged).",
        "The rate of $51 would remain if they were single "
        "(and their other circumstances were unchanged).",
        "The payment applies if the applicant is single and has no income.",
        # These quote nothing beyond the excerpts already in the #1992 regression files.
        *(line for line in S73.splitlines() if "if " in line.lower()),
        *(line for line in S220.splitlines() if " if" in line.lower()),
        *NESTED_COUNT_SOURCES.values(),
        *(line for line in RATES_TABLE.splitlines() if " if " in line.lower()),
        *(line for line in REPLACEMENT_TABLE.splitlines() if " if " in line.lower()),
        "1\nIf the payment is payable at a rate ordinarily in respect of a person, "
        "the authority must pay $450.\n2\nThe household must apply.",
        "Number of children | Eligibility\n"
        "1 | The household is eligible if— (a) | income is below $450.\n"
        "2 | The household is eligible if— (a) | income is below $700.",
        "Number of dependent children | Eligibility\n"
        "1 | The child is eligible if— (a) | the child resides here.\n"
        "2 | The children are eligible if— (a) | the children reside here.",
        "Clause | Provision\n1 | The rates are specified in the following table:\n"
        "Number of children | Eligibility\n"
        "2 | The household is eligible if— (a) | its income is below $450.\n"
        "3 | The household is eligible if— (a) | its income is below $700.",
        "Clause | Provision\n1 | The following conditions apply:\nwrapped prose\n"
        "2 | The household is eligible if— (a) | its income is below $450.",
        "In Schedule 4, replace clauses 1 and 2 with:\n"
        "1 | The conditions apply as follows: (a) | A person is eligible if resident. "
        "(b) A person is eligible if aged 65 years.\n"
        "2 | The authority must pay the benefit.",
        "Clause | Provision\n1 | The conditions apply as follows: "
        "(a) | A person is eligible if resident. b | A person is eligible if aged 65 years.\n"
        "2 | The authority must pay the benefit.",
        "Clause | Provision\n1 | The conditions apply as follows:—\n"
        "(a) | A person is eligible if resident.\n(b) | A pension is payable.\n"
        "minimum_period means a period of at least 22 weeks.",
    ],
)
def test_nz_harness_if_regressions_keep_paired_test_demand(source):
    assert _pair_findings(source)
