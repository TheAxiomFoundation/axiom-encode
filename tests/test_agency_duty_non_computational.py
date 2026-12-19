"""An administering-agency duty sentence of a federal SNAP regulation computes nothing.

In a unit of 7 CFR parts 271-285, a sentence whose subject is the State agency
or FNS, whose verb is a duty (shall, must, will, is responsible for) of a closed
informational set, and which states nothing else, is proven non-computational
(`non_computational.is_agency_duty_sentence`). The exception-pair check does not
ask for a case pair for it, and a deferral of a branch that holds only such
sentences is accepted when its reason cites the exact branch.

Every known-bad case keeps its finding: a household result in the same sentence
or the same branch, a passive or pronoun subject, an option (`may`), a verb
outside the set, a number, and every source outside 7 CFR parts 271-285. The
sentences are written for the tests; they follow the form of the regulation.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.non_computational import (
    agency_duty_rule_applies,
    is_agency_duty_sentence,
    prove_agency_duty_text,
    span_is_agency_duty_sentence,
)
from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

CFR_UNIT = "us/regulation/7/273/99"
DUTY = (
    "If the claimed exemption is questionable, the State agency must verify the claim."
)
DUTY_RESPONSIBLE = (
    "If the claimed exemption is questionable, the State agency is responsible "
    "for verifying the exemption with the appropriate office of the State "
    "employment services agency."
)

DUTY_SENTENCES = (
    DUTY,
    DUTY_RESPONSIBLE,
    "The State agency shall notify the household of the missed interview.",
    "FNS will notify State agencies of the change.",
    "The Food and Nutrition Service shall publish the standards.",
    "State agencies must document the reason for the exemption.",
    "When the household reports the change, the State agency must record it.",
    (
        "If the State agency chooses to disqualify the household, the State "
        "agency must provide the applicant household with a notice of denial in "
        "accordance with § 273.2(g)(3)."
    ),
    "The State agency shall verify and document the claimed exemption.",
)

# Each sentence states a household result, or is outside the grammar.
NOT_DUTY_SENTENCES = (
    # A household result, with no agency actor.
    "If questionable, the household is ineligible.",
    "The household shall be denied.",
    # An agency duty and a household result in one sentence.
    "The State agency shall verify the exemption and deny the application.",
    "The State agency must verify the income, and the household is ineligible.",
    "The State agency shall verify the claim; the household is then ineligible.",
    "The State agency shall notify the household that its benefits will end.",
    "The State agency must verify the exemption unless the household is elderly.",
    # A comma splice: the household result hides in the leading condition.
    (
        "If the claim is questionable, the household is ineligible, the State "
        "agency shall verify the claim."
    ),
    # Agency verbs that decide a household result.
    "If the share can be identified, the State agency shall count that portion as earned income.",
    "The State agency shall exclude the payment from income.",
    "The State agency shall round the amount down.",
    "The State agency must determine whether good cause exists.",
    "The State agency shall provide the household with benefits.",
    "The State agency shall issue the allotment.",
    # Not the actor: passive, pronoun, designee.
    "The exemption shall be verified by the State agency.",
    "If the form is not used, it must annotate the change.",
    "The State agency or its designee shall verify the claim.",
    # A household result inside the leading condition.
    "If the household shall be ineligible, the State agency shall notify the household.",
    # An option, not a duty.
    "The State agency may verify the exemption.",
    "At its option, the State agency may exclude the assistance.",
    # A number outside a citation.
    "The State agency shall notify the household within 10 days.",
)


@pytest.mark.parametrize("sentence", DUTY_SENTENCES)
def test_agency_duty_sentence_is_proven(sentence: str):
    assert is_agency_duty_sentence(sentence)


@pytest.mark.parametrize("sentence", NOT_DUTY_SENTENCES)
def test_household_result_or_other_sentence_has_no_proof(sentence: str):
    assert not is_agency_duty_sentence(sentence)


@pytest.mark.parametrize(
    ("citation", "expected"),
    (
        ("us/regulation/7/273/7/b/1/v", True),
        ("us/regulation/7/271/2", True),
        ("us/regulation/7/285/1", True),
        ("us/regulation/7/270/1", False),
        ("us/regulation/7/286/1", False),
        ("us/regulation/42/435/603", False),
        ("us/statute/7/2015/d", False),
        ("us-az/regulation/6/12/101", False),
        ("us-az/manual/des/faa3/arizona-residency", False),
        ("us/manual/fns/snap-quality-control", False),
        ("us/guidance/fns/snap/x", False),
        ("", False),
    ),
)
def test_rule_applies_only_to_federal_snap_regulations(citation: str, expected: bool):
    assert agency_duty_rule_applies(citation) is expected


def test_text_proof_needs_every_sentence_to_be_a_duty():
    assert prove_agency_duty_text(
        f"(b) Verification. {DUTY}", corpus_citation_path=CFR_UNIT
    )
    assert (
        prove_agency_duty_text(
            f"(b) Verification. {DUTY} If the claim is not verified, the "
            "household is ineligible.",
            corpus_citation_path=CFR_UNIT,
        )
        is None
    )
    assert (
        prove_agency_duty_text(
            f"(b) A student is exempt if enrolled in school. {DUTY}",
            corpus_citation_path=CFR_UNIT,
        )
        is None
    )
    assert (
        prove_agency_duty_text(DUTY, corpus_citation_path="us/statute/7/2015") is None
    )


def test_span_reads_the_whole_sentence_past_a_semicolon():
    source = (
        "(b) The State agency shall verify the claim; the household is then "
        "ineligible.\n"
    )
    start = source.index("The State")
    end = source.index(";") + 1
    assert not span_is_agency_duty_sentence(
        source, start, end, corpus_citation_path=CFR_UNIT
    )
    # A tail with no sentence end is read too: it has no proof.
    source = f"(b) {DUTY} The household is then ineligible\n"
    assert not span_is_agency_duty_sentence(
        source, 4, len(source) - 1, corpus_citation_path=CFR_UNIT
    )
    source = f"(b) {DUTY}\n"
    assert span_is_agency_duty_sentence(
        source, 4, len(source) - 1, corpus_citation_path=CFR_UNIT
    )
    assert not span_is_agency_duty_sentence(
        source, 4, len(source) - 1, corpus_citation_path="us/statute/7/2015"
    )


# -- exception-pair check ------------------------------------------------------

RULE = "A student is exempt if the student is enrolled in school."
TARGET = "us:regulations/7-cfr/273/99"
PAIR_FINDING = "require paired positive/blocking cases"


def _candidate(citation: str) -> str:
    return f"""format: rulespec/v1
module:
  summary: probe
  source_verification:
    corpus_citation_path: {citation}
inputs:
- name: student_enrolled_in_school
  entity: Person
  dtype: Judgment
  period: Month
rules:
- name: student_exempt
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: {citation}(c)
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: condition
        source:
          corpus_citation_path: {citation}
          excerpt: {RULE}
  versions:
  - effective_from: '0001-01-01'
    formula: student_enrolled_in_school
"""


_PAIR = yaml.safe_load(
    f"""
- name: enrolled
  period: 2026-05
  input:
    {TARGET}#input.student_enrolled_in_school: true
  output:
    {TARGET}#student_exempt: holds
- name: not enrolled
  period: 2026-05
  input:
    {TARGET}#input.student_enrolled_in_school: false
  output:
    {TARGET}#student_exempt: not_holds
"""
)


def _pair_findings(citation: str, second_sentence: str, cases=_PAIR) -> list[str]:
    source = f"(c) Exempt student. {RULE} {second_sentence}\n"
    issues = analyze_complete_source_unit(
        _candidate(citation),
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return [str(issue) for issue in issues if PAIR_FINDING in str(issue)]


def test_agency_duty_condition_needs_no_case_pair():
    assert _pair_findings(CFR_UNIT, DUTY) == []


@pytest.mark.parametrize(
    "citation",
    ("us/regulation/42/435/99", "us/regulation/7/270/99"),
)
def test_agency_duty_condition_keeps_its_pair_outside_snap_regulations(citation: str):
    findings = _pair_findings(citation, DUTY)
    assert findings and "the State agency must verify the claim" in findings[0]


@pytest.mark.parametrize(
    "second_sentence",
    (
        "If the claimed exemption is questionable, the household is ineligible.",
        "If the claim is questionable, the household shall be denied.",
        (
            "If the claimed exemption is questionable, the State agency must "
            "verify the claim and the household is ineligible."
        ),
        (
            "If the claimed exemption is questionable, the State agency shall "
            "deny the application."
        ),
    ),
)
def test_household_result_in_the_same_paragraph_keeps_its_pair(second_sentence: str):
    findings = _pair_findings(CFR_UNIT, second_sentence)
    assert findings and second_sentence.split(",")[0] in findings[0]


def test_operative_condition_keeps_its_pair_next_to_a_duty():
    findings = _pair_findings(CFR_UNIT, DUTY, cases=_PAIR[:1])
    assert findings
    assert "A student is exempt if the student is enrolled in school." in findings[0]
    assert "the State agency must verify the claim" not in findings[0]


# -- deferral ------------------------------------------------------------------


def _deferral_findings(
    citation: str, branch_text: str, reason: str, target: str = TARGET
):
    source = (
        "(a) Exempt student. A student is exempt if the student is enrolled in "
        f"school.\n\n(b) Verification. {branch_text}\n"
    )
    payload = {
        "module": {
            "deferred_outputs": [
                {
                    "output": f"{target}/b#claimed_exemption_verification",
                    "reason": reason,
                }
            ]
        }
    }
    branches = sc.recognize_source_structure(source, corpus_citation_path=citation)
    return sc._deferred_coverage(
        payload, corpus_citation_path=citation, source_text=source, branches=branches
    )


EXACT_REASON = (
    "us/regulation/7/273/99(b) requires State agency verification of a "
    "questionable exemption."
)


def test_deferral_of_a_duty_only_branch_is_accepted():
    covered, issues = _deferral_findings(CFR_UNIT, DUTY, EXACT_REASON)
    assert covered == {("b",)}
    assert issues == []


@pytest.mark.parametrize(
    ("branch_text", "reason"),
    (
        # The branch also states a household result.
        (
            f"{DUTY} If the claim is not verified, the household is ineligible.",
            EXACT_REASON,
        ),
        ("The household shall be denied.", EXACT_REASON),
        # An option, not a duty.
        ("The State agency may verify the claim.", EXACT_REASON),
        # The reason does not cite the exact branch.
        (DUTY, "Cannot be computed until verification is encoded."),
        (DUTY, "us/regulation/7/273/99(b)(1) requires verification."),
        (DUTY, "us/regulation/7/273/99 requires verification."),
    ),
)
def test_deferral_stays_refused_without_a_proof_or_exact_citation(
    branch_text: str, reason: str
):
    covered, issues = _deferral_findings(CFR_UNIT, branch_text, reason)
    assert covered == set()
    assert any("does not name an exact missing dependency" in str(i) for i in issues)


def test_deferral_of_a_duty_branch_stays_refused_outside_snap_regulations():
    covered, issues = _deferral_findings(
        "us/regulation/42/435/99",
        DUTY,
        "us/regulation/42/435/99(b) requires State agency verification.",
        target="us:regulations/42-cfr/435/99",
    )
    assert covered == set()
    assert any("does not name an exact missing dependency" in str(i) for i in issues)
