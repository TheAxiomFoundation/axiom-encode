"""Text that states no condition does not open an exception-pair obligation.

Three closed grammatical forms carry a cue word but state no condition:

- a concession, ``notwithstanding that <clause>``: the rule holds although
  the clause is true, as with "even if";
- an imperative cross-reference pointer, "See EXCEPTIONS on previous page.";
- a modal "be subject to" predicate that ends its sentence with the outcome
  itself ("may be subject to a sanction.", "shall not be subject to judicial
  review.").

Each keeps every other cue, and the near forms that can state a condition or
point at another rule keep theirs. The sentences are constructed.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/statute/99/9999/a"
MODULE = "us:statutes/99/9999/a"


def _cues(text: str) -> list[str]:
    return [
        match.group(0).lower()
        for match in sc._source_exception_or_applicability_matches(text)
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Nothing in this section shall be construed as requiring coverage, "
        "notwithstanding that any benchmark package includes coverage.",
        "The agency shall pay the benefit notwithstanding the fact that the "
        "household moved.",
        "See EXCEPTIONS on previous page.",
        "See also exceptions on the next page.",
        "SEE EXCEPTIONS ON PREVIOUS PAGE.",
        "A determination by the Secretary shall not be subject to "
        "administrative or judicial review.",
        "Applicants who refuse may be subject to a sanction.",
        "The decision shall not be subject to appeal.",
    ],
)
def test_text_that_states_no_condition_has_no_cue(text):
    assert _cues(text) == []


@pytest.mark.parametrize(
    ("text", "cues"),
    [
        # "Nothing ... shall be construed ... except/unless X" keeps its cue.
        (
            "Nothing in this section shall be construed as requiring coverage, "
            "unless the State elects otherwise.",
            ["unless"],
        ),
        (
            "Nothing in this section shall be construed as requiring coverage "
            "except as provided in paragraph (2).",
            ["except"],
        ),
        # "notwithstanding" before a provision or a noun phrase overrides.
        ("Notwithstanding section 5, the household is eligible.", ["notwithstanding"]),
        (
            "Notwithstanding any other provision of law, the household is eligible.",
            ["notwithstanding"],
        ),
        # The demonstrative "that" after "notwithstanding" is an override.
        (
            "Notwithstanding that paragraph, the household is eligible.",
            ["notwithstanding"],
        ),
        ("Notwithstanding that, the household is eligible.", ["notwithstanding"]),
        (
            "Notwithstanding that section 5 provides otherwise, the household is eligible.",
            ["notwithstanding"],
        ),
        # A modal "be subject to" in a relative clause is a condition.
        ("An individual who may be subject to sanction is ineligible.", ["subject to"]),
        ("Households that may be subject to sanction are ineligible.", ["subject to"]),
        (
            "An individual who also may be subject to sanction loses eligibility.",
            ["subject to"],
        ),
        (
            "A household that is or may be subject to sanction receives no allotment.",
            ["subject to"],
        ),
        (
            "A member who may be subject to disqualification loses eligibility.",
            ["subject to"],
        ),
        # A numeral word states a limit.
        (
            "The payment may be subject to an annual cap of fifty dollars.",
            ["subject to"],
        ),
        # A pointer that names a provision, a number or a further clause.
        ("See the exceptions under section 5.", ["exception"]),
        ("See exceptions in paragraph c.", ["exception"]),
        ("See exceptions for students who work.", ["exception"]),
        # Exceptions stated in the sentence, or pointed at by a label.
        ("The exceptions are households with elderly members.", ["exception"]),
        ("See the exceptions in paragraph (c).", ["exception"]),
        ("Except as provided in (b), the household is ineligible.", ["except"]),
        # A "subject to" that points at a rule or states a limit.
        ("The deduction is subject to the limit in (b).", ["subject to"]),
        ("The deduction is subject to paragraph (c).", ["subject to"]),
        ("The deduction is subject to a limit of $500.", ["subject to"]),
        ("Subject to paragraph (c), the deduction is allowed.", ["subject to"]),
        ("The deduction, subject to review, is allowed.", ["subject to"]),
        # The predicate drops only its own cue.
        ("If the household reports late, it may be subject to a penalty.", ["if"]),
        # A further clause after the object keeps the cue.
        (
            "The household may be subject to review if it reports income.",
            ["subject to", "if"],
        ),
        # Without a modal, "be subject to" states a status that can be a
        # condition.
        ("The decision is not subject to appeal.", ["subject to"]),
        (
            "While the alien is subject to deeming, the sponsor must cooperate.",
            ["subject to"],
        ),
        # A numeral in the object states a limit.
        (
            "Recipients will not be subject to more than one workfare program.",
            ["subject to"],
        ),
    ],
)
def test_near_forms_keep_their_cue(text, cues):
    assert _cues(text) == cues


def _findings(source: str, formula: str, inputs: dict, cases: list) -> tuple:
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "entity": "Person", "dtype": dtype, "period": "Month"}
                for name, dtype in inputs.items()
            ],
            "rules": [
                {
                    "name": "coverage_required",
                    "kind": "derived",
                    "entity": "Person",
                    "dtype": "Boolean",
                    "period": "Month",
                    "source": CITATION,
                    "versions": [{"effective_from": "2025-01-01", "formula": formula}],
                }
            ],
        },
        sort_keys=False,
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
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


def _case(inputs: dict, output: bool) -> dict:
    return {
        "period": "2025-01",
        "input": {f"{MODULE}#input.{key}": value for key, value in inputs.items()},
        "output": {f"{MODULE}#coverage_required": output},
    }


def test_concession_does_not_demand_a_pair():
    source = (
        "Nothing in this section shall be construed as requiring coverage, "
        "notwithstanding that any benchmark package includes coverage."
    )
    assert _findings(source, "false", {}, [_case({}, False)]) == ()


def test_unless_in_a_rule_of_construction_still_needs_a_pair():
    source = (
        "Nothing in this section shall be construed as requiring coverage, "
        "unless the State elects to require coverage."
    )
    (finding,) = _findings(source, "false", {}, [_case({}, False)])
    assert finding.found == "1 condition(s) unpaired"


def test_subject_to_limit_carve_out_still_needs_a_pair():
    source = "The deduction is allowed, subject to the limit in subsection (b)."
    (finding,) = _findings(source, "true", {}, [_case({}, True)])
    assert finding.found == "1 condition(s) unpaired"


def test_consequence_predicate_does_not_demand_a_pair():
    source = (
        "A determination by the Secretary shall not be subject to "
        "administrative or judicial review."
    )
    assert _findings(source, "false", {}, [_case({}, False)]) == ()
