"""A rounding instruction's "if necessary" is not the condition of a pair.

"The result is rounded upward if necessary." tells the reader to round only a
value that is not already whole. The "if" states no condition on the case, so
the exception-pair check reads the condition region from the next real cue, or
from the whole clause when there is none (`_non_conditional_if_spans`). The
pair obligation itself stays. The sentences are constructed.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/regulation/99/9999/7"
MODULE = "us:regulations/99/9999/7"

ROUNDING = (
    "For a household with an elderly member, the standard is divided by 12, "
    "and the result rounded upward if necessary."
)


@pytest.mark.parametrize(
    ("text", "covered"),
    [
        pytest.param(ROUNDING, "if necessary", id="rounded-upward"),
        pytest.param(
            "The amount is rounded up if necessary; the agency then pays it.",
            "if necessary",
            id="rounded-up-semicolon",
        ),
        pytest.param(
            "The result, rounded down, if necessary, is the allotment.",
            "if necessary",
            id="rounded-down-commas",
        ),
        pytest.param(
            "Round the amount to whole dollars, rounding downwards if necessary.",
            "if necessary",
            id="rounding-downwards",
        ),
        pytest.param(
            "The share (rounded if necessary) is paid.",
            "if necessary",
            id="rounded-parenthetical",
        ),
    ],
)
def test_rounding_if_necessary_span_covers_the_cue(text, covered):
    (span,) = sc._non_conditional_if_spans(text)
    assert text[span[0] : span[1]] == covered


@pytest.mark.parametrize(
    "text",
    [
        # "if" followed by a clause: a real condition after a rounding verb.
        "The result is rounded upward if the household has an elderly member.",
        # "necessary" followed by more words: a purpose or condition clause.
        "The amount is rounded up if necessary to reach the minimum benefit.",
        # "if necessary" without a rounding verb directly before it.
        "If necessary, the agency asks the household for verification.",
        "The agency may hold a second interview if necessary.",
        "The amount is rounded up. If necessary, the agency asks for proof.",
        # A word between the rounding verb and the cue.
        "The amount is rounded upward later if necessary.",
        # "round" inside another word.
        "The worker looks around if necessary.",
    ],
)
def test_real_conditions_keep_their_if_cue(text):
    assert sc._non_conditional_if_spans(text) == ()


def test_condition_region_skips_rounding_if_and_keeps_whole_clause():
    assert sc._source_exception_condition_text(ROUNDING) == ROUNDING


def test_condition_region_reads_the_next_real_cue():
    text = (
        "The standard is rounded upward if necessary, unless the household "
        "has an elderly member."
    )
    assert (
        sc._source_exception_condition_text(text)
        == "unless the household has an elderly member."
    )


def _module(formula: str, inputs: dict[str, str]) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "entity": "Person", "dtype": dtype, "period": "Month"}
                for name, dtype in inputs.items()
            ],
            "rules": [
                {
                    "name": "standard_applies",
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


def _case(name: str, inputs: dict[str, object], output: bool) -> dict[str, object]:
    return {
        "name": name,
        "period": "2025-01",
        "input": {f"{MODULE}#input.{key}": value for key, value in inputs.items()},
        "output": {f"{MODULE}#standard_applies": output},
    }


def _pair_findings(source: str, content: str, cases: list) -> tuple:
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


INPUTS = {"elderly_member_present": "Boolean", "pays_shelter_costs": "Boolean"}
FORMULA = "elderly_member_present and pays_shelter_costs"
ELDERLY_PAIR = [
    _case(
        "elderly", {"elderly_member_present": True, "pays_shelter_costs": True}, True
    ),
    _case(
        "not_elderly",
        {"elderly_member_present": False, "pays_shelter_costs": True},
        False,
    ),
]
SHELTER_PAIR = [
    _case(
        "shelter", {"elderly_member_present": True, "pays_shelter_costs": True}, True
    ),
    _case(
        "no_shelter",
        {"elderly_member_present": True, "pays_shelter_costs": False},
        False,
    ),
]


def test_pair_on_the_clause_condition_is_accepted():
    assert _pair_findings(ROUNDING, _module(FORMULA, INPUTS), ELDERLY_PAIR) == ()


def test_rounding_clause_still_needs_a_pair():
    (finding,) = _pair_findings(ROUNDING, _module(FORMULA, INPUTS), ELDERLY_PAIR[:1])
    assert finding.found == "1 condition(s) unpaired"


def test_pair_on_an_input_the_clause_does_not_name_is_refused():
    # The clause names the elderly member, not shelter costs.
    (finding,) = _pair_findings(ROUNDING, _module(FORMULA, INPUTS), SHELTER_PAIR)
    assert finding.found == "1 condition(s) unpaired"


def test_real_if_clause_after_rounding_verb_still_needs_its_own_pair():
    source = (
        "For a household with an elderly member, the standard is rounded "
        "upward if the household pays shelter costs."
    )
    # The pair toggles only the elderly input, not the shelter-cost condition.
    (finding,) = _pair_findings(source, _module(FORMULA, INPUTS), ELDERLY_PAIR)
    assert finding.found == "1 condition(s) unpaired"
