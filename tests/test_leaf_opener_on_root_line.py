"""A leaf paragraph whose (i) stands on its own first line keeps every item.

`(1) Earned income shall include: (i) Wages.` and `(1)(i) Wages.` open the same
list as a (i) on the next line. The reader dropped the whole list there, so a
module could leave out (vi), or delete its deferral, without a finding.
"""

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.leaf_paragraph_roman import leaf_paragraph_roman_items
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNIT = "us/regulation/7/999/9/b/1"
BASE = "us:regulations/7-cfr/999/9/b/1"
ITEMS = {
    "i": "All wages of an employee.",
    "ii": "Payments from a boarder.",
    "iii": "Training allowances.",
    "iv": "Payments to volunteers.",
    "v": "Earnings of trainees.",
    "vi": "Educational assistance with a work requirement.",
}
LIST = "\n\n".join(f"({label}) {text}" for label, text in ITEMS.items())
SOURCE = f"(1) Earned income shall include: {LIST}"


def _paths(source, unit=UNIT):
    return [
        branch.path
        for branch in sc.recognize_source_structure(source, corpus_citation_path=unit)
    ]


def _issues(encoded, deferred=None):
    """Findings on a module that adds up the encoded items of the list."""

    inputs = {label: f"income_under_item_{label}" for label in encoded}
    excerpts = ["Earned income shall include:", *(ITEMS[label] for label in encoded)]
    module = {"source_verification": {"corpus_citation_path": UNIT}}
    if deferred is not None:
        module["deferred_outputs"] = [
            {"output": f"{BASE}/{deferred}#income", "reason": "Not encoded."}
        ]
    rule = {
        "name": "earned_income",
        "kind": "derived",
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "unit": "USD",
        "source": "7 CFR 999.9(b)(1)",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": UNIT, "excerpt": excerpt},
                    }
                    for excerpt in excerpts
                ]
            }
        },
        "versions": [
            {"effective_from": "2026-01-01", "formula": " + ".join(inputs.values())}
        ],
    }
    case = {
        "name": "every_item",
        "period": "2026-01",
        "input": {f"{BASE}#input.{name}": 100 for name in inputs.values()},
        "output": {f"{BASE}#earned_income": 100 * len(inputs)},
    }
    return sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "module": module, "rules": [rule]}),
        SOURCE,
        corpus_citation_path=UNIT,
        test_cases=[case],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues


def _unencoded(issues):
    return [
        issue.subject.branch
        for issue in issues
        if issue.check == "complete-source-unit:structure/branch-unencoded"
    ]


def test_module_with_every_item_passes():
    assert _issues(ITEMS) == ()


@pytest.mark.parametrize("left_out", ["ii", "iv", "vi"])
def test_item_left_out_without_a_deferral_is_found(left_out):
    encoded = [label for label in ITEMS if label != left_out]

    assert _unencoded(_issues(encoded)) == [left_out]


def test_deleting_a_refused_deferral_does_not_help():
    encoded = [label for label in ITEMS if label != "vi"]

    assert len(_issues(encoded, deferred="vi")) == 1
    assert len(_issues(encoded)) == 1


@pytest.mark.parametrize(
    "opening",
    [
        "(1) Earned income shall include: ",
        "(1) Income. ",
        "(1) Income; ",
        "(1) Income\u2013",
        "(1) Income-",
        "(1) Income\u2014",
        "(1) Income under paragraph (c)(2)(i) of this section. ",
    ],
)
def test_opener_on_the_root_line_opens_the_list(opening):
    assert _paths(opening + LIST) == [("1",), *((label,) for label in ITEMS)]


def test_opener_right_behind_the_root_opens_the_list():
    # The root has no words of its own here, so it is no branch.
    assert _paths(f"(1){LIST}") == [(label,) for label in ITEMS]


@pytest.mark.parametrize(
    "source",
    [
        # No stop, colon or dash before (i): a cross-reference.
        "(1) As paragraphs (i) and (ii) say.\n\n(ii) Wages.\n\n(iii) Tips.",
        "(1) Pay: (i)Wages.\n\n(ii) Tips.",
        "(1) Pay:\nSee paragraph (a): (i) of it counts.\n\n(ii) Tips.",
        # Two openers, no line that goes on with (ii), another root.
        "(1) Pay: (i) Wages. Tips: (i) Cash.\n\n(ii) Fees.\n\n(iii) Gifts.",
        "(1) Pay: (i) Wages.\n\n(iii) Tips.\n\n(iv) Fees.",
        "(2) Pay: (i) Wages.\n\n(ii) Tips.\n\n(iii) Fees.",
        # The next item has another indent than the opener's line.
        "(1) Pay: (i) Wages.\n\n  (ii) Tips.\n\n  (iii) Fees.",
    ],
)
def test_other_texts_open_no_list(source):
    assert leaf_paragraph_roman_items(source, UNIT) == ()


def test_other_units_open_no_list():
    assert leaf_paragraph_roman_items(SOURCE, "us/regulation/7/999/9") == ()
    assert leaf_paragraph_roman_items("", UNIT) == ()


def test_wrapped_reference_does_not_end_the_list():
    source = (
        "(1) Pay:\n\n(i) one;\n\n(ii) two as in paragraph (c)\n"
        "(1)(i) of this section;\n\n(iii) three."
    )
    assert _paths(source) == [("1",), ("i",), ("ii",), ("iii",)]


def test_reference_on_root_line_does_not_replace_the_first_item():
    source = "(1) See paragraph (a): (i) of it counts.\n\n(i) one;\n\n(ii) two."
    items = leaf_paragraph_roman_items(source, UNIT)
    assert [item.label for item in items] == ["i", "ii"]
    assert items[0].marker_start == source.index("(i) one")


@pytest.mark.parametrize("label", ["i", "ii"])
def test_parent_proof_accepts_labelled_item(label):
    excerpt = f"({label}) {ITEMS[label]}"
    result = validate_rulespec_proofs(
        f"""format: rulespec/v1
rules:
  - name: earned_income
    kind: derived
    dtype: Money
    source: 7 CFR 999.9(b)(1)
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {UNIT}
              excerpt: "{excerpt}"
    versions:
      - effective_from: '2026-01-01'
        formula: income_under_item_{label}
""",
        source_texts={UNIT: SOURCE},
    )
    assert result.atoms_checked == 1
    assert result.passed, result.issues
