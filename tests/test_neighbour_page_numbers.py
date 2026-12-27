"""What the page beside a page unit can prove: no number.

The encoder gets a neighbour page only to read a sentence or a list that the page
break cuts. An amount that only that page states belongs to its own module. The
rule and these tests come from #3291. Bodies are invented.
"""

import pytest
import yaml

from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.validator_pipeline import (
    evaluate_numeric_grounding_values_scoped,
    find_ungrounded_numeric_issues_scoped,
)
from tests.test_surrounding_context import _release

DOCUMENT = "us-wv/manual/dhhr/income-manual"
BEFORE, UNIT, AFTER = (f"{DOCUMENT}/page-{number}" for number in (2, 3, 4))
LEAD = "Rent is a cost."
OWN = "The home is owned. The student pays a fee of 20 dollars if"
ROUND = "If the third digit is five or more, increase the second digit by one."
REST = f"the income is above $875 a month. {ROUND}"
BODIES = {BEFORE: LEAD, UNIT: OWN, AFTER: REST}
OTHER = f"{DOCUMENT}/page-17"
TEXTS = BODIES | {OTHER: "The limit is $925."}
TEXTS[DOCUMENT] = "\n\n".join(TEXTS.values())
GIVEN = {"neighbour_pages": {AFTER: REST}}


def _numbers(value, *atoms, name="student_fee", **given):
    """The findings on one parameter, as the encoder's gate reports them, or as the
    check of a stored module does (without ``neighbour_pages``)."""

    source = [
        {
            "path": "versions[0].formula",
            "kind": "parameter",
            "source": {"corpus_citation_path": path}
            | ({"excerpt": excerpt} if excerpt else {}),
        }
        for path, excerpt in atoms
    ]
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": UNIT}},
            "rules": [
                {
                    "name": name,
                    "kind": "parameter",
                    "metadata": {"proof": {"atoms": source}},
                    "versions": [
                        {"effective_from": "2026-01-01", "formula": str(value)}
                    ],
                }
            ],
        }
    )
    arguments = {
        "module_source_text": OWN,
        "module_citation_path": UNIT,
        "proof_source_texts": TEXTS,
        **given,
    }
    issues = find_ungrounded_numeric_issues_scoped(content, **arguments)
    decisions = evaluate_numeric_grounding_values_scoped(content, **arguments)
    assert [grounded for *_literal, grounded in decisions] == [not issues]
    return issues


ABOVE = "the income is above $875 a month."


@pytest.mark.parametrize(
    "atoms",
    [
        [(AFTER, ABOVE)],
        [(UNIT, OWN), (AFTER, ABOVE)],
        [(AFTER, "")],
        # The same words under the path of the document that holds the page.
        [(DOCUMENT, ABOVE)],
        # A quote over the page break holds words of both pages.
        [(DOCUMENT, f"20 dollars if\n\n{ABOVE}")],
        [(DOCUMENT, f"20 dollars if\n\n{ABOVE[:24]}")],
        [(DOCUMENT, "\n\n".join((OWN, REST, "The limit is $925.")))],
    ],
)
def test_an_amount_of_the_neighbour_page_proves_no_number(atoms):
    # Known bad: "$875" stands only on the page that was given to read "if".
    [issue] = _numbers(875, *atoms, **GIVEN)
    assert "literal: 875 does not appear" in issue
    assert "A proof atom rests on the page beside this unit." in issue
    assert _numbers(20, *atoms, **GIVEN) == []
    # The check of a stored module keeps the evidence that it had.
    assert _numbers(875, *atoms) == []


def test_a_number_that_the_unit_prints_too_stays_proven():
    after = REST.replace("$875", "$20")
    texts = {"proof_source_texts": TEXTS | {AFTER: after}}
    atom = (AFTER, "the income is above $20 a month.")
    assert _numbers(20, atom, **texts, neighbour_pages={AFTER: after}) == []


def test_a_quote_over_the_break_before_the_unit_proves_no_number():
    before = "The worker adds $615"
    quote = [(DOCUMENT, "adds $615\n\nThe home is owned.")]
    texts = {"proof_source_texts": TEXTS | {DOCUMENT: f"{before}\n\n{OWN}"}}
    assert _numbers(615, *quote, **texts) == []
    assert _numbers(615, *quote, **texts, neighbour_pages={BEFORE: before}) != []


def test_the_document_still_proves_a_number_of_a_third_page():
    assert _numbers(925, (DOCUMENT, "The limit is $925."), **GIVEN) == []


def test_a_quote_of_the_neighbour_page_opens_no_other_way():
    """It is a proof that failed, not a missing one: no whole text stands in."""

    atoms = [(AFTER, ABOVE), (OTHER, "")]
    assert _numbers(925, *atoms) != []
    assert _numbers(925, *atoms, **GIVEN) != []
    # Evidence of its own still counts, beside the neighbour's.
    assert _numbers(925, (AFTER, ABOVE), (OTHER, "The limit is $925."), **GIVEN) == []
    assert _numbers(925, (AFTER, ""), (OTHER, ""), **GIVEN) == []


@pytest.mark.parametrize("excerpt", ["", ROUND])
def test_a_rounding_rule_of_the_neighbour_page_proves_no_number(excerpt):
    name = "rounding_half_up_offset"
    assert _numbers(0.5, (AFTER, excerpt), name=name) == []
    assert _numbers(0.5, (AFTER, excerpt), name=name, **GIVEN) != []


def test_the_encoders_gate_gets_the_text_of_the_given_pages(tmp_path):
    rows = [{"citation_path": DOCUMENT, "body": "", "heading": "Income Manual"}] + [
        {"citation_path": path, "body": body} for path, body in BODIES.items()
    ]
    release = _release(tmp_path, rows, ("us-wv", "manual", "2026-01-01-manual"))
    assert sc.neighbour_page_texts(UNIT, release) == {AFTER: REST}
    assert sc.neighbour_page_texts(AFTER, release) == {UNIT: OWN}
    assert sc.neighbour_page_texts(BEFORE, release) == {}
    # No other unit reads the release for this.
    for path in (None, DOCUMENT, "us/statute/7/2014/e/2"):
        assert sc.neighbour_page_texts(path, None) == {}
