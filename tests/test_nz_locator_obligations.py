import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness.source_completeness import authoritative_numeric_recall_text
from tests.test_source_completeness import EN_NUMERIC_OCCURRENCE_EXTRACTOR, _analyze

NZ = "nz/statute/example/section/72"
UK = "uk/statute/example/section/72"


@pytest.mark.parametrize(
    ("number", "reference"),
    [
        (64, "clause 64 of Schedule 1"),
        (9, "clause 9 of Schedule 3"),
        (8, "subpart 8 of Part 5"),
        (2, "clause 2 of Schedule 2"),
        (21, "clause 21"),
        (23, "subclause 23 of clause 24"),
    ],
)
def test_nz_single_locator_discharges_recall_at_only_that_position(number, reference):
    source = f"The notice is issued under {reference}."
    assert reference in authoritative_numeric_recall_text(
        source, corpus_citation_path=UK
    )
    assert reference not in authoritative_numeric_recall_text(
        source, corpus_citation_path=NZ
    )

    with_amount = source + f"\nThe review fee is ${number}."
    for text, expected in ((source, False), (with_amount, True)):
        result = _analyze(
            "format: rulespec/v1\nmodule: {}\nrules: []\n",
            text,
            corpus_citation_path=NZ,
            extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
        )
        assert (
            any(
                f"Authoritative corpus numeric value {number} has" in issue
                for issue in result.issues
            )
            == expected
        )


@settings(max_examples=30, deadline=None)
@given(amount=st.integers(min_value=10, max_value=999))
def test_nz_locator_mask_keeps_unbound_amounts(amount):
    operands = (
        f"The fee is ${amount}.\n"
        f"A clause {amount} months in duration expires automatically.\n"
        f"Use clause {amount} of the approved draft.\n"
        f"Subpart {amount} of Part 7 weeks is an incomplete locator.\n"
        f"The employer schedules {amount}.\n"
    )
    locator = f"The fee is collected under clause {amount} of Schedule 1."
    source = operands + locator
    cleaned = authoritative_numeric_recall_text(source, corpus_citation_path=NZ)
    assert cleaned.startswith(operands)
    start = len(operands) + locator.index(str(amount))
    assert cleaned[start : start + len(str(amount))] == " " * len(str(amount))
