"""Prose typography that the arithmetic recognizer read as an operator.

Local encode runs of Georgia, Maine and Iowa SNAP sources refused units for
`complete-source-unit:tests/formula-branch-unwitnessed` where the "formula" was
a dash after a chart, section or form reference, an ordinal range, or a list
bullet before the article "A". Each shape below is
a short synthetic sentence of the same form as one refused unit. Each rule has
real arithmetic of a similar shape that must stay a computation.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import source_completeness as completeness_module
from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

COMPUTATION = "[complete-source-unit:formula-output] Explicit source computation"
EMPTY_CANDIDATE = "format: rulespec/v1\nmodule:\n  summary: probe\nrules: []\n"
MANUAL = "us-ga/manual/dfcs/snap/3415/block-11"
REGULATION = "us-me/regulation/dhhs/ofi/chapter-301/block-19"
STATUTE = "us/statute/7/2014"


def _computations(source: str, citation: str) -> list[str]:
    return [
        issue
        for issue in analyze_complete_source_unit(
            EMPTY_CANDIDATE,
            source,
            corpus_citation_path=citation,
            test_cases=[],
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text,
                profile="legacy",
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile="legacy"
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
        ).issues
        if issue.startswith(COMPUTATION)
    ]


# --- A reference label, its identifier, a spaced dash and a title (manuals) ---


@pytest.mark.parametrize(
    "source",
    (
        # Georgia appendix B, hearings overview block 7.
        "CHART B2 – ADJUSTING BENEFITS AFTER A HEARING Continue the benefits "
        "at the current level.",
        # Georgia appendix B, initial hearings block 10.
        "CHART B2 – CONTINUATION OF BENEFITS Continue the benefits at the prior level.",
        # Georgia 3525 block 8.
        "Refer to Section 3715 – Interim Changes, for the procedures.",
        # Georgia 3415 block 11.
        "CHART 3415.1 - REAL PROPERTY Homeplace - home and its outbuildings.",
        # Georgia 3805 block 12.
        "The county sends EBT Form 9 - Request for Manual Issuance for approval.",
    ),
)
def test_reference_title_dash_is_prose_in_a_manual(source: str):
    assert not _computations(source, MANUAL)
    # Outside US manuals the generic reading is unchanged.
    assert _computations(source, STATUTE)
    assert _computations(source, REGULATION)


@pytest.mark.parametrize(
    "source",
    (
        # A line, column or amount label is not a document reference.
        "The net amount is Line 5 - Line 3.",
        "Enter Line 5 - Deductions on line 7.",
        "Countable income is Line 1 - Disregard, rounded down.",
        "Subtract: Line 6 - Shelter Deduction. The result is net income.",
        "Column B2 - Column A is entered in Column C.",
        "Wages 500 - Standard Deduction 198.",
        "Gross Income 1500 - Earned Income Deduction 300 is the net income.",
        # The title is itself a label and identifier.
        "The amount is Form 9 - Line 3.",
        "The amount is Form 9 - Column A.",
        "The amount is Section 8 - Deductions 300.",
        # The title is a word and a number.
        "Enter Wages 500 - Deductions 300 on the form.",
        "Enter Wages 500 - Deductions $300 on the form.",
        # No title: a number follows the dash.
        "The allotment is Form 9 - 2.",
        "The allotment is 50 - 20.",
        # The label is not capitalized, or the title is not.
        "Enter line 5 - line 3.",
        "The household reports Form 9 - deductions.",
        # An amount with a comma or a currency sign is not an identifier.
        "Enter Wages 1,200 - Deductions on the form.",
        "Enter Wages $500 - 100 on the form.",
        # An equation keeps every dash.
        "Net income = Form 9 - Deductions.",
        # Other operators are untouched.
        "The monthly amount is the annual income / 12.",
        "The pay is the rate × hours.",
        "The pay is Line 5 * Line 3.",
    ),
)
def test_similar_arithmetic_stays_a_computation_in_a_manual(source: str):
    assert _computations(source, MANUAL)


# --- An ordinal range (every path) ---


@pytest.mark.parametrize("citation", (MANUAL, REGULATION, STATUTE))
def test_ordinal_range_is_prose(citation: str):
    # Maine chapter 301 block 19.
    assert not _computations(
        "Benefits are available on the same date each month, (10th - 14th), "
        "for the household.",
        citation,
    )
    assert not _computations("Issue it on the 1st – 3rd of the month.", citation)


@pytest.mark.parametrize(
    "source",
    (
        "The count is 10 - 14 for the household.",
        "The count is the 10th - 4 for the household.",
        "The count is 10 - 4th for the household.",
        "The count is the 10th + 14th for the household.",
        "The amount = the 10th - 14th value.",
    ),
)
def test_number_dash_without_two_ordinals_stays_a_computation(source: str):
    assert _computations(source, REGULATION)


# --- A list bullet before the article "A" (every path) ---


@pytest.mark.parametrize("citation", (MANUAL, REGULATION))
def test_article_list_item_beside_list_bullets_is_prose(citation: str):
    # Iowa 7-E page 56.
    assert not _computations(
        "The home is unoccupied because of: • Work away from home, or "
        "• Illness, or • A disaster or casualty loss.",
        citation,
    )


@pytest.mark.parametrize(
    "source",
    (
        # No other list bullet in the text.
        "The amount is the rate • A percent of the wage.",
        # An operator, a number or punctuation follows the letter.
        "The items are: • Wages, or • Tips. The amount is the rate • A + 5.",
        "The items are: • Wages, or • Tips. The amount is the rate • A.",
        "The items are: • Wages, or • Tips. The amount is the rate • A 5.",
        # A lower-case or another one-letter variable.
        "The items are: • Wages, or • Tips. The amount is the rate • a part.",
        "The items are: • Wages, or • Tips. The amount is the rate • B part.",
        # A number or a parenthesis before the bullet.
        "The items are: • Wages, or • Tips. The amount is 5 • A part.",
        "The items are: • Wages, or • Tips. The amount is (x + 1) • A part.",
    ),
)
def test_bullet_multiplication_stays_a_computation(source: str):
    assert _computations(source, MANUAL)


# --- Shapes that this change leaves alone ---


@pytest.mark.parametrize(
    "source",
    (
        # Maine chapter 301 blocks 147 and 135: a slash between two words.
        "Households that receive TANF/PaS benefits are reviewed.",
        # Maine chapter 301 block 105.
        "If PaS/SSI/GA eligibility is not determined, the criteria apply.",
        # Maine chapter 301 block 46.
        "SSI applicants/recipients may apply at the office.",
        # Maine chapter 301 block 165: a title-case term, a dash, a definition.
        "A. Agency - As far back as the month of discovery.",
        # Maine chapter 301 blocks 146 and 191: a run-in heading in capitals.
        "GENERAL RULE - Certain changes affect most of the caseload.",
        # Maine chapter 301 block 30.
        "A. EXPEDITED SERVICE - Postpone the verification of residence.\n\n"
        "B. INDIVIDUALS EXPERIENCING HOMELESSNESS - Do not require the "
        "verification.",
    ),
)
def test_word_slash_and_word_dash_stay_scoped_to_manuals(source: str):
    # #1834 reads these as prose on US manual paths only. The Maine rules are
    # a `regulation` path, so they keep the generic reading.
    assert _computations(source, REGULATION)
    assert not _computations(source, MANUAL)


def test_masks_keep_offsets_and_only_cover_the_dash():
    source = "It is issued on the 10th - 14th. See Section 3715 – Interim Changes."
    token = completeness_module._US_MANUAL_PROSE_SCOPE.set(True)
    try:
        masked = completeness_module._without_manual_typography_operators(source)
    finally:
        completeness_module._US_MANUAL_PROSE_SCOPE.reset(token)

    mask = completeness_module._TYPOGRAPHY_MASK
    assert len(masked) == len(source)
    assert masked.replace(mask, " ") == source.replace("-", " ").replace("–", " ")
    assert masked.count(mask) == 6


def test_word_only_subtraction_from_a_document_reference_is_prose_in_a_manual():
    # Accepted limit, as for `Countable income - allowable deductions` in
    # #1834: with no number and no equation, a capitalized word after a chart,
    # section or form reference reads as its title in a US manual.
    assert not _computations("The benefit is Chart 2 - Countable Income.", MANUAL)
    assert _computations("The benefit is Chart 2 - Countable Income.", STATUTE)


def test_one_list_bullet_in_the_text_admits_the_article_item():
    # Accepted limit: the other list bullet may stand in another sentence.
    source = "Items: • Wages. The tax is the rate • A share of income."
    assert not _computations(source, STATUTE)


@pytest.mark.parametrize(
    "source",
    (
        "Der Betrag ist (914,51 • y + 1 400) • y.",
        "Das Einkommen: • Lohn, oder • Rente. Der Betrag ist Satz • y + 5.",
        "Der Betrag ist 10 - 4 des Einkommens.",
    ),
)
def test_german_formulas_stay_a_computation(source: str):
    assert _computations(source, "de/statute/estg/32a")


_POLICY_LIMITS = "The household is not eligible until it meets the limits (See Policy 800 - Asset Limits)."


@pytest.mark.parametrize(
    "source", [_POLICY_LIMITS, "See Policy 1205 – Lump Sums for the treatment."]
)
def test_see_policy_title_in_manual(source):
    assert not _computations(source, MANUAL)


@pytest.mark.parametrize(
    "source",
    [
        "The amount is See Policy 800 - Deductions 300.",
        "The value of Policy 5000 - Loan Balance is counted.",
        "See Policy value 800 - Deductions.",
        "See Policy 800 - Asset 5.",
        "See Policy 800 - 300.",
        "See Policy 1,200 - Asset Limits.",
        "Net income = See Policy 800 - Asset Limits.",
    ],
)
def test_policy_arithmetic_stays(source):
    assert _computations(source, MANUAL)


@pytest.mark.parametrize("citation", [STATUTE, REGULATION])
def test_see_policy_outside_manual(citation):
    assert _computations(_POLICY_LIMITS, citation)
