import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness.source_completeness import (
    _nz_numeric_recall_discharge_spans,
    authoritative_numeric_recall_text,
    complete_source_numeric_recall_occurrences,
)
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


@pytest.mark.parametrize(
    ("source", "discharged_values"),
    [
        (
            "The supplement is assessed under subpart 10 of Part 2 and Part 7 of Schedule 4 of the Act.",
            {10, 7},
        ),
        (
            "The supplement is assessed under subpart 10 of Part 2 and Part 7 of Schedule 4 (housing support) of the Act.",
            {10, 7},
        ),
        (
            "The credit follows sections MC 3 to MC 6 (qualifying rules).",
            {3},
        ),
        (
            "See sections MC 3–MC 6.",
            {3},
        ),
        (
            "See sections MC 3 – MC 6.",
            {3},
        ),
        (
            "The applicant qualifies under section ME 3, if 5 conditions are met.",
            {3},
        ),
        (
            "The formula is given in section ME 3, and the threshold may be adjusted under section MF 7 (Orders in Council).",
            {3, 7},
        ),
        (
            "Protected support is described in section MG 4.",
            {4},
        ),
        (
            "The rate applies as if Income Test 3 applied instead of Income Test 1.",
            {3, 1},
        ),
    ],
)
def test_nz_extended_locators_discharge_only_on_nz_and_keep_amounts(
    source, discharged_values
):
    nz_occs = complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert not ({int(o.value) for o in nz_occs} & discharged_values)

    uk_occs = complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=UK,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert discharged_values <= {int(o.value) for o in uk_occs}

    for value in sorted(discharged_values):
        with_amount = f"{source}\nThe weekly cap is ${value}."
        for text, expected in ((source, False), (with_amount, True)):
            result = _analyze(
                "format: rulespec/v1\nmodule: {}\nrules: []\n",
                text,
                corpus_citation_path=NZ,
                extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
            )
            assert (
                any(
                    f"Authoritative corpus numeric value {value} has" in issue
                    for issue in result.issues
                )
                == expected
            )


def test_nz_part_of_schedule_direct_discharge_spans():
    source = (
        "The maximum rate is set in Part 7 of Schedule 4 (housing support) of the Act."
    )
    spans = _nz_numeric_recall_discharge_spans(source, corpus_citation_path=NZ)
    assert {source[s:e] for s, e in spans} == {"7", "4"}
    assert _nz_numeric_recall_discharge_spans(source, corpus_citation_path=UK) == frozenset()


@pytest.mark.parametrize(
    ("source", "expected_retained_in_extractor"),
    [
        # Unclosed Part of Schedule followed by a quantity discharges nothing.
        ("Part 7 of Schedule 4 weeks is an incomplete locator.", set()),
        (
            "Subpart 10 of Part 2 and Part 7 of Schedule 4 weeks is an incomplete locator.",
            {10, 7},
        ),
        # Lowercase 'part' or 'schedule' is not a statutory Part-of-Schedule chain.
        ("The remaining part 7 of schedule 4 of the Act applies.", set()),
        # Quantity after ITA section code discharges nothing and keeps its number.
        ("Use section MC 3 weeks for the review window.", {3}),
        ("Use section MC 3\nweeks for the review window.", {3}),
        ("Use section MC 3% of the grant.", {3}),
        ("Use sections MC 3, MC 4, and MC 6 weeks for the window.", {3}),
        # Ordinary uppercase English words after determiners / operators / idioms.
        ("Apply this section IF 3 or more children qualify.", {3}),
        ("The allowance under this section IS 3 × the weekly rate.", {3}),
        ("Under section IF 3 children qualify.", {3}),
        ("Under section IF 3\nchildren qualify.", {3}),
        ("A worker may move from section to section IF 3 of the supervisors agree.", {3}),
        # ALL-CAPS heading or lowercase prefix does not match ITA section citations.
        ("SECTION OF 12 APPLIES HERE.", {12}),
        ("See section mc 3 for details.", {3}),
        # Bare trailing numbers after plural ITA sections (including across line wraps / thin spaces).
        ("Compare sections MC 3 and 50 dollars.", {3, 50}),
        ("Compare sections MC 3, MF 4, and 50 dollars.", {3, 50}),
        ("Compare sections MC 3, MF 4, and\n50 dollars.", {3, 50}),
        ("Compare sections MC 3, MF 4,\u2009and 50 dollars.", {3, 50}),
        # Lowercase, out-of-range, determiner-preceded, or operand-followed Income Test.
        ("Apply income test 3 to the household.", {3}),
        ("Apply Income Test 6 to the household.", {6}),
        ("Apply Income Test 3 weeks to the household.", {3}),
        ("Use Income Test 3\nconsecutive weeks.", {3}),
        ("An applicant who fails the Income Test 3 times is disqualified.", {3}),
        ("An applicant who fails Income Test 3 (three) times is disqualified.", {3}),
        ("An applicant must pass Income Test 3 to 4 times each year.", {3, 4}),
        ("Under the Income Test 3 / 4 of gross income is counted.", {3, 4}),
        ("Under the Income Test 3\u2009% of income is disregarded.", {3}),
        (
            "An applicant must pass the" + " " * 24 + "Income Test 3 of the last 5 years.",
            {3, 5},
        ),
        # Attached Unicode word characters (precomposed and decomposed combining marks).
        ("See caféPart 7 of Schedule 4 of the Act.", set()),
        ("See caféIncome Test 3.", {3}),
        ("See cafe\u0301Income Test 3.", {3}),
        ("See cafe\u0301section MC 3.", {3}),
    ],
)
def test_nz_extended_locators_retain_ambiguous_and_adversarial_numbers(
    source, expected_retained_in_extractor
):
    assert _nz_numeric_recall_discharge_spans(source, corpus_citation_path=NZ) == frozenset()
    occs = complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    found = {int(o.value) for o in occs}
    assert expected_retained_in_extractor <= found


def test_nz_heading_shield_blocks_inner_locators_and_headed_schedule_chains():
    source_inner = "See Part 7 of Schedule 4 (section MG 4 and Income Test 3 fee) of the Act."
    spans_inner = _nz_numeric_recall_discharge_spans(source_inner, corpus_citation_path=NZ)
    # Only Part 7 and Schedule 4 outside the heading are discharged; inner 4 and 3 stay.
    assert {source_inner[s:e] for s, e in spans_inner} == {"7", "4"}
    occs_inner = complete_source_numeric_recall_occurrences(
        source_inner,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert {4, 3} <= {int(o.value) for o in occs_inner}

    # Outer clause heading stays shielded even when the closing Schedule also has a heading.
    source_double_headed = (
        "See clause 47 (Failure of the Income Test 3 times) "
        "of Part 7 of Schedule 4 (housing support) of the Act."
    )
    spans_double = _nz_numeric_recall_discharge_spans(
        source_double_headed, corpus_citation_path=NZ
    )
    assert {source_double_headed[s:e] for s, e in spans_double} == {"47", "7", "4"}
    occs_double = complete_source_numeric_recall_occurrences(
        source_double_headed,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert 3 in {int(o.value) for o in occs_double}

    # Intermediate Part heading + closing Schedule heading both stay shielded.
    source_triple_headed = (
        "See clause 47 (How Income Test 3 applies) "
        "of Part 7 (fee basis) of Schedule 4 (housing support) of the Act."
    )
    spans_triple = _nz_numeric_recall_discharge_spans(
        source_triple_headed, corpus_citation_path=NZ
    )
    assert {source_triple_headed[s:e] for s, e in spans_triple} == {"47", "7", "4"}
    occs_triple = complete_source_numeric_recall_occurrences(
        source_triple_headed,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert 3 in {int(o.value) for o in occs_triple}

    # Outer Part-of-Schedule heading shields both multi-link and simple inner locators.
    for source_nested in (
        "See Part 7 of Schedule 4 (clause 83 of Part 2 of Schedule 9, as applied) of the Act.",
        "See Part 7 of Schedule 4 (clause 83 of Schedule 9, as applied) of the Act.",
    ):
        spans_nested = _nz_numeric_recall_discharge_spans(
            source_nested, corpus_citation_path=NZ
        )
        assert {source_nested[s:e] for s, e in spans_nested} == {"7", "4"}
        occs_nested = complete_source_numeric_recall_occurrences(
            source_nested,
            corpus_citation_path=NZ,
            extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
        )
        assert 83 in {int(o.value) for o in occs_nested}


def test_nz_unclosed_part_of_schedule_whitespace_scales_linearly():
    from tests.scaling import assert_linear_growth, lowest_work

    def _run(size: int):
        text = "Part 7 of Schedule 4" + " " * size + "weeks"
        return _nz_numeric_recall_discharge_spans(text, corpus_citation_path=NZ)

    def _assert_empty(result: frozenset[tuple[int, int]]) -> None:
        assert result == frozenset()

    small = lowest_work(lambda: _run(1_000), check=_assert_empty)
    large = lowest_work(lambda: _run(8_000), check=_assert_empty)
    assert_linear_growth(small, large, input_ratio=8.0)
