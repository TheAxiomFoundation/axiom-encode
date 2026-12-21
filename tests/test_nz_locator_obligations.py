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
            "See subpart 10 of Part 2 and Part 7 (fee basis) of Schedule 4 (housing support) of the Act.",
            {10, 7},
        ),
        (
            "See subpart 10 of Part 2 (fee basis) and Part 7 of Schedule 4 (housing support) of the Act.",
            {10},
        ),
        (
            "The credit follows sections MC 3 to MC 6 (qualifying rules).",
            {3},
        ),
        (
            "The amount is assessed under section RA 11 or RA 12 of the Income Tax Act 2007.",
            {11},
        ),
        (
            "This applies under sections MD 1 and ME 1 for a person aged 18.",
            {1},
        ),
        (
            "The rules are subject to section ME 3 of the Income Tax Act 2007.",
            {3},
        ),
        (
            "Expenditure under section DB 34 (Research or development) because of the election.",
            {34},
        ),
        (
            "Expenditure under section DB 34 (Research or development)—\n(a) is deductible.",
            {34},
        ),
        (
            "A person with a refund under section EK 12 (Refund if application or excess balance) derives income.",
            {12},
        ),
        (
            "This applies under section ME 1 (Minimum family tax credit) for a person aged 18.",
            {1},
        ),
        (
            "Expenditure under section IS 5 (Mining expenditure) because of the election.",
            {5},
        ),
        (
            "Under section MC 3, $50 is payable.",
            {3},
        ),
        (
            "Under section MC 6, 25% of the excess is abated.",
            {6},
        ),
        (
            "In section MB 1, 2 thresholds apply.",
            {1},
        ),
        (
            "The formula is given in section ME 3, and 25% of the excess is abated.",
            {3},
        ),
        (
            "The formula is given in section ME 3, and one of the thresholds applies.",
            {3},
        ),
        (
            "The rate is subject to Income Test 3, and 25% of the excess is abated.",
            {3},
        ),
        (
            "The rate—under Income Test 3, if applicable.",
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
            "The applicant qualifies under sections MC 3 to MC 6, if 5 conditions are met.",
            {3},
        ),
        (
            "The applicant qualifies under section ME 3, if 5 conditions are met.",
            {3},
        ),
        (
            "The applicant qualifies under section ME 3 if 5 conditions are met.",
            {3},
        ),
        (
            "Section ME 3 of the Income Tax Act 2007 applies.",
            {3},
        ),
        (
            "This rule applies pursuant to section ME 3 of the Income Tax Act 2007.",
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
        (
            "The rate applies as if\nIncome Test 3 applied instead of Income Test 1.",
            {3, 1},
        ),
        (
            "The rate applies as if Income Test 3\napplied instead of Income Test 1.",
            {3, 1},
        ),
        (
            "The rate applies as if Income Test 3 \napplied instead of Income Test 1.",
            {3, 1},
        ),
        (
            "The Part assigns Income Test 1 or 2.",
            {1, 2},
        ),
        (
            "The rate is subject to Income Test 3 for the alternative case and subject to Income Test 3 in any other case.",
            {3},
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
    assert (
        _nz_numeric_recall_discharge_spans(source, corpus_citation_path=UK)
        == frozenset()
    )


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
        ("Use section MC 3 (three) weeks.", {3}),
        ("Use section MC 3 (or more) children.", {3}),
        ("Use section MC 3\u2009(more) children.", {3}),
        ("Use section MC 3\u2009(fewer) children.", {3}),
        ("Use section MC 3 in² of material.", {3}),
        ("Use section MC 3.\uff14.", set()),
        ("Under Income Test 3.\uff14 applies.", set()),
        ("See Part 7 of Schedule 4.\uff14 of the Act.", set()),
        ("Use sections MC 3, MC 4, and MC 6 weeks for the window.", {3}),
        # Ordinary uppercase English words after determiners / operators / idioms / hyphens.
        ("Apply this section IF 3 or more children qualify.", {3}),
        ("The allowance under this section IS 3 × the weekly rate.", {3}),
        ("Group applicants by section IF 3 apply for the same job.", {3}),
        ("Complete the opt-in section IF 3, if requested, apply.", {3}),
        ("Complete the sign-in section IF 3 applies.", {3}),
        ("Complete all fields—each section ID 3 must be non-zero.", {3}),
        ("Check the form—this section MC 3 is required.", {3}),
        ("Under section IF 3 children qualify.", {3}),
        ("Under section IF 3\nchildren qualify.", {3}),
        ("Under section IF 3 (or more) children qualify.", {3}),
        ("Under section IF 3 (eligible) children qualify.", {3}),
        ("See sections MC 3 and IF 4 of the children qualify.", {3}),
        (
            "A worker may move from section to section IF 3 of the supervisors agree.",
            {3},
        ),
        (
            "The committee votes section by section IF 3 (or more) members request it.",
            {3},
        ),
        # Operative counts and ratios after singular ITA references stay demanded.
        ("Each applicant must complete section MC 3 to 4 times a year.", {3, 4}),
        ("Each applicant must complete section MC 3 to \uff14 times a year.", {3, 4}),
        ("Each applicant must complete section MC 3, 4 or 5 times a year.", {3, 4, 5}),
        ("Each applicant must complete section MC 3, or more, times a year.", {3}),
        (
            "Each applicant must complete section MC 3 or, if requested, 4 times a year.",
            {3, 4},
        ),
        (
            "Each applicant must complete section MC 3, or, if requested, 4 times a year.",
            {3, 4},
        ),
        (
            "Each applicant must complete section MC 3 or at least 4 times a year.",
            {3, 4},
        ),
        ("Each applicant must complete section MC 3 or four times a year.", {3}),
        ("Each applicant must complete section MC 3—or more—times a year.", {3}),
        (
            "Each applicant must complete section MC 3—or, if requested, 4—times a year.",
            {3, 4},
        ),
        ("Each applicant must complete section MC 3—four times a year.", {3}),
        ("Under section MC 3 in 5 applications must be audited.", {3, 5}),
        # ALL-CAPS heading or lowercase prefix does not match ITA section citations.
        ("SECTION OF 12 APPLIES HERE.", {12}),
        ("See section mc 3 for details.", {3}),
        # Bare trailing numbers, currencies, or malformed codes after plural ITA sections discharge nothing.
        ("Compare sections MC 3 and 50 dollars.", {3, 50}),
        ("Compare sections MC 3, MF 4, and 50 dollars.", {3, 50}),
        ("Compare sections MC 3, MF 4, and $ 50.", {3, 50}),
        ("Compare sections MC 3, MF 4, and NZ$50.", {3, 50}),
        ("Compare sections MC 3, MF 4, and £50.", {3, 50}),
        ("Compare sections MC 3, MF 4, and -50.", {3}),
        ("Compare sections MC 3, MF 4, and .5.", {3}),
        ("Compare sections MC 3, MF 4, and M 7.", {3, 7}),
        ("Compare sections MC 3, MF 4, and MCA 7.", {3}),
        ("Compare sections MC 3, MF 4, and\n50 dollars.", {3, 50}),
        ("Compare sections MC 3, MF 4,\u2009and 50 dollars.", {3, 50}),
        ("Compare sections MC 3, MF 4, and mg 7.", {3, 7}),
        # Lowercase, out-of-range, determiner-preceded, ratio, or operand-followed Income Test.
        ("Apply income test 3 to the household.", {3}),
        ("Apply Income Test 6 to the household.", {6}),
        ("Apply Income Test 3 weeks to the household.", {3}),
        ("Use Income Test 3\nconsecutive weeks.", {3}),
        ("Under Income Test 3 in every 5 applications must be audited.", {3, 5}),
        ("Under Income Test 3 in 5 applications must be audited.", {3, 5}),
        (
            "Each applicant must qualify under Income Test 3, 4 or 5 times a year.",
            {3, 4, 5},
        ),
        ("Under Income Test 3 in\u0101ianei.", {3}),
        ("Under Income Test 3 ina\u0304ianei.", {3}),
        ("An applicant who fails the Income Test 3 times is disqualified.", {3}),
        ("An applicant who fails Income Test 3 (three) times is disqualified.", {3}),
        ("An applicant must pass Income Test 3 to 4 times each year.", {3, 4}),
        ("Under the Income Test 3 / 4 of gross income is counted.", {3, 4}),
        ("Under the Income Test 3\u2009% of income is disregarded.", {3}),
        (
            "An applicant must pass the"
            + " " * 24
            + "Income Test 3 of the last 5 years.",
            {3, 5},
        ),
        # Attached Unicode word characters (precomposed and decomposed combining marks).
        ("See caféPart 7 of Schedule 4 of the Act.", set()),
        ("See cafe\u0301Part 7 of Schedule 4 of the Act.", set()),
        ("See caféIncome Test 3.", {3}),
        ("See cafe\u0301Income Test 3.", {3}),
        ("See cafe\u0301section MC 3.", {3}),
    ],
)
def test_nz_extended_locators_retain_ambiguous_and_adversarial_numbers(
    source, expected_retained_in_extractor
):
    assert (
        _nz_numeric_recall_discharge_spans(source, corpus_citation_path=NZ)
        == frozenset()
    )
    occs = complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    found = {int(o.value) for o in occs}
    assert expected_retained_in_extractor <= found


def test_nz_heading_shield_blocks_inner_locators_and_headed_schedule_chains():
    source_inner = (
        "See Part 7 of Schedule 4 (section MG 4 and Income Test 3 fee) of the Act."
    )
    spans_inner = _nz_numeric_recall_discharge_spans(
        source_inner, corpus_citation_path=NZ
    )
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

    # Unclosed outer chain must not swallow an independently valid inner reference.
    source_unclosed_outer = (
        "See clause 47 of Part 2 "
        "(see clause 83 of Part 7 of Schedule 9, as applied) for details."
    )
    occs_unclosed = complete_source_numeric_recall_occurrences(
        source_unclosed_outer,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert 83 not in {int(o.value) for o in occs_unclosed}

    # Decomposed combining mark attached to outer clause retains 47 while still
    # permitting the independent Part 7 of Schedule 4 reference after it.
    source_combining_clause = (
        "See cafe\u0301clause 47 of Part 7 (fee basis) of Schedule 4."
    )
    spans_combining = _nz_numeric_recall_discharge_spans(
        source_combining_clause, corpus_citation_path=NZ
    )
    assert {source_combining_clause[s:e] for s, e in spans_combining} == {"7", "4"}
    occs_combining = complete_source_numeric_recall_occurrences(
        source_combining_clause,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert 47 in {int(o.value) for o in occs_combining}

    # Recognized ITA section heading shields inner Income Test (including before em-dash and on ambiguous ME).
    for source_ita_heading in (
        "See section MC 3 (Rates under Income Test 2 for dependants).",
        "Under section MC 3 (Rates under Income Test 2 for dependants)—\n(a) the rate is $10.",
        "Under section MC 3 (Rates under Income Test 2 for dependants) —\n(a) the rate is $10.",
        "See section ME 3 (Rates under Income Test 2 for dependants) for details.",
        "Section ME 3 (Rates under Income Test 2 for dependants) of the Income Tax Act 2007 applies.",
    ):
        spans_ita = _nz_numeric_recall_discharge_spans(
            source_ita_heading, corpus_citation_path=NZ
        )
        assert {source_ita_heading[s:e] for s, e in spans_ita} == {"3"}
        occs_ita = complete_source_numeric_recall_occurrences(
            source_ita_heading,
            corpus_citation_path=NZ,
            extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
        )
        assert 2 in {int(o.value) for o in occs_ita}

    # First coordinated Part heading shields inner Income Test from discharge.
    source_first_part_heading = (
        "See subpart 10 of Part 2 (Rates under Income Test 3 for dependants) "
        "and Part 7 of Schedule 4 of the Act."
    )
    spans_first_part = _nz_numeric_recall_discharge_spans(
        source_first_part_heading, corpus_citation_path=NZ
    )
    assert {source_first_part_heading[s:e] for s, e in spans_first_part} == {
        "10",
        "2",
        "7",
        "4",
    }
    occs_first_part = complete_source_numeric_recall_occurrences(
        source_first_part_heading,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert 3 in {int(o.value) for o in occs_first_part}

    # Rejected/unclosed outer chains must neither publish headings nor swallow independent inner references.
    for source_rejected_outer in (
        "See clauses 47 and 49A of Schedule 2 (see clause 83 of Part 7 of Schedule 9, as applied) of the Act.",
        "See clauses 47 and 49A of Part 2 of Schedule 4 (see clause 83 of Part 7 of Schedule 9, as applied) of the Act.",
        "See subclause 47 of Schedule 2 (see clause 83 of Part 7 of Schedule 9, as applied) of the Act.",
        "See subclause 47 of Part 2 of Schedule 4 (see clause 83 of Schedule 9, as applied) of the Act.",
        "See clause 47 of Part 2 (see clause 83 of Part 7 of Schedule 9, as applied) of Schedule 4 weeks.",
    ):
        occs_rejected_outer = complete_source_numeric_recall_occurrences(
            source_rejected_outer,
            corpus_citation_path=NZ,
            extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
        )
        assert 83 not in {int(o.value) for o in occs_rejected_outer}

    # Incompatible chains (singular and plural) must not restart at their parent label.
    for source_incompatible in (
        "See clause 47 of subclause 83 of clause 61 of Part 2 of Schedule 9.",
        "See subclauses 47 and 48 of Part 2 of Schedule 9.",
    ):
        assert (
            _nz_numeric_recall_discharge_spans(
                source_incompatible, corpus_citation_path=NZ
            )
            == frozenset()
        )

    # Inner multi-link and incompatible chains inside a rejected outer heading
    # must still consume their own parents without restarting.
    source_inner_chain_parent = (
        "See subclause 10 of Schedule 1 "
        "(see subclause 47 of clause 83 of Part 2 of Schedule 9, as applied) of the Act."
    )
    occs_inner_parent = complete_source_numeric_recall_occurrences(
        source_inner_chain_parent,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert 47 not in {int(o.value) for o in occs_inner_parent}
    assert 83 in {int(o.value) for o in occs_inner_parent}

    source_inner_incompat = (
        "See subclause 10 of Schedule 1 "
        "(see clause 47 of subclause 83 of clause 61 of Part 2 of Schedule 9, as applied) of the Act."
    )
    occs_inner_incompat = complete_source_numeric_recall_occurrences(
        source_inner_incompat,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert {47, 83, 61} <= {int(o.value) for o in occs_inner_incompat}


def test_nz_incompatible_clause_chain_scales_linearly():
    from tests.scaling import assert_linear_growth, lowest_work

    def _run(n: int):
        text = "clause 3 of " * n + "clause 3."
        return _nz_numeric_recall_discharge_spans(text, corpus_citation_path=NZ)

    def _assert_empty(result: frozenset[tuple[int, int]]) -> None:
        assert result == frozenset()

    small = lowest_work(lambda: _run(100), check=_assert_empty)
    large = lowest_work(lambda: _run(800), check=_assert_empty)
    assert_linear_growth(small, large, input_ratio=8.0)

    def _run_headed(n: int):
        text = "clause 1" + " of clause 2 (see clause 3)" * n + " weeks"
        return _nz_numeric_recall_discharge_spans(text, corpus_citation_path=NZ)

    small_h = lowest_work(lambda: _run_headed(100), check=_assert_empty)
    large_h = lowest_work(lambda: _run_headed(800), check=_assert_empty)
    assert_linear_growth(small_h, large_h, input_ratio=8.0)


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


def test_nz_repeated_income_test_definitions_scale_linearly():
    from tests.scaling import assert_linear_growth, lowest_work

    def _run(lines: int):
        text = "Income Test 3 means something.\n" * lines
        return _nz_numeric_recall_discharge_spans(text, corpus_citation_path=NZ)

    small = lowest_work(lambda: _run(1_000), check=lambda r: _assert_len(r, 1_000))
    large = lowest_work(lambda: _run(8_000), check=lambda r: _assert_len(r, 8_000))
    assert_linear_growth(small, large, input_ratio=8.0)


def _assert_len(result: frozenset[tuple[int, int]], expected: int) -> None:
    assert len(result) == expected
