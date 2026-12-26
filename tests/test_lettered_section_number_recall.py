"""Lettered section numbers in complete-source numeric recall.

Law numbers an inserted section with capital letters. The citation pass takes
"section 6" out of "section 6AA(1)" and leaves "AA(1)", which reads as a value 1, so
numeric recall asked for a named value 1 that the text doesn't state.

Both gates let go of that number now, in one closed form. One of these stands directly
before the provision: "section", "sections", "§", "§§", "regulation", "rule". And one
of these stands directly behind its last bracket, on the same line: a full stop with a
space or the end of the text behind it, a comma, a semicolon, a colon, a closing
bracket, or the end of the text. In every other form both gates answer as before.

The tests read both gates twice, with the rule and with the rule switched off, and
state all four answers. A test called a control passes on main too.
"""

from __future__ import annotations

import re
from functools import partial

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.publisher_spans import parse_publisher_spans
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from tests.scaling import assert_linear_growth, lowest_work
from tests.test_numeric_recall_closed_forms import CHECK, _module, _parameter

CITATION = "uk/regulation/uksi/2022/365/article/3"
US = "us/statute/26/21"
PATHS = (CITATION, US, "us-ia/statute/422/12C", "nz/statute/1985/141/section-8")


def counted(text: str, citation: str = CITATION, **options) -> list[float]:
    """The first gate: the numbers that the count of occurrences asks for."""

    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            text,
            corpus_citation_path=citation,
            extract_numeric_occurrences=partial(
                extract_typed_numeric_inventory_occurrences_from_text,
                profile=_numeric_profile_for_citation_path(citation),
            ),
            **options,
        )
    )


def unnamed(
    text: str, citation: str = CITATION, named: tuple[float, ...] = (), **options
) -> set[float]:
    """The second gate: the values that a module naming only `named` lacks."""

    profile = _numeric_profile_for_citation_path(citation)
    content = _module(
        *(
            dict(_parameter(str(value)), name=f"amount_{index}")
            for index, value in enumerate(named)
        )
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        text,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        **options,
    )
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None) == CHECK
    }


Answers = tuple[list[float], set[float]]


def gates(text: str, citation: str = CITATION) -> Answers:
    return counted(text, citation), unnamed(text, citation)


@pytest.fixture
def before(monkeypatch: pytest.MonkeyPatch):
    """Both gates with the rule switched off. On main there is no rule to switch off."""

    def read(text: str, citation: str = CITATION) -> Answers:
        with monkeypatch.context() as patch:
            patch.setattr(
                sc, "_lettered_provision_positions", lambda _text: frozenset(), False
            )
            return gates(text, citation)

    return read


CUES = (
    *("section ", "Section ", "SECTION ", "sections ", "section\u00a0", "section  "),
    *("§ ", "§", "§§ ", "§§", "regulation ", "Regulation ", "rule ", "RULE "),
)
# What stands behind the last bracket, and the amount of the sentence, if any.
CLOSED_BY = (
    (", pay £5.", [5.0]),
    (". Pay £5.", [5.0]),
    ("; pay £5.", [5.0]),
    (": pay £5.", [5.0]),
    (") pay £5.", [5.0]),
    (".", []),
    ("", []),
    (".\n", []),
    ("\n", []),
)


@pytest.mark.parametrize("cue", CUES)
@pytest.mark.parametrize(("behind", "amount"), CLOSED_BY)
def test_the_closed_form_lets_go_of_its_own_number(
    cue: str, behind: str, amount: list[float], before
) -> None:
    text = f"Under {cue}6AA(7){behind}"
    for citation in PATHS:
        assert before(text, citation) == ([*amount, 7.0], {*amount, 7.0})
        assert gates(text, citation) == (amount, set(amount))


@pytest.mark.parametrize(
    "provision",
    [
        *("6A(7)", "44ZZA(7)", "4.3B(7)", "422.12C(7)", "6AA(7)(b)", "6AA(7)(ii)"),
        *("6AA(7)(9)", "6AA(7)(1A)(b)", "6AA(12)", "6AM(7)"),
    ],
)
def test_each_shape_of_the_provision_lets_go_of_its_own_number(
    provision: str, before
) -> None:
    text = f"Under section {provision}, pay £5."
    own = 12.0 if "12)" in provision else 7.0
    assert before(text) == ([5.0, own], {5.0, own})
    assert gates(text) == ([5.0], {5.0})


@pytest.mark.parametrize(
    ("text", "count", "named", "count_before", "named_before"),
    [
        # Main's count asks for the 1 behind "§", its check of named values doesn't.
        ("Under § 422.12C(1), pay $5.", [5], {5}, [1, 5], {5}),
        # Each citation is judged by itself, and the same digit elsewhere stays.
        ("Under section 6AA(2), pay $2.", [2], {2}, [2, 2], {2}),
        ("sections 6AA(1), 6AB(2), 5 days", [2, 5], {2, 5}, [1, 2, 5], {1, 2, 5}),
        ("section 6AA(1) and rule 6AB(2).", [1], {1}, [1, 2], {1, 2}),
        # What follows the closed form keeps its value and its sign.
        ("Under section 6AA(7), -30 days.", [-30], {-30}, [-30, 7], {-30, 7}),
        (
            "Under section 6AA(7): 15/100",
            [15, 100],
            {15, 100},
            [7, 15, 100],
            {7, 15, 100},
        ),
        ("Under rule 6AA(7),500 pounds", [500], {500}, [7, 500], {7, 500}),
    ],
)
def test_nothing_else_of_the_text_changes(
    text: str,
    count: list[float],
    named: set[float],
    count_before: list[float],
    named_before: set[float],
    before,
) -> None:
    assert before(text) == (count_before, named_before)
    assert gates(text) == (count, named)


# Controls. Behind the last bracket stands something that isn't on the list. With a
# word, a unit or a sign the number in the bracket can be a quantity.
@pytest.mark.parametrize(
    ("behind", "count", "named"),
    [
        *((x, [18], {18}) for x in ("\ndays", "\r\ndays", " years", "\u00a0years")),
        *((x, [18], {18}) for x in ("% of income", " % of income", " per cent", "°")),
        *((x, [18], {18}) for x in (" applies", " (excise duty) applies", "a", "’s")),
        *((x, [18], {18}) for x in ("]", '"', "?", "!", " .", "\n.", "\n, or", "…")),
        *((x, [5, 18], {5, 18}) for x in (" , 5 days", ".\nPay £5.", "\u00a0, 5 days")),
        *((x, [5, 18], {5, 18}) for x in ("/5", " 5 days", "\n5 days", "] 5 days")),
        ("-5 days", [5, 18], {5, 18}),
        (" -5 days", [-5, 18], {-5, 18}),
        (".5", [18], {18}),
        (" and 6AB(9), 5 days", [5, 9, 18], {5, 9, 18}),
    ],
)
def test_control_anything_else_behind_the_bracket_reads_as_before(
    behind: str, count: list[float], named: set[float], before
) -> None:
    text = f"Minimum under section 4.3B(18){behind}"
    assert before(text) == (count, named)
    assert gates(text) == (count, named)


# Controls. No word of the list stands directly before the number.
@pytest.mark.parametrize(
    "words",
    [
        *("", "article ", "paragraph ", "Schedule ", "s. ", "regulations ", "rules "),
        *("subsection ", "sub-section ", "cross-section ", "section\n", "section\r\n"),
        *("section no. ", "sections 5(1) and ", "sections 5(1), ", "§ 5(1) or "),
    ],
)
def test_control_without_a_cue_directly_before_it_the_number_stays(
    words: str, before
) -> None:
    text = f"Under {words}6AA(7), pay £5."
    assert before(text) == ([5.0, 7.0], {5.0, 7.0})
    assert gates(text) == ([5.0, 7.0], {5.0, 7.0})


@pytest.mark.parametrize("amount", ["20HKD", "20GHP", "20HA", "20USD", "10KG", "30PCT"])
def test_control_an_amount_before_a_bracket_is_no_provision(
    amount: str, before
) -> None:
    text = f"FEES (ADULT AND CHILD) {amount}(15)"
    assert before(text) == ([15.0], {15.0})
    assert gates(text) == ([15.0], {15.0})


# Controls. What stands in the brackets or behind the digits is no lettered provision.
@pytest.mark.parametrize(
    ("provision", "number"),
    [
        *(("6A(500)", 500), ("6A(3.5)", 3.5), ("6A(30 days)", 30), ("6A(ten)", 10)),
        *(("6ABCD(7)", 7), ("6bis(7)", 7), ("6AA( 7 )", 7), ("6AA(7)(500)", None)),
        ("6AA(7)(3.5)", 7),
    ],
)
def test_control_another_shape_reads_as_before(
    provision: str, number: float | None, before
) -> None:
    text = f"Under section {provision}, pay £5."
    numbers = [7.0, 500.0] if number is None else [number]
    answers = (sorted([5.0, *numbers]), {5.0, *numbers})
    assert before(text) == answers
    assert gates(text) == answers


# Controls: the third review's inputs, and what the versions before this one changed.
@pytest.mark.parametrize(
    ("text", "count", "named"),
    [
        ("Maximum duration under section 4.3B(30)\ndays", [30], {30}),
        ("Minimum age under section 4.3B(18) years", [18], {18}),
        ("The rate under section 4.3B(15)% of income.", [15], {15}),
        ("§ 6A(a) 2.\nThe fee is $25.", [2, 25], {25}),
        ("§ 6A(a) 2.\r\nThe fee is $25.", [2, 25], {25}),
        ("REFERENCES UNDER § 6A(1) 122.6(a.1)", [122.6], set()),
        (
            "REFERENCES UNDER § 6A(1) 39-22-104(1.8)(a)",
            [1.8, 22, 39, 104],
            {1.8, 22, 104},
        ),
        ("Under sections 6A(1) and 7AM(2), pay £35.", [1, 2, 35], {1, 2, 35}),
        ("MAXIMUM DAYS UNDER § 6A(a) 30", [30], set()),
        ("MAXIMUM DAYS UNDER SEC. 6A(a) 30", [30], {30}),
        ("PERCENTAGE OF BENEFIT PAYABLE\n§ 6A(1A) 15/100", [0.15, 15, 100], None),
        ("PERCENTAGE OF BENEFIT PAYABLE\n§ 6A(1)15/100", [0.15, 15, 100], None),
        ("§ 6A(1) 15/100\r\nNext row", [0.15, 15, 100], None),
        ("Time limit under section 6A(ii)-30 days.", [-30, 30], None),
        ("Regulation 12A(ii)-14 days", [14], None),
        ("§ 6A(1) 2. The fee is $25.", [25], None),
        ("§ 6A(a) 30. This limit may not be exceeded.", [], None),
        ("Section 6A(a) 30. This limit may not be exceeded.", [30], None),
    ],
)
def test_control_the_inputs_of_the_reviews_read_as_before(
    text: str, count: list[float], named: set[float] | None, before
) -> None:
    answers = (count, set(count) if named is None else named)
    for citation in (CITATION, US):
        assert before(text, citation) == answers
        assert gates(text, citation) == answers


def test_control_the_sentence_of_the_order_still_asks_for_its_number(before) -> None:
    # Article 3 of S.I. 2022/365 (Open Government Licence v3.0) puts the title of the
    # section behind the bracket. That form isn't on the list.
    text = (
        "the liability to the duty charged on biodiesel by section 6AA(1) (excise "
        "duty on biodiesel) of the Oil Act;"
    )
    assert before(text) == ([1.0], {1.0})
    assert gates(text) == ([1.0], {1.0})


def test_a_module_needs_no_name_for_the_reference_and_all_others() -> None:
    text = "For each violation of section 4.3B(2), impose a fine of $250."
    assert unnamed(text, US, (250,)) == set()
    assert unnamed(text, US, (2,)) == {250}


def test_control_checked_publisher_marks_decide_alone() -> None:
    body = "For each violation of section 4.3B(2), impose a fine of $250."
    path = "nz/statute/kites/section/8"
    marks = parse_publisher_spans([], body=body, citation_path=path)
    assert counted(body, path, publisher_spans=marks) == [2.0, 250.0]
    assert unnamed(body, path, publisher_spans=marks) == {2.0, 250.0}


def test_control_the_recall_text_is_that_of_main() -> None:
    text = "income subject to section 6AA(a), § 6A(1), or rule 6AB(2)."
    recall = sc.authoritative_numeric_recall_text(text)
    assert recall == "income subject to AA(a), (1), or rule AB(2)."


# The first sentence is the review's. In all four, what is left of the lettered number
# keeps the condition from passing as nothing but a reference.
CONDITIONS = (
    "The credit is allowed only if the taxpayer has income subject to section 6AA(a).",
    "The credit is allowed only if the taxpayer has income subject to section 6AA(1).",
    "A person is eligible only if the person holds a licence subject to section 12ZA(b).",
    "The fee is due only if the vehicle is used subject to sections 6AA(1) and 6AB(2).",
)


@pytest.mark.parametrize("text", CONDITIONS)
def test_control_a_condition_on_a_lettered_section_still_needs_its_test_pair(
    text: str,
) -> None:
    # The two users of the shared citation pattern in the exception-pair check.
    assert sc._source_exception_requires_paired_witness(text)
    assert not sc._source_reference_reservation_is_only_references(text)
    assert sc._source_has_formal_cross_reference(text)


@pytest.mark.parametrize(
    ("text", "sentences"),
    list(
        zip(
            CONDITIONS,
            (["6AA(a)."], ["6AA(1)."], ["12ZA(b)."], ["6AA(1) and", "6AB(2)."]),
        )
    ),
)
def test_control_the_reader_of_the_structure_answers_as_on_main(
    text: str, sentences: list[str]
) -> None:
    structure = sc.recognize_source_structure(text, corpus_citation_path=CITATION)
    assert [branch.text for branch in structure] == sentences


@pytest.mark.parametrize(
    ("text", "answers"),
    [
        (CONDITIONS[0], {"6": True, "6AA": True}),
        (CONDITIONS[1], {"6": True, "6AA": True, "1": True}),
        (CONDITIONS[2], {"12": True, "12ZA": True}),
        (CONDITIONS[3], {"6": True, "6AA": False, "6AB": False, "1": True, "2": True}),
    ],
)
def test_control_a_base_value_in_a_lettered_citation_answers_as_on_main(
    text: str, answers: dict[str, bool]
) -> None:
    for number, expected in answers.items():
        match = re.search(rf"(?<!\d){number}(?!\d)", text)
        assert match is not None
        found = sc._looks_like_temporal_or_structural_number(text, match)
        assert found is expected, number


@pytest.mark.parametrize(
    ("text", "limits", "polarity"),
    [
        (
            "(1) Income between $500 as defined in section 36B(d) and $2,000 qualifies.",
            [500, 2000],
            1,
        ),
        (
            "(1) The penalty applies unless income subject to section 6AA(a) exceeds "
            "$500.",
            [500],
            1,
        ),
        (
            "(1) An amount from $500 under section 6A(a) to $2,000 is exempt.",
            [500, 2000],
            0,
        ),
        (
            "(1) An individual is excluded under § 36B(d) if income is more than "
            "$2,000.",
            [2000],
            -1,
        ),
        (
            "(1) An individual is eligible for assistance under section 6A(b) if "
            "income is less than $2,000.",
            [2000],
            1,
        ),
        (
            "(1) An individual is not eligible under section 6A(a) if income is more "
            "than $500.",
            [],
            0,
        ),
    ],
)
def test_control_the_boundary_checks_answer_as_on_main(
    text: str, limits: list[float], polarity: int
) -> None:
    """They read the text of numeric recall too, and the rule leaves it alone."""

    extract = partial(
        extract_typed_numeric_inventory_occurrences_from_text,
        profile=_numeric_profile_for_citation_path(US),
    )
    found = sc._source_boundary_obligations(
        sc.recognize_source_structure(text, corpus_citation_path=US),
        extract_numeric_occurrences=extract,
        source_text=text,
        corpus_citation_path=US,
    )
    assert [occurrence.value for _branch, occurrence in found] == limits
    for branch, occurrence in found:
        _interval, sign = sc._source_interval_and_polarity_for_boundary(
            branch, occurrence, extract_numeric_occurrences=extract
        )
        assert sign == polarity


def test_control_a_glyph_section_of_a_manual_keeps_its_span() -> None:
    text = "See SecƟon 6AA(1) and SecƟon 7."
    spans = sc._us_manual_page_role_spans(
        text, corpus_citation_path="us-zz/manual/agency/fns/fns-315-budgeting/page-16"
    )
    assert "".join(text[start:end] for start, end in spans) == "67"


def test_control_a_german_sentence_that_starts_with_capitals_is_kept() -> None:
    def sentences(text: str) -> int:
        structure = sc.recognize_source_structure(
            text, corpus_citation_path="de/statute/estg/1"
        )
        return sum(branch.kind == "sentence" for branch in structure)

    text = "(1) 1Der Zuschuss ist steuerfrei. 2ALG(II) ist anzurechnen."
    assert sentences(text) == 2
    assert sentences("(1) 1ALG(II) ist frei. 2Er gilt.") == 2


@pytest.mark.parametrize("piece", ["section 6A", "§ 1.", "§ 6A(1)", "(1)", " "])
def test_the_search_for_references_grows_with_the_text(piece: str) -> None:
    def work(count: int):
        text = "section 6A" + piece * count + "x"

        def check(found) -> None:
            assert found == frozenset()

        return lowest_work(lambda: sc._lettered_provision_positions(text), check)

    assert_linear_growth(work(1_000), work(10_000), input_ratio=10)
