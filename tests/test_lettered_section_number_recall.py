"""Lettered section numbers in complete-source numeric recall.

Law numbers an inserted section with capital letters: in the UK, section 6AA stands
between sections 6 and 7. Article 3 of S.I. 2022/365 cites "section 6AA(1)" to
"section 6AG(1)" of the Hydrocarbon Oil Duties Act 1979. The citation pass took
out "section 6" and left "AA(1)", which reads as a value 1; so numeric recall
asked for a named value 1 that the text doesn't state and that the grounding
readers don't find. The pass for glued sentence numbers ("1Der Satz") did the
same without the word "section": it took the 6 of "6AB(2)" as a sentence number.

Pinned here: the number in the brackets of "6AA(1)" is part of the reference, and
neither gate of numeric recall asks for it. The gates drop it by its position and
read the same text as before. So what follows the reference is asked for as if the
rule weren't there: its value, its sign, a fraction, a list number. One number more
is asked for by the check of named values, the 30 of "UNDER § 6A(a) 30", which the
count asks for anyway.

A test that is called a control, or a case below the comment "Controls", passes
without the rule too: it guards what must not change.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import partial
from types import SimpleNamespace

import pytest

from axiom_encode.harness import capital_gift_evidence
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.bound_capital_gift_operands import PARENT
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
IOWA = "us-ia/statute/422/12C"
GERMAN = "de/statute/estg/32a"
PATHS = (CITATION, US, IOWA, GERMAN, "nz/statute/1985/141/section-8")
# The lead-ins of article 3, S.I. 2022/365 (Open Government Licence v3.0).
LEAD_INS = (
    "the liability to hydrocarbon oil duty in respect of the products listed in "
    "rows (a) to (d) of column (A);",
    "the liability to the duty charged on biodiesel by section 6AA(1) (excise "
    "duty on biodiesel) of the Oil Act;",
    "the liability to the duty charged on bioblend by section 6AB(1) (excise duty "
    "on blends of biodiesel and heavy oils) of the Oil Act;",
    "the liability to the duty charged on bioethanol by section 6AD(1) (excise "
    "duty on bioethanol) of the Oil Act;",
    "the liability to the duty charged on bioethanol blend by section 6AE(1) "
    "(excise duty on blends of bioethanol and hydrocarbon oil) of the Oil Act;",
    "the liability to the duty charged on aqua methanol by section 6AG(1) (excise "
    "duty on aqua methanol) of the Oil Act,",
    "The liability to the duty charged on road fuel gas by section 8(1) and (2) of "
    "the Oil Act (excise duty on road fuel gas) is adjusted in accordance with "
    "Table B by the deduction from the amount payable of the percentages specified "
    "in column (C).",
)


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


def values(text: str, citation: str = CITATION) -> list[float]:
    """What both gates ask for, one entry for each occurrence; they must agree."""

    found = counted(text, citation)
    assert unnamed(text, citation) == set(found)
    return found


@pytest.fixture
def without_the_rule(monkeypatch: pytest.MonkeyPatch):
    """Both gates with the rule switched off, which is how they read before."""

    def read(text: str, citation: str = CITATION) -> tuple[list[float], set[float]]:
        with monkeypatch.context() as patch:
            patch.setattr(sc, "_lettered_provisions", lambda _text: ())
            return counted(text, citation), unnamed(text, citation)

    return read


# Controls: the first and the last lead-in cite no lettered section.
@pytest.mark.parametrize("text", LEAD_INS)
def test_a_lead_in_of_the_order_states_no_amount(text: str) -> None:
    assert values(text) == []


def test_the_article_asks_only_for_its_table_amounts() -> None:
    table = (
        "\n|  | Product | Amount payable before adjustment (£ per litre) | "
        "Percentage deduction | Amount payable after adjustment (£ per litre) |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| (e) | Biodiesel | 0.5795 | 8.63 | 0.5295 |\n"
    )
    assert values("\n".join(LEAD_INS) + table) == [0.5295, 0.5795, 8.63]


@pytest.mark.parametrize(
    "text",
    [
        "under section 6A(1) of the Act",
        "under section 6AA(1) of the Act",
        "under section 12ZA(1) of the Act",
        "under section 44ZZA(3) of the Act",
        "section 6AA(1)(b) applies",
        "(see section 6AA(1))",
        "SECTION 6AA(1) applies",
        "s. 6AA(1) applies",
        "s.6AA(1) applies",
        "paragraph 8B(2) of Schedule 1",
        "regulation 13D(10) applies",
        "article 4B(1) applies",
        "rule 6AA(1) applies",
        "rule 44ZZA(3) applies",
        "sections 6AA(1) and 6AB(2) apply",
        "sections 6A(1) and (2) apply",
        "sections 6A(1) to (3) apply",
        "sections 6 and 6A(1) apply",
        "sections 6(1) and 6AB(2) apply",
        "SECTIONS 6 AND 6A(1) APPLY",
        "section 6A(1) or 12ZA(2) applies",
        "section 6A(1)(2) applies",
        "§ 6AA(1) applies",
        "§§ 6A, 7AA(1) apply",
        # A dot in the number: the count alone asked for these behind "§".
        "section 4.3B(2) applies",
        "See § 4.3B(2) for the form.",
        "§ 422.12C(1) allows a credit.",
        "Under § 422.12C(1)(b), a credit is allowed.",
        # AM is a time of day only where no citation word names the provision.
        "section 6AM(1) applies",
        # Controls.
        "section 6AA(1A)(b) applies",
        "section 44ZZA applies",
    ],
)
def test_a_lettered_number_with_its_parentheses_is_one_citation(text: str) -> None:
    for citation in (CITATION, US):
        assert values(text, citation) == []


@pytest.mark.parametrize(
    "joiner", [" and ", ", ", ",", " to ", " through ", "-", "–", "—", " – "]
)
def test_a_list_names_a_provision_with_a_dot_in_its_number(joiner: str) -> None:
    assert values(f"Under sections 4.2{joiner}4.3B(2) of the Act, pay $5.") == [5.0]


@pytest.mark.parametrize("letters", ["A", "AA", "ZA", "ZZA"])
@pytest.mark.parametrize(
    "text",
    [
        "section 6{}(1) sets 25 per cent",
        "section 6{}(1) 25 per cent of the duty",
        "sections 6{}(1), 500 pounds and 30 days",
        "| section 6{}(1) | 0.5795 | 8.63 |",
        "section 6{}(1)(b) and section 9(2), of £40",
        "the 12 weeks in section 6{}(1) and 3 weeks more",
    ],
)
def test_letters_change_no_amount(text: str, letters: str) -> None:
    amounts = values(text.format(""))
    assert amounts
    assert values(text.format(letters)) == amounts


# What may follow a reference, on its line or on the next. None of these holds the
# 7, 9 or 11 of the references.
FOLLOWERS = (
    # a hyphen and a number
    *("-30 days.", "–30 days", " - 30 days", " −30 days", " -$30"),
    # an amount
    *(" 30 days", "30 days", ", 30 days", ": 30", " 30", " 30.", " $500", "$500"),
    *(" 25 percent", " 0.5795", " 1,500", " | 30 | 45 |", " to 30 days"),
    # a fraction
    *(" 15/100", "15/100", " 15 / 100", " 15/100\r\nNext line", " 15/100 of it"),
    # the end of a sentence and a new numbered item
    *(" 1. The fee is $25.", " 2. The fee is $25.", " 10. The fee is $25."),
    *(' 1. "Applicant" means a person of 20 years.', " 1. apply within 20 days"),
    " 1. Apply within 20 days.\n2. Provide proof of residence.",
    " 1. Apply within 20 days.\n§ 6A(9) 2. Provide proof within 30 days.",
    *(" 2) The fee is $25", " 30. This limit may not be exceeded."),
    # a new line
    *("\n30 days", "\r\n30 days", "\n15/100", "\r\n2. The fee is $25."),
    # a number in brackets that is no subdivision
    *("(500)", "(3.5)", "(30 days)", " (30)", " (30 days)"),
    # another reference
    *(" and 6AB(9), 30 days", ", 6A(9) or (11)(b) 30 days"),
)
REFERENCES = (
    *("§ 6A(7)", "§ 6A(7A)", "§ 6A(a)", "§ 12A(ii)", "§ 6AA(7)", "§ 422.12C(7)(b)"),
    *("Section 6A(7)", "SEC. 6A(a)", "Regulation 12A(ii)", "section 4.3B(7)(9)"),
    *("sections 6 and 6AA(11)", "RULE 12AB(7)", "rule 12AB(xi)", "12ZA(7)(a)"),
)


@pytest.mark.parametrize("before", ["", "UNDER "])
@pytest.mark.parametrize("reference", REFERENCES)
def test_only_the_number_of_the_reference_goes(
    reference: str, before: str, without_the_rule
) -> None:
    """Neither gate loses another number or asks for one that it didn't ask for.

    The one exception is a number that only the count asked for ("UNDER § 6A(a) 30").
    """

    own = {7.0, 9.0, 11.0}
    for index, follower in enumerate(FOLLOWERS):
        text = before + reference + follower
        citation = PATHS[index % len(PATHS)]
        count_before, unnamed_before = without_the_rule(text, citation)
        count, missing = counted(text, citation), unnamed(text, citation)
        assert count == [value for value in count_before if value not in own], text
        assert unnamed_before - own <= missing, text
        assert missing - unnamed_before <= set(count), text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("section 5 A 10 per cent rate applies", [0.1]),
        ("section 6A 10 per cent of the duty", [0.1]),
        ("section 6A, 10 per cent of the duty", [0.1]),
        ("section 6A, 500 households", [500.0]),
        ("section 6A and 500 pounds", [500.0]),
        ("section 290.9725 , 25 percent of the tax", [0.25]),
        ("the rate AA(1) applies", [1.0]),
        ("an amount of 8% (1)", [0.08]),
        ("a grant of 500 (1)", [500.0]),
        # More than three letters, or small ones, are no UK section suffix.
        ("section 6ABCD(1) applies", [1.0]),
        ("rule 6ABCD(1) applies", [1.0]),
        ("section 6bis(1) applies", [1.0]),
        # A subdivision has two digits at most and stands alone in its brackets.
        ("The fine under section 6A(500) is due.", [500.0]),
        ("The fine under rule 6AB(500) is due.", [500.0]),
        ("The fine under section 6A(3.5) is due.", [3.5]),
        ("a notice under rule 12AB(30 days)", [30.0]),
        ("a notice under rule 12AB(ten) days", [10.0]),
        ("the notice of rule 12AB(5th) applies", [5.0]),
        # Letters that make the number before them an amount or a time of day.
        ("FEE 20USD(15)", [15.0]),
        ("SECTION 6 AND 20USD(15)", [15.0]),
        ("A PARCEL OF 10KG(22) IS FREE", [22.0]),
        ("A FEE OF $20AB(15) IS DUE", [15.0]),
        ("AB12AA(15)", [15.0]),
        # A number with a dot needs a citation word, and "Schedule" is none: both gates
        # ask for the 7 of "under Schedule 4.3(7)" too.
        ("under Schedule 4.3B(7) of the Act", [7.0]),
        # A glued sentence number still goes, and its sentence keeps its amount.
        ("1Der Satz beträgt 5 Euro", [5.0]),
        ("1EStG gilt mit 5 Euro", [5.0]),
        ("2AB gilt mit 5 Euro", [5.0]),
        # U.S. forms read as before.
        ("section 1396a(a)(10) of the Act pays 7 dollars", [7.0]),
        ("42 U.S.C. 1396a(1) pays 7 dollars", [7.0]),
        ("24A pays 7 dollars", [7.0]),
    ],
)
def test_control_what_is_no_lettered_citation_reads_as_before(
    text: str, expected: list[float], without_the_rule
) -> None:
    assert values(text) == expected
    assert without_the_rule(text) == (expected, set(expected))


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


def test_control_the_recall_text_is_that_of_main() -> None:
    text = "income subject to section 6AA(a) and § 6A(b) or rule 6AB(2)"
    recall = sc.authoritative_numeric_recall_text(text)
    assert recall == "income subject to AA(a) and (b) or rule AB(2)"


def test_the_rule_and_the_title_of_a_cfr_citation_hold_together() -> None:
    assert values("Rate under section 6A(1): 5 percent.") == [0.05]
    title = "Under 7 CFR § 273.2 and section 6A(1), 30 days are allowed."
    assert values(title, "us/regulation/7/273/2") == [30]


@pytest.mark.parametrize(
    ("text", "named", "missing"),
    [
        # A fraction in the row of a table.
        ("PERCENTAGE OF BENEFIT PAYABLE\n§ 6A(1) 15/100", {15, 100}, {0.15}),
        ("PERCENTAGE OF BENEFIT PAYABLE\n§ 6A(1A) 15/100", {15, 100}, {0.15}),
        ("PERCENTAGE OF BENEFIT PAYABLE\n§ 6A(1)15/100", {15, 100}, {0.15}),
        (
            "PERCENTAGE OF BENEFIT PAYABLE\r\n§ 6A(1) 15/100\r\nNext row",
            {15, 100},
            {0.15},
        ),
        # A hyphen before a limit.
        ("Time limit under section 6A(a)-30 days.", {-30}, {30}),
        ("Time limit under section 6A(ii)-30 days.", {-30}, {30}),
        ("TIME LIMIT FOR APPEALS UNDER RULE 12AB(3)-30 DAYS", {-30}, {30}),
        ("Regulation 12A(ii)-14 days", set(), {14}),
        ("Adjustment under section 6A(a) -30 days.", {-30}, set()),
        ("Adjustment under rule 06AB(2)-30 days.", {-30}, set()),
        ("Adjustment under rule 6A(2)-30 days.", {-30}, set()),
        # A list number.
        (
            "§ 6A(1) 1. Apply within 20 days.\n2. Provide proof of residence.",
            {20},
            set(),
        ),
        (
            "§ 6A(1) 1. Apply within 20 days.\n§ 6A(2) 2. Provide proof within 30 days.",
            {20, 30},
            set(),
        ),
        ("§ 143B(1) 1. The fee is $25.", {25}, set()),
        ("§ 6A(1) 2. The fee is $25.", {25}, set()),
        (
            '§ 6A(1) 1. "Applicant" means a person who applies within 20 days.',
            {20},
            set(),
        ),
        # A dot in the number.
        ("For each violation of section 4.3B(2), impose a fine of $250.", {250}, set()),
        ("§ 422.12C(1) The credit is 75 percent of the credit.", {0.75}, set()),
        ("Under § 422.12C(1), the credit is 75 percent.", {0.75}, set()),
        # The same digit can separately state a real amount.
        ("Under section 4.3B(2), pay $2.", {2}, set()),
        ("Under section 6AA(2), pay $2.", set(), {2}),
        # A limit in a row in capitals.
        ("MAXIMUM DAYS UNDER § 6A(a) 30", {30}, set()),
        ("MAXIMUM DAYS UNDER § 6A(a) 30", set(), {30}),
        # A large number is no subdivision.
        ("The fine under section 6A(500) is due.", set(), {500}),
    ],
)
def test_both_gates_keep_the_amount_behind_the_citation(
    text: str, named: set[int], missing: set[float]
) -> None:
    for citation in (CITATION, US):
        # Sets alone cannot distinguish the two occurrences in "4.3B(2) ... $2".
        assert values(text, citation) == sorted(named | missing)
        assert unnamed(text, citation, tuple(sorted(named))) == missing


@pytest.mark.parametrize("citation", PATHS)
def test_a_limit_with_the_wrong_sign_is_refused(citation: str) -> None:
    text = "Regulation 12A(ii)-14 days"
    assert unnamed(text, citation, (14,)) == set()
    assert unnamed(text, citation, (-14,)) == {14}


def test_control_the_reader_of_capital_gifts_rebuilds_the_same_text() -> None:
    text = "5202 is the year under section 6AA(1)."
    first = "disposition_year"
    records = [
        SimpleNamespace(role=role, span=(0 if role == first else 1000, 0))
        for role, *_rest in capital_gift_evidence._NUMERIC_SOURCE_ROLES
    ]
    context = SimpleNamespace(
        live=lambda: True, source=SimpleNamespace(source=text, records=records)
    )
    recall = sc.authoritative_numeric_recall_text(text, corpus_citation_path=PARENT)
    year = extract_typed_numeric_inventory_occurrences_from_text(recall)[0]
    owner = capital_gift_evidence.CapitalGiftEvidence.numeric_owner
    assert owner(context, year, recall_text=recall) == (first, 0, 4, "5202")


def test_control_a_glyph_section_of_a_manual_keeps_its_span() -> None:
    text = "See SecƟon 6AA(1) and SecƟon 7."
    spans = sc._us_manual_page_role_spans(
        text, corpus_citation_path="us-zz/manual/agency/fns/fns-315-budgeting/page-16"
    )
    assert "".join(text[start:end] for start, end in spans) == "67"


KEYWORDS = ("SEC.", "Sec.", "SECTION", "section", "Article", "§")


@pytest.mark.parametrize("keyword", KEYWORDS)
@pytest.mark.parametrize("number", ["6A(a)", "6A(1)", "6A(1)(b)"])
@pytest.mark.parametrize(
    "text",
    [
        "MAXIMUM DAYS UNDER {} 30",
        "Article 2 {} 30. This limit may not be exceeded.",
        "Maximum number of days\n{} 30. This limit may not be exceeded.",
    ],
)
def test_a_limit_behind_a_lettered_citation_stays(
    text: str, number: str, keyword: str
) -> None:
    # "§ 6A(a) 30." at the start of a line looks like "§ 6A(1) 2. The fee is $25.",
    # and neither gate asked for either number before. "Article 2" goes too, so
    # "§" opens the line there as well.
    may_number_a_list = keyword == "§" and "30." in text and number != "6A(1)(b)"
    text = text.format(f"{keyword} {number}")
    expected = [] if may_number_a_list else [30.0]
    assert values(text) == values(text, US) == expected


@pytest.mark.parametrize(
    "reference",
    ["6A(a) ", "6A(1) ", "6A(1)(b) ", "6A(viii) ", "4.3B(1)\t", "6A(a)", "6A(1)(2) "],
)
def test_the_check_of_named_values_asks_for_what_the_count_asked_for(
    reference: str, without_the_rule
) -> None:
    text = f"MAXIMUM DAYS UNDER § {reference}30"
    count, missing = without_the_rule(text)
    assert 30.0 in count
    assert missing == set()
    assert values(text) == [30.0]
    # The sentence is evidence for it, so a module can answer the new demand.
    evidence = extract_typed_numeric_occurrences_from_text(text)
    assert 30.0 in [occurrence.value for occurrence in evidence]


@pytest.mark.parametrize("reference", ["6A(1)", "6A(a)", "6A(1A)", "6A(1a)"])
def test_both_gates_ask_for_a_number_that_ends_the_text(
    reference: str, without_the_rule
) -> None:
    text = f"§ {reference} 30."
    assert without_the_rule(text) == ([30.0], set())
    assert values(text) == [30.0]


def test_control_a_possible_list_number_stays_with_the_count(without_the_rule) -> None:
    for number, item in ((2, "2. The"), (2, "2) The"), (30, "30. This")):
        text = f"FEES DUE UNDER § 6A(a) {item} fee is $25."
        answer = (sorted([number, 25.0]), {25.0})
        assert without_the_rule(text) == answer
        assert (counted(text), unnamed(text)) == answer


def test_control_checked_publisher_marks_decide_alone() -> None:
    body = "For each violation of section 4.3B(2), impose a fine of $250."
    path = "nz/statute/kites/section/8"
    marks = parse_publisher_spans([], body=body, citation_path=path)
    assert counted(body, path, publisher_spans=marks) == [2.0, 250.0]
    assert unnamed(body, path, publisher_spans=marks) == {2.0, 250.0}


@pytest.mark.parametrize(
    "text",
    [
        "within SEC. 6ZA(1)(b) 30",
        "UNDER SECTION 44ZZA(3) 30",
    ],
)
def test_a_limit_stays_behind_two_and_three_letters(text: str) -> None:
    assert values(text) == [30.0]


def test_control_a_small_letter_after_a_section_sign_reads_as_before(
    without_the_rule,
) -> None:
    text = "Nach § 6a (1) und § 6a(1) 30 Tage."
    assert values(text, GERMAN) == [30.0]
    assert without_the_rule(text, GERMAN) == ([30.0], {30.0})


@pytest.mark.parametrize(
    ("text", "amounts"),
    [
        # Upper-case tables: a word that is no citation word, and a second provision.
        ("MAXIMUM DAYS UNDER RULE 12AB(3) 30", [30]),
        ("MAXIMUM DAYS UNDER SCHEDULE 2AA(1) 30", [30]),
        ("RATE UNDER CLAUSE 5AA(1) 45", [45]),
        ("MAXIMUM DAYS UNDER REG 12AB(3) 30", [30]),
        ("MAXIMUM DAYS UNDER SECTIONS 6(1) AND 6AB(2) 30", [30]),
        ("MAXIMUM DAYS UNDER SECTION 6AA(1) OR 6AB(2) 30", [30]),
        ("PENALTY UNITS UNDER SECTION 6(1) 200 AND 6AB(1) 300", [300]),
        ("12AB(3) 30 12AC(3) 45", [30, 45]),
        ("A limit of 55 12ZA(3) 77", [55, 77]),
    ],
)
def test_a_limit_stays_behind_a_provision_without_a_citation_word(
    text: str, amounts: list[float]
) -> None:
    for citation in (CITATION, US, "de/statute/estg/1"):
        assert values(text, citation) == amounts


@pytest.mark.parametrize(
    ("text", "count", "named"),
    [
        # No parenthesis stands right behind the letter.
        ("§ 32A 1. Der Grundfreibetrag beträgt 500 Euro.", [500], {500}),
        ("§ 20A 5. Fees. The fee is $25.", [25], {25}),
        ("MAXIMUM DAYS UNDER § 6A 30", [30], set()),
        ("Betrag nach § 32A(1) – 500 Euro", [500], {500}),
    ],
)
def test_control_the_rule_changes_no_other_reading(
    text: str, count: list[float], named: set[float], without_the_rule
) -> None:
    assert (counted(text, GERMAN), unnamed(text, GERMAN)) == (count, named)
    assert without_the_rule(text, GERMAN) == (count, named)


@pytest.mark.parametrize("text", ["2ALG(II) ist frei.", "Order 112AB(3) applies."])
def test_control_a_form_that_asked_for_nothing_still_asks_for_nothing(
    text: str, without_the_rule
) -> None:
    assert values(text) == []
    assert without_the_rule(text) == ([], set())


def test_an_amount_after_a_citation_at_the_start_of_a_line_stays() -> None:
    text = "Maximum number of days\nSection 6A(a) 30. This limit may not be exceeded."
    assert values(text) == [30.0]
    assert values("Section 6AA(1) applies.\nSection 6A(1)(b) applies.") == []
    assert values("Section 6A(1) 25 per cent of the duty") == [0.25]


def test_control_a_german_sentence_that_starts_with_capitals_is_kept() -> None:
    def sentences(text: str) -> int:
        structure = sc.recognize_source_structure(
            text, corpus_citation_path="de/statute/estg/1"
        )
        return sum(branch.kind == "sentence" for branch in structure)

    text = "(1) 1Der Zuschuss ist steuerfrei. 2ALG(II) ist anzurechnen."
    assert sentences(text) == 2
    assert sentences("(1) 1ALG(II) ist frei. 2Er gilt.") == 2


def test_the_rule_drops_a_number_only_where_it_stands() -> None:
    text = "Under section 6AA(2) and rule 6AB(2), 2 days and $2 are due."
    assert Counter(values(text)) == {2.0: 2}


def test_the_search_for_references_grows_with_the_text() -> None:
    def work(count: int):
        text = "1." * count

        def check(found) -> None:
            assert found == ()

        return lowest_work(lambda: sc._lettered_provisions(text), check)

    assert_linear_growth(work(1_000), work(10_000), input_ratio=10)
