"""Lettered section numbers in complete-source numeric recall.

UK law numbers an inserted section with capital letters: section 6AA stands
between sections 6 and 7. Article 3 of S.I. 2022/365 cites "section 6AA(1)" to
"section 6AG(1)" of the Hydrocarbon Oil Duties Act 1979. The citation pass took
out "section 6" and left "AA(1)", which reads as a value 1; so numeric recall
asked for a named value 1 that the text doesn't state and that the grounding
readers don't find. The pass for glued sentence numbers ("1Der Satz") did the
same without the word "section": it took the 6 of "6AB(2)" as a sentence number.

Pinned here: in numeric recall "6AA(1)" reads as "6(1)" does; amounts beside it
stay; one to three capital letters count, and only right before a parenthesis. The
other readers of the shared patterns answer as on main.

A test that is called a control, or a case below the comment "Controls", passes on
main too: it guards what must not change.
"""

from __future__ import annotations

import re
from functools import partial
from types import SimpleNamespace

import pytest

from axiom_encode.harness import capital_gift_evidence
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.bound_capital_gift_operands import PARENT
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
)
from tests.test_numeric_recall_closed_forms import (
    INVENTORY,
    _demanded,
    _module,
    _parameter,
)

CITATION = "uk/regulation/uksi/2022/365/article/3"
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


def values(text: str, citation: str = CITATION) -> list[float]:
    recall = sc.authoritative_numeric_recall_text(
        text, corpus_citation_path=citation, _lettered_citations=True
    )
    return sorted(
        occurrence.value
        for occurrence in extract_typed_numeric_inventory_occurrences_from_text(
            recall, profile=_numeric_profile_for_citation_path(citation)
        )
    )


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
        "paragraph 8B(2) of Schedule 1",
        "regulation 13D(10) applies",
        "article 4B(1) applies",
        "rule 6AA(1) applies",
        "sections 6AA(1) and 6AB(2) apply",
        "sections 6A(1) and (2) apply",
        "sections 6 and 6A(1) apply",
        "sections 6(1) and 6AB(2) apply",
        "section 6A(1) or 12ZA(2) applies",
        # Controls.
        "section 6AA(1A)(b) applies",
        "section 44ZZA applies",
    ],
)
def test_a_lettered_number_with_its_parentheses_is_one_citation(text: str) -> None:
    assert values(text) == []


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
    text: str, expected: list[float]
) -> None:
    assert values(text) == expected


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
    """They read the text of numeric recall too, without the lettered citations."""

    path = "us/statute/26/21"
    extract = partial(
        extract_typed_numeric_inventory_occurrences_from_text,
        profile=_numeric_profile_for_citation_path(path),
    )
    found = sc._source_boundary_obligations(
        sc.recognize_source_structure(text, corpus_citation_path=path),
        extract_numeric_occurrences=extract,
        source_text=text,
        corpus_citation_path=path,
    )
    assert [occurrence.value for _branch, occurrence in found] == limits
    for branch, occurrence in found:
        _interval, sign = sc._source_interval_and_polarity_for_boundary(
            branch, occurrence, extract_numeric_occurrences=extract
        )
        assert sign == polarity


def test_control_the_text_for_every_other_reader_is_that_of_main() -> None:
    text = "income subject to section 6AA(a) and § 6A(b) or rule 6AB(2)"
    recall = sc.authoritative_numeric_recall_text(text)
    assert recall == "income subject to AA(a) and (b) or rule AB(2)"


def test_the_two_gates_of_numeric_recall_read_the_lettered_citation() -> None:
    assert _demanded("Rate under section 6A(1): 5 percent.", CITATION) == {0.05}
    title = "Under 7 CFR § 273.2 and section 6A(1), 30 days are allowed."
    assert _demanded(title, "us/regulation/7/273/2") == {30}


@pytest.mark.parametrize(
    ("text", "named", "missing"),
    [
        ("PERCENTAGE OF BENEFIT PAYABLE\n§ 6A(1) 15/100", {15, 100}, {0.15}),
        ("Time limit under section 6A(a)-30 days.", {-30}, {30}),
        ("TIME LIMIT FOR APPEALS UNDER RULE 12AB(3)-30 DAYS", {-30}, {30}),
        (
            "§ 6A(1) 1. Apply within 20 days.\n2. Provide proof of residence.",
            {20},
            set(),
        ),
        ("§ 143B(1) 1. The fee is $25.", {25}, set()),
        ("For each violation of section 4.3B(2), impose a fine of $250.", {250}, set()),
        # The same digit can separately state a real amount.
        ("Under section 4.3B(2), pay $2.", {2}, set()),
        ("MAXIMUM DAYS UNDER § 6A(a) 30", {30}, set()),
        ("Adjustment under section 6A(a) -30 days.", {-30}, set()),
        ("Adjustment under rule 06AB(2)-30 days.", {-30}, set()),
        ("Adjustment under rule 6A(2)-30 days.", {-30}, set()),
    ],
)
def test_both_gates_keep_the_amount_behind_the_citation(
    text: str, named: set[int], missing: set[float]
) -> None:
    # Sets alone cannot distinguish the two occurrences in "4.3B(2) ... $2".
    counted = sc.complete_source_numeric_recall_occurrences(
        text, corpus_citation_path=CITATION, extract_numeric_occurrences=INVENTORY
    )
    assert sorted(item.value for item in counted) == sorted(named | missing)
    # Without content the helper checks the count and typed gates agree.
    assert _demanded(text, CITATION) == named | missing
    content = _module(
        *(
            dict(_parameter(str(value)), name=f"amount_{index}")
            for index, value in enumerate(sorted(named))
        )
    )
    assert _demanded(text, CITATION, content) == missing


def test_the_reader_of_capital_gifts_rebuilds_the_same_text() -> None:
    text = "5202 is the year under section 6AA(1)."
    first = "disposition_year"
    records = [
        SimpleNamespace(role=role, span=(0 if role == first else 1000, 0))
        for role, *_rest in capital_gift_evidence._NUMERIC_SOURCE_ROLES
    ]
    context = SimpleNamespace(
        live=lambda: True, source=SimpleNamespace(source=text, records=records)
    )
    recall = sc.authoritative_numeric_recall_text(
        text, corpus_citation_path=PARENT, _lettered_citations=True
    )
    (occurrence,) = extract_typed_numeric_inventory_occurrences_from_text(recall)
    owner = capital_gift_evidence.CapitalGiftEvidence.numeric_owner
    assert owner(context, occurrence, recall_text=recall) == (first, 0, 4, "5202")


def test_control_a_glyph_section_of_a_manual_keeps_its_span() -> None:
    text = "See SecƟon 6AA(1) and SecƟon 7."
    spans = sc._us_manual_page_role_spans(
        text, corpus_citation_path="us-zz/manual/agency/fns/fns-315-budgeting/page-16"
    )
    assert "".join(text[start:end] for start, end in spans) == "67"


# Main keeps the 30 of "6A(a)" after a word, and of "§ 6A(1)(b)" if more text follows.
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
    text = text.format(f"{keyword} {number}")
    assert values(text) == values(text, "us/statute/26/21") == [30.0]
    if keyword == "§":
        # Main does not ask for this one. The sentence is evidence for it, so a
        # module can answer the new demand.
        evidence = extract_typed_numeric_occurrences_from_text(text)
        assert [occurrence.value for occurrence in evidence] == [30.0]


@pytest.mark.parametrize(
    "text",
    [
        "within SEC. 6ZA(1)(b) 30",
        "UNDER SECTION 44ZZA(3) 30",
    ],
)
def test_a_limit_stays_behind_two_and_three_letters(text: str) -> None:
    assert values(text) == [30.0]


def test_control_a_small_letter_after_a_section_sign_leaves_no_mark() -> None:
    recall = sc.authoritative_numeric_recall_text(
        "Nach § 6a (1) und § 6a(1) 30 Tage.",
        corpus_citation_path="de/statute/estg/6a",
        _lettered_citations=True,
    )
    assert recall == "Nach  (1) und (1) 30 Tage."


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
    for citation in (CITATION, "us/statute/26/21", "de/statute/estg/1"):
        assert values(text, citation) == amounts


@pytest.mark.parametrize(
    ("text", "amounts"),
    [
        # Without a parenthesis right behind the letter there is no mark, because the
        # list number would no longer open its line.
        ("§ 32A 1. Der Grundfreibetrag beträgt 500 Euro.", [500]),
        ("§ 20A 5. Fees. The fee is $25.", [25]),
        ("MAXIMUM DAYS UNDER § 6A 30", []),
        # The mark leaves a dash a dash.
        ("Betrag nach § 32A(1) – 500 Euro", [500]),
    ],
)
def test_control_the_mark_changes_no_other_reading(
    text: str, amounts: list[float]
) -> None:
    assert values(text, "de/statute/estg/32a") == amounts


@pytest.mark.parametrize(
    "text",
    ["2ALG(II) ist frei.", "Order 112AB(3) applies.", "Table 1.6AB(3) applies."],
)
def test_control_what_is_no_provision_keeps_its_text(text: str) -> None:
    lettered = sc.authoritative_numeric_recall_text(text, _lettered_citations=True)
    assert lettered == sc.authoritative_numeric_recall_text(text)


def test_an_amount_after_a_citation_at_the_start_of_a_line_stays() -> None:
    # Without a mark in its place, "(a)" and then "30." would each stand at the
    # start of the line and go as list labels.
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


CITATION_LETTERS = r"(?:(?-i:[A-Z]{1,3})(?=\())?"


@pytest.mark.parametrize(
    ("name", "part", "replacement", "text", "wrong"),
    [
        ("ENGLISH_LEGAL_CITATION", CITATION_LETTERS, "", "section 6A(1) is", [1.0]),
        (
            "ENGLISH_LEGAL_CITATION",
            r"(?-i:[A-Z]{1,3})",
            r"[A-Z]{1,3}",
            "section 6bis(1) applies",
            [],
        ),
        ("ENGLISH_LEGAL_CITATION", "{1,3}", "{1,2}", "section 144ZZA(3)", [3.0]),
        ("ENGLISH_LEGAL_CITATION", "{1,3}", "{1,4}", "section 6ABCD(1)", []),
        (
            "ENGLISH_LEGAL_CITATION",
            r"(?=\()",
            "",
            "section 6A, 500 households",
            [],
        ),
        ("PROVISION", "{2,3}", "{2}", "section 9(1) and 44ZZA(3)", [3.0]),
        ("PROVISION", "{2,3}", "{2,4}", "rule 6ABCD(1) applies", []),
    ],
)
def test_each_part_of_the_change_is_needed(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    part: str,
    replacement: str,
    text: str,
    wrong: list[float],
) -> None:
    name = f"_LETTERED_{name}"
    right = values(text)
    pattern = getattr(sc, name)
    assert part in pattern.pattern
    monkeypatch.setattr(
        sc, name, re.compile(pattern.pattern.replace(part, replacement), pattern.flags)
    )
    assert values(text) == wrong != right
