"""Lettered section numbers in complete-source numeric recall.

UK law numbers an inserted section with capital letters: section 6AA stands
between sections 6 and 7. Article 3 of S.I. 2022/365 cites "section 6AA(1)" to
"section 6AG(1)" of the Hydrocarbon Oil Duties Act 1979. The citation pass took
out "section 6" and left "AA(1)", which reads as a value 1; so numeric recall
asked for a named value 1 that the text doesn't state and that the grounding
readers don't find. The pass for glued sentence numbers ("1Der Satz") did the
same without the word "section": it took the 6 of "6AB(2)" as a sentence number.

Pinned here: "6AA(1)" reads as "6(1)" does; amounts beside it stay; one to
three capital letters count, and only right before a parenthesis.
"""

from __future__ import annotations

import re

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_typed_numeric_inventory_occurrences_from_text,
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
    recall = sc.authoritative_numeric_recall_text(text, corpus_citation_path=citation)
    return sorted(
        occurrence.value
        for occurrence in extract_typed_numeric_inventory_occurrences_from_text(
            recall, profile=_numeric_profile_for_citation_path(citation)
        )
    )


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
        "section 6AA(1A)(b) applies",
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
def test_what_is_no_lettered_citation_reads_as_before(
    text: str, expected: list[float]
) -> None:
    assert values(text) == expected


def test_a_lettered_number_starts_no_sentence() -> None:
    def kinds(text: str) -> list[str]:
        return [
            branch.kind
            for branch in sc.recognize_source_structure(
                text, corpus_citation_path=CITATION
            )
        ]

    assert "sentence" not in kinds(LEAD_INS[1])
    assert "sentence" in kinds("1Der Satz beträgt 5 Euro. 2Er gilt.")


def test_an_amount_after_a_citation_at_the_start_of_a_line_stays() -> None:
    # Without a mark in its place, "(a)" and then "30." would each stand at the
    # start of the line and go as list labels.
    text = "Maximum number of days\nSection 6A(a) 30. This limit may not be exceeded."
    assert values(text) == [30.0]
    assert values("Section 6AA(1) applies.\nSection 6A(1)(b) applies.") == []
    assert values("Section 6A(1) 25 per cent of the duty") == [0.25]


def test_a_german_sentence_that_starts_with_capitals_is_kept() -> None:
    def sentences(text: str) -> int:
        structure = sc.recognize_source_structure(
            text, corpus_citation_path="de/statute/estg/1"
        )
        return sum(branch.kind == "sentence" for branch in structure)

    text = "(1) 1Der Zuschuss ist steuerfrei. 2ALG(II) ist anzurechnen."
    assert sentences(text) == 2
    assert sentences("(1) 1ALG(II) ist frei. 2Er gilt.") == 2


CITATION_LETTERS = r"(?:(?-i:[A-Z]{1,3})(?=\())?"
SENTENCE_GUARD = r"(?![A-Z]{2,3}\(\d)"


@pytest.mark.parametrize(
    ("name", "part", "replacement", "text", "wrong"),
    [
        ("_ENGLISH_LEGAL_CITATION", CITATION_LETTERS, "", LEAD_INS[1], [1.0]),
        (
            "_ENGLISH_LEGAL_CITATION",
            r"(?-i:[A-Z]{1,3})",
            r"[A-Z]{1,3}",
            "section 6bis(1) applies",
            [],
        ),
        ("_ENGLISH_LEGAL_CITATION", "{1,3}", "{1,2}", "section 44ZZA(3)", [3.0]),
        ("_ENGLISH_LEGAL_CITATION", "{1,3}", "{1,4}", "section 6ABCD(1)", []),
        (
            "_ENGLISH_LEGAL_CITATION",
            r"(?=\()",
            "",
            "section 6A, 500 households",
            [],
        ),
        (
            "_GLUED_SENTENCE_MARKER",
            SENTENCE_GUARD,
            "",
            "sections 6AA(1) and 6AB(2)",
            [2.0],
        ),
        (
            "_GLUED_SENTENCE_MARKER",
            "{2,3}",
            "{2}",
            "section 9(1) and 44ZZA(3)",
            [3.0],
        ),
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
    right = values(text)
    pattern = getattr(sc, name)
    assert part in pattern.pattern
    monkeypatch.setattr(
        sc, name, re.compile(pattern.pattern.replace(part, replacement), pattern.flags)
    )
    assert values(text) == wrong != right
