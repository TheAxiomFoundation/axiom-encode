"""Whole-source checks on invented numbered New Zealand rows (issue #3073)."""

import pytest

from axiom_encode.harness import source_completeness as sc
from tests.test_nz_marked_subsections import NZ, analyze, asked, marks_of, rule


def missing(body, *quotes, suffix=""):
    rules = [rule(*quotes, source=NZ + suffix)]
    return asked(analyze(body, rules, marks_of(body)))


@pytest.mark.parametrize(
    "suffix, expected",
    [
        ("(1) [Absatz 1, Buchstabe a]", ["1"]),
        ("/1 Absatz 1, Nummer a", ["1"]),
        ("(1)(a) [Absatz 1]", ["1"]),
        ("(1)(a) [Absatz 1, Buchstabe b]", ["1", "1/a"]),
    ],
)
def test_deepest_agreeing_part(suffix, expected):
    assert missing("1\nPay.\na\nFly.\n2\nStop.", "Stop.", suffix=suffix) == expected


@pytest.mark.parametrize(
    "suffix",
    [
        " [Absatz 2",
        " Absatz 2]",
        "(2) [Absatz 2",
        "(2) [Absatz 3]",
        "(2) Absatz 2, Buchstabe",
        "(2) [Absatz 3], as amended",
        " [Absatz 2], as amended",
        "(2) - 3",
        "(2) – /3",
        "(2) – (a)",
        "(2) – (3)",
        "(2)–(3)",
        "(2) - (3)",
        "#receipt [Absatz 2]",
        "(2)#receipt [Absatz 2, Buchstabe a]",
    ],
)
def test_no_partial_credit(suffix):
    assert missing("1\nPay.\n2\nFly.", "Pay.", suffix=suffix) == ["2"]


@pytest.mark.parametrize("suffix", ["(2) [as amended]", "(2)#receipt [Absatz 2]"])
def test_explicit_part_survives_annotation(suffix):
    assert missing("1\nPay.\n2\nFly.", "Pay.", suffix=suffix) == []


@pytest.mark.parametrize("join", [", ", " and ", " & ", " / ", ",\n", "; ", ". ", "\n"])
def test_joined_citations(join):
    suffix = f"(1) [Absatz 1]{join}{NZ}(2) [Absatz 2]"
    assert missing("1\nPay.\n2\nFly.", suffix=suffix) == []


@pytest.mark.parametrize(
    "tail",
    [
        " [Absatz 2], as amended",
        " [Absatz 2] and (3)",
        " [Absatz 2] (Kites Act)",
    ],
)
def test_text_after_explicit_qualifier(tail):
    assert missing("1\nPay.\n2\nFly.", "Pay.", suffix="(2)" + tail) == []


@pytest.mark.parametrize(
    "tail",
    [
        " – 1 April 2026",
        " - 2025 rates",
        " – 52 weeks",
        " – (as amended)",
    ],
)
def test_dash_before_annotation(tail):
    assert missing("1\nPay.\n2\nFly.", "Pay.", suffix="(2)" + tail) == []


def test_german_row_keeps_its_designation():
    unit = "de/statute/kites/section/8"
    assert sc._paths_from_source_reference(
        f"{unit} [Absatz 1, Buchstabe a]", corpus_citation_path=unit
    ) == {("1", "a")}


def test_quote_needs_an_occurrence_in_law():
    body = "1\nPay.\n2\nFly.\nSection 8(2): amended, on Monday, by the Kites Act."
    assert missing(body, "Pay.", "Kites Act.") == ["2"]
    assert (
        missing(body.replace("Fly.", "See the Kites Act."), "Pay.", "Kites Act.") == []
    )


@pytest.mark.parametrize(
    "act", ["Kites Act", "Kites Act No. 5 s. 2.3", "N.Z. Kites Act"]
)
def test_law_after_repeal(act):
    body = f"1\nPay.\n2\n[Repealed]\nSection 8(2): repealed, on Monday, by the {act}."
    assert missing(body, "Pay.") == []
    live = body + " A pilot must pay."
    assert missing(live, "Pay.") == ["2"]
    assert missing(live, "Pay.", "A pilot must pay.") == []


@pytest.mark.parametrize(
    "abbr", ["St.", "Co.", "Inc.", "Prof.", "Sch.", "Pt.", "art.", "1 Apr."]
)
def test_stop_inside_note(abbr):
    body = (
        "1\nPay.\n2\n[Repealed]\nSection 8(2): repealed, on 1 April 2020, "
        f"by section 3 of the {abbr} John Act 2020 (2020 No 5)."
    )
    assert missing(body, "Pay.") == []


def test_two_history_notes_on_one_line():
    body = (
        "1\nPay.\n2\n[Repealed]\nSection 8(2): amended, on Monday, by the Kites Act. "
        "Section 8(2): repealed, on Tuesday, by the Wind Act."
    )
    assert missing(body, "Pay.") == []
    assert missing(body + " A pilot must pay.", "Pay.") == ["2"]
    between = body.replace("Act. Section", "Act. A pilot must pay. Section")
    assert missing(between, "Pay.") == ["2"]


def test_unfinished_history_stops_at_label():
    body = "1\nPay.\nSection 8(1): amended, on Monday, by\n2\n[Repealed]"
    assert missing(body, "Pay.") == []


@pytest.mark.parametrize("mark", ["\u05b0", "\u093e", "\ua670"])
def test_mark_is_part_of_word(mark):
    word = f"אב{mark}ג"
    body = f"1\nPay.\n2\n{word}."
    assert missing(body, "Pay.", "אב") == ["2"]
    assert missing(body, "Pay.", word) == []
