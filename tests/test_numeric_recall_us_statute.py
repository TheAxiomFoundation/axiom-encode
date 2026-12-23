"""Numbers of U.S. Code units that name an editors' note or a section."""

import pytest

from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text as numbers,
)

SECTION = "us/statute/12/1464"
BELOW = "us/statute/12/1464/d"
TRUST = "us/statute/26/642/b"
NOTES = (
    "(I) by treating such trust as an individual described in section 68(b)(1)(C), "
    "1 1 See References in Text note below. and (II) by applying section 67(e) "
    "after 2018, the $4,150 2 2 So in original. amount in subparagraph (A) shall be "
    "increased in the same manner as provided in section 6334(d)(4)(C)."
)
DEDUCTIONS = "the deductions allowable under sections 642(b), 651, and 661,"
CONTRIBUTIONS = "without regard to sections 85(c), 135, 137, 221, and 911 or "


def evaluate(text, path=TRUST):
    """The demanded values and the discharge records of the encode evaluation."""

    records = []
    values = sorted(
        item.value
        for item in sc.complete_source_numeric_recall_occurrences(
            text,
            corpus_citation_path=path,
            extract_numeric_occurrences=numbers,
            discharge_records=records,
        )
    )
    return values, records


def read(text, path=TRUST):
    """The same demanded values from the evaluation and the CI validator's
    analysis, and the records of each."""

    values, records = evaluate(text, path)
    analysis = sc.analyze_complete_source_unit(
        "format: rulespec/v1\nmodule: {}\nrules: []",
        text,
        corpus_citation_path=path,
        test_cases=None,
        extract_numeric_occurrences=numbers,
        extract_numeric_grounding_occurrences=extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    assert sorted(analysis.source_numeric_occurrence_values) == values
    return values, records, list(analysis.numeric_recall_discharges)


def read_without_the_rules(monkeypatch, text, path=TRUST):
    with monkeypatch.context() as patch:
        patch.setattr(labels, "us_code_discharges", lambda *_args, **_kwargs: ())
        return read(text, path)[0]


# -- editors' notes ------------------------------------------------------------


def test_both_marks_of_each_note_are_released_and_recorded():
    values, records, analysis_records = read(NOTES)
    assert values == [2018, 4150]
    assert [NOTES[slice(*r["span"])] for r in records] == ["1", "1", "2", "2"]
    assert {r["rule"] for r in records} == {labels.RULE_US_NOTE}
    assert records == analysis_records


@pytest.mark.parametrize(
    ("text", "path"),
    [
        # 42 U.S.C. 1472(h), 12 U.S.C. 1467a(i) and 42 U.S.C. 1437d(j)(1).
        ("biennially 2 2 So in original. thereafter", "us/statute/42/1472/h"),
        ("(2) 6 6 See Codification note below. Civil", "us/statute/12/1467a/i"),
        (
            "(I) 2 2 Another subpar. (I) is set out after subpar. (K). The extent. "
            "(I) 3 3 Another subpar. (I) is set out before subpar. (J).",
            "us/statute/42/1437d/j/1",
        ),
        ("3 3 So in original. and 4 4 So in original.", BELOW),
        (" ".join(f"{n} {n} So in original." for n in range(1, 100)), SECTION),
    ],
)
def test_notes_of_a_run_are_released(text, path):
    assert read(text, path)[0] == []


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("the rate is 1 1 percent", TRUST),
        ("2 2 dependents", TRUST),
        ("1 1 See another note.", TRUST),
        ("1 1 So in original form", TRUST),
        ("1 So in original.", TRUST),
        ("$1 1 So in original.", TRUST),
        # Below the section level a run opens at any number, but stays a run.
        ("0 0 So in original. and 1 1 So in original.", BELOW),
        ("100 100 So in original.", BELOW),
        ("3 4 So in original.", BELOW),
        ("3 3 So in original. 5 5 So in original.", BELOW),
        ("3 3 So in original. 4 5 So in original.", BELOW),
        ("4 4 So in original. 3 3 So in original.", BELOW),
        # A whole section numbers its notes from 1.
        ("3 3 So in original. and 4 4 So in original.", SECTION),
        ("2 2 So in original.", SECTION),
        ("2 2 So in original.", f"{SECTION}/"),
        ("1 1 So in original. 3 3 So in original.", SECTION),
        (" ".join(f"{n} {n} So in original." for n in range(1, 101)), SECTION),
        ("1 1 So in original.", "us/regulation/26/642"),
    ],
)
def test_other_pairs_stay_demanded(text, path):
    values, records, _ = read(text, path)
    assert values == sorted(item.value for item in numbers(text))
    assert records == []


def test_an_amount_beside_a_note_stays_demanded():
    assert read("2 percent 1 1 So in original. of")[0] == [0.02]
    assert read("1 1 1 So in original. percent")[0] == [1]
    assert read("$500 1 1 So in original. Probably $600.")[0] == [500, 600]


# -- section lists -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "released"),
    [
        (DEDUCTIONS, "651 661"),
        ("(under sections 642(b), 651, and 661) or", "651 661"),
        ("under sections 642(b), 651, and 661", "651 661"),
        ("under sections 642(b), 651, or 661; and", "651 661"),
        ("under Sections 642(b) , 651 , and 661 .", "651 661"),
        ("sections 642(b), 651, and 661(a) allowable", "651"),
        ("sections 642(b), 1956, and 1957(c) of title 18", "1956"),
        ("sections 408(d)(9)(D)(iii), 651, and 661(a)(12) allowable", "651"),
        # 42 U.S.C. 1490a.
        ("under section 1484, 1485, or 1486 of this title after", "1486"),
        ("financed under section 1484 or 1485 of this title shall", "1485"),
        ("of sections 1472, 1487(a) and 1485 of this title, loans", "1485"),
        ("section 642(b), 651, or 661 of this chapter or", "651 661"),
        ("section 642(b), 651, or 661 of this subchapter or", "651 661"),
        # 26 U.S.C. 219(g)(3)(A)(ii), then the same with a credit or exclusion.
        (f"{CONTRIBUTIONS}the deduction allowable under", "135 137 221 911"),
        (f"{CONTRIBUTIONS}the credit allowable under", "135 137 221 911"),
        (f"{CONTRIBUTIONS}the exclusion under", "135 137 221 911"),
        ("sections 642(b) and 661, and the deduction", "661"),
        ("sections 642(b) and 661 or this section", "661"),
        ("sections 642(b) and 661 or any other provision of law", "661"),
        ("sections 642(b) and 661 and such regulations", "661"),
        ("sections 642(b) and 661 or section 663", "661"),
        ("sections 642(b) and 661 and subsection (b)", "661"),
        ("sections 642(b) and 661 and paragraph (2)", "661"),
    ],
)
def test_section_lists_are_released(monkeypatch, text, released):
    expected = [float(number) for number in released.split()]
    assert read_without_the_rules(monkeypatch, text) == expected
    values, records, analysis_records = read(text)
    assert values == []
    assert {r["rule"] for r in records} == {labels.RULE_US_SECTION_LIST}
    assert [text[slice(*r["span"])] for r in records] == released.split()
    assert records == analysis_records


KEPT = [
    # What follows the list can make its last number a quantity.
    ("sections 642(b) and 3 dependents", [3]),
    ("sections 642(b), 651, and 60 percent", [0.6, 651]),
    ("sections 642(b) and 30%", [0.3]),
    ("sections 642(b) and 30 USD", [30]),
    ("sections 642(b) and 30 ≥ 20", [20, 30]),
    ("sections 642(b) and 30 or more", [30]),
    ("sections 642(b) and 30 or thereafter", [30]),
    ("sections 642(b) and 30, or more,", [30]),
    ("sections 642(b) and 3, but not more than 5,", [3, 5]),
    ("sections 642(b) and 3, not more than 5,", [3, 5]),
    ("sections 642(b) and 30, 60, and 90 days", [30, 60, 90]),
    ("sections 642(b) and 30, and 60 days", [30, 60]),
    ("sections 642(b) and 3 or any greater number of dependents", [3]),
    ("sections 642(b) and 30, or such other number of days", [30]),
    ("sections 642(b) and 30, or the number of days", [30]),
    *(
        (f"sections 642(b) and 30 or any {word} period", [30])
        for word in (
            *("greater", "higher", "larger", "longer", "lesser"),
            *("lower", "shorter", "smaller", "fewer"),
            *("more", "less", "additional", "further", "later", "earlier"),
            *("succeeding", "preceding", "maximum", "minimum", "excess"),
        )
    ),
    # The word stands right after "any", "the" or "such", or one word later.
    ("sections 63(c), 151(b), and 5 or any more", [5]),
    ("sections 63(c), 151(b), and 25 and the 3 succeeding years", [3, 25]),
    ("sections 63(c), 151(b), and 500 or such additional amount", [500]),
    ("sections 63(c), 151(b), and 10 or the maximum rate", [10]),
    ("sections 63(c), 151(b), and 3 and such later years", [3]),
    ("sections 642(b), 30, and 10(ten) days", [30]),
    ("sections 642(b), 651, and $661.", [651, 661]),
    ("sections 642(b), 651, and 1,000.", [651, 1000]),
    # The list doesn't close itself, so bare punctuation proves nothing.
    ("sections 642(b), 651, 661.", [651, 661]),
    ("sections 642(b) plus 661.", [661]),
    # A closed list takes no more numbers.
    ("sections 1(h) and 55(b), 1 or 2, whichever applies,", [1, 2]),
    ("section 642(b)(1) or 651 and 661.", [651, 661]),
    # A singular cue proves nothing without "of this title".
    ("described in section 32(c)(1), 1 or 2 qualifying children", [1, 2]),
    ("section 32(c)(1), 1, 2, or 3 qualifying children", [1, 2, 3]),
    ("for purposes of section 1(h), 0, 15, and 20 percent", [0.2, 15]),
    ("section 6651(a)(1), 30, 60, and 90 days", [30, 60, 90]),
    ("section 411(a)(2), 3 or 5 years of service", [3, 5]),
    ("section 6654(d)(1)(B), 100 or 110 percent", [1.1, 100]),
    ("which is, under section 63(f)(1), 65, and", [65]),
    ("under section 410(a)(1), 21, rather than 25, shall be the age", [21, 25]),
    ("section 32(b), 2, but not more than 3, qualifying children", [2, 3]),
    ("Under section 151(d), 2000.", [2000]),
    ("section 32(b), 3; and", [3]),
    ("(determined under section 1382(b), 500)", [500]),
    ("section 63(f), 1 or 2, whichever applies,", [1, 2]),
    ("section 219(b)(5)(A), 5000 or the deduction allowable under this", [5000]),
    ("sections 219(b)(5)(A), 5000 or the deduction allowable under this", [5000]),
    # Another title's sections are not proven.
    ("under section 1956 or 1957 of title 18, the", [1957]),
    ("under sections 1956(a) and 1957 of title 18, the", [1957]),
    # No cue, and more items than one list holds.
    ("values 642(b), 651, and 661,", [651, 661]),
    ("at intersections 3(a), 4, and 5, the", [4, 5]),
    (f"sections 1(a), {'651, ' * 63}and 661,", [651] * 63 + [661]),
    # Main's rule stops at these numbers as well.
    ("under section 651, 30 days after", [30]),
    ("sections 651, 661, and 60 percent", [0.6]),
    ("sections 651 plus 661", [661]),
    ("sections 651, $661", [661]),
    ("sections 871(a) and 881 (relating to certain income)", [881]),
]


@pytest.mark.parametrize(("text", "expected"), KEPT)
def test_quantities_stay_demanded(monkeypatch, text, expected):
    values, records, _ = read(text)
    assert values == expected
    assert records == []
    assert read_without_the_rules(monkeypatch, text) == expected


@pytest.mark.parametrize(
    "text",
    [
        # 26 U.S.C. 58 and 55.
        "the adjustments of sections 56 and 57 shall apply.",
        "this section and sections 57 and 58 shall apply in determining net "
        "investment income",
        "sections 101 through 105 of this title",
        # The citation rule reads no demand here, not even the title's 18.
        "sections 1956 and 1957 of title 18",
        "sections 3101 and 3111 with respect to",
        "sections 1485 and 1490m of this title",
        "sections 1-3",
        "section 1, 2 and 3",
        "sections 1 and 55— (A) if such taxpayer",
        "sections 401 and 403 of the Social Security Act",
        "sections 642(b) and 643(c) allowable",
        "section 642(b) or 643(c) allowable",
        # These quantities were free before, too.
        "sections 651, 3 dependents",
        "section 651, 30.",
    ],
)
def test_numbers_that_the_citation_rule_removes_stay_removed(monkeypatch, text):
    assert read_without_the_rules(monkeypatch, text) == []
    assert read(text)[0] == []


def test_a_decimal_closes_no_list():
    # The citation rule takes the 6 of 6.5, so the evaluation adds the 0.5.
    text = "sections 642(b), 651, and 6.5."
    assert evaluate(text) == ([0.5, 6.5, 651], [])


def test_a_number_after_a_released_list_stays_demanded():
    text = f"{DEDUCTIONS} reduced by $300 and 2 percent"
    assert read(text)[0] == [0.02, 300]


@pytest.mark.parametrize("path", ["us-ny/statute/26/67", "us/regulation/26/67"])
def test_other_corpora_keep_every_demand(path):
    assert read(DEDUCTIONS, path)[0] == [651, 661]


def test_records_come_back_in_source_order():
    text = (
        "Rules: 1) Report the tax under sections 642(b), 651, and 661; 2) Keep "
        "records 1 1 So in original. of it; 3) Pay."
    )
    values, records, analysis_records = read(text)
    assert values == []
    spans = [r["span"] for r in records]
    assert spans == sorted(spans)
    assert [text[slice(*span)] for span in spans] == [
        *("1", "651", "661"),
        *("2", "1", "1", "3"),
    ]
    assert records == analysis_records
    # Each record also gives the words that prove the release.
    assert records[1]["text"] == "sections 642(b), 651, and 661"
    assert records[4]["text"] == "1 1 So in original."
