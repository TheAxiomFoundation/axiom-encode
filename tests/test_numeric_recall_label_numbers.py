"""A number that a module lists as a label leaves numeric recall only when the source
prints it in the closed form of its kind.

The source texts are synthetic; many follow the wording of a public manual page.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.harness import evals
from axiom_encode.harness import numeric_recall_label_numbers as label_numbers
from axiom_encode.harness import running_header_witness as witness
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    ValidatorPipeline,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

MANUAL = "us-zz/manual/dhs/snap/24-06/page-9"
VEHICLES = "us-zz/manual/dcf/keesm/keesm5500/block-1"
SECTION = "us-zz/manual/dhhs/fns/fns-340-deductions/page-1"
RULE = "us-zz/regulation/106-cmr/365/180"
UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
REFUSED = "complete-source-unit:numeric-recall/label-number-refused"
LISTED = "complete-source-unit:numeric-recall/label-numbers-listed"


def _module(entries: object) -> str:
    module = {} if entries is None else {"label_numbers": entries}
    return yaml.safe_dump({"format": "rulespec/v1", "module": module, "rules": []})


def _counted(source: str, path: str, entries: object = None) -> list[float]:
    """The numbers that the encode eval's occurrence count asks for."""

    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=path,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
            ),
            rulespec_content=_module(entries),
        )
    )


def _issues(source: str, path: str, entries: object = None) -> list:
    return list(
        sc.analyze_complete_source_unit(
            _module(entries),
            source,
            corpus_citation_path=path,
            test_cases=None,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile="legacy"
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
        ).issues
    )


def _of(check: str, issues: list) -> list:
    return [issue for issue in issues if getattr(issue, "check", None) == check]


def _unnamed(source: str, path: str, entries: object = None) -> set[float]:
    """The values that the complete-source check asks for."""

    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in _of(UNNAMED, _issues(source, path, entries))
    }


def _ready_entries(source: str, path: str) -> list[dict]:
    """The list that the finding prints for a module without one."""

    text = "\n".join(_of(UNNAMED, _issues(source, path)))
    if "\nmodule:\n" not in text:
        return []
    lines = text.split("\nmodule:\n", 1)[1].split("\n")
    block = [line for line in lines if line.startswith("  ")]
    return yaml.safe_load("module:\n" + "\n".join(block))["module"]["label_numbers"]


def _judged(source: str, entries: object, path: str) -> tuple[list, list]:
    found = label_numbers.read_label_list(
        source, _module(entries), corpus_citation_path=path
    )
    return list(found.held), found.refused


def _entry(kind: str, number: object, quote: str) -> dict:
    return {"kind": kind, "number": number, "quote": quote}


# (kind, path, source, the numbers let go, the numbers that stay asked for)
RELEASED = {
    "a section before its title": (
        "section_number",
        SECTION,
        "FNS 340 DEDUCTIONS August 4, 2026\n340.01 REQUIREMENT Apply these. "
        "340.02 Standard Deduction Allow $209.",
        [340.01, 340.02],
        [209],
    ),
    "a section of the chapter that the page names": (
        "section_number",
        "us-zz/manual/dss/snap/page-448",
        "Appendix: Chapter 10 Resource Standards 10.1 Uniform Standards for SNAP The "
        "limit is $3000.",
        [10.1],
        [3000],
    ),
    "a section with a dash": (
        "section_number",
        VEHICLES,
        "5500 - Vehicles\nOne vehicle is exempt up to $4650.",
        [5500],
        [4650],
    ),
    "a later section of one part": (
        "section_number",
        RULE,
        "Use the standards in 106 CMR 364.950 and 364.970 (TAFDC only). Pay $16.",
        [364.97],
        [16],
    ),
    "an appendix": (
        "part_number",
        MANUAL,
        "Appendix 2: Resource Standards. The limit is $3000.",
        [2],
        [3000],
    ),
    "a change notice": (
        "notice_number",
        RULE,
        "CHANGE NO. 12-18\nPay $44.",
        [12, 18],
        [44],
    ),
    "a letter": (
        "notice_number",
        RULE,
        "LETTER NO: 01-23\nPay $44.",
        [1, 23],
        [44],
    ),
    "a release and its month": (
        "notice_number",
        RULE,
        "SR 26-26 Dated 10/26 Release # 26-3 Pay $44.",
        [3, 10, 26, 26, 26],
        [44],
    ),
    "a copyright year": (
        "print_date",
        RULE,
        "Copyright 2026 by the agency. Pay $44.",
        [2026],
        [44],
    ),
    "the month of an edition": (
        "print_date",
        RULE,
        "A substance listed in 21 U.S.C. 812 (12/2018) counts. Pay $44.",
        [12, 2018],
        [44],
    ),
    "the year of an act behind its short name": (
        "citation_number",
        RULE,
        "Payments under the LIHEAA of 1981 count. Pay $44.",
        [1981],
        [44],
    ),
    "a session law": (
        "citation_number",
        RULE,
        "As changed by Pub. L. 119-21, 139 Stat. 72 (2025), pay $44.",
        [72, 139, 2025],
        [44],
    ),
    "the day of a law in its citation": (
        "citation_number",
        RULE,
        "The Child Nutrition Act (P.L. 100-435, Section 501, 9/19/88) applies. Pay $44.",
        [19, 88],
        [44],
    ),
}


@pytest.mark.parametrize("name", RELEASED)
def test_the_ready_list_lets_go_the_labels_and_nothing_else(name):
    """The list that the finding prints frees the labels of both number checks, and
    only them; without the list both ask."""

    kind, path, source, labels, values = RELEASED[name]
    entries = _ready_entries(source, path)
    assert {entry["kind"] for entry in entries} >= {kind}
    counted, listed = _counted(source, path), _counted(source, path, entries)
    assert set(labels) <= set(counted)
    assert listed == values
    assert sorted(counted) == sorted([*labels, *values])
    assert set(labels) <= _unnamed(source, path)
    assert _unnamed(source, path, entries) == set(values)
    assert not _of(REFUSED, _issues(source, path, entries))


def _labels(source: str, path: str) -> list[tuple[str, str]]:
    return [
        (label.kind, label.printed)
        for label in label_numbers.printed_label_numbers(
            source, corpus_citation_path=path
        )
    ]


def test_every_kind_has_a_case():
    """The list and page numbers have tests of their own below."""

    assert {kind for kind, *_rest in RELEASED.values()} == set(label_numbers.KINDS) - {
        "list_number",
        "page_number",
    }


# -- list numbers: whole lines only -----------------------------------------------

LIST = (
    "What to do:\n1. Report changes;\n2. Sign the form;\n3. Send it back.\n\nPay $45."
)


def test_a_list_whose_items_open_their_lines_is_proven():
    assert _labels(LIST, MANUAL) == [("list_number", str(n)) for n in (1, 2, 3)]
    # The words behind the list belong to no item.
    assert _labels(LIST + " A household of 2.", MANUAL) == _labels(LIST, MANUAL)


@pytest.mark.parametrize(
    "source",
    [
        # In running text, whatever stands around the numbers.
        "What to do: 1. Report changes; 2. Sign the form; 3. Send it back.",
        "What to do:\n1. Report changes; 2. Sign the form;\n3. Send it back.",
        # A gap, another start, a stray number, a single item.
        "What to do:\n1. Report changes;\n3. Send it back.",
        "What to do:\n2. Sign the form;\n3. Send it back.",
        "What to do:\n1. Report changes;\n2. Sign the form;\n7. Send it back.",
        "What to do:\n1. Report changes;",
        # The true 2 is missing, and an amount stands in its place.
        "Rules:\n1. Deny the application when it reaches\n2. Send notice.\n3. File it.",
        "Rules:\n1. Deny applications when household size reaches 2. Send notice.\n"
        "2. File a copy.",
        "The highest is\n1. Report changes;\n2. Sign the form.",
        "What to do\n1. Report changes;\n2. Sign the form.",
        # Keys of a table, named in the line above or in an item.
        "Adults in residence:\n1. basic grant;\n2. enhanced grant.",
        "Household size:\n1. Use the first column;\n2. Use the second column.",
        "Children:\n1. Use the first column;\n2. Use the second column.",
        "Violations:\n1. Send a warning;\n2. Close the case.",
        "What to do:\n1. Use the first column;\n2. Use the column for couples.",
        # An amount or a time in an item.
        "What to do:\n1. Report changes;\n2. Pay $45.",
        "What to do:\n1. Report changes;\n2. Pay 45 on time.",
        "What to do:\n1. Report changes;\n2. Sign the form\nwithin days.",
        "What to do:\n1. Report changes;\n2. Use the maximum.",
        # An item without a letter, and one without its end.
        "What to do:\n1. Report changes;\n2. - - -.",
        "What to do:\n1. Report changes\n2. Sign the form.",
    ],
)
def test_no_other_list_is_proven(source):
    assert _labels(source, MANUAL) == []
    entry = _entry("list_number", 2, "2. Sign the form")
    held, refused = _judged(source, [entry], MANUAL)
    assert not held and len(refused) == 1


def test_every_word_of_people_size_or_amount_takes_the_proof_of_a_list():
    words = (
        "household households people person persons adult adults child children member "
        "members size sizes amount amounts limit limits income percent dollars"
    )
    for word in words.split():
        for source in (
            LIST.replace("What to do", f"What a {word} must do"),
            LIST.replace("Sign the form", f"Sign the {word} form"),
            LIST.replace("Send it back", f"Send it\nto the {word}"),
        ):
            assert _labels(source, MANUAL) == [], source


# -- the page number: alone on its line, with a page beside it ----------------------


@pytest.fixture
def pages():
    """The other pages of the document that a run has bound."""

    bodies: dict[int, str] = {}
    with witness.document_pages_scope(lambda path: bodies):
        yield bodies


FOOT = "Use the next column.\n9"
HEAD = "9\nUse the next column."


@pytest.mark.parametrize("beside", [8, 10])
@pytest.mark.parametrize("source", [FOOT, HEAD])
def test_a_page_number_needs_a_page_beside_it_with_its_own(pages, source, beside):
    assert _labels(source, MANUAL) == []
    pages[beside] = source.replace("9", str(beside))
    assert _labels(source, MANUAL) == [("page_number", "9")]


@pytest.mark.parametrize(
    ("source", "beside"),
    [
        # In a line with words, with a stamp, or not the page of the path.
        ("The highest count is 9", "The highest count is 8"),
        ("The highest count EFFECTIVE JUNE 2026 9", "Use it EFFECTIVE JUNE 2026 8"),
        ("Use the next column.\n10", "Use the next column.\n8"),
        # The page beside it has another number, another place, or none.
        (FOOT, "Use the next column.\n5"),
        (FOOT, "8\nUse the next column."),
        (FOOT, "Use the next column."),
        ("Use the next column.\n9\nmembers", FOOT.replace("9", "8")),
        # A unit in the line below.
        ("9\nmonths is the most.", "8\nmonths is the most."),
    ],
)
def test_no_other_number_at_the_edge_of_a_page_is_its_number(pages, source, beside):
    pages[8] = beside
    assert _labels(source, MANUAL) == []


def test_a_page_number_stays_when_the_pages_are_not_bound():
    assert _labels(FOOT, MANUAL) == []


# -- look-alikes of the other kinds --------------------------------------------------

# (path, source, kind, number, quote): the number is asked for, whatever the list says.
STAYS = {
    "a number of another chapter": (
        SECTION,
        "FNS 340 DEDUCTIONS\nThe factor. 2.5 Federal Poverty Level applies.",
        "section_number",
        2.5,
        "factor. 2.5 Federal Poverty Level",
    ),
    "a section number without a title": (
        SECTION,
        "The base is\n340.10 A of the grant.",
        "section_number",
        340.1,
        "base is 340.10 A of the grant",
    ),
    "a factor in a title": (
        SECTION,
        "Deductions. 340.02 Standard Rate Factor applies.",
        "section_number",
        340.02,
        "Deductions. 340.02 Standard Rate Factor",
    ),
    "a currency behind the number": (
        SECTION,
        "Fee: 340.02 US Dollars",
        "section_number",
        340.02,
        "Fee: 340.02 US",
    ),
    "a currency behind the second word": (
        SECTION,
        "Fee: 340.02 United States Dollars",
        "section_number",
        340.02,
        "Fee: 340.02 United States",
    ),
    "a currency behind a dash": (
        VEHICLES,
        "5500 - Dollars",
        "section_number",
        5500,
        "5500 - Dollars",
    ),
    "a currency sign and blanks before the number": (
        SECTION,
        "Pay. $" + " " * 16 + "340.02 Standard Deduction Of The Grant",
        "section_number",
        340.02,
        "340.02 Standard Deduction",
    ),
    "blanks that fill the window before the number": (
        SECTION,
        "Pay. $" + " " * 90 + "340.02 Standard Deduction Of The Grant",
        "section_number",
        340.02,
        "340.02 Standard Deduction",
    ),
    "an amount behind a citation": (
        RULE,
        "Under 106 CMR 364.950 and 12.50 for each adult.",
        "section_number",
        12.5,
        "and 12.50 for each adult",
    ),
    "a part with an amount behind its colon": (
        MANUAL,
        "Pay under Exhibit 2: 45 for each adult.",
        "part_number",
        2,
        "Pay under Exhibit 2",
    ),
    "a notice that is one number": (
        RULE,
        "CHANGE NO. 12 pays the household.",
        "notice_number",
        12,
        "CHANGE NO. 12 pays",
    ),
    "a month that decides": (
        RULE,
        "Applications filed in (07/2026) are eligible.",
        "print_date",
        "07/2026",
        "filed in (07/2026) are eligible",
    ),
    "a share of an amount": (
        RULE,
        "The county pays Revised 5/2017 of the amount.",
        "print_date",
        "5/2017",
        "Revised 5/2017 of the amount",
    ),
    "a year behind an unknown word": (
        RULE,
        "Payments under the Grant of 1981 count.",
        "citation_number",
        1981,
        "the Grant of 1981 count",
    ),
    "a count before a noun": (
        RULE,
        "The county has 139 members on file.",
        "citation_number",
        139,
        "has 139 members on file",
    ),
}


@pytest.mark.parametrize("name", STAYS)
def test_a_look_alike_stays_asked_for(name):
    """The finding prints no line for it, and a made-up entry is refused."""

    path, source, kind, number, quote = STAYS[name]
    assert all(
        entry["kind"] != kind or str(entry["number"]) != str(number)
        for entry in _ready_entries(source, path)
    )
    entries = [_entry(kind, number, quote)]
    # The quote stands in the source and holds the number, so the form refuses it.
    assert " ".join(quote.split()) in " ".join(source.split())
    assert str(number) in quote
    assert _counted(source, path, entries) == _counted(source, path)
    assert _unnamed(source, path, entries) == _unnamed(source, path) != set()
    (refused,) = _of(REFUSED, _issues(source, path, entries))
    assert "in the form of its kind" in refused


@pytest.mark.parametrize(
    "source",
    [
        "Applications received after 09-23-97 are denied.",
        "Applications received after 09-23-1997 are denied.",
        "Pay from 10/01 through 09/30 of the next year.",
        "The annual limit is 911 service calls. 911 fees apply.",
        "The cost of 911 fees, and taxes.",
        "For help call 2-1-1 toll free.",
        "Leave out Steps 1-10 of the form.",
        "Leave out Steps 1, 2, and 3 of the form.",
        "Who is eligible? 1. Families First recipients; 2. Others.",
    ],
)
def test_a_form_that_reads_a_sentence_is_no_kind(source):
    """A deciding day, a short telephone number, a range of steps and a list in running
    text look like values, so no kind takes them."""

    assert _labels(source, RULE) == []
    assert _ready_entries(source, RULE) == []


# The number of each kind, with room for the print of a value at it.
AT_THE_NUMBER = {
    "list_number": ("Rules:\n1. report it;\n2. sign {0}it{1};\n3. send it.", "2"),
    "section_number": ("Deductions. {0}340.02{1} Standard Deduction Of", "340.02"),
    "part_number": ("See (Appendix {0}2{1}) for it.", "2"),
    "page_number": ("Use the next column.\n{0}1{1}", "1"),
    "notice_number": ("See CHANGE NO. {0}12-18{1} for this.", "12-18"),
    "print_date": ("Copyright {0}2026{1} by the agency.", "2026"),
    "citation_number": ("Paid under the LIHEAA of {0}1981{1} here.", "1981"),
}
SIGNS = [
    ("$", ""),
    ("$ ", ""),
    ("", "%"),
    ("", " %"),
    ("", " percent"),
    ("", " days"),
    ("", "-day"),
    ("", " calendar days"),
    ("", " weeks"),
    ("", " consecutive months"),
    ("", " years old"),
    ("", " and older"),
    ("", " dollars"),
    ("", " per month"),
    ("age ", ""),
    ("aged ", ""),
    ("month ", ""),
]


@pytest.mark.parametrize("sign", SIGNS, ids=[a + "N" + b for a, b in SIGNS])
@pytest.mark.parametrize("kind", label_numbers.KINDS)
def test_a_number_with_the_print_of_a_value_is_refused_whatever_its_kind(
    pages, kind, sign
):
    """A currency or percent sign, `percent`, or a unit of time or age at the number:
    no kind can hold it. Without that print the same text holds."""

    pages[2] = "Use the next column.\n2"
    form, number = AT_THE_NUMBER[kind]
    for print_at_it, holds in ((("", ""), True), (sign, False)):
        source = form.format(*print_at_it)
        entry = _entry(kind, number, " ".join(source.rstrip(".").split()))
        held, refused = _judged(source, [entry], SECTION)
        assert (len(held), len(refused)) == ((1, 0) if holds else (0, 1))
        # Even the shortest quote can't hold: the form doesn't prove the number.
        if not holds and print_at_it[1] not in (" and older", " consecutive months"):
            assert (kind, number) not in _labels(source, SECTION)


def test_the_guard_above_all_kinds_is_the_one_of_the_other_locators(monkeypatch):
    """A form that would take any number still can't take one that main's guard binds."""

    form = label_numbers._patterns(r"(?P<n>(?<![0-9])12(?![0-9]))")
    monkeypatch.setattr(
        label_numbers, "KINDS", {"anything": label_numbers.Kind("any number", form)}
    )
    assert _labels("Take 12 of them.", RULE) == [("anything", "12")]
    for text in (
        *("Take $12 of", "Take 12% of", "Take 12 percent of", "Take 12 months of"),
        *("Take $" + " " * 60 + "12 of", "Take" + " " * 90 + "12 of"),
        *("Take 12" + " " * 90 + "days", "Take 12 members of", "Take 12 dollars of"),
    ):
        assert _labels(text, RULE) == [], text
    monkeypatch.setattr(sc, "_us_locator_is_bound", lambda *args: False)
    assert _labels("Take $12 of", RULE) == [("anything", "12")]


def test_a_number_that_is_a_label_and_an_amount_stays_asked_for_at_the_amount():
    source = "Appendix 2: Rules. Up to 2 adults can sign, and 2 witnesses."
    entries = _ready_entries(source, MANUAL)
    assert _counted(source, MANUAL) == [2, 2, 2]
    assert _counted(source, MANUAL, entries) == [2, 2]
    assert _unnamed(source, MANUAL, entries) == {2}


def test_an_entry_frees_only_the_places_of_its_quote():
    source = "See (Appendix 2) for rent. Look at (Appendix 2) for heat."
    entry = _entry("part_number", 2, "Appendix 2) for rent")
    assert _counted(source, MANUAL, [entry]) == [2]
    # In two places at once, both hold: each is proven by itself.
    both = [_entry("part_number", 2, "Appendix 2) for")]
    assert _counted(source, MANUAL, both) == []
    # One of the two places is no label.
    source = "See (Appendix 2) for rent. The most is (2) for heat."
    entry = _entry("part_number", 2, "2) for")
    held, refused = _judged(source, [entry], MANUAL)
    assert not held and "in the form of its kind" in refused[0][2]


FORM = "size 4. See (Appendix 2) for the form. Pay $45 a month."


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("2", "exactly `kind`, `number` and `quote`"),
        ({"kind": "part_number", "number": 2}, "exactly `kind`, `number` and `quote`"),
        (
            {**_entry("part_number", 2, "Appendix 2) for"), "note": "a label"},
            "exactly `kind`, `number` and `quote`",
        ),
        (_entry("footnote", 2, "Appendix 2) for"), "`kind` is one of"),
        (_entry("section_number", 2, "Appendix 2) for"), "in the form of its kind"),
        (_entry("part_number", 3, "Appendix 2) for"), "in the form of its kind"),
        (_entry("part_number", True, "Appendix 2) for"), "in the form of its kind"),
        (_entry("part_number", 2, "Appendix 2) of"), "doesn't stand in the source"),
        (_entry("part_number", 2, "2)"), "holds no word"),
        (_entry("part_number", 2, 2), "holds no word"),
        (_entry("part_number", 2, "Appendix 2) for the form. Pay $45"), "also holds"),
        (_entry("part_number", 2, "size 4. See (Appendix 2) for"), "also holds"),
    ],
)
def test_an_entry_that_does_not_hold_is_a_finding(entry, reason):
    good = _entry("part_number", 2, "(Appendix 2) for the form")
    assert not _of(REFUSED, _issues(FORM, MANUAL, [good]))
    issues = _issues(FORM, MANUAL, [entry])
    (refused,) = _of(REFUSED, issues)
    assert reason in refused and not _of(LISTED, issues)
    assert _counted(FORM, MANUAL, [entry]) == _counted(FORM, MANUAL)


@pytest.mark.parametrize(
    "written",
    [_entry("part_number", 2, "Appendix 2) for"), "Appendix 2", 2, {}, "", False],
)
def test_a_field_that_is_no_list_is_a_finding(written):
    """One entry without its list frees nothing, and it says so."""

    (refused,) = _of(REFUSED, _issues(FORM, MANUAL, written))
    assert "is a list" in refused and refused.subject.field == label_numbers.FIELD
    assert _counted(FORM, MANUAL, written) == _counted(FORM, MANUAL)


def test_a_repeated_entry_is_named():
    first = _entry("part_number", 2, "Appendix 2) for")
    for second in (first, _entry("part_number", 2, "See (Appendix 2) for")):
        issues = _issues(FORM, MANUAL, [first, second])
        (refused,) = _of(REFUSED, issues)
        assert "entry [0] names already" in refused
        assert refused.subject.field == f"{label_numbers.FIELD}[1]"
        assert _counted(FORM, MANUAL, [first, second]) == [4, 45]


def test_a_number_is_written_as_printed_or_as_its_value():
    source = "Deductions. 340.10 Standard Deduction Of The Grant"
    for number in (340.1, "340.10"):
        entry = _entry("section_number", number, "340.10 Standard Deduction")
        assert _counted(source, SECTION, [entry]) == []
    entry = _entry("section_number", "340.1", "340.10 Standard Deduction")
    assert _counted(source, SECTION, [entry]) == [340.1]


def test_a_unit_outside_the_us_has_no_label_numbers():
    source = "See (Appendix 2) for the form."
    path = "uk/legislation/uksi/2013/376/regulation/9"
    assert not label_numbers.printed_label_numbers(source, corpus_citation_path=path)
    held, refused = _judged(source, [_entry("part_number", 2, "Appendix 2) for")], path)
    assert not held and len(refused) == 1


@pytest.mark.parametrize("entries", [None, []])
def test_a_module_without_a_list_keeps_its_findings(monkeypatch, entries):
    """Without a list the findings are main's, up to the ready list at the end of one:
    the same checks, the same values, the same places."""

    source = "See (Appendix 2) for the form. Up to 3 adults can sign.\nPay $45."
    found = _issues(source, MANUAL, entries)
    counted = _counted(source, MANUAL, entries)
    monkeypatch.setattr(sc, "label_number_discharges", lambda *args, **kwargs: ())
    monkeypatch.setattr(sc, "label_number_issues", lambda *args, **kwargs: [])
    monkeypatch.setattr(sc, "ready_list", lambda *args, **kwargs: "")
    plain = _issues(source, MANUAL, entries)
    assert counted == _counted(source, MANUAL, entries) == [2, 3, 45]
    assert len(found) == len(plain)
    for with_forms, without in zip(found, plain):
        assert with_forms.partition("\nThe source prints some")[0] == without
        for name in ("check", "subject", "expected", "found"):
            assert getattr(with_forms, name, None) == getattr(without, name, None)
    longer = [issue for issue, without in zip(found, plain) if issue != without]
    assert len(longer) == 1 and longer[0].check == UNNAMED


# -- what the reviewer sees ------------------------------------------------------------


def _prompt(issues: list) -> str:
    return checks.advisory_review_context(
        checks.advisory_issue_records(issues), source_in_prompt=True
    )


def test_the_reviewer_sees_each_listed_number_in_its_line():
    source = "CHANGE NO. 12-18 See (Appendix 2) for it.\nThe fee is $45."
    issues = _issues(source, MANUAL, _ready_entries(source, MANUAL))
    (listed,) = _of(LISTED, issues)
    blocking, advisory = checks.partition_by_enforcement(issues)
    assert listed in advisory and listed not in blocking
    assert "Is any of these numbers an amount, a limit, an age, a share or a time?" in (
        listed
    )
    # `12-18` holds two numbers, so three are listed.
    assert listed.found == "3 listed numbers"
    line = "`CHANGE NO. 12-18 See (Appendix 2) for it.`"
    assert (
        "12 and 18 (the number of a change notice, a transmittal or a release, "
        f"characters 11:16): {line}"
    ) in listed
    assert (
        f"2 (the number of an appendix or an attachment, characters 31:32): {line}"
        in listed
    )
    assert line in _prompt(issues)
    # It comes first, so other findings can't push it out of the prompt.
    assert issues[0] is listed


@pytest.mark.parametrize("count", [1, 40, 400])
def test_a_reviewer_sees_a_long_list_whole_or_the_list_frees_nothing(count):
    """Equal lines keep their places, and no number is dropped on the way to the prompt."""

    source = "\n".join(["See (Appendix 2) for the form."] * count)
    entry = _entry("part_number", 2, "See (Appendix 2) for the form")
    issues = _issues(source, MANUAL, [entry])
    shown = _prompt(issues).count("(the number of an appendix")
    if count == 400:
        assert shown == 0
        assert "more than a reviewer" in _of(REFUSED, issues)[0]
        assert _counted(source, MANUAL, [entry]) == [2] * count
    else:
        assert shown == count and not _of(REFUSED, issues)
        assert _counted(source, MANUAL, [entry]) == []


def test_the_ready_list_names_a_number_once():
    """A quote that also stands in a longer one frees both places, so one line does."""

    source = "See Appendix 2: Rules apply. Then Appendix 2: Rules apply here again."
    entries = _ready_entries(source, MANUAL)
    assert _counted(source, MANUAL) == [2, 2]
    assert _counted(source, MANUAL, entries) == []
    assert not _of(REFUSED, _issues(source, MANUAL, entries))
    # The same page twice: equal quotes.
    source = "\n".join(["See (Appendix 2) for the form."] * 3)
    assert len(_ready_entries(source, MANUAL)) == 1


def test_the_ready_list_is_bounded(monkeypatch):
    """A window without a whole word gives no line, and a page with more labels than a
    list can hold gives none, without judging one of them."""

    source = "x" * 225 + "(Appendix 2)" + "y" * 225
    assert _labels(source, MANUAL) == [("part_number", "2")]
    assert _ready_entries(source, MANUAL) == []

    def no_judgment(*args):
        raise AssertionError("a line was judged")

    monkeypatch.setattr(label_numbers, "_judge", no_judgment)
    many = "(Appendix 2) a. " * 4000
    assert (
        label_numbers.ready_list(many, "", [(10, 11)], corpus_citation_path=MANUAL)
        == ""
    )


def test_a_quote_that_stands_in_many_places_reads_the_labels_once(monkeypatch):
    """The work grows with the page, not with its square."""

    looked = 0
    inside = label_numbers._Labels.inside

    def counted(self, start, end):
        nonlocal looked
        found = inside(self, start, end)
        looked += len(found)
        return found

    monkeypatch.setattr(label_numbers._Labels, "inside", counted)
    entry = _entry("part_number", 2, "(Appendix 2) a")
    for count in (100, 1000):
        looked = 0
        _judged("(Appendix 2) a. " * count, [entry], MANUAL)
        assert 0 < looked < 40 * count


# -- a retry ---------------------------------------------------------------------------


def _pair(name: str, **module) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"summary": "A page.", **module},
            "rules": [{"name": name, "kind": "parameter", "versions": []}],
        }
    )


@pytest.mark.parametrize("keep_omitted", [False, True])
@pytest.mark.parametrize(
    ("answered", "expected", "label"),
    [
        ({}, ["old"], "key:module.label_numbers"),
        ({"label_numbers": ["new"]}, ["new"], None),
        ({"label_numbers": []}, [], None),
        ({"label_numbers": None}, None, "removed_key:module.label_numbers"),
    ],
)
def test_a_partial_answer_keeps_the_list_unless_it_writes_or_removes_it(
    tmp_path, answered, expected, label, keep_omitted
):
    rulespec_file = tmp_path / "page-9.yaml"
    rulespec_file.write_text(_pair("limit", **answered))
    labels = evals._overlay_validation_retry_candidate(
        rulespec_file,
        artifact_root=tmp_path,
        candidate=evals.ValidationRetryCandidate(
            rulespec=_pair("fee", label_numbers=["old"])
        ),
        keep_omitted=keep_omitted,
    )
    module = yaml.safe_load(rulespec_file.read_text())["module"]
    assert module.get("label_numbers") == expected
    # An explicit null leaves no key behind.
    assert ("label_numbers" in module) is (expected is not None)
    assert [item for item in labels if "label_numbers" in item] == (
        [label] if label else []
    )


def test_a_new_list_answers_a_finding_only_if_it_frees_an_unnamed_number(tmp_path):
    source = "See (Appendix 2) for rent and (Appendix 3) for heat. Pay $45."
    two = _entry("part_number", 2, "Appendix 2) for rent")
    three = _entry("part_number", 3, "Appendix 3) for heat")
    wrong = _entry("part_number", 45, "Pay $45")
    named = [{"name": "two", "versions": [{"formula": 2}]}]

    def answers(before, after, rules=()):
        texts = [
            yaml.safe_dump(
                {
                    "format": "rulespec/v1",
                    "module": {} if entries is None else {"label_numbers": entries},
                    "rules": list(rules),
                }
            )
            for entries in (before, after)
        ]
        return evals._label_numbers_answer_a_finding(
            *texts,
            source_text=source,
            corpus_citation_path=MANUAL,
            policy_repo_root=tmp_path,
        )

    assert answers(None, [two])
    assert answers([two], [two, three])
    # A rule names the 2 already, so the list frees nothing that a finding asks for.
    assert not answers(None, [two], named)
    assert answers(None, [two, three], named)
    # A refused entry frees nothing.
    assert not answers(None, [wrong])
    assert not answers([two], [two, wrong])
    # Taking an entry away or changing one is a change of its own.
    assert answers([two, wrong], [two])
    assert answers([two], None)
    assert answers([wrong], [two])


# -- the engine ------------------------------------------------------------------------


def test_the_pinned_engine_compiles_a_module_with_the_list(real_engine, tmp_path):
    """The engine doesn't read the list: the module compiles to the same program."""

    compiled = []
    for name, entries in (("plain", None), ("listed", [_entry("part_number", 2, "a")])):
        root = tmp_path / name / "rulespec-us" / "us"
        rules_file = root / "policies/usda/snap/page-2.yaml"
        rules_file.parent.mkdir(parents=True)
        module = {} if entries is None else {"label_numbers": entries}
        rules_file.write_text(
            yaml.safe_dump(
                {
                    "format": "rulespec/v1",
                    "module": {"summary": "A page.", **module},
                    "rules": [
                        {
                            "name": "fee",
                            "kind": "parameter",
                            "dtype": "Money",
                            "unit": "USD",
                            "versions": [
                                {"effective_from": "2026-10-01", "formula": "45"}
                            ],
                        }
                    ],
                }
            )
        )
        pipeline = ValidatorPipeline(
            root, real_engine.root, local_corpus_release=None, enable_oracles=False
        )
        result, payload = pipeline._compile_rulespec_to_artifact(
            rules_file, tmp_path / name / "compiled.json"
        )
        assert result.returncode == 0, result.stderr
        assert isinstance(payload, dict)
        compiled.append(payload)
    assert compiled[0] == compiled[1]
