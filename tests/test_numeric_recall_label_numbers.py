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
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

MANUAL = "us-zz/manual/dhs/snap/24-06/page-9"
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
                extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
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
                extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile="en-US"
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


def _entry(kind: str, number: object, quote: str) -> dict:
    return {"kind": kind, "number": number, "quote": quote}


# (kind, path, source, the numbers let go, the numbers that stay asked for)
RELEASED = {
    "items after a stop": (
        "list_number",
        MANUAL,
        "Who is eligible? 1. Households with SSI recipients; 2. Families First "
        "recipients; 3. Or, a combination of both. Pay $45.",
        [1, 2, 3],
        [45],
    ),
    "items without a stop": (
        "list_number",
        MANUAL,
        "Verify the following: 1. Resources 2. Social Security Number 3. Sponsored "
        "Alien Information 4. Residency",
        [1, 2, 3, 4],
        [],
    ),
    "items joined by commas": (
        "list_number",
        MANUAL,
        "They are eligible if they: 1. file for SSI, 2. file for TCA, or 3. are SFUs "
        "that receive RAP. The limit is $12.",
        [1, 2, 3],
        [12],
    ),
    "items with a bracket": (
        "list_number",
        MANUAL,
        "Consider: 1) reason for the account and 2) account activity (deposits) and "
        "3) the person responsible. A fee of $7 applies.",
        [1, 2, 3],
        [7],
    ),
    "a second list on the page": (
        "list_number",
        MANUAL,
        "G. Shelters 1. A shelter must meet a definition. 2. Residents apply for "
        "themselves. H. Homeless Meals 1. Meals are allowed. 2. Pay $3 for each.",
        [1, 1, 2, 2],
        [3],
    ),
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
        "us-zz/manual/dcf/keesm/keesm5500/block-1",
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
    "a range of steps": (
        "part_number",
        MANUAL,
        "In Steps 1-10 leave amounts in dollars. Subtract $198.",
        [1, 10],
        [198],
    ),
    "the page's own number at its foot": (
        "page_number",
        "us-zz/manual/dhs/snap/600-standards/page-3",
        "Telephone Standard $42 REVISED AUGUST 2026 3",
        [3],
        [42],
    ),
    "an emergency number in a fee's name": (
        "telephone_number",
        RULE,
        "The cost of 911 fees, and taxes; a service fee of $5.",
        [911],
        [5],
    ),
    "a number to call": (
        "telephone_number",
        RULE,
        "For help call 2-1-1 toll free. The fee is $5.",
        [1, 1, 2],
        [5],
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
    "a day with hyphens": (
        "calendar_day",
        RULE,
        "A person who, after 09-23-97, was convicted. Pay $44.",
        [9, 23, 97],
        [44],
    ),
    "a span of days": (
        "calendar_day",
        RULE,
        "The fiscal year goes from 10/01 through 09/30 of the next. Pay $44.",
        [1, 9, 10, 30],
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


def test_every_kind_has_a_case():
    assert {kind for kind, *_rest in RELEASED.values()} == set(label_numbers.KINDS)


# (path, source, kind, number, quote): the number is asked for, whatever the list says.
STAYS = {
    # The series.
    "an amount among the labels": (
        MANUAL,
        "Rules: 1. The size limit of adults reaches 2. 2. Report changes; 3. Sign.",
        "list_number",
        2,
        "reaches 2. 2. Report changes",
    ),
    "a number behind a word that binds it": (
        MANUAL,
        "Rules: 1. Report changes; 2. Sign. The most a household can hold is 3. It must",
        "list_number",
        3,
        "hold is 3. It must",
    ),
    "a number at the end of a lower-case item": (
        MANUAL,
        "Rules: 1. The number of adults reaches 2. The county then reports",
        "list_number",
        2,
        "adults reaches 2. The county",
    ),
    "a number behind a colon": (
        MANUAL,
        "Rules: 1. Report changes. 2. Members allowed: 3. The county decides.",
        "list_number",
        3,
        "allowed: 3. The county",
    ),
    "a series with a gap": (
        MANUAL,
        "Rules: 1. Report changes; 2. Sign the form; 4. Send it back.",
        "list_number",
        4,
        "the form; 4. Send it",
    ),
    "a series that doesn't start at 1": (
        MANUAL,
        "in this chapter. 6. Report changes; 7. Sign the form.",
        "list_number",
        6,
        "chapter. 6. Report changes",
    ),
    "a single number": (
        MANUAL,
        "Rules: 1. Report changes.",
        "list_number",
        1,
        "Rules: 1. Report changes",
    ),
    "a count in brackets": (
        MANUAL,
        "Rules: (1) report changes and count adults (2) and children for the grant.",
        "list_number",
        "2",
        "count adults (2) and children",
    ),
    "a name with a number in brackets": (
        MANUAL,
        "Guam Alaska (Rural 1) Alaska (Rural 2) Hawaii",
        "list_number",
        2,
        "Alaska (Rural 2) Hawaii",
    ),
    "keys of a table of sizes": (
        MANUAL,
        "Number of adults: 1. allow the basic grant, 2. use the couple's grant.",
        "list_number",
        2,
        "grant, 2. use the couple's",
    ),
    "keys of a table of violations": (
        MANUAL,
        "Penalties for each violation: 1. warning, 2. suspension, 3. removal.",
        "list_number",
        2,
        "warning, 2. suspension",
    ),
    "numbers that count the items": (
        MANUAL,
        "Couples: 1. adult; 2. adults; 3. adults",
        "list_number",
        2,
        "adult; 2. adults",
    ),
    "one template with different terms": (
        MANUAL,
        "Results: 1. Barred for 12 months. 2. Barred for 24 months. 3. Barred for good.",
        "list_number",
        3,
        "3. Barred for good",
    ),
    "items that open with a quantity": (
        MANUAL,
        "Results: 1. three members, 2. six members, 3. ten members.",
        "list_number",
        2,
        "members, 2. six members",
    ),
    # Sections.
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
    "a rate in a title": (
        SECTION,
        "Deductions. 340.02 Standard Rate Factor applies.",
        "section_number",
        340.02,
        "Deductions. 340.02 Standard Rate Factor",
    ),
    "an amount behind a citation": (
        RULE,
        "Under 106 CMR 364.950 and 12.50 for each adult.",
        "section_number",
        12.5,
        "and 12.50 for each adult",
    ),
    # Whole patterns.
    "a part with an amount behind its colon": (
        MANUAL,
        "Pay under Exhibit 2: 45 for each adult.",
        "part_number",
        2,
        "Pay under Exhibit",
    ),
    "steps that go on": (
        MANUAL,
        "Leave out Steps 1-10 and 12 of the form.",
        "part_number",
        "1-10",
        "Leave out Steps 1-10 and",
    ),
    "another number at the foot": (
        "us-zz/manual/dhs/snap/600-standards/page-3",
        "Members in the household REVISED AUGUST 2026 4",
        "page_number",
        4,
        "household REVISED AUGUST 2026 4",
    ),
    "a count of 911": (
        RULE,
        "There are 911 households in the county.",
        "telephone_number",
        911,
        "There are 911 households in",
    ),
    "a ratio": (
        RULE,
        "The county must split the cost 2-1-1 with the tribe.",
        "telephone_number",
        "2-1-1",
        "split the cost 2-1-1 with",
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
    "three sizes": (
        RULE,
        "The sizes are 10-12-14 for adults.",
        "calendar_day",
        "10-12-14",
        "sizes are 10-12-14 for adults",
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
    assert _counted(source, path, entries) == _counted(source, path)
    assert _unnamed(source, path, entries) == _unnamed(source, path) != set()
    assert len(_of(REFUSED, _issues(source, path, entries))) == 1


# The number of each kind, with room for the print of a value at it.
AT_THE_NUMBER = {
    "list_number": ("Rules: 1. report changes, {0}2{1}. sign it, 3. send it.", "2"),
    "section_number": ("Deductions. {0}340.02{1} Standard Deduction Of", "340.02"),
    "part_number": ("Leave out Steps {0}1-10{1} here.", "1-10"),
    "page_number": ("The household REVISED AUGUST 2026 {0}1{1}", "1"),
    "telephone_number": ("For help call {0}2-1-1{1} toll free.", "2-1-1"),
    "notice_number": ("See CHANGE NO. {0}12-18{1} for this.", "12-18"),
    "print_date": ("Copyright {0}2026{1} by the agency.", "2026"),
    "citation_number": ("Paid under the LIHEAA of {0}1981{1} here.", "1981"),
    "calendar_day": ("Convicted after {0}09-23-1997{1} here.", "09-23-1997"),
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
    ("", " dollars"),
    ("", " per month"),
    ("age ", ""),
    ("aged ", ""),
    ("month ", ""),
]


@pytest.mark.parametrize("sign", SIGNS, ids=[a + "N" + b for a, b in SIGNS])
@pytest.mark.parametrize("kind", label_numbers.KINDS)
def test_a_number_with_the_print_of_a_value_is_refused_whatever_its_kind(kind, sign):
    """A currency or percent sign, `percent`, or a unit of time or age at the number:
    no kind can hold it. Without that print the same text holds."""

    form, number = AT_THE_NUMBER[kind]
    for print_at_it, holds in ((("", ""), True), (sign, False)):
        source = form.format(*print_at_it)
        entry = _entry(kind, number, " ".join(source.rstrip(".").split()))
        held, refused = label_numbers.listed_label_numbers(
            source, _module([entry]), corpus_citation_path=SECTION
        )
        assert (len(held), len(refused)) == ((1, 0) if holds else (0, 1))


@pytest.mark.parametrize(
    "sign", [("$", ""), ("", "%"), ("", " percent"), ("", " months"), ("aged ", "")]
)
def test_the_rule_above_all_kinds_alone_refuses(monkeypatch, sign):
    """A form that would take any number still can't take one with a value's print."""

    form = label_numbers._patterns(r"(?P<n>(?<![0-9])12(?![0-9]))")
    monkeypatch.setattr(
        label_numbers, "KINDS", {"anything": label_numbers.Kind("any number", form)}
    )
    for text, count in (("Take 12 of them.", 1), (f"Take {sign[0]}12{sign[1]} of", 0)):
        labels = label_numbers.printed_label_numbers(text, corpus_citation_path=RULE)
        assert len(labels) == count


def test_a_number_that_is_a_label_and_an_amount_stays_asked_for_at_the_amount():
    source = (
        "Rules: 1. report changes, 2. sign the form, 3. send it. Up to 2 adults can "
        "sign, and 2 witnesses."
    )
    entries = _ready_entries(source, MANUAL)
    assert _counted(source, MANUAL) == [1, 2, 2, 2, 3]
    assert _counted(source, MANUAL, entries) == [2, 2]
    assert _unnamed(source, MANUAL, entries) == {2}


def test_an_entry_frees_only_the_place_of_its_quote():
    source = "Meals 1. report, 2. sign the form. Rent 1. pay it, 2. sign the lease."
    entries = [_entry("list_number", 2, "2. sign the form")]
    assert _counted(source, MANUAL, entries) == [1, 1, 2]
    # In two places at once, both hold: each is proven by itself.
    both = [_entry("list_number", 2, "2. sign the")]
    assert _counted(source, MANUAL, both) == [1, 1]
    # One of the two places is no label.
    source += " The most is 2. sign the note."
    refused = _of(REFUSED, _issues(source, MANUAL, both))
    assert len(refused) == 1 and _counted(source, MANUAL, both) == [1, 1, 2, 2, 2]


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("2", "exactly `kind`, `number` and `quote`"),
        ({"kind": "list_number", "number": 2}, "exactly `kind`, `number` and `quote`"),
        (
            {**_entry("list_number", 2, "2. sign the form"), "note": "a label"},
            "exactly `kind`, `number` and `quote`",
        ),
        (_entry("footnote", 2, "2. sign the form"), "`kind` is one of"),
        (_entry("section_number", 2, "2. sign the form"), "in the form of its kind"),
        (_entry("list_number", 3, "2. sign the form"), "in the form of its kind"),
        (_entry("list_number", True, "1. report changes"), "in the form of its kind"),
        (_entry("list_number", 2, "2. sign the lease"), "doesn't stand in the source"),
        (_entry("list_number", 2, "2."), "holds no word"),
        (_entry("list_number", 2, 2), "holds no word"),
        (_entry("list_number", 2, "2. sign the form. Pay $45"), "also holds a sign"),
        (_entry("list_number", 2, "2. sign the form. Pay $45 a month"), "also holds"),
        (_entry("list_number", 2, "size 4 1. report changes, 2. sign"), "also holds"),
    ],
)
def test_an_entry_that_does_not_hold_is_a_finding(entry, reason):
    source = "size 4 1. report changes, 2. sign the form. Pay $45 a month."
    issues = _issues(source, MANUAL, [entry])
    (refused,) = _of(REFUSED, issues)
    assert reason in refused and not _of(LISTED, issues)
    assert _counted(source, MANUAL, [entry]) == _counted(source, MANUAL)


def test_a_number_is_written_as_printed_or_as_its_value():
    source = "Deductions. 340.10 Standard Deduction Of The Grant"
    for number in (340.1, "340.10"):
        entry = _entry("section_number", number, "340.10 Standard Deduction")
        assert _counted(source, SECTION, [entry]) == []
    entry = _entry("section_number", "340.1", "340.10 Standard Deduction")
    assert _counted(source, SECTION, [entry]) == [340.1]


def test_a_list_goes_on_from_the_page_before():
    """The pages beside the unit are read for the series; without them it isn't proven."""

    pages = {
        8: "F. Group Homes 1. homes must register, 2. residents apply in person,",
        9: "Group Homes 3. the home reports changes, 4. staff keep a list.",
    }
    source = pages[9]
    assert _ready_entries(source, MANUAL) == []

    def provider(path):
        return pages

    with witness.document_pages_scope(provider):
        entries = _ready_entries(source, MANUAL)
        assert [entry["number"] for entry in entries] == [3, 4]
        assert _counted(source, MANUAL, entries) == []
        # Two amounts that the page before leaves without their labels.
        pages[8] = "F. Group Homes 1. homes must register,"
        assert _ready_entries(source, MANUAL) == []
        assert _counted(source, MANUAL, entries) == _counted(source, MANUAL)


def test_a_unit_outside_the_us_has_no_label_numbers():
    source = "Rules: 1. Report changes; 2. Sign the form."
    path = "uk/legislation/uksi/2013/376/regulation/9"
    assert not label_numbers.printed_label_numbers(source, corpus_citation_path=path)
    entry = _entry("list_number", 2, "2. Sign the form")
    held, refused = label_numbers.listed_label_numbers(
        source, _module([entry]), corpus_citation_path=path
    )
    assert not held and len(refused) == 1


@pytest.mark.parametrize("entries", [None, []])
def test_a_module_without_a_list_reads_no_label(monkeypatch, entries):
    """A file without the list keeps its findings: no form runs for it."""

    def no_form(*args, **kwargs):
        raise AssertionError("a form ran")

    monkeypatch.setattr(label_numbers, "printed_label_numbers", no_form)
    source = "Rules: 1. report changes, 2. sign the form."
    assert _counted(source, MANUAL, entries) == [1, 2]
    read = functools.partial(
        label_numbers.label_number_issues,
        source,
        _module(entries),
        corpus_citation_path=MANUAL,
        excerpt=sc._numeric_recall_excerpt,
    )
    assert read() == []


# -- what the reviewer sees ------------------------------------------------------------


def test_the_reviewer_sees_each_listed_number_in_its_line():
    source = "Rules: 1. report changes, 2. sign the form.\nThe fee is $45."
    entries = _ready_entries(source, MANUAL)
    issues = _issues(source, MANUAL, entries)
    (listed,) = _of(LISTED, issues)
    blocking, advisory = checks.partition_by_enforcement(issues)
    assert listed in advisory and listed not in blocking
    assert "Is any of these numbers an amount, a limit, an age, a share or a time?" in (
        listed
    )
    line = "`Rules: 1. report changes, 2. sign the form.`"
    assert f"1 (the number of an item in a list): {line}" in listed
    assert f"2 (the number of an item in a list): {line}" in listed
    prompt = checks.advisory_review_context(
        checks.advisory_issue_records(issues), source_in_prompt=True
    )
    assert line in prompt


def test_a_reviewer_sees_a_long_list_whole():
    def items(count):
        # The items differ: a list with one text for all of them is a schedule.
        return " ".join(
            f"{number}. {'bdfghjklmp'[number % 10] * 3} report every change of the "
            "household to the county office in good time,"
            for number in range(1, count + 1)
        )

    count = label_numbers.MOST_LABEL_NUMBERS
    lists = "\n".join(f"Rules: {items(72)}" for _part in range(count // 72))
    issues = _issues(lists, MANUAL, _ready_entries(lists, MANUAL))
    prompt = checks.advisory_review_context(
        checks.advisory_issue_records(issues), source_in_prompt=True
    )
    assert prompt.count("(the number of an item in a list)") == count
    more = f"{lists}\nRules: {items(2)}"
    (refused,) = _of(REFUSED, _issues(more, MANUAL, _ready_entries(more, MANUAL)))
    assert "too many for a reviewer" in refused


# -- a retry ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answered", "expected"),
    [("absent", ["old"]), (["new"], ["new"]), ([], []), (None, None)],
)
def test_a_partial_answer_keeps_the_list_unless_it_writes_one(
    tmp_path, answered, expected
):
    before = {
        "format": "rulespec/v1",
        "module": {"summary": "A page.", "label_numbers": ["old"]},
        "rules": [{"name": "fee", "kind": "parameter", "versions": []}],
    }
    answer = {
        "format": "rulespec/v1",
        "module": {"summary": "A page."},
        "rules": [{"name": "limit", "kind": "parameter", "versions": []}],
    }
    if answered != "absent":
        answer["module"]["label_numbers"] = answered
    rulespec_file = tmp_path / "page-9.yaml"
    rulespec_file.write_text(yaml.safe_dump(answer))
    labels = evals._overlay_validation_retry_candidate(
        rulespec_file,
        artifact_root=tmp_path,
        candidate=evals.ValidationRetryCandidate(rulespec=yaml.safe_dump(before)),
    )
    module = yaml.safe_load(rulespec_file.read_text())["module"]
    assert module.get("label_numbers") == expected
    assert ("label_numbers" in labels) is (answered == "absent")
