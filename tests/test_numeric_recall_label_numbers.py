"""A number that a module lists as a label leaves numeric recall only when the source
prints it in the closed form of its kind.

The source texts are synthetic; many follow the wording of a public manual page.
"""

from __future__ import annotations

import functools
import re

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.harness import evals
from axiom_encode.harness import numeric_recall_label_numbers as label_numbers
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    ValidatorPipeline,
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
    "a later section of one part": (
        "section_number",
        RULE,
        "Use the standards in 106 CMR 364.950 and 364.970 (TAFDC only). Pay $16.",
        [364.97],
        [16],
    ),
    "an appendix before its title": (
        "appendix_number",
        MANUAL,
        "Appendix 2: Resource Standards. The limit is $3000.",
        [2],
        [3000],
    ),
    "an appendix in brackets": (
        "appendix_number",
        MANUAL,
        "Refer to the job aid (Appendix 36). Pay $44.",
        [36],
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
        "As changed by Pub. L. No. 115-245, 132 Stat. 2981, 3118, pay $44.",
        [132, 2981, 3118],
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
    assert {kind for kind, *_rest in RELEASED.values()} == set(label_numbers.KINDS)


# -- look-alikes ---------------------------------------------------------------------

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
    "an appendix with an amount behind its colon": (
        MANUAL,
        "Pay under Appendix 2: 45 for each adult.",
        "appendix_number",
        2,
        "Pay under Appendix 2",
    ),
    "an appendix without a colon or a bracket": (
        MANUAL,
        "Under Appendix 2 adults pay.",
        "appendix_number",
        2,
        "Under Appendix 2 adults pay",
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
        "What to do:\n1. Report changes;\n2. Sign the form.",
        "Use the next column.\n9",
        "CHANGE NO. 12-18 applies.",
        "Copyright 2026 by the agency. Revised 10/2026",
        "5500 - Vehicles",
        "See Exhibit 2: Rules, and Attachment 3) for more.",
    ],
)
def test_what_is_no_kind_has_no_form(source):
    """A deciding day, a short telephone number and a range of steps look like values.
    The other numbers here name something, but no stored page has shown a need."""

    for path in (RULE, MANUAL):
        assert _labels(source, path) == []
        assert _ready_entries(source, path) == []


@pytest.mark.parametrize("kind", label_numbers.KINDS)
@pytest.mark.parametrize(
    ("source", "numbers"),
    [
        ("Minimum ages (in parentheses): section 4.3B(18), section 5C(21).", [18, 21]),
        (
            "Rate as % of pay (shown in parentheses): section 6AA(15), section 6AB(25).",
            [15, 25],
        ),
        ("Deadline (day of June in parentheses): section 4.3B(30).", [30]),
        ("Minimum age under section 4.3B(18)(years).", [18]),
    ],
)
def test_a_value_in_the_brackets_of_a_section_stays(source, numbers, kind):
    """An age, a rate or a day can stand where a paragraph stands: `4.3B(18)`. No entry
    frees it, whatever kind it names and whatever it quotes."""

    quotes = [
        source,
        source.rstrip("."),
        *(part.strip() for part in re.split(r"[:,.](?= |\Z)|under ", source) if part),
    ]
    entries = [
        _entry(kind, written, quote)
        for number in numbers
        for written in (number, str(number), f"({number})")
        for quote in quotes
    ]
    assert _labels(source, RULE) == [] and _ready_entries(source, RULE) == []
    for path in (RULE, MANUAL, SECTION):
        held, refused = _judged(source, entries, path)
        assert not held and len(refused) == len(entries)
        asked = _counted(source, path)
        assert set(numbers) <= set(asked)
        assert _counted(source, path, entries) == asked
        assert _unnamed(source, path, entries) == _unnamed(source, path)


# The number of each kind, with room for the print of a value at it.
AT_THE_NUMBER = {
    "section_number": ("Deductions. {0}340.02{1} Standard Deduction Of", "340.02"),
    "appendix_number": ("See (Appendix {0}2{1}) for it.", "2"),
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
def test_a_number_with_the_print_of_a_value_is_refused_whatever_its_kind(kind, sign):
    """A currency or percent sign, `percent`, or a unit of time or age at the number:
    no kind can hold it. Without that print the same text holds."""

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
    entry = _entry("appendix_number", 2, "Appendix 2) for rent")
    assert _counted(source, MANUAL, [entry]) == [2]
    # In two places at once, both hold: each is proven by itself.
    both = [_entry("appendix_number", 2, "Appendix 2) for")]
    assert _counted(source, MANUAL, both) == []
    # One of the two places is no label.
    source = "See (Appendix 2) for rent. The most is (2) for heat."
    entry = _entry("appendix_number", 2, "2) for")
    held, refused = _judged(source, [entry], MANUAL)
    assert not held and "in the form of its kind" in refused[0][2]


FORM = "size 4. See (Appendix 2) for the form. Pay $45 a month."


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("2", "exactly `kind`, `number` and `quote`"),
        (
            {"kind": "appendix_number", "number": 2},
            "exactly `kind`, `number` and `quote`",
        ),
        (
            {**_entry("appendix_number", 2, "Appendix 2) for"), "note": "a label"},
            "exactly `kind`, `number` and `quote`",
        ),
        (_entry("footnote", 2, "Appendix 2) for"), "`kind` is one of"),
        (_entry("section_number", 2, "Appendix 2) for"), "in the form of its kind"),
        (_entry("appendix_number", 3, "Appendix 2) for"), "in the form of its kind"),
        (_entry("appendix_number", True, "Appendix 2) for"), "in the form of its kind"),
        (_entry("appendix_number", 2, "Appendix 2) of"), "doesn't stand in the source"),
        (_entry("appendix_number", 2, "2)"), "holds no word"),
        (_entry("appendix_number", 2, 2), "holds no word"),
        (
            _entry("appendix_number", 2, "Appendix 2) for the form. Pay $45"),
            "also holds",
        ),
        (_entry("appendix_number", 2, "size 4. See (Appendix 2) for"), "also holds"),
    ],
)
def test_an_entry_that_does_not_hold_is_a_finding(entry, reason):
    good = _entry("appendix_number", 2, "(Appendix 2) for the form")
    assert not _of(REFUSED, _issues(FORM, MANUAL, [good]))
    issues = _issues(FORM, MANUAL, [entry])
    (refused,) = _of(REFUSED, issues)
    assert reason in refused and not _of(LISTED, issues)
    assert _counted(FORM, MANUAL, [entry]) == _counted(FORM, MANUAL)


@pytest.mark.parametrize(
    "written",
    [_entry("appendix_number", 2, "Appendix 2) for"), "Appendix 2", 2, {}, "", False],
)
def test_a_field_that_is_no_list_is_a_finding(written):
    """One entry without its list frees nothing, and it says so."""

    (refused,) = _of(REFUSED, _issues(FORM, MANUAL, written))
    assert "is a list" in refused and refused.subject.field == label_numbers.FIELD
    assert _counted(FORM, MANUAL, written) == _counted(FORM, MANUAL)


def test_a_repeated_entry_is_named():
    first = _entry("appendix_number", 2, "Appendix 2) for")
    for second in (first, _entry("appendix_number", 2, "See (Appendix 2) for")):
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
    held, refused = _judged(
        source, [_entry("appendix_number", 2, "Appendix 2) for")], path
    )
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
    law = "Under it (P.L. 100-435, Section 501, 9/19/88) see (Appendix 2) too."
    source = f"{law}\nThe fee is $45."
    issues = _issues(source, MANUAL, _ready_entries(source, MANUAL))
    (listed,) = _of(LISTED, issues)
    blocking, advisory = checks.partition_by_enforcement(issues)
    assert listed in advisory and listed not in blocking
    assert "Is any of these numbers an amount, a limit, an age, a share or a time?" in (
        listed
    )
    # `9/19/88` holds three numbers, so four are listed.
    assert listed.found == "4 listed numbers"
    line = f"`{law}`"
    day, appendix = source.index("9/19/88"), source.index("2)")
    citation = label_numbers.KINDS["citation_number"].names
    assert f"9 and 19 and 88 ({citation}, characters {day}:{day + 7}): {line}" in listed
    assert (
        f"2 (the number of an appendix, characters {appendix}:{appendix + 1}): {line}"
        in listed
    )
    assert line in _prompt(issues)
    # It comes first, so other findings can't push it out of the prompt.
    assert issues[0] is listed


@pytest.mark.parametrize("count", [1, 40, 400])
def test_a_reviewer_sees_a_long_list_whole_or_the_list_frees_nothing(count):
    """Equal lines keep their places, and no number is dropped on the way to the prompt."""

    source = "\n".join(["See (Appendix 2) for the form."] * count)
    entry = _entry("appendix_number", 2, "See (Appendix 2) for the form")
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
    assert _labels(source, MANUAL) == [("appendix_number", "2")]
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
    entry = _entry("appendix_number", 2, "(Appendix 2) a")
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
    two = _entry("appendix_number", 2, "Appendix 2) for rent")
    three = _entry("appendix_number", 3, "Appendix 3) for heat")
    wrong = _entry("appendix_number", 45, "Pay $45")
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
    for name, entries in (
        ("plain", None),
        ("listed", [_entry("appendix_number", 2, "a")]),
    ):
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
