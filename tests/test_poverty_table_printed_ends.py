"""Printed last days of synthetic income tables under a poverty caption.

The page, the amounts and the rules are made up for these tests. The fixture's
rule states each printed end; `_without_ends` turns it into one that states none.
"""

import re
from dataclasses import replace
from datetime import date

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.last_day_of_text import (
    CHECK_NO_LAST_DAY,
    CHECK_OTHER_LAST_DAY,
    TextPeriod,
)
from tests.test_source_completeness_poverty_caption_table import (
    UNREAD_RATE,
    UNWITNESSED,
    _cases,
    _checks,
    _flat_table,
    _module,
    _released_call,
    _source,
)
from tests.test_start_date_basis import evidence

TABLE = "income_standard_table"
EXTRA = "additional_participant_amount"
LOOKUP = "maximum_monthly_income"
N = "largest_tabulated_unit_size"
FIRST = "2025-12-31"
LAST = "2026-12-31"
AMOUNTS = "| $1100 | $1500 | $1900 | $2350 | $400"
SECOND_ROW = f" B 1/1/26 - 12/31/26 {AMOUNTS}"
PAGE = (
    "100% of Federal Poverty Level (FPL) monthly income\n\n"
    "Household Size | 1 | 2 | 3 | 4 | Each Additional Member"
    f" A 1/1/25 - 12/31/25 {AMOUNTS}{SECOND_ROW}"
)


@pytest.fixture
def schedule(monkeypatch):
    release, branch, kwargs = _released_call(monkeypatch)
    rules = kwargs["local_rules"]
    for name, rule in rules.items():
        (version,) = rule["versions"]
        version["effective_from"] = "2025-01-01"
        if name in (TABLE, EXTRA):
            rule["versions"].append(
                dict(version, effective_from="2026-01-01", effective_to=LAST)
            )
            version["effective_to"] = FIRST
    rules[LOOKUP]["versions"][0]["effective_to"] = LAST

    def accepts(page=PAGE):
        return release(replace(branch, text=page), **kwargs)

    return rules, kwargs, accepts


def _without_ends(rules):
    for rule in rules.values():
        for version in rule["versions"]:
            version.pop("effective_to", None)


def test_printed_ends_may_be_stated_or_left_out(schedule):
    rules, _, accepts = schedule
    assert accepts()
    _without_ends(rules)
    assert accepts()


# How the first row prints its end, and the end that the rule states for it.
IRREGULAR_ENDS = {
    "gap": ("11/30/25", "2025-11-30"),
    "overlap": ("1/15/26", "2026-01-15"),
    "one shared day": ("1/1/26", "2026-01-01"),
    "end before start": ("12/31/24", "2024-12-31"),
    "mark": ("12/31/25*", FIRST),
    "note": ("12/31/25 (revised)", FIRST),
    "month in words": ("Dec. 31, 2025", FIRST),
    "no such day": ("9/31/25", "2025-09-30"),
}


@pytest.mark.parametrize("case", IRREGULAR_ENDS)
def test_irregular_printed_end(schedule, case):
    rules, _, accepts = schedule
    printed, stated = IRREGULAR_ENDS[case]
    page = PAGE.replace("12/31/25", printed)
    for name in (TABLE, EXTRA):
        rules[name]["versions"][0]["effective_to"] = stated
    assert not accepts(page)
    _without_ends(rules)
    assert accepts(page)


@pytest.mark.parametrize("printed", ["12/31/25*", "9/31/25"])
def test_unreadable_end_of_another_row(schedule, printed):
    rules, _, accepts = schedule
    for name in (TABLE, EXTRA):
        del rules[name]["versions"][0]["effective_to"]
    assert accepts()
    assert not accepts(PAGE.replace("12/31/25", printed))


def test_reversed_final_row(schedule):
    rules, _, accepts = schedule
    page = PAGE.replace("12/31/26", "12/31/25")
    for name in (TABLE, EXTRA):
        rules[name]["versions"][1]["effective_to"] = FIRST
    rules[LOOKUP]["versions"][0]["effective_to"] = FIRST
    assert not accepts(page)
    # A rule that states no end is read without the printed ends.
    _without_ends(rules)
    assert accepts(page)


@pytest.mark.parametrize("end", ["12/31/26", ""])
def test_repeated_row(schedule, end):
    rules, _, accepts = schedule
    page = (PAGE + SECOND_ROW).replace("12/31/26", end)
    if not end:
        for name in (TABLE, EXTRA):
            del rules[name]["versions"][1]["effective_to"]
        del rules[LOOKUP]["versions"][0]["effective_to"]
        assert accepts(PAGE.replace("12/31/26", end))
    assert not accepts(page)
    for name in (TABLE, EXTRA):
        rules[name]["versions"].append(dict(rules[name]["versions"][1]))
    assert not accepts(page)
    _without_ends(rules)
    assert accepts(page)


def test_alias_that_starts_inside_a_row(schedule):
    rules, kwargs, accepts = schedule
    (version,) = rules[LOOKUP]["versions"]
    alias = dict(rules[LOOKUP], versions=[dict(version, formula=LOOKUP)])
    rules["alias"] = kwargs["principal_rules"]["alias"] = alias
    assert accepts()
    alias["versions"][0]["effective_from"] = "2025-05-01"
    assert not accepts()
    _without_ends(rules)
    assert accepts()


def test_cases_after_the_last_printed_day(schedule):
    rules, kwargs, accepts = schedule
    cases = kwargs["asserted_by_rule"][LOOKUP]
    for case in cases:
        case["period"] = LAST
    assert accepts()
    for case in cases:
        case["period"] = "2027-01-01"
    assert not accepts()
    _without_ends(rules)
    assert accepts()
    (name,) = cases[0]["output"]
    cases[0]["output"][name] += 1
    assert not accepts()


@pytest.mark.parametrize("printed", ["12/31/26*", "9/31/26", "Dec. 31, 2026"])
def test_unreadable_end_leaves_the_table_recognized(printed):
    page = PAGE.replace("12/31/26", printed)
    assert sc._captioned_poverty_income_tables(
        page
    ) == sc._captioned_poverty_income_tables(PAGE)
    branch = sc.SourceStructureBranch(("1",), "paragraph", "1", page, 0, len(page))
    assert sc._dated_poverty_share(branch) is None


@pytest.mark.parametrize("end", ["2025-12-30", "2026-01-01", LAST, "invalid", None])
def test_wrong_row_end(schedule, end):
    rules, _, accepts = schedule
    for name in (TABLE, EXTRA):
        rules[name]["versions"][0]["effective_to"] = end
    assert not accepts()


@pytest.mark.parametrize("name", [TABLE, EXTRA])
def test_only_one_of_table_and_additional_amount_ends(schedule, name):
    rules, _, accepts = schedule
    del rules[name]["versions"][1]["effective_to"]
    assert not accepts()


def test_second_version_of_a_row_without_its_end(schedule):
    rules, _, accepts = schedule
    versions = rules[TABLE]["versions"]
    versions.append({k: v for k, v in versions[0].items() if k != "effective_to"})
    assert not accepts()


def test_row_without_a_readable_start(schedule):
    rules, _, accepts = schedule
    rules[LOOKUP]["versions"][0]["effective_from"] = "2026-01-01"
    assert accepts()
    assert not accepts(PAGE.replace("1/1/25 -", "2/30/25 -"))


@pytest.mark.parametrize("end", [FIRST, "2026-12-30", "2027-01-01"])
def test_wrong_lookup_end(schedule, end):
    rules, _, accepts = schedule
    rules[LOOKUP]["versions"][0]["effective_to"] = end
    assert not accepts()


def test_open_final_row(schedule):
    rules, _, accepts = schedule
    page = PAGE.replace("12/31/26", "")
    del rules[LOOKUP]["versions"][0]["effective_to"]
    assert not accepts(page)
    for name in (TABLE, EXTRA):
        del rules[name]["versions"][1]["effective_to"]
    assert accepts(page)


def test_lookup_and_alias_stop_before_a_gap(schedule):
    rules, kwargs, accepts = schedule
    page = PAGE.replace("12/31/25", "11/30/25")
    for name in (TABLE, EXTRA):
        rules[name]["versions"][0]["effective_to"] = "2025-11-30"
    versions = rules[LOOKUP]["versions"]
    assert not accepts(page)
    del versions[0]["effective_to"]
    assert not accepts(page)
    versions[0]["effective_to"] = "2025-11-30"
    versions.append(dict(versions[0], effective_from="2026-01-01", effective_to=LAST))
    assert accepts(page)
    alias = dict(rules[LOOKUP], versions=[dict(v, formula=LOOKUP) for v in versions])
    rules["alias"] = kwargs["principal_rules"]["alias"] = alias
    assert accepts(page)
    alias["versions"][0]["effective_to"] = LAST
    assert not accepts(page)


def test_largest_size_and_rate_cannot_end(schedule):
    rules, kwargs, accepts = schedule
    rate = {
        "kind": "parameter",
        "dtype": "Rate",
        "versions": [{"effective_from": "2025-01-01", "formula": "1"}],
    }
    rules["rate"] = kwargs["parameter_rules"]["rate"] = rate
    assert accepts()
    for rule in (rate, rules[N]):
        rule["versions"][0]["effective_to"] = LAST
        assert not accepts()
        del rule["versions"][0]["effective_to"]


def test_end_that_the_page_does_not_print():
    content = _module().replace(
        "        values:", "        effective_to: '2025-12-31'\n        values:", 1
    )
    assert UNWITNESSED in _checks(content, _cases(), _source())


@pytest.mark.parametrize(("end", "refused"), [("2026-09-30", False), (FIRST, True)])
def test_whole_analysis_of_a_module_with_an_end(end, refused):
    head, rows = PAGE.split(" A ")[0], f" A 10/1/25 - 9/30/26 {AMOUNTS}"
    content = _module().replace(_flat_table(), head.split("\n")[-1] + rows)
    for key in ("values:", "formula: |-\n          400"):
        assert content.count(f"        {key}") == 1
        content = content.replace(
            f"        {key}", f"        effective_to: '{end}'\n        {key}"
        )
    assert (UNWITNESSED in _checks(content, _cases(), head + rows)) is refused


# --------------------------------------------------------------------------
# The last day that the corpus row states for the whole text
# --------------------------------------------------------------------------

OPEN_PAGE = PAGE.replace("12/31/26", "")


@pytest.fixture
def text_ends(schedule):
    """`accepts(page, day)` with a rate parameter, and every rule ends on `LAST`."""
    rules, kwargs, accepts = schedule
    rate = {
        "kind": "parameter",
        "dtype": "Rate",
        "versions": [{"effective_from": "2025-01-01", "formula": "1"}],
    }
    rules["rate"] = kwargs["parameter_rules"]["rate"] = rate
    for rule in (rate, rules[N]):
        rule["versions"][0]["effective_to"] = LAST

    def with_day(page=OPEN_PAGE, day=LAST):
        kwargs["text_last_day"] = day and date.fromisoformat(day)
        return accepts(page)

    return rules, kwargs, with_day


def test_every_rule_may_end_with_the_text(text_ends):
    rules, _, accepts = text_ends
    assert accepts()
    assert not accepts(day=None)
    # The row prints the same day, and the size and the rate still may end.
    assert accepts(PAGE)
    _without_ends(rules)
    assert accepts()


@pytest.mark.parametrize("name", [TABLE, EXTRA, LOOKUP, N, "rate"])
def test_another_day_than_the_last_day_of_the_text(text_ends, name):
    rules, _, accepts = text_ends
    rules[name]["versions"][-1]["effective_to"] = "2026-11-30"
    assert not accepts()


def test_a_printed_end_stands_before_the_last_day_of_the_text(text_ends):
    _, _, accepts = text_ends
    page = PAGE.replace("1/1/26 - 12/31/26", "1/1/26 - 11/30/26")
    assert not accepts(page)
    assert not accepts(PAGE.replace("12/31/26", "12/31/26*"))


def test_a_table_that_prints_a_later_end_than_the_text(text_ends):
    rules, _, accepts = text_ends
    for name in (N, "rate"):
        rules[name]["versions"][0]["effective_to"] = "2026-11-30"
    assert not accepts(PAGE, day="2026-11-30")
    _without_ends({name: rules[name] for name in (N, "rate")})
    assert accepts(PAGE, day="2026-11-30")


def test_a_page_with_its_newest_row_first(text_ends):
    _, kwargs, accepts = text_ends
    cases = kwargs["asserted_by_rule"][LOOKUP]
    kwargs["asserted_by_rule"] = {LOOKUP: [dict(c, period="2026-03") for c in cases]}
    first = f" A 1/1/25 - 12/31/25 {AMOUNTS}"
    newest = SECOND_ROW.replace("12/31/26", "")
    assert first in OPEN_PAGE and newest in OPEN_PAGE
    page = OPEN_PAGE.replace(first + newest, newest + first)
    assert page != OPEN_PAGE and accepts(page)


def test_a_lookup_does_not_outlive_its_table(text_ends):
    rules, _, accepts = text_ends
    page = PAGE.replace("12/31/26", "11/30/26")
    for name in (TABLE, EXTRA):
        rules[name]["versions"][1]["effective_to"] = "2026-11-30"
    assert not accepts(page)
    rules[LOOKUP]["versions"][0]["effective_to"] = "2026-11-30"
    assert accepts(page)


def test_an_older_row_without_an_end_stops_before_the_next_one(text_ends):
    rules, _, accepts = text_ends
    page = OPEN_PAGE.replace("12/31/25", "")
    assert accepts(page)
    assert not accepts(page, day=None)
    for name in (TABLE, EXTRA):
        rules[name]["versions"][0]["effective_to"] = "2025-11-30"
    assert not accepts(page)
    for name in (TABLE, EXTRA):
        rules[name]["versions"][0]["effective_to"] = LAST
    assert not accepts(page)


def test_a_text_that_ends_before_its_newest_row(text_ends):
    rules, _, accepts = text_ends
    for rule in rules.values():
        rule["versions"][-1]["effective_to"] = "2025-06-30"
    assert not accepts(day="2025-06-30")


def test_cases_after_the_last_day_of_the_text(text_ends):
    _, kwargs, accepts = text_ends
    cases = [
        dict(case, period="2027-01") for case in kwargs["asserted_by_rule"][LOOKUP]
    ]
    kwargs["asserted_by_rule"] = {LOOKUP: cases}
    assert not accepts()


@pytest.mark.parametrize("candidate", [True, False])
def test_whole_analysis_of_a_page_whose_row_states_the_end(candidate):
    """Each rule ends on the last day of the row, and the page prints none."""
    content = re.sub(
        r"( +)- (effective_from: .*\n)",
        r"\1- \2\1  effective_to: '2026-02-28'\n",
        _module(extra_rules=UNREAD_RATE),
    )
    assert content.count("effective_to") == 5
    ev = evidence(
        text_period=TextPeriod(date(2025, 10, 1), date(2026, 2, 28)),
        basis_rule=candidate,
    )
    days = {CHECK_NO_LAST_DAY.id, CHECK_OTHER_LAST_DAY.id, UNWITNESSED}

    def gate(rules, **more):
        return _checks(rules, _cases(), _source(), **more) & days

    assert gate(content, start_date_evidence=ev) == set()
    assert gate(content) == {UNWITNESSED}
    wrong = content.replace("2026-02-28", "2026-03-31")
    refused = {UNWITNESSED} | ({CHECK_OTHER_LAST_DAY.id} if candidate else set())
    assert gate(wrong, start_date_evidence=ev) == refused


@pytest.mark.parametrize("period", ["2026-03", "2027-02"])
@pytest.mark.parametrize("last", [None, date(2026, 9, 30)])
def test_the_last_day_of_the_text_refuses_no_table_that_passes_without_it(last, period):
    """An existing module with an ended older row, an open newest one, and cases that
    may lie after the text."""
    head = PAGE.split(" A ")[0]
    rows = f" A 10/1/24 - 9/30/25 {AMOUNTS} B 10/1/25 - {AMOUNTS}"
    content = _module().replace(_flat_table(), head.split("\n")[-1] + rows)
    for key in ("values:", "formula: |-\n          400"):
        version = re.search(
            r"      - effective_from: '2025-10-01'\n        "
            + re.escape(key)
            + r"\n(?:          .*\n)*",
            content,
        ).group(0)
        older = version.replace(
            "2025-10-01'\n", "2024-10-01'\n        effective_to: '2025-09-30'\n"
        )
        content = content.replace(version, older + version, 1)
    cases = [dict(case, period=period) for case in _cases()]
    ev = evidence(
        text_period=last and TextPeriod(date(2025, 10, 1), last), basis_rule=False
    )
    checks = _checks(content, cases, head + rows, start_date_evidence=ev)
    assert UNWITNESSED not in checks
