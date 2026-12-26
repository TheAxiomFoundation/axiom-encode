"""Synthetic income schedules with inclusive printed ends."""

from dataclasses import replace

import pytest

from tests.test_source_completeness_poverty_caption_table import (
    UNWITNESSED,
    _cases,
    _checks,
    _module,
    _released_call,
    _source,
)

TABLE = "income_standard_table"
EXTRA = "additional_participant_amount"
LOOKUP = "maximum_monthly_income"
N = "largest_tabulated_unit_size"
LAST = "2026-12-31"
PAGE = """100% of Federal Poverty Level (FPL) monthly income

Household Size | 1 | 2 | 3 | 4 | Each Additional Member A 1/1/25 - 12/31/25 | $1100 | $1500 | $1900 | $2350 | $400 B 1/1/26 - 12/31/26 | $1100 | $1500 | $1900 | $2350 | $400"""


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
            version["effective_to"] = "2025-12-31"
    rules[LOOKUP]["versions"][0]["effective_to"] = LAST

    def accepts(page=PAGE):
        return release(replace(branch, text=page), **kwargs)

    return rules, kwargs, accepts


def test_contiguous_rows(schedule):
    rules, _, accepts = schedule
    assert accepts()
    for rule in rules.values():
        for version in rule["versions"]:
            version.pop("effective_to", None)
    assert accepts()


@pytest.mark.parametrize("end", ["2025-12-30", "2026-01-01", LAST, "invalid", None])
def test_wrong_row_end(schedule, end):
    rules, _, accepts = schedule
    for name in (TABLE, EXTRA):
        rules[name]["versions"][0]["effective_to"] = end
    assert not accepts()


@pytest.mark.parametrize("name", [TABLE, EXTRA])
def test_only_one_ended(schedule, name):
    rules, _, accepts = schedule
    del rules[name]["versions"][1]["effective_to"]
    assert not accepts()


def test_largest_size_cannot_end(schedule):
    rules, _, accepts = schedule
    rules[N]["versions"][0]["effective_to"] = LAST
    assert not accepts()


@pytest.mark.parametrize("end", ["2025-12-31", "2026-12-30", "2027-01-01"])
def test_lookup_end(schedule, end):
    rules, _, accepts = schedule
    rules[LOOKUP]["versions"][0]["effective_to"] = end
    assert not accepts()


def test_last_day_witness(schedule):
    _, kwargs, accepts = schedule
    for case in kwargs["asserted_by_rule"][LOOKUP]:
        case["period"] = LAST
    assert accepts()
    kwargs["asserted_by_rule"][LOOKUP][-1]["period"] = "2027-01-01"
    assert not accepts()


def test_open_final_row(schedule):
    rules, _, accepts = schedule
    page = PAGE.replace("12/31/26", "")
    del rules[LOOKUP]["versions"][0]["effective_to"]
    assert not accepts(page)
    for name in (TABLE, EXTRA):
        del rules[name]["versions"][1]["effective_to"]
    assert accepts(page)


def test_gap_and_alias(schedule):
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


@pytest.mark.parametrize("end", ["1/1/26", "12/31/24", "2/30/25", "bad"])
def test_invalid_printed_range(schedule, end):
    rules, _, accepts = schedule
    for name in (TABLE, EXTRA):
        del rules[name]["versions"][0]["effective_to"]
    assert not accepts(PAGE.replace("12/31/25", end))


def test_reversed_final_row(schedule):
    rules, _, accepts = schedule
    for name in (TABLE, EXTRA):
        del rules[name]["versions"][1]["effective_to"]
    del rules[LOOKUP]["versions"][0]["effective_to"]
    assert not accepts(PAGE.replace("12/31/26", "12/31/25"))


def test_rate_cannot_end(schedule):
    rules, kwargs, accepts = schedule
    rate = {
        "kind": "parameter",
        "dtype": "Rate",
        "versions": [{"effective_from": "2025-01-01", "formula": "1"}],
    }
    rules["rate"] = kwargs["parameter_rules"]["rate"] = rate
    assert accepts()
    rate["versions"][0]["effective_to"] = LAST
    assert not accepts()


def test_no_printed_end():
    content = _module().replace(
        "        values:", "        effective_to: '2025-12-31'\n        values:", 1
    )
    assert UNWITNESSED in _checks(content, _cases(), _source())
