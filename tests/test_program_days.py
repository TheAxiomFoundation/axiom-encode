"""The first and the last day of an assembled program."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from tests.program_stand_in import (
    TOOLS,
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble_joins import Program, _since, _usd, _yes

YEAR = {"period": "2027-01", "until": "2027-12-31"}


@pytest.fixture
def program(tmp_path: Path) -> Program:
    made = Program(tmp_path)
    made.file("root", _since(_yes("lives", "lives_here"), "2018-01-01"))
    made.map(outputs=("lives",), **YEAR)
    return made


def _entries(result: pa.Assembly) -> dict[str, dict]:
    return {entry["name"]: entry for entry in result.spec["transformations"]}


def test_the_last_day_needs_no_quotes(program: Program) -> None:
    program.map(period="2027-01", until=date(2027, 12, 31))
    assert "until: 2027-12-31\n" in program.slots.read_text()
    assert pa.load_slot_map(program.slots).until == "2027-12-31"


@pytest.mark.parametrize(
    ("period", "until", "why"),
    [
        ("2027-01", None, "until must be a non-empty string"),
        ("2027-01", "2026-12-31", "'2026-12-31' is not the last day of one of the"),
        ("2027-01", "2027-02-29", "is not the last day of one of the twelve months"),
        ("2027-01", "2027-12-30", "is not the last day of one of the twelve months"),
        ("2027-01", "2027-12", "is not the last day of one of the twelve months"),
        # The thirteenth month.
        ("2027-01", "2028-01-31", "is not the last day of one of the twelve months"),
        ("2027-01-15", "2027-12-31", "begins on the first of a month, not on 2027-01-"),
        ("2027-02-29", "2027-12-31", "begins on the first of a month, not on 2027-02-"),
        ("2027-13", "2027-12-31", "begins on the first of a month, not on 2027-13-01"),
        (
            "9999-01",
            "9999-12-31",
            "a program is for a year from 1 to 9998, not for 9999",
        ),
        ("0000-01", "0000-12-31", "a program is for a year from 1 to 9998, not for 0"),
        ("\N{FULLWIDTH DIGIT TWO}027-01", "2027-12-31", "is no year, month or day"),
    ],
)
def test_a_program_covers_twelve_whole_months_at_most(
    program: Program, period, until, why
) -> None:
    program.map(period=period, until=until)
    with pytest.raises(pa.AssembleError, match=why):
        pa.load_slot_map(program.slots)


def test_a_day_that_doesnt_exist_is_refused_without_quotes_too(
    program: Program,
) -> None:
    text = program.slots.read_text().replace("'2027-12-31'", "2027-02-30")
    assert "until: 2027-02-30" in text
    program.slots.write_text(text)
    with pytest.raises(pa.AssembleError, match="the slot map cannot be read"):
        pa.load_slot_map(program.slots)


def test_a_request_without_a_last_day_is_refused(program: Program) -> None:
    data = yaml.safe_load(program.slots.read_text())
    del data["until"]
    program.slots.write_text(yaml.safe_dump(data))
    with pytest.raises(pa.AssembleError, match="until must be"):
        pa.load_slot_map(program.slots)


@pytest.mark.parametrize(
    ("first", "until", "month", "year"),
    [
        ("2027-01-01", "2027-12-31", "2027-12-01", "2027-01-01"),
        ("2027-10-01", "2028-09-30", "2028-09-01", "2027-10-01"),
        ("2027-03-01", "2028-02-29", "2028-02-01", "2027-03-01"),
        ("2027-01-01", "2027-11-30", "2027-11-01", None),
        ("2027-02-01", "2027-02-28", "2027-02-01", None),
    ],
)
def test_the_last_day_on_which_a_period_can_begin(first, until, month, year) -> None:
    days = first, until
    assert pa._last_day(until, first) == until
    assert (pa._last_start("Month", days), pa._last_start("Year", days)) == (
        month,
        year,
    )
    # A day, a week and a tax year of its own have no last start that anybody knows.
    for period in ("Day", "Week", "Quarter", "TaxYear", "CalendarYear", "year", None):
        assert pa._last_start(period, days) is None


def test_answers_have_the_programs_days(program: Program) -> None:
    yearly = {**_since(_usd("tax", "asked"), "2018-01-01"), "period": "Year"}
    program.file("tax", yearly)
    program.map(roots=("root", "tax"), outputs=("lives", "tax"), **YEAR)
    result = program.assemble()
    assert result.refusals == []
    days = {
        name: (entry["effective_from"], entry["effective_to"])
        for name, entry in _entries(result).items()
    }
    assert days == {
        "answer_lives": ("2027-01-01", "2027-12-01"),
        "answer_tax": ("2027-01-01", "2027-01-01"),
    }
    said = result.report["from"], result.report["until"]
    assert said == ("2027-01-01", "2027-12-31")
    # Twelve months don't fit into nine.
    program.map(roots=("tax",), outputs=("tax",), period="2027-01", until="2027-09-30")
    assert program.reasons() == [
        "output tax: is for a Year: an answer is for a Month, or for a Year if the "
        "program has twelve"
    ]


@pytest.mark.parametrize("period", ["Day", "Week", "TaxYear", "month"])
def test_an_answer_is_for_a_month_or_for_twelve(program: Program, period: str) -> None:
    program.file("root", {**_usd("out", "asked"), "period": period})
    program.map(**YEAR)
    assert (
        f"output out: is for a {period}: an answer is for a Month, or for a Year if the "
        "program has twelve"
    ) in program.reasons()


@pytest.mark.parametrize(
    ("period", "changes", "until", "refused"),
    [
        # Each day of the program counts, also if no month or year begins on it.
        ("Month", "2026-01-02", "2026-09-30", True),
        ("Month", "2026-10-01", "2026-09-30", False),
        ("Month", "2026-09-30", "2026-09-30", True),
        ("Month", "2026-12-02", "2026-12-31", True),
        ("Year", "2026-07-01", "2026-12-31", True),
        ("Year", "2027-01-01", "2026-12-31", False),
    ],
)
@pytest.mark.parametrize("kind", ["parameter", "derived"])
def test_a_change_counts_on_each_day_of_the_program(
    program: Program, period, changes, until, refused, kind
) -> None:
    before = (date.fromisoformat(changes) - timedelta(days=1)).isoformat()
    versions = [
        {"effective_from": "2026-01-01", "effective_to": before, "formula": "7"},
        {"effective_from": changes, "formula": "high"},
    ]
    # An amount that is worked out keeps its first day here. An engine may forget it.
    high = _usd("high", "9", kind=kind)
    if kind == "derived":
        high["period"] = period
    out = {**_usd("out", "0"), "period": period, "versions": versions}
    program.file("root", out, _since(high, "2027-10-01"))
    program.map(period="2026-01", until=until)
    assert any("high begins on" in why for why in program.reasons()) is refused


def test_a_refused_program_isnt_said_to_answer(program: Program, capsys) -> None:
    program.map(outputs=("lives",), period="2027-01", until="2027-09-30")
    options = ["--root", str(program.root), "--slot-map", str(program.slots), *TOOLS]
    assert pa.run_programs(["assemble", *options, "--dry-run"]) == 0
    assert "it answers from 2027-01-01 to 2027-09-30" in capsys.readouterr().out
    head = program.assemble().text.decode().partition("\nprogram:")[0]
    assert head.endswith(
        "\n#   answer_lives: a whole month from 2027-01-01 to 2027-09-30"
    )
    program.file("root", {**_usd("out", "asked"), "period": "Year"})
    program.map(period="2027-01", until="2027-09-30")
    assert pa.run_programs(["assemble", *options, "--dry-run"]) == 1
    assert "it answers" not in capsys.readouterr().out
    head = program.assemble().text.decode().partition("\nprogram:")[0]
    assert head.endswith("\n# REFUSED: only a preview. The command says why.")
    assert "Ask" not in head
    # The same page has an answer in a program of twelve months.
    program.map(**YEAR)
    head = program.assemble().text.decode().partition("\nprogram:")[0]
    assert head.endswith("\n#   answer_out: the year from 2027-01-01 to 2027-12-31")


def test_only_a_version_that_the_program_can_ask_counts(program: Program) -> None:
    # From October on, the formula reads an amount that begins a year later.
    versions = [
        {"effective_from": "2026-01-01", "effective_to": "2026-09-30", "formula": "7"},
        {"effective_from": "2026-10-01", "formula": "high"},
    ]
    high = _since(_usd("high", "9", kind="parameter"), "2027-10-01")
    program.file("root", {**_usd("out", "0"), "versions": versions}, high)
    program.map(period="2026-01", until="2026-09-30")
    assert program.reasons() == []
    program.map(period="2026-01", until="2026-10-31")
    [reason] = program.reasons()
    assert "high begins on 2027-10-01, and " in reason
    assert reason.endswith("needs it on 2026-10-01")
