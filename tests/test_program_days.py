"""The first and the last day of an assembled program."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from tests.program_stand_in import without_the_tools  # noqa: F401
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
    ("until", "why"),
    [
        (None, "until must be a non-empty string"),
        ("2026-12-31", "is no day after 2027-01-01"),
        ("2027-02-30", "is no day after"),
        ("2027-12", "is no day after"),
        ("9999-12-31", "is no day after"),
        ("2028-01-01", "is more than a year after 2027-01-01"),
    ],
)
def test_a_request_names_its_last_day(program: Program, until, why) -> None:
    program.map(period="2027-01", until=until)
    with pytest.raises(pa.AssembleError, match=why):
        pa.load_slot_map(program.slots)


def test_a_request_without_a_last_day_is_refused(program: Program) -> None:
    data = yaml.safe_load(program.slots.read_text())
    del data["until"]
    program.slots.write_text(yaml.safe_dump(data))
    with pytest.raises(pa.AssembleError, match="until must be"):
        pa.load_slot_map(program.slots)


@pytest.mark.parametrize(
    ("period", "until", "last"),
    [
        ("Month", "2027-09-30", "2027-09-01"),
        ("Month", "2027-09-15", "2027-08-16"),
        ("Month", "2027-03-30", "2027-02-28"),
        ("Year", "2027-12-31", "2027-01-01"),
        ("Year", "2027-09-30", "2026-10-01"),
        ("Year", "2028-02-28", "2027-02-28"),
        ("Day", "2027-09-30", "2027-09-30"),
        (None, "2027-09-30", "2027-09-30"),
    ],
)
def test_the_last_day_on_which_a_period_can_begin(period, until, last) -> None:
    assert pa._last_start(period, until) == last


def test_answers_have_the_programs_days(program: Program) -> None:
    yearly = {**_since(_usd("tax", "asked"), "2018-01-01"), "period": "Year"}
    program.file("root", _since(_yes("lives", "lives_here"), "2018-01-01"))
    program.file("tax", yearly)
    write = {"roots": ("root", "tax"), "outputs": ("lives",)}
    program.map(**write, **YEAR)
    result = program.assemble()
    entry = _entries(result)["answer_lives"]
    days = entry["effective_from"], entry["effective_to"]
    assert days == ("2027-01-01", "2027-12-01")
    assert (result.report["from"], result.report["until"]) == (
        YEAR["period"] + "-01",
    ) + (YEAR["until"],)
    program.map(roots=("tax",), outputs=("tax",), **YEAR)
    entry = _entries(program.assemble())["answer_tax"]
    assert (entry["effective_from"], entry["effective_to"]) == ("2027-01-01",) * 2
    # A year doesn't fit into nine months.
    program.map(roots=("tax",), outputs=("tax",), period="2027-01", until="2027-09-30")
    assert program.reasons() == [
        "output tax: is for a whole year, and there is none from 2027-01-01 to "
        "2027-09-30"
    ]
