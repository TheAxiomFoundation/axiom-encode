"""The engine has to read each rule of a program's files as the assembler has read it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode.program_compiled import Program as Compiled
from tests import program_stand_in
from tests.program_stand_in import without_the_tools  # noqa: F401
from tests.test_program_assemble import _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import MANUAL, RELATION, Program, _usd

HERE = f"reading {MANUAL}/root#out: "


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    out = _usd("out", "asked + cap")
    old = {"effective_from": "2020-01-01", "effective_to": "2025-12-31"}
    out["versions"].insert(0, {**old, "formula": "asked"})
    cap = _rule("cap", None, "Money", "5", kind="parameter", unit="USD")
    pay = _usd("pay", "sum(member_of_home.counted_pay)")
    # For the engine, a parameter that is worked out is a derived rule.
    double = _rule("double", None, "Money", "cap * 2", kind="parameter", unit="USD")
    made.file("root", out, cap, _usd("aside", "asked"), RELATION, pay, double)
    made.map()
    return made


def _reads(program: Program, monkeypatch, change: Callable[[dict], None]) -> list[str]:
    """What is refused if the engine reads the files in another way."""

    def made(compiled: dict) -> Compiled:
        tables = compiled["program"]
        change(
            {
                one["name"].rpartition(".")[2]: one
                for table in ("derived", "parameters", "relations")
                for one in tables[table]
            }
        )
        for table in ("derived", "parameters"):
            tables[table] = [one for one in tables[table] if "gone" not in one]
        for one in tables["derived"]:
            if one["versions"]:
                one["expr"] = one["versions"][-1]["expr"]
        return Compiled(compiled)

    monkeypatch.setattr(program_stand_in, "Program", made)
    return program.reasons()


def _asks(name: str, *more: dict) -> dict:
    return {"kind": "add", "items": [{"kind": "input", "name": name}, *more]}


def test_two_equal_readings_are_no_reason(program: Program, monkeypatch) -> None:
    assert _reads(program, monkeypatch, lambda rules: None) == []


def _another_name(rules: dict) -> None:
    last = rules["out"]["versions"][-1]
    last["expr"] = {"kind": "add", "items": [last["expr"], _asks("case")]}


def _another_kind(rules: dict) -> None:
    rules["out"]["versions"][-1]["expr"] = _asks("cap", _asks("asked"))


def _one_name_less(rules: dict) -> None:
    rules["out"]["versions"][-1]["expr"] = _asks("asked")


def _an_older_version(rules: dict) -> None:
    rules["out"]["versions"][0]["expr"] = _asks("other", _asks("asked"))


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (
            _another_name,
            "its version of 2026-01-01 reads nothing for the assembler, and case (asked) "
            "for the engine",
        ),
        (
            _another_kind,
            "its version of 2026-01-01 reads cap (a rule) for the assembler, and cap "
            "(asked) for the engine",
        ),
        (
            _one_name_less,
            "its version of 2026-01-01 reads cap (a rule) for the assembler, and nothing "
            "for the engine",
        ),
        (
            _an_older_version,
            "its version of 2020-01-01 reads nothing for the assembler, and other (asked) "
            "for the engine",
        ),
        (
            lambda rules: rules["out"]["versions"].pop(0),
            "its versions are 2020-01-01 to 2025-12-31; 2026-01-01 to no last day for the "
            "assembler, and 2026-01-01 to no last day for the engine",
        ),
        (
            lambda rules: rules["out"]["versions"][0].pop("effective_to"),
            "its versions are 2020-01-01 to 2025-12-31; 2026-01-01 to no last day for the "
            "assembler, and 2020-01-01 to no last day; 2026-01-01 to no last day for the "
            "engine",
        ),
        *(
            (
                lambda rules, what=what, now=now: rules["out"].update({what: now}),
                f"its {what} is {ours} for the assembler, and {theirs} for the engine",
            )
            for what, now, ours, theirs in (
                ("entity", "Person", "Household", "Person"),
                ("entity", "Scalar", "Household", "none"),
                ("period", "Year", "Month", "Year"),
                ("unit", None, "USD", "none"),
            )
        ),
        (
            lambda rules: rules["out"].update(id=f"{MANUAL}/other#out"),
            f"the engine has it under the address {MANUAL}/other#out",
        ),
    ],
)
def test_another_reading_refuses_the_program(
    program: Program, monkeypatch, change: Callable, why: str
) -> None:
    assert _reads(program, monkeypatch, change) == [HERE + why]


def test_a_rule_that_the_engine_does_not_have_is_named(
    program: Program, monkeypatch
) -> None:
    # Nothing reads it. It's compared all the same.
    refused = _reads(program, monkeypatch, lambda rules: rules["aside"].update(gone=1))
    assert refused == [
        f"reading {MANUAL}/root#aside: the engine has no rule of this name"
    ]


def test_the_record_that_a_name_is_read_on_counts(
    program: Program, monkeypatch
) -> None:
    def on_the_home(rules: dict) -> None:
        rules["pay"]["versions"][-1]["expr"] = _asks("counted_pay")

    assert _reads(program, monkeypatch, on_the_home) == [
        f"reading {MANUAL}/root#pay: its version of 2026-01-01 reads counted_pay (asked "
        "of each member_of_home), member_of_home (a relation) for the assembler, and "
        "counted_pay (asked) for the engine"
    ]


def test_both_have_the_same_relations(program: Program, monkeypatch) -> None:
    here = f"{MANUAL}/root#relation."

    def renamed(rules: dict) -> None:
        name = rules["member_of_home"]["name"] = f"{here}child_of_home"
        rules["pay"]["versions"][-1]["expr"]["relation"] = name

    assert _reads(program, monkeypatch, renamed) == [
        f"reading {MANUAL}/root#pay: its version of 2026-01-01 reads counted_pay (asked "
        "of each member_of_home), member_of_home (a relation) for the assembler, and "
        "child_of_home (a relation), counted_pay (asked of each child_of_home) for the "
        "engine",
        f"reading {here}member_of_home: the engine has no such relation",
        f"reading {here}child_of_home: the engine has it, and no file states it",
    ]


def test_the_older_engine_may_drop_one_first_day(program: Program, monkeypatch) -> None:
    def undated(name: str) -> Callable[[dict], None]:
        return lambda rules: rules[name].update(versions=[])

    # One version without a last day: that engine writes no first day.
    for name in ("aside", "double"):
        assert _reads(program, monkeypatch, undated(name)) == []
    [reason] = _reads(program, monkeypatch, undated("out"))
    assert reason.startswith(f"{HERE}its versions are 2020-01-01 to 2025-12-31; ")
    assert reason.endswith("and no first day to no last day for the engine")
