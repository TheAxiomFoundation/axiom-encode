"""Each assembled program is built once, and its own rules have to come out as written.

A stand-in for the composer and the engine builds the programs here. The real two are
asked in ``test_program_engine_stops.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode import program_build
from axiom_encode.program_compiled import CompileError
from axiom_encode.program_compiled import Program as Compiled
from tests import program_stand_in
from tests.program_stand_in import (
    TOOLS,
    _is,
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble_check import COMMIT
from tests.test_program_stops import FORMS, HELPERS, STOP, Program


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    made.file("root", *HELPERS, FORMS["help"])
    made.map(outputs=("help",))
    return made


@pytest.mark.parametrize("missing", ["composer", "engine"])
def test_without_a_tool_nothing_is_assembled(
    program: Program, tmp_path: Path, capsys, missing: str
) -> None:
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    tools = [*TOOLS, f"--{missing}", str(tmp_path / "none")]
    for command in ("--dry-run", "--check"):
        assert pa.run_programs(["assemble", *options, *tools, command]) == 2
        assert f"the {missing} is missing" in capsys.readouterr().err


def test_a_program_that_cannot_be_built_is_refused(
    program: Program, monkeypatch
) -> None:
    def broken(*_):
        raise CompileError("the engine refuses the program: a reason")

    monkeypatch.setattr(program_build, "compile_program", broken)
    with pytest.raises(CompileError, match="a reason"):
        program.assemble()
    assert ["a reason" in why for why in program.checked()] == [True]


@pytest.mark.parametrize("again", ["out", "other/../out"])
def test_one_file_isnt_written_twice(
    program: Program, tmp_path: Path, capsys, again: str
) -> None:
    out = str(tmp_path / "out")
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--dry-run", "--emit", out, "--json", str(tmp_path / again)]
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 2
    assert "name one file" in capsys.readouterr().err
    assert not Path(out).exists()


def _anywhere(rule: dict, **change) -> None:
    rule.update(change)
    for version in rule["versions"]:
        version.update(change)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        # A stop that lost its days is a number at any time.
        (STOP, lambda rule: rule.update(versions=[])),
        (STOP, lambda rule: rule["versions"][0].pop("effective_to")),
        (STOP, lambda rule: rule["versions"][0].update(effective_from="2026-01-01")),
        (STOP, lambda rule: _anywhere(rule, expr=_is(41))),
        (STOP, lambda rule: rule.update(source="a page")),
        ("member_of_home_is_stated", lambda rule: rule.update(versions=[])),
        (
            "member_of_home_is_stated",
            lambda rule: rule["versions"][0].update(effective_from="2025-01-01"),
        ),
        # A number stands where the stop was, or nothing asks the check.
        ("member_of_home_is_stated", lambda rule: _anywhere(rule, expr=_is(1))),
        ("answer_help", lambda rule: _anywhere(rule, expr=_is(1000))),
        ("answer_help", lambda rule: rule["versions"][0].pop("effective_to")),
        # A list doesn't ask who is stated, or another relation stands behind it.
        (
            "stated_in_member_of_home",
            lambda rule: rule["derivation"].update(predicate=_is(True)),
        ),
        (
            "stated_in_member_of_home",
            lambda rule: rule["derivation"].update(source_relation=rule["name"]),
        ),
        ("stated_in_member_of_home", lambda rule: rule.pop("derivation")),
    ],
)
def test_no_tool_may_change_the_scripts_own_rules(
    program: Program, monkeypatch, capsys, name: str, change
) -> None:
    assert program.check() == []

    def another(compiled: dict) -> Compiled:
        tables = compiled["program"]["derived"], compiled["program"]["relations"]
        [rule] = [one for table in tables for one in table if one["name"] == name]
        change(rule)
        return Compiled(compiled)

    monkeypatch.setattr(program_stand_in, "Program", another)
    with pytest.raises(CompileError, match=f"{name}, a rule that the assembler writes"):
        program.assemble()
