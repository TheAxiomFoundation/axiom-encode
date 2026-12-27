"""Each assembled program is built once, and its own rules have to come out as written.

A stand-in for the composer and the engine builds the programs here. The real two are
asked in ``test_program_engine_stops.py``.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build
from axiom_encode.program_compiled import CompileError, Tools, compile_program
from axiom_encode.program_compiled import Program as Compiled
from tests import program_stand_in
from tests.program_stand_in import (
    TOOLS,
    _is,
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import write_facts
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
    program: Program, tmp_path: Path, monkeypatch, capsys
) -> None:
    def broken(*_):
        raise CompileError("the engine refuses the program: a reason")

    assert program.check() == []
    monkeypatch.setattr(program_build, "compile_program", broken)
    failed = "build us-xx/relief: the engine refuses the program: a reason"
    assert program.reasons() == [failed]
    assert any("a reason" in why for why in program.checked())
    # What the assembler refuses itself stands before it, and nothing is written.
    write_facts(program.root, {}, program.lists())
    outputs = [tmp_path / name for name in ("out", "report")]
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--emit", str(outputs[0]), "--json", str(outputs[1])]
    assert pa.run_programs(["assemble", *TOOLS, *options, "--dry-run"]) == 1
    said = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("REFUSED")
    ]
    assert len(said) > 1
    assert "it is not on the list of facts" in said[0]
    assert said[-1] == f"REFUSED {failed}"
    assert not any(path.exists() for path in outputs)


ARTIFACT = '{"artifact_format_version": 2, "program": {}}'


@pytest.mark.parametrize(
    ("composer", "engine"),
    [
        # What an earlier tool left is no result of the engine.
        (f"cp $1 $3; echo '{ARTIFACT}' | tee compiled.json > ../compiled.json", ":"),
        ("cp $1 $3", ": > $5"),
        ("cp $1 $3", "echo '{' > $5"),
        ("cp $1 $3", "printf '\\377' > $5"),
        (":", "echo later"),
        (": > $3", "echo later"),
    ],
)
def test_a_missing_or_broken_result_is_no_program(
    tmp_path: Path, composer: str, engine: str
) -> None:
    file = tmp_path / "p.yaml"
    file.write_text("outputs: [out]")
    (tmp_path / "rulespec-us").mkdir()
    scripts = tmp_path / "composer", tmp_path / "engine"
    for path, script in zip(scripts, (composer, engine), strict=True):
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
    with pytest.raises(CompileError, match="no program came out"):
        compile_program(tmp_path / "rulespec-us", file, Tools(*scripts))


def _version(rule: dict, **change) -> None:
    rule["versions"][0].update(change)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        (STOP, lambda rule: _version(rule, effective_to="2026-12-31")),
        (STOP, lambda rule: rule["versions"][0].pop("effective_to")),
        (STOP, lambda rule: rule.update(period="Year")),
        ("member_of_home_is_stated", lambda rule: rule.update(entity="TaxUnit")),
        ("member_of_home_is_stated", lambda rule: rule.update(source="a page")),
        ("person_is_stated", lambda rule: _version(rule, formula="false")),
        ("stated_in_member_of_home", lambda rule: _version(rule, formula="adult")),
        (
            "stated_in_member_of_home",
            lambda rule: rule["derived_relation"].update(source_relation="another"),
        ),
        ("answer_help", lambda rule: _version(rule, formula="help")),
        ("answer_help", lambda rule: rule.update(unit="Cents")),
        ("answer_help", lambda rule: rule.update(name="answer_other")),
        ("answer_help", lambda rule: rule.update(rounding="up")),
    ],
)
def test_the_composed_file_has_the_rules_as_a_whole(
    program: Program, tmp_path: Path, name: str, change
) -> None:
    assembly, composed = program.assemble(), tmp_path / "composed.yaml"
    entries = assembly.spec["transformations"]
    rules = {entry["name"]: program_build._as_composed(entry) for entry in entries}

    def refused(rules: list[dict]) -> str:
        composed.write_text(yaml.safe_dump({"imports": [], "rules": rules}))
        with pytest.raises(CompileError) as error:
            program_build.composed_as_written(assembly, composed)
        return str(error.value)

    composed.write_text(yaml.safe_dump({"rules": list(rules.values())}))
    program_build.composed_as_written(assembly, composed)
    assert name in refused([rule for rule in rules.values() if rule["name"] != name])
    assert "has it twice" in refused([*rules.values(), rules[name]])
    changed = copy.deepcopy(rules[name])
    change(changed)
    assert name in refused([changed if key == name else rules[key] for key in rules])
    assert changed["name"] in refused([*rules.values(), changed])


def test_a_check_compares_with_the_right_sign(program: Program, tmp_path: Path) -> None:
    # Zero people are at least zero people.
    assembly, composed = program.assemble(), tmp_path / "composed.yaml"
    rules = [program_build._as_composed(e) for e in assembly.spec["transformations"]]
    text = yaml.safe_dump({"rules": rules}, width=1000)
    assert text.count(") > 0") == 1
    composed.write_text(text.replace(") > 0", ") >= 0"))
    with pytest.raises(CompileError, match="member_of_home_is_stated"):
        program_build.composed_as_written(assembly, composed)


def test_two_names_of_one_file_are_one_file(
    program: Program, tmp_path: Path, capsys
) -> None:
    one, other = tmp_path / "one", tmp_path / "other"
    one.write_text("of somebody else")
    os.link(one, other)
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--dry-run", "--emit", str(one), "--json", str(other)]
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 2
    assert "name one file" in capsys.readouterr().err
    assert one.read_text() == "of somebody else"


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
    ],
)
def test_no_tool_may_change_the_scripts_own_rules(
    program: Program, monkeypatch, capsys, name: str, change
) -> None:
    assert program.check() == []

    def another(compiled: dict) -> Compiled:
        [rule] = [
            one for one in compiled["program"]["derived"] if one["name"].endswith(name)
        ]
        change(rule)
        return Compiled(compiled)

    monkeypatch.setattr(program_stand_in, "Program", another)
    [why] = program.reasons()
    assert f"{name}, a rule that the assembler writes" in why
