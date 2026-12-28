"""Forms of a law file that the assembler doesn't follow: no program loads the file."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build
from axiom_encode.program_forms import NOT_FOLLOWED
from tests.program_stand_in import TOOLS, without_the_tools  # noqa: F401
from tests.test_program_assemble import _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import MANUAL, RELATION, Program, _usd

ROOT = f"{MANUAL}/root"
MERGE = "a YAML merge key (<<)"
CAP = _rule("cap", None, "Money", "5", kind="parameter", unit="USD")
SETS = {"type": "sets", "target": f"{MANUAL}/part#cap", "value": f"{ROOT}#raised"}
DAYS = {"effective_from": "2026-01-01"}


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    made.map()
    return made


def _only_these(program: Program, monkeypatch, *forms: str) -> None:
    """These are refused, and no tool is started."""

    def started(*_: object) -> None:
        raise AssertionError("a tool was started")

    with monkeypatch.context() as patch:
        patch.setattr(program_build, "compile_program", started)
        refused = [one for one in program.assemble().refusals if one.op == "form"]
    assert [f"{one.slot}: {one.reason}" for one in refused] == [
        f"{form}: {NOT_FOLLOWED}" for form in forms
    ]


@pytest.mark.parametrize(
    ("line", "merged"),
    [
        ("format: rulespec/v1", "format: rulespec/v1\n<<: {inputs: []}"),
        ("  entity: Household", "  <<: {entity: Household}"),
        ("    formula: asked", "    <<: {formula: asked}"),
        ("    formula: asked", "    ? !!merge other\n    : {formula: asked}"),
    ],
)
def test_a_merge_key_is_refused_wherever_it_stands(
    program: Program, monkeypatch, line: str, merged: str
) -> None:
    path = program.file("root", _usd("out", "asked"))
    text = path.read_text()
    assert text.count(f"{line}\n") == 1
    path.write_text(text.replace(line, merged))
    # PyYAML reads the same rule as before.
    assert yaml.safe_load(path.read_bytes())["rules"] == yaml.safe_load(text)["rules"]
    _only_these(program, monkeypatch, f"{ROOT}: {MERGE}")


def test_an_imported_file_counts_and_another_one_does_not(
    program: Program, monkeypatch
) -> None:
    part = program.file("part", CAP)
    part.write_text(part.read_text() + "<<: {inputs: []}\n")
    program.file("root", _usd("out", "asked"), imports=("part#cap",))
    _only_these(program, monkeypatch, f"{MANUAL}/part: {MERGE}")
    program.file("root", _usd("out", "asked"))
    assert not [one for one in program.reasons() if one.startswith("form")]


@pytest.mark.parametrize(
    ("rule", "form"),
    [
        (
            {"name": "set_cap", "kind": "source_relation", "source_relation": SETS},
            "an amount that a page sets for a rule of another one (sets)",
        ),
        (
            {"name": "short", "kind": "parameter", **DAYS, "formula": "12"},
            "a version that isn't under versions",
        ),
        (_usd("aside", "1", entity="Household # one"), "an entity that isn't one word"),
        (_usd("aside", "1", entity=True), "an entity that isn't one word"),
        *(
            (
                {
                    **RELATION,
                    "name": "grown",
                    "kind": "derived_relation",
                    "derived_relation": {"arity": 2, key: "member_of_home"},
                    "versions": [{**DAYS, "formula": "adult"}],
                },
                f"a filter with {key}",
            )
            for key in ("source", "entity", "member_relation")
        ),
    ],
)
def test_a_form_is_refused_with_its_rule(
    program: Program, monkeypatch, rule: dict, form: str
) -> None:
    program.file("part", CAP)
    raised = {**CAP, "name": "raised"}
    program.file("root", _usd("out", "asked"), raised, rule, imports=("part#cap",))
    _only_these(program, monkeypatch, f"{ROOT}#{rule['name']}: {form}")


@pytest.mark.parametrize("kind", ["delegates", "restates"])
def test_what_a_file_says_about_its_sources_is_no_reason(
    program: Program, kind: str
) -> None:
    says = {"type": kind, "target": "us:statutes/1/1"}
    about = {"name": "says", "kind": "source_relation", "source_relation": says}
    program.file("root", _usd("out", "asked"), about)
    assert not [one for one in program.reasons() if one.startswith("form")]


def test_a_word_of_the_formulas_is_no_output(program: Program) -> None:
    program.file("root", _usd("period_start", "asked"))
    program.map(outputs=("period_start",))
    why = "is a word of the formulas, so no answer could read the rule"
    assert f"output period_start: {why}" in program.reasons()


def test_a_refused_program_is_not_written(program: Program, tmp_path: Path) -> None:
    out = tmp_path / "program.yaml"
    slots = ["--root", str(program.root), "--slot-map", str(program.slots)]
    argv = ["assemble", *TOOLS, *slots, "--dry-run", "--emit", str(out)]
    for formula, code in (("case", 1), ("open_name", 1), ("asked", 0)):
        program.file("root", _usd("out", formula))
        assert pa.run_programs(argv) == code
        assert out.exists() is (code == 0)
