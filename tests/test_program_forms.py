"""A program loads only files whose forms the assembler follows, each by a closed list."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_forms import other_forms
from tests.program_stand_in import without_the_tools  # noqa: F401
from tests.test_program_assemble import _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    MANUAL,
    RELATION,
    Program,
    _usd,
)


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    return Program(tmp_path)


def _says(type_: str) -> dict:
    said = {"type": type_, "target": f"{MANUAL}/root#out", "authority": "state"}
    return {"name": "says", "kind": "source_relation", "source_relation": said}


def _table(**change) -> dict:
    rule = _rule("cap", None, "Money", "5", kind="parameter")
    rule["versions"][0].pop("formula")
    rule["versions"][0] |= {"values": {1: 5}, **change}
    return {**rule, "indexed_by": "size"}


#: A file in which every form of the list stands once.
FILE = [
    _usd("out", "match asked:\n  0 => 1\n  _ => asked / 2  # a/b"),
    _table(),
    {**_usd("late", "1"), "source": "a page", "metadata": {"proof": {}}},
    RELATION,
    _says("restates"),
    {**_says("delegates"), "name": "gives"},
]


def test_what_stands_on_the_list_is_no_reason(program: Program) -> None:
    program.file("root", *FILE)
    program.map()
    assert program.reasons() == []


def _version(**change) -> dict:
    rule = _usd("odd", "1")
    rule["versions"][0] |= change
    return rule


@pytest.mark.parametrize(
    ("rule", "form"),
    [
        ({**_usd("odd", "1"), "name": False}, "a name that isn't text"),
        ({**_usd("odd", "1"), "name": "a/b"}, "a name that isn't one word"),
        (_usd("period_start", "1"), "a word of the formula language as its name"),
        ({**_usd("odd", "1"), "kind": "amount"}, "the kind amount"),
        ({"name": "odd", "dtype": "Money"}, "the kind None"),
        ({**_usd("odd", "1"), "formula": "2"}, "the key formula"),
        (
            {**_usd("odd", "1"), "effective_from": "2027-01-01"},
            "the key effective_from",
        ),
        ({**_usd("odd", "1"), "rounding": "up"}, "the key rounding"),
        ({**_usd("odd", "1"), "derived": {"formula": "2"}}, "the key derived"),
        (_says(["sets"]), "a source_relation of the type ['sets']"),
        ({**RELATION, "derived_relation": {"arity": 2}}, "the key derived_relation"),
        (
            {**RELATION, "kind": "derived_relation", "derived_relation": {"arity": 2}},
            "the kind derived_relation",
        ),
        (
            {**RELATION, "data_relation": {"arity": 2, "source": "rows"}},
            "the key data_relation.source",
        ),
        (_says("sets"), "a source_relation of the type sets"),
        (
            {**_usd("odd", "1"), "entity": ["Household"]},
            "a value of entity that isn't text",
        ),
        (
            _version(effective_from=20260101),
            "a value of effective_from that isn't a day",
        ),
        (_version(formula=1.5), "a formula that isn't text (1.5)"),
        (_version(values={1: 5}), "a version with a formula and a table"),
        (_version(until="2026-12-31"), "the key versions.until"),
        (_usd("odd", "asked + a/b"), "a path in a formula (a/b)"),
        (
            _usd("odd", "match asked:\n  late => 1\n  _ => 0"),
            "a name as a pattern of match (late)",
        ),
    ],
)
def test_another_form_is_refused_by_its_name(
    program: Program,
    rule: dict,
    form: str,
) -> None:
    # Nothing reads the rule, and the file that has it is only imported.
    program.file("other", rule)
    program.file("root", _usd("out", "asked"), imports=("other",))
    program.map()
    refused = f"form {MANUAL}/other#{rule['name']}: {form}"
    assert any(reason.startswith(refused) for reason in program.reasons())


@pytest.mark.parametrize("key", ["extends", "sets", "module"])
def test_another_key_of_the_file_is_refused(program: Program, key: str) -> None:
    path: Path = program.file("root", _usd("out", "asked"))
    program.map()
    assert program.reasons() == []
    payload = yaml.safe_load(path.read_text())
    if key == "module":
        payload["module"]["extends"], key = "other", "module.extends"
    else:
        payload[key] = f"{MANUAL}/other"
    path.write_text(yaml.safe_dump(payload))
    [reason] = program.reasons()
    assert reason.startswith(f"form {MANUAL}/root: the key {key}: ")


@pytest.mark.parametrize(
    ("text", "sign"),
    [
        ("rules: &all []\nimports: *all", "the alias all"),
        ("rules: !!seq []", "the tag tag:yaml.org,2002:seq"),
        ("rules: []\nimports: []\nimports: []", "the key imports twice"),
        ("rules: []\nmodule: {<<: {status: a}}", "the merge key <<"),
    ],
)
def test_a_sign_that_the_engine_reads_in_another_way_is_refused(
    program: Program, text: str, sign: str
) -> None:
    path = program.file("other", _usd("odd", "1"))
    program.file("root", _usd("out", "asked"), imports=("other",))
    program.map()
    assert program.reasons() == []
    path.write_text(f"format: rulespec/v1\n{text}\n")
    assert [reason.rpartition(": ")[0] for reason in program.reasons()] == [
        f"form {MANUAL}/other: {sign}"
    ]


def test_a_file_that_no_program_loads_may_have_any_form(program: Program) -> None:
    program.file("other", _says("sets"))
    program.file("root", _usd("out", "asked"))
    program.map()
    assert program.reasons() == []


@pytest.mark.parametrize(
    "rules", [["a rule"], [{"name": "a", "kind": "derived", "versions": 1}]]
)
def test_a_file_of_another_shape_is_no_crash(rules: list) -> None:
    assert len(list(other_forms({"rules": rules}, b""))) == 1


@pytest.mark.parametrize(
    ("word", "alike"),
    [
        *((word, True) for word in ("true", "false", "0", "120", "'yes'")),
        *((word, False) for word in ("yes", "on", "True", "010", "1_000", "1.5", "~")),
    ],
)
def test_a_bare_formula_is_a_word_that_the_engine_reads_alike(
    word: str, alike: bool
) -> None:
    text = f"rules: [{{name: a, kind: derived, versions: [{{formula: {word}}}]}}]"
    found = [] if alike else [("a", f"a formula that isn't text ({word})")]
    assert list(other_forms(yaml.safe_load(text), text.encode())) == found
