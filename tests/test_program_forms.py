"""A program loads only files whose forms the assembler follows, each by a closed list."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_forms as forms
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


def _more() -> dict:
    return {"source": "a page", "metadata": {"proof": {}}}


#: A file in which every form of the list stands once.
FILE = [
    {**_usd("out", "match asked:\n  0 => 1\n  _ => asked / 2  # a/b"), **_more()},
    {**_table(effective_to="2026-12-31"), "unit": "USD", "period": "Year", **_more()},
    {
        **RELATION,
        **_more(),
        "data_relation": RELATION["data_relation"] | {"predicate": "member_of_home"},
    },
    {**_says("restates"), "source": "a page", "verification": {"status": "read"}},
    {**_says("delegates"), "name": "gives"},
]


def _stated(rules: list[dict]) -> set[tuple[str, str]]:
    """Every key of a rule, of its body and of its versions, with its place."""

    found = {(rule["kind"], key) for rule in rules for key in rule}
    for rule in rules:
        found |= {(f"{rule['kind']}.", key) for key in rule.get(rule["kind"], ())}
        found |= {("versions", key) for one in rule.get("versions", ()) for key in one}
    return found


def test_what_stands_on_the_list_is_no_reason(program: Program) -> None:
    path: Path = program.file("root", *FILE)
    payload = yaml.safe_load(path.read_text())
    payload |= {"imports": [], "inputs": []}
    said = forms.MODULE - {"kind", "source_verification"}
    payload["module"] |= dict.fromkeys(said, "a word")
    path.write_text(yaml.safe_dump(payload))
    program.map()
    assert program.reasons() == []

    # Nothing of the list is missing here. A composition has a refusal of its own.
    assert {*payload} == forms.FILE
    assert {*payload["module"]} | {"kind"} == forms.MODULE
    listed = {(kind, key) for kind, keys in forms.RULES.items() for key in keys}
    listed |= {(f"{kind}.", key) for kind, keys in forms.BODIES.items() for key in keys}
    listed |= {("versions", key) for key in forms.VERSION}
    assert _stated(FILE) == listed


def _version(**change) -> dict:
    rule = _usd("odd", "1")
    rule["versions"][0] |= change
    return rule


def _two_bodies() -> dict:
    """An older version with a formula, and a newer one with a table."""

    old = {"effective_from": "2025-01-01", "effective_to": "2025-12-31", "formula": "7"}
    table = _table()
    return {**table, "versions": [old, *table["versions"]]}


@pytest.mark.parametrize(
    ("rule", "form"),
    [
        ({**_usd("odd", "1"), "name": False}, "a name that isn't text"),
        ({**_usd("odd", "1"), "name": "a/b"}, "a name that isn't one word"),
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
        (_version(formula=["1"]), "a formula that isn't text (a list or a table)"),
        (_version(formula=""), "a version without a formula or a table"),
        (_version(values={1: 5}), "a formula and a table in one rule"),
        (_two_bodies(), "a formula and a table in one rule"),
        (_table(values={}), "a version without a formula or a table"),
        (_table(values=[5]), "values that aren't a table"),
        (
            {
                **RELATION,
                "data_relation": {"arity": 2, "arguments": ["Payment", False]},
            },
            "a value of data_relation.arguments that isn't a list of texts",
        ),
        (_version(until="2026-12-31"), "the key versions.until"),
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


_VERSIONS = "rules: [{name: odd, kind: derived, versions: "
ODD = (
    _VERSIONS + "[{effective_from: '2025-01-01', <<: {formula: 3}}]}]",
    _VERSIONS + "[{formula: {a: 1}}]}]",
    "rules: [{name: odd, kind: source_relation, source_relation: {type: cites}}]",
    "module: a word",
)


@pytest.mark.parametrize("text", ODD)
def test_only_a_file_that_the_program_loads_can_refuse_it(
    program: Program, text: str
) -> None:
    path = program.file("other", _usd("odd", "1"))
    path.write_text(f"format: rulespec/v1\n{text}\n")
    program.file("root", _usd("out", "asked"))
    program.map()
    assert program.reasons() == []
    program.file("root", _usd("out", "asked"), imports=("other",))
    assert any(reason.startswith("form ") for reason in program.reasons())


@pytest.mark.parametrize(
    "rules", [["a rule"], [{"name": "a", "kind": "derived", "versions": 1}]]
)
def test_a_file_of_another_shape_is_no_crash(rules: list) -> None:
    assert len(list(forms.other_forms({"rules": rules}))) == 1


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
    assert forms.load_rule_file(text.encode())[1] == found


@pytest.mark.parametrize("read_too", [False, True])
def test_an_import_is_in_the_pool_that_the_request_names(
    program: Program, read_too: bool
) -> None:
    # What is read besides, for the report or for a declared year, is in nobody's pool.
    program.file("other", _usd("aside", "1"))
    program.file("root", _usd("out", "asked"), imports=("other",))
    beside = {"report_unread": [f"{MANUAL}/other"]} if read_too else {}
    program.map(pool=[f"{MANUAL}/root"], **beside)
    assembly = program.assemble()
    assert assembly.report["imports_outside_pool"] == [f"{MANUAL}/other"]
    refused = [one.slot for one in assembly.refusals if one.op == "form"]
    assert refused == [f"{MANUAL}/other"]
