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
    _since,
    _usd,
)


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    return Program(tmp_path)


def _says(type_: str, target: str = f"{MANUAL}/root#out", **more) -> dict:
    said = {"type": type_, "target": target, "authority": "state", **more}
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
        (_says("cites"), "a source_relation of the type cites"),
        (_says("restates", value="x"), "the key source_relation.value"),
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
    program.file("other", _says("cites"))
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


LAW = f"{MANUAL}/law#allowance"


def _sets(value: str, target: str = LAW, name: str = "says") -> dict:
    basis = {"delegation": f"{MANUAL}/law#gives"}
    return {**_says("sets", target, value=value, basis=basis), "name": name}


def _state(program: Program, *rules: dict) -> None:
    """A law that says 0, and the State's page that sets its amount."""

    program.file("law", _usd("allowance", "0"), _usd("out", "allowance + 1"))
    program.file("page", *rules, imports=("law",))
    program.map(roots=("law", "page"))


def test_what_a_page_sets_is_read_in_the_place_of_the_law(program: Program) -> None:
    _state(program, _sets(f"{MANUAL}/page#amount"), _usd("amount", "asked * 2"))
    assert program.check() == []
    assert program.slot("asked")["read_by"] == ["amount"]
    [note] = program.assemble().report["notes"]
    assert note.startswith(f"{LAW} is set by the page's amount, whose own days")
    # Before it, the law's own 0 asked for nothing.
    _state(program, _usd("amount", "asked * 2"))
    assert program.assemble().report["unfilled_slots"] == []


def test_a_rule_about_a_thing_behind_a_set_is_refused(program: Program) -> None:
    late = _usd("late", "3", entity="Payment")
    _state(program, _sets(f"{MANUAL}/page#other"), _usd("other", "late"), late)
    assert any("Payment" in why and "late" in why for why in program.reasons())


@pytest.mark.parametrize(
    ("first", "last", "day"),
    [("2026-03-01", None, "2026-01-01"), ("2026-01-01", "2026-06-30", "2026-07-01")],
)
def test_a_gap_in_the_pages_days_is_refused_with_the_day(
    program: Program,
    first: str,
    last: str | None,
    day: str,
) -> None:
    amount = _since(_usd("amount", "5"), first, last)
    _state(program, _sets(f"{MANUAL}/page#amount"), amount)
    refused = f"set {LAW}: the page's amount has no amount on {day}"
    assert refused in program.reasons()


def test_an_older_amount_of_the_page_never_comes_back(program: Program) -> None:
    amount = _usd("amount", "5")
    first, second, third = (dict(*amount["versions"]) for _ in range(3))
    first |= {"effective_from": "2020-01-01", "formula": "3"}
    second |= {"effective_from": "2024-01-01", "formula": "4"}
    third |= {"effective_from": "2026-01-01"}
    amount["versions"] = [first, second, third]
    _state(program, _sets(f"{MANUAL}/page#amount"), amount)
    assert program.reasons() == []
    # From July on, the engine would take the amount of 2024 again.
    third["effective_to"] = "2026-06-30"
    _state(program, _sets(f"{MANUAL}/page#amount"), amount)
    refused = f"set {LAW}: the page's amount has no amount on 2026-07-01"
    assert refused in program.reasons()


@pytest.mark.parametrize(
    ("rules", "why"),
    [
        (
            [_sets(f"{MANUAL}/page#a"), _sets(f"{MANUAL}/page#a", name="again")],
            f"{MANUAL}/page#again and {MANUAL}/page#says set it",
        ),
        ([_sets(f"{MANUAL}/page#gone")], "the second one has to stand in the file"),
        ([_sets("a")], "the second one has to stand in the file"),
        ([_sets(f"{MANUAL}/law#out")], "the second one has to stand in the file"),
        ([_sets(f"{MANUAL}/page#a", f"{MANUAL}/no#rule")], "has to load the first one"),
        ([_sets(f"{MANUAL}/page#a", "allowance")], "has to load the first one"),
        (
            [
                _sets(f"{MANUAL}/page#a"),
                _sets(f"{MANUAL}/page#b", f"{MANUAL}/page#a", "b_"),
            ],
            "which is set itself",
        ),
        ([_sets(f"{MANUAL}/page#a", f"{MANUAL}/page#a")], "which is set itself"),
        ([_sets(f"{MANUAL}/page#person")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#year")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#count")], "another kind of value"),
    ],
)
def test_no_other_set_is_carried_out(
    program: Program,
    rules: list[dict],
    why: str,
) -> None:
    amounts = [
        _usd("a", "5"),
        _usd("b", "6"),
        _usd("person", "5", entity="Person"),
        _usd("year", "5", period="Year"),
        _rule("count", "Household", "Integer", "5"),
    ]
    _state(program, *rules, *amounts)
    refused = [reason for reason in program.reasons() if reason.startswith("set ")]
    assert len(refused) == 1 and why in refused[0]
