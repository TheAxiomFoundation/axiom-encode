"""Which numbers the answers of a program read.

Made-up rules with made-up names and numbers. The first tests write down by hand what the
engine makes of a formula. The last ones let the composer and the engine do it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import dated_rule_join, program_amounts, program_compiled
from axiom_encode.program_amounts import versions_missing
from axiom_encode.program_assemble import run_programs
from axiom_encode.program_compiled import (
    CompileError,
    Number,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_stops import AN_ANSWER
from axiom_encode.program_year_join import (
    CHECKOUT_RULE_PATH,
    require_each_name_once,
)

YEAR = ("2027-01-01", "2027-12-31")
OLD = "2018-01-01"
PAGES = "us-xx:policies/manual"


# --- what the engine writes --------------------------------------------------------


def _value(value) -> dict:
    kind = {bool: "bool", int: "integer", float: "decimal"}.get(type(value), "text")
    return {"kind": kind, "value": str(value) if kind == "decimal" else value}


def _is(value) -> dict:
    return {"kind": "literal", "value": _value(value)}


def _kind(kind: str, value) -> dict:
    return {"kind": "literal", "value": {"kind": kind, "value": value}}


def _asked(name: str) -> dict:
    return {"kind": "input", "name": name}


def _rule(name: str) -> dict:
    return {"kind": "derived", "name": name}


def _row(name: str, index=0) -> dict:
    index = index if isinstance(index, dict) else _is(index)
    return {"kind": "parameter_lookup", "parameter": name, "index": index}


def _two(kind: str, left: dict, right: dict) -> dict:
    return {"kind": kind, "left": left, "right": right}


def _is_it(left: dict, op: str, right: dict) -> dict:
    return _two("comparison", left, right) | {"op": op}


def _all(kind: str, *items: dict) -> dict:
    return {"kind": kind, "items": list(items)}


def _if(condition: dict, then: dict, other: dict) -> dict:
    return {
        "kind": "if",
        "condition": condition,
        "then_expr": then,
        "else_expr": other,
    }


SLOTS = {"current_slot": 1, "related_slot": 0}
SIZE_IS_2 = _is_it(_asked("size"), "eq", _is(2))
NONE_FITS = {"kind": "no_match", "subject": _asked("size"), "patterns": [_is(2)]}


# --- the numbers of a formula ------------------------------------------------------


def _numbers(tree: dict) -> list[tuple[str, ...]]:
    parts = program_compiled._parts(tree)
    return [(part.says, *part.place) for part in parts if isinstance(part, Number)]


@pytest.mark.parametrize(
    ("tree", "numbers"),
    [
        (_is(2200), [("2200",)]),
        (_all("add", _is(91), _is(91)), [("91", "add 1"), ("91", "add 2")]),
        (
            _all(
                "and",
                _is_it(_is(44), "lt", _asked("age")),
                _is_it(_asked("age"), "lt", _is(44)),
            ),
            [("44", "and 1", "? < age"), ("44", "and 2", "age < ?")],
        ),
        (_is_it(_asked("status"), "eq", _is(1)), [("1", "status == ?")]),
        # The engine asks a parameter that is no table for its row 0.
        (
            _is_it(_row("limit"), "gte", _is(0)),
            [("0", "? >= a formula", "row of limit"), ("0", "limit >= ?")],
        ),
        # A match: its key, the row that it asks for, and the key once more.
        (
            _if(SIZE_IS_2, _row("rates", 3), NONE_FITS),
            [
                ("2", "condition", "size == ?"),
                ("3", "then", "row of rates"),
                ("2", "else", "no_match 1"),
            ],
        ),
        (
            NONE_FITS | {"patterns": [_is(1), _is(404)]},
            [("1", "no_match 1"), ("404", "no_match 2")],
        ),
        (
            NONE_FITS | {"subject": _two("sub", _asked("size"), _is(14))},
            [("14", "no_match subject", "sub right"), ("2", "no_match 1")],
        ),
        (_all("max", _is(0), _asked("pay")), [("0", "max 1")]),
        (_two("mul", _is(0.05), _asked("pay")), [("0.05", "mul left")]),
        (
            {"kind": "input_or_else", "name": "pay", "default": _value(0)},
            [("0", "default of pay")],
        ),
        (
            {
                "kind": "sum_related",
                "relation": "people",
                **SLOTS,
                "value": _asked("pay"),
                "where": _is_it(_asked("age"), "gte", _is(65)),
            },
            [("65", "sum_related where", "age >= ?")],
        ),
        (_kind("date", "1962-01-02"), [("1962-01-02",)]),
        (_is("before 1962-01-02"), [("before 1962-01-02",)]),
        (_is("½ of it"), [("½ of it",)]),
        (_is("XX"), []),
        (_is(True), []),
    ],
)
def test_every_number_is_named_where_it_stands(tree: dict, numbers: list) -> None:
    assert _numbers(tree) == numbers


DIGITS = "1.2345678901234567890123456789"


@pytest.mark.parametrize(
    ("tree", "says"),
    [
        (_two("sub", _is(0), _is(5)), ["0", "5"]),
        (_two("sub", _is(0), _two("sub", _is(0), _is(49))), ["0", "0", "49"]),
        (_two("sub", _is(0.0), _kind("decimal", DIGITS)), ["0.0", DIGITS]),
        (_kind("decimal", f"-{DIGITS}"), [f"-{DIGITS}"]),
    ],
)
def test_every_number_is_listed_as_it_is_written(tree: dict, says: list[str]) -> None:
    assert [number[0] for number in _numbers(tree)] == says


@pytest.mark.parametrize(
    ("tree", "why"),
    [
        ({"kind": "new", "amount": _is(5)}, "unknown kind 'new'"),
        ({"nothing": 5}, "unknown kind None"),
        ({"kind": "over_periods", "value": _asked("pay")}, "kind 'over_periods'"),
        (_all("max", {"kind": "new"}), "unknown kind 'new'"),
        (_all("add", _is(1)) | {"but": 5}, "'add' has the unknown field 'but'"),
        ({"kind": "add", "items": _is(1)}, "'add' has as its items: {"),
        ({"kind": "not"}, "'not' has as its item: None"),
        (_asked("pay") | {"default": _is(5)}, "'input' has the unknown field"),
        ({"kind": "input", "name": {"but": 5}}, "'input' has as its name: {"),
        (
            _two("sub", _is(0), _is(74) | {"bonus": _is(713)}),
            "'literal' has the unknown field 'bonus'",
        ),
        ({"kind": "literal", "value": {"kind": "money", "value": 5}}, "kind 'money'"),
        ({"kind": "literal", "value": _value(5) | {"but": 6}}, "a value has the"),
        (_kind("bool", _is(5)), "unknown kind 'bool': {"),
        (_kind("integer", True), "unknown kind 'integer': True"),
        (_kind("integer", 5.5), "unknown kind 'integer': 5.5"),
        (_kind("decimal", 5), "unknown kind 'decimal': 5"),
        (_kind("decimal", "NaN"), "'NaN' is no number"),
        (_kind("date", "20270101"), "'20270101' is no day"),
        (_kind("text", None), "unknown kind 'text': None"),
        (
            {
                "kind": "count_related",
                "relation": "people",
                **SLOTS,
                "current_slot": True,
            },
            "has as its current_slot: True",
        ),
        (
            {"kind": "input_or_else", "name": "pay", "default": _is(5)},
            "unknown kind 'literal'",
        ),
        (NONE_FITS | {"but": 5}, "'no_match' has the unknown field 'but'"),
    ],
)
def test_what_the_reader_does_not_know_is_refused(tree: dict, why: str) -> None:
    with pytest.raises(CompileError, match=why):
        _numbers(tree)


# --- what an answer reaches --------------------------------------------------------


def _parameter(name: str, *versions: tuple, **fields) -> dict:
    """An amount with a version for each (number, first day[, last day])."""

    made = []
    for number, begins, *ends in versions:
        cells = number if isinstance(number, dict) else {0: number}
        values = {str(row): _value(cell) for row, cell in cells.items()}
        days = {"effective_from": begins, "effective_to": ends[0] if ends else None}
        made.append({**days, "values": values})
    return {"id": f"{PAGES}/page#{name}", "name": name, "versions": made} | fields


def _derived(name: str, *versions: tuple, **fields) -> dict:
    """A rule with a version for each (tree, first day[, last day])."""

    made = []
    for tree, begins, *ends in versions or [(_asked("pay"), "2027-01-01")]:
        days = {"effective_from": begins, "effective_to": ends[0] if ends else None}
        made.append({**days, "semantics": "scalar", "expr": tree})
    rule = {"id": f"{PAGES}/page#{name}", "name": name, "versions": made}
    rule |= {"entity": "Household", "dtype": "decimal"}
    return rule | {key: made[-1][key] for key in ("semantics", "expr")} | fields


def _compiled(*rules: dict, relations=(), **program) -> dict:
    tables: dict[str, list] = {"parameters": [], "derived": []}
    for rule in rules:
        tables["derived" if "expr" in rule else "parameters"].append(rule)
    lists = {**tables, "relations": list(relations), "units": []}
    return {"artifact_format_version": 2, "program": lists | program}


def _program(*rules: dict, **program) -> Program:
    return Program(_compiled(*rules, **program))


def _listed(program: Program, days=YEAR, outputs=("out",)) -> list[tuple]:
    found = program_amounts.numbers_reached(program, outputs, *days)
    return [
        (
            one.item[1],
            one.version.begins,
            one.older,
            [n.says for n in one.version.numbers],
        )
        for one in found
    ]


def test_an_older_number_is_listed_with_its_address() -> None:
    out = _derived("out", (_all("add", _row("part"), _is(7)), "2027-01-01"))
    [part, mine] = program_amounts.numbers_reached(
        _program(out, _parameter("part", (2200, "2018-01-01"))), ["out"], *YEAR
    )
    assert part.to_dict() == {
        "name": "part",
        "rule": f"{PAGES}/page#part",
        "began_on": "2018-01-01",
        "older": True,
        "numbers": [{"says": "2200", "place": []}],
        "read_by": ["out"],
    }
    assert (mine.item[1], mine.older) == ("out", False)
    assert str(part).endswith("since 2018-01-01: 2200 (the whole value) <- out")


def test_each_output_is_named_and_nothing_that_no_output_reads() -> None:
    program = _program(
        _derived("out", (_row("shared"), "2027-01-01")),
        _derived("other", (_all("add", _rule("out"), _row("alone")), "2027-01-01")),
        *(
            _parameter(name, (5, "2018-01-01"))
            for name in ("shared", "alone", "unread")
        ),
    )
    found = program_amounts.numbers_reached(program, ["out", "other"], *YEAR)
    assert [(one.item[1], one.read_by) for one in found] == [
        ("alone", ("other",)),
        ("shared", ("other", "out")),
        ("other", ("other",)),
        ("out", ("other", "out")),
    ]


@pytest.mark.parametrize(
    ("versions", "listed"),
    [
        ([(1, "2018-01-01", "2026-12-31"), (2, "2027-01-01")], [("2027-01-01", False)]),
        # An override for a month: the old number holds before and after it.
        (
            [(1, "2018-01-01"), (2, "2027-03-01", "2027-03-31")],
            [("2018-01-01", True), ("2027-03-01", False)],
        ),
        # An override over the whole time: the old one isn't reached.
        (
            [(1, "2018-01-01"), (2, "2027-01-01", "2027-12-31")],
            [("2027-01-01", False)],
        ),
        ([(1, "2018-01-01"), (2, "2028-01-01")], [("2018-01-01", True)]),
        # It holds on its own last day too.
        (
            [(1, "2018-01-01", "2027-01-01"), (2, "2027-01-02")],
            [("2018-01-01", True), ("2027-01-02", False)],
        ),
        # The last day of the time counts too.
        (
            [(1, "2018-01-01"), (36, "2027-12-31")],
            [("2018-01-01", True), ("2027-12-31", False)],
        ),
        # It ended, and nothing follows.
        ([(1, "2018-01-01", "2026-12-31")], []),
        # An override that ends in the year: the old number comes back.
        (
            [(1, "2018-01-01"), (2, "2027-01-01", "2027-03-31")],
            [("2018-01-01", True), ("2027-01-01", False)],
        ),
    ],
)
def test_the_versions_that_hold_in_the_year_are_listed(versions, listed) -> None:
    formulas = [(_is(number), *days) for number, *days in versions]
    for part in (_parameter("part", *versions), _derived("part", *formulas)):
        found = _listed(_program(part), outputs=["part"])
        assert [(begins, older) for _, begins, older, _ in found] == listed


def test_of_two_versions_with_one_first_day_the_later_one_counts() -> None:
    part = _parameter("part", (28, "2018-01-01"), (58, "2018-01-01"))
    assert _listed(_program(part), outputs=["part"]) == [
        ("part", "2018-01-01", True, ["58"])
    ]


def test_a_number_that_a_condition_or_a_relation_reads_is_reached() -> None:
    people = f"{PAGES}/page#relation.people"
    share = {"kind": "sum_related", "relation": people, **SLOTS}
    share |= {"value": _rule("share"), "where": _rule("adult")}
    asks = _is_it(_rule("limit"), "gt", _asked("pay"))
    program = _program(
        _derived("out", (_if(asks, share, _asked("pay")), "2027-01-01")),
        _derived("limit", (_is(43), "2018-01-01")),
        _derived("share", (_is(796), "2019-01-01")),
        _derived("adult", (_is_it(_asked("age"), "gte", _is(18)), "2020-01-01")),
        relations=[{"name": people, "arity": 2}],
    )
    assert _listed(program) == [
        ("adult", "2020-01-01", True, ["18"]),
        ("limit", "2018-01-01", True, ["43"]),
        ("share", "2019-01-01", True, ["796"]),
    ]


def test_the_older_and_undated_numbers_come_first() -> None:
    undated = _derived("m", (_is(187), "2018-01-01")) | {"versions": []}
    all_three = _all("add", _rule("a"), _rule("m"), _rule("z"))
    program = _program(
        _derived("out", (all_three, "2027-01-01")),
        _derived("a", (_is(104), "2027-01-01")),
        _derived("z", (_is(854), "2009-01-01")),
        undated,
    )
    assert _listed(program) == [
        ("m", None, True, ["187"]),
        ("z", "2009-01-01", True, ["854"]),
        ("a", "2027-01-01", False, ["104"]),
    ]


def test_a_rule_that_changes_in_the_year_reaches_another_number() -> None:
    changes = [
        (_asked("pay"), "2018-01-01", "2027-06-30"),
        (_rule("old"), "2027-07-01", "2027-07-31"),
        (_asked("pay"), "2027-08-01"),
    ]
    old = _derived("old", (_is(9), "1990-01-01"))
    program = _program(_derived("out", *changes), old)
    assert _listed(program) == [("old", "1990-01-01", True, ["9"])]
    assert _listed(program, ("2027-01-01", "2027-06-30")) == []


def test_the_number_of_a_filter_has_no_day() -> None:
    people, seniors = f"{PAGES}/page#relation.people", f"{PAGES}/page#relation.seniors"
    count = {"kind": "count_related", "relation": seniors, **SLOTS, "where": None}
    over = _is_it(_asked("age"), "gte", _is(62))
    filters = {"source_relation": people, **SLOTS, "predicate": over}
    relations = [
        {"name": seniors, "arity": 2, "derivation": filters},
        {"name": people, "arity": 2},
    ]
    out = _derived("out", (count, "2027-01-01"))
    [found] = program_amounts.numbers_reached(
        _program(out, relations=relations), ["out"], *YEAR
    )
    assert (found.rule, found.older) == (seniors, True)
    assert found.version.numbers == (Number("62", ("filter", "age >= ?")),)
    # Without its source nobody can tell what it holds.
    with pytest.raises(CompileError, match="which no relations have"):
        _listed(_program(out, relations=relations[:1]))
    for new in ({"limit": 62}, {"slot_entities": ["Person", 62]}):
        relations[0]["derivation"] = filters | new
        with pytest.raises(CompileError, match="a filter has .*(limit|62)"):
            _program(out, relations=relations)


@pytest.mark.parametrize(
    ("cells", "numbers"),
    [
        (
            {10: 9, 2: 0},
            [("2", "row 2", "key"), ("0", "row 2")]
            + [("10", "row 10", "key"), ("9", "row 10")],
        ),
        # The keys count, whatever stands in the cells.
        (
            {18: "adult", 67: "senior"},
            [("18", "row 18", "key"), ("67", "row 67", "key")],
        ),
        ({0: True}, [("0", "row 0", "key")]),
    ],
)
def test_every_key_and_cell_of_a_table_is_listed(cells: dict, numbers: list) -> None:
    table = _parameter("rates", (cells, "2018-01-01"), indexed_by="size")
    [found] = program_amounts.numbers_reached(_program(table), ["rates"], *YEAR)
    assert [(one.says, *one.place) for one in found.version.numbers] == numbers


@pytest.mark.parametrize(
    ("rules", "why"),
    [
        ([_derived("out", (_rule("gone"), "2027-01-01"))], "reads gone, which no der"),
        ([_derived("out", (_row("gone"), "2027-01-01"))], "reads gone, which no par"),
        ([_derived("other")], "doesn't work out out"),
        ([_derived("out"), _derived("out")], "out twice: us-xx"),
        ([_derived("out"), _parameter("out", (5, "2018-01-01"))], "out twice: us-xx"),
        ([_derived("out", id="us:two#in")], "the address of another rule: us:two#in"),
        ([_derived("out", id=5)], "an entry of derived has as its id: 5"),
        ([_derived("out") | {"name": 5}], "an entry of derived has as its name: 5"),
        ([_derived("out", new=5)], "an entry of derived has the unknown field 'new'"),
        ([_derived("out") | {"versions": None}], "has as its versions: None"),
        ([_derived("out", semantics="per_capita")], "its semantics: 'per_capita'"),
        ([_derived("out", dtype="money")], "has as its dtype: 'money'"),
        ([_derived("out", rounding="up")], "has as its rounding: 'up'"),
        ([_derived("out", entity=None)], "has as its entity: None"),
        (
            [_derived("out") | {"versions": {}}],
            "an entry of derived has as its versions: {}",
        ),
        ([_derived("out", expr=_is(5))], "isn't the one of its last version"),
        ([_derived("out", (_is(5), None))], "a version has as its effective_from"),
        ([_derived("out", (_is(5), "2027-02-30"))], "out: not the form that the"),
        ([_derived("out", (_is(5), "20270101"))], "'20270101' is no day"),
        ([_derived("out", (_is(79), ""))], "out: not the form that the"),
        ([_derived("out", (_kind("decimal", "5%"), OLD))], "out: not the form that"),
        (
            [_derived("out", (_is(79), "2027-02-01", "2027-01-31"))],
            "begins on 2027-02-01 and ends on 2027-01-31",
        ),
        # The formula beside the versions is read by itself. A yes isn't a 1.
        (
            [_derived("out", (_is(True), OLD), expr=_kind("bool", 1))],
            "out: a value of the unknown kind 'bool': 1",
        ),
        # The place of the 23 needs the name on the other side.
        (
            [_derived("out", (_is_it(_is(23), "gt", _asked(_is(4))), OLD))],
            "out: not the form that the",
        ),
        # What no answer reads has to be there too.
        ([_derived("out"), _derived("other", (_rule("orphan"), OLD))], "reads orphan"),
        (
            [_derived("out", (_row("orphan"), OLD, "2018-12-31"), (_is(44), YEAR[0]))],
            "reads orphan, which no parameters",
        ),
        ([_derived("out", (_all("max", {"kind": "x"}), "2027-01-01"))], "out: a node"),
        ([_parameter("out")], "out: it has no version"),
        ([_parameter("out", ({0: 5, 7: 6}, "2018-01-01"))], "other rows than row 0"),
        ([_parameter("out", ({7: 6}, "2018-01-01"))], "other rows than row 0"),
    ],
)
def test_a_program_of_another_form_is_refused(rules: list, why: str) -> None:
    with pytest.raises(CompileError, match=why):
        _listed(_program(*rules))


@pytest.mark.parametrize(
    ("compiled", "why"),
    [
        (None, "the compiled program is no object"),
        ({}, "the compiled program has as its "),
        (_compiled() | {"artifact_format_version": 72}, "has format 72, not 2"),
        (_compiled() | {"artifact_format_version": True}, "_version: True"),
        (_compiled() | {"formulas": []}, "has the unknown field 'formulas'"),
        (_compiled(formulas=[]), "the program has the unknown field 'formulas'"),
        (_compiled(extends="us:other"), "the program has as its extends: 'us:other'"),
        (_compiled(parameters={}), "the program has as its parameters: {}"),
        (
            _compiled(units=[{"name": "USD", "kind": "weighted", "factor": _is(71)}]),
            "a unit of the unknown kind 'weighted'",
        ),
        (
            _compiled(units=[{"name": "USD", "kind": "count", "minor_units": 2}]),
            "a unit 'count' has the unknown field 'minor_units'",
        ),
        (_compiled(units=[{"name": "USD", "kind": "currency"}]), "minor_units: None"),
        (_compiled(relations=[{"name": "a", "arity": 2}] * 2), "has a twice"),
    ],
)
def test_what_is_no_program_is_refused(compiled, why: str) -> None:
    with pytest.raises(CompileError, match=why):
        Program(compiled)


def test_what_no_answer_reads_has_to_be_known_too() -> None:
    other = _derived("other", (_all("max", {"kind": "new"}), "2027-01-01"))
    with pytest.raises(CompileError, match="other: a node of the unknown kind 'new'"):
        _program(_derived("out"), other)


def test_the_units_of_the_engine_are_known() -> None:
    units = [{"name": "USD", "kind": "currency", "minor_units": 2}]
    units += [{"name": kind, "kind": kind} for kind in ("count", "ratio", "duration")]
    units += [{"name": "kWh", "kind": "custom", "label": "kilowatt hours"}]
    _program(_derived("out", unit="USD", rounding="half_up"), units=units)


# --- the command -------------------------------------------------------------------


def _argv(folder: Path, composer="/bin/sh", engine="/bin/sh", days=YEAR) -> list[str]:
    options = ["--root", folder / "rulespec-us", "--program-file", folder / "p.yaml"]
    options += ["--composer", composer, "--engine", engine]
    return ["amounts", *map(str, options), "--from", days[0], "--to", days[1]]


@pytest.fixture
def folder(tmp_path: Path, monkeypatch) -> Path:
    """A program file whose program is written down by hand."""

    (tmp_path / "rulespec-us").mkdir()
    (tmp_path / "p.yaml").write_text("{program: us-xx/relief, outputs: [out]}")
    eight = _all("add", *map(_is, range(10, 18)))
    program = _program(_derived("out", (eight, "2018-01-01"), id=None))
    monkeypatch.setattr(program_amounts, "compile_program", lambda *_: program)
    return tmp_path


def test_the_screen_shows_every_number(folder: Path, capsys) -> None:
    out = folder / "list.json"
    assert run_programs([*_argv(folder), "--json", str(out)]) == 0
    said = capsys.readouterr().out
    assert said.startswith("older or undated: 8 numbers in 1 versions\n")
    assert "out, a rule of the program file, since 2018-01-01: 10 (add 1); " in said
    assert all(f"{number} (add " in said for number in range(10, 18))
    [listed] = json.loads(out.read_text())["versions"]
    assert (listed["rule"], len(listed["numbers"])) == (None, 8)


def test_no_file_is_overwritten(folder: Path, capsys) -> None:
    before = (folder / "p.yaml").read_bytes()
    (folder / "link").symlink_to(folder / "nothing")
    for name in ("p.yaml", "link", "rulespec-us/list.json"):
        assert run_programs([*_argv(folder), "--json", str(folder / name)]) == 2
    said = capsys.readouterr().err
    assert "is there already" in said and "must be outside --root" in said
    assert (folder / "p.yaml").read_bytes() == before
    assert not (folder / "nothing").exists()


def test_a_file_that_comes_up_meanwhile_is_not_overwritten(folder, monkeypatch) -> None:
    out, program = folder / "list.json", program_amounts.compile_program()

    def compiled(*_) -> Program:
        out.write_text("of somebody else")
        return program

    monkeypatch.setattr(program_amounts, "compile_program", compiled)
    assert run_programs([*_argv(folder), "--json", str(out)]) == 2
    assert out.read_text() == "of somebody else"


@pytest.mark.parametrize("tool", ["composer", "engine"])
def test_without_one_of_the_two_tools_there_is_no_list(folder, capsys, tool) -> None:
    assert run_programs(_argv(folder, **{tool: folder / "gone"})) == 2
    assert f"the {tool} is missing" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "{}",
        "outputs: []",
        "outputs: [5]",
        "outputs: out",
        "a: [",
        "a: 2027-13-45",
    ],
)
def test_a_file_that_is_no_program_is_refused(folder: Path, capsys, text: str) -> None:
    (folder / "p.yaml").write_text(text)
    assert run_programs(_argv(folder)) == 2
    assert capsys.readouterr().err.startswith("programs amounts: ")


def test_an_output_is_read_without_the_space_around_it(folder: Path, capsys) -> None:
    (folder / "p.yaml").write_text("outputs: [' out ']")
    assert run_programs(_argv(folder)) == 0
    assert "<- out\n" in capsys.readouterr().out
    (folder / "p.yaml").write_text("outputs: [out, ' ']")
    assert run_programs(_argv(folder)) == 2
    assert "has an output without a name" in capsys.readouterr().err


def test_days_that_do_not_exist_are_refused(folder: Path) -> None:
    for days in (("2027-02-30", YEAR[1]), (YEAR[0], "2027-15-01")):
        with pytest.raises(SystemExit) as stopped:
            run_programs(_argv(folder, days=days))
        assert stopped.value.code == 2
    assert run_programs(_argv(folder, days=YEAR[::-1])) == 2


def test_an_answer_ends_before_the_program_does() -> None:
    """Its last day is the last one on which its month can begin."""

    page = _derived("out", (_asked("pay"), "2020-01-01", "2027-06-30"))
    answer = _an_answer("Month", (YEAR[0], "2027-12-01"))
    asked = [["answer_out"], "2027-01-01", "2027-12-31"]
    # Until then, what it reads has to be there.
    gap = ("answer_out", "2027-07-01", f"{PAGES}/page#out")
    assert versions_missing(_program(page, answer), *asked) == [gap]
    page = _derived("out", (_asked("pay"), "2020-01-01"))
    assert versions_missing(_program(page, answer), *asked) == []
    undated = _program(page, answer | {"versions": []})
    with pytest.raises(CompileError, match="no assembled program has answers for"):
        versions_missing(undated, *asked)
    # Nothing else may end before the program does.
    for change in (
        {"source": "a page"},
        {"id": f"{PAGES}/page#answer_out"},
        {"name": "out_answer"},
    ):
        other = answer | change
        lacks = versions_missing(_program(page, other), [other["name"]], *asked[1:])
        assert [day for _, day, _ in lacks] == ["2027-12-02"]


def _an_answer(period: str, *days: tuple[str, str]) -> dict:
    """``answer_out`` as the assembler writes it, with a version for each time."""

    answer = _derived("answer_out", *((_rule("out"), *one) for one in days), id=None)
    return answer | {"source": f"{AN_ANSWER}{PAGES}/page#out", "period": period}


@pytest.mark.parametrize(
    ("period", "days"),
    [
        # A hole, and a second version on top of the first one.
        ("Month", [(YEAR[0], "2027-06-01"), ("2027-08-01", "2027-12-01")]),
        ("Month", [(YEAR[0], "2027-12-01"), ("2027-06-01", "2027-06-01")]),
        # No month or year begins on the last day, or there's no last day.
        ("Month", [(YEAR[0], "2027-06-30")]),
        ("Year", [(YEAR[0], YEAR[1])]),
        ("Year", [(YEAR[0], "2027-04-01")]),
        ("Month", [(YEAR[0],)]),
        ("Year", [(YEAR[0],)]),
        # More than twelve months, and a period that no answer has.
        ("Month", [(YEAR[0], "2028-01-01")]),
        ("Week", [(YEAR[0], "2027-12-01")]),
    ],
)
def test_an_answer_with_other_days_is_refused(period, days) -> None:
    page = _derived("out", (_asked("pay"), "2020-01-01"))
    program = _program(page, _an_answer(period, *days))
    for ask in (versions_missing, program_amounts.numbers_reached):
        with pytest.raises(
            CompileError, match=f"has answers for these days: .*{period}"
        ):
            ask(program, ["answer_out"], *YEAR)


@pytest.mark.parametrize(
    ("period", "ends", "asked", "listed"),
    [
        ("Month", "2027-01-01", ("2027-01-01", "2027-01-31"), ["41"]),
        ("Month", "2027-01-01", ("2027-02-01", "2027-02-28"), None),
        ("Month", "2027-01-01", ("2026-12-01", "2027-01-31"), None),
        ("Month", "2027-12-01", ("2027-03-01", "2027-09-30"), ["63"]),
        ("Year", "2027-01-01", YEAR, ["41", "63"]),
        # No year begins and ends in these nine months.
        ("Year", "2027-01-01", ("2027-01-01", "2027-09-30"), None),
    ],
)
def test_an_answer_is_asked_for_its_own_time_only(period, ends, asked, listed) -> None:
    page = _derived("out", (_row("part"), "2020-01-01"))
    part = _parameter("part", (41, "2020-01-01"), (63, "2027-02-01"))
    program = _program(page, part, _an_answer(period, (YEAR[0], ends)))
    if listed:
        found = program_amounts.numbers_reached(program, ["answer_out"], *asked)
        parts = [one.version.numbers[0].says for one in found if one.item[1] == "part"]
        assert parts == listed
        assert versions_missing(program, ["answer_out"], *asked) == []
        return
    for ask in (versions_missing, program_amounts.numbers_reached):
        with pytest.raises(
            CompileError, match="no answer from .*, only from 2027-01-01 to"
        ):
            ask(program, ["answer_out"], *asked)


def test_all_answers_are_of_one_program() -> None:
    page = _derived("out", (_asked("pay"), "2020-01-01"))

    def ask(*answers: tuple[str, str], last=YEAR[1]) -> list:
        made = [
            _an_answer(period, (YEAR[0], ends)) | {"name": f"answer_{place}"}
            for place, (period, ends) in enumerate(answers)
        ]
        names = [answer["name"] for answer in made]
        return versions_missing(_program(page, *made), names, YEAR[0], last)

    months, year = ("Month", "2027-12-01"), ("Year", YEAR[0])
    assert ask(months, year) == ask(months, months) == []
    # The answer of a shorter program, also if only its own days are asked.
    for other in (months, year):
        with pytest.raises(CompileError, match="no assembled program has answers for"):
            ask(("Month", "2027-11-01"), other, last="2027-11-30")


def test_an_answer_that_another_output_reads_has_to_be_there() -> None:
    page = _derived("out", (_asked("pay"), "2020-01-01"))
    more = _derived("more", (_rule("answer_out"), "2020-01-01"))
    program = _program(page, _an_answer("Month", (YEAR[0], "2027-12-01")), more)
    rule = "answer_out"
    assert versions_missing(program, ["more"], *YEAR) == [("more", "2027-12-02", rule)]


@pytest.mark.parametrize(("period", "last"), [("Month", "12-01"), ("Year", "01-01")])
def test_an_amount_is_read_until_the_answered_period_ends(period, last) -> None:
    answer = _an_answer(period, (YEAR[0], f"2027-{last}"))
    page = _derived("out", (_row("part"), "2020-01-01"))
    asked = ["answer_out"], *YEAR

    def program(*versions: tuple) -> Program:
        return _program(page, answer, _parameter("part", *versions))

    def amounts(program: Program) -> list[tuple]:
        found = program_amounts.numbers_reached(program, *asked)
        found = [one for one in found if one.item[1] == "part"]
        return [(one.version.numbers[0].says, one.older, one.until) for one in found]

    assert amounts(program((7, "2020-01-01"))) == [("7", True, YEAR[1])]
    # The amount ends before the last month or in the middle of it.
    for ends, day in (("2027-11-30", "2027-12-01"), ("2027-12-15", "2027-12-16")):
        gap = ("answer_out", day, f"{PAGES}/page#part")
        ended = program((7, "2020-01-01", ends))
        assert versions_missing(ended, *asked) == [gap]
    both = program((7, "2020-01-01", "2027-12-15"), (9, "2027-12-16"))
    assert amounts(both) == [("7", True, "2027-12-15"), ("9", False, YEAR[1])]
    assert versions_missing(both, *asked) == []


# --- the build ---------------------------------------------------------------------


def _file(root: Path, page: str, *rules: dict, imports=()) -> None:
    path = root / "us-xx" / "policies" / "manual" / f"{page}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "rulespec/v1",
        "module": {"summary": f"The page {page}."},
        "imports": [f"{PAGES}/{name}" for name in imports],
        "rules": list(rules),
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _made(name: str, formula, begins="2018-01-01", ends=None, **fields) -> dict:
    """A rule as a file writes it: an amount, or a formula about a household."""

    version = {"effective_from": begins, "formula": str(formula)}
    kind = {"kind": "parameter"}
    if not str(formula).isdigit():
        kind = {"kind": "derived", "entity": "Household", "period": "Month"}
        # With a last day, each engine version writes the first one too.
        ends = ends or "2029-12-31"
    version |= {"effective_to": ends} if ends else {}
    about = {"name": name, **kind, "dtype": "Money", "unit": "USD"}
    return about | fields | {"versions": [version]}


def _build(folder: Path, place: str, says: str | None = None, **program) -> Program:
    """Build with a composer that copies the program file and an engine that says this."""

    tools = []
    says = json.dumps(_compiled(_derived("out"))) if says is None else says
    for name, script in (
        ("composer", 'cp "$1" "$3"'),
        ("engine", f"cat > \"$5\" <<'END'\n{says}\nEND"),
    ):
        tools.append(folder / name)
        tools[-1].write_text(f"#!/bin/sh\n{script}\n")
        tools[-1].chmod(0o755)
    file = folder / place
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(yaml.safe_dump({"outputs": ["out"]} | program))
    return compile_program(folder / "rulespec-us", file, Tools(*tools))


def _relation(name: str, kind="data_relation") -> dict:
    return {"name": name, "kind": kind}


BY_SIZE = _made("cap", 0) | {"indexed_by": "size"}
BY_SIZE["versions"] = [{"effective_from": OLD, "values": {2: 698, 3: 887}}]


@pytest.mark.parametrize(
    ("one", "two", "own"),
    [
        (BY_SIZE, _made("cap", 572), []),
        (BY_SIZE, _made("cap", "pay + 1"), []),
        (_relation("cap"), _made("cap", 572), []),
        (_relation("cap", "source_relation"), _made("cap", 572), []),
        (_relation("cap"), _made("other", 1), [_made("cap", "pay + 1")]),
    ],
)
def test_a_name_that_two_files_state_is_refused(tmp_path, one, two, own) -> None:
    root, pages = tmp_path / "rulespec-us", ["one", "two"]
    for rules in ((one, two), (two, one)):
        for page, rule in zip(pages, rules, strict=True):
            _file(root, page, rule)
        _file(root, "root", imports=pages)
        with pytest.raises(ValueError, match="both state cap") as refused:
            _build(tmp_path, "p.yaml", imports=[f"{PAGES}/root"], rules=own)
        places = ["the program file"] if own else [f"{PAGES}/one", f"{PAGES}/two"]
        assert all(place in str(refused.value) for place in places)


def test_two_relations_may_have_one_name(tmp_path) -> None:
    root, imports = tmp_path / "rulespec-us", [f"{PAGES}/one", f"{PAGES}/two"]
    _file(root, "one", _relation("cap"), _relation("sets", "source_relation"))
    _file(root, "two", _relation("cap", "derived_relation"))
    _build(tmp_path, "p.yaml", imports=imports)
    with pytest.raises(ValueError, match="manual/gone has no readable module"):
        _build(tmp_path, "p.yaml", imports=[*imports, f"{PAGES}/gone"])


@pytest.mark.parametrize(
    ("checkout", "target", "first"),
    [
        ("rulespec-us", "us-xx:cap", "rulespec-us-xx/cap.yaml"),
        ("rulespec-us", "us:cap", "cap.yaml"),
        ("other", "us:cap", "rulespec-us/cap.yaml"),
        ("other", "us-xx:cap", "rulespec-us/us-xx/cap.yaml"),
    ],
)
def test_a_file_in_front_of_an_imported_one_is_refused(
    tmp_path, checkout, target, first
) -> None:
    root, program = tmp_path / checkout, tmp_path / "composed.yaml"
    program.write_text(yaml.safe_dump({"imports": [target]}))
    text = yaml.safe_dump({"format": "rulespec/v1", "rules": [_made("cap", 572)]})
    for place in (target.replace(":", "/") + ".yaml", first):
        (root / place).parent.mkdir(parents=True, exist_ok=True)
        (root / place).write_text(text)
    with pytest.raises(ValueError, match=f"^{first} stands before the file of "):
        require_each_name_once(program, root)
    (root / first).unlink()
    require_each_name_once(program, root)


@pytest.mark.parametrize("rules", [["cap"], {"cap": 5}, 5, [5]])
def test_a_file_with_rules_of_another_form_is_refused(tmp_path, rules) -> None:
    page = tmp_path / "rulespec-us/us-xx/policies/manual/page.yaml"
    page.parent.mkdir(parents=True)
    page.write_text(yaml.safe_dump({"format": "rulespec/v1", "rules": rules}))
    with pytest.raises(CompileError, match="no program came out"):
        _build(tmp_path, "p.yaml", imports=[f"{PAGES}/page"])


def test_a_field_that_is_there_twice_is_refused(tmp_path) -> None:
    (tmp_path / "rulespec-us").mkdir()
    says = json.dumps(_compiled(_derived("out", (_is(114), OLD))))
    _build(tmp_path, "p.yaml", says)
    twice = says.replace('"value": 114', '"value": 713, "value": 114')
    with pytest.raises(CompileError, match="has the field 'value' twice"):
        _build(tmp_path, "p.yaml", twice)


def test_a_program_file_of_the_checkout_stands_below_programs(tmp_path) -> None:
    for place in ("programs/us-xx/relief.yaml", "us-xx/programs/relief.yaml"):
        _build(tmp_path, f"rulespec-us/{place}")
    for place in ("relief.yaml", "docs/a.yaml", "programs/_old/a.yaml", "programs/a"):
        with pytest.raises(CompileError, match=f"{place}: a program file of a check"):
            _build(tmp_path, f"rulespec-us/{place}")


# --- with the composer and the engine ----------------------------------------------


@pytest.fixture
def real(tmp_path: Path, real_program_tools, capsys):
    """Build a program with the real tools; give its list, or the refusal."""

    tools = (real_program_tools.composer, real_program_tools.program_engine)

    def run(days=YEAR, **program) -> list | str:
        spec = {"program": "us-xx/relief", "period": "2027-01", "outputs": ["out"]}
        spec["scope"] = {"state": ["policies/manual/root"]}
        (tmp_path / "p.yaml").write_text(yaml.safe_dump(spec | program))
        found = tmp_path / "found.json"
        found.unlink(missing_ok=True)
        argv = [*_argv(tmp_path, *tools, days=days), "--json", str(found)]
        if run_programs(argv):
            return capsys.readouterr().err
        return [
            (
                (one["rule"] or one["name"]).removeprefix(PAGES),
                one["began_on"],
                [" / ".join([n["says"], *n["place"]]) for n in one["numbers"]],
            )
            for one in json.loads(found.read_text())["versions"]
        ]

    run.root = tmp_path / "rulespec-us"
    return run


def test_the_engine_an_import_of_an_import_counts(real) -> None:
    table = {"effective_from": "2018-01-01", "values": {1: 332, 2: 478}}
    rates = {"name": "rates", "kind": "parameter", "dtype": "Money", "unit": "USD"}
    _file(real.root, "table", rates | {"indexed_by": "size", "versions": [table]})
    _file(real.root, "middle", _made("middle", "rates[size]"), imports=["table"])
    _file(real.root, "root", _made("out", "middle"), imports=["middle"])
    cells = ["1 / row 1 / key", "332 / row 1", "2 / row 2 / key", "478 / row 2"]
    assert real() == [("/table#rates", OLD, cells)]


def test_the_engine_signs_keys_and_equal_numbers(real) -> None:
    formula = "match status:\n    1 => pay * -0.075\n    2 => 91 + 91\n    _ => 0"
    _file(real.root, "root", _made("out", formula))
    numbers = [
        "1 / condition / status == ?",
        "0 / then / mul right / sub left",
        "0.075 / then / mul right / sub right",
        "2 / else / condition / status == ?",
        "91 / else / then / add 1",
        "91 / else / then / add 2",
        "0 / else / else",
    ]
    assert real() == [("/root#out", OLD, numbers)]


def test_the_engine_a_rule_that_sets_another(real) -> None:
    relation = {
        "type": "sets",
        "basis": {"delegation": f"{PAGES}/base#base_limit"},
        "target": f"{PAGES}/base#base_limit",
        "value": f"{PAGES}/root#local_limit",
    }
    sets = {"name": "local_sets_base", "kind": "source_relation"}
    rules = [_made("out", "base_limit + pay"), _made("local_limit", 455)]
    _file(real.root, "base", _made("base_limit", 110))
    _file(
        *(real.root, "root", *rules, sets | {"source_relation": relation}),
        imports=["base"],
    )
    # The rule keeps its address and has the amount of the other one.
    assert real() == [
        ("/base#base_limit", OLD, ["455"]),
        ("/root#out", OLD, ["0 / add 1 / row of base_limit"]),
    ]


def test_the_engine_two_years_of_one_document(real) -> None:
    rule = real.root / CHECKOUT_RULE_PATH
    rule.parent.mkdir(parents=True)
    rule.write_bytes(Path(dated_rule_join.__file__).read_bytes())
    years = (("one", 310, "2026-01-01", "2026-12-31"), ("two", 340, *YEAR))
    periods = []
    for page, amount, first, last in years:
        _file(real.root, page, _made("part", amount, first))
        period = {"from": first, "to": last, "source": "its first line"}
        periods.append(period | {"modules": [f"{PAGES}/{page}"]})
    declared = real.root / dated_rule_join.SERIES_PATH
    declared.parent.mkdir(parents=True)
    series = {"format": dated_rule_join.SERIES_FORMAT}
    series["series"] = [{"id": "yearly-table", "periods": periods}]
    declared.write_text(json.dumps(series))
    _file(real.root, "root", _made("out", "part"), imports=["one", "two"])
    reads = ("/root#out", OLD, ["0 / row of part"])
    assert real() == [reads, ("/one#part", "2027-01-01", ["340"])]
    both = [("/one#part", "2026-01-01", ["310"]), ("/one#part", "2027-01-01", ["340"])]
    assert real(("2026-01-01", "2027-12-31")) == [reads, *both]
    # A program that loads one year alone gets no other.
    _file(real.root, "root", _made("out", "part"), imports=["one"])
    assert real(("2026-01-01", "2026-12-31")) == [reads, both[0]]


def test_the_engine_one_name_in_two_files_gives_no_list(real) -> None:
    _file(real.root, "one", _made("limit", 375))
    _file(real.root, "two", _made("limit", 810))
    for order in (["one", "two"], ["two", "one"]):
        _file(real.root, "root", _made("out", "limit"), imports=order)
        assert "limit" in real()


def test_the_engine_a_filter_and_a_rule_of_the_program_itself(real) -> None:
    slots = ["Person", "Household"]
    people = {"name": "member_of_home", "kind": "data_relation"}
    people["data_relation"] = {"arity": 2, "arguments": slots}
    seniors = _made("seniors", "age >= 62", "2018-01-01", "2018-12-31")
    seniors = {key: seniors[key] for key in ("name", "versions")}
    seniors |= {"kind": "derived_relation", "derived_relation": {"arity": 2}}
    seniors["derived_relation"] |= {
        "source_relation": f"{PAGES}/root#relation.member_of_home",
        "entity": "Household",
        "member_relation": "senior_of_home",
        "slot_entities": slots,
    }
    rules = (_made("count", "len(seniors)"), people, seniors)
    _file(real.root, "root", *rules, imports=["other"])
    # A relation of the same name in another file is another one.
    _file(real.root, "other", people)
    entry = {"name": "out", "pattern": "derived_formula", "formula": "count + 221"}
    entry |= {"entity": "Household", "dtype": "Money", "period": "Month"}
    entry |= {"unit": "USD", "effective_from": "2018-01-01"}
    [own, seniors] = real(transformations=[entry])
    # Not every engine version writes the first day of a rule without a last one.
    assert own in [("out", day, ["221 / add 2"]) for day in (None, OLD)]
    assert seniors == ("/root#relation.seniors", None, ["62 / filter / age >= ?"])


def test_the_engine_ages_as_keys_and_a_sign_in_a_sign(real) -> None:
    table = {"effective_from": OLD, "values": {18: "adult", 67: "senior"}}
    band = {"name": "band", "kind": "parameter", "dtype": "Text"}
    band |= {"indexed_by": "age", "versions": [table]}
    formula = "if band[age] == 'adult': 0 - (0 - 49) else: cash[0]"
    _file(real.root, "root", _made("out", formula), band, _made("cash", 12))
    assert real(outputs=[" out "]) == [
        ("/root#band", OLD, ["18 / row 18 / key", "67 / row 67 / key"]),
        ("/root#cash", OLD, ["12"]),
        (
            "/root#out",
            OLD,
            [
                "0 / then / sub left",
                "0 / then / sub right / sub left",
                "49 / then / sub right / sub right",
                "0 / else / row of cash",
            ],
        ),
    ]
