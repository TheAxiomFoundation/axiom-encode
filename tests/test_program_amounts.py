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
from axiom_encode.program_assemble import run_programs
from axiom_encode.program_compiled import CompileError, Number, Program
from axiom_encode.program_year_join import CHECKOUT_RULE_PATH

YEAR = ("2027-01-01", "2027-12-31")
PAGES = "us-xx:policies/manual"


# --- what the engine writes --------------------------------------------------------


def _value(value) -> dict:
    kind = {bool: "bool", int: "integer", float: "decimal"}.get(type(value), "text")
    return {"kind": kind, "value": str(value) if kind == "decimal" else value}


def _is(value) -> dict:
    return {"kind": "literal", "value": _value(value)}


def _kind(kind: str, value: str) -> dict:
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
    parts = program_compiled._parts(tree, frozenset({"rates"}))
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
        (_is_it(_row("limit"), "gte", _is(0)), [("0", "limit >= ?")]),
        # A match: its keys, the row that it asks for, and none twice.
        (
            _if(SIZE_IS_2, _row("rates", 3), NONE_FITS),
            [("2", "condition", "size == ?"), ("3", "then", "row of rates")],
        ),
        (_row("rates", 0), [("0", "row of rates")]),
        # The engine asks a parameter that is no table for its row 0.
        (_row("limit"), []),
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
        (_two("sub", _is(0), _is(5)), ["-5"]),
        (_two("sub", _is(0.0), _kind("decimal", DIGITS)), [f"-{DIGITS}"]),
        (_two("sub", _is(0), _two("sub", _is(0), _is(5))), ["5"]),
        (_two("sub", _is(1), _is(5)), ["1", "5"]),
        (_two("sub", _is(0), _asked("pay")), ["0"]),
        (_two("sub", _kind("date", "2027-01-01"), _is(5)), ["2027-01-01", "5"]),
    ],
)
def test_a_minus_sign_keeps_every_digit(tree: dict, says: list[str]) -> None:
    assert [number[0] for number in _numbers(tree)] == says


@pytest.mark.parametrize(
    ("tree", "why"),
    [
        ({"kind": "new", "amount": _is(5)}, "unknown kind 'new'"),
        ({"nothing": 5}, "unknown kind None"),
        ({"kind": "over_periods", "value": _asked("pay")}, "kind 'over_periods'"),
        (_all("max", {"kind": "new"}), "unknown kind 'new'"),
        (_all("add", _is(1)) | {"but": 5}, "'add' has the unknown field 'but'"),
        ({"kind": "add", "items": _is(1)}, "items of a node 'add' is no list"),
        ({"kind": "not"}, "'not' lacks its item"),
        (_asked("pay") | {"default": _is(5)}, "'input' has the unknown field"),
        ({"kind": "input", "name": {"but": 5}}, "name of a node 'input' is no word"),
        ({"kind": "literal", "value": {"kind": "money", "value": 5}}, "kind 'money'"),
        ({"kind": "literal", "value": _value(5) | {"but": 6}}, "a value has the"),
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
    return {"id": f"{PAGES}/page#{name}", "name": name, "versions": made} | fields


def _program(*rules: dict, relations=()) -> Program:
    tables: dict[str, list] = {"parameters": [], "derived": []}
    for rule in rules:
        cells = any("values" in version for version in rule["versions"])
        tables["parameters" if cells else "derived"].append(rule)
    return Program({**tables, "relations": list(relations)})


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
    [mine, part] = program_amounts.numbers_reached(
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
    out = _derived("out", (_row("part"), "2027-01-01"))
    found = _listed(_program(out, _parameter("part", *versions)))
    assert [(begins, older) for _, begins, older, _ in found] == listed


def test_a_rule_that_changes_in_the_year_reaches_another_number() -> None:
    changes = [
        (_asked("pay"), "2018-01-01", "2027-06-30"),
        (_row("old"), "2027-07-01", "2027-07-31"),
        (_asked("pay"), "2027-08-01"),
    ]
    program = _program(_derived("out", *changes), _parameter("old", (9, "1990-01-01")))
    assert _listed(program) == [("old", "1990-01-01", True, ["9"])]
    assert _listed(program, ("2027-01-01", "2027-06-30")) == []


def test_a_number_without_a_first_day_is_always_older() -> None:
    out = _derived("out") | {"versions": [], "semantics": "scalar", "expr": _is(5)}
    assert _listed(_program(out)) == [("out", None, True, ["5"])]


def test_the_number_of_a_filter_has_no_day() -> None:
    people, seniors = f"{PAGES}/page#relation.people", f"{PAGES}/page#relation.seniors"
    count = {"kind": "count_related", "relation": seniors, **SLOTS, "where": None}
    over = _is_it(_asked("age"), "gte", _is(62))
    filters = {"source_relation": people, **SLOTS, "predicate": over}
    relations = [{"name": seniors, "derivation": filters}, {"name": people}]
    out = _derived("out", (count, "2027-01-01"))
    [found] = program_amounts.numbers_reached(
        _program(out, relations=relations), ["out"], *YEAR
    )
    assert (found.rule, found.older) == (seniors, True)
    assert found.version.numbers == (Number("62", ("filter", "age >= ?")),)
    # Without its source nobody can tell what it holds.
    with pytest.raises(CompileError, match="which no relations have"):
        _listed(_program(out, relations=relations[:1]))


def test_every_cell_of_a_table_is_listed_by_its_row() -> None:
    rates = _parameter("rates", ({10: 9, 2: 0}, "2018-01-01"), indexed_by="size")
    out = _derived("out", (_row("rates", _asked("size")), "2027-01-01"))
    [found] = program_amounts.numbers_reached(_program(out, rates), ["out"], *YEAR)
    numbers = [(number.says, *number.place) for number in found.version.numbers]
    assert numbers == [("0", "row 2"), ("9", "row 10")]


@pytest.mark.parametrize(
    ("rules", "why"),
    [
        ([_derived("out", (_rule("gone"), "2027-01-01"))], "reads gone, which no der"),
        ([_derived("out", (_row("gone"), "2027-01-01"))], "reads gone, which no par"),
        ([_derived("other")], "works out out 0 times"),
        ([_derived("out"), _derived("out", id="us:two#out")], "out twice: us-xx"),
        ([_derived("out"), _parameter("out", (5, "2018-01-01"))], "out 2 times"),
        ([_derived("out", new=5)], "an entry of derived has the unknown field 'new'"),
        ([_derived("out", (_is(5), None))], "out: not the form that the engine"),
        ([_derived("out", (_is(5), "2027-02-30"))], "out: not the form that the"),
        ([_derived("out", (_is(5), "20270101"))], "'20270101' is no day"),
        ([_derived("out", (_all("max", {"kind": "x"}), "2027-01-01"))], "out: a form"),
    ],
)
def test_a_program_of_another_form_is_refused(rules: list, why: str) -> None:
    with pytest.raises(CompileError, match=why):
        _listed(_program(*rules))


@pytest.mark.parametrize("compiled", [None, [], {}, {"parameters": {}}])
def test_what_is_no_program_is_refused(compiled) -> None:
    with pytest.raises(CompileError, match="has no list of parameters"):
        Program(compiled)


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
    assert "began before 2027-01-01: 8 numbers in 1 versions\n" in said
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


def test_days_that_do_not_exist_are_refused(folder: Path) -> None:
    for days in (("2027-02-30", YEAR[1]), (YEAR[0], "2027-15-01")):
        with pytest.raises(SystemExit) as stopped:
            run_programs(_argv(folder, days=days))
        assert stopped.value.code == 2
    assert run_programs(_argv(folder, days=YEAR[::-1])) == 2


# --- with the composer and the engine ----------------------------------------------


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
    version |= {"effective_to": ends} if ends else {}
    kind = {"kind": "parameter"}
    if not str(formula).isdigit():
        kind = {"kind": "derived", "entity": "Household", "period": "Month"}
    about = {"name": name, **kind, "dtype": "Money", "unit": "USD"}
    return about | fields | {"versions": [version]}


@pytest.fixture
def real(tmp_path: Path, real_program_tools, capsys):
    """Build a program with the real tools; give the numbers by rule, or the refusal."""

    tools = (real_program_tools.composer, real_program_tools.program_engine)

    def run(days=YEAR, **program) -> dict | str:
        spec = {"program": "us-xx/relief", "period": "2027-01", "outputs": ["out"]}
        spec["scope"] = {"state": ["policies/manual/root"]}
        (tmp_path / "p.yaml").write_text(yaml.safe_dump(spec | program))
        found = tmp_path / "found.json"
        found.unlink(missing_ok=True)
        argv = [*_argv(tmp_path, *tools, days=days), "--json", str(found)]
        if run_programs(argv):
            return capsys.readouterr().err
        return {
            (one["rule"] or one["name"]).removeprefix(PAGES): [
                " / ".join([number["says"], *number["place"]])
                for number in one["numbers"]
            ]
            for one in json.loads(found.read_text())["versions"]
        }

    run.root = tmp_path / "rulespec-us"
    return run


def test_the_engine_an_import_of_an_import_counts(real) -> None:
    table = {"effective_from": "2018-01-01", "values": {1: 332, 2: 478}}
    rates = {"name": "rates", "kind": "parameter", "dtype": "Money", "unit": "USD"}
    _file(real.root, "table", rates | {"indexed_by": "size", "versions": [table]})
    _file(real.root, "middle", _made("middle", "rates[size]"), imports=["table"])
    _file(real.root, "root", _made("out", "middle"), imports=["middle"])
    assert real() == {"/table#rates": ["332 / row 1", "478 / row 2"]}


def test_the_engine_signs_keys_and_equal_numbers(real) -> None:
    formula = "match status:\n    1 => pay * -0.075\n    2 => 91 + 91\n    _ => 0"
    _file(real.root, "root", _made("out", formula))
    assert real() == {
        "/root#out": [
            "1 / condition / status == ?",
            "-0.075 / then / mul right",
            "2 / else / condition / status == ?",
            "91 / else / then / add 1",
            "91 / else / then / add 2",
            "0 / else / else",
        ]
    }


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
    assert real() == {"/base#base_limit": ["455"]}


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
    assert real() == {"/one#part": ["340"]}
    assert real(("2026-01-01", "2026-12-31")) == {"/one#part": ["310"]}
    # A program that loads one year alone gets no other.
    _file(real.root, "root", _made("out", "part"), imports=["one"])
    assert real() == {"/one#part": ["310"]}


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
        "source_relation": "member_of_home",
        "entity": "Household",
        "member_relation": "senior_of_home",
        "slot_entities": slots,
    }
    _file(real.root, "root", _made("count", "len(seniors)"), people, seniors)
    entry = {"name": "out", "pattern": "derived_formula", "formula": "count + 221"}
    entry |= {"entity": "Household", "dtype": "Money", "period": "Month"}
    entry |= {"unit": "USD", "effective_from": "2018-01-01"}
    assert real(transformations=[entry]) == {
        "out": ["221 / add 2"],
        "/root#relation.seniors": ["62 / filter / age >= ?"],
    }
