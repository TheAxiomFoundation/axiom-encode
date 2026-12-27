"""Which older amounts the answers of a program read.

Made-up files with made-up names and amounts. The first tests write down by hand what
the engine makes of a formula. The last ones let the composer and the engine do it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import dated_rule_join
from axiom_encode import program_amounts as amounts
from axiom_encode import program_assemble as pa
from axiom_encode import program_compiled as compiled
from axiom_encode.program_facts import (
    FACTS_FILE,
    FACTS_SCHEMA,
    Fact,
    FactsError,
    load_facts,
)
from axiom_encode.program_year_join import CHECKOUT_RULE_PATH

YEAR = ("2027-01-01", "2027-12-31")
PAGES = "us-xx:policies/manual"
FIRST = ("2026-01-01", "2026-12-31")
SECOND = ("2027-01-01", "2027-12-31")


# --- what the engine writes --------------------------------------------------------


def _value(value) -> dict:
    kind = {bool: "bool", int: "integer", float: "decimal"}.get(type(value), "text")
    return {"kind": kind, "value": str(value) if kind == "decimal" else value}


def _is(value) -> dict:
    return {"kind": "literal", "value": _value(value)}


def _day(value: str) -> dict:
    return {"kind": "literal", "value": {"kind": "date", "value": value}}


def _asked(name: str) -> dict:
    return {"kind": "input", "name": name}


def _rule(name: str) -> dict:
    return {"kind": "derived", "name": name}


def _row(name: str, index=0) -> dict:
    return {
        "kind": "parameter_lookup",
        "parameter": name,
        "index": index if isinstance(index, dict) else _is(index),
    }


def _two(kind: str, left: dict, right: dict, **more) -> dict:
    return {"kind": kind, "left": left, "right": right, **more}


def _all(kind: str, *items: dict) -> dict:
    return {"kind": kind, "items": list(items)}


def _if(condition: dict, then: dict, other: dict) -> dict:
    return {
        "kind": "if",
        "condition": condition,
        "then_expr": then,
        "else_expr": other,
    }


STATUS = _two("comparison", _asked("status"), _is(1), op="eq")


# --- one version -------------------------------------------------------------------


def _numbers(tree: dict, tables=()) -> list[tuple[str, str, bool]]:
    parts = compiled._tree(tree, (), True, tables)
    return [
        (part.says, part.place, part.counts)
        for part in parts
        if isinstance(part, compiled.Number)
    ]


@pytest.mark.parametrize(
    ("tree", "numbers"),
    [
        (_is(2200), [("2200", "the whole value", True)]),
        (_is(0.075), [("0.075", "the whole value", True)]),
        # The engine writes a minus sign as 0 - x.
        (_two("sub", _is(0), _is(5)), [("-5", "the whole value", True)]),
        (
            _all("add", _asked("pay"), _two("sub", _is(0.0), _is(0.075))),
            [("-0.075", "add", True)],
        ),
        (_two("sub", _is(1), _asked("share")), [("1", "sub left", True)]),
        # A code, the key of a match and the row of a table are numbers like any other.
        (STATUS, [("1", "== status", True)]),
        (
            _two("comparison", _is(1200), _asked("rent"), op="ne"),
            [("1200", "!= rent", True)],
        ),
        (
            _if(
                _two("comparison", _asked("size"), _is(2), op="eq"),
                _row("rates", 3),
                {"kind": "no_match", "subject": _asked("size"), "patterns": [_is(2)]},
            ),
            [("2", "condition, == size", True), ("3", "then, row of rates", True)],
        ),
        (
            _two("comparison", _asked("born"), _day("1962-01-02"), op="lt"),
            [("1962-01-02", "< born", True)],
        ),
        (
            _two("comparison", _asked("born"), _is("1962-01-02"), op="lt"),
            [("1962-01-02", "< born", True)],
        ),
        (_two("comparison", _asked("state"), _is("XX"), op="eq"), []),
        (_two("comparison", _asked("poor"), _is(True), op="eq"), []),
        (
            {
                "kind": "sum_related",
                "relation": "people",
                "value": _asked("pay"),
                "where": _two("comparison", _asked("age"), _is(65), op="gte"),
            },
            [("65", "sum_related where, >= age", True)],
        ),
        (_row("limit"), []),
    ],
)
def test_every_number_is_named_with_its_place(tree: dict, numbers: list) -> None:
    assert _numbers(tree, tables=("rates",)) == numbers


@pytest.mark.parametrize(
    ("tree", "zeros"),
    [
        # As a result it is an amount: "the exemption amount means zero".
        (_is(0), [("0", "the whole value", True)]),
        (_two("sub", _is(0), _is(0)), [("0", "the whole value", True)]),
        (_if(_rule("away"), _is(0), _asked("pay")), [("0", "then", True)]),
        (
            _all("max", _asked("pay"), _if(_rule("away"), _asked("pay"), _is(0))),
            [("0", "max, else", True)],
        ),
        (
            {"kind": "input_or_else", "name": "pay", "default": _value(0)},
            [("0", "default of pay", True)],
        ),
        (_two("mul", _asked("pay"), _is(0)), [("0", "mul right", True)]),
        # Elsewhere it is named, and no amount.
        (_all("max", _is(0), _asked("pay")), [("0", "max", False)]),
        (
            _two("comparison", _asked("pay"), _is(0), op="gt"),
            [("0", "> pay", False)],
        ),
        (_two("sub", _is(0), _asked("pay")), [("0", "sub left", False)]),
        (_row("rates", 0), [("0", "row of rates", False)]),
    ],
)
def test_a_zero_counts_where_it_is_a_result(tree: dict, zeros: list) -> None:
    assert _numbers(tree, tables=("rates",)) == zeros


@pytest.mark.parametrize(
    "tree",
    [
        {"kind": "over_periods", "over": "sum", "value": _is(5)},
        _all("max", {"kind": "new", "amount": _is(5)}),
        {**_two("add", _is(1), _is(2)), "items": [], "but": [_is(5)]},
        {"kind": "literal", "value": {"kind": "money", "value": 5}},
        {"nothing": 5},
    ],
)
def test_what_the_reader_does_not_know_is_refused(tree: dict) -> None:
    with pytest.raises(compiled.CompileError, match="unknown"):
        _numbers(tree)


# --- a program ---------------------------------------------------------------------


class Case:
    """Made-up files, and the program that the engine makes of them."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "rulespec-us"
        self.files: dict[str, list[dict]] = {}
        self.tables: dict[str, list[dict]] = {
            "parameters": [],
            "derived": [],
            "relations": [],
        }
        self.sets: dict[str, frozenset[str]] = {}
        self.own: list[dict] = []

    def write(self, page: str, name: str, *versions: dict, **fields) -> None:
        """A rule as its file writes it."""

        self.files.setdefault(page, []).append(
            {"name": name, "kind": "parameter", "dtype": "Money", "unit": "USD"}
            | fields
            | {"versions": list(versions)}
        )
        path = self.root / "us-xx" / "policies" / "manual" / f"{page}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump({"format": "rulespec/v1", "rules": self.files[page]})
        )

    def amount(self, name: str, *versions: tuple, page="page", **fields) -> None:
        """An amount with a version for each (number, first day[, last day])."""

        self.write(page, name, *(_dated(*item) for item in versions), **fields)
        self.compile(page, name, *versions)

    def compile(self, page: str, name: str, *versions: tuple) -> None:
        self.tables["parameters"].append(
            {
                "id": f"{PAGES}/{page}#{name}",
                "name": name,
                "indexed_by": None,
                "versions": [
                    _dated(number, *days) | {"values": {"0": _value(number)}}
                    for number, *days in versions
                ],
            }
        )

    def rule(self, name: str, tree: dict, begins="2027-01-01", page="page") -> None:
        version = {"effective_from": begins, "effective_to": None}
        self.write(page, name, version | {"formula": "..."}, kind="derived")
        self.tables["derived"].append(
            {
                "id": f"{PAGES}/{page}#{name}",
                "name": name,
                "versions": [version | {"expr": tree}],
            }
        )

    def declare(self, *years: tuple[tuple[str, str], list[str]]) -> None:
        periods = [
            {
                "from": days[0],
                "to": days[1],
                "source": "the first line of the page",
                "modules": [f"{PAGES}/{page}" for page in pages],
            }
            for days, pages in years
        ]
        path = self.root / dated_rule_join.SERIES_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        series = [{"id": "yearly-table", "periods": periods}]
        path.write_text(
            json.dumps({"format": "rulespec-dated-rule-series/v1", "series": series})
        )

    def build(self, outputs=("out",)) -> amounts.Built:
        file = self.root.parent / "program.yaml"
        entries = [{"name": rule["name"]} for rule in self.own]
        spec = {"program": "us-xx/relief", "outputs": list(outputs)}
        spec["transformations"] = entries
        file.write_text(yaml.safe_dump(spec))
        written = {
            "imports": [f"{PAGES}/{page}" for page in self.files],
            "rules": self.own,
        }
        with pytest.MonkeyPatch.context() as patch:
            program = compiled.Program(self.tables, written, self.sets)
            patch.setattr(amounts, "compile_program", lambda *_: program)
            return amounts.build(self.root, file, None)

    def read(self, days=YEAR, outputs=("out",)):
        built = self.build(outputs)
        return (
            amounts.older_amounts(built, outputs, *days),
            amounts.without_a_version(built, outputs, *days),
        )

    def older(self, days=YEAR, **more) -> list[tuple[str, str]]:
        """The place and the first day of each older amount, in order."""

        return [
            (item.rule.ref.removeprefix(PAGES), item.begins)
            for item in self.read(days, **more)[0]
        ]


def _dated(number, first: str, last: str | None = None) -> dict:
    end = {} if last is None else {"effective_to": last}
    return {"effective_from": first, "formula": str(number)} | end


@pytest.fixture
def case(tmp_path: Path) -> Case:
    return Case(tmp_path)


def test_an_older_amount_is_listed_with_its_place(case: Case) -> None:
    case.amount("part", (2200, "2018-01-01"))
    case.rule("out", _all("max", _is(0), _row("part")), begins="2018-01-01")
    [zero, item] = case.read()[0]
    entry = item.to_dict()
    assert len(entry.pop("version_sha256")) == 64
    assert entry.pop("line") > 1
    assert entry == {
        "rule": f"{PAGES}/page#part",
        "begins": "2018-01-01",
        "ends": None,
        "dtype": "Money",
        "unit": "USD",
        "counts": True,
        "numbers": [{"says": "2200", "place": "the whole value", "counts": True}],
        "rules_in_program": [f"{PAGES}/page#part"],
        "read_by": ["out"],
    }
    # A rule whose only number is a 0 inside a formula is listed as no amount.
    assert (zero.rule.name, zero.counts) == ("out", False)
    # In 2018 both are of this year.
    assert case.older(("2018-01-01", "2018-12-31")) == []


def test_each_output_is_named_and_nothing_that_no_output_reads(case: Case) -> None:
    case.amount("shared", (5, "2018-01-01"))
    case.amount("alone", (6, "2018-01-01"))
    case.amount("unread", (7, "2018-01-01"))
    case.rule("out", _row("shared"))
    case.rule("other", _all("add", _rule("out"), _row("alone")))
    found = case.read(outputs=("out", "other"))[0]
    assert [(item.rule.name, item.read_by) for item in found] == [
        ("alone", ("other",)),
        ("shared", ("other", "out")),
    ]


def test_every_version_that_the_year_reaches_is_listed(case: Case) -> None:
    case.amount("part", (1, "2018-01-01", "2027-06-30"), (2, "2027-07-01"))
    case.rule("out", _row("part"))
    assert case.older() == [("/page#part", "2018-01-01")]
    # The year after, the second one is older too.
    assert case.older(("2027-01-01", "2028-12-31")) == [
        ("/page#part", "2018-01-01"),
        ("/page#part", "2027-07-01"),
    ]


@pytest.mark.parametrize(
    ("versions", "listed"),
    [
        # Over within a year: by its last day, or because a later one replaces it.
        ([(380, "2026-08-01", "2027-07-31")], []),
        ([(380, "2026-08-01"), (390, "2027-02-01")], []),
        # A last day further away says when a law expires.
        ([(380, "2026-08-01", "2027-08-01")], ["2026-08-01"]),
        # Replaced for a month only, the old amount comes back.
        ([(380, "2026-08-01"), (390, "2027-02-01", "2027-02-28")], ["2026-08-01"]),
    ],
)
def test_a_version_of_one_year_at_most_is_no_older_amount(
    case: Case, versions: list, listed: list
) -> None:
    case.amount("part", *versions)
    case.rule("out", _row("part"))
    assert case.older() == [("/page#part", day) for day in listed]


def test_a_rule_without_a_version_is_named_with_its_first_day(case: Case) -> None:
    case.amount("part", (5, "2018-01-01", "2027-05-31"))
    case.rule("out", _row("part"))
    assert case.read()[1] == [
        {"output": "out", "from": "2027-06-01", "rule": f"{PAGES}/page#part"}
    ]


def test_a_filter_holds_always_whatever_its_last_day(case: Case) -> None:
    predicate = _two("comparison", _asked("age"), _is(62), op="gte")
    version = _dated("age >= 62", "2018-01-01", "2018-12-31")
    case.write("page", "seniors", version, kind="derived_relation")
    relation = f"{PAGES}/page#relation.seniors"
    people = f"{PAGES}/page#relation.people"
    filters = {"source_relation": people, "predicate": predicate}
    case.tables["relations"] = [
        {"name": relation, "derivation": filters},
        {"name": people},
    ]
    count = {"kind": "count_related", "relation": relation, "where": None}
    case.rule("out", count)
    [item], gone = case.read()
    assert (item.rule.name, item.numbers[0].place) == ("seniors", "filter, >= age")
    assert gone == []


# --- the place ---------------------------------------------------------------------


def test_a_declared_year_covers_its_own_days(case: Case) -> None:
    case.declare((FIRST, ["one"]), (SECOND, ["two"]))
    # The engine holds the years of a joined rule in the first one's file.
    case.write("one", "part", _dated(310, *FIRST))
    case.write("two", "part", _dated(310, *FIRST), _dated(340, SECOND[0]))
    case.compile("one", "part", (310, *FIRST), (340, SECOND[0]))
    case.rule("out", _row("part"))
    assert case.older() == []
    # After its last day the second year is older, and it's the second file's amount.
    [item] = case.read(("2028-01-01", "2028-12-31"))[0]
    assert item.rule.ref == f"{PAGES}/two#part"
    assert item.rules_in_program == (f"{PAGES}/one#part",)
    # So the hash is the one of the second file's version.
    assert item.version == 1


def test_the_year_of_another_file_does_not_cover_an_amount(case: Case) -> None:
    case.declare((FIRST, ["one"]), (SECOND, ["two"]))
    case.amount("part", (310, "2026-01-01"), page="one")
    case.rule("out", _row("part"))
    assert case.older() == [("/one#part", "2026-01-01")]
    assert case.older(FIRST) == []


def test_an_amount_that_another_rule_sets_has_the_place_of_that_rule(
    case: Case,
) -> None:
    case.write("page", "base", _dated(110, "2018-01-01"))
    case.compile("page", "base", (455, "2018-01-01"))
    case.amount("local", (455, "2018-01-01"), page="state")
    case.rule("out", _row("base"))
    case.sets = {f"{PAGES}/page#base": frozenset({f"{PAGES}/state#local"})}
    [item] = case.read()[0]
    assert item.rule.ref == f"{PAGES}/state#local"
    assert item.rules_in_program == (f"{PAGES}/page#base",)

    case.sets = {f"{PAGES}/page#base": frozenset({"us:a#x", "us:b#y"})}
    with pytest.raises(compiled.CompileError, match="page#base: more than one rule"):
        case.read()


@pytest.mark.parametrize("times", [0, 2])
def test_a_version_that_is_not_written_once_stops_the_report(
    case: Case, times: int
) -> None:
    version = _dated(5, "2018-01-01")
    case.write("page", "part", _dated(5, "2019-01-01"), *[version] * times)
    case.compile("page", "part", (5, "2018-01-01"))
    case.rule("out", _row("part"))
    with pytest.raises(compiled.CompileError, match=f"page#part: .* {times} times"):
        case.read()


def test_a_name_that_the_program_has_twice_is_refused(case: Case) -> None:
    case.compile("page", "limit", (375, "2018-01-01"))
    case.compile("another", "limit", (810, "2018-01-01"))
    with pytest.raises(compiled.CompileError, match="another#limit and .*page#limit"):
        case.read()


def test_the_programs_own_rules_are_listed_too(case: Case) -> None:
    case.rule("pay", _asked("pay"))
    version = {"effective_from": "2018-01-01", "formula": "pay + 221"}
    case.own = [{"name": "out", "kind": "derived", "versions": [version]}]
    tree = _all("add", _rule("pay"), _is(221))
    case.tables["derived"].append(
        {"id": None, "name": "out", "versions": [version | {"expr": tree}]}
    )
    [item] = case.read()[0]
    assert item.rule.ref == "program:us-xx/relief#out"
    # The line of its entry in the program file.
    assert item.rule.line == 5


# --- the hash ----------------------------------------------------------------------


def _hash(rule: dict) -> str:
    [read] = pa._module_rules({"rules": [rule]}, "us:one", "a file")
    return amounts.version_sha256(read, 0)


def test_the_hash_is_of_what_the_engine_computes_with() -> None:
    def rule(**more) -> dict:
        version = _dated(221, "2018-01-01") | more.pop("version", {})
        later = more.pop("later", [])
        fields = {"kind": "derived", "dtype": "Money", "unit": "USD"} | more
        return {"name": "part", "versions": [version, *later], **fields}

    was = _hash(rule())
    proof = {"proof": {"atoms": [{"path": "versions[0].formula", "text": "$221"}]}}
    for same in (
        {"metadata": proof},
        {"source": "page 5"},
        {"later": [_dated(230, "2028-01-01")]},
    ):
        assert _hash(rule(**same)) == was
    changed = [
        rule(unit="EUR"),
        rule(dtype="Rate"),
        rule(entity="Person"),
        rule(version={"formula": "222"}),
        rule(version={"effective_from": "2018-01-02"}),
        rule(version={"effective_to": "2030-01-01"}),
    ]
    assert len({was, *map(_hash, changed)}) == len(changed) + 1


def test_a_table_with_keys_of_two_types_has_a_hash() -> None:
    def table(values: dict) -> str:
        version = {"effective_from": "2018-01-01", "values": values}
        return _hash({"name": "rates", "indexed_by": "size", "versions": [version]})

    assert table({1: 111, "2": 245}) == table({"2": 245, 1: 111})
    assert table({1: 111, "2": 245}) != table({1: 111, "2": 246})


def test_every_cell_of_a_table_is_listed_and_a_zero_there_counts(case: Case) -> None:
    values = {10: 9, 2: 0}
    version = {"effective_from": "2018-01-01", "values": values}
    case.write("page", "rates", version, indexed_by="size")
    cells = {str(row): _value(cell) for row, cell in values.items()}
    case.tables["parameters"].append(
        {
            "id": f"{PAGES}/page#rates",
            "name": "rates",
            "indexed_by": "size",
            "versions": [version | {"values": cells}],
        }
    )
    case.rule("out", _row("rates", _asked("size")))
    [item] = case.read()[0]
    assert [vars(number) for number in item.numbers] == [
        {"says": "0", "place": "row 2", "counts": True},
        {"says": "9", "place": "row 10", "counts": True},
    ]


# --- the command -------------------------------------------------------------------


def _command(root: Path, tools: tuple, *more: str) -> list[str]:
    composer, engine = map(str, tools)
    return [
        *("amounts", "--root", str(root)),
        *("--program-file", str(root.parent / "program.yaml")),
        *("--composer", composer, "--engine", engine, *more),
    ]


@pytest.mark.parametrize(
    "days",
    [
        ("2027-02-30", "2027-12-31"),
        ("2027-15-01", "2029-12-31"),
        ("2027-1-1", "2027-12-31"),
        ("20270101", "20271231"),
    ],
)
def test_a_day_that_does_not_exist_is_refused(tmp_path: Path, days, capsys) -> None:
    more = ("--from", days[0], "--to", days[1])
    with pytest.raises(SystemExit) as stopped:
        pa.run_programs(_command(tmp_path / "root", ("c", "e"), *more))
    assert stopped.value.code == 2
    assert "--from" in capsys.readouterr().err


@pytest.mark.parametrize("missing", ["composer", "engine"])
def test_without_one_of_the_two_tools_there_is_no_report(
    tmp_path: Path, missing: str, capsys
) -> None:
    root = tmp_path / "rulespec-us"
    root.mkdir()
    (tmp_path / "program.yaml").write_text("{program: us-xx/relief, outputs: [out]}")
    tools = {}
    for name in ("composer", "engine"):
        tools[name] = tmp_path / name
        if name != missing:
            tools[name].write_text("#!/bin/sh\n")
            tools[name].chmod(0o755)
    days = ("--from", YEAR[0], "--to", YEAR[1])
    assert pa.run_programs(_command(root, tuple(tools.values()), *days)) == 2
    assert f"the {missing} is missing" in capsys.readouterr().err


# --- the choice in the list of facts -----------------------------------------------


def _facts(root: Path, **entry) -> dict[str, Fact]:
    path = root.joinpath(*FACTS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    fact = {"name": "kind_of_home", "about": "Household", "kind": "choice"} | entry
    path.write_text(json.dumps({"schema": FACTS_SCHEMA, "facts": [fact]}))
    return load_facts(root)


def test_a_choice_names_its_codes(tmp_path: Path) -> None:
    assert _facts(tmp_path, codes=[0, 1, 2])["kind_of_home"].codes == (0, 1, 2)
    for wrong in ([], [1], [1, 1], [1, -2], [1, True], ["1", "2"], 5, None):
        with pytest.raises(FactsError, match="has codes"):
            _facts(tmp_path, codes=wrong)
    with pytest.raises(FactsError, match="has codes"):
        _facts(tmp_path)
    with pytest.raises(FactsError, match="has codes"):
        _facts(tmp_path, kind="number", codes=[1, 2])


# --- with the composer and the engine ----------------------------------------------

PROGRAM = {
    "program": "us-xx/relief",
    "period": "2027-01",
    "outputs": ["out"],
    "scope": {"state": ["policies/manual/root"]},
}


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


def _made(name: str, formula, *days: str, **fields) -> dict:
    """A rule as a file writes it: an amount, or a formula about a household."""

    about = {"entity": "Household", "period": "Month"}
    kind = {"kind": "parameter"} if str(formula).isdigit() else {"kind": "derived"}
    return (
        {"name": name, **kind, "dtype": "Money", "unit": "USD"}
        | ({} if kind["kind"] == "parameter" else about)
        | fields
        | {"versions": [_dated(formula, *(days or ("2018-01-01",)))]}
    )


@pytest.fixture
def report(tmp_path: Path, real_program_tools, capsys):
    """Build the program with the real tools, and give the list or the refusal."""

    root = tmp_path / "rulespec-us"
    tools = (real_program_tools.composer, real_program_tools.program_engine)

    def run(days=YEAR, **program) -> dict | str:
        file, found = tmp_path / "program.yaml", tmp_path / "found.json"
        file.write_text(yaml.safe_dump(PROGRAM | program, sort_keys=False))
        more = ("--from", days[0], "--to", days[1], "--json", str(found))
        if pa.run_programs(_command(root, tools, *more)):
            return capsys.readouterr().err
        listed = json.loads(found.read_text())
        assert listed["without_a_version"] == []
        return {
            item["rule"].removeprefix(PAGES): [
                f"{number['says']} ({number['place']})" for number in item["numbers"]
            ]
            for item in listed["amounts"]
        }

    run.root = root
    return run


def test_the_engine_an_import_of_an_import_counts(report) -> None:
    table = {"effective_from": "2018-01-01", "values": {1: 332, 2: 478}}
    rates = {"name": "rates", "kind": "parameter", "dtype": "Money", "unit": "USD"}
    _file(report.root, "table", rates | {"indexed_by": "size", "versions": [table]})
    _file(report.root, "middle", _made("middle", "rates[size]"), imports=["table"])
    _file(report.root, "root", _made("out", "middle"), imports=["middle"])
    assert report() == {"/table#rates": ["332 (row 1)", "478 (row 2)"]}


def test_the_engine_signs_codes_and_keys(report) -> None:
    formula = "match status:\n    1 => pay * -0.075\n    2 => max(0, pay)\n    _ => 0"
    _file(report.root, "root", _made("out", formula))
    assert report()["/root#out"] == [
        "1 (condition, == status)",
        "-0.075 (then, mul right)",
        "2 (else, condition, == status)",
        "0 (else, then, max)",
        "0 (else, else)",
    ]


def test_the_engine_a_rule_that_sets_another(report) -> None:
    relation = {
        "name": "local_sets_base",
        "kind": "source_relation",
        "source_relation": {
            "type": "sets",
            "basis": {"delegation": f"{PAGES}/base#base_limit"},
            "target": f"{PAGES}/base#base_limit",
            "value": f"{PAGES}/root#local_limit",
        },
    }
    _file(report.root, "base", _made("base_limit", 110))
    out = _made("out", "base_limit + pay", "2027-01-01")
    _file(
        *(report.root, "root", out, _made("local_limit", 455), relation),
        imports=["base"],
    )
    assert report() == {"/root#local_limit": ["455 (the whole value)"]}


def _years(root: Path, second: int, *days: str) -> None:
    """Two declared years of one table, as the build joins them."""

    rule = root / CHECKOUT_RULE_PATH
    rule.parent.mkdir(parents=True, exist_ok=True)
    rule.write_bytes(Path(dated_rule_join.__file__).read_bytes())
    _file(root, "one", _made("part", 310, "2026-01-01"))
    _file(root, "two", _made("part", second, *(days or ("2027-01-01",))))
    case = Case(root.parent)
    case.declare((FIRST, ["one"]), (SECOND, ["two"]))


def test_the_engine_a_year_that_the_program_never_loads(report) -> None:
    _years(report.root, 340)
    _file(report.root, "root", _made("out", "part", "2026-01-01"), imports=["one"])
    assert report() == {"/one#part": ["310 (the whole value)"]}


def test_the_engine_two_joined_years(report) -> None:
    _years(report.root, 340)
    _file(report.root, "root", _made("out", "part"), imports=["one", "two"])
    assert report() == {}
    # The amount of the second year is written in the second file.
    assert report(("2028-01-01", "2028-12-31")) == {
        "/two#part": ["340 (the whole value)"]
    }


def test_the_engine_one_name_in_two_files_gives_no_list(report) -> None:
    _file(report.root, "one", _made("limit", 375))
    _file(report.root, "two", _made("limit", 810))
    for order in (["one", "two"], ["two", "one"]):
        _file(report.root, "root", _made("out", "limit"), imports=order)
        assert "limit" in report()


def test_the_engine_an_entry_of_the_program_itself(report) -> None:
    _file(report.root, "root", _made("base", "pay"))
    entry = {
        "name": "out",
        "pattern": "derived_formula",
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "unit": "USD",
        "effective_from": "2018-01-01",
        "formula": "base + 221",
    }
    assert report(transformations=[entry]) == {
        "program:us-xx/relief#out": ["221 (add)"]
    }
