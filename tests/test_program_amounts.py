"""Which older amounts the answers of a program read.

Made-up files with made-up names and amounts. Each test takes one way in which an
amount from before the program's year could be read without anybody seeing it.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_amounts as amounts
from axiom_encode import program_assemble as pa
from axiom_encode.program_facts import (
    FACTS_FILE,
    FACTS_SCHEMA,
    Fact,
    FactsError,
    load_facts,
)
from axiom_encode.program_formula_use import formula_numbers
from tests.test_program_assemble import _rule
from tests.test_program_assemble_joins import (
    MANUAL,
    RELATION,
    Program,
    _since,
    _usd,
)
from tests.test_program_years import FIRST, SECOND, THIRD, _declare

YEAR = ("2027-01-01", "2027-12-31")


@pytest.fixture
def program(tmp_path: Path) -> Program:
    return Program(tmp_path)


def _levy(name: str, *versions: tuple) -> dict:
    """A parameter with one version for each (amount, first day, last day)."""

    rule = _rule(name, None, "Money", "0", kind="parameter", unit="USD")
    rule["versions"] = [
        {"effective_from": first, "formula": amount}
        | ({"effective_to": last[0]} if last else {})
        for amount, first, *last in versions
    ]
    return rule


def _found(
    program: Program, days=YEAR, outputs: Sequence[str] = ("out",), facts=None
) -> list[amounts.OlderAmount]:
    program.map(outputs=outputs)
    _, _, result, years = amounts._read_slot_map(program.root, program.slots)
    facts = facts if facts is not None else load_facts(program.root)
    return amounts.older_amounts(outputs, result, years, facts, *days)


def _listed(program: Program, days=YEAR, **more) -> dict[str, tuple[str, ...]]:
    return {item.rule.name: item.numbers for item in _found(program, days, **more)}


# --- one amount --------------------------------------------------------------------


def test_an_older_amount_is_listed_with_its_place(program: Program) -> None:
    program.file("root", _usd("out", "part"), _levy("part", ("2200", "2018-01-01")))
    [item] = _found(program)
    entry = item.to_dict()
    assert len(entry.pop("version_sha256")) == 64
    assert entry.pop("line") > 1
    assert entry == {
        "rule": f"{MANUAL}/root#part",
        "begins": "2018-01-01",
        "ends": None,
        "dtype": "Money",
        "unit": "USD",
        "numbers": ["2200"],
        "read_by": ["out"],
    }
    # It began in this year, so it is no older amount.
    assert _listed(program, ("2018-01-01", "2018-12-31")) == {}


@pytest.mark.parametrize(
    ("formula", "numbers"),
    [
        ("2200", ["2200"]),
        ("2_200", ["2_200"]),
        ("2200  # as printed", ["2200"]),
        ("22.00 * 100", ["22.00", "100"]),
        ("2000 + 200", ["2000", "200"]),
        ("-2200", ["2200"]),
        ("pay * 12", ["12"]),
        ("pay * 0.05", ["0.05"]),
        ("age >= 65", ["65"]),
        ("months == 6", ["6"]),
        ("1 - share", ["1"]),
        ("floor(pay + 0.5)", ["0.5"]),
        ("table[size + 1]", ["1"]),
        ("born < '1962-01-02'", ["1962-01-02"]),
        ("match size:\n    1 => 500\n    2 => 500", ["500", "500"]),
        # An amount of zero is one. A zero that a formula needs is none.
        ("0", ["0"]),
        ("max(0, pay)", []),
        ("if away: 0 else: pay", []),
        ("table[2]", []),
        ("pay  # 2200 until last year", []),
    ],
)
def test_the_numbers_of_a_formula(formula: str, numbers: list[str]) -> None:
    assert formula_numbers(formula) == tuple(numbers)


def test_a_code_is_a_number_unless_the_list_of_codes_has_it() -> None:
    codes = {"status": (1, 2)}
    for formula in ("status == 1", "status != 2", "1 == status"):
        assert formula_numbers(formula, codes) == ()
        assert formula_numbers(formula) != ()
        assert formula_numbers(formula, {"other": (1, 2)}) != ()
    for formula in (
        "status == 65",
        "status >= 1",
        "status + 1 == 2",
        "1 < status == 1",
    ):
        assert formula_numbers(formula, codes) != ()


def test_only_a_listed_choice_makes_a_number_a_code(program: Program) -> None:
    program.file("root", _usd("out", "if kind_of_home == 1: asked else: 0"))
    days = ("2028-01-01", "2028-12-31")

    def listed(kind: str, codes=()) -> dict:
        fact = Fact("kind_of_home", "Household", kind, codes=codes)
        return _listed(program, days, facts={"kind_of_home": fact})

    assert listed("choice", (1, 2)) == {}
    assert listed("choice", (2, 3)) == {"out": ("1",)}
    assert listed("number") == {"out": ("1",)}
    assert _listed(program, days, facts={}) == {"out": ("1",)}
    # The name is no input if a page works it out.
    program.file(
        "root",
        _usd("out", "if kind_of_home == 1: asked else: 0"),
        _rule("kind_of_home", "Household", "Integer", "counted"),
    )
    assert listed("choice", (1, 2)) == {"out": ("1",)}


def test_a_table_is_one_amount_with_every_cell(program: Program) -> None:
    table = _levy("part", ("0", "2018-01-01"))
    del table["versions"][0]["formula"]
    table["versions"][0]["values"] = {1: 500, 2: 500, 3: {4: "0.10", 5: 0}}
    program.file("root", _usd("out", "part[size]"), table)
    assert _listed(program) == {"part": ("500", "500", "0.10", "0")}


def test_a_text_that_cannot_be_read_counts(program: Program) -> None:
    program.file("root", _usd("out", "part"), _levy("part", ("2200 ((", "2018-01-01")))
    assert _listed(program) == {"part": ("2200 ((",)}


@pytest.mark.parametrize("left", [{}, {"formula": "2200"}, {"versions": "2200"}])
def test_a_rule_without_versions_counts(program: Program, left: dict) -> None:
    rule = _levy("part")
    del rule["versions"]
    program.file("root", _usd("out", "part"), rule | left)
    if isinstance(left.get("versions"), str):
        with pytest.raises(pa.AssembleError, match="versions must be a list"):
            _found(program)
        return
    [item] = _found(program)
    assert (item.rule.name, item.begins) == ("part", "")
    assert item.numbers == (("2200",) if left else ("no version, so no first day",))
    assert item.sha256 != amounts.version_sha256(_with(item.rule, unit="EUR"), None)


def test_a_version_without_a_first_day_counts(program: Program) -> None:
    part = _since(_usd("part", "2200"), None)
    program.file("root", _usd("out", "part"), part)
    assert _listed(program) == {"part": ("2200",)}


# --- the year ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("versions", "listed"),
    [
        # One year at most, by its own last day or by the next version.
        ([("2200", "2026-07-01", "2027-06-30")], False),
        ([("2200", "2026-07-01", "2027-07-01")], True),
        ([("2200", "2026-02-01"), ("2300", "2027-02-01")], False),
        ([("2200", "2026-02-01"), ("2300", "2027-02-02")], True),
        # A last day far away says when the law expires.
        ([("2200", "2025-01-01", "2028-12-31")], True),
        ([("2200", "2018-01-01", "9999-12-31")], True),
        # An override for some months, and then the old amount is back.
        ([("2200", "2018-01-01"), ("2450", "2026-12-01", "2026-12-31")], True),
        ([("2200", "2018-01-01"), ("2450", "2027-06-01", "2027-06-30")], True),
        # Over before the year, or not begun.
        ([("2200", "2018-01-01", "2026-12-31"), ("2300", "2027-01-01")], False),
        ([("2300", "2027-03-01")], False),
        ([("0", "2018-01-01")], True),
    ],
)
def test_which_versions_are_older(program: Program, versions, listed: bool) -> None:
    program.file("root", _usd("out", "part"), _levy("part", *versions))
    found = _listed(program)
    assert found == ({"part": (versions[0][0],)} if listed else {})


def test_a_longer_time_is_asked_about_year_by_year(program: Program) -> None:
    # The amount begins with the first year, and nothing says that it goes on.
    program.file("root", _usd("out", "part"), _levy("part", ("2200", "2027-01-01")))
    assert _listed(program) == {}
    assert _listed(program, ("2027-01-01", "2028-01-31")) == {"part": ("2200",)}
    one_year = ("2200", "2027-01-01", "2027-12-31")
    each = _levy("part", one_year, ("2300", "2028-01-01"))
    program.file("root", _usd("out", "part"), each)
    assert _listed(program, ("2027-01-01", "2028-12-31")) == {}


@pytest.mark.parametrize(
    ("first", "last", "years"),
    [
        ("2027-01-01", "2027-12-31", [("2027-01-01", "2027-12-31")]),
        ("2026-10-01", "2026-10-31", [("2026-10-01", "2026-10-31")]),
        (
            "2026-10-01",
            "2028-01-31",
            [("2026-10-01", "2027-09-30"), ("2027-10-01", "2028-01-31")],
        ),
        (
            "2024-02-29",
            "2025-03-01",
            [("2024-02-29", "2025-02-28"), ("2025-02-29", "2025-03-01")],
        ),
        ("9998-01-01", "9999-12-31", [("9998-01-01", "9999-12-31")]),
    ],
)
def test_the_years_of_a_time(first: str, last: str, years: list) -> None:
    assert amounts._years(first, last) == years


def test_a_fiscal_year_and_a_change_in_its_middle(program: Program) -> None:
    versions = [("2100", "2026-01-01"), ("2200", "2027-01-01")]
    program.file("root", _usd("out", "part"), _levy("part", *versions))
    assert _listed(program, SECOND) == {}
    # In the next fiscal year nothing says until when January's amount holds.
    assert _listed(program, THIRD) == {"part": ("2200",)}
    versions[0] = ("2100", "2025-12-31")
    program.file("root", _usd("out", "part"), _levy("part", *versions))
    assert _listed(program, SECOND) == {"part": ("2100",)}


def test_what_an_answer_reads_is_asked_for_each_day(program: Program) -> None:
    out = _usd("out", "before")
    out["versions"].append({"effective_from": "2027-07-01", "formula": "after"})
    before = _levy("before", ("2200", "2018-01-01"))
    after = _levy("after", ("2300", "2018-01-01"))
    program.file("root", out, before, after)
    assert _listed(program) == {"before": ("2200",), "after": ("2300",)}
    assert _listed(program, ("2027-01-01", "2027-06-30")) == {"before": ("2200",)}
    assert _listed(program, ("2028-01-01", "2028-12-31")) == {"after": ("2300",)}


def test_an_output_without_an_answer_is_said(program: Program, capsys) -> None:
    # Nothing goes on behind a rule that is over, and nobody should take that for a
    # program without older amounts.
    out = _since(_usd("out", "middle"), "2026-01-01")
    middle = _since(_usd("middle", "part"), "2026-01-01", "2027-06-30")
    program.file("root", out, middle, _levy("part", ("2200", "2018-01-01")))
    assert _listed(program) == {"part": ("2200",)}
    later = ("2027-07-01", "2027-12-31")
    assert _listed(program, later) == {}
    for days in (YEAR, later):
        _, _, result, years = amounts._read_slot_map(program.root, program.slots)
        assert amounts.without_a_version(["out"], result, years, *days) == [
            {
                "output": "out",
                "from": "2027-07-01",
                "rule": f"{MANUAL}/root#middle",
                "why": "ended on 2027-06-30",
            }
        ]
    assert _run(program, "--slot-map", str(program.slots)) == 0
    said = capsys.readouterr().out
    assert "no answer: out from 2027-07-01: " in said
    assert "root#middle ended on 2027-06-30" in said


def test_a_filter_holds_on_every_day(program: Program) -> None:
    # The engine drops the days of a filter.
    grown = {
        "name": "grown",
        "kind": "derived_relation",
        "derived_relation": {
            "arity": 2,
            "source_relation": f"{MANUAL}/home#relation.member_of_home",
            "slot_entities": ["Person", "Household"],
        },
        "versions": [
            {
                "effective_from": "2018-01-01",
                "effective_to": "2018-12-31",
                "formula": "age >= 18",
            }
        ],
    }
    program.file("home", RELATION)
    count = _rule("out", "Household", "Integer", "len(grown)")
    program.file("root", grown, count, imports=("home",))
    assert _listed(program) == {"grown": ("18",)}


# --- the years of one document ------------------------------------------------------


def _tables(program: Program, first: dict, second: dict, **carried) -> None:
    program.file("table-one", first)
    program.file("table-two", second)
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]), **carried)


@pytest.mark.parametrize("start", [None, "0001-01-01", SECOND[0]])
def test_the_last_declared_year_alone_is_this_years_paper(
    program: Program, start: str | None
) -> None:
    second = _since(_usd("part", "2200"), start)
    _tables(program, _since(_usd("part", "2100"), *FIRST), second)
    program.file("root", _usd("out", "part"), imports=("table-two",))
    assert _listed(program, SECOND) == {}
    # After its last day it is last year's, although its file names no end.
    assert _listed(program, THIRD) == {"part": ("2200",)}
    # So it is from October on, for a program about the year from January on.
    [item] = _found(program)
    assert item.rule.ref == f"{MANUAL}/table-two#part"


def test_joined_years_end_with_the_last_one(program: Program) -> None:
    _tables(
        program,
        _since(_usd("part", "2100"), *FIRST),
        _since(_usd("part", "2200"), *SECOND),
    )
    program.file("root", _usd("out", "part"), imports=("table-one",))
    for days in (FIRST, YEAR, SECOND, THIRD):
        assert _listed(program, days) == {}, days


def test_an_amount_that_is_carried_forward_is_an_older_one(program: Program) -> None:
    _tables(
        program,
        _since(_usd("cost", "2100"), FIRST[0]),
        _since(_usd("part", "2200"), *SECOND),
        cost="the second page prints another amount",
    )
    program.file("root", _usd("out", "cost"), imports=("table-one",))
    assert _listed(program, FIRST) == {}
    assert _listed(program, SECOND) == {"cost": ("2100",)}


def test_a_copy_is_listed_beside_this_years_paper(program: Program) -> None:
    _tables(
        program,
        _since(_usd("part", "2200"), *FIRST),
        _since(_usd("part", "2300"), *SECOND),
    )
    program.file(
        "root",
        _usd("out", "max(part, copy)"),
        _levy("copy", ("2200", "2018-01-01")),
        imports=("table-one",),
    )
    assert _listed(program, SECOND) == {"copy": ("2200",)}


# --- outputs -----------------------------------------------------------------------


def test_each_output_has_its_own_amounts(program: Program) -> None:
    program.file(
        "root",
        _usd("out", "shared + one"),
        _usd("other", "shared"),
        _usd("nobody_asks", "unread"),
        *(_levy(name, ("5", "2018-01-01")) for name in ("shared", "one", "unread")),
    )
    found = _found(program, outputs=("out", "other"))
    assert {item.rule.name: item.read_by for item in found} == {
        "one": ("out",),
        "shared": ("other", "out"),
    }


# --- the hash ----------------------------------------------------------------------


def _with(rule: pa.Rule, **changed) -> pa.Rule:
    return pa.replace(rule, raw={**copy.deepcopy(dict(rule.raw)), **changed})


def test_the_hash_is_of_this_version_and_its_proof(program: Program) -> None:
    part = _levy("part", ("2200", "2018-01-01"))
    page = {"corpus_citation_path": "us-xx/manual/one", "text": "the amount is $2,200"}
    pin = {"target": "us-xx:policies/agency/other", "output": "x", "hash": "sha256:1"}
    atoms = [
        {"path": "versions[0].formula", "kind": "amount", "source": page},
        {"path": "versions[0].formula", "kind": "import", "import": pin},
    ]
    part["metadata"] = {"proof": {"atoms": atoms}}
    program.file("root", _usd("out", "part"), part)
    [item] = _found(program)
    rule, was = item.rule, item.sha256

    def now(raw: dict, version: int = 0) -> str:
        return amounts.version_sha256(pa.replace(rule, raw=raw), version)

    def changed(change, version: int = 0) -> str:
        raw = copy.deepcopy(dict(rule.raw))
        change(raw)
        return now(raw, version)

    assert changed(lambda raw: None) == was
    # New pins, a new description or another version leave it as it is.
    first = lambda raw: raw["metadata"]["proof"]["atoms"]  # noqa: E731
    assert changed(lambda raw: first(raw)[1]["import"].update(hash="sha256:2")) == was
    assert changed(lambda raw: raw.update(description="new words")) == was
    later = {"effective_from": "2028-01-01", "formula": "2300"}
    assert changed(lambda raw: raw["versions"].append(later)) == was

    def before(raw: dict) -> None:
        raw["versions"].insert(0, {"effective_from": "2010-01-01", "formula": "1000"})
        for atom in first(raw):
            atom["path"] = "versions[1].formula"

    assert changed(before, 1) == was
    for change in (
        lambda raw: raw["versions"][0].update(formula="2300"),
        lambda raw: raw["versions"][0].update(effective_from="2019-01-01"),
        lambda raw: raw["versions"][0].update(effective_to="2028-12-31"),
        lambda raw: raw.update(unit="EUR"),
        lambda raw: raw.update(name="other"),
        lambda raw: first(raw)[0]["source"].update(text="the amount is $2,300"),
        lambda raw: first(raw)[1]["import"].update(output="y"),
        lambda raw: first(raw).pop(0),
    ):
        assert changed(change) != was


# --- the command -------------------------------------------------------------------


def _run(program: Program, *more: str) -> int:
    days = ("--from", YEAR[0], "--to", YEAR[1])
    return amounts.run_amounts(["--root", str(program.root), *days, *more])


def test_the_command_lists_and_refuses_nothing(
    program: Program, tmp_path: Path, capsys
) -> None:
    program.file("root", _usd("out", "part"), _levy("part", ("2200", "2018-01-01")))
    program.map()
    target = tmp_path / "list.json"
    argv = ["amounts", "--root", str(program.root), "--slot-map", str(program.slots)]
    argv += ["--from", YEAR[0], "--to", YEAR[1], "--json", str(target)]
    assert pa.run_programs(argv) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[0] == "us-xx/relief, 2027-01-01 to 2027-12-31: older amounts 1, files 1"
    assert said[1].endswith("since 2018-01-01: 2200 <- out")
    written = json.loads(target.read_text())
    assert written["schema"] == amounts.AMOUNTS_SCHEMA
    assert [item["rule"] for item in written["amounts"]] == [f"{MANUAL}/root#part"]
    assert written["unclear"] == []


def test_a_program_written_by_hand(program: Program, tmp_path: Path, capsys) -> None:
    program.file("root", _usd("pay", "part"), _levy("part", ("2200", "2018-01-01")))
    program.file("aside", _levy("unread", ("7", "2018-01-01")))
    path = tmp_path / "by-hand.yaml"
    entry = {
        "pattern": "sum_terms",
        "name": "total",
        "effective_from": "2026-01-01",
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "unit": "USD",
        "source": "a note from 2019-01-01",
        "terms": ["pay", "35"],
    }
    spec = {
        "program": "us-xx/relief",
        "outputs": ["total"],
        "scope": {
            "state": ["policies/agency/manual/root", "policies/agency/manual/aside"]
        },
        "transformations": [entry],
    }
    path.write_text(yaml.safe_dump(spec))
    assert _run(program, "--program-file", str(path)) == 0
    said = capsys.readouterr().out
    assert "older amounts 2, files 2" in said
    assert "program:us-xx/relief#total" in said and ": 35 <- total" in said
    assert ": 2200 <- total" in said and "unread" not in said

    spec["scope"]["state"].append("policies/agency/manual/gone")
    path.write_text(yaml.safe_dump(spec))
    assert _run(program, "--program-file", str(path)) == 2
    assert "manual/gone" in capsys.readouterr().err


def test_a_name_of_two_files_is_unclear(program: Program, capsys) -> None:
    program.file("root", _usd("out", "part"), imports=("one", "two"))
    for name in ("one", "two"):
        program.file(name, _usd("part", "5"))
    program.map()
    assert _run(program, "--slot-map", str(program.slots)) == 0
    said = capsys.readouterr().out
    assert f"unclear: part: {MANUAL}/one and {MANUAL}/two both define it" in said


def test_bad_input_is_said(program: Program, capsys) -> None:
    program.file("root", _usd("out", "asked"))
    program.map()
    slots = ["--slot-map", str(program.slots)]
    root = ["--root", str(program.root)]
    for first, last in (("2027", "2028"), ("2027-12-31", "2027-01-01")):
        argv = [*root, *slots, "--from", first, "--to", last]
        assert amounts.run_amounts(argv) == 2
        assert "no time from one day to a later" in capsys.readouterr().err
    inside = str(program.root / "list.json")
    assert _run(program, *slots, "--json", inside) == 2
    program.slots.write_text("outputs: [")
    assert _run(program, *slots) == 2


# --- a choice in the list of facts ---------------------------------------------------


def test_a_choice_names_its_codes(tmp_path: Path) -> None:
    path = tmp_path.joinpath(*FACTS_FILE)
    path.parent.mkdir(parents=True)

    def read(**entry) -> dict[str, Fact]:
        entry = {"name": "kind_of_home", "about": "Household"} | entry
        path.write_text(json.dumps({"schema": FACTS_SCHEMA, "facts": [entry]}))
        return load_facts(tmp_path)

    assert read(kind="choice", codes=[0, 1, 4])["kind_of_home"].codes == (0, 1, 4)
    assert read(kind="number")["kind_of_home"].codes == ()
    for wrong in (
        {"kind": "choice"},
        {"kind": "choice", "codes": [1]},
        {"kind": "choice", "codes": [1, 1]},
        {"kind": "choice", "codes": [1, "2"]},
        {"kind": "choice", "codes": [0, True]},
        {"kind": "choice", "codes": [1, -2]},
        {"kind": "choice", "codes": "12"},
        {"kind": "number", "codes": [1, 2]},
        {"kind": "number", "codes": []},
    ):
        with pytest.raises(FactsError, match="at least two different whole numbers"):
            read(**wrong)
