"""Two years of one document in an assembled program: one rule, or a refusal.

Made-up files with made-up names. The join itself is tested in
``test_program_year_join``; here it is about which files the program names, which
of them have to be signed, and what is said when two years are not declared.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from axiom_encode import dated_rule_join
from axiom_encode import program_assemble as pa
from axiom_encode.program_year_join import CHECKOUT_RULE_PATH, stage_joined_checkout
from axiom_encode.program_years import Years, load_years
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.program_stand_in import (
    with_filters,  # noqa: F401
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import _rule, write_facts
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    FACTS,
    MANUAL,
    PROGRAM_FILE,
    RELATION,
    Program,
    _reader,
    _since,
    _usd,
    _yes,
)

FIRST = ("2025-10-01", "2026-09-30")
SECOND = ("2026-10-01", "2027-09-30")
THIRD = ("2027-10-01", "2028-09-30")
DECLARED = (
    f"the years of relief-table are declared until {SECOND[1]}; later months need the "
    "next year"
)
#: A name that no declared year may define again.
OTHER = "another-page"


@pytest.fixture(autouse=True)
def _running(monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)


def _declare(root: Path, *years: tuple[tuple[str, str], list[str]], **carried) -> None:
    """Declare the years of one document and put the build's copy of the join there."""

    path = root / dated_rule_join.SERIES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    periods = [
        {
            "from": days[0],
            "to": days[1],
            "source": "the first line of the page",
            "modules": [f"{MANUAL}/{name}" for name in names],
        }
        for days, names in years
    ]
    if carried:
        periods[0]["carried_forward"] = carried
    path.write_text(
        json.dumps(
            {
                "format": dated_rule_join.SERIES_FORMAT,
                "series": [{"id": "relief-table", "periods": periods}],
            }
        )
    )
    rule = root / CHECKOUT_RULE_PATH
    rule.parent.mkdir(parents=True, exist_ok=True)
    rule.write_bytes(Path(dated_rule_join.__file__).read_bytes())


@pytest.fixture
def program(tmp_path: Path) -> Program:
    """A program whose page reads the first year's table, and a second year."""

    made = Program(tmp_path)
    made.file("root", _reader(), imports=("table-one",))
    made.file("table-one", _since(_usd("part", "12"), *FIRST))
    made.file("table-two", _since(_usd("part", "13"), *SECOND))
    made.map()
    return made


def _both(program: Program) -> None:
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))


def test_a_later_declared_year_comes_along_as_the_same_rule(program: Program) -> None:
    _both(program)
    assert program.check() == []

    result = program.assemble()
    # Nothing imports the second table, so the program names it.
    assert result.spec["scope"] == {
        "state": [
            f"policies/agency/manual/{n}" for n in ("root", "table-one", "table-two")
        ]
    }
    [entry] = result.report["years"]
    assert entry["joined_rules"] == ["part"]
    assert [(p["from"], p["to"]) for p in entry["periods"]] == [FIRST, SECOND]


def test_a_year_that_yaml_cannot_read_is_refused_by_its_name(program: Program) -> None:
    """It's read before anything is joined."""

    _both(program)
    later = program.file("table-two", _since(_usd("part", "13"), *SECOND))
    later.write_text(f"{later.read_text()}note: 2028-02-30\n")
    with pytest.raises(pa.AssembleError, match=r"table-two\.yaml: not YAML: "):
        program.reasons()


def test_the_file_of_every_year_is_signed(program: Program) -> None:
    _both(program)
    [failure] = program.check(unsigned=["table-two"])
    assert failure.startswith(f"input module {MANUAL}/table-two")
    assert "is not signed" in failure


def test_a_year_that_nobody_declared_is_refused_and_says_what_to_declare(
    program: Program,
) -> None:
    program.file("root", _reader(), imports=("table-one", "table-two"))
    [reason] = program.reasons()
    assert reason == (
        f"scope part: defined by more than one scoped module: {MANUAL}/table-one, "
        f"{MANUAL}/table-two. A program holds one of them. If they are years of one "
        "document, declare it in .axiom/dated-rule-series.json: for each year its "
        "first and last day, the page that states them, and every module of that year"
    )


def test_a_third_year_beside_two_declared_ones_is_refused(program: Program) -> None:
    _both(program)
    program.file("table-three", _since(_usd("part", "14"), *THIRD))
    program.file("root", _reader(), imports=("table-one", "table-three"))
    reasons = program.reasons()
    assert reasons[0] == (
        "years .axiom/dated-rule-series.json: the declared years are not one rule: "
        f"part is defined in series relief-table and {MANUAL}/table-three defines it too"
    )
    assert any("every module of that year" in reason for reason in reasons[1:])


def test_a_pages_years_are_joined_only_when_loaded(program: Program) -> None:
    _both(program)
    program.file("table-three", _since(_usd("part", "14"), *THIRD))
    place = f"{MANUAL}/root#allowance"
    said = {"type": "delegates", "target": place}
    gives = {"name": "gives", "kind": "source_relation", "source_relation": said}
    program.file("root", gives, _usd("allowance", "0"), _usd("out", "allowance"))
    said = {"type": "sets", "target": place, "value": f"{MANUAL}/page#amount"}
    said["basis"] = {"delegation": f"{MANUAL}/root#gives"}
    sets = {"name": "sets", "kind": "source_relation", "source_relation": said}
    imports = ("root", "table-one", "table-three")
    program.file("page", sets, _usd("amount", "part"), imports=imports[:2])
    omitted = (
        f"set {place}: {MANUAL}/page sets it, and the program doesn't load that page: "
        "load it"
    )
    assert program.reasons() == [omitted]
    program.file("page", sets, _usd("amount", "part"), imports=imports)
    assert program.reasons() == [omitted]
    program.map(roots=("root", "page"))
    assert program.reasons()[0].startswith(
        "years .axiom/dated-rule-series.json: the declared years are not one rule: "
        "part is defined in series"
    )


@pytest.mark.parametrize("year", ["one", "two"])
def test_a_page_can_cite_either_years_delegation(program: Program, year: str) -> None:
    _both(program)
    place = f"{MANUAL}/root#allowance"
    program.file("root", _usd("allowance", "0"), _usd("out", "allowance"))
    for table, days in (("table-one", FIRST), ("table-two", SECOND)):
        record = {"type": "delegates", "target": place}
        gives = {"name": "gives", "kind": "source_relation", "source_relation": record}
        program.file(table, gives, _since(_usd("part", "5"), *days))
    said = {
        "type": "sets",
        "target": place,
        "value": f"{MANUAL}/page#amount",
        "basis": {"delegation": f"{MANUAL}/table-{year}.yaml#gives"},
    }
    sets = {"name": "sets", "kind": "source_relation", "source_relation": said}
    program.file("page", sets, _usd("amount", "5"), imports=("root", "table-one"))
    program.map(roots=("root", "page"))
    result = program.assemble()
    assert result.refusals == []
    assert f"{MANUAL}/table-{year}" in result.report["scope"]


ADDRESS_SUFFIXES = [("", ""), (".yaml", ".yaml"), ("", ".yaml"), (".yaml", "")]


def _relation_refusal(name: str, why: str) -> str:
    return (
        "years .axiom/dated-rule-series.json: the declared years are not one rule: "
        f"{MANUAL}/table-two#{name} is a source relation that no module for "
        f"{FIRST[0]} to {FIRST[1]} has: {why}"
    )


@pytest.mark.parametrize(("first", "second"), ADDRESS_SUFFIXES)
def test_repeated_restatements_use_the_joined_parameter(
    program: Program, first: str, second: str
) -> None:
    _both(program)
    for table, days, suffix in (
        ("table-one", FIRST, first),
        ("table-two", SECOND, second),
    ):
        amount = _since(_usd("part", "5", kind="parameter"), *days)
        said = {
            "type": "restates",
            "target": f"{MANUAL}/law{suffix}#cap",
            "value": f" {MANUAL}/{table}#part ",
        }
        same = {"name": "same", "kind": "source_relation", "source_relation": said}
        program.file(table, same, amount)
    if first != second:
        why = "a relation that only a later period states would also apply before it"
        # Without the join the engine also reads the second year's rule by the first's address.
        assert program.reasons()[:1] == [_relation_refusal("same", why)]
        return
    result = program.assemble()
    assert result.refusals == []
    assert result.report["years"][0]["joined_rules"] == ["part"]


@pytest.mark.parametrize(("first", "second"), ADDRESS_SUFFIXES)
def test_repeated_setters_compare_the_address_of_the_delegation(
    program: Program, first: str, second: str
) -> None:
    _both(program)
    place = f"{MANUAL}/root#allowance"
    record = {"type": "delegates", "target": place}
    gives = {"name": "gives", "kind": "source_relation", "source_relation": record}
    law = _usd("allowance", "0"), _usd("out", "allowance")
    program.file("root", gives, *law, imports=("table-one",))
    earlier = {"delegation": f"{MANUAL}/root{first}#gives"}
    later = {"delegation": f"{MANUAL}/root{second}#gives"}
    for table, days, basis in (
        ("table-one", FIRST, earlier),
        ("table-two", SECOND, later),
    ):
        said = {
            "type": "sets",
            "target": place,
            "value": f"{MANUAL}/{table}#part",
            "basis": basis,
        }
        sets = {"name": "sets", "kind": "source_relation", "source_relation": said}
        program.file(table, sets, _since(_usd("part", "5"), *days))
    if first != second:
        why = f"{MANUAL}/table-one#sets differs in basis ({later} against {earlier})"
        # Without the join the two setters also compete for the same rule. Both pages are
        # loaded, so neither counts as left out.
        refused, *others = program.reasons()
        assert refused == _relation_refusal("sets", why)
        assert not any("sets it too" in other for other in others)
        return
    result = program.assemble()
    assert result.refusals == []
    assert result.report["years"][0]["joined_rules"] == ["part"]


@pytest.mark.parametrize("own", [None, b"another join\n"])
def test_the_build_has_to_join_by_the_same_code(program: Program, own) -> None:
    _both(program)
    path = program.root / CHECKOUT_RULE_PATH
    path.unlink()
    if own is not None:
        path.write_bytes(own)
    reason = program.reasons()[0]
    assert reason.startswith("years .axiom/dated-rule-series.json: ")
    assert "tools/dated_rule_join.py of the checkout" in reason


def test_a_year_without_the_rule_needs_a_reason_and_the_report_gives_it(
    program: Program,
) -> None:
    program.file(
        "table-one",
        _since(_usd("part", "12"), *FIRST),
        _since(_usd("extra", "5"), FIRST[0]),
    )
    _both(program)
    assert "are not listed under carried_forward" in program.reasons()[0]

    years = (FIRST, ["table-one"]), (SECOND, ["table-two"])
    _declare(program.root, *years, extra="The second table doesn't print it.")
    result = program.assemble()
    assert result.refusals == []
    [entry] = result.report["years"]
    assert entry["periods"][0]["carried_forward"] == {
        "extra": "The second table doesn't print it."
    }


def test_all_pages_of_a_later_year_come_along(program: Program) -> None:
    # The second year has two pages, and one reads the other through its import.
    program.file(
        "table-one",
        _since(_usd("part", "12"), *FIRST),
        _since(_usd("rest", "part"), *FIRST),
    )
    program.file(
        "page-two", _since(_usd("rest", "part"), *SECOND), imports=("table-two",)
    )
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two", "page-two"]))
    assert program.check() == []
    assert f"{MANUAL}/page-two" in program.assemble().report["scope"]


def test_a_page_of_a_later_year_is_tied_by_its_own_import(program: Program) -> None:
    program.file(
        "table-one",
        _since(_usd("part", "12"), *FIRST),
        _since(_usd("rest", "part"), *FIRST),
    )
    program.file("page-two", _since(_usd("rest", "part"), *SECOND))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two", "page-two"]))
    [reason] = program.reasons()
    assert reason.startswith(f"name part: {MANUAL}/page-two#rest would get")
    assert "only because the names are equal" in reason


def test_the_last_declared_year_alone_loads_no_other(program: Program) -> None:
    _both(program)
    program.file("root", _reader(), imports=("table-two",))
    assert program.reasons() == [
        f"rule part: {MANUAL}/table-two#part begins on 2026-10-01, and the program "
        "begins on 2026-01-01"
    ]
    program.map(period="2026-10", until="2027-09-30")
    result = program.assemble()
    assert result.refusals == []
    assert result.report["years"] == []
    assert f"{MANUAL}/table-one" not in result.report["scope"]
    # A month after it would get its amounts too.
    assert result.report["notes"] == [DECLARED]


def test_two_years_are_not_two_producers_of_a_name(program: Program) -> None:
    # No import: the reader stands on the page of the first table.
    program.file("root", _reader(), page="us-xx/manual/table-one")
    assert len(program.slot("part")["ambiguous_producers"]) == 2
    _both(program)
    result = program.assemble()
    assert result.refusals == []
    assert result.report["fills"]["by_name"] == {"part": f"{MANUAL}/table-one"}

    # On a page of its own only the name would tie it.
    program.file("root", _reader())
    assert program.slot("part")["same_name_alone"] == [
        f"{MANUAL}/table-one",
        f"{MANUAL}/table-two",
    ]


def test_two_homes_in_one_year_stay_two_producers() -> None:
    raw = {
        "format": dated_rule_join.SERIES_FORMAT,
        "series": [
            {
                "id": "table",
                "periods": [
                    {"from": a, "to": b, "source": "page", "modules": modules}
                    for (a, b), modules in (
                        (FIRST, ["x:one", "x:one-more"]),
                        (SECOND, ["x:two"]),
                    )
                ],
            }
        ],
    }
    years = Years(series=dated_rule_join.parse_series(raw))
    assert years.one_rule(["x:one", "x:two"])
    assert not years.one_rule(["x:one", "x:one-more"])
    assert not years.one_rule(["x:one", OTHER])


def test_a_bad_declaration_stops_the_check(program: Program) -> None:
    _both(program)
    path = program.root / dated_rule_join.SERIES_PATH
    path.write_text("{")
    [failure] = program.checked()
    assert failure.startswith("inputs do not load: DatedRuleJoinError: ")
    path.unlink()
    path.symlink_to(program.root / "elsewhere.json")
    with pytest.raises(dated_rule_join.DatedRuleJoinError, match="symbolic link"):
        load_years(program.root)


@pytest.mark.parametrize("later", ["13", "min(cap, 20)"])
def test_the_engine_answers_for_both_years(
    program: Program, tmp_path: Path, real_engine, real_assembled_composer, later: str
) -> None:
    """The program that names both years, built as the program build does it."""

    # A later year's formula may read an amount that is new with it.
    cap = _since(_usd("cap", "13", kind="parameter"), *SECOND)
    program.file("table-two", _since(_usd("part", later), *SECOND), cap)
    _both(program)
    assert program.check() == []
    staged = stage_joined_checkout(program.root, program.root / PROGRAM_FILE, tmp_path)
    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"
    for command in (
        [
            *(real_assembled_composer, staged.spec, "-o", composed),
            *("--rulespec-root", staged.root),
        ],
        [
            *(real_engine.binary, "compile-composed", "--program", composed),
            *("--rulespec-root", staged.root, "--output", artifact),
        ],
    ):
        made = subprocess.run(
            [str(part) for part in command],
            capture_output=True,
            text=True,
            check=False,
            timeout=HANG_TIMEOUT_SECONDS,
        )
        assert made.returncode == 0, made.stderr

    def ask(start: str, end: str) -> str:
        output = "answer_out"
        request = {
            "mode": "explain",
            "dataset": {"inputs": [], "relations": []},
            "queries": [
                {
                    "entity_id": "home",
                    "period": {"period_kind": "month", "start": start, "end": end},
                    "outputs": [output],
                }
            ],
        }
        ran = subprocess.run(
            [str(real_engine.binary), "run-compiled", "--artifact", str(artifact)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            check=False,
            timeout=HANG_TIMEOUT_SECONDS,
        )
        if ran.returncode:
            return "stopped: " + ran.stderr
        [answer] = json.loads(ran.stdout)["results"]
        [value] = answer["outputs"].values()
        return str(value["value"]["value"])

    # The page adds 1 to the amount of the table.
    assert ask("2026-01-01", "2026-01-31") == "13"
    assert ask("2026-10-01", "2026-10-31") == "14"
    assert "answer_out" in ask("2025-09-01", "2025-09-30")


def test_the_report_says_until_when_the_years_are_declared(program: Program) -> None:
    _both(program)
    assert program.assemble().report["notes"] == [DECLARED]
    program.file("root", _usd("out", "asked + 1"))
    assert program.assemble().report["notes"] == []


def test_a_fact_that_every_year_reads_is_one_input(program: Program) -> None:
    # Joined years are one rule, so nobody has to say that they mean the same.
    _both(program)
    for file, (start, end) in (("table-one", FIRST), ("table-two", SECOND)):
        program.file(file, _since(_usd("part", "asked * 2"), start, end))
    program.map()
    write_facts(program.root, FACTS, fills={"asked": None})
    result = program.assemble()
    assert result.refusals == []
    assert result.report["facts"] == {"asked": [f"{MANUAL}/table-one#input.asked"]}


# --- each day by what its versions read --------------------------------------------


def _dated(name: str, *versions: tuple[str, str | None, str], **extra) -> dict:
    """An amount with one version for each (first day, last day, formula)."""

    rule = _usd(name, "0", **extra)
    rule["versions"] = [
        {"effective_from": start, "formula": formula}
        | ({"effective_to": end} if end else {})
        for start, end, formula in versions
    ]
    return rule


def test_what_only_the_next_year_reads_may_begin_with_it(program: Program) -> None:
    program.file("root", _since(_reader(), "2020-01-01"), imports=("table-one",))
    program.file(
        "table-two",
        _since(_usd("part", "min(cap, 20)"), *SECOND),
        _since(_usd("cap", "13", kind="parameter"), *SECOND),
    )
    _both(program)
    assert program.check() == []

    # A program of the second year needs nothing else.
    program.map(period="2026-10", until="2027-09-30")
    assert program.assemble().refusals == []


def test_the_version_of_the_day_counts_in_one_file_too(program: Program) -> None:
    program.file(
        "root",
        _dated("out", (*FIRST, "low + 1"), (SECOND[0], None, "high + 1")),
        _dated("low", (*FIRST, "7")),
        _dated("high", (SECOND[0], None, "9"), kind="parameter"),
    )
    assert program.check() == []
    # In October 2026 nobody needs the amount that has ended.
    program.map(period="2026-10", until="2027-09-30")
    assert program.assemble().refusals == []


@pytest.mark.parametrize("through", ["high", "between"])
def test_a_later_version_reads_nothing_that_begins_after_it(
    program: Program, through: str
) -> None:
    program.file(
        "root",
        _dated("out", (*FIRST, "7"), (SECOND[0], None, f"{through} + 1")),
        _dated("between", ("2020-01-01", None, "high * 2")),
        _dated("high", (THIRD[0], None, "9")),
    )
    reader = "out" if through == "high" else "between"
    assert program.reasons() == [
        f"rule high: {MANUAL}/root#high begins on {THIRD[0]}, and "
        f"{MANUAL}/root#{reader} needs it on {SECOND[0]}"
    ]


@pytest.mark.parametrize("through", ["out", "between"])
def test_what_an_older_version_reads_has_begun_when_it_applies_again(
    program: Program,
    with_filters,  # noqa: F811
    through: str,
) -> None:
    # From April the older version applies again. The engine drops the first day of
    # a filter, so it would count in it three months too early.
    def count(name: str) -> dict:
        rule = _rule(name, "Household", "Integer", "0")
        rule["versions"] = [
            {"effective_from": "2020-01-01", "formula": "len(grown)"},
            {
                "effective_from": "2026-01-01",
                "effective_to": "2026-03-31",
                "formula": "len(member_of_home) + 100",
            },
        ]
        return rule

    grown = {
        "name": "grown",
        "kind": "derived_relation",
        "derived_relation": {
            "arity": 2,
            "source_relation": f"{MANUAL}/root#relation.member_of_home",
            "slot_entities": ["Person", "Household"],
        },
        "versions": [{"effective_from": "2026-07-01", "formula": "is_grown"}],
    }
    more = [_yes("is_grown", "adult", entity="Person")]
    if through == "between":
        more.append(_rule("out", "Household", "Integer", "between + 1"))
    program.file("root", RELATION, grown, count(through), *more)
    program.map()
    assert program.reasons() == [
        f"rule grown: {MANUAL}/root#grown begins on 2026-07-01, and "
        f"{MANUAL}/root#{through} needs it on 2026-04-01"
    ]


def test_an_amount_that_ends_later_is_no_reason_to_refuse(program: Program) -> None:
    program.file(
        "root",
        _dated("out", (*FIRST, "part + 1"), (SECOND[0], None, "part + 2")),
        _dated("part", (*FIRST, "7")),
    )
    assert program.reasons() == []


def test_what_a_later_years_formula_reads_is_what_it_needs(program: Program) -> None:
    # Only the second year's formula reads the other file's amount, in euros.
    program.file("other", _rule("base", "Household", "Money", "13", unit="EUR"))
    program.file("table-two", _since(_usd("part", "base"), *SECOND), imports=("other",))
    _both(program)
    [reason] = program.reasons()
    assert reason.startswith(
        f"name base: {MANUAL}/table-two#part reads {MANUAL}/other#base, which is not "
        "what it needs"
    )


def test_a_refusal_names_the_line_of_a_joined_years_file(program: Program) -> None:
    program.file("root", _usd("out", "part + asked"), imports=("table-one",))
    program.file("table-one", _since(_usd("part", "asked * 2"), *FIRST))
    program.file("table-two", _since(_usd("part", "asked * 3"), *SECOND))
    _both(program)
    write_facts(program.root, FACTS, fills={"asked": None})
    result = program.assemble()
    [refusal] = result.refusals
    text = (program.root / "us-xx/policies/agency/manual/table-one.yaml").read_text()
    line = 1 + next(
        i for i, item in enumerate(text.splitlines()) if "name: part" in item
    )
    assert f"{MANUAL}/table-one#part (line {line})" in refusal.reason
    # Nothing fills it yet, so nothing is said to.
    assert not any(said.startswith("fact asked") for said in pa._said(result.report))


def test_a_declared_year_outside_the_pool_can_work_a_fact_out(
    program: Program,
) -> None:
    program.file("root", _usd("out", "asked + 1"))
    program.file("table-one", _since(_usd("asked", "12"), *FIRST))
    left = {"slot": "asked", "unit": f"{MANUAL}/table-one", "note": "on purpose"}
    program.map(pool=[f"{MANUAL}/root"], unfilled=[left])
    note = (
        "asked is asked as a fact, and outside the slot map's pool "
        f"{MANUAL}/table-one works it out"
    )
    assert program.assemble().report["notes"] == [note]
    _both(program)
    result = program.assemble()
    assert result.refusals == []
    assert result.report["notes"] == [note]
