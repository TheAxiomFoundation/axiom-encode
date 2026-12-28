"""A program that reads last year's amount is refused, and every such amount is named.

Made-up files, laws and models' answers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode import program_entries as entries
from axiom_encode.program_amounts import numbers_reached
from axiom_encode.program_build import Means, assemble_and_build
from axiom_encode.program_compiled import Program as Compiled
from tests import program_stand_in
from tests.program_stand_in import (
    MEANS,
    TOOLS,
    stand_in,
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    MANUAL,
    Program,
    _since,
    _usd,
    _yes,
)
from tests.test_program_entries import (
    ANSWERS,
    LIMIT,
    ONE,
    OTHER,
    PLAIN,
    ROOT,
    Laws,
)
from tests.test_program_years import FIRST, SECOND, _declare

YEAR = {"period": "2027-01", "until": "2027-12-31"}


@pytest.fixture(autouse=True)
def _running(monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)


def _levy(name: str, *versions: tuple) -> dict:
    """A parameter with one version for each (amount, first day[, last day])."""

    rule = _rule(name, None, "Money", "0", kind="parameter", unit="USD")
    rule["versions"] = [
        {"effective_from": first, "formula": amount}
        | ({"effective_to": last[0]} if last else {})
        for amount, first, *last in versions
    ]
    return rule


@pytest.fixture
def program(tmp_path: Path) -> Program:
    """``lives`` reads no amount, and ``help`` one that began in 2018."""

    made = Program(tmp_path)
    made.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _levy("part", ("2200", "2018-01-01")),
    )
    made.map(outputs=("lives", "help"), **YEAR)
    return made


#: What a refusal says: the numbers, their page, the last day, the first day, and why.
SAYS = re.compile(
    r"reads (?P<numbers>.+) of (?P<page>\S+) until (?P<until>\S+), a number "
    r"(?:since (?P<begins>\S+)|without a first day): (?P<why>.+)"
)


def _older(program: Program, laws: Laws | None = None) -> list[tuple[str, dict]]:
    """Each output with an older amount, and what the refusal says. No other one."""

    refusals = _assembled(program, laws).refusals
    assert {one.op for one in refusals} <= {"amount"}, refusals
    return [(one.slot, SAYS.fullmatch(one.reason).groupdict()) for one in refusals]


def _pages(program: Program) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for output, says in _older(program):
        found.setdefault(output, []).append(says["page"])
    return found


# --- what is refused ----------------------------------------------------------------


def test_each_output_is_named_with_each_older_amount_at_once(program: Program) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked * 3"), "2018-01-01"),
        _since(_usd("more", "asked - part"), "2018-01-01"),
        _levy("part", ("2200", "2018-01-01")),
    )
    program.map(outputs=("lives", "help", "more"), **YEAR)
    part = {
        "numbers": "2200 (the whole value)",
        "page": f"{MANUAL}/root#part",
        "until": "2027-12-31",
        "begins": "2018-01-01",
        "why": "no entry",
    }
    three = part | {"page": f"{MANUAL}/root#help"}
    found = _older(program)
    assert sorted(output for output, _ in found) == ["help", "help", "more"]
    assert ("help", part) in found and ("more", part) in found
    [says] = [says for _, says in found if says != part]
    assert says.pop("numbers").startswith("3 (")
    assert says == {key: said for key, said in three.items() if key != "numbers"}
    # The program keeps all outputs: nobody leaves one out for whoever asked.
    outputs = ["answer_lives", "answer_help", "answer_more"]
    assert program.assemble().spec["outputs"] == outputs


def test_an_amount_of_the_year_is_no_older_one(program: Program) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _levy("part", ("2200", "2018-01-01"), ("2300", "2027-01-01")),
    )
    result = program.assemble()
    assert result.refusals == []
    assert "REFUSED" not in result.text.decode()


@pytest.mark.parametrize(
    ("versions", "days"),
    [
        # After an override the old amount is back.
        (
            [("2200", "2018-01-01"), ("2450", "2027-03-01", "2027-03-31")],
            ("2018-01-01", "2027-12-31"),
        ),
        # It began before the year, also where this year's amount follows.
        (
            [("2200", "2026-07-01", "2027-06-30"), ("2300", "2027-07-01")],
            ("2026-07-01", "2027-06-30"),
        ),
        ([("2200", "2025-01-01", "2028-12-31")], ("2025-01-01", "2027-12-31")),
        ([("2200", "2018-01-01", "2026-12-31"), ("2300", "2027-01-01")], None),
        ([("0", "2018-01-01")], ("2018-01-01", "2027-12-31")),
    ],
)
def test_each_version_of_the_year_counts(program: Program, versions, days) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _levy("part", *versions),
    )
    said = [(says["begins"], says["until"]) for _, says in _older(program)]
    assert said == ([days] if days else [])


# --- a declared year ----------------------------------------------------------------


def test_a_declared_year_ends_with_its_paper(program: Program) -> None:
    program.file("table-one", _since(_usd("part", "12"), *FIRST))
    program.file("table-two", _since(_usd("part", "13"), SECOND[0]))
    out = _since(_usd("help", "part + asked"), "2018-01-01")
    program.file("root", out, imports=("table-one",))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    # Two papers cover this program, each for its own part.
    program.map(period="2026-01", until="2026-12-31", outputs=("help",))
    assert _older(program) == []
    program.map(period="2027-01", until=SECOND[1], outputs=("help",))
    assert _older(program) == []
    # The paper of the last year names no last day, and nobody has declared another.
    # The joined rule has the address of the first paper; the number is the second's.
    program.map(period="2027-01", until="2027-12-31", outputs=("help",))
    [(_, says)] = _older(program)
    assert says == {
        "numbers": "13 (the whole value)",
        "page": f"{MANUAL}/table-two#part",
        "until": "2027-12-31",
        "begins": SECOND[0],
        "why": f"no entry, and the page is for {SECOND[0]} to {SECOND[1]}",
    }


def test_a_paper_covers_only_what_its_own_file_has(program: Program) -> None:
    # The second paper has an amount for the first one's year too.
    part = _usd("part", "asked")
    part["versions"] = [
        {"effective_from": first, "effective_to": last, "formula": amount}
        for amount, (first, last) in (("97", FIRST), ("201", SECOND))
    ]
    program.file("table-one", _since(_usd("part", "95"), *FIRST))
    program.file("table-two", part)
    out = _since(_usd("help", "part + asked"), "2018-01-01")
    program.file("root", out, imports=("table-two",))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    # Only the second one is loaded, and nobody says that the first one agrees.
    program.map(outputs=("help",), period="2026-01", until=FIRST[1])
    assert f"{MANUAL}/table-one" not in program.assemble().report["scope"]
    [(_, says)] = _older(program)
    assert says["numbers"] == "97 (the whole value)"
    program.map(outputs=("help",), period="2027-01", until=SECOND[1])
    assert _older(program) == []


@pytest.mark.parametrize("change", ["name", "day"])
def test_a_paper_covers_a_number_of_its_own_name_and_day(
    program: Program, change: str
) -> None:
    # The page beside the paper states the amount, and the paper another one.
    program.file("table-one", _since(_usd("paper", "12"), *FIRST))
    program.file("table-two", _since(_usd("paper", "13"), *SECOND))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    rule = _levy("part", ("2300", SECOND[0] if change == "name" else "2026-11-01"))
    out = _since(_usd("help", "part + paper"), "2018-01-01")
    program.file("root", out, rule, imports=("table-two",))
    program.map(outputs=("help",), period="2027-01", until=SECOND[1])
    assert _pages(program) == {"help": [f"{MANUAL}/root#part"]}


def test_each_output_reads_a_number_for_its_own_time(program: Program) -> None:
    # The last paper names no last day. When its year ends, ``help`` goes on to
    # something else, and ``more`` still reads the paper's amount.
    program.file("table-one", _since(_usd("part", "95"), *FIRST))
    program.file("table-two", _since(_usd("part", "97"), SECOND[0]))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    versions = [
        {"effective_from": "2018-01-01", "effective_to": SECOND[1], "formula": "part"},
        {"effective_from": "2027-10-01", "formula": "asked"},
    ]
    program.file(
        "root",
        {**_usd("help", "0"), "versions": versions},
        _since(_usd("more", "part + asked"), "2018-01-01"),
        imports=("table-two",),
    )
    program.map(outputs=("help", "more"), **YEAR)
    assert _pages(program) == {"more": [f"{MANUAL}/table-two#part"]}


def test_a_paper_does_not_cover_what_began_before_its_year(program: Program) -> None:
    program.file("table-one", _since(_usd("other", "12"), *FIRST))
    program.file("table-two", _since(_usd("part", "13"), "2020-01-01", SECOND[1]))
    out = _since(_usd("help", "part + asked"), "2018-01-01")
    program.file("root", out, imports=("table-two",))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    program.map(outputs=("help",), period="2027-01", until=SECOND[1])
    assert _pages(program) == {"help": [f"{MANUAL}/table-two#part"]}


# --- a number that another rule sets ------------------------------------------------


def test_a_number_that_another_rule_sets_has_no_paper(program: Program) -> None:
    # It stands under the address of the paper, and the paper doesn't state it.
    program.file("table-one", _since(_usd("part", "12"), *FIRST))
    program.file("table-two", _since(_usd("part", "13"), *SECOND), page=ROOT)
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    relation = {"type": "sets", "target": f"{MANUAL}/table-two#part"}
    relation |= {"value": f"{MANUAL}/root#ours"}
    rules = [
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _since(_usd("ours", "95"), "2026-10-01"),
        {"name": "more", "kind": "source_relation", "source_relation": relation},
    ]
    program.file("root", *rules, imports=("table-two",))
    year = YEAR | {"until": SECOND[1]}
    program.map(outputs=("help",), **year)
    # And no entry can cover it, because its address says nothing about its law.
    laws = Laws({ROOT: PLAIN})
    _enter(program, laws, "answer_help")
    assert len(entries.load_entries(program.root)) == 1
    for given in (None, laws):
        [(_, says)] = _older(program, given)
        assert (says["numbers"], says["page"]) == (
            "95 (the whole value)",
            f"{MANUAL}/table-two#part",
        )
        assert says["why"].startswith("another rule sets it")
    # From its first day on it isn't older.
    program.map(outputs=("help",), period="2026-10", until=SECOND[1])
    assert _older(program, laws) == []
    # A rule that only names the paper's rule replaces nothing.
    said = {"type": "restates", "target": relation["target"]}
    rules[-1]["source_relation"] = said
    program.file("root", *rules, imports=("table-two",))
    program.map(outputs=("help",), **year)
    assert _older(program, laws) == []


def _forgets(compiled: dict) -> Compiled:
    """A program of an engine that keeps no day of a rule with one open version."""

    for rule in compiled["program"]["derived"]:
        if [one.get("effective_to") for one in rule["versions"]] == [None]:
            rule["versions"] = []
    return Compiled(compiled)


def test_an_engine_that_forgets_the_first_day_is_refused(
    program: Program, monkeypatch
) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "asked * 3"), "2027-01-01"),
        _since(_usd("more", "part + asked"), "2018-01-01"),
        _levy("part", ("2200", "2018-01-01")),
    )
    program.map(outputs=("lives", "help", "more"), **YEAR)
    assert [output for output, _ in _older(program)] == ["more"]
    monkeypatch.setattr(program_stand_in, "Program", _forgets)
    refusals = _assembled(program, None).refusals
    assert [(one.op, one.slot) for one in refusals] == [
        ("amount", "more"),
        ("engine", "engine"),
    ]
    why = f"it forgets the first day of {MANUAL}/root#help, as each axiom-rules-engine "
    assert refusals[1].reason.startswith(why)


def test_an_output_of_another_period_hides_no_older_amount(program: Program) -> None:
    program.file(
        "root",
        _since(_usd("yearly", "asked"), "2018-01-01") | {"period": "Year"},
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _levy("part", ("2200", "2018-01-01")),
    )
    program.map(outputs=("yearly", "help"), period="2027-01", until="2027-09-30")
    refusals = _assembled(program, None).refusals
    assert ("amount", "help") in [(one.op, one.slot) for one in refusals]
    assert "yearly" in [one.slot for one in refusals]
    assert "build" not in [one.op for one in refusals]


# --- entries -----------------------------------------------------------------------


def _assembled(program: Program, laws: Laws | None) -> pa.Assembly:
    slot_map = pa.load_slot_map(program.slots)
    inputs = pa._load_inputs(program.root, slot_map)
    listed = entries.load_entries(program.root)
    means = Means(MEANS.tools, listed, **({"law": laws} if laws is not None else {}))
    return assemble_and_build(program.root, slot_map, inputs, means)


def _enter(program: Program, laws: Laws, output: str = "answer_out") -> None:
    """An entry for each older number of the program that ``output`` reads."""

    path = program.root.parent / "program.yaml"
    path.write_bytes(pa.assemble(*_inputs(program)).text)
    built = stand_in(program.root, path)
    until = pa.load_slot_map(program.slots).until
    asked = entries.Asked(built, YEAR["period"] + "-01", until)
    found = numbers_reached(built, [output], "2027-01-01", until)
    needed, _ = entries.to_cover(asked, found, entries.Sources(program.root, laws))
    reader = {"read_at": "2027-01-04", "words": LIMIT}
    reader |= {"adjusts": "none", "answers": ANSWERS}
    said = {"reading": "fixed", "last_day": ""}
    said["readers"] = [{"model": model, **reader} for model in (ONE, OTHER)]
    lines = [entries.bound(asked, *needs) | said for needs in needed.values()]
    path = program.root.joinpath(*entries.ENTRIES_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def _inputs(program: Program) -> list:
    slot_map = pa.load_slot_map(program.slots)
    return [slot_map, *pa._load_inputs(program.root, slot_map)]


@pytest.fixture
def limited(program: Program) -> Program:
    """``out`` reads one age limit, which the law of its page states."""

    program.file("root", *_limited(), page=ROOT)
    program.map(outputs=("out",), **YEAR)
    return program


def _limited() -> list[dict]:
    out = _since(_usd("out", "limit + asked"), "2018-01-01")
    return [out, _levy("limit", ("19", "1990-01-01"))]


def test_an_entry_keeps_the_output(limited: Program, capsys) -> None:
    laws = Laws({ROOT: PLAIN})
    assert _assembled(limited, laws).refusals != []
    _enter(limited, laws)
    assert _assembled(limited, laws).refusals == []
    # Nobody can compare the stored text without the law.
    [refusal] = _assembled(limited, None).refusals
    assert refusal.reason.endswith(": no entry")
    said = ["--root", str(limited.root), "--slot-map", str(limited.slots), *TOOLS]
    assert pa.run_programs(["assemble", *said, "--dry-run"]) == 2
    assert "the entries for older numbers need the law" in capsys.readouterr().err
    # The text has changed since it was read.
    laws[ROOT] = PLAIN.replace("19", "21")
    [refusal] = _assembled(limited, laws).refusals
    assert refusal.reason.endswith(": no entry")


def _entries(command: str, program: Program, *more: object) -> int:
    options = ["--root", program.root, "--corpus", program.root, *TOOLS, *more]
    options += ["--slot-map", program.slots]
    return entries.run_entries([command, *map(str, options)], Laws({ROOT: PLAIN}))


def _files(folder: Path) -> set[Path]:
    return {path for path in folder.rglob("*") if path.is_file()}


def test_a_proposal_comes_straight_from_the_request(
    limited: Program, tmp_path: Path
) -> None:
    folder, joined = tmp_path / "proposal", tmp_path / "joined.jsonl"
    before = _files(tmp_path)
    assert _entries("propose", limited, "--out", folder) == 0
    # The refused program lies nowhere.
    assert {path.parent for path in _files(tmp_path) - before} == {folder}
    [line] = map(json.loads, (folder / "proposal.jsonl").read_text().splitlines())
    assert line["rule"] == f"{MANUAL}/root#limit"
    copies = []
    for model in (ONE, OTHER):
        read = {"model": model, "read_at": "2027-01-04", "words": LIMIT}
        read |= {"adjusts": "none", "answers": ANSWERS}
        copies.append(tmp_path / f"{len(copies)}.jsonl")
        copies[-1].write_text(json.dumps(line | {"reading": "fixed", "reader": read}))
    assert _entries("join", limited, "--readings", *copies, "--out", joined) == 0
    listed = limited.root.joinpath(*entries.ENTRIES_FILE)
    listed.parent.mkdir(parents=True, exist_ok=True)
    listed.write_bytes(joined.read_bytes())
    assert _assembled(limited, Laws({ROOT: PLAIN})).refusals == []


@pytest.mark.parametrize("formula", ["limit + asked + open_name", "limit + case"])
def test_nothing_is_proposed_beside_another_refusal(
    limited: Program, tmp_path: Path, capsys, formula: str
) -> None:
    [_, limit] = _limited()
    out = _since(_usd("out", formula), "2018-01-01")
    limited.file("root", out, limit, page=ROOT)
    folder = tmp_path / "proposal"
    assert _entries("propose", limited, "--out", folder) == 2
    assert "the request is refused for something else: " in capsys.readouterr().err
    assert not folder.exists()


def test_only_what_the_assembler_refuses_is_proposed(
    program: Program, tmp_path: Path, capsys
) -> None:
    """A paper states one number, another rule sets the second one, the third is read."""

    program.file("table-one", _since(_usd("part", "12"), *FIRST))
    program.file("table-two", _since(_usd("part", "13"), *SECOND))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    program.file("law", _since(_usd("gap", "0"), "2018-01-01"))
    relation = {"type": "sets", "target": f"{MANUAL}/law#gap"}
    relation |= {"value": f"{MANUAL}/root#ours"}
    program.file(
        "root",
        _since(_usd("out", "limit + part + gap"), "2018-01-01"),
        _levy("limit", ("19", "1990-01-01")),
        _since(_usd("ours", "95"), "2026-10-01"),
        {"name": "says", "kind": "source_relation", "source_relation": relation},
        imports=("table-two", "law"),
        page=ROOT,
    )
    program.map(outputs=("out",), period="2027-01", until=SECOND[1])
    folder = tmp_path / "proposal"
    assert _entries("propose", program, "--out", folder) == 1
    said = f"no entry possible: {MANUAL}/law#gap: {entries.REPLACED}"
    assert said in capsys.readouterr().out
    [line] = map(json.loads, (folder / "proposal.jsonl").read_text().splitlines())
    assert line["rule"] == f"{MANUAL}/root#limit"


def test_an_entry_is_for_one_last_day(limited: Program) -> None:
    laws = Laws({ROOT: PLAIN})
    _enter(limited, laws)
    limited.map(outputs=("out",), **YEAR | {"until": "2027-09-30"})
    [refusal] = _assembled(limited, laws).refusals
    assert refusal.reason.endswith(": no entry")


def test_an_entry_covers_each_output_that_reads_the_number(limited: Program) -> None:
    laws = Laws({ROOT: PLAIN})
    _enter(limited, laws)
    more = _since(_usd("more", "limit - asked"), "2018-01-01")
    seven = _since(_usd("open", "limit + 7"), "2018-01-01")
    limited.file("root", *_limited(), more, seven, page=ROOT)
    limited.map(outputs=("out", "more", "open"), **YEAR)
    # The file is another one now, so its number is read again.
    assert {output for output, _ in _older(limited, laws)} == {"more", "open", "out"}
    _enter(limited, laws)
    [(output, says)] = _older(limited, laws)
    assert (output, says["numbers"], says["why"]) == ("open", "7 (add 2)", "no entry")


@pytest.mark.parametrize(
    ("formula", "numbers"),
    [
        ("if asked == 1: asked else: asked", ["1 (condition, asked == ?)"]),
        ("if asked > 5: asked else: 0", ["5 (condition, asked > ?)", "0 (else)"]),
        ("asked - 0", None),
    ],
)
def test_each_number_is_named_with_its_place(
    program: Program, formula: str, numbers: list | None
) -> None:
    program.file("root", _since(_usd("help", formula), "2018-01-01"))
    program.map(outputs=("help",), **YEAR)
    said = [says["numbers"].split("; ") for _, says in _older(program)]
    assert said == ([numbers] if numbers else [])
