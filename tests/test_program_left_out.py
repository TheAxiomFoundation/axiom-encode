"""Outputs that a program leaves out, and the days that it answers for.

Made-up files, laws and models' answers. A program for 2027 must not give last
year's amount, neither in 2027 nor in a month after it.
"""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_entries as entries
from axiom_encode import program_left_out
from axiom_encode.program_amounts import numbers_reached, versions_missing
from axiom_encode.program_compiled import CompileError
from axiom_encode.program_compiled import Program as Compiled
from axiom_encode.program_left_out import Means, assemble_what_stays
from axiom_encode.program_year_join import stage_joined_checkout
from tests import program_stand_in
from tests.process_limits import HANG_TIMEOUT_SECONDS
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
    PROGRAM_FILE,
    STATE,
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


def _left(program: Program) -> dict[str, list[str]]:
    left = program.assemble().report["left_out"]
    return {name: [item["rule"] for item in items] for name, items in left.items()}


def _entries(result: pa.Assembly) -> dict[str, dict]:
    return {entry["name"]: entry for entry in result.spec["transformations"]}


# --- which outputs are left out ----------------------------------------------------


def test_the_output_that_reads_an_older_amount_is_left_out(program: Program) -> None:
    result = program.assemble()
    assert result.refusals == []
    assert result.spec["outputs"] == ["answer_lives"]
    assert list(_entries(result)) == ["answer_lives"]
    [amount] = result.report["left_out"]["help"]
    assert amount == {
        "rule": f"{MANUAL}/root#part",
        "numbers": ["2200 (the whole value)"],
        "begins": "2018-01-01",
        "why": "no entry",
    }
    assert result.report["outputs"] == ["lives"]
    head = result.text.decode().partition("\nprogram:")[0]
    assert (
        "# Left out: help, because of\n"
        f"# - 2200 (the whole value) since 2018-01-01 in {MANUAL}/root#part: no entry"
    ) in head


def test_every_output_that_reads_the_amount_is_left_out(program: Program) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _since(_usd("more", "asked - part"), "2018-01-01"),
        _levy("part", ("2200", "2018-01-01")),
    )
    program.map(outputs=("lives", "help", "more"), **YEAR)
    assert _left(program) == dict.fromkeys(("help", "more"), [f"{MANUAL}/root#part"])


def test_an_amount_of_the_year_leaves_nothing_out(program: Program) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _levy("part", ("2200", "2018-01-01"), ("2300", "2027-01-01")),
    )
    assert _left(program) == {}
    assert program.assemble().spec["outputs"] == ["answer_lives", "answer_help"]


def test_a_program_without_any_output_is_refused(program: Program) -> None:
    program.map(outputs=("help",), **YEAR)
    assert program.reasons() == [
        f"amount help: 2200 (the whole value) since 2018-01-01 in {MANUAL}/root#part: "
        "no entry"
    ]


def test_a_rule_that_has_ended_takes_only_its_own_outputs(program: Program) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _since(_usd("part", "asked"), "2018-01-01", "2026-12-31"),
        _since(_usd("half", "ends + asked"), "2018-01-01"),
        _since(_usd("ends", "asked"), "2018-01-01", "2027-06-30"),
    )
    program.map(outputs=("lives", "help", "half"), **YEAR)
    result = program.assemble()
    assert result.refusals == []
    assert result.report["outputs"] == ["lives", "half"]
    [reason] = result.report["left_out"]["help"]
    assert (reason["rule"], reason["why"]) == (
        f"{MANUAL}/root#part",
        "has no version on 2027-01-01",
    )
    head = f"# - {MANUAL}/root#part has no version on 2027-01-01\n"
    assert head in result.text.decode()
    # In July the engine stops, and the report says so.
    assert result.report["notes"] == [
        f"answer_half has no answer from 2027-07-01 on: {MANUAL}/root#ends has no "
        "version"
    ]
    program.map(outputs=("help",), **YEAR)
    assert program.reasons() == [
        f"rule part: {MANUAL}/root#part ended on 2026-12-31, and the program begins on "
        "2027-01-01",
        f"amount help: {MANUAL}/root#part has no version on 2027-01-01",
    ]


def test_nobody_misses_what_only_a_left_out_output_needs(program: Program) -> None:
    # The file behind ``help`` isn't signed, and it asks for something unlisted.
    program.file("root", _since(_yes("lives", "lives_here"), "2018-01-01"))
    amount = _levy("part", ("2200", "2018-01-01"))
    program.file("help", _since(_usd("help", "part + unlisted"), "2018-01-01"), amount)
    write = {"roots": ("root", "help"), "outputs": ("lives", "help"), **YEAR}
    program.map(**write)
    assert program.assemble().refusals == []
    assert set(_left(program)) == {"help"}


def test_a_check_says_what_is_left_out(program: Program, capsys) -> None:
    assert program.check() == []
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    assert pa.run_programs(["assemble", *TOOLS, *options, "--dry-run"]) == 0
    said = capsys.readouterr().out
    assert "LEFT OUT help: 2200 (the whole value) since 2018-01-01 in" in said
    assert "it answers from 2027-01-01 to 2027-12-31" in said
    # A hand can't bring it back.
    path = program.root / PROGRAM_FILE
    path.write_text(path.read_text().replace("# Left out: help", "# In it: help"))
    assert program.checked() != []


@pytest.mark.parametrize(
    ("versions", "left"),
    [
        # After an override the old amount is back.
        ([("2200", "2018-01-01"), ("2450", "2027-03-01", "2027-03-31")], True),
        # It began before the year, also where this year's amount follows.
        ([("2200", "2026-07-01", "2027-06-30"), ("2300", "2027-07-01")], True),
        ([("2200", "2025-01-01", "2028-12-31")], True),
        ([("2200", "2018-01-01", "2026-12-31"), ("2300", "2027-01-01")], False),
        ([("0", "2018-01-01")], True),
    ],
)
def test_each_version_of_the_year_counts(program: Program, versions, left) -> None:
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _levy("part", *versions),
    )
    assert _left(program) == ({"help": [f"{MANUAL}/root#part"]} if left else {})


def test_a_declared_year_ends_with_its_paper(program: Program) -> None:
    program.file("table-one", _since(_usd("part", "12"), *FIRST))
    program.file("table-two", _since(_usd("part", "13"), SECOND[0]))
    out = _since(_usd("help", "part + asked"), "2018-01-01")
    lives = _since(_yes("lives", "lives_here"), "2018-01-01")
    program.file("root", out, lives, imports=("table-one",))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    outputs = {"outputs": ("lives", "help")}
    # Two papers cover this program, each for its own part.
    program.map(period="2026-01", until="2026-12-31", **outputs)
    assert _left(program) == {}
    # The paper of the last year names no last day, and nobody has declared another.
    program.map(period="2027-01", until="2027-12-31", **outputs)
    assert _left(program) == {"help": [f"{MANUAL}/table-one#part"]}
    program.map(period="2027-01", until=SECOND[1], **outputs)
    assert _left(program) == {}


def test_a_paper_does_not_cover_what_began_before_its_year(program: Program) -> None:
    program.file("table-one", _since(_usd("other", "12"), *FIRST))
    program.file("table-two", _since(_usd("part", "13"), "2020-01-01", SECOND[1]))
    out = _since(_usd("help", "part + asked"), "2018-01-01")
    lives = _since(_yes("lives", "lives_here"), "2018-01-01")
    program.file("root", out, lives, imports=("table-two",))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    program.map(outputs=("lives", "help"), period="2027-01", until=SECOND[1])
    assert _left(program) == {"help": [f"{MANUAL}/table-two#part"]}


def test_a_number_that_another_rule_sets_has_no_paper(program: Program) -> None:
    # It stands under the address of the paper, and the paper doesn't state it.
    program.file("table-one", _since(_usd("part", "12"), *FIRST))
    program.file("table-two", _since(_usd("part", "13"), *SECOND), page=ROOT)
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    relation = {"type": "sets", "target": f"{MANUAL}/table-two#part"}
    relation |= {"value": f"{MANUAL}/root#ours"}
    program.file(
        "root",
        _since(_yes("lives", "lives_here"), "2018-01-01"),
        _since(_usd("help", "part + asked"), "2018-01-01"),
        _since(_usd("ours", "95"), "2026-10-01"),
        {"name": "more", "kind": "source_relation", "source_relation": relation},
        imports=("table-two",),
    )
    program.map(outputs=("lives", "help"), **YEAR | {"until": SECOND[1]})
    [reason] = program.assemble().report["left_out"]["help"]
    assert reason["rule"] == f"{MANUAL}/table-two#part"
    assert reason["why"].startswith("another rule sets it")
    # And no entry can cover it, because its address says nothing about its law.
    laws = Laws({ROOT: PLAIN})
    _enter(program, laws, "answer_help")
    assert len(entries.load_entries(program.root)) == 1
    [reason] = _assembled(program, laws).report["left_out"]["help"]
    assert reason["why"].startswith("another rule sets it")
    # From its first day on it isn't older.
    program.map(outputs=("lives", "help"), period="2026-10", until=SECOND[1])
    assert _left(program) == {}


def test_a_manual_beside_this_years_paper(program: Program) -> None:
    # The paper is this year's, and the manual still prints last year's amount.
    program.file("table-two", _since(_usd("paper", "2300"), *SECOND))
    program.file("table-one", _since(_usd("paper", "2200"), *FIRST))
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    program.file(
        "root",
        _since(_usd("fresh", "paper + asked"), "2018-01-01"),
        _since(_usd("stale", "part + asked"), "2018-01-01"),
        _levy("part", ("2200", "2025-10-01")),
        imports=("table-two",),
    )
    program.map(outputs=("fresh", "stale"), period="2026-10", until=SECOND[1])
    assert _left(program) == {"stale": [f"{MANUAL}/root#part"]}
    # An amount of the manual isn't the paper's, also if it began in the paper's year.
    rules = yaml.safe_load((program.root / STATE / "root.yaml").read_text())["rules"]
    rules[-1] = _levy("part", ("2300", "2026-11-01"))
    program.file("root", *rules, imports=("table-two",))
    program.map(outputs=("fresh", "stale"), period="2027-01", until=SECOND[1])
    assert _left(program) == {"stale": [f"{MANUAL}/root#part"]}


# --- entries -----------------------------------------------------------------------


def _assembled(program: Program, laws: Laws | None) -> pa.Assembly:
    slot_map = pa.load_slot_map(program.slots)
    inputs = pa._load_inputs(program.root, slot_map)
    listed = entries.load_entries(program.root)
    means = Means(MEANS.tools, listed, **({"law": laws} if laws is not None else {}))
    return assemble_what_stays(program.root, slot_map, inputs, means)


def _enter(program: Program, laws: Laws, output: str = "answer_out") -> None:
    """An entry for each older number of the program that ``output`` reads."""

    path = program.root.parent / "program.yaml"
    path.write_bytes(pa.assemble(*_inputs(program)).text)
    built, spec = stand_in(program.root, path), yaml.safe_load(path.read_bytes())
    until = pa.load_slot_map(program.slots).until
    asked = entries.Asked(built, spec["program"], str(spec["period"]), until)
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
    result = _assembled(limited, laws)
    assert (result.refusals, result.report["left_out"]) == ([], {})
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


def test_an_entry_is_for_one_last_day(limited: Program) -> None:
    laws = Laws({ROOT: PLAIN})
    _enter(limited, laws)
    limited.map(outputs=("out",), **YEAR | {"until": "2027-09-30"})
    [refusal] = _assembled(limited, laws).refusals
    assert refusal.reason.endswith(": no entry")


def test_an_answer_that_has_ended_lacks_nothing(limited: Program) -> None:
    path = limited.root.parent / "program.yaml"
    path.write_bytes(pa.assemble(*_inputs(limited)).text)
    built = stand_in(limited.root, path)
    [answer] = built.versions(("derived", "answer_out"))
    asked = [["answer_out"], "2027-01-01", YEAR["until"]]
    assert (answer.ends, versions_missing(built, *asked)) == ("2027-12-01", [])
    asked[1] = "2027-12-02"
    assert versions_missing(built, *asked) == [
        ("answer_out", "2027-12-02", "answer_out")
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"source": "a page"},
        {"id": f"{MANUAL}/root#answer_out"},
        {"name": "out_of_a_page"},
    ],
)
def test_nothing_else_may_end_with_the_year(
    limited: Program, monkeypatch, change
) -> None:
    def another(compiled: dict) -> Compiled:
        [answer] = [
            rule
            for rule in compiled["program"]["derived"]
            if rule["name"] == "answer_out"
        ]
        answer.update(change)
        return Compiled(compiled)

    path = limited.root.parent / "program.yaml"
    path.write_bytes(pa.assemble(*_inputs(limited)).text)
    monkeypatch.setattr(program_stand_in, "Program", another)
    name = change.get("name", "answer_out")
    rule = change.get("id", name)
    missing = versions_missing(
        stand_in(limited.root, path), [name], "2027-01-01", YEAR["until"]
    )
    assert missing == [(name, "2027-12-02", rule)]


def test_an_entry_covers_each_output_that_reads_the_number(limited: Program) -> None:
    laws = Laws({ROOT: PLAIN})
    _enter(limited, laws)
    more = _since(_usd("more", "limit - asked"), "2018-01-01")
    seven = _since(_usd("open", "limit + 7"), "2018-01-01")
    limited.file("root", *_limited(), more, seven, page=ROOT)
    limited.map(outputs=("out", "more", "open"), **YEAR)
    # The file is another one now, so its number is read again.
    refused = [refusal.slot for refusal in _assembled(limited, laws).refusals]
    assert refused == ["more", "open", "out"]
    _enter(limited, laws)
    result = _assembled(limited, laws)
    assert (result.refusals, result.report["outputs"]) == ([], ["out", "more"])
    [reason] = result.report["left_out"]["open"]
    assert (reason["numbers"], reason["why"]) == (["7 (add 2)"], "no entry")


@pytest.mark.parametrize(
    ("formula", "numbers"),
    [
        ("if status == 1: asked else: other", ["1 (condition, status == ?)"]),
        ("if asked > 5: asked else: 0", ["5 (condition, asked > ?)", "0 (else)"]),
        ("asked - 0", None),
    ],
)
def test_the_head_names_each_number_with_its_place(
    program: Program, formula: str, numbers: list | None
) -> None:
    root = _since(_yes("lives", "lives_here"), "2018-01-01")
    program.file("root", root, _since(_usd("help", formula), "2018-01-01"))
    left = program.assemble().report["left_out"]
    assert [item["numbers"] for item in left.get("help", [])] == (
        [numbers] if numbers else []
    )


@pytest.mark.parametrize("missing", ["composer", "engine"])
def test_without_a_tool_nothing_is_assembled(
    program: Program, tmp_path: Path, capsys, missing: str
) -> None:
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    tools = [*TOOLS, f"--{missing}", str(tmp_path / "none")]
    for command in ("--dry-run", "--check"):
        assert pa.run_programs(["assemble", *options, *tools, command]) == 2
        assert f"the {missing} is missing" in capsys.readouterr().err


def test_a_program_that_cannot_be_built_is_refused(
    program: Program, monkeypatch
) -> None:
    def broken(*_):
        raise CompileError("the engine refuses the program: a reason")

    monkeypatch.setattr(program_left_out, "compile_program", broken)
    with pytest.raises(CompileError, match="a reason"):
        program.assemble()
    assert ["a reason" in why for why in program.checked()] == [True]


# --- the days ----------------------------------------------------------------------


def test_the_last_day_needs_no_quotes(program: Program) -> None:
    program.map(period="2027-01", until=date(2027, 12, 31))
    assert "until: 2027-12-31\n" in program.slots.read_text()
    assert pa.load_slot_map(program.slots).until == "2027-12-31"


@pytest.mark.parametrize(
    ("until", "why"),
    [
        (None, "until must be a non-empty string"),
        ("2026-12-31", "is no day after 2027-01-01"),
        ("2027-02-30", "is no day after"),
        ("2027-12", "is no day after"),
        ("9999-12-31", "is no day after"),
        ("2028-01-01", "is more than a year after 2027-01-01"),
    ],
)
def test_a_request_names_its_last_day(program: Program, until, why) -> None:
    program.map(period="2027-01", until=until)
    with pytest.raises(pa.AssembleError, match=why):
        pa.load_slot_map(program.slots)


def test_a_request_without_a_last_day_is_refused(program: Program) -> None:
    data = yaml.safe_load(program.slots.read_text())
    del data["until"]
    program.slots.write_text(yaml.safe_dump(data))
    with pytest.raises(pa.AssembleError, match="until must be"):
        pa.load_slot_map(program.slots)


@pytest.mark.parametrize(
    ("period", "until", "last"),
    [
        ("Month", "2027-09-30", "2027-09-01"),
        ("Month", "2027-09-15", "2027-08-16"),
        ("Month", "2027-03-30", "2027-02-28"),
        ("Year", "2027-12-31", "2027-01-01"),
        ("Year", "2027-09-30", "2026-10-01"),
        ("Year", "2028-02-28", "2027-02-28"),
        ("Day", "2027-09-30", "2027-09-30"),
        (None, "2027-09-30", "2027-09-30"),
    ],
)
def test_the_last_day_on_which_a_period_can_begin(period, until, last) -> None:
    assert pa._last_start(period, until) == last


def test_answers_have_the_programs_days(program: Program) -> None:
    yearly = {**_since(_usd("tax", "asked"), "2018-01-01"), "period": "Year"}
    program.file("root", _since(_yes("lives", "lives_here"), "2018-01-01"))
    program.file("tax", yearly)
    write = {"roots": ("root", "tax"), "outputs": ("lives",)}
    program.map(**write, **YEAR)
    result = program.assemble()
    entry = _entries(result)["answer_lives"]
    days = entry["effective_from"], entry["effective_to"]
    assert days == ("2027-01-01", "2027-12-01")
    assert (result.report["from"], result.report["until"]) == (
        YEAR["period"] + "-01",
    ) + (YEAR["until"],)
    program.map(roots=("tax",), outputs=("tax",), **YEAR)
    entry = _entries(program.assemble())["answer_tax"]
    assert (entry["effective_from"], entry["effective_to"]) == ("2027-01-01",) * 2
    # A year doesn't fit into nine months.
    program.map(roots=("tax",), outputs=("tax",), period="2027-01", until="2027-09-30")
    assert program.reasons() == [
        "output tax: is for a whole year, and there is none from 2027-01-01 to "
        "2027-09-30"
    ]


def test_one_file_isnt_written_twice(program: Program, tmp_path: Path, capsys) -> None:
    out = str(tmp_path / "out")
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--dry-run", "--emit", out, "--json", out]
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 2
    assert "name one file" in capsys.readouterr().err
    assert not Path(out).exists()


# --- the engine --------------------------------------------------------------------


@pytest.fixture
def ask(program: Program, tmp_path: Path, real_engine, real_composer):
    """Build the program as the build does it, then ask it for one month."""

    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"

    def run(*command, text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(part) for part in command],
            input=text,
            capture_output=True,
            text=True,
            check=False,
            timeout=HANG_TIMEOUT_SECONDS,
        )

    def answer(output: str, start: str, end: str) -> str:
        if not artifact.exists():
            assert program.check() == []
            staged = stage_joined_checkout(
                program.root, program.root / PROGRAM_FILE, tmp_path
            )
            root = ("--rulespec-root", staged.root)
            made = run(real_composer, staged.spec, "-o", composed, *root)
            assert made.returncode == 0, made.stderr
            options = ("--program", composed, *root, "--output", artifact)
            made = run(real_engine.binary, "compile-composed", *options)
            assert made.returncode == 0, made.stderr
        name = f"answer_{output}"
        query = {
            "entity_id": "home",
            "period": {"period_kind": "month", "start": start, "end": end},
            "outputs": [name],
        }
        request = {"mode": "explain", "dataset": {"inputs": [], "relations": []}}
        text = json.dumps({**request, "queries": [query]})
        ran = run(real_engine.binary, "run-compiled", "--artifact", artifact, text=text)
        if ran.returncode:
            return f"stopped: {ran.stderr}"
        [found] = json.loads(ran.stdout)["results"]
        [value] = found["outputs"].values()
        return str(value["value"]["value"])

    answer.composed = composed
    return answer


def test_the_engine_answers_for_the_programs_days_only(program: Program, ask) -> None:
    """Three years of one table, an output that switches, and one that stands alone."""

    third = ("2027-10-01", "2028-09-30")
    for name, amount, days in (
        ("one", "12", FIRST),
        ("two", "13", SECOND),
        ("three", "14", third),
    ):
        program.file(f"table-{name}", _since(_usd("part", amount), *days))
    years = zip((FIRST, SECOND, third), ("one", "two", "three"), strict=True)
    _declare(program.root, *((days, [f"table-{name}"]) for days, name in years))
    switches = _rule("switches", "Household", "Money", "part", unit="USD")
    switches["versions"] = [
        {"effective_from": "2018-01-01", "formula": "part"},
        {"effective_from": "2027-03-01", "effective_to": "2027-03-31", "formula": "77"},
    ]
    program.file(
        "root",
        switches,
        _since(_usd("alone", "yearly"), "2018-01-01"),
        _levy("yearly", ("5", "2026-10-01")),
        imports=("table-one",),
    )
    program.map(outputs=("switches", "alone"), period="2026-10", until=SECOND[1])
    asked = {
        ("switches", "2026-10-01", "2026-10-31"): "13",
        ("switches", "2027-03-01", "2027-03-31"): "77",
        ("switches", "2027-04-01", "2027-04-30"): "13",
        ("switches", "2027-09-01", "2027-09-30"): "13",
        ("alone", "2027-09-01", "2027-09-30"): "5",
    }
    for (output, *month), amount in asked.items():
        assert ask(output, *month) == amount
    assert ask("switches", "2026-09-01", "2026-09-30").startswith("stopped: ")
    composed = yaml.safe_load(ask.composed.read_text())
    [rule] = [r for r in composed["rules"] if r["name"] == "answer_alone"]
    if "effective_to" not in rule["versions"][0]:
        pytest.skip("this axiom-compose drops the last day of an entry")
    for output in ("switches", "alone"):
        assert ask(output, "2027-10-01", "2027-10-31").startswith("stopped: ")
