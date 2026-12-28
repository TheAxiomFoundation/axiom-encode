"""Assembled programs on the engine that compiles the published ones.

The other tests ask the engine that checks law files. This one is older
(``axiom_artifact_rules_engine_ref``), and it forgets the first day of a rule that
has no last day. So the pages here have last days, and so has every rule that the
assembler writes.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode.program_build import Means, assemble_and_build
from axiom_encode.program_compiled import Tools
from tests.environment_assertions import Names
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.test_program_assemble import write_facts
from tests.test_program_assemble_check import COMMIT
from tests.test_program_stops import (
    FORMS,
    HELPERS,
    MANUAL,
    MONTH,
    PROGRAM_FILE,
    RELATION,
    STOP,
    Program,
    _rule,
    _usd,
    _yes,
)

pytestmark = pytest.mark.usefixtures("real_engine")
LIST = "relation.member_of_home"


def _until_december(rule: dict) -> dict:
    days = {"effective_from": "2026-01-01", "effective_to": "2026-12-31"}
    versions = [days | version for version in rule.get("versions", ())]
    return rule | {"versions": versions} if versions else rule


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    return Program(tmp_path)


def _assemble(program: Program, composer: Path, engine: Path):
    slot_map = pa.load_slot_map(program.slots)
    inputs = pa._load_inputs(program.root, slot_map)
    means = Means(Tools(composer, engine))
    return assemble_and_build(program.root, slot_map, inputs, means)


@pytest.fixture
def ask(program, tmp_path: Path, real_program_tools, real_assembled_composer):
    """Build the program, then ask it: (output, facts about people, lists of people)."""

    engine, composer = real_program_tools.program_engine, real_assembled_composer
    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"

    def run(*command, text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(part) for part in command],
            input=text,
            capture_output=True,
            text=True,
            check=False,
            cwd=tmp_path,
            env=Names({**os.environ, "AXIOM_RULESPEC_REPO_ROOTS": str(program.root)}),
            timeout=HANG_TIMEOUT_SECONDS,
        )

    def answer(output: str, facts: dict, lists: dict, next_door: dict | None = None):
        if not artifact.exists():
            assembly = _assemble(program, composer, engine)
            assert assembly.refusals == []
            file = program.root / PROGRAM_FILE
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(assembly.text)
            root = ("--rulespec-root", program.root)
            made = run(composer, file, "-o", composed, *root)
            assert made.returncode == 0, made.stderr
            options = ("--program", composed, "--output", artifact)
            made = run(engine, "compile", *options)
            assert made.returncode == 0, made.stderr
        inputs = [
            {
                "name": f"{MANUAL}/{name}",
                "entity": "Person",
                "entity_id": who,
                "interval": MONTH,
                "value": {
                    "kind": "bool" if isinstance(value, bool) else "decimal",
                    "value": value,
                },
            }
            for name, values in facts.items()
            for who, value in values.items()
        ]
        relations = [
            {
                "name": f"{MANUAL}/{file}#{LIST}",
                "tuple": [who, home],
                "interval": MONTH,
            }
            for home, given in (("home", lists), ("next door", next_door or {}))
            for file, people in given.items()
            for who in people
        ]
        query = {
            "entity_id": "home",
            "period": {"period_kind": "month", **MONTH},
            "outputs": [f"answer_{output}"],
        }
        dataset = {"inputs": inputs, "relations": relations}
        text = json.dumps({"mode": "explain", "dataset": dataset, "queries": [query]})
        ran = run(engine, "run-compiled", "--artifact", artifact, text=text)
        if ran.returncode:
            return f"stopped: {ran.stderr}"
        [result] = json.loads(ran.stdout)["results"]
        [value] = result["outputs"].values()
        return str(value.get("outcome") or value["value"]["value"])

    return answer


def _seven_outputs(program: Program) -> None:
    program.file("root", *map(_until_december, [*HELPERS, *FORMS.values()]))
    program.map(outputs=tuple(FORMS))


def test_each_output_stops_for_nobody_and_answers_for_somebody(program, ask) -> None:
    _seven_outputs(program)
    ann = {"root#input.adult": {"ann": True}, "root#input.counted_pay": {"ann": "300"}}
    for name in FORMS:
        assert STOP in ask(name, {}, {}), name
    assert {name: ask(name, ann, {"root": ("ann",)}) for name in FORMS} == {
        "none_barred": "not_holds",
        "all_adult": "holds",
        "poor": "holds",
        "help": "700",
        "nobody_grown": "not_holds",
        "not_one": "not_holds",
        "size": "1",
    }


def test_a_composer_that_drops_last_days_writes_no_program(
    program: Program, real_program_tools
) -> None:
    # The pin ``axiom_compose_ref`` of rulespec-us, for programs that are not
    # assembled. Once it keeps the last days too, this test has nothing to ask.
    _seven_outputs(program)
    tools = real_program_tools.composer, real_program_tools.program_engine
    [refusal] = _assemble(program, *tools).refusals
    assert refusal.op == pa.NOT_BUILT
    assert (
        "is_stated" in refusal.reason and "as the assembler wrote it" in refusal.reason
    )


def test_an_import_that_isnt_there_gives_no_program(
    program: Program, real_program_tools, real_assembled_composer
) -> None:
    out = _until_december(_yes("out", "lives_here"))
    program.file("root", out, imports=("gone",))
    program.map()
    tools = real_assembled_composer, real_program_tools.program_engine
    own, refusal = _assemble(program, *tools).refusals
    assert (own.op, own.slot) == ("form", f"{MANUAL}/gone")
    assert refusal.op == pa.NOT_BUILT
    assert "gone" in refusal.reason


def test_last_years_amount_is_refused_by_its_page(
    program: Program, real_program_tools, real_assembled_composer
) -> None:
    """The real two build the program, and what they built says what an output reads."""

    old = {"effective_from": "2025-01-01", "effective_to": "2026-12-31"}
    old |= {"formula": "2200"}
    part = _rule("part", None, "Money", "0", kind="parameter", unit="USD")
    program.file(
        "root",
        _until_december(_yes("lives", "1 == 1")),
        _until_december(_usd("help", "if 1 == 1: part else: asked")),
        part | {"versions": [old]},
    )
    program.map(outputs=("lives", "help"))
    engine = real_program_tools.program_engine
    [refusal] = _assemble(program, real_assembled_composer, engine).refusals
    assert (refusal.op, refusal.slot) == ("amount", "help")
    assert refusal.reason == (
        f"reads 2200 (the whole value) of {MANUAL}/root#part until 2026-12-31, a number "
        "since 2025-01-01: no entry"
    )


@pytest.fixture
def sizes(program: Program, ask):
    """One file says who takes part; the other adds up the pay on a list of its own."""

    part = _yes("takes_part", "not barred", entity="Person")
    size = _rule(
        "size", "Household", "Integer", "count_where(member_of_home, takes_part)"
    )
    counted = _usd("counted", "if takes_part: pay else: 0", entity="Person")
    out = _usd("out", "sum(member_of_home.counted)")
    program.file("part", RELATION, *map(_until_december, (part, size)))
    own = map(_until_december, (counted, out))
    program.file("root", RELATION, *own, imports=("part#takes_part",))
    program.map(outputs=("out", "size"))
    facts = {"barred": ("Person", "yes or no"), "pay": ("Person", "amount")}
    write_facts(program.root, facts, program.lists())
    given = {
        "part#input.barred": {"ann": False, "bo": True, "cy": False},
        "root#input.pay": {"ann": "100", "bo": "20", "cy": "3"},
    }

    def answer(part: str, root: str, next_door: tuple[str, str] = ("", "")) -> str:
        lists = {"part": tuple(part.split()), "root": tuple(root.split())}
        others = dict(zip(lists, map(str.split, next_door), strict=True))
        return ask("out", given, lists, others)

    return answer


def test_a_person_is_the_same_on_the_lists_of_two_files(sizes) -> None:
    # Everybody but bo: 100 + 3.
    for order in ("ann bo cy", "cy bo ann", "bo cy ann"):
        assert sizes("ann bo cy", order) == "103"
        # Dan and eve live next door, and their home has another run.
        assert sizes("ann bo cy", order, ("dan eve", "eve dan")) == "103"


def test_two_lists_have_to_hold_the_same_people(sizes) -> None:
    same = "state_the_same_people_in_every_relation_of_member_of_home"
    for part, root in (("ann bo", "ann bo cy"), ("ann bo", "ann cy"), ("ann", "bo")):
        assert same in sizes(part, root)
        assert same in sizes(root, part)
        # What the lists of another home say doesn't count.
        assert same in sizes(part, root, ("dan", "dan"))
    assert sizes("ann bo", "").startswith("stopped: ")
    assert sizes("", "ann bo").startswith("stopped: ")


def test_a_person_of_two_homes_stops_the_run(sizes) -> None:
    # Each of the two relations counts, also if the other one has nobody twice.
    alone = (
        "this_program_answers_one_household_in_each_run"
        "_so_ask_the_other_one_in_member_of_home_by_itself_with_its_own_answers"
    )
    for next_door in (("bo", "bo"), ("bo dan", "dan"), ("", "cy")):
        assert alone in sizes("ann bo cy", "ann bo cy", next_door)


def test_a_persons_rule_never_sees_two_homes(program: Program, ask) -> None:
    """Its amount depends on how many homes the engine knows, so on what else is asked."""

    shared = _usd("shared", "pay / len(member_of_home)", entity="Person")
    around = _usd("around", "sum(member_of_home.shared)")
    rules = map(_until_december, (shared, around))
    program.file("root", RELATION, *rules)
    program.map(outputs=("around",))
    given = {"root#input.pay": {"ann": "100", "bo": "20", "cy": "3"}}
    here, there = {"root": ("ann", "bo")}, {"root": ("cy",)}
    assert ask("around", given, here) == "120"
    assert ask("around", given, here, there) == "120"
    assert "one_household_in_each_run" in ask("around", given, here, {"root": ("bo",)})


#: Ways of writing that the two read differently: the rules, and what is refused.
_CAP = _rule("cap", None, "Money", "5", kind="parameter", unit="USD")
_OLD = {"effective_from": "2025-01-01", "effective_to": "2025-12-31", "formula": "7"}
_BOTH = {"versions": [_OLD, {"effective_from": "2026-01-01", "values": {1: 5}}]}
WAYS = {
    "a word that is no name for the assembler": (
        [_usd("out", "asked + case")],
        "reads nothing for the assembler, and case (asked) for the engine",
    ),
    "a word for nothing": (
        [_usd("out", "if asked > 0: None else: 1")],
        "reads nothing for the assembler, and None (asked) for the engine",
    ),
    "a path": (
        [_usd("out", "if 1 > 0: asked/cap else: 0"), _CAP],
        "reads asked (asked), cap (a rule) for the assembler, and asked/cap (asked) for "
        "the engine",
    ),
    "a pattern with a text after it": (
        [_usd("out", 'match asked:\n  late """note""" => 4\n  _ => 2')],
        "reads nothing for the assembler, and late (asked) for the engine",
    ),
    "a parameter as a member's field": (
        [RELATION, _usd("out", "sum(member_of_home.cap)"), _CAP],
        "reads cap (a rule of each member_of_home) for the assembler, and cap (asked of "
        "each member_of_home) for the engine",
    ),
    "a formula and a table": (
        [_usd("out", "asked + cap[1]"), {**_CAP, "indexed_by": "size", **_BOTH}],
        "its versions are 2025-01-01 to 2025-12-31; 2026-01-01 to no last day for the "
        "assembler, and 2026-01-01 to no last day for the engine",
    ),
}


@pytest.mark.parametrize("way", WAYS)
def test_what_the_engine_reads_in_another_way_is_refused(
    program: Program, real_program_tools, real_assembled_composer, way: str
) -> None:
    rules, why = WAYS[way]
    program.file("root", *rules)
    program.map()
    engine = real_program_tools.program_engine
    refused = _assemble(program, real_assembled_composer, engine).refusals
    [said] = [one.reason for one in refused if one.op == "reading"]
    assert said.endswith(why)


def test_an_open_version_is_read_alike(
    program: Program, real_program_tools, real_assembled_composer
) -> None:
    """This engine drops the first day of each of these, but not that of ``cap``."""

    double = _rule("double", None, "Money", "cap * 2", kind="parameter", unit="USD")
    grown = _yes("grown", "adult", entity="Person")
    pay = _usd("pay", "sum(member_of_home.counted_pay)")
    out = _usd("out", "if count_where(member_of_home, grown) > 0: double else: pay")
    program.file("root", RELATION, _CAP, double, grown, pay, out)
    program.map()
    engine = real_program_tools.program_engine
    refused = _assemble(program, real_assembled_composer, engine).refusals
    assert [one for one in refused if one.op in ("reading", pa.NOT_BUILT)] == []
