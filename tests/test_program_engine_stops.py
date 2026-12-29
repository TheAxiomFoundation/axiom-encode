"""Assembled programs on the engine that compiles the published ones.

The other tests ask the engine that checks law files. This one is older
(``axiom_artifact_rules_engine_ref``), and it forgets the first day of a rule that
has no last day. So the pages here have last days, and so has every rule that the
assembler writes.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_build import Means, assemble_and_build, assembled
from axiom_encode.program_compiled import CompileError, Tools, compile_program
from tests.environment_assertions import Names
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.program_stand_in import with_filters  # noqa: F401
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


HOME = f"{MANUAL}/root#{LIST}"


def _filter(name: str, formula: str) -> dict:
    body = {"arity": 2, "source_relation": HOME}
    body |= {"slot_entities": ["Person", "Household"]}
    versions = [{"effective_from": "2026-01-01", "formula": formula}]
    kind = {"kind": "derived_relation", "derived_relation": body}
    return {"name": name, **kind, "versions": versions}


#: Ways of writing that the two read differently: the rules, and what is refused.
_CAP = _rule("cap", None, "Money", "5", kind="parameter", unit="USD")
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
        f"reads cap (a rule of each {HOME}) for the assembler, and cap (asked of each "
        f"{HOME}) for the engine",
    ),
    "a word that is no name, in a filter": (
        [_usd("out", "asked"), RELATION, _filter("grown", "case")],
        "its formula reads nothing for the assembler, and case (asked) for the engine",
    ),
    "a list from its members' side": (
        [
            RELATION,
            _usd("out", "sum(member_of_home.share)"),
            _usd("share", "sum(member_of_home.asked)", entity="Person"),
        ],
        "it's about a Person, and the engine looks for that among the Household entries "
        f"of {HOME}",
    ),
    "a list that only a formula names": (
        [_usd("out", "match len(cap):\n  _ => cap"), _CAP],
        "the engine has it among its relations, and no file states it",
    ),
}


@pytest.mark.usefixtures("with_filters")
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


KIN = f"{MANUAL}/kin#relation.kin"


@pytest.mark.parametrize(
    ("formula", "ends"),
    [
        ("sum(kin.kin_pay)", None),
        (
            "sum(kin.counted_pay)",
            f"reads counted_pay (asked of each {KIN}), {KIN} (a relation) for the "
            "assembler, and counted_pay (asked of each kin), kin (a relation) for the "
            "engine",
        ),
        (
            "len(kin) + sum(kin.kin_pay)",
            "reads nothing for the assembler, and kin (a relation) for the engine",
        ),
    ],
)
def test_a_list_of_an_imported_file_has_to_be_the_one_that_is_counted(
    program: Program,
    real_program_tools,
    real_assembled_composer,
    formula: str,
    ends: str | None,
) -> None:
    kin_pay = _usd("kin_pay", "pay", entity="Person")
    program.file("kin", {**RELATION, "name": "kin"}, kin_pay)
    adds = _usd("adds", formula)
    program.file("root", _usd("out", "asked"), adds, imports=("kin#kin",))
    program.map()
    engine = real_program_tools.program_engine
    refused = _assemble(program, real_assembled_composer, engine).refusals
    said = [one.reason for one in refused if one.op == "reading"]
    if ends is None:
        assert refused == []
        return
    assert said == [
        f"its version of 2026-01-01 {ends}",
        "the engine has it among its relations, and no file states it",
    ]


@pytest.mark.usefixtures("with_filters")
def test_what_a_table_is_indexed_by_can_be_answered(program: Program, ask) -> None:
    """Only the filter reads the fact. The engine takes an answer because of the table."""

    table = {"name": "limits", "kind": "parameter", "indexed_by": "adult"}
    table["versions"] = [{"effective_from": "2026-01-01", "values": {1: 5, 2: 7}}]
    count = _until_december(_usd("out", "len(grown) * 10"))
    program.file("root", RELATION, table, _filter("grown", "adult"), count)
    program.map()
    write_facts(program.root, {"adult": ("Person", "yes or no")}, program.lists())
    given = {"root#input.adult": {"ann": True, "bo": False, "cy": True}}
    assert ask("out", given, {"root": ("ann", "bo", "cy")}) == "20"


class _Plain(yaml.SafeDumper):
    def ignore_aliases(self, data: object) -> bool:
        return True


ALIASED = """
format: rulespec/v1
module: {source_verification: {corpus_citation_path: us-xx/manual/root}}
rules:
- {name: cap, kind: parameter, dtype: &money Money, unit: &usd USD,
   versions: [{effective_from: &day '2026-01-01', formula: &five 5}]}
- {name: rates, kind: parameter, dtype: *money, unit: *usd, indexed_by: size,
   versions: [{effective_from: *day, values: &table
     {1: 5, 2: 7., 3: .5, 4: -1.50, 5: -0, 6: 123456789.012345}}]}
- {name: more, kind: parameter, dtype: *money, unit: *usd, indexed_by: size,
   versions: [{effective_from: *day, values: *table}]}
- {name: again, kind: parameter, dtype: *money, unit: *usd,
   versions: [{effective_from: *day, formula: *five}]}
- {name: out, kind: derived, entity: Household, dtype: *money, period: Month,
   unit: *usd, versions: [{effective_from: *day, effective_to: '2026-12-31',
   formula: "again + more[2]"}]}
"""


def _compiled(program: Program, text: str, composer: Path, engine: Path) -> dict:
    """The compiled rules of a program with this text as its page."""

    program.file("root", _usd("out", "asked")).write_text(text)
    program.map()
    assembly = _assemble(program, composer, engine)
    assert assembly.refusals == []
    file = program.root.parent / "program.yaml"
    file.write_bytes(assembly.text)
    made = compile_program(program.root, file, Tools(composer, engine))
    return {item: made.rule(item) for item in made.items()}


def test_an_alias_gives_the_engine_what_yaml_gives(
    program: Program, real_program_tools, real_assembled_composer
) -> None:
    """A text, a number and a mapping, against the same page as PyYAML writes it: with
    no alias, and each number in the usual way."""

    engine = real_program_tools.program_engine
    plain = yaml.dump(yaml.safe_load(ALIASED), Dumper=_Plain)
    assert "*" in ALIASED and "*" not in plain
    built, again = (
        _compiled(program, text, real_assembled_composer, engine)
        for text in (ALIASED, plain)
    )
    assert built == again
    assert len(built) > 5


#: The first rule is one of rulespec-ca.
BARE = """
format: rulespec/v1
module: {source_verification: {corpus_citation_path: us-xx/manual/root}}
rules:
- name: bc428_2025_bracket_1_rate
  kind: parameter
  dtype: Rate
  source: CRA BC428 2025 Part A column 1 line 5 gives the rate as 5.06%
  versions:
  - effective_from: '2026-01-01'
    formula: 0.0506
- {name: five, kind: parameter, dtype: Rate,
   versions: [{effective_from: '2026-01-01', formula: 5.0}]}
- {name: whole, kind: parameter, dtype: Money, unit: USD,
   versions: [{effective_from: '2026-01-01', formula: 5}]}
- {name: out, kind: derived, entity: Household, dtype: Money, period: Month,
   unit: USD, versions: [{effective_from: '2026-01-01',
   formula: whole * five * bc428_2025_bracket_1_rate}]}
"""


def test_a_number_without_quotes_is_the_same_formula(
    program: Program, real_program_tools, real_assembled_composer
) -> None:
    quoted = re.sub(r"formula: ([0-9.]+)", r"formula: '\1'", BARE)
    assert quoted.count("formula: '") == 3
    engine = real_program_tools.program_engine
    built, again = (
        _compiled(program, text, real_assembled_composer, engine)
        for text in (BARE, quoted)
    )
    assert built == again
    assert len(built) > 3


@pytest.mark.usefixtures("with_filters")
def test_an_open_version_is_read_alike(
    program: Program, real_program_tools, real_assembled_composer
) -> None:
    """This engine drops the first day of each of these, but not that of ``cap``."""

    double = _rule("double", None, "Money", "cap + cap", kind="parameter", unit="USD")
    grown = _yes("grown", "adult", entity="Person")
    pay = _usd("pay", "sum(member_of_home.counted_pay)")
    out = _usd("out", "if count_where(member_of_home, grown) > 0: double else: pay")
    program.file(
        "root", RELATION, _CAP, double, grown, pay, out, _filter("old", "adult")
    )
    program.map()
    facts = {"adult": ("Person", "yes or no"), "counted_pay": ("Person", "amount")}
    write_facts(program.root, facts, program.lists())
    engine = real_program_tools.program_engine
    assert _assemble(program, real_assembled_composer, engine).refusals == []


def test_a_program_for_tests_compiles_as_the_same_program(
    program: Program, tmp_path: Path, real_program_tools, real_assembled_composer
) -> None:
    program.file("root", _until_december(_usd("out", "asked + 1")))
    write_facts(program.root, {"asked": ("Household", "amount")}, [])
    tools = Tools(real_assembled_composer, real_program_tools.program_engine)
    built, place = [], ".axiom/composer/tests-only/us-xx/relief/fy-2026.yaml"
    for request in ({}, {"tests_only": True, "program_file": place}):
        program.map(**request)
        slot_map = pa.load_slot_map(program.slots)
        inputs = pa._load_inputs(program.root, slot_map)
        assembly, made = assembled(program.root, slot_map, inputs, Means(tools))
        assert assembly.refusals == []
        built.append(made._rules)
    assert built[0] == built[1]
    # The file as it stands is no program for the composer.
    file = tmp_path / "marked.yaml"
    file.write_bytes(assembly.text)
    with pytest.raises(CompileError, match="unknown spec keys: tests_only"):
        compile_program(program.root, file, tools)
