"""Who is counted: each relation of people is filled from one list of the checkout.

The engine counts nobody in a relation that nobody filled and says nothing about
it. The checkout says which list fills which relations, and whether the list holds
everybody. Made-up files with made-up names.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode.program_facts import FACTS_FILE, FactsError, load_lists
from tests.test_program_assemble import write_facts
from tests.test_program_assemble_joins import (
    FACTS,
    MANUAL,
    RELATION,
    Program,
    _of,
    _usd,
    _yes,
    stated_list,
)

HOME = f"{MANUAL}/root#relation.member_of_home"
KIN = f"{MANUAL}/kin#relation.member_of_home"
STRIKE = _of("striker_of_home", "Person", "Household")
STRIKERS = f"{MANUAL}/root#relation.striker_of_home"


@pytest.fixture
def program(tmp_path: Path) -> Program:
    return Program(tmp_path)


@pytest.fixture
def two(program: Program) -> Program:
    """Two files that each count the people of a household in a relation of its own."""

    kin = _yes("kin", "len(member_of_home) > 2")
    out = _yes("out", "len(member_of_home) > 1 and kin")
    program.file("kin", RELATION, kin)
    program.file("root", RELATION, out, imports=("kin",))
    program.map()
    return program


def test_one_list_fills_the_relations_of_both_files(two: Program, capsys) -> None:
    write_facts(two.root, FACTS, [stated_list("people", KIN, HOME)])
    result = two.assemble()
    assert result.refusals == []
    assert result.report["lists"] == [
        {"name": "people", "about": "Household", "fills": [KIN, HOME]}
    ]
    entries = {entry["name"]: entry for entry in result.spec["transformations"]}
    assert "people_is_one_list == 1" in entries["answer_out"]["formula"]
    argv = ["assemble", "--root", str(two.root), "--slot-map", str(two.slots)]
    assert pa.run_programs([*argv, "--dry-run"]) == 0
    assert f"list people fills {KIN}, {HOME}\n" in capsys.readouterr().out


def test_a_relation_without_its_list_is_refused(two: Program) -> None:
    write_facts(two.root, FACTS, [stated_list("people", HOME)])
    assert two.reasons() == [
        f"people member_of_home: no list in .axiom/composer/facts.yaml fills {KIN}, so "
        "nobody would be asked for it"
    ]


def test_two_lists_for_one_name_are_refused(two: Program) -> None:
    lists = [stated_list("people", HOME), stated_list("kin", KIN, nobody="no_kin")]
    write_facts(two.root, FACTS, lists)
    [reason] = two.reasons()
    assert "fills them from two lists, kin and people" in reason


def test_a_household_has_one_list_of_everybody(program: Program) -> None:
    other = _of("resident_of_home", "Person", "Household")
    out = _yes("out", "len(member_of_home) > len(resident_of_home)")
    program.file("root", RELATION, other, out)
    program.map()
    resident = f"{MANUAL}/root#relation.resident_of_home"
    lists = [stated_list("people", HOME), stated_list("residents", resident)]
    write_facts(program.root, FACTS, lists)
    [reason] = program.reasons()
    assert reason.endswith("both hold everybody of a Household: that is one list")
    write_facts(program.root, FACTS, [stated_list("people", HOME, resident)])
    assert program.reasons() == []


def test_a_list_of_somebody_else_is_refused(program: Program) -> None:
    program.file("root", RELATION, _yes("out", "len(member_of_home) > 1"))
    program.map()
    write_facts(program.root, FACTS, [stated_list("people", HOME, about="TaxUnit")])
    assert program.reasons() == [
        f"people member_of_home: {HOME} relates Person and Household, and the list "
        "people in .axiom/composer/facts.yaml is of Person about TaxUnit"
    ]


def test_a_list_of_some_people_asks_whether_nobody_is_on_it(program: Program) -> None:
    out = _usd("out", "100 + sum(striker_of_home.counted_pay)")
    program.file("root", STRIKE, out)
    program.map()
    strikers = stated_list("strikers", STRIKERS, nobody="nobody_strikes")
    write_facts(program.root, FACTS, [strikers])
    result = program.assemble()
    assert result.refusals == []
    [stated] = result.report["lists"]
    assert stated["nobody"] == "nobody_strikes"
    entries = {entry["name"]: entry for entry in result.spec["transformations"]}
    # Nobody is told to put a person in who doesn't strike.
    assert not any("also_if_there_are_no_children" in name for name in entries)
    assert entries["strikers_has_nobody"]["formula"] == (
        "if nobody_strikes: 1 else: state_who_is_in_strikers_or_that_nobody_strikes"
    )

    # The fact is the script's own question, so no page may have the name.
    program.file("root", STRIKE, out, _yes("aside", "nobody_strikes"))
    write_facts(program.root, FACTS, [strikers])
    assert program.reasons() == [
        "scope nobody_strikes: is a name that the script keeps for its own stops"
    ]


# --- a person's household -----------------------------------------------------------


def test_a_persons_answer_that_rests_on_the_household_is_refused(
    program: Program,
) -> None:
    asks = _yes("out", "count_where(member_of_home, barred) == 0", entity="Person")
    program.file("root", RELATION, asks)
    program.map()
    write_facts(program.root, {"barred": ("Household", "yes or no")})
    assert program.reasons() == [
        f"people member_of_home: {MANUAL}/root#out asks for the Household of a Person, "
        "the engine finds none if nobody states one, and the program has no stop for "
        "that"
    ]


def test_somebody_who_was_counted_in_a_household_has_one(program: Program) -> None:
    asks = _yes("passes", "count_where(member_of_home, barred) == 0", entity="Person")
    out = _yes("out", "count_where(member_of_home, passes) > 0")
    program.file("root", RELATION, asks, out)
    program.map()
    write_facts(program.root, {"barred": ("Household", "yes or no")})
    assert program.reasons() == []

    # Nobody can tell in which of two relations the person was counted.
    guest = _of("guest_of_home", "Person", "Household")
    both = _yes("out", "count_where(member_of_home, passes) > len(guest_of_home)")
    program.file("root", RELATION, guest, asks, both)
    [reason] = program.reasons()
    assert reason.startswith(f"people member_of_home: {MANUAL}/root#passes asks for")

    # Through a relation of the second file nobody may be stated.
    program.file("kin", RELATION, asks)
    program.file("root", RELATION, out, imports=("kin",))
    [reason] = program.reasons()
    assert reason.startswith(f"people member_of_home: {MANUAL}/kin#passes asks for the")


def test_a_filter_that_asks_another_relation_is_refused(program: Program) -> None:
    grown = {
        "name": "grown_people",
        "kind": "derived_relation",
        "derived_relation": {
            "arity": 2,
            "source_relation": HOME,
            "slot_entities": ["Person", "Household"],
        },
        "versions": [
            {
                "effective_from": "2026-01-01",
                "formula": "count_where(guest_of_home, barred) == 0",
            }
        ],
    }
    guest = _of("guest_of_home", "Person", "Household")
    program.file("root", RELATION, guest, grown, _yes("out", "len(grown_people) > 0"))
    program.map()
    write_facts(program.root, {"barred": ("Household", "yes or no")})
    [reason] = program.reasons()
    assert reason.startswith(
        f"people guest_of_home: {MANUAL}/root#grown_people asks for the Household"
    )


def test_people_under_another_word_have_no_stop(program: Program) -> None:
    other = _of("member_of_home", "Individual", "Household")
    program.file("root", other, _yes("out", "len(member_of_home) == 0"))
    program.map()
    [reason] = program.reasons()
    assert "asks for the Individual of a Household" in reason


def test_a_count_in_a_relation_of_somebody_else_is_refused(program: Program) -> None:
    unit = _of("member_of_unit", "Person", "TaxUnit")
    program.file("root", unit, _yes("out", "len(member_of_unit) > 0"))
    program.map()
    assert (
        f"people member_of_unit: {MANUAL}/root#out is about Household, and "
        f"{MANUAL}/root#member_of_unit relates Person and TaxUnit"
    ) in program.reasons()


# --- a fact that a page works out -----------------------------------------------------


def test_a_page_outside_the_pool_that_works_a_fact_out_is_named(
    program: Program, capsys
) -> None:
    program.file("root", _usd("out", "asked + 1"))
    program.map()
    part = program.file("part", _usd("asked", "12"))
    away = program.root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    part.rename(away)
    # A test file and another name are none.
    away.with_name("part.test.yaml").write_bytes(away.read_bytes())
    away.with_name("more.yaml").write_text("rules:\n  - name: asked_more\n")
    note = (
        "asked is asked as a fact, and outside the slot map's pool "
        "us-xx:regulations/part works it out"
    )
    result = program.assemble()
    assert result.refusals == []
    assert result.report["notes"] == [note]
    program.check()
    argv = ["assemble", "--root", str(program.root), "--slot-map", str(program.slots)]
    assert pa.run_programs([*argv, "--dry-run"]) == 0
    assert f"note: {note}\n" in capsys.readouterr().out


# --- the file --------------------------------------------------------------------------

PEOPLE = stated_list("people", HOME)
SOME = stated_list("strikers", STRIKERS, nobody="nobody_strikes")


@pytest.mark.parametrize(
    ("lists", "why"),
    [
        ({"people": [HOME]}, "lists is not a list"),
        ([{**PEOPLE, "fills": []}], "a list has a name, of whom it is"),
        ([{**PEOPLE, "fills": HOME}], "a list has a name, of whom it is"),
        ([{**PEOPLE, "why": "same"}], "a list has a name, of whom it is"),
        ([{**PEOPLE, "of": ""}], "a list has a name, of whom it is"),
        ([{**PEOPLE, "holds": "most"}], "a list has a name, of whom it is"),
        ([{**PEOPLE, "holds": "some"}], "a list has a name, of whom it is"),
        ([{**PEOPLE, "nobody": "nobody_strikes"}], "a list has a name, of whom it is"),
        ([{**PEOPLE, "name": "My people"}], "'My people' is no name for a list"),
        ([PEOPLE, {**PEOPLE, "fills": [KIN]}], "list people stands there twice"),
        ([PEOPLE, {**PEOPLE, "name": "all"}], "is filled twice, by people and by all"),
        ([{**PEOPLE, "fills": [HOME, HOME]}], "is filled twice, by people and by"),
        ([{**SOME, "about": "TaxUnit"}], "no listed yes-or-no fact about a TaxUnit"),
        ([{**SOME, "nobody": "pay"}], "pay is no listed yes-or-no fact"),
        ([{**SOME, "nobody": "unlisted"}], "unlisted is no listed yes-or-no fact"),
    ],
)
def test_a_wrong_list_is_no_list(tmp_path: Path, lists, why: str) -> None:
    facts = {
        "pay": ("Household", "amount"),
        "nobody_strikes": ("Household", "yes or no"),
    }
    write_facts(tmp_path, facts, [])
    path = tmp_path.joinpath(*FACTS_FILE)
    path.write_text(json.dumps({**json.loads(path.read_text()), "lists": lists}))
    with pytest.raises(FactsError, match=why):
        load_lists(tmp_path)


def test_the_file_holds_no_other_key(tmp_path: Path) -> None:
    write_facts(tmp_path, {}, [])
    path = tmp_path.joinpath(*FACTS_FILE)
    path.write_text(json.dumps({**json.loads(path.read_text()), "list": []}))
    for load in (load_lists, pa.load_facts):
        with pytest.raises(FactsError, match="has keys that nothing reads: list$"):
            load(tmp_path)
