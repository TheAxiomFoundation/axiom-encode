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
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_stand_in import (
    TOOLS,
    with_filters,  # noqa: F401
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import STATE, write_facts
from tests.test_program_assemble_check import COMMIT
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


@pytest.fixture(autouse=True)
def _running(monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)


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
    argv = ["assemble", *TOOLS, "--root", str(two.root), "--slot-map", str(two.slots)]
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


def test_two_entries_of_the_script_have_two_names(program: Program) -> None:
    others = [_of(name, "Person", "Household") for name in ("resident", "child")]
    out = _yes("out", "len(member_of_home) + len(resident) > len(child)")
    program.file("root", RELATION, *others, out)
    program.map()
    resident, child = (
        f"{MANUAL}/root#relation.{name}" for name in ("resident", "child")
    )
    lists = [
        stated_list("people", HOME, resident),
        stated_list("people_1", child, nobody="no_child"),
    ]
    write_facts(program.root, FACTS, lists)
    assert program.reasons() == [
        "scope stated_in_people_1: is a name that two entries of the script's own would "
        "get: a list needs another name"
    ]


# --- a person's household -----------------------------------------------------------


def _other_side(rule: str) -> str:
    """What the engine for published programs makes of a person who asks for the home."""

    home = f"{MANUAL}/{rule.partition('#')[0]}#relation.member_of_home"
    return (
        f"reading {MANUAL}/{rule}: it's about a Person, and the engine looks for that "
        f"among the Household entries of {home}"
    )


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
        "that: ask about the Household instead, with a rule that counts the Person in "
        f"{MANUAL}/root#member_of_home",
        _other_side("root#out"),
    ]


def test_somebody_who_was_counted_in_a_household_has_one(program: Program) -> None:
    """So the program needs no stop for that. But this engine doesn't find the home."""

    asks = _yes("passes", "count_where(member_of_home, barred) == 0", entity="Person")
    out = _yes("out", "count_where(member_of_home, passes) > 0")
    program.file("root", RELATION, asks, out)
    program.map()
    write_facts(program.root, {"barred": ("Household", "yes or no")})
    assert program.reasons() == [_other_side("root#passes")]

    # Also when another rule about the same person asks for the household.
    deep = _yes("deep", "passes", entity="Person")
    out = _yes("out", "count_where(member_of_home, deep) > 0")
    program.file("root", RELATION, asks, deep, out)
    assert program.reasons() == [_other_side("root#passes")]

    out = _yes("out", "count_where(member_of_home, passes) > 0")
    # Nobody can tell in which of two relations the person was counted.
    guest = _of("guest_of_home", "Person", "Household")
    both = _yes("out", "count_where(member_of_home, passes) > len(guest_of_home)")
    program.file("root", RELATION, guest, asks, both)
    [reason, _] = program.reasons()
    assert reason.startswith(f"people member_of_home: {MANUAL}/root#passes asks for")

    # Through a relation of the second file nobody may be stated.
    program.file("kin", RELATION, asks)
    program.file("root", RELATION, out, imports=("kin",))
    [reason, other] = program.reasons()
    assert reason.startswith(f"people member_of_home: {MANUAL}/kin#passes asks for the")
    assert other == _other_side("kin#passes")


def test_a_filter_that_asks_another_relation_is_refused(
    program: Program,
    with_filters,  # noqa: F811
) -> None:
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
    why = f"people guest_of_home: {MANUAL}/root#grown_people asks for the Household"
    assert [one for one in program.reasons() if one.startswith(why)]


def test_a_list_of_two_of_one_kind_is_refused(program: Program) -> None:
    kin = _of("child_of_person", "Person", "Person")
    program.file("root", RELATION, kin, _yes("out", "len(member_of_home) > 0"))
    program.map()
    assert program.reasons() == [
        f"list child_of_person: {MANUAL}/root#child_of_person relates two of one kind "
        "(Person): a filter can take the one for the other, and the program can't ask "
        "for both"
    ]


@pytest.mark.parametrize("word", ["true", "7", "not", "no home"])
def test_the_fact_that_nobody_is_there_has_a_name(program: Program, word: str) -> None:
    guest = _of("guest_of_home", "Person", "Household")
    program.file("root", guest, _yes("out", "len(guest_of_home) > 0"))
    program.map()
    assert program.reasons() == []
    path = program.root.joinpath(*FACTS_FILE)
    text = path.read_text()
    assert text.count("no_guest_of_home") == 2
    path.write_text(text.replace("no_guest_of_home", word))
    assert [one for one in program.reasons() if "in a formula that is no name" in one]


def test_people_under_another_word_have_no_stop(program: Program) -> None:
    other = _of("member_of_home", "Individual", "Household")
    program.file("root", other, _yes("out", "len(member_of_home) == 0"))
    program.map()
    [reason] = program.reasons()
    assert "root#member_of_home is a list with Individual: a program is only" in reason


def test_a_count_in_a_relation_of_somebody_else_is_refused(program: Program) -> None:
    unit = _of("member_of_unit", "Person", "TaxUnit")
    program.file("root", unit, _yes("out", "len(member_of_unit) > 0"))
    program.map()
    assert (
        f"people member_of_unit: {MANUAL}/root#out is about Household, and "
        f"{MANUAL}/root#member_of_unit relates Person and TaxUnit"
    ) in program.reasons()


# --- a fact that a page works out -----------------------------------------------------

LEFT_OPEN = {
    "slot": "asked",
    "unit": "us-xx:regulations/part",
    "note": "the page has other names for now",
}


def test_a_page_outside_the_pool_that_works_a_fact_out_is_named(
    program: Program, capsys
) -> None:
    program.file("root", _usd("out", "asked + 1"))
    program.map()
    part = program.file("part", _usd("asked", "12"))
    away = program.root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    part.rename(away)
    write_facts(program.root, FACTS)
    # A test file and another name are none.
    away.with_name("part.test.yaml").write_bytes(away.read_bytes())
    away.with_name("more.yaml").write_text("rules:\n  - name: asked_more\n")
    note = (
        "asked is asked as a fact, and outside the slot map's pool "
        "us-xx:regulations/part works it out"
    )
    [refused] = program.reasons()
    assert refused == (
        "open asked: it is asked as a fact, and us-xx:regulations/part works it out: "
        "take that page into the pool, or name the fact under unfilled, with that page "
        "as its unit and a note on why it stays open"
    )
    program.map(unfilled=[LEFT_OPEN])
    result = program.assemble()
    assert result.refusals == []
    assert result.report["notes"] == [note]
    program.check()
    argv = [
        "assemble",
        *TOOLS,
        "--root",
        str(program.root),
        "--slot-map",
        str(program.slots),
    ]
    assert pa.run_programs([*argv, "--dry-run"]) == 0
    assert f"note: {note}\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("page", "left", "refused"),
    [
        ("us:regulations/part", [], True),
        ("us-xx:statutes/part", [], True),
        # Another State's page doesn't work it out for this one.
        ("us-xy:regulations/part", [], False),
        ("us:regulations/part", [LEFT_OPEN], True),
        ("us:regulations/part", [LEFT_OPEN | {"unit": "us:regulations/part"}], False),
        ("us-xx:regulations/part", [LEFT_OPEN | {"slot": "pay"}], True),
        (
            "us-xx:regulations/part",
            [{k: v for k, v in LEFT_OPEN.items() if k != "note"}],
            True,
        ),
    ],
)
def test_a_result_is_asked_only_if_the_request_leaves_it_open(
    program: Program, page: str, left: list[dict], refused: bool
) -> None:
    program.file("root", _usd("out", "asked + 1"))
    away = program.root / f"{page.replace(':', '/')}.yaml"
    away.parent.mkdir(parents=True)
    away.write_text("rules:\n  - name: asked\n")
    program.map(unfilled=left)
    result = program.assemble()
    assert [one.slot for one in result.refusals if one.op == "open"] == (
        ["asked"] if refused else []
    )
    assert f"{page} works it out" in result.report["notes"][0]


def test_each_page_that_works_it_out_is_named(program: Program) -> None:
    program.file("root", _usd("out", "asked + 1"))
    for name in ("one", "two"):
        away = program.root / f"us/regulations/{name}.yaml"
        away.parent.mkdir(parents=True, exist_ok=True)
        away.write_text("rules:\n  - name: asked\n")
    program.map(unfilled=[LEFT_OPEN | {"unit": "us:regulations/one"}])
    [refused] = [one for one in program.reasons() if one.startswith("open ")]
    assert "us:regulations/two works it out" in refused
    [note] = program.assemble().report["notes"]
    both = "us:regulations/one works it out and us:regulations/two works it out"
    assert note.endswith(both)


def test_a_page_that_is_only_read_for_the_report_is_outside_the_pool(
    program: Program,
) -> None:
    program.file("root", _usd("out", "asked + 1"))
    away = program.root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    away.write_text("rules:\n  - name: asked\n")
    program.map(report_unread=["us-xx:regulations"])
    assert any("regulations/part works it out" in one for one in program.reasons())


def test_a_composition_by_hand_is_no_page_to_load(program: Program) -> None:
    program.file("root", _usd("out", "asked + 1"))
    program.map()
    away = program.root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    away.write_text("module:\n  kind: composition\nrules:\n  - name: asked\n")
    result = program.assemble()
    assert result.refusals == []
    [note] = result.report["notes"]
    assert note.endswith("works it out, and is a composition written by hand")


def test_an_unreadable_file_outside_the_pool_stops_nothing(program: Program) -> None:
    program.file("root", _usd("out", "asked + 1"))
    program.map()
    away = program.root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    away.write_text("rules:\n  - name: asked\n  broken: [\n")
    assert program.check() == []
    assert program.assemble().report["notes"] == [
        "asked is asked as a fact, and outside the slot map's pool "
        "us-xx:regulations/part can't be read, so it may work it out"
    ]


def test_a_name_that_is_no_rule_of_a_file_is_not_worked_out_there(
    program: Program,
) -> None:
    program.file("root", _usd("out", "asked + 1"))
    program.map()
    away = program.root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    away.write_text("inputs:\n  - name: asked\nrules:\n  - name: other\n")
    assert program.assemble().report["notes"] == []


@pytest.mark.parametrize("kind", ["link", "folder"])
def test_a_link_to_nothing_or_a_folder_gets_a_sentence(
    program: Program, kind: str
) -> None:
    program.file("root", _usd("out", "asked + 1"))
    program.map()
    away = program.root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    away.symlink_to("gone") if kind == "link" else away.mkdir()
    # Outside the pool it stops nothing.
    result = program.assemble()
    assert result.refusals == []
    assert result.report["notes"] == [
        "asked is asked as a fact, and outside the slot map's pool "
        "us-xx:regulations/part can't be read, so it may work it out"
    ]
    # Inside, a name may need it.
    program.map(pool=["us-xx:policies/agency", "us-xx:regulations"])
    with pytest.raises(pa.AssembleError, match=r"part\.yaml: cannot be read: "):
        program.assemble()


# --- one fact for several inputs --------------------------------------------------------


@pytest.fixture
def pay_and_rent(program: Program) -> Program:
    """Two files that read one name. In one it is the rent, in the other the pay."""

    program.file("cash", _usd("cash_help", "max(0, 500 - countable_amount)"))
    program.file("rent", _usd("rent_help", "min(100, countable_amount)"))
    program.map(roots=("cash", "rent"), outputs=("cash_help", "rent_help"))
    return program


AMOUNT = {"countable_amount": ("Household", "amount")}
CASH, RENT = (f"{MANUAL}/{file}#input.countable_amount" for file in ("cash", "rent"))


def _line(program: Program, file: str, name: str) -> int:
    text = (program.root / STATE / f"{file}.yaml").read_text().splitlines()
    return text.index(f"- name: {name}") + 1


def test_one_name_in_two_files_is_refused_until_the_fact_names_both(
    pay_and_rent: Program, capsys
) -> None:
    program = pay_and_rent
    cash = f"{MANUAL}/cash#cash_help (line {_line(program, 'cash', 'cash_help')})"
    rent = f"{MANUAL}/rent#rent_help (line {_line(program, 'rent', 'rent_help')})"
    write_facts(program.root, AMOUNT, fills={"countable_amount": None})
    [failure] = program.check()
    assert failure.endswith(
        f"and nothing answers it: {cash} and {rent} read an input of this name, the "
        "engine gives them one value, and .axiom/composer/facts.yaml doesn't say that "
        f"they mean the same. If they do, write under the fact: fills: [{CASH}, "
        f"{RENT}]. If not, one page needs another name"
    )

    write_facts(program.root, AMOUNT, fills={"countable_amount": [CASH]})
    [failure] = program.check()
    assert failure.endswith(
        f"{rent} reads an input of this name that the fact in "
        f".axiom/composer/facts.yaml doesn't fill, beside {cash}. If it means the same, "
        f"add under fills: {RENT}. If not, its page needs another name"
    )

    write_facts(program.root, AMOUNT, fills={"countable_amount": [RENT, CASH]})
    assert program.check() == []
    assert program.assemble().report["facts"] == {"countable_amount": [CASH, RENT]}
    argv = [
        "assemble",
        *TOOLS,
        "--root",
        str(program.root),
        "--slot-map",
        str(program.slots),
    ]
    assert pa.run_programs([*argv, "--dry-run"]) == 0
    assert f"fact countable_amount fills {CASH}, {RENT}\n" in capsys.readouterr().out


def test_a_loaded_file_counts_also_where_no_answer_reads_it(program: Program) -> None:
    # The engine asks for one value of the name in the whole program.
    program.file("root", _usd("out", "countable_amount"), imports=("part",))
    program.file("part", _usd("aside", "countable_amount"))
    program.map()
    write_facts(program.root, AMOUNT, fills={"countable_amount": None})
    [reason] = program.reasons()
    assert f"{MANUAL}/part#aside (line " in reason


def test_a_fact_for_one_file_needs_no_more_words(program: Program) -> None:
    program.file("root", _usd("out", "countable_amount"), _usd("b", "countable_amount"))
    program.file("other", _usd("other", "countable_amount"))  # not loaded
    program.map(outputs=("out", "b"))
    write_facts(program.root, AMOUNT, fills={"countable_amount": None})
    assert program.reasons() == []
    # Said, and wrong.
    other = f"{MANUAL}/other#input.countable_amount"
    write_facts(program.root, AMOUNT, fills={"countable_amount": [other]})
    [reason] = program.reasons()
    assert f"add under fills: {MANUAL}/root#input.countable_amount" in reason


def test_check_says_what_a_fact_and_a_list_fill(program: Program, capsys) -> None:
    out = _yes("out", "len(member_of_home) > 1 and countable_amount > 5 and part")
    program.file("root", RELATION, out, imports=("part",))
    program.file("part", _yes("part", "countable_amount < 9"))
    program.map()
    write_facts(program.root, AMOUNT)
    program.check()
    argv = [
        "assemble",
        *TOOLS,
        "--root",
        str(program.root),
        "--slot-map",
        str(program.slots),
    ]
    pa.run_programs([*argv, "--check", "--apply-public-key", TEST_APPLY_PUBLIC_KEY_B64])
    said = capsys.readouterr().out.splitlines()
    inputs = [f"{MANUAL}/{file}#input.countable_amount" for file in ("part", "root")]
    assert f"fact countable_amount fills {', '.join(inputs)}" in said
    assert f"list member_of_home fills {HOME}" in said


@pytest.mark.parametrize(
    ("load", "what"), [(pa.load_facts, "fact"), (load_lists, "list")]
)
def test_what_is_filled_stands_in_a_file(program: Program, load, what: str) -> None:
    program.file("root", RELATION, _usd("out", "countable_amount"))
    gone = {"fact": [CASH], "list": [KIN]}[what]
    write_facts(
        program.root,
        AMOUNT,
        [stated_list("people", *(gone if what == "list" else [HOME]))],
        fills={"countable_amount": gone if what == "fact" else None},
    )
    with pytest.raises(FactsError) as caught:
        load(program.root)
    name = {"fact": "countable_amount", "list": "people"}[what]
    assert str(caught.value) == (
        f".axiom/composer/facts.yaml: {what} {name} fills {gone[0]}, and there is no "
        "such file"
    )


@pytest.mark.parametrize(
    "fills", [[], CASH, [CASH, CASH], [f"{MANUAL}/cash#countable_amount"], [1], ["a"]]
)
def test_a_wrong_fill_of_a_fact_is_none(tmp_path: Path, fills) -> None:
    write_facts(tmp_path, AMOUNT, [], fills={"countable_amount": fills})
    with pytest.raises(FactsError, match="fills a list of different inputs"):
        pa.load_facts(tmp_path)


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
