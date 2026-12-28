"""An assembled program stops when it is asked about people whom nobody stated.

Made-up files with made-up names. Whatever a formula does with a count of people,
the program answers through a stop of the script's own.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_entries as entries
from axiom_encode.program_amounts import numbers_reached, versions_missing
from axiom_encode.program_stops import Answer, People, program_entries
from tests import program_stand_in
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.program_stand_in import without_the_tools  # noqa: F401
from tests.test_program_assemble import _rule, write_facts
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    FACTS,
    MANUAL,
    PROGRAM_FILE,
    RELATION,
    Program,
    _of,
    _usd,
    _yes,
)

with_filters = program_stand_in.with_filters

STOP = "state_the_people_of_this_household_also_if_there_are_no_children"


@pytest.fixture(autouse=True)
def _running(monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)


@pytest.fixture
def program(tmp_path: Path) -> Program:
    return Program(tmp_path)


#: Rules that say yes, or give money, about a household of nobody. Each one
#: uses the count in another way.
FORMS = {
    "none_barred": _yes("none_barred", "count_where(member_of_home, adult) == 0"),
    "all_adult": _yes(
        "all_adult", "len(member_of_home) == count_where(member_of_home, adult)"
    ),
    "poor": _yes("poor", "sum(member_of_home.counted_pay) <= 1000"),
    "help": _usd("help", "1000 - sum(member_of_home.counted_pay)"),
    "nobody_grown": _yes("nobody_grown", "not (adults >= least)"),
    "not_one": _yes("not_one", "not (count_where(member_of_home, adult) != 0)"),
    "size": _rule("size", "Household", "Integer", "len(member_of_home)"),
}
HELPERS = [
    RELATION,
    _rule("adults", "Household", "Integer", "count_where(member_of_home, adult)"),
    _rule("least", None, "Integer", "1", kind="parameter"),
]


def _forms(program: Program) -> None:
    program.file("root", *HELPERS, *FORMS.values())
    program.map(outputs=tuple(FORMS))


def test_every_answer_that_counts_people_has_a_stop(program: Program) -> None:
    _forms(program)
    assert program.check() == []
    text = (program.root / PROGRAM_FILE).read_text()
    assert "stops\n# an answer about a household of which nobody is stated" in text
    assert "Leave the program's own\n# lists, stated_in_..., alone" in text
    spec = yaml.safe_load(text)
    assert spec["outputs"] == [f"answer_{name}" for name in FORMS]
    entries = {entry["name"]: entry for entry in spec["transformations"]}
    assert sorted(entries) == sorted(
        [
            "person_is_stated",
            "stated_in_member_of_home",
            "stated_in_member_of_home_by_person",
            "stated_in_member_of_home_once",
            STOP,
            "member_of_home_is_stated",
            "this_program_answers_one_household_in_each_run"
            "_so_ask_the_other_one_in_member_of_home_by_itself_with_its_own_answers",
            "member_of_home_is_of_one_run",
            *spec["outputs"],
        ]
    )
    for name, rule in FORMS.items():
        formula = entries[f"answer_{name}"]["formula"]
        assert "member_of_home_is_stated == 1" in formula
        assert "member_of_home_is_of_one_run == 1" in formula
        for key in ("entity", "dtype", "period"):
            assert entries[f"answer_{name}"][key] == rule[key]
    assert entries["answer_help"]["unit"] == "USD"
    assert entries["answer_help"]["source"].endswith(
        f"the answer of {MANUAL}/root#help"
    )
    assert entries[STOP]["source"].endswith("a stop, no rule of law")
    assert program.assemble().report["lists"] == [
        {
            "name": "member_of_home",
            "about": "Household",
            "fills": [f"{MANUAL}/root#relation.member_of_home"],
        }
    ]


def test_an_entry_that_is_no_stop_is_refused(program: Program) -> None:
    _forms(program)
    assert program.check() == []
    path = program.root / PROGRAM_FILE
    text = path.read_text()
    changed = re.sub("(effective_from: .?)2026", r"\g<1>2025", text, count=1)
    path.write_text(changed)
    failures = program.checked()
    assert any("a rule of its own, 'person_is_stated'" in f for f in failures)


MONTH = {"start": "2026-01-01", "end": "2026-01-31"}


@pytest.fixture
def ask(program: Program, tmp_path: Path, real_engine, real_assembled_composer):
    """Build the program, then ask it: (output, inputs, members of relations)."""

    def run(*command, text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(part) for part in command],
            input=text,
            capture_output=True,
            text=True,
            check=False,
            timeout=HANG_TIMEOUT_SECONDS,
        )

    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"
    root = ("--rulespec-root", program.root)

    def answer(output: str, inputs=(), members=()) -> str:
        if not artifact.exists():
            assert program.check() == []
            options = (program.root / PROGRAM_FILE, "-o", composed, *root)
            made = run(real_assembled_composer, *options)
            assert made.returncode == 0, made.stderr
            options = ("--program", composed, *root, "--output", artifact)
            made = run(real_engine.binary, "compile-composed", *options)
            assert made.returncode == 0, made.stderr
        dataset = {
            "inputs": [
                {
                    "name": name,
                    "entity": entity,
                    "entity_id": who,
                    "interval": MONTH,
                    "value": {
                        "kind": "bool" if isinstance(value, bool) else "decimal",
                        "value": value,
                    },
                }
                for name, entity, who, value in inputs
            ],
            "relations": [
                {"name": name, "tuple": [who, "home"], "interval": MONTH}
                for name, who in members
            ],
        }
        query = {
            "entity_id": "home",
            "period": {"period_kind": "month", **MONTH},
            "outputs": [output],
        }
        ran = run(
            *(real_engine.binary, "run-compiled", "--artifact", artifact),
            text=json.dumps(
                {"mode": "explain", "dataset": dataset, "queries": [query]}
            ),
        )
        if ran.returncode:
            return "stopped: " + ran.stderr
        [result] = json.loads(ran.stdout)["results"]
        [value] = result["outputs"].values()
        return str(value.get("outcome") or value["value"]["value"])

    return answer


def test_the_engine_stops_when_nobody_is_stated(program: Program, ask) -> None:
    _forms(program)

    def about(output: str, people: dict[str, tuple[bool, str]]) -> str:
        return ask(
            output,
            [
                (f"{MANUAL}/root#input.{name}", "Person", who, value)
                for who, values in people.items()
                for name, value in zip(("adult", "counted_pay"), values, strict=True)
            ],
            [(f"{MANUAL}/root#relation.member_of_home", who) for who in people],
        )

    for name in FORMS:
        page = f"{MANUAL}/root#{name}"
        for people in (
            {"ann": (True, "300")},
            {"bo": (False, "0"), "cy": (True, "2000")},
        ):
            assert about(f"answer_{name}", people) == about(page, people), name
        # The page's own rule answers about nobody; the program doesn't.
        assert about(page, {}) in ("holds", "1000", "0"), name
        assert STOP in about(f"answer_{name}", {}), name


def test_the_engine_asks_whether_nobody_is_on_a_list(program: Program, ask) -> None:
    strikers = _of("striker_of_home", "Person", "Household")
    pay = _usd("out", "100 + sum(striker_of_home.counted_pay)")
    program.file("root", strikers, pay)
    program.map()
    nobody = "no_striker_of_home"
    ann = [(f"{MANUAL}/root#relation.striker_of_home", "ann")]
    earns = (f"{MANUAL}/root#input.counted_pay", "Person", "ann", "500")

    assert ask("answer_out", [(nobody, "Household", "home", True)]) == "100"
    said = [(nobody, "Household", "home", False), earns]
    assert ask("answer_out", said, ann) == "600"
    # Nobody is stated and the household says that somebody strikes.
    assert "state_who_is_in_striker_of_home" in ask("answer_out", said[:1])
    said[0] = (nobody, "Household", "home", True)
    assert "somebody_is_stated_in_striker_of_home" in ask("answer_out", said, ann)
    # Nobody said anything.
    assert f"missing input `{nobody}`" in ask("answer_out")


def test_the_engine_stops_when_two_files_get_other_people(
    program: Program, ask
) -> None:
    program.file("kin", RELATION, _yes("kin", "len(member_of_home) > 1"))
    out = _yes("out", "len(member_of_home) > 1 and kin")
    program.file("root", RELATION, out, imports=("kin",))
    program.map(outputs=("out", "kin"))
    both = [
        (f"{MANUAL}/{file}#relation.member_of_home", who)
        for file in ("root", "kin")
        for who in ("ann", "bo")
    ]
    assert ask("answer_out", members=both) == "holds"
    for output in ("answer_out", "answer_kin"):
        for part in (both[:2], both[:3]):
            assert "state_the_same_people_in_every_relation" in ask(
                output, members=part
            ) or STOP in ask(output, members=part)


# --- what the program can't stop is refused --------------------------------------------


def test_the_order_of_a_tax_unit_is_refused_with_the_relations_name(
    program: Program,
) -> None:
    people = _of("person_of_return", "TaxUnit", "Person")
    count = _rule("out", "TaxUnit", "Integer", "len(person_of_return)")
    program.file("root", people, count)
    program.map()
    assert program.reasons() == [
        f"people person_of_return: {MANUAL}/root#person_of_return names TaxUnit and "
        "Person in this order, which axiom-compose can't hand on to the engine, so "
        "the program can't count its people",
        f"reading {MANUAL}/root#out: it's about a TaxUnit, and the engine looks for "
        f"that among the Person entries of {MANUAL}/root#relation.person_of_return",
    ]


def test_a_count_on_somebody_elses_record_is_refused(program: Program) -> None:
    child = _of("child_of", "Person", "Person")
    program.file(
        "root",
        child,
        RELATION,
        _yes("parent", "len(child_of) > 0", entity="Person"),
        _yes("out", "count_where(member_of_home, parent) > 0"),
    )
    program.map()
    reasons = program.reasons()
    assert any("child_of relates two of one kind (Person)" in one for one in reasons)
    [reason] = [one for one in reasons if one.startswith("people")]
    assert reason.startswith(f"people child_of: {MANUAL}/root#parent counts the people")
    assert reason.endswith(
        "so the program has no place for its stop: ask for parent in a program about a "
        "Person, or let the page count in a relation of the Household"
    )


def test_an_answer_without_a_stop_for_its_kind_is_refused(program: Program) -> None:
    day = _rule("out", "Household", "Date", "if len(member_of_home) > 0: a else: b")
    program.file("root", RELATION, day)
    program.map()
    write_facts(program.root, {"a": ("Household", "date"), "b": ("Household", "date")})
    assert program.reasons() == [
        "output out: counts people, and the program has no stop for a Date"
    ]


ONLY = ": a program is only about AssistanceUnit, Family, Household, Person, SnapUnit, "
ONLY += "TanfUnit, TaxUnit"


@pytest.mark.parametrize(
    ("pair", "things"),
    [
        (("Payment", "Household"), "Payment"),
        (("Household", "Asset"), "Asset"),
        (("Person", "CoverageMonth"), "CoverageMonth"),
        (("QualityYear", "StateAgency"), "QualityYear and StateAgency"),
    ],
)
@pytest.mark.parametrize("read", [True, False])
def test_a_list_of_things_is_refused_wherever_it_is_loaded(
    program: Program, pair: tuple[str, str], things: str, read: bool
) -> None:
    program.file("bills", _of("bills", *pair))
    formula = "len(bills)" if read else "asked"
    program.file("home", _usd("home", formula), imports=("bills",))
    program.file("root", _usd("out", "home"), imports=("home",))
    program.map()
    assert (
        f"list bills: {MANUAL}/bills#bills is a list with {things}{ONLY}"
        in program.reasons()
    )


SAYS_NOTHING = "is a list, and its file doesn't say which two it relates"


@pytest.mark.parametrize(
    "body",
    [
        {"arity": 2},
        {"arity": 2, "arguments": ["Household"]},
        {"arity": 3, "arguments": ["Household", "Person", "Person"]},
        {"arity": 2, "arguments": ["Person", "Household"], "predicate": "other"},
    ],
)
@pytest.mark.usefixtures("with_filters")
def test_a_list_that_does_not_say_whom_it_relates_is_refused(
    program: Program, body: dict
) -> None:
    silent = {"name": "silent", "kind": "data_relation", "data_relation": body}
    program.file("root", silent, _usd("out", "asked"))
    program.map()
    [reason] = program.reasons()
    assert reason.startswith(f"list silent: {MANUAL}/root#silent {SAYS_NOTHING}")
    assert reason.endswith(ONLY)

    grown = {"name": "grown", "kind": "derived_relation", "derived_relation": body}
    grown["versions"] = [{"effective_from": "2026-01-01", "formula": "adult"}]
    program.file("root", grown, _usd("out", "asked"))
    [reason] = [one for one in program.reasons() if one.startswith("list")]
    assert reason.startswith(f"list grown: {MANUAL}/root#grown {SAYS_NOTHING}")


@pytest.mark.parametrize("entity", ["Asset", "Payment", "StateAgency"])
@pytest.mark.parametrize("formula", ["7", "price * 2"])
def test_no_output_rests_on_a_rule_about_a_thing(
    program: Program, entity: str, formula: str
) -> None:
    worth = _usd("worth", formula, entity=entity)
    program.file("root", worth, _usd("half", "worth / 2"), _usd("out", "half + 1"))
    program.map()
    write_facts(program.root, {**FACTS, "price": (entity, "amount")})
    why = (
        f"rule worth: {MANUAL}/root#worth is about {entity}, and an output rests on it"
    )
    assert program.reasons() == [
        f"name worth: {MANUAL}/root#half reads {MANUAL}/root#worth on Household, and "
        f"it's about {entity}: a read across entities needs an encoded aggregation",
        f"{why}{ONLY}",
    ]

    # Asked for itself, it is refused too. Loaded only, it changes nothing.
    program.map(outputs=("worth",))
    assert program.reasons() == [f"{why}{ONLY}"]
    program.file("root", worth, _usd("half", "worth / 2"), _usd("out", "asked + 1"))
    program.map()
    assert program.reasons() == []


def test_each_list_and_each_rule_about_a_thing_is_named(program: Program) -> None:
    # Three lists of one name, and two rules on the way to one output.
    pairs = {"one": "Payment", "two": "Asset", "root": "CoverageMonth"}
    for name in ("one", "two"):
        program.file(name, _of("bills", pairs[name], "Household"))
    program.file(
        "root",
        _of("bills", pairs["root"], "Household"),
        _usd("fee", "3", entity="Payment"),
        _usd("worth", "7", entity="Asset"),
        _usd("out", "fee + worth"),
        imports=("one", "two"),
    )
    program.map()
    reasons = program.reasons()
    lists = [
        f"list bills: {MANUAL}/{name}#bills is a list with {thing}{ONLY}"
        for name, thing in pairs.items()
    ]
    rules = [
        f"rule {name}: {MANUAL}/root#{name} is about {entity}, "
        f"and an output rests on it{ONLY}"
        for name, entity in (("fee", "Payment"), ("worth", "Asset"))
    ]
    assert set(reasons) >= {*lists, *rules}


def test_a_field_inside_len_is_no_read(program: Program) -> None:
    # The engine only counts the members there.
    worth = _usd("worth", "100", entity="Asset")
    count = _rule("out", "Household", "Integer", "len(member_of_home.worth)")
    program.file("root", RELATION, worth, count)
    program.map()
    assert program.reasons() == []
    [answer] = [
        entry
        for entry in program.assemble().spec["transformations"]
        if entry["name"] == "answer_out"
    ]
    assert "member_of_home_is_stated == 1" in answer["formula"]


@pytest.mark.usefixtures("with_filters")
def test_the_stop_stands_on_the_relation_that_somebody_states(program: Program) -> None:
    # Nobody left after the filter is an answer; nobody stated is none.
    adults = {
        "name": "grown_people",
        "kind": "derived_relation",
        "derived_relation": {
            "arity": 2,
            "source_relation": f"{MANUAL}/home#relation.member_of_home",
            "slot_entities": ["Person", "Household"],
        },
        "versions": [{"effective_from": "2026-01-01", "formula": "grown"}],
    }
    grown = _yes("grown", "adult", entity="Person")
    count = _rule("out", "Household", "Integer", "len(grown_people)")
    program.file("home", RELATION)
    program.file("root", adults, grown, count, imports=("home",))
    program.map()
    result = program.assemble()
    assert result.refusals == []
    [stated] = result.report["lists"]
    assert stated["fills"] == [f"{MANUAL}/home#relation.member_of_home"]

    # The engine keeps the filter's formula and drops its days.
    adults["versions"][0]["effective_to"] = "2026-06-30"
    program.file("root", adults, grown, count, imports=("home",))
    assert program.reasons() == [
        f"rule grown_people: {MANUAL}/root#grown_people is a filter with a last day, "
        "2026-06-30, and the engine goes on counting after it: the rule that counts "
        "has to name the last day"
    ]
    del adults["versions"][0]["effective_to"]

    adults["derived_relation"]["source_relation"] = f"{MANUAL}/gone#relation.other"
    program.file("root", adults, grown, count, imports=("home",))
    assert any("filters a relation that no loaded" in r for r in program.reasons())

    adults["derived_relation"].update(
        source_relation=f"{MANUAL}/home#relation.member_of_home",
        slot_entities=["Person", "TaxUnit"],
    )
    program.file("root", adults, grown, count, imports=("home",))
    assert any("don't relate the same two" in r for r in program.reasons())


def test_the_scripts_own_names_are_kept_for_it(program: Program) -> None:
    program.file("root", RELATION, _usd("out", "len(member_of_home) * asked"))
    program.map()
    write_facts(program.root, {**FACTS, "answer_out": ("Household", "amount")})
    assert program.reasons() == []
    program.file(
        "root",
        RELATION,
        _usd("out", "len(member_of_home) * asked"),
        _usd("aside", "answer_out"),
    )
    assert program.reasons() == [
        "scope answer_out: is a name that the script keeps for its own stops",
        f"reading {MANUAL}/root#aside: its version of 2026-01-01 reads answer_out "
        "(asked) for the assembler, and answer_out (a rule) for the engine",
    ]


def _everyones_lists(program: Program) -> None:
    """An output behind a list of everybody in two relations, and one of some people."""

    strikers = _of("striker_of_home", "Person", "Household")
    pay = (
        "sum(striker_of_home.counted_pay) if kin and len(member_of_home) > 1 else asked"
    )
    out = _usd("out", pay)
    program.file("kin", RELATION, _yes("kin", "len(member_of_home) > 1"))
    program.file("root", RELATION, strikers, out, imports=("kin",))
    program.map()


def test_the_scripts_own_rules_need_no_entry(program: Program) -> None:
    _everyones_lists(program)
    assert program.check() == []
    file = program.root / PROGRAM_FILE
    spec, built = (
        yaml.safe_load(file.read_bytes()),
        program_stand_in.stand_in(program.root, file),
    )
    names = {entry["name"] for entry in spec["transformations"]}
    assert len([name for name in names if name.endswith("_is_stated")]) == 3
    assert any(name.endswith("_is_one_list") for name in names)
    days = "2026-01-01", "2026-12-31"
    found = numbers_reached(built, spec["outputs"], *days)
    assert names & {one.item[1] for one in found if one.version.numbers}
    asked = entries.Asked(built, *days)
    sources = entries.Sources(program.root, {}.__getitem__)
    assert entries.to_cover(asked, found, sources) == ({}, [])
    assert versions_missing(built, spec["outputs"], *days) == []


def test_the_checks_of_a_list_that_may_be_empty_have_the_programs_days() -> None:
    strikers = People("strikers", "Household", ("x:one#relation.a",), "nobody_strikes")
    about = ("out", "x:one#out", "Household", "Judgment", "Month", None, "yes")
    answer = Answer(*about, (strikers,), "2026-01-01", "2026-09-01", "2026-09-30")
    days = {
        entry["name"]: (entry["effective_from"], entry["effective_to"])
        for entry in program_entries([answer])
        if entry["pattern"] == "derived_formula" and entry["formula"] != "0"
    }
    program = "2026-01-01", "2026-09-30"
    assert days == {
        "person_is_stated": program,
        "strikers_has_somebody": program,
        "strikers_has_nobody": program,
        "strikers_is_stated": program,
        "stated_in_strikers_once": program,
        "strikers_is_of_one_run": program,
        "answer_out": ("2026-01-01", "2026-09-01"),
    }


def test_a_list_of_two_relations_has_one_stop_more() -> None:
    people = People("people", "TaxUnit", ("x:one#relation.a", "x:two#relation.b"))
    about = ("out", "x:one#out", "TaxUnit", "Judgment", "Year", None, "yes")
    answer = Answer(*about, (people,), "2026-01-01", "2026-01-01", "2026-12-31")
    entries = {entry["name"]: entry for entry in program_entries([answer])}
    assert entries["stated_in_people_1"]["source_relation"] == "x:one#relation.a"
    assert entries["stated_in_people_2"]["source_relation"] == "x:two#relation.b"
    # Whoever is in the first relation is asked whether the second one has them too.
    both = entries["stated_in_people_1_and_2"]
    assert both["source_relation"] == "x:one#relation.a"
    assert both["predicate"] == "stated_in_people_2"
    # And everybody is asked, for each relation, on how many lists they are.
    theirs = entries["stated_in_people_2_by_person"]
    assert (theirs["entity"], theirs["current_slot"], theirs["related_slot"]) == (
        *("Person", 0, 1),
    )
    assert entries["stated_in_people_2_once"]["entity"] == "Person"
    assert entries["people_is_of_one_run"]["formula"] == (
        "if count_where(stated_in_people_1, stated_in_people_1_once) "
        "== len(stated_in_people_1) "
        "and count_where(stated_in_people_2, stated_in_people_2_once) "
        "== len(stated_in_people_2): 1 else: this_program_answers_one_tax_unit_in_each_run"
        "_so_ask_the_other_one_in_people_by_itself_with_its_own_answers"
    )
    assert entries["people_is_one_list"]["formula"] == (
        "if len(stated_in_people_1) == len(stated_in_people_2) "
        "and len(stated_in_people_1) == len(stated_in_people_1_and_2): 1 "
        "else: state_the_same_people_in_every_relation_of_people"
    )
    assert entries["answer_out"]["formula"] == (
        "people_is_stated == 1 and people_is_of_one_run == 1 "
        "and people_is_one_list == 1 and out"
    )
    stop = "state_the_people_of_this_tax_unit_also_if_there_are_no_children"
    days = {
        name: (entry["effective_from"], entry["effective_to"])
        for name, entry in entries.items()
        if entry["pattern"] == "derived_formula"
    }
    # A list has no days in the engine. The question who is on it has the program's.
    lists = [one for one in entries.values() if one["pattern"] == "derived_relation"]
    asked = [one["predicate"] for one in lists]
    assert asked == ["person_is_stated"] * 4 + ["stated_in_people_2"]
    assert not any("effective_to" in one for one in lists)
    # Each rule has two days, so that no engine reads it at any time.
    year, never = ("2026-01-01", "2026-12-31"), ("9999-12-31", "9999-12-31")
    assert days == {
        "person_is_stated": year,
        "people_is_stated": year,
        "stated_in_people_1_once": year,
        "stated_in_people_2_once": year,
        "people_is_of_one_run": year,
        "people_is_one_list": year,
        "answer_out": ("2026-01-01", "2026-01-01"),
        stop: never,
        "this_program_answers_one_tax_unit_in_each_run"
        "_so_ask_the_other_one_in_people_by_itself_with_its_own_answers": never,
        "state_the_same_people_in_every_relation_of_people": never,
    }
