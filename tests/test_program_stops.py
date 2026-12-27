"""An assembled program stops when it is asked about people whom nobody stated.

Made-up files with made-up names. Whatever a formula does with a count of people,
the program answers through a stop of the script's own.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_stops import Answer, People, program_entries
from tests.process_limits import HANG_TIMEOUT_SECONDS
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
    assert (
        "nothing stops an answer about a household\n# of which nobody is stated" in text
    )
    spec = yaml.safe_load(text)
    assert spec["outputs"] == [f"answer_{name}" for name in FORMS]
    entries = {entry["name"]: entry for entry in spec["transformations"]}
    assert sorted(entries) == sorted(
        [
            "person_is_stated",
            "stated_in_member_of_home",
            STOP,
            "member_of_home_is_stated",
            *spec["outputs"],
        ]
    )
    for name, rule in FORMS.items():
        formula = entries[f"answer_{name}"]["formula"]
        assert "member_of_home_is_stated == 1" in formula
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
    path.write_text(text.replace("1900-01-01", "1901-01-01", 1))
    failures = program.checked()
    assert any("a rule of its own, 'person_is_stated'" in f for f in failures)


MONTH = {"start": "2026-01-01", "end": "2026-01-31"}


@pytest.fixture
def ask(program: Program, tmp_path: Path, real_engine, real_composer):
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
            made = run(
                real_composer, program.root / PROGRAM_FILE, "-o", composed, *root
            )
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
    [reason] = program.reasons()
    assert reason == (
        f"people person_of_return: {MANUAL}/root#person_of_return names TaxUnit and "
        "Person in this order, which axiom-compose can't hand on to the engine, so "
        "the program can't count its people"
    )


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
    [reason] = program.reasons()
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


@pytest.mark.parametrize("thing", ["Asset", "CoverageMonth", "Payment"])
@pytest.mark.parametrize("formula", ["sum({}.price)", "len({}) * 10"])
def test_a_list_of_things_is_refused(program: Program, thing: str, formula) -> None:
    bills = _of("bill_of_home", thing, "Household")
    program.file("root", bills, _usd("out", formula.format("bill_of_home")))
    program.map()
    write_facts(program.root, {"price": (thing, "amount")})
    assert program.reasons() == [
        f"people bill_of_home: {MANUAL}/root#out reads a list of {thing} of a "
        "Household. The engine takes a list that nobody gave for an empty one, and the "
        "program has no stop for that yet"
    ]


def _filter(name: str, source: str, formula: str, *pair: str) -> dict:
    return {
        "name": name,
        "kind": "derived_relation",
        "derived_relation": {
            "arity": 2,
            "source_relation": source,
            "slot_entities": list(pair),
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }


def _reads_things(program: Program) -> str:
    """The one refusal, and that it is the one for a list of things."""

    [reason] = program.reasons()
    assert "The engine takes a list that nobody gave for an empty one" in reason
    return reason.partition(". The engine takes")[0]


def test_a_list_of_things_is_refused_wherever_it_is_read(program: Program) -> None:
    # The list of a person, behind a filter, two imports away from the output.
    bills = _of("bill_of_person", "Payment", "Person")
    late = _filter("late_bill", "bill_of_person", "price > 10", "Payment", "Person")
    owes = _yes("owes", "len(late_bill) > 0", entity="Person")
    program.file("bills", bills, late, owes)
    program.file("middle", _yes("late", "owes", entity="Person"), imports=("bills",))
    out = _yes("out", "count_where(member_of_home, late) > 0")
    program.file("root", RELATION, out, imports=("middle",))
    program.map()
    write_facts(program.root, {"price": ("Payment", "amount")}, program.lists())
    assert _reads_things(program) == (
        f"people late_bill: {MANUAL}/bills#owes reads a list of Payment of a Person"
    )


@pytest.mark.parametrize("thing", ["Asset", "CoverageMonth", "Payment"])
def test_the_things_of_somebody_on_the_list_are_a_list_too(
    program: Program, thing: str
) -> None:
    # Whoever is among the payees of a payment has that one, and maybe others.
    payees = _of("payees", "Person", thing)
    multiple = _yes("multiple", "len(payees) > 1", entity="Person")
    out = _yes("out", "count_where(payees, multiple) > 0", entity=thing)
    program.file("root", payees, multiple, out)
    program.map()
    assert _reads_things(program) == (
        f"people payees: {MANUAL}/root#multiple reads a list of {thing} of a Person"
    )


@pytest.mark.parametrize(
    ("formula", "odd"),
    [
        # Another function on a list, or one that the pinned engines read differently.
        ("if asked: min_where(member_of_home, pay, adult) else: 0", "member_of_home"),
        ("if asked: max_where(member_of_home, pay, adult) else: 0", "member_of_home"),
        ("only_related(member_of_home, pay)", "member_of_home"),
        ("len(member_of_home.pay)", "len"),
        ("count_where(member_of_home, not adult)", "count_where"),
        ("sum_where(member_of_home, pay)", "sum_where"),
        ("sum(pay)", "sum"),
        ("len(None)", "None"),
        # One name has one meaning.
        ("sum(member_of_home.paid)", "paid"),
        ("count_where(member_of_home, paid)", "paid"),
        ("if paid == true: 1 else: 0", "paid"),
        # A word that the tree of the formula doesn't show, or shows as something else.
        ("if case > 0: 1 else: 0", "case"),
        ("match 0:\n    size => 1\n    _ => 0", "size"),
        ("size/rooms + 1", "size/rooms"),
        ("null + 1", "null"),
    ],
)
def test_a_formula_has_only_what_the_program_knows(
    program: Program, formula: str, odd: str
) -> None:
    paid = _of("paid", "Payment", "Person")
    helpers = [
        _rule(name, "Household", "Integer", "len(member_of_home)")
        for name in ("case", "size", "rooms")
    ]
    out = _rule("out", "Household", "Integer", formula)
    program.file("root", RELATION, paid, *helpers, out)
    program.map()
    refused = [why for why in program.reasons() if why.startswith("rule out: ")]
    assert len(refused) == 1
    assert f"has the word {odd}, " in refused[0] or f"has {odd} otherwise" in refused[0]


@pytest.mark.parametrize(
    "formula", ["len(payees) > 1", "payees", "count_where(payees, adult) > 1"]
)
def test_a_filter_asks_about_no_list(program: Program, formula: str) -> None:
    payees = _of("payees", "Person", "Payment")
    some = _filter("some", "payees", formula, "Person", "Payment")
    program.file("root", payees, some, _yes("out", "len(some) > 0", entity="Payment"))
    program.map()
    assert any(
        why.startswith(f"rule some: {MANUAL}/root#some has ") and " in a filter" in why
        for why in program.reasons()
    )


def test_an_answer_about_one_thing_reads_no_list(program: Program) -> None:
    program.file("root", _usd("out", "price * 2", entity="Payment"))
    program.map()
    write_facts(program.root, {"price": ("Payment", "amount")})
    assert program.reasons() == []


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
        "versions": [{"effective_from": "2026-01-01", "formula": "adult"}],
    }
    count = _rule("out", "Household", "Integer", "len(grown_people)")
    program.file("home", RELATION)
    program.file("root", adults, count, imports=("home",))
    program.map()
    result = program.assemble()
    assert result.refusals == []
    [stated] = result.report["lists"]
    assert stated["fills"] == [f"{MANUAL}/home#relation.member_of_home"]

    # The engine keeps the filter's formula and drops its days.
    adults["versions"][0]["effective_to"] = "2026-06-30"
    program.file("root", adults, count, imports=("home",))
    assert program.reasons() == [
        f"rule grown_people: {MANUAL}/root#grown_people is a filter with a last day, "
        "2026-06-30, and the engine goes on counting after it: the rule that counts "
        "has to name the last day"
    ]
    del adults["versions"][0]["effective_to"]

    adults["derived_relation"]["source_relation"] = f"{MANUAL}/gone#relation.other"
    program.file("root", adults, count, imports=("home",))
    assert any("filters a relation that no loaded" in r for r in program.reasons())

    adults["derived_relation"].update(
        source_relation=f"{MANUAL}/home#relation.member_of_home",
        slot_entities=["Person", "TaxUnit"],
    )
    program.file("root", adults, count, imports=("home",))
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
        "scope answer_out: is a name that the script keeps for its own stops"
    ]


def test_a_list_of_two_relations_has_one_stop_more() -> None:
    people = People("people", "TaxUnit", ("x:one#relation.a", "x:two#relation.b"))
    answer = Answer(
        "out", "x:one#out", "TaxUnit", "Judgment", "Year", None, "yes", (people,)
    )
    entries = {entry["name"]: entry for entry in program_entries([answer])}
    assert entries["stated_in_people_1"]["source_relation"] == "x:one#relation.a"
    assert entries["stated_in_people_2"]["source_relation"] == "x:two#relation.b"
    assert entries["people_is_one_list"]["formula"] == (
        "if len(stated_in_people_1) == len(stated_in_people_2): 1 "
        "else: state_the_same_people_in_every_relation_of_people"
    )
    assert entries["answer_out"]["formula"] == (
        "people_is_stated == 1 and people_is_one_list == 1 and out"
    )
    assert "state_the_people_of_this_tax_unit_also_if_there_are_no_children" in entries
