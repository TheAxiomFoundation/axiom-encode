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

STOP = (
    "state_the_people_of_this_household_in_member_of_home_also_if_there_are_no_children"
)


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
    assert program.assemble().report["stops"] == [
        f"{MANUAL}/root#relation.member_of_home"
    ]


def test_an_entry_that_is_no_stop_is_refused(program: Program) -> None:
    _forms(program)
    assert program.check() == []
    path = program.root / PROGRAM_FILE
    text = path.read_text()
    path.write_text(text.replace("1900-01-01", "1901-01-01", 1))
    failures = program.checked()
    assert any("a rule of its own, 'person_is_stated'" in f for f in failures)


def test_the_engine_stops_when_nobody_is_stated(
    program: Program, tmp_path: Path, real_engine, real_composer
) -> None:
    _forms(program)
    assert program.check() == []
    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"
    for command in (
        [
            *(real_composer, program.root / PROGRAM_FILE, "-o", composed),
            *("--rulespec-root", program.root),
        ],
        [
            *(real_engine.binary, "compile-composed", "--program", composed),
            *("--rulespec-root", program.root, "--output", artifact),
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
    month = {"start": "2026-01-01", "end": "2026-01-31"}

    def ask(output: str, people: dict[str, tuple[bool, str]]) -> str:
        inputs = [
            {
                "name": f"{MANUAL}/root#input.{name}",
                "entity": "Person",
                "entity_id": who,
                "interval": month,
                "value": {"kind": kind, "value": value},
            }
            for who, (adult, pay) in people.items()
            for name, kind, value in (
                ("adult", "bool", adult),
                ("counted_pay", "decimal", pay),
            )
        ]
        relations = [
            {
                "name": f"{MANUAL}/root#relation.member_of_home",
                "tuple": [who, "home"],
                "interval": month,
            }
            for who in people
        ]
        request = {
            "mode": "explain",
            "dataset": {"inputs": inputs, "relations": relations},
            "queries": [
                {
                    "entity_id": "home",
                    "period": {"period_kind": "month", **month},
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
        return str(value.get("outcome") or value["value"]["value"])

    for name in FORMS:
        page = f"{MANUAL}/root#{name}"
        for people in (
            {"ann": (True, "300")},
            {"bo": (False, "0"), "cy": (True, "2000")},
        ):
            assert ask(f"answer_{name}", people) == ask(page, people), name
        # The page's own rule answers about nobody; the program doesn't.
        assert ask(page, {}) in ("holds", "1000", "0"), name
        assert STOP in ask(f"answer_{name}", {}), name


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
    assert reason.endswith("so the program has no place for its stop")


def test_an_answer_without_a_stop_for_its_kind_is_refused(program: Program) -> None:
    day = _rule("out", "Household", "Date", "if len(member_of_home) > 0: a else: b")
    program.file("root", RELATION, day)
    program.map()
    write_facts(program.root, {"a": ("Household", "date"), "b": ("Household", "date")})
    assert program.reasons() == [
        "output out: counts people, and the program has no stop for a Date"
    ]


def test_a_count_of_payments_needs_no_stop(program: Program) -> None:
    bills = _of("bill_of_home", "Payment", "Household")
    program.file("root", bills, _usd("out", "sum(bill_of_home.price)"))
    program.map()
    write_facts(program.root, {"price": ("Payment", "amount")})
    result = program.assemble()
    assert result.refusals == []
    assert result.report["stops"] == []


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
    assert result.report["stops"] == [f"{MANUAL}/home#relation.member_of_home"]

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


def test_two_relations_of_one_name_have_two_stops() -> None:
    one, two = (
        People("x:one", "people", "TaxUnit"),
        People("x:two", "people", "TaxUnit"),
    )
    answer = Answer(
        "out", "x:one#out", "TaxUnit", "Judgment", "Year", None, "yes", (two, one)
    )
    entries = {entry["name"]: entry for entry in program_entries([answer])}
    assert entries["stated_in_people_1"]["source_relation"] == "x:one#relation.people"
    assert entries["stated_in_people_2"]["source_relation"] == "x:two#relation.people"
    assert entries["answer_out"]["formula"] == (
        "people_2_is_stated == 1 and people_1_is_stated == 1 and out"
    )
    assert any(
        name.startswith("state_the_people_of_this_tax_unit_in_") for name in entries
    )
