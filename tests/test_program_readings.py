"""The engine has to read each rule of a program's files as the assembler has read it."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode.program_compiled import Program as Compiled
from tests import program_stand_in
from tests.program_stand_in import (
    with_filters,  # noqa: F401
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    MANUAL,
    RELATION,
    Program,
    _usd,
    _yes,
)

HERE = f"reading {MANUAL}/root#out: "
HOME = f"{MANUAL}/root#relation.member_of_home"


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    out = _usd("out", "asked + cap")
    old = {"effective_from": "2020-01-01", "effective_to": "2025-12-31"}
    out["versions"].insert(0, {**old, "formula": "asked"})
    cap = _rule("cap", None, "Money", "5", kind="parameter", unit="USD")
    pay = _usd("pay", "sum(member_of_home.counted_pay)")
    # For the engine, a parameter that is worked out is a derived rule.
    double = _rule("double", None, "Money", "cap * 2", kind="parameter", unit="USD")
    made.file("root", out, cap, _usd("aside", "asked"), RELATION, pay, double)
    made.map()
    return made


def _reads(program: Program, monkeypatch, change: Callable[[dict], None]) -> list[str]:
    """What is refused if the engine reads the files in another way."""

    def made(compiled: dict) -> Compiled:
        tables = compiled["program"]
        change(
            {
                one["name"].rpartition(".")[2]: one
                for table in ("derived", "parameters", "relations")
                for one in tables[table]
            }
        )
        for table in ("derived", "parameters"):
            tables[table] = [one for one in tables[table] if "gone" not in one]
        for one in tables["derived"]:
            if one["versions"]:
                one["expr"] = one["versions"][-1]["expr"]
        return Compiled(compiled)

    monkeypatch.setattr(program_stand_in, "Program", made)
    return program.reasons()


def _asks(name: str, *more: dict) -> dict:
    return {"kind": "add", "items": [{"kind": "input", "name": name}, *more]}


def test_two_equal_readings_are_no_reason(program: Program, monkeypatch) -> None:
    assert _reads(program, monkeypatch, lambda rules: None) == []


def _another_name(rules: dict) -> None:
    last = rules["out"]["versions"][-1]
    last["expr"] = {"kind": "add", "items": [last["expr"], _asks("case")]}


def _another_kind(rules: dict) -> None:
    rules["out"]["versions"][-1]["expr"] = _asks("cap", _asks("asked"))


def _one_name_less(rules: dict) -> None:
    rules["out"]["versions"][-1]["expr"] = _asks("asked")


def _an_older_version(rules: dict) -> None:
    rules["out"]["versions"][0]["expr"] = _asks("other", _asks("asked"))


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (
            _another_name,
            "its version of 2026-01-01 reads nothing for the assembler, and case (asked) "
            "for the engine",
        ),
        (
            _another_kind,
            "its version of 2026-01-01 reads cap (a rule) for the assembler, and cap "
            "(asked) for the engine",
        ),
        (
            _one_name_less,
            "its version of 2026-01-01 reads cap (a rule) for the assembler, and nothing "
            "for the engine",
        ),
        (
            _an_older_version,
            "its version of 2020-01-01 reads nothing for the assembler, and other (asked) "
            "for the engine",
        ),
        (
            lambda rules: rules["out"]["versions"].pop(0),
            "its versions are 2020-01-01 to 2025-12-31; 2026-01-01 to no last day for the "
            "assembler, and 2026-01-01 to no last day for the engine",
        ),
        (
            lambda rules: rules["out"]["versions"][0].pop("effective_to"),
            "its versions are 2020-01-01 to 2025-12-31; 2026-01-01 to no last day for the "
            "assembler, and 2020-01-01 to no last day; 2026-01-01 to no last day for the "
            "engine",
        ),
        *(
            (
                lambda rules, what=what, now=now: rules["out"].update({what: now}),
                f"its {what} is {ours} for the assembler, and {theirs} for the engine",
            )
            for what, now, ours, theirs in (
                ("entity", "Person", "Household", "Person"),
                ("entity", "Scalar", "Household", "none"),
                ("period", "Year", "Month", "Year"),
                ("unit", None, "USD", "none"),
            )
        ),
        (
            lambda rules: rules["out"].update(id=f"{MANUAL}/other#out"),
            f"the engine has it under the address {MANUAL}/other#out",
        ),
    ],
)
def test_another_reading_refuses_the_program(
    program: Program, monkeypatch, change: Callable, why: str
) -> None:
    assert _reads(program, monkeypatch, change) == [HERE + why]


def test_a_rule_that_the_engine_does_not_have_is_named(
    program: Program, monkeypatch
) -> None:
    # Nothing reads it. It's compared all the same.
    refused = _reads(program, monkeypatch, lambda rules: rules["aside"].update(gone=1))
    assert refused == [
        f"reading {MANUAL}/root#aside: the engine has no rule of this name"
    ]


def test_the_record_that_a_name_is_read_on_counts(
    program: Program, monkeypatch
) -> None:
    def on_the_home(rules: dict) -> None:
        rules["pay"]["versions"][-1]["expr"] = _asks("counted_pay")

    assert _reads(program, monkeypatch, on_the_home) == [
        f"reading {MANUAL}/root#pay: its version of 2026-01-01 reads counted_pay (asked "
        f"of each {HOME}), {HOME} (a relation) for the assembler, and counted_pay "
        "(asked) for the engine"
    ]


def test_both_have_the_same_relations(program: Program, monkeypatch) -> None:
    child = f"{MANUAL}/root#relation.child_of_home"

    def renamed(rules: dict) -> None:
        name = rules["member_of_home"]["name"] = child
        rules["pay"]["versions"][-1]["expr"]["relation"] = name

    assert _reads(program, monkeypatch, renamed) == [
        f"reading {MANUAL}/root#pay: its version of 2026-01-01 reads counted_pay (asked "
        f"of each {HOME}), {HOME} (a relation) for the assembler, and counted_pay (asked "
        f"of each {child}), {child} (a relation) for the engine",
        f"reading {HOME}: the engine has no such relation",
        f"reading {child}: the engine has it among its relations, and no file states it",
    ]


def test_a_relation_with_the_name_of_a_rule_is_seen(
    program: Program, monkeypatch
) -> None:
    def another(compiled: dict) -> Compiled:
        compiled["program"]["relations"].append({"name": "cap", "arity": 2})
        return Compiled(compiled)

    monkeypatch.setattr(program_stand_in, "Program", another)
    assert program.reasons() == [
        "reading cap: the engine has it among its relations, and no file states it"
    ]


def _two_homes(program: Program, relation: dict = RELATION) -> None:
    """Another file has a list of the same name."""

    people = _usd("people_pay", "sum(member_of_home.counted_pay)")
    program.file("kin", relation, people)
    program.map(roots=("root", "kin"))


def test_two_plain_lists_of_one_name_are_compared_by_their_addresses(
    program: Program, monkeypatch
) -> None:
    _two_homes(program)
    kin = HOME.replace("/root#", "/kin#")

    def the_other(rules: dict) -> None:
        rules["pay"]["versions"][-1]["expr"]["relation"] = kin

    assert _reads(program, monkeypatch, lambda rules: None) == []
    assert _reads(program, monkeypatch, the_other) == [
        f"reading {MANUAL}/root#pay: its version of 2026-01-01 reads counted_pay (asked "
        f"of each {HOME}), {HOME} (a relation) for the assembler, and counted_pay (asked "
        f"of each {kin}), {kin} (a relation) for the engine"
    ]


def _filter_of(name: str) -> dict:
    body = {"arity": 2, "source_relation": HOME}
    body |= {"slot_entities": ["Person", "Household"]}
    versions = [{"effective_from": "2026-01-01", "formula": "adult"}]
    kind = {"kind": "derived_relation", "derived_relation": body}
    return {"name": name, **kind, "versions": versions}


@pytest.mark.usefixtures("with_filters")
def test_two_lists_of_one_name_are_refused_if_one_is_a_filter(program: Program) -> None:
    _two_homes(program, _filter_of("member_of_home"))
    kin = HOME.replace("/root#", "/kin#")
    assert (
        f"scope member_of_home: {kin} and {HOME} have one name, and one of them is a "
        "filter: it needs a name of its own"
    ) in program.reasons()


KIN = f"{MANUAL}/kin#relation.kin"


@pytest.mark.parametrize(
    ("formula", "differs"),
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
        # The engine keeps each of these as a parameter, and no member has one.
        (
            "sum(kin.half)",
            f"reads half (a rule of each {KIN}), {KIN} (a relation) for the assembler, "
            "and half (asked of each kin), kin (a relation) for the engine",
        ),
        (
            "sum(kin.yes_of_all)",
            f"reads {KIN} (a relation), yes_of_all (a rule of each {KIN}) for the "
            "assembler, and kin (a relation), yes_of_all (asked of each kin) for the "
            "engine",
        ),
        (
            "sum(kin.text_of_all)",
            f"reads text_of_all (a rule of each {KIN}), {KIN} (a relation) for the "
            "assembler, and kin (a relation), text_of_all (asked of each kin) for the "
            "engine",
        ),
    ],
)
def test_a_list_of_an_imported_file_is_compared_by_its_address(
    program: Program, formula: str, differs: str | None
) -> None:
    """The engine finds it only if a rule of an imported file is added up. Otherwise it
    counts a list that no file has."""

    kin_pay = _usd("kin_pay", "asked", entity="Person")
    literals = {"half": "0.5", "yes_of_all": "true", "text_of_all": "'a'"}
    plain = [
        _rule(name, None, "Rate", made, kind="parameter")
        for name, made in literals.items()
    ]
    program.file("kin", {**RELATION, "name": "kin"}, kin_pay, *plain)
    adds = _usd("adds", formula)
    program.file("root", _usd("out", "asked"), adds, imports=("kin#kin",))
    assert program.reasons() == (
        []
        if differs is None
        else [
            f"reading {MANUAL}/root#adds: its version of 2026-01-01 {differs}",
            "reading kin: the engine has it among its relations, and no file states it",
        ]
    )


def test_the_engine_has_to_look_on_the_readers_side_of_a_list(
    program: Program,
) -> None:
    """It takes the second entry for the reader. Here a person asks for the home."""

    share = _usd("share", "sum(member_of_home.asked)", entity="Person")
    program.file("root", RELATION, _usd("out", "sum(member_of_home.share)"), share)
    assert program.reasons() == [
        f"reading {MANUAL}/root#share: it's about a Person, and the engine looks for "
        f"that among the Household entries of {HOME}"
    ]
    # Nothing rests on it here.
    program.file("root", RELATION, _usd("out", "len(member_of_home) * asked"), share)
    assert program.reasons() == []


@pytest.mark.usefixtures("with_filters")
def test_a_list_that_only_a_filters_rule_counts_is_looked_at_too(
    program: Program,
) -> None:
    ok = _yes("ok", "count_where(member_of_home, adult) > 0", entity="Person")
    grown = _filter_of("grown")
    grown["versions"][0]["formula"] = "ok"
    program.file("root", RELATION, grown, ok, _yes("out", "len(grown) > 0"))
    side = (
        f"reading {MANUAL}/root#ok: it's about a Person, and the engine looks for that "
        f"among the Household entries of {HOME}"
    )
    assert side in program.reasons()


@pytest.mark.usefixtures("with_filters")
@pytest.mark.parametrize("slots", [(1, 0), (0, 0), (1, 1), (0, 1)])
def test_the_engine_has_to_take_the_right_entries_of_a_list(
    program: Program, monkeypatch, slots: tuple[int, int]
) -> None:
    """For a count, and for a filter."""

    grown = _filter_of("grown")
    grown["versions"][0]["formula"] = "grown_up"
    grown_up = _yes("grown_up", "adult", entity="Person")
    pay = _usd("pay", "sum(member_of_home.counted_pay)")
    out = _usd("out", "pay * len(grown)")
    program.file("root", RELATION, grown, grown_up, pay, out)
    current, related = slots
    turned = {"current_slot": current, "related_slot": related}
    counts = f"the engine takes the entries {current} and {related} of {HOME}"
    if slots == (0, 1):
        counts = (
            "it's about a Household, and the engine looks for that among the Person "
        )
        counts += f"entries of {HOME}"
    filters = f"the engine takes the entries {current} and {related} of its list, and "
    filters += "not 1 and 0"
    for name, part, address, why in (
        ("pay", lambda rule: rule["versions"][-1]["expr"], "pay", counts),
        ("grown", lambda rule: rule["derivation"], "relation.grown", filters),
    ):
        refused = _reads(
            program, monkeypatch, lambda rules: part(rules[name]).update(turned)
        )
        said = [f"reading {MANUAL}/root#{address}: {why}"]
        assert refused == ([] if slots == (1, 0) else said)


OTHER = f"{MANUAL}/root#relation.other"


@pytest.mark.usefixtures("with_filters")
@pytest.mark.parametrize(
    ("change", "why"),
    [
        (lambda grown: None, None),
        (
            lambda grown: grown["derivation"].update(source_relation=OTHER),
            f"it filters {HOME} for the assembler, and {OTHER} for the engine",
        ),
        (
            lambda grown: grown["derivation"].update(predicate=_asks("case")),
            "its formula reads adult (asked) for the assembler, and case (asked) for the "
            "engine",
        ),
        (
            lambda grown: grown.pop("derivation"),
            "it's a filter for the assembler alone",
        ),
    ],
)
def test_a_filter_is_compared_too(
    program: Program, monkeypatch, change: Callable, why: str | None
) -> None:
    lists = RELATION, {**deepcopy(RELATION), "name": "other"}, _filter_of("grown")
    program.file("root", _usd("out", "asked"), *lists)
    refused = _reads(program, monkeypatch, lambda rules: change(rules["grown"]))
    grown = f"reading {MANUAL}/root#relation.grown: "
    assert refused == ([] if why is None else [grown + why])


def test_the_older_engine_may_drop_one_first_day(program: Program, monkeypatch) -> None:
    def undated(name: str) -> Callable[[dict], None]:
        return lambda rules: rules[name].update(versions=[])

    # One version without a last day: that engine writes no first day.
    for name in ("aside", "double"):
        assert _reads(program, monkeypatch, undated(name)) == []
    [reason] = _reads(program, monkeypatch, undated("out"))
    assert reason.startswith(f"{HERE}its versions are 2020-01-01 to 2025-12-31; ")
    assert reason.endswith("and no first day to no last day for the engine")


def test_nothing_else_may_lose_a_day(program: Program, monkeypatch) -> None:
    """Not a rule with a last day, and not a parameter."""

    aside = _usd("aside", "asked")
    aside["versions"][0]["effective_to"] = "2026-12-31"
    cap = _rule("cap", None, "Money", "5", kind="parameter", unit="USD")
    program.file("root", _usd("out", "asked + cap"), cap, aside)

    def undated(rules: dict) -> None:
        rules["aside"].update(versions=[])
        rules["cap"]["versions"][0]["effective_from"] = "2026-02-01"

    assert _reads(program, monkeypatch, undated) == [
        f"reading {MANUAL}/root#cap: its versions are 2026-01-01 to no last day for the "
        "assembler, and 2026-02-01 to no last day for the engine",
        f"reading {MANUAL}/root#aside: its versions are 2026-01-01 to 2026-12-31 for the "
        "assembler, and no first day to no last day for the engine",
    ]
