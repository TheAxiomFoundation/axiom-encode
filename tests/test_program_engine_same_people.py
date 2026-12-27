"""A trial that is never merged: a check on who the people of two lists are.

The program looks at a list from the person's side too: on how many lists of the
second file does this person stand? The newer composer can write that.
"""

from __future__ import annotations

import pytest

from axiom_encode import program_stops
from tests.test_program_engine_persons import OLD_COMPOSER, ask  # noqa: F401

pytestmark = pytest.mark.skipif(OLD_COMPOSER, reason="needs current_slot, related_slot")
_AS_NOW = program_stops._stops


def _with_names(people, answer) -> list[dict]:
    entries = _AS_NOW(people, answer)
    if len(people.relations) < 2:
        return entries
    named, same, first = [], [], f"stated_in_{people.name}_1"
    holder = f"{people.holder.lower()}_is_there"
    there = program_stops._entry(holder, answer, "Judgment", "1 == 1")
    named.append(there | {"entity": people.holder})
    for index, relation in enumerate(people.relations[1:], 2):
        view, on_list = (
            f"lists_{index}_of_{people.name}",
            f"is_on_{people.name}_{index}",
        )
        named.append(
            {
                "pattern": "derived_relation",
                "name": view,
                "arity": 2,
                "source_relation": relation,
                "entity": program_stops.PERSON,
                "member_relation": f"holders_{view}",
                "predicate": holder,
                "slot_entities": [program_stops.PERSON, people.holder],
                "current_slot": 0,
                "related_slot": 1,
                "effective_from": answer.start,
                "source": program_stops._A_STOP,
            }
        )
        on = program_stops._entry(on_list, answer, "Judgment", f"len({view}) > 0")
        named.append(on | {"entity": program_stops.PERSON})
        same.append(f"count_where({first}, {on_list}) == len({first})")
    for entry in entries:
        if entry["name"] == f"{people.name}_is_one_list":
            condition, rest = entry["formula"].removeprefix("if ").split(":", 1)
            entry["formula"] = f"if {condition} and {' and '.join(same)}:{rest}"
    return [*entries[:-1], *named, entries[-1]]


@pytest.fixture(autouse=True)
def _names(monkeypatch):
    monkeypatch.setattr(program_stops, "_stops", _with_names)


def test_the_same_people_get_an_answer(ask) -> None:  # noqa: F811
    for own in ("ann bo cy", "cy bo ann"):
        assert ask("ann bo cy", own) == "103"


def test_as_many_others_stop(ask) -> None:  # noqa: F811
    same = "state_the_same_people_in_every_relation_of_people"
    for part, own in (("ann bo", "ann cy"), ("ann cy", "ann bo"), ("ann", "ann cy")):
        assert same in ask(part, own)
