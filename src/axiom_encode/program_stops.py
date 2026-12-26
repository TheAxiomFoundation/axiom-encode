"""The stops of an assembled program: no answer about people whom nobody stated.

The engine counts the people that somebody stated. Asked about a household of
which nobody is stated, it counts zero, and a zero can look like an answer:
nobody is barred, nobody has income. The rule here is closed. For each relation
of people that an answer counts, whatever its formulas do with the count, the
program stops unless at least one person is stated in it.

The entries below are the script's own. They connect no page with another and
say nothing about the law. For a relation ``member_of_home`` they are

* ``person_is_stated``: true for everybody;
* ``stated_in_member_of_home``: the people that somebody stated in it;
* a number that has no value before the year 9999. Its name is the sentence that
  the engine prints when it stops, because the engine has no other message;
* ``member_of_home_is_stated``: 1, or that number when nobody is stated;
* ``answer_<output>``: the page's answer, once every relation is stated.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PERSON = "Person"
#: The names under which a program gives its answers.
ANSWER = "answer_"
#: What the head of a program file says about them.
HEADER = (
    "# Ask this program for its answer_... outputs. A page's own rule can still be\n"
    "# asked by its full address, but then nothing stops an answer about a household\n"
    "# of which nobody is stated.\n"
)
SOURCE = "axiom-encode programs assemble"
_A_STOP = f"{SOURCE}: a stop, no rule of law"

_ALWAYS = "1900-01-01"
_NEVER = "9999-12-31"
_STATED = "person_is_stated"


@dataclass(frozen=True)
class People:
    """A relation of people that an answer counts."""

    module: str
    name: str
    #: Who has the people: a household, a tax unit.
    holder: str

    @property
    def ref(self) -> str:
        return f"{self.module}#relation.{self.name}"


@dataclass(frozen=True)
class Answer:
    """An output of a page, and the people that the way to it counts."""

    name: str
    #: The page's rule, with the address of its file.
    ref: str
    entity: str
    dtype: str
    period: str
    unit: str | None
    #: ``yes``: a judgment; ``truth``: a boolean value; ``number``: any amount.
    kind: str
    people: tuple[People, ...]


def _words(entity: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", entity).lower()


def _entry(name: str, answer: Answer, dtype: str, formula: str, **more: Any) -> dict:
    return {
        "pattern": "derived_formula",
        "name": name,
        "effective_from": _ALWAYS,
        "entity": answer.entity,
        "dtype": dtype,
        "period": answer.period,
        "source": _A_STOP,
        "formula": formula,
        **more,
    }


def _stop(people: People, label: str, answer: Answer) -> list[dict]:
    stated, checked = f"stated_in_{label}", f"{label}_is_stated"
    stop = (
        f"state_the_people_of_this_{_words(people.holder)}_in_{label}"
        "_also_if_there_are_no_children"
    )
    return [
        {
            "pattern": "derived_relation",
            "name": stated,
            "arity": 2,
            "source_relation": people.ref,
            "entity": people.holder,
            "member_relation": f"people_{stated}",
            "predicate": _STATED,
            "slot_entities": [PERSON, people.holder],
            "effective_from": _ALWAYS,
            "source": _A_STOP,
        },
        _entry(stop, answer, "Integer", "0", effective_from=_NEVER),
        _entry(checked, answer, "Integer", f"if len({stated}) > 0: 1 else: {stop}"),
    ]


def _answer(answer: Answer, labels: dict[People, str]) -> dict:
    checks = " and ".join(f"{labels[p]}_is_stated == 1" for p in answer.people)
    formula = answer.name
    if checks and answer.kind == "yes":
        formula = f"{checks} and {answer.name}"
    elif checks:
        nothing = "false" if answer.kind == "truth" else "0"
        formula = f"if {checks}: {answer.name} else: {nothing}"
    unit = {"unit": answer.unit} if answer.unit else {}
    source = f"{SOURCE}: the answer of {answer.ref}"
    return _entry(
        f"{ANSWER}{answer.name}", answer, answer.dtype, formula, source=source, **unit
    )


def program_entries(answers: Sequence[Answer]) -> list[dict[str, Any]]:
    """The entries of a program file: its stops, then its answers."""

    first: dict[People, Answer] = {}
    for answer in answers:
        for people in answer.people:
            first.setdefault(people, answer)
    ordered = sorted(first, key=lambda people: (people.name, people.module))
    names = [people.name for people in ordered]
    labels = {
        people: people.name
        if names.count(people.name) == 1
        else f"{people.name}_{names[: index + 1].count(people.name)}"
        for index, people in enumerate(ordered)
    }
    entries = []
    if ordered:
        everybody = _entry(_STATED, first[ordered[0]], "Judgment", "true")
        entries.append({**everybody, "entity": PERSON})
    for people in ordered:
        entries += _stop(people, labels[people], first[people])
    return entries + [_answer(answer, labels) for answer in answers]
