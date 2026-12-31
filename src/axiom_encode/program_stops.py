"""The stops of an assembled program: no answer about people whom nobody stated.

The engine counts the people that somebody stated. Asked about a household of
which nobody is stated, it counts zero, and a zero can look like an answer:
nobody is barred, nobody has income. The rule here is closed. For each relation
of people that an answer counts, whatever its formulas do with the count, the
checkout names the list that fills it (``program_facts``), and the program stops
unless that list was stated.

The entries below are the script's own. They connect no page with another and
say nothing about the law. The engine has no message of its own for a stop. So a
stop is a number that has no value before the year 9999, and its name is the
sentence that the engine prints. Each rule has a first and a last day, because an engine
may forget the days of a rule with one version that has no last day, and a stop without
its day is 0 at any time. A list has no days in the engine. It takes in whoever
``person_is_stated`` holds for, and that rule has the days. For a list ``people`` they are

* ``person_is_stated``: true for everybody;
* ``stated_in_people``: the people that somebody stated in its relation;
* ``people_is_stated``: 1, or a stop. A list of everybody stops when nobody is
  stated: a household has at least one person. A list of some people, such as
  strikers, may be empty, and then the household has to say so with the fact that
  the list names. It stops when nobody is stated and that fact is no, and also when
  somebody is stated and the fact is yes. The engine itself stops when the fact is
  missing;
* ``people_is_of_one_run``: 1, or a stop when somebody on the list is also on the one of
  another household for the whole period that is asked. A fact about a person, such as
  whether the person takes part, can be about one household only.
  ``stated_in_people_by_person`` has the households of a person, and
  ``stated_in_people_once`` says that it's only one. No rule can count all households of
  a run, because a formula sees only what hangs on its own record. So whoever calls the
  program gives it one in each run, and its head says so;
* ``people_is_one_list``: only if the list fills several relations of the program:
  1, or a stop when they don't hold the same people;
* ``stated_in_people_1_and_2``: who is in the first relation and in the second one of
  the same household. If these are as many people as each of the two holds, both hold
  the same ones;
* ``answer_<output>``: the page's answer, once every list is stated. It begins on the
  program's first day and ends with the last one on which its month or year can begin.
  Other months get no answer: the amounts behind it may be those of another year.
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
    "# A page's own rule can still be asked by its full address, but then nothing stops\n"
    "# an answer about a household of which nobody is stated. Leave the program's own\n"
    "# lists, stated_in_..., alone: people who are given there aren't checked.\n"
    "# Give the program one household (or tax unit) in each run, and nobody of another one.\n"
    "# Answer the questions about its people for that one: some of them are about it. The\n"
    "# program stops only if somebody on a list is on the same list of another one too, at\n"
    "# the same time. It can't see any other mix.\n"
    "# Ask this program for these outputs, each for just such a period:\n"
)
SOURCE = "axiom-encode programs assemble"
_A_STOP = f"{SOURCE}: a stop, no rule of law"
AN_ANSWER = f"{SOURCE}: the answer of "

_NEVER = "9999-12-31"
_STATED = "person_is_stated"


@dataclass(frozen=True)
class People:
    """A list of people, and the relations of the program that it fills."""

    name: str
    #: Who has the people: a household, a tax unit.
    holder: str
    relations: tuple[str, ...]
    #: The fact that says that nobody is on the list; ``None``: it holds everybody.
    nobody: str | None = None

    @property
    def checks(self) -> tuple[str, ...]:
        one = (f"{self.name}_is_one_list",) if len(self.relations) > 1 else ()
        return (f"{self.name}_is_stated", f"{self.name}_is_of_one_run", *one)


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
    #: The first and last day on which a period that it answers for can begin.
    start: str
    end: str
    #: The program's last day.
    until: str


def _words(entity: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", entity).lower()


def _entry(name: str, answer: Answer, dtype: str, formula: str, **more: Any) -> dict:
    return {
        "pattern": "derived_formula",
        "name": name,
        "effective_from": answer.start,
        "effective_to": answer.until,
        "entity": answer.entity,
        "dtype": dtype,
        "period": answer.period,
        "source": _A_STOP,
        "formula": formula,
        **more,
    }


def _never(name: str, answer: Answer) -> dict:
    """The number without a value whose name says why the program stops."""

    days = {"effective_from": _NEVER, "effective_to": _NEVER}
    return _entry(name, answer, "Integer", "0", **days)


def _stops(people: People, answer: Answer) -> list[dict]:
    """The entries that check one list."""

    several = len(people.relations) > 1
    stated = [
        f"stated_in_{people.name}{f'_{index}' if several else ''}"
        for index, _ in enumerate(people.relations, 1)
    ]
    in_both = {
        f"{stated[0]}_and_{index}": name for index, name in enumerate(stated[1:], 2)
    }

    def those(name: str, relation: str, predicate: str, **more: Any) -> dict:
        return {
            "pattern": "derived_relation",
            "name": name,
            "arity": 2,
            "source_relation": relation,
            "entity": people.holder,
            "member_relation": f"people_{name}",
            "predicate": predicate,
            "slot_entities": [PERSON, people.holder],
            "effective_from": answer.start,
            "source": _A_STOP,
            **more,
        }

    # The engine reads a filter only from the side for which it is declared: 1 is the
    # household, and 0 the person.
    person = {"entity": PERSON, "current_slot": 0, "related_slot": 1}
    entries = []
    for name, relation in zip(stated, people.relations, strict=True):
        theirs, once = f"{name}_by_person", f"len({name}_by_person) == 1"
        entries += [
            those(name, relation, _STATED),
            those(theirs, relation, _STATED, **person),
            _entry(f"{name}_once", answer, "Judgment", once, entity=PERSON),
        ]
    # In a filter, the engine takes another relation's name for the question whether
    # this person and this household stand in that one.
    first = people.relations[0]
    entries += [those(both, first, name) for both, name in in_both.items()]

    def number(name: str, condition: str, then: str, otherwise: str) -> dict:
        formula = f"if {condition}: {then} else: {otherwise}"
        return _entry(name, answer, "Integer", formula)

    checked = f"{people.name}_is_stated"
    somebody = f"len({stated[0]}) > 0"
    if people.nobody is None:
        stop = (
            f"state_the_people_of_this_{_words(people.holder)}"
            "_also_if_there_are_no_children"
        )
        entries += [_never(stop, answer), number(checked, somebody, "1", stop)]
    else:
        who = f"state_who_is_in_{people.name}_or_that_{people.nobody}"
        both = f"somebody_is_stated_in_{people.name}_although_{people.nobody}"
        some, none = f"{people.name}_has_somebody", f"{people.name}_has_nobody"
        entries += [
            _never(who, answer),
            _never(both, answer),
            number(some, people.nobody, both, "1"),
            number(none, people.nobody, "1", who),
            number(checked, somebody, some, none),
        ]
    home = _words(people.holder)
    stop = (
        f"this_program_answers_one_{home}_in_each_run"
        f"_so_ask_the_other_one_in_{people.name}_by_itself_with_its_own_answers"
    )
    alone = " and ".join(
        f"count_where({name}, {name}_once) == len({name})" for name in stated
    )
    entries += [
        _never(stop, answer),
        number(f"{people.name}_is_of_one_run", alone, "1", stop),
    ]
    if several:
        stop = f"state_the_same_people_in_every_relation_of_{people.name}"
        same = " and ".join(
            f"len({stated[0]}) == len({name}) and len({stated[0]}) == len({both})"
            for both, name in in_both.items()
        )
        one = f"{people.name}_is_one_list"
        entries += [_never(stop, answer), number(one, same, "1", stop)]
    return entries


def _answer(answer: Answer) -> dict:
    checks = " and ".join(
        f"{check} == 1" for people in answer.people for check in people.checks
    )
    formula = answer.name
    if checks and answer.kind == "yes":
        formula = f"{checks} and {answer.name}"
    elif checks:
        nothing = "false" if answer.kind == "truth" else "0"
        formula = f"if {checks}: {answer.name} else: {nothing}"
    more = {"effective_to": answer.end}
    if answer.unit:
        more["unit"] = answer.unit
    source = f"{AN_ANSWER}{answer.ref}"
    return _entry(
        f"{ANSWER}{answer.name}", answer, answer.dtype, formula, source=source, **more
    )


def program_entries(answers: Sequence[Answer]) -> list[dict[str, Any]]:
    """The entries of a program file: its stops, then its answers."""

    first: dict[People, Answer] = {}
    for answer in answers:
        for people in answer.people:
            first.setdefault(people, answer)
    ordered = sorted(first, key=lambda people: people.name)
    entries = []
    if ordered:
        everybody = _entry(_STATED, first[ordered[0]], "Judgment", "true")
        entries.append({**everybody, "entity": PERSON})
    for people in ordered:
        entries += _stops(people, first[people])
    return entries + [_answer(answer) for answer in answers]
