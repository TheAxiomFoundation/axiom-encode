"""What a household may be asked: the list that a program's open names stand on.

``axiom-encode programs assemble`` reads it from the RuleSpec checkout
(``.axiom/composer/facts.yaml``)::

    schema: axiom-encode/composer-facts/v1
    facts:
      - name: household_lives_in_state
        about: Household
        kind: yes or no
      - name: countable_pay
        about: Household
        kind: amount
        fills:
          - us-xx:policies/agency/manual/cash#input.countable_pay
          - us-xx:policies/agency/manual/food#input.countable_pay
      - name: nobody_of_the_household_strikes
        about: Household
        kind: yes or no
      - name: kind_of_home
        about: Household
        kind: choice
        codes: [1, 2, 3]
    lists:
      - name: people_of_the_household
        of: Person
        about: Household
        holds: everybody
        fills:
          - us-xx:policies/agency/manual/home#relation.member_of_home
      - name: strikers
        of: Person
        about: Household
        holds: some
        nobody: nobody_of_the_household_strikes
        fills:
          - us-xx:policies/agency/manual/strike#relation.striker_of_home

Each fact has the name that the rules read, whom it is about and its kind. The
engine gives one value to every input of that name, also where two files mean
something else by it. So a fact that several files of a program read also names
the inputs that it ``fills``. If one of them means something else, its page needs
another name.

A ``choice`` is one entry of a fixed list, which the rules know by its number. The
fact names every number that stands for an entry (``codes``), for whoever asks the
question. That's all the codes are for. They excuse no number in a rule: the list of
older amounts (``program_amounts``) names a code like any other number. An age or a
number of months is no choice: write it as a number.

A list is what somebody states once, such as the people of a household, with every
relation that it fills. It ``holds`` everybody or only some of the people. That is
said here and never guessed from a name, because an empty list means something else
in each case: a household has at least one person, but it may have no striker. So a
list of some people names the listed fact that says that nobody is on it
(``nobody``).

A checkout without the file lists nothing. A file that is there and has another
form raises ``FactsError``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FACTS_FILE = (".axiom", "composer", "facts.yaml")
FACTS_SCHEMA = "axiom-encode/composer-facts/v1"
CHOICE = "choice"
FACT_KINDS = ("yes or no", "amount", "date", "number", "place", CHOICE)
_FACT_KEYS = ("name", "about", "kind")
_LIST_KEYS = ("name", "of", "about", "holds")
#: Whether a list holds every person or only some of them.
EVERYBODY, SOME = "everybody", "some"
_NAME = re.compile(r"[a-z][a-z0-9_]*")


class FactsError(ValueError):
    """The list of facts is there and cannot be read as one."""


@dataclass(frozen=True)
class Fact:
    """One thing a household may be asked."""

    name: str
    about: str
    kind: str
    #: The inputs that it fills, by their full address. ``None``: not said, which
    #: is enough for a fact that one file reads.
    fills: tuple[str, ...] | None = None
    #: The numbers that stand for the entries of a choice; empty for any other fact.
    codes: tuple[int, ...] = ()


@dataclass(frozen=True)
class StatedList:
    """The people that somebody states once, and the relations that they fill."""

    name: str
    of: str
    about: str
    holds: str
    fills: tuple[str, ...]
    #: The listed fact that says that nobody is on the list; for ``some`` only.
    nobody: str | None = None


def _content(root: Path) -> Mapping[str, Any]:
    label = "/".join(FACTS_FILE)
    path = root.joinpath(*FACTS_FILE)
    if path.is_symlink() or any(
        folder.is_symlink() for folder in path.parents if root in folder.parents
    ):
        raise FactsError(f"{label} is a symlink or under one")
    if not path.exists():
        return {"facts": []}
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise FactsError(f"{label} cannot be read: {exc}") from exc
    if not isinstance(content, Mapping) or content.get("schema") != FACTS_SCHEMA:
        raise FactsError(f"{label} is not a {FACTS_SCHEMA} file")
    if unknown := sorted(map(str, set(content) - {"schema", "facts", "lists"})):
        raise FactsError(f"{label} has keys that nothing reads: {', '.join(unknown)}")
    return content


def _need_files(root: Path, what: str, fills: tuple[str, ...]) -> None:
    """A ``FactsError`` if ``fills`` names a rule file that the checkout doesn't have."""

    for ref in fills:
        folder, _, rest = ref.partition("#")[0].partition(":")
        if not rest or not (root / folder / f"{rest}.yaml").is_file():
            raise FactsError(
                f"{'/'.join(FACTS_FILE)}: {what} fills {ref}, and there is no such file"
            )


def load_facts(root: Path) -> dict[str, Fact]:
    """The listed facts of the checkout ``root`` by name."""

    label = "/".join(FACTS_FILE)
    entries = _content(root).get("facts")
    if not isinstance(entries, list):
        raise FactsError(f"{label} has no list of facts")
    facts: dict[str, Fact] = {}
    for entry in entries:
        if (
            not isinstance(entry, Mapping)
            or set(entry) - {"fills", "codes"} != set(_FACT_KEYS)
            or not all(isinstance(entry[key], str) and entry[key] for key in _FACT_KEYS)
        ):
            raise FactsError(
                f"{label}: a fact has a name, whom it is about and its kind, perhaps "
                f"the inputs that it fills, and nothing else: {entry!r}"
            )
        fills = entry.get("fills")
        if "fills" in entry and not (
            isinstance(fills, list)
            and fills
            and all(isinstance(ref, str) for ref in fills)
            and all(ref.partition("#")[2] == f"input.{entry['name']}" for ref in fills)
            and len(set(fills)) == len(fills)
        ):
            raise FactsError(
                f"{label}: fact {entry['name']} fills a list of different inputs, each "
                f"written <file>#input.{entry['name']}, and not {fills!r}"
            )
        codes = entry.get("codes")
        if (entry["kind"] == CHOICE or "codes" in entry) and not (
            entry["kind"] == CHOICE
            and isinstance(codes, list)
            and all(type(code) is int and code >= 0 for code in codes)
            and len(set(codes)) == len(codes) > 1
        ):
            raise FactsError(
                f"{label}: a fact of the kind {CHOICE}, and no other, has codes, which "
                f"are at least two different whole numbers: {entry!r}"
            )
        fact = Fact(
            *(entry[key] for key in _FACT_KEYS),
            fills=tuple(fills) if fills is not None else None,
            codes=tuple(codes or ()),
        )
        if fact.kind not in FACT_KINDS:
            raise FactsError(
                f"{label}: fact {fact.name} has the kind {fact.kind!r}, which is none "
                f"of {', '.join(FACT_KINDS)}"
            )
        if fact.name in facts:
            raise FactsError(f"{label}: fact {fact.name} is listed twice")
        facts[fact.name] = fact
    for fact in facts.values():
        _need_files(root, f"fact {fact.name}", fact.fills or ())
    return facts


def _stated_list(entry: Any, facts: Mapping[str, Fact]) -> StatedList:
    """One list, or a ``FactsError`` that says what is wrong with it."""

    label = "/".join(FACTS_FILE)
    some = isinstance(entry, Mapping) and entry.get("holds") == SOME
    texts = (*_LIST_KEYS, *(("nobody",) if some else ()))
    if (
        not isinstance(entry, Mapping)
        or set(entry) != {*texts, "fills"}
        or not all(isinstance(entry[key], str) and entry[key] for key in texts)
        or entry["holds"] not in (EVERYBODY, SOME)
        or not isinstance(entry["fills"], list)
        or not entry["fills"]
        or not all(isinstance(ref, str) and ref for ref in entry["fills"])
    ):
        raise FactsError(
            f"{label}: a list has a name, of whom it is, about whom it is, whether it "
            "holds everybody or some, the relations that it fills and, if it holds "
            f"some, the fact that nobody is on it, and nothing else: {entry!r}"
        )
    stated = StatedList(
        *(entry[key] for key in _LIST_KEYS),
        fills=tuple(entry["fills"]),
        nobody=entry["nobody"] if some else None,
    )
    if not _NAME.fullmatch(stated.name):
        raise FactsError(f"{label}: {stated.name!r} is no name for a list")
    if some:
        fact = facts.get(entry["nobody"])
        if fact is None or (fact.about, fact.kind) != (stated.about, "yes or no"):
            raise FactsError(
                f"{label}: the list {stated.name} holds some people, and "
                f"{entry['nobody']} is no listed yes-or-no fact about a {stated.about}"
            )
    return stated


def load_lists(root: Path) -> dict[str, StatedList]:
    """The list that fills each relation, by the relation's full address."""

    label = "/".join(FACTS_FILE)
    entries = _content(root).get("lists", [])
    if not isinstance(entries, list):
        raise FactsError(f"{label}: lists is not a list")
    facts = load_facts(root)
    filled: dict[str, StatedList] = {}
    names: set[str] = set()
    for entry in entries:
        stated = _stated_list(entry, facts)
        if stated.name in names:
            raise FactsError(f"{label}: list {stated.name} stands there twice")
        names.add(stated.name)
        for ref in stated.fills:
            if ref in filled:
                raise FactsError(
                    f"{label}: {ref} is filled twice, by {filled[ref].name} and by "
                    f"{stated.name}"
                )
            filled[ref] = stated
    for ref, stated in filled.items():
        _need_files(root, f"list {stated.name}", (ref,))
    return filled
