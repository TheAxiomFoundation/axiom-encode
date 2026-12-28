"""Compare what the engine reads in a program's files with what the assembler has read.

The assembler reads the files itself, to say what a program asks and when it may answer.
The engine reads them again, by rules of its own. So each program is built, and then the
two readings are compared, for every rule of every file that it loads

* the rule is there, under its own address, and the program has no other one
* it is about the same entity, for the same period and in the same unit
* it has the same versions, each with its first and its last day. The engine keeps no
  days of a filter
* each version reads the same names. Each name is the same kind of thing (a rule, a
  relation, or something that somebody has to answer), and it's read on the same record:
  the rule's own one, or that of each member of the same relation

A rule that a page sets has the versions of the page's rule here, as the engine makes it.
A relation has to be there under its address too, and a formula has to count the one with
the address that the assembler took: that of the rule's own file, or else the only one that
a loaded file has. The engine may count another one, or one that no file has. A list that
filters another one has to filter that one, and to read the same names of each member.

The engine looks for a rule's own record in one of the two entries of a list, whatever
the list's file says about them. For everything that the program's own rules rest on, that
has to be the entry of the rule's entity, and the members have to be in the other one. A
list that no answer rests on isn't looked at like that.

A difference refuses the program, and says both sides. It doesn't say which one is right.

The engine for published programs (axiom-rules-engine 98af0dce) drops the first day of a
rule with one version that has no last day, unless it keeps the rule as a parameter. For
such a rule alone, no first day is no difference.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from axiom_encode.program_assemble import (
    _SCALAR_ENTITIES,
    Loaded,
    Refusal,
    Rule,
    _address,
    _own_entity,
    _relation_of,
)
from axiom_encode.program_compiled import (
    DERIVED,
    INPUT,
    PARAMETER,
    RELATION,
    CompileError,
    Item,
    Program,
    Version,
)
from axiom_encode.program_formula_use import formula_uses

_TABLES = (PARAMETER, DERIVED)
_RULES = frozenset({"parameter", "derived"})
_RELATIONS = frozenset({"data_relation", "derived_relation"})


def _short(name: str) -> str:
    return name.rpartition("#")[2].removeprefix("relation.").removeprefix("input.")


class Read(NamedTuple):
    """One name that a formula reads. ``of``: the relation whose members it's read on.
    A relation has its address here, as in the compiled program."""

    name: str
    kind: str
    of: str = ""

    def __str__(self) -> str:
        return f"{self.name} ({self.kind}{f' of each {self.of}' if self.of else ''})"


def _by_the_engine(reads: Iterable[tuple[Item, str | None]]) -> set[Read]:
    found = set()
    for (table, name), of in reads:
        if table == RELATION:
            found.add(Read(name, "a relation"))
        else:
            kind = "asked" if table == INPUT else "a rule"
            found.add(Read(_short(name), kind, of or ""))
    return found


@dataclass(frozen=True)
class _Names:
    """What a name in a formula of the loaded files means for the assembler."""

    rules: Collection[str]
    relations: Mapping[str, Sequence[Rule]]

    def relation(self, reader: Rule, name: str) -> str:
        """The address of what ``reader`` counts under ``name``. If its own file has none
        and several others do, nobody can say which one, so it's none of them."""

        own = _relation_of(reader, name, self.relations)
        every = [own] if own else self.relations.get(name, ())
        return " or ".join(map(_address, every)) or name

    def read(self, reader: Rule, name: str, members_of: str | None = None) -> Read:
        if name in self.relations:
            return Read(self.relation(reader, name), "a relation")
        kind = "a rule" if name in self.rules else "asked"
        of = "" if members_of is None else self.relation(reader, members_of)
        return Read(name, kind, of)

    def reads(self, reader: Rule, formula: str, names: Collection[str]) -> set | None:
        """``names``, which the assembler follows from a formula; ``None`` if it can't
        read the formula. A table has none."""

        if not formula:
            return set()
        if (uses := formula_uses(formula, None, lambda name: None)) is None:
            return None
        found = [use for use in uses if use.name in names]
        # A relation is counted or added up, on nobody's record.
        more = {*names} - {use.name for use in found}
        return {self.read(reader, use.name, use.members_of) for use in found} | {
            self.read(reader, name) for name in more
        }

    def against(
        self, reader: Rule, formula: str, names: Collection[str], version: Version
    ) -> str | None:
        """How the engine reads a formula in another way; ``None``: it doesn't."""

        ours, theirs = (
            self.reads(reader, formula, names),
            _by_the_engine(version.places),
        )
        if ours == theirs:
            return None
        if ours is None:
            return "can't be read by the assembler"
        return (
            f"reads {_says(ours - theirs)} for the assembler, "
            f"and {_says(theirs - ours)} for the engine"
        )


def _says(found: set[Read]) -> str:
    return ", ".join(map(str, sorted(found))) or "nothing"


def _days(first: str | None, last: str | None) -> str:
    return f"{first or 'no first day'} to {last or 'no last day'}"


def _entity(name: str | None) -> str | None:
    return None if name in _SCALAR_ENTITIES else name


def _about(
    rule: Rule, item: Item, made: Mapping[str, Any]
) -> Iterator[tuple[str, str | None, str | None]]:
    """(what, for the assembler, for the engine) of what a rule says of itself."""

    yield "entity", _entity(rule.entity), _entity(made.get("entity"))
    yield "unit", rule.unit or None, made.get("unit")
    # No file of a program may state one.
    yield "rounding", None, made.get("rounding")
    if item[0] == DERIVED:  # The engine keeps no period of a parameter.
        yield "period", rule.period or None, made.get("period")


def _of_a_rule(
    program: Program, rule: Rule, reader: Rule, names: _Names
) -> Iterator[str]:
    # The engine keeps a parameter with a formula among the derived rules.
    try:
        item = program.output(rule.name)
    except CompileError:
        yield "the engine has no rule of this name"
        return
    if (address := program.address(item)) != rule.ref:
        yield f"the engine has it under the address {address}"
    for what, ours, theirs in _about(rule, item, program.rule(item)):
        if ours != theirs:
            yield (
                f"its {what} is {ours or 'none'} for the assembler, and "
                f"{theirs or 'none'} for the engine"
            )
    engine = program.versions(item)
    own = [(first or None, last) for first, last in rule.days]
    theirs = [(one.begins, one.ends) for one in engine]
    dropped = item[0] == DERIVED and len(own) == 1 and own[0][1] is None
    if theirs != own and not (dropped and theirs == [(None, None)]):
        yield (
            f"its versions are {'; '.join(_days(*one) for one in own)} for the "
            f"assembler, and {'; '.join(_days(*one) for one in theirs)} for the engine"
        )
        return
    # A table has no formula, and a rule has either tables or formulas.
    formulas = rule.formulas or ("",) * len(own)
    if len(formulas) != len(own):
        yield "it has versions with a table and versions with a formula"
        return
    each = zip(own, formulas, rule.version_reads, engine, strict=True)
    for (first, _), formula, read, version in each:
        if why := names.against(reader, formula, read, version):
            yield f"its version of {first} {why}"


def _of_a_relation(program: Program, rule: Rule, names: _Names) -> Iterator[str]:
    item = RELATION, _address(rule)
    if item not in program.items():
        yield "the engine has no such relation"
        return
    filters = program.rule(item).get("derivation")
    if rule.source is None or filters is None:
        if rule.source is not None or filters is not None:
            one = "engine" if rule.source is None else "assembler"
            yield f"it's a filter for the {one} alone"
        return
    ours, theirs = names.relation(rule, _short(rule.source)), filters["source_relation"]
    if ours != theirs:
        yield f"it filters {ours} for the assembler, and {theirs} for the engine"
    # The engine takes one formula here, and drops its days.
    [version] = program.versions(item)
    [formula], [read] = rule.formulas, rule.version_reads
    if why := names.against(rule, formula, read, version):
        yield f"its formula {why}"


def _items(rule: Rule) -> set[Item]:
    """Where the program may have a rule. The engine keeps a parameter with a formula
    among the derived rules."""

    if rule.kind in _RELATIONS:
        return {(RELATION, _address(rule))}
    return {(table, rule.name) for table in _TABLES} if rule.kind in _RULES else set()


def _from_the_other_side(
    program: Program, rule: Rule, item: Item, names: _Names
) -> Iterator[str]:
    """Each list in which the engine looks for the rule's record among the members. One
    that doesn't say whom it relates is refused as a whole."""

    own = _own_entity(rule)
    pairs = {
        _address(one): one.members
        for homes in names.relations.values()
        for one in homes
    }
    slots = [slot for version in program.versions(item) for slot in version.slots]
    for relation, place, members in dict.fromkeys(slots):
        if (pair := pairs.get(relation)) is None:
            continue
        if {place, members} != {0, 1}:
            yield f"the engine takes the entries {place} and {members} of {relation}"
        elif pair[place] != own:
            yield (
                f"it's about a {own}, and the engine looks for that among the "
                f"{pair[place]} entries of {relation}"
            )
    if filters := program.rule(item).get("derivation"):
        slots = [filters["current_slot"], filters["related_slot"]]
        if slots != [1, 0]:
            here = " and ".join(map(str, slots))
            yield f"the engine takes the entries {here} of its list, and not 1 and 0"


def _rests_on(program: Program, start: Iterable[Item]) -> set[Item]:
    """What these rules rest on, through any of their versions."""

    found: set[Item] = set()
    left = [*start]
    while left:
        if (item := left.pop()) not in found:
            found.add(item)
            left += [read for one in program.versions(item) for read in one.reads]
    return found


def _as_set(rules: list[Rule]) -> Iterator[tuple[Rule, Rule]]:
    """Each rule, with that of a page in the place of the one that it sets, and the rule
    that has the formulas: the names in them are those of its file."""

    by_address = {rule.ref: rule for rule in rules}
    setting = dict(rule.sets for rule in rules if rule.sets is not None)
    for rule in rules:
        if (new := by_address.get(setting.get(rule.ref, ""))) is None:
            yield rule, rule
        else:
            yield replace(new, name=rule.name, module=rule.module), new


def other_readings(
    program: Program, loaded: Loaded, own: Collection[Item]
) -> list[Refusal]:
    """A refusal for each rule that the two read in different ways, of every file that
    the program loads, with joined years as one. ``own``: the rules and lists that stand
    in the program file itself."""

    files = (loaded.modules[one] for one in loaded.scoped if one in loaded.modules)
    every = [rule for file in files for rule in file.rules]
    rules = [rule for rule in every if rule.kind in _RULES]
    relations: dict[str, list[Rule]] = {}
    for rule in every:
        if rule.kind in _RELATIONS:
            relations.setdefault(rule.name, []).append(rule)
    names = _Names({rule.name for rule in rules}, relations)
    found = [
        (rule.ref, why)
        for rule, reader in _as_set(every)
        if rule.kind in _RULES
        for why in _of_a_rule(program, rule, reader, names)
    ]
    stated = {
        (RELATION, _address(one)): one for all_ in relations.values() for one in all_
    }
    found += [
        (address, why)
        for (_, address), rule in sorted(stated.items())
        for why in _of_a_relation(program, rule, names)
    ]
    rests_on = _rests_on(program, {*own} & {*program.items()})
    found += [
        (item[1] if item[0] == RELATION else rule.ref, why)
        for rule in every
        for item in _items(rule) & rests_on
        for why in _from_the_other_side(program, rule, item, names)
    ]
    known = {*own}.union(*map(_items, every))
    found += [
        (name, f"the engine has it among its {table}, and no file states it")
        for table, name in sorted({*program.items()} - known)
    ]
    return [Refusal(address, "reading", why) for address, why in found]
