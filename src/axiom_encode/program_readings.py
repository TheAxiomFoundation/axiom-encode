"""Compare what the engine reads in a program's files with what the assembler has read.

The assembler reads the files itself, to say what a program asks and when it may answer.
The engine reads them again, by rules of its own. So each program is built, and then the
two readings are compared, for every rule of every file that it loads

* the rule is there, under its own address, and the program has no other one
* it is about the same entity, for the same period and in the same unit
* it has the same versions, each with its first and its last day
* each version reads the same names. Each name is the same kind of thing (a rule, a
  relation, or something that somebody has to answer), and it's read on the same record:
  the rule's own one, or that of each member of the same relation

A relation has to be there under its address too. For the assembler, relations of one name
are one list, so the relation that a formula counts is compared by its name.

A difference refuses the program, and says both sides. It doesn't say which one is right.

The engine for published programs (axiom-rules-engine 98af0dce) drops the first day of a
rule with one version that has no last day, unless it keeps the rule as a parameter. For
such a rule alone, no first day is no difference.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from typing import Any, NamedTuple

from axiom_encode.program_assemble import (
    _SCALAR_ENTITIES,
    Loaded,
    Refusal,
    Rule,
)
from axiom_encode.program_compiled import (
    DERIVED,
    INPUT,
    RELATION,
    CompileError,
    Item,
    Program,
)
from axiom_encode.program_formula_use import formula_uses

_RULES = frozenset({"parameter", "derived"})
_RELATIONS = frozenset({"data_relation", "derived_relation"})


class Read(NamedTuple):
    """One name that a formula reads. ``of``: the relation whose members it's read on."""

    name: str
    kind: str
    of: str = ""

    def __str__(self) -> str:
        return f"{self.name} ({self.kind}{f' of each {self.of}' if self.of else ''})"


def _short(name: str) -> str:
    return name.rpartition("#")[2].removeprefix("relation.").removeprefix("input.")


def _by_the_engine(reads: Iterable[tuple[Item, str | None]]) -> set[Read]:
    found = set()
    for (table, name), of in reads:
        if table == RELATION:
            found.add(Read(_short(name), "a relation"))
        else:
            kind = "asked" if table == INPUT else "a rule"
            found.add(Read(_short(name), kind, _short(of or "")))
    return found


def _by_the_assembler(
    formula: str, names: Collection[str], kinds: Mapping[str, str]
) -> set[Read] | None:
    """``names``, which it follows from a formula; ``None`` if it can't read the formula."""

    if (uses := formula_uses(formula, None, lambda name: None)) is None:
        return None
    found = {
        Read(use.name, kinds.get(use.name, "asked"), use.members_of or "")
        for use in uses
        if use.name in names
    }
    # A relation is counted or added up, on nobody's record.
    more = {*names} - {one.name for one in found}
    return found | {Read(name, kinds.get(name, "asked")) for name in more}


def _both(ours: set[Read], theirs: set[Read]) -> str:
    def says(found: set[Read]) -> str:
        return ", ".join(map(str, sorted(found))) or "nothing"

    return (
        f"reads {says(ours - theirs)} for the assembler, "
        f"and {says(theirs - ours)} for the engine"
    )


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
    if item[0] == DERIVED:  # The engine keeps no period of a parameter.
        yield "period", rule.period or None, made.get("period")


def _of_a_rule(program: Program, rule: Rule, kinds: Mapping[str, str]) -> Iterator[str]:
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
    for (first, _), formula, names, version in each:
        ours = _by_the_assembler(formula, names, kinds) if formula else set()
        if ours is None:
            yield f"the assembler can't read the formula of its version of {first}"
        elif ours != (theirs_too := _by_the_engine(version.places)):
            yield f"its version of {first} {_both(ours, theirs_too)}"


def other_readings(
    program: Program, loaded: Loaded, own: Collection[str]
) -> list[Refusal]:
    """A refusal for each rule that the two read in different ways, of every file that
    the program loads, with joined years as one. ``own``: the names of the rules and
    lists that stand in the program file itself."""

    files = (loaded.modules[one] for one in loaded.scoped if one in loaded.modules)
    every = [rule for file in files for rule in file.rules]
    rules = [rule for rule in every if rule.kind in _RULES]
    relations = [rule for rule in every if rule.kind in _RELATIONS]
    kinds = {rule.name: "a relation" for rule in relations}
    kinds |= {rule.name: "a rule" for rule in rules}
    addresses = {f"{one.module}#relation.{one.name}" for one in relations}
    engine = {name for _, name in program.items()}
    found = [(one.ref, why) for one in rules for why in _of_a_rule(program, one, kinds)]
    found += [
        (one, "the engine has no such relation") for one in sorted(addresses - engine)
    ]
    more = engine - addresses - {one.name for one in rules} - set(own)
    found += [(one, "the engine has it, and no file states it") for one in sorted(more)]
    return [Refusal(address, "reading", why) for address, why in found]
