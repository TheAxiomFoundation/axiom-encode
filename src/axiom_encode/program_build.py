"""Build an assembled program, and compare its own rules with what the assembler wrote.

The composer and the engine are other programs, and rulespec-us pins the commit of each.
This command doesn't ask which commit it was given. An engine may forget the days of a
rule, and a composer may drop the last one. A stop without its day is 0 at any time, and
then the program would answer 0 for people whom nobody stated.

So each program that the assembler writes is built once. The composed file has to have
the assembler's own rules and lists as a whole, as it wrote them, and no other ones. In
the compiled program, only the days of these rules are compared, that a stop is still the
stop, and that a check still reads its stops.
"""

from __future__ import annotations

import argparse
import functools
import json
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.corpus_resolver import CorpusResolutionError
from axiom_encode.program_amounts import _is_a_stop
from axiom_encode.program_assemble import NOT_BUILT, Assembly, Refusal
from axiom_encode.program_compiled import (
    DERIVED,
    CompileError,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_entries import Entry, Law, load_entries, stored_law
from axiom_encode.program_formula_use import formula_names
from axiom_encode.program_stops import _NEVER
from axiom_encode.source_hash import _UniqueKeySafeLoader


def no_law(path: str) -> str:
    raise CorpusResolutionError(f"without --corpus nobody can compare {path}")


@dataclass(frozen=True)
class Means:
    """What the command needs besides the modules: the tools that build a program, and the
    list of older numbers that stay with the stored law to check it."""

    tools: Tools
    entries: Mapping[tuple[str, ...], Entry] = field(default_factory=dict)
    law: Law = no_law


def load_means(root: Path, options: argparse.Namespace) -> Means:
    """Both tools have to be there, and the stored law too if there are entries."""

    tools = Tools(options.composer.absolute(), options.engine.absolute())
    entries = load_entries(root)
    if entries and options.corpus is None:
        raise CompileError("the entries for older numbers need the law: give --corpus")
    return Means(tools, entries, stored_law(options) if entries else no_law)


def need_as_written(program: Program, assembly: Assembly) -> None:
    """A ``CompileError`` if one of the program's own rules isn't what was written.

    A stop that lost its day is 0 at any time. Then the program would answer 0 for
    people whom nobody stated.
    """

    entries = {
        entry["name"]: entry
        for entry in assembly.spec["transformations"]
        if entry["pattern"] == "derived_formula"
    }
    for name, entry in entries.items():
        item = DERIVED, name
        days = [(one.begins, one.ends) for one in program.versions(item)]
        as_written = days == [(entry["effective_from"], entry["effective_to"])]
        if as_written and entry["effective_from"] == _NEVER:
            as_written = _is_a_stop(program, item)
        elif as_written:
            # An answer reads its checks, and each check its stops.
            own = {(DERIVED, read) for read in formula_names(entry["formula"]) or ()}
            own &= {(DERIVED, other) for other in entries}
            as_written = own <= set(program.versions(item)[0].reads)
        if not as_written:
            raise CompileError(
                f"{name}, a rule that the assembler writes, is another one in the "
                "compiled program, so the program might answer where it has to stop. "
                "The composer and the engine have to keep the first and last day of "
                "each rule, and its formula"
            )


def composed_as_written(assembly: Assembly, composed: Path) -> None:
    """A ``CompileError`` unless the composed file has the rules and the lists that the
    assembler wrote: each as a whole, and no other one."""

    found = yaml.load(composed.read_bytes(), Loader=_UniqueKeySafeLoader)["rules"]
    wanted = [_as_composed(entry) for entry in assembly.spec["transformations"]]
    came, written = (
        {json.dumps(rule, sort_keys=True, default=repr): rule["name"] for rule in rules}
        for rules in (found, wanted)
    )
    if len(found) != len(wanted) or came != written:
        odd = sorted({name for _, name in came.items() ^ written.items()}) or ["a rule"]
        raise CompileError(
            f"the composed program hasn't {', '.join(odd)} as the assembler wrote it, "
            "or has it twice"
        )


def _as_composed(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The rule that the composer makes of an entry of the program file."""

    rule = dict(entry)
    kind = "derived" if rule.pop("pattern") == "derived_formula" else "derived_relation"
    version = {
        key: rule.pop(key) for key in ("effective_from", "effective_to") if key in rule
    }
    version["formula"] = rule.pop("formula" if kind == "derived" else "predicate")
    if kind == "derived_relation":
        said = {key: rule.pop(key) for key in ("name", "source")}
        rule = {**said, kind: rule}
    return {**rule, "kind": kind, "versions": [version]}


def build(root: Path, assembly: Assembly, means: Means) -> Program:
    """The compiled program, with the assembler's own rules as they were written."""

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "program.yaml"
        file.write_bytes(assembly.text)
        check = functools.partial(composed_as_written, assembly)
        program = compile_program(root, file, means.tools, check)
    need_as_written(program, assembly)
    return program


def unbuilt(assembly: Assembly, error: CompileError) -> Assembly:
    """The assembly with one refusal more: it can't be built, after what may be why."""

    failed = Refusal(str(assembly.report["program"]), NOT_BUILT, str(error))
    refusals = [*assembly.refusals, failed]
    report = {**assembly.report, "refusals": [item.to_dict() for item in refusals]}
    return replace(assembly, refusals=refusals, report=report)
