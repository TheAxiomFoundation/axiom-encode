"""Build an assembled program, and compare its own rules with what the assembler wrote.

The composer and the engine are other programs, each at a pinned commit. An engine may
forget the days of a rule, and a composer may drop the last one. A stop without its day
is 0 at any time, and then the program would answer 0 for people whom nobody stated. So
each program that the assembler writes is built once, and it is refused unless every rule
of the assembler's own came out as it was written.
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from axiom_encode.corpus_resolver import CorpusResolutionError
from axiom_encode.program_amounts import _is_a_stop
from axiom_encode.program_assemble import Assembly
from axiom_encode.program_compiled import (
    DERIVED,
    RELATION,
    CompileError,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_entries import Entry, Law, load_entries, stored_law
from axiom_encode.program_formula_use import formula_names
from axiom_encode.program_stops import _NEVER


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

    entries = {entry["name"]: entry for entry in assembly.spec["transformations"]}
    kinds = {
        name: RELATION if entry["pattern"] == "derived_relation" else DERIVED
        for name, entry in entries.items()
    }
    for name, entry in entries.items():
        item = kinds[name], name
        versions = program.versions(item)
        reads = {read for version in versions for read in version.reads}
        if item[0] == RELATION:
            formula = entry["predicate"]
            as_written = (RELATION, entry["source_relation"]) in reads
        else:
            formula = entry["formula"]
            days = [(one.begins, one.ends) for one in versions]
            as_written = days == [(entry["effective_from"], entry["effective_to"])]
            if as_written and entry["effective_from"] == _NEVER:
                as_written = _is_a_stop(program, item)
        # An answer reads its checks, each check its stops and its lists, and a list
        # the question who is on it.
        own = {
            (kinds[one], one) for one in formula_names(formula) or () if one in kinds
        }
        if not as_written or not own <= reads:
            raise CompileError(
                f"{name}, a rule that the assembler writes, is another one in the "
                "compiled program, so the program might answer where it has to stop. "
                "The composer and the engine have to keep the first and last day of "
                "each rule, and its formula"
            )


def build(root: Path, assembly: Assembly, means: Means) -> Program:
    """The compiled program, with the assembler's own rules as they were written."""

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "program.yaml"
        file.write_bytes(assembly.text)
        program = compile_program(root, file, means.tools)
    need_as_written(program, assembly)
    return program
