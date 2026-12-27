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
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from axiom_encode.program_amounts import _is_a_stop
from axiom_encode.program_assemble import Assembly, SlotMap, assemble
from axiom_encode.program_compiled import (
    DERIVED,
    CompileError,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_formula_use import formula_names
from axiom_encode.program_stops import _NEVER


@dataclass(frozen=True)
class Means:
    """What the command needs besides the checkout: the tools that build a program."""

    tools: Tools


def load_means(options: argparse.Namespace) -> Means:
    """Both tools have to be there. Without one, nobody knows what came out."""

    return Means(Tools(options.composer.absolute(), options.engine.absolute()))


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


def build(root: Path, assembly: Assembly, means: Means) -> Program:
    """The compiled program, with the assembler's own rules as they were written."""

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "program.yaml"
        file.write_bytes(assembly.text)
        program = compile_program(root, file, means.tools)
    need_as_written(program, assembly)
    return program


def assemble_and_build(
    root: Path, slot_map: SlotMap, inputs: Sequence[Any], means: Means
) -> Assembly:
    """The program for the slot map, once it could be built.

    ``inputs`` are the modules, facts, lists, facts that are worked out elsewhere, and
    years that ``assemble`` takes.
    """

    assembly = assemble(slot_map, *inputs)
    try:
        build(root, assembly, means)
    except CompileError:
        # What is refused already may be the reason that it can't be built.
        if not assembly.refusals:
            raise
    return assembly
