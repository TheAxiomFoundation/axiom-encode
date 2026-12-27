"""Build an assembled program, and compare its own rules with what the assembler wrote.

The composer and the engine are other programs, and rulespec-us pins the commit of each.
This command doesn't ask which commit it was given. An engine may forget the days of a
rule, and a composer may drop the last one. A stop without its day is 0 at any time, and
then the program would answer 0 for people whom nobody stated.

So each program that the assembler writes is built once. The composed file has to have
the assembler's own rules and lists as a whole, as it wrote them, and no other ones. In
the compiled program, only the days of these rules are compared, that a stop is still the
stop, and that an answer still reads its checks and a check its stops. For the rest of a
compiled formula, the engine's pinned commit has to be right.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.program_amounts import _is_a_stop
from axiom_encode.program_assemble import (
    NOT_BUILT,
    Assembly,
    Refusal,
    SlotMap,
    assemble,
)
from axiom_encode.program_compiled import (
    DERIVED,
    CompileError,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_formula_use import formula_names
from axiom_encode.program_stops import _NEVER
from axiom_encode.source_hash import _UniqueKeySafeLoader
from axiom_encode.yaml_serialization import _YAML12_NON_STRING, safe_dump_yaml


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
            reads = formula_names(entry["formula"])
            own = {(DERIVED, read) for read in reads or ()}
            own &= {(DERIVED, other) for other in entries}
            as_written = reads is not None and own <= set(
                program.versions(item)[0].reads
            )
        if not as_written:
            raise CompileError(
                f"{name}, a rule that the assembler writes, is another one in the "
                "compiled program, so the program might answer where it has to stop. "
                "The composer and the engine have to keep the first and last day of "
                "each rule, and its formula"
            )


class _AsTheEngine(_UniqueKeySafeLoader):
    """YAML 1.2, as the engine reads it. PyYAML follows 1.1, where a day or ``on`` is no
    text. A number stays as it is written, and isn't the same number in quotes."""

    yaml_implicit_resolvers: dict = {}


_NO_TEXT = "!no-text"
_AsTheEngine.add_implicit_resolver(
    _NO_TEXT, re.compile(rf"(?:{_YAML12_NON_STRING.pattern})?\Z"), None
)
_AsTheEngine.add_constructor(_NO_TEXT, lambda _, node: ["no text", node.value])


def _by_text(document: bytes | str) -> list[tuple[str, str]]:
    """Each rule of a composed file as one text, with its name."""

    rules = yaml.load(document, Loader=_AsTheEngine)["rules"]
    return [(json.dumps(rule, sort_keys=True), str(rule.get("name"))) for rule in rules]


def composed_as_written(assembly: Assembly, composed: Path) -> None:
    """A ``CompileError`` unless the composed file has the rules and the lists that the
    assembler wrote: each as a whole, once, and no other one."""

    entries = [_as_composed(entry) for entry in assembly.spec["transformations"]]
    came = Counter(_by_text(composed.read_bytes()))
    written = Counter(_by_text(safe_dump_yaml({"rules": entries})))
    if came != written:
        odd = (came - written) + (written - came)
        raise CompileError(
            f"the composed program hasn't {', '.join(sorted({name for _, name in odd}))} "
            "as the assembler wrote it, or has it twice"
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
    """The compiled program, with the assembler's own rules as they were written.

    Whatever goes wrong here is one ``CompileError``: a tool fails, its result isn't
    whole, or there's no room for it. Its callers keep the assembler's own refusals.
    """

    try:
        with tempfile.TemporaryDirectory() as folder:
            if root.resolve() in Path(folder).resolve().parents:
                raise CompileError(
                    f"the folder for temporary files, {tempfile.gettempdir()}, is in the "
                    "checkout: set TMPDIR to one outside it"
                )
            file = Path(folder) / "program.yaml"
            file.write_bytes(assembly.text)
            check = functools.partial(composed_as_written, assembly)
            program = compile_program(root, file, means.tools, check)
        need_as_written(program, assembly)
    except CompileError:
        raise
    except Exception as error:
        raise CompileError(f"no program came out: {error!r}") from error
    return program


def unbuilt(assembly: Assembly, error: CompileError) -> Assembly:
    """The assembly with one refusal more: it can't be built, after what may be why."""

    # A tool may say something that no terminal can print.
    why = "".join(
        sign if sign.isprintable() else sign.encode("unicode_escape").decode()
        for sign in str(error)
    )
    failed = Refusal(str(assembly.report["program"]), NOT_BUILT, why)
    refusals = [*assembly.refusals, failed]
    report = {**assembly.report, "refusals": [item.to_dict() for item in refusals]}
    return replace(assembly, refusals=refusals, report=report)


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
    except CompileError as error:
        return unbuilt(assembly, error)
    return assembly
