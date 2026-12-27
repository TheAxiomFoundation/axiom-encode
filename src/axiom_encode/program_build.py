"""Build an assembled program, and compare its own rules with what the assembler wrote.

The composer and the engine are other programs, and rulespec-us pins the commit of each.
This command doesn't ask which commit it was given. An engine may forget the days of a
rule, and a composer may drop the last one. A stop without its day is 0 at any time, and
then the program would answer 0 for people whom nobody stated.

The compiled program also says which numbers each output reads. The older ones among
them have to be shown to hold (``program_older_amounts``).

So each program that the assembler writes is built once. The composed file has to have
the assembler's own rules and lists as a whole, as it wrote them, and no other ones. In
the compiled program, only the days of these rules are compared, that a stop is still the
stop, and that an answer still reads its checks and a check its stops. For the rest of a
compiled formula, the engine's pinned commit has to be right.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.corpus_resolver import CorpusResolutionError
from axiom_encode.program_amounts import _is_a_stop
from axiom_encode.program_assemble import (
    NOT_BUILT,
    Assembly,
    Module,
    Refusal,
    SlotMap,
    _render,
    assemble,
    input_modules,
)
from axiom_encode.program_compiled import (
    DERIVED,
    RELATION,
    CompileError,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_entries import (
    Entry,
    Law,
    Sources,
    load_entries,
    stored_law,
)
from axiom_encode.program_formula_use import formula_names
from axiom_encode.program_older_amounts import older_amounts
from axiom_encode.program_stops import _NEVER
from axiom_encode.program_year_join import imported_files
from axiom_encode.source_hash import _UniqueKeySafeLoader
from axiom_encode.yaml_serialization import _YAML12_NON_STRING, safe_dump_yaml


def no_law(path: str) -> str:
    raise CorpusResolutionError(f"without --corpus nobody can compare {path}")


@dataclass(frozen=True)
class Means:
    """What the command needs besides the modules: the tools that build a program, and the
    list of older numbers that stay, with the stored law to check it."""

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
        names = formula_names(formula)
        own = {(kinds[one], one) for one in names or () if one in kinds}
        if not as_written or names is None or not own <= reads:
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


def need_the_same_files(
    assembly: Assembly, modules: Mapping[str, Module], root: Path, composed: Path
) -> None:
    """A ``CompileError`` if the composed program loads other files than the assembler has
    read. One more could replace a rule that the assembler took for the page's own."""

    imports = yaml.safe_load(composed.read_bytes()).get("imports") or ()
    odd = set(input_modules(assembly, modules)) ^ set(imported_files(imports, root))
    if odd:
        raise CompileError(
            "the composer and the assembler don't load the same files: "
            f"{', '.join(sorted(odd))}"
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


def build(
    root: Path, assembly: Assembly, modules: Mapping[str, Module], means: Means
) -> Program:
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

            def check(composed: Path) -> None:
                composed_as_written(assembly, composed)
                need_the_same_files(assembly, modules, root, composed)

            program = compile_program(root, file, means.tools, check)
        need_as_written(program, assembly)
    except CompileError:
        raise
    except Exception as error:
        raise CompileError(f"no program came out: {error!r}") from error
    return program


def _refuse(assembly: Assembly, slot_map: SlotMap, more: Sequence[Refusal]) -> Assembly:
    """The assembly with refusals more. Its file is only a preview then."""

    text, refusals = _render(slot_map, assembly.spec, []), [*assembly.refusals, *more]
    report = {**assembly.report, "refusals": [item.to_dict() for item in refusals]}
    report["program_sha256"] = hashlib.sha256(text).hexdigest()
    return replace(assembly, text=text, refusals=refusals, report=report)


def _unbuilt(assembly: Assembly, slot_map: SlotMap, error: Exception) -> Assembly:
    """The assembly with one refusal more: it can't be built, after what may be why."""

    # A tool may say something that no terminal can print.
    why = "".join(
        sign if sign.isprintable() else sign.encode("unicode_escape").decode()
        for sign in str(error)
    )
    failed = Refusal(str(assembly.report["program"]), NOT_BUILT, why)
    return _refuse(assembly, slot_map, [failed])


def assemble_and_build(
    root: Path, slot_map: SlotMap, inputs: Sequence[Any], means: Means
) -> Assembly:
    """The program for the slot map, once it could be built, and what it reads that may be
    last year's.

    ``inputs`` are the modules, facts, lists, facts that are worked out elsewhere, and
    years that ``assemble`` takes.
    """

    assembly = assemble(slot_map, *inputs)
    try:
        program = build(root, assembly, inputs[0], means)
        files = imported_files(assembly.report["scope"], root)
        sources = Sources(root, means.law)
        older = older_amounts(program, assembly, files, means.entries, sources)
    except ValueError as error:
        return _unbuilt(assembly, slot_map, error)
    return _refuse(assembly, slot_map, older) if older else assembly
