"""Build an assembled program, and compare its own rules with what the assembler wrote.

The composer and the engine are other programs, and rulespec-us pins the commit of each.
This command doesn't ask which commit it was given. An engine may forget the days of a
rule, and a composer may drop the last one. A stop without its day is 0 at any time, and
then the program would answer 0 for people whom nobody stated.

The compiled program also says which numbers each output reads. The older ones among
them have to be shown to hold (``program_older_amounts``).

So each program that the assembler writes is built once. The composed file has to have
the assembler's own rules and lists as a whole, as it wrote them, and no other ones. It
has to load the files that the assembler has read, and it may have only four keys at its
top, each once. In the compiled program, only the days of these rules are compared, that a
stop is still the stop, and that the formula of an answer still names its page's rule and
its checks, and that of a check its stops. Nobody asks whether the engine gets as far as that name. For this
and for the rest of a compiled formula, the engine's pinned commit has to be right.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.corpus_resolver import CorpusResolutionError
from axiom_encode.program_amounts import _is_a_stop
from axiom_encode.program_assemble import (
    NOT_BUILT,
    TESTS_ONLY,
    Assembly,
    Module,
    Refusal,
    SlotMap,
    _load,
    _render,
    assemble,
    input_modules,
    is_inside,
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
from axiom_encode.program_forms import FORM
from axiom_encode.program_formula_use import formula_names
from axiom_encode.program_older_amounts import Papers, older_amounts
from axiom_encode.program_readings import other_readings
from axiom_encode.program_stops import _NEVER, ANSWER
from axiom_encode.program_year_join import imported_files
from axiom_encode.program_years import Years
from axiom_encode.yaml_serialization import is_yaml12_core_non_string, safe_dump_yaml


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
            formula, filters = entry["predicate"], program.rule(item).get("derivation")
            # Without a word about the slots, a list is read from the household's side.
            sides = {"current_slot": 1, "related_slot": 0, **entry}
            as_written = filters is not None and all(
                filters.get(key) == sides[key]
                for key in (
                    *("source_relation", "slot_entities"),
                    *("current_slot", "related_slot"),
                )
            )
        else:
            formula = entry["formula"]
            days = [(one.begins, one.ends) for one in versions]
            as_written = days == [(entry["effective_from"], entry["effective_to"])]
            as_written &= program.rule(item)["entity"] == entry["entity"]
            if as_written and entry["effective_from"] == _NEVER:
                as_written = _is_a_stop(program, item)
        # An answer names its page's rule and its checks, each check its stops and its
        # lists, and a list the question who is on it.
        names = formula_names(formula)
        own = {(kinds[one], one) for one in names or () if one in kinds}
        if name in assembly.spec["outputs"]:
            own.add((DERIVED, name.removeprefix(ANSWER)))
        if not as_written or names is None or not own <= reads:
            raise CompileError(
                f"{name}, a rule that the assembler writes, is another one in the "
                "compiled program, so the program might answer where it has to stop. "
                "The composer and the engine have to keep the first and last day of "
                "each rule, and its formula"
            )


def _as_the_engine_reads(events: Iterator[yaml.Event], named: dict) -> list | None:
    """The next value of a YAML text: what it is, a tag that it was given, and what
    stands in it. ``None``: a list or a mapping ends here.

    Everything stays as it is written, so ``2`` isn't ``0b10``. The engine reads YAML 1.2,
    and PyYAML follows 1.1, where a day or ``on`` is no text. ``named`` keeps what stands
    in the text once and is meant again.
    """

    event = next(events)
    if isinstance(event, yaml.CollectionEndEvent):
        return None
    if isinstance(event, yaml.AliasEvent):
        return named[event.anchor]
    if isinstance(event, yaml.ScalarEvent):
        text = event.value
        bare = event.style is None and (not text or is_yaml12_core_non_string(text))
        value = ["no text" if bare else "text", event.tag, text]
    else:
        items: list = list(iter(lambda: _as_the_engine_reads(events, named), None))
        if isinstance(event, yaml.MappingStartEvent):
            items = sorted(zip(items[::2], items[1::2], strict=True), key=json.dumps)
        value = [type(event).__name__, event.tag, items]
    named[event.anchor] = value
    return value


def _whole(document: bytes | str) -> list:
    """A YAML text with one document, as ``_as_the_engine_reads`` gives it."""

    events = yaml.parse(document, Loader=yaml.SafeLoader)
    next(events), next(events)  # The text and its one document begin.
    return _as_the_engine_reads(events, {})


def _by_text(document: bytes | str) -> list[tuple[str, str]]:
    """Each rule of a composed file as one text, with its name."""

    [rules] = [value for _, value in _fields(_whole(document), "rules")]
    return [
        (json.dumps(rule), " ".join(str(name[-1]) for _, name in _fields(rule, "name")))
        for rule in rules[-1]
    ]


def _fields(mapping: list, name: str) -> list[tuple[list, list]]:
    return [(key, value) for key, value in mapping[-1] if key[-1] == name]


#: What stands at the top of a composed file. The engine knows more, such as ``extends``.
_TOP = frozenset({"format", "module", "imports", "rules"})


def _need_a_plain_top(document: bytes) -> None:
    keys = Counter(str(key[-1]) for key, _ in _whole(document)[-1])
    if odd := sorted(
        key for key, times in keys.items() if times > 1 or key not in _TOP
    ):
        raise CompileError(
            f"the composed program has {', '.join(odd)} at the top. It may have "
            f"{', '.join(sorted(_TOP))} there, each once"
        )


def composed_as_written(assembly: Assembly, composed: Path) -> None:
    """A ``CompileError`` unless the composed file has the rules and the lists that the
    assembler wrote: each as a whole, once, and no other one."""

    _need_a_plain_top(composed.read_bytes())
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
    read. Another one could give a page's answer."""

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


def _for_the_composer(assembly: Assembly) -> bytes:
    """The program without the mark that it's for tests: the composer knows no such key.
    It's the first one, after the comments."""

    if TESTS_ONLY not in assembly.spec:
        return assembly.text
    mark = f"\n{TESTS_ONLY}: true\n".encode()
    before, _, after = assembly.text.partition(mark)
    return before + b"\n" + after


def build(
    root: Path, assembly: Assembly, modules: Mapping[str, Module], means: Means
) -> Program:
    """The compiled program, with the assembler's own rules as they were written.

    Whatever goes wrong here is one ``CompileError``: a tool fails, its result isn't
    whole, or there's no room for it. Its callers keep the assembler's own refusals.
    """

    try:
        if is_inside(Path(tempfile.gettempdir()), root):
            raise CompileError(
                f"the folder for temporary files, {tempfile.gettempdir()}, is in the "
                "checkout: set TMPDIR to one outside it"
            )

        def check(composed: Path) -> None:
            composed_as_written(assembly, composed)
            need_the_same_files(assembly, modules, root, composed)

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "program.yaml"
            file.write_bytes(_for_the_composer(assembly))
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

    # A tool may say something that this terminal can't print.
    why = "".join(
        sign if " " <= sign <= "~" else sign.encode("unicode_escape").decode()
        for sign in str(error)
    )
    failed = Refusal(str(assembly.report["program"]), NOT_BUILT, why)
    return _refuse(assembly, slot_map, [failed])


def assemble_and_build(
    root: Path, slot_map: SlotMap, inputs: Sequence[Any], means: Means
) -> Assembly:
    """The program for the slot map, once it could be built, and what it reads that may be
    last year's."""

    return assembled(root, slot_map, inputs, means)[0]


def assembled(
    root: Path, slot_map: SlotMap, inputs: Sequence[Any], means: Means
) -> tuple[Assembly, Program | None]:
    """As ``assemble_and_build``, and the compiled program if one came out.

    ``inputs`` are the modules, facts, lists, facts that are worked out elsewhere, lists
    of open sections, and years that ``assemble`` takes, in this order.
    """

    assembly = assemble(slot_map, *inputs)
    if any(item.op == FORM for item in assembly.refusals):
        return assembly, None
    try:
        program = build(root, assembly, inputs[0], means)
        years = next((one for one in inputs[1:] if isinstance(one, Years)), Years())
        loaded = _load(assembly.report["scope"], inputs[0], years)
        own = {
            (
                RELATION if entry["pattern"] == "derived_relation" else DERIVED,
                entry["name"],
            )
            for entry in assembly.spec["transformations"]
        }
        more = other_readings(program, loaded, own)
        papers = Papers(imported_files(assembly.report["scope"], root), years)
        sources = Sources(root, means.law, papers.replaced)
        more += older_amounts(program, assembly, papers, means.entries, sources)
    except ValueError as error:
        return _unbuilt(assembly, slot_map, error), None
    return _refuse(assembly, slot_map, more) if more else assembly, program
