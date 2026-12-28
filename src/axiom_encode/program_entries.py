"""Older numbers that two readers have found to go on: the list of entries.

``axiom-encode programs amounts`` lists the numbers that a program's answers read, and
says which of them began before the first day that is asked. Nothing in the files says
whether such a number still holds. An entry says it, for one version of one rule from one
day to another, in ``.axiom/composer/amounts-that-stay.jsonl`` of the RuleSpec checkout.
It serves every program that answers for exactly these days. One line is one entry::

    {"asked_from": "2027-01-01",
     "asked_until": "2027-12-31",
     "rule": "us:statutes/26/9#age_limit",
     "sha256": "...",
     "reading": "fixed",
     "last_day": "",
     "readers": [{"model": "...", "read_at": "2027-01-04",
                  "words": "(a) A child has not attained the age of 19.",
                  "adjusts": "none",
                  "answers": {"Which words of the law ...?": "Subsection (a) ..."}},
                 {...}]}

**The hash binds whole things:** the three fields above it, the bytes of the rule's file,
the path and the text of the stored section that the file's head names, and the rule and
its version as they stand in the compiled program, with the definition of the unit. If
any of them changes, the entry is void and the number is read again. So an update of the
engine that writes other formulas makes entries void, on purpose.

**Nothing in an entry can be worked out.** The number, its unit, its first day and its
section come from the program and the law each time.

**Three readings.** ``fixed``: the law states the number and nothing in the section
changes it from year to year. ``until``: like ``fixed``, up to ``last_day``. ``code``:
the number is no amount, and stands for one case of a list, such as 1 for a joint return,
or for a row of a table. The law has no words for it, so nobody quotes any. It's
possible only where the version compares every number with ``==`` or ``!=`` or asks a
table for that row.

**A script proposes, two readers read, a person approves.** Each reader gives the
reading, the lines that state the number, the lines by which a section adjusts any amount
from year to year (or ``none``), and an answer to each of ``QUESTIONS``. A quotation is
one or more whole lines of the stored text, letter for letter. The two are models of two
companies. ``join`` makes an entry only where they agree, and prints for the person the
number and what both said.

**What an entry can't say.** Whether the law was changed after its text was stored,
whether the words fit the number, or whether the readers did what they say. An entry says
that a number of a law holds from one day to another. What a State does differently,
through a waiver or a rate of its own, isn't its subject. That belongs in the program's
request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    resolve_local_corpus_source,
)
from axiom_encode.judges.client import model_family
from axiom_encode.program_amounts import (
    Reached,
    numbers_reached,
    program_days,
    program_outputs,
    versions_missing,
)
from axiom_encode.program_assemble import _load_inputs, _program_day, load_slot_map
from axiom_encode.program_compiled import (
    RELATION,
    Number,
    Program,
    Tools,
    Version,
    compile_program,
)
from axiom_encode.program_year_join import _is_module_target, imported_files
from axiom_encode.program_years import Years, load_years
from axiom_encode.source_hash import RuleSpecScanError, _scan_rulespec_module_source

ENTRIES_FILE = (".axiom", "composer", "amounts-that-stay.jsonl")
CODE = "code"
UNTIL = "until"
READINGS = ("fixed", UNTIL, CODE)
NONE = "none"
#: Why a rule can't have an entry that has the versions of another one.
REPLACED = "another rule sets it, so its address doesn't say which law states it"
#: What each reader answers, each question with a sentence of its own.
QUESTIONS = (
    "Which words of the law print this amount, and in which unit?",
    "If the law prints it in another form (percent, words, a sum), how does it become "
    "this number?",
    "Is there a later yearly paper for this amount, and does it give one for the "
    "program's months?",
    "Until when does the law's own text let it apply?",
)
#: What an entry is bound to, and what the readers say.
_BOUND = ("asked_from", "asked_until", "rule", "sha256")
_ENTRY = (*_BOUND, "reading", "last_day", "readers")
_READER = ("model", "read_at", "words", "adjusts", "answers")
#: What a reader fills in, beside what the script says.
_BLANK = {
    "reading": "",
    "last_day": "",
    "reader": dict.fromkeys(_READER, "") | {"answers": dict.fromkeys(QUESTIONS, "")},
}
#: The paths that name a section, or a part of one, and no other law.
_SECTION = re.compile(r"us/(?:statute/\w+|regulation/\d+/\d+)/[^/.]+(?=/|$)")
#: The places of a number that can be a code.
_CODE_PLACE = re.compile(r"\w+ [=!]= \?|\? [=!]= \w+|row of \w+|key|no_match \d+")
#: The places where a 0 is a result or a factor. Elsewhere it needs no entry.
_RESULT = re.compile(r"then|else|row -?\d+|default of \w+|(?:mul|div) (?:left|right)")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")

#: The stored text of a citation path. It raises ``CorpusResolutionError``.
Law = Callable[[str], str]


class EntriesError(ValueError):
    """The list, or a file that a reader filled in, has another form."""


class NoEntryPossible(ValueError):
    """Why nobody can make an entry for this version."""


@dataclass(frozen=True)
class Entry:
    asked_from: str
    asked_until: str
    rule: str
    sha256: str
    reading: str
    last_day: str
    readers: tuple[Mapping[str, Any], ...]
    line: int = 0

    @property
    def key(self) -> tuple[str, ...]:
        return tuple(getattr(self, name) for name in _BOUND)


# --- the form of the list ----------------------------------------------------------


def _require(ok: object, why: str) -> None:
    if not ok:
        raise EntriesError(why)


def _is_day(value: Any) -> bool:
    try:
        return bool(_DAY.fullmatch(value)) and bool(date.fromisoformat(value))
    except (TypeError, ValueError):
        return False


def _company(reader: Any, reading: str) -> str:
    """The company of a reader's model, if the reader has said everything."""

    _require(
        isinstance(reader, dict) and set(reader) == set(_READER),
        f"a reader has exactly {', '.join(_READER)}",
    )
    *texts, answers = (reader[key] for key in _READER)
    _require(all(isinstance(text, str) for text in texts), "a reader says texts only")
    model, read_at, *quotes = texts
    company = model_family(model)
    _require(model.isprintable(), f"the model {model!r} has a sign that isn't printed")
    _require(company != "unknown", f"whose model is {model!r}?")
    _require(_is_day(read_at), f"{model}: read_at is no day like 2027-01-31")
    if reading == CODE:
        _require(quotes == ["", ""], f"{model}: nobody quotes words for a code")
    else:
        _require(all(map(str.strip, quotes)), f"{model}: words and adjusts are needed")
    _require(
        isinstance(answers, dict) and set(answers) == set(QUESTIONS),
        f"{model} has to answer each question, word for word: {' '.join(QUESTIONS)}",
    )
    said = {
        tuple(text.split())
        for text in answers.values()
        if isinstance(text, str) and text.isprintable()
    }
    _require(
        len(said) == len(QUESTIONS) and all(len(words) > 2 for words in said),
        f"{model} has to answer each question with a sentence of its own, on one line",
    )
    return company


def parse_entry(value: Any, line: int = 0) -> Entry:
    """One entry, or an ``EntriesError`` that says what is wrong with its form."""

    _require(
        isinstance(value, dict) and set(value) == set(_ENTRY),
        f"an entry has exactly {', '.join(_ENTRY)}",
    )
    reading, readers = value["reading"], value["readers"]
    bound = all(isinstance(value[key], str) for key in _BOUND)
    _require(bound, f"{', '.join(_BOUND)} are texts")
    _require(reading in READINGS, f"the reading is none of {', '.join(READINGS)}")
    if reading == UNTIL:
        _require(_is_day(value["last_day"]), "last_day is no day like 2027-01-31")
    else:
        _require(value["last_day"] == "", "only until has a last day")
    _require(isinstance(readers, list) and len(readers) == 2, "it needs two readers")
    one, other = (_company(reader, reading) for reader in readers)
    _require(one != other, f"both readers are models of one company, {one}")
    _require(
        (readers[0]["adjusts"] == NONE) == (readers[1]["adjusts"] == NONE),
        "only one reader found lines that adjust an amount from year to year",
    )
    return Entry(**{**value, "readers": tuple(readers)}, line=line)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    _require(len(found) == len(pairs), "it names a field twice")
    return found


def _lines(path: Path) -> Iterator[tuple[str, Any]]:
    """Each line's JSON value, with the place of the line."""

    for number, line in enumerate(path.read_bytes().splitlines(), 1):
        where = f"{path.name}, line {number}"
        try:
            yield where, json.loads(line, object_pairs_hook=_object)
        except (RecursionError, ValueError) as exc:
            raise EntriesError(f"{where}: {exc}") from exc


def load_entries(root: Path) -> dict[tuple[str, ...], Entry]:
    """The entries of a checkout, by all that they are bound to."""

    path = root.joinpath(*ENTRIES_FILE)
    entries: dict[tuple[str, ...], Entry] = {}
    if not path.exists() and not path.is_symlink():
        return entries
    _require(path.is_file() and not path.is_symlink(), f"{path.name} is no file")
    for number, (where, value) in enumerate(_lines(path), 1):
        try:
            entry = parse_entry(value, number)
            _require(entry.key not in entries, f"{entry.rule!r} has this entry already")
        except EntriesError as exc:
            raise EntriesError(f"{where}: {exc}") from exc
        entries[entry.key] = entry
    return entries


# --- what the program and the law say ----------------------------------------------


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _canonical(value: Any) -> str:
    """JSON of one form. Unlike ``==`` it tells ``1`` from ``true`` and ``1.0``."""

    return json.dumps(value, sort_keys=True)


def needs_an_entry(number: Number) -> bool:
    """A 0 needs one only as a result or a factor, and any other number always."""

    try:
        zero = Decimal(number.says).is_zero()
    except InvalidOperation:  # a day or a text
        zero = False
    where = number.place[-1] if number.place else "else"
    return not zero or _RESULT.fullmatch(where) is not None


def no_codes(version: Version) -> list[Number]:
    """The numbers of a version that stand where no code can stand."""

    return [
        number
        for number in version.numbers
        if needs_an_entry(number)
        and not (number.place and _CODE_PLACE.fullmatch(number.place[-1]))
    ]


def shown_number(number: Number) -> str:
    return f"{number.says} ({', '.join(number.place) or 'the whole value'})"


def _units(program: Program, one: Reached) -> list[Mapping[str, Any]]:
    """The definitions of the version's unit: for one of its own also the label."""

    name = program.rule(one.item).get("unit")
    return [unit for unit in program.units if unit["name"] == name]


def shown_unit(program: Program, one: Reached) -> str:
    labels = [unit["label"] for unit in _units(program, one) if "label" in unit]
    name = program.rule(one.item).get("unit") or "no unit"
    return f"{name} ({', '.join(labels)})" if labels else name


def _written(program: Program, one: Reached) -> dict[str, Any]:
    """What the engine computes with in this version, as it writes it."""

    rule, versions = program.rule(one.item), program.versions(one.item)
    if one.item[0] == RELATION:
        return rule["derivation"]
    [place] = [n for n, version in enumerate(versions) if version is one.version]
    dated = (rule.get("versions") or [rule])[place]
    return {key: dated[key] for key in ("values", "semantics", "expr") if key in dated}


@dataclass(frozen=True)
class Asked:
    """A compiled program, and the first and the last day that it answers for."""

    program: Program
    first: str
    until: str


class Stored(NamedTuple):
    """The bytes of a rule's file, and the section of the law that its head names."""

    file: bytes
    section: str
    text: str


def bound(asked: Asked, one: Reached, stored: Stored) -> dict[str, str]:
    """What an entry for this version is bound to. The hash has whole things in it."""

    program, item = asked.program, one.item
    about = {"asked_from": asked.first, "asked_until": asked.until}
    about |= {"rule": str(one.rule)}
    law = hashlib.sha256(stored.file).hexdigest(), stored.section, stored.text
    version = one.version.begins, _written(program, one)
    whole = [about, law, version, program.rule(item), _units(program, one)]
    return about | {"sha256": _sha256(_canonical(whole))}


@dataclass(frozen=True)
class Sources:
    """What an entry stands on besides the program: the checkout and the stored law."""

    root: Path
    law: Law
    #: The rules that another rule ``sets``, if the program's files are known.
    replaced: Collection[str] = ()

    @cached_property
    def years(self) -> Years:
        return load_years(self.root)

    def stored(self, one: Reached) -> Stored:
        if one.rule is None:
            raise NoEntryPossible("it's a rule of the program file, without an address")
        if one.rule in self.replaced:
            raise NoEntryPossible(REPLACED)
        target, begins = one.rule.partition("#")[0], one.version.begins or ""
        for series in self.years.series:
            for year in (item for item in series.periods if target in item.modules):
                if not str(year.start) <= begins <= str(year.end):
                    raise NoEntryPossible(
                        f"its file is a paper of {series.id} for the time from "
                        f"{year.start} to {year.end}, and the version is of another "
                        "time or has no day"
                    )
        if not _is_module_target(target):
            raise NoEntryPossible("its address names no file")
        path = self.root / f"{target.replace(':', '/', 1)}.yaml"
        try:
            # It refuses a key that stands there twice, a retired plural field and a
            # citation that isn't in its one form.
            file = path.read_bytes()
            scanned = _scan_rulespec_module_source(
                self.root, path, file.decode(), layout="country"
            )
        except RuleSpecScanError as exc:
            raise NoEntryPossible(f"its file can't be used: {exc.reason}") from exc
        except (OSError, ValueError) as exc:
            raise NoEntryPossible(f"its file can't be read: {exc!r}") from exc
        citation = scanned.pinned.citation_path if scanned else None
        if citation is None:
            raise NoEntryPossible("its file names no stored law")
        if not (section := _SECTION.match(citation)):
            raise NoEntryPossible(f"nobody can tell the whole section of {citation}")
        try:
            return Stored(file, section[0], self.law(section[0]))
        except CorpusResolutionError as exc:
            raise NoEntryPossible(f"its text can't be read: {exc}") from exc


#: Each older version with a number that needs an entry, by what an entry is bound to.
Needed = dict[tuple[str, ...], tuple[Reached, Stored]]


def to_cover(
    asked: Asked, found: Iterable[Reached], sources: Sources
) -> tuple[Needed, list[tuple[Reached, str]]]:
    """What needs an entry, and what can't have one, with the reason.

    The same version twice is one, which all of its outputs read up to the later day."""

    needed: Needed = {}
    impossible = []
    for one in sorted(found, key=lambda one: one.until):
        if not one.older or not any(map(needs_an_entry, one.version.numbers)):
            continue
        try:
            stored = sources.stored(one)
        except NoEntryPossible as exc:
            impossible.append((one, str(exc)))
            continue
        key = tuple(bound(asked, one, stored).values())
        before = needed[key][0].read_by if key in needed else ()
        read_by = tuple(sorted({*one.read_by, *before}))
        needed[key] = replace(one, read_by=read_by), stored
    return needed, impossible


# --- whether an entry holds --------------------------------------------------------


def _has(text: str, quote: str) -> bool:
    """Whether ``quote`` is one or more whole lines of ``text``, letter for letter."""

    return f"\n{quote}\n" in f"\n{text}\n"


def why_not(entry: Entry | None, one: Reached, stored: Stored) -> str | None:
    """Why the entry doesn't cover its version for as long as the program reads it."""

    if entry is None:
        return "no entry"
    if entry.reading == CODE:
        others = no_codes(one.version)
        return f"{shown_number(others[0])} is no code" if others else None
    for reader in entry.readers:
        for key in ("words", "adjusts"):
            quote, nothing = reader[key], key == "adjusts" and reader[key] == NONE
            if not nothing and not _has(stored.text, quote):
                where = f"no whole lines of {stored.section}"
                return f"the {key} of {reader['model']} are {where}"
    if entry.reading == UNTIL and entry.last_day < one.until:
        return f"its entry ends on {entry.last_day}, and it's read until {one.until}"
    return None


def without_an_entry(
    asked: Asked,
    found: Iterable[Reached],
    entries: Mapping[tuple[str, ...], Entry],
    sources: Sources,
) -> list[tuple[Reached, str]]:
    """The older numbers of a program that no entry covers, and why."""

    needed, impossible = to_cover(asked, found, sources)
    # The reason why one can't have an entry may name a file of this computer.
    missing = [(one, "no entry") for one, _ in impossible]
    for key, (one, stored) in needed.items():
        if why := why_not(entries.get(key), one, stored):
            missing.append((one, why))
    return missing


# --- the commands ------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs entries",
        description="The older numbers that two readers have found to go on.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for command, what in (
        ("propose", "write what two readers have to read, for one program"),
        ("join", "make entries where both readers of that program agree"),
        ("check", "check all entries; name every program that needs one"),
    ):
        one = commands.add_parser(command, help=what)
        for name, means in (
            ("--root", "RuleSpec checkout"),
            ("--corpus", "axiom-corpus checkout"),
            ("--composer", "the axiom-compose program"),
            ("--engine", "the axiom-rules-engine program"),
        ):
            one.add_argument(name, type=Path, required=True, help=means)
        which = one.add_mutually_exclusive_group(required=True)
        which.add_argument(
            "--program",
            nargs=2,
            action="append",
            metavar=("FILE", "LAST_DAY"),
            help="a program file, and the last day that the program answers for",
        )
        if command != "check":
            means = "the request of a program that is refused for older numbers alone"
            which.add_argument("--slot-map", type=Path, help=means)
        one.add_argument(
            "--corpus-release-public-key",
            help="check the pinned release with this key instead of a signing broker",
        )
        if command == "join":
            help = "both filled copies of proposal.jsonl"
            one.add_argument("--readings", type=Path, nargs=2, required=True, help=help)
        if command != "check":
            one.add_argument("--out", type=Path, required=True, help="a new path")
    return parser


def _dump(lines: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)


def stored_law(options: argparse.Namespace) -> Law:
    """The texts of the release that the checkout pins, checked by its signature.

    They come from ``--corpus`` alone. Nothing is fetched, so a text that isn't there
    can't be read."""

    from axiom_encode.corpus_materialize import remote_fetch_disabled
    from axiom_encode.toolchain import (
        load_rulespec_local_corpus_release,
        local_corpus_release_verification,
    )

    key = options.corpus_release_public_key
    with (
        remote_fetch_disabled(),
        local_corpus_release_verification(key) if key else nullcontext(),
    ):
        release = load_rulespec_local_corpus_release(options.root, options.corpus)

    def law(path: str) -> str:
        with remote_fetch_disabled():
            return resolve_local_corpus_source(path, release).body

    return law


class Read(NamedTuple):
    """A program, the numbers that its answers read, and the versions that it lacks."""

    asked: Asked
    found: list[Reached]
    lacks: list[tuple[str, str, str]]
    sources: Sources


def _requested(options: argparse.Namespace, sources: Sources) -> Read:
    """What ``programs assemble`` makes of a request, and the numbers it refuses.

    A refused program stays in memory, so nobody finds its file and takes it for a good
    one.
    """

    # Both import this module.
    from axiom_encode.program_build import Means, assembled
    from axiom_encode.program_older_amounts import OLDER, Papers

    slot_map = load_slot_map(options.slot_map)
    tools = Tools(options.composer.absolute(), options.engine.absolute())
    means = Means(tools, load_entries(options.root), sources.law)
    inputs = _load_inputs(options.root, slot_map)
    assembly, program = assembled(options.root, slot_map, inputs, means)
    others = [one for one in assembly.refusals if one.op != OLDER]
    if program is None or others:
        said = "; ".join(f"{one.op} {one.slot}: {one.reason}" for one in others)
        raise EntriesError(f"the request is refused for something else: {said}")
    files = imported_files(assembly.report["scope"], options.root)
    papers, outputs = Papers(files, sources.years), assembly.spec["outputs"]
    days = assembly.report["from"], assembly.report["until"]
    return Read(
        Asked(program, *days),
        [one for name in outputs for one in papers.in_question(program, name, days)],
        versions_missing(program, outputs, *days),
        replace(sources, replaced=papers.replaced),
    )


def _one_program(options: argparse.Namespace, sources: Sources) -> Read:
    if options.slot_map is not None:
        return _requested(options, sources)
    _require(len(options.program) == 1, f"{options.command} takes one program")
    return _compiled(options, *options.program[0], sources)


def _compiled(
    options: argparse.Namespace, file: str, until: str, sources: Sources
) -> Read:
    """A program from the first day of its period."""

    outputs = program_outputs(path := Path(file))
    spec = yaml.safe_load(path.read_bytes())
    name, period = spec.get("program"), str(spec.get("period"))
    _require(isinstance(name, str) and name, f"{path} names no program")
    first = _program_day(period)
    _require(_is_day(first), f"the period of {path} begins on no day: {period}")
    after = f"{int(first[:4]) + 1:04}{first[4:]}"
    _require(
        _is_day(until) and first <= until < after,
        f"{until} is no last day of a program that begins on {first} and answers for "
        "one year at most",
    )
    tools = Tools(options.composer.absolute(), options.engine.absolute())
    program, days = compile_program(options.root, path, tools), (first, until)
    _require(
        program_days(program, outputs) in (None, days),
        f"{path} has answers for other days than {first} to {until}",
    )
    return Read(
        Asked(program, *days),
        numbers_reached(program, outputs, *days),
        versions_missing(program, outputs, *days),
        sources,
    )


def _line(asked: Asked, one: Reached, stored: Stored) -> dict[str, Any]:
    """What the program and the law say about a version, for a reader."""

    numbers = filter(needs_an_entry, one.version.numbers)
    about = {
        "text": f"{_sha256(stored.text)}.txt",
        "citation_path": stored.section,
        "read_until": one.until,
        "began_on": one.version.begins,
        "unit": shown_unit(asked.program, one),
        "numbers": list(map(shown_number, numbers)),
        "code_is_possible": not no_codes(one.version),
        "version": _written(asked.program, one),
    }
    return bound(asked, one, stored) | {"about": about}


def _still_open(
    asked: Asked, needed: Needed, options: argparse.Namespace
) -> list[tuple[dict[str, Any], Reached, Stored]]:
    """Each version without an entry that holds, with its line for the readers."""

    entries = load_entries(options.root)
    return [
        (_line(asked, one, stored), one, stored)
        for key, (one, stored) in needed.items()
        if why_not(entries.get(key), one, stored)
    ]


def _propose(options: argparse.Namespace, sources: Sources) -> int:
    asked, found, lacks, sources = _one_program(options, sources)
    needed, impossible = to_cover(asked, found, sources)
    to_read = _still_open(asked, needed, options)
    texts = {line["about"]["text"]: stored.text for line, _, stored in to_read}
    options.out.mkdir(parents=True)
    proposal = _dump(line | _BLANK for line, *_ in to_read)
    (options.out / "proposal.jsonl").write_text(proposal, encoding="utf-8")
    for name, text in texts.items():
        (options.out / name).write_bytes(text.encode())
    print(f"to read {len(to_read)}, texts {len(texts)}")
    for one, why in impossible:
        print(f"no entry possible: {one.rule or one.item[1]}: {why}")
    for output, day, rule in lacks:
        print(f"no version: {output} reads {rule}, which has none on {day}")
    return 1 if impossible or lacks else 0


def _readings(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """The lines that a reader has filled in, by rule and version."""

    found = {}
    for where, copy in _lines(path):
        _require(isinstance(copy, dict), f"{where}: it is no JSON object")
        key = str(copy.get("rule")), str(copy.get("sha256"))
        _require(key not in found, f"{where}: {key[0]!r} is there twice")
        found[key] = copy
    return found


def _agreed(
    line: Mapping[str, Any], both: list[Any], one: Reached, stored: Stored
) -> Entry:
    """The entry that both filled copies of ``line`` make."""

    _require(all(both), "a reader has left it out")
    for copy in both:
        given = {key: copy.get(key) for key in line}
        _require(
            set(copy) == {*line, *_BLANK} and _canonical(given) == _canonical(line),
            "a reader's copy isn't what the program and the law say now",
        )
    said = [(copy["reading"], copy["last_day"]) for copy in both]
    _require(said[0] == said[1], f"the readers differ: {said[0]} and {said[1]}")
    made = {key: line[key] for key in _BOUND}
    made |= {"reading": said[0][0], "last_day": said[0][1]}
    entry = parse_entry(made | {"readers": [copy["reader"] for copy in both]})
    why = why_not(entry, one, stored)
    _require(why is None, str(why))
    return entry


def _show(entry: Entry, about: Mapping[str, Any]) -> None:
    """For the person who approves it. ``repr`` leaves no sign that isn't printed."""

    print(f"{entry.rule!r}, since {about['began_on']}")
    print(f"  for programs from {entry.asked_from} to {entry.asked_until}")
    print(f"  numbers: {about['numbers']!r}, unit: {about['unit']!r}")
    print(f"  both say: {entry.reading} {entry.last_day}")
    for reader in entry.readers:
        for name in ("model", "read_at", "words", "adjusts"):
            print(f"  {name}: {reader[name]!r}")
        for question, answer in reader["answers"].items():
            print(f"    {question} {answer!r}")


def _join(options: argparse.Namespace, sources: Sources) -> int:
    """All but the readers' own words is worked out again."""

    asked, found, _, sources = _one_program(options, sources)
    read, entries, differ = [_readings(path) for path in options.readings], [], []
    needed, _ = to_cover(asked, found, sources)
    for line, one, stored in _still_open(asked, needed, options):
        both = [part.pop((line["rule"], line["sha256"]), None) for part in read]
        try:
            entries.append(_agreed(line, both, one, stored))
            _show(entries[-1], line["about"])
        except EntriesError as exc:
            differ.append(f"{one.rule}: {exc}")
    differ += [f"{rule!r}: nobody proposed it" for part in read for rule, _ in part]
    lines = ({name: getattr(entry, name) for name in _ENTRY} for entry in entries)
    options.out.write_text(_dump(lines), encoding="utf-8")
    print(f"entries {len(entries)}, none for {len(differ)}")
    for why in differ:
        print(f"no entry: {why}")
    return 1 if differ else 0


def _check(options: argparse.Namespace, sources: Sources) -> int:
    entries, void = load_entries(options.root), []
    needed: dict[tuple[str, ...], list[tuple[Reached, Stored]]] = {}
    for file, until in options.program if entries else ():
        asked, found, *_ = _compiled(options, file, until, sources)
        for key, needs in to_cover(asked, found, sources)[0].items():
            needed.setdefault(key, []).append(needs)
    for key, entry in entries.items():
        whys = [why_not(entry, *needs) for needs in needed.get(key, ())]
        if not whys:
            whys = ["no named program needs it, as program, file and law are now"]
        if why := next(filter(None, whys), None):
            what = f"{entry.rule!r} from {entry.asked_from} to {entry.asked_until}"
            void.append(f"void, line {entry.line}: {what}: {why}")
    print(f"entries {len(entries)}")
    for line in void:
        print(line, file=sys.stderr)
    return 1 if void else 0


def run_entries(argv: Iterable[str], law: Law | None = None) -> int:
    """Entry point of ``axiom-encode programs entries``.

    0; 1 if an entry is void or can't be made, or a version is missing; 2 for bad input.
    """

    options = _parser().parse_args(list(argv))
    options.root = options.root.resolve()
    try:
        sources = Sources(options.root, stored_law(options) if law is None else law)
        if options.command == "check":
            return _check(options, sources)
        _require(not options.out.exists(), f"{options.out} is there already")
        run = _propose if options.command == "propose" else _join
        return run(options, sources)
    except (OSError, RecursionError, ValueError, yaml.YAMLError) as exc:
        print(f"programs entries: {exc}", file=sys.stderr)
        return 2
