"""Older numbers that two readers have found to go on: the list of entries.

``axiom-encode programs amounts`` lists the numbers that a program's answers read, and
says which of them began before the program's year. Nothing in the files says whether
such a number still holds. An entry says it, for one version of one rule and one last
day of a program, in ``.axiom/composer/amounts-that-stay.jsonl`` of the RuleSpec
checkout. One line is one entry::

    {"rule": "us:statutes/26/9#age_limit",
     "version_sha256": "...",
     "text_sha256": "...",
     "asked_until": "2027-12-31",
     "reading": "fixed",
     "last_day": "",
     "readers": [{"model": "...", "read_at": "2027-01-04",
                  "words": "(a) A child has not attained the age of 19.",
                  "adjusts": "none",
                  "answers": {"Which words of the law ...?": "Subsection (a) ..."}},
                 {...}]}

**Nothing here can be worked out.** An entry has what the readers said, and what it has
to be compared with: the hash of the version as the compiled program has it, with its
rule's unit and the unit's definition; the hash of the stored section that the file at
the rule's address names; and the program's last day. The number, its unit, its first day
and its section come from the program and the law each time. So an update of the engine
that writes other formulas makes entries void, on purpose, and each year is read anew.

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
companies. ``join`` makes an entry only where they agree, and prints what both said.

**What an entry can't say.** Whether the law was changed after its text was stored,
whether the words fit the number, or whether the readers did what they say.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    resolve_local_corpus_source,
)
from axiom_encode.judges.client import model_family
from axiom_encode.program_amounts import (
    Reached,
    numbers_reached,
    program_outputs,
    versions_missing,
)
from axiom_encode.program_assemble import _program_day
from axiom_encode.program_compiled import (
    RELATION,
    Number,
    Program,
    Tools,
    Version,
    compile_program,
)
from axiom_encode.program_year_join import _is_module_target
from axiom_encode.program_years import Years, load_years

ENTRIES_FILE = (".axiom", "composer", "amounts-that-stay.jsonl")
CODE = "code"
UNTIL = "until"
READINGS = ("fixed", UNTIL, CODE)
NONE = "none"
#: What each reader answers, each question with a sentence of its own.
QUESTIONS = (
    "Which words of the law print this amount, and in which unit?",
    "If the law prints it in another form (percent, words, a sum), how does it become "
    "this number?",
    "Is there a later yearly paper for this amount, and does it give one for the "
    "program's year?",
    "Until when does the law's own text let it apply?",
)
#: What an entry is compared with, and what the readers say.
_GIVEN = ("rule", "version_sha256", "text_sha256", "asked_until")
_ENTRY = {*_GIVEN, "reading", "last_day", "readers"}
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
#: What an entry's hash has of the rule, besides the version itself.
_ABOUT = ("unit", "dtype", "entity", "period", "rounding", "indexed_by")
_ADDRESS = re.compile(r"[^#]+#(?:relation\.)?\w+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")

#: The stored text of a citation path. It raises ``CorpusResolutionError``.
Law = Callable[[str], str]


class EntriesError(ValueError):
    """The list, or a file that a reader filled in, has another form."""


class NoEntryPossible(ValueError):
    """Why nobody can make an entry for this version."""


@dataclass(frozen=True)
class Entry:
    rule: str
    version_sha256: str
    text_sha256: str
    asked_until: str
    reading: str
    last_day: str
    readers: tuple[Mapping[str, Any], ...]
    line: int = 0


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
    said = {tuple(text.split()) for text in answers.values() if isinstance(text, str)}
    _require(
        len(said) == len(QUESTIONS) and all(len(words) > 2 for words in said),
        f"{model} has to answer each question with a sentence of its own",
    )
    return company


def parse_entry(value: Any, line: int = 0) -> Entry:
    """One entry, or an ``EntriesError`` that says what is wrong with its form."""

    _require(
        isinstance(value, dict) and set(value) == _ENTRY,
        f"an entry has exactly {', '.join(sorted(_ENTRY))}",
    )
    rule, reading, readers = value["rule"], value["reading"], value["readers"]
    _require(
        isinstance(rule, str)
        and _ADDRESS.fullmatch(rule)
        and _is_module_target(rule.partition("#")[0]),
        f"{rule!r} is no rule's address",
    )
    for key in ("version_sha256", "text_sha256"):
        ok = isinstance(value[key], str) and _SHA256.fullmatch(value[key])
        _require(ok, f"{key} is no sha256")
    _require(_is_day(value["asked_until"]), "asked_until is no day like 2027-01-31")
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


def load_entries(root: Path) -> dict[tuple[str, str, str], Entry]:
    """The entries of a checkout, by rule, version and the program's last day."""

    path = root.joinpath(*ENTRIES_FILE)
    entries: dict[tuple[str, str, str], Entry] = {}
    if not path.exists() and not path.is_symlink():
        return entries
    _require(path.is_file() and not path.is_symlink(), f"{path.name} is no file")
    for number, (where, value) in enumerate(_lines(path), 1):
        try:
            entry = parse_entry(value, number)
            key = entry.rule, entry.version_sha256, entry.asked_until
            _require(key not in entries, f"{entry.rule} has an entry for this already")
        except EntriesError as exc:
            raise EntriesError(f"{where}: {exc}") from exc
        entries[key] = entry
    return entries


# --- what the program and the law say ----------------------------------------------


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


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


def version_sha256(program: Program, one: Reached) -> str:
    """The version of a rule as it stands in the compiled program, without its last day.

    The join of two years sets a last day that no file states."""

    rule = program.rule(one.item)
    about = {key: rule.get(key) for key in _ABOUT}
    parts = [one.version.begins, about, _units(program, one), _written(program, one)]
    return _sha256(json.dumps(parts, sort_keys=True))


def to_cover(
    program: Program, found: Iterable[Reached]
) -> dict[tuple[str, str], Reached]:
    """The older versions with a number that needs an entry, by rule and hash.

    The same version twice is one, which all of its outputs read up to the later day."""

    needed: dict[tuple[str, str], Reached] = {}
    for one in sorted(found, key=lambda one: one.until):
        if one.older and any(map(needs_an_entry, one.version.numbers)):
            key = one.rule or one.item[1], version_sha256(program, one)
            before = needed[key].read_by if key in needed else ()
            read_by = tuple(sorted({*one.read_by, *before}))
            needed[key] = replace(one, read_by=read_by)
    return needed


@dataclass(frozen=True)
class Sources:
    """What an entry stands on besides the program: the checkout and the stored law."""

    root: Path
    law: Law

    @cached_property
    def years(self) -> Years:
        return load_years(self.root)

    def law_of(self, one: Reached) -> tuple[str, str]:
        """The path and the text of the section that the head of the rule's file names."""

        if one.rule is None:
            raise NoEntryPossible("it's a rule of the program file, without an address")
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
        file = self.root / f"{target.replace(':', '/', 1)}.yaml"
        try:
            head = yaml.safe_load(file.read_bytes())["module"]["source_verification"]
            path = head["corpus_citation_path"]
        except (LookupError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise NoEntryPossible(f"its file names no stored law: {exc!r}") from exc
        if "corpus_citation_paths" in head:
            raise NoEntryPossible("its file has the field corpus_citation_paths")
        if not isinstance(path, str) or not (section := _SECTION.match(path)):
            raise NoEntryPossible(f"nobody can tell the whole section of {path}")
        try:
            return section[0], self.law(section[0])
        except CorpusResolutionError as exc:
            raise NoEntryPossible(f"its text can't be read: {exc}") from exc


# --- whether an entry holds --------------------------------------------------------


def _has(text: str, quote: str) -> bool:
    """Whether ``quote`` is one or more whole lines of ``text``, letter for letter."""

    return f"\n{quote}\n" in f"\n{text}\n"


def why_not(entry: Entry, one: Reached, sources: Sources) -> str | None:
    """Why the entry doesn't cover its version for as long as the program reads it."""

    try:
        path, text = sources.law_of(one)
    except NoEntryPossible as exc:
        return str(exc)
    if entry.text_sha256 != _sha256(text):
        return f"the stored text of {path} is another one now"
    if entry.reading == CODE:
        others = no_codes(one.version)
        return f"{shown_number(others[0])} is no code" if others else None
    for reader in entry.readers:
        for key in ("words", "adjusts"):
            if (key, reader[key]) != ("adjusts", NONE) and not _has(text, reader[key]):
                return f"the {key} of {reader['model']} are no whole lines of {path}"
    if entry.reading == UNTIL and entry.last_day < one.until:
        return f"its entry ends on {entry.last_day}, and it's read until {one.until}"
    return None


def without_an_entry(
    program: Program,
    found: Iterable[Reached],
    entries: Mapping[tuple[str, str, str], Entry],
    last: str,
    sources: Sources,
) -> list[tuple[Reached, str]]:
    """The older numbers of a program up to ``last`` that no entry covers, and why."""

    missing = []
    for key, one in to_cover(program, found).items():
        entry = entries.get((*key, last))
        why = "no entry" if entry is None else why_not(entry, one, sources)
        if why:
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
        one.add_argument(
            "--program",
            nargs=2,
            action="append",
            required=True,
            metavar=("FILE", "LAST_DAY"),
            help="a program file, and the last day that the program answers for",
        )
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
    return "".join(
        json.dumps(line, ensure_ascii=False, default=str) + "\n" for line in lines
    )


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


class _Asked:
    """A compiled program, from the first day of its period to its last day."""

    def __init__(self, options: argparse.Namespace, file: str, last: str) -> None:
        self.outputs = program_outputs(path := Path(file))
        period = yaml.safe_load(path.read_bytes()).get("period")
        self.first, self.last = _program_day(str(period)), last
        after = f"{int(self.first[:4]) + 1:04}{self.first[4:]}"
        _require(
            _is_day(last) and self.first <= last < after,
            f"{last} is no last day of a program that begins on {self.first} and "
            "answers for one year at most",
        )
        tools = Tools(options.composer.absolute(), options.engine.absolute())
        self.program = compile_program(options.root, path, tools)
        days = self.first, last
        self.found = numbers_reached(self.program, self.outputs, *days)
        self.missing = versions_missing(self.program, self.outputs, *days)

    def line(self, one: Reached, sources: Sources) -> dict[str, Any]:
        """What the program and the law say about a version, for a reader."""

        path, text = sources.law_of(one)
        numbers = filter(needs_an_entry, one.version.numbers)
        said = {
            "rule": one.rule,
            "version_sha256": version_sha256(self.program, one),
            "text_sha256": _sha256(text),
            "asked_until": self.last,
            "about": {
                "program": f"{self.first} to {self.last}",
                "read_until": one.until,
                "began_on": one.version.begins,
                "citation_path": path,
                "unit": shown_unit(self.program, one),
                "numbers": list(map(shown_number, numbers)),
                "code_is_possible": not no_codes(one.version),
                "version": _written(self.program, one),
            },
        }
        return json.loads(_dump([said]))

    def proposed(
        self, sources: Sources
    ) -> tuple[list[tuple[Reached, dict[str, Any]]], list[str]]:
        """Each version to read with its line, and why others can't have an entry."""

        entries, lines, impossible = load_entries(sources.root), [], []
        found = self.program, self.found
        for one, _ in without_an_entry(*found, entries, self.last, sources):
            try:
                lines.append((one, self.line(one, sources)))
            except NoEntryPossible as exc:
                impossible.append(f"{one.rule or one.item[1]}: {exc}")
        return lines, impossible


def _propose(asked: _Asked, options: argparse.Namespace, sources: Sources) -> int:
    lines, impossible = asked.proposed(sources)
    texts = dict(sources.law_of(one) for one, _ in lines)
    options.out.mkdir(parents=True)
    proposal = _dump(line | _BLANK for _, line in lines)
    (options.out / "proposal.jsonl").write_text(proposal, encoding="utf-8")
    for text in texts.values():
        (options.out / f"{_sha256(text)}.txt").write_bytes(text.encode())
    print(f"to read {len(lines)}, texts {len(texts)}")
    for line in impossible:
        print(f"no entry possible: {line}")
    for output, day, rule in asked.missing:
        print(f"no version: {output} reads {rule}, which has none on {day}")
    return 1 if impossible or asked.missing else 0


def _readings(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """The lines that a reader has filled in, by rule and version."""

    found = {}
    for where, copy in _lines(path):
        _require(isinstance(copy, dict), f"{where}: it is no JSON object")
        key = str(copy.get("rule")), str(copy.get("version_sha256"))
        _require(key not in found, f"{where}: {key[0]} is there twice")
        found[key] = copy
    return found


def _agreed(
    line: Mapping[str, Any], both: list[Any], one: Reached, sources: Sources
) -> dict[str, Any]:
    """The entry that both filled copies of ``line`` make."""

    _require(all(both), "a reader has left it out")
    for copy in both:
        _require(
            set(copy) == {*line, *_BLANK} and line.items() <= copy.items(),
            "a reader's copy isn't what the program and the law say now",
        )
    said = [(copy["reading"], copy["last_day"]) for copy in both]
    _require(said[0] == said[1], f"the readers differ: {said[0]} and {said[1]}")
    entry = {key: line[key] for key in _GIVEN}
    entry |= {"reading": said[0][0], "last_day": said[0][1]}
    entry["readers"] = [copy["reader"] for copy in both]
    why = why_not(parse_entry(entry), one, sources)
    _require(why is None, str(why))
    return entry


def _join(asked: _Asked, options: argparse.Namespace, sources: Sources) -> int:
    """All but the readers' own words is worked out again."""

    lines, _ = asked.proposed(sources)
    read, entries, differ = [_readings(path) for path in options.readings], [], []
    for one, line in lines:
        key, about = (line["rule"], line["version_sha256"]), line["about"]
        try:
            entry = _agreed(line, [part.pop(key, None) for part in read], one, sources)
        except EntriesError as exc:
            differ.append(f"{one.rule}: {exc}")
            continue
        entries.append(entry)
        print(f"{one.rule}, since {about['began_on']}, for {about['program']}")
        print(f"  {'; '.join(about['numbers'])}, in {about['unit']}")
        print(f"  both say: {entry['reading']} {entry['last_day']}")
        for reader in entry["readers"]:
            for name in ("model", "words", "adjusts"):
                print(f"  {name}: {reader[name]}")
            for question, answer in reader["answers"].items():
                print(f"    {question} {answer}")
    differ += [f"{rule}: nobody proposed it" for part in read for rule, _ in part]
    options.out.write_text(_dump(entries), encoding="utf-8")
    print(f"entries {len(entries)}, none for {len(differ)}")
    for why in differ:
        print(f"no entry: {why}")
    return 1 if differ else 0


def _check(options: argparse.Namespace, sources: Sources) -> int:
    entries, void = load_entries(options.root), 0
    needed: dict[tuple[str, str, str], list[Reached]] = {}
    for file, last in options.program if entries else ():
        asked = _Asked(options, file, last)
        for key, one in to_cover(asked.program, asked.found).items():
            needed.setdefault((*key, last), []).append(one)
    for key, entry in entries.items():
        whys = [why_not(entry, one, sources) for one in needed.get(key, ())]
        if not whys:
            whys = [f"no named program that ends on {entry.asked_until} needs it"]
        for why in filter(None, whys):
            void += 1
            print(f"void, line {entry.line}: {entry.rule}: {why}", file=sys.stderr)
    print(f"entries {len(entries)}, void {void}")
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
        _require(len(options.program) == 1, f"{options.command} takes one program")
        _require(not options.out.exists(), f"{options.out} is there already")
        run = _propose if options.command == "propose" else _join
        return run(_Asked(options, *options.program[0]), options, sources)
    except (OSError, RecursionError, ValueError, yaml.YAMLError) as exc:
        print(f"programs entries: {exc}", file=sys.stderr)
        return 2
