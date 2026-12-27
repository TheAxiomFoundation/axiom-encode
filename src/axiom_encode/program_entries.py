"""Older numbers that two readers have found to go on: the list of entries.

``axiom-encode programs amounts`` lists the numbers that a program's answers read, and
says which of them began before the program's year. Nothing in the files says whether
such a number still holds. An entry says it, for one version of one rule, in
``.axiom/composer/amounts-that-stay.jsonl`` of the RuleSpec checkout. One line is one
entry::

    {"rule": "us:statutes/26/9#age_limit",
     "began_on": "2018-01-01",
     "version_sha256": "...",
     "asked_until": "2027-12-31",
     "texts": [{"citation_path": "us/statute/26/9", "text_sha256": "..."}],
     "reading": "fixed",
     "readers": [{"model": "...", "read_at": "2027-01-04",
                  "words": {"citation_path": "us/statute/26/9",
                            "quote": "has not attained the age of 19"},
                  "adjusts": "none",
                  "answers": {"Which words of the law ...?": "Subsection (a) ..."}},
                 {...}]}

**What an entry is bound to.** The version as it stands in the compiled program, and the
stored law of the rule's own address. The hash covers the address, the first day, the
formula or table, and the rule's type and unit. The law is what the head of the file at
that address names, the whole section. So an update of the engine that writes other
formulas makes entries void, on purpose: the number may stand somewhere else then. The
readers were asked for a program that ends on ``asked_until``, so an entry covers no
later day.

**Who has no entry.** A rule without an address, which is one of the program file
itself. An address at which no file names a stored law, or one of which nobody can tell
the whole section. A version that a later paper of a yearly document stated, because
the joined rule has the address of the first one.

**Three readings.** ``fixed``: the law states the number and nothing in the section
changes it from year to year. ``until``: like ``fixed``, up to ``last_day``. ``code``:
the number is no amount, and stands for one case of a list, such as 1 for a joint return,
or for a row of a table. The law has no words for it, so nobody quotes any. It's
possible only where the version compares every number with ``==`` or ``!=`` or asks a
table for that row.

**A script proposes, two readers read, a person approves.** ``propose`` gives all but
the last two fields. Each reader gives the rest, from the whole stored text: the
reading, the words that state the number, the words by which a section adjusts any
amount from year to year (or ``none``), and an answer to each of ``QUESTIONS``. The two
are models of two companies. ``join`` makes an entry only where they agree, and prints
what both answered, for the person who approves it. The script doesn't judge whether
the words fit the number.

**What makes an entry void.** The compiled version changed, or a stored text did. A void
entry covers nothing, and ``check`` fails until it's gone.

**What an entry can't say.** Whether the law was changed after its text was stored, or
whether the readers did what they say.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    require_canonical_corpus_citation_path,
    resolve_local_corpus_source,
)
from axiom_encode.judges.client import model_family
from axiom_encode.program_amounts import (
    Reached,
    numbers_reached,
    program_outputs,
    versions_missing,
)
from axiom_encode.program_compiled import (
    RELATION,
    Item,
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
#: What ``propose`` gives, and what the readers may not change.
_GIVEN = ("rule", "began_on", "version_sha256", "asked_until", "texts")
_READER = {"model", "read_at", "words", "adjusts", "answers"}
#: Of a code nobody quotes words.
_CODE_READER = {"model", "read_at", "answers"}
#: How many parts of a path name a whole section, by how the path begins.
_SECTIONS = {"us/statute": 4, "us/regulation": 5}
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
    began_on: str | None
    version_sha256: str
    asked_until: str
    texts: tuple[tuple[str, str], ...]
    reading: str
    readers: tuple[Mapping[str, Any], ...]
    last_day: str | None = None
    line: int = 0


# --- the form of an entry ----------------------------------------------------------


def _require(ok: object, why: str) -> None:
    if not ok:
        raise EntriesError(why)


def _text(value: Any, where: str) -> str:
    _require(isinstance(value, str) and value.strip(), f"{where} is no text")
    return " ".join(value.split())


def _real_day(value: Any, where: str) -> str:
    ok = isinstance(value, str) and _DAY.fullmatch(value)
    try:
        ok = ok and date.fromisoformat(value)
    except ValueError:
        ok = None
    _require(ok, f"{where} is no day like 2027-01-31")
    return value


def _pairs(value: Any, keys: tuple[str, str], where: str) -> tuple[str, str]:
    _require(
        isinstance(value, dict) and set(value) == set(keys),
        f"{where} needs {keys[0]} and {keys[1]}",
    )
    first = _text(value[keys[0]], f"{where}: {keys[0]}")
    _require(
        isinstance(value[keys[1]], str) and _SHA256.fullmatch(value[keys[1]]),
        f"{where}: {keys[1]} is no sha256",
    )
    return first, value[keys[1]]


def _quotation(value: Any, paths: Collection[str], where: str) -> dict[str, str]:
    """Words of one of the entry's texts, with the citation path of that text."""

    keys = {"citation_path", "quote"}
    _require(
        isinstance(value, dict) and set(value) == keys,
        f"{where} needs {', '.join(sorted(keys))}",
    )
    said = {key: _text(value[key], f"{where}: {key}") for key in sorted(keys)}
    _require(
        said["citation_path"] in paths,
        f"{where}: {said['citation_path']} is none of the entry's texts",
    )
    _require(
        len(said["quote"].split()) > 2, f"{where} has to quote at least three words"
    )
    return said


def _answers(value: Any, where: str) -> dict[str, str]:
    """An answer to each question, in a sentence that answers no other one."""

    _require(
        isinstance(value, dict) and set(value) == set(QUESTIONS),
        f"{where} has to answer each question, word for word: {' '.join(QUESTIONS)}",
    )
    said = {asked: _text(value[asked], f"{where}: {asked!r}") for asked in QUESTIONS}
    for asked, answer in said.items():
        _require(len(answer.split()) > 2, f"{where}: {asked!r} needs a sentence")
    _require(
        len(set(said.values())) == len(said),
        f"{where} has to answer each question with a sentence of its own",
    )
    return said


def _reader(
    value: Any, reading: str, paths: Collection[str], where: str
) -> dict[str, Any]:
    keys = _CODE_READER if reading == CODE else _READER
    _require(
        isinstance(value, dict) and set(value) == keys,
        f"{where} needs {', '.join(sorted(keys))}",
    )
    read = {"model": _text(value["model"], f"{where}: model")}
    _require(
        model_family(read["model"]) != "unknown",
        f"{where}: whose model is {read['model']!r}?",
    )
    read["read_at"] = _real_day(value["read_at"], f"{where}: read_at")
    read["answers"] = _answers(value["answers"], where)
    if reading == CODE:
        return read
    read["words"] = _quotation(value["words"], paths, f"{where}: words")
    read["adjusts"] = NONE
    if value["adjusts"] != NONE:
        read["adjusts"] = _quotation(value["adjusts"], paths, f"{where}: adjusts")
    return read


def _two_readers(
    values: Any, reading: str, last_day: str | None, paths: Collection[str]
) -> tuple[Mapping[str, Any], ...]:
    _require(isinstance(values, list) and len(values) == 2, "it needs two readers")
    readers = tuple(
        _reader(value, reading, paths, f"reader {place}")
        for place, value in enumerate(values, 1)
    )
    one, other = (model_family(reader["model"]) for reader in readers)
    _require(one != other, f"both readers are models of one company, {one}")
    if reading == CODE:
        return readers
    without = [reader["adjusts"] == NONE for reader in readers]
    _require(
        without[0] == without[1],
        "only one reader found words that adjust an amount from year to year",
    )
    if last_day is not None:
        after = date.fromisoformat(last_day) + timedelta(days=1)
        year = re.compile(rf"(?<!\d)(?:{last_day[:4]}|{after.year})(?!\d)")
        for reader in readers:
            _require(
                year.search(reader["words"]["quote"]),
                f"the words of {reader['model']} don't print the year of {last_day}",
            )
    return readers


def parse_entry(value: Any, line: int = 0) -> Entry:
    """One entry, or an ``EntriesError`` that says what is wrong with its form."""

    _require(isinstance(value, dict), "it is no JSON object")
    reading = value.get("reading")
    _require(reading in READINGS, f"the reading is none of {', '.join(READINGS)}")
    wanted = {
        *_GIVEN,
        "reading",
        "readers",
        *(["last_day"] if reading == UNTIL else []),
    }
    _require(
        set(value) == wanted,
        f"a {reading} entry has exactly {', '.join(sorted(wanted))}",
    )
    rule = _text(value["rule"], "rule")
    _require(
        _ADDRESS.fullmatch(rule) and _is_module_target(rule.partition("#")[0]),
        f"{rule!r} is no rule's address",
    )
    if (began_on := value["began_on"]) is not None:
        _real_day(began_on, "began_on")
    sha256 = value["version_sha256"]
    _require(
        isinstance(sha256, str) and _SHA256.fullmatch(sha256),
        "version_sha256 is no sha256",
    )
    asked_until = _real_day(value["asked_until"], "asked_until")
    _require(isinstance(value["texts"], list) and value["texts"], "it names no text")
    texts = tuple(
        _pairs(item, ("citation_path", "text_sha256"), "a text")
        for item in value["texts"]
    )
    for path, _ in texts:
        try:
            require_canonical_corpus_citation_path(path)
        except CorpusResolutionError as exc:
            raise EntriesError(str(exc)) from exc
    last_day = None
    if reading == UNTIL:
        last_day = _real_day(value["last_day"], "last_day")
        _require(last_day < "9999", "until needs a real last day")
        _require(last_day >= (began_on or ""), "it ends before the version begins")
    paths = [path for path, _ in texts]
    readers = _two_readers(value["readers"], reading, last_day, paths)
    given = rule, began_on, sha256, asked_until, texts
    return Entry(*given, reading, readers, last_day, line)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    _require(len(found) == len(pairs), "it names a field twice")
    return found


def _lines(path: Path) -> Iterator[tuple[int, Any]]:
    """Each line's JSON object with the number of the line."""

    try:
        lines = path.read_bytes().decode("utf-8").split("\n")
    except UnicodeDecodeError as exc:
        raise EntriesError(f"{path.name} is no UTF-8") from exc
    if lines[-1] == "":
        lines.pop()
    for number, line in enumerate(lines, 1):
        try:
            yield number, json.loads(line, object_pairs_hook=_object)
        except EntriesError as exc:
            raise EntriesError(f"{path.name}, line {number}: {exc}") from exc
        except ValueError as exc:
            raise EntriesError(f"{path.name}, line {number}: not JSON: {exc}") from exc


def load_entries(root: Path) -> dict[tuple[str, str], Entry]:
    """The entries of a checkout, by rule and version. No file means no entries."""

    path = root.joinpath(*ENTRIES_FILE)
    entries: dict[tuple[str, str], Entry] = {}
    if not path.exists() and not path.is_symlink():
        return entries
    _require(path.is_file() and not path.is_symlink(), f"{path.name} is no file")
    for number, value in _lines(path):
        try:
            entry = parse_entry(value, number)
            key = (entry.rule, entry.version_sha256)
            _require(key not in entries, f"{entry.rule} has an entry for this already")
        except EntriesError as exc:
            raise EntriesError(f"{path.name}, line {number}: {exc}") from exc
        entries[key] = entry
    return entries


# --- what the script gives ---------------------------------------------------------


def _is_zero(number: str) -> bool:
    """Whether it's a 0 in some form. A day or a text is none."""

    try:
        return Decimal(number).is_zero()
    except InvalidOperation:
        return False


def needs_an_entry(number: Number) -> bool:
    """A 0 needs one only as a result or a factor, and any other number always."""

    where = number.place[-1] if number.place else "else"
    return not _is_zero(number.says) or _RESULT.fullmatch(where) is not None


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


def _written(program: Program, item: Item, version: Version) -> dict[str, Any]:
    """What the engine computes with in this version, as it writes it."""

    rule = program.rule(item)
    if item[0] == RELATION:
        return rule["derivation"]
    [place] = [n for n, one in enumerate(program.versions(item)) if one is version]
    dated = (rule.get("versions") or [rule])[place]
    return {key: dated[key] for key in ("values", "semantics", "expr") if key in dated}


def version_sha256(program: Program, item: Item, version: Version) -> str:
    """The version as it stands in the compiled program, without its last day.

    The join of two years sets a last day that no file states."""

    rule = program.rule(item)
    about = {key: rule.get(key) for key in _ABOUT}
    written = _written(program, item, version)
    parts = [program.address(item), version.begins, about, written]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _section(path: str) -> str:
    """The whole section that a path is a part of."""

    parts = path.split("/")
    size = _SECTIONS.get("/".join(parts[:2]))
    if size is None or len(parts) < size:
        raise NoEntryPossible(f"nobody can tell the whole section of {path}")
    return "/".join(parts[:size])


def _spaced(text: str) -> str:
    return " ".join(text.split())


def _has(text: str, quote: str) -> bool:
    """Whether ``text`` has the words of ``quote``, whole ones at both ends.

    A quotation neither begins nor ends inside a number. "The cap is 19" isn't in "The
    cap is 19,500", and "The cap is $23." isn't in "The cap is $23.75"."""

    quote = _spaced(quote)
    before, after = r"(?<!\d)(?<!\d[.,/-])", r"(?!\d|[.,/-]\d)"
    before += r"(?<!\w)" if quote[:1].isalnum() else ""
    after += r"(?!\w|%)" if quote[-1:].isalnum() else ""
    return re.search(before + re.escape(quote) + after, _spaced(text)) is not None


@dataclass(frozen=True)
class Sources:
    """What an entry stands on besides the program: the checkout and the stored law."""

    root: Path
    law: Law

    @cached_property
    def years(self) -> Years:
        return load_years(self.root)

    def _file(self, target: str) -> Mapping[str, Any]:
        """The file at an address. It's read as it is, and no formula is looked at."""

        folder, _, rest = target.partition(":")
        value = yaml.safe_load((self.root / folder / f"{rest}.yaml").read_bytes())
        return value if isinstance(value, Mapping) else {}

    def texts(self, address: str, begins: str | None) -> dict[str, str]:
        """The stored law of a rule's own address: what the head of its file names."""

        target = address.partition("#")[0]
        for series in self.years.series:
            for year in (item for item in series.periods if target in item.modules):
                if not str(year.start) <= (begins or "") <= str(year.end):
                    raise NoEntryPossible(
                        f"its file is a paper of {series.id} for the time from "
                        f"{year.start} to {year.end}, and the version is of another "
                        "time or has no day"
                    )
        if not _is_module_target(target):
            raise NoEntryPossible("its address names no file")
        try:
            module = self._file(target).get("module")
        except (OSError, yaml.YAMLError) as exc:
            raise NoEntryPossible(f"its file can't be read: {exc}") from exc
        head = module.get("source_verification") if isinstance(module, dict) else None
        head = head if isinstance(head, dict) else {}
        named = head.get("corpus_citation_paths") or [head.get("corpus_citation_path")]
        if not isinstance(named, list) or not all(
            isinstance(path, str) and path.strip() for path in named
        ):
            raise NoEntryPossible("its file names no stored law")
        try:
            return {path: self.law(path) for path in sorted({*map(_section, named)})}
        except CorpusResolutionError as exc:
            raise NoEntryPossible(f"its text can't be read: {exc}") from exc


def given(
    program: Program, item: Item, version: Version, sources: Sources
) -> dict[str, Any]:
    """The part of an entry that no reader writes."""

    if (address := program.address(item)) is None:
        raise NoEntryPossible("it's a rule of the program file, without an address")
    texts = sources.texts(address, version.begins)
    return {
        "rule": address,
        "began_on": version.begins,
        "version_sha256": version_sha256(program, item, version),
        "texts": [
            {
                "citation_path": path,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for path, text in texts.items()
        ],
    }


# --- whether an entry holds --------------------------------------------------------


def void(
    entry: Entry, program: Program, item: Item, version: Version, sources: Sources
) -> str | None:
    """Why the entry for this version doesn't hold any more, or ``None``."""

    try:
        now = given(program, item, version, sources)
    except NoEntryPossible as exc:
        return str(exc)
    if entry.began_on != now["began_on"]:
        return f"the version began on {now['began_on']}"
    if entry.texts != tuple(tuple(text.values()) for text in now["texts"]):
        return "a stored text is another one now"
    return None


def faults(entry: Entry, version: Version, sources: Sources) -> list[str]:
    """What is wrong with an entry that isn't void."""

    texts = {path: sources.law(path) for path, _ in entry.texts}
    found = [
        f"{quote['citation_path']} doesn't have the {key} of {reader['model']}"
        for reader in entry.readers
        for key in ("words", "adjusts")
        if (quote := reader.get(key, NONE)) != NONE
        and not _has(texts[quote["citation_path"]], quote["quote"])
    ]
    if entry.reading == CODE and (others := no_codes(version)):
        found.append(f"it says code, but {shown_number(others[0])} is none")
    return found


def without_an_entry(
    program: Program,
    found: Iterable[Reached],
    entries: Mapping[tuple[str, str], Entry],
    sources: Sources,
) -> list[tuple[Reached, str]]:
    """The older numbers that no entry covers for as long as they're read, and why."""

    missing = []
    for one in found:
        if not one.older or not any(map(needs_an_entry, one.version.numbers)):
            continue
        sha256 = version_sha256(program, one.item, one.version)
        entry = entries.get((one.rule or "", sha256))
        if entry is None:
            missing.append((one, "no entry"))
            continue
        why = void(entry, program, one.item, one.version, sources)
        why = why or "; ".join(faults(entry, one.version, sources))
        if not why and (entry.last_day or one.until) < one.until:
            why = f"its entry ends on {entry.last_day}"
        if not why and entry.asked_until < one.until:
            why = f"its readers were asked for a time up to {entry.asked_until}"
        if why:
            missing.append((one, why))
    return missing


# --- proposing and joining ---------------------------------------------------------


def _to_read(
    program: Program, one: Reached, sources: Sources, days: tuple[str, str]
) -> dict[str, Any]:
    """One line for a reader: what the script gives, what it's about, what to fill."""

    told = given(program, one.item, one.version, sources) | {"asked_until": days[1]}
    paths = [text["citation_path"] for text in told["texts"]]
    quote = {"citation_path": paths[0] if len(paths) == 1 else "", "quote": ""}
    return told | {
        "about": {
            "program": f"{days[0]} to {days[1]}",
            "read_until": one.until,
            "unit": program.rule(one.item).get("unit"),
            "numbers": [
                shown_number(number)
                for number in filter(needs_an_entry, one.version.numbers)
            ],
            "code_is_possible": not no_codes(one.version),
            "version": _written(program, one.item, one.version),
        },
        "reading": "",
        "last_day": "",
        "reader": {
            "model": "",
            "read_at": "",
            "words": quote,
            "adjusts": quote,
            "answers": dict.fromkeys(QUESTIONS, ""),
        },
    }


#: The first and the last day of all, for a program whose year isn't given.
_EVER = ("0001-01-01", "9999-12-31")
_LINE = {*_GIVEN, "about", "reading", "last_day", "reader"}


def _filled(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    found = {}
    for number, value in _lines(path):
        where = f"{path.name}, line {number}"
        _require(
            isinstance(value, dict) and set(value) == _LINE, f"{where}: other fields"
        )
        texts = ("rule", "version_sha256", "reading", "last_day")
        for name in texts:
            _require(isinstance(value[name], str), f"{where}: {name} is no text")
        for name in ("about", "reader"):
            _require(isinstance(value[name], dict), f"{where}: {name} is no object")
        key = (value["rule"], value["version_sha256"])
        _require(key not in found, f"{where}: {value['rule']} is there twice")
        found[key] = value
    return found


def _said_by(reader: Mapping[str, Any], reading: str) -> dict[str, Any]:
    """The fields of a filled reader that belong to the reading. The others are empty."""

    wanted = _CODE_READER if reading == CODE else _READER
    _require(set(reader) == _READER, "a reader has other fields")
    for key in sorted(set(reader) - wanted):
        said = reader[key]
        if isinstance(said, dict):
            said = said.get("quote")
        _require(not said, f"{key} doesn't belong to {reading or 'no reading'}")
    return {key: reader[key] for key in reader if key in wanted}


def _to_approve(entry: Entry, numbers: Any) -> Iterator[str]:
    """What both readers say, for the person who approves the entry."""

    reading = " ".join(filter(None, (entry.reading, entry.last_day)))
    since = f"since {entry.began_on}" if entry.began_on else "at any time"
    yield f"{entry.rule}, {since}: {reading}, {numbers}"
    for reader in entry.readers:
        yield f"  {reader['model']}"
        if "words" in reader:
            yield f"    quotes {reader['words']['quote']!r}"
        for question, answer in reader["answers"].items():
            yield f"    {question} {answer}"


def join(
    proposal: Path, readings: Sequence[Path]
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """The entries on which the two readers agree, what a person has to read before
    approving them, and why the others are none."""

    proposed = _filled(proposal)
    read = [_filled(path) for path in readings]
    entries, told, differ = [], [], []
    for key, line in proposed.items():
        both = [part.get(key) for part in read]
        try:
            _require(all(both), "a reader has left it out")
            for part in both:
                same = all(part[name] == line[name] for name in (*_GIVEN, "about"))
                _require(same, "a reader has changed what the script gives")
            said = {(part["reading"], part["last_day"]) for part in both}
            both_say = " and ".join(
                sorted(" ".join(item).strip() or "nothing" for item in said)
            )
            _require(len(said) == 1, f"the readers differ: {both_say}")
            [(reading, last_day)] = said
            _require(
                (reading == UNTIL) == bool(last_day), "a last day belongs to until"
            )
            entry = {name: line[name] for name in _GIVEN} | {"reading": reading}
            if reading == UNTIL:
                entry["last_day"] = last_day
            if reading == CODE:
                possible = line["about"].get("code_is_possible")
                _require(
                    possible is True, "a number of it stands where no code can stand"
                )
            entry["readers"] = [_said_by(part["reader"], reading) for part in both]
            told += _to_approve(parse_entry(entry), line["about"].get("numbers"))
        except EntriesError as exc:
            differ.append(f"{key[0]}: {exc}")
            continue
        entries.append(entry)
    for part in read:
        differ += [
            f"{rule}: nobody proposed it" for rule, _ in sorted({*part} - {*proposed})
        ]
    return entries, told, differ


# --- the commands ------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs entries",
        description="The older numbers that two readers have found to go on.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    propose = commands.add_parser(
        "propose", help="write what two readers have to read, for one program"
    )
    check = commands.add_parser("check", help="check the entries of a checkout")
    for command in (propose, check):
        for name, what in (
            ("--root", "RuleSpec checkout"),
            ("--corpus", "axiom-corpus checkout"),
            ("--composer", "the axiom-compose program"),
            ("--engine", "the axiom-rules-engine program"),
        ):
            command.add_argument(name, type=Path, required=True, help=what)
        command.add_argument(
            "--corpus-release-public-key",
            help="check the pinned release with this key instead of a signing broker",
        )
    propose.add_argument("--program-file", type=Path, required=True, help="a program")
    check.add_argument(
        "--program-file",
        type=Path,
        action="append",
        required=True,
        help="a program that reads entries; give every one of them",
    )
    propose.add_argument("--from", dest="first", required=True, help="YYYY-MM-DD")
    propose.add_argument("--to", dest="last", required=True, help="YYYY-MM-DD")
    propose.add_argument("--out", type=Path, required=True, help="a new folder")
    joined = commands.add_parser("join", help="make entries where two readers agree")
    joined.add_argument("--proposal", type=Path, required=True)
    joined.add_argument(
        "--reading", type=Path, action="append", required=True, help="give it twice"
    )
    joined.add_argument("--out", type=Path, required=True, help="a new file")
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


def _propose(options: argparse.Namespace, law: Law) -> int:
    first, last = options.first, options.last
    _require(_real_day(first, "--from") <= _real_day(last, "--to"), "--to is too early")
    after = f"{int(first[:4]) + 1:04}{first[4:]}"
    _require(last < after, "a program answers for one year at most")
    _require(not options.out.exists(), f"{options.out} is there already")
    tools = Tools(options.composer.absolute(), options.engine.absolute())
    outputs = program_outputs(options.program_file)
    program = compile_program(options.root, options.program_file, tools)
    found = numbers_reached(program, outputs, first, last)
    sources = Sources(options.root, law)
    entries = load_entries(options.root)
    missing = versions_missing(program, outputs, first, last)
    lines, impossible, texts = [], [], {}
    for one, _ in without_an_entry(program, found, entries, sources):
        try:
            line = _to_read(program, one, sources, (first, last))
        except NoEntryPossible as exc:
            impossible.append(f"{one.rule or one.item[1]}: {exc}")
            continue
        lines.append(line)
        for text in line["texts"]:
            texts[text["text_sha256"]] = law(text["citation_path"])
    options.out.mkdir(parents=True)
    (options.out / "proposal.jsonl").write_text(_dump(lines), encoding="utf-8")
    for sha256, text in texts.items():
        (options.out / f"{sha256}.txt").write_bytes(text.encode())
    print(
        f"{first} to {last}: to read {len(lines)}, texts {len(texts)}, no entry "
        f"possible {len(impossible)}, no version {len(missing)}"
    )
    for line in impossible:
        print(f"no entry possible: {line}")
    for output, day, rule in missing:
        print(f"no version: {output} reads {rule}, which has none on {day}")
    return 1 if impossible or missing else 0


def _join(options: argparse.Namespace) -> int:
    _require(len(options.reading) == 2, "--reading is needed twice")
    _require(not options.out.exists(), f"{options.out} is there already")
    entries, told, differ = join(options.proposal, options.reading)
    options.out.write_text(_dump(entries), encoding="utf-8")
    for line in told:
        print(line)
    print(f"entries {len(entries)}, none for {len(differ)}")
    for line in differ:
        print(f"no entry: {line}")
    return 1 if differ else 0


def _check(options: argparse.Namespace, law: Law) -> int:
    entries = load_entries(options.root)
    sources = Sources(options.root, law)
    tools = Tools(options.composer.absolute(), options.engine.absolute())
    known: dict[tuple[str, str], tuple[Program, Item, Version]] = {}
    for path in options.program_file if entries else ():
        program = compile_program(options.root, path, tools)
        for one in numbers_reached(program, program_outputs(path), *_EVER):
            if one.rule and any(map(needs_an_entry, one.version.numbers)):
                key = one.rule, version_sha256(program, one.item, one.version)
                known.setdefault(key, (program, one.item, one.version))
    rules = {rule for rule, _ in known}
    void_ones = wrong = 0
    for key, entry in entries.items():
        where = f"line {entry.line}: {entry.rule}"
        if key not in known:
            what = "this version" if entry.rule in rules else "this rule"
            why = f"no output of a named program reads {what}"
        else:
            why = void(entry, *known[key], sources)
        if why:
            void_ones += 1
            print(f"void, {where}: {why}", file=sys.stderr)
            continue
        for why in faults(entry, known[key][2], sources):
            wrong += 1
            print(f"wrong, {where}: {why}", file=sys.stderr)
    print(f"entries {len(entries)}, void {void_ones}, wrong {wrong}")
    return 1 if void_ones or wrong else 0


def run_entries(argv: Iterable[str], law: Law | None = None) -> int:
    """Entry point of ``axiom-encode programs entries``.

    0; 1 if an entry is void or wrong, or the readers differ; 2 for bad input.
    """

    options = _parser().parse_args(list(argv))
    try:
        if options.command == "join":
            return _join(options)
        options.root = options.root.resolve()
        law = stored_law(options) if law is None else law
        return (
            _propose(options, law)
            if options.command == "propose"
            else _check(options, law)
        )
    except (OSError, RecursionError, ValueError) as exc:
        print(f"programs entries: {exc}", file=sys.stderr)
        return 2
    except yaml.YAMLError as exc:
        print(f"programs entries: not YAML: {exc}", file=sys.stderr)
        return 2
