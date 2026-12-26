"""Older amounts that two readers have found to go on: the list of entries.

``axiom-encode programs amounts`` names every amount that an answer reads and that
began before the program's year. Nothing in the files says whether such an amount
still holds. An entry says it, for one version of one rule, in
``.axiom/composer/amounts-that-stay.jsonl`` of the RuleSpec checkout. One line is one
entry::

    {"rule": "us:statutes/26/9#age_limit",
     "version_sha256": "...",
     "texts": [{"citation_path": "us/statute/26/9", "text_sha256": "..."}],
     "hints": ["the text says 'inflation'"],
     "reading": "fixed",
     "readers": [{"model": "...", "read_at": "2027-01-04",
                  "words": "has not attained the age of 19",
                  "adjusts": "none", "answers": ["only the limit in (b) rises"]},
                 {...}]}

**Three readings.** ``fixed``: the law states the amount and nothing in the section
changes it from year to year. ``base``: the law states the start of an increase that
another rule works out. ``read_by`` names that one rule with its hash, and the amount
goes on only where no other rule reads it. ``until``: like ``fixed``, up to
``last_day``.

**A script proposes, two readers read.** The address, the hash, the texts and the hints
come from ``propose``. Each reader gives the rest, from the whole stored text: the
reading, the words that state the amount, the words by which the section adjusts any
amount from year to year (or ``none``), and an answer to each hint. The two are models
of two companies. ``join`` makes an entry only where they agree.

**What makes an entry void.** The rule's version or its proof changed, a stored text
changed, there is another hint now, or the rule named by ``read_by`` changed. A void
entry does nothing and is no error. ``check`` names it. An entry of another form, or
with words that the stored text doesn't have, is an error.

**What an entry doesn't say:** whether the law was changed after its text was stored.
The entry also takes the models' names on trust.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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
from axiom_encode.dated_rule_join import DatedRuleJoinError
from axiom_encode.judges.client import model_family
from axiom_encode.program_amounts import (
    OlderAmount,
    _numbers,
    _proof,
    _read_program_file,
    _read_slot_map,
    _unclear,
    older_amounts,
    version_sha256,
)
from axiom_encode.program_assemble import AssembleError, Module, Rule
from axiom_encode.program_facts import FactsError, load_facts
from axiom_encode.program_slots import load_closure
from axiom_encode.program_years import Years, load_years

ENTRIES_FILE = (".axiom", "composer", "amounts-that-stay.jsonl")
READINGS = ("fixed", "base", "until")
NONE = "none"
#: What ``propose`` gives, and what the readers may not change.
_GIVEN = ("rule", "version_sha256", "texts", "hints")
_EXTRA = {"fixed": None, "base": "read_by", "until": "last_day"}
_READER = {"model", "read_at", "words", "adjusts", "answers"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
#: Words of a section that may change an amount of it from year to year.
_CHANGES = (
    ("inflation", re.compile(r"\binflation", re.I)),
    ("cost of living", re.compile(r"\bcosts?[- ]of[- ]living", re.I)),
    ("price index", re.compile(r"\bprice ind(?:ex|ices)", re.I)),
    ("indexed", re.compile(r"\bindex(?:ed|ing|ation)\b", re.I)),
    ("adjust", re.compile(r"\badjust(?!ed (?:gross|taxable|current))", re.I)),
    ("substituting", re.compile(r"\bsubstitut", re.I)),
)
_YEAR = re.compile(r"(?<![\d.,$§-])(?:19|20)\d\d(?![\d.,]\d|\d|-\d)")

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
    texts: tuple[tuple[str, str], ...]
    hints: tuple[str, ...]
    reading: str
    readers: tuple[Mapping[str, Any], ...]
    #: The one rule that may read a ``base``, and its hash.
    read_by: tuple[str, str] | None = None
    last_day: str | None = None
    line: int = 0


@dataclass(frozen=True)
class Sources:
    """What an entry stands on: the rules, the yearly papers and the stored law."""

    modules: Mapping[str, Module]
    years: Years
    law: Law

    def rule(self, ref: str) -> Rule | None:
        target, _, name = ref.partition("#")
        module = self.modules.get(target)
        found = [rule for rule in module.rules if rule.name == name] if module else []
        return found[0] if len(found) == 1 else None

    @cached_property
    def papers(self) -> dict[str, dict[Rule, set[frozenset[str]]]]:
        """By series, what the papers of its years state for each rule.

        The rules of one name count as one, and the first one stands for them.
        """

        found: dict[str, dict[Rule, set[frozenset[str]]]] = {}
        for series in self.years.series:
            stated = found.setdefault(series.id, {})
            named: dict[str, Rule] = {}
            for target in (item for year in series.periods for item in year.modules):
                module = self.modules.get(target)
                for rule in module.value_rules() if module else ():
                    for version in range(len(rule.days)):
                        if values := _values(rule, version):
                            one = named.setdefault(rule.name, rule)
                            stated.setdefault(one, set()).add(values)
        return found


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


def _reader(value: Any, hints: Sequence[str], where: str) -> dict[str, Any]:
    _require(
        isinstance(value, dict) and set(value) == _READER,
        f"{where} needs {', '.join(sorted(_READER))}",
    )
    read = {key: _text(value[key], f"{where}: {key}") for key in ("model", "adjusts")}
    _require(
        model_family(read["model"]) != "unknown",
        f"{where}: whose model is {read['model']!r}?",
    )
    read["read_at"] = _real_day(value["read_at"], f"{where}: read_at")
    read["words"] = _text(value["words"], f"{where}: words")
    for key in ("words", "adjusts"):
        _require(
            len(read[key].split()) > 2 or (key == "adjusts" and read[key] == NONE),
            f"{where}: {key} has to quote at least three words",
        )
    answers = value["answers"]
    _require(
        isinstance(answers, list) and len(answers) == len(hints),
        f"{where} needs one answer to each hint",
    )
    read["answers"] = [_text(item, f"{where}: an answer") for item in answers]
    return read


def _two_readers(
    values: Any, reading: str, last_day: str | None, hints: Sequence[str]
) -> tuple[Mapping[str, Any], ...]:
    _require(isinstance(values, list) and len(values) == 2, "it needs two readers")
    readers = tuple(
        _reader(value, hints, f"reader {place}")
        for place, value in enumerate(values, 1)
    )
    one, other = (model_family(reader["model"]) for reader in readers)
    _require(one != other, f"both readers are models of one company, {one}")
    without = [reader["adjusts"] == NONE for reader in readers]
    _require(
        without[0] == without[1],
        "only one reader found words that adjust an amount from year to year",
    )
    if reading == "base":
        _require(not without[0], "a base needs the words that increase it")
    if last_day is not None:
        after = date.fromisoformat(last_day) + timedelta(days=1)
        for reader in readers:
            _require(
                {last_day[:4], str(after.year)} & set(_YEAR.findall(reader["words"])),
                f"the words of {reader['model']} don't print the year of {last_day}",
            )
    return readers


def parse_entry(value: Any, line: int = 0) -> Entry:
    """One entry, or an ``EntriesError`` that says what is wrong with its form."""

    _require(isinstance(value, dict), "it is no JSON object")
    reading = value.get("reading")
    _require(reading in READINGS, f"the reading is none of {', '.join(READINGS)}")
    extra = _EXTRA[reading]
    wanted = {*_GIVEN, "reading", "readers", *([extra] if extra else [])}
    _require(
        set(value) == wanted,
        f"a {reading} entry has exactly {', '.join(sorted(wanted))}",
    )
    rule = _text(value["rule"], "rule")
    _require(
        re.fullmatch(r"[\w-]+:[^#\s]+#\w+", rule), f"{rule!r} is no rule's address"
    )
    sha256 = value["version_sha256"]
    _require(
        isinstance(sha256, str) and _SHA256.fullmatch(sha256),
        "version_sha256 is no sha256",
    )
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
    hints = value["hints"]
    _require(isinstance(hints, list), "hints is no list")
    hints = tuple(_text(hint, "a hint") for hint in hints)
    read_by = last_day = None
    if reading == "base":
        read_by = _pairs(value["read_by"], ("rule", "rule_sha256"), "read_by")
    if reading == "until":
        last_day = _real_day(value["last_day"], "last_day")
        _require(last_day < "9999", "until needs a real last day")
    readers = _two_readers(value["readers"], reading, last_day, hints)
    return Entry(rule, sha256, texts, hints, reading, readers, read_by, last_day, line)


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


def _section(path: str) -> str:
    """The whole section that a federal path is a part of. Other paths stay."""

    parts = path.split("/")
    if parts[:2] == ["us", "statute"]:
        return "/".join(parts[:4])
    if parts[:2] == ["us", "regulation"]:
        return "/".join(parts[:5])
    return path


def _quotes(atoms: Iterable[Any]) -> Iterator[tuple[str, str]]:
    """The citation path of each source that a proof names, and the words it quotes."""

    for atom in atoms:
        source = atom.get("source") if isinstance(atom, Mapping) else None
        if isinstance(source, Mapping) and source.get("corpus_citation_path"):
            yield str(source["corpus_citation_path"]), str(source.get("excerpt") or "")


def _spaced(text: str) -> str:
    return " ".join(text.split())


def _values(rule: Rule, version: int) -> frozenset[str]:
    """The version's numbers, however they are written: 2_200.0 is 2200."""

    found = set()
    for number in _numbers(rule, version, {}):
        try:
            found.add(f"{Decimal(number.replace('_', '')).normalize():f}")
        except InvalidOperation:
            found.add(number)
    return frozenset(found)


def _paper_hints(rule: Rule, version: int, sources: Sources) -> Iterator[str]:
    own = _values(rule, version)
    for series, papers in sorted(sources.papers.items()):
        for paper, stated in papers.items():
            if paper.name == rule.name:
                does = "changes it" if len(stated) > 1 else "states it"
                yield f"the yearly paper {series} has a rule of this name and {does}"
        # Another name says less, so only an amount of the same kind is worth a look.
        changed = {
            value
            for paper, stated in papers.items()
            if len(stated) > 1 and (paper.dtype, paper.unit) == (rule.dtype, rule.unit)
            for value in set().union(*stated) - set.intersection(*map(set, stated))
        }
        if shared := sorted(own & changed):
            yield (
                f"the yearly paper {series} also states {', '.join(shared)} and "
                "changes it"
            )


def _hints(
    rule: Rule, version: int, texts: Mapping[str, str], sources: Sources
) -> tuple[str, ...]:
    """What a reader has to look at, always the same for the same files and texts."""

    law = "\n".join(texts.values())
    found = [
        f"the text says '{word}'" for word, pattern in _CHANGES if pattern.search(law)
    ]
    first = rule.days[version][0][:4]
    if years := sorted({year for year in _YEAR.findall(law) if year >= first}):
        found.append(f"the text names the years {', '.join(years)}")
    found += _paper_hints(rule, version, sources)
    spaced = _spaced(law)
    found += [
        f"the text doesn't have the proof's words '{_spaced(quote)[:80]}'"
        for _, quote in _quotes(_proof(rule, version))
        if quote.strip() and _spaced(quote) not in spaced
    ]
    return tuple(dict.fromkeys(found))


def _cited(rule: Rule, version: int, sources: Sources) -> dict[str, str]:
    """The stored sections that the version's proof cites, or else its file."""

    paths = {path for path, _ in _quotes(_proof(rule, version))}
    module = sources.modules[rule.module]
    if not paths and module.citation:
        paths = {module.citation}
    if not paths:
        raise NoEntryPossible("neither its proof nor its file names a stored text")
    try:
        return {path: sources.law(path) for path in sorted(map(_section, paths))}
    except CorpusResolutionError as exc:
        raise NoEntryPossible(f"its text can't be read: {exc}") from exc


def _hashes(rule: Rule | None) -> list[str]:
    versions = range(len(rule.days)) if rule is not None else ()
    return [version_sha256(rule, version) for version in versions]


def given(rule: Rule, version: int | None, sources: Sources) -> dict[str, Any]:
    """The part of an entry that no reader writes."""

    if version is None:
        raise NoEntryPossible("a rule without versions can't have an entry")
    sha256 = version_sha256(rule, version)
    if sha256 not in _hashes(sources.rule(rule.ref)):
        # An entry of the program file, or a rule that joins several years.
        raise NoEntryPossible("no rule file states it like this")
    texts = _cited(rule, version, sources)
    return {
        "rule": rule.ref,
        "version_sha256": sha256,
        "texts": [
            {
                "citation_path": path,
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for path, text in texts.items()
        ],
        "hints": list(_hints(rule, version, texts, sources)),
    }


def rule_sha256(rule: Rule) -> str:
    """A hash of what the rule says in all of its versions."""

    said = ",".join(_hashes(rule) or [version_sha256(rule, None)])
    return hashlib.sha256(said.encode()).hexdigest()


# --- whether an entry holds --------------------------------------------------------


def read_sources(
    root: Path, entries: Iterable[Entry], found: Iterable[OlderAmount], law: Law
) -> Sources:
    """The rule files that the entries and the amounts name, and the yearly papers."""

    refs = {ref for item in found for ref in (item.rule.ref, *item.direct)}
    for entry in entries:
        refs |= {entry.rule, *(entry.read_by or ())[:1]}
    years = load_years(root)
    targets = {ref.partition("#")[0] for ref in refs} | {*years.modules()}
    return Sources(load_closure(root, targets), years, law)


def void(entry: Entry, sources: Sources) -> str | None:
    """Why the entry doesn't hold any more, or ``None``."""

    rule = sources.rule(entry.rule)
    hashes = _hashes(rule)
    if rule is None:
        return "there is no such rule now"
    if entry.version_sha256 not in hashes:
        return "the rule has no version with this hash now"
    try:
        now = given(rule, hashes.index(entry.version_sha256), sources)
    except NoEntryPossible as exc:
        return str(exc)
    if entry.texts != tuple(tuple(text.values()) for text in now["texts"]):
        return "a stored text is another one now"
    if entry.hints != tuple(now["hints"]):
        new = [hint for hint in now["hints"] if hint not in entry.hints]
        return f"there are other hints now{': ' if new else ''}{'; '.join(new)}"
    if entry.read_by is not None:
        reader = sources.rule(entry.read_by[0])
        if reader is None or rule_sha256(reader) != entry.read_by[1]:
            return f"{entry.read_by[0]} is another rule now"
    return None


def faults(entry: Entry, sources: Sources) -> list[str]:
    """What is wrong with an entry that isn't void."""

    texts = [_spaced(sources.law(path)) for path, _ in entry.texts]
    found = [
        f"the stored text doesn't have the {key} of {reader['model']}"
        for reader in entry.readers
        for key in ("words", "adjusts")
        if reader[key] != NONE and not any(reader[key] in text for text in texts)
    ]
    if entry.read_by is not None:
        name = entry.rule.partition("#")[2]
        reader = sources.rule(entry.read_by[0])
        if reader is None or name not in reader.reads:
            found.append(f"{entry.read_by[0]} doesn't read {name}")
    return found


def without_an_entry(
    found: Iterable[OlderAmount],
    entries: Mapping[tuple[str, str], Entry],
    sources: Sources,
    last: str,
) -> list[tuple[OlderAmount, str]]:
    """The older amounts that no entry covers up to ``last``, and why."""

    missing = []
    for item in found:
        entry = entries.get((item.rule.ref, item.sha256))
        why = "no entry" if entry is None else void(entry, sources)
        if entry is not None and why is None:
            why = "; ".join(faults(entry, sources)) or None
        if entry is not None and why is None and entry.last_day is not None:
            if entry.last_day < min(last, item.ends or last):
                why = f"its entry ends on {entry.last_day}"
        if entry is not None and why is None and entry.read_by is not None:
            if others := sorted({*item.direct} - {entry.read_by[0]}):
                why = f"its entry is for {entry.read_by[0]}, but {others[0]} reads it"
        if why is not None:
            missing.append((item, why))
    return missing


# --- proposing and joining ---------------------------------------------------------


def _to_read(item: OlderAmount, sources: Sources) -> dict[str, Any]:
    """One line for a reader: what the script gives, what it's about, what to fill."""

    told = given(item.rule, item.version, sources)
    return told | {
        "about": {
            "source": item.rule.raw.get("source"),
            "unit": item.rule.unit,
            "numbers": list(item.numbers),
            "version": item.rule.raw["versions"][item.version],
            "read_by": [
                {"rule": ref, "rule_sha256": rule_sha256(reader)}
                for ref in item.direct
                if (reader := sources.rule(ref)) is not None
            ],
            "read_by_an_answer": sorted(
                ref for ref in item.direct if sources.rule(ref) is None
            ),
        },
        "reading": "",
        "last_day": "",
        "reader": {
            "model": "",
            "read_at": "",
            "words": "",
            "adjusts": "",
            "answers": ["" for _ in told["hints"]],
        },
    }


_LINE = {*_GIVEN, "about", "reading", "last_day", "reader"}


def _filled(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    found = {}
    for number, value in _lines(path):
        where = f"{path.name}, line {number}"
        _require(
            isinstance(value, dict) and set(value) == _LINE, f"{where}: other fields"
        )
        key = (value["rule"], value["version_sha256"])
        _require(key not in found, f"{where}: {value['rule']} is there twice")
        found[key] = value
    return found


def join(
    proposal: Path, readings: Sequence[Path]
) -> tuple[list[dict[str, Any]], list[str]]:
    """The entries on which the two readers agree, and why the others are none."""

    proposed = _filled(proposal)
    read = [_filled(path) for path in readings]
    entries, differ = [], []
    for key, line in proposed.items():
        both = [part.get(key) for part in read]
        try:
            _require(all(both), "a reader has left it out")
            for part in both:
                same = all(part[name] == line[name] for name in (*_GIVEN, "about"))
                _require(same, "a reader has changed what the script gives")
            said = {(part["reading"], part["last_day"]) for part in both}
            told = " and ".join(
                sorted(" ".join(item).strip() or "nothing" for item in said)
            )
            _require(len(said) == 1, f"the readers differ: {told}")
            [(reading, last_day)] = said
            _require(
                (reading == "until") == bool(last_day), "a last day belongs to until"
            )
            entry = {name: line[name] for name in _GIVEN} | {"reading": reading}
            if reading == "until":
                entry["last_day"] = last_day
            if reading == "base":
                by, answers = (
                    line["about"]["read_by"],
                    line["about"]["read_by_an_answer"],
                )
                _require(
                    len(by) == 1 and not answers,
                    "a base is for one rule only, and several read it",
                )
                [entry["read_by"]] = by
            entry["readers"] = [part["reader"] for part in both]
            parse_entry(entry)
        except EntriesError as exc:
            differ.append(f"{key[0]}: {exc}")
            continue
        entries.append(entry)
    for part in read:
        differ += [
            f"{rule}: nobody proposed it" for rule, _ in sorted({*part} - {*proposed})
        ]
    return entries, differ


# --- the commands ------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs entries",
        description="The older amounts that two readers have found to go on.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    propose = commands.add_parser(
        "propose", help="write what two readers have to read, for one program"
    )
    check = commands.add_parser("check", help="check the entries of a checkout")
    for command in (propose, check):
        command.add_argument(
            "--root", type=Path, required=True, help="RuleSpec checkout"
        )
        command.add_argument(
            "--corpus", type=Path, required=True, help="axiom-corpus checkout"
        )
        command.add_argument(
            "--corpus-release-public-key",
            help="check the pinned release with this key instead of a signing broker",
        )
    which = propose.add_mutually_exclusive_group(required=True)
    which.add_argument("--slot-map", type=Path, help="the request of the composer")
    which.add_argument("--program-file", type=Path, help="a program written by hand")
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


def _stored_law(options: argparse.Namespace) -> Law:
    """The texts of the release that the checkout pins, checked by its signature."""

    from axiom_encode.toolchain import (
        load_rulespec_local_corpus_release,
        local_corpus_release_verification,
    )

    key = options.corpus_release_public_key
    with local_corpus_release_verification(key) if key else nullcontext():
        release = load_rulespec_local_corpus_release(options.root, options.corpus)
    return lambda path: resolve_local_corpus_source(path, release).body


def _propose(options: argparse.Namespace, law: Law) -> int:
    root, first, last = options.root, options.first, options.last
    _require(_real_day(first, "--from") <= _real_day(last, "--to"), "--to is too early")
    _require(not options.out.exists(), f"{options.out} is there already")
    if options.slot_map is not None:
        read = _read_slot_map(root, options.slot_map)
    else:
        read = _read_program_file(root, options.program_file)
    program, outputs, result, years = read
    if unclear := _unclear(outputs, result):
        raise EntriesError(f"the program isn't clear: {unclear[0]}")
    found = older_amounts(outputs, result, years, load_facts(root), first, last)
    entries = load_entries(root)
    sources = read_sources(root, entries.values(), found, law)
    lines, impossible, texts = [], [], {}
    for item, why in without_an_entry(found, entries, sources, last):
        try:
            line = _to_read(item, sources)
        except NoEntryPossible as exc:
            impossible.append(f"{item.rule.ref}: {exc}")
            continue
        lines.append(line)
        for text in line["texts"]:
            texts[text["text_sha256"]] = law(text["citation_path"])
    options.out.mkdir(parents=True)
    (options.out / "proposal.jsonl").write_text(_dump(lines), encoding="utf-8")
    for sha256, text in texts.items():
        (options.out / f"{sha256}.txt").write_bytes(text.encode())
    print(
        f"{program}, {first} to {last}: older amounts {len(found)}, to read "
        f"{len(lines)}, texts {len(texts)}"
    )
    for line in impossible:
        print(f"no entry possible: {line}")
    return 0


def _join(options: argparse.Namespace) -> int:
    _require(len(options.reading) == 2, "--reading is needed twice")
    _require(not options.out.exists(), f"{options.out} is there already")
    entries, differ = join(options.proposal, options.reading)
    options.out.write_text(_dump(entries), encoding="utf-8")
    print(f"entries {len(entries)}, none for {len(differ)}")
    for line in differ:
        print(f"no entry: {line}")
    return 1 if differ else 0


def _check(options: argparse.Namespace, law: Law) -> int:
    entries = load_entries(options.root).values()
    sources = read_sources(options.root, entries, (), law)
    wrong = 0
    for entry in entries:
        if why := void(entry, sources):
            print(f"void, line {entry.line}: {entry.rule}: {why}")
            continue
        for why in faults(entry, sources):
            wrong += 1
            print(f"wrong, line {entry.line}: {entry.rule}: {why}", file=sys.stderr)
    print(f"entries {len(entries)}, wrong {wrong}")
    return 1 if wrong else 0


def run_entries(argv: Iterable[str], law: Law | None = None) -> int:
    """Entry point of ``axiom-encode programs entries``.

    0; 1 if an entry is wrong or the readers differ; 2 for bad input.
    """

    options = _parser().parse_args(list(argv))
    try:
        if options.command == "join":
            return _join(options)
        options.root = options.root.resolve()
        law = _stored_law(options) if law is None else law
        return (
            _propose(options, law)
            if options.command == "propose"
            else _check(options, law)
        )
    except (OSError, ValueError, AssembleError, FactsError, DatedRuleJoinError) as exc:
        print(f"programs entries: {exc}", file=sys.stderr)
        return 2
    except yaml.YAMLError as exc:
        print(f"programs entries: not YAML: {exc}", file=sys.stderr)
        return 2
