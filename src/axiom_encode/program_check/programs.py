"""What a change may do to the program files, and nothing else.

A program file stands under ``programs/`` and may have a record of its later years
beside it. The two are one unit. A changed unit passes if

* it is gone,
* it stood on main like this before, file and record together, at the same path, or
* a script of main writes the same bytes: ``tools/extend_program_years.py`` for a
  later year, ``tools/generate_schedule_compositions.py`` for a tariff chapter.

Everything else is refused, also a new program: the composer's own files can't be
written again here yet. The declared yearly series passes only as the script writes
it. No program file and no copy of one may stand in another folder, and no symlink
or submodule may come in anywhere, because a path could then lead around this.

A test that a page marks as a requirement (``metadata.requirement``) may not drop out
of a program that uses it, whichever of these ways the change takes (``lost_tests``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from functools import lru_cache
from typing import Any, NamedTuple

import yaml

from axiom_encode.program_check import scripts
from axiom_encode.program_check.change import REGULAR, Change, CheckError, Commit

RECORD = ".years.json"
SERIES = ".axiom/dated-rule-series.json"
CHAPTERS = "programs/us/us-tariff-schedule/"
CHAPTER_RULES = "us/policies/cbp/us-tariff-schedule/generated"

_JURISDICTION = re.compile(r"[a-z]{2}(?:-[a-z0-9_]+)*")
_CHAPTER = re.compile(re.escape(CHAPTERS) + r"ch([0-9a-z]+)\.yaml")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NOT_AN_IMPORT = {"jurisdictions", "include", "exclude"}


@lru_cache(maxsize=None)
def load_yaml(content: bytes) -> Any:
    """The document, or a ``yaml.YAMLError``. Nobody may change what it returns."""
    try:
        return yaml.load(content, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except (ValueError, RecursionError) as error:
        raise yaml.YAMLError(str(error)) from error


def is_yaml(path: str) -> bool:
    return path.casefold().endswith((".yaml", ".yml"))


def is_program_path(path: str) -> bool:
    """``programs/...`` or ``<jurisdiction>/programs/...``, in any case."""
    first, *rest = path.casefold().split("/")
    if len(rest) > 1 and _JURISDICTION.fullmatch(first) and rest[0] == "programs":
        return True
    return first == "programs" and bool(rest)


def problems(change: Change) -> list[str]:
    paths = [path for path in change.changed if is_program_path(path)]
    found = [*_links(change), *_programs_elsewhere(change)]
    pairs: list[tuple[str, str]] = []
    if SERIES in change.changed:
        try:
            pairs = _new_series(change.main.read(SERIES), change.head.read(SERIES))
            written = scripts.later_years(change, change.main.name, [], pairs)
            if written.get(SERIES) != change.head.read(SERIES):
                raise CheckError(f"this isn't what {scripts.YEARS_SCRIPT} writes")
        except CheckError as error:
            found.append(f"{SERIES}: {error}")
    for unit in sorted({_unit(path) for path in paths}):
        try:
            reason = _unit_problem(change, unit, pairs)
        except CheckError as error:
            reason = str(error)
        if reason:
            found.append(f"{unit}: {reason}")
    return found


# --- a program file and its record ------------------------------------------


def _unit(path: str) -> str:
    return path.removesuffix(RECORD) + ".yaml" if path.endswith(RECORD) else path


def _record(program: str) -> str:
    return program.removesuffix(".yaml") + RECORD


def _unit_problem(
    change: Change, program: str, pairs: list[tuple[str, str]]
) -> str | None:
    old, new = (commit.entries.get(program) for commit in (change.main, change.head))
    if not program.endswith(".yaml"):
        if new is None or change.stood_on_main(program):
            return None
        return "only program files (.yaml) and their records belong here"
    record = change.head.entries.get(_record(program))
    if new is None:
        return "the program is gone, so its record has to go too" if record else None
    if new.mode != REGULAR or (record and record.mode != REGULAR):
        return "a program file and its record are ordinary files (mode 100644)"
    if change.stood_on_main(program, _record(program)):
        return None
    if record:
        return _later_year_problem(change, program, pairs)
    if chapter := _CHAPTER.fullmatch(program):
        return _chapter_problem(change, program, chapter[1])
    if old is None:
        return "new; a program file has to come from a known script, and none writes it"
    return (
        "changed, but not by a known script. It can be deleted, or put back as it "
        "stood on main before"
    )


def _later_year_problem(
    change: Change, program: str, pairs: list[tuple[str, str]]
) -> str | None:
    record = _record(program)
    try:
        commit = json.loads(change.head.read(record) or b"")["main"]
    except (ValueError, KeyError, TypeError):
        commit = None
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        return f"{record} names no commit of main"
    if commit not in change.line:
        return f"{record} names {commit}, which main doesn't have before this change"
    files = (program, record)
    if Commit(change.root, commit).only(files) != change.main.only(files):
        return f"main has another version than {commit} has; run the script again"
    written = scripts.later_years(change, commit, [program], pairs)
    for path in files:
        if change.head.read(path) != written.get(path, change.main.read(path)):
            return f"{path} isn't what {scripts.YEARS_SCRIPT} writes from {commit}"
    return None


def _chapter_problem(change: Change, program: str, chapter: str) -> str | None:
    rules = f"{CHAPTER_RULES}/ch{chapter}/ch{chapter}.yaml"
    try:
        imports = load_yaml(change.head.read(rules) or b"")["imports"]
    except (yaml.YAMLError, KeyError, TypeError):
        imports = None
    if not isinstance(imports, list) or not all(isinstance(i, str) for i in imports):
        return f"{rules} has no list of imports"
    written = scripts.chapters(change, {chapter: imports}).get(chapter)
    if written != change.head.read(program):
        return f"this isn't what {scripts.CHAPTER_SCRIPT} writes from {rules}"
    return None


def _new_series(old: bytes | None, new: bytes | None) -> list[tuple[str, str]]:
    """The two files of each series that only ``new`` declares."""
    try:
        known = {
            entry["id"] for entry in json.loads(old or b'{"series": []}')["series"]
        }
        added = [
            e["periods"]
            for e in json.loads(new or b"")["series"]
            if e["id"] not in known
        ]
        pairs = [(first["modules"][0], second["modules"][0]) for first, second in added]
    except (ValueError, KeyError, TypeError, IndexError):
        raise CheckError("a new series here isn't one of two files") from None
    if any(not isinstance(m, str) or m.startswith("-") for pair in pairs for m in pair):
        raise CheckError("a new series here isn't one of two files")
    return pairs


# --- ways around the folder -------------------------------------------------


def _links(change: Change) -> Iterator[str]:
    for path in change.changed:
        entry = change.head.entries.get(path)
        if entry and entry.mode not in (REGULAR, "100755"):
            kind = "a submodule" if entry.mode == "160000" else "a symlink"
            yield f"{path}: {kind}; this repository holds ordinary files only"


def _programs_elsewhere(change: Change) -> Iterator[str]:
    programs = {
        entry.oid
        for path, entry in change.main.entries.items()
        if is_program_path(path)
    }
    paths = [
        p for p in change.changed if p in change.head.entries and not is_program_path(p)
    ]
    change.head.fetch(filter(is_yaml, paths))
    for path in paths:
        if change.head.entries[path].oid in programs:
            yield f"{path}: a copy of a program file; they stand under programs/ only"
        elif is_yaml(path):
            try:
                document = load_yaml(change.head.read(path) or b"")
            except yaml.YAMLError:
                continue  # rule_files.py refuses what it can't read.
            if isinstance(document, dict) and {"program", "outputs"} <= document.keys():
                yield f"{path}: a program file; they stand under programs/ only"


# --- marked tests -----------------------------------------------------------


class Mark(NamedTuple):
    file: str
    rule: str
    benefit: str
    puts_out: str


def _items(document: Any, key: str) -> list[Any]:
    value = document.get(key) if isinstance(document, dict) else None
    return value if isinstance(value, list) else []


def _marks(path: str, document: Any) -> Iterator[Mark]:
    for rule in _items(document, "rules"):
        metadata = rule.get("metadata") if isinstance(rule, dict) else None
        mark = metadata.get("requirement") if isinstance(metadata, dict) else None
        if mark is not None:
            said = mark if isinstance(mark, dict) else {}
            whom = (str(said.get("benefit")), str(said.get("puts_out")))
            yield Mark(path, str(rule.get("name")), *whom)


def _file(target: str) -> str:
    """``us:policies/x#rule`` -> ``us/policies/x.yaml``."""
    return target.split("#")[0].replace(":", "/", 1) + ".yaml"


def _scope(program: Mapping[str, Any]) -> Iterator[str]:
    """The files that a program lists, as the composer finds them."""
    state = str(program.get("program")).split("/")[0]
    scope = program.get("scope")
    for key, entries in (scope if isinstance(scope, dict) else {}).items():
        if key in _NOT_AN_IMPORT or not isinstance(entries, list):
            continue
        prefix = {"federal": "us", "state": state}.get(key, key)
        for entry in map(str, entries):
            yield _file(entry if ":" in entry else f"{prefix}:{entry}")


def _names(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield from _NAME.findall(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _names(item)
    elif isinstance(value, list):
        for item in value:
            yield from _names(item)


def _program(commit: Commit, path: str) -> tuple[dict[str, Any], set[str]]:
    """A program and the names that its outputs and joins use."""
    document = load_yaml(commit.read(path) or b"")
    if not isinstance(document, dict):
        return {}, set()
    parts = (document.get("outputs"), document.get("transformations"))
    return document, {name for part in parts for name in _names(part)}


def marked_tests(commit: Commit, program: str) -> set[Mark]:
    """The marked rules that a program names, from every file that it reads."""
    document, names = _program(commit, program)
    found: set[Mark] = set()
    seen: set[str] = set()
    files = set(_scope(document))
    while files:
        commit.fetch(files)
        seen |= files
        following: set[str] = set()
        for path in files:
            rules = load_yaml(commit.read(path) or b"")
            found.update(mark for mark in _marks(path, rules) if mark.rule in names)
            following |= {_file(str(target)) for target in _items(rules, "imports")}
        files = following - seen
    return found


def lost_tests(change: Change) -> list[str]:
    """Marked rules that a program on main uses and no longer uses after the change."""
    if not any(map(is_yaml, change.changed)):
        return []
    try:
        pages = [
            path
            for path in change.main.mentioning(["requirement:"])
            if path.endswith(".yaml") and not is_program_path(path)
        ]
        marked = {
            mark.rule
            for path in pages
            for mark in _marks(path, load_yaml(change.main.read(path) or b""))
        }
        found = []
        for program in filter(is_program_path, change.main.entries) if marked else ():
            if program not in change.head.entries or not program.endswith(".yaml"):
                continue
            if marked.isdisjoint(_program(change.main, program)[1]):
                continue
            left = marked_tests(change.main, program) - marked_tests(
                change.head, program
            )
            for mark in sorted(left):
                found.append(
                    f"{program}: {mark.rule} ({mark.file}) is marked as a requirement "
                    f"for {mark.benefit} and drops out; if that is meant, delete the "
                    "program first"
                )
        return found
    except yaml.YAMLError as error:
        raise CheckError(f"the marked tests can't be read: {error}") from None
