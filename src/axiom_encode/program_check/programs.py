"""What a change may do to the program files, and nothing else.

A program file stands under ``programs/`` and may have a record of its later years
under ``.axiom/program-years/``. The two are one unit. A changed unit passes if

* it is gone,
* it stood on main like this before, file and record together, at the same path,
* it is a tariff chapter and main's generator writes the same bytes, or
* main's script for later years has nothing against it.

Main's copy of that script (``tools/extend_program_years.py --check``) also judges the
declared yearly series, asks whether every record still fits the rule files, and
refuses a program that changes together with the script or its tests. A record that
doesn't fit on main already is a note, unless the change touches what it is about.

Everything else is refused, also a new program: the composer's own files can't be
written again here yet. No program file may stand in another folder, whatever its
name, and no symlink or submodule may come in anywhere, because a path could then
lead around this.

A test that a page marks as a requirement (``metadata.requirement``) may not drop out
of a program that uses it, whichever of these ways the change takes (``lost_tests``).
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Iterator, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from axiom_encode import program_assemble
from axiom_encode.program_check import scripts
from axiom_encode.program_check.change import REGULAR, Change, CheckError, Commit

RECORDS = ".axiom/program-years/"
SERIES = ".axiom/dated-rule-series.json"
#: What the YAML loader raises for a text that isn't readable, besides its own error.
UNREADABLE = (ValueError, RecursionError, LookupError, AttributeError, TypeError)
CHAPTERS = "programs/us/us-tariff-schedule/"
CHAPTER_RULES = "us/policies/cbp/us-tariff-schedule/generated"

_JURISDICTION = re.compile(r"[a-z]{2}(?:-[a-z0-9_]+)*")
_CHAPTER = re.compile(re.escape(CHAPTERS) + r"ch([0-9a-z]+)\.yaml")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NOT_AN_IMPORT = {"jurisdictions", "include", "exclude"}


@lru_cache(maxsize=None)
def load_yaml(content: bytes) -> Any:
    """The document, or a ``yaml.YAMLError``. Nobody may change what it returns."""
    try:
        return yaml.load(content, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except UNREADABLE as error:
        raise yaml.YAMLError(str(error)) from error


def _document(commit: Commit, path: str) -> Any:
    """The document in a file of a commit; None if nobody can read one there."""
    try:
        return load_yaml(commit.read(path) or b"")
    except yaml.YAMLError:
        return None


def is_yaml(path: str) -> bool:
    return path.casefold().endswith((".yaml", ".yml"))


def is_program_path(path: str) -> bool:
    """``programs/...`` or ``<jurisdiction>/programs/...``, in any case."""
    first, *rest = path.casefold().split("/")
    if len(rest) > 1 and _JURISDICTION.fullmatch(first) and rest[0] == "programs":
        return True
    return first == "programs" and bool(rest)


def problems(change: Change) -> list[str]:
    found = [*_links(change), *_programs_elsewhere(change)]
    allowed: list[str] = []
    asked: list[str] = []
    for unit in sorted({unit for path in change.changed if (unit := _unit(path))}):
        files = (unit, _record(unit)) if _record(unit) else (unit,)
        try:
            if _gone_or_as_before(change, files):
                allowed += files
            elif reason := _refusal(change, unit):
                found.append(f"{unit}: {reason}")
            elif chapter := _chapter(change, unit):
                if reason := _chapter_problem(change, unit, chapter):
                    found.append(f"{unit}: {reason}")
                allowed += files
            else:
                asked.append(unit)
        except CheckError as error:
            found.append(f"{unit}: {error}")
    return [*found, *_later_years(change, asked, allowed)]


# --- a program file and its record ------------------------------------------


def _unit(path: str) -> str | None:
    """The program that a path belongs to, or the path itself if it fits no program."""
    if path.startswith(RECORDS) and path.endswith(".json"):
        return f"programs/{path.removeprefix(RECORDS).removesuffix('.json')}.yaml"
    return path if path.startswith(RECORDS) or is_program_path(path) else None


def _record(program: str) -> str | None:
    """Where the script for later years puts the record of this program."""
    if program.startswith("programs/") and program.endswith(".yaml"):
        inside = program.removeprefix("programs/").removesuffix(".yaml")
        return f"{RECORDS}{inside}.json"
    return None


def _gone_or_as_before(change: Change, files: tuple[str, ...]) -> bool:
    if files[0] not in change.after.entries:
        return not any(path in change.after.entries for path in files)
    return change.stood_on_main(*files)


def _chapter(change: Change, program: str) -> str | None:
    """The tariff chapter; with a record, it is a question for the other script."""
    found = _CHAPTER.fullmatch(program)
    if found and _record(program) not in change.after.entries:
        return found[1]
    return None


def _refusal(change: Change, program: str) -> str | None:
    """Why no script is asked: the file isn't one that a script could have written."""
    record = _record(program)
    if record is None:
        return "only program files (.yaml) belong here, each under programs/"
    entries = [change.after.entries.get(path) for path in (program, record)]
    if entries[0] is None:
        return f"the program is gone, so its record {record} has to go too"
    if any(entry and entry.mode != REGULAR for entry in entries):
        return "a program file and its record are ordinary files (mode 100644)"
    return None


def _later_years(change: Change, asked: list[str], allowed: list[str]) -> list[str]:
    """What main's script for later years says; it judges every unit in ``asked``."""
    series = SERIES in change.changed
    if change.main.read(scripts.YEARS_SCRIPT) is None:
        why = "changed, but main has no script that writes it. Leave it as main has it"
        other = ", put back an earlier version of main, or delete it with its record"
        found = [f"{unit}: {why}{other}" for unit in asked]
        return [*found, *([f"{SERIES}: {why}"] if series else [])]
    records = any(path.startswith(RECORDS) for path in change.after.entries)
    if not (asked or series or (records and any(map(is_yaml, change.changed)))):
        return []
    before, after = change.before.name, change.after.name
    try:
        found = scripts.years_check(change, before, after)
        if found and allowed:
            # The script knows no deletion, no older version and no tariff chapter.
            found = scripts.years_check(change, change.settled(allowed), after)
        known = scripts.years_check(change, before, before) if found else []
    except CheckError as error:
        return [str(error)]
    touched = {p for p in change.changed if is_yaml(p) or p.startswith(RECORDS)}
    touched |= {record for unit in asked if (record := _record(unit))}
    refused = []
    for point in found:
        # Main has this already, and it names no file of the change.
        if point in known and not any(path in point for path in touched):
            change.notes.append(point)
        else:
            refused.append(point)
    return refused


def _chapter_problem(change: Change, program: str, chapter: str) -> str | None:
    rules = f"{CHAPTER_RULES}/ch{chapter}/ch{chapter}.yaml"
    try:
        imports = load_yaml(change.after.read(rules) or b"")["imports"]
    except (yaml.YAMLError, KeyError, TypeError):
        imports = None
    if not isinstance(imports, list) or not all(isinstance(i, str) for i in imports):
        return f"{rules} has no list of imports"
    written = scripts.chapters(change, {chapter: imports}).get(chapter)
    if written != change.after.read(program):
        return f"this isn't what {scripts.CHAPTER_SCRIPT} writes from {rules}"
    return None


# --- ways around the folder -------------------------------------------------


def _links(change: Change) -> Iterator[str]:
    for path in change.changed:
        entry = change.after.entries.get(path)
        if entry and entry.mode not in (REGULAR, "100755"):
            kind = "a submodule" if entry.mode == "160000" else "a symlink"
            yield f"{path}: {kind}; this repository holds ordinary files only"


def _place_of_request(content: bytes) -> str:
    """Where a request of the composer with this content stands.

    A request (slot map) names the program and its outputs too. The composer's own
    reader decides, and it takes no key that it doesn't know, so no program passes
    as one. The place is the one where ``programs assemble --check-all`` looks.
    ``CheckError`` has the reader's reason if it is no request.
    """
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder, "request.yaml")
        file.write_bytes(content)
        try:
            named = program_assemble.load_slot_map(file).program_file
            return program_assemble.slot_map_of(named)
        except (yaml.YAMLError, *UNREADABLE) as error:
            raise CheckError(str(error)) from error


def _programs_elsewhere(change: Change) -> Iterator[str]:
    """The content says what a program is, not the name of the file."""
    new = change.after.entries
    paths = [p for p in change.changed if p in new and not is_program_path(p)]
    change.after.fetch(paths)
    for path in paths:
        document = _document(change.after, path)
        if not isinstance(document, dict) or not {"program", "outputs"} <= set(
            document
        ):
            continue
        only = "they stand under programs/ only"
        try:
            place = _place_of_request(change.after.read(path) or b"")
        except CheckError as error:
            if path.startswith(f"{program_assemble.SLOT_MAPS_ROOT}/"):
                yield f"{path}: no request of the composer: {error}. Program files: {only}"
            else:
                yield f"{path}: a program file; {only}"
            continue
        if place != path:
            yield f"{path}: a request of the composer; this one stands at {place}"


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
    document = _document(commit, path)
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
            rules = _document(commit, path)
            found.update(mark for mark in _marks(path, rules) if mark.rule in names)
            following |= {_file(str(target)) for target in _items(rules, "imports")}
        files = following - seen
    return found


def lost_tests(change: Change) -> list[str]:
    """Marked rules that a program on main uses and no longer uses after the change.

    A program that comes back is compared with its last version on main. Otherwise a
    test could drop out in two steps: delete the program, then put an older one back.
    A rule that has lost its mark on main since then doesn't count any more.
    """
    if not any(map(is_yaml, change.changed)):
        return []
    found = []
    for program in filter(is_program_path, change.after.entries):
        if not program.endswith(".yaml"):
            continue
        known = program in change.before.entries
        old = change.before if known else change.last_with(program)
        lost = marked_tests(old, program) if old else set()
        if lost:
            lost -= marked_tests(change.after, program)
        for mark in sorted(lost):
            if mark in _marks(mark.file, _document(change.before, mark.file)):
                found.append(
                    f"{program}: {mark.rule} ({mark.file}) is marked as a requirement "
                    f"for {mark.benefit} and drops out. Keep it in the program. If the "
                    "mark is wrong, delete the program, correct the page, and put the "
                    "program back, one change after the other"
                )
    return found
