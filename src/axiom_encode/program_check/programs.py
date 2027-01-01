"""What a change may do to the program files, and nothing else.

A program file stands under ``programs/`` and may have a record of its later years
under ``.axiom/program-years/``. The two are one unit. A changed unit passes if

* it is gone,
* it stood on main like this before, file and record together, at the same path (that
  isn't enough for a program of the composer; where one stands now, only main's last
  change may be undone),
* it is a tariff chapter and main's generator writes the same bytes,
* it has a request of the composer, and the script writes the same bytes from main's
  files (``composed``), or
* main's script for later years has nothing against it.

Main's copy of that script (``tools/extend_program_years.py --check``) also judges the
declared yearly series, asks whether every record still fits the rule files, and
refuses a program that changes together with the script or its tests. A record that
doesn't fit on main already is a note, unless the change touches what it is about.

Everything else is refused, also a new program without a request, and one that has the
name of another program. No program file may stand in another folder, whatever its name,
and no symlink or submodule may come in anywhere, because a path could then lead around
this. A request has two places, both by the program that it names: where it
waits, and where it stands beside its program.

A test that a page marks as a requirement (``metadata.requirement``) may not drop out
of a program that uses it, whichever of these ways the change takes (``lost_tests``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from functools import lru_cache
from typing import Any, NamedTuple

import yaml

from axiom_encode import program_assemble
from axiom_encode.program_check import composed, scripts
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


def problems(change: Change, writer: composed.Writer | None = None) -> list[str]:
    """``writer`` writes the composer's programs again. Without it they are refused."""
    elsewhere = dict(_programs_elsewhere(change))
    found = [*_links(change), *(f"{path}: {why}" for path, why in elsewhere.items())]
    allowed: list[str] = []
    asked: list[str] = []
    requests: dict[str, str] = {}
    changed = [path for path in change.changed if path not in elsewhere]
    for unit in sorted({unit for path in changed if (unit := _unit(path))}):
        files = tuple(filter(None, (unit, _record(unit))))
        request = composed.request_of(change, unit)
        try:
            if reason := _without_its_request(change, unit, request):
                found.append(f"{unit}: {reason}")
            elif _gone_or_as_before(change, files, request):
                allowed += files
            elif reason := _refusal(change, unit, request):
                found.append(f"{unit}: {reason}")
            elif request:
                requests[unit] = request
                allowed += files
            elif chapter := _chapter(change, unit):
                if reason := _chapter_problem(change, unit, chapter):
                    found.append(f"{unit}: {reason}")
                allowed += files
            else:
                asked.append(unit)
        except CheckError as error:
            found.append(f"{unit}: {error}")
    found += _taken_names(change)
    known = _own(change, changed) | elsewhere.keys()
    if requests and (others := composed.beside(change, known)):
        found.append(
            f"{', '.join(requests)}: {', '.join(others)} can't change together with a "
            "program of the composer. What it rests on, and what judges it, comes in a "
            "change of its own"
        )
    # Nothing is written again from a change that is refused anyway.
    if requests and not found:
        found += _written_again(change, requests, writer)
    return [*found, *_later_years(change, asked, allowed)]


def _taken_names(change: Change) -> Iterator[str]:
    """Two programs of one name stop the build of every program. So each program file
    that the change brings or changes has a name of its own, whoever wrote it."""
    files = [p for p in change.after.entries if is_program_path(p) and is_yaml(p)]
    changed = [path for path in files if path in change.changed]
    if not changed:
        return
    change.after.fetch(files)
    names = {}
    for path in files:
        document = _document(change.after, path)
        if isinstance(document, dict) and "program" in document:
            names[path] = composed.artifact(document["program"])
    for program in changed:
        for other, name in names.items():
            if other != program and name == names.get(program):
                yield (
                    f"{program}: {other} has the same name ({name}), and the build "
                    "makes one artifact for each name. The other one goes in the same "
                    "change"
                )


def _own(change: Change, paths: Iterable[str]) -> set[str]:
    """Those of the paths that are a program file, a record or a request."""
    return {path for path in paths if _unit(path) or composed.waits(change, path)}


def _written_again(
    change: Change, requests: dict[str, str], writer: composed.Writer | None
) -> list[str]:
    if writer is None:
        why = "the composer and the engine are needed to write it again"
        return [f"{program}: {why}" for program in requests]
    try:
        found = writer.differences(change, requests)
        return [f"{program}: {why}" for program, why in found]
    except CheckError as error:
        return [str(error)]


# --- a program file and its record ------------------------------------------


def _unit(path: str) -> str | None:
    """The program that a path belongs to, or the path itself if it fits no program."""
    if composed.is_request(path):
        return program_assemble._program_of(path)
    if path.startswith(RECORDS) and path.endswith(".json"):
        return f"programs/{path.removeprefix(RECORDS).removesuffix('.json')}.yaml"
    return path if path.startswith(RECORDS) or is_program_path(path) else None


def _record(program: str) -> str | None:
    """Where the script for later years puts the record of this program."""
    if program.startswith("programs/") and program.endswith(".yaml"):
        inside = program.removeprefix("programs/").removesuffix(".yaml")
        return f"{RECORDS}{inside}.json"
    return None


def _without_its_request(
    change: Change, program: str, request: str | None
) -> str | None:
    """Why a program of the composer can't stand alone. That it stood on main before
    doesn't help: the pages may have changed since then."""
    head = (change.after.read(program) or b"")[:4096].decode(errors="replace")
    if request is None and f"GENERATED by `{program_assemble.GENERATOR_MARK}`" in head:
        return "a program of the composer comes with its request"
    return None


def _gone_or_as_before(
    change: Change, files: tuple[str, ...], request: str | None
) -> bool:
    if files[0] not in change.after.entries:
        return not any(path in change.after.entries for path in (*files, request))
    if request is None:
        return change.stood_on_main(*files)
    return request not in change.after.entries and change.undone(*files, request)


def _chapter(change: Change, program: str) -> str | None:
    """The tariff chapter; with a record, it is a question for the other script."""
    found = _CHAPTER.fullmatch(program)
    if found and _record(program) not in change.after.entries:
        return found[1]
    return None


def _refusal(change: Change, program: str, request: str | None) -> str | None:
    """Why no script is asked: the file isn't one that a script could have written."""
    if request and (why := composed.not_as_it_waited(change, program, request)):
        return why
    record = _record(program)
    if record is None:
        return "only program files (.yaml) belong here, each under programs/"
    entries = [change.after.entries.get(path) for path in (program, record)]
    if entries[0] is None:
        return f"the program is gone, so its record {record} has to go too"
    asked = change.after.entries.get(request) if request else None
    if any(entry and entry.mode != REGULAR for entry in (*entries, asked)):
        why = "a program file, its record and its request"
        return f"{why} are ordinary files (mode 100644)"
    if request and entries[1]:
        return f"it has a request, so the script for later years has no {record}"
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
            change.notes.append(f"On main already: {point}")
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


def _programs_elsewhere(change: Change) -> Iterator[tuple[str, str]]:
    """(path, why). The content says what a program is, not the name of the file."""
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
            places = composed.places(change.after.read(path) or b"")
        except CheckError as error:
            if path.startswith(composed.REQUESTS):
                yield (
                    path,
                    f"no request of the composer: {error}. Program files: {only}",
                )
            else:
                yield path, f"a program file; {only}"
            continue
        if path not in places:
            stands = f"this one stands at {places[0]}, or waits at {places[1]}"
            yield path, f"a request of the composer; {stands}"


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
