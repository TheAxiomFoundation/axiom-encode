"""What a change may do to the program files, and nothing else.

A program file stands under ``programs/`` and may have a record of its later years
under ``.axiom/program-years/``. The two are one unit. A changed unit passes if

* it is gone,
* it stood on main like this before, file and record together, at the same path,
* it is a tariff chapter and main's generator writes the same bytes, or
* main's script for later years has nothing against it.

Main's copy of that script (``tools/extend_program_years.py --check``) also judges the
declared yearly series, asks whether every record still fits the rule files, and
refuses a program that changes together with the script or its tests.

Everything else is refused, also a new program: the composer's own files can't be
written again here yet. No program file and no copy of one may stand in another
folder, and no symlink or submodule may come in anywhere, because a path could then
lead around this.

A test that a page marks as a requirement (``metadata.requirement``) may not drop out
of a program that uses it, whichever of these ways the change takes (``lost_tests``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from functools import lru_cache
from typing import Any, NamedTuple

import yaml

from axiom_encode.program_check import scripts
from axiom_encode.program_check.change import REGULAR, Change, CheckError, Commit

RECORDS = ".axiom/program-years/"
SERIES = ".axiom/dated-rule-series.json"
CHAPTERS = "programs/us/us-tariff-schedule/"
CHAPTER_RULES = "us/policies/cbp/us-tariff-schedule/generated"

_JURISDICTION = re.compile(r"[a-z]{2}(?:-[a-z0-9_]+)*")
_CHAPTER = re.compile(re.escape(CHAPTERS) + r"ch([0-9a-z]+)\.yaml")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: ``requirement`` as a key, with quotes or without.
_MARK_KEYS = ("requirement:", 'requirement":', "requirement':")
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
        units = [*asked, *([SERIES] if series else [])]
        return [
            f"{unit}: changed, but main has no script that writes it" for unit in units
        ]
    records = any(path.startswith(RECORDS) for path in change.after.entries)
    if not (asked or series or (records and any(map(is_yaml, change.changed)))):
        return []
    try:
        found = scripts.years_check(change, change.before.name)
        if found and allowed:
            # The script knows no deletion, no older version and no tariff chapter.
            found = scripts.years_check(change, change.settled(allowed))
        return found
    except CheckError as error:
        return [str(error)]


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


def _programs_elsewhere(change: Change) -> Iterator[str]:
    programs = {
        entry.oid
        for path, entry in change.before.entries.items()
        if is_program_path(path)
    }
    paths = [
        p
        for p in change.changed
        if p in change.after.entries and not is_program_path(p)
    ]
    change.after.fetch(filter(is_yaml, paths))
    for path in paths:
        if change.after.entries[path].oid in programs:
            yield f"{path}: a copy of a program file; they stand under programs/ only"
        elif is_yaml(path):
            try:
                document = load_yaml(change.after.read(path) or b"")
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
    """Marked rules that a program on main uses and no longer uses after the change.

    A program that comes back is compared with its last version on main. Otherwise a
    test could drop out in two steps: delete the program, then put an older one back.
    A rule that has lost its mark on main since then doesn't count any more.
    """
    if not any(map(is_yaml, change.changed)):
        return []
    try:
        marked = {
            mark
            for path in change.before.mentioning(_MARK_KEYS)
            if path.endswith(".yaml") and not is_program_path(path)
            for mark in _marks(path, load_yaml(change.before.read(path) or b""))
        }
        rules = {mark.rule for mark in marked}
        found = []
        for program in filter(is_program_path, change.after.entries) if marked else ():
            if not program.endswith(".yaml"):
                continue
            known = program in change.before.entries
            old = change.before if known else change.last_with(program)
            if old is None or rules.isdisjoint(_program(old, program)[1]):
                continue
            had = marked_tests(old, program) & marked
            for mark in sorted(had - marked_tests(change.after, program)):
                found.append(
                    f"{program}: {mark.rule} ({mark.file}) is marked as a requirement "
                    f"for {mark.benefit} and drops out"
                )
        return found
    except yaml.YAMLError as error:
        raise CheckError(f"the marked tests can't be read: {error}") from None
