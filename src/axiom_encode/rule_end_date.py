"""Add an end date to named rules of a RuleSpec file (#3138).

A yearly or dated table often doesn't print its last day, so the rule made from
it has no ``effective_to``. When another document later changes the amount, the
old rule goes on answering. This module adds the end and nothing else: one
``effective_to`` line in the last version of each named rule.

It is one more plan of the retired source metadata migration
(``retired_source_metadata``): that module owns the plan and receipt files, the
hash pins and the replay, and ``cli`` owns the owner records, the guard and the
installation. Here are only the parts of an end date: the plan section, the
edit, and the reasons to refuse it.

``build_end_dates`` is a function of the plan and the base bytes, so the guard's
replay repeats it. A landed receipt can't be edited, so its verdict must not
move: this module reads rules, formulas, dates and imports itself and takes
nothing from the validator, whose parser changes. **A change here that could
change a verdict needs a new plan version.** Where the reading is in doubt, it
finds a reader too many: a refused plan costs a new encoding, a missed reader
costs an answer.

Two checks are not part of the replay: ``require_stored_text`` reads the corpus,
and ``require_no_dated_series`` reads a file that a replay doesn't load.

No check here reads words. A person has to confirm that the stored law says what
the plan claims of its day (``stated_day``), and that it is about this rule.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any, Final

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode
from yaml.tokens import AliasToken, AnchorToken

from .corpus_resolver import (
    ActiveCorpusBodyRow,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
)
from .dated_rule_join import SERIES_PATH, load_series
from .retired_source_metadata import (
    _NUMERIC_LITERAL,
    END_DATE_KEY,
    RetiredSourceMetadataError,
    _fields,
    _node_shape,
    _yaml,
)
from .stated_day import (
    DAY,
    PLACES,
    PROGRAM_CHANGED,
    iso_day,
    named_rows,
    printed_numbers,
    require_end_date,
)

READER_CONFIRMATION: Final = (
    "The tool reads no words. A person must confirm that the stored law says what "
    "printed_day_is claims, that the day and the new amount belong to these rules, "
    "and that a row for program-changed really says that the program changed."
)

_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ENDED_KINDS = frozenset({"parameter", "derived"})


def _refuse(message: str) -> RetiredSourceMetadataError:
    return RetiredSourceMetadataError(message)


def load_end_date(payload: Mapping[str, Any], module: Path) -> Mapping[str, Any]:
    """Check the plan section that names the rules, the day and the rows."""

    try:
        return require_end_date(payload[END_DATE_KEY], module.parts[0])
    except ValueError as exc:
        raise _refuse(str(exc)) from exc


def last_day(section: Mapping[str, Any]) -> date:
    return iso_day(section["last_day"], "last_day")


def require_no_dated_series(repo_path: Path, module: Path) -> None:
    """A declared series closes its periods itself, from its own file."""

    member = _module_id(module.as_posix())
    try:
        series = load_series(repo_path)
    except (OSError, ValueError) as exc:
        raise _refuse(f"cannot read {SERIES_PATH}: {exc}") from exc
    for item in series:
        if any(member in period.modules for period in item.periods):
            raise _refuse(
                f"{module.as_posix()} is a member of the dated series {item.id} in "
                f"{SERIES_PATH}, which states the last day of its period"
            )


# --- The stored law ------------------------------------------------------------


def release_rows(
    release: LocalCorpusRelease,
) -> Callable[[str], list[ActiveCorpusBodyRow]]:
    """Every row of the release that lies in the part of a citation, as stored."""

    @cache
    def part(jurisdiction: str, document_class: str) -> list[ActiveCorpusBodyRow]:
        found = iter_active_local_corpus_rows(
            release,
            jurisdiction=jurisdiction,
            document_class=document_class,
            include_bodyless=True,
        )
        return sorted(
            found, key=lambda item: (item.row.provision_file, item.row.line_number)
        )

    return lambda citation: part(*citation.split("/")[:2])


def _above(item: ActiveCorpusBodyRow) -> str:
    return item.parent_citation_path or item.row.citation_path.rpartition("/")[0]


def stored_text(
    section: Mapping[str, Any], rows_of: Callable[[str], list[ActiveCorpusBodyRow]]
) -> list[dict[str, str | None]]:
    """The rows that a person has to see, with the whole text of each.

    These are the rows that the plan names, the parent of the first one, and the rows
    before and after it. No text says reliably where a sentence ends, so they are
    always here. The files and the ordinals of a release can give two orders; then
    the rows of both are here.
    """

    found: dict[str, dict[str, str | None]] = {}

    def add(item: ActiveCorpusBodyRow, stands: str) -> None:
        path = item.row.citation_path
        found.setdefault(
            path,
            {
                "corpus_citation_path": path,
                "heading": item.heading,
                "stands": stands,
                "text": item.body or None,
            },
        )

    for citation in named_rows(section):
        rows = {item.row.citation_path: item for item in rows_of(citation)}
        item = rows.get(citation)
        if item is None or not item.body.strip():
            raise _refuse(f"the law release holds no row {citation} with its own text")
        words = " ".join(item.body.split())
        if any(
            " ".join(below.body.split()) not in words
            for path, below in rows.items()
            if path.startswith(f"{citation}/") or _above(below) == citation
        ):
            raise _refuse(f"rows below {citation} hold text that this row lacks")
        if found:
            add(item, "new-state")
            continue
        add(item, "day")
        if (parent := rows.get(_above(item))) is not None:
            add(parent, "parent")
        beside = [other for other in rows.values() if _above(other) == _above(item)]
        numbered = sorted(
            beside, key=lambda other: (other.ordinal is None, other.ordinal or 0)
        )
        for stands, step in (("before", -1), ("after", 1)):
            for order in (beside, numbered):
                at = [other.row.citation_path for other in order].index(citation) + step
                if 0 <= at < len(order):
                    add(order[at], stands)
    return sorted(found.values(), key=lambda entry: [*PLACES].index(entry["stands"]))


def require_stored_text(
    migration: Any, rows_of: Callable[[str], list[ActiveCorpusBodyRow]]
) -> None:
    """Require the texts that a person saw to be those of the release, all of them."""

    section = migration.plan.payload[END_DATE_KEY]
    shown = section["stored_text"]
    if (stored := stored_text(section, rows_of)) != shown:
        differ = [entry for entry in stored if entry not in shown]
        differ += [entry for entry in shown if entry not in stored]
        names = {entry["corpus_citation_path"] for entry in differ or stored}
        raise _refuse(
            "stored_text is not what the law release holds; --add-stored-text writes "
            f"it. Different, missing or misplaced: {', '.join(sorted(names))}"
        )


def add_stored_text(
    raw: bytes, rows_of: Callable[[str], list[ActiveCorpusBodyRow]]
) -> bytes:
    """The same plan with the texts of the release in it."""

    try:
        payload = json.loads(raw)
        section = payload[END_DATE_KEY]
        section["stored_text"] = stored_text(section, rows_of)
    except (AttributeError, KeyError, TypeError) as exc:
        raise _refuse(f"the plan doesn't name its rows: {exc!r}") from exc
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode()


# --- The edit ------------------------------------------------------------------


def _scalar_line(text: str, node: ScalarNode) -> tuple[int, int]:
    start = text.rfind("\n", 0, node.start_mark.index) + 1
    return start, text.find("\n", node.end_mark.index)


def _version_starts(
    name: str, rule: Mapping[str, Any]
) -> list[tuple[date, date | None]]:
    """Start and end of each version, only in the two plain fields."""

    versions = rule.get("versions")
    if not isinstance(versions, list) or not versions:
        raise _refuse(f"rule {name} has no list of versions")
    result: list[tuple[date, date | None]] = []
    for version in versions:
        if not isinstance(version, dict) or {"from", "to"} & version.keys():
            raise _refuse(
                f"rule {name} has a version without plain effective_from and effective_to"
            )
        days = []
        for key in ("effective_from", "effective_to"):
            raw = version.get(key)
            if raw is None and key == "effective_to" and key not in version:
                days.append(None)
                continue
            text = raw.isoformat() if type(raw) is date else raw
            if not isinstance(text, str) or _ISO_DAY.fullmatch(text) is None:
                raise _refuse(f"rule {name} has an unreadable {key}")
            try:
                days.append(date.fromisoformat(text))
            except ValueError as exc:
                raise _refuse(f"rule {name} has an unreadable {key}") from exc
        result.append((days[0], days[1]))
    return result


def _version_to_end(name: str, rule: Mapping[str, Any], last: date) -> int:
    """The one open last version, if its end leaves no other version in force."""

    days = _version_starts(name, rule)
    index = max(range(len(days)), key=lambda position: days[position][0])
    start, end = days[index]
    if sum(first == start for first, _end in days) != 1:
        raise _refuse(f"rule {name} has two versions that start on {start}")
    if end is not None:
        raise _refuse(
            f"the last version of rule {name} already ends on {end}; this command "
            "only adds an end"
        )
    if last < start:
        raise _refuse(f"rule {name} starts on {start}, after the last day {last}")
    for position, (first, until) in enumerate(days):
        if position != index and (until is None or until > last):
            raise _refuse(
                f"rule {name} has an earlier version from {first} that has no end "
                f"before {last}; it would be in force again after that day"
            )
    return index


def rewrite_module(
    raw: bytes, *, rules: Sequence[str], last: date
) -> tuple[bytes, list[dict[str, object]]]:
    """Insert the end lines, then prove that nothing else changed."""

    text, payload, root = _yaml(raw)
    if "\r" in text or not text.endswith("\n"):
        raise _refuse("the file must have plain line ends")
    if any(isinstance(token, (AnchorToken, AliasToken)) for token in yaml.scan(text)):
        raise _refuse("the file holds a YAML anchor or alias")
    if payload.get("format") != "rulespec/v1":
        raise _refuse("the file is no rulespec/v1 module")
    decoded = payload.get("rules")
    nodes = _fields(root).get("rules", (None, None))[1]
    if not isinstance(decoded, list) or not isinstance(nodes, SequenceNode):
        raise _refuse("the file has no list of rules")

    inserts: list[tuple[int, str]] = []
    records: list[dict[str, object]] = []
    changed: set[tuple[int, int]] = set()
    for name in rules:
        places = [
            position
            for position, rule in enumerate(decoded)
            if isinstance(rule, dict) and rule.get("name") == name
        ]
        if len(places) != 1:
            raise _refuse(f"the file has {len(places)} rules with the name {name}")
        position = places[0]
        rule = decoded[position]
        if rule.get("kind") not in _ENDED_KINDS:
            raise _refuse(f"rule {name} is no parameter and no derived rule")
        if {"effective_from", "effective_to", "from", "to", "formula"} & rule.keys():
            raise _refuse(f"rule {name} has a date or a formula beside its versions")
        index = _version_to_end(name, rule, last)
        versions = _fields(nodes.value[position])["versions"][1]
        version = versions.value[index]
        start_key, start_value = _fields(version)["effective_from"]
        line_start, line_end = _scalar_line(text, start_key)
        column = start_key.start_mark.column
        if (
            not isinstance(version, MappingNode)
            or version.flow_style
            or versions.flow_style
            or start_value.style not in (None, "'", '"')
            or start_value.end_mark.line != start_key.start_mark.line
            or text[line_start : line_start + column].strip(" -")
            or text[start_value.end_mark.index : line_end].strip()
        ):
            raise _refuse(f"rule {name} does not have plain block versions")
        quote = start_value.style or "'"
        line = f"{' ' * column}effective_to: {quote}{last}{quote}\n"
        inserts.append((line_end + 1, line))
        changed.add((position, index))
        records.append(
            {
                "rule": name,
                "kind": rule["kind"],
                "version_index": index,
                "effective_from": str(rule["versions"][index]["effective_from"]),
                "effective_to": last.isoformat(),
                "after_line": start_key.start_mark.line + 1,
                "inserted_line": line,
            }
        )
    after = text
    for offset, line in sorted(inserts, reverse=True):
        after = after[:offset] + line + after[offset:]
    _require_only_ends(text, after, changed, last)
    new = yaml.safe_load(after)["rules"]
    for position, _index in changed:
        require_same_answers(decoded[position], new[position], last)
    return after.encode("utf-8"), records


def require_same_answers(
    before: Mapping[str, Any], after: Mapping[str, Any], last: date
) -> None:
    """The same version holds on every day up to the last one, and none later."""

    old, new = before["versions"], after["versions"]
    days = {last, last + DAY} | _turning_days(old) | _turning_days(new)
    if any(
        _in_force(new, day) != (_in_force(old, day) if day <= last else [])
        for day in days
    ):
        raise _refuse(
            f"rule {after.get('name')} would give another answer up to {last}, or "
            "still give one after it"
        )


def _require_only_ends(
    before: str, after: str, changed: set[tuple[int, int]], last: date
) -> None:
    """Compose both texts again and compare them node by node."""

    roots = [yaml.compose(text, Loader=yaml.SafeLoader) for text in (before, after)]
    rules = _fields(roots[1])["rules"][1]
    removed = 0
    for position, index in changed:
        version = _fields(_fields_of(rules, position)["versions"][1].value[index])
        value = version["effective_to"][1]
        if value.value != last.isoformat():
            raise _refuse("an inserted end is not the last day")
        node = _fields_of(rules, position)["versions"][1].value[index]
        node.value = [
            (key, item) for key, item in node.value if key.value != "effective_to"
        ]
        removed += 1
    if removed != len(changed) or _node_shape(roots[0]) != _node_shape(roots[1]):
        raise _refuse("the edit changes more than the end of the named rules")


def _fields_of(rules: SequenceNode, position: int):
    return _fields(rules.value[position])


# --- Who reads an ended rule -------------------------------------------------------

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STRING_OR_COMMENT = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"|#[^\n]*")
# The path of a file in a reference such as ``us:policies/x/y#name``. Every colon is
# tried: one can stand before the reference (``target: us:policies/x/y``) or in the
# path (``us-la:statutes/47:294``).
_REFERENCE = re.compile(r""":(?=\s*([^\s#"'\[\]{},]+/[^\s#"'\[\]{},]+))""")
_PREFIX = re.compile(r"[A-Za-z][A-Za-z0-9_-]*\Z")
# Every escape of a quoted YAML text: it can hide a letter or stick one to a name.
_ESCAPE = re.compile(
    r"\\(?:x([0-9A-Fa-f]{2})|u([0-9A-Fa-f]{4})|U([0-9A-Fa-f]{8})|\r?\n[ \t]*|(.))"
)
_RULE_ID = re.compile(r"([A-Za-z][A-Za-z0-9_-]*):([^#\s]+)#([A-Za-z_][A-Za-z0-9_]*)")
PROGRAM_ROOT: Final = "programs/"
# Fields of a rule that describe it. A name in any other field counts as read.
_DESCRIBING = frozenset(
    "name kind dtype unit period entity metadata source description label title "
    "notes reason verification source_relation versions".split()
)


def _module_id(path: str) -> str:
    return path.removesuffix(".yaml").replace("/", ":", 1)


def _file_of(reference: str) -> str:
    """The file that an import or a reference means, in the engine's reading."""

    target = reference.strip().strip("'\"").partition("#")[0].strip()
    prefix, _mark, path = target.partition(":")
    path = path.strip().strip("/").strip().strip("'\"")
    path = posixpath.normpath(path or ".").removesuffix(".yaml")
    return f"{prefix}/{path}.yaml"


def _bound(version: object, side: str) -> date | None | bool:
    """The day of ``from`` or ``to``, ``None`` without one, ``False`` if unreadable."""

    if not isinstance(version, dict):
        return False
    raw = [version[key] for key in (f"effective_{side}", side) if key in version]
    if not raw or raw == [None]:
        return None
    text = raw[0].isoformat() if type(raw[0]) is date else raw[0]
    try:
        return date.fromisoformat(text) if len(raw) == 1 else False
    except (TypeError, ValueError):
        return False


def _turning_days(versions: Sequence[object]) -> set[date]:
    """The days on which another version can come into force."""

    starts = {_bound(version, "from") for version in versions}
    ends = {_bound(version, "to") for version in versions}
    return {day for day in starts if isinstance(day, date)} | {
        day + DAY for day in ends if isinstance(day, date) and day != date.max
    }


def _in_force(versions: Sequence[object], day: date) -> list[int]:
    """The holding versions with the latest start, as the engine chooses one.

    A version with an unreadable day counts as in force beside them.
    """

    unreadable, holding = [], []
    for index, version in enumerate(versions):
        start, end = _bound(version, "from"), _bound(version, "to")
        if start is False or end is False:
            unreadable.append(index)
        elif (start or date.min) <= day <= (end or date.max):
            holding.append((start or date.min, index))
    latest = max(holding)[0] if holding else None
    return sorted([*unreadable, *(i for start, i in holding if start == latest)])


def _words(value: object) -> set[str]:
    """Every word in the keys and texts of a value."""

    if isinstance(value, dict):
        return _words(list(value)) | _words(list(value.values()))
    if isinstance(value, list):
        return {word for item in value for word in _words(item)}
    return set(_WORD.findall(value)) if isinstance(value, str) else set()


def names_read_after(rule: Mapping[str, Any], last: date) -> set[str]:
    """Every name that the rule can read on some day after the last one.

    A rule of any kind counts, a formula beside the versions too, and a name in a
    comment or a string as well: no reading of formulas has to be right for it.
    """

    read = _words({key: item for key, item in rule.items() if key not in _DESCRIBING})
    versions = rule.get("versions")
    if not isinstance(versions, list):
        return read | _words(versions)
    days = {last + DAY} | {day for day in _turning_days(versions) if day > last}
    for index in {index for day in days for index in _in_force(versions, day)}:
        read |= _words(versions[index])
    return read


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """Refuses a repeated key: PyYAML keeps the last one, which could hide a reader."""


def _mapping(loader: _Loader, node: MappingNode) -> dict[object, object]:
    # The engine doesn't merge ``<<``; as a plain key, what it holds still counts.
    pairs = [
        (
            key.value
            if key.tag == "tag:yaml.org,2002:merge"
            else loader.construct_object(key, deep=True),
            loader.construct_object(value, deep=True),
        )
        for key, value in node.value
    ]
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("a mapping repeats a key")
    return result


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _undone(match: re.Match[str]) -> str:
    code = match[1] or match[2] or match[3]
    if code:
        return chr(int(code, 16)) if int(code, 16) < 0x110000 else " "
    if match[4] is None:
        return ""
    return match[4] if match[4] in '"\\/' else " "


class _Files:
    """The base files of one plan, read once.

    A rule file is any file but a companion that holds the engine's format mark,
    wherever it lies: a State manual can have a folder of its own.
    """

    def __init__(self, base_files: Mapping[str, bytes]):
        self.raw = {
            path: raw for path, raw in base_files.items() if path.endswith(".yaml")
        }
        self._documents: dict[str, object] = {}
        self._rules: dict[str, dict[str, Mapping[str, Any]]] = {}
        self._imports: dict[str, set[str] | None] = {}
        self._read: dict[str, dict[str, set[str]]] = {}
        self._texts: dict[str, str] = {}
        self._holding: dict[str, set[str]] = {}
        self._references: dict[str, set[str]] | None = None
        self.modules = {
            path
            for path in self.raw
            if not path.endswith(".test.yaml") and "rulespec/v1" in self.text(path)
        }

    def document(self, path: str) -> object:
        if path not in self._documents:
            try:
                self._documents[path] = yaml.load(  # noqa: S506
                    self.raw[path].decode("utf-8"), Loader=_Loader
                )
            except (yaml.YAMLError, TypeError, ValueError) as exc:
                raise _refuse(
                    f"cannot read {path}, which may read an ended rule"
                ) from exc
        return self._documents[path]

    def text(self, path: str) -> str:
        """The file's text, and once more with its escapes undone.

        This text only chooses the files to read, so what it holds twice or
        wrongly costs time and nothing else.
        """

        if path not in self._texts:
            text = self.raw[path].decode("utf-8", "replace")
            if "\\" in text:
                text += "\n" + _ESCAPE.sub(_undone, text)
            self._texts[path] = text
        return self._texts[path]

    def holding(self, texts: set[str]) -> list[str]:
        """Every file that holds one of the texts anywhere, in a longer word too."""

        for text in texts - self._holding.keys():
            self._holding[text] = {path for path in self.raw if text in self.text(path)}
        return sorted({path for text in texts for path in self._holding[text]})

    def rules(self, path: str) -> dict[str, Mapping[str, Any]]:
        if path not in self._rules:
            document = self.document(path)
            rules = document.get("rules") if isinstance(document, dict) else None
            found: dict[str, Mapping[str, Any]] = {}
            for rule in rules if isinstance(rules, list) else [rules]:
                if rule is None:
                    continue
                if not isinstance(rule, dict):
                    raise _refuse(f"cannot read {path}, which has a rule of no fields")
                name = str(rule.get("name"))
                if name in found:
                    raise _refuse(f"{path} has two rules with the name {name}")
                found[name] = rule
            self._rules[path] = found
        return self._rules[path]

    def listed_imports(self, path: str) -> list[str]:
        """The texts under ``imports``, whichever way YAML writes the list.

        The engine takes a list of texts and nothing else. Any other form could
        hide a file that puts two others together, so it refuses the plan.
        """

        if "imports" not in self.text(path):
            return []
        document = self.document(path)
        items = document.get("imports") if isinstance(document, dict) else None
        if items is None:
            return []
        if not isinstance(items, list) or not all(
            isinstance(item, str) for item in items
        ):
            raise _refuse(
                f"cannot read the imports of {path}, which are no list of files"
            )
        return items

    def _named_by(self) -> dict[str, set[str]]:
        """For every file, the modules that import it or hold a reference to it."""

        if self._references is None:
            self._references = {}
            files: dict[tuple[str, str], str] = {}
            for path in self.modules:
                for item in self.listed_imports(path):
                    self._references.setdefault(_file_of(item), set()).add(path)
                text = self.text(path)
                for match in _REFERENCE.finditer(text):
                    prefix = _PREFIX.search(
                        text, max(0, match.start() - 40), match.start()
                    )
                    if prefix is None:
                        continue
                    key = prefix[0], match[1].rstrip(";)")
                    if key not in files:
                        files[key] = _file_of(":".join(key))
                    self._references.setdefault(files[key], set()).add(path)
        return self._references

    def naming(self, module: str) -> set[str]:
        """The modules that name this one, directly or through another one."""

        found: set[str] = set()
        pending = [module]
        while pending:
            more = self._named_by().get(pending.pop(), set()) - found - {module}
            found |= more
            pending.extend(more)
        return found

    def setters(self, names: set[str]) -> list[dict[str, Any]]:
        """The relations with a target, in every file that holds one of the names."""

        return [
            relation
            for path in self.holding(names)
            if path in self.modules and "source_relation" in self.text(path)
            for rule in self.rules(path).values()
            if isinstance(relation := rule.get("source_relation"), dict)
            and "target" in relation
        ]

    def imports(self, path: str) -> set[str] | None:
        """Every file that this one imports, or ``None`` if one of them is unknown."""

        if path not in self.raw:
            return None
        if path not in self._imports:
            seen: set[str] | None = set()
            pending = [path]
            while pending and seen is not None:
                for item in self.listed_imports(pending.pop()):
                    target = _file_of(item)
                    if target not in self.raw:
                        seen = None
                        break
                    if target not in seen:
                        seen.add(target)
                        pending.append(target)
            self._imports[path] = seen
        return self._imports[path]

    def read_after(self, path: str, last: date) -> dict[str, set[str]]:
        """What each rule of the file can read after the last day."""

        if path not in self._read:
            self._read[path] = {
                name: names_read_after(rule, last)
                for name, rule in self.rules(path).items()
            }
        return self._read[path]


def _texts(value: object) -> list[str]:
    if isinstance(value, dict):
        return _texts(list(value)) + _texts(list(value.values()))
    if isinstance(value, list):
        return [text for item in value for text in _texts(item)]
    return [value] if isinstance(value, str) else []


def _inside(path: str) -> str:
    """The path as a program's scope writes it: without jurisdiction and ending."""

    return path.removesuffix(".yaml").partition("/")[2]


def programs_with(files: _Files, module: str) -> dict[str, dict[str, Any]]:
    """Every program whose scope holds the file, or a file that names it."""

    wanted = {_inside(path) for path in files.naming(module) | {module}}
    found = {}
    for program in sorted(files.raw):
        if not program.startswith(PROGRAM_ROOT):
            continue
        document = files.document(program)
        if not isinstance(document, dict):
            raise _refuse(f"cannot read the program {program}")
        if any(
            path == entry or path.startswith(f"{entry}/") or "*" in entry
            for entry in _scope(document)
            for path in wanted
        ):
            found[program] = document
    return found


def _scope(program: Mapping[str, Any]) -> set[str]:
    return {
        text.removesuffix(".yaml").strip("/") for text in _texts(program.get("scope"))
    }


def _joined(
    files: _Files, module: str, programs: Mapping[str, Mapping[str, Any]]
) -> set[str]:
    """Every file that some file or program puts together with this one."""

    scope = {entry for program in programs.values() for entry in _scope(program)}
    folders = tuple(f"{entry}/" for entry in scope)
    roots = files.naming(module) | {module}
    for path in files.modules:
        inside = _inside(path)
        if inside in scope or inside.startswith(folders):
            roots.add(path)
    joined = set(roots)
    for path in roots:
        imports = files.imports(path)
        if imports is None or any("*" in entry for entry in scope):
            return set(files.modules)
        joined |= imports
    return joined


def rules_without_an_answer(
    files: _Files,
    module: str,
    rules: Sequence[str],
    last: date,
    programs: Mapping[str, Mapping[str, Any]],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """The ended rules with every rule that can lose its answer, and those by ``sets``.

    A formula reads a rule of another file by its bare name, and the name can be
    joined by that file's imports, by a third file or by a program. So a rule reads
    an ended one when it holds the name after the last day and something joins the
    two files. A file with an unknown import counts as joined.

    The engine puts the rules of joined files into one list. So a rule with the name
    of an ended one counts as its reader too, and it excuses no other reader: which
    of the two a formula gets isn't decided here.

    A ``sets`` relation hands the value of a rule to a rule of another file, which
    then answers as it does, wherever the ended file is included.
    """

    lost = {(module, name) for name in rules}
    handed: set[tuple[str, str]] = set()
    joined = _joined(files, module, programs)
    while True:
        names = {name for _path, name in lost}
        before = len(lost), len(handed)
        for path in files.holding(names):
            if path not in files.modules or (
                path not in joined and files.imports(path) is not None
            ):
                continue
            for name, read in files.read_after(path, last).items():
                rule = (path, name)
                held = (read | {name}) & names
                if not held or (rule in lost and rule not in handed):
                    continue
                sources = {
                    (source, used)
                    for source, used in lost
                    if used in held and (source, used) != rule
                }
                if sources - handed:
                    lost.add(rule)
                    handed.discard(rule)
                elif sources:
                    lost.add(rule)
                    handed.add(rule)
        for relation in files.setters(names):
            given = {
                (_file_of(f"{prefix}:{path}"), name)
                for prefix, path, name in _RULE_ID.findall(str(relation.get("value")))
            }
            if not given & lost and (
                given or not _words(relation.get("value")) & names
            ):
                continue
            target = _RULE_ID.fullmatch(str(relation["target"]))
            if target is None:
                raise _refuse(
                    f"a relation sets {relation['target']!r} from an ended rule, "
                    "which is no rule of a file"
                )
            path = _file_of(target[0])
            joined |= {path, *(files.imports(path) or ())} & files.modules
            if (path, target[3]) not in lost:
                handed.add((path, target[3]))
                lost.add((path, target[3]))
        if before == (len(lost), len(handed)):
            return lost, handed


def _period_start(value: object) -> date | None:
    if isinstance(value, dict):
        value = value.get("start")
        if not isinstance(value, (str, date)):
            return None
    text = str(value)
    text += {4: "-01-01", 7: "-01"}.get(len(text), "")
    try:
        return date.fromisoformat(text) if _ISO_DAY.fullmatch(text) else None
    except ValueError:
        return None


def _asks(files: _Files, own: str, key: str, rules: set[tuple[str, str]]) -> bool:
    """Whether a companion's output key can mean one of the rules."""

    names = {name for _path, name in rules}
    identity = _RULE_ID.fullmatch(key)
    if identity is not None:
        path, name = _file_of(key), identity[3]
        return (path, name) in rules or (name in names and path not in files.raw)
    name = key.rpartition("#")[2]
    return (own, name) in rules or (
        name in names and (own not in files.raw or name not in files.rules(own))
    )


def _require_no_later_case(
    files: _Files,
    module: str,
    lost: set[tuple[str, str]],
    handed: set[tuple[str, str]],
    last: date,
) -> None:
    """No companion case of any file may ask one of these rules for a later day.

    A rule that only ``sets`` reaches keeps its answer where the ended file isn't
    included, so there only the cases of its State and of files that name it count.
    """

    naming, home = files.naming(module), module.split("/")[0]
    for companion in files.holding({name for _path, name in lost}):
        if not companion.endswith(".test.yaml"):
            continue
        own = companion.removesuffix(".test.yaml") + ".yaml"
        inside = companion.split("/")[0] == home or own in naming
        counted = lost if inside else lost - handed
        cases = files.document(companion)
        if isinstance(cases, dict):
            cases = cases.get("cases", cases.get("tests"))
        for number, case in enumerate(cases if isinstance(cases, list) else [], 1):
            asked = case.get("output") if isinstance(case, dict) else None
            if not any(_asks(files, own, text, counted) for text in _texts(asked)):
                continue
            start = _period_start(case.get("period"))
            if start is None or start > last:
                raise _refuse(
                    f"{companion} case {case.get('name') or number} asks an ended rule "
                    f"for {case.get('period')}, after the last day {last}"
                )


def _require_no_shown_name(
    programs: Mapping[str, Mapping[str, Any]], lost: set[tuple[str, str]]
) -> None:
    """No program with the ended file may show a rule that loses its answer.

    A name counts anywhere outside the scope: in the outputs and in every
    transformation, whether an output needs that one or not.
    """

    names = {name for _path, name in lost}
    for path, program in programs.items():
        shown = names & _words({k: v for k, v in program.items() if k != "scope"})
        if shown:
            raise _refuse(
                f"the program {path} shows {', '.join(sorted(shown))}, which has no "
                "answer after the last day"
            )


# --- One plan ----------------------------------------------------------------------


def _last_version(name: str, rule: Mapping[str, Any]) -> Mapping[str, Any]:
    days = _version_starts(name, rule)
    return rule["versions"][max(range(len(days)), key=lambda i: days[i][0])]


def _require_new_state(
    own: Mapping[str, Mapping[str, Any]], section: Mapping[str, Any]
) -> None:
    """Every ended rule whose formula reads no other ended rule has its new state.

    Here a name in a comment or a string must not count: it would excuse a rule
    from naming what changed.
    """

    state, rules = section["new_state"], section["rules"]
    if state["kind"] == PROGRAM_CHANGED:
        return
    amounts = {entry["rule"]: Decimal(entry["amount"]) for entry in state["amounts"]}
    missing = [
        name
        for name in rules
        if name not in amounts
        and not _formula_names(_last_version(name, own[name])) & (set(rules) - {name})
    ]
    if missing:
        raise _refuse(
            f"new_state gives nothing new for {', '.join(missing)}; an end must not "
            "hide what changed"
        )
    for name, amount in amounts.items():
        version = _last_version(name, own[name])
        formula = str(version.get("formula")).strip()
        present = printed_numbers(" ".join(map(str, _leaves(version.get("values")))))
        if _NUMERIC_LITERAL.fullmatch(formula):
            present.add(Decimal(formula))
        if amount in present:
            raise _refuse(f"rule {name} has the amount {amount} already")


def _formula_names(version: Mapping[str, Any]) -> set[str]:
    formula = version.get("formula")
    if not isinstance(formula, str):
        return set()
    return set(_WORD.findall(_STRING_OR_COMMENT.sub(" ", formula)))


def _leaves(value: object) -> list[object]:
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def _named(readers: Sequence[tuple[str, str]]) -> str:
    return ", ".join(f"{path} ({name})" for path, name in sorted(readers))


def build_end_dates(
    payload: Mapping[str, Any], module: Path, base_files: Mapping[str, bytes]
) -> tuple[bytes, dict[str, object]]:
    """The new bytes of the module and the receipt's record of them."""

    section = load_end_date(payload, module)
    rules, last = section["rules"], last_day(section)
    path = module.as_posix()
    after, ended = rewrite_module(base_files[path], rules=rules, last=last)
    files = _Files(base_files)
    _require_new_state(files.rules(path), section)

    programs = programs_with(files, path)
    lost, handed = rules_without_an_answer(files, path, rules, last, programs)
    late = sorted(name for owner, name in lost if owner == path and name not in rules)
    if late:
        raise _refuse(
            "these rules of the same file read an ended rule after the last day "
            f"and must end with it: {', '.join(late)}"
        )
    readers = {(owner, name) for owner, name in lost if owner != path}
    state = section["new_state"]
    if state["kind"] == PROGRAM_CHANGED:
        listed = {(entry["path"], entry["rule"]) for entry in state["readers"]}
        if listed != readers:
            raise _refuse(
                "new_state readers must be exactly the rules of other files that lose "
                f"their answer; missing: {_named(readers - listed) or 'none'}; not a "
                f"reader: {_named(listed - readers) or 'none'}"
            )
    elif readers:
        raise _refuse(
            f"other files read an ended rule after the last day: {_named(readers)}. An "
            "end alone would refuse people whom the old amount still answers right, so "
            "the new rule must land in the same change. That is a new encoding, not "
            "this command"
        )
    _require_no_later_case(files, path, lost, handed, last)
    _require_no_shown_name(programs, lost)
    return after, {
        "path": path,
        "ended_rules": ended,
        "readers_in_other_files": [
            {"path": owner, "rule": name} for owner, name in sorted(readers)
        ],
        "files_that_name_the_module": sorted(files.naming(path)),
        "programs_that_include_the_module": sorted(programs),
        "cited_sources": sorted(named_rows(section)),
    }
