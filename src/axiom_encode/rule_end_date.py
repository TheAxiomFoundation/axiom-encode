"""Add an end date to named rules of a signed RuleSpec file (#3138).

A yearly or dated table often doesn't print its last day, so the rule made from
it has no ``effective_to``. When another document later changes the amount, the
old rule goes on answering. This module adds the end and nothing else: one
``effective_to`` line in the last version of each named rule.

It is one more plan of the retired source metadata migration
(``retired_source_metadata``): that module owns the plan and receipt files, the
hash pins and the replay, and ``cli`` owns the owner records, the guard and the
installation. Here are only the parts of an end date: the plan section, the
edit, and the reasons to refuse it. ``build_end_dates`` is a function of the
plan and the base bytes, so the guard's replay repeats it. Three checks are not
part of it and the guard doesn't repeat them: ``require_quotes_in_corpus`` reads
the corpus, ``require_no_dated_series`` and ``programs_that_name_the_module``
read files of the checkout that a replay doesn't load.

No check here can see whether the quoted day belongs to this rule. A person or
a second agent has to confirm that.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode
from yaml.tokens import AliasToken, AnchorToken

from .corpus_resolver import require_canonical_corpus_citation_path
from .dated_rule_join import SERIES_PATH, load_series
from .harness.start_date_evidence import text_prints_date
from .harness.validator_pipeline import (
    _blank_formula_strings_and_comments,
    _formula_local_identifiers,
    _rule_effective_intervals,
    local_rule_uses,
)
from .retired_source_metadata import (
    _NUMERIC_LITERAL,
    END_DATE_KEY,
    RetiredSourceMetadataError,
    _fields,
    _node_shape,
    _yaml,
)
from .reviewed_replacement_pin_cascade import PinCascadeError, _Tree, import_closure
from .rulespec_path_migration import companion_path

NEW_STATE_AMOUNTS: Final = "amounts"
NEW_STATE_PROGRAM_CHANGED: Final = "program-changed"
READER_CONFIRMATION: Final = (
    "No check can see whether the quoted day and amount belong to these rules. "
    "A person or a second agent must confirm it."
)

_MAX_TEXT = 2000
_RULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_AMOUNT = re.compile(r"(?:0|[1-9][0-9]{0,14})(?:\.[0-9]{1,10})?")
_ENDED_KINDS = frozenset({"parameter", "derived"})
_DAY = timedelta(days=1)

_MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
_MONTH = (
    rf"(?P<month>{'|'.join(f'{name[:3]}(?:{name[3:]})?' for name in _MONTHS)})t?\.?"
)
_FULL_DATES = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?<!\d)(?P<year>\d{4})-(?P<m>\d{1,2})-(?P<day>\d{1,2})(?!\d)",
        rf"\b{_MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>\d{{4}})(?!\d)",
        r"(?<!\d)(?P<day>\d{1,2})(?:st|nd|rd|th)?(?:\s+day)?(?:\s+of)?\s+"
        rf"{_MONTH},?\s+(?P<year>\d{{4}})(?!\d)",
    )
)
# Month first, as United States documents print it. Elsewhere 1/4/2024 can be
# the first of April, so these forms count only for a United States file.
_NUMERIC_DATE = re.compile(
    r"(?<![\d/-])(?P<m>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>\d{4}|\d{2})(?![\d/-])"
)
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<percent>\s*(?:%|percent\b|per\s+cent(?:um)?\b))?",
    re.IGNORECASE,
)


def _refuse(message: str) -> RetiredSourceMetadataError:
    return RetiredSourceMetadataError(message)


def _exact_mapping(value: object, keys: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise _refuse(f"{where} must contain exactly {', '.join(sorted(keys))}")
    return value


def _plain_text(value: object, where: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > _MAX_TEXT
        or any(ord(character) < 32 and character not in "\n\t" for character in value)
    ):
        raise _refuse(f"{where} must be a text of 1 to {_MAX_TEXT} characters")
    return value


def _source(value: Mapping[str, Any], where: str) -> tuple[str, str]:
    citation = value["corpus_citation_path"]
    try:
        canonical = require_canonical_corpus_citation_path(citation)
    except (TypeError, ValueError) as exc:
        raise _refuse(f"{where} has no canonical corpus_citation_path: {exc}") from exc
    if canonical != citation:
        raise _refuse(f"{where} has no canonical corpus_citation_path")
    return citation, _plain_text(value["quote"], f"{where} quote")


def _full_days(text: str, *, month_first: bool) -> set[date]:
    """Every whole calendar day that the text prints."""

    found: set[date] = set()
    for pattern in (*_FULL_DATES, *((_NUMERIC_DATE,) if month_first else ())):
        for match in pattern.finditer(text):
            group = match.groupdict()
            year = int(group["year"])
            month = (
                _MONTHS.index(
                    next(
                        name
                        for name in _MONTHS
                        if name.startswith(group["month"].lower()[:3])
                    )
                )
                + 1
                if group.get("month")
                else int(group["m"])
            )
            try:
                found.add(
                    date(year if year > 99 else 2000 + year, month, int(group["day"]))
                )
            except ValueError:
                continue
    return found


def _without_dates(text: str) -> str:
    for pattern in (*_FULL_DATES, _NUMERIC_DATE):
        text = pattern.sub(" ", text)
    return text


def quote_states_day(quote: str, day: date, *, jurisdiction: str) -> str | None:
    """Why the quote does not state exactly this day, or ``None``."""

    month_first = jurisdiction.split("-", 1)[0] == "us"
    text = quote if month_first else _NUMERIC_DATE.sub(" ", quote)
    if not text_prints_date(text, day):
        return f"does not state {day}, the day after the last valid day"
    others = _full_days(text, month_first=month_first) - {day}
    if others:
        return f"also states {min(others)}; quote only the words of {day}"
    if not re.search(r"[^\W\d_]{3}", _without_dates(text)):
        return "holds nothing but the date; quote the words that say what starts then"
    return None


def quote_states_amount(quote: str, amount: str) -> bool:
    """Whether the quote prints the amount, or the amount as a percentage."""

    wanted = Decimal(amount)
    for match in _NUMBER.finditer(quote):
        number = Decimal(match["number"].replace(",", ""))
        if number == wanted or (match["percent"] and number / 100 == wanted):
            return True
    return False


def load_end_date(payload: Mapping[str, Any], module: Path) -> Mapping[str, Any]:
    """Check the plan section that names the rules, the day and the sources."""

    section = _exact_mapping(
        payload[END_DATE_KEY],
        {"rules", "last_day", "first_new_day", "new_state"},
        END_DATE_KEY,
    )
    rules = section["rules"]
    if (
        not isinstance(rules, list)
        or not 1 <= len(rules) <= 64
        or any(
            not isinstance(name, str) or _RULE_NAME.fullmatch(name) is None
            for name in rules
        )
        or len(set(rules)) != len(rules)
    ):
        raise _refuse(f"{END_DATE_KEY} rules must list 1 to 64 different rule names")
    last = last_day(section)
    first = _exact_mapping(
        section["first_new_day"], {"corpus_citation_path", "quote"}, "first_new_day"
    )
    _citation, quote = _source(first, "first_new_day")
    reason = quote_states_day(quote, last + _DAY, jurisdiction=module.parts[0])
    if reason is not None:
        raise _refuse(f"the first_new_day quote {reason}")

    state = section["new_state"]
    kind = state.get("kind") if isinstance(state, dict) else None
    if kind == NEW_STATE_PROGRAM_CHANGED:
        _exact_mapping(state, {"kind", "statement"}, "new_state")
        if len(_plain_text(state["statement"], "new_state statement").split()) < 4:
            raise _refuse("the new_state statement must say how the program changed")
    elif kind == NEW_STATE_AMOUNTS:
        _exact_mapping(state, {"kind", "amounts"}, "new_state")
        amounts = state["amounts"]
        if not isinstance(amounts, list) or not amounts:
            raise _refuse("new_state amounts must name the new amount of a rule")
        for index, raw in enumerate(amounts):
            where = f"new_state amounts[{index}]"
            entry = _exact_mapping(
                raw, {"rule", "amount", "corpus_citation_path", "quote"}, where
            )
            _citation, quote = _source(entry, where)
            if entry["rule"] not in rules:
                raise _refuse(f"{where} names a rule that this plan does not end")
            amount = entry["amount"]
            if not isinstance(amount, str) or _AMOUNT.fullmatch(amount) is None:
                raise _refuse(f"{where} amount must be a plain decimal in quotes")
            if not quote_states_amount(quote, amount):
                raise _refuse(f"the {where} quote does not state the amount {amount}")
        named = [entry["rule"] for entry in amounts]
        if len(set(named)) != len(named):
            raise _refuse("new_state amounts names a rule twice")
    else:
        raise _refuse(
            "new_state must give the new amounts with their source, or say that "
            "the program changed"
        )
    return section


def last_day(section: Mapping[str, Any]) -> date:
    raw = section["last_day"]
    try:
        if not isinstance(raw, str) or _ISO_DAY.fullmatch(raw) is None:
            raise ValueError(raw)
        day = date.fromisoformat(raw)
        day + _DAY
    except (ValueError, OverflowError) as exc:
        raise _refuse("last_day must be a calendar day as YYYY-MM-DD") from exc
    return day


def cited_sources(section: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Each stored source that the plan quotes, with the quote, in plan order."""

    entries = [section["first_new_day"], *section["new_state"].get("amounts", ())]
    return [(entry["corpus_citation_path"], entry["quote"]) for entry in entries]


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


def _strings(value: object) -> set[str]:
    if isinstance(value, dict):
        return {str(key) for key in value} | _strings(list(value.values()))
    if isinstance(value, list):
        return {text for item in value for text in _strings(item)}
    return {value} if isinstance(value, str) else set()


def programs_that_name_the_module(repo_path: Path, migration: Any) -> list[str]:
    """Program files that name the module or a file that names it.

    A program that puts out an ended rule, or a reader of one, would refuse it for
    every later period, so it is refused here. ``programs/`` isn't part of the
    base files of a replay: the command reads it, the guard doesn't.
    """

    [primary] = migration.receipt["primaries"]
    listed = primary["files_that_name_the_module"]
    # A scope writes the path without its jurisdiction.
    names = {
        path.removesuffix(".yaml").split("/", 1)[1]
        for path in (primary["path"], *(item["path"] for item in listed))
    }
    ended = {entry["rule"] for entry in primary["ended_rules"]} | {
        name for item in listed for name in item["readers_after_last_day"]
    }
    found = []
    for path in sorted((repo_path / "programs").rglob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        if not any(name in text for name in names):
            continue
        relative = path.relative_to(repo_path).as_posix()
        try:
            payload = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise _refuse(f"cannot read the program {relative}") from exc
        outputs = (
            _strings(payload.get("outputs")) if isinstance(payload, dict) else set()
        )
        shown = {name for name in outputs if name.rsplit("#", 1)[-1] in ended}
        if shown:
            raise _refuse(
                f"the program {relative} puts out {', '.join(sorted(shown))}, which has "
                "no answer after the last day"
            )
        found.append(relative)
    return found


def _one_space(text: str) -> str:
    return " ".join(text.split())


def require_quotes_in_corpus(
    migration: Any, source_text: Callable[[str], str | None]
) -> None:
    """Require each quote once, word for word, in the stored row that it cites."""

    for citation, quote in cited_sources(migration.plan.payload[END_DATE_KEY]):
        body = source_text(citation)
        found = _one_space(body or "").count(_one_space(quote))
        if found != 1:
            raise _refuse(
                f"the quote {quote!r} stands {found} times in the stored text of "
                f"{citation}; it must stand there exactly once"
            )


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


def _late_readers(content: str, named: Sequence[str], last: date) -> list[str]:
    """Rules of the same file that read an ended rule after its last day."""

    ended = set(named)
    uses = list(local_rule_uses(content))
    while True:
        more = {
            use.rule
            for use in uses
            if use.used in ended
            and use.rule not in ended
            and (use.effective_to is None or use.effective_to > last)
        }
        if not more:
            return sorted(ended - set(named))
        ended |= more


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
    late = _late_readers(text, rules, last)
    if late:
        raise _refuse(
            "these rules of the same file read an ended rule after the last day "
            f"and must end with it: {', '.join(late)}"
        )
    _require_only_ends(text, after, changed, last)
    new = yaml.safe_load(after)["rules"]
    for position, _index in changed:
        require_same_answers(decoded[position], new[position], last)
    return after.encode("utf-8"), records


def require_same_answers(
    before: Mapping[str, Any], after: Mapping[str, Any], last: date
) -> None:
    """The same version holds on every day up to the last one, and none later."""

    old = [
        (index, start, min(end or date.max, last))
        for index, _version, start, end in _rule_effective_intervals(before)
        if start <= last
    ]
    new = [
        (index, start, end)
        for index, _version, start, end in _rule_effective_intervals(after)
    ]
    if old != new:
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


# --- Other files -----------------------------------------------------------------


def _module_id(path: str) -> str:
    return path.removesuffix(".yaml").replace("/", ":", 1)


def _formulas_after(rule: Mapping[str, Any], last: date) -> list[str]:
    return [
        version["formula"]
        for _index, version, _start, end in _rule_effective_intervals(rule)
        if (end is None or end > last) and isinstance(version.get("formula"), str)
    ]


def _declared(tree: _Tree, path: str) -> dict[str, Mapping[str, Any]]:
    payload = tree.decoded(path)
    rules = payload.get("rules") if isinstance(payload, dict) else None
    return {
        rule["name"]: rule
        for rule in (rules if isinstance(rules, list) else [])
        if isinstance(rule, dict) and isinstance(rule.get("name"), str)
    }


def other_files(
    base_files: Mapping[str, bytes], module: str, rules: Sequence[str], last: date
) -> tuple[list[dict[str, object]], set[tuple[str, str]]]:
    """The files that name the module, and every rule that reads an ended one.

    A formula reads an imported rule by its bare name, and an import brings in
    everything that the imported file imports. So a reader is a formula, in
    force after the last day, that holds the name of an ended rule (or of a
    reader of one) whose file it reaches.
    """

    tree = _Tree(base_files)
    affected = {(module, name) for name in rules}
    closures: dict[str, set[str]] = {}
    while True:
        names = {name for _path, name in affected}
        found: set[tuple[str, str]] = set()
        for path in sorted(tree.files):
            raw = tree.files[path]
            if path == module or not (
                b"\\" in raw or any(name.encode() in raw for name in names)
            ):
                continue
            try:
                declared = _declared(tree, path)
                if path not in closures:
                    closures[path] = import_closure(tree, path)
            except PinCascadeError as exc:
                raise _refuse(
                    f"cannot read {path}, which may read an ended rule: {exc}"
                ) from exc
            for name, rule in declared.items():
                if (path, name) in affected:
                    continue
                for formula in _formulas_after(rule, last):
                    used = _formula_local_identifiers(
                        _blank_formula_strings_and_comments(formula)
                    )
                    if any(
                        target in used
                        and (
                            source == path
                            or source in closures[path]
                            and target not in declared
                        )
                        for source, target in affected
                    ):
                        found.add((path, name))
        if not found:
            break
        affected |= found
    marker = re.compile(re.escape(_module_id(module).encode()) + rb"(?![\w./-])")
    listed = {path for path, _name in affected if path != module} | {
        path
        for path, raw in tree.files.items()
        if path != module and marker.search(raw)
    }
    return (
        [
            {
                "path": path,
                "readers_after_last_day": sorted(
                    name for owner, name in affected if owner == path
                ),
            }
            for path in sorted(listed)
        ],
        affected,
    )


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


def _require_no_later_case(
    base_files: Mapping[str, bytes], affected: set[tuple[str, str]], last: date
) -> None:
    """No companion case may ask an ended rule, or a reader, for a later day."""

    outputs = {f"{_module_id(path)}#{name}" for path, name in affected}
    for path in sorted({path for path, _name in affected}):
        companion = companion_path(Path(path)).as_posix()
        if companion not in base_files:
            continue
        own = {name for owner, name in affected if owner == path}
        try:
            cases = yaml.safe_load(base_files[companion])
        except yaml.YAMLError as exc:
            raise _refuse(f"cannot read the companion cases {companion}") from exc
        if isinstance(cases, dict):
            cases = cases.get("cases", cases.get("tests"))
        for number, case in enumerate(cases or [], 1):
            asked = case.get("output") if isinstance(case, dict) else None
            if not isinstance(asked, dict) or not any(
                str(key) in outputs or str(key) in own for key in asked
            ):
                continue
            start = _period_start(case.get("period"))
            if start is None or start > last:
                raise _refuse(
                    f"{companion} case {case.get('name') or number} asks an ended rule "
                    f"for {case.get('period')}, after the last day {last}"
                )


# --- One plan ----------------------------------------------------------------------


def _require_new_state(
    raw: bytes, section: Mapping[str, Any], rules: Sequence[str]
) -> None:
    """Every ended rule that reads no other ended rule has its new amount."""

    state = section["new_state"]
    if state["kind"] != NEW_STATE_AMOUNTS:
        return
    content = raw.decode("utf-8")
    amounts = {entry["rule"]: Decimal(entry["amount"]) for entry in state["amounts"]}
    readers = {use.rule for use in local_rule_uses(content) if use.used in rules}
    missing = [name for name in rules if name not in readers and name not in amounts]
    if missing:
        raise _refuse(
            "new_state gives no new amount for "
            f"{', '.join(missing)}; an end must not hide what changed"
        )
    decoded = {rule["name"]: rule for rule in yaml.safe_load(content)["rules"]}
    for name, amount in amounts.items():
        rule = decoded[name]
        days = _version_starts(name, rule)
        version = rule["versions"][max(range(len(days)), key=lambda i: days[i][0])]
        if "values" in version or rule.get("indexed_by") is not None:
            raise _refuse(
                f"rule {name} has a table of amounts; one new amount can't state "
                "what changed"
            )
        old = str(version.get("formula")).strip()
        if _NUMERIC_LITERAL.fullmatch(old) and Decimal(old) == amount:
            raise _refuse(f"the new amount of rule {name} is its present amount {old}")


def build_end_dates(
    payload: Mapping[str, Any], module: Path, base_files: Mapping[str, bytes]
) -> tuple[bytes, dict[str, object]]:
    """The new bytes of the module and the receipt's record of them."""

    section = load_end_date(payload, module)
    rules, last = section["rules"], last_day(section)
    path = module.as_posix()
    after, ended = rewrite_module(base_files[path], rules=rules, last=last)
    _require_new_state(base_files[path], section, rules)
    listed, affected = other_files(base_files, path, rules, last)
    readers = [item for item in listed if item["readers_after_last_day"]]
    if readers and section["new_state"]["kind"] == NEW_STATE_AMOUNTS:
        raise _refuse(
            "other files read an ended rule after the last day: "
            + "; ".join(
                f"{item['path']} ({', '.join(item['readers_after_last_day'])})"
                for item in readers
            )
            + ". An end alone would refuse people whom the old amount still answers "
            "right, so the new rule must land in the same change. That is a new "
            "encoding, not this command"
        )
    _require_no_later_case(base_files, affected, last)
    return after, {
        "path": path,
        "ended_rules": ended,
        "files_that_name_the_module": listed,
        "cited_sources": sorted({citation for citation, _ in cited_sources(section)}),
    }
