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
move: this module reads rules, formulas, days and imports itself and takes
nothing from the validator, whose parser changes. **A change here that could
change a verdict needs a new plan version.** Where the reading is in doubt, it
finds a reader too many: a refused plan costs a new encoding, a missed reader
costs an answer.

Two checks are not part of the replay: ``require_quotes_in_corpus`` reads the
corpus, and ``require_no_dated_series`` reads a file that a replay doesn't load.

No check here can see whether the quoted day belongs to this rule. A person or
a second agent has to confirm that.
"""

from __future__ import annotations

import posixpath
import re
from calendar import monthrange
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
from .retired_source_metadata import (
    _NUMERIC_LITERAL,
    END_DATE_KEY,
    RetiredSourceMetadataError,
    _fields,
    _node_shape,
    _yaml,
)

NEW_STATE_AMOUNTS: Final = "amounts"
NEW_STATE_TABLES: Final = "tables"
NEW_STATE_PROGRAM_CHANGED: Final = "program-changed"
READER_CONFIRMATION: Final = (
    "No check can see whether the quoted day and amount belong to these rules, or "
    "whether a quote for program-changed really says that the program changed. A "
    "person or a second agent must confirm it."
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
_MONTH_AND_YEAR = re.compile(rf"\b{_MONTH},?\s+(?P<year>\d{{4}})(?!\d)", re.IGNORECASE)
# "effective January 2024" and "for months beginning with January 2024" state the
# first day of the month. "After January 2024", "the fifteenth day of January, 2024"
# and "January 2024" alone don't, so the word must stand right before the month.
_OPENING_MONTH = re.compile(
    r"(?<![\w-])(?:effective(?:\s+in)?|starting(?:\s+in)?|beginning(?:\s+(?:in|with))?)"
    rf"\s+{_MONTH},?\s+(?P<year>\d{{4}})(?!\d)",
    re.IGNORECASE,
)
# The words right before a printed day say which day is the last valid one: the day
# before it, as in "effective October 1", or that day itself, as in "through
# September 30". Any other word leaves it open, so it refuses the plan.
_FIRST_DAY = (
    r"until|before|on\s+or\s+after|as\s+of|(?:beginning|starting)(?:\s+(?:on|with))?"
    r"|effective(?:\s+on|\s*:)?|effective\s+dates?(?:\(s\))?(?:\s+(?:of|is)|\s*:)?"
    r"|(?:takes?|taking|(?:goes|go|comes?)\s+into)\s+(?:effect|force)(?:\s+on)?"
)
_LAST_DAY = r"through|until\s+and\s+including|after|(?:ends?|ending|expires?)(?:\s+on)?"
_PERIOD = r"(?:hour|\w*day|week|month|quarter|year|period)s?"
_DAY_WORDS = re.compile(
    rf"(?<![\w-])(?:(?P<first>{_FIRST_DAY})|(?P<last>{_LAST_DAY})"
    # "On and after", "on or before", "30 days after" and "does not end on" mean
    # another day than their last word.
    r"|(?:and|n?or)\s+(?:after|before|until|through|as\s+of)"
    rf"|{_PERIOD}\s+(?:after|before)"
    rf"|(?:not|never|\w+n['\u2019]t)\s+(?:{_FIRST_DAY}|{_LAST_DAY})"
    r")(?:\s+the)?\s*\Z",
    re.IGNORECASE,
)
# A month that begins after October 1 begins on November 1.
_BEGINS_AFTER = re.compile(
    rf"\b{_PERIOD}\b[^.;]{{0,40}}\b(?:begin|start|commenc)\w*\s+after(?:\s+the)?\s*\Z",
    re.IGNORECASE,
)
# "Table 1 October 2026" and "Section 12.1 October 2026" print a month and no day.
_NAME_BEFORE_NUMBER = re.compile(
    r"(?:[\w./\u2013-]|[#\u00a7]\s*|\b(?:table|page|section|part|chapter|title|form|schedule"
    r"|appendix|exhibit|attachment|article|rule|item|step|column|row|line|figure|number|no"
    r"|volume|version|release|revision|paragraph|note|tier|level|group|phase|zone)\.?\s+)\Z",
    re.IGNORECASE,
)
# A bare year; $2,024 and 2024.50 are amounts.
_YEAR = re.compile(r"(?<![\d$.,])(?:19|20)\d\d(?![\d%]|[.,]\d)")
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


def _month_number(name: str) -> int:
    return [month[:3] for month in _MONTHS].index(name.lower()[:3]) + 1


def _full_days(text: str, *, month_first: bool) -> list[tuple[date, str, bool]]:
    """Every whole calendar day that the text prints, with the text before it.

    The last item says that the number belongs to a name, as in Table 1 October 2026.
    """

    found: list[tuple[date, str, bool]] = []
    for pattern in (*_FULL_DATES, *((_NUMERIC_DATE,) if month_first else ())):
        for match in pattern.finditer(text):
            group = match.groupdict()
            year = int(group["year"])
            month = (
                _month_number(group["month"]) if group.get("month") else int(group["m"])
            )
            try:
                day = date(year if year > 99 else 2000 + year, month, int(group["day"]))
            except ValueError:
                continue
            before = text[: match.start()]
            day_comes_first = pattern is _FULL_DATES[-1]
            named = day_comes_first and bool(_NAME_BEFORE_NUMBER.search(before))
            found.append((day, before, named))
    return found


def _without_dates(text: str) -> str:
    for pattern in (*_FULL_DATES, _NUMERIC_DATE, _MONTH_AND_YEAR):
        text = pattern.sub(" ", text)
    return text


def _months(text: str, pattern: re.Pattern[str]) -> set[date]:
    """First day of every month that the pattern finds with a year and no day."""

    for full_date in _FULL_DATES:
        text = full_date.sub("|", text)
    return {
        date(int(match["year"]), _month_number(match["month"]), 1)
        for match in pattern.finditer(text)
        if int(match["year"]) > 0
    }


def _day_words(day: date, before: str) -> tuple[str, bool | None]:
    """The words before a printed day, and whether they make it the last valid one."""

    words = _DAY_WORDS.search(before)
    if (
        words is None
        or not (words["first"] or words["last"])
        or (
            _BEGINS_AFTER.search(before)
            and day.day != monthrange(day.year, day.month)[1]
        )
    ):
        return " ".join(before.split()[-4:]), None
    return " ".join(words[0].split()), words["last"] is not None


def quote_states_end(quote: str, last: date, *, jurisdiction: str) -> str | None:
    """Why the quote does not make this the last valid day, or ``None``.

    The quote prints one day: the day after the last one, or the last one itself.
    The words right before it say which. Only an opening word makes a month a day;
    any other month still counts as another date in the quote.
    """

    first = last + _DAY
    month_first = jurisdiction.split("-", 1)[0] == "us"
    text = quote if month_first else _NUMERIC_DATE.sub("|", quote)
    printed = _full_days(text, month_first=month_first)
    days = {day for day, _before, named in printed if not named}
    opened = _months(text, _OPENING_MONTH)
    if first in days | opened:
        stated = first
    elif last in days and not opened:
        stated = last
    else:
        return (
            f"does not state {first}, the day after the last valid day, or {last}, the "
            "last valid day itself"
        )
    # The month of a named number counts as any month without a day.
    others = {day for day, _before, _named in printed} | _months(text, _MONTH_AND_YEAR)
    others |= {day.replace(day=1) for day, _before, named in printed if named}
    if others := others - {stated}:
        return f"also states {min(others)}; quote only the words of {stated}"
    if not re.search(r"[^\W\d_]{3}", _without_dates(text)):
        return "holds nothing but the date; quote the words that say what starts then"
    for day, before, named in printed:
        words, is_last = _day_words(day, before)
        if named or is_last == (stated == last):
            continue
        if is_last is None:
            return (
                f'prints {day} after "{words}", which leaves open whether that is the '
                "last valid day or the day after it; right before the day it takes words "
                'such as "effective", "before", "after" or "through"'
            )
        which = "the last valid day itself" if is_last else "the day after the last one"
        return (
            f'prints {day} after "{words}", which makes it {which}; last_day is {last}'
        )
    return None


def _amounts(text: str) -> list[set[Decimal]]:
    """Every number that the text prints; a percentage also as its fraction."""

    found = []
    for match in _NUMBER.finditer(text):
        number = Decimal(match["number"].replace(",", ""))
        found.append({number, number / 100} if match["percent"] else {number})
    return found


def quote_states_amount(quote: str, amount: str) -> bool:
    """Whether the quote prints the amount, or the amount as a percentage."""

    return any(Decimal(amount) in forms for forms in _amounts(quote))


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
    reason = quote_states_end(quote, last, jurisdiction=module.parts[0])
    if reason is not None:
        raise _refuse(f"the first_new_day quote {reason}")

    state = section["new_state"]
    kind = state.get("kind") if isinstance(state, dict) else None
    if kind == NEW_STATE_PROGRAM_CHANGED:
        _exact_mapping(
            state, {"kind", "corpus_citation_path", "quote", "readers"}, "new_state"
        )
        _citation, quote = _source(state, "new_state")
        if len(re.findall(r"[^\W\d_]{2,}", quote)) < 4:
            raise _refuse("the new_state quote must say how the program changed")
        readers = state["readers"]
        if not isinstance(readers, list):
            raise _refuse("new_state readers must be a list; it can be empty")
        for index, raw in enumerate(readers):
            entry = _exact_mapping(raw, {"path", "rule"}, f"new_state readers[{index}]")
            if not all(isinstance(value, str) for value in entry.values()):
                raise _refuse(f"new_state readers[{index}] must name a file and a rule")
        if len({(entry["path"], entry["rule"]) for entry in readers}) != len(readers):
            raise _refuse("new_state readers names a rule twice")
    elif kind == NEW_STATE_TABLES:
        _exact_mapping(state, {"kind", "tables"}, "new_state")
        tables = state["tables"]
        if not isinstance(tables, list) or not tables:
            raise _refuse("new_state tables must name the new table of a rule")
        for index, raw in enumerate(tables):
            where = f"new_state tables[{index}]"
            entry = _exact_mapping(
                raw, {"rule", "corpus_citation_path", "quote"}, where
            )
            _source(entry, where)
            if entry["rule"] not in rules:
                raise _refuse(f"{where} names a rule that this plan does not end")
        if len({entry["rule"] for entry in tables}) != len(tables):
            raise _refuse("new_state tables names a rule twice")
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
            "new_state must give the new amounts or tables with their source, or "
            "the source that says how the program changed"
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

    state = section["new_state"]
    entries = [
        section["first_new_day"],
        *state.get("amounts", ()),
        *state.get("tables", ()),
        *([state] if state["kind"] == NEW_STATE_PROGRAM_CHANGED else []),
    ]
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
    days = {last, last + _DAY} | _turning_days(old) | _turning_days(new)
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
        day + _DAY for day in ends if isinstance(day, date) and day != date.max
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
    days = {last + _DAY} | {day for day in _turning_days(versions) if day > last}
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
    if state["kind"] == NEW_STATE_PROGRAM_CHANGED:
        return
    entries = {entry["rule"]: entry for entry in state[state["kind"]]}
    missing = [
        name
        for name in rules
        if name not in entries
        and not _formula_names(_last_version(name, own[name])) & (set(rules) - {name})
    ]
    if missing:
        raise _refuse(
            f"new_state gives nothing new for {', '.join(missing)}; an end must not "
            "hide what changed"
        )
    for name, entry in entries.items():
        version = _last_version(name, own[name])
        table = "values" in version or own[name].get("indexed_by") is not None
        if table != (state["kind"] == NEW_STATE_TABLES):
            raise _refuse(
                f"rule {name} has {'a' if table else 'no'} table of amounts; its new "
                f"state is of the kind {NEW_STATE_TABLES if table else NEW_STATE_AMOUNTS}"
            )
        if table:
            leaves = " ".join(map(str, _leaves(version.get("values"))))
            present = set().union(*_amounts(leaves))
            quote = _YEAR.sub(" ", _without_dates(entry["quote"]))
            if all(forms & present for forms in _amounts(quote)):
                raise _refuse(
                    f"the quote for the table {name} prints no amount that its present "
                    "table lacks"
                )
            continue
        old = str(version.get("formula")).strip()
        if _NUMERIC_LITERAL.fullmatch(old) and Decimal(old) == Decimal(entry["amount"]):
            raise _refuse(f"the new amount of rule {name} is its present amount {old}")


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
    if state["kind"] == NEW_STATE_PROGRAM_CHANGED:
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
        "cited_sources": sorted({citation for citation, _ in cited_sources(section)}),
    }
