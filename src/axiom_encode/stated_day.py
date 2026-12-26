"""The plan of an end date, and the page that a person approves (#3138).

The tool reads no words and judges no sentence. The plan names the stored row of the
law that gives the day and claims one of two cases: the printed day is the last day,
or it is the first day after it. The plan also carries the whole text of that row, of
its parent and of the rows beside it. ``shown`` puts them on the page of the signing
run before the approval, because the job there can't read the law release. After the
approval ``rule_end_date`` compares every text with the release, letter by letter.

This module imports only the standard library: the job before the approval runs this
file alone. ``rule_end_date`` uses it too, so the guard's replay repeats its checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import textwrap
from collections.abc import Mapping
from contextlib import suppress
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

PLAN_SCHEMA: Final = "axiom-encode/rule-end-date-migration-plan/v1"
LAST_DAY: Final = "last-day"
FIRST_NEW_DAY: Final = "first-new-day"
CASES: Final = {
    LAST_DAY: "the printed day is the last day",
    FIRST_NEW_DAY: "the printed day is the first day of the new rule",
}
AMOUNTS: Final = "amounts"
PROGRAM_CHANGED: Final = "program-changed"
# Where a stored text stands, in the order of the page.
PLACES: Final = {
    "day": "The row that gives the day",
    "parent": "The row above it",
    "before": "The row before it",
    "after": "The row after it",
    "new-state": "The row that says what changed",
}
_BESIDE = ("parent", "before", "after")
DAY: Final = timedelta(days=1)
# A longer row can't be read on the page. Most stored rows with a date are shorter.
MAX_ROW: Final = 6_000
_MAX_SHOWN = 60_000
# The inputs of the run that an end date plan uses. Every other one must be empty.
_OWN_INPUTS = frozenset(
    "citation corpus_ref country open_pr pr_base_branch rules_engine_ref rulespec_ref "
    "source_bundle_json".split()
)

_MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
_MONTH = (
    rf"(?P<month>{'|'.join(f'{name[:3]}(?:{name[3:]})?' for name in _MONTHS)})t?\.?"
)
_NUMERIC_DATE = re.compile(
    r"(?<![\d/-])(?P<m>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>\d{4}|\d{2})(?![\d/-])"
)
_DATES = (
    *(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"(?<![\d-])(?P<year>\d{4})-(?P<m>\d{1,2})-(?P<day>\d{1,2})(?!-?\d)",
            rf"\b{_MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>\d{{4}})(?!\d)",
            # The day is a whole number: Section 12.1 October 2024 prints no day.
            r"(?<![\w.,/$£€-])(?P<day>\d{1,2})(?:st|nd|rd|th)?(?:\s+day)?(?:\s+of)?\s+"
            rf"{_MONTH},?\s+(?P<year>\d{{4}})(?!\d)",
        )
    ),
    _NUMERIC_DATE,
)
_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_RULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_AMOUNT = re.compile(r"(?:0|[1-9][0-9]{0,14})(?:\.[0-9]{1,10})?")
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<percent>\s*(?:%|percent\b|per\s+cent(?:um)?\b))?",
    re.IGNORECASE,
)
# What the page prints between backticks can hold no markup.
_PLAIN = re.compile(r"[^`<>\\]{1,500}")


# --- What a text prints --------------------------------------------------------------


def _dates(text: str, jurisdiction: str) -> list[tuple[int, int, set[date]]]:
    """Where the text prints a date with day, month and year, and what it can mean.

    In the United States 1/4/2024 is January 4. Elsewhere it counts as January 4 and
    as April 1, so the plan has to say which one it means.
    """

    found = []
    for pattern in _DATES:
        for match in pattern.finditer(text):
            group = match.groupdict()
            year, day = int(group["year"]), int(group["day"])
            if group.get("month"):
                month = [name[:3] for name in _MONTHS].index(group["month"].lower()[:3])
                month += 1
            else:
                month = int(group["m"])
            readings = [(month, day)]
            if pattern is _NUMERIC_DATE and jurisdiction.split("-", 1)[0] != "us":
                readings.append((day, month))
            days: set[date] = set()
            for reading in readings:
                with suppress(ValueError):
                    days.add(date(year if year > 99 else 2000 + year, *reading))
            if days:
                found.append((*match.span(), days))
    return found


def printed_days(text: str, jurisdiction: str) -> set[date]:
    return {day for _, _, days in _dates(text, jurisdiction) for day in days}


def printed_numbers(text: str) -> set[Decimal]:
    """Every number that the text prints; a percentage also as its fraction."""

    found = set()
    for match in _NUMBER.finditer(text):
        number = Decimal(match["number"].replace(",", ""))
        found |= {number, number / 100} if match["percent"] else {number}
    return found


def iso_day(raw: object, name: str) -> date:
    try:
        if not isinstance(raw, str) or _ISO_DAY.fullmatch(raw) is None:
            raise ValueError(raw)
        day = date.fromisoformat(raw)
        day + DAY
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a calendar day as YYYY-MM-DD") from exc
    return day


# --- The plan --------------------------------------------------------------------------


def _exact(value: object, keys: str, where: str) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise ValueError(
            f"{where} must contain exactly {', '.join(sorted(keys.split()))}"
        )
    return value


def named_rows(section: Mapping[str, Any]) -> list[str]:
    """The rows that the plan names: that of the day, then those of the new state."""

    state = section["new_state"]
    entries = [section["day"], *state.get("amounts", [state])]
    paths = [entry["corpus_citation_path"] for entry in entries]
    if not all(isinstance(path, str) for path in paths):
        raise ValueError("corpus_citation_path must be the path of a row")
    return list(dict.fromkeys(paths))


def stated_day(section: Mapping[str, Any], jurisdiction: str) -> date:
    """The printed day that counts, if it fits the claim and ``last_day``."""

    entry, last = section["day"], iso_day(section["last_day"], "last_day")
    case = entry["printed_day_is"]
    if not isinstance(case, str) or case not in CASES:
        raise ValueError(f"printed_day_is must be {' or '.join(CASES)}")
    days = printed_days(section["stored_text"][0]["text"], jurisdiction)
    if not days:
        raise ValueError("the row of the day prints no date with day, month and year")
    if "printed_day" in entry:
        day = iso_day(entry["printed_day"], "printed_day")
        if day not in days:
            raise ValueError(f"the row of the day does not print {day}")
    elif len(days) > 1:
        raise ValueError(
            f"the row of the day prints {', '.join(map(str, sorted(days)))}; "
            "printed_day must say which one counts"
        )
    else:
        [day] = days
    if day != (last if case == LAST_DAY else last + DAY):
        raise ValueError(
            f"the plan claims that {CASES[case]}; with {day} last_day can't be {last}"
        )
    return day


def _require_stored_text(section: Mapping[str, Any]) -> dict[str, str]:
    """The texts by row. Whether the law release holds them is checked later."""

    rows = section["stored_text"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("stored_text must list the rows; --add-stored-text writes it")
    texts, places = {}, []
    for index, raw in enumerate(rows):
        where = f"stored_text[{index}]"
        row = _exact(raw, "corpus_citation_path heading stands text", where)
        path, heading, text = row["corpus_citation_path"], row["heading"], row["text"]
        if (
            not isinstance(path, str)
            or path in texts
            or row["stands"] not in (*PLACES,)
        ):
            raise ValueError(f"{where} names no row of its own or no known place")
        if not all(isinstance(value, str | None) for value in (heading, text)):
            raise ValueError(f"{where} heading and text must be text or null")
        if (size := max(len(heading or ""), len(text or ""))) > MAX_ROW:
            raise ValueError(
                f"the stored text of {path} has {size} characters; the page shows "
                f"{MAX_ROW} at most, so "
                + (
                    "a day beside this row needs a new encoding"
                    if row["stands"] in _BESIDE
                    else "name a smaller row"
                )
            )
        texts[path] = text or ""
        places.append((path, row["stands"]))
    named = named_rows(section)
    others = dict(places[1:])
    if (
        places[0] != (named[0], "day")
        or "day" in others.values()
        or [path for path, stands in places[1:] if stands == "new-state"]
        != [path for path in named[1:] if others.get(path, "new-state") == "new-state"]
    ):
        raise ValueError(
            "stored_text must hold every row that the plan names, day first"
        )
    for path in named:
        if not texts[path].strip():
            raise ValueError(f"the row {path} has no text of its own")
    return texts


def require_end_date(section: object, jurisdiction: str) -> Mapping[str, Any]:
    """Refuse a plan section that can't pass, whatever file and law it is about."""

    section = _exact(section, "rules last_day day new_state stored_text", "end_date")
    rules = section["rules"]
    if (
        not isinstance(rules, list)
        or not 1 <= len(rules) <= 64
        or not all(
            isinstance(name, str) and _RULE_NAME.fullmatch(name) for name in rules
        )
        or len(set(rules)) != len(rules)
    ):
        raise ValueError("end_date rules must list 1 to 64 different rule names")
    day, state = section["day"], section["new_state"]
    chosen = " printed_day" if isinstance(day, dict) and "printed_day" in day else ""
    _exact(day, f"corpus_citation_path printed_day_is{chosen}", "day")
    kind = state.get("kind") if isinstance(state, dict) else None
    if kind == PROGRAM_CHANGED:
        _exact(state, "kind corpus_citation_path readers", "new_state")
        readers = state["readers"]
        if not isinstance(readers, list):
            raise ValueError("new_state readers must be a list; it can be empty")
        for index, raw in enumerate(readers):
            reader = _exact(raw, "path rule", f"new_state readers[{index}]")
            if not all(isinstance(value, str) for value in reader.values()):
                raise ValueError(
                    f"new_state readers[{index}] must name a file and a rule"
                )
        if len({(entry["path"], entry["rule"]) for entry in readers}) != len(readers):
            raise ValueError("new_state readers names a rule twice")
    elif kind == AMOUNTS:
        entries = _exact(state, "kind amounts", "new_state")["amounts"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("new_state amounts must name the new amount of a rule")
        for index, raw in enumerate(entries):
            where = f"new_state amounts[{index}]"
            entry = _exact(raw, "rule amount corpus_citation_path", where)
            if entry["rule"] not in rules:
                raise ValueError(f"{where} names a rule that this plan does not end")
            amount = entry["amount"]
            if not isinstance(amount, str) or _AMOUNT.fullmatch(amount) is None:
                raise ValueError(f"{where} amount must be a plain decimal in quotes")
        if len({entry["rule"] for entry in entries}) != len(entries):
            raise ValueError("new_state amounts names a rule twice")
    else:
        raise ValueError(
            "new_state must give the new amounts, or the row that says how the "
            "program changed"
        )
    texts = _require_stored_text(section)
    for entry in state.get("amounts", ()):
        path = entry["corpus_citation_path"]
        if Decimal(entry["amount"]) not in printed_numbers(texts[path]):
            raise ValueError(f"the row {path} does not print {entry['amount']}")
    stated_day(section, jurisdiction)
    return section


def require_shown_citation(plan: Mapping[str, Any], citation: object) -> None:
    """The name of the run shows the citation input; it has to be the day's row."""

    if citation != plan["end_date"]["day"]["corpus_citation_path"]:
        raise ValueError(
            "the citation input, which the name of the run shows, must be the row that "
            "gives the day"
        )


def require_inputs(plan: Mapping[str, Any], inputs: Mapping[str, Any]) -> None:
    """Refuse a plan that the other inputs of the run contradict."""

    _exact(plan, "schema_version base_commit modules end_date", "an end date plan")
    if plan["base_commit"] != inputs.get("rulespec_ref"):
        raise ValueError("base_commit must equal the input rulespec_ref")
    mixed = {name for name, value in inputs.items() if value not in (None, "", "[]")}
    if mixed - _OWN_INPUTS:
        raise ValueError(
            "an end date plan can't be mixed with the inputs "
            f"{', '.join(sorted(mixed - _OWN_INPUTS))}"
        )
    modules = plan["modules"]
    if not isinstance(modules, list) or len(modules) != 1:
        raise ValueError("an end date plan names one module")
    parts = modules[0].split("/")
    if (
        len(parts) < 3
        or {"", ".", ".."} & set(parts)
        or not parts[-1].endswith(".yaml")
        or parts[-1].endswith(".test.yaml")
        or parts[0].split("-")[0] != inputs.get("country")
    ):
        raise ValueError("the module is no rule file of the input country")


# --- The page --------------------------------------------------------------------------


def _plain(value: object) -> str:
    if (
        not isinstance(value, str)
        or _PLAIN.fullmatch(value) is None
        or not value.isprintable()
    ):
        raise ValueError("the plan holds a name that can't be shown")
    return f"`{value}`"


def _block(row: Mapping[str, Any], marks: list[tuple[int, int]]) -> str:
    """The whole text as an indented block: no markup, no hidden character."""

    text = row["text"] or "(no text of its own)"
    for start, end in sorted(marks, reverse=True):
        text = f"{text[:start]}>>>{text[start:end]}<<<{text[end:]}"
    if row["heading"]:
        text = f"Heading: {' '.join(row['heading'].split())}\n\n{text}"
    text = "".join(
        letter
        if letter == "\n" or letter.isprintable()
        else " "
        if letter.isspace()
        else f"\\u{ord(letter):04x}"
        for letter in text
    )
    lines = [
        part
        for line in text.strip("\n").split("\n")
        for part in textwrap.wrap(line, 96, break_on_hyphens=False) or [""]
    ]
    return "".join(f"    {line}".rstrip() + "\n" for line in lines)


def _not_shown(rows: list[Mapping[str, Any]]) -> list[str]:
    """What a person can't see from the rows alone: which of them are not there."""

    paths: dict[str, list[str]] = {stands: [] for stands in PLACES}
    for row in rows:
        paths[row["stands"]].append(_plain(row["corpus_citation_path"]))
    missing = [
        PLACES[stands].replace("The", "the") for stands in _BESIDE if not paths[stands]
    ]
    top = paths["before"] or paths["parent"] or paths["day"]
    notes = [
        "Rows further up aren't shown. If the text begins inside a list, the line that "
        f"opens the list can stand above {' or '.join(top)}: open the source there.\n"
    ]
    if missing:
        notes.insert(
            0,
            "Not on this page, because the plan names none: "
            f"{', '.join(missing)}. If the law release has one, the run signs nothing.\n",
        )
    return notes


def shown(plan: Mapping[str, Any]) -> str:
    """What a person has to see before the signature: the stored law and the claim."""

    section, module = plan["end_date"], plan["modules"][0]
    state, rows = section["new_state"], section["stored_text"]
    jurisdiction = module.split("/", 1)[0]
    day, last = (
        stated_day(section, jurisdiction),
        iso_day(section["last_day"], "last_day"),
    )
    dates = _dates(rows[0]["text"], jurisdiction)
    days = sorted({day for _, _, days in dates for day in days})
    parts = [
        "## End date for named rules\n",
        f"**Last day with an answer: {last}. From {last + DAY} on these rules give no "
        "answer, until a new encoding lands.** This run writes the end and no new "
        "amount.\n",
        f"File: {_plain(module)}, at commit {_plain(plan['base_commit'])}\n",
        f"Rules: {', '.join(map(_plain, section['rules']))}\n",
        f"The date that counts is **{day}**, marked with `>>>` and `<<<`. The plan claims: "
        f"**{CASES[section['day']['printed_day_is']]}.**\n",
    ]
    if len(days) > 1:
        parts.append(
            f"The row prints {len(days)} dates: {', '.join(map(str, days))}. The plan "
            "chose this one.\n"
        )
    marks = [(start, end) for start, end, days in dates if day in days]
    beside = [row for row in rows if row["stands"] != "new-state"]
    changed = [row for row in rows if row["stands"] == "new-state"]
    for group, notes in ((beside, _not_shown(beside)), (changed, [])):
        for row in group:
            parts += [
                f"{PLACES[row['stands']]}, {_plain(row['corpus_citation_path'])}:\n",
                _block(row, marks if row is rows[0] else []),
            ]
        parts += notes
    if state["kind"] == PROGRAM_CHANGED:
        readers = [
            f"{_plain(entry['path'])} ({_plain(entry['rule'])})"
            for entry in state["readers"]
        ]
        parts.append(
            "The plan claims that the program itself changed, by the row "
            f"{_plain(state['corpus_citation_path'])}. These rules of other files give "
            f"no answer from {last + DAY} on either: {', '.join(readers) or 'none'}\n"
        )
    else:
        parts += [
            f"The plan claims that {_plain(entry['rule'])} changes to "
            f"{_plain(entry['amount'])}, by the row "
            f"{_plain(entry['corpus_citation_path'])}. This run doesn't write that.\n"
            for entry in state["amounts"]
        ]
    parts.append(
        "**Read the texts before you approve.** The tool reads no words. It can't tell "
        'whether the law says what the plan claims ("until March 31" can mean two '
        "days), or whether the day is about these rules. The texts come from the plan. "
        "After the approval the run compares each of them, and which rows stand beside "
        "the first one, with the law release, and signs nothing if a letter differs. "
        "Nobody has looked for users of these rules outside the rules repository. No "
        "plan takes an end back.\n"
    )
    text = "\n".join(parts)
    if len(text) > _MAX_SHOWN:
        raise ValueError("the plan is too long to be shown before the approval")
    return text


# --- The step before the approval -------------------------------------------------------


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("the plan repeats a key")
    return dict(pairs)


def main() -> int:
    """Print the page for an end date plan, and nothing for any other input."""

    raw = Path(os.environ["ATOMIC_SOURCE_JSON_FILE"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != os.environ["ATOMIC_SOURCE_JSON_SHA256"]:
        print("the source bundle input changed after it was read", file=sys.stderr)
        return 1
    try:
        plan = json.loads(raw)
    except (ValueError, RecursionError):
        return 0
    if not isinstance(plan, dict) or plan.get("schema_version") != PLAN_SCHEMA:
        return 0
    try:
        plan = json.loads(raw, object_pairs_hook=_once)
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        require_inputs(plan, event["inputs"])
        require_end_date(plan["end_date"], plan["modules"][0].split("/", 1)[0])
        require_shown_citation(plan, event["inputs"].get("citation"))
        text = shown(plan)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        print(f"this end date plan can't be approved: {exc!r}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(f"{text}\n".encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
