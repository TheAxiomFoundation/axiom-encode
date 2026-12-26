"""The day that an end date plan states, and the text that a person approves (#3138).

The tool reads no words. The writer of the plan quotes the whole sentence of the
stored law and claims one of two cases: the printed day is the last day, or the
printed day is the first day of the new rule. This module checks the date and the
arithmetic. Whether the words say what the plan claims is for the person who
approves the signature, so ``shown`` puts the sentence and the claim on the page of
the signing run before the approval, and later into the pull request.

It imports only the standard library, because the job before the approval runs this
file alone. ``rule_end_date`` uses it too, so the guard's replay repeats the check.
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
from pathlib import Path
from typing import Any, Final

PLAN_SCHEMA: Final = "axiom-encode/rule-end-date-migration-plan/v1"
LAST_DAY: Final = "last-day"
FIRST_NEW_DAY: Final = "first-new-day"
CASES: Final = {
    LAST_DAY: "the printed day is the last day",
    FIRST_NEW_DAY: "the printed day is the first day of the new rule",
}
DAY: Final = timedelta(days=1)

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
        # The day is a whole number: Section 12.1 October 2024 prints no day.
        r"(?<![\w.,/-])(?P<day>\d{1,2})(?:st|nd|rd|th)?(?:\s+day)?(?:\s+of)?\s+"
        rf"{_MONTH},?\s+(?P<year>\d{{4}})(?!\d)",
    )
)
_NUMERIC_DATE = re.compile(
    r"(?<![\d/-])(?P<m>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>\d{4}|\d{2})(?![\d/-])"
)
_MONTH_AND_YEAR = re.compile(rf"\b{_MONTH},?\s+(?P<year>\d{{4}})(?!\d)", re.IGNORECASE)
_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# What the page prints between backticks can hold no markup.
_PLAIN = re.compile(r"[^\x00-\x1f`<>\\]{1,500}")
_MAX_SHOWN = 60_000


def printed_days(text: str, jurisdiction: str) -> set[date]:
    """Every full date, with day, month and year, that the text prints.

    In the United States 1/4/2024 is January 4. Elsewhere it counts as January 4 and
    as April 1, so the plan has to say which one it means.
    """

    found: set[date] = set()
    for pattern in (*_FULL_DATES, _NUMERIC_DATE):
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
            for reading in readings:
                with suppress(ValueError):
                    found.add(date(year if year > 99 else 2000 + year, *reading))
    return found


def without_dates(text: str) -> str:
    for pattern in (*_FULL_DATES, _NUMERIC_DATE, _MONTH_AND_YEAR):
        text = pattern.sub(" ", text)
    return text


def iso_day(raw: object, name: str) -> date:
    try:
        if not isinstance(raw, str) or _ISO_DAY.fullmatch(raw) is None:
            raise ValueError(raw)
        day = date.fromisoformat(raw)
        day + DAY
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a calendar day as YYYY-MM-DD") from exc
    return day


def stated_day(section: Mapping[str, Any], jurisdiction: str) -> date:
    """The printed day that counts, if it fits the claim and ``last_day``."""

    entry, last = section["day"], iso_day(section["last_day"], "last_day")
    case = entry["printed_day_is"]
    if not isinstance(case, str) or case not in CASES:
        raise ValueError(f"printed_day_is must be {' or '.join(CASES)}")
    days = printed_days(entry["quote"], jurisdiction)
    if not days:
        raise ValueError("the quote of the day prints no date with day, month and year")
    if not re.search(r"[^\W\d_]{3}", without_dates(entry["quote"])):
        raise ValueError("the quote of the day holds nothing but the date")
    if "printed_day" in entry:
        day = iso_day(entry["printed_day"], "printed_day")
        if day not in days:
            raise ValueError(f"the quote of the day does not print {day}")
    elif len(days) > 1:
        raise ValueError(
            f"the quote of the day prints {', '.join(map(str, sorted(days)))}; "
            "printed_day must say which one counts"
        )
    else:
        [day] = days
    if day != (last if case == LAST_DAY else last + DAY):
        raise ValueError(
            f"the plan claims that {CASES[case]}; with {day} last_day can't be {last}"
        )
    return day


def _plain(value: object) -> str:
    if not isinstance(value, str) or _PLAIN.fullmatch(value) is None:
        raise ValueError("the plan holds a name that can't be shown")
    return f"`{value}`"


def _quoted(source: Mapping[str, Any]) -> str:
    """The whole quote as an indented block: no markup, no hidden character."""

    text = "".join(
        letter if letter.isprintable() else f"\\u{ord(letter):04x}"
        for letter in " ".join(source["quote"].split())
    )
    lines = textwrap.wrap(text, 96, break_on_hyphens=False)
    return "".join(f"    {line}\n" for line in lines)


def shown(plan: Mapping[str, Any]) -> str:
    """What a person has to see before the signature: the sentence and the claim."""

    section, module = plan["end_date"], plan["modules"][0]
    entry, state = section["day"], section["new_state"]
    jurisdiction = module.split("/", 1)[0]
    day = stated_day(section, jurisdiction)
    last = iso_day(section["last_day"], "last_day")
    parts = [
        "## End date for named rules\n",
        f"**Last day of the old amount: {last}. First day of the new one: {last + DAY}.**\n",
        f"File: {_plain(module)}\n",
        f"Rules: {', '.join(map(_plain, section['rules']))}\n",
        f"The sentence, from {_plain(entry['corpus_citation_path'])}:\n",
        _quoted(entry),
        f"The date in it: **{day}**. The plan claims: **{CASES[entry['printed_day_is']]}.**\n",
    ]
    days = printed_days(entry["quote"], jurisdiction)
    if len(days) > 1:
        parts.append(
            f"The sentence prints {len(days)} dates: {', '.join(map(str, sorted(days)))}. "
            "The plan chose this one.\n"
        )
    if state["kind"] == "program-changed":
        readers = [
            f"{_plain(entry['path'])} ({_plain(entry['rule'])})"
            for entry in state["readers"]
        ]
        parts += [
            f"The program changed, from {_plain(state['corpus_citation_path'])}:\n",
            _quoted(state),
            f"Rules of other files with no answer after {last}: "
            f"{', '.join(readers) or 'none'}\n",
        ]
    else:
        for new in state[state["kind"]]:
            what = f"New table of {_plain(new['rule'])}"
            if state["kind"] == "amounts":
                what = f"New amount of {_plain(new['rule'])}: {_plain(new['amount'])}"
            parts += [
                f"{what}, from {_plain(new['corpus_citation_path'])}:\n",
                _quoted(new),
            ]
    parts.append(
        "**Read the sentence before you approve.** The tool reads no words. Before the "
        "approval it checked only that the sentence prints this date and that the last "
        "day fits the claim. After the approval it also checks that every quote stands "
        "in the stored law, and this sentence there as a whole. It never sees whether "
        'the words say what the plan claims ("until March 31" can mean two days), '
        "whether they are about these rules, or what the law says around them. No plan "
        "takes an end back.\n"
    )
    text = "\n".join(parts)
    if len(text) > _MAX_SHOWN:
        raise ValueError("the plan is too long to be shown before the approval")
    return text


def require_shown_citation(plan: Mapping[str, Any], citation: str) -> None:
    """The run's name shows the citation input; it has to be the plan's source."""

    if citation != plan["end_date"]["day"]["corpus_citation_path"]:
        raise ValueError(
            "the citation input, which the name of the run shows, must be the source of "
            "the quoted day"
        )


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("the plan repeats a key")
    return dict(pairs)


def main() -> int:
    """Print the text for an end date plan, and nothing for any other input."""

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
        require_shown_citation(plan, os.environ["CITATION"])
        text = shown(plan)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        print(f"this end date plan can't be approved: {exc!r}", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
