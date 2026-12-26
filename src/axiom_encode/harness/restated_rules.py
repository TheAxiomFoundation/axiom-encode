"""The rule that a page repeats, and whether the page means it (#3182).

:mod:`.restated_amounts` reads the amounts that a page prints. This module reads the
rule: a dollar parameter of a file whose manifest names its exact bytes. And it says
whether what the page prints beside an amount can only mean that rule: the start
date, and the words that tell the rule from the other dollar rules of its file. In
doubt it refuses. The signature itself isn't verified here.
"""

from __future__ import annotations

import functools
import re
from calendar import month_abbr
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.harness.start_date_evidence import (
    _legacy_text_prints_any_date,
    _printed_date_starts,
    _words_deny_start,
    text_prints_date,
)
from axiom_encode.program_checklist.rulespec import _manifest_binding, manifest_path

# Words of a rule's name that no page has to print, and those that say nothing
# against another rule: a letter calls everybody a household or a member.
_EMPTY = frozenset("the and for with per snap table amount state".split())
EVERYBODY = frozenset("household member person people individual".split())
_TURNING = frozenset(
    "without other no not non nor never neither except excluding unless".split()
)
_CONDITION = frozenset("with where who whose that which having containing".split())
_OPPOSITES = {
    "gross": "net",
    "net": "gross",
    "maximum": "minimum",
    "minimum": "maximum",
}
# An area with amounts of its own, by the first word of its name.
_AREAS = {"us-ak": "alaska", "us-hi": "hawaii", "us-gu": "guam", "us-vi": "virgin"}
_AREA_WORDS = frozenset(_AREAS.values())


class NotThatRule(ValueError):
    """Why an entry is refused, for the finding."""


def as_day(value: object) -> date | None:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _number(value: object) -> Decimal | None:
    text = "" if isinstance(value, bool) else str(value).strip()
    return Decimal(text) if re.fullmatch(r"\d+(?:\.\d+)?", text) else None


def starting_on(
    rule: Mapping[str, Any], day: date
) -> dict[int, Decimal] | Decimal | None:
    """The literal amount or table of the version that starts on ``day``."""

    versions = [
        version
        for version in rule.get("versions") or ()
        if as_day(version.get("effective_from")) == day
    ]
    if len(versions) != 1:
        return None
    values = versions[0].get("values")
    if not isinstance(values, Mapping):
        return _number(versions[0].get("formula"))
    table = {str(key): _number(value) for key, value in values.items()}
    if not table or None in table.values() or not all(key.isdecimal() for key in table):
        return None
    return {int(key): value for key, value in table.items() if value is not None}


def said_words(text: str) -> set[str]:
    """The words of a text or of a rule's name, and its numbers such as 130."""

    return {
        word.rstrip("s")
        for word in re.findall(
            r"[a-z]{3,}|(?<!\d)\d{3}(?!\d)", text.lower().replace("_", " ")
        )
    } - _EMPTY


def _plain(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


@dataclass(frozen=True)
class SignedRule:
    """A dollar parameter of a file whose manifest names its exact bytes."""

    name: str
    rule: Mapping[str, Any]
    module_rules: tuple[Mapping[str, Any], ...]

    @property
    def is_table(self) -> bool:
        return any("values" in version for version in self.rule["versions"])

    @property
    def neighbours(self) -> list[str]:
        """The other dollar parameters of the file."""

        return [
            str(rule.get("name"))
            for rule in self.module_rules
            if rule.get("kind") == "parameter"
            and rule.get("unit") == "USD"
            and rule.get("name") != self.name
        ]

    def named(self, number: int, day: date) -> str:
        """The names of the file's rules that are this number, such as a size."""

        return " ".join(
            str(rule.get("name"))
            for rule in self.module_rules
            if rule.get("unit") != "USD" and starting_on(rule, day) == number
        )


SignedRuleReader = Callable[[str], SignedRule | str]


def signed_rule(path: Path, relative: Path, name: str) -> SignedRule | str:
    """The rule of a file that its manifest names, or why it can't be used."""

    root = path.parents[len(relative.parts) - 1]
    module = f"{root.name}/{relative.as_posix()}"
    try:
        raw = path.read_bytes()
        binding = _manifest_binding(
            module, raw, (root.parent / manifest_path(module)).read_bytes()
        )
        payload = yaml.safe_load(raw)
    except (OSError, UnicodeError, yaml.YAMLError, ValueError):
        return "its file can't be read with a manifest"
    if not (
        binding
        and binding["bound"]
        and str(binding["algorithm"] or "").startswith("ed25519")
    ):
        return "its file has no signed manifest for these exact bytes"
    rules = payload.get("rules") if isinstance(payload, dict) else None
    rules = tuple(
        rule
        for rule in (rules if isinstance(rules, list) else ())
        if isinstance(rule, dict)
        and isinstance(rule.get("versions"), list)
        and all(isinstance(version, dict) for version in rule["versions"])
    )
    named = [rule for rule in rules if rule.get("name") == name]
    if len(named) != 1:
        return "its file has no such rule with versions"
    if named[0].get("kind") != "parameter" or named[0].get("unit") != "USD":
        return (
            "it isn't a parameter in US dollars. Name the parameter or the table "
            "that holds the amount, not a rule that is computed from it"
        )
    return SignedRule(name, named[0], rules)


# -- the date ------------------------------------------------------------------


def prints_start(text: str, day: date) -> bool:
    """Whether ``text`` prints ``day``, and not only as the end of a period."""

    places = [
        place
        for place in _printed_date_starts(text, day)
        if not re.search(r"\d\s*[-\u2010-\u2015]\s*\Z", text[max(0, place - 8) : place])
    ]
    return bool(places) and not _words_deny_start(text, places)


@functools.lru_cache(maxsize=8)
def later_starts(text: str, day: date) -> tuple[date, ...]:
    """The days after ``day`` that the page prints as a start.

    The numbers and month names beside each year only say which days to look for;
    :mod:`.start_date_evidence` reads whether the page prints them.
    """

    found = set()

    def add(years: set[int], months: set[int], days: set[int]) -> None:
        for year in years:
            for month in months & set(range(1, 13)):
                for number in days | {1}:
                    try:
                        found.add(date(year, month, number))
                    except ValueError:
                        continue

    for match in re.finditer(r"(?<![\d/-])\d{1,4}(?:[/-]\d{1,4}){1,2}(?![\d/-])", text):
        parts = [int(part) for part in re.split(r"[/-]", match[0])]
        years = {part if part > 99 else 2000 + part for part in (parts[0], parts[-1])}
        add(years, set(parts), set(parts))
    names = [name for name in month_abbr if name]
    either = "|".join(names)
    for match in re.finditer(
        rf"\b({either})[^\n]{{0,16}}?\b((?:19|20)\d\d)(?!\d)"
        rf"|\b\d\d?(?:st|nd|rd|th)?\s+({either})[a-z]*\.?,?\s+(\d\d)(?!\d)",
        text,
        re.IGNORECASE,
    ):
        month = names.index((match[1] or match[3]).title()) + 1
        year = int(match[2]) if match[2] else 2000 + int(match[4])
        near = text[max(0, match.start() - 16) : match.end()]
        add({year}, {month}, {int(day) for day in re.findall(r"\d\d?", near)})
    return tuple(
        sorted(later for later in found if later > day and prints_start(text, later))
    )


def refuse_another_date(words: str, effective: date) -> None:
    """Refuse words with a date or a year that isn't the one of ``effective``."""

    year = (effective.year + (effective.month > 6)) % 100
    rest = re.sub(
        rf"\b(?:[FS]?FY|fiscal\s+year(?:\s+\([A-Z]+\))?)\s*'?(?:20)?{year:02d}\b(?!-)",
        " ",
        words,
        flags=re.IGNORECASE,
    )
    if _legacy_text_prints_any_date(rest) and not text_prints_date(rest, effective):
        raise NotThatRule(
            f"the words beside the amount print another date or year than {effective}"
        )


# -- the words -----------------------------------------------------------------


def refuse_a_turning_word(rule: SignedRule, words: str, region: str) -> None:
    """Refuse "without", "other" or "gross" where the rule doesn't have the word."""

    plain = _plain(words)
    named = _plain(
        f"{rule.name} {rule.rule.get('source')} {rule.rule.get('description')}"
    )
    turned = (plain & (_TURNING | _AREA_WORDS)) - named - {_AREAS.get(region)}
    turned |= {word for word in plain if _OPPOSITES.get(word) in _plain(rule.name)}
    if turned or re.search(r"n['\u2019]t\b", words):
        raise NotThatRule(
            f'"{min(turned, default="not")}" beside the amount changes what it is'
        )


def refuse_another_rule(
    rule: SignedRule, words: str, numbers: set[int], day: date, region: str
) -> None:
    """Refuse words that don't tell the rule from the other dollar rules of its file.

    A printed number stands for the name of the file's rule that is this number: 18
    for the size from which the cap counts. Rules of another area aren't meant.
    """

    own = said_words(rule.name)
    others = {name: said_words(name) for name in rule.neighbours}
    area = _AREAS.get(region)
    apart = [name - {area, "island"} for name in others.values() if area in name]

    def is_local(name: set[str]) -> bool:
        # A rule without an area counts where the file has no such rule for the area.
        return area in name if name & _AREA_WORDS else name not in apart

    if not is_local(own):
        raise NotThatRule(f"`{rule.name}` is a rule of another area")
    said = said_words(words)
    for number in numbers:
        meaning = rule.named(number, day)
        if not meaning:
            raise NotThatRule(
                f"the file of `{rule.name}` has no rule for the number {number} beside "
                "the amount"
            )
        said |= said_words(meaning)
    if not own & said:
        raise NotThatRule(
            f"no word of `{rule.name}` stands beside the amount or in its heading"
        )
    plain = _plain(words)
    for name, other in others.items():
        if not is_local(other):
            continue
        mine, theirs = own - other, other - own - EVERYBODY
        told = bool(mine & said) if mine else bool(theirs)
        if mine & said and not mine & said - EVERYBODY and plain & _CONDITION:
            told = False  # "Households with seniors" are not all households.
        if theirs & said or not told:
            raise NotThatRule(
                f"the words beside the amount don't tell `{rule.name}` from `{name}`; "
                "quote it with its heading"
            )
