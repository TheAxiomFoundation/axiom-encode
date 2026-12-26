"""The rule that a page repeats, and what the page prints beside its amount (#3182).

:mod:`.restated_amounts` reads the amounts that a page prints. This module reads the
rule: a dollar parameter of a file whose manifest names its exact bytes. The signature
itself isn't verified here. It also reads the date and the words beside an amount, as a
first filter only: words can agree by chance, so a pass never says that the page means
the rule. A reviewer decides that.
"""

from __future__ import annotations

import functools
import json
import re
from calendar import month_abbr
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.harness.start_date_evidence import (
    _printed_date_starts,
    _words_deny_start,
)
from axiom_encode.program_checklist.rulespec import _manifest_binding, manifest_path

# Words of a rule's name that no page has to print, and those that say nothing
# against another rule: a letter calls everybody a household or a member.
_EMPTY = frozenset("the and for with per snap table amount state".split())
EVERYBODY = frozenset("household member person people individual".split())
# Words that never name a rule alone: every program has a maximum and a benefit.
# Without a final "s", as :func:`said_words` gives them.
_NEVER_ALONE = EVERYBODY | frozenset(
    "maximum minimum income assistance benefit deduction exce additional cap".split()
)
# In front of an amount, in its row or in its heading.
_TURNING = frozenset(
    "without other no not non nor never neither except excluding unless if when "
    "whenever only until last previous previously former formerly old prior proposed "
    "estimated average example twice thrice double doubled triple tripled half halves "
    "third thirds quarter times multiple multiplied combined daily weekly".split()
)
_SHARE = re.compile(
    r"(\d+)\s*(?:%|per\s?cent\b)|(?<![\d/])\d/\d(?![\d/])", re.IGNORECASE
)
# On the amount's own line nothing else may stand behind it, sizes aside. In the lines
# that follow in the same sentence these words can still set a condition.
_HARMLESS_BEHIND = frozenset(
    "hh household size person people member month monthly".split()
)
_BEHIND = re.compile(
    r"\b(?:for|when|whenever|if|that|who|whom|whose|which|per|where|while|with|without"
    r"|unless|until|except|only|provided|each|every)\b",
    re.IGNORECASE,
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
_MAINLAND = re.compile(r"(?:^|_)48_states(?:_|$)")


class NotThatRule(ValueError):
    """Why an entry is refused, for the finding."""


def quoted(value: object) -> str:
    """A name or a text of a module on one line, escaped and cut, for a message."""

    text = str(value)
    return json.dumps(text[:200] + ("..." if len(text) > 200 else ""))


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


def version_before(rule: Mapping[str, Any], day: date) -> date | None:
    """The start of the version directly before the one that starts on ``day``."""

    versions = [
        (start, as_day(version.get("effective_to")))
        for version in rule.get("versions") or ()
        if (start := as_day(version.get("effective_from"))) and start < day
    ]
    if not versions:
        return None
    start, end = max(versions, key=lambda version: version[0])
    return start if end is None or end >= day - timedelta(days=1) else None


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
    country: Path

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
    return SignedRule(name, named[0], rules, root)


@functools.lru_cache(maxsize=16)
def _names_for(country: Path, area: str) -> tuple[frozenset[str], ...]:
    """The words of every rule of the country's files that names ``area``."""

    names = set()
    for path in sorted(country.rglob("*.yaml")):
        raw = path.read_bytes()
        if area.encode() in raw:
            names |= set(re.findall(rb"\bname:\s*['\"]?(\w+)", raw))
    return tuple(
        frozenset(words)
        for name in sorted(names)
        if area in (words := said_words(name.decode(errors="replace")))
    )


# -- the date ------------------------------------------------------------------


_MONTHS = [name.lower() for name in month_abbr if name]
_NAME = rf"(?P<{{}}>{'|'.join(_MONTHS)})[a-z]*\.?,?"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_PRINTED_DATE = re.compile(
    "|".join(
        (
            r"(?<![\d/-])(?P<iso>\d{4}-\d{1,2}-\d{1,2})(?![\d/-])",
            r"(?<![\d/])(?P<slash>\d{1,2}/\d{1,2}/(?:\d{4}|\d\d))(?![\d/])",
            r"(?<![\d/-])(?P<dash>\d{1,2}-\d{1,2}-(?:\d{4}|\d\d))(?![\d/-])",
            r"(?<![\d/-])(?P<month>\d{1,2}/\d{4})(?![\d/-])",
            rf"(?:(?P<before>{_DAY})(?:\s+day)?(?:\s+of)?[^\S\n]+)?\b{_NAME.format('long')}"
            rf"(?:\s+(?P<behind>{_DAY})|\s+[a-z-]+)?,?(?:\s+of)?\s+(?P<year>(?:19|20)\d\d)(?!\d)",
            rf"(?<![\d/-])(?P<number>{_DAY})\s+{_NAME.format('short')}\s+(?P<two>\d\d)"
            r"(?!\d)",
            r"(?P<fiscal>\b(?:[FS]?FY|fiscal\s+year(?:\s+\([A-Z]+\))?)[\s'\u2019-]*)"
            r"(?P<from>(?:20)?\d\d)(?:\s*[-\u2013/]\s*(?P<to>(?:20)?\d\d))?(?!\d)",
            r"(?<![$\d,.\-/])(?P<first>(?:19|20)\d\d)"
            r"(?:\s*[-\u2013/]\s*(?P<last>(?:20)?\d\d))?(?![,.\-/]?\d)(?!\s*%)",
        )
    ),
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Printed:
    """A printed date: a day, the first day of a month, or a fiscal or bare year."""

    start: int
    day: date | None = None
    fiscal: int | None = None
    year: int | None = None


def _printed_dates(text: str) -> Iterator[_Printed]:
    """Every date and year of ``text``, in one pass."""

    def number(digits: str) -> int:
        return int(re.sub(r"\D", "", digits))

    def full(year: str) -> int:
        return number(year) + (2000 if len(year) == 2 else 0)

    for match in _PRINTED_DATE.finditer(text):
        place = match.start()
        if match["fiscal"]:
            first, last = full(match["from"]), match["to"]
            in_range = last is not None and full(last) == first + 1
            yield _Printed(place, fiscal=first + in_range)
            continue
        if match["first"]:
            first, last = full(match["first"]), match["last"]
            if last is not None and full(last) == first + 1:
                yield _Printed(place, fiscal=first + 1)
            else:
                yield _Printed(place, year=first)
            continue
        if match["iso"]:
            parts = [int(part) for part in match["iso"].split("-")]
        elif numeric := match["slash"] or match["dash"]:
            month, day, year = re.split("[/-]", numeric)
            parts = [full(year), int(month), int(day)]
        elif match["month"]:
            month, year = match["month"].split("/")
            parts = [int(year), int(month), 1]
        elif match["long"]:
            day = match["behind"] or match["before"] or "1"
            month = _MONTHS.index(match["long"].lower()) + 1
            parts = [int(match["year"]), month, number(day)]
        else:
            month = _MONTHS.index(match["short"].lower()) + 1
            parts = [full(match["two"]), month, number(match["number"])]
        try:
            yield _Printed(place, day=date(*parts))
        except ValueError:
            continue


def _fiscal_year(day: date) -> int:
    return day.year + (day.month > 6)


def _starts(text: str, places: list[int]) -> bool:
    """Whether a date at ``places`` isn't only the end of a period."""

    places = [
        place
        for place in places
        if not re.search(r"\d\s*[-\u2010-\u2015]\s*\Z", text[max(0, place - 8) : place])
    ]
    return bool(places) and not _words_deny_start(text, places)


def prints_start(text: str, day: date) -> bool:
    """Whether ``text`` prints ``day``, and not only as the end of a period."""

    return _starts(text, list(_printed_date_starts(text, day)))


@functools.lru_cache(maxsize=8)
def later_start(text: str, day: date) -> str | None:
    """A later date or year that the page prints, unless it only ends a period."""

    later: dict[date, list[int]] = {}
    for item in _printed_dates(text):
        if item.day is not None and item.day > day:
            later.setdefault(item.day, []).append(item.start)
        elif item.fiscal is not None and item.fiscal > _fiscal_year(day):
            return f"fiscal year {item.fiscal}"
        elif item.year is not None and 0 < item.year - _fiscal_year(day) < 4:
            # A later bare number can be an amount: tables print 2066 without a sign.
            return str(item.year)
    return next(
        (str(found) for found in sorted(later) if _starts(text, later[found])), None
    )


def refuse_another_date(words: str, effective: date) -> None:
    """Refuse words with a date or a year that isn't the one of ``effective``.

    The end of the period may stand there. A bare year may be a calendar or a fiscal
    one, so it counts only where the rule starts with the calendar year.
    """

    for item in _printed_dates(words):
        if item.day is not None:
            same = item.day == effective or (
                item.day > effective and not _starts(words, [item.start])
            )
        elif item.fiscal is not None:
            same = item.fiscal == _fiscal_year(effective)
        else:
            same = item.year == effective.year and effective.month == 1
        if not same:
            raise NotThatRule(
                f"the words beside the amount print another date or year than {effective}"
            )


# -- the words -----------------------------------------------------------------


def refuse_a_turning_word(rule: SignedRule, words: str, region: str) -> None:
    """Refuse "without", "if", "twice" or "gross" where the rule's name hasn't it."""

    plain, name = _plain(words), _plain(rule.name)
    turned = (plain & (_TURNING | _AREA_WORDS)) - name - {_AREAS.get(region)}
    turned |= {word for word in plain if _OPPOSITES.get(word) in name}
    turned |= {
        match[0]
        for match in _SHARE.finditer(words)
        if match[1] not in re.findall(r"\d+", rule.name)
    }
    if turned or re.search(r"n['\u2019]t\b", words):
        raise NotThatRule(
            f'"{min(turned, default="not")}" beside the amount changes what it is'
        )


def refuse_words_behind(words: str) -> None:
    """Refuse an amount with words behind it, which can set a condition.

    ``words`` are the rest of the sentence, without the amount's size.
    """

    line, *others = re.split(r"\n(?=\s*[^\sa-z])", words, maxsplit=1)
    found = [
        word
        for word in re.findall(r"[^\W\d_]{2,}|[*\u2020\u2021]", line)
        if word.lower().rstrip("s") not in _HARMLESS_BEHIND
    ] or [match[0] for match in _BEHIND.finditer(" ".join(others))]
    if found:
        raise NotThatRule(f'"{found[0]}" behind the amount can set a condition')


def _refuse_another_area(rule: SignedRule, own: set[str], region: str) -> None:
    """Refuse a rule that isn't the one of the page's area.

    On a page of Alaska, Hawaii, Guam or the Virgin Islands a rule that names no area
    counts only if no file of the country has such a rule for the area.
    """

    area = _AREAS.get(region)
    if own & _AREA_WORDS:
        another = area not in own
    elif area is None:
        another = False
    else:
        another = _MAINLAND.search(rule.name) is not None or any(
            own <= name for name in _names_for(rule.country, area)
        )
    if another:
        raise NotThatRule(f"`{rule.name}` is a rule of another area")


def refuse_another_rule(
    rule: SignedRule,
    words: str,
    beside: set[int],
    numbers: set[int],
    day: date,
    region: str,
) -> None:
    """Refuse words that don't tell the rule from the other dollar rules of its file.

    One word of the rule's name has to stand there that isn't in every program. A
    size directly ``beside`` the amount stands for the name of the file's rule that is
    this number: 18 for the size from which the cap counts. The other ``numbers`` of
    the sentence need such a rule too, but they name none: "within 60 days".
    """

    def meaning(number: int) -> set[str]:
        if not (names := rule.named(number, day)):
            raise NotThatRule(
                f"the file of `{rule.name}` has no rule for the number {number} beside "
                "the amount"
            )
        return said_words(names)

    own = said_words(rule.name)
    _refuse_another_area(rule, own, region)
    said = said_words(words).union(*map(meaning, sorted(beside)))
    if not (own & said) - _NEVER_ALONE:
        raise NotThatRule(
            f"no word that names `{rule.name}` stands beside the amount or in its heading"
        )
    said = said.union(*map(meaning, sorted(numbers)))
    plain = _plain(words)
    for name in rule.neighbours:
        other = said_words(name)
        mine, theirs = own - other, other - own - EVERYBODY
        told = bool(mine & said) if mine else bool(theirs)
        if mine & said and not mine & said - EVERYBODY and plain & _CONDITION:
            told = False  # "Households with seniors" are not all households.
        if theirs & said or not told:
            raise NotThatRule(
                f"the words beside the amount don't tell `{rule.name}` from `{name}`; "
                "quote it with its heading"
            )
