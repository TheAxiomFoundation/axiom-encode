"""Amounts of a signed rule that a page repeats, read at their place (#3182).

A State's letter often repeats amounts that a federal rule sets. The module then
holds a ``source_relation`` record of type ``restates`` for each such rule. Its
``verification`` may quote the places where the page prints the amounts::

    verification:
      effective: '2030-10-01'
      printed:
        - excerpt: |-
            1 to 3 persons $411
            4 persons $426
            5 or more persons $470
          keys: [[1, 2, 3], 4, 5]

``keys`` has one item for each dollar amount, in printed order: the household
sizes that the amount is for in the rule's table, ``this`` for the amount of a
rule without a table, or ``other`` for an amount of another rule. It never has
the amount. ``columns`` are the printed headings, when the sizes or the meaning
stand above the amounts.

:func:`read_restated_amounts` reads the amount at each place and compares it with
the rule's version of that date. Only what agrees owns its number in numeric
recall, and only at that place: an equal number elsewhere on the page stays
without an owner. Nothing is rounded or multiplied. The rule must be one of the
country, in a file of the checkout whose manifest names its exact bytes; the
signature itself isn't verified here.

What it doesn't decide is whether the page means that rule. The record names the
rule, and a reviewer reads both.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.program_checklist.rulespec import _manifest_binding, manifest_path

CHECK_RESTATED_AMOUNT_NOT_CONFIRMED = declare_check(
    "complete-source-unit:restated-amount/not-confirmed",
    title="A quoted amount is not the amount of the rule that the record names",
    requires=(
        "Each `verification.printed` entry of a `restates` record quotes a place "
        "where the source prints amounts of the target rule, and each amount "
        "there equals the rule's amount for that size and date."
    ),
    why=(
        "The record owns the printed amount in place of a rule of this module. A "
        "wrong column, year or size, or a rounded or multiplied amount, would "
        "hide an amount that the page sets itself."
    ),
    fix=(
        "Quote the place as it is printed and name the sizes and the date. If "
        "the page prints another amount than the rule, encode it as a rule of "
        "this module and remove the entry."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/restated_amounts.py:read_restated_amounts",
)

_AMOUNT = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d|[.,]\d)")
_SCALED = re.compile(r"\s?(?:%|(?:percent|thousand|million|billion)\b)", re.IGNORECASE)
# "4", "1 to 3", "9-17", "18+", "6 or more".
_SIZE = re.compile(
    r"(?<![\w$.,/-])(?P<low>\d{1,2})"
    r"(?:\s*(?:-|\u2013|to\b|through\b)\s*(?P<high>\d{1,2})"
    r"|\s*(?P<open>\+|(?:or|and)\s+(?:more|over|above|larger)\b))?"
    r"(?![\w%]|[.,/]\d)",
    re.IGNORECASE,
)
_MONTHS = (
    "january february march april may june july august september october november "
    "december"
).split()
_DATE = (
    rf"(?:(?P<name>{'|'.join(_MONTHS)})\s+(?P<day>\d{{1,2}}),?\s+(?P<year>\d{{4}})"
    r"|(?P<m>\d{1,2})/(?P<d>\d{1,2})/(?P<y>\d{4}))(?!\d)"
)
_START_DATE = re.compile(
    r"(?<!\bnot\s)(?<!\blonger\s)"
    r"(?P<lead>\b(?:effective|beginning|begins|starting|starts|commencing|period"
    r"|from)(?:\s+(?:date|on|as\s+of|with|of))*\s*:?\s*)?"
    rf"(?<![\w/]){_DATE}"
    rf"(?P<tail>,?\s*(?:through|thru|to|until|-|\u2013|\u2014)\s*"
    rf"(?:{'|'.join(_MONTHS)}|\d{{1,2}}/))?",
    re.IGNORECASE,
)
_CHANGE = re.compile(
    r"\b(?:increas|decreas|ris|rose|rais|lower|reduc|chang|adjust|go(?:es)?\s+up)\w*"
    r"\b.*\bfrom\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
_CHANGE_TO = re.compile(r"[^.;$\d]{0,60}\bto\s*\Z", re.IGNORECASE)
_FORMER = re.compile(r"\b(?:from|was|previously|formerly)\s*\(?\Z", re.IGNORECASE)
_NO_MEANING = frozenset({"the", "and", "for", "with", "per"})


class _Refused(ValueError):
    """Why an entry is refused, for the finding."""


@dataclass(frozen=True)
class SignedRule:
    """A dollar parameter of a file whose manifest names its exact bytes."""

    name: str
    rule: Mapping[str, Any]
    module_rules: tuple[Mapping[str, Any], ...]

    @property
    def is_table(self) -> bool:
        return any("values" in version for version in self.rule["versions"])

    def on(self, day: date) -> dict[int, Decimal] | Decimal | None:
        return _in_force(self.rule, day)

    def file_holds(self, number: int, day: date) -> bool:
        """Whether a rule without a table of the same file is this number."""

        return any(_in_force(rule, day) == number for rule in self.module_rules)


SignedRuleReader = Callable[[str], SignedRule | str]


@dataclass(frozen=True)
class RestatedAmounts:
    spans: tuple[tuple[int, int], ...] = ()
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Size:
    low: int
    high: int | None  # None: "18+", "6 or more"
    span: tuple[int, int]

    def names(self, sizes: frozenset[int], table: Mapping[int, Decimal]) -> bool:
        if self.high is None:
            return sizes == {self.low} and self.low == max(table)
        return sizes == set(range(self.low, self.high + 1))


def _day(value: object) -> date | None:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _number(value: object) -> Decimal | None:
    text = "" if isinstance(value, bool) else str(value).strip()
    return Decimal(text) if re.fullmatch(r"\d+(?:\.\d+)?", text) else None


def _in_force(
    rule: Mapping[str, Any], day: date
) -> dict[int, Decimal] | Decimal | None:
    """The literal amount or table of the version in force, else ``None``."""

    started = [
        (start, version)
        for version in rule.get("versions") or ()
        if (start := _day(version.get("effective_from"))) is not None and start <= day
    ]
    if not started:
        return None
    version = max(started, key=lambda item: item[0])[1]
    if (end := version.get("effective_to")) is not None:
        last = _day(end)
        if last is None or last < day:
            return None
    values = version.get("values")
    if not isinstance(values, Mapping):
        return _number(version.get("formula"))
    table = {str(key): _number(value) for key, value in values.items()}
    if not table or None in table.values() or not all(key.isdecimal() for key in table):
        return None
    return {int(key): value for key, value in table.items() if value is not None}


def _is_printed(
    printed: Decimal,
    sizes: frozenset[int],
    value: dict[int, Decimal] | Decimal | None,
) -> bool:
    if isinstance(value, dict):
        return bool(sizes) and all(value.get(size) == printed for size in sizes)
    return value == printed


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
        return "it isn't a parameter in US dollars"
    return SignedRule(name, named[0], rules)


def start_dates(text: str) -> frozenset[date]:
    """The dates that ``text`` prints as a start or as the first day of a period."""

    found = set()
    for match in _START_DATE.finditer(text):
        if not match["lead"] and not match["tail"]:
            continue
        if match["name"]:
            month = _MONTHS.index(match["name"].lower()) + 1
            day, year = int(match["day"]), int(match["year"])
        else:
            month, day, year = int(match["m"]), int(match["d"]), int(match["y"])
        try:
            found.add(date(year, month, day))
        except ValueError:
            continue
    return frozenset(found)


def _words(text: str) -> str:
    return r"\s+".join(re.escape(word) for word in text.split())


def _place(excerpt: str, source_text: str) -> tuple[int, int]:
    found = [
        match.span()
        for match in re.finditer(
            rf"(?<![\w$])(?<!\d[.,]){_words(excerpt)}(?!\w|[.,]\d)", source_text
        )
    ]
    if len(found) != 1:
        raise _Refused(
            f"the excerpt stands {len(found)} times on the page; quote words that "
            "stand there exactly once, as they are printed"
        )
    return found[0]


def _refuse_a_cut_row(
    source_text: str, start: int, end: int, first: int, last: int
) -> None:
    """Refuse an excerpt that leaves out an amount directly beside its own.

    ``first`` and ``last`` are the start of its first amount and the end of its
    last one. A line break may stand between the excerpt and another amount, but
    then words have to stand between the two amounts.
    """

    around = [match.span() for match in _AMOUNT.finditer(source_text)]
    pairs = []
    if before := [stop for _begin, stop in around if stop <= start]:
        pairs.append((source_text[before[-1] : first], source_text[before[-1] : start]))
    if after := [begin for begin, _stop in around if begin >= end]:
        pairs.append((source_text[last : after[0]], source_text[end : after[0]]))
    for amounts, edge in pairs:
        if not re.search(r"\w", amounts) or not re.search(r"\w|\n", edge):
            raise _Refused(
                "another amount stands directly beside the excerpt; quote the "
                "whole row or table with its headings or sizes"
            )


def _sizes(text: str, offset: int, *, only: bool = True) -> list[_Size]:
    """The household sizes that ``text`` prints; ``only`` refuses other numbers."""

    if only and re.search(r"\d", _SIZE.sub(" ", text)):
        raise _Refused(
            "a number that is no household size stands between the amounts; quote "
            "only the table"
        )
    return [
        _Size(
            int(match["low"]),
            None if match["open"] else int(match["high"] or match["low"]),
            (offset + match.start(), offset + match.end()),
        )
        for match in _SIZE.finditer(text)
    ]


def _printed_sizes(gaps: Sequence[tuple[int, str]]) -> list[_Size]:
    """One size for each amount: before it, behind it, or in one line above all."""

    found = [_sizes(text, offset) for offset, text in gaps]
    amounts = len(gaps) - 1
    counts = [len(sizes) for sizes in found]
    if counts in (
        [1] * amounts + [0],
        [0] + [1] * amounts,
        [amounts] + [0] * amounts,
    ):
        return [size for sizes in found for size in sizes]
    raise _Refused(
        "not every amount has one printed household size beside it or in the line "
        "above; quote the table with its sizes, or give `columns`"
    )


def _heading_words(heading: str) -> set[str]:
    return {
        word.rstrip("s")
        for word in re.findall(r"[a-z]{3,}", heading.lower())
        if word not in _NO_MEANING
    }


def _break_is_plain(printed: str, left: str, right: str, columns: list[str]) -> bool:
    """Whether the page shows that ``right`` begins a new heading.

    A printed break does, and so does a household size that ends ``left``.
    Otherwise the headings must repeat: both end with the same word, or
    ``right`` is a size with the words that stand before another size.
    """

    def without_size(heading: str) -> str:
        return " ".join(_SIZE.sub(" ", heading).lower().split())

    if re.search(r"[\n\t|]| {2}", printed):
        return True
    if any(size.span[1] == len(left.rstrip()) for size in _sizes(left, 0, only=False)):
        return True
    stems = [without_size(heading) for heading in columns if _SIZE.search(heading)]
    if _SIZE.search(right):
        return stems.count(without_size(right)) > 1
    words, others = left.lower().split(), right.lower().split()
    return words[-1] == others[-1] and words.count(words[-1]) == 1 == others.count(
        words[-1]
    )


def _column_sizes(
    gaps: Sequence[tuple[int, str]],
    columns: object,
    wanted: Sequence[frozenset[int] | None],
    rule: SignedRule,
) -> list[_Size | None]:
    """The size of each amount below printed headings, from its column or row."""

    if not (
        isinstance(columns, list)
        and len(columns) > 1
        and all(isinstance(item, str) and item.strip() for item in columns)
    ):
        raise _Refused("`columns` must list two or more printed headings")
    count, amounts, header = len(columns), len(gaps) - 1, gaps[0][1]
    if amounts % count:
        raise _Refused(f"{amounts} amounts don't fill rows of {count} columns")
    ends, sizes, position = 0, [], 0
    for index, heading in enumerate(columns):
        match = re.compile(rf"[\s|]*({_words(heading)})(?!\w)").match(header, position)
        if match is None or (
            index
            and not _break_is_plain(
                header[position : match.start(1)], columns[index - 1], heading, columns
            )
        ):
            raise _Refused(
                "`columns` must be the headings at the start of the excerpt, in "
                "printed order, and the page must show where each one begins"
            )
        own = _sizes(match[1], match.start(1), only=False)
        if len(own) > 1:
            raise _Refused("a heading of `columns` holds two household sizes")
        sizes.append(own[0] if own else None)
        position = ends = match.end()
    result: list[_Size | None] = []
    rows = amounts // count
    for row in range(rows):
        offset, lead = (ends, header[ends:]) if not row else gaps[row * count]
        inside = [text for _offset, text in gaps[row * count + 1 : (row + 1) * count]]
        own = _sizes(lead, offset)
        if (
            len(own) > 1
            or any(re.search(r"\d", text) for text in inside)
            or rows > 1
            and (
                not re.search(r"\w", lead)
                or any(re.search(r"\w", text) for text in inside)
            )
        ):
            raise _Refused("the rows of the table can't be told apart")
        for size in sizes:
            if own and size:
                raise _Refused("an amount has a household size in its row and column")
            result.append(own[0] if own else size)
    _sizes(gaps[-1][1], gaps[-1][0])
    name = _heading_words(rule.name.replace("_", " "))
    for index, sizes_wanted in enumerate(wanted):
        column = index % count
        if sizes_wanted is None or sizes[column] is not None:
            continue
        mine = _heading_words(columns[column])
        others = {
            word
            for place, heading in enumerate(columns)
            if place != column
            for word in _heading_words(heading)
        }
        if (others - mine) & name or (mine - others and not (mine - others) & name):
            raise _Refused(
                f"the heading `{columns[column]}` isn't the one of `{rule.name}`"
            )
    return result


def _wanted(keys: object, amounts: int, table: bool) -> list[frozenset[int] | None]:
    """For each amount the sizes it is for; none for a scalar, ``None`` for other."""

    if keys is None and not table and amounts == 1:
        return [frozenset()]
    if not isinstance(keys, list) or len(keys) != amounts:
        raise _Refused(
            f"the excerpt prints {amounts} amounts; `keys` needs one item for each, "
            "in printed order"
        )
    result: list[frozenset[int] | None] = []
    for item in keys:
        sizes = item if isinstance(item, list) else [item]
        if item == "other":
            result.append(None)
        elif not table and item == "this":
            result.append(frozenset())
        elif table and sizes and all(type(size) is int for size in sizes):
            result.append(frozenset(sizes))
        else:
            raise _Refused(
                "an item of `keys` is `other`, or "
                + ("the household sizes of the rule's table" if table else "`this`")
            )
    own = sum(item is not None for item in result)
    if own == 0 or (not table and own > 1):
        raise _Refused(
            "`keys` must name the rule's amount" + ("" if own == 0 else " once")
        )
    return result


def _entry_spans(
    entry: object,
    source_text: str,
    rule: SignedRule,
    effective: date,
    starts: frozenset[date],
) -> list[tuple[int, int]]:
    if (
        not isinstance(entry, Mapping)
        or not set(entry) <= {"excerpt", "keys", "columns"}
        or not isinstance(entry.get("excerpt"), str)
        or not entry["excerpt"].strip()
    ):
        raise _Refused("an entry has `excerpt`, and `keys` and `columns` where needed")
    start, end = _place(entry["excerpt"], source_text)
    text = source_text[start:end]
    amounts = list(_AMOUNT.finditer(text))
    if (
        not amounts
        or len(amounts) != text.count("$")
        or any(_SCALED.match(text, match.end()) for match in amounts)
    ):
        raise _Refused("the excerpt must print whole amounts with a dollar sign")
    _refuse_a_cut_row(
        source_text, start, end, start + amounts[0].start(), start + amounts[-1].end()
    )
    edges = [0, *(match.end() for match in amounts)]
    stops = [*(match.start() for match in amounts), len(text)]
    gaps = [(edge, text[edge:stop]) for edge, stop in zip(edges, stops, strict=True)]
    table = rule.is_table
    wanted = _wanted(entry.get("keys"), len(amounts), table)
    former = False
    texts = [gap for _offset, gap in gaps]
    sizes: list[_Size | None]
    if entry.get("columns") is not None:
        sizes = _column_sizes(gaps, entry["columns"], wanted, rule)
    elif table:
        sizes = list(_printed_sizes(gaps))
    elif len(amounts) == 1:
        if _FORMER.search(gaps[0][1]):
            raise _Refused("quote the former and the new amount together")
        beside = _sizes(gaps[0][1], 0, only=False)[-1:]
        sizes = [
            size if gaps[0][1][size.span[1] :].isspace() else None for size in beside
        ] or [None]
        if not sizes[0] and not re.search(r"[A-Za-z]{2}", "".join(texts)):
            raise _Refused("quote the words that say what the amount is")
    elif (
        len(amounts) == 2
        and _CHANGE.search(gaps[0][1])
        and _CHANGE_TO.fullmatch(gaps[1][1])
    ):
        former, sizes = wanted[0] is not None, [None, None]
    else:
        sizes = list(_printed_sizes(gaps))

    spans: list[tuple[int, int]] = []
    for match, size, own in zip(amounts, sizes, wanted, strict=True):
        if own is None:
            continue
        day = effective - timedelta(days=1) if former else effective
        printed = Decimal(match[1].replace(",", ""))
        amount = rule.on(day)
        if amount is None:
            raise _Refused(f"`{rule.name}` has no amount in force on {day}")
        if table:
            if size is None or not isinstance(amount, dict):
                raise _Refused(f"no household size is printed for {match[0]}")
            if not size.names(own, amount) or not own <= set(amount):
                raise _Refused(
                    f"the sizes {sorted(own)} aren't those printed for {match[0]}"
                )
        elif size is not None and not all(
            rule.file_holds(number, day) for number in {size.low, size.high or size.low}
        ):
            # A single amount has its own words; otherwise the size names it.
            if len(amounts) > 1 or not re.search(r"[A-Za-z]{2}", "".join(texts)):
                raise _Refused(
                    f"the file of `{rule.name}` has no rule for the household size "
                    f"printed for {match[0]}"
                )
            size = None

        if not _is_printed(printed, own, amount):
            there = (
                ", ".join(str(amount[key]) for key in sorted(own))
                if isinstance(amount, dict)
                else amount
            )
            raise _Refused(
                f"the page prints {match[0]} there, and `{rule.name}` has {there} on "
                f"{day}. A rounded, multiplied or other amount is the page's own and "
                "needs a rule of this module"
            )
        if not former and effective not in start_dates(text):
            for later in sorted(starts):
                if later > effective and not _is_printed(printed, own, rule.on(later)):
                    raise _Refused(
                        f"the page prints a later start, {later}, for which "
                        f"`{rule.name}` has another amount or none; quote the place "
                        f"with the date {effective}"
                    )
        spans.append((start + match.start(), start + match.end()))
        if size is not None:
            spans.append((start + size.span[0], start + size.span[1]))
    return spans


def quoted_amounts_gap(rulespec: str | bytes) -> str | None:
    """Why the records of a module of pointers quote no amounts, else ``None``.

    Reads the module alone. Each ``restates`` record has to quote a place, and
    there has to be one.
    """

    records = [
        record
        for record in yaml.safe_load(rulespec)["rules"]
        if str(record["source_relation"].get("type") or "").strip().lower()
        == "restates"
    ]
    for record in records:
        verification = record.get("verification")
        if not isinstance(verification, Mapping) or not verification.get("printed"):
            return f"`{record.get('name')}` quotes no amount of the page"
    return None if records else "it quotes no amount of the page"


def read_restated_amounts(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
    read_rule: SignedRuleReader | None,
    corpus_date: date | None = None,
) -> RestatedAmounts:
    """The places in ``source_text`` whose amounts are those of a signed rule.

    ``read_rule`` finds the target; without it no place is credited and nothing
    is reported. ``corpus_date`` is the date of the unit's corpus row: with the
    dates that the page prints as a start, it is what ``effective`` may be.
    """

    records = [
        record
        for record in payload.get("rules") or ()
        if str(record.get("kind") or "").strip().lower() == "source_relation"
        and isinstance(record.get("verification"), Mapping)
        and "printed" in record["verification"]
    ]
    if read_rule is None or not records:
        return RestatedAmounts()
    country = corpus_citation_path.partition("/")[0].partition("-")[0]
    starts = start_dates(source_text)
    spans: list[tuple[int, int]] = []
    issues: list[str] = []
    for record in records:
        verification = record["verification"]
        relation = record.get("source_relation")
        relation = relation if isinstance(relation, Mapping) else {}
        target = str(relation.get("target") or "").strip()
        effective = _day(verification.get("effective"))
        entries = verification["printed"]
        problems: list[str] = []
        found: SignedRule | str = ""
        if str(relation.get("type") or "").strip().lower() != "restates":
            problems.append("only a record of type `restates` can quote amounts")
        elif target.partition(":")[0] != country or "#" not in target:
            problems.append(
                f"the target must be a rule of the country, `{country}:<path>#<rule>`"
            )
        elif isinstance(found := read_rule(target), str):
            problems.append(f"the rule can't be compared: {found}")
        elif effective is None or not (effective in starts or effective == corpus_date):
            problems.append(
                "`effective` must be a date that the page prints as a start"
                + (f", or {corpus_date}" if corpus_date else "")
            )
        elif not isinstance(entries, list) or not entries:
            problems.append("`printed` must be a list of entries")
        else:
            for number, entry in enumerate(entries, start=1):
                try:
                    spans.extend(
                        _entry_spans(entry, source_text, found, effective, starts)
                    )
                except _Refused as refusal:
                    problems.append(f"entry {number}: {refusal}")
        name = str(record.get("name") or "a record")
        issues.extend(
            ValidationIssue(
                "[complete-source-unit:restated-amount] "
                f"`{name}` points to `{target}`, but {problem}.",
                check=CHECK_RESTATED_AMOUNT_NOT_CONFIRMED,
                subject=IssueSubject(citation=corpus_citation_path, rule=name),
            )
            for problem in problems
        )
    return RestatedAmounts(tuple(sorted(set(spans))), tuple(issues))


def restated_amounts_guidance(
    source_text: str, corpus_citation_path: str | None
) -> str:
    """The instructions for a State's page that prints dollar amounts, else ``""``."""

    jurisdiction = (corpus_citation_path or "").partition("/")[0]
    if "-" not in jurisdiction or not _AMOUNT.search(source_text):
        return ""
    return _GUIDANCE.replace("COUNTRY", jurisdiction.partition("-")[0])


_GUIDANCE = """
Amounts that this page repeats from a rule of the country:
- When the page prints a dollar amount that a rule of a copied `COUNTRY:` context
  file sets for the same date, it may only repeat it. Add one record like this for
  that rule, and do not define the amount again. The example is made up:
  ```yaml
  - name: restates_family_grant
    kind: source_relation
    source: Example letter 30-12, table "Family grant"
    source_relation:
      type: restates
      target: COUNTRY:policies/example-agency/2031-amounts#family_grant_table
    verification:
      effective: '2030-10-01'
      printed:
        - excerpt: |-
            1 to 3 persons $411
            4 persons $426
            5 or more persons $470
          keys: [[1, 2, 3], 4, 5]
  ```
- `effective` is the start date that the page prints for these amounts.
- Give `printed` one entry for each place where the page prints amounts of the
  rule. `excerpt` quotes the place exactly as printed, with every amount of the
  row or table and the words or sizes beside them.
- `keys` has one item for each dollar amount of the excerpt, in printed order: the
  household sizes of the rule's table, `this` for the amount of a rule without a
  table, or `other` for an amount of another rule. Never write the amount itself. An
  excerpt with the one amount of a rule without a table needs no `keys`. For "the
  grant increased from $400 to $411" the new rule has `keys: [other, this]`.
- When headings above the amounts say what they are, start the excerpt with the
  headings and list them: `columns: [Grant for a family, Grant for a single person]`.
- Validation compares each amount with the rule of that date, exactly. If the page
  prints another amount, also a rounded or a multiplied one, it is the page's own:
  encode it as a rule. A condition that the page adds needs its own rule too.
- These records do not replace the page's own rules. A module that holds only such
  records lands only if it covers the whole page or letter and every amount that
  the page prints is quoted in one of them.
"""
