"""Amounts of a signed rule that a page repeats, read at their place (#3182).

A State's letter often repeats amounts that a federal rule sets. The module then
holds a ``source_relation`` record of type ``restates`` for each such rule. Its
``verification`` may quote the places where the page prints the amounts::

    verification:
      effective: '2030-10-01'
      printed:
        - excerpt: |-
            Family grant by household size
            1 to 3 persons $411
            4 persons $426
            5 or more persons $470
          keys: [[1, 2, 3], 4, 5]

``keys`` has one item for each dollar amount, in printed order: the household
sizes that the amount is for in the rule's table, ``this`` for the amount of a
rule without a table, or ``other`` for an amount of another rule. It never has
the amount. ``columns`` are the printed headings, when one row of amounts stands
below them.

:func:`read_restated_amounts` reads each amount at its place and compares it with
the rule's version that starts on ``effective``. Only what agrees owns its number
in numeric recall, and only at that place. The rule must be one of the country, in
a file of the checkout whose manifest names its exact bytes; the signature itself
isn't verified here.

In doubt an entry is refused, and the amount needs a rule of the module:

- The page has to print ``effective`` as a start, or its corpus row has that date,
  and no later start. A rule without an end can't vouch for a later year.
- The words beside the amount and in its heading have to tell the rule from every
  other dollar rule of its file. A word that turns the meaning around ("without",
  "other") refuses, unless the rule's own name or source has it.
- The size has to be printed, and as a plain size or range.

A reviewer still reads the excerpt and the rule: words can agree by chance.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.harness.amount_changes import printed_changes
from axiom_encode.harness.non_computational import quoted
from axiom_encode.harness.restated_rules import (
    EVERYBODY,
    NotThatRule,
    SignedRule,
    SignedRuleReader,
    as_day,
    later_starts,
    prints_start,
    refuse_a_turning_word,
    refuse_another_date,
    refuse_another_rule,
    said_words,
    starting_on,
)
from axiom_encode.harness.restated_rules import signed_rule as signed_rule
from axiom_encode.harness.start_date_evidence import _ANY_DATE

CHECK_RESTATED_AMOUNT_NOT_CONFIRMED = declare_check(
    "complete-source-unit:restated-amount/not-confirmed",
    title="A quoted amount is not the amount of the rule that the record names",
    requires=(
        "Each `verification.printed` entry of a `restates` record quotes a place "
        "where the source prints amounts of the target rule: the words there tell "
        "that rule from the others of its file, the rule's version starts on "
        "`effective`, and each amount equals the rule's amount for that size."
    ),
    why=(
        "The record owns the printed amount in place of a rule of this module. A "
        "wrong column, year or size, or a rounded or multiplied amount, would "
        "hide an amount that the page sets itself."
    ),
    fix=(
        "Quote the place as it is printed, with its heading, and name the sizes "
        "and the date. If the page prints another amount, or the place can't be "
        "compared, encode the amount as a rule of this module and remove the entry."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/restated_amounts.py:read_restated_amounts",
)

#: Every dollar sign that a page can print; only "$" is read as an amount.
DOLLAR_SIGN = re.compile("[$\ufe69\uff04]")
_AMOUNT = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d|[.,]\d)")
_ANY_AMOUNT = re.compile(f"{_AMOUNT.pattern}|{DOLLAR_SIGN.pattern}")
_SCALED = re.compile(
    r"\s?(?:%|(?:[KMB]|percent|thousand|million|billion|[mb]n|mil)\b)", re.IGNORECASE
)
# "4", "1 to 3", "1 or 2", "9-17", "18+", "6 or more", "6 persons or more".
_SIZE = re.compile(
    r"(?<![\w$.,/-])(?P<low>\d{1,2})"
    r"(?:\s*(?:-|\u2013|to\b|through\b|(?P<or>or\b))\s*(?P<high>\d{1,2}))?"
    r"(?![\w%]|[.,/]\d)"
    r"(?P<open>\s*\+|\s+plus\b"
    r"|(?:\s+[a-z]+){0,2}?\s+\(?(?:or|and)\s+"
    r"(?:more|over|above|up|older|larger|greater)\b\)?)?",
    re.IGNORECASE,
)
_LIMIT_BEFORE = re.compile(
    r"(?:\b(?:more|less|fewer|greater|larger|smaller|other)\s+than|\bup\s+to|\bover"
    r"|\bunder|\babove|\bbelow|\bbeyond|\bexceed\w*|\bat\s+(?:least|most)"
    r"|\b(?:maximum|minimum)\s+of)(?:\s+age)?\s*\Z",
    re.IGNORECASE,
)
_LIMIT_BEHIND = re.compile(
    r"(?:\s+[a-z]+){0,2}?\s+\(?(?:or|and)\s+(?:fewer|less|under|below|smaller|younger)\b",
    re.IGNORECASE,
)
_FORMER = re.compile(r"\b(?:from|was|previously|formerly)\s*\(?\Z", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.;!?](?=\s)|\n[^\S\n]*\n")

#: How each finding ends.
NEEDS_A_RULE = "An amount that can't be compared needs a rule of this module."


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


# -- the place -----------------------------------------------------------------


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
        raise NotThatRule(
            f"the excerpt stands {len(found)} times on the page; quote words that "
            "stand there exactly once, as they are printed"
        )
    return found[0]


def _refuse_a_cut_row(
    source_text: str, start: int, end: int, first: int, last: int
) -> None:
    """Refuse an excerpt that leaves out an amount directly beside its own.

    ``first`` and ``last`` are the start of its first amount and the end of its
    last one. A line break or the end of a sentence may stand between the excerpt
    and another amount, but then words have to stand between the two amounts.
    """

    around = [match.span() for match in _AMOUNT.finditer(source_text)]
    pairs = []
    if before := [stop for _begin, stop in around if stop <= start]:
        pairs.append((source_text[before[-1] : first], source_text[before[-1] : start]))
    if after := [begin for begin, _stop in around if begin >= end]:
        pairs.append((source_text[last : after[0]], source_text[end : after[0]]))
    for amounts, edge in pairs:
        if not re.search(r"\w", amounts) or not re.search(r"\w|\n|\.\s", edge):
            raise NotThatRule(
                "another amount stands directly beside the excerpt; quote the "
                "whole row or table with its headings or sizes"
            )


def _sentence(source_text: str, first: int, last: int) -> str:
    """The sentence or line around amounts, as far as it isn't another amount's.

    Read on the page, not in the excerpt: a cut in front of "without" hides nothing.
    """

    around = [match.span() for match in _ANY_AMOUNT.finditer(source_text)]
    before = max((stop for _begin, stop in around if stop <= first), default=None)
    behind = min((begin for begin, _stop in around if begin >= last), default=None)
    lead, tail = source_text[before or 0 : first], source_text[last:behind]
    if before is not None and "\n" in lead:
        lead = lead.partition("\n")[2]
    if behind is not None and "\n" in tail:
        tail = tail.rpartition("\n")[0]
    lead = lead[max((m.end() for m in _SENTENCE_END.finditer(lead)), default=0) :]
    end = _SENTENCE_END.search(tail)
    return f"{lead} {tail[: end.start()] if end else tail}"


def _above(source_text: str, start: int) -> str:
    """The line above a table and what its own line has in front of the excerpt.

    Neither is read across an amount.
    """

    above, _break, own = source_text[:start].rpartition("\n")
    own = own[max((m.end() for m in _ANY_AMOUNT.finditer(own)), default=0) :]
    line = above.rstrip().rpartition("\n")[2]
    return own if DOLLAR_SIGN.search(line) else f"{line}\n{own}"


# -- the sizes -----------------------------------------------------------------


def _sizes(text: str, offset: int = 0, *, only: bool = True) -> list[_Size]:
    """The household sizes that ``text`` prints; ``only`` refuses other numbers."""

    if only and re.search(r"\d", _SIZE.sub(" ", text)):
        raise NotThatRule(
            "a number that is no household size stands between the amounts; quote "
            "only the table"
        )
    found = []
    for match in _SIZE.finditer(text):
        low, high = int(match["low"]), int(match["high"] or match["low"])
        if (
            _LIMIT_BEFORE.search(text[max(0, match.start() - 40) : match.start()])
            or _LIMIT_BEHIND.match(text, match.end())
            or (match["open"] and match["high"])
            or (match["or"] and high != low + 1)
        ):
            raise NotThatRule(
                f"the words beside the size {match['low']} change it; only a plain "
                'size, a range or "6 or more" can be compared'
            )
        span = (offset + match.start(), offset + match.end())
        found.append(_Size(low, None if match["open"] else high, span))
    return found


def _ends(sizes: Sequence[_Size]) -> set[int]:
    return {end for size in sizes for end in (size.low, size.high or size.low)}


def _rows(
    gaps: Sequence[tuple[int, str]], wanted: Sequence[frozenset[int] | None]
) -> list[tuple[_Size | None, str]]:
    """The size of each amount of a table and the words of its row.

    The sizes stand before the amounts, behind them, or in the line above all of
    them. A row of a rule without a table may have words in place of a size.
    """

    offset, lead = gaps[0]
    last = lead.rstrip().rfind("\n") + 1
    texts = [(offset + last, lead[last:]), *gaps[1:]]
    found = [_sizes(text, begin) for begin, text in texts]
    counts, amounts = [len(sizes) for sizes in found], len(gaps) - 1
    if amounts > 1 and counts == [amounts] + [0] * amounts:
        return [(size, "") for size in found[0]]
    if counts == [0] + [1] * amounts:
        return [(sizes[0], text) for sizes, (_, text) in zip(found[1:], gaps[1:])]
    rows: list[tuple[_Size | None, str]] = []
    for sizes, (_begin, text), own in zip(found, texts, wanted):
        row = text.partition("\n")[2] if rows and "\n" in text else text
        if len(sizes) > 1 or not sizes and (own or not re.search(r"[A-Za-z]{3}", row)):
            break
        rows.append((sizes[0] if sizes else None, row))
    if len(rows) < amounts or found[-1]:
        raise NotThatRule(
            "not every amount has one printed household size beside it or in the "
            "line above; quote the table with its sizes, or give `columns`"
        )
    return rows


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
    if any(match.end() == len(left.rstrip()) for match in _SIZE.finditer(left)):
        return True
    stems = [without_size(heading) for heading in columns if _SIZE.search(heading)]
    if _SIZE.search(right):
        return stems.count(without_size(right)) > 1
    words, others = left.lower().split(), right.lower().split()
    return words[-1] == others[-1] and words.count(words[-1]) == 1 == others.count(
        words[-1]
    )


def _columns(
    gaps: Sequence[tuple[int, str]], columns: object
) -> tuple[list[tuple[_Size | None, str]], str]:
    """The size and the heading of each amount below headings, and the row's label."""

    if not (
        isinstance(columns, list)
        and len(columns) > 1
        and all(isinstance(item, str) and item.strip() for item in columns)
    ):
        raise NotThatRule("`columns` must list two or more printed headings")
    if len(columns) != len(gaps) - 1:
        raise NotThatRule(
            f"`columns` needs one heading for each of the {len(gaps) - 1} amounts, "
            "and they stand in one row"
        )
    offset, header = gaps[0]
    found: list[tuple[_Size | None, str]] = []
    position = 0
    for index, heading in enumerate(columns):
        match = re.compile(rf"[\s|]*({_words(heading)})(?!\w)").match(header, position)
        if match is None or (
            index
            and not _break_is_plain(
                header[position : match.start(1)], columns[index - 1], heading, columns
            )
        ):
            raise NotThatRule(
                "`columns` must be the headings at the start of the excerpt, in "
                "printed order, and the page must show where each one begins"
            )
        sizes = _sizes(match[1], offset + match.start(1), only=False)
        if len(sizes) > 1:
            raise NotThatRule("a heading of `columns` holds two household sizes")
        found.append((sizes[0] if sizes else None, heading))
        position = match.end()
    label = header[position:]
    if re.search(r"\d", label) or any(re.search(r"\w", text) for _, text in gaps[1:]):
        raise NotThatRule("other words or numbers stand in the row below the headings")
    return found, label


# -- the comparison ------------------------------------------------------------


def _wanted(keys: object, amounts: int, table: bool) -> list[frozenset[int] | None]:
    """For each amount the sizes it is for; none for a scalar, ``None`` for other."""

    if keys is None and not table and amounts == 1:
        return [frozenset()]
    if not isinstance(keys, list) or len(keys) != amounts:
        raise NotThatRule(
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
            raise NotThatRule(
                "an item of `keys` is `other`, or "
                + ("the household sizes of the rule's table" if table else "`this`")
            )
    own = sum(item is not None for item in result)
    if own == 0 or (not table and own > 1):
        raise NotThatRule(
            "`keys` must name the rule's amount" + ("" if own == 0 else " once")
        )
    return result


def _entry_spans(
    entry: object, source_text: str, rule: SignedRule, effective: date, region: str
) -> list[tuple[int, int]]:
    if (
        not isinstance(entry, Mapping)
        or not set(entry) <= {"excerpt", "keys", "columns"}
        or not isinstance(entry.get("excerpt"), str)
        or not entry["excerpt"].strip()
    ):
        raise NotThatRule(
            "an entry has `excerpt`, and `keys` and `columns` where needed"
        )
    start, end = _place(entry["excerpt"], source_text)
    text = source_text[start:end]
    amounts = list(_AMOUNT.finditer(text))
    if (
        not amounts
        or len(amounts) != len(DOLLAR_SIGN.findall(text))
        or any(_SCALED.match(source_text, start + item.end()) for item in amounts)
    ):
        raise NotThatRule("the excerpt must print whole amounts with a dollar sign")
    first, last = start + amounts[0].start(), start + amounts[-1].end()
    _refuse_a_cut_row(source_text, start, end, first, last)
    edges = [0, *(match.end() for match in amounts)]
    stops = [*(match.start() for match in amounts), len(text)]
    gaps = [(edge, text[edge:stop]) for edge, stop in zip(edges, stops, strict=True)]
    table = rule.is_table
    wanted = _wanted(entry.get("keys"), len(amounts), table)
    lead = gaps[0][1]
    change = next(
        (
            change
            for change in printed_changes(text)
            if sorted((change.former, change.new)) == [item.span() for item in amounts]
        ),
        None,
    )
    columns = entry.get("columns")
    numbers: list[_Size] | None = None
    if columns is not None:
        rows, label = _columns(gaps, columns)
        shared = f"{_above(source_text, start)}\n{label}"
    elif not table and (len(amounts) == 1 or change):
        if change is None:
            is_former = _FORMER.search(lead) is not None
        else:
            is_former = wanted[int(change.former > change.new)] is not None
        if is_former:
            raise NotThatRule(
                "a former amount isn't compared; quote it with the new one"
            )
        shared = _sentence(source_text, first, last)
        beside = _SIZE.search(lead) if len(amounts) == 1 else None
        rows = [(None, "")] * len(amounts)
        if beside and lead[beside.end() :].isspace():
            rows = [(_sizes(lead)[0], "")]
        numbers = _sizes(_ANY_DATE.sub(" ", shared), only=False)
    else:
        rows = _rows(gaps, wanted)
        shared = f"{_above(source_text, start)}\n{lead}"
        refuse_a_turning_word(rule, "\n".join(gap for _, gap in gaps), region)

    amount = starting_on(rule.rule, effective)
    spans: list[tuple[int, int]] = []
    for index, (match, own) in enumerate(zip(amounts, wanted, strict=True)):
        if own is None:
            continue
        size, words = rows[index]
        words = f"{shared}\n{words}"
        refuse_another_date(words, effective)
        refuse_a_turning_word(rule, words, region)
        printed = Decimal(match[1].replace(",", ""))
        if isinstance(amount, dict):
            if size is None:
                raise NotThatRule(f"no household size is printed for {match[0]}")
            if not size.names(own, amount) or not own <= set(amount):
                raise NotThatRule(
                    f"the sizes {sorted(own)} aren't those printed for {match[0]}"
                )
            refuse_another_rule(rule, words, set(), effective, region)
            there = [amount[key] for key in sorted(own)]
        else:
            beside = [size] if size else []
            refuse_another_rule(
                rule,
                words,
                _ends(beside if numbers is None else numbers),
                effective,
                region,
            )
            there = [amount]
        if columns is not None:
            others = said_words(" ".join(columns[:index] + columns[index + 1 :]))
            if (others - said_words(columns[index])) & said_words(
                rule.name
            ) - EVERYBODY:
                raise NotThatRule(
                    f"the heading {quoted(columns[index])} isn't the one of `{rule.name}`"
                )
        if any(value != printed for value in there):
            raise NotThatRule(
                f"the page prints {match[0]} there, and `{rule.name}` has "
                f"{', '.join(map(str, there))} from {effective}. A rounded, multiplied "
                "or other amount is the page's own"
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
            return f"{quoted(record.get('name'))} quotes no amount of the page"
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
    is reported. ``corpus_date`` is the date of the unit's corpus row, which counts
    as a start that the page prints.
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
    region = corpus_citation_path.partition("/")[0]
    country = region.partition("-")[0]
    spans: list[tuple[int, int]] = []
    issues: list[str] = []
    for record in records:
        verification = record["verification"]
        relation = record.get("source_relation")
        relation = relation if isinstance(relation, Mapping) else {}
        target = str(relation.get("target") or "").strip()
        effective = as_day(verification.get("effective"))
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
        elif effective is None or starting_on(found.rule, effective) is None:
            problems.append(
                "`effective` must be the day on which a version of the rule with a "
                "plain amount or table starts"
            )
        elif effective != corpus_date and not prints_start(source_text, effective):
            problems.append(
                f"the page doesn't print `effective`, {effective}, as a start"
                + (f"; its corpus row has {corpus_date}" if corpus_date else "")
            )
        elif later := [
            day
            for day in (corpus_date, *later_starts(source_text, effective))
            if day and day > effective
        ]:
            problems.append(
                f"the page has a later start, {later[0]}, so the version of "
                f"{effective} can't vouch for its amounts"
            )
        elif not isinstance(entries, list) or not entries:
            problems.append("`printed` must be a list of entries")
        else:
            for number, entry in enumerate(entries, start=1):
                try:
                    spans.extend(
                        _entry_spans(entry, source_text, found, effective, region)
                    )
                except NotThatRule as refusal:
                    problems.append(f"entry {number}: {refusal}")
        name = str(record.get("name") or "a record")
        issues.extend(
            ValidationIssue(
                "[complete-source-unit:restated-amount] "
                f"{quoted(name)} points to {quoted(target)}, but {problem}. "
                f"{NEEDS_A_RULE}",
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
            Family grant by household size
            1 to 3 persons $411
            4 persons $426
            5 or more persons $470
          keys: [[1, 2, 3], 4, 5]
  ```
- The target is the parameter or the table that holds the amount, not a rule that is
  computed from it.
- `effective` is the day on which the rule's version starts. The page has to print it
  as a start, and no later start.
- Give `printed` one entry for each place where the page prints amounts of the rule.
  `excerpt` quotes the place exactly as printed: every amount of the row or table,
  the sizes beside them, and the heading or the words that say which amounts they are.
- `keys` has one item for each dollar amount of the excerpt, in printed order: the
  household sizes of the rule's table, `this` for the amount of a rule without a
  table, or `other` for an amount of another rule. Never write the amount itself. An
  excerpt with the one amount of a rule without a table needs no `keys`. For "the
  grant increased from $400 to $411" the new rule has `keys: [other, this]`.
- When one row of amounts stands below headings, start the excerpt with the headings
  and list them: `columns: [Grant for a family, Grant for a single person]`.
- Validation compares each amount with the rule, exactly, and the words beside it with
  the names of the rules in that file. Encode the amount as a rule of this module when
  the page prints another amount, also a rounded or multiplied one or one of an earlier
  year, when it adds a condition such as "without" or "except", or when validation
  can't compare the place.
- These records do not replace the page's own rules. A module that holds only such
  records lands only if it covers the whole page or letter, every amount that the page
  prints is quoted in one of them, and the page states no duty, condition or exception.
"""
