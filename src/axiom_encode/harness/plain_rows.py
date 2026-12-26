"""Two printed table rows whose slash or plus is part of a label.

``Heating/Cooling SUA Nonheating SUA Phone SUA $945 $575 $66`` names utility
allowances and prints one amount for each. ``1-3 Members $217 4 Members $229 5
Members $268 6+ Members $308`` is a table by size with one amount in each row, and
its last row holds for every larger size too. Neither states a computation.

A row counts only where the unit prints nothing beside it but the closed words of
the page forms below. Next to any other text the slash and the plus stay operators:
they are often the only sign of a computation that a sentence states in words.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, NamedTuple

_US_MANUAL_OR_GUIDANCE = re.compile(r"/?us(?:-[a-z]{2})?/(?:manual|guidance)/")
_AMOUNT = r"\$\d+(?:,\d{3})*(?:\.\d\d)?"


def _words(text: str) -> str:
    """The pattern of a printed text, however its lines break."""

    return r"\s+".join(map(re.escape, text.split()))


# Massachusetts' chart of utility allowances.
_ALLOWANCE_PAGE = re.compile(
    r"(?:Effective\s+\d\d/\d\d/\d{4}\s+)?"
    rf"(?:{_words('The Standard Utility Allowances (SUA) as referenced at')}"
    r"\s+\d+\s+CMR\s+\d+\.\d+\.\s+)?"
    r"(?P<label>Heating/Cooling\s+SUA)(?P<names>(?:\s+(?:Nonheating|Phone)\s+SUA)*)"
    rf"(?P<amounts>(?:\s+{_AMOUNT})+)"
    rf"(?:\s+{_words('The SUAs listed above do not apply to Bay State CAP households.')}"
    rf"(?:\s+{_words('The Bay State CAP SUA may be found on this site under Bay State')}"
    rf"\s+{_words('CAP Standard Utility Allowance or at')}\s+\d+\s+CMR\s+\d+\.\d+\.)?)?"
)
_SIZE_ROW = re.compile(
    r"(?P<low>[1-9]\d?)(?:[-–](?P<high>[1-9]\d?)|(?P<open>\+))?"
    r"\s+(?P<unit>(?:Member|Person)s?)"
    rf":?\s+(?P<paren>\()?(?P<amount>{_AMOUNT})(?(paren)\))(?:\s+|\Z)"
)
# A table by size alone, or under the words of Illinois' manual.
_SIZE_TABLE_HEADING = re.compile(
    r"(?:PM\s+\d\d-\d\d-\d\d\s+)?"
    rf"{_words('The standard deduction is determined by the number of active')}"
    rf"\s+{_words('people in the SNAP household as follows:')}"
    rf"\s+{_words('Number in SNAP Unit Amount of Standard Deduction')}\s+"
)


class PlainRow(NamedTuple):
    """The label with the slash or plus; a table by size also gives its amounts."""

    label: str
    # The first size of the open last row, and the amount of each row in order.
    size: int = 0
    amounts: tuple[float, ...] = ()

    def sign_spans(self, text: str) -> list[tuple[int, int]]:
        """Spans of the slash or plus of the label in the unit or a part of it."""

        sign = re.search(r"[/+]", self.label).start()
        return [
            (label.start() + sign, label.start() + sign + 1)
            for label in re.finditer(rf"(?<!\S){_words(self.label)}\b", text)
        ]


def find_plain_row(corpus_citation_path: str, unit_text: str) -> PlainRow | None:
    """The plain row of a US manual or guidance unit, or None."""

    if _US_MANUAL_OR_GUIDANCE.match(corpus_citation_path) is None:
        return None
    unit_text = unit_text.strip()
    page = _ALLOWANCE_PAGE.fullmatch(unit_text)
    if page is None:
        return _size_table(unit_text)
    if page["amounts"].count("$") != page["names"].count("SUA") + 1:
        return None
    return PlainRow(page["label"])


def _size_table(unit_text: str) -> PlainRow | None:
    """A table by size, from 1 without a gap to one open row at its end."""

    heading = _SIZE_TABLE_HEADING.match(unit_text)
    table = unit_text[heading.end() if heading else 0 :]
    rows = list(_SIZE_ROW.finditer(table))
    sizes = [int(row["high"] or row["low"]) for row in rows]
    if (
        "".join(row[0] for row in rows) != table
        or [bool(row["open"]) for row in rows] != [False] * (len(rows) - 1) + [True]
        or [int(row["low"]) for row in rows] != [1, *(size + 1 for size in sizes[:-1])]
        or any(int(row["low"]) >= int(row["high"]) for row in rows if row["high"])
    ):
        return None
    return PlainRow(
        f"{rows[-1]['low']}+ {rows[-1]['unit']}",
        size=int(rows[-1]["low"]),
        amounts=tuple(float(row["amount"][1:].replace(",", "")) for row in rows),
    )


def open_row_is_shown(
    row: PlainRow,
    cases_by_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    names_read: Callable[[str], Collection[str]],
) -> bool:
    """Whether the cases go above the open row, for each output of this table.

    An output belongs to the table if a case gives it one of the printed amounts. It
    must then assert the last amount at the label's size and at a larger one, through
    a count that its own rule reads. A count that meets the last amount only at the
    label's size stops there, whatever another count of the same rule does.
    """

    amount = row.amounts[-1]
    shown = False
    for name, cases in cases_by_rule.items():
        asserted = [(case, _number(case.get("output"), name)) for case in cases]
        if not any(value in row.amounts for _case, value in asserted):
            continue
        last_row = [case.get("input") for case, value in asserted if value == amount]
        counts = [
            {_number(given, read) for given in last_row} - {None}
            for read in names_read(name)
        ]
        above = [max(sizes) >= row.size + 1 for sizes in counts if row.size in sizes]
        if not above or not all(above):
            return False
        shown = True
    return shown


def _number(values: object, name: str) -> float | None:
    """The number that a case holds under a name, if exactly one key has it."""

    found = [
        value
        for key, value in (values.items() if isinstance(values, Mapping) else ())
        if str(key).rsplit("#", 1)[-1].removeprefix("input.") == name
    ]
    return found[0] if len(found) == 1 and type(found[0]) in (int, float) else None
