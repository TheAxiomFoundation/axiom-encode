"""The numbers of a source unit that numeric recall counts, listed before generation.

In complete-source mode two checks read the numbers of the source text:
`complete-source-unit:numeric-recall/value-unnamed` and the occurrence count
("Source numeric value N appears ... but only 0 named scalar definition(s)
..."). Both are all-or-nothing for a value: they fail when no named scalar
holds the number at all. The numbers that they count are a reading of the
source: the inventory of the text minus the numbers that the reading removes
as locators (citations, list markers, page numbers and other masks).

This module calls that reading (`complete_source_numeric_recall_occurrences`,
with the inventory extractor and numeric profile that the encode eval uses)
with no candidate, and renders the result as a checklist beside the source
text, so the encoder sees which numbers are counted. The block depends on
the source only, so it is the same in the first prompt and in each retry
prompt of a unit.

The list is generation guidance. It is not a validation result, and it
changes no check, no scope and no verdict. The checks can ask for less than
the list: a number that an imported scalar or a source-backed rounding
helper already holds is not missing.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from functools import lru_cache

from . import source_completeness as sc

# Distinct values that the checklist prints. A source with more keeps the
# count of the rest; the full source remains authoritative.
_MAX_VALUES = 60
# Places of one value that a row shows.
_MAX_PLACES = 2


@dataclass(frozen=True)
class CountedValue:
    """One number that numeric recall counts, with where the source states it."""

    value: float
    count: int
    # Source spans (in the stripped source text) of its occurrences, in order.
    spans: tuple[tuple[int, int], ...]


def source_counted_values(source_text: str, citation: str) -> tuple[CountedValue, ...]:
    """The distinct numbers that numeric recall counts in a source unit.

    See `_source_counted_values`. Only a call with a citation path is kept:
    without one, the readers take the scope of their caller.
    """

    if not citation:
        return _source_counted_values.__wrapped__(source_text, citation)
    return _source_counted_values(source_text, citation)


@lru_cache(maxsize=8)
def _source_counted_values(source_text: str, citation: str) -> tuple[CountedValue, ...]:
    # Imported here: the validator pipeline imports the harness modules.
    from .validator_pipeline import (
        _numeric_profile_for_citation_path,
        extract_typed_numeric_inventory_occurrences_from_text,
    )

    if not source_text.strip():
        return ()
    extract = functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text,
        profile=_numeric_profile_for_citation_path(citation),
    )
    occurrences = sc.complete_source_numeric_recall_occurrences(
        source_text,
        corpus_citation_path=citation,
        extract_numeric_occurrences=extract,
    )
    stripped = source_text.strip()
    # An occurrence that the recall reading adds carries a position of the
    # recall text, not of the source. Show a place only when the source
    # holds the same number there.
    at_source = {
        (item.start, item.end): float(item.value) for item in extract(stripped)
    }
    grouped: dict[float, list] = {}
    for occurrence in occurrences:
        grouped.setdefault(float(occurrence.value), []).append(occurrence)
    counted = []
    # A digit run too long for a number has no finite value; it gets no row.
    for value in sorted(value for value in grouped if math.isfinite(value)):
        items = grouped[value]
        spans = tuple(
            sorted(
                {
                    (item.start, item.end)
                    for item in items
                    if at_source.get((item.start, item.end)) == value
                }
            )
        )
        counted.append(CountedValue(value, len(items), spans))
    return tuple(counted)


def format_counted_value(value: float) -> str:
    """The number with every digit that a parameter needs, and no exponent.

    The checks compare with a tolerance of one millionth, so a shortened
    print (`1.23457e+06`) would name a value that fails them.
    """

    if value.is_integer():
        return str(int(value))
    text = f"{value:.15g}"
    if "e" in text:
        text = f"{value:.15f}".rstrip("0").rstrip(".")
    return text


def _row(number: int, counted: CountedValue, source_text: str) -> str:
    times = "" if counted.count == 1 else f", {counted.count} times"
    places = "; ".join(
        "`"
        + sc._numeric_recall_excerpt(source_text, start, end).replace("`", "\\`")
        + "`"
        for start, end in counted.spans[:_MAX_PLACES]
    )
    more = (
        f"; and {len(counted.spans) - _MAX_PLACES} more"
        if len(counted.spans) > _MAX_PLACES
        else ""
    )
    # The reading counts some numbers inside a reference that the source
    # tokenizer reads whole; those have no place of their own.
    where = (
        f": {places}{more}"
        if places
        else " (inside a reference or citation of the source; place not shown)"
    )
    return f"  - N{number} value {format_counted_value(counted.value)}{times}{where}"


def format_named_value_checklist(
    source_text: str,
    corpus_citation_path: str | None,
    *,
    complete_source_unit: bool,
) -> str:
    """The checklist for the prompt, or ``""`` when no number is counted.

    It renders only in complete-source mode, where the two checks read the
    whole source unit, and only for a United States citation path (`us/...`,
    `us-xx/...`). A unit with no counted number gets the empty string, so
    its prompt does not change.
    """

    if not complete_source_unit or not corpus_citation_path:
        return ""
    # United States targets only: the effect is measured on United States
    # units, and another jurisdiction keeps its prompt until it is measured.
    if sc._US_CORPUS_CITATION_PATH.match(corpus_citation_path) is None:
        return ""
    try:
        counted = source_counted_values(source_text, corpus_citation_path)
        stripped = source_text.strip()
        rows = [
            _row(number, item, stripped)
            for number, item in enumerate(counted[:_MAX_VALUES], start=1)
        ]
    except Exception as error:  # noqa: BLE001 - guidance only, see below
        # The block is guidance. A failure of the reading or of a row here
        # must not stop the prompt: the checks read the source again on the
        # candidate.
        print(f"  named_value_checklist=skipped:{type(error).__name__}")
        return ""
    if not counted:
        return ""
    cut = len(counted) > _MAX_VALUES
    if cut:
        rows.append(
            f"  - ({len(counted) - _MAX_VALUES} more values are counted and not "
            "listed here; the full source remains authoritative.)"
        )
    rows_text = "\n".join(rows)
    outside = (
        "This list is cut. Every other amount, rate and threshold of the source\n"
        "is counted too, also when it is not shown above."
        if cut
        else "A number that is not in the list needs no parameter for this check: the\n"
        "validator read it as a locator (a citation, a section or page number, a\n"
        "list marker)."
    )
    return f"""
=== BEGIN NAMED VALUE CHECKLIST ===
The validator counts the numbers below in the source text above. It
requires each value to be the value of at least one named scalar. The count
is per value: a value that no named scalar holds fails. This is what the
count requires; the rule on distinct named scalars for one value in
different legal roles still applies.

Numbers that the validator counts ({len(counted)}):
{rows_text}

What counts as a named scalar: a rule whose version `formula:` is that
number, normally a `kind: parameter` with a name that says what the number
is in the source; or a key or a cell of an indexed parameter's `values:`.
For a table, use the indexed form of the table rule below, not one scalar
parameter for each cell. A number written only inside a longer formula, in
`module.summary`, in a test or in a proof excerpt does not count.
{outside}
Some listed numbers are labels that the reading did not remove: a footnote
mark, a heading, form, section or public-law number, a citation. Do not
write a parameter for a label; the validator then refuses the unit, and
that is the correct result. Every other listed number (an amount, a rate, a
threshold, an age, a count, a duration, a period) needs its named scalar,
with the meaning that the source sentence gives it and no other.
=== END NAMED VALUE CHECKLIST ===
"""
