"""The page breaks of stored manuals that cut a sentence or a list.

A manual that is stored as one row for each PDF page is cut where the paper ends.
``data/reviewed_page_breaks.jsonl`` names the breaks that somebody has read, one
entry for each page that needs the page beside it
(``docs/reviewed-page-breaks.md``). This module reads the entries. It looks at no
page and decides nothing about one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import date
from functools import cache
from pathlib import Path

REGISTRY = Path(__file__).with_name("data") / "reviewed_page_breaks.jsonl"
SIDES = {"before": -1, "after": 1}
_PAGE = re.compile(r"(?P<document>[^/\s]+/manual/\S+)/page-(?P<number>[1-9][0-9]*)")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ReviewedPageBreak:
    """``page`` gets ``neighbour``, which stands ``side`` ("before", "after") it."""

    page: str
    page_sha256: str
    neighbour: str
    neighbour_sha256: str
    side: str
    #: The words at the end of the first page and at the start of the second.
    words_before: str
    words_after: str
    reason: str
    author: str
    reviewer: str
    reviewed_at: str

    def __post_init__(self) -> None:
        values = [getattr(self, field.name) for field in fields(self)]
        if not all(isinstance(v, str) and v and v == v.strip() for v in values):
            raise ValueError("a field is empty, padded or no text")
        page, neighbour = map(_PAGE.fullmatch, (self.page, self.neighbour))
        if page is None or neighbour is None:
            raise ValueError("a path names no page of a manual")
        if page["document"] != neighbour["document"] or int(neighbour["number"]) != (
            int(page["number"]) + SIDES.get(self.side, 0)
        ):
            raise ValueError("the pages do not stand side by side as stated")
        if not all(map(_SHA256.fullmatch, (self.page_sha256, self.neighbour_sha256))):
            raise ValueError("a digest is not a SHA-256")
        if self.author.casefold() == self.reviewer.casefold():
            raise ValueError("the author cannot be the reviewer")
        date.fromisoformat(self.reviewed_at)


def read_page_breaks(text: str) -> dict[str, tuple[ReviewedPageBreak, ...]]:
    """The entries of a registry text by the page that gets a neighbour."""

    found: dict[str, tuple[ReviewedPageBreak, ...]] = {}
    for number, line in enumerate(text.split("\n"), start=1):
        if not line:
            continue
        try:
            entry = ReviewedPageBreak(**json.loads(line))
            others = found.get(entry.page, ())
            if entry.side in {other.side for other in others}:
                raise ValueError("this side of the page has an entry already")
        except (TypeError, ValueError) as error:
            raise ValueError(f"reviewed page break, line {number}: {error}") from error
        found[entry.page] = (*others, entry)
    return found


@cache
def reviewed_page_breaks() -> Mapping[str, tuple[ReviewedPageBreak, ...]]:
    return read_page_breaks(REGISTRY.read_text(encoding="utf-8"))
