"""Reviewed context pages: another page of the release that limits a unit.

``limiting_text`` selects other text by position and by printed references. A
limit can also stand on a page that no such rule finds, for example in another
part of the manual. An entry names that page for one unit. The encoder and every
review of the unit then get the page's row, whole, beside the other text that can
limit the unit (``surrounding_context``), under the same instructions.

An entry holds no source text. It binds the text of the unit and the text of the
page by digest, and it names the words of the limit by their place on the page.
The text itself comes from the signed release of the run. An entry adds text and
settles no demand of any check.

A changed text stops the unit. Without the page the module could lose the limit
in silence, and a changed page may no longer state it. The pre-encode gate records
that stop, so a queue goes on with the next unit. A list that cannot be read stops
every unit, because nobody can tell which units it names: that is an error of the
installation, and no gate records it as a stop of one unit.
"""

import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path

from ..corpus_resolver import (
    InvalidCorpusCitationError,
    require_canonical_corpus_citation_path,
)
from . import reviewed_alternative_lists as registry
from . import reviewed_readings as readings

FIELDS = set(
    "citation_path source_text_sha256 page_citation_path page_text_sha256 "
    "physical_start length reason author reviewer reviewed_at "
    "review_evidence".split()
)
#: The most characters of reviewed pages for one unit. It keeps a whole chapter out.
PAGE_TEXT_LIMIT = 20_000


class ReviewedContextPageError(ValueError):
    """A reviewed page of this unit cannot be given as it was reviewed."""

    def __init__(self, cite, page, what):
        super().__init__(f"{cite} has a reviewed context page, {page}, and {what}.")
        self.page = page


class ReviewedContextPageListError(ValueError):
    """The list cannot be read, so no unit can be encoded or reviewed."""


def _path(value, field):
    # The lookup compares canonical paths, so another spelling would never match.
    registry._literal(value, field)
    try:
        require_canonical_corpus_citation_path(value)
    except InvalidCorpusCitationError:
        readings.require(False)
    readings.require(value.count("/") >= 2)
    return value


def _contains(outer, inner):
    return f"{inner}/".startswith(f"{outer}/")


def parse(raw):
    """The entries of the list. One malformed or repeated entry is an error."""

    entries = {}
    for line in raw.splitlines():
        if not line:
            continue
        row = json.loads(
            line, object_pairs_hook=registry._object_without_duplicate_keys
        )
        readings.require(isinstance(row, dict) and set(row) == FIELDS)
        unit = _path(row["citation_path"], "citation_path")
        page = _path(row["page_citation_path"], "page_citation_path")
        # A rule of another jurisdiction has its own route: a citation or an import.
        readings.require(unit.split("/")[0] == page.split("/")[0])
        readings.require(not _contains(unit, page) and not _contains(page, unit))
        registry._digest(row["source_text_sha256"], "source digest")
        registry._digest(row["page_text_sha256"], "page digest")
        start, length = row["physical_start"], row["length"]
        readings.require(type(start) is int and start >= 0)
        readings.require(type(length) is int and length > 0)
        registry._one_line(row["reason"], "reason")
        readings.check_review(row)
        # One text of the unit: two digests for one path could never both hold.
        readings.require(
            all(
                other["source_text_sha256"] == row["source_text_sha256"]
                for (path, _page), other in entries.items()
                if path == unit
            )
        )
        readings.require((unit, page) not in entries)
        entries[unit, page] = row
    return tuple(entries.values())


@cache
def load():
    """Load the packaged list, strictly."""

    return parse(
        Path(__file__)
        .with_name("data")
        .joinpath("reviewed_context_pages.jsonl")
        .read_text("utf8")
    )


def on_path(cite):
    """The reviewed entries of a unit. A pending review is no review."""

    try:
        entries = load()
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise ReviewedContextPageListError(
            f"The list of reviewed context pages cannot be read: {exc}"
        ) from exc
    return tuple(
        row
        for row in entries
        if row["citation_path"] == cite and not readings.pending(row)
    )


def scanned(text):
    """The text that the digests and places are about: ``\\n`` line ends, stripped."""

    return registry.scanned_source_text(text.replace("\r\n", "\n").replace("\r", "\n"))


def checked_pages(cite, entries, bodies: Mapping[str, str]):
    """The page paths of ``entries``, when unit and pages are the reviewed texts.

    ``bodies`` gives the stored text of each row of the release that is in force.
    """

    def refuse(row, what):
        raise ReviewedContextPageError(
            cite,
            row["page_citation_path"],
            f"{what}. A reviewer must read both texts again and renew the entry in "
            "reviewed_context_pages.jsonl",
        )

    total = 0
    for row in entries:
        for path, digest, name in (
            (cite, row["source_text_sha256"], "unit"),
            (row["page_citation_path"], row["page_text_sha256"], "page"),
        ):
            text = scanned(bodies.get(path) or "")
            if not text:
                refuse(row, f"the release has no text for the {name}")
            if registry.text_sha256(text) != digest:
                refuse(row, f"the text of the {name} is not the reviewed one")
        if row["physical_start"] + row["length"] > len(text):
            refuse(row, "the words of the limit do not stand on the page")
        total += len(text)
        if total > PAGE_TEXT_LIMIT:
            refuse(row, f"the pages have more than {PAGE_TEXT_LIMIT} characters")
    return tuple(row["page_citation_path"] for row in entries)
