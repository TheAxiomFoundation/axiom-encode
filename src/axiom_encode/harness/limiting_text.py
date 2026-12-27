"""Which other text of the release can limit a unit, beside the text above it.

The text above a unit (``surrounding_context.ancestor_texts``) does not state
every limit. "(b) Paragraph (a)(1) does not apply to a household that ..." stands
beside the unit, and an exception can open the next page of a manual. This module
selects such text by position and by printed cross-references. It judges no
meaning: which selected text does limit the unit is the reader's question.

**A paragraph of a statute or regulation section** has two groups.

1. *Linked paragraphs*: the paragraphs of the section whose own text names the
   unit or a paragraph that contains it, and the paragraphs that the unit names.
   A reference is a word such as "paragraph", "subsection" or "clause" with
   printed markers, or the section's own number with markers. Of "(a) through
   (d)" only the two ends are read. A reference to another section is not
   followed.
2. *Siblings*: the other rows directly under the unit's parent.

The section is the highest row of an unbroken chain of rows with text above the
unit. A part, a title or a chapter row has no text, so sections are no siblings.

**A manual unit** has two groups.

1. *The other part*: the Illinois manual prints a policy page ("PM 07-02-18") and
   a worker page ("WAG 07-02-18") under one number. The group is the page with the
   unit's number in the other part, and the nearest page above it by number in its
   own part ("07-02-18" for "07-02-18-a").
2. *Neighbours*: the PDF page, or the section, directly before and after the unit's
   page in the same source file. A page of another source file is no neighbour:
   nothing in the release states an order between two files.

A unit that is one PDF page of another document class gets its two neighbours too.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from axiom_encode.corpus_resolver import ActiveCorpusBodyRow, parent_citation_paths

Rows = Mapping[str, ActiveCorpusBodyRow]
#: A row's own text: its proven pieces and the reasons for what is not given.
OwnText = Callable[[str, Rows], tuple[tuple[str, ...], tuple[str, ...]]]

LINKED = "linked-paragraphs"
SIBLINGS = "sibling-paragraphs"
OTHER_PART = "other-part-of-the-manual"
NEIGHBOURS = "pages-before-and-after"
#: How a prompt names a group.
GROUP_NAMES = {
    LINKED: (
        "paragraphs of the same section that name this unit or a paragraph that "
        "contains it, and paragraphs that this unit names"
    ),
    SIBLINGS: "the other paragraphs directly under this unit's parent",
    OTHER_PART: (
        "the page with this page's number in the other part of the manual, and the "
        "next page above it by number"
    ),
    NEIGHBOURS: "the page or section directly before and directly after this one",
}

_BLOCK = re.compile(r"(?P<page>.+)/block-[0-9]+")
_PDF_PAGE = re.compile(r"(?P<document>.+)/page-(?P<number>[1-9][0-9]*)")
_CHAIN = r"(?:\([0-9A-Za-z]{1,5}\))+"
_REFERENCE = re.compile(
    r"\b(?:paragraph|subsection|subparagraph|clause|subclause|subdivision)s?\s+"
    rf"(?P<chains>{_CHAIN}(?:\s*(?:,\s*(?:and|or)|,|and|or|through)\s*{_CHAIN})*)"
    # "paragraph (a) of § 271.2" is another section.
    r"(?!\s+(?:of|to|in|under)\s+(?:§|sections?\b|part\b|title\b|chapter\b))",
    re.IGNORECASE,
)
_STEP = re.compile(r"\(([0-9A-Za-z]+)\)")
#: The two parts of a manual that print one number: per jurisdiction.
_PARTS = {"us-il": ("PM", "WAG")}
_PAGE_NUMBER = re.compile(
    r"(?P<part>[A-Z]+) (?P<number>\d+(?:-(?:\d+|[a-z]+))*)(?![\w-])"
)


@dataclass(frozen=True)
class Selected:
    """One row that a group gives: whole, or only its own text."""

    citation_path: str
    whole: bool = True


@dataclass(frozen=True)
class Group:
    name: str
    items: tuple[Selected, ...]


def _has_text(path: str, rows: Rows) -> bool:
    return path in rows and bool(rows[path].body.strip())


def _section(citation_path: str, rows: Rows) -> str:
    """The highest row with text above the unit with no gap, or ''."""

    section = ""
    for parent in parent_citation_paths(citation_path):
        if not _has_text(parent, rows):
            break
        section = parent
    return section


def _own_number(section: str) -> re.Pattern[str] | None:
    """How the section's own number is printed in a reference to itself."""

    parts = section.split("/")
    if parts[:2] == ["us", "regulation"] and len(parts) == 5:
        return re.compile(
            rf"(?:§+|\bsections?)\s*{re.escape(f'{parts[3]}.{parts[4]}')}"
            rf"(?P<chains>{_CHAIN})"
        )
    if parts[:2] == ["us", "statute"] and len(parts) == 4:
        return re.compile(
            rf"\bsection\s+{re.escape(parts[3])}(?P<chains>{_CHAIN})(?=\s+of this title)"
        )
    return None


def _named_paragraphs(text: str, base: str, section: str, rows: Rows) -> set[str]:
    """The rows of ``section`` that ``text`` names. ``text`` stands in ``base``.

    "(2)" can be a paragraph of the section or of the subsection that holds the
    text; the outermost row that exists counts.
    """

    found = set()
    parts, depth = base.split("/"), section.count("/") + 1
    patterns = [_REFERENCE, _own_number(section)]
    for pattern in filter(None, patterns):
        for match in pattern.finditer(text):
            for chain in re.findall(_CHAIN, match["chains"]):
                steps = _STEP.findall(chain)
                for end in range(depth, len(parts) + 1):
                    path = "/".join([*parts[:end], *steps])
                    if path in rows:
                        found.add(path)
                        break
    return found


def _paragraph_groups(
    citation_path: str, rows: Rows, own_text: OwnText
) -> tuple[Group, ...]:
    section = _section(citation_path, rows)
    if not section or citation_path not in rows:
        return ()
    # Only these rows: a title can hold a hundred thousand.
    inside = {
        path: row
        for path, row in rows.items()
        if path == section or path.startswith(section + "/")
    }
    above = {
        path
        for path in inside
        if path != section and citation_path.startswith(path + "/")
    }
    about_unit = above | {citation_path}

    def elsewhere(path: str) -> bool:
        return (
            path not in about_unit
            and path != section
            and not path.startswith(citation_path + "/")
            and _has_text(path, inside)
        )

    named = _named_paragraphs(
        inside[citation_path].body, citation_path, section, inside
    )
    linked = {path: Selected(path) for path in named if elsewhere(path)}
    for path in inside:
        if path in linked or not elsewhere(path):
            continue
        # The stored text holds the paragraphs below it too: a cheap first test.
        if not _named_paragraphs(inside[path].body, path, section, inside) & about_unit:
            continue
        pieces, reasons = own_text(path, inside)
        own = _named_paragraphs("\n".join(pieces), path, section, inside)
        if own & about_unit or (reasons and not pieces):
            linked[path] = Selected(path, whole=False)
    parent = citation_path.rpartition("/")[0]
    siblings = [
        Selected(path)
        for path in inside
        if path.rpartition("/")[0] == parent and elsewhere(path)
    ]
    return (
        Group(LINKED, tuple(linked[path] for path in inside if path in linked)),
        Group(SIBLINGS, tuple(siblings)),
    )


def _page_of(citation_path: str) -> str:
    block = _BLOCK.fullmatch(citation_path)
    return block["page"] if block else citation_path


def _page_rows(page: str, rows: Rows) -> tuple[Selected, ...]:
    """The rows that hold the text of a page: its blocks, else the page row."""

    blocks = [
        path
        for path in rows
        if path.startswith(page + "/block-")
        and _BLOCK.fullmatch(path)
        and _has_text(path, rows)
    ]
    blocks.sort(key=lambda path: int(path.rpartition("-")[2]))
    if not blocks and _has_text(page, rows):
        blocks = [page]
    return tuple(Selected(path) for path in blocks)


def _neighbour_group(citation_path: str, rows: Rows) -> Group:
    page = _page_of(citation_path)
    if page not in rows:
        return Group(NEIGHBOURS, ())
    source = rows[page].row.source_path
    numbered = _PDF_PAGE.fullmatch(page)
    if numbered:
        at = int(numbered["number"])
        near = [f"{numbered['document']}/page-{number}" for number in (at - 1, at + 1)]
        near = [
            path
            for path in near
            if path in rows and rows[path].row.source_path == source
        ]
    else:
        parent = page.rpartition("/")[0]
        order = [
            path
            for path, row in rows.items()
            if path.rpartition("/")[0] == parent
            and row.row.source_path == source
            and not _PDF_PAGE.fullmatch(path)
            and not _BLOCK.fullmatch(path)
            and _page_rows(path, rows)
        ]
        if page not in order:
            return Group(NEIGHBOURS, ())
        at = order.index(page)
        near = order[max(0, at - 1) : at] + order[at + 1 : at + 2]
    return Group(
        NEIGHBOURS, tuple(item for path in near for item in _page_rows(path, rows))
    )


def _printed_page_number(path: str, rows: Rows) -> tuple[str, str] | None:
    parts = _PARTS.get(path.split("/")[0])
    if parts is None or path not in rows or "--edition-" in path:
        return None
    found = _PAGE_NUMBER.match(rows[path].heading or "")
    if found is None or found["part"] not in parts:
        return None
    return found["part"], found["number"]


def _other_part_group(citation_path: str, rows: Rows) -> Group:
    page = _page_of(citation_path)
    number = _printed_page_number(page, rows)
    if number is None:
        return Group(OTHER_PART, ())
    part, code = number
    parent = page.rpartition("/")[0]
    pages: dict[tuple[str, str], list[str]] = {}
    for path in rows:
        if path.rpartition("/")[0] == parent and path != page:
            stated = _printed_page_number(path, rows)
            if stated is not None:
                pages.setdefault(stated, []).append(path)
    [other] = [name for name in _PARTS[page.split("/")[0]] if name != part]
    found = list(pages.get((other, code), ()))
    steps = code.split("-")
    for end in range(len(steps) - 1, 1, -1):
        upper = pages.get((part, "-".join(steps[:end])))
        if upper:
            found += upper
            break
    return Group(
        OTHER_PART, tuple(item for path in found for item in _page_rows(path, rows))
    )


def limiting_groups(
    citation_path: str, rows: Rows, own_text: OwnText
) -> tuple[Group, ...]:
    """The groups of a unit in the order in which they get the room."""

    if citation_path.split("/")[1:2] == ["manual"]:
        groups = (
            _other_part_group(citation_path, rows),
            _neighbour_group(citation_path, rows),
        )
    elif _PDF_PAGE.fullmatch(citation_path):
        groups = (_neighbour_group(citation_path, rows),)
    else:
        groups = _paragraph_groups(citation_path, rows, own_text)
    return tuple(group for group in groups if group.items)
