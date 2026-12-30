"""Which other text of the release can limit a unit, beside the text above it.

The text above a unit (``surrounding_context.ancestor_texts``) does not state
every limit. "(b) Paragraph (a)(1) does not apply to a household that ..." stands
beside the unit, and an exception can open the next page of a manual. This module
selects such text by position and by printed cross-references. It judges no
meaning: which selected text does limit the unit is the reader's question.

**A paragraph of a statute or regulation section** has three groups.

1. *Paragraphs that name the unit*: their own text names the unit or a paragraph
   that contains it.
2. *Paragraphs that the unit names*, whole.
3. *Siblings*: the other rows directly under the unit's parent.

A reference is a word such as "paragraph", "subsection" or "clause" with printed
markers, or the section's own number with markers. In "(e)(2)(iii) and (iv)" the
second marker continues the first, and "(a) through (d)" names the rows between
too. In a United States statute the word gives the level: "clause (i)" is never
subsection (i). A reference to another section or act is not followed, and a form
that this module does not know ("par. (b)", "s. 49.143") gives no link.

The section is the highest row of an unbroken chain of rows with text above the
unit. A part, a title or a chapter row has no text, so sections are no siblings.

**A paragraph of a flat list** (``<chapter>/006.02.g``) has no row above it by
path; the printed numbers state what stands below what. Its row holds its own
text only, so it has two groups.

1. *Paragraphs below the unit*: "Subsequent verification will be required if ..."
   in 003.03(C)(vi)(1) limits 003.03(C)(vi).
2. *Beside the unit*: all other rows below the nearest row above the unit.

The references that such a document prints ("475 NAC 3-002") are not followed.

**A manual unit** has two groups.

1. *Pages above and the other part*: for a block, the page directly above its
   page by path. The Illinois manual states the order by a printed number
   instead: a policy page ("PM 07-02-18-a") and a worker page ("WAG 07-02-18-a")
   have one number, and "07-02-18" or "07-02-00" stands above it. The group holds
   the page with the unit's number in the other part, and the nearest page above
   it in both parts. Of a page with editions the newest counts.
2. *Neighbours*: the PDF page, or the section, directly before and after the
   unit's page in one document. Sections of a document have a row above them; by
   their numbers when all have one, else in the order of the stored file. Pages
   have no order in the release, so no neighbour, when no row holds them together,
   or when they come from more than one source and not each has a number.

A PDF page of a statute or regulation document gets its two neighbours too.

**A unit of a manual with printed page numbers** (Illinois) can get more pages:
``subject_pages`` lists them in a fixed order, from the page's number, the
numbers that it cites, and the words that it shares with other pages. The caller
gives whole pages in this order while they fit.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from axiom_encode.corpus_resolver import ActiveCorpusBodyRow, parent_citation_paths

Rows = Mapping[str, ActiveCorpusBodyRow]
#: A row's own text: its proven pieces and the reasons for what is not given.
OwnText = Callable[[str, Rows], tuple[tuple[str, ...], tuple[str, ...]]]
#: Whether the printed number of the first row contains that of the second.
Contains = Callable[[ActiveCorpusBodyRow, ActiveCorpusBodyRow], bool]

NAMING = "paragraphs-that-name-the-unit"
NAMED = "paragraphs-that-the-unit-names"
BELOW = "paragraphs-below-the-unit"
SIBLINGS = "sibling-paragraphs"
BESIDE = "paragraphs-under-the-row-above-the-unit"
PAGES_ABOVE = "pages-above-and-other-part"
NEIGHBOURS = "pages-before-and-after"
SUBJECT = "pages-on-the-subject"
#: How a prompt names a group.
GROUP_NAMES = {
    NAMING: (
        "paragraphs of the same section that name this unit or a paragraph that "
        "contains it"
    ),
    NAMED: "paragraphs of the same section that this unit names",
    BELOW: "the paragraphs below this unit, which are units of their own",
    SIBLINGS: "the other paragraphs directly under this unit's parent",
    BESIDE: "the other paragraphs under the nearest paragraph above this unit",
    PAGES_ABOVE: (
        "the manual page above this one, or the page with its number in the other "
        "part of the manual"
    ),
    NEIGHBOURS: "the page or section directly before and directly after this one",
    SUBJECT: "pages that this page cites, pages near it by number, or by words",
}

_BLOCK = re.compile(r"(?P<page>.+)/block-[0-9]+")
_PDF_PAGE = re.compile(r"(?P<document>.+)/page-(?P<number>[1-9][0-9]*)")
_NUMBERED = re.compile(r"[0-9]+(?:[-.][0-9]+)*")

#: The level that the word names in a United States statute.
_LEVELS = {
    "subsection": 1,
    "paragraph": 2,
    "subparagraph": 3,
    "clause": 4,
    "subclause": 5,
}
_WORD = re.compile(
    rf"\b(?P<word>{'|'.join(_LEVELS)}|subdivision)s?\s+(?=\([0-9A-Za-z]{{1,5}}\))",
    re.IGNORECASE,
)
_CHAIN = re.compile(r"(?:\([0-9A-Za-z]{1,5}\))+")
_STEP = re.compile(r"\(([0-9A-Za-z]+)\)")
_NEXT = re.compile(
    r"\s*(?P<to>,?\s*through|\s+to|[-–—])\s*(?=\()"
    r"|\s*(?:,\s*(?:and|or)|,|and/or|and|or)\s*(?=\()"
)
# What follows the markers when they stand in another section, part or act.
_ELSEWHERE = re.compile(
    # "of such section", but not "under subsection (a) to such individual".
    r"\s*,?\s*(?:§|of\s+(?:such|that|said|the\s+same)\s+"
    r"(?:section|act|title|part|subpart|chapter|subchapter|law|subsection|paragraph"
    r"|subparagraph|clause|subclause|subdivision)\b"
    r"|(?:of|in|under|to|from)\s+(?:"
    r"§|[0-9]+\s+(?:C\.?\s?F\.?\s?R|U\.?\s?S)"
    r"|sections?\b|parts?\b|subparts?\b|titles?\b|chapters?\b|subchapters?\b"
    r"|appendix\b|article\b|public\s+law\b|pub\.|the\s+(?:[\w-]+\s+){0,8}Act\b))",
    re.IGNORECASE,
)
#: The two parts of a manual that print one number: per jurisdiction.
_PARTS = {"us-il": ("PM", "WAG")}
_PAGE_NUMBER = re.compile(
    r"(?:IDHS:\s*)?(?P<part>[A-Z]+)(?:\s*:\s*|\s+|-)"
    r"(?P<number>\d+(?:-(?:\d+|[a-z]+))*)(?![\w-])"
)
_EDITION = re.compile(r"(?P<page>.+?)--edition-(?P<edition>[0-9-]+)")


@dataclass(frozen=True)
class Selected:
    """One row that a group gives: whole, or only its own text."""

    citation_path: str
    whole: bool = True


@dataclass(frozen=True)
class Group:
    name: str
    items: tuple[Selected, ...]


def _parent(path: str) -> str:
    return path.rpartition("/")[0]


def _has_text(path: str, rows: Rows) -> bool:
    return path in rows and bool(rows[path].body.strip())


def _file_order(rows: Rows) -> Callable[[str], tuple[str, int]]:
    """The order in which the release stores rows: the order of the document."""

    return lambda path: (rows[path].row.provision_file, rows[path].row.line_number)


# -- paragraphs of a section ----------------------------------------------------


def _section(citation_path: str, rows: Rows) -> str:
    """The highest row with text above the unit with no gap, or ''."""

    section = ""
    for parent in parent_citation_paths(citation_path):
        if not _has_text(parent, rows):
            break
        section = parent
    return section


class _References:
    """The rows of one section that a text of this section names."""

    def __init__(self, section: str, rows: Rows) -> None:
        self.rows, self.section = rows, section
        self.depth = section.count("/") + 1
        self.order = _file_order(rows)
        parts = section.split("/")
        self.by_level = parts[:2] == ["us", "statute"]
        # A section can open with paragraph (1): it has no subsections.
        self.first_level = 1
        children = [path for path in rows if _parent(path) == section]
        if children and all(path.rpartition("/")[2].isdigit() for path in children):
            self.first_level = 2
        self.own_number: re.Pattern[str] | None = None
        self.own_section: re.Pattern[str] | None = None
        if parts[:2] == ["us", "regulation"] and len(parts) == 5:
            number, end = re.escape(f"{parts[3]}.{parts[4]}"), r"(?![0-9])"
            self.own_number = re.compile(rf"(?:§+|\bsections?)\s*{number}\s*(?=\()")
        elif self.by_level and len(parts) == 4:
            number, end = re.escape(parts[3]), r"\s+of\s+this\s+title"
            self.own_number = re.compile(rf"\bsection\s+{number}(?=\()")
        else:
            return
        self.own_section = re.compile(rf"\s*,?\s*of\s+(?:§+|sections?)\s*{number}{end}")

    def _first(self, steps: list[str], base: list[str], word: str) -> list[str] | None:
        """The path of the first markers after ``word`` in a text at ``base``."""

        if self.by_level and word in _LEVELS:
            at = self.depth + _LEVELS[word] - self.first_level
            ends = [at] if self.depth <= at <= len(base) else []
        else:
            # The outermost row that exists: "(a)(1)" counts from the section.
            ends = list(range(self.depth, len(base) + 1))
        for end in ends:
            if "/".join([*base[:end], *steps]) in self.rows:
                return [*base[:end], *steps]
        return None

    def _later(self, steps: list[str], before: list[str]) -> list[str] | None:
        """The path of later markers of a list.

        "(iv)" after "(e)(2)(iii)" is (e)(2)(iv); "(b)" after "(a)(1)" is (b).
        """

        for end in range(len(before) - len(steps), self.depth - 1, -1):
            if "/".join([*before[:end], *steps]) in self.rows:
                return [*before[:end], *steps]
        return None

    def _between(self, first: str, last: str) -> list[str]:
        """The rows of a range, when both ends stand under one parent."""

        if _parent(first) != _parent(last):
            return []
        beside = [path for path in self.rows if _parent(path) == _parent(first)]
        beside.sort(key=self.order)
        return beside[beside.index(first) : beside.index(last) + 1]

    def named_in(self, text: str, base_path: str) -> set[str]:
        """The rows that ``text`` names; the text is own text of ``base_path``."""

        found: set[str] = set()
        base = base_path.split("/")
        starts = [
            (match.end(), match["word"].casefold()) for match in _WORD.finditer(text)
        ]
        if self.own_number:
            starts += [(match.end(), "") for match in self.own_number.finditer(text)]
        for at, word in starts:
            names: set[str] = set()
            before: list[str] | None = None
            ranged = False
            while chain := _CHAIN.match(text, at):
                steps = _STEP.findall(chain.group())
                if before is None:
                    start = base if word else self.section.split("/")
                    path = self._first(steps, start, word)
                else:
                    path = self._later(steps, before)
                if path:
                    names.add("/".join(path))
                    if ranged and before:
                        names.update(self._between("/".join(before), "/".join(path)))
                before = path or before
                at = chain.end()
                following = _NEXT.match(text, at)
                if following is None:
                    break
                ranged = following["to"] is not None
                at = following.end()
            if word and _ELSEWHERE.match(text, at):
                if not (self.own_section and self.own_section.match(text, at)):
                    continue
            found |= names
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
    references = _References(section, inside)
    order = _file_order(inside)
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

    def own_references(path: str) -> tuple[set[str], bool]:
        """What the row's own text names, and whether all of it is proven."""

        pieces, reasons = own_text(path, inside)
        return references.named_in("\n".join(pieces), path), not reasons

    named: set[str] = set()
    for path in inside:
        if path == citation_path or path.startswith(citation_path + "/"):
            found, proven = own_references(path)
            if not proven:
                found |= references.named_in(inside[path].body, path)
            named |= found
    naming = set()
    for path in filter(elsewhere, inside):
        # The stored text holds the paragraphs below it too: a cheap first test.
        if not references.named_in(inside[path].body, path) & about_unit:
            continue
        found, proven = own_references(path)
        # When a part is not proven to be own text, the words can stand there.
        if found & about_unit or not proven:
            naming.add(path)
    parent = _parent(citation_path)
    groups = (
        (NAMING, [Selected(path, whole=False) for path in sorted(naming, key=order)]),
        (
            NAMED,
            [Selected(path) for path in sorted(filter(elsewhere, named), key=order)],
        ),
        (
            SIBLINGS,
            [
                Selected(path)
                for path in sorted(filter(elsewhere, inside), key=order)
                if _parent(path) == parent
            ],
        ),
    )
    return tuple(Group(name, tuple(items)) for name, items in groups)


def _flat_list_groups(
    citation_path: str, rows: Rows, contains: Contains
) -> tuple[Group, ...]:
    unit = rows.get(citation_path)
    if unit is None:
        return ()
    folder = _parent(citation_path)
    beside = {path: row for path, row in rows.items() if _parent(path) == folder}
    below = {path for path, row in beside.items() if contains(unit, row)}
    above = [path for path, row in beside.items() if contains(row, unit)]
    others: set[str] = set()
    if above:
        # The paths above a row are parts of its path, so the longest is nearest.
        nearest = beside[max(above, key=len)]
        others = {path for path, row in beside.items() if contains(nearest, row)}
        others -= below | {citation_path}
    order = _file_order(rows)
    return tuple(
        Group(
            name,
            tuple(
                Selected(path)
                for path in sorted(paths, key=order)
                if _has_text(path, rows)
            ),
        )
        for name, paths in ((BELOW, below), (BESIDE, others))
    )


# -- pages of a manual ----------------------------------------------------------


class _Pages:
    """The pages of a manual and the rows that hold their text."""

    def __init__(self, rows: Rows) -> None:
        self.rows = rows
        self.blocks: dict[str, list[str]] = {}
        for path in rows:
            block = _BLOCK.fullmatch(path)
            if block and _has_text(path, rows):
                self.blocks.setdefault(block["page"], []).append(path)
        for paths in self.blocks.values():
            paths.sort(key=lambda path: int(path.rpartition("-")[2]))

    def text_rows(self, page: str) -> list[str]:
        """The rows with the text of a page: its blocks, else the page row."""

        return self.blocks.get(page) or [page] * _has_text(page, self.rows)

    def group(self, name: str, pages: list[str]) -> Group:
        paths = dict.fromkeys(path for page in pages for path in self.text_rows(page))
        return Group(name, tuple(Selected(path) for path in paths))


def _page_of(citation_path: str) -> str:
    block = _BLOCK.fullmatch(citation_path)
    return block["page"] if block else citation_path


def _without_edition(page: str) -> tuple[str, str]:
    found = _EDITION.fullmatch(page)
    return (found["page"], found["edition"]) if found else (page, "")


def _neighbours(page: str, pages: _Pages) -> list[str]:
    rows = pages.rows
    numbered = _PDF_PAGE.fullmatch(page)
    if numbered:
        at = int(numbered["number"])
        near = [f"{numbered['document']}/page-{number}" for number in (at - 1, at + 1)]
        source = rows[page].row.source_path
        return [
            path
            for path in near
            if path in rows and rows[path].row.source_path == source
        ]
    parent = _parent(page)
    if parent not in rows:
        return []
    beside = [
        path
        for path in rows
        if _parent(path) == parent
        and not _PDF_PAGE.fullmatch(path)
        and not _BLOCK.fullmatch(path)
        and pages.text_rows(path)
    ]
    if page not in beside:
        return []

    def name(path: str) -> str:
        return path.rpartition("/")[2]

    # One row can hold web pages that were stored one by one: a list, no order.
    stored = [rows[path].row for path in beside]
    if len({row.provision_file for row in stored}) > 1 or (
        len({row.source_path for row in stored}) > 1
        and not all(name(path)[0].isdigit() for path in beside)
    ):
        return []
    if all(_NUMBERED.fullmatch(name(path)) for path in beside):
        beside.sort(key=lambda path: [int(x) for x in re.findall(r"\d+", name(path))])
    else:
        beside.sort(key=_file_order(rows))
    at = beside.index(page)
    return beside[max(0, at - 1) : at] + beside[at + 1 : at + 2]


def _printed_number(path: str, rows: Rows) -> tuple[str, str] | None:
    parts = _PARTS.get(path.split("/")[0])
    found = _PAGE_NUMBER.match(rows[path].heading or "") if parts else None
    if found is None or found["part"] not in parts:
        return None
    return found["part"], found["number"]


def _other_pages(page: str, pages: _Pages) -> list[str]:
    """The other pages with text beside ``page``; of each, the newest edition."""

    unit_page, _ = _without_edition(page)
    newest: dict[str, tuple[str, str]] = {}
    for path in pages.rows:
        if _parent(path) == _parent(page) and pages.text_rows(path):
            name, edition = _without_edition(path)
            if name != unit_page and edition >= newest.get(name, ("", ""))[0]:
                newest[name] = (edition, path)
    return [path for _edition, path in newest.values()]


def _by_printed_number(
    others: Iterable[str], rows: Rows
) -> dict[tuple[str, str], list[str]]:
    stated: dict[tuple[str, str], list[str]] = {}
    for path in others:
        printed = _printed_number(path, rows)
        if printed is not None:
            stated.setdefault(printed, []).append(path)
    return stated


def _pages_above_and_other_part(citation_path: str, pages: _Pages) -> list[str]:
    rows, page = pages.rows, _page_of(citation_path)
    number = _printed_number(page, rows)
    if number is None:
        if page == citation_path:
            return []
        return [_parent(page)]
    stated = _by_printed_number(_other_pages(page, pages), rows)
    part, code = number
    [other] = [name for name in _PARTS[page.split("/")[0]] if name != part]
    steps = code.split("-")
    # "07-02-18" for "07-02-18-a", and "07-02-00" for "07-02-18".
    uppers = ["-".join(steps[:end]) for end in range(len(steps) - 1, 1, -1)]
    if len(steps) >= 3:
        uppers.append("-".join([*steps[:2], "00"]))
    found = list(stated.get((other, code), ()))
    for name in (part, other):
        found += next(
            (
                stated[name, upper]
                for upper in uppers
                if upper != code and (name, upper) in stated
            ),
            [],
        )
    return found


#: The pages by words that ``subject_pages`` adds at its end.
_NEAREST_PAGES = 12
_CITED_PAGE = re.compile(
    r"(?<![\w-])(?:PM|WAG)(?:\s*:\s*|\s*|-)"
    r"(?P<number>\d+-\d+(?:-(?:\d+|[a-z]+))*)(?![\w-])"
)


def _words(text: str) -> list[str]:
    """The words of a text, cut to six letters so that forms of a word agree."""

    return [word[:6] for word in re.findall(r"[a-z]{3,}", text.lower())]


def _shared_words(query: str, texts: Mapping[str, str]) -> dict[str, float]:
    """How much each page shares the words of ``query`` (BM25); 0 is nothing."""

    counts = {path: Counter(_words(text)) for path, text in texts.items()}
    pages_with = Counter(word for count in counts.values() for word in count)
    lengths = {path: sum(count.values()) for path, count in counts.items()}
    mean = sum(lengths.values()) / max(1, len(lengths)) or 1.0
    # Sorted: a sum of floats must not depend on the order of a set.
    words = sorted(set(_words(query)))
    scores = {}
    for path, count in counts.items():
        room = 1.2 * (0.25 + 0.75 * lengths[path] / mean)
        scores[path] = sum(
            math.log(
                1 + (len(counts) - pages_with[word] + 0.5) / (pages_with[word] + 0.5)
            )
            * count[word]
            * 2.2
            / (count[word] + room)
            for word in words
            if word in count
        )
    return scores


def subject_pages(citation_path: str, rows: Rows) -> tuple[tuple[str, ...], ...]:
    """The other pages of a numbered manual that can limit a unit, best first.

    Each page is given as the rows that hold its text. The order: the page above
    and the page with the same number in the other part; pages that this page or
    its other part cites; pages with the same number except the last step; pages
    under a cited section ("03-05-00"); pages of the same section ("20-20"); and
    the pages that share most words with the unit. In the three groups by number
    the page with more shared words comes first.
    """

    page = _page_of(citation_path)
    if (
        citation_path.split("/")[1:2] != ["manual"]
        or citation_path not in rows
        or page not in rows
    ):
        return ()
    number = _printed_number(page, rows)
    if number is None:
        return ()
    pages = _Pages(rows)
    others = _other_pages(page, pages)
    stated = _by_printed_number(others, rows)
    by_code: dict[str, list[str]] = {}
    for (_part, code), paths in sorted(stated.items()):
        by_code.setdefault(code, []).extend(paths)

    def text(path: str) -> str:
        return "\n".join(rows[row].body for row in pages.text_rows(path))

    def heading(path: str) -> str:
        return rows[path].heading or ""

    texts = {path: f"{heading(path)} {heading(path)} {text(path)}" for path in others}
    shared = _shared_words(f"{heading(page)} {rows[citation_path].body}", texts)
    nearest = sorted(shared, key=lambda path: (-shared[path], path))
    place = {path: at for at, path in enumerate(nearest)}
    _part, own = number
    twins = by_code.get(own, [])
    cited = list(
        dict.fromkeys(
            match["number"]
            for shown in (page, *twins)
            for match in _CITED_PAGE.finditer(text(shown))
        )
    )

    def below(prefix: str, last_steps: int) -> list[str]:
        form = re.compile(rf"{re.escape(prefix)}(?:-[^-]+){{1,{last_steps}}}")
        found = [
            path
            for code, paths in by_code.items()
            if form.fullmatch(code)
            for path in paths
        ]
        return sorted(found, key=place.__getitem__)

    steps = own.split("-")
    ordered = [
        *_pages_above_and_other_part(citation_path, pages),
        *(path for code in cited for path in by_code.get(code, ())),
        *(below("-".join(steps[:-1]), 1) if len(steps) > 1 else ()),
        *(
            path
            for code in cited
            if code.endswith("-00")
            for path in below(code.removesuffix("-00"), 2)
        ),
        *(by_code.get("-".join(steps[:2]), ()) if len(steps) > 1 else ()),
        *(below("-".join(steps[:2]), len(steps) + 8) if len(steps) > 1 else ()),
        *(path for path in nearest[:_NEAREST_PAGES] if shared[path]),
    ]
    return tuple(tuple(pages.text_rows(path)) for path in dict.fromkeys(ordered))


def limiting_groups(
    citation_path: str, rows: Rows, own_text: OwnText, contains: Contains
) -> tuple[Group, ...]:
    """The groups of a unit in the order in which they get the room."""

    manual = citation_path.split("/")[1:2] == ["manual"]
    if manual or _PDF_PAGE.fullmatch(citation_path):
        page = _page_of(citation_path)
        if citation_path not in rows or page not in rows:
            return ()
        pages = _Pages(rows)
        above = _pages_above_and_other_part(citation_path, pages) if manual else []
        groups = (
            pages.group(PAGES_ABOVE, above),
            pages.group(NEIGHBOURS, _neighbours(page, pages)),
        )
    else:
        groups = _paragraph_groups(citation_path, rows, own_text) or _flat_list_groups(
            citation_path, rows, contains
        )
    return tuple(group for group in groups if group.items)
