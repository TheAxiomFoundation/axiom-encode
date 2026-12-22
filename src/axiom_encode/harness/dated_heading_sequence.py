"""Section numbers of a manual's dated headings, proven by the whole document.

A sectioned manual page prints each section as a dated heading, ``<N> <Title>
<PROG> Manual <M>/<D>/<Y>`` (``5720 Farm Loans ABC Manual 01/01/00``). The page
alone proves N a section number only when its own outline names it or its parent
(shapes 1 and 8 of the numeric locator shapes in ``source_completeness``). Many
headings have no such entry. The other pages of the same document supply the missing
evidence: the dated headings of a manual ascend from page to page, so a heading
whose number stands in order between the headings of the pages before and after
it is a section of that manual.

A number is released when all of these hold:

1. **Form.** The heading opens its line, and the text before it is complete: the
   end of a sentence, a line that ends in a dated stamp, or the page's first
   line, when that line does not break off inside a sentence. Or it directly
   follows the full stop of a sentence on its line (``... are excluded. 5720
   Farm Loans ABC Manual 01/01/00``). A line in the middle of a sentence (``may
   not be more than`` / ``5720 Farm Loans``) opens no heading, nor does one
   after a listed abbreviation, a single letter, a roman numeral or a number of
   one or two digits (a list label), with or without brackets. A heading that
   opens its page needs a bound page before it that does not break off inside a
   sentence. The heading is on one line with its stamp, or a whole line whose
   next line with text opens with the stamp. The title is the title of shape 8:
   it opens with a capital letter and holds no digit (except one digit after
   ``Step`` or ``Process``) and no quantity or unit word; its lower case words
   are the small words of a title, and it does not end in one or inside a
   bracket. N is in the family of the page's first line (``SECTION 5000`` owns
   5000 to 5999), a part after its point does not start with 0, and PROG is the
   page's own program.
2. **Same page in the corpus.** The unit's own page of the bound document holds
   the same heading (number, title, program and date).
3. **Sequence.** The nearest `NEIGHBOURS` headings on the pages before the
   unit's page and the nearest `NEIGHBOURS` on the pages after it are all there,
   all of N's program, and all lower or all higher than N. The headings of the
   unit itself are in order around it too. A heading counts here whatever its
   title names.
4. **One heading.** No other text of the form ``<N> <Title> <PROG> Manual
   <date>`` in the unit or on another page of the document has the number N,
   wherever it stands and of whatever program.
5. **No other title.** Where the first line of the unit or of any page of the
   document, or a PDF bookmark token there, names N, it names it with the same
   title (a bookmark can be cut short, so its words must open the title). A
   heading whose title differs from an outline entry keeps its demand, as in
   shape 8. An entry that the page prints on another line is not read. The first
   line of another page can hold body text (a page that the extraction put on
   one line): when it does not read as a list of entries, a number directly
   after the manual's program or ``Section`` is a reference (``See ABC 5670 for
   ...``) and not an entry.

Only the digits of N at the heading are released. A number in the title, the
date of the stamp, a number in the text after the heading, and the same value
elsewhere on the page keep their handling. Without a bound document-pages
provider (`running_header_witness.document_pages_scope`), or when the provider
fails, nothing is released.

Known limits: a table row ``<N> <Title>`` after complete text that a dated stamp
at the foot of the page follows, on the same or the next line, has the form of a
heading. It keeps its demand only when another part of the proof fails. Of the
page before, only the last word is read: a page number at its foot hides a
sentence that breaks off.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from axiom_encode.harness.running_header_witness import (
    bound_document_pages,
    page_document,
)

#: Headings that must stand in order on each side of the unit's page.
NEIGHBOURS = 2
#: Characters that are read before a heading, and after a number in a first line.
WINDOW = 512

_LINE_BREAK = re.compile(r"[ \t]*(?:\r?\n[ \t]*)+")
_STAMP = (
    r"(?P<program>[A-Z]{2,6})[ \t]+(?:Manual|MANUAL)[ \t]+"
    r"(?P<date>(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12][0-9]|3[01])/"
    r"(?:(?:19|20)[0-9]{2}|[0-9]{2}))(?![\w/])"
)
_STAMP_OPENS = re.compile(_STAMP)
_STAMP_ENDS = re.compile(rf"(?<![A-Za-z]){_STAMP}\Z")
#: A section number as a word of the page's first line, with its bookmark token.
_OUTLINE_NUMBER = re.compile(
    r"(?<!\S)(?:[1-9][0-9]{0,2}B)?"
    r"(?P<number>[1-9][0-9]{2,4}(?:\.[0-9]{1,2})?)(?!\w|\.[0-9])"
)
_BOOKMARK_NUMBER = re.compile(
    r"(?<![\w.])[1-9][0-9]{0,2}B"
    r"(?P<number>[1-9][0-9]{2,4}(?:\.[0-9]{1,2})?)(?!\w|\.[0-9])"
)
_SENTENCE_END = re.compile(r"[.!?][)\]\"”’']{0,3}\Z")
_BRACKETED_LABEL = re.compile(r"\(?(?:[A-Za-z]|[0-9]{1,2}|[ivxl]{1,5})\)")
_LAST_WORD = re.compile(r"\S{1,64}\Z")
_LAST_LETTERS = re.compile(r"[^\W\d_]+\Z")
#: The lower case words of a title. A heading reads as a title: any other lower
#: case word (``5720 Food Boxes may be issued as stated in the ABC Manual
#: 01/01/00``), or a small word at its end, makes it a sentence.
_TITLE_SMALL_WORDS = frozenset(
    "a an and and/or are as at be by during for from if in is its not of on or out"
    " that the to upon when which who with".split()
)
#: Words that a full stop shortens. They only refuse; the list is not complete.
_ABBREVIATION = re.compile(
    r"(?:accts?|add|admin|al|amts?|ann|app|approx|ark|apr|apt|arts?|assoc|att"
    r"|attach|attn|aug|ave|avg|bal|bldg|ca|cf|chs?|cir|co|cong|corp|ctr|dec"
    r"|depts?|dist|divs?|dr|eds?|eff|encl|equiv|est|etc|excl|exh|exp|exs?|ext"
    r"|feb|figs?|gov|govt|hrs?|hwy|inc?|incl|jan|jr|jul|jun|lbs?|ltd|mar|max"
    r"|mfg|mgr|min|misc|mos?|mr|mrs|ms|mt|nos?|nov|oct|orig|paras?|pars?|pgs?"
    r"|pp|prev|pts?|pubs?|qtr|refs?|regs?|res|rev|rm|secs?|sects?|sept?|sr|st"
    r"|stats?|std|ste|subch|subpt|subsecs?|supp|tab|tel|temp|tot|treas|univ"
    r"|vols?|vs|wks?|yrs?|[ivxl]{1,5}|[a-z])",
    re.IGNORECASE,
)


def _ends_a_sentence(before: str) -> bool:
    """Whether `before` (no blank at its end) ends a complete sentence.

    The last word may be a reference or an amount (``See ABC 1622.3.``, ``is
    $45.``), but not an abbreviation, a single letter or a list label.
    """

    end = _SENTENCE_END.search(before)
    if end is None:
        return False
    word = _LAST_WORD.search(before[: end.start()])
    if word is None:
        return False
    letters = _LAST_LETTERS.search(word.group(0))
    if letters is not None:
        return _ABBREVIATION.fullmatch(letters.group(0)) is None
    if word.group(0)[-1].isdigit():
        return "$" in word.group(0) or sum(map(str.isdigit, word.group(0))) > 2
    return (
        word.group(0)[-1] in ")]\"”’'%"
        and _BRACKETED_LABEL.fullmatch(word.group(0)) is None
    )


def _breaks_off(before: str) -> bool:
    """Whether `before` (no blank at its end) stops inside a sentence: at a
    comma, a semicolon, a colon, a dollar sign, an open bracket, a dash, a lower
    case word or a small word."""

    word = _LAST_WORD.search(before)
    if word is None or _ends_a_sentence(before):
        return False
    return (
        word.group(0)[-1] in ",;:$(–—-"
        or word.group(0)[0].islower()
        or word.group(0).lower() in _TITLE_SMALL_WORDS | {"than"}
    )


def _reads_as_a_title(title: str) -> bool:
    """Whether `title` names no quantity and is no sentence."""

    from axiom_encode.harness import source_completeness as sc

    lower_case = [word for word in title.split() if word[0].islower()]
    return (
        sc._us_locator_title_is_name(title)
        and _TITLE_SMALL_WORDS.issuperset(lower_case)
        and title.split()[-1].lower() not in _TITLE_SMALL_WORDS
        and title.count("(") == title.count(")")
    )


def _opens_a_heading(text: str, start: int, first_line_end: int) -> bool:
    """Whether `start` opens its line after complete text, or directly follows
    the full stop of a sentence on its line (part 1)."""

    lowest = max(0, start - WINDOW)
    before = text[lowest:start].rstrip()
    gap = text[lowest + len(before) : start]
    if not ("\n" in gap or "\r" in gap):
        return before.endswith(".") and _ends_a_sentence(before)
    return (
        (lowest + len(before) <= first_line_end and not _breaks_off(before))
        or _STAMP_ENDS.search(before[-64:]) is not None
        or _ends_a_sentence(before)
    )


@dataclass(frozen=True)
class DatedHeading:
    """One text of the form ``<N> <Title> <PROG> Manual <date>``."""

    number: str
    title: tuple[str, ...]
    program: str
    date: str
    #: Position of the number in the text that was read.
    span: tuple[int, int]
    #: A heading of the page: it opens a heading position, its number is in the
    #: page's family, its program is the page's own and no sign binds the number.
    is_heading: bool
    #: The title names no quantity and is no sentence.
    title_is_name: bool
    #: Only the page's first line is before the heading: it can continue the
    #: page before.
    opens_page: bool

    @property
    def order(self) -> tuple[int, ...]:
        return tuple(int(part) for part in self.number.split("."))

    @property
    def identity(self) -> tuple[str, tuple[str, ...], str, str]:
        return self.number, self.title, self.program, self.date


@dataclass(frozen=True)
class Mention:
    """A section number in a page's first line or in a bookmark token."""

    #: The text after the number, at most `WINDOW` characters (a bookmark: its
    #: title).
    title: str
    #: The word before the number, when the first line is no list of entries.
    cue: str
    bookmark: bool = False

    def is_reference(self, program: str) -> bool:
        """``See ABC 5670 for ...`` or ``under Section 5670``."""

        return self.cue in {program, "Section"}


@functools.lru_cache(maxsize=4096)
def dated_headings(text: str) -> tuple[DatedHeading, ...]:
    """Every text of the heading form on a page, in text order."""

    from axiom_encode.harness import source_completeness as sc

    line = sc._US_MANUAL_PAGE_SECTION_LINE.match(text)
    found: dict[tuple[int, int], DatedHeading] = {}
    programs: dict[str, bool] = {}
    page_opening = -1
    if line is not None:
        opening = re.compile(r"\S").search(text, line.end())
        page_opening = opening.start() if opening is not None else -1

    def add(start: int, number: str, title: str, stamp: re.Match[str]) -> None:
        program = stamp["program"]
        if line is not None and program not in programs:
            programs[program] = sc._us_manual_page_is_program(text, line, program)
        end = start + len(number)
        found[start, end] = DatedHeading(
            number,
            tuple(title.split()),
            program,
            stamp["date"],
            (start, end),
            is_heading=(
                line is not None
                and sc._us_manual_page_family(line, number)
                and ".0" not in number
                and programs[program]
                and _opens_a_heading(text, start, line.end())
                and not sc._us_locator_is_bound(text, start, end)
            ),
            title_is_name=_reads_as_a_title(title),
            opens_page=start == page_opening,
        )

    for match in sc._US_MANUAL_PAGE_STAMPED_HEADING.finditer(text):
        stamp = _STAMP_OPENS.match(text, match.start("program"))
        assert stamp is not None  # the same grammar, read again for the date
        add(match.start("number"), match["number"], match["title"], stamp)
    for match in sc._US_MANUAL_PAGE_HEADING_LINE.finditer(text):
        gap = _LINE_BREAK.match(text, match.end())
        stamp = _STAMP_OPENS.match(text, gap.end()) if gap is not None else None
        if stamp is not None:
            add(match.start("number"), match["number"], match["title"], stamp)
    return tuple(found[span] for span in sorted(found))


@functools.lru_cache(maxsize=4096)
def _outline_mentions(text: str) -> Mapping[str, tuple[Mention, ...]]:
    """What the first line and the bookmark tokens of a page call each number."""

    from axiom_encode.harness import source_completeness as sc

    named: dict[str, list[Mention]] = {}
    line = sc._US_MANUAL_PAGE_SECTION_LINE.match(text)
    if line is not None:
        entries = line["entries"]
        is_list = bool(sc._us_manual_page_header_entries(text, line))
        for entry in _OUTLINE_NUMBER.finditer(entries):
            before = entries[max(0, entry.start() - 64) : entry.start()].split()
            cue = before[-1] if before and not is_list else ""
            title = entries[entry.end() : entry.end() + WINDOW]
            named.setdefault(entry["number"], []).append(Mention(title, cue))
    text_end = len(text.rstrip())
    for token in _BOOKMARK_NUMBER.finditer(text):
        bookmark = sc._US_MANUAL_BOOKMARK_ENTRY.match(text, token.start())
        if bookmark is None:
            # No title that shape 1 reads: the line must give the title.
            line_end = text.find("\n", token.end(), token.end() + WINDOW)
            title = text[
                token.end() : line_end if line_end >= 0 else token.end() + WINDOW
            ]
            mention = Mention(title, "")
        else:
            known = sc._us_locator_title_words(
                bookmark["title"], truncated=bookmark.end() == text_end
            )
            mention = Mention(" ".join(known), "", bookmark=True)
        named.setdefault(token["number"], []).append(mention)
    return {number: tuple(mentions) for number, mentions in named.items()}


def _same_title(heading: DatedHeading, mention: Mention) -> bool:
    """Whether an outline mention gives the heading's own title.

    A bookmark token may be cut short, so its words must open the title. In the
    first line, the title must be followed by the end of the line, the next
    section number or the stamp.
    """

    words = tuple(mention.title.split())
    size = len(heading.title)
    if mention.bookmark:
        return heading.title[: len(words)] == words
    if words[:size] != heading.title:
        return False
    rest = " ".join(words[size:])
    if not rest:
        return len(mention.title) < WINDOW
    return (
        _OUTLINE_NUMBER.match(rest) is not None
        # A page on one line: the mention is the dated heading itself.
        or _STAMP_OPENS.match(rest) is not None
    )


def dated_heading_sequence_spans(
    text: str, *, corpus_citation_path: str
) -> tuple[tuple[int, int], ...]:
    """The section numbers of `text` that the document's sequence proves."""

    located = page_document(corpus_citation_path)
    if located is None:
        return ()
    own = [heading for heading in dated_headings(text) if heading.is_heading]
    if not any(heading.title_is_name for heading in own):
        return ()
    own_page = located[1]
    pages = {
        ordinal: body
        for ordinal, body in (bound_document_pages(corpus_citation_path) or {}).items()
        if isinstance(body, str)
    }
    bound = pages.pop(own_page, None)
    if bound is None:
        return ()
    before = _nearest(
        pages, sorted((n for n in pages if n < own_page), reverse=True), last_first=True
    )
    after = _nearest(pages, sorted(n for n in pages if n > own_page), last_first=False)
    if len(before) < NEIGHBOURS or len(after) < NEIGHBOURS:
        return ()
    programs = {heading.program for heading in (*before, *after)}
    # A page that stops inside a sentence can end it on the unit's first line.
    page_before = pages.get(own_page - 1)
    continues = page_before is None or _breaks_off(page_before.rstrip())
    corpus_headings = {
        heading.identity for heading in dated_headings(bound) if heading.is_heading
    }
    others = tuple(pages.values())
    uses = Counter(
        heading.number for body in (text, *others) for heading in dated_headings(body)
    )
    # The highest number before each heading of the unit, and the lowest after it.
    highest = [max(heading.order for heading in before)]
    for heading in own:
        highest.append(max(highest[-1], heading.order))
    lowest = [min(heading.order for heading in after)]
    for heading in reversed(own):
        lowest.append(min(lowest[-1], heading.order))
    lowest.reverse()
    return tuple(
        heading.span
        for index, heading in enumerate(own)
        if heading.title_is_name
        and not (heading.opens_page and continues)
        and heading.identity in corpus_headings
        and programs == {heading.program}
        and highest[index] < heading.order < lowest[index + 1]
        and uses[heading.number] == 1
        and all(
            _same_title(heading, mention)
            for body in (text, bound)
            for mention in _outline_mentions(body).get(heading.number, ())
        )
        and all(
            mention.is_reference(heading.program) or _same_title(heading, mention)
            for body in others
            for mention in _outline_mentions(body).get(heading.number, ())
        )
    )


def _nearest(
    pages: Mapping[int, str], ordinals: Iterable[int], *, last_first: bool
) -> list[DatedHeading]:
    """The `NEIGHBOURS` nearest headings, page by page in the order `ordinals`."""

    found: list[DatedHeading] = []
    for ordinal in ordinals:
        headings = [item for item in dated_headings(pages[ordinal]) if item.is_heading]
        found.extend(reversed(headings) if last_first else headings)
        if len(found) >= NEIGHBOURS:
            break
    return found[:NEIGHBOURS]
