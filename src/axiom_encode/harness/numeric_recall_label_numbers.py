"""Numbers that a module lists as labels, and the closed forms that prove them.

Numeric recall asks a module to name each number of its source. A page also prints
numbers that state no rule: the number of a list item, a section, a page, a change
notice. A module lists such a number, and the check frees it::

    module:
      label_numbers:
        - kind: list_number
          number: 2
          quote: "recipients; 2. Families First recipients"

The list alone frees nothing. Each kind of ``KINDS`` has one form that looks for its
numbers in the source text itself, and an entry only picks from them. An entry holds
when all of this is true:

1. The quote stands in the source, on word borders, and holds a word. White space may
   differ. If it stands there more than once, each place must hold.
2. It holds the number, and the form of the kind proves that number there.
3. The page prints no currency or percent sign, no ``percent`` and no unit of time or
   age at the number, whatever the kind (``_printed_as_a_value``).
4. The rest of the quote has no such sign or word, and no number that is no label.

An entry that doesn't hold is a finding, and its number stays asked for. So does the
same number at its other places on the page. A list that holds is an advisory finding,
which shows a reviewer each number in its line.

A further kind is one entry in ``KINDS``, with its form. The forms:

``list_number``
    ``2.`` or ``2)`` before an item that starts with a letter. The series is
    the proof, not the words: on the page and the pages beside it the numbers of one
    style run 1, 2, ... without a gap, and no other number of that style stands among
    them. If an amount stood in the place of a label, the true label would be left
    over, and then no number of the run is free. Nothing follows the last label, so
    the item before it must also end.
``section_number``
    ``10.1 Uniform Standards ...``: a number with a point before its title, in a
    chapter or section that the citation path or the page names. ``5500 - Vehicles``:
    the section of the path, a dash and the title. ``106 CMR 364.950 and 364.970``: a
    later section of the same part.
``part_number``
    ``Appendix 2:``, ``Attachment 3.`` and ``Steps 1-10``.
``page_number``
    The page number of the citation path as the last word, behind ``REVISED AUGUST
    2026``.
``telephone_number``
    ``911`` before ``fees``, ``service`` or ``charges``; ``2-1-1`` behind ``call``.
``notice_number``
    ``CHANGE NO. 12-18``, ``LETTER NO: 01-23``, ``Release # 26-3``, ``OMTL - 715`` and
    ``SR 26-26 Dated 10/26``.
``print_date``
    The year of a copyright line, ``Revised 10/2026``, and ``21 U.S.C. 812 (12/2018)``.
``citation_number``
    The year of an act behind its short name (``LIHEAA of 1981``), the volume, page and
    year of a session law, and the day of a law inside the brackets of its citation.
``calendar_day``
    ``10-1-2026``, ``after 09-23-97`` and ``10/01 through 09/30``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.harness.numeric_recall_identifier_forms import _ROW_TITLE
from axiom_encode.harness.numeric_recall_structural_labels import (
    _NAMES_A_SCHEDULE_KEY,
    _REFERENCE_ABBREVIATION,
    RULE_LISTED_LABEL,
    StructuralLabelDischarge,
    _inline_label,
    _inline_run_counts_its_items,
    _InlineLabel,
    _is_us,
    _lead_names_quantity,
    _plain_text,
    _quantity_opens_item,
    _word_takes_a_number,
    _words_agree_in_number,
)
from axiom_encode.harness.running_header_witness import (
    bound_document_pages,
    page_document,
)

FIELD = "module.label_numbers"
_KEYS = {"kind", "number", "quote"}
_Span = tuple[int, int]
#: What a form yields: the span of the number, and the span of the whole form.
_Found = Iterator[tuple[_Span, _Span]]

# -- the rule above all kinds ------------------------------------------------------

_UNIT = r"(?:days?|weeks?|months?|years?|yrs?|hours?|hrs?|minutes?)"
_VALUE_BEFORE = re.compile(
    rf"(?:[$¢£€]|(?<![A-Za-z])(?i:ages?|aged|{_UNIT})(?:[ \t]+of)?)\s*\Z"
)
_VALUE_AFTER = re.compile(
    r"(?:st|nd|rd|th)?[\s\-‐‑–]*\)?\s*(?:[%¢]|(?:(?i:additional|and|benefit|business|calendar"
    r"|consecutive|continuous|fiscal|full|more|or|school|whole|working)[\s\-‐‑–]+){0,3}"
    rf"(?i:per|percent|percentage|{_UNIT}|older|younger|dollars?|cents?)(?![A-Za-z]))"
)
_VALUE_WORD = re.compile(
    r"[$¢£€%]|(?<![A-Za-z])(?i:per|percent|percentage|dollars?|cents?|ages?|aged|older"
    rf"|younger|{_UNIT})(?![A-Za-z])"
)


def _printed_as_a_value(text: str, span: _Span) -> bool:
    """A currency or percent sign, `percent`, or a unit of time or age at the number."""

    start, end = span
    return (
        _VALUE_BEFORE.search(text, max(0, start - 16), start) is not None
        or _VALUE_AFTER.match(text, end) is not None
    )


# -- list numbers ------------------------------------------------------------------

_LIST_STYLES = (
    re.compile(r"(?<![\w.,$¢£€%/\-–−(+=×*#§&'’])(?P<n>[1-9]\d?)\.(?=\s+\S|[A-Z])"),
    re.compile(r"(?<![\w.,$¢£€%/\-–−(+=×*#§&'’])(?P<n>[1-9]\d?)\)(?=\s+\S|[A-Z])"),
)
_ITEM = re.compile(r"(?:\s+[\"“‘'(•]?)?[^\W\d_]")
_WORD_BEFORE = re.compile(r"(?P<word>[^\W\d_]+)[ \t\r\n]*\Z")
# A number behind one of these is a value, also at the end of a sentence (`size is 2.`).
_BINDS_THE_NUMBER = re.compile(
    r"(?i:about|a|above|after|ages?|aged|an|any|approximately|are|at|be|been|before|"
    r"below|between|by|each|equals?|every|exceeds?|exceeding|for|from|has|have|in|is|"
    r"least|less|more|most|nearest|no|of|on|only|over|per|plus|sizes?|than|that|the|"
    r"through|times|to|under|until|up|was|were|with|within|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"(?:thir|four|fif|six|seven|eigh|nine)teen|"
    r"(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand)"
)
_JOINED_BY = re.compile(r"(?P<before>\S+)[ \t\r\n]+(?i:and|or)[ \t\r\n]*\Z")
_STOP_BEFORE = re.compile(r"(?:(?<![0-9])[,;)\]”\"]|[.?!][)\]\"”’]?)[ \t\r\n]*\Z")
_SENTENCE_ENDS = re.compile(r"[.?!;][)\]\"”’]*\s*\Z")
# A lead with one of these can announce a schedule: the number then counts them.
_COUNTED_ACT = re.compile(
    r"(?<![A-Za-z])(?i:violations?|offen[cs]es?|occurrences?|infractions?|strikes?)"
    r"(?![A-Za-z])"
)
#: How many pages before and behind the unit's own page the series is read on.
_PAGES_BESIDE = 5


@dataclass(frozen=True)
class _ListNumber:
    value: int
    #: The digits and the whole label; None on another page.
    digits: _Span | None
    label: _Span
    text: str
    match: re.Match[str]

    def before(self) -> str:
        return _plain_text(self.text[max(0, self.label[0] - 80) : self.label[0]])

    def item(self) -> _InlineLabel:
        window = self.text[self.label[0] : self.label[0] + 2000]
        match = self.match.re.match(window)
        assert match is not None
        return _inline_label(window, match, "other")

    def item_ends_before(self, *, stopless: bool = True) -> bool:
        """Whether the item before the number ends there: a stop, a comma, a bracket,
        `and`, or (`stopless`) a word that takes no number."""

        from axiom_encode.harness.source_completeness import (
            _US_MANUAL_ABBREVIATION_BEFORE,
        )

        before = self.before()
        tail = before.rstrip()[-12:]
        if _US_MANUAL_ABBREVIATION_BEFORE.search(tail) or (
            _REFERENCE_ABBREVIATION.search(tail)
        ):
            return False
        if _STOP_BEFORE.search(before) or not before.strip():
            return True
        if joined := _JOINED_BY.search(before):
            word = joined["before"].strip("(,;.)")
            return word.isalpha() and not _word_takes_a_number(word)
        word = _WORD_BEFORE.search(before)
        return stopless and word is not None and not _word_takes_a_number(word["word"])


def _list_numbers(
    text: str, style: re.Pattern[str], own: bool
) -> Iterator[tuple[_ListNumber, bool]]:
    """Each number of the style, and whether it can label an item. A number that the
    word before it binds is a value and is left out."""

    for match in style.finditer(text):
        number = _ListNumber(
            int(match["n"]), match.span("n") if own else None, match.span(), text, match
        )
        before = number.before()
        word = _WORD_BEFORE.search(before)
        # `Alaska (Rural 1)`: the bracket belongs to the words before the number.
        inside = match[0].endswith(")") and before.rfind("(") > before.rfind(")")
        if inside or (word and _BINDS_THE_NUMBER.fullmatch(word["word"])):
            continue
        after = _plain_text(text[match.end() : match.end() + 80])
        yield (
            number,
            _ITEM.match(after) is not None
            and not _printed_as_a_value(text, match.span())
            and not _quantity_opens_item(after),
        )


def _series(
    pages: Sequence[tuple[str, bool]], style: re.Pattern[str]
) -> Iterator[list[_ListNumber]]:
    """The runs 1, 2, ... of one style, one list inside another included. A number that
    neither opens nor continues a run takes the proof from every run that is open."""

    runs: list[list[_ListNumber]] = []
    open_runs: list[list[_ListNumber]] = []
    for text, own in pages:
        for number, labels in _list_numbers(text, style, own):
            place = next(
                (
                    index
                    for index in reversed(range(len(open_runs)))
                    if open_runs[index][-1].value + 1 == number.value
                ),
                None,
            )
            opens = number.value == 1 and (
                number.item_ends_before() or number.before().rstrip().endswith(":")
            )
            if labels and opens:
                open_runs.append([number])
                runs.append(open_runs[-1])
            elif labels and place is not None:
                del open_runs[place + 1 :]
                open_runs[place].append(number)
            elif place is not None or number.item_ends_before():
                for run in open_runs:
                    run.clear()
                open_runs.clear()
    return (run for run in runs if run)


def _numbers_are_keys(run: Sequence[_ListNumber]) -> bool:
    """Refusal only: the numbers count or key the items (`Violations 1. ... 2. ...`)."""

    items = [number.item() for number in run]
    lead = run[0].before()
    return (
        # `Number of members: 1. Allow ...`
        (_SENTENCE_ENDS.search(lead) is None and _lead_names_quantity(lead))
        or _NAMES_A_SCHEDULE_KEY.search(" ".join(lead.split()[-2:])) is not None
        or _COUNTED_ACT.search(re.split(r"[.;?!]\s", lead.rstrip())[-1]) is not None
        or _inline_run_counts_its_items(items)
        # `1. adult`, `2. adults`: a count has the one word at 1 and its plural above.
        or any(_words_agree_in_number([items[0].word, item.word]) for item in items[1:])
        # `1. Disqualified for 12 months. 2. Disqualified for 24 months.`
        or any(
            one.template == two.template and "0" in one.template
            for one, two in zip(items, items[1:])
        )
    )


def _last_label_holds(run: Sequence[_ListNumber]) -> bool:
    """Nothing follows the last label, so the item before it must end: with a stop, or
    with a capitalized word in a list whose items end without one."""

    last = run[-1]
    if last.item_ends_before(stopless=False):
        return True
    word = _WORD_BEFORE.search(last.before())
    return (
        last.item_ends_before()
        and word is not None
        and word["word"][0].isupper()
        and any(not one.item_ends_before(stopless=False) for one in run[1:-1])
    )


def _list_number_form(text: str, path: str) -> _Found:
    pages = [(text, True)]
    place = page_document(path)
    if place is not None:
        bodies = bound_document_pages(path) or {}
        for step in (-1, 1):
            for distance in range(1, _PAGES_BESIDE + 1):
                body = bodies.get(place[1] + step * distance)
                if not body:
                    break
                pages.insert(0 if step < 0 else len(pages), (body, False))
    for style in _LIST_STYLES:
        for run in _series(pages, style):
            while len(run) > 1 and not _last_label_holds(run):
                run.pop()
            if len(run) > 1 and not _numbers_are_keys(run):
                for number in run:
                    if number.digits is not None:
                        yield number.digits, number.label


# -- section numbers ---------------------------------------------------------------

_PATH_NUMBER = re.compile(r"(?<![0-9])[1-9][0-9]{0,4}(?![0-9])")
_PATH_PLACE = re.compile(r"(?:page|block|p)-[0-9]+|[0-9]{4}(?:-[0-9]{2}){1,2}")
_NAMED_CHAPTER = re.compile(
    r"(?<![A-Za-z])(?i:Chapter|Section)[ \t]+(?P<n>[1-9][0-9]{0,4})(?![\w.])"
)
_TITLE_WORD = r"(?:[A-Z][A-Za-z'’/&-]*|&|a|an|and|by|for|from|in|of|on|or|the|to|with)"
# Two words of a title, or one in capitals.
_SECTION_TITLE = (
    r"(?=\s+(?P<title>[A-Z]{4,}(?:[ \t,&/'’-]+[A-Z]{2,})*(?![a-z])"
    rf"|[A-Z][A-Za-z'’/&-]+,?[ \t]+{_TITLE_WORD}(?:[ \t]+{_TITLE_WORD})*))"
)
_NOTHING_JOINED = r"(?![\w%]|[.,/-][0-9])"
_POINTED_SECTION = re.compile(
    r"(?<![\w.,/$¢£€+=×*#§-])(?P<n>(?P<whole>[1-9][0-9]{0,4})\.[0-9]{1,3})"
    + _NOTHING_JOINED
    + _SECTION_TITLE
)
_DASHED_SECTION = re.compile(
    r"(?m)^[ \t]*(?P<n>(?P<whole>[1-9][0-9]{2,4}))"
    r"(?=[ \t]+[-–—][ \t]+(?P<title>[A-Z][A-Za-z]+))"
)
# What stands before a section number: the start, a stop, a bracket, a colon, the year of
# a page head, `see` or the end of a title.
_BEFORE_SECTION = re.compile(
    r"(?:\A|\n|[.;:?!)(”\"]|,?[ \t](?:19|20)[0-9]{2}|(?<![\w$])(?P<word>[A-Z][A-Za-z'’&/-]+)"
    r"|(?<![A-Za-z])see)\s*\Z"
)
_CODE = r"(?:C\.?[ \t]?M\.?[ \t]?R\.?|C\.?[ \t]?F\.?[ \t]?R\.?)"
_PARAGRAPHS = r"(?:\([A-Za-z0-9]{1,5}\))*"
_SAME_PART = re.compile(
    rf"(?<![\w.])[1-9][0-9]{{0,2}}[ \t]+{_CODE}[ \t]+(?P<part>[1-9][0-9]{{1,3}})\.[0-9]{{1,4}}"
    rf"{_PARAGRAPHS}(?P<rest>(?:(?:,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through)[ \t]+)"
    rf"(?P=part)\.[0-9]{{1,4}}{_PARAGRAPHS})+){_NOTHING_JOINED}"
)


def _section_number_form(text: str, path: str) -> _Found:
    own = {match["n"] for match in _NAMED_CHAPTER.finditer(text)}
    for segment in path.split("/")[2:]:
        if not _PATH_PLACE.fullmatch(segment):
            own.update(_PATH_NUMBER.findall(segment.split("--")[0]))
    for match in (*_POINTED_SECTION.finditer(text), *_DASHED_SECTION.finditer(text)):
        before = _BEFORE_SECTION.search(
            text[max(0, match.start() - 40) : match.start()]
        )
        if (
            match["whole"] in own
            and before is not None
            and not (before["word"] and _word_takes_a_number(before["word"]))
            and not _ROW_TITLE.search(" ".join(match["title"].split()[:6]))
        ):
            yield match.span("n"), match.span("n")
    for match in _SAME_PART.finditer(text):
        start = match.start("rest")
        for number in re.finditer(r"[0-9]+\.[0-9]+", match["rest"]):
            yield (start + number.start(), start + number.end()), match.span()


# -- the other kinds: whole patterns -------------------------------------------------


def _patterns(*patterns: str) -> Callable[[str, str], _Found]:
    """The form of a kind that whole patterns prove: the group `n` is the number."""

    compiled = tuple(re.compile(pattern) for pattern in patterns)

    def form(text: str, path: str) -> _Found:
        for pattern in compiled:
            for match in pattern.finditer(text):
                yield match.span("n"), match.span()

    return form


_STAMPED_PAGE = _patterns(
    r"(?<![A-Za-z])(?i:revised|effective)[ \t]+[A-Z][A-Za-z]+[ \t]+(?:19|20)[0-9]{2}"
    r"\s+(?P<n>[1-9][0-9]{0,3})\s*\Z"
)


def _page_number_form(text: str, path: str) -> _Found:
    place = page_document(path)
    for span, matched in _STAMPED_PAGE(text, path):
        if place is not None and int(text[slice(*span)]) == place[1]:
            yield span, matched


_MORE = r"(?:[ \t]*[-–][ \t]*|,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through|to)[ \t]+)"
_MONTH = r"(?:0?[1-9]|1[0-2])"
_DAY = r"(?:0?[1-9]|[12][0-9]|3[01])"
_YEAR = r"(?:19|20)[0-9]{2}"
_SHORT_YEAR = rf"(?:{_YEAR}|[0-9]{{2}})"
_ACTS = "LIHEAA|OBRA|PRWORA|FSRIA|COBRA|IRCA|ARRA|OBBBA|FCEA|SSA|ERISA|TEFRA"
_LAW = (
    r"(?:P\.[ \t]?L\.|Pub\.[ \t]?L\.|Public[ \t]+Law)(?:[ \t]*No\.)?"
    r"[ \t]*[0-9]{2,3}[-–][0-9]{1,4}"
)


@dataclass(frozen=True)
class Kind:
    """One kind of label: what it is, and the form that finds it in a source text."""

    names: str
    form: Callable[[str, str], _Found]


KINDS: Mapping[str, Kind] = {
    "list_number": Kind("the number of an item in a list", _list_number_form),
    "section_number": Kind("the number of a section", _section_number_form),
    "part_number": Kind(
        "the number of an appendix, an attachment or steps",
        _patterns(
            r"(?<![A-Za-z])(?i:appendix|attachment|exhibit)[ \t]+(?P<n>[1-9][0-9]?)"
            r"(?=[ \t]*:(?!\s*[$0-9])|\.(?=\s+[A-Z]|\s*\Z)|\))",
            rf"(?<![A-Za-z])[Ss]teps[ \t]+(?P<n>[1-9][0-9]?(?:{_MORE}[1-9][0-9]?)+)"
            rf"{_NOTHING_JOINED}(?!{_MORE}[0-9])",
        ),
    ),
    "page_number": Kind("the number of the page itself", _page_number_form),
    "telephone_number": Kind(
        "a short telephone number",
        _patterns(
            r"(?<![\w$.,/-])(?P<n>911)(?=\s+(?i:fees?|services?|charges?|surcharges?)\b)",
            r"(?<![A-Za-z])(?i:call|dial)\s+(?P<n>[2-9]-1-1)" + _NOTHING_JOINED,
        ),
    ),
    "notice_number": Kind(
        "the number of a change notice, a transmittal or a release",
        _patterns(
            r"(?<![A-Za-z])(?i:change|letter)[ \t]+(?i:no)(?:\.:?|:)[ \t]*"
            rf"(?P<n>[0-9]{{2}}-[0-9]{{2}}){_NOTHING_JOINED}",
            rf"(?<![A-Za-z])Release[ \t]*#[ \t]*(?P<n>[0-9]{{2}}-[0-9]{{1,2}}){_NOTHING_JOINED}",
            rf"(?<![A-Za-z])OMTL[ \t]*[-–—][ \t]*(?P<n>[0-9]{{1,4}}){_NOTHING_JOINED}",
            rf"(?<![A-Za-z])SR[ \t]+(?P<n>[0-9]{{2}}-[0-9]{{1,3}}[ \t]+Dated[ \t]+{_MONTH}"
            rf"/[0-9]{{2}}){_NOTHING_JOINED}",
        ),
    ),
    "print_date": Kind(
        "the year of a copyright line or the month of an edition",
        _patterns(
            rf"(?:©|(?<![A-Za-z])(?i:copyright)(?:[ \t]*(?:©|\([cC]\)))?)[ \t]*"
            rf"(?P<n>{_YEAR}(?:[ \t]*[-–][ \t]*{_YEAR})?){_NOTHING_JOINED}",
            rf"(?<![A-Za-z])(?:Revised|REVISED)[ \t]*:?[ \t]*(?P<n>{_MONTH}/{_YEAR})"
            rf"{_NOTHING_JOINED}(?!\s+of\b)",
            r"(?:U\.S\.C\.|C\.F\.R\.|CFR)[ \t]*§?[ \t]*[0-9]+[\w.-]*"
            rf"{_PARAGRAPHS}\s*\((?P<n>{_MONTH}/{_YEAR})\)",
        ),
    ),
    "citation_number": Kind(
        "the year of an act, or the number or day of a law in its citation",
        _patterns(
            rf"(?<![A-Za-z])(?:{_ACTS})[ \t]+of[ \t]+(?P<n>{_YEAR}){_NOTHING_JOINED}",
            rf"{_LAW},[ \t]*(?P<n>[0-9]{{1,3}}[ \t]+Stat\.[ \t]+[0-9]{{1,5}}"
            rf"(?:,[ \t]*[0-9]{{1,5}})?(?:[ \t]*\({_YEAR}\))?){_NOTHING_JOINED}",
            rf"\({_LAW},(?:[^()$%\n]{{0,60}},)?[ \t]*(?P<n>{_MONTH}/{_DAY}/{_SHORT_YEAR})\)",
        ),
    ),
    "calendar_day": Kind(
        "a printed day; the rule must state it as a date if it decides anything",
        _patterns(
            rf"(?<![\w.,/$-])(?P<n>{_MONTH}-{_DAY}-{_YEAR}){_NOTHING_JOINED}",
            r"(?<![A-Za-z])(?i:after|before|on|since|effective)[ \t]+"
            rf"(?P<n>{_MONTH}-{_DAY}-[0-9]{{2}}){_NOTHING_JOINED}",
            rf"(?<![\w.,/$-])(?P<n>{_MONTH}/{_DAY}[ \t]+through[ \t]+{_MONTH}/{_DAY})"
            + _NOTHING_JOINED,
        ),
    ),
}


# -- the numbers that a source prints as labels --------------------------------------


@dataclass(frozen=True)
class LabelNumber:
    """One number of the source that the form of a kind proves."""

    kind: str
    span: _Span
    matched: _Span
    printed: str


def printed_label_numbers(
    source_text: str, *, corpus_citation_path: str
) -> tuple[LabelNumber, ...]:
    """Every number that a module of this unit can list, in source order. The text is
    the stripped authoritative text; units outside the US have none."""

    if not _is_us(corpus_citation_path):
        return ()
    found = {
        (name, span): LabelNumber(
            name, span, matched, " ".join(source_text[slice(*span)].split())
        )
        for name, kind in KINDS.items()
        for span, matched in kind.form(source_text, corpus_citation_path)
        if not _printed_as_a_value(source_text, span)
        and not _printed_as_a_value(source_text, matched)
    }
    return tuple(sorted(found.values(), key=lambda item: (item.span, item.kind)))


# -- the module's list ---------------------------------------------------------------


def _entries(content: str) -> list[Any]:
    if "label_numbers" not in content:
        return []
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError, RecursionError):
        return []  # reported by the check that reads the module
    module = payload.get("module") if isinstance(payload, dict) else None
    entries = module.get("label_numbers") if isinstance(module, dict) else None
    if entries is None:
        return []
    return entries if isinstance(entries, list) else [entries]


def _same_number(written: object, printed: str) -> bool:
    if isinstance(written, str):
        return " ".join(written.split()) == printed
    # YAML reads `10.10` as 10.1, and `01-23` stays a string.
    return (
        type(written) in (int, float)
        and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", printed) is not None
        and float(printed) == written
    )


def _places(text: str, quote: str) -> list[_Span]:
    """Where the quote stands on word borders; white space may differ."""

    pattern = r"\s+".join(map(re.escape, quote.split()))
    return [
        match.span()
        for match in re.finditer(rf"(?<![\w.,/$-]){pattern}(?!\w)", text)
        if match.end() > match.start()
    ]


def _holds_a_value(text: str, place: _Span, labels: Iterable[LabelNumber]) -> bool:
    """A sign or word of a value, or a digit, outside the labels of the place."""

    rest = list(text[slice(*place)])
    for label in labels:
        for index in range(
            max(place[0], label.matched[0]), min(place[1], label.matched[1])
        ):
            rest[index - place[0]] = " "
    words = "".join(rest)
    return _VALUE_WORD.search(words) is not None or re.search(r"\d", words) is not None


def _judge(
    text: str, entry: object, labels: Sequence[LabelNumber]
) -> tuple[str | None, list[LabelNumber]]:
    """Why an entry doesn't hold, or None and the labels that it frees."""

    if not isinstance(entry, dict) or set(entry) != _KEYS:
        return "an entry has exactly `kind`, `number` and `quote`", []
    kind, number, quote = entry["kind"], entry["number"], entry["quote"]
    if not isinstance(kind, str) or kind not in KINDS:
        return f"`kind` is one of {', '.join(KINDS)}", []
    if not isinstance(quote, str) or not re.search(r"[^\W\d_]{2}", quote):
        return "the quote holds no word beside the number", []
    freed: list[LabelNumber] = []
    places = _places(text, quote)
    for place in places:
        fitting = [
            label
            for label in labels
            if label.kind == kind
            and place[0] <= label.span[0]
            and label.span[1] <= place[1]
            and _same_number(number, label.printed)
        ]
        if not fitting:
            return (
                "the source doesn't print this number there in the form of its kind",
                [],
            )
        if _holds_a_value(text, place, labels):
            return (
                "the quote also holds a sign or word of an amount, a percentage, a time "
                "or an age, or a number that is no label"
            ), []
        freed.extend(fitting)
    return (None, freed) if places else ("the quote doesn't stand in the source", [])


def listed_label_numbers(
    source_text: str, content: str, *, corpus_citation_path: str
) -> tuple[list[LabelNumber], list[tuple[int, object, str]]]:
    """The numbers of the entries that hold, and the other entries with the reason."""

    entries = _entries(content)
    if not entries:
        return [], []
    labels = printed_label_numbers(
        source_text, corpus_citation_path=corpus_citation_path
    )
    held: dict[LabelNumber, None] = {}
    refused = []
    for index, entry in enumerate(entries):
        reason, freed = _judge(source_text, entry, labels)
        if reason is not None:
            refused.append((index, entry, reason))
        held.update(dict.fromkeys(freed))
    if len(held) > MOST_LABEL_NUMBERS:
        reason = (
            f"the list holds more than {MOST_LABEL_NUMBERS} numbers, too many for a "
            "reviewer to see; split the unit"
        )
        return [], [(0, entries[0], reason)]
    return list(held), refused


def label_number_discharges(
    source_text: str, content: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    """The numbers that the entries of the module's list free."""

    held, _refused = listed_label_numbers(
        source_text, content, corpus_citation_path=corpus_citation_path
    )
    return tuple(
        StructuralLabelDischarge(RULE_LISTED_LABEL, label.span, label.matched)
        for label in held
    )


# -- what the encoder and the reviewer read --------------------------------------------

#: The most numbers in one advisory finding, so that a reviewer's prompt shows it whole,
#: and the most that a module can list: a prompt shows ten advisory findings.
_NUMBERS_IN_ONE_FINDING = 20
MOST_LABEL_NUMBERS = 7 * _NUMBERS_IN_ONE_FINDING


def _ready_line(text: str, label: LabelNumber, labels: Sequence[LabelNumber]) -> str:
    """A line for the module's list, or an empty text when no quote would hold."""

    low, high = max(0, label.matched[0] - 200), min(len(text), label.matched[1] + 200)
    words = [match.span() for match in re.compile(r"\S+").finditer(text, low, high)]
    # A word that the window cuts is no word.
    words = words[bool(low) : -1 if high < len(text) else None]
    inside = [
        index
        for index, (start, end) in enumerate(words)
        if start < label.matched[1] and label.matched[0] < end
    ]
    low, high = inside[0], inside[-1]
    for step in (-1, -1, 1, 1, 1):
        index = (low if step < 0 else high) + step
        if (
            0 <= index < len(words)
            # A row of dots is no word of the quote; the dash of `5500 - Vehicles` is.
            and re.search(r"[^\W\d_]|\A[-–—]\Z", text[slice(*words[index])])
            and not _holds_a_value(text, words[index], labels)
        ):
            low, high = min(low, index), max(high, index)
    number = label.printed
    entry = {
        "kind": label.kind,
        "number": int(number) if re.fullmatch(r"[1-9][0-9]*", number) else number,
        "quote": " ".join(text[words[low][0] : words[high][1]].split()),
    }
    if _judge(text, entry, labels)[0] is not None:
        return ""
    return yaml.safe_dump(
        entry,
        default_flow_style=True,
        sort_keys=False,
        allow_unicode=True,
        width=10_000,
    ).strip()


def ready_list(
    source_text: str,
    content: str,
    missing: Iterable[_Span | None],
    *,
    corpus_citation_path: str,
) -> str:
    """For the finding: the whole list of the module, with a line for each number that
    it lists already and for each missing number that has a form."""

    spans = [span for span in missing if span is not None]
    if not spans:
        return ""
    labels = printed_label_numbers(
        source_text, corpus_citation_path=corpus_citation_path
    )
    held, _refused = listed_label_numbers(
        source_text, content, corpus_citation_path=corpus_citation_path
    )
    asked = [
        label
        for label in labels
        if any(label.span[0] <= start and end <= label.span[1] for start, end in spans)
    ]
    lines = {
        line: None
        for label in labels
        if (label in held or label in asked)
        and (line := _ready_line(source_text, label, labels))
    }
    if not asked or not lines:
        return ""
    return (
        "\nThe source prints some of these numbers in the form of a label. A number that "
        "is no amount, limit, age, share or time needs no named scalar. List it with its "
        "line; leave the line out if the number states a rule:\n"
        "module:\n  label_numbers:\n" + "\n".join(f"  - {line}" for line in lines)
    )


_SITE = "axiom_encode/harness/numeric_recall_label_numbers.py:label_number_issues"
CHECK_LABEL_NUMBER_REFUSED = declare_check(
    "complete-source-unit:numeric-recall/label-number-refused",
    title="The source doesn't prove a listed label number",
    requires=(
        f"Each entry of `{FIELD}` quotes a number that the source prints in the form "
        "of the entry's kind, without a sign or word of an amount, a percentage, a "
        "time or an age."
    ),
    why=(
        "A number on this list needs no rule, so an entry without that proof could "
        "leave an amount out."
    ),
    fix=(
        "Correct the entry as the finding says. If the number is an amount, a limit, an "
        "age, a share or a time, remove the entry and name the number in a rule."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_LABEL_NUMBERS_LISTED = declare_check(
    "complete-source-unit:numeric-recall/label-numbers-listed",
    title="The module lists numbers of the source as labels",
    requires=f"No number under `{FIELD}` is an amount, a limit, an age, a share or a time.",
    why=(
        "The check proves the printed form of a listed number, not its meaning. A wrong "
        "entry would leave out law."
    ),
    fix="Read each listed number in its line. Remove an entry that is wrong.",
    cause="encoder_output",
    gate="ci",
    site=_SITE,
    # Each list that holds gives this finding, so a reviewer sees every number of it.
    enforcement="advisory",
)


def label_number_issues(
    source_text: str,
    content: str,
    *,
    corpus_citation_path: str,
    excerpt: Callable[[str, int, int], str],
) -> list[ValidationIssue]:
    """A finding for each entry that doesn't hold, and the reviewer's list."""

    held, refused = listed_label_numbers(
        source_text, content, corpus_citation_path=corpus_citation_path
    )
    issues = [
        ValidationIssue(
            f"[complete-source-unit:numeric-recall] `{FIELD}[{index}]` isn't proven: "
            f"{reason}. The number stays asked for. Entry: "
            f"`{' '.join(str(entry).split())[:300]}`.",
            check=CHECK_LABEL_NUMBER_REFUSED,
            subject=IssueSubject(
                citation=corpus_citation_path, field=f"{FIELD}[{index}]"
            ),
            expected="an entry that the source proves",
            found=reason,
        )
        for index, entry, reason in refused
    ]
    lines = [
        f"{label.printed} ({KINDS[label.kind].names}): "
        f"`{excerpt(source_text, *label.span)}`"
        for label in held
    ]
    for start in range(0, len(lines), _NUMBERS_IN_ONE_FINDING):
        part = lines[start : start + _NUMBERS_IN_ONE_FINDING]
        issues.append(
            ValidationIssue(
                "[complete-source-unit:numeric-recall] Is any of these numbers an amount, "
                f"a limit, an age, a share or a time? `{FIELD}` says that none is, so no "
                f"rule needs them. Each in its line: {'; '.join(part)}.",
                check=CHECK_LABEL_NUMBERS_LISTED,
                subject=IssueSubject(citation=corpus_citation_path, field=FIELD),
                expected="labels only",
                found=f"{len(part)} listed numbers",
            )
        )
    return issues
