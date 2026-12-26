"""Numbers that a module lists as labels, and the closed forms that prove them.

Numeric recall asks a module to name each number of its source. A page also prints
numbers that state no rule: the number of a section, an appendix, a change notice.
A module lists such a number, and the check frees it::

    module:
      label_numbers:
        - kind: section_number
          number: "24.13"
          quote: "household (24.13 SNAP Lottery or Gambling Winnings)"

The list alone frees nothing. Each kind of ``KINDS`` has one form that looks for its
numbers in the source text itself, and an entry only picks from them. An entry holds
when all of this is true:

1. The quote stands in the source, on word borders, and holds a word. White space may
   differ. If it stands there more than once, each place must hold.
2. It holds the number, and the form of the kind proves that number there.
3. Nothing binds the number to a value: the guard of the other US locators
   (``_us_locator_is_bound``) looks for a sign of currency or percent and for a unit
   beside the whole form, whatever the kind.
4. The rest of the quote has no such sign or unit, and no number that is no label.

An entry that doesn't hold is a finding, and its number stays asked for. So does the
same number at its other places on the page. A list that holds is an advisory finding,
which shows a reviewer each number in its line. A list that is too long for the
reviewer's prompt frees nothing.

No form reads a sentence. A further kind is one entry in ``KINDS``, with its form:

``list_number``
    ``2. Report changes;`` where each number opens a line of the stored page. The series
    starts at 1 and has no gap, and the line above each number ends with a stop or a
    colon. No line of the series, nor the line above it, has another number or a word
    for people, a household, a size or an amount. A number inside a line never counts.
``section_number``
    ``10.1 Uniform Standards ...``: a number with a point before its title, in a
    chapter or section that the citation path or the page names. ``5500 - Vehicles``:
    the section of the path, a dash and the title. ``106 CMR 364.950 and 364.970``: a
    later section of the same part.
``part_number``
    ``Appendix 2:``, ``Attachment 3.``
``page_number``
    The page of the citation path, alone on the first or last line, when a page beside
    it carries its own number in the same place.
``notice_number``
    ``CHANGE NO. 12-18``, ``LETTER NO: 01-23``, ``Release # 26-3``, ``OMTL - 715`` and
    ``SR 26-26 Dated 10/26``.
``print_date``
    The year of a copyright line, ``Revised 10/2026``, and ``21 U.S.C. 812 (12/2018)``.
``citation_number``
    The year of an act behind its short name (``LIHEAA of 1981``), the volume, page and
    year of a session law, and the day of a law inside the brackets of its citation.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field

import yaml

from axiom_encode.checks import (
    MAX_REVIEW_ADVISORY_ISSUES,
    MAX_REVIEW_ADVISORY_MESSAGE_CHARS,
    IssueSubject,
    ValidationIssue,
    declare_check,
    neutral_text,
)
from axiom_encode.harness.numeric_recall_identifier_forms import (
    _ROW_TITLE,
    _value_follows,
)
from axiom_encode.harness.numeric_recall_structural_labels import (
    _NAMES_A_SCHEDULE_KEY,
    RULE_LISTED_LABEL,
    StructuralLabelDischarge,
    _is_us,
    _plain_text,
    _word_takes_a_number,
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

#: A list may show at most half of the advisory findings of a reviewer's prompt, so
#: that it is shown whole and leaves room for other findings.
_MOST_FINDINGS = MAX_REVIEW_ADVISORY_ISSUES // 2
#: The most entries that are read, and the most labels of a page that get a ready line.
_MOST_ENTRIES = 150


def _is_bound(text: str, matched: _Span) -> bool:
    """The guard that the other locators of a US page use, on the whole form."""

    from axiom_encode.harness.source_completeness import _us_locator_is_bound

    return _us_locator_is_bound(text, *matched) or _value_follows(text, matched[1])


# -- list numbers ------------------------------------------------------------------

_LIST_LINE = re.compile(r"[ \t]*(?P<n>[1-9][0-9]?)\.[ \t]+[\"“‘'(]?[^\W\d_]")
# What the lines of a series may not hold: people, a household, a size, an amount.
_COUNTED = re.compile(
    r"\d|[$¢£€%]|(?<![A-Za-z])(?i:"
    r"adults?|applicants?|assistance[ \t]+(?:groups?|units?)|AUs?|babies|baby|boarders?"
    r"|cases?|child|children|clients?|couples?|customers?|dependents?|elderly|families"
    r"|family|groups?|HHs?|households?|individuals?|infants?|members?|minors?|parents?"
    r"|participants?|people|persons?|recipients?|residents?|roomers?|spouses?|students?"
    r"|units?|women"
    r"|sizes?|numbers?|counts?|totals?|sums?|amounts?|limits?|levels?|rates?|standards?"
    r"|maximums?|minimums?|most|least|exceeds?|exceeding|thresholds?|shares?|per|each"
    r"|benefits?|grants?|allotments?|allowances?|deductions?|incomes?|payments?|costs?"
    r"|fees?|earnings|wages?|ages?|aged|older|younger|times|dollars?|cents?|percent"
    r"|percentage|half|third|quarter|one|two|three|four|five|six|seven|eight|nine|ten"
    r"|days?|weeks?|months?|years?|hours?|minutes?"
    r")(?![A-Za-z])"
)
_ENDED = re.compile(r"[.;:?!][)\]\"”’]?(?:[ \t]+(?i:and|or))?\s*\Z")


def _line_spans(text: str) -> list[_Span]:
    spans, start = [], 0
    for line in text.split("\n"):
        spans.append((start, start + len(line)))
        start += len(line) + 1
    return spans


def _list_number_form(text: str, path: str) -> _Found:
    lines = _line_spans(text)
    written = [index for index, span in enumerate(lines) if text[slice(*span)].strip()]
    above = dict(zip(written[1:], written))
    run: dict[int, re.Match[str]] = {}
    runs = []
    for index in written:
        match = _LIST_LINE.match(text, *lines[index])
        if match is None:
            continue
        number = int(match["n"])
        # The words above end with a stop, so none of them asks for the number.
        ended = index not in above or _ENDED.search(text, *lines[above[index]])
        if number == 1:
            run = {index: match} if ended else {}
            runs.append(run)
        elif ended and len(run) == number - 1:
            run[index] = match
        else:
            # A number that doesn't continue the series takes its proof.
            run.clear()
    for run in runs:
        if len(run) < 2:
            continue
        first, last = min(run), max(run)
        # The last item goes on to the next empty line.
        end = next(
            (i for i in range(last, len(lines)) if not text[slice(*lines[i])].strip()),
            len(lines),
        )
        block = [text[slice(*lines[above[first]])]] if first in above else []
        block += [
            text[run[i].end("n") if i in run else lines[i][0] : lines[i][1]]
            for i in range(first, end)
        ]
        if any(
            _COUNTED.search(line) or _NAMES_A_SCHEDULE_KEY.search(line)
            for line in map(_plain_text, block)
        ):
            continue
        for match in run.values():
            yield match.span("n"), (match.start("n"), match.end("n") + 1)


# -- section and page numbers --------------------------------------------------------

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
_BEFORE_WINDOW = 40
_TITLE_WORDS_READ = 3
_CODE = r"(?:C\.?[ \t]?M\.?[ \t]?R\.?|C\.?[ \t]?F\.?[ \t]?R\.?)"
_PARAGRAPHS = r"(?:\([A-Za-z0-9]{1,5}\))*"
_SAME_PART = re.compile(
    rf"(?<![\w.])[1-9][0-9]{{0,2}}[ \t]+{_CODE}[ \t]+(?P<part>[1-9][0-9]{{1,3}})\.[0-9]{{1,4}}"
    rf"{_PARAGRAPHS}(?P<rest>(?:(?:,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through)[ \t]+)"
    rf"(?P=part)\.[0-9]{{1,4}}{_PARAGRAPHS}){{1,8}}){_NOTHING_JOINED}"
)


def _title_names_a_value(text: str, start: int, title: _Span) -> bool:
    """`340.02 US Dollars`, `1.3 Conversion Factor`: a unit stands among the first
    words of the title, or they name a factor, so the number is a value."""

    from axiom_encode.harness.source_completeness import _us_locator_is_bound

    ends = [word.end() for word in re.compile(r"\S+").finditer(text, *title)]
    ends = [title[0], *ends[:_TITLE_WORDS_READ]]
    return _ROW_TITLE.search(text[title[0] : ends[-1]]) is not None or any(
        _us_locator_is_bound(text, start, end) for end in ends
    )


def _section_number_form(text: str, path: str) -> _Found:
    own = {match["n"] for match in _NAMED_CHAPTER.finditer(text)}
    for segment in path.split("/")[2:]:
        if not _PATH_PLACE.fullmatch(segment):
            own.update(_PATH_NUMBER.findall(segment.split("--")[0]))
    for match in (*_POINTED_SECTION.finditer(text), *_DASHED_SECTION.finditer(text)):
        start = match.start("n")
        # Blanks that fill the window prove nothing, so the number stays asked for.
        before = _BEFORE_SECTION.search(text, max(0, start - _BEFORE_WINDOW), start)
        if (
            match["whole"] in own
            and before is not None
            and not (before["word"] and _word_takes_a_number(before["word"]))
            and not _title_names_a_value(text, start, match.span("title"))
        ):
            yield match.span("n"), match.span("n")
    for match in _SAME_PART.finditer(text):
        start = match.start("rest")
        for number in re.finditer(r"[0-9]+\.[0-9]+", match["rest"]):
            yield (start + number.start(), start + number.end()), match.span()


def _edge_lines(text: str) -> dict[str, re.Match[str]]:
    """The first and the last line of a page that hold one whole number alone."""

    first = re.compile(r"\s*(?P<n>[1-9][0-9]{0,3})[ \t]*(?=\n)").match(text)
    last = re.compile(r"\n[ \t]*(?P<n>[1-9][0-9]{0,3})\s*\Z").search(
        text, max(0, len(text.rstrip()) - 40)
    )
    return {name: match for name, match in (("first", first), ("last", last)) if match}


def _page_number_form(text: str, path: str) -> _Found:
    place = page_document(path)
    pages = (bound_document_pages(path) or {}) if place is not None else {}
    if place is None:
        return
    for name, match in _edge_lines(text).items():
        if int(match["n"]) == place[1] and any(
            (edge := _edge_lines(pages.get(beside) or "").get(name)) is not None
            and int(edge["n"]) == beside
            for beside in (place[1] - 1, place[1] + 1)
        ):
            yield match.span("n"), match.span("n")


# -- the other kinds: whole patterns -------------------------------------------------


def _patterns(*patterns: str) -> Callable[[str, str], _Found]:
    """The form of a kind that whole patterns prove: the group `n` is the number."""

    compiled = tuple(re.compile(pattern) for pattern in patterns)

    def form(text: str, path: str) -> _Found:
        for pattern in compiled:
            for match in pattern.finditer(text):
                yield match.span("n"), match.span()

    return form


_MONTH = r"(?:0?[1-9]|1[0-2])"
_DAY = r"(?:0?[1-9]|[12][0-9]|3[01])"
_YEAR = r"(?:19|20)[0-9]{2}"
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
        "the number of an appendix or an attachment",
        _patterns(
            r"(?<![A-Za-z])(?i:appendix|attachment|exhibit)[ \t]+(?P<n>[1-9][0-9]?)"
            r"(?=[ \t]*:(?!\s*[$0-9])|\.(?=\s+[A-Z]|\s*\Z)|\))"
        ),
    ),
    "page_number": Kind("the number of the page itself", _page_number_form),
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
            rf"{_PARAGRAPHS}\s?\((?P<n>{_MONTH}/{_YEAR})\)",
        ),
    ),
    "citation_number": Kind(
        "the year of an act, or the number or day of a law in its citation",
        _patterns(
            rf"(?<![A-Za-z])(?:{_ACTS})[ \t]+of[ \t]+(?P<n>{_YEAR}){_NOTHING_JOINED}",
            rf"{_LAW},[ \t]*(?P<n>[0-9]{{1,3}}[ \t]+Stat\.[ \t]+[0-9]{{1,5}}"
            rf"(?:,[ \t]*[0-9]{{1,5}})?(?:[ \t]*\({_YEAR}\))?){_NOTHING_JOINED}",
            rf"\({_LAW},(?:[^()$%\n]{{0,60}},)?[ \t]*"
            rf"(?P<n>{_MONTH}/{_DAY}/(?:{_YEAR}|[0-9]{{2}}))\)",
        ),
    ),
}


# -- the numbers that a source prints as labels --------------------------------------


@dataclass(frozen=True)
class LabelNumber:
    """One label of the source that the form of a kind proves. Its text can hold more
    than one number: `12-18`."""

    kind: str
    span: _Span
    matched: _Span
    printed: str

    def numbers(self) -> list[str]:
        return re.findall(r"[0-9]+(?:\.[0-9]+)?", self.printed)


class _Labels:
    """The labels of a source in their order, found by their place."""

    def __init__(self, found: Iterable[LabelNumber]) -> None:
        self.all = sorted(found, key=lambda item: (item.span, item.kind))
        self._starts = [label.span[0] for label in self.all]

    def inside(self, start: int, end: int) -> list[LabelNumber]:
        low = bisect.bisect_left(self._starts, start)
        high = bisect.bisect_right(self._starts, end)
        return [label for label in self.all[low:high] if label.span[1] <= end]


def printed_label_numbers(
    source_text: str, *, corpus_citation_path: str
) -> tuple[LabelNumber, ...]:
    """Every label that a module of this unit can list, in source order. The text is
    the stripped authoritative text; units outside the US have none."""

    if not _is_us(corpus_citation_path):
        return ()
    found = {
        (name, span): LabelNumber(
            name, span, matched, " ".join(source_text[slice(*span)].split())
        )
        for name, kind in KINDS.items()
        for span, matched in kind.form(source_text, corpus_citation_path)
        if not _is_bound(source_text, matched)
    }
    return tuple(_Labels(found.values()).all)


# -- the module's list ---------------------------------------------------------------


@dataclass
class LabelList:
    """The labels that the entries of a module free, the entries that don't hold with
    the reason, and the text for a reviewer."""

    held: dict[LabelNumber, int] = field(default_factory=dict)
    refused: list[tuple[str, object, str]] = field(default_factory=list)
    messages: list[tuple[str, int]] = field(default_factory=list)


def label_entries(content: str) -> object:
    """What a module writes under the field; None for nothing or an explicit null."""

    if "label_numbers" not in content:
        return None
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError, RecursionError):
        return None  # reported by the check that reads the module
    module = payload.get("module") if isinstance(payload, dict) else None
    return module.get("label_numbers") if isinstance(module, dict) else None


def _same_number(written: object, printed: str) -> bool:
    if isinstance(written, str):
        return " ".join(written.split()) == printed
    # YAML reads `10.10` as 10.1, and `01-23` stays a string.
    return (
        type(written) in (int, float)
        and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", printed) is not None
        and float(printed) == written
    )


def _places(text: str, quote: str) -> Iterator[_Span]:
    """Where the quote stands on word borders; white space may differ."""

    pattern = r"\s+".join(map(re.escape, quote.split()))
    for match in re.finditer(rf"(?<![\w.,/$-]){pattern}(?!\w)", text):
        yield match.span()


_NUMBER_OR_AGE = re.compile(
    r"\d|[¢£€]|(?<![A-Za-z])(?i:ages?|aged|old|older|younger)(?![A-Za-z])"
)


def _holds_a_value(text: str, place: _Span, labels: _Labels) -> bool:
    """A sign or word of a value, or a digit, outside the labels of the place."""

    from axiom_encode.harness.source_completeness import _US_LOCATOR_QUANTITY_WORD

    rest = list(text[slice(*place)])
    # A form is at most a citation long, so a label further off can't reach in.
    for label in labels.inside(place[0] - 200, place[1] + 200):
        low = max(place[0], label.matched[0])
        high = max(low, min(place[1], label.matched[1]))
        rest[low - place[0] : high - place[0]] = " " * (high - low)
    words = "".join(rest)
    return (
        _US_LOCATOR_QUANTITY_WORD.search(words) is not None
        or _NUMBER_OR_AGE.search(words) is not None
    )


def _judge(
    text: str, entry: object, labels: _Labels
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
    for place in _places(text, quote):
        fitting = [
            label
            for label in labels.inside(*place)
            if label.kind == kind and _same_number(number, label.printed)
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
    return (None, freed) if freed else ("the quote doesn't stand in the source", [])


def read_label_list(
    source_text: str, content: str, *, corpus_citation_path: str
) -> LabelList:
    """Judge each entry of the module's list against the source."""

    entries = label_entries(content)
    result = LabelList()
    if entries is None or entries == []:
        return result
    if not isinstance(entries, list) or len(entries) > _MOST_ENTRIES:
        reason = f"`{FIELD}` is a list of at most {_MOST_ENTRIES} entries"
        result.refused.append((FIELD, entries, reason))
        return result
    labels = _Labels(
        printed_label_numbers(source_text, corpus_citation_path=corpus_citation_path)
    )
    for index, entry in enumerate(entries):
        reason, freed = _judge(source_text, entry, labels)
        earlier = [result.held[label] for label in freed if label in result.held]
        if reason is None and earlier:
            reason = f"it names a number that entry [{earlier[0]}] names already"
        if reason is not None:
            result.refused.append((f"{FIELD}[{index}]", entry, reason))
            continue
        result.held.update(dict.fromkeys(freed, index))
    messages = _reviewer_messages(source_text, result.held)
    if messages is None:
        count = sum(len(label.numbers()) for label in result.held)
        reason = (
            f"the list frees {count} numbers, more than a reviewer's prompt can show; "
            "name some in rules or split the unit"
        )
        return LabelList(refused=[(FIELD, entries, reason)])
    result.messages = messages
    return result


def label_number_discharges(
    source_text: str, content: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    """The numbers that the entries of the module's list free."""

    found = read_label_list(
        source_text, content, corpus_citation_path=corpus_citation_path
    )
    return tuple(
        StructuralLabelDischarge(RULE_LISTED_LABEL, label.span, label.matched)
        for label in found.held
    )


# -- what the encoder and the reviewer read --------------------------------------------


def _reviewer_messages(
    text: str, held: Iterable[LabelNumber]
) -> list[tuple[str, int]] | None:
    """The question with each freed number in its line and at its place, in parts that
    a reviewer's prompt shows whole, and how many numbers each part holds. None when
    the list is too long for that."""

    from axiom_encode.harness.source_completeness import _numeric_recall_excerpt

    question = (
        "[complete-source-unit:numeric-recall] Is any of these numbers an amount, a "
        f"limit, an age, a share or a time? `{FIELD}` says that none is, so no rule "
        "needs them. Each in its line: "
    )
    room = MAX_REVIEW_ADVISORY_MESSAGE_CHARS - len(question) - 40
    parts: list[tuple[list[str], int]] = []
    used = room
    for label in sorted(held, key=lambda item: item.span):
        numbers = label.numbers()
        line = (
            f"{' and '.join(numbers)} ({KINDS[label.kind].names}, characters "
            f"{label.span[0]}:{label.span[1]}): "
            f"`{_numeric_recall_excerpt(text, *label.span)}`"
        )
        # The prompt writes a message as plain text, which can make it longer.
        size = len(neutral_text(line, 10 * len(line))) + 2
        if used + size > room:
            if len(parts) == _MOST_FINDINGS:
                return None
            parts.append(([], 0))
            used = 0
        used += size
        parts[-1][0].append(line)
        parts[-1] = (parts[-1][0], parts[-1][1] + len(numbers))
    return [
        (f"{question}{'; '.join(lines)}. (Part {index} of {len(parts)}.)", count)
        for index, (lines, count) in enumerate(parts, start=1)
    ]


def _ready_line(
    text: str, label: LabelNumber, labels: _Labels
) -> tuple[str, list[LabelNumber]] | None:
    """A line for the module's list and the labels that it frees, or None when no quote
    would hold."""

    low, high = max(0, label.matched[0] - 200), min(len(text), label.matched[1] + 200)
    words = [match.span() for match in re.compile(r"\S+").finditer(text, low, high)]
    # A word that the window cuts is no word.
    if words and low and not text[low - 1].isspace():
        words = words[1:]
    if words and high < len(text) and not text[high].isspace():
        words = words[:-1]
    inside = [
        index
        for index, (start, end) in enumerate(words)
        if start < label.matched[1] and label.matched[0] < end
    ]
    if not inside:
        return None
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
    reason, freed = _judge(text, entry, labels)
    if reason is not None:
        return None
    line = yaml.safe_dump(
        entry,
        default_flow_style=True,
        sort_keys=False,
        allow_unicode=True,
        width=10_000,
    ).strip()
    return line, freed


def ready_list(
    source_text: str,
    content: str,
    missing: Iterable[_Span | None],
    *,
    corpus_citation_path: str,
) -> str:
    """For the finding: the whole list of the module, with a line for each number that
    it lists already and for each missing number that has a form. A page with more
    labels than a list can hold gets none."""

    spans = [span for span in missing if span is not None]
    if not spans:
        return ""
    labels = _Labels(
        printed_label_numbers(source_text, corpus_citation_path=corpus_citation_path)
    )
    if not labels.all or len(labels.all) > _MOST_ENTRIES:
        return ""
    held = read_label_list(
        source_text, content, corpus_citation_path=corpus_citation_path
    ).held
    asked = {
        label
        for label in labels.all
        if any(label.span[0] <= start and end <= label.span[1] for start, end in spans)
    }
    lines: list[str] = []
    freed: set[LabelNumber] = set()
    for label in labels.all:
        if label in freed or not (label in held or label in asked):
            continue
        ready = _ready_line(source_text, label, labels)
        # A second entry for the same number would not hold.
        if ready is not None and freed.isdisjoint(ready[1]):
            lines.append(ready[0])
            freed.update(ready[1])
    if freed.isdisjoint(asked):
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
    source_text: str, content: str, *, corpus_citation_path: str
) -> list[ValidationIssue]:
    """The reviewer's list, and a finding for each entry that doesn't hold."""

    found = read_label_list(
        source_text, content, corpus_citation_path=corpus_citation_path
    )
    issues = [
        ValidationIssue(
            message,
            check=CHECK_LABEL_NUMBERS_LISTED,
            subject=IssueSubject(citation=corpus_citation_path, field=FIELD),
            expected="labels only",
            found=f"{count} listed numbers",
        )
        for message, count in found.messages
    ]
    issues.extend(
        ValidationIssue(
            f"[complete-source-unit:numeric-recall] `{place}` isn't proven: {reason}. "
            f"The number stays asked for. Written: "
            f"`{' '.join(str(entry).split())[:300]}`.",
            check=CHECK_LABEL_NUMBER_REFUSED,
            subject=IssueSubject(citation=corpus_citation_path, field=place),
            expected="an entry that the source proves",
            found=reason,
        )
        for place, entry, reason in found.refused
    )
    return issues


def only_adds_entries(before: str, after: str) -> bool:
    """Whether `after` lists all that `before` lists, and more."""

    old, new = label_entries(before) or [], label_entries(after) or []
    return (
        isinstance(old, list)
        and isinstance(new, list)
        and all(entry in new for entry in old)
        and len(new) > len(old)
    )
