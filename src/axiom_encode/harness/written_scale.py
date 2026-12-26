"""The base of a printed share or multiple: "one-third of the wages", "10 times the rate".

Such a limit lies at the product. ``printed_bases`` reads the base from the source,
whole or not at all, and ``amount_named`` finds the one amount of the module that its
words name. In every doubt they give nothing, and the check on test cases reads the
number as before. Percentages have a reader of their own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class PrintedBase:
    """The base in the source's words, and the label if it is a list item."""

    words: str
    label: str = ""


_SHARE = re.compile(
    r"one[- ]third|one[- ]half|two[- ]thirds|three[- ]quarters", re.IGNORECASE
)
_MULTIPLE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[a-z]+(?:[- ][a-z]+)*", re.IGNORECASE)
_PLAIN = re.compile(r"\s*\w(?:[\w\s'’-]*\w)?\s*")
_DETERMINER = r"(?:the|an?|any|each|no|this|that|these|those|such)"
_NOT_IN_A_SUBJECT = (
    rf"(?:{_DETERMINER}|which|who|whom|whose|he|she|it|they|and|or|nor)\b"
)
_VERB = (
    r"(?:is|are|was|were|has|have|had|must|may|shall|will|does|do|can|cannot|"
    r"qualif(?:y|ies)|appl(?:y|ies)|lives?|resides?)\b"
)
# "The tips employees are paid" is an amount, not a clause.
_SHORT_RELATIVE = (
    r"(?:[\w'’-]+\s+){0,5}?\w\w+s\s+(?:\w+s|people|persons|children|you|we)\s+" + _VERB
)
_CLAUSE = (
    rf"(?:then\s+)?(?:{_DETERMINER}\s+(?!{_SHORT_RELATIVE})"
    rf"(?:(?!{_NOT_IN_A_SUBJECT})[\w'’-]+\s+){{1,6}}?|(?:he|she|it|they)\s+){_VERB}"
)
_THAN = (
    r"(?:(?:not|no)\s+)?"
    r"(?:(?:more|less|greater|fewer|higher|lower)\s+than|at\s+(?:least|most))"
)
_COMPARISON = rf"(?:(?:(?:is|are)\s+)?{_THAN}|does\s+not\s+exceed|exceeds)\b"
# A label that goes on with an outline: "b", "bb", "iii", "12A". The first one would open
# a list, and "or" on a line of its own is no label.
_LABEL = (
    r"(?:\d{1,3}[a-z]?|"
    + "|".join(rf"{letter}{letter}?" for letter in "abcdefghijklmnopqrstuvwxyz")
    + r"|[ivxlc]{2,6})"
)
_NEXT_LABEL = (
    r"\s*(?!\(?[ia1]\)?\s)"
    rf"(?:\({_LABEL}\)\s|(?<=\n){_LABEL}[ \t]*\n)"
)
# The only places at which a base is known to end. "and the tips", ", reduced by the
# tax" or "plus" are none of them: the words stay in the base, which then names nothing
# but an amount with the same words.
_END = re.compile(
    r"[.!?](?=[\"”’')]*(?:\s|$))|"
    rf"[;,]\s*(?:(?:and|or|but)\b\s*)?(?={_NEXT_LABEL})|"
    rf":\s*(?={_NEXT_LABEL})|"
    rf";\s*(?:(?:and|or|but)\s+)?(?={_CLAUSE})|"
    rf",\s+(?={_CLAUSE})|"
    rf",?\s+(?:and|or|but)\s+(?={_COMPARISON})|"
    # "The entitlement period, in the case of the parental tax credit.", and no other case.
    r",\s+in\s+the\s+case\s+of\s+(?=(?:(?!(?:and|or)\b)[\w'’-]+\s+)*[\w'’-]+\.(?:\s|$))|"
    r",?\s+(?:if|unless)\s+(?!not\b|any\b|greater|higher|larger|more|less|lower|smaller)|"
    rf"(?P<clause>,?\s+(?:and|or)\s+(?={_CLAUSE}))",
    re.IGNORECASE,
)
# "The income is at least one-half of the wages and the tips are ..." starts a clause.
# In "a person whose income is at least one-half of the wages and the tips is ..." the
# tips belong to the base, so there "and" ends nothing.
_PREDICATE = re.compile(
    rf"(?:\b(?:is|are|was|were)\s+{_THAN}|\bdoes\s+not\s+exceed|\bexceeds)\s+$",
    re.IGNORECASE,
)
# The number stands directly behind a comparison: "at least one-half of", not "the sum
# of one-half of", "one and one-half of", "1/2 times" or "$50 more than one-half of".
_COMPARED = re.compile(
    r"\b(?:than|least|most|over|under|above|below|exceed(?:s|ing)?|equals?|"
    r"(?:equal|up)\s+to|in\s+excess\s+of)\s+$",
    re.IGNORECASE,
)
_MORE_BY = re.compile(
    r"(?:\d%?|percent|dollars?|cents?|points?|hours?|days?|weeks?|months?|years?)\s+"
    r"(?:more|less|greater|fewer|higher|lower)\s+than\s+$",
    re.IGNORECASE,
)
_RELATIVE = re.compile(r"\b(?:who|whom|whose|which|that)\b", re.IGNORECASE)
# "That amount" is the one that stands in the comparison directly before.
_COMPARED_AMOUNT = re.compile(
    r"\b(?:than|exceeds|least|most)\s+(?:the|an?)\s+"
    rf"(?P<base>(?:(?!{_NOT_IN_A_SUBJECT}|(?:of|in)\b)[\w'’-]+\s+){{1,4}}amount)"
    rf"\s*,?\s+(?:but|and)\s+{_COMPARISON}\s+$",
    re.IGNORECASE,
)
_PERIOD = r"(?:day|week|fortnight|month|quarter|year|period)s?"
_ONE_PERIOD = re.compile(rf"(?:(?:the|an?|that|each)\s+)?{_PERIOD}", re.IGNORECASE)
# "Applied three times the week before" counts.
_COUNTED_PERIOD = re.compile(
    rf"(?:[\w'’-]+\s+){{0,4}}{_PERIOD}(?:\s+(?:before|after|earlier|concerned))?",
    re.IGNORECASE,
)
_LABELS = {
    "i": "i ii iii iv v vi vii viii ix x".split(),
    "a": list("abcdefghij"),
    "A": list("ABCDEFGHIJ"),
    "1": [str(number) for number in range(1, 11)],
}


def may_have_a_base(raw: str, text: str) -> bool:
    """A quick look before the whole text is read: a share, or a number "times" something."""

    return bool(
        _SHARE.fullmatch(raw) or re.search(rf"{re.escape(raw)}\s+times\s", text, re.I)
    )


def printed_bases(text: str, start: int, end: int) -> tuple[PrintedBase, ...]:
    """Read what the share or multiple at ``text[start:end]`` is taken of.

    One base, or every item of a list ("one-third of— (i) ...: (ii) ..."). Items
    joined with "and" may be added up first, so such a list gives nothing.
    """

    raw, rest = text[start:end], text[end:]
    sentence = re.split(r"[.!?;]\s", text[:start])[-1]
    if not _COMPARED.search(sentence) or _MORE_BY.search(sentence):
        return ()
    share = _SHARE.fullmatch(raw) is not None
    if share:
        lead = re.match(r"\s+of\b", rest)
    elif _MULTIPLE.fullmatch(raw):
        lead = re.match(r"\s+times\s+(?=the\b|that\s+amount\b)", rest, re.IGNORECASE)
    else:
        lead = None
    if lead is None:
        return ()
    rest = rest[lead.end() :]
    predicate = bool(_PREDICATE.search(sentence)) and not _RELATIVE.search(sentence)
    if share and (items := _list_items(rest, predicate)) is not None:
        return items
    base = _whole_base(rest, predicate)
    if base is None:
        return ()
    if re.fullmatch(r"that\s+amount", base, re.IGNORECASE):
        compared = _COMPARED_AMOUNT.search(text[:start])
        return (PrintedBase(compared["base"]),) if compared else ()
    if (_ONE_PERIOD if share else _COUNTED_PERIOD).fullmatch(base):
        return ()
    return (PrintedBase(base),)


def _whole_base(rest: str, predicate: bool) -> str | None:
    for end in _END.finditer(rest):
        if predicate or not end["clause"]:
            base = rest[: end.start()]
            return " ".join(base.split()) if _PLAIN.fullmatch(base) else None
    return None


def _list_items(rest: str, predicate: bool) -> tuple[PrintedBase, ...] | None:
    """Every item of a list that opens here, () if one isn't certain, None if none does."""

    opening = re.match(r"\s*[—–-]{0,2}\s*\((?P<label>[ia1A])\)\s+", rest)
    bare = opening is None
    if bare:
        opening = re.match(
            r"\s*[—–-]{0,2}[ \t]*\n[ \t]*(?P<label>[ia1A])[ \t]*\n", rest
        )
    if opening is None:
        return None
    labels = _LABELS[opening["label"]]
    items: list[PrintedBase] = []
    position = opening.end()
    for label, following in zip(labels, labels[1:]):
        mark = (
            rf"\n[ \t]*{following}[ \t]*\n" if bare else rf"(?<=\s)\({following}\)\s+"
        )
        found = re.compile(mark).search(rest, position)
        if found is None:
            last = _whole_base(rest[position:], predicate)
            if last is None or not items:
                return ()
            return (*items, PrintedBase(last, label))
        item = re.fullmatch(
            r"(?P<base>.+?)(?:\s*[:;,](?:\s*or)?|\s+or)\s*",
            rest[position : found.start()],
            re.IGNORECASE | re.DOTALL,
        )
        if item is None or not _PLAIN.fullmatch(item["base"]):
            return ()
        items.append(PrintedBase(" ".join(item["base"].split()), label))
        position = found.end()
    return ()


_NUMBER_WORDS = {
    word: str(number)
    for number, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), 1
    )
}
_LINKS = frozenset({"of", "in"})
_ARTICLES = frozenset({"a", "an", "the"})


def _parts(words: Iterable[str]) -> list[tuple[str, ...]]:
    """The words between "of" and "in", without articles."""

    parts: list[list[str]] = [[]]
    for word in words:
        if word in _LINKS:
            parts.append([])
        elif word not in _ARTICLES:
            parts[-1].append(_NUMBER_WORDS.get(word, word))
    found = [tuple(part) for part in parts if part]
    # "The number of days" is the days, "the amount of the tax" is the tax.
    if len(found) > 1 and found[0] in {("number",), ("total", "number"), ("amount",)}:
        found = found[1:]
    return found


def amount_named(base: PrintedBase, names: Iterable[str]) -> str | None:
    """The only amount of the module with exactly the words of the base.

    Articles, "of" and "in" don't count, and "days in the tax year" may be called
    ``tax_year_days``. "Amount" may be left out. A period stands for its days
    (``tax_year_total_days``), so a name without them isn't its amount.
    """

    printed = _parts(re.findall(r"[^\W_]+", re.sub(r"['’]s\b", "", base.words.lower())))
    if not printed:
        return None
    # "The tax year", "a 4-month period", but not "the wages for the year".
    head = printed[0]
    period = (
        re.fullmatch(_PERIOD, head[-1])
        and head[-1] not in {"day", "days"}
        and not {"for", "during", "from", "per", "within", "on", "at"} & {*head}
    )
    if period and head[0] == "such":
        printed[0] = head[1:]
    spellings = {sum(printed, ()), sum(reversed(printed), ())}
    if not period:
        spellings |= {
            words[:-1]
            for words in spellings
            if len(words) > 1 and words[-1] == "amount"
        }

    def matches(name: str) -> bool:
        snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
        words = sum(_parts(snake.split("_")), ())
        if "days" in words:
            place = words.index("days")
            if place and words[place - 1] == "total":
                words = words[: place - 1] + words[place:]
            if period:
                place = words.index("days")
                words = words[:place] + words[place + 1 :]
        elif period:
            return False
        return words in spellings

    named = {name for name in names if matches(name)}
    return named.pop() if len(named) == 1 else None
