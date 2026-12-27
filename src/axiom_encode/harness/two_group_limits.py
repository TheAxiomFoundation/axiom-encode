"""Tie two printed limits to the households they are printed for.

"Resources will not exceed $A, except that, for a household with C, they will not
exceed $B" prints one limit for each kind of household. This module compares two
independent readings:

- The cases. H is a yes/no of the module, C as a fact or as a rule. Among cases that
  are equal but for one amount, an answer turns at a printed limit when one case lies
  exactly on it and the other beyond, with no other limit of the module between. The
  cases show which limit H has when some answer turns at one limit with H, and at the
  other without H, while all other facts stay the same. A Money rule that only picks
  one of the two amounts by yes/no facts shows it by its value. What the answer is
  called, and which of its values allows something, plays no part.
- The words. Each limit has a part of its own: one of two neighbouring sentences, or
  one side of the only connector between the two amounts. Every meaningful word of H's
  name stands in one part, or in both with "without" in one of them.

Where both agree, and the answer turns on the printed side of both limits ("not exceed":
between the limit and more), each limit counts as exercised, and a condition of these
sentences counts as shown if two cases also differ in H alone. Where they plainly disagree, the module is refused, and also where
the words are plain and no cases show the limits; the finding then names the cases.
Where one of them leaves a doubt, nothing changes and the reviewer gets a question.
"""

from __future__ import annotations

import contextlib
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from itertools import combinations, permutations
from typing import Any

from . import source_completeness as sc

_AMOUNT = re.compile(
    r"(?<![\w.,])[$£€]\s?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\d%]|,\d|\.\d)"
)
_NUMBER = re.compile(r"(?<![\w.])\d[\d_]*(?:\.\d+)?(?![\w.])")
_NAME = re.compile(r"[A-Za-z_]\w*")
_SENTENCE_END = re.compile(
    r"[.!?][\"”’)]*\s+(?=[\"“(]?[A-Z0-9$£€])|\n\s*\n|\n(?=\s*(?:\(\w{1,4}\)|[-•*]\s))"
)
_CONNECTOR = re.compile(
    r"[,;]\s*(?:except(?:\s+that)?|but|however|while|whereas)\b|;", re.IGNORECASE
)
_A = r"[$£€]\s?[\d,]+(?:\.\d+)?"
_MORE = r"(?:more|greater|higher)\s+than"
# Each limit phrase with its amount: the most that is allowed, or the least that is
# asked for.
_LIMITS = {
    "most": re.compile(
        r"\b(?:(?:will|may|must|shall|can|do|does|should|would)\s*not\s+(?:exceed|be\s+"
        rf"{_MORE})|(?:is|are|be)\s+(?:not\s+{_MORE}|within)|(?:no|not)\s+{_MORE}|"
        rf"{_MORE}|exceeds?|at\s+most|up\s+to|above|over|(?:limit|maximum)"
        r"(?:\s+amount)?\s+(?:is|of|will\s+be|shall\s+be))\s+"
        rf"{_A}|{_A}\s+or\s+(?:less|under)\b",
        re.I,
    ),
    "least": re.compile(
        r"\b(?:at\s+least|(?:no\s+|not\s+(?:be\s+)?)?less\s+than|below|under|"
        r"minimum(?:\s+amount)?\s+(?:is|of|will\s+be|shall\s+be))\s+"
        rf"{_A}|{_A}\s+or\s+(?:more|over)\b",
        re.I,
    ),
}
_BARE = re.compile(rf"\s*(?:that\s+)?(?:only\s+)?{_A}(?=\s+(?:for|if|when)\b)", re.I)
# "$1,000 per person" is no limit of a household.
_RATE = re.compile(
    r"\s*(?:per\b|a\s+(?:person|member|head)\b|(?:for\s+)?(?:each|every)\b|times\b|"
    r"multiplied\b|plus\b|thousand\b|million\b|[x×]\s)",
    re.I,
)
_NEGATIVE = re.compile(
    r"\b(?:without|no|not|never|neither|nor|none|cannot|unless|except|excluding|"
    r"exempt\w*|other\s+than|rather\s+than|instead\s+of|regardless|fail\w*|lack\w*|"
    r"disregard\w*|former\w*|previous\w*|until|before|prior\s+to|raised|increased)\b",
    re.I,
)
_WITHOUT = (
    r"\b(?:without|with\s+no|(?:does|do)\s+not\s+(?:include|have|contain))\s+"
    r"(?:(?!with\b|but\b|that\b|who\b|whose\b)[\w-]+\s+){0,6}?"
)
_PLAIN = frozenset(
    "a an and any applicant applies are at contains family had has have having "
    "household households in includes individual is its least member members of one "
    "or person persons that the there unit where which who with".split()
)
_TURNED = frozenset(("no", "not", "without"))
_SAME = {
    "elderly": r"elderly|age[d]?\s+6[0-9]\s+(?:years\s+)?or\s+(?:older|over)|"
    r"6[0-9]\s+years\s+(?:of\s+age|old)\s+or\s+(?:older|over)",
    "aged": r"aged?",
}
# A formula that only picks: names, numbers, brackets and these words.
_PICKING = re.compile(r"[\w.\s:()]+")
_PICKING_WORDS = frozenset(("if", "else", "and", "or", "not"))


@dataclass(frozen=True)
class _Part:
    """The own part of one limit; ``rest`` is its text without the limit phrase."""

    amount: Decimal
    side: str
    rest: str
    words: str
    start: int
    end: int


@dataclass(frozen=True)
class Reading:
    """One fact with the limit of a yes and the limit of a no.

    For a fact that is no yes/no, ``values`` holds the two values instead. ``turns``
    holds the limits where an answer turns, and whether the limit is the lower case.
    """

    name: str
    with_it: Decimal
    without: Decimal
    places: tuple[tuple[_Part, _Part], ...]
    cases: tuple[str, ...] = ()
    values: tuple[Any, Any] = ("yes", "no")
    turns: frozenset[tuple[Decimal, bool]] = frozenset()
    source_text: str = ""

    def is_exact(self) -> bool:
        """Whether an answer turns at both limits, and only on the printed side."""

        return bool(self.places) and all(
            self.turns == {(part.amount, part.side == "most") for part in place}
            for place in self.places
        )


@dataclass
class TwoGroupLimits:
    """What the cases and the words say about each pair of limits."""

    agreed: list[Reading] = field(default_factory=list)
    against: list[Reading] = field(default_factory=list)
    unclear: list[Reading] = field(default_factory=list)
    unshown: list[Reading] = field(default_factory=list)
    toggled: set[str] = field(default_factory=set)

    def conditions_left(self, missing: Sequence[Any]) -> tuple[Any, ...]:
        """The conditions that the agreed limits don't show."""

        shown = [
            reading
            for reading in self.agreed
            if reading.name in self.toggled and reading.is_exact()
        ]
        return tuple(
            branch
            for branch in missing
            if not any(
                _states_only(branch, place, reading.name)
                for reading in shown
                for place in reading.places
            )
        )

    def exercise(self, branch: Any, boundary: Any) -> bool:
        """Whether the cases lie on this printed limit and beyond it, as printed."""

        at = branch.start + boundary.start
        return any(
            part.start <= at < part.end and float(part.amount) == float(boundary.value)
            for reading in self.agreed
            if reading.is_exact()
            for place in reading.places
            for part in place
        )


def read_two_group_limits(
    payload: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    source_text: str,
) -> TwoGroupLimits:
    """Compare the cases with the words for every two limits the module holds."""

    result = TwoGroupLimits()
    rules = {
        str(rule.get("name")): rule
        for rule in payload.get("rules") or ()
        if isinstance(rule, Mapping)
    }
    used = _module_numbers(rules.values())
    printed = {value for _match, value in _amounts(source_text) if value in used}
    if len(printed) < 2:
        return result
    yes_no = {
        str(item.get("name"))
        for item in (*(payload.get("inputs") or ()), *rules.values())
        if isinstance(item, Mapping)
        and item.get("dtype") in ("Boolean", "Judgment")
        and item.get("kind") != "parameter"
    }
    places = _places(source_text, printed)
    unread = any(_read_case(case) is None for case in cases)
    shown, loose, doubted, result.toggled = _shown_limits(rules, yes_no, printed, cases)
    # An age, a number of members: no word says which of its values is meant.
    moved = _limits_by_value(printed, cases) if places else {}
    for pair in sorted({*places, *(frozenset(key[1:]) for key in shown)}, key=sorted):
        spots = tuple(places.get(pair, ()))
        readings = [
            Reading(*key, spots, tuple(found.cases), turns=frozenset(found.turns))
            for key, found in shown.items()
            if set(key[1:]) == pair
        ]
        agreed, against = [], []
        for reading in readings:
            words = _limit_in_words(reading.name, spots, yes_no)
            turned = (reading.name, reading.without, reading.with_it)
            if words is None or turned in shown or reading.name in doubted:
                continue
            (agreed if words == reading.with_it else against).append(reading)
        if agreed and not against:
            result.agreed += agreed
        elif against and not agreed:
            result.against.append(against[0])
        elif readings:
            reading = (against or readings)[0]
            result.unclear.append(replace(reading, source_text=source_text))
        elif pair in moved:
            result.unclear.append(replace(moved[pair], places=spots))
        else:
            named = {
                name: words
                for name in sorted(_deciding(rules, yes_no, pair))
                if (words := _limit_in_words(name, spots, yes_no)) is not None
            }
            # Cases that also differ in other facts prove nothing, but they may fit.
            turns = {name: (loose[name, True], loose[name, False]) for name in named}
            fits = [n for n in named if turns[n] == ({named[n]}, pair - {named[n]})]
            open_names = [name for name in named if unread or all(turns[name])]
            if named and not fits:
                name = (open_names or list(named))[0]
                told = result.unclear if open_names else result.unshown
                (other,) = pair - {named[name]}
                told.append(Reading(name, named[name], other, spots))
    return result


# The words


def _amounts(
    text: str, start: int = 0, end: int | None = None
) -> list[tuple[re.Match[str], Decimal]]:
    return [
        (match, Decimal(match[1].replace(",", "") + (match[2] or "")))
        for match in _AMOUNT.finditer(text, start, len(text) if end is None else end)
    ]


def _places(
    text: str, printed: set[Decimal]
) -> dict[frozenset[Decimal], list[tuple[_Part, _Part]]]:
    """Where two limits are printed, each in a part of its own."""

    ends = [match.end() for match in _SENTENCE_END.finditer(text)]
    sentences = [
        (start, end, _amounts(text, start, end))
        for start, end in zip((0, *ends), (*ends, len(text)))
    ]
    spans = []
    for index, (start, end, amounts) in enumerate(sentences):
        if len(amounts) == 2:
            gap = amounts[0][0].end(), amounts[1][0].start()
            links = list(_CONNECTOR.finditer(text, *gap))
            if len(links) == 1:
                spans.append(((start, links[0].start()), (links[0].end(), end)))
        elif len(amounts) == 1 and index and len(sentences[index - 1][2]) == 1:
            spans.append((sentences[index - 1][:2], (start, end)))
    found = defaultdict(list)
    for first_span, second_span in spans:
        first = _part(text, *first_span)
        second = first and _part(text, *second_span, leaning_on=first.side)
        if (
            first
            and second
            and first.side == second.side
            and first.amount != second.amount
            and {first.amount, second.amount} <= printed
        ):
            found[frozenset((first.amount, second.amount))].append((first, second))
    return found


def _part(text: str, start: int, end: int, *, leaning_on: str = "") -> _Part | None:
    """Read the one limit phrase of a part, with the amount in it."""

    part = text[start:end]
    ((_match, amount),) = _amounts(part)
    phrases = [
        (side, match) for side in _LIMITS for match in _LIMITS[side].finditer(part)
    ]
    if not phrases and leaning_on and (bare := _BARE.match(part)):
        phrases = [(leaning_on, bare)]
    if len(phrases) != 1 or _RATE.match(part, phrases[0][1].end()):
        return None
    side, phrase = phrases[0]
    rest = f"{part[: phrase.start()]} | {part[phrase.end() :]}"
    return _Part(
        amount,
        side,
        " ".join(rest.split()),
        " ".join(part.split()).lstrip(",; "),
        start,
        end,
    )


def _limit_in_words(
    name: str, places: Sequence[tuple[_Part, _Part]], yes_no: Iterable[str]
) -> Decimal | None:
    """The limit that the words give to a yes of ``name``; none in any doubt."""

    limits = set()
    for one, two in places:
        first, second = _sign(one.rest, name), _sign(two.rest, name)
        if first is None or second is None or first == second:
            return None
        for part, sign, other in ((one, first, two), (two, second, one)):
            # A part that doesn't speak of this group must speak of everybody else.
            if not sign and any(
                _sign(part.rest, item) and _sign(other.rest, item) == 0
                for item in yes_no
            ):
                return None
        limits.add((one if first > second else two).amount)
    return limits.pop() if len(limits) == 1 else None


def _sign(text: str, name: str) -> int | None:
    """1 if ``text`` speaks of a yes of ``name``, -1 of a no, 0 of neither."""

    tokens = [token for token in name.lower().split("_") if token]
    turned = [token for token in tokens if token in _TURNED]
    words = [token for token in tokens if token not in _PLAIN and token not in _TURNED]
    patterns = [
        rf"\b(?:{_SAME.get(word, re.escape(word) + chr(92) + 'w*')})" for word in words
    ]
    found = [re.search(pattern, text, re.I) is not None for pattern in patterns]
    negative = _NEGATIVE.findall(text)
    if not words or len(turned) > 1 or len(negative) > 1:
        return None
    if not any(found):
        return None if negative else 0
    if not all(found):
        return None
    if negative and not all(
        re.search(_WITHOUT + pattern, text, re.I) for pattern in patterns
    ):
        return None
    return -1 if bool(negative) != bool(turned) else 1


def against_message(reading: Reading) -> str:
    """Why the module is refused: both limits, their words and the cases."""

    return (
        "[complete-source-unit:tests] The source prints one limit for each of two "
        f"groups: {_quoted(reading)}. By these words {_plain(reading.without)} is the "
        f"limit with a yes of `{reading.name}`, and {_plain(reading.with_it)} the one "
        f"without. The cases {_listed(reading)} give {_plain(reading.with_it)} to a yes "
        f"and {_plain(reading.without)} to a no. Compare the rule, its two limits and "
        "the cases with the source, and give each group its own limit."
    )


def unclear_message(reading: Reading) -> str:
    """A question for the reviewer, without an answer."""

    if reading.cases:
        cases = (
            f"In the cases {_listed(reading)}, {_plain(reading.with_it)} goes with "
            f"`{reading.name}: {reading.values[0]}` and {_plain(reading.without)} with "
            f"`{reading.name}: {reading.values[1]}`."
        )
    else:
        cases = f"The cases don't settle which one goes with `{reading.name}`."
    return (
        "[complete-source-unit:tests] The source prints two limits: "
        f"{_quoted(reading)}. {cases} For which group does the source print each "
        "limit, and does the rule give it to that group?"
    )


def unshown_message(reading: Reading) -> str:
    """The four cases that show which limit each group has."""

    with_it, without = _plain(reading.with_it), _plain(reading.without)
    return (
        "[complete-source-unit:tests] The source prints one limit for each of two "
        f"groups: {_quoted(reading)}. No cases show which one the rule uses for a yes "
        f"of `{reading.name}`. Add four cases of one period that assert the answer and "
        f"differ only in the amount and `{reading.name}`: with a no, one at {without} "
        f"and one just beyond it; with a yes, one at {with_it} and one just beyond it."
    )


def _plain(amount: Decimal) -> str:
    return f"{amount:,f}"


def _listed(reading: Reading) -> str:
    names = [f"`{name}`" for name in reading.cases[:4]]
    return ", ".join(names) + (" and others" if len(reading.cases) > 4 else "")


def _quoted(reading: Reading) -> str:
    """Both limits, each with the words of its own part."""

    if not reading.places:
        # No part of its own: the text around the first print of each amount.
        return " and ".join(
            f"{_plain(amount)} in `{_around(reading.source_text, amount)}`"
            for amount in (reading.with_it, reading.without)
        )
    return " and ".join(
        f"{_plain(part.amount)} in `"
        f"{sc._bounded_source_feedback_excerpt(part.words, limit=260)}`"
        for part in reading.places[0]
    )


def _around(text: str, amount: Decimal) -> str:
    at = next(match for match, value in _amounts(text) if value == amount)
    words = text[max(0, at.start() - 150) : at.end() + 90].replace("`", "'")
    return " ".join(words.split())


def _states_only(branch: Any, place: tuple[_Part, _Part], name: str) -> bool:
    """Whether a condition holds nothing but these limits and this yes/no."""

    one, two = place
    if not (one.start < branch.end and branch.start < two.end):
        return False
    for cue in sc._source_exception_or_applicability_matches(branch.text):
        at = branch.start + cue.start()
        if one.end <= at < two.start:
            continue
        clause = re.split(r"[,;.](?!\d)", branch.text[cue.end() :], maxsplit=1)[0]
        if not _amounts(clause) and not _sign(clause, name):
            return False
    return True


# The cases


@dataclass(frozen=True)
class _Case:
    name: str
    period: str
    facts: dict[tuple[str, ...], Any]
    answers: dict[tuple[str, ...], Any]

    def yes_or_no(self, key: tuple[str, ...]) -> bool | None:
        value = self.facts.get(key, self.answers.get(key))
        return value if isinstance(value, bool) else None


@dataclass
class _Shown:
    """The cases that show something, and the limits where an answer turns."""

    cases: dict[str, None] = field(default_factory=dict)
    turns: set[tuple[Decimal, bool]] = field(default_factory=set)

    def add(self, cases: Iterable[str], turns: Iterable[tuple[Decimal, bool]]) -> None:
        self.cases.update(dict.fromkeys(cases))
        self.turns.update(turns)


def _read_case(case: Mapping[str, Any]) -> _Case | None:
    inputs, outputs = case.get("input"), case.get("output")
    if (
        case.get("tables")
        or not isinstance(inputs, Mapping)
        or not isinstance(outputs, Mapping)
    ):
        return None
    return _Case(
        str(case.get("name") or "<unnamed>"),
        sc._normalized_case_period(dict(case)),
        dict(_leaves(inputs)),
        dict(_leaves(outputs)),
    )


def _leaves(value: Any, path: tuple[str, ...] = ()) -> Iterable[tuple[Any, Any]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(item, (*path, str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, (*path, str(index)))
    else:
        truth = sc._boolean_value(value)
        yield path, _decimal(value) if truth is None else truth


def _decimal(value: Any) -> Any:
    if isinstance(value, (int, float)):
        with contextlib.suppress(InvalidOperation):
            return Decimal(str(value))
    return value


def _short(path: tuple[str, ...]) -> str:
    """The name of a fact or an answer: ``...#input.has_older`` is ``has_older``."""

    key = next(part for part in reversed(path) if not part.isdigit())
    return key.rsplit("#", 1)[-1].removeprefix("input.")


def _module_numbers(rules: Iterable[Mapping[str, Any]]) -> set[Decimal]:
    found = set()
    for rule in rules:
        for path, value in _leaves(rule.get("versions") or []):
            if isinstance(value, Decimal) and "values" in path:
                found.add(value)
            elif path[-1] == "formula":
                found |= {
                    Decimal(number.replace("_", ""))
                    for number in _NUMBER.findall(str(value))
                }
    return found


def _formulas(rule: Mapping[str, Any]) -> list[str]:
    return [
        sc._mask_formula_comments(str(version["formula"]))
        for version in rule.get("versions") or ()
        if isinstance(version, Mapping) and version.get("formula") is not None
    ]


def _reads(name: str, rules: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """Every name that a rule reaches, with its own."""

    found, open_names = set(), [name]
    while open_names:
        if (item := open_names.pop()) not in found:
            found.add(item)
            for formula in _formulas(rules.get(item, {})):
                open_names += _NAME.findall(formula)
    return found


def _deciding(
    rules: Mapping[str, Mapping[str, Any]], yes_no: set[str], pair: frozenset[Decimal]
) -> set[str]:
    """Every yes/no that a rule reads beside one of the two limits."""

    found = set()
    for name in rules:
        reads = _reads(name, rules)
        if pair & _module_numbers(rules[item] for item in reads if item in rules):
            found |= (reads - {name}) & yes_no
    return found


def _shown_limits(
    rules: Mapping[str, Mapping[str, Any]],
    yes_no: set[str],
    printed: set[Decimal],
    cases: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[tuple[str, Decimal, Decimal], _Shown],
    dict[tuple[str, bool], set[Decimal]],
    set[str],
    set[str],
]:
    """Which limit a yes and a no have, in doubt or not, and which of them toggle.

    The first result has the keys (name, limit with it, limit without it). The second
    has every limit where an answer turns with a yes or a no, whatever else differs.
    """

    read = [view for case in cases if (view := _read_case(case)) is not None]
    selectors = sorted(
        {
            key
            for case in read
            for key, value in (*case.facts.items(), *case.answers.items())
            if isinstance(value, bool)
        }
    )
    reads = {key: _reads(_short(key), rules) for key in selectors}
    shown: dict[tuple[str, Decimal, Decimal], _Shown] = defaultdict(_Shown)
    loose: dict[tuple[str, bool], set[Decimal]] = defaultdict(set)
    doubted: set[str] = set()
    toggles: set[tuple[str, tuple[str, ...]]] = set()
    turning: set[tuple[str, ...]] = set()
    # {(selector, all other facts): {answer: {yes or no: ({turns at}, {stays at})}}}
    groups: dict[Any, Any] = defaultdict(
        lambda: defaultdict(lambda: {True: (set(), set()), False: (set(), set())})
    )
    seen: dict[Any, _Shown] = defaultdict(_Shown)
    for path, one, two in _one_fact_apart(read):
        for key in selectors:
            if {one.yes_or_no(key), two.yes_or_no(key)} == {True, False}:
                toggles |= {
                    (_short(key), answer)
                    for answer, value in one.answers.items()
                    if answer != key and two.answers.get(answer, value) != value
                }
        turn = _crossed_limit(one, two, printed)
        if turn is None:
            continue
        for key in selectors:
            truth = one.yes_or_no(key)
            if (
                truth is None
                or two.yes_or_no(key) != truth
                or key == path
                or _short(path) in reads[key]
            ):
                continue
            others = frozenset(
                item
                for item in one.facts.items()
                if item[0] not in (path, key) and _short(item[0]) not in reads[key]
            )
            group = key, path, one.period, others
            for answer, value in one.answers.items():
                after = two.answers.get(answer)
                if (
                    answer != key
                    and isinstance(value, bool)
                    and isinstance(after, bool)
                ):
                    groups[group][answer][truth][value == after].add(turn[0])
                    if value != after:
                        turning.add(answer)
                        loose[_short(key), truth].add(turn[0])
                        seen[group].add((one.name, two.name), (turn,))
    for group, answers in groups.items():
        name = _short(group[0])
        found = set()
        for sides in answers.values():
            (yes, _), (no, _) = sides[True], sides[False]
            if yes and no and yes != no:
                if len(yes) == len(no) == 1:
                    found.add((*yes, *no))
                else:
                    doubted.add(name)
        # One rule for each group: each turns at its own limit, and only there.
        for one, two in permutations(answers.values(), 2):
            (yes, _), (_, no_stays) = one[True], one[False]
            (no, _), (_, yes_stays) = two[False], two[True]
            if (
                len(yes) == len(no) == 1
                and yes != no
                and not one[False][0]
                and not two[True][0]
                and yes <= no_stays
                and no <= yes_stays
            ):
                found.add((*yes, *no))
        for limits in found:
            shown[name, *limits].add(seen[group].cases, seen[group].turns)
    picking = set()
    for rule, name, limits, case_names in _picked_amounts(rules, yes_no, printed, read):
        picking.add(rule)
        shown[name, *limits].add(case_names, ())
    toggled = {
        name
        for name, answer in toggles
        if answer in turning or _short(answer) in picking
    }
    return shown, loose, doubted, toggled


def _limits_by_value(
    printed: set[Decimal], cases: Sequence[Mapping[str, Any]]
) -> dict[frozenset[Decimal], Reading]:
    """Two limits that one fact, which is no yes/no, moves an answer between."""

    read = [view for case in cases if (view := _read_case(case)) is not None]
    keys = sorted(
        {
            key
            for case in read
            for key, value in case.facts.items()
            if not isinstance(value, bool)
        }
    )
    # {(fact, answer, all other facts): {value of the fact: ({turns at}, cases)}}
    groups: dict[Any, Any] = defaultdict(lambda: defaultdict(lambda: (set(), {})))
    for path, one, two in _one_fact_apart(read):
        if (turn := _crossed_limit(one, two, printed)) is None:
            continue
        for answer, value in one.answers.items():
            if not isinstance(value, bool) or two.answers.get(answer, value) == value:
                continue
            for key in keys:
                if key != path and key in one.facts:
                    others = frozenset(
                        item for item in one.facts.items() if item[0] not in (path, key)
                    )
                    group = groups[key, path, answer, one.period, others]
                    limits, names = group[one.facts[key]]
                    limits.add(turn[0])
                    names.update({one.name: None, two.name: None})
    found = {}
    for (key, *_rest), sides in groups.items():
        for (value, (yes, names)), (other, (no, more)) in combinations(
            sides.items(), 2
        ):
            if len(yes) == len(no) == 1 and yes != no:
                found.setdefault(
                    frozenset(yes | no),
                    Reading(
                        _short(key),
                        *yes,
                        *no,
                        places=(),
                        cases=(*names, *more),
                        values=(value, other),
                    ),
                )
    return found


def _one_fact_apart(
    cases: Sequence[_Case],
) -> Iterable[tuple[tuple[str, ...], _Case, _Case]]:
    """Every two cases of one period that differ in exactly one fact."""

    for path in sorted({path for case in cases for path in case.facts}):
        if len({case.facts.get(path) for case in cases}) < 2:
            continue
        alike = defaultdict(list)
        for case in cases:
            if path in case.facts:
                rest = frozenset(item for item in case.facts.items() if item[0] != path)
                alike[case.period, rest].append(case)
        for group in alike.values():
            for one, two in combinations(group, 2):
                if one.facts[path] != two.facts[path]:
                    yield path, one, two


def _crossed_limit(
    one: _Case, two: _Case, printed: set[Decimal]
) -> tuple[Decimal, bool] | None:
    """The only printed amount between two cases, if one of them lies on it.

    The second result says whether that one is the lower of the two.
    """

    crossed, exact = set(), set()
    for values, others in ((one.facts, two.facts), (one.answers, two.answers)):
        for key, value in values.items():
            other = others.get(key)
            if isinstance(value, Decimal) and isinstance(other, Decimal):
                low, high = min(value, other), max(value, other)
                between = {n for n in printed if low <= n <= high and low < high}
                crossed |= between
                exact |= {(n, n == low) for n in between & {low, high}}
    return exact.pop() if len(crossed) == len(exact) == 1 else None


def _picked_amounts(
    rules: Mapping[str, Mapping[str, Any]],
    yes_no: set[str],
    printed: set[Decimal],
    cases: Sequence[_Case],
) -> Iterable[tuple[str, str, tuple[Decimal, Decimal], dict[str, None]]]:
    """The rules that do nothing but pick one of two printed amounts by yes or no."""

    constants = {
        name for name, rule in rules.items() if rule.get("kind") == "parameter"
    }
    for rule_name, rule in rules.items():
        formulas = _formulas(rule)
        names_read = {name for text in formulas for name in _NAME.findall(text)}
        facts = names_read - constants - _PICKING_WORDS
        if (
            rule.get("dtype") != "Money"
            or not facts
            or not facts <= yes_no
            or not all(_PICKING.fullmatch(text) for text in formulas)
        ):
            continue
        rows = []
        for case in cases:
            values = {
                _short(key): value
                for key, value in (*case.facts.items(), *case.answers.items())
                if _short(key) in {*facts, rule_name}
            }
            if set(values) == {*facts, rule_name}:
                rows.append((case, values))
        for fact in sorted(facts):
            groups: dict[Any, Any] = defaultdict(lambda: {True: set(), False: set()})
            names: dict[Any, dict[str, None]] = defaultdict(dict)
            for case, values in rows:
                rest = tuple(sorted((k, values[k]) for k in facts if k != fact))
                groups[case.period, rest][values[fact]].add(values[rule_name])
                names[case.period, rest][case.name] = None
            for group, sides in groups.items():
                amounts = (*sides[True], *sides[False])
                if (
                    len(sides[True]) == len(sides[False]) == 1
                    and amounts[0] != amounts[1]
                    and set(amounts) <= printed
                ):
                    yield rule_name, fact, amounts, names[group]
