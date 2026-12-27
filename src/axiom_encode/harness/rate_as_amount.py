"""Refuse a printed percentage that a formula uses as an amount of money.

"The credit is 5 percent of the income" means ``income * credit_rate``. The formula check
finds the number in a formula, but it reads no operation in these words. So the sentence
was also met by ``income + credit_rate``, by ``max(income, credit_rate)`` and by
``credit_rate`` alone.

A percentage has no unit. It can multiply an amount of money, but it can't be added to
one, taken off, limit one, be compared with one or be one. That is true whatever the
sentence says. So this check takes only the printed percentages from the source, and
reads the types that the module declares.

One table can hold percentages and amounts, and a value can change from one to the other
on a date. So the unit belongs to the cell that a formula picks, on a day.

A right formula that is refused is worse than a wrong one that passes. So where a choice,
a zero or a date leaves the unit open, the check says nothing.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import itertools
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from datetime import date, timedelta
from typing import Any, NamedTuple

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

CHECK_RATE_AS_AMOUNT = declare_check(
    "complete-source-unit:formula/rate-as-amount",
    title="A formula uses a printed percentage as an amount of money",
    requires=(
        "A `Rate` that holds a percentage of the source multiplies or divides an "
        "amount. It isn't added to a `Money` value, taken off, a limit of one, "
        "compared with one, or the result of a `Money` rule."
    ),
    why=(
        "A percentage has no unit. A formula such as `income + credit_rate` has the "
        "printed number in it, so it passes for the sentence, but its result is wrong."
    ),
    fix=(
        "Check the selected cell and its source unit. Multiply the base amount by "
        "a percentage. Return 0 explicitly for a known-zero branch."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/rate_as_amount.py:rate_as_amount_issues",
)


class _Use(NamedTuple):
    """A name in a formula, with the cell of its table, or a choice between results."""

    name: str = ""
    cell: str | None = None  # None: no cell, or one that the formula doesn't tell.
    choices: tuple[frozenset[_Use], ...] = ()
    asks: tuple[str, ...] = ()  # What decides between the choices.
    guarded: bool = False  # An enclosing selector reads this name or its index.
    guards: frozenset[str] = frozenset()  # All that the enclosing selectors read.


_Uses = frozenset[_Use]
_NEUTRAL = _Use(cell="0 or 1")  # Fits every unit: nothing, or the whole.
_NOTHING = _Use(cell="0 or a product")  # A product with a factor that can be 0 or 1.
_RESULT = "result"  # The cell of a rule in its own formula: its unit is declared.
_OTHER = _Use()  # A product, another number, or a function: a unit of its own.


def _leaves(uses: Iterable[_Use]) -> Iterable[_Use]:
    """All that is in it, also in each choice."""
    for use in uses:
        yield use
        for choice in use.choices:
            yield from _leaves(choice)


def _is_open(use: _Use) -> bool:
    """Whether it is 0 or 1, or a choice that gives one of them."""
    if use.choices:
        return any(all(map(_is_open, choice)) for choice in use.choices)
    return use in (_NEUTRAL, _NOTHING)


def _always(use: _Use, unit: Callable[[_Use], bool]) -> bool:
    """Whether it has the unit, for a choice with every result."""
    if not use.choices:
        return unit(use)
    return all(any(_always(part, unit) for part in choice) for choice in use.choices)


def _passes_on(use: _Use, unit: Callable[[_Use], bool]) -> bool:
    """Whether it has the unit wherever it isn't 0 or 1."""
    if not use.choices:
        return unit(use)
    known = [choice for choice in use.choices if choice != {_NEUTRAL}]
    return bool(known) and all(any(_passes_on(u, unit) for u in c) for c in known)


class _Units(NamedTuple):
    """What is known of a name. The last two leave out one that can be zero."""

    is_percentage: Callable[[_Use], bool]
    is_money: Callable[[_Use], bool]
    is_sure_percentage: Callable[[_Use], bool]
    is_sure_money: Callable[[_Use], bool]


def _meeting(one: _Use, other: _Use, units: _Units) -> Iterable[tuple[_Use, str]]:
    """Each percentage in the one that stands beside an amount of money in the other."""
    if one.choices and one.asks == other.asks:
        # Both ask the same question, so only results of the same answer meet.
        for left, right in zip(one.choices, other.choices, strict=False):
            for a, b in itertools.product(left, right):
                yield from _meeting(a, b, units)
    elif _always(one, units.is_sure_percentage) or _always(other, units.is_sure_money):
        # Else both can have one unit at a time, and a zero fits both.
        for rate in filter(units.is_percentage, _leaves([one])):
            for amount in filter(units.is_money, _leaves([other])):
                yield rate, amount.name


@functools.lru_cache(maxsize=4096)
def _terms(formula: str) -> tuple[_Uses, tuple[_Uses, ...]]:
    """What makes up the result of a formula, and what stands together in it.

    A sum, a difference and a limit are made up of their names, and a cell of its table. A
    product, a quotient or another function isn't: it has a unit of its own. Names also
    stand together where a comparison has them on its two sides.
    """
    from . import source_completeness as s

    together: list[_Uses] = []
    compared: list[_Uses] = []
    branches: dict[str, tuple[_Uses, list[_Uses]]] = {}

    def terms(node: ast.AST, guards: frozenset[str]) -> _Uses:
        match node:
            case ast.Name():
                use = _Use(node.id, guarded=node.id in guards, guards=guards)
                uses, inside = branches.get(node.id, (frozenset([use]), []))
                together.extend(inside)
                return uses
            case ast.Constant():
                return frozenset([_NEUTRAL if node.value in (0, 1) else _OTHER])
            case ast.Attribute():
                # `sum(members.income)`: the value that each member has.
                return frozenset([_Use(node.attr)])
        start = len(together)
        # Not the operator, and not the name of a function.
        inside = node.args if isinstance(node, ast.Call) else ast.iter_child_nodes(node)
        parts = [terms(part, guards) for part in inside if isinstance(part, ast.expr)]
        uses = frozenset().union(*parts)
        match node:
            case ast.BinOp(op=ast.Mult() | ast.Div()):
                # A factor can change the unit: `price * (tax_per_dollar + city_rate)`.
                del together[start:]
                if any(all(map(_is_open, part)) for part in parts):
                    return frozenset([_NOTHING])
            case ast.Subscript(value=ast.Name(id=table), slice=ast.Constant(value=key)):
                guarded = table in guards
                return frozenset([_Use(table, str(key), (), (), guarded, guards)])
            case ast.Subscript(value=ast.Name(id=table), slice=index):
                guarded = table in guards or any(
                    isinstance(n, ast.Name) and n.id in guards for n in ast.walk(index)
                )
                return frozenset([_Use(table, guarded=guarded, guards=guards)])
            case ast.Subscript():
                return parts[0]
            case ast.Compare():
                compared.append(uses)
            case (
                ast.BinOp(op=ast.Add() | ast.Sub())
                | ast.UnaryOp()
                | ast.Call(
                    func=ast.Name(
                        id="min" | "max" | "ceil" | "floor" | "round" | "abs" | "sum"
                    )
                )
            ):
                together.append(uses)
                return uses
        return frozenset([_OTHER])

    def result(text: str, guards: frozenset[str] = frozenset()) -> _Uses:
        while branch := s._first_formula_branch_node(text):
            for condition in branch.selectors:
                result(condition, guards)
            start = len(together)
            # The arms of two matches can stand in another order.
            questions = (*branch.selectors, *branch.patterns)
            asks = tuple(" ".join(question.split()) for question in questions)
            reads = guards.union(re.findall(r"\b\w+\b", " ".join(branch.selectors)))
            choices = tuple(result(arm, reads) for arm in branch.choices)
            choice = _Use(choices=choices, asks=asks)
            place = f"_branch_{len(branches)}"
            branches[place] = frozenset([choice]), together[start:]
            del together[start:]
            text = f"{text[: branch.start]}{place}{text[branch.end :]}"
        expression = s._parse_formula_expression(text)
        return terms(expression, guards) if expression else frozenset()

    try:
        return result(formula), (*together, *compared)
    except RecursionError:
        return frozenset(), ()


def _numbers_in(value: Any) -> Iterable[float]:
    """The number that a parameter holds, or those in the cells of its table."""
    if isinstance(value, Mapping):
        for cell in value.values():
            yield from _numbers_in(cell)
    else:
        with contextlib.suppress(TypeError, ValueError):
            yield float(value)


def _held(version: Mapping[str, Any], cell: str | None) -> set[float]:
    """The numbers of the cell. Without one, or if the table lacks it, all of them."""
    fields = [version.get(key) for key in ("formula", "value", "values")]
    cells = {str(k): v for f in fields if isinstance(f, Mapping) for k, v in f.items()}
    if cell in cells:
        fields = [cells[cell]]
    return {round(number, 6) for field in fields for number in _numbers_in(field)}


def _bounds(version: Mapping[str, Any]) -> tuple[date, date]:
    """The first and the last day of a version. Without a date, it has no bound there."""

    def day(key: str, otherwise: date) -> date:
        try:
            return date.fromisoformat(str(version.get(key)).strip())
        except ValueError:
            return otherwise

    return day("effective_from", date.min), day("effective_to", date.max)


def _holds_a_period(start: date, end: date | None, period: str) -> bool:
    """Whether a period must begin on one of these days, however the periods lie.

    The engine reads each version at the start of the period. The end isn't included.
    """
    if end is None:
        return True
    if period in ("day", "week"):
        return end - start >= timedelta(days=1 if period == "day" else 7)
    months = start.year * 12 + start.month - 1 + (1 if period == "month" else 12)
    year, month = divmod(months, 12)
    if year > date.max.year:
        return False
    return date(year, month + 1, 1) + timedelta(days=start.day - 1) <= end


# The one list of currencies of this check. The first part names what is a hundredth of
# another unit: "5 pesewas" is 0.05, as 5 percent is. Left out are names that are also a
# label or a common word: "para", "ban", "ore".
_HUNDREDTHS = (
    r"¢|(?:euro)?cents?|cts?|pence|penny|pennies|centavos?|c[eé]ntimos?|c[eê]ntimos?|"
    r"centimes?|centesim[io]|santims?|santeem|senti|sen|sene|seniti|rappen|"
    r"pfennige?|groschen|[øö]re|pesewas?|ghp|kobo|ngwee|tambala|thebe|butut|lisente|"
    r"pais[ae]|poisha|satang|toea|laari|fen|fils|halalas?|piast(?:re|er)s?|qirsh|"
    r"kopecks?|kope[jy]?ks?|kopiykas?|grosz[ye]?|hal[eé]ř[eůu]?|hellers?|bani|"
    r"stotink[ai]|lipa|kuru[sş]|tetri|luma|q[aə]pik|tiyin|agora|agorot|אגורה|אגורות"
)
_CURRENCIES = (
    rf"(?:{_HUNDREDTHS}|dollars?|euros?|pounds?|francs?|pesos?|rupees?|yen|yuan|"
    r"shekels?|kroner|kronor|krona|rand|won|reais|reals?|dinars?|dirhams?|"
    r"shillings?|roubles?|rubles?|baht|naira|cedis?|"
    r"usd|cad|aud|nzd|eur|gbp|chf|jpy|inr|cny)"
)
_LETTER = r"[^\W\d_]"
_CURRENCY = rf"(?<!{_LETTER})(?P<name>{_CURRENCIES})(?!{_LETTER})"
_PER_CENT = re.compile(r"\b(?:per|pour|pro)[\s-]+cent(?:um)?\b", re.IGNORECASE)


class _Beside(NamedTuple):
    """What tells the unit of a number, read from its end or up to its start."""

    percent: re.Pattern[str]
    shared_percent: re.Pattern[str]  # Also that of the numbers after it in a list.
    after: re.Pattern[str]
    before: re.Pattern[str]


@functools.cache
def _beside() -> _Beside:
    """The unit can follow a hyphen, a bracket, the number again or the rest of a list.

    "5-cent", "five (5) cents", "5 to 10 cents", "5, 7 or 9 cents", "5 U.S. cents".
    """
    from . import source_completeness as s

    blank = r"(?:[^\S\n]|&nbsp;)"
    number = rf"(?:\d++(?:[.,]\d++)*+|{s._ENGLISH_CARDINAL_SEQUENCE})"
    again = rf"(?:{blank}*[(\[]\s*{number}\s*[)\]])?"
    joined = r"(?:,(?:\s*(?:and|or))?|[-–—]|\b(?:and|or|to|through|et|ou|à|a|y|o|e|und|oder|bis)\b)"
    others = rf"[*_)\]]*(?:\s*{joined}\s*[(\[]?{number}{again}[*_)\]]*){{0,9}}"
    gap = rf"(?:{blank}|[-‐‑–*_†‡()\[\]])*"
    country = (
        rf"(?:(?!{s._ENGLISH_NUMBER_WORD}\b)"
        rf"(?-i:[A-Z][\w.]*|euro|new|old){blank}+){{0,2}}"
    )
    # "5p", but not "5 p.m." or the label in "5(c)".
    letter = rf"{blank}*(?-i:[pc])(?!\w|[)\]]|\.?{blank}?[cm]\b)"
    # Only a name in small letters is read on the next line, as in running text.
    name = rf"{gap}(?:{country}|\n{blank}*(?-i:(?=[a-z]))){_CURRENCY}"
    percent = rf"{gap}\s*(?:[%‰]|percent|pct\b|p\.?{blank}*c\b|prozent|vom\s+hundert)"
    return _Beside(
        re.compile(percent, re.IGNORECASE),
        re.compile(rf"{again}{others}{percent}", re.IGNORECASE),
        re.compile(rf"{again}{others}(?:{name}|{letter})", re.IGNORECASE),
        # In "(4) 10 cents (5) 12 cents" the unit isn't that of the 5.
        re.compile(
            rf"(?P<other>\d{gap})?{_CURRENCY}[\s:)\]-]*(?P<bracket>[(\[]\s*)?[*_]*$",
            re.IGNORECASE,
        ),
    )


def _around(text: str, start: int, end: int) -> tuple[str, str, str]:
    """What stands before a number in its cell or line, the number, and what follows.

    The last part goes on to the end of the cell or of the paragraph.
    """

    def plain(part: str) -> str:
        # The "cent" in "per cent" is no currency, and GH¢ is the cedi, not the pesewa.
        part = re.sub("(?<=GH)¢", "₵", part, flags=re.IGNORECASE)
        return _PER_CENT.sub(lambda m: "percent".ljust(len(m.group())), part)

    before = re.split(r"[|\n]", text[max(0, start - 60) : start])[-1]
    after = re.split(r"\||\n\s*\n", text[end : end + 90], maxsplit=1)[0]
    return plain(before), plain(text[start:end]), plain(after)


def _money_marker(text: str, start: int, end: int) -> str:
    """The sign or the name of the currency beside a number, or nothing.

    It stands in the table cell and the line of the number; in running text a name can
    also begin the next line. A number with a percent sign or word right after it is no
    money, whatever follows.
    """
    before, token, after = _around(text, start, end)
    beside = _beside()
    marker = re.search(_CURRENCY, token, re.IGNORECASE)
    if not marker and (beside.percent.search(token) or beside.percent.match(after)):
        return ""
    signs = before.rstrip(" \t*_")[-1:] + token + after.lstrip(" \t\xa0\u202f*_")[:1]
    for char in signs:
        if unicodedata.category(char) == "Sc":
            return char
    marker = marker or beside.after.match(after)
    if not marker:
        marker = beside.before.search(before)
        if marker and marker["other"] and marker["bracket"]:
            return ""
    return (marker["name"] or "cent").lower() if marker else ""


def _is_a_hundredth(marker: str) -> bool:
    return bool(re.fullmatch(_HUNDREDTHS, marker, re.IGNORECASE))


def _may_be_a_small_amount(text: str, start: int, end: int) -> bool:
    """Whether the cell or line of a number without a unit of its own names a small one.

    "5 each, in cents". Or a scan ran two columns together: "a specific duty of 50 Tariff
    Schedules, 2022 pesewas per millilitre".
    """
    before, token, after = _around(text, start, end)
    percent = _beside().shared_percent
    if percent.search(token) or percent.match(after):
        return False
    line = f"{before}|{after}".split("\n")[0]
    names = re.finditer(_CURRENCY, line, re.IGNORECASE)
    return any(_is_a_hundredth(name["name"]) for name in names)


def _money_values(text: str) -> set[float]:
    # A symbol can hide a token from the reader, or a currency can change
    # its decimal convention. Keep the literal reading as well.
    values = set()
    for token in re.finditer(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", text):
        if marker := _money_marker(text, token.start(), token.end()):
            value = float(token.group().replace(",", ""))
            values.add(round(value, 6))
            if _is_a_hundredth(marker):
                values.add(round(value / 100, 6))
    return values


def rate_as_amount_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
    numbers: Callable[[str], Iterable[Any]],
) -> tuple[ValidationIssue, ...]:
    """One finding for each formula that uses a printed percentage as an amount."""
    from . import source_completeness as s

    named = {
        str(entry["name"]): entry
        for entry in (*(payload.get("inputs") or ()), *(payload.get("rules") or ()))
        if isinstance(entry, Mapping) and entry.get("name")
    }
    types = {name: str(entry.get("dtype")).lower() for name, entry in named.items()}
    if "rate" not in types.values():
        return ()
    # A percentage is read as a hundredth. "A rate of $0.05" is an amount, and it equals 5
    # percent. Zero percent of an amount is zero.
    percentages, amounts, money = set(), {0}, _money_values(source_text)
    unclear: set[float] = set()
    occurrences = {}
    small: dict[int, float] = {}
    for number in numbers(source_text):
        span = number.start, number.end
        if marker := _money_marker(source_text, *span):
            read = {number.value, number.source_value} - {None}
            money.update(round(value, 6) for value in read)
            if _is_a_hundredth(marker):
                # "Five cents" is read as 5, and "5 cents" as 5 and as 0.05.
                figure = max(small.get(number.start, 0), *read, key=abs)
                small[number.start] = figure
            continue
        if not number.requires_rate_context:
            amounts.add(round(number.value, 6))
        if number.has_rate_context:
            # Under "Percent of wages" a 1 is read as it stands, and means 0.01. This is
            # the reading of `numeric_value_is_grounded`.
            candidates = {round(number.value, 6)}
            if number.source_value is not None:
                candidates.add(round(number.source_value / 100, 6))
            if _may_be_a_small_amount(source_text, *span):
                unclear.update(candidates)
                continue
            for value in candidates:
                occurrences.setdefault(value, number)
            percentages.update(candidates)
    money.update(round(value / 100, 6) for value in small.values())
    printed = percentages - amounts - money
    if not printed:
        return ()

    versions = {
        name: [(*_bounds(v), v) for v in s._rule_version_mappings(entry)]
        for name, entry in named.items()
    }
    # Between two of these days the same versions apply.
    days = {start for spans in versions.values() for start, _, _ in spans}
    days |= {
        end + timedelta(days=1)
        for spans in versions.values()
        for _, end, _ in spans
        if end < date.max
    }
    days = sorted(days)
    # As the engine does: of the versions that include the day, the latest.
    applies = [
        {
            name: max(
                (span for span in spans if span[0] <= day <= span[1]),
                key=lambda span: span[0],
                default=(day, day, {}),
            )[2]
            for name, spans in versions.items()
        }
        for day in days
    ]
    # Each version of a rule, with the places in `days` where it applies.
    where: dict[tuple[str, int], list[int]] = {}
    texts: dict[tuple[str, int], str] = {}
    for place, at in enumerate(applies):
        for name, version in at.items():
            where.setdefault((name, id(version)), []).append(place)
            texts[name, id(version)] = str(version.get("formula"))
    passed_on: dict[tuple[int, str], _Use] = {}
    # The names that such a rate depends on: the rate behind it, and its index.
    behind: dict[tuple[int, str], set[str]] = {}

    def is_percentage(place: int, use: _Use) -> bool:
        # Not a `Decimal`: 0.5 is 50 percent, but also what `floor(amount + 0.5)` adds.
        if types.get(use.name) != "rate":
            return False
        version = applies[place][use.name]
        guarded = use.guarded or use.guards & behind.get((place, use.name), set())
        if guarded and 0 in _held(applies[place][origin(place, use).name], None):
            return False
        cells = _held(version, use.cell)
        # A cell of "0 percent" has the unit of the percentages beside it.
        whole = printed | ({0} & percentages - money)
        if cells & unclear and not _held(version, None) <= whole:
            return False  # A table of small amounts, one of them without its unit.
        return (
            (place, use.name) in passed_on or bool(cells & printed) and cells <= whole
        )

    def is_money(use: _Use) -> bool:
        return types.get(use.name) == "money"

    def can_be_zero(
        use: _Use, in_a_version: bool, inside: tuple[str, ...] = ()
    ) -> bool:
        """Whether a choice in it gives 0 or 1, or, if asked, a version holds a zero."""
        if use.choices:
            return any(
                all(can_be_zero(part, in_a_version, inside) for part in choice)
                for choice in use.choices
            )
        if _is_open(use):
            return True
        if use.cell == _RESULT or use.name in inside:
            return False
        for _, _, version in versions.get(use.name, ()):
            if cells := _held(version, use.cell):
                if in_a_version and 0 in cells:
                    return True
            elif (parts := _terms(str(version.get("formula")))[0]) and all(
                can_be_zero(part, in_a_version, (*inside, use.name)) for part in parts
            ):
                return True
        return False

    def percentages_of(key: tuple[str, int]) -> set[_Use]:
        """The rates of a formula that can be asked about in it."""
        result, together = _terms(texts[key])
        rates = {
            use
            for uses in (result, *together)
            for use in _leaves(uses)
            if any(is_percentage(place, use) for place in where[key])
        }
        if not s._first_formula_branch_node(texts[key]):
            return rates
        # A formula with a choice can ask for the date, or for what makes the rate zero.
        # Then an arm sees one version, or a zero. A version of zero has no unit to tell:
        # a rate that the formula names once is used there where it isn't zero.
        return {
            use
            for use in rates
            if not can_be_zero(use, in_a_version=False)
            and all(
                is_percentage(place, use)
                or not (version := applies[place][use.name])
                or _held(version, use.cell) == {0}
                and len(re.findall(rf"\b{re.escape(use.name)}\b", texts[key])) == 1
                for place in where[key]
            )
        }

    # A `Rate` that passes a percentage on is one too, such as the rate that applies. One
    # that multiplies it may be money: "75 percent of the hourly rate".
    def origin(place: int, use: _Use) -> _Use:
        return passed_on.get((place, use.name), use)

    while True:
        more = {}
        for key, places in where.items():
            if types[key[0]] != "rate" or not (rates := percentages_of(key)):
                continue
            for place in places:
                if (place, key[0]) in passed_on:
                    continue
                known = {use for use in rates if is_percentage(place, use)}
                for part in sorted(_terms(texts[key])[0], key=repr):
                    if _passes_on(part, known.__contains__):
                        source = min(known.intersection(_leaves([part])), key=repr)
                        more[place, key[0]] = origin(place, source)
                        read = named.keys() & re.findall(r"\w+", texts[key])
                        read |= behind.get((place, source.name), set())
                        behind[place, key[0]] = read
                        break
        if not more:
            break
        passed_on.update(more)

    def evidence(place: int, use: _Use) -> str:
        rate = origin(place, use)
        version = applies[place][rate.name]
        value = min(_held(version, rate.cell) & printed)
        number = occurrences[value]
        line = source_text.count("\n", 0, number.start) + 1
        start = version.get("effective_from", "unbounded")
        cell = f"`{rate.name}`"
        for field in ("values", "value", "formula"):
            table = version.get(field)
            if isinstance(table, Mapping):
                keys = {str(k) for k in table}
                if rate.cell in keys:
                    cell = f"`{rate.name}[{rate.cell}]`"
                else:
                    matching = [k for k in keys if value in _held(version, k)]
                    if not matching:
                        continue
                    example = min(matching)
                    cell += f" (all cells checked, e.g. `{rate.name}[{example}]`)"
                break
        return (
            f"Rate {cell} (version from {start}) matches `{number.raw}` "
            f"on source line {line} in percentage context."
        )

    found: dict[tuple[str, str], tuple[str, str, str]] = {}
    for key, places in where.items():
        name, formula = key[0], texts[key]
        if not (rates := percentages_of(key)):
            continue
        result, together = _terms(formula)
        # The result has the unit that the rule declares.
        together = (result | {_Use(name, _RESULT)}, *together)
        period = str(named[name].get("period")).lower()
        begins: date | None = None
        for place in places:

            def asked(use: _Use) -> bool:
                return use in rates and is_percentage(place, use)

            units = _Units(
                asked,
                is_money,
                lambda use: asked(use) and not can_be_zero(use, in_a_version=True),
                lambda use: is_money(use) and not can_be_zero(use, in_a_version=True),
            )
            pairs = {
                pair
                for uses in together
                for one, other in itertools.permutations(uses, 2)
                for pair in _meeting(one, other, units)
            }
            if not pairs:
                begins = None
                continue
            if begins is None or place - 1 not in places:
                begins = days[place]
            ends = days[place + 1] if place + 1 < len(days) else None
            if _holds_a_period(begins, ends, period):
                used, amount = min(
                    pairs,
                    key=lambda p: (p[0].name, p[1] == name, p[1], repr(p[0])),
                )
                found[name, formula] = used.name, amount, evidence(place, used)
                break

    issues = []
    for (name, formula), (used, amount, detail) in found.items():
        issues.append(
            ValidationIssue(
                f"[complete-source-unit:formula] `{name}` uses the rate `{used}` as "
                "an amount of money"
                + (f", together with `{amount}`" if amount != name else "")
                + f": `{' '.join(formula.split())}`. {detail} "
                "Check the printed unit and the declared types. This check skips "
                "mixed tables unless a constant selects a percentage-only cell. "
                "It skips rates containing zero under guards that read the rate "
                "or its index. Return 0 explicitly for a known-zero "
                "branch. For a percentage, multiply the base amount by the rate.",
                check=CHECK_RATE_AS_AMOUNT,
                subject=IssueSubject(citation=corpus_citation_path or None, rule=name),
                expected="an amount multiplied by the rate",
                found=f"`{used}` as an amount",
                evidence=formula,
            )
        )
    return tuple(issues)
