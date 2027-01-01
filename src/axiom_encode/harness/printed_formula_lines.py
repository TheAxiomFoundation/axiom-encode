"""Read a formula that a stored page gives as a line of its own.

Where the official page prints a formula as a picture, the stored text has a line such as
"Formula (ER25SE06.014, verified official image): full month's benefits * (31 - date of
application) / 30 = allotment". The reader of arithmetic in a sentence takes each word for
a name, so it finds only the piece "month + 1 - date" in "number of days in month + 1 - date
of application". Here the whole side before the equals sign is one expression, and the
words between two signs are one name.

A page can also print the general formula "X = (a * b) / c" right above. Where nothing
explains its letters, it says no more than the line with words.
"""

from __future__ import annotations

import ast
import re
from functools import lru_cache

from .printed_product import _says_more

_LINE = re.compile(
    r"^[ \t]*Formula \([^()\n]+\): (?P<left>[^=\n]+) = (?P<right>[^=\n]+?)[ \t]*$",
    re.MULTILINE,
)
_WORD = r"[^\W\d_]+(?:['’][^\W\d_]+)?"
_WORDS = rf"{_WORD}(?: {_WORD})*"
# A hyphen inside a word, a percent sign or a comma in a number is none of these.
_PART = re.compile(
    rf" *(?:(?P<name>{_WORDS})|(?P<number>\d+(?:\.\d+)?)(?![\w.,%])"
    r"|(?P<sign>[()]|(?<= )[-+*/](?= ))) *"
)
# "a is", "a means", "a =", "a:" or "where" behind the formula, and a letter in quotes.
_EXPLAINS = (
    r"(?<!\w)['\"“‘]?{letter}['\"”’]?\s*"
    r"(?:[=:—–]|,?\s*\b(?:is|are|means?|equals?|represents?|stands?|denotes?|refers?)\b)"
    r"|['\"“‘]{letter}['\"”’]"
)
_WHERE = re.compile(r"^[ \t]*(?:\([^()\n]+\)[ \t]*)?where\b", re.MULTILINE | re.I)

# "someone applying on the 31st of a month is the 30th", "as though it applied on the 30th"
_ORDINAL = r"the\s+(\d{1,2})(?:st|nd|rd|th)\b"
_DAY_AS_ANOTHER = re.compile(
    rf"\bon\s+{_ORDINAL}(?:(?!\bthe\s+\d)[^.;:\n])*?"
    rf"\b(?:is|(?:as\s+(?:if|though)\b[^.;:\n]*?|treated\s+as\s+)\bon)\s+{_ORDINAL}",
    re.IGNORECASE,
)


def day_as_another(clause: str) -> int | None:
    """The day that a sentence of the clause treats as another one."""
    found = _DAY_AS_ANOTHER.search(clause)
    return int(found[1]) if found and found[1] != found[2] else None


def is_day(value: object, day: int) -> bool:
    """Whether a fact of a case is this day of a month, as a number or in a date."""
    return bool(re.fullmatch(rf"(?:\d{{4}}-\d\d-0?)?{day}(?:\.0)?", str(value)))


def _expression(text: str) -> ast.expr | None:
    """The expression of a whole text, each run of words as one name.

    "fee (51 - day)" has no sign before the bracket, and an "x" between two words can be
    one, so neither is read.
    """
    from .source_completeness import _is_supported_arithmetic_expression

    parts, at = [], 0
    while at < len(text):
        part = _PART.match(text, at)
        words = (part["name"] or "").casefold() if part else ""
        if part is None or (words and _says_more(words)):
            return None
        if " " in words and "x" in words.split():
            return None
        name = re.sub(r"['’]", "", words).replace(" ", "_")
        parts.append(name or part["number"] or part["sign"])
        at = part.end()
    try:
        expression = ast.parse(" ".join(parts), mode="eval").body
    except SyntaxError:
        return None
    return expression if _is_supported_arithmetic_expression(expression) else None


def _products(node: ast.expr) -> object:
    """The multiplications and divisions of an expression, each other part as one.

    A part that multiplies or divides inside a sum counts as another part.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        return type(node.op).__name__, _products(node.left), _products(node.right)
    return any(isinstance(inner, (ast.Mult, ast.Div)) for inner in ast.walk(node))


def _only_says_the_same(general: re.Match[str], worded: ast.expr, text: str) -> bool:
    """Whether a formula in unexplained single letters has the products of ``worded``."""
    expression = _expression(general["right"])
    letters = re.findall(r"\w+", general[0].partition("): ")[2])
    if (
        expression is None
        or any(len(letter) > 1 or letter.isdigit() for letter in letters)
        or len(set(letters)) != len(letters)
        or any(isinstance(node, (ast.Add, ast.Sub)) for node in ast.walk(expression))
    ):
        return False
    around = _LINE.sub("", text)
    return (
        _products(expression) == _products(worded)
        and _WHERE.search(around) is None
        and not any(re.search(_EXPLAINS.format(letter=x), around) for x in letters)
    )


@lru_cache(maxsize=4096)
def worded_formula(clause: str, text: str) -> str | None:
    """The expression of the one formula line with words in a clause of ``text``.

    ``None`` if the clause has no such line, has other arithmetic beside it, or if any
    part of the line can't be read. Then the clause is read as a sentence.
    """
    from . import source_completeness as sc

    if "Formula (" not in clause or not (lines := [*_LINE.finditer(clause)]):
        return None
    *above, line = lines
    worded = _expression(line["left"])
    result = line["right"]
    if (
        worded is None
        or sum(isinstance(node, ast.BinOp) for node in ast.walk(worded)) < 2
        or any(
            isinstance(node, ast.Name) and len(node.id) == 1
            for node in ast.walk(worded)
        )
        or re.fullmatch(_WORDS, result) is None
        or _says_more(result)
    ):
        return None
    if above and (
        len(above) > 1
        or clause[above[0].end() : line.start()].strip()
        or not _only_says_the_same(above[0], worded, text)
    ):
        return None
    rest = _LINE.sub("", clause)
    if (
        "Formula (" in rest
        or "=" in rest
        or sc._formula_operation_kinds(rest)
        or sc._UNREAD_OPERATION.search(rest)
    ):
        return None
    return ast.unparse(worded)
