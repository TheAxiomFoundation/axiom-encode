"""A rounding that a source ties to the cents of an amount it calculates.

"If 30% of the household's net income ends in cents, the value is rounded up to
the nearest dollar" states no fact that a case could turn on or off: whether the
share has cents follows from net income. This module reads the printed forms of
such a sentence and finds the share in a formula. `source_completeness` asks for
two cases instead of a pair on a fact, one with cents and one in whole dollars.

The forms are a closed list. The amount is a percentage of something ("30% of
...") or "the product" of a multiplication by a percentage that stands directly
before. It "ends in cents", "ends in 1 through 99 cents" or "is not a whole
(even, full) dollar". The sentence has no other condition, and it says which
amount it rounds to a dollar, and which way. Any other sentence is read as
before.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

_WORD = (
    r"(?:ten|fifteen|twenty|twenty-five|thirty|thirty-five|forty|forty-five|fifty|"
    r"sixty|seventy|seventy-five|eighty|ninety)"
)
_NAME = r"[A-Za-z’'-]+"
_PERCENT = rf"(?P<percent>(?:\d{{1,2}}(?:\.\d{{1,2}})?\s*%|(?:\d{{1,2}}(?:\.\d{{1,2}})?|{_WORD})\s+per\s?cent))"
_CENTS = (
    r"(?:ends?\s+in\s+(?:cents|(?:1|one(?:\s+cent)?)\s+(?:through|to)\s+"
    r"(?:99|ninety-nine)\s+cents)|"
    r"(?:is|are)\s+not\s+(?:an?\s+)?(?:whole|even|full)\s+dollars?(?:\s+amounts?)?)"
)
# What the percentage is taken of: words only, without a second condition or a
# second amount.
_WHOLE = (
    r"(?:(?!(?:if|when|where|unless|except|and|or|plus|minus|less|after|before|"
    rf"rounded)\b){_NAME}\s+){{1,8}}?"
)
_TO_DOLLAR = (
    r"\s+to\s+the\s+(?:(?:nearest|next)(?:\s+(?:higher|lower|highest|lowest))?"
    r"(?:\s+(?:whole|full))?)\s+dollar(?:\s+amount)?"
)
_NAMED_SHARE = (
    rf"{_PERCENT.replace('?P<percent>', '?:')}(?:\s+of\s+{_WHOLE.rstrip('?')}?{_NAME})?"
)
_SAME = (
    r"(?:it|(?:the|this|that)\s+(?:value|amount|result|product|share|"
    rf"{_NAMED_SHARE}))"
)
_REST = r"(?:the\s+)?(?:monthly\s+)?(?:SNAP\s+)?(?:allotment|benefits?)(?:\s+amount)?"
_ACTOR = rf"(?:the|this|a)\s+(?:{_NAME}\s+){{0,3}}{_NAME}"
_DUTY = r"(?:shall|will|must|should|is\s+to)"
_BE = r"(?:is|are|(?:shall|will|must|should)\s+be)"

_SHARE_FORMS = tuple(
    (
        target,
        re.compile(
            rf"(?:if|when|where)\s+(?:the\s+)?{_PERCENT}\s+of\s+{_WHOLE}{_CENTS}"
            rf"\s*,?\s*(?:then\s+)?{action}\s*[.;:]?",
            re.IGNORECASE,
        ),
    )
    for target, action in (
        ("share up", rf"{_SAME}\s+{_BE}\s+rounded\s+up(?:wards?)?{_TO_DOLLAR}"),
        (
            "share up",
            rf"(?:{_ACTOR}\s+{_DUTY}\s+)?round\s+{_SAME}\s+up(?:wards?)?{_TO_DOLLAR}",
        ),
        ("rest down", rf"{_REST}\s+{_BE}\s+rounded\s+down(?:wards?)?{_TO_DOLLAR}"),
        (
            "rest down",
            rf"(?:{_ACTOR}\s+{_DUTY}\s+)?round\s+{_REST}\s+down(?:wards?)?{_TO_DOLLAR}",
        ),
        (
            "either",
            rf"{_ACTOR}\s+{_DUTY}\s+round\s+in\s+one\s+of\s+the\s+following\s+ways",
        ),
    )
)
_LABEL = r"(?:(?:then|and)\s+)?(?:\(?[^\W_]{1,4}[.)]\s*)*"
_PRODUCT_UP = (
    rf"(?:{_ACTOR}\s+{_DUTY}\s+)?round\s+the\s+product\s+up(?:wards?)?"
    rf"(?:{_TO_DOLLAR})?\s+(?:if|when)\s+it\s+{_CENTS}"
)
_AFTER_MULTIPLYING = re.compile(
    rf"{_LABEL}after\s+multiplying\s+{_WHOLE}by\s+{_PERCENT}\s*,\s*{_PRODUCT_UP}"
    rf"(?:\s+(?:prior\s+to|before)\s+subtracting\s+(?:{_NAME}\s+){{1,8}}?"
    rf"from\s+(?:{_NAME}\s*){{1,8}})?\s*[.;:]?",
    re.IGNORECASE,
)
_THEN_PRODUCT = re.compile(rf"{_LABEL}{_PRODUCT_UP}\s*[.;:]?", re.IGNORECASE)
_MULTIPLY_BEFORE = re.compile(
    rf"(?:^|[.;:]\s+|\n\s*){_LABEL}multiply\s+{_WHOLE}by\s+{_PERCENT}"
    rf"\s*(?:[.;,]\s*(?:then|and)?|\s+then)?\s*{_LABEL}$",
    re.IGNORECASE,
)
_NOT_ROUNDED = re.compile(
    r"(?!.*\b(?:up|down|upwards?|downwards?|to|until|before|after)\b)"
    rf"{_LABEL}{_ACTOR}\s+{_DUTY}\s+not\s+round\s+(?:the|this|that)\s+{_NAMED_SHARE}"
    r"(?:\s+at\s+all)?\s*[.;:]?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CentsRounding:
    """The percentage as printed, and what the sentence rounds.

    `target` is "share up" (the share itself, up), "rest down" (what is left after
    the share is taken off, down) or "either" (the source lets one choose).
    """

    percent: str
    target: str


def cents_rounding(clause: str, before: str = "") -> CentsRounding | None:
    """The rounding that a whole clause states, or None for any other clause.

    `before` is the source up to the clause: "the product" needs the
    multiplication that stands directly before it.
    """

    text = re.sub(r"\s+", " ", clause).strip()
    for target, form in _SHARE_FORMS:
        match = form.fullmatch(text)
        if match is not None:
            return CentsRounding(match["percent"], target)
    match = _AFTER_MULTIPLYING.fullmatch(text)
    if match is not None:
        return CentsRounding(match["percent"], "share up")
    if _THEN_PRODUCT.fullmatch(text) is not None:
        match = _MULTIPLY_BEFORE.search(before[-400:])
        if match is not None:
            return CentsRounding(match["percent"], "share up")
    return None


def forbids_rounding_a_share(clause: str) -> bool:
    """Whether a whole clause says that a percentage of an amount isn't rounded:
    "The State agency shall not round the 30 percent of net income at all"."""

    return _NOT_ROUNDED.fullmatch(re.sub(r"\s+", " ", clause).strip()) is not None


# A formula, with the rules it reads written out (`rule_of` names the rule that a
# node comes from).

_ROUNDING_CALLS = frozenset({"floor", "ceil", "round"})
NumberOf = Callable[[ast.expr], Decimal | None]


def _call(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _ROUNDING_CALLS
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.func.id
    return None


def _within_whole_limits(node: ast.expr, number_of: NumberOf) -> ast.expr:
    """What `max(0, ...)` or `min(500, ...)` limits; a whole limit doesn't change
    which way the amount is rounded."""

    while (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"max", "min"}
        and len(node.args) == 2
        and not node.keywords
    ):
        whole = [
            (value := number_of(part)) is not None and value % 1 == 0
            for part in node.args
        ]
        if whole.count(True) != 1:
            break
        node = node.args[whole.index(False)]
    return node


def _product(node: ast.expr, number_of: NumberOf) -> tuple[Decimal, list[ast.expr]]:
    """The known number in a product, and its other factors."""

    known = number_of(node)
    if known is not None:
        return known, []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, factors = _product(node.left, number_of)
        right, more = _product(node.right, number_of)
        return left * right, factors + more
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        divisor = number_of(node.right)
        if divisor:
            left, factors = _product(node.left, number_of)
            return left / divisor, factors
    return Decimal(1), [node]


@dataclass(frozen=True)
class ShareUse:
    """How a formula uses the share: rounded as the source says, or with its cents."""

    rounded: tuple[ast.expr, ...] = ()
    kept: tuple[ast.expr, ...] = ()
    other_amount_rounded: bool = False


def share_use(
    leaf: ast.expr,
    *,
    rate: Decimal,
    target: str,
    number_of: NumberOf,
    states_own_rounding: Callable[[ast.expr], bool],
) -> ShareUse:
    """Find `rate` times one factor in `leaf`.

    A factor that is itself rounded is another amount ("0.30 * floor(income)"),
    unless `states_own_rounding` says that the source rounds it elsewhere.
    """

    rounded: list[ast.expr] = []
    kept: list[ast.expr] = []
    other = False

    def is_share(node: ast.expr) -> bool:
        nonlocal other
        if not isinstance(node, ast.BinOp):
            return False
        known, factors = _product(node, number_of)
        if known != rate or len(factors) != 1:
            return False
        if any(
            _call(inner) is not None and not states_own_rounding(inner)
            for inner in ast.walk(factors[0])
        ):
            other = True
            return False
        return True

    def share_in(node: ast.expr) -> bool:
        return any(
            isinstance(inner, ast.BinOp) and is_share(inner) for inner in ast.walk(node)
        )

    def visit(node: ast.AST) -> None:
        nonlocal other
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Sub)
            and _call(node.right) == "floor"
            and is_share(node.left)
            and ast.dump(node.left) == ast.dump(node.right.args[0])
        ):
            return  # `share - floor(share)`: the cents themselves
        name = _call(node)
        if name is not None:
            argument = _within_whole_limits(node.args[0], number_of)
            if name == "ceil" and target != "rest down" and is_share(argument):
                rounded.append(argument)
                return
            if (
                name == "floor"
                and target != "share up"
                and isinstance(argument, ast.BinOp)
                and isinstance(argument.op, ast.Sub)
                and is_share(argument.right)
                and not share_in(argument.left)
            ):
                rounded.append(argument.right)
                return
            if share_in(argument):
                other = True
        if isinstance(node, ast.expr) and is_share(node):
            kept.append(node)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(leaf)
    return ShareUse(tuple(rounded), tuple(kept), other)
