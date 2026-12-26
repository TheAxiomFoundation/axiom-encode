"""Hold the sign of a comparison against the words that a rule itself quotes.

"More than $500" leaves out $500 and "at least $500" takes it in. A rule that quotes
one and writes the other is wrong for the household that has exactly $500, and its test
case at that amount is often copied from the wrong rule.

The check asks one question: on which side does the number itself lie? "More than",
"over", "above", "exceeds", "not over", "not more than", "up to" and "or less" put it
with the smaller amounts, so the formula needs ``>`` or ``<=``. "At least", "or more",
"not less than", "less than", "under" and "below" put it with the larger ones, so it
needs ``>=`` or ``<``. That stays so under a ``not``, in an ``else`` and where a rule
tests the opposite of what the quote says, so a comparison that is turned round is never
a finding by itself. A formula with the right side but the wrong direction isn't seen.

A false alarm costs a whole encode. So there is a finding only if the quote prints the
number with one kind of wording, the compared quantity shares a word with that sentence,
and the sign changes the result of the rule at the number. ``_is_certain`` and
``_changes_the_result`` list the rest.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

import yaml

from ..checks import IssueSubject, ValidationIssue, declare_check
from . import formula_nodes as fn
from . import source_statement_checks as ss
from .amendment_timing import normalize_proof_location
from .proof_validator import proof_source_evidence_texts, rule_proof_atoms

CHECK_COMPARISON_SIGN = declare_check(
    "proof:operator-support/comparison-sign",
    title="Sign of a comparison contradicts the quoted words",
    requires=(
        "Where a rule's own excerpt prints a number with a comparison (`more than`, "
        "`at least`, `not over`, `or less` and the like) and the rule's formula "
        "compares the same quantity with that number, the sign puts the number on the "
        "side that the words put it on: `>` or `<=` for `more than`, `over`, `above`, "
        "`exceeds`, `not more than`, `up to` and `or less`; `>=` or `<` for `at "
        "least`, `or more`, `not less than`, `less than`, `under` and `below`. The "
        "check is silent wherever it isn't certain that both speak of the same thing."
    ),
    why=(
        "`>` in place of `>=` gives the wrong answer to every household that has "
        "exactly the printed amount, and a test case copied from the rule hides it."
    ),
    fix=(
        "Write the sign that the finding names and correct the companion case at that "
        "number. If the excerpt speaks of another quantity, quote the sentence that "
        "states this comparison instead."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/comparison_sign.py:find_comparison_sign_issues",
)

LOWER: Final = "lower"  # the number itself lies with the smaller amounts
UPPER: Final = "upper"  # the number itself lies with the larger amounts
UNSURE: Final = "unsure"

_SIDE: Final = {">": LOWER, "<=": LOWER, ">=": UPPER, "<": UPPER}
_OTHER_SIGN: Final = {">": ">=", ">=": ">", "<": "<=", "<=": "<"}

# --------------------------------------------------------------------------
# The quote
# --------------------------------------------------------------------------

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORD_VALUES: Final = {
    **{word: value for value, word in enumerate(_ONES)},
    **{word: 10 * value for value, word in enumerate(_TENS, 2)},
}
_WORD_NUMBER = "|".join(sorted(_WORD_VALUES, key=len, reverse=True))
_PERCENT = r"(?:%|per ?cent(?:um)?\b)"
_NUMBER = re.compile(
    r"(?<![\w.,/$£€-])(?P<currency>[$£€] ?)?"
    r"(?:(?P<figure>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w/]|[.,]\d)"
    rf"|(?P<word>{_WORD_NUMBER})(?![\w-]))"
    rf"(?P<rate> ?{_PERCENT})?"
)
# "eighteen (18)", "sixty percent (60%)": one number, printed twice.
_RESTATED = re.compile(
    rf" ?\((?P<currency>[$£€]?) ?(?P<figure>\d[\d,]*(?:\.\d+)?)(?P<rate> ?{_PERCENT})?\)"
    rf"(?P<rate_after> ?{_PERCENT})?"
)
_TIME = (
    r"(?:days?|weeks?|months?|quarters?|years?|semesters?|terms?|periods?|times?|"
    r"occasions?)"
)
_UNIT = (
    rf"(?:years? of age|years? old|(?:calendar |business |working )?{_TIME}|hours?|"
    r"minutes?|dollars?|pounds?|persons?|people|members?|individuals?|children|"
    r"employees|adults?)"
)
_BEFORE = re.compile(
    r"(?:\b(?P<equal>equal(?:s|ed|ing)?(?: to)? or|at or|meets? or|the same as or),? "
    r"(?:is |are )?)?"
    r"\b(?:(?P<lower>(?:more|greater|higher|larger|older) than|above|over|"
    r"exceed(?:s|ed|ing)?|in excess of|up to and including|up to|at most)"
    r"|(?P<upper>(?:less|fewer|lower|smaller|younger) than|below|under|at least))"
    r"(?P<or_equal>,? or equal to,?)?"
    r"(?: (?:an? |the )?(?:(?:total|sum|amount|value) of|age(?: of)?))? ?$"
)
_AFTER = re.compile(
    rf"(?: {_UNIT})?,? (?:or|and|and/or) "
    r"(?:(?P<upper>more|greater|higher|larger|over|above|older)"
    r"|(?P<lower>less|fewer|lower|below|under|smaller|younger))\b"
    rf"(?! (?:than|age|the|an?|[$£€]|\d|{_WORD_NUMBER})\b)(?! ?[$£€\d])"
)
# What makes the number itself another one, or no amount at all: "5 cents", "one-half",
# "1 million", "30 to 60", "7 U.S.C.", "section 5".
_NOT_THIS_NUMBER = re.compile(
    rf"[ -]?(?:hundred|thousand|million|billion|half|halves|thirds?|quarters? of|"
    rf"fourths?|fifths?|tenths?|{_WORD_NUMBER}|cents?\b|to [$£€]?\d|"
    r"u\.? ?s\.? ?c|c\.? ?f\.? ?r|c\.? ?c\.? ?r\b|\([a-z\d])"
)
_CITED = re.compile(
    r"(?:\b(?:sections?|parts?|paragraphs?|subparts?|chapters?|titles?|tables?|lines?|"
    r"forms?|appendix|items?|steps?|pages?|rules?|numbers?|hundred|thousand|"
    rf"million|{_WORD_NUMBER})|§+|\bno\.)[ -]?$"
)
_NO = re.compile(r"\b(?:no|not|nor|never) $")
# "one or more OTHER persons": the count in the formula may hold one more.
_OTHERS = re.compile(
    rf"(?:,? (?:or|and) \w+)?(?: {_UNIT})?(?: of)?(?: the| his| her| their)? "
    r"(?:other|others|additional|further|another|extra)\b"
)
_CLAUSE_END = re.compile(r"[;:]|\.(?!\d)")


@dataclass(frozen=True)
class Reading:
    """One number of a quote. ``side`` is ``None`` for a number without a comparison."""

    value: Fraction
    side: str | None
    wording: str = ""
    clause: str = ""
    unit: str = ""
    currency: bool = False
    rate: bool = False


def _wording_side(before: str, after: str) -> tuple[str | None, str, str]:
    """The side that the words around a number put it on, with those words."""
    first, second = _BEFORE.search(before), _AFTER.match(after)
    side: str | None = None
    lead = tail = ""
    if first is not None:
        side = LOWER if first["lower"] else UPPER
        lead = before[first.start() :]
        negation = _NO.search(before[: first.start()])
        if first["equal"] or first["or_equal"]:
            # "Equal to or more than" takes the number in, "at least or equal to" and
            # "no more than or equal to" are no wording to rely on.
            fixed = first["lower"] in ("up to", "up to and including", "at most")
            if fixed or first["upper"] == "at least" or negation:
                return UNSURE, "", ""
            side = UPPER if side == LOWER else LOWER
        if negation:
            lead = before[negation.start() :]
    if second is not None:
        after_side = UPPER if second["upper"] else LOWER
        if side is not None and side != after_side:
            return UNSURE, "", ""
        side = after_side
        tail = second.group()
    return side, lead, tail


def read_quote(quote: str) -> tuple[Reading, ...]:
    """Every number of a quote, with the side its wording puts it on."""
    text = ss._normalized_wording(quote)
    ends = [match.start() for match in _CLAUSE_END.finditer(text)]
    readings: list[Reading] = []
    done = 0
    for match in _NUMBER.finditer(text):
        if match.start() < done:
            continue
        value = (
            Fraction(match["figure"].replace(",", ""))
            if match["figure"]
            else Fraction(_WORD_VALUES[match["word"]])
        )
        rate, currency, end = bool(match["rate"]), bool(match["currency"]), match.end()
        again = _RESTATED.match(text, end)
        if again is not None:
            done = again.end()
            if Fraction(again["figure"].replace(",", "")) == value:
                rate = rate or bool(again["rate"] or again["rate_after"])
                currency = currency or bool(again["currency"])
                end = again.end()
        if rate:
            value /= 100
        before, after = (
            text[max(0, match.start() - 90) : match.start()],
            text[end : end + 90],
        )
        if _NOT_THIS_NUMBER.match(after) or _CITED.search(before):
            readings.append(Reading(value, UNSURE))
            continue
        side, lead, tail = _wording_side(before, after)
        if side in (LOWER, UPPER) and _OTHERS.match(after):
            side = UNSURE
        unit = re.match(rf",? ({_UNIT})", after) or re.match(
            rf",? ({_UNIT})", after[len(tail) :]
        )
        start = max((e + 1 for e in ends if e < match.start()), default=0)
        stop = min((e for e in ends if e >= end), default=len(text))
        readings.append(
            Reading(
                value,
                side,
                f"{lead}{text[match.start() : end]}{tail}".strip(),
                text[start:stop].strip(),
                unit[1] if unit else "",
                currency,
                rate or after.startswith(" times "),
            )
        )
    return tuple(readings)


# --------------------------------------------------------------------------
# The formula
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """``quantity`` against a ``limit`` that holds one known number."""

    node: fn.Compare
    index: int
    quantity: fn.Node
    limit: fn.Node
    values: frozenset[Fraction]
    side: str
    product: bool


def _parameter_values(rules: Sequence[Any]) -> dict[str, frozenset[Fraction]]:
    """The printed numbers of each named amount, over all its versions."""
    values: dict[str, frozenset[Fraction]] = {}
    for rule in rules:
        if str(rule.get("kind") or "").strip() == "parameter" and rule.get("name"):
            found = {
                ss._parameter_value(formula) for _, formula in ss._rule_formulas(rule)
            }
            if found and None not in found:
                values[str(rule["name"])] = frozenset(v for v in found if v is not None)
    return values


def _known(
    node: fn.Node, amounts: Mapping[str, frozenset[Fraction]]
) -> frozenset[Fraction]:
    if isinstance(node, fn.Name):
        return amounts.get(node.id, frozenset())
    folded = fn.fold(node)
    return frozenset({folded.value}) if isinstance(folded, fn.Num) else frozenset()


def _limit(
    node: fn.Node, amounts: Mapping[str, frozenset[Fraction]]
) -> tuple[frozenset[Fraction], bool]:
    """The number of a limit, alone or in a product with one other name."""
    known = _known(node, amounts)
    if known:
        return known, False
    if isinstance(node, fn.Bin) and node.op == "*":
        for number, base in ((node.left, node.right), (node.right, node.left)):
            known = _known(number, amounts)
            if known and isinstance(base, fn.Name) and not _known(base, amounts):
                return known, True
    return frozenset(), False


def comparisons(
    tree: fn.Node, amounts: Mapping[str, frozenset[Fraction]]
) -> Iterator[Comparison]:
    for node in fn.walk(tree):
        if not isinstance(node, fn.Compare):
            continue
        sides = (node.left, *node.comparators)
        for index, sign in enumerate(node.ops):
            left, right = sides[index], sides[index + 1]
            low, low_product = _limit(left, amounts)
            high, high_product = _limit(right, amounts)
            if sign not in _SIDE or bool(low) == bool(high):
                continue
            # `500 < income` puts the number on the same side as `income > 500`.
            mirrored = {">": "<", "<": ">", ">=": "<=", "<=": ">="}[sign]
            yield (
                Comparison(node, index, left, right, high, _SIDE[sign], high_product)
                if high
                else Comparison(
                    node, index, right, left, low, _SIDE[mirrored], low_product
                )
            )


# --------------------------------------------------------------------------
# Does the sign matter at the number?
# --------------------------------------------------------------------------

_TRIALS: Final = 24
#: Of one formula; each may need its trials, and no real rule comes near it.
_MAX_COMPARISONS: Final = 50


def _draw(seed: int, key: object) -> int:
    digest = hashlib.blake2b(repr((seed, key)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


class _Trial:
    """One made-up household: every unknown name or call gets a value of its own."""

    def __init__(self, seed: int, settled: Mapping[str, bool]) -> None:
        self.seed = seed
        self.settled = settled

    def number(self, node: fn.Node) -> Fraction:
        value = self.value(node)
        return Fraction(int(value)) if isinstance(value, bool) else value

    def truth(self, node: fn.Node) -> bool:
        return bool(self.value(node, truth=True))

    def _unknown(self, key: object, truth: bool) -> Any:
        drawn = _draw(self.seed, key)
        if truth:
            return bool(drawn & 1)
        # A quarter of the households has nothing else: `a > 500 or a + b > 500`.
        return Fraction(drawn % 100_003, 97) if self.seed % 4 else Fraction(0)

    def _compare(self, node: fn.Compare) -> bool:
        values = [self.number(side) for side in (node.left, *node.comparators)]
        for sign, left, right in zip(node.ops, values, values[1:]):
            holds = {
                "<": left < right,
                "<=": left <= right,
                ">": left > right,
                ">=": left >= right,
                "==": left == right,
                "!=": left != right,
            }.get(sign)
            if holds is None:
                holds = self._unknown((sign, left, right), True)
            if not holds:
                return False
        return True

    def value(self, node: fn.Node, truth: bool = False) -> Any:
        if isinstance(node, fn.Num):
            return node.value
        if isinstance(node, fn.Lit) and isinstance(node.value, bool):
            return node.value
        if truth and isinstance(node, (fn.Name, fn.Compare)):
            settled = self.settled.get(fn.render(node))
            if settled is not None:
                return settled
        if isinstance(node, fn.Name) and node.id in ("true", "false"):
            return node.id == "true"
        if isinstance(node, fn.Unary):
            if node.op == "not":
                return not self.truth(node.operand)
            number = self.number(node.operand)
            return -number if node.op == "-" else number
        if isinstance(node, fn.Bin):
            left, right = self.number(node.left), self.number(node.right)
            if node.op in ("+", "-", "*"):
                return {"+": left + right, "-": left - right, "*": left * right}[
                    node.op
                ]
            if node.op == "/" and right:
                return left / right
            return self._unknown((node.op, left, right), truth)
        if isinstance(node, fn.BoolOp):
            truths = [self.truth(value) for value in node.values]
            return all(truths) if node.op == "and" else any(truths)
        if isinstance(node, fn.Compare):
            return self._compare(node)
        if isinstance(node, fn.If):
            arm = node.body if self.truth(node.test) else node.orelse
            return self.value(arm, truth)
        if isinstance(node, fn.Match):
            subject = str(self.value(node.subject))
            arm = node.arms[_draw(self.seed, ("arm", subject)) % len(node.arms)]
            return self.value(arm, truth)
        if isinstance(node, fn.Call):
            if node.func in ("min", "max") and node.args and not node.keywords:
                numbers = [self.number(arg) for arg in node.args]
                return min(numbers) if node.func == "min" else max(numbers)
            parts = [str(self.value(arg)) for arg in node.args]
            parts += [f"{key}={self.value(arg)}" for key, arg in node.keywords]
            return self._unknown((node.func, *parts), truth)
        if isinstance(node, fn.Subscript):
            index = str(self.value(node.index))
            return self._unknown((fn.render(node.value), index), truth)
        return self._unknown(fn.render(node), truth)


def _settle(node: fn.Node, wanted: bool, settled: dict[str, bool]) -> None:
    """Choose the unknown facts that make a condition true or false."""
    if isinstance(node, fn.Unary) and node.op == "not":
        _settle(node.operand, not wanted, settled)
    elif isinstance(node, fn.BoolOp):
        every = wanted == (node.op == "and")
        for value in node.values if every else node.values[:1]:
            _settle(value, wanted, settled)
    elif isinstance(node, fn.Name) or (
        isinstance(node, fn.Compare)
        and any(isinstance(part, fn.Name) for part in fn.walk(node))
    ):
        settled.setdefault(fn.render(node), wanted)


def _open_the_way(node: fn.Node, target: fn.Node, settled: dict[str, bool]) -> bool:
    """Settle the facts beside ``target`` so that the rule's result hangs on it."""
    if node == target:
        return True
    if isinstance(node, fn.If):
        if _open_the_way(node.body, target, settled):
            _settle(node.test, True, settled)
            return True
        if _open_the_way(node.orelse, target, settled):
            _settle(node.test, False, settled)
            return True
        return _open_the_way(node.test, target, settled)
    children = tuple(fn.children(node))
    on_the_way = next(
        (child for child in children if _open_the_way(child, target, settled)), None
    )
    if on_the_way is not None and isinstance(node, fn.BoolOp):
        for child in children:
            if child is not on_the_way:
                _settle(child, node.op == "and", settled)
    return on_the_way is not None


def _changes_the_result(
    tree: fn.Node,
    comparison: Comparison,
    value: Fraction,
    amounts: Mapping[str, frozenset[Fraction]],
) -> bool:
    """Whether the rule gives another result with the other sign at the number.

    ``if income > 500: (income - 500) * rate else: 0`` gives 0 at 500 with either sign,
    so nobody gets a wrong amount and there is nothing to find.
    """
    limit = comparison.limit
    signs = list(comparison.node.ops)
    signs[comparison.index] = _OTHER_SIGN[signs[comparison.index]]

    def at_the_number(node: fn.Node) -> fn.Node:
        return fn.transform(
            node, lambda part: limit if part == comparison.quantity else part
        )

    marker = fn.Name("__axiom_sign__")
    marked = at_the_number(
        fn.transform(tree, lambda part: marker if part == comparison.node else part)
    )
    for part in fn.walk(marked):
        # `if amount >= cap: other_name else: amount`: a cap whose amount may well be
        # the same number under the name of another file.
        if isinstance(part, fn.If) and any(n == marker for n in fn.walk(part.test)):
            arms = (part.body, part.orelse)
            if limit in arms and any(
                isinstance(arm, fn.Name) for arm in arms if arm != limit
            ):
                return False
    known = {name: next(iter(v)) for name, v in amounts.items() if len(v) == 1}
    if isinstance(limit, fn.Name):
        known[limit.id] = value

    def in_numbers(node: fn.Node) -> fn.Node:
        return fn.transform(
            node,
            lambda part: (
                fn.Num(known[part.id])
                if isinstance(part, fn.Name) and part.id in known
                else part
            ),
        )

    marked = in_numbers(marked)
    settled: dict[str, bool] = {}
    if not _open_the_way(marked, marker, settled):
        return False

    def with_sign(ops: Sequence[str]) -> fn.Node:
        node = dataclasses.replace(comparison.node, ops=tuple(ops))
        compared = in_numbers(at_the_number(node))
        return fn.transform(marked, lambda part: compared if part == marker else part)

    written, other = with_sign(comparison.node.ops), with_sign(signs)
    return any(
        trial.value(written) != trial.value(other)
        for trial in (_Trial(seed, settled) for seed in range(_TRIALS))
    )


# --------------------------------------------------------------------------
# Do the quote and the comparison speak of the same thing?
# --------------------------------------------------------------------------

_PLAIN_WORDS: Final = frozenset(
    "amount total value number count the and for not per any all has have had been with "
    "from that this than more less greater fewer higher lower larger smaller exceed over "
    "under above below least most equal each other such shall must may only also its "
    "their are was were who whom which when where whose limit threshold maximum minimum "
    "max min but up to including at no is an if or of in as by "
    "month monthly year yearly annual annually day daily week weekly hour hourly dollar "
    "pound percent percentage rate ratio input current basis applicable period sum "
    "average age aged old older younger person people individual household family member "
    "unit state source one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty "
    "fifty sixty seventy eighty ninety".split()
)
#: Units that name the counted thing: the words of a quote, the words of a name.
_KINDS: Final = (
    (r"age|aged|years? old|older|younger", r"age|aged"),
    (r"hours?", r"hours?"),
    (r"days?", r"days?"),
    (r"weeks?", r"weeks?"),
    (r"months?", r"months?"),
    (r"years?", r"years?"),
    (
        r"persons?|people|members?|individuals?",
        r"persons?|people|members?|individuals?|size",
    ),
    (
        r"child(?:ren)?|dependants?|dependents?",
        r"child(?:ren)?|dependants?|dependents?",
    ),
    (r"employees", r"employees?"),
)
_TIME_NAME = re.compile(r"\b(?:age|aged|days|weeks|months|years|quarters)\b")
_TIME_UNIT = re.compile(rf"\b(?:{_TIME}|age|old)\b")
_SO_FAR = re.compile(
    r"\b(?:used|received|taken|claimed|prior|previous|previously|already|so far|past|"
    r"earlier|counted|countable|accrued|exhausted|remaining|elapsed)\b"
)


def _words(text: str) -> set[str]:
    """Content words, without their usual endings."""
    words = set()
    for word in re.findall(r"[a-z]{2,}", text.lower().replace("_", " ")):
        stem = re.sub(r"ies$", "y", word)
        stem = re.sub(r"(?<=[a-z]{3})(?:ings?|ed|es|s)$", "", stem)
        if len(word) > 2 and word not in _PLAIN_WORDS and stem not in _PLAIN_WORDS:
            words.add(stem)
    return words


def _same_thing(name: str, reading: Reading) -> bool:
    """The name of the quantity shares a word, or the unit, with the sentence."""
    quoted = _words(reading.clause)
    if _words(name) & quoted:
        return True
    near = f"{reading.wording} {reading.unit}"
    if any(
        re.search(rf"\b(?:{unit})\b", near) and re.search(rf"\b(?:{word})\b", name)
        for unit, word in _KINDS
    ):
        return True
    # The excerpt holds the comparison and nothing that could name another quantity.
    return not quoted and not _TIME_UNIT.search(near)


def _is_certain(comparison: Comparison, reading: Reading) -> bool:
    name = re.sub(r"[\W_]+", " ", fn.render(comparison.quantity)).lower()
    if not _same_thing(name, reading):
        return False
    if comparison.product and not reading.rate:
        return False  # "less than 30 hours" says nothing about `30 * minimum_wage`
    if reading.currency or reading.rate:
        return True
    if reading.wording.startswith("up to"):
        return False  # "up to 4 children": the size of a table, not a comparison
    if _SO_FAR.search(name):
        return False
    if _TIME_UNIT.search(f"{reading.wording} {reading.unit}") or (
        not reading.unit and _TIME_NAME.search(name)
    ):
        # A person of 65 and a half is "over 65" and is counted as 65. "Not more than 3
        # months" is also right as `months < 3`, asked before the next month.
        if reading.side == LOWER:
            return False
        # "For at least 3 years" says how long a duty lasts, not when it's over.
        lead = reading.clause.partition(reading.wording)[0]
        return re.search(r"\bfor (?:\w+ ){0,3}$", lead) is None
    return True


def _own_quotes(rule: Mapping[str, Any]) -> dict[int, tuple[str, ...]]:
    """The excerpts on each formula of a rule."""
    quotes: dict[int, list[str]] = {}
    for atom in rule_proof_atoms(rule):
        place = re.match(
            r"versions\[(\d+)\]\.formula(?![\w\[])",
            normalize_proof_location(str(atom.get("path") or "")),
        )
        if place is None:
            continue
        for _field, text in proof_source_evidence_texts(atom.get("source")):
            if len(text) <= ss.MAX_EXCERPT_CHARS:
                quotes.setdefault(int(place[1]), []).append(text)
    return {version: tuple(dict.fromkeys(texts)) for version, texts in quotes.items()}


def find_comparison_sign_issues(
    content: str | Mapping[str, Any],
) -> list[ValidationIssue]:
    """Findings for one module; see the module's own text."""
    if isinstance(content, Mapping):
        payload: Any = content
    else:
        try:
            payload = yaml.safe_load(content)
        except (yaml.YAMLError, ValueError):
            return []
    if not isinstance(payload, Mapping) or payload.get("format") != "rulespec/v1":
        return []
    module = payload.get("module")
    module = module if isinstance(module, Mapping) else {}
    if str(module.get("kind") or "").strip() == "composition":
        return []
    verification = module.get("source_verification")
    unit = (
        verification.get("corpus_citation_path")
        if isinstance(verification, Mapping)
        else None
    )
    rules = payload.get("rules")
    rules = (
        [r for r in rules if isinstance(r, Mapping)] if isinstance(rules, list) else []
    )
    amounts = _parameter_values(rules)
    by_name = {str(rule.get("name")): rule for rule in rules}
    issues: list[ValidationIssue] = []
    for rule in rules:
        quotes = _own_quotes(rule)
        for version, formula in ss._rule_formulas(rule):
            texts = quotes.get(version)
            if (
                not texts
                or not re.search("[<>]", formula)
                or len(formula) > ss.MAX_FORMULA_CHARS
            ):
                continue
            try:
                tree = ss.formula_tree(formula)
            except (ss._ParseExhausted, RecursionError):
                continue
            if tree is None:
                continue
            readings = [
                (text, reading) for text in texts for reading in read_quote(text)
            ]
            try:
                # One finding for a comparison that a formula repeats.
                found = list(
                    {(c.node, c.index): c for c in comparisons(tree, amounts)}.values()
                )
                findings = [
                    _finding(comparison, readings, tree, found, by_name, amounts)
                    for comparison in found[:_MAX_COMPARISONS]
                ]
            except RecursionError:  # nested too deeply to try out
                continue
            for comparison, finding in zip(found, findings):
                if finding is None:
                    continue
                quote, reading = finding
                sign = comparison.node.ops[comparison.index]
                right = _OTHER_SIGN[sign]
                written = _shown(comparison, sign)
                name = str(rule.get("name") or "")
                number = fn.exact_text(reading.value) or str(reading.value)
                issues.append(
                    ValidationIssue(
                        f"[{CHECK_COMPARISON_SIGN.id}] Rule `{name}` versions[{version}] "
                        f"compares `{written}`, but its excerpt says "
                        f'"{ss._quote(reading.wording)}". Those words put {number} itself '
                        f"with the {'smaller' if reading.side == LOWER else 'larger'} "
                        f"amounts, and `{sign}` puts it with the others. Write "
                        f"`{_shown(comparison, right)}` and correct the companion case at "
                        f"{number}. If the excerpt speaks of another quantity, quote the "
                        "sentence that states this comparison. Excerpt: "
                        f'"{ss._quote(quote, 300)}".',
                        check=CHECK_COMPARISON_SIGN,
                        subject=IssueSubject(
                            citation=unit if isinstance(unit, str) else None, rule=name
                        ),
                        expected=_shown(comparison, right),
                        found=written,
                        evidence=ss._quote(quote, 400),
                    )
                )
    return issues


def _shown(comparison: Comparison, sign: str) -> str:
    sides = (comparison.node.left, *comparison.node.comparators)
    pair = sides[comparison.index], sides[comparison.index + 1]
    return fn.render(fn.Compare(pair[0], (sign,), (pair[1],)))


def _amount_agrees(rule: Mapping[str, Any], reading: Reading) -> bool:
    """The named amount's own excerpt and type don't speak against the reading."""
    for texts in _own_quotes(rule).values():
        for other in (one for text in texts for one in read_quote(text)):
            if other.value == reading.value and other.side not in (None, reading.side):
                return False
    dtype = str(rule.get("dtype") or "").strip().lower()
    if reading.currency:
        return dtype not in ("count", "integer")
    in_money = not reading.unit or re.match("dollars?|pounds?", reading.unit)
    return dtype != "money" or bool(in_money)


def _finding(
    comparison: Comparison,
    readings: Sequence[tuple[str, Reading]],
    tree: fn.Node,
    found: Sequence[Comparison],
    by_name: Mapping[str, Mapping[str, Any]],
    amounts: Mapping[str, frozenset[Fraction]],
) -> tuple[str, Reading] | None:
    """The quote that contradicts the sign, if that's certain."""
    here = [item for item in readings if item[1].value in comparison.values]
    sides = {reading.side for _, reading in here} - {None}
    if len(sides) != 1 or len({reading.value for _, reading in here}) != 1:
        return None
    here = [item for item in here if item[1].side is not None]
    quote, reading = here[0]
    if reading.side not in (LOWER, UPPER) or reading.side == comparison.side:
        return None
    if isinstance(comparison.limit, fn.Name) and not _amount_agrees(
        by_name.get(comparison.limit.id, {}), reading
    ):
        return None
    # The formula uses the number a second time, with another sign or an `==`.
    if any(o.side != comparison.side and reading.value in o.values for o in found):
        return None
    for node in fn.walk(tree):
        if isinstance(node, fn.Compare) and any(
            sign in ("==", "!=") for sign in node.ops
        ):
            if any(
                reading.value in _limit(s, amounts)[0]
                for s in (node.left, *node.comparators)
            ):
                return None
    if not all(_is_certain(comparison, r) for _, r in here):
        return None
    return (
        (quote, reading)
        if _changes_the_result(tree, comparison, reading.value, amounts)
        else None
    )
