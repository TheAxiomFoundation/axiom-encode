"""Refuse a sign that contradicts the words a rule quotes, in one closed form.

"More than $850" leaves out $850 and "at least $850" takes it in. "More than", "exceeds",
"not more than" and "or less" put the number with the smaller amounts, so the formula
needs ``>`` or ``<=``. "At least", "less than", "not less than" and "or more" put it with
the larger ones, so it needs ``>=`` or ``<``. A ``not``, an ``else`` or a rule that tests
the opposite doesn't change that side.

The check doesn't read sentences. It blocks only if every part has the form below and is
silent in every other case:

* the formula compares one plain amount of money, an input or a rule of the module, with
  one named amount that has the printed value on all dates of that formula version;
* the comparison alone decides a yes/no result, or which of two fixed amounts is given;
* the rule's own excerpt holds one number and one phrase of `_CLOSED` directly beside it,
  no other word of comparison (`_OTHER_WORDS`), and names the same amount (`_AMOUNTS`);
* the page prints the number only like that, and the module compares the named amount
  only like that;
* the page is a source of the US, the UK, New Zealand or Canada in English.
"""

from __future__ import annotations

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
        "Where a rule's own excerpt prints one amount of money directly beside `more "
        "than`, `exceeds`, `at least`, `less than`, `or more` or `or less`, and the "
        "formula compares the named quantity with a parameter of that value, the sign "
        "puts the amount on the side that the words put it on: `>` or `<=` for `more "
        "than`, `exceeds` and `or less`; `>=` or `<` for `at least`, `less than` and "
        "`or more`. A `not` in the excerpt or the formula doesn't change the side. The "
        "check is silent wherever the excerpt or the formula has any other form."
    ),
    why=(
        "`>` in place of `>=` gives the wrong answer to every household that has "
        "exactly the printed amount, and a test case copied from the rule hides it."
    ),
    fix=(
        "Write the sign that the finding names and correct the companion case at that "
        "amount. If the excerpt speaks of another quantity, quote the sentence that "
        "states this comparison instead."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/comparison_sign.py:find_comparison_sign_issues",
)

LOWER: Final = "lower"  # the number itself lies with the smaller amounts
UPPER: Final = "upper"  # the number itself lies with the larger amounts

_SIDE: Final = {">": LOWER, "<=": LOWER, ">=": UPPER, "<": UPPER}
_OTHER_SIGN: Final = {">": ">=", ">=": ">", "<": "<=", "<=": "<"}
_MIRRORED: Final = {">": "<", "<": ">", ">=": "<=", "<=": ">="}

# --------------------------------------------------------------------------
# The words
# --------------------------------------------------------------------------

_FIGURE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
#: One phrase and one amount, directly beside each other. "Not" may stand before it.
_CLOSED: Final = re.compile(
    r"(?:(?<!\w)(?P<before>more than|exceeds?|exceeding|at least|less than) )?"
    rf"(?<![\w$£-])(?P<currency>[$£])(?P<figure>{_FIGURE})(?![\w%]|[.,-]\d)"
    r"(?: or (?P<after>more|less)(?!\w)(?! than))?"
)
_PHRASE_SIDE: Final = {
    "more than": LOWER,
    "exceed": LOWER,
    "exceeds": LOWER,
    "exceeding": LOWER,
    "or less": LOWER,
    "at least": UPPER,
    "less than": UPPER,
    "or more": UPPER,
}
_NUMBER = re.compile(rf"(?<![\d.,]){_FIGURE}")
#: A second number, a second comparison, an exact amount, an age, a percentage, a date,
#: rounding, or an amount that adds up over time. Any of them makes the check silent.
_OTHER_WORDS: Final = re.compile(
    r"%|\b(?:"
    r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|thousands?|"
    r"millions?|billions?|half|halves|thirds?|quarters?|twice|double[ds]?|triple|"
    r"first|second|next|zero|nil|"
    r"than|more|less|least|most|over|under|above|below|beyond|within|between|"
    r"up|down|exceed\w*|excess\w*|great\w*|high\w*|low\w*|few\w*|large\w*|small\w*|"
    r"equal\w*|exact\w*|same|minimum|maximum|min|max|inclusive|exclusive|includ\w*|"
    r"exclud\w*|except\w*|unless|limit\w*|threshold\w*|ceiling|caps?|floor|"
    r"differen\w*|margin|gap|shortfall|short|"
    r"age[ds]?|old|older|younger|percent\w*|per cent\w*|rates?|"
    r"january|february|march|april|june|july|august|september|october|november|"
    r"december|until|since|date[ds]?|"
    r"round\w*|nearest|whole|"
    r"so far|total\w*|already|cumulative|aggregate\w*|lifetime|remain\w*|balance|"
    r"previous\w*|prior|past|earlier|paid|received|used|claimed|accrued|spent"
    r")\b"
)
#: The only amounts the check knows. The excerpt and the name of the quantity must name
#: the same ones. None of them is counted up from payment to payment.
_AMOUNTS: Final = re.compile(
    r"\b(income|earning|wage|resource|asset|capital|saving|rent)s?\b"
)
_READ_SOURCES: Final = re.compile(r"(?P<country>us|uk|nz|ca)(?:-[a-z-]+)?/")
_FRENCH: Final = re.compile(r"(?:^|[/-])(?:fr|fra|french|qc|quebec)(?:$|[/-])")
#: "Equal to or | more than $850": what an excerpt can leave out on its left and right.
_WIDER_BEFORE: Final = re.compile(r"(?:\b(?:or|and|to|as)|[/,(-]) ?$")
_WIDER_AFTER: Final = re.compile(r"^,? ?\(?(?:or|and|and/or) (?:equal|exact|more|less)")


@dataclass(frozen=True)
class Reading:
    """The one amount of an excerpt in the closed form."""

    value: Fraction
    side: str
    wording: str
    currency: str
    amounts: frozenset[str]


def _side_of(match: re.Match[str]) -> str | None:
    before, after = match["before"], match["after"]
    if (before is None) == (after is None):
        return None
    return _PHRASE_SIDE[before or f"or {after}"]


def _value(figure: str) -> Fraction:
    return Fraction(figure.replace(",", ""))


def read_excerpt(excerpt: str) -> Reading | None:
    """The amount and its side, or ``None`` for an excerpt in any other form."""
    text = ss._normalized_wording(excerpt)
    match = _CLOSED.search(text)
    if match is None or (side := _side_of(match)) is None:
        return None
    rest = f"{text[: match.start()]} | {text[match.end() :]}"
    if re.search(r"\d", rest) or _OTHER_WORDS.search(rest):
        return None
    if match["before"] and _WIDER_BEFORE.search(text[: match.start()]):
        return None
    return Reading(
        value=_value(match["figure"]),
        side=side,
        wording=match.group(),
        currency=match["currency"],
        amounts=frozenset(_AMOUNTS.findall(rest)),
    )


def _page_agrees(page: object, reading: Reading) -> bool:
    """Every print of the number on the page has the excerpt's side."""
    if not isinstance(page, str):
        return False
    text = ss._normalized_wording(page)
    closed = {match.start("figure"): match for match in _CLOSED.finditer(text)}
    prints = 0
    for number in _NUMBER.finditer(text):
        if _value(number.group()) != reading.value:
            continue
        match = closed.get(number.start())
        if match is None or _side_of(match) != reading.side:
            return False
        if match["before"] and _WIDER_BEFORE.search(text[: match.start()][-20:]):
            return False
        if _WIDER_AFTER.search(text[match.end() :][:20]):
            return False
        prints += 1
    return prints > 0


# --------------------------------------------------------------------------
# The formula
# --------------------------------------------------------------------------

_JUDGMENTS: Final = frozenset({"judgment", "boolean", "bool"})


@dataclass(frozen=True)
class Comparison:
    """``quantity`` against the named amount ``limit``."""

    node: fn.Compare
    quantity: str
    limit: str

    @property
    def side(self) -> str:
        sign = self.node.ops[0]
        written_first = self.node.left == fn.Name(self.quantity)
        return _SIDE[sign if written_first else _MIRRORED[sign]]


_OWN_NUMBER: Final = re.compile(
    r"(?<![\w.])(?!0(?![\d.]))\d|\b(?:floor|ceil\w*|round\w*|trunc\w*)\b"
)


class _Module:
    """The rules, the inputs and the dates of one module."""

    def __init__(self, payload: Mapping[str, Any], rules: Sequence[Mapping[str, Any]]):
        self.rules = {str(rule.get("name") or ""): rule for rule in rules}
        self.unique = len(self.rules) == len(rules)
        declared = payload.get("inputs")
        self.inputs = {
            str(item.get("name") or ""): item
            for item in (declared if isinstance(declared, list) else ())
            if isinstance(item, Mapping)
        }

    def is_parameter(self, name: str) -> bool:
        rule = self.rules.get(name)
        return rule is not None and str(rule.get("kind") or "").strip() == "parameter"

    def is_money(self, name: str) -> bool:
        item = self.rules.get(name) or self.inputs.get(name) or {}
        return str(item.get("dtype") or "").strip().lower() == "money"

    def values(self, name: str, dates: tuple[str, str]) -> set[Fraction | None]:
        """The values of a named amount on the dates of one formula version."""
        rule = self.rules[name]
        return {
            ss._parameter_value(formula)
            for version, formula in ss._rule_formulas(rule)
            if (span := _dates(rule, version)) is None
            or (span[0] < dates[1] and dates[0] < span[1])
        }

    def reached(self, name: str) -> set[str]:
        """``name`` and every name that its rule reads, itself or through others."""
        seen: set[str] = set()
        pending = [name]
        while pending:
            here = pending.pop()
            if here in seen:
                continue
            seen.add(here)
            for _version, formula in ss._rule_formulas(self.rules.get(here, {})):
                pending.extend(re.findall(r"[A-Za-z_]\w*", formula))
        return seen

    def is_plain_amount(self, name: str) -> bool:
        """An input, or a rule without a number of its own and without rounding.

        ``income + 1 <= limit`` is right for "less than" in whole dollars, also if the
        1 stands in the rule that the comparison names.
        """
        return not any(
            _OWN_NUMBER.search(formula)
            for here in self.reached(name)
            if here in self.rules and not self.is_parameter(here)
            for _version, formula in ss._rule_formulas(self.rules[here])
        )


def _dates(rule: Mapping[str, Any], version: int) -> tuple[str, str] | None:
    """First day of a version and first day of the next one, as ISO dates."""
    starts = [
        str(item.get("effective_from") or "")[:10]
        for item in rule.get("versions") or ()
        if isinstance(item, Mapping)
    ]
    if len(starts) != len(rule["versions"]) or any(
        re.fullmatch(r"\d{4}-\d\d-\d\d", start) is None for start in starts
    ):
        return None
    later = [start for start in starts if start > starts[version]]
    return starts[version], min(later, default="9999-12-31")


def _tree(formula: str) -> fn.Node | None:
    if len(formula) > ss.MAX_FORMULA_CHARS:
        return None
    try:
        return ss.formula_tree(formula)
    except (ss._ParseExhausted, RecursionError):
        return None


def _conditions(node: fn.Node) -> Iterator[fn.Node]:
    """The parts of a condition that ``and``, ``or`` and ``not`` join."""
    if isinstance(node, fn.BoolOp):
        for value in node.values:
            yield from _conditions(value)
    elif isinstance(node, fn.Unary) and node.op == "not":
        yield from _conditions(node.operand)
    else:
        yield node


def _condition(
    rule: Mapping[str, Any], tree: fn.Node, module: _Module, dates: tuple[str, str]
) -> fn.Node | None:
    """The condition that alone decides the result of the rule."""
    if not isinstance(tree, fn.If):
        judgment = str(rule.get("dtype") or "").strip().lower() in _JUDGMENTS
        return tree if judgment else None
    amounts = []
    for arm in (tree.body, tree.orelse):
        if isinstance(arm, fn.Num):
            amounts.append({arm.value})
        elif isinstance(arm, fn.Name) and module.is_parameter(arm.id):
            amounts.append(module.values(arm.id, dates))
        else:
            return None
    # Two fixed amounts that differ on every date: the condition always matters.
    if None in amounts[0] | amounts[1] or amounts[0] & amounts[1]:
        return None
    return tree.test


def _comparison(
    condition: fn.Node, module: _Module, value: Fraction, dates: tuple[str, str]
) -> Comparison | None:
    """The one comparison with the printed value, if the condition has the form."""
    found = None
    names: list[str] = []
    for part in _conditions(condition):
        if isinstance(part, fn.Name):
            names.append(part.id)
            continue
        if not isinstance(part, fn.Compare) or len(part.ops) != 1:
            return None
        sides = (part.left, part.comparators[0])
        with_value = [
            side
            for side in sides
            if (isinstance(side, fn.Num) and side.value == value)
            or (
                isinstance(side, fn.Name)
                and module.is_parameter(side.id)
                and value in module.values(side.id, dates)
            )
        ]
        if not with_value:
            if not all(isinstance(side, (fn.Name, fn.Num, fn.Lit)) for side in sides):
                return None
            names.extend(side.id for side in sides if isinstance(side, fn.Name))
            continue
        if found is not None or len(with_value) != 1 or part.ops[0] not in _SIDE:
            return None
        limit = with_value[0]
        quantity = sides[1] if sides[0] is limit else sides[0]
        if not isinstance(limit, fn.Name) or not isinstance(quantity, fn.Name):
            return None
        if module.values(limit.id, dates) != {value}:
            return None
        found = Comparison(part, quantity.id, limit.id)
    if found is None:
        return None
    # No other fact of the condition may hang on the same quantity.
    if any(
        (name not in module.inputs and name not in module.rules)
        or found.quantity in module.reached(name)
        for name in names
    ):
        return None
    return found


def _compared_one_way(module: _Module, comparison: Comparison) -> bool:
    """No other comparison in the module treats the named amount in another way."""
    limit = fn.Name(comparison.limit)
    for rule in module.rules.values():
        for _version, formula in ss._rule_formulas(rule):
            if not re.search(rf"\b{re.escape(comparison.limit)}\b", formula):
                continue
            tree = _tree(formula)
            if tree is None:
                return False
            for part in fn.walk(tree):
                if not isinstance(part, fn.Compare) or limit not in tuple(
                    fn.walk(part)
                ):
                    continue
                if len(part.ops) != 1 or part.ops[0] not in _SIDE:
                    return False
                if part.comparators[0] == limit:
                    side = _SIDE[part.ops[0]]
                elif part.left == limit:
                    side = _SIDE[_MIRRORED[part.ops[0]]]
                else:
                    return False
                if side != comparison.side:
                    return False
    return True


# --------------------------------------------------------------------------
# The finding
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Atom:
    citation: str
    place: str
    excerpt: str


def _atoms(rule: Mapping[str, Any]) -> tuple[_Atom, ...]:
    return tuple(
        _Atom(
            str(source.get("corpus_citation_path") or "").strip(),
            normalize_proof_location(str(atom.get("path") or "")),
            text,
        )
        for atom in rule_proof_atoms(rule)
        if isinstance(source := atom.get("source"), Mapping)
        for _field, text in proof_source_evidence_texts(source)
    )


def _speaks_of_something_else(
    excerpt: str, other: Reading | None, reading: Reading
) -> bool:
    """A second excerpt of the rule says nothing about the amount or the number."""
    text = ss._normalized_wording(excerpt)
    if reading.amounts & frozenset(_AMOUNTS.findall(text)):
        return False
    if other is not None:
        return other.value != reading.value
    return not re.search(r"\d", text) and _OTHER_WORDS.search(text) is None


def _is_read(citation: str, currency: str) -> bool:
    match = _READ_SOURCES.match(citation)
    if match is None or _FRENCH.search(citation):
        return False
    return (currency == "£") == (match["country"] == "uk")


def _finding(
    rule: Mapping[str, Any],
    version: int,
    formula: str,
    module: _Module,
    source_texts: Mapping[str, str | None],
) -> tuple[_Atom, Reading, Comparison] | None:
    """The excerpt that contradicts the sign, if every part has the closed form."""
    dates = _dates(rule, version)
    atoms = [
        atom
        for atom in _atoms(rule)
        if re.match(rf"versions\[(?!{version}\])", atom.place) is None
    ]
    place = f"versions[{version}].formula"
    readings = [(atom, read_excerpt(atom.excerpt)) for atom in atoms]
    chosen = [
        (atom, reading)
        for atom, reading in readings
        if reading is not None and atom.place == place and reading.amounts
    ]
    if dates is None or not chosen or (tree := _tree(formula)) is None:
        return None
    condition = _condition(rule, tree, module, dates)
    if condition is None:
        return None
    for atom, reading in chosen:
        comparison = _comparison(condition, module, reading.value, dates)
        if comparison is None or comparison.side == reading.side:
            continue
        name = comparison.quantity.replace("_", " ").lower()
        limit_atoms = _atoms(module.rules[comparison.limit])
        if (
            _is_read(atom.citation, reading.currency)
            and (comparison.quantity in module.inputs)
            != (comparison.quantity in module.rules)
            and not module.is_parameter(comparison.quantity)
            and module.is_money(comparison.quantity)
            and module.is_money(comparison.limit)
            and module.is_plain_amount(comparison.quantity)
            and frozenset(_AMOUNTS.findall(name)) == reading.amounts
            and _OTHER_WORDS.search(name) is None
            and all(
                other == reading
                or _speaks_of_something_else(one.excerpt, other, reading)
                for one, other in readings
            )
            and limit_atoms
            and all(one.citation == atom.citation for one in limit_atoms)
            and _compared_one_way(module, comparison)
            and _page_agrees(source_texts.get(atom.citation), reading)
        ):
            return atom, reading, comparison
    return None


def find_comparison_sign_issues(
    content: str | Mapping[str, Any],
    *,
    source_texts: Mapping[str, str | None] | None = None,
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
    head = payload.get("module")
    if isinstance(head, Mapping) and str(head.get("kind") or "") == "composition":
        return []
    rules = payload.get("rules")
    rules = (
        [r for r in rules if isinstance(r, Mapping)] if isinstance(rules, list) else []
    )
    module = _Module(payload, rules)
    if not module.unique:
        return []
    issues: list[ValidationIssue] = []
    for name, rule in module.rules.items():
        for version, formula in ss._rule_formulas(rule):
            if not re.search("[<>]", formula):
                continue
            finding = _finding(rule, version, formula, module, source_texts or {})
            if finding is None:
                continue
            atom, reading, comparison = finding
            node = comparison.node
            sign = node.ops[0]
            written = fn.render(node)
            right = fn.render(
                fn.Compare(node.left, (_OTHER_SIGN[sign],), node.comparators)
            )
            amount = (
                f"{reading.currency}{fn.exact_text(reading.value) or reading.value}"
            )
            side = "smaller" if reading.side == LOWER else "larger"
            issues.append(
                ValidationIssue(
                    f"[{CHECK_COMPARISON_SIGN.id}] Rule `{name}` versions[{version}] "
                    f"compares `{written}`, but its excerpt says "
                    f'"{reading.wording}". Those words put {amount} itself with the '
                    f"{side} amounts, and `{sign}` puts it with the others. Write "
                    f"`{right}` and correct the companion case with "
                    f"`{comparison.quantity}` at {amount}. If the excerpt speaks of "
                    "another quantity, quote the sentence that states this comparison. "
                    f'Excerpt: "{ss._quote(atom.excerpt, 300)}".',
                    check=CHECK_COMPARISON_SIGN,
                    subject=IssueSubject(
                        citation=atom.citation, rule=name, field=atom.place
                    ),
                    expected=right,
                    found=written,
                    evidence=ss._quote(atom.excerpt, 400),
                )
            )
    return issues
