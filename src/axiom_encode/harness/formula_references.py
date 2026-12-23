"""An item of a formula that another section works out.

A list that explains a formula can say "net kite income is the net kite income,
calculated using the formula in section KE 3". The word "calculated" makes the
list a computation of its own, but the arithmetic is in section KE 3. Here the
item is one amount that comes in from outside. So the case that shows the formula
shows the list too, when its rule gives what the formula prints: the formula is
worked out with the case's own amounts, the item among them, and compared.
"""

import ast
import functools
import itertools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from typing import Any, NamedTuple

# A word of a plain noun phrase. The words left out can join, change or limit an
# amount, and so can a word in -ing, -ed or -ly ("ignoring", "reduced").
_NOUN = (
    r"(?!(?:after|all|an?|and|any|as|at|average|before|both|but|by|each|either|every|"
    r"except|for|from|greater|half|if|in|into|less|lesser|minus|not|of|on|only|or|"
    r"over|per|plus|than|that|the|times|to|total|under|unless|until|up|when|where|"
    r"which|while|who|with|without)\b|[\w’'-]*(?:ing|ed|ly)\b)[^\W\d_][\w’'-]*"
)
_NOUNS = rf"{_NOUN}(?:\s+{_NOUN}){{0,3}}"
# "for a relationship period containing the entitlement period".
_FOR = (
    rf"(?:\s*,?\s*\bfor\s+(?:an?|that|the|this)\s+{_NOUNS}"
    rf"(?:\s+containing\s+(?:an?|the)\s+{_NOUNS})?)*"
)
# An item's name opens a line, or follows a colon, a dash or a label.
_DEFINITION = re.compile(
    r"(?:^|[—:;]|\([0-9A-Za-z]{1,4}\))[ \t]*"
    r"(?P<item>[^\W\d_][\w’'-]*(?:[ \t]+[\w’'-]+){0,7}?)\s+(?:is|means)\b",
    re.MULTILINE,
)
_REFERENCE = re.compile(
    # It is "the amount", or is named once more: "the person's net kite income".
    rf"{_DEFINITION.pattern}\s+(?:(?:an?|the)\s+(?:amount|"
    rf"(?:(?:{_NOUN}\s+){{0,3}}{_NOUN}[’']s\s+)?(?:(?=[A-Z])(?i:{_NOUN})\s+)*(?P=item))"
    rf"{_FOR}\s*,?\s*)?(?P<reference>\b(?:as\s+)?(?:calculated|computed)\s+"
    r"(?:using\s+the\s+formula\s+in|under)\s+"
    # One section, with its subsections and its heading in brackets.
    r"section\s+(?P<section>(?:[A-Z]{1,3}\s?)?\d+[A-Z]{0,3}(?:[.–-]\d+[A-Z]{0,3})*)"
    rf"(?:[\s\ufeff]*\([0-9A-Za-z]{{1,5}}\))*(?:\s*\((?=[A-Z])(?i:Meaning\b|{_NOUN})[^()\d]{{2,160}}\))?)"
    rf"{_FOR}",
    re.MULTILINE,
)
_LABEL = r"(?:[0-9A-Za-z]{1,4}\n|\([0-9A-Za-z]{1,4}\))[ \t]*"
_PERSONS = rf"(?:(?:an?|and|or|the|their|{_NOUN}),?(?:\s+|(?=[;:.]|\Z)))++"
# What may follow a reference: whose amount it is ("of— i the person; or ii the
# person and their partner"), and then the end of the text or the next item. A
# full stop can also end the list, before a new label or a heading with one.
_END = re.compile(
    rf"(?:\s*,?\s*of\s*—\s*{_LABEL}{_PERSONS}(?:;\s*or\s+{_LABEL}{_PERSONS})*)?\s*"
    rf"(?:[.:;]?\s*\Z|\.\s*(?:[^\n]*[^\n.:;]\n)?{_LABEL}"
    rf"|[:;]\s*(?:and\s+)?{_LABEL}[^\n—:;()]{{2,80}}?\s(?:is|means)\b)"
)
_SIGNS = dict(zip("−–-+×*÷/", "---+**//"))
_TOKEN = re.compile(
    r"\s*(?:(?P<sign>[-−–+×*÷/])(?=\s)|(?P<bracket>[()\[\]])"
    r"|\$?(?P<number>\d[\d,]*(?:\.\d+)?)(?P<percent>%?)"
    r"|(?P<name>[^\W\d_][\w’'-]*(?:[ \t]+\w[\w’'-]*)*))"
)
_AROUND_A_FORMULA = re.compile(r"[\n—:;=]|[.,](?!\d)|\b(?:is|equals?(?:\s+to)?)\b")
_FILLERS = frozenset("a an and for in of on or s the to".split())
# A label that opens a subsection: "3" on a line of its own, or "(3)".
_SUBSECTION = re.compile(
    r"^[ \t]*(?:\d{1,3}[A-Z]{0,2}[ \t]*$|\(\d{1,3}[A-Z]{0,2}\))", re.M
)
_NOTHING = re.compile(r"\b(?:nil|zero)\b(?!-)", re.I)
# Both sides of a comparison in a rule: "income * 2 > limit".
_SIDE = r"(?:[^<>=!:,()\n]|\([^()\n]*\))+"
_COMPARISON = re.compile(rf"({_SIDE})(?:[<>]=?|[=!]=)(?={_SIDE})")
_JOINT = re.compile(r"\b(?:if|and|or|not|else)\b")
_TEXT = re.compile(r"'([^'\n]*)'|\"([^\"\n]*)\"")
# Less and more than any amount in a case, to try a rule with.
_SIZES = (-1, 1, 1_000_000_000)
# How often, at most, to work out a rule. It takes a few seconds for a large one.
_TRIES = 4_000


class Reference(NamedTuple):
    item: str
    section: str


class _Formula(NamedTuple):
    """A printed formula: "(x0 - x1) * x2 / 52", and what x0, x1 and x2 are."""

    expression: str
    operands: tuple[str, ...]


class _Explained(NamedTuple):
    """What a list with such items explains."""

    clause: Any
    formula: _Formula
    # The section that works out an item, and the number that this one sets.
    sections: dict[str, str]
    numbers: dict[str, list[Decimal]]
    # The words of every amount that the formula or the list names.
    names: set[frozenset[str]]

    def is_name_of(self, operand: str, name: str) -> bool:
        """Whether a name holds an operand's words, and not those of a longer one."""
        words, held = _words(operand), _words(name)
        return frozenset() < words <= held and not any(
            words < other <= held for other in self.names
        )

    def names_an_operand(self, name: str) -> bool:
        return any(self.is_name_of(operand, name) for operand in self.formula.operands)


@functools.lru_cache(maxsize=4096)
def _words(text: str) -> frozenset[str]:
    words = re.findall(r"[^\W_]+", text.lower())
    return frozenset(word.removesuffix("s") for word in words if word not in _FILLERS)


def _plain(text: str) -> str:
    return re.sub(r"^(?:an?|the) ", "", " ".join(text.lower().split()))


def _parts(path: str) -> list[str]:
    return [re.sub(r"[\W_]", "", part) for part in re.split("[:/]", path.lower())]


def _is_here(section: str, source_text: str, citation_path: str) -> bool:
    """Whether a section can be the one being encoded, or a part of its text."""
    parts, [number] = _parts(citation_path), _parts(section)
    name = r"\s*".join(map(re.escape, section.split()))
    heading = rf"^[ \t]*(?:(?i:section|sec\.)|§+)?[ \t]*{name}\.?[ \t]*(?:[A-Z]|$)"
    return (
        number in {*parts, *map("".join, itertools.pairwise(parts))}
        or re.search(heading, source_text, re.MULTILINE) is not None
    )


def _is_from(section: str, target: str, citation_path: str) -> bool:
    """Whether an import comes from another section of the same law."""
    from . import source_completeness as sc

    [number], parts = _parts(section), _parts(target)
    for own in sc._own_unit_targets(citation_path):
        *law, _ = _parts(own)
        if parts[: len(law)] == law and len(parts) > len(law):
            place = parts[len(law)]
            if number in (place, "".join(law[-1:]) + place):
                return True
    return False


def _states_operation(text: str) -> bool:
    from . import source_completeness as sc

    return bool(
        sc.source_states_explicit_computation(text)
        or sc._UNREAD_OPERATION.search(text)
        or sc._formula_operation_kinds(text)
        or any(sign.search(text) for sign in sc._MARKED_CLAUSE_OPERATIONS.values())
    )


def references(
    clause: Any, source_text: str, citation_path: str
) -> tuple[Reference, ...]:
    """Each item of a clause that another section works out.

    Empty when the clause also states anything that can be a computation: an
    operation, a change to the other section's amount, or a reference to a
    formula of this section.
    """
    matches = [*_REFERENCE.finditer(clause.text)]
    if not matches:
        return ()
    defined = [_words(match["item"]) for match in _DEFINITION.finditer(source_text)]
    found, rest = [], clause.text
    for match in matches:
        item, section = match["item"], match["section"]
        if (
            len(_words(item)) < 2
            or defined.count(_words(item)) > 1
            or _is_here(section, source_text, citation_path)
            or not _END.match(clause.text[match.end() :] + source_text[clause.end :])
        ):
            return ()
        found.append(Reference(item, section))
        start, end = match.span("reference")
        rest = rest[:start] + " " * (end - start) + rest[end:]
    return () if _states_operation(rest) else tuple(found)


def _is_only_a_list(clause: Any, clauses: Iterable[Any], source_text: str) -> bool:
    """Whether the rest of the clause's subsection states no operation either.

    A semicolon ends a clause, so the other items of the list can be outside it.
    Another formula clause has a demand of its own.
    """
    start, end = 0, len(source_text)
    for label in _SUBSECTION.finditer(source_text):
        if label.start() <= clause.start:
            start = label.end()
        elif label.start() >= clause.end:
            end = label.start()
            break
    rest = source_text
    for other in clauses:
        rest = rest[: other.start] + " " * (other.end - other.start) + rest[other.end :]
    rest = rest[start:end]
    return not (_states_operation(rest) or _NOTHING.search(source_text[start:end]))


def _read_formula(text: str) -> _Formula | None:
    """Read a text that is nothing but a printed formula."""
    from . import source_completeness as sc

    text, place = text.strip(), 0
    parts: list[str] = []
    operands: list[str] = []
    while place < len(text):
        token = _TOKEN.match(text, place)
        if token is None:
            return None
        place = token.end()
        if token["sign"]:
            parts.append(_SIGNS[token["sign"]])
        elif token["bracket"]:
            parts.append("(" if token["bracket"] in "([" else ")")
        elif token["number"]:
            number = token["number"].replace(",", "")
            parts.append(f"({number} / 100)" if token["percent"] else number)
        else:
            name = _plain(token["name"])
            if name not in operands:
                operands.append(name)
            parts.append(f"x{operands.index(name)}")
    expression = " ".join(parts)
    tree = sc._parse_formula_expression(expression)
    arithmetic = (ast.BinOp, ast.operator, ast.Name, ast.Load, ast.Constant)
    if not isinstance(tree, ast.BinOp) or not all(
        isinstance(node, arithmetic) for node in ast.walk(tree)
    ):
        return None
    return _Formula(expression, tuple(operands))


def _explained(
    clause: Any, clauses: Iterable[Any], source_text: str, citation_path: str
) -> _Explained | None:
    """The formula that a list explains, when the list has items from elsewhere.

    One other clause must name them all, and print one formula with each of them.
    """
    sections = {
        _plain(item): section
        for item, section in references(clause, source_text, citation_path)
    }
    clauses = [*clauses]
    if not sections or not _is_only_a_list(clause, clauses, source_text):
        return None
    naming = [
        other
        for other in clauses
        if other is not clause
        and all(re.search(rf"\b{re.escape(i)}\b", _plain(other.text)) for i in sections)
    ]
    if len(naming) != 1:
        return None
    formulas = [
        formula
        for text in _AROUND_A_FORMULA.split(naming[0].text)
        if (formula := _read_formula(text)) and sections.keys() <= {*formula.operands}
    ]
    if len(formulas) != 1:
        return None
    [formula] = formulas
    numbers = {
        operand: [
            Decimal(number.replace(",", "")) / (100 if percent else 1)
            for number, percent in re.findall(
                rf"\b{re.escape(operand)} (?:is|means|equals) \$?(\d[\d,]*(?:\.\d+)?)"
                r"( ?%| per ?cent\b)?",
                _plain(source_text),
            )
        ]
        for operand in formula.operands
    }
    listed = (match["item"] for match in _DEFINITION.finditer(clause.text))
    names = {_words(name) for name in (*listed, *formula.operands)}
    return _Explained(naming[0], formula, sections, numbers, names)


def _identifiers(rules: Iterable[dict]) -> set[str]:
    from . import source_completeness as sc

    formulas = "\n".join(map(sc._rule_formula_text, rules))
    return set(sc._FORMULA_IDENTIFIER.findall(formulas))


def _read_rules(name: str, rules: Mapping[str, dict]) -> dict[str, dict]:
    """A rule and the local rules that it reads, however many steps away."""
    read: dict[str, dict] = {}
    names = [name]
    while names:
        if (name := names.pop()) in rules and name not in read:
            # A rule can round its result, and the formula prints no rounding.
            read[name] = {k: v for k, v in rules[name].items() if k != "rounding"}
            names += sorted(_identifiers([rules[name]]))
    return read


def _is_amount(value: Any) -> bool:
    return type(value) in (int, float, Decimal)


def _same(left: Any, right: Any) -> bool:
    """Whether two results are one amount, but for the last digits of a division."""
    from . import source_completeness as sc

    a, b = map(sc._rulespec_runtime_decimal, (left, right))
    return a is not None and b is not None and abs(a - b) < Decimal("1e-9")


class _TriedEnough(Exception):
    """A rule has been worked out as often as it may be."""


class _Rule(NamedTuple):
    """A rule for a printed formula, with all that it reads."""

    explained: _Explained
    name: str
    rules: dict[str, dict]
    # The names and the numbers in its formulas, and the names in those that give
    # an amount.
    read: set[str]
    numbers: set[Decimal]
    texts: set[str]
    comparisons: list[tuple[str, str]]
    asked: set[str]
    environment: dict[str, Any]
    # The module that each import comes from.
    imports: dict[str, str]
    citation_path: str
    tries: Iterator[int]


class _Run:
    """One case of a rule, worked out next to the formula that the text prints.

    ``held`` has the values of imports, which have none here, and of anything
    else that shall differ from the case.
    """

    def __init__(self, rule: _Rule, case: dict[str, Any], held: dict[str, Any]) -> None:
        from . import source_completeness as sc

        if next(rule.tries, None) is None:
            raise _TriedEnough
        self.rule, self.case, self.held = rule, case, held
        given = sc._case_input_formula_environment(case) or {}
        inputs = {
            key: value
            for key, value in (case["input"] if given else {}).items()
            if not held.keys() & sc._input_key_names(key)
        }
        values = sc._case_dependency_environment(
            {name: body for name, body in rule.rules.items() if name not in held},
            case | {"input": inputs},
            formula_environment=rule.environment | held,
            require_asserted_value=False,
        )
        self.result = values.pop(rule.name, None)
        self.constants = sc._formula_environment_for_case(rule.environment, case)
        self.amounts = {
            name: value
            for name, value in (self.constants | values | given | held).items()
            if name in rule.read
        }
        self.outside = {
            name: value for name, value in (given | held).items() if name in rule.read
        }

    def can_be(self, operand: str, name: str) -> bool:
        """Whether an amount can stand for an operand of the formula."""
        explained = self.rule.explained
        if not explained.is_name_of(operand, name):
            return False
        if section := explained.sections.get(operand):
            target = self.rule.imports.get(name)
            return name in self.outside and (
                target is None or _is_from(section, target, self.rule.citation_path)
            )
        numbers = explained.numbers[operand]
        return not numbers or any(
            _same(self.constants.get(name), number) for number in numbers
        )

    def printed(self, names: tuple[str, ...]) -> Decimal | None:
        """The value of the printed formula, with these names for its operands."""
        from . import source_completeness as sc

        values = {f"x{i}": self.amounts.get(name) for i, name in enumerate(names)}
        expression = self.rule.explained.formula.expression
        return sc._rulespec_runtime_decimal(
            sc._evaluate_rulespec_formula(expression, environment=values)
        )

    @functools.cached_property
    def matches(self) -> list[tuple[str, ...]]:
        """The names for the operands with which the formula gives the result."""
        choices = [
            [name for name in self.amounts if self.can_be(operand, name)]
            for operand in self.rule.explained.formula.operands
        ]
        found = []
        for place, names in enumerate(itertools.product(*choices)):
            if place and next(self.rule.tries, None) is None:
                raise _TriedEnough
            if len({*names}) == len(names) and _same(self.printed(names), self.result):
                found.append(names)
        return found

    def is_zero(self) -> bool:
        return _same(self.result, 0)

    def is_above_zero(self) -> bool:
        return _is_amount(self.result) and self.result > 0

    def changed(self, values: dict[str, Any]) -> "_Run":
        return _Run(self.rule, self.case, self.held | values)

    def turning_points(self, name: str) -> Iterator[Decimal]:
        """The amounts at which a comparison in the rule turns.

        Read from how far its two sides are apart now, and one unit further.
        """
        from . import source_completeness as sc

        other = self.changed({name: self.outside[name] + 1})
        for sides in self.rule.comparisons:
            here, there = (
                [
                    sc._rulespec_runtime_decimal(
                        sc._evaluate_rulespec_formula(side, environment=run.amounts)
                    )
                    for side in sides
                ]
                for run in (self, other)
            )
            if None not in (*here, *there):
                gap = here[0] - here[1]
                if step := there[0] - there[1] - gap:
                    yield Decimal(str(self.outside[name])) - gap / step

    def with_other_amounts(
        self, names: tuple[str, ...]
    ) -> "Iterator[tuple[str, _Run]]":
        """This run with one amount changed: to less or more than any amount in a
        case, or to a number that decides something in the rule or just above it."""
        limits = [*self.rule.numbers, *(self.amounts[name] for name in names)]
        limits += filter(_is_amount, map(self.constants.get, self.rule.read))
        for name, value in self.outside.items():
            if _is_amount(value):
                near = {*limits, *self.turning_points(name)}
                sizes = {*_SIZES, *near, *(number + 1 for number in near)}
                for size in sorted(sizes - {value}):
                    yield name, self.changed({name: size})

    def ends(self) -> bool:
        """Whether the result is zero, and is zero or right for other amounts too.

        A rule can give zero for a reason that the formula doesn't print. But a
        floor can also turn the result of a wrong branch into zero.
        """
        return self.is_zero() and all(
            run.matches or run.is_zero() for _name, run in self.with_other_amounts(())
        )

    def follows(self, names: tuple[str, ...]) -> bool:
        """Whether the formula with these names gives the result for other amounts.

        When an amount of the formula changes, zero only stands for a value that
        isn't above zero.
        """
        for name, run in self.with_other_amounts(names):
            if names in run.matches:
                continue
            printed = run.printed(names)
            if printed is None:
                # The formula has no value to compare, as in a division by zero.
                continue
            if not (run.is_zero() and printed <= 0 if name in names else run.ends()):
                return False
        return True

    def stays_right(self) -> bool:
        """Whether the formula gives the result with other answers and amounts.

        An answer can pick another amount for an operand, or end the credit. It
        comes from the case or from a local rule, which can ask for an amount.
        """
        answers = {
            name: (True, False)
            if isinstance(self.amounts[name], bool)
            else (*sorted(self.rule.texts), "another answer")
            for name in sorted(self.rule.asked & self.amounts.keys())
            if isinstance(self.amounts[name], (bool, str))
        }
        others = itertools.product(*answers.values())
        # The case's own answers come first: a local rule's can turn with an amount.
        for given in itertools.chain([()], others):
            run = self.changed(dict(zip(answers, given)))
            if not run.ends() and not any(map(run.follows, run.matches)):
                return False
        return True


def _trials(rule: _Rule, case: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Values for the imports of a rule that can be amounts of the formula.

    Each gets its own, in rising and in falling order: `max(0, a - b)` gives
    nothing where `b` is the larger.
    """
    from . import source_completeness as sc

    given = sc._case_input_formula_environment(case) or {}
    imported = sorted((rule.imports.keys() & rule.read) - given.keys())
    names = [name for name in imported if rule.explained.names_an_operand(name)]
    if not names:
        yield {}
        return
    for size, order in itertools.product(_SIZES[1:], (names, names[::-1])):
        yield {name: size * place for place, name in enumerate(order, 1)}
    if len(names) > 2:
        # In `a - b - c`, one is larger than all the others together.
        for large in names:
            rising = {name: place for place, name in enumerate(names, 1)}
            yield rising | {large: _SIZES[-1]}


def _gives_the_formula(
    rule: _Rule, cases: Sequence[dict[str, Any]], shows: Callable[[dict], bool]
) -> bool:
    """Whether a rule gives what the formula prints.

    In every case it gives the value of the printed formula, or zero. In as many
    cases above zero as there are tries for, that stays so with other answers and
    amounts. One of these cases must show the list.
    """
    from . import source_completeness as sc

    # A formula that changes over time would need a case for each version.
    if any(sc._unambiguous_rule_formula_text(r) is None for r in rule.rules.values()):
        return False
    runs = []
    proven = False
    try:
        for case in cases:
            for held in _trials(rule, case):
                run = _Run(rule, case, held)
                if not all(
                    _is_amount(value) or isinstance(value, (bool, str))
                    for value in run.outside.values()
                ):
                    # A date, for one, can decide something that isn't tried.
                    return False
                if not run.matches and not run.is_zero():
                    return False
                if run.is_above_zero():
                    runs.append(run)
        for run in runs:
            # An amount that is zero, or the same as another, can hide a mistake.
            amounts = [name for name in run.outside if _is_amount(run.outside[name])]
            other = run.changed(
                {
                    name: run.outside[name] + place
                    for place, name in enumerate(amounts, 1)
                }
            )
            if not (other if other.is_above_zero() else run).stays_right():
                return False
            proven = proven or shows(run.case)
    except _TriedEnough:
        pass
    return proven


def _comparisons(formulas: str) -> list[tuple[str, str]]:
    """The two sides of each comparison, as far as they can be told apart."""
    found = []
    for match in _COMPARISON.finditer(formulas):
        right = re.match(r"[<>=!]*(" + _SIDE + ")", formulas[match.end() :])
        if right:
            left = _JOINT.split(match[1])[-1].strip()
            found.append((left, _JOINT.split(right[1])[0].strip()))
    # `max(0, a - b)` turns where its two arguments are the same.
    for match in re.finditer(r"\b(?:max|min)\s*\(", formulas):
        depth, start, arguments = 0, match.end(), []
        for place in range(start, len(formulas)):
            sign = formulas[place]
            if sign in ",)" and not depth:
                arguments.append(formulas[start:place].strip())
                start = place + 1
                if sign == ")":
                    break
            depth += (sign == "(") - (sign == ")")
        found += itertools.combinations(arguments, 2)
    return found


def _rule_for(
    explained: _Explained,
    name: str,
    rules: Mapping[str, dict],
    environment: dict[str, Any],
    imports: dict[str, str],
    citation_path: str,
) -> _Rule:
    from . import source_completeness as sc

    read = _read_rules(name, rules)
    formulas = "\n".join(map(sc._rule_formula_text, read.values()))
    asking = [rule for rule in read.values() if rule.get("dtype") != "Judgment"]
    return _Rule(
        explained=explained,
        name=name,
        rules=read,
        read=_identifiers(read.values()),
        numbers={*map(Decimal, re.findall(r"\b\d+(?:\.\d+)?\b", formulas))},
        texts={one or two for one, two in _TEXT.findall(formulas)},
        comparisons=_comparisons(formulas),
        asked=_identifiers(asking),
        environment=environment,
        imports=imports,
        citation_path=citation_path,
        tries=iter(range(_TRIES)),
    )


def _for_the_formula(
    explained: _Explained,
    listed: Any,
    clauses: Mapping[Any, set[str]],
    rules: Mapping[str, dict],
    source_text: str,
) -> set[str]:
    """The rules for the formula, or for words that refer to it.

    "Calculated using the formula in subsection (2)" and "determined under
    subsection (2)" refer to it. A text with another printed formula doesn't, and
    a rule for an item of the list is no rule for the formula.
    """
    labels = [
        label[0].strip(" \t()")
        for label in _SUBSECTION.finditer(source_text, 0, explained.clause.end)
    ]
    place = re.escape(labels[-1]) if labels else r"\w+"
    names_it = re.compile(rf"\b(?:subsection|paragraph)s?\s+\(?{place}\b", re.I)

    def refers(text: str) -> bool:
        return names_it.search(text) is not None or (
            re.search(r"\bformula\b", text) is not None
            and not any(map(_read_formula, _AROUND_A_FORMULA.split(text)))
        )

    found = set(clauses[explained.clause])
    for other, names in clauses.items():
        if other is not listed and refers(other.text):
            found |= names
    items = " ".join(listed.text.split())
    for name, rule in rules.items():
        for atom in ((rule.get("metadata") or {}).get("proof") or {}).get(
            "atoms"
        ) or ():
            source = atom.get("source") if isinstance(atom, dict) else None
            text = str(source.get("excerpt")) if isinstance(source, dict) else ""
            if " ".join(text.split())[:40] not in items and refers(text):
                found.add(name)
    return found


def _works_it_out_again(
    rule: _Rule, rules: Mapping[str, dict], bound: Iterable[str]
) -> Iterator[str]:
    """The other rules that take the place of a rule for the formula.

    A credit that is worked out next to the right rule, and not from it, can be
    wrong. Such a rule takes two operands of the formula for amounts, or takes one
    and is ``bound`` to the formula or to a clause that refers to it.
    """
    operands = rule.explained.formula.operands
    others = {k: v for k, v in rules.items() if k != rule.name}
    amounts = {k: v for k, v in others.items() if v.get("dtype") != "Judgment"}
    for name in sorted(rules.keys() - rule.rules.keys()):
        read = _identifiers(_read_rules(name, amounts).values())
        taken = sum(
            any(rule.explained.is_name_of(operand, held) for held in read)
            for operand in operands
        )
        if taken > (name not in bound):
            yield name


def shown(
    clauses: Mapping[Any, set[str]],
    cases: Mapping[str, Sequence[dict[str, Any]]],
    shows: Callable[[Any, str, dict[str, Any]], bool],
    *,
    rules: Mapping[str, dict],
    environment: dict[str, Any],
    payload: Any,
    source_text: str,
    citation_path: str,
) -> Iterator[Any]:
    """The clauses that need no evidence of their own.

    ``clauses`` holds the rules bound to each formula clause, so a rule must
    still quote the item. ``shows`` tells whether one case of a rule shows a
    clause, as for any other formula.
    """
    from .import_load_guard import import_items

    imports = {}
    for item in import_items(payload):
        target, _, name = item.partition("#")
        imports[name] = target
    for clause, bound in clauses.items():
        explained = _explained(clause, clauses, source_text, citation_path)
        if not bound or explained is None:
            continue
        prepare = functools.partial(
            _rule_for,
            explained,
            rules=rules,
            environment=environment,
            imports=imports,
            citation_path=citation_path,
        )
        for_formula = _for_the_formula(explained, clause, clauses, rules, source_text)
        for name in sorted(clauses[explained.clause]):
            rule = prepare(name)
            if _gives_the_formula(
                rule, cases.get(name, ()), functools.partial(shows, clause, name)
            ) and all(
                _gives_the_formula(prepare(again), cases.get(again, ()), bool)
                for again in _works_it_out_again(rule, rules, for_formula)
            ):
                yield clause
                break


def hint(
    clause: Any, clauses: Iterable[Any], source_text: str, citation_path: str
) -> str:
    """What else meets the demand of a list with such an item."""
    explained = _explained(clause, clauses, source_text, citation_path)
    if explained is None:
        return ""
    items = " and ".join(
        f"`{i}` from section {s}" for i, s in explained.sections.items()
    )
    return (
        f" This clause takes {items}. It needs no test of its own when a rule for "
        f"{explained.clause.label} gives what that formula prints, or zero, with any "
        "amounts and answers, and a case of it gives more than zero. For that, quote "
        "the item in a formula proof, name each amount with the formula's own words, "
        "don't work the formula out again in another rule, "
        "read the item as an input or as an import from the section named here, and "
        "keep a number that this section sets as a constant."
    )
