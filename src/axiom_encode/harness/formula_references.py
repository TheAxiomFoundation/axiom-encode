"""An item of a formula that another section works out.

A list that explains a formula can say "net kite income is the net kite income,
calculated using the formula in section KE 3". The word "calculated" makes the
list a computation of its own, but the arithmetic is in section KE 3. Here the
item is one amount that comes in from outside. So the list needs no evidence of
its own when the rule for the formula that names the item shows it: in one case,
that rule shows the formula, and its result follows every amount that the formula
names, the item as an outside amount and the numbers that the list prints.
"""

import functools
import itertools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

# A word of a plain noun phrase. The words left out can join, change or limit an
# amount, and so can a word in -ing, -ed or -ly ("ignoring", "reduced").
_NOUN = (
    r"(?!(?:an?|and|as|at|before|after|but|by|except|for|from|if|in|into|less|"
    r"minus|not|of|on|only|or|over|per|plus|than|that|the|times|to|under|unless|"
    r"until|up|when|where|which|while|who|with|without)\b|[\w’'-]*(?:ing|ed|ly)\b)"
    r"[^\W\d_][\w’'-]*"
)
_NOUNS = rf"{_NOUN}(?:\s+{_NOUN}){{0,3}}"
# "for a relationship period containing the entitlement period".
_FOR = (
    rf"(?:\s*,?\s*\bfor\s+(?:an?|each|that|the|this)\s+{_NOUNS}"
    rf"(?:\s+containing\s+(?:an?|the)\s+{_NOUNS})?)*"
)
# An item's name opens a line, or follows a colon, a dash or a label.
_ITEM = (
    r"(?:^|[—:;]|\([0-9A-Za-z]{1,4}\))[ \t]*"
    r"(?P<item>[^\W\d_][\w’'-]*(?:[ \t]+[\w’'-]+){1,7})\s+(?:is|means)\b"
)
_DEFINITION = re.compile(_ITEM, re.MULTILINE)
_REFERENCE = re.compile(
    # It is "the amount", or is named once more: "the person's net kite income".
    rf"{_ITEM}\s+(?:(?:an?|the)\s+(?:amount|(?:(?:[\w-]+\s+){{0,3}}[\w-]+[’']s\s+)?"
    rf"(?:[A-Z][\w-]*\s+)*(?P=item)){_FOR}\s*,?\s*)?"
    r"\b(?:as\s+)?(?:calculated|computed)\s+(?:using\s+the\s+formula\s+in|under)\s+"
    # One section, with its subsections and its heading in brackets.
    r"section\s+(?P<section>(?:[A-Z]{1,3}\s?)?\d+[A-Z]{0,3}(?:[.–-]\d+[A-Z]{0,3})*)"
    r"(?:[\s\ufeff]*\([0-9A-Za-z]{1,5}\))*+(?:\s*\([A-Z][^()\d]{2,160}\))?"
    # For which period, and whose amount it is. Then the item ends.
    rf"{_FOR}(?:(?=\s*[:;.]?\s*(?:\n|\([0-9A-Za-z]{{1,4}}\)|\Z))"
    rf"|\s*,?\s*\bof\s*—\s*[a-z]{{1,4}}\n(?:an?|the)\s+{_NOUNS}\s*[;.]?\s*\Z)",
    re.MULTILINE,
)
# A clause ends at a semicolon, and the item can go on: "of— i the person; or ii
# the person and their partner:". Only more persons may follow, or a new item.
_PERSONS = rf"(?:(?:an?|and|or|the|their|{_NOUN}),?(?:\s+|(?=[;:.]|\Z)))+"
_REST_OF_ITEM = re.compile(
    rf"(?:\s*(?:and|or)?\s*[a-z]{{1,4}}\n{_PERSONS};?)*\s*"
    r"(?:[.:]|\Z|(?:and\s+|or\s+)?(?:[0-9A-Za-z]{1,4}\n|\([0-9A-Za-z]{1,4}\))[ \t]*"
    r"[^\n—:;()]{2,80}?\s(?:is|means)\b)"
)
_FILLERS = frozenset("a an and for in of on or s the to".split())
# A little more or less of an amount. A result in whole dollars needs the second.
_STEPS = (1, 100)
# An import has no value here, so a small and a large one are tried.
_TRIAL_AMOUNTS = (10, 100_000)


class Reference(NamedTuple):
    item: str
    section: str
    # Longer names, in the list or the formula, that hold this item's words.
    longer_names: tuple[frozenset[str], ...] = ()

    def is_named_by(self, name: str) -> bool:
        words = _words(name)
        return _words(self.item) <= words and not any(
            longer <= words for longer in self.longer_names
        )


def _words(text: str) -> frozenset[str]:
    words = re.findall(r"[^\W_]+", text.lower())
    return frozenset(word.removesuffix("s") for word in words if word not in _FILLERS)


def _is_section(section: str, path: str) -> bool:
    """Whether the path of a law or a module can be that of a section."""
    parts = [re.sub(r"[\W_]", "", part) for part in path.lower().split("/")]
    number = re.sub(r"[\W_]", "", section.lower())
    return number in parts or number in map("".join, zip(parts, parts[1:]))


def _states_operation(text: str) -> bool:
    from . import source_completeness as sc

    return bool(
        sc._formula_operation_kinds(text)
        or any(sign.search(text) for sign in sc._MARKED_CLAUSE_OPERATIONS.values())
    )


def references(text: str, citation_path: str) -> tuple[Reference, ...]:
    """Each item of a clause that another section works out.

    Empty when the clause also states anything that can be a computation: an
    operation, a change to the other section's amount, or a reference to a
    formula of this section.
    """
    from . import source_completeness as sc

    found = tuple(
        Reference(match["item"], match["section"])
        for match in _REFERENCE.finditer(text)
    )
    rest = _REFERENCE.sub(lambda match: " " * len(match[0]), text)
    if (
        any(
            _is_section(reference.section, citation_path)
            or len(_words(reference.item)) < 2
            for reference in found
        )
        or sc.source_states_explicit_computation(rest)
        or sc._UNREAD_OPERATION.search(rest)
        or _states_operation(rest)
    ):
        return ()
    return found


def _operands(formula: str) -> list[str]:
    """The operands of a printed formula: a, b c and 52 for "(a − b c) ÷ 52"."""
    first, *others = re.split(r"\s[-−–+×÷*/]\s", formula)
    if not others:
        return []
    *middle, last = others
    # Other words can open the clause, and can follow the formula.
    parts = [re.split(r"[\n—:]", first)[-1], *middle, re.split(r"[\n.,;:]", last)[0]]
    return [" ".join(part.strip("()[] \n").split()) for part in parts]


def _explained_formula(
    clause: Any, clauses: Iterable[Any], source_text: str, citation_path: str
) -> tuple[tuple[Reference, ...], Any]:
    """The items that a list takes from elsewhere, and the formula using them.

    The formula is ``None`` unless exactly one other clause states an operation
    and names every such item, and it prints each of them as an operand.
    """
    items = references(clause.text, citation_path)
    if not items or (
        clause.text[-1:] in (";", ":")
        and not _REST_OF_ITEM.match(source_text, clause.end)
    ):
        return (), None
    names = [r"\b" + r"\s+".join(map(re.escape, i.item.split())) + r"\b" for i in items]
    naming = [
        other
        for other in clauses
        if other is not clause
        and _states_operation(other.text)
        and all(re.search(name, other.text, re.IGNORECASE) for name in names)
    ]
    if len(naming) != 1:
        return items, None
    [formula] = naming
    operands = [operand.lower() for operand in _operands(formula.text)]
    if not all(" ".join(i.item.lower().split()) in operands for i in items):
        return items, None
    listed = [match["item"] for match in _DEFINITION.finditer(clause.text)]
    known = {_words(name) for name in (*listed, *operands)}
    return tuple(
        i._replace(longer_names=tuple(name for name in known if name > _words(i.item)))
        for i in items
    ), formula


class _Demand(NamedTuple):
    """What the result of a formula's rule has to follow."""

    items: tuple[Reference, ...]
    # The numbers that the list prints, and those that the formula prints.
    listed: set[float]
    printed: set[float]
    # How many operands of the formula are words, not numbers.
    operands: int


def _read_rules(name: str, rules: Mapping[str, dict]) -> dict[str, dict]:
    """A rule and the local rules that it reads, however many steps away."""
    from . import source_completeness as sc

    read: dict[str, dict] = {}
    names = [name]
    while names:
        if (name := names.pop()) in rules and name not in read:
            read[name] = rules[name]
            names += sc._FORMULA_IDENTIFIER.findall(sc._rule_formula_text(rules[name]))
    return read


def _trials(imports: Sequence[str]) -> Iterator[dict[str, float]]:
    """Amounts for imports, which have no value here.

    Each gets its own amount, once in rising and once in falling order:
    `max(0, a - b)` follows neither amount where `b` is the larger.
    """
    if not imports:
        yield {}
        return
    for amount in _TRIAL_AMOUNTS:
        for names in (imports, imports[::-1]):
            yield {name: amount * place for place, name in enumerate(names, 1)}


def _meets(
    demand: _Demand,
    rule_name: str,
    case: dict[str, Any],
    rules: Mapping[str, dict],
    environment: dict[str, Any],
) -> bool:
    """Whether a rule's result follows the amounts that it has to, in one case.

    The result follows an amount when a little more and a little less both move
    it. So an amount that only a condition reads doesn't count. It must follow:

    - an outside amount of its own for each item: an input of the case, or an
      import from the section that works the item out, whose name holds the
      item's words;
    - a constant for each number that the list prints, where the rule reads one;
    - as many amounts as the formula names, besides the numbers that it prints.
    """
    from . import source_completeness as sc
    from .reviewed_readings import moves, replay

    rules = _read_rules(rule_name, rules)
    formulas = "\n".join(map(sc._rule_formula_text, rules.values()))
    read = set(sc._FORMULA_IDENTIFIER.findall(formulas))

    def numbers(values: Mapping[str, Any]) -> dict[str, float]:
        return {
            name: value
            for name, value in values.items()
            if name in read and type(value) in (int, float)
        }

    given = numbers(sc._case_input_formula_environment(case) or {})
    constants = numbers(sc._formula_environment_for_case(environment, case))
    imports = {
        name: [target.partition("#")[0] for target, _output, _digest in targets]
        for rule in rules.values()
        for name, targets in sc._rule_external_imports(rule).items()
        if name in read
    }

    def can_be(item: Reference, name: str) -> bool:
        return item.is_named_by(name) and all(
            _is_section(item.section, path) for path in imports.get(name, ())
        )

    for trial in _trials(sorted(imports.keys() - given.keys())):
        outside = given | trial
        amounts = constants | outside

        @functools.cache
        def follows(name: str) -> bool:
            def result(change: float) -> Any:
                held = trial | {name: amounts[name] + change}
                return replay(rule_name, rules, case, environment, held)

            now = result(0)
            return any(
                moves(now, result(step)) and moves(now, result(-step))
                for step in _STEPS
            )

        # A replay costs time, so the conditions that need the fewest come first.
        own_amounts = {
            item: {name for name in outside if can_be(item, name) and follows(name)}
            for item in demand.items
        }
        named = (name for name in amounts if constants.get(name) not in demand.printed)
        if (
            not sc._unmatched_evidence_obligations(own_amounts)
            and all(
                any(follows(name) for name in constants if constants[name] == number)
                for number in demand.listed & set(constants.values())
            )
            and len(list(itertools.islice(filter(follows, named), demand.operands)))
            == demand.operands
        ):
            return True
    return False


def shown(
    clauses: Mapping[Any, set[str]],
    cases: Mapping[str, Sequence[dict[str, Any]]],
    shows: Callable[[Any, str, dict[str, Any]], bool],
    *,
    rules: Mapping[str, dict],
    environment: dict[str, Any],
    extract_numeric_occurrences: Callable[[str], Iterable[Any]],
    source_text: str,
    citation_path: str,
) -> Iterator[Any]:
    """The clauses that need no evidence of their own.

    ``clauses`` holds the rules bound to each formula clause, so a rule must
    still quote the item. ``shows`` tells whether one case of a rule shows a
    clause, as for any other formula.
    """
    for clause, bound in clauses.items():
        items, formula = _explained_formula(clause, clauses, source_text, citation_path)
        if not bound or formula is None:
            continue
        listed, printed = (
            {number.value for number in extract_numeric_occurrences(part.text)}
            for part in (clause, formula)
        )
        words = [
            name for name in _operands(formula.text) if re.search("[^\\W\\d_]", name)
        ]
        demand = _Demand(items, listed, printed, len(words))
        if any(
            shows(formula, name, case)
            and shows(clause, name, case)
            and _meets(demand, name, case, rules, environment)
            for name in sorted(clauses[formula])
            for case in cases.get(name, ())
        ):
            yield clause


def hint(
    clause: Any, clauses: Iterable[Any], source_text: str, citation_path: str
) -> str:
    """What else meets the demand of a list with such an item."""
    items, formula = _explained_formula(clause, clauses, source_text, citation_path)
    if formula is None:
        return ""
    names = " and ".join(f"`{i.item}` from section {i.section}" for i in items)
    return (
        f" This clause takes {names}. It needs no test of its own when "
        f"{formula.label} shows it. For that, quote the item in a formula proof, and "
        "let the rule for that formula read the item as an input, or as an import "
        "from the section named here, whose name holds the item's words. One case "
        "must then show the formula with a result that moves with every amount that "
        "the formula names and with each number that this clause prints."
    )
