"""Keep the stated amount of an import while a printed limit is tested.

The check on printed limits changes one fact of a case and works the case out again.
Nothing here works out another file's result. If a rule of the file is exactly that
result, every case states its value, and the engine compares it with what the other file
gives. So the value can stay as long as the changed fact has no part in it. That's
settled by names, since the engine reads a file and all its imports with one list of names.
In no file behind the import stands the fact's name, or a name that this file or a file
that isn't behind the import gives: the name of a rule, the target of a record and the
`member_relation` of a derived relation. The imported file itself has the rule that the
import names, and no record names a rule of the file under test. An imported yes or no
stays beside such an amount only if its names are settled in the same way and no record in
its file names one of that file's rules.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml
from yaml.representer import SafeRepresenter

from .imported_judgment_resolution import _VERSION_FIELDS, PLAIN_RULE_FIELDS

#: Gives the path and the text for an item of ``imports`` in the file at a path. ``None``
#: as the path is the file under test, and ``None`` as the answer is a missing file.
FindImport = Callable[[str, str | None], tuple[str, str] | None]

#: The target, the name and the hash of an import in a proof.
_Import = tuple[str, str, str]

_FIND: contextvars.ContextVar[FindImport | None] = contextvars.ContextVar(
    "find_import", default=None
)
_NUMBERS = frozenset({"Money", "Decimal", "Rate", "Count", "Integer"})
_NAME = re.compile(r"[^\W\d]\w*")
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _NotSettled(Exception):
    """A file is missing or can't be read the way that the engine reads it."""


@dataclass(frozen=True)
class StatedAmounts:
    """Each rule that hands a stated import on, with every word behind the import."""

    words: Mapping[str, frozenset[str]]
    #: Each imported yes or no with settled names, as the proof names it.
    judgments: frozenset[_Import] = frozenset()

    def kept(self, changed: set[str], values: Mapping[str, Any]) -> dict[str, Any]:
        """The values that a change of this one fact, or of none, leaves as they are."""

        names = {name for name in changed if _NAME.fullmatch(name)}
        if changed and not names:
            return {}
        return {
            rule: values[rule]
            for rule, words in self.words.items()
            if rule in values and not names & words
        }

    def reads(
        self, known: Mapping[_Import, frozenset[str]] | None
    ) -> dict[_Import, frozenset[str]]:
        """The facts that each imported yes or no with settled names reads."""

        return {
            key: facts for key, facts in (known or {}).items() if key in self.judgments
        }


@contextlib.contextmanager
def import_finder_scope(find: FindImport | None) -> Iterator[None]:
    """Let the check on printed limits read the files behind an import."""

    token = _FIND.set(find)
    try:
        yield
    finally:
        _FIND.reset(token)


@dataclass(frozen=True)
class _File:
    digest: str
    imports: tuple[str, ...]
    #: Every word at any place, descriptions and quotes too.
    words: frozenset[str]
    gives: _Names


@dataclass(frozen=True)
class _Names:
    rules: frozenset[str]
    #: The target of each record, and the second name that a derived relation gives.
    others: frozenset[str]


def _pairs(node: yaml.Node) -> list[tuple[str, yaml.Node]]:
    if not isinstance(node, yaml.MappingNode):
        raise _NotSettled
    pairs = [(key.value, value) for key, value in node.value]
    names = [name for name, _value in pairs]
    if not all(isinstance(n, str) and n != "<<" for n in names):
        raise _NotSettled
    if len(set(names)) != len(names):
        raise _NotSettled
    return pairs


def _items(node: yaml.Node | None) -> list[yaml.Node]:
    if node is None or (
        isinstance(node, yaml.ScalarNode) and node.tag.endswith("null")
    ):
        return []
    if not isinstance(node, yaml.SequenceNode):
        raise _NotSettled
    return node.value


def _name(address: str) -> str:
    """The name that the engine reads: `days` for `us:statutes/7/1#input.days`."""

    return re.split(r"[#./]", address.strip())[-1]


def _text(node: yaml.Node) -> str:
    if not isinstance(node, yaml.ScalarNode):
        raise _NotSettled
    return node.value.strip()


def _given(rules: Sequence[yaml.Node]) -> _Names:
    names, others = set(), set()
    for rule in rules:
        parts = dict(_pairs(rule))
        names.add(_text(parts["name"]))
        for field, part in (
            ("source_relation", "target"),
            ("derived_relation", "member_relation"),
        ):
            if field in parts and (node := dict(_pairs(parts[field])).get(part)):
                others.add(_name(_text(node)))
    return _Names(frozenset(names), frozenset(others))


def _read(text: str) -> _File:
    """Read a file as it's written, so that no word gets lost as a date or a yes."""

    root = yaml.compose(text, Loader=_LOADER)
    fields = dict(_pairs(root))
    if "module" in fields and "kind" in dict(_pairs(fields["module"])):
        # A composition has rules that no import names.
        raise _NotSettled
    words, pending, seen = set(), [root], set()
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, yaml.ScalarNode):
            words.update(_NAME.findall(node.value))
        elif isinstance(node, yaml.MappingNode):
            pending += [part for pair in node.value for part in pair]
        else:
            pending += node.value
    return _File(
        f"sha256:{hashlib.sha256(text.encode()).hexdigest()}",
        tuple(_text(item) for item in _items(fields.get("imports"))),
        frozenset(words),
        _given(_items(fields.get("rules"))),
    )


class _Program:
    """A file's own rules and the files that its imports lead to, at any depth."""

    def __init__(
        self, rules: Sequence[object], imports: Sequence[str], find: FindImport
    ):
        self._find = find
        self.files: dict[str, _File] = {}
        self._here = _given(SafeRepresenter().represent_data(rules).value)
        self._everything = self.paths(imports)

    def paths(self, items: Sequence[str]) -> list[str]:
        """The path of each of these imports and of everything behind them."""

        found: list[str] = []
        queue: list[tuple[str, str | None]] = [(item, None) for item in items]
        for item, importer in queue:
            file = self._find(item, importer)
            if file is None:
                raise _NotSettled
            path, text = file
            if path in found:
                continue
            found.append(path)
            if path not in self.files:
                self.files[path] = _read(text)
            queue += [(other, path) for other in self.files[path].imports]
        return found

    def words(
        self, target: str, digest: str, *, yes_or_no: bool = False
    ) -> frozenset[str] | None:
        """Every word behind an import, if its names are settled."""

        behind = self.paths([target])
        imported = self.files[behind[0]]
        words = frozenset().union(*(self.files[path].words for path in behind))
        others = [path for path in self._everything if path not in behind]
        given = [self._here, *(self.files[path].gives for path in others)]
        if (
            imported.digest == digest
            and _name(target) in imported.gives.rules
            and not (yes_or_no and imported.gives.others & imported.gives.rules)
            and not any(self._here.rules & names.others for names in given)
            and not any(words & (names.rules | names.others) for names in given)
        ):
            return words
        return None


def _handed_on(
    rule: Mapping[str, Any], imports: Sequence[str]
) -> tuple[str, str] | None:
    """The import that is a rule's whole formula in every version, and its hash."""

    from .source_completeness import _rule_external_imports

    versions = rule.get("versions")
    if (
        rule.get("dtype") not in _NUMBERS
        or not set(rule) <= PLAIN_RULE_FIELDS
        or not isinstance(versions, list)
        or not all(isinstance(v, dict) and set(v) <= _VERSION_FIELDS for v in versions)
    ):
        return None
    named = set().union(*_rule_external_imports(dict(rule)).values())
    if len(named) != 1:
        return None
    ((target, name, digest),) = named
    formulas = {str(version.get("formula")).strip() for version in versions}
    if formulas != {name} or target not in imports or _name(target) != name:
        return None
    return target, digest


def _states(case: object, rule: str) -> bool:
    from .source_completeness import (
        _rulespec_runtime_decimal,
        _test_case_asserted_output_value,
    )

    if not isinstance(case, dict):
        return False
    value = _test_case_asserted_output_value(case, rule)
    return _rulespec_runtime_decimal(value) is not None


def _stated(
    payload: Mapping[str, Any], cases: Sequence[object], find: FindImport
) -> StatedAmounts | None:
    from .source_completeness import _rule_external_imports

    rules, imports = payload.get("rules") or [], payload.get("imports") or []
    handing = {
        str(rule["name"]): found
        for rule in rules
        if (found := _handed_on(rule, imports))
    }
    uses = Counter(target for target, _digest in handing.values())
    handing = {
        name: (target, digest)
        for name, (target, digest) in handing.items()
        if uses[target] == 1 and cases and all(_states(case, name) for case in cases)
    }
    if not handing:
        return None
    program = _Program(rules, imports, find)
    settled = {
        name: words
        for name, (target, digest) in handing.items()
        if (words := program.words(target, digest)) is not None
    }
    judgments = {
        (target, name, digest)
        for rule in rules
        if rule.get("dtype") == "Judgment"
        for target, name, digest in set().union(*_rule_external_imports(rule).values())
        if program.words(target, digest, yes_or_no=True) is not None
    }
    return StatedAmounts(settled, frozenset(judgments))


def stated_amounts(
    payload: Mapping[str, Any] | None, cases: Sequence[object]
) -> StatedAmounts | None:
    """The stated amounts of a file, or ``None`` if there are none or it isn't settled."""

    find = _FIND.get()
    if find is None or not payload:
        return None
    with contextlib.suppress(
        _NotSettled,
        yaml.YAMLError,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        RecursionError,
    ):
        if (found := _stated(payload, cases, find)) and found.words:
            return found
    return None
