"""The forms that a file may have if a program loads it: a closed list.

The engine reads more than the assembler follows. This list says what a file may hold
without understanding any of it: which keys, which kind of value under each, and one body
for each version. A form that isn't here is refused with its file and its rule. What a
formula reads, and on which days, the engine is asked itself (``program_readings``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

import yaml

FILE = frozenset("format module imports inputs rules".split())
#: ``kind`` says that a file is a composition, which has a refusal of its own.
MODULE = frozenset(
    "source_verification summary proof_validation status deferred_outputs "
    "deferred_reason source_claims unsupported_reason status_reason kind".split()
)
#: The keys of a rule of each kind.
RULES = {
    "parameter": frozenset(
        "name kind dtype period unit indexed_by source versions metadata".split()
    ),
    "derived": frozenset(
        "name kind entity dtype period unit source versions metadata".split()
    ),
    "data_relation": frozenset("name kind data_relation source metadata".split()),
    "source_relation": frozenset(
        "name kind source_relation source verification".split()
    ),
}
#: The keys of the part that is named like its kind.
BODIES = {
    "data_relation": frozenset("arity predicate arguments".split()),
    "source_relation": frozenset("type target authority".split()),
}
#: What a file may say about its sources. For ``sets`` the engine puts a rule of this file
#: in the place of another one, and so does the assembler. The others change no result.
SOURCES = {
    "delegates": frozenset(),
    "restates": frozenset(),
    "sets": frozenset({"value", "basis"}),
}
VERSION = frozenset("effective_from effective_to formula values".split())
_BODY = ("formula", "values")
#: What the assembler reads as text.
_TEXTS = ("entity", "dtype", "period", "unit", "indexed_by")
_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
#: The formulas without quotes that PyYAML and the engine read alike.
_BARE = re.compile(r"true|false|0|[1-9][0-9]*", re.ASCII)
_TEXT = "tag:yaml.org,2002:str"


class _RuleFile(yaml.SafeLoader):
    """A YAML file as PyYAML reads it, and what in it the engine reads in another way."""

    def __init__(self, text: bytes) -> None:
        super().__init__(text)
        self.signs: list[str] = []

    def compose_node(self, parent: Any, index: Any) -> Any:  # type: ignore[override]
        event = self.peek_event()
        if isinstance(event, yaml.AliasEvent):
            self.signs.append(f"the alias {event.anchor}")
        elif event.tag is not None:
            self.signs.append(f"the tag {event.tag}")
        node = super().compose_node(parent, index)
        if isinstance(node, yaml.MappingNode) and not isinstance(
            event, yaml.AliasEvent
        ):
            keys = [str(key.value) for key, _ in node.value]
            twice = sorted({key for key in keys if keys.count(key) > 1})
            self.signs += [f"the key {key} twice" for key in twice]
            self.signs += ["the merge key <<"] * ("<<" in keys)
        return node


def _under(node: Any, key: str) -> list[Any]:
    if not isinstance(node, yaml.MappingNode):
        return []
    return [value for name, value in node.value if name.value == key]


def _items(node: Any, key: str) -> list[Any]:
    lists = (one for one in _under(node, key) if isinstance(one, yaml.SequenceNode))
    return [item for one in lists for item in one.value]


def _bare_formulas(file: Any) -> Iterator[tuple[str, str]]:
    """The formulas that aren't text. Only the nodes say how a word is written."""

    for rule in _items(file, "rules"):
        for version in _items(rule, "versions"):
            for formula in _under(version, "formula"):
                word = formula.value if isinstance(formula, yaml.ScalarNode) else None
                if word is None or formula.tag != _TEXT and not _BARE.fullmatch(word):
                    name = "".join(str(one.value) for one in _under(rule, "name"))
                    said = "a list or a table" if word is None else word
                    yield name, f"a formula that isn't text ({said})"


def load_rule_file(text: bytes) -> tuple[Any, list[tuple[str, str]]]:
    """What a file says, and what only its text shows: (rule, form) as in the other list."""

    file = _RuleFile(text)
    try:
        if (node := file.get_single_node()) is None:
            return None, []
        # Before PyYAML makes values of the nodes: it follows a merge key there.
        shown = [*(("", sign) for sign in file.signs), *_bare_formulas(node)]
        return file.construct_document(node), shown
    finally:
        file.dispose()


def other_forms(data: Mapping[Any, Any]) -> Iterator[tuple[str, str]]:
    """(rule, form) of each form of a file that isn't on the list; the file: no rule."""

    module, rules = data.get("module") or {}, data.get("rules") or []
    yield from (("", f"the key {key}") for key in data if key not in FILE)
    if isinstance(module, Mapping):
        yield from (
            ("", f"the key module.{key}") for key in module if key not in MODULE
        )
    else:
        yield "", "a module that isn't a mapping"
    for rule in rules if isinstance(rules, list) else ():
        if isinstance(rule, Mapping):
            yield from ((str(rule.get("name")), form) for form in _of_a_rule(rule))
        else:
            yield "", "a rule that isn't a mapping"


def _of_a_rule(rule: Mapping[Any, Any]) -> Iterator[str]:
    name, kind = rule.get("name"), rule.get("kind")
    if not isinstance(name, str):
        yield "a name that isn't text"
    elif not _NAME.fullmatch(name):
        yield "a name that isn't one word"
    if not isinstance(kind, str) or kind not in RULES:
        yield f"the kind {kind}"
        return
    yield from (f"the key {key}" for key in rule if key not in RULES[kind])
    for key in _TEXTS:
        if key in rule and not isinstance(rule[key], str):
            yield f"a value of {key} that isn't text"
    body, versions = rule.get(kind, {}), rule.get("versions", [])
    if not isinstance(body, Mapping) or not isinstance(versions, list):
        yield f"a {kind} or versions of another shape"
        return
    keys, said = BODIES.get(kind, frozenset()), str(body.get("type"))
    if kind == "source_relation" and said not in SOURCES:
        yield f"a source_relation of the type {said}"
    elif kind == "source_relation":
        keys |= SOURCES[said]
    yield from (f"the key {kind}.{key}" for key in body if key not in keys)
    pair = body.get("arguments", [])
    if not isinstance(pair, list) or not all(isinstance(one, str) for one in pair):
        yield f"a value of {kind}.arguments that isn't a list of texts"
    if "versions" not in RULES[kind]:
        return
    if not versions:
        yield "no version"
    stated = [key for one in versions if isinstance(one, Mapping) for key in one]
    if all(body in stated for body in _BODY):
        yield "a formula and a table in one rule"
    for version in versions:
        if isinstance(version, Mapping):
            yield from _of_a_version(version)
        else:
            yield "a version that isn't a mapping"


def _of_a_version(version: Mapping[Any, Any]) -> Iterator[str]:
    yield from (f"the key versions.{key}" for key in version if key not in VERSION)
    for key in ("effective_from", "effective_to"):
        day = version.get(key, "0001-01-01")
        if not isinstance(day, str) or not _DAY.fullmatch(day):
            yield f"a value of {key} that isn't a day in quotes"
    if not isinstance(version.get("values", {}), Mapping):
        yield "values that aren't a table"
    # False and 0 are formulas.
    if all(version.get(key) in (None, "", {}) for key in _BODY):
        yield "a version without a formula or a table"
