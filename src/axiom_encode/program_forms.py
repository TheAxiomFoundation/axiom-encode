"""The forms that a file may have if a program loads it: a closed list.

The engine reads more forms than the assembler follows. A form that isn't here is
refused with its file and its rule, so nothing that the assembler passes over can change
an answer. Each form here is one that the files of a program on rulespec-us main have.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import yaml

from axiom_encode.program_formula_use import _tree

FILE = frozenset("format module imports inputs rules".split())
#: ``kind`` says that a file is a composition, which has a refusal of its own.
MODULE = frozenset(
    "source_verification summary proof_validation status deferred_outputs "
    "deferred_reason source_claims unsupported_reason interpretations "
    "status_reason kind".split()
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
#: What the assembler reads as text.
_TEXTS = ("entity", "dtype", "period", "unit", "indexed_by")
_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_NO_CODE = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"|#[^\n]*")
#: The formulas without quotes that PyYAML and the engine read alike.
_BARE = re.compile(r"true|false|0|[1-9][0-9]*", re.ASCII)
_PATH = re.compile(r"\b[A-Za-z_]\w*/+[A-Za-z_]\w*", re.ASCII)
#: Words of the formula language that are not rule names.
FORMULA_WORDS = frozenset(
    "and or not if elif else in is true false True False None null match case entity "
    "amend from to period_start period_end".split()
)


class _RuleFile(yaml.SafeLoader):
    """A YAML file as PyYAML reads it, and the signs that the engine reads in another way."""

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


def load_rule_file(text: bytes) -> tuple[Any, list[str]]:
    """What a file says, and the signs in it that no program's file may have."""

    file = _RuleFile(text)
    try:
        return file.get_single_data(), file.signs
    finally:
        file.dispose()


def other_forms(data: Mapping[Any, Any], text: bytes) -> Iterator[tuple[str, str]]:
    """(rule, form) of each form of a file that isn't on the list; the file: no rule."""

    module, rules = data.get("module") or {}, data.get("rules") or []
    yield from (("", f"the key {key}") for key in data if key not in FILE)
    if isinstance(module, Mapping):
        yield from (
            ("", f"the key module.{key}") for key in module if key not in MODULE
        )
    else:
        yield "", "a module that isn't a mapping"
    for rule in rules:
        if isinstance(rule, Mapping):
            yield from ((str(rule.get("name")), form) for form in _of_a_rule(rule))
        else:
            yield "", "a rule that isn't a mapping"
    yield from _bare_formulas(rules, text)


def _bare_formulas(rules: Sequence[Any], text: bytes) -> Iterator[tuple[str, str]]:
    found = [
        (rule, place, one)
        for rule, stated in enumerate(rules)
        if isinstance(stated, Mapping) and isinstance(stated.get("versions"), list)
        for place, one in enumerate(stated["versions"])
        if isinstance(one, Mapping) and not isinstance(one.get("formula", ""), str)
    ]
    # Only the text says how a word is written.
    written = yaml.load(text, Loader=yaml.BaseLoader)["rules"] if found else []
    for rule, place, _ in found:
        word = written[rule]["versions"][place]["formula"]
        if not isinstance(word, str) or not _BARE.fullmatch(word):
            yield str(rules[rule].get("name")), f"a formula that isn't text ({word})"


def _of_a_rule(rule: Mapping[Any, Any]) -> Iterator[str]:
    name, kind = rule.get("name"), rule.get("kind")
    if not isinstance(name, str):
        yield "a name that isn't text"
    elif not _NAME.fullmatch(name):
        yield "a name that isn't one word"
    elif name in FORMULA_WORDS:
        yield "a word of the formula language as its name"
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
    if "formula" in version and "values" in version:
        yield "a version with a formula and a table"
    if not isinstance(version.get("values", {}), Mapping):
        yield "values that aren't a table"
    if isinstance(version.get("formula"), str):
        yield from _of_a_formula(version["formula"])


def _of_a_formula(formula: str) -> Iterator[str]:
    code = _NO_CODE.sub(" ", formula)
    # The engine takes "a/b" for one name, and the assembler for a division.
    for path in sorted(set(_PATH.findall(code))):
        yield f"a path in a formula ({path})"
    if re.search(r"\bmatch\b", code) is None:
        return
    from axiom_encode.harness import formula_nodes as fn

    tree = _tree(formula)
    for node in fn.walk(tree) if tree is not None else ():
        for pattern in node.patterns if isinstance(node, fn.Match) else ():
            word = pattern.strip()
            if _NAME.fullmatch(word) and word not in {"_", "true", "false"}:
                yield f"a name as a pattern of match ({word})"
