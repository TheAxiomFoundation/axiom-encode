"""Forms of a law file that the assembler doesn't follow. No program may load such a file.

The engine knows more ways to write a rule than the assembler. Each of these is refused
where the file is read, with its rule, so nothing is worked out from half of a file.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any

import yaml

#: Why such a form is refused.
NOT_FOLLOWED = "the assembler doesn't follow it, so no program loads the file"
#: The kind of these refusals. A program with one isn't built.
FORM = "form"

_MERGE = "tag:yaml.org,2002:merge"
_TEXT = "tag:yaml.org,2002:str"
_WRITTEN = "tag:axiom-encode,2026:as-written"
#: What only a rule of this kind has.
_BODIES = ("data_relation", "derived_relation", "source_relation")
_WORD = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_DAYS = ("effective_from", "from", "effective_to", "to")
#: What belongs to a version. A rule without ``versions`` may have it itself.
_OF_A_VERSION = (*_DAYS, "formula")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
#: What a filter may say. ``source`` is the engine's other word for ``source_relation``.
#: With ``entity`` and ``member_relation``, it counts this list in the place of another.
_FILTER = frozenset(
    "arity source_relation slot_entities current_slot related_slot".split()
)


class _AsWritten(str):
    """The text of a name or a day for which PyYAML has something else, or an error."""


class _LawFile(yaml.SafeLoader):
    """PyYAML puts what a merge key names in its place. The engine reads over the key.
    PyYAML takes the name ``on`` for a yes. For the engine it's a name. Both are seen
    before PyYAML makes a value of anything."""

    merges = False

    def compose_mapping_node(self, anchor: Any) -> Any:
        node = super().compose_mapping_node(anchor)
        self.merges |= any(key.tag == _MERGE for key, _ in node.value)
        for key, value in node.value:
            if key.value == "name" and isinstance(value, yaml.ScalarNode):
                value.tag = value.tag if value.tag == _TEXT else _WRITTEN
        return node


def _as_written(file: _LawFile, node: yaml.Node) -> date | _AsWritten:
    text = file.construct_scalar(node)
    if node.tag == _WRITTEN or not is_a_day(text):
        return _AsWritten(text)
    return date.fromisoformat(text)


_LawFile.add_constructor(_WRITTEN, _as_written)
_LawFile.add_constructor("tag:yaml.org,2002:timestamp", _as_written)


def load_law_file(text: bytes) -> tuple[Any, tuple[tuple[str, str], ...]]:
    """What a file says for PyYAML, and (rule, form) of each form that isn't followed.

    The names of such a file still count: it may be the one that a reader means.
    """

    file = _LawFile(text)
    try:
        data = file.get_single_data()
    finally:
        file.dispose()
    rules = data.get("rules") if isinstance(data, Mapping) else None
    found = [("", "a YAML merge key (<<)")] if file.merges else []
    found += [
        (str(rule.get("name")), form)
        for rule in (rules if isinstance(rules, list) else ())
        if isinstance(rule, Mapping)
        for form in _of_a_rule(rule)
    ]
    return data, tuple(dict.fromkeys(found))


def _of_a_rule(rule: Mapping[Any, Any]) -> Iterator[str]:
    if isinstance(rule.get("name"), _AsWritten):
        yield "a name that YAML doesn't read as text"
    kind = rule.get("kind") or "derived"
    for body in _BODIES:
        if body in rule and kind != body:
            yield f"a {body} on a rule of the kind {kind}"
    if any(key in rule for key in _OF_A_VERSION):
        yield "a version that isn't under versions"
    if kind == "data_relation" and rule.get("versions"):
        # The engine drops them, and their days.
        yield "a data_relation with versions"
    entity = rule.get("entity")
    # The engine writes it without quotes into a text that it reads again.
    if entity is not None and not (isinstance(entity, str) and _WORD.fullmatch(entity)):
        yield "an entity that isn't one word"
    versions = rule.get("versions")
    for version in versions if isinstance(versions, list) else ():
        if isinstance(version, Mapping) and not all(
            is_a_day(version.get(key)) for key in _DAYS
        ):
            yield "a day that isn't written like 2026-01-31"
    relation, filters = rule.get("source_relation"), rule.get("derived_relation")
    if isinstance(relation, Mapping) and relation.get("type") == "sets":
        yield "an amount that a page sets for a rule of another one (sets)"
    if isinstance(filters, Mapping):
        yield from (f"a filter with {key}" for key in filters if key not in _FILTER)


def is_a_day(value: Any) -> bool:
    """The engine reads more ways to write a day. PyYAML makes a date only of this one."""

    if value is None or type(value) is date:
        return True
    if not isinstance(value, str) or not _DAY.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True
