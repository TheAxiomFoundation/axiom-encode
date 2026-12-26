"""What a repair answer must not say, read before anything loads it.

PyYAML keeps the last of two equal keys and cannot build a day such as
2025-02-30. An answer to ``encode --generate-from-repair-candidate`` is loaded
and written again more than once, so both are looked for in its text first.
"""

from __future__ import annotations

import os
import re

import yaml

from .unique_key_yaml import UniqueKeySafeLoader

REPAIR_START_KEYS = frozenset({"repair_start", "repair_start_proof"})
#: An entry of a run's ``pipeline_repairs`` that is a note, not a step that changed
#: bytes, so ``pipeline_repair_count`` leaves it out: the rules of the model's text
#: held an anchor, an alias or a merge key.
RULES_SHARED_TEXT = "rules_shared_text"
_MERGE_TAG = "tag:yaml.org,2002:merge"
_SHOWN_CHARACTERS = 80
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# What PyYAML raises for a value that does not fit its type (`!!bool tru`).
_UNREADABLE = (
    yaml.YAMLError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
)

_Entry = tuple[yaml.Node, yaml.Node]


def repair_start_day_issue(name: object, value: object) -> str:
    """The refusal of a ``repair_start`` that is no day."""

    return (
        f"rule `{name}`: `repair_start` must be a day in the form "
        f"YYYY-MM-DD, not `{value}`"
    )


def repair_answer_issue(content: str) -> str | None:
    """Why this answer is refused unread: a repeated key, ``rules`` as one mapping, a
    start that is no day, or a short answer among rules with an anchor, an alias or a
    merge key.

    A key is repeated when one mapping writes it twice. In a short answer
    (``repair_start``) a key that a merge (``<<``) brings in counts too; elsewhere
    the written key wins over the merged one, as YAML says. ``None`` also for a
    text that is no YAML: the step that loads it says so.
    """

    try:
        loader = UniqueKeySafeLoader(content)
        root = loader.get_single_node()
        rules = _rule_items(loader, root)
        return (
            _repeated_key_issue(loader, content, root, rules)
            or _unlisted_rules_issue(loader, root)
            or _start_issue(loader, content, rules)
            or _shared_text_issue(loader, content, rules)
        )
    except (yaml.YAMLError, RecursionError):
        return None


def _key(loader: yaml.SafeLoader, node: yaml.Node) -> object:
    """The key as the loader builds it, so that equal keys are equal here too."""

    try:
        key = loader.construct_object(node, deep=True)
        hash(key)
    except _UNREADABLE:
        return (node.tag, str(node.value))
    return key


def _entries(node: yaml.MappingNode) -> list[_Entry]:
    """The entries of a mapping, with those that its merge keys bring in."""

    written = [entry for entry in node.value if entry[0].tag != _MERGE_TAG]
    return [*written, *_merged_entries(node)]


def _merged_entries(node: yaml.MappingNode) -> list[_Entry]:
    entries: list[_Entry] = []
    for key, value in node.value:
        if key.tag != _MERGE_TAG:
            continue
        merged = value.value if isinstance(value, yaml.SequenceNode) else [value]
        for source in merged:
            if isinstance(source, yaml.MappingNode):
                entries.extend(_entries(source))
    return entries


def _name(loader: yaml.SafeLoader, entries: list[_Entry]) -> str | None:
    names = [
        value.value
        for key, value in entries
        if _key(loader, key) == "name" and isinstance(value, yaml.ScalarNode)
    ]
    return names[0] if len(names) == 1 else None


def _rule_items(
    loader: yaml.SafeLoader, root: yaml.Node | None
) -> list[tuple[yaml.MappingNode, str, list[_Entry]]]:
    """Each mapping under ``rules`` with its label and all its entries."""

    items = []
    for key, value in _entries(root) if isinstance(root, yaml.MappingNode) else ():
        if _key(loader, key) != "rules" or not isinstance(value, yaml.SequenceNode):
            continue
        for index, item in enumerate(value.value):
            if not isinstance(item, yaml.MappingNode):
                continue
            entries = _entries(item)
            label = _name(loader, entries) or f"rules[{index}]"
            items.append((item, label, entries))
    return items


def _is_short(loader: yaml.SafeLoader, entries: list[_Entry]) -> bool:
    return any(_key(loader, key) in REPAIR_START_KEYS for key, _value in entries)


def _text(content: str, node: yaml.Node) -> str:
    text = (
        node.value
        if isinstance(node, yaml.ScalarNode)
        else content[node.start_mark.index : node.end_mark.index]
    )
    return " ".join(text.split())


def _shown(text: str, start: int = 0) -> str:
    """At most eighty characters of a value, from ``start`` on."""

    end = start + _SHOWN_CHARACTERS
    part = text[start:end]
    if not part:
        return "nothing"
    return f"`{'...' if start else ''}{part}{'...' if len(text) > end else ''}`"


def _shown_pair(first: str, second: str) -> str:
    """Both values, from shortly before the place where they part if that is late."""

    same = len(os.path.commonprefix([first, second]))
    late = first != second and same >= _SHOWN_CHARACTERS
    start = same - _SHOWN_CHARACTERS // 2 if late else 0
    return f"{_shown(first, start)} and {_shown(second, start)}"


def _repeated_key_issue(
    loader: yaml.SafeLoader,
    content: str,
    root: yaml.Node | None,
    rules: list[tuple[yaml.MappingNode, str, list[_Entry]]],
) -> str | None:
    labels = {id(item): f"rule `{label}`: " for item, label, _entries in rules}
    short = {id(item) for item, _label, all_ in rules if _is_short(loader, all_)}
    pending = [(root, "the answer: ", False)] if root is not None else []
    seen: set[tuple[int, bool]] = set()
    while pending:
        node, where, strict = pending.pop()
        where = labels.get(id(node), where)
        strict = strict or id(node) in short
        if (id(node), strict) in seen or isinstance(node, yaml.ScalarNode):
            continue
        seen.add((id(node), strict))
        if isinstance(node, yaml.SequenceNode):
            children = node.value
        else:
            found: dict[object, yaml.Node] = {}
            # The keys as written first: `_entries` replaces each `<<` by what it
            # brings in, which can be nothing.
            written = [(key, value, False) for key, value in node.value]
            merged_in = [
                (key, value, True)
                for key, value in (_merged_entries(node) if strict else ())
            ]
            for key, value, brought in (*written, *merged_in):
                built = _key(loader, key)
                if built in found:
                    pair = _shown_pair(
                        _text(content, found[built]), _text(content, value)
                    )
                    merged = " (a merge `<<` counts)" if brought else ""
                    return (
                        f"{where}the key {_shown(_text(content, key))} is there twice "
                        f"in one mapping{merged}, with {pair}; write it once"
                    )
                found[built] = value
            children = [child for entry in node.value for child in entry]
        # Last in, first out: the first repeated key of the text is reported.
        pending.extend((child, where, strict) for child in reversed(children))
    return None


def _unlisted_rules_issue(
    loader: yaml.SafeLoader, root: yaml.Node | None
) -> str | None:
    """Rules without a dash: the step that lays the answer over reads none of them."""

    for key, value in _entries(root) if isinstance(root, yaml.MappingNode) else ():
        if _key(loader, key) != "rules" or not isinstance(value, yaml.MappingNode):
            continue
        if entries := _entries(value):
            name = _name(loader, entries)
            where = f"rule `{name}`: " if name else "the answer: "
            return (
                f"{where}`rules` is one mapping, so nothing in it would be read; write "
                "a list, with a dash before each rule"
            )
    return None


def _start_issue(
    loader: yaml.SafeLoader,
    content: str,
    rules: list[tuple[yaml.MappingNode, str, list[_Entry]]],
) -> str | None:
    for _item, label, entries in rules:
        for key, value in entries:
            if _key(loader, key) != "repair_start":
                continue
            # The spelling, before a date is built: YAML also reads 2025-4-1.
            spelled = isinstance(value, yaml.ScalarNode) and _DAY.fullmatch(value.value)
            try:
                loader.construct_object(value, deep=True)
            except _UNREADABLE:
                spelled = None
            if not spelled:
                return repair_start_day_issue(label, _text(content, value) or None)
    return None


def _shared_text_issue(
    loader: yaml.SafeLoader,
    content: str,
    rules: list[tuple[yaml.MappingNode, str, list[_Entry]]],
) -> str | None:
    """A short answer stands only among rules that share no text."""

    short = [label for _item, label, all_ in rules if _is_short(loader, all_)]
    if not short or not rules_share_text(content):
        return None
    return (
        f"rule `{short[0]}`: the rules of an answer with `repair_start` hold an anchor, "
        "an alias or a merge key; write each value out"
    )


def rules_share_text(content: str) -> bool:
    """Whether the rules of a module hold an anchor, an alias or a merge key.

    A merge key or an alias at the top level can bring rules in, so it counts too.
    """

    depth = 0
    # At the top level: whether the next node is a key, and the key before a value.
    at_key, in_rules = True, False
    for event in yaml.parse(content, Loader=yaml.SafeLoader):
        if isinstance(event, yaml.CollectionEndEvent):
            depth -= 1
            if depth == 1:
                at_key = True
            continue
        if not isinstance(event, yaml.NodeEvent):
            continue
        key = depth == 1 and at_key
        merge = isinstance(event, yaml.ScalarEvent) and (
            event.tag == _MERGE_TAG or (event.value == "<<" and event.implicit[0])
        )
        if key:
            if merge or not isinstance(event, yaml.ScalarEvent):
                return True
            in_rules = event.value == "rules"
        elif in_rules and (merge or event.anchor is not None):
            return True
        if isinstance(event, yaml.CollectionStartEvent):
            depth += 1
        elif depth == 1:
            at_key = not at_key
        if key:
            at_key = False
    return False
