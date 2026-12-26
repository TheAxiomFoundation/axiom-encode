"""What a repair answer must not say, read before anything loads it.

PyYAML keeps the last of two equal keys and cannot build a day such as
2025-02-30. An answer to ``encode --generate-from-repair-candidate`` is loaded
and written again more than once, so both are looked for in its text first.
"""

from __future__ import annotations

import yaml

from .unique_key_yaml import UniqueKeySafeLoader

REPAIR_START_KEYS = frozenset({"repair_start", "repair_start_proof"})
_MERGE_TAG = "tag:yaml.org,2002:merge"
_SHOWN_CHARACTERS = 80

_Entry = tuple[yaml.Node, yaml.Node]


def repair_start_day_issue(name: object, value: object) -> str:
    """The refusal of a ``repair_start`` that is no day."""

    return (
        f"rule `{name}`: `repair_start` must be a day in the form "
        f"YYYY-MM-DD, not `{value}`"
    )


def repair_answer_issue(content: str) -> str | None:
    """Why this answer is refused unread: a repeated key, or a start that is no day.

    A key is repeated when one mapping writes it twice. In a short answer
    (``repair_start``) a key that a merge (``<<``) brings in counts too; elsewhere
    the written key wins over the merged one, as YAML says. ``None`` also for a
    text that is no YAML: the step that loads it says so.
    """

    try:
        loader = UniqueKeySafeLoader(content)
        root = loader.get_single_node()
        rules = _rule_items(loader, root)
        return _repeated_key_issue(loader, content, root, rules) or _start_issue(
            loader, rules
        )
    except (yaml.YAMLError, RecursionError):
        return None


def _key(loader: yaml.SafeLoader, node: yaml.Node) -> object:
    """The key as the loader builds it, so that equal keys are equal here too."""

    try:
        key = loader.construct_object(node, deep=True)
        hash(key)
    except (yaml.YAMLError, ValueError, TypeError):
        return (node.tag, str(node.value))
    return key


def _entries(node: yaml.MappingNode) -> list[_Entry]:
    """The entries of a mapping, with those that its merge keys bring in."""

    entries: list[_Entry] = []
    for key, value in node.value:
        if key.tag != _MERGE_TAG:
            entries.append((key, value))
            continue
        merged = value.value if isinstance(value, yaml.SequenceNode) else [value]
        for source in merged:
            if isinstance(source, yaml.MappingNode):
                entries.extend(_entries(source))
    return entries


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
            names = [
                entry.value
                for entry_key, entry in entries
                if _key(loader, entry_key) == "name"
                and isinstance(entry, yaml.ScalarNode)
            ]
            label = names[0] if len(names) == 1 else f"rules[{index}]"
            items.append((item, label, entries))
    return items


def _is_short(loader: yaml.SafeLoader, entries: list[_Entry]) -> bool:
    return any(_key(loader, key) in REPAIR_START_KEYS for key, _value in entries)


def _shown(content: str, node: yaml.Node) -> str:
    text = (
        node.value
        if isinstance(node, yaml.ScalarNode)
        else content[node.start_mark.index : node.end_mark.index]
    )
    text = " ".join(text.split())
    if len(text) > _SHOWN_CHARACTERS:
        text = text[:_SHOWN_CHARACTERS] + "..."
    return f"`{text}`" if text else "nothing"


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
            for key, value in _entries(node) if strict else node.value:
                built = _key(loader, key)
                if built in found:
                    return (
                        f"{where}the key {_shown(content, key)} is there twice in one "
                        f"mapping, with {_shown(content, found[built])} and "
                        f"{_shown(content, value)}; write it once"
                    )
                found[built] = value
            children = [child for entry in node.value for child in entry]
        # Last in, first out: the first repeated key of the text is reported.
        pending.extend((child, where, strict) for child in reversed(children))
    return None


def _start_issue(
    loader: yaml.SafeLoader,
    rules: list[tuple[yaml.MappingNode, str, list[_Entry]]],
) -> str | None:
    for _item, label, entries in rules:
        for key, value in entries:
            if _key(loader, key) != "repair_start" or not isinstance(
                value, yaml.ScalarNode
            ):
                continue
            try:
                loader.construct_object(value, deep=True)
            except (yaml.YAMLError, ValueError):
                return repair_start_day_issue(label, value.value)
    return None
