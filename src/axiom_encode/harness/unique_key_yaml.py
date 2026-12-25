"""The safe YAML loader that refuses repeated mapping keys.

PyYAML keeps the last of two equal keys, so an earlier value disappears without
an error. The loader here refuses them, also when a merge key (``<<``) brings
one in.
"""

from __future__ import annotations

from typing import Any

import yaml


class UniqueKeySafeLoader(yaml.SafeLoader):
    """PyYAML safe loader that rejects duplicate mapping keys."""


def construct_mapping_without_duplicate_keys(
    loader: yaml.SafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    seen: set[Any] = set()
    for key_node, _value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in seen
        except TypeError:
            key = repr(key)
            duplicate = key in seen
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    construct_mapping_without_duplicate_keys,
)


def safe_load_unique_keys(content: str) -> Any:
    """Load YAML with duplicate mapping keys treated as parse errors."""
    return yaml.load(content, Loader=UniqueKeySafeLoader)


class _PositionedLoader(UniqueKeySafeLoader):
    """The same loader, which also gives the line of a value it cannot build.

    PyYAML raises a plain Python error without a position for a value that does not
    fit its type, such as ``!!bool tru`` or ``2026-02-31``.
    """

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, KeyError, IndexError, AttributeError) as exc:
            raise yaml.constructor.ConstructorError(
                None,
                None,
                f"cannot read the value: {type(exc).__name__}: {exc}",
                node.start_mark,
            ) from exc


def safe_load_unique_keys_with_position(content: str) -> Any:
    """``safe_load_unique_keys``, where every parse error is a ``YAMLError``."""
    return yaml.load(content, Loader=_PositionedLoader)
