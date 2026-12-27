"""Write out the YAML anchors and aliases of one generated draft.

A model saves itself a long quote by writing it once with an anchor (``&q``)
and pointing back to it with an alias (``*q``). Several checks refuse anchors,
because an anchored value has no place of its own in the file.

`expand_yaml_anchors` replaces each alias by the value it stands for and takes
each anchor out. It edits the text at those places only, so comments, key order
and every other line stay as they are. The result is used only when it is
proved to mean the same:

- ``yaml.safe_load``, the loader of the checks, reads equal data from both
  texts, with equal types and equal key order.
- PyYAML's own parser and libyaml, which the rules engine's reader (serde_yaml)
  is built on, both give one node tree for the two texts: the same scalar text
  at each place, and quoted only where it was quoted. So a reader that types
  unquoted scalars another way (YAML 1.2 reads ``yes`` as a string and ``1e5``
  as a number) also reads the same values. One change is allowed: an unquoted
  text may get quotes where a flow collection or a line break needs them
  (``one, two``), if YAML 1.1 and YAML 1.2 both read it as a string.

This compares parsers. It does not run the rules engine.

Otherwise the text comes back unchanged. That holds for a merge key (``<<``), a
repeated key, an alias inside its own anchor, an explicit tag, a file that does
not parse, and a result larger than the limit: `MAX_EXPANDED_BYTES`, or the
``max_bytes`` of the caller. The later staging steps and checks treat such a text
as they did before.

`write_repeats_as_aliases` goes the other way, for a prompt only.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from dataclasses import dataclass

import yaml

from .generalist_review_record import review_content_sha256
from .yaml_serialization import (
    Yaml12SafeDumper,
    is_yaml12_core_non_string,
)

#: The largest text this step writes, in UTF-8 bytes. A larger one is not used.
MAX_EXPANDED_BYTES = 512 * 1024

_STR_TAG = "tag:yaml.org,2002:str"
# PyYAML does not read `?` in an unquoted flow scalar.
_FLOW_INDICATORS = frozenset(",[]{}?")
_BLANKS = " \t"
_BREAKS = "\r\n\x85\u2028\u2029"
# What may follow the place of a literal block: the end of the line and empty
# lines, but no comment, line of blanks or missing final line break, which could
# become a part of the block.
_LITERAL_MAY_STAND_BEFORE = re.compile(r"(?:\r?\n)++(?![ \t]*(?:#|[\r\n])|[ \t]+\Z)")


class _NotExpandable(Exception):
    """The file keeps its anchors."""


@dataclass(frozen=True)
class _Alias:
    """One alias in the text, and the place it stands in."""

    start: int
    end: int
    node: yaml.Node
    #: ``flow``, ``key``, ``item`` (after ``- ``, or alone on its line) or
    #: ``value`` (after ``:``).
    place: str
    #: The column of the enclosing block mapping, or of the alias in an item.
    column: int


class _AnchorLoader(yaml.SafeLoader):
    """Compose the tree and keep the node that each alias stands for."""

    def __init__(self, text: str):
        super().__init__(text)
        self.alias_nodes: list[yaml.Node] = []

    def compose_node(self, parent, index):
        event = self.peek_event()
        node = super().compose_node(parent, index)
        if isinstance(event, yaml.AliasEvent):
            self.alias_nodes.append(node)
        elif event.tag is not None:
            raise _NotExpandable("an explicit tag")
        return node


def _compose(text: str) -> tuple[yaml.Node | None, list[yaml.Node]]:
    loader = _AnchorLoader(text)
    try:
        return loader.get_single_node(), loader.alias_nodes
    finally:
        loader.dispose()


class _Writer:
    """Write a node as text, up to a number of characters in total."""

    def __init__(
        self,
        text: str,
        scalars: dict[int, tuple[int, int]],
        newline: str,
        limit: int,
    ):
        self.text = text
        self.scalars = scalars
        self.newline = newline
        self.left = limit
        self.quoted: dict[int, str] = {}
        #: False where a comment follows, which a literal block could swallow.
        self.literals = True

    def _spend(self, written: str) -> str:
        # Each node writes at least one character, so nested aliases that
        # multiply (and an alias inside its own anchor) stop here.
        self.left -= len(written)
        if self.left < 0:
            raise _NotExpandable("too large")
        return written

    def scalar(self, node: yaml.ScalarNode, *, flow: bool) -> str:
        """The scalar on one line: as it was written where that is possible."""

        start, end = self.scalars.get(node.end_mark.index, (0, 0))
        written = self.text[start:end]
        if not written:
            # The engine reads an empty value of a text field as an empty text
            # and `null` as a word, so an empty value has to stay empty.
            self._spend(" ")
            return ""
        one_line = not any(char in _BREAKS for char in written)
        if node.style in ("'", '"') and one_line:
            return self._spend(written)
        if (
            node.style is None
            and one_line
            # Staging trims the end of the file, no-break spaces included.
            and written == written.rstrip()
            and not (flow and _FLOW_INDICATORS.intersection(written))
        ):
            return self._spend(written)
        if id(node) not in self.quoted:
            self.quoted[id(node)] = yaml.dump(
                node.value,
                Dumper=Yaml12SafeDumper,
                default_style='"',
                width=float("inf"),
                allow_unicode=True,
            ).rstrip("\n")
        return self._spend(self.quoted[id(node)])

    def literal(self, node: yaml.Node, indent: int) -> str | None:
        """A literal block (``|``), such as a formula, as a literal block."""

        if (
            not self.literals
            or not isinstance(node, yaml.ScalarNode)
            or node.style != "|"
        ):
            return None
        body = node.value.removesuffix("\n")
        if (
            not body
            or body[0] in " \n"
            or body.endswith("\n")
            or any(char in _BREAKS and char != "\n" for char in body)
            # A later step trims the end of the file, blanks included.
            or body != body.rstrip()
        ):
            return None
        lines = ["|" if node.value.endswith("\n") else "|-"]
        lines += [" " * indent + line if line else "" for line in body.split("\n")]
        return self._spend(self.newline.join(lines))

    def flow(self, node: yaml.Node) -> str:
        if isinstance(node, yaml.ScalarNode):
            return self.scalar(node, flow=True)
        self._spend("{}")
        if isinstance(node, yaml.SequenceNode):
            return "[" + ", ".join(self.flow(item) for item in node.value) + "]"
        return (
            "{"
            + ", ".join(f"{self.key(k)}: {self.flow(v)}" for k, v in node.value)
            + "}"
        )

    def key(self, node: yaml.Node) -> str:
        if not isinstance(node, yaml.ScalarNode):
            raise _NotExpandable("a key that is no scalar")
        return self.scalar(node, flow=True)

    def value(self, node: yaml.Node, indent: int) -> str:
        """The text after ``key:``, with nested lines at ``indent``."""

        literal = self.literal(node, indent)
        if literal is not None:
            return " " + literal
        if isinstance(node, yaml.ScalarNode):
            return " " + self.scalar(node, flow=False)
        if node.flow_style or not node.value:
            return " " + self.flow(node)
        return self.newline + self._spend(" " * indent) + self.block(node, indent)

    def item(self, node: yaml.Node, indent: int) -> str:
        """The text after ``- ``, whose first character is at ``indent``."""

        if isinstance(node, yaml.ScalarNode) or node.flow_style or not node.value:
            return self.value(node, indent).removeprefix(" ")
        return self.block(node, indent)

    def block(self, node: yaml.Node, indent: int) -> str:
        """The lines of a block mapping or list, without the first indent."""

        if isinstance(node, yaml.SequenceNode):
            entries = ["- " + self.item(item, indent + 2) for item in node.value]
        else:
            entries = [
                f"{self.key(key)}:{self.value(value, indent + 2)}"
                for key, value in node.value
            ]
        between = self.newline + " " * indent
        self._spend(between * len(entries))
        return between.join(entries)


def _alias_text(alias: _Alias, writer: _Writer) -> str:
    node = alias.node
    if alias.place == "key":
        return writer.key(node)
    if alias.place == "flow":
        # The blanks keep `[*n,100]` from becoming `[1,100]`, as in `_edits`.
        before = " " if writer.text[alias.start - 1] == "," else ""
        after = " " if re.compile(r",\S").match(writer.text, alias.end) else ""
        return before + writer.flow(node) + after
    writer.literals = bool(_LITERAL_MAY_STAND_BEFORE.match(writer.text, alias.end))
    if alias.place == "item":
        return writer.item(node, alias.column)
    return writer.value(node, alias.column + 2)


def _edits(
    text: str, aliased: list[yaml.Node], limit: int
) -> list[tuple[int, int, str]]:
    """The replacements that take every anchor and alias out of ``text``."""

    edits: list[tuple[int, int, str]] = []
    aliases: list[_Alias] = []
    scalars: dict[int, tuple[int, int]] = {}
    # The open collections: the column of a block, None for a flow collection.
    open_columns: list[int | None] = []
    previous: yaml.Token | None = None
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        start, end = token.start_mark.index, token.end_mark.index
        if isinstance(
            token, (yaml.BlockMappingStartToken, yaml.BlockSequenceStartToken)
        ):
            open_columns.append(token.start_mark.column)
        elif isinstance(
            token, (yaml.FlowMappingStartToken, yaml.FlowSequenceStartToken)
        ):
            open_columns.append(None)
        elif isinstance(
            token,
            (yaml.BlockEndToken, yaml.FlowMappingEndToken, yaml.FlowSequenceEndToken),
        ):
            open_columns.pop()
        elif isinstance(token, yaml.ScalarToken):
            scalars[end] = (start, end)
        elif isinstance(token, yaml.AnchorToken):
            while end < len(text) and text[end] in _BLANKS:
                end += 1
            if end == len(text) or text[end] in _BREAKS:
                while start > 0 and text[start - 1] in _BLANKS:
                    start -= 1
            # `[1,&n 100]` must not become `[1,100]`: a later step of staging
            # reads that comma as a thousands separator.
            edits.append((start, end, " " if text[start - 1 : start] == "," else ""))
        elif isinstance(token, yaml.AliasToken):
            if len(aliases) == len(aliased) or not open_columns:
                raise _NotExpandable("an alias without a value")
            column = open_columns[-1]
            if column is None:
                place, column = "flow", 0
            elif isinstance(previous, yaml.BlockEntryToken) or (
                isinstance(previous, yaml.ValueToken)
                and previous.end_mark.line != token.start_mark.line
            ):
                # The value of a key on a line of its own is written like an
                # item of a list: from the column where the alias stands.
                place, column = "item", token.start_mark.column
            elif isinstance(previous, yaml.ValueToken):
                place = "value"
            else:
                place = "key"
            blanks = re.compile(r"[ \t]*(?=[\r\n]|\Z)").match(text, end)
            if blanks:
                end = blanks.end()
            aliases.append(_Alias(start, end, aliased[len(aliases)], place, column))
        previous = token
    writer = _Writer(text, scalars, "\r\n" if "\r\n" in text else "\n", limit)
    for alias in aliases:
        written, start = _alias_text(alias, writer), alias.start
        if alias.place == "value":
            # `value` brings its own space or line break after the colon.
            while text[start - 1] in _BLANKS:
                start -= 1
        edits.append((start, alias.end, written))
    return sorted(edits)


def same_data(left: object, right: object) -> bool:
    """Equal values of equal types, with mapping keys in the same order."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return len(left) == len(right) and all(
            same_data(a, b) and same_data(left[a], right[b])
            for a, b in zip(left, right)
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(map(same_data, left, right))
    # `repr` tells -0.0 from 0.0 and one time zone from another, and gives
    # every NaN one text.
    return repr(left) == repr(right)


def _same_scalar(left: yaml.ScalarNode, right: yaml.ScalarNode) -> bool:
    if left.tag != right.tag:
        return False
    if bool(left.style) == bool(right.style):
        # The parsers give an unquoted scalar the style None or "".
        return left.value == right.value
    # Quotes may be added to a string, if YAML 1.2 also reads a string.
    return (
        not left.style
        and left.tag == _STR_TAG
        and left.value == right.value
        and not is_yaml12_core_non_string(left.value)
    )


def _same_tree(
    left: yaml.Node,
    right: yaml.Node,
    same_scalar: Callable[[yaml.ScalarNode, yaml.ScalarNode], bool] = _same_scalar,
) -> bool:
    """Whether every place holds the same scalar, however a reader types it."""

    if type(left) is not type(right):
        return False
    if isinstance(left, yaml.ScalarNode):
        return same_scalar(left, right)
    if left.tag != right.tag or len(left.value) != len(right.value):
        return False
    if isinstance(left, yaml.SequenceNode):
        return all(
            _same_tree(a, b, same_scalar)
            for a, b in zip(left.value, right.value, strict=True)
        )
    return all(
        _same_tree(left_key, right_key, same_scalar)
        and _same_tree(left_value, right_value, same_scalar)
        for (left_key, left_value), (right_key, right_value) in zip(
            left.value, right.value
        )
    )


def _means_the_same(text: str, expanded: str) -> bool:
    if any(
        isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None)
        for event in yaml.parse(expanded, Loader=yaml.SafeLoader)
    ):
        return False
    if review_content_sha256(expanded.encode("utf-8"), rulespec=False) is None:
        # A merge key, a repeated key, or a key that some reader cannot load.
        return False
    libyaml = getattr(yaml, "CSafeLoader", None)
    if libyaml is None:
        # Without libyaml there is no proof for the rules engine's reader.
        return False
    return same_data(yaml.safe_load(text), yaml.safe_load(expanded)) and all(
        _same_tree(yaml.compose(text, Loader=loader), yaml.compose(expanded, loader))
        for loader in (yaml.SafeLoader, libyaml)
    )


class _RepeatsDumper(Yaml12SafeDumper):
    """Aliases for lists and mappings only.

    PyYAML also gives one date an alias at each further place, in another case too.
    """

    def ignore_aliases(self, data: object) -> bool:
        return not isinstance(data, (dict, list)) or not data


def _reads_the_same(left: yaml.ScalarNode, right: yaml.ScalarNode) -> bool:
    """Equal scalars, whichever of the two needs quotes."""

    return _same_scalar(left, right) or _same_scalar(right, left)


# The capture of a long file and the prompt that shows it ask for the same text.
@functools.lru_cache(maxsize=2)
def write_repeats_as_aliases(text: str) -> str | None:
    """The cases of a companion test, with an alias for each value they repeat.

    A case with 360 equal rows becomes one row and 359 aliases. An alias stands
    for a list or mapping of its own case, so that a reader can copy one case
    without the others. Returns None if the text is no list of cases, if no case
    repeats anything, or if the result does not hold the same scalar at each place.
    That leaves out a file with a repeated key, a merge key (``<<``) or a number in
    a spelling that readers take in two ways, such as ``010``: the short form would
    show one reading only.
    """

    repeats = False

    def share(value: object, seen: dict[tuple[object, ...], object]) -> object:
        nonlocal repeats
        shared: dict[object, object] | list[object]
        if isinstance(value, dict):
            shared = {key: share(item, seen) for key, item in value.items()}
            parts = [part for pair in shared.items() for part in pair]
        elif isinstance(value, list):
            shared = parts = [share(item, seen) for item in value]
        else:
            return value
        if not shared:
            return shared
        # Equal lists and mappings inside are one object by now. `repr` tells
        # `1`, `1.0`, `true` and `'1'` from each other.
        mark = (
            type(shared),
            *(
                id(part) if isinstance(part, (dict, list)) and part else repr(part)
                for part in parts
            ),
        )
        first = seen.setdefault(mark, shared)
        repeats = repeats or first is not shared
        return first

    try:
        cases = yaml.safe_load(text)
        if not isinstance(cases, list):
            return None
        short = yaml.dump(
            [share(case, {}) for case in cases],
            Dumper=_RepeatsDumper,
            sort_keys=False,
            allow_unicode=True,
        )
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        same = (
            repeats
            and same_data(yaml.safe_load(short), cases)
            and _same_tree(
                yaml.compose(text, Loader=loader),
                yaml.compose(short, Loader=loader),
                _reads_the_same,
            )
        )
        return short if same else None
    except (yaml.YAMLError, ValueError, RecursionError):
        return None


def expand_yaml_anchors(text: str, *, max_bytes: int | None = None) -> str:
    """Return ``text`` with every alias written out, or unchanged.

    A text without an anchor comes back byte for byte. So does one whose result
    is larger than ``max_bytes``, by default `MAX_EXPANDED_BYTES`.
    """

    if "&" not in text:
        return text
    limit = MAX_EXPANDED_BYTES if max_bytes is None else max_bytes
    try:
        root, aliased = _compose(text)
        edits = _edits(text, aliased, limit)
        if root is None or not edits:
            return text
        parts: list[str] = []
        position = 0
        for start, end, written in edits:
            parts += (text[position:start], written)
            position = end
        expanded = "".join((*parts, text[position:]))
        if len(expanded.encode("utf-8")) > limit:
            return text
        return expanded if _means_the_same(text, expanded) else text
    except (_NotExpandable, yaml.YAMLError, ValueError, RecursionError):
        # ValueError: a date such as 2024-02-30, or a lone surrogate.
        return text
