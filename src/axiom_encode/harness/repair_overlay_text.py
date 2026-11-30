"""Write repair-overlay results while keeping the model's YAML text.

The repair overlay parses the model's generated module and companion tests,
merges named items from the preserved candidate, and writes the merged value
back. ``safe_dump_yaml`` keeps no comments and writes multi-line strings as
escaped one-line scalars, so every overlay used to erase the comments the model
wrote. :func:`render_repair_overlay_yaml` writes the merged value instead by
keeping the model's own text for every part the overlay left unchanged:

- When the merged value equals what the model wrote, the model's bytes are
  returned unchanged.
- Otherwise block mappings are rebuilt key by key and block sequences item by
  item. Unchanged entries keep their text, including the comment lines
  directly above them; removed entries lose their text and those comments;
  restored items reuse the preserved candidate's own text, re-indented; any
  other new or changed part is serialized with a literal-block dumper.
- A named list item whose value changes keeps the comment lines around it and
  is rebuilt key by key like any mapping, so only its changed values are
  written anew. A changed value written on one line keeps the comment after
  it, and a mapping or list emptied of every entry is written ``{}`` or ``[]``.
- A restored list item brings the preserved comment lines directly above it,
  unless the model's text (or an item restored earlier) already holds that
  block. Lines above the first preserved item, and above a restored mapping
  key (such as a whole ``inputs:`` the model left out), often head the whole
  list or module (a file header, a note on every input), so they come only
  when the model's text holds no comment of its own: a model that writes
  comments has chosen which of those notes to keep. A restored first item's
  lines go back at the top of the list, not above the item, which the overlay
  appends at the end.

The result must load (``yaml.safe_load``) to a value strictly equal to the
merged value, and must hold nothing a YAML 1.2 reader could read differently
from PyYAML (see :func:`yaml12_text_reuse_issue`), and must hold no comment
where a step that reads the file line by line could misread it (see
:func:`line_reader_text_issue`). Whenever a check fails, or the model's text
itself holds a construct the first check refuses, the function returns
``safe_dump_yaml(value, sort_keys=False, allow_unicode=True)``: the overlay's
previous output, byte for byte.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Callable

import yaml
from yaml.constructor import SafeConstructor

from axiom_encode.yaml_serialization import (
    Yaml12SafeDumper,
    is_yaml12_core_non_string,
    represent_yaml12_string,
    safe_dump_yaml,
)

_STR = "tag:yaml.org,2002:str"
_NULL = "tag:yaml.org,2002:null"
_BOOL = "tag:yaml.org,2002:bool"
_INT = "tag:yaml.org,2002:int"
_FLOAT = "tag:yaml.org,2002:float"
_TIMESTAMP = "tag:yaml.org,2002:timestamp"
_MERGE = "tag:yaml.org,2002:merge"

# PyYAML (YAML 1.1) treats NEL, LS and PS as line breaks and YAML 1.2 does not;
# CR changes PyYAML's line numbering; tabs and a byte order mark are read
# differently by different readers. None of them appears in encoder output.
_UNSAFE_CHARACTERS = (
    ("\t", "tab"),
    ("\r", "carriage return"),
    ("\x85", "next-line (NEL)"),
    ("\u2028", "line separator"),
    ("\u2029", "paragraph separator"),
    ("\ufeff", "byte order mark"),
)
# Plain spellings whose PyYAML type and value a YAML 1.2 core reader shares.
_PLAIN_NULL = frozenset({"", "~", "null", "Null", "NULL"})
_PLAIN_BOOL = frozenset({"true", "True", "TRUE", "false", "False", "FALSE"})
_PLAIN_INT = re.compile(r"[-+]?(?:0|[1-9][0-9]*)")
_PLAIN_FLOAT = re.compile(
    r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
    r"|[-+]?\.(?:inf|Inf|INF)"
)
_PLAIN_INF = re.compile(r"[-+]?\.(?:inf|Inf|INF)")
# PyYAML reads this as a date and writes it back as the same plain text, so a
# YAML 1.2 reader sees the same string in the old output and in reused text.
_PLAIN_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _plain_scalar_issue(node: yaml.ScalarNode) -> str | None:
    """Why a plain scalar could read differently under YAML 1.2, or None."""

    value, tag = node.value, node.tag
    if tag == _STR:
        safe = not is_yaml12_core_non_string(value)
    elif tag == _NULL:
        safe = value in _PLAIN_NULL
    elif tag == _BOOL:
        safe = value in _PLAIN_BOOL
    elif tag == _INT:
        safe = _PLAIN_INT.fullmatch(value) is not None
    elif tag == _FLOAT:
        # A finite spelling that overflows (``1.0e+400``) loads as infinity in
        # PyYAML; other readers may refuse it, so only ``.inf`` spells one.
        safe = (
            "_" not in value
            and _PLAIN_FLOAT.fullmatch(value) is not None
            and (_PLAIN_INF.fullmatch(value) is not None or math.isfinite(float(value)))
        )
    elif tag == _TIMESTAMP:
        safe = _PLAIN_DATE.fullmatch(value) is not None
    else:
        safe = False
    if safe:
        return None
    return (
        f"plain scalar {value!r} reads as {tag.rsplit(':', 1)[-1]} under PyYAML "
        "and may read differently under YAML 1.2"
    )


def _node_reuse_issue(root: yaml.Node) -> str | None:
    constructor = SafeConstructor()
    stack: list[yaml.Node] = [root]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            return "a node is reached twice (alias)"
        seen.add(id(node))
        if (
            isinstance(node, (yaml.SequenceNode, yaml.MappingNode))
            and node.flow_style
            and node.value
        ):
            # libyaml and YAML 1.2 readers split flow text such as `{a:}` or
            # `{b:{c}}` differently from PyYAML; only `[]` and `{}` are kept.
            return "non-empty flow collection"
        if isinstance(node, yaml.ScalarNode):
            if node.style is None:
                issue = _plain_scalar_issue(node)
                if issue is not None:
                    return issue
        elif isinstance(node, yaml.SequenceNode):
            stack.extend(node.value)
        elif isinstance(node, yaml.MappingNode):
            keys: set[object] = set()
            for key_node, value_node in node.value:
                if not isinstance(key_node, yaml.ScalarNode):
                    return "complex (non-scalar) mapping key"
                if key_node.tag == _MERGE:
                    return "merge key (<<)"
                key = constructor.construct_object(key_node, deep=True)
                try:
                    duplicate = key in keys
                except TypeError:
                    return "unhashable mapping key"
                if duplicate:
                    return f"duplicate mapping key {key!r}"
                keys.add(key)
                stack.append(key_node)
                stack.append(value_node)
        else:
            return f"unknown YAML node {type(node).__name__}"
    return None


def _is_simple_explicit_key(tokens: list[yaml.Token], position: int) -> bool:
    """Whether the ``?`` key at ``tokens[position]`` is a one-line scalar
    followed by ``:`` and a scalar value.

    PyYAML writes long keys this way (``? key`` then ``: false``), and every
    YAML reader reads that form as the plain mapping entry. Any other explicit
    key (empty, multi-line, a block scalar, a collection, or one without a
    value) stays refused.
    """

    following = tokens[position + 1 : position + 4]
    if len(following) < 3:
        return False
    key, indicator, value = following
    return (
        isinstance(key, yaml.ScalarToken)
        and key.style in (None, "'", '"')
        and key.start_mark.line == key.end_mark.line
        and isinstance(indicator, yaml.ValueToken)
        and isinstance(value, yaml.ScalarToken)
    )


def yaml12_text_reuse_issue(text: str) -> str | None:
    """Return why reusing ``text`` verbatim is unsafe, or None when it is safe.

    Text is safe to reuse when PyYAML (which the overlay uses to read it) and a
    YAML 1.2 core reader such as the rules engine's would read the same value,
    and when its structure maps onto lines without guessing. This refuses
    anchors and aliases, explicit tags, merge keys, duplicate mapping keys at
    any depth, non-scalar keys, explicit (``?``) keys other than a one-line
    scalar key with a scalar value, non-empty flow collections, more than one
    document, directives, an explicit document end, characters the two YAML
    versions treat differently, and plain scalars whose type or value differs
    between PyYAML and YAML 1.2 (for example ``1e5``, ``yes``, ``0o17``,
    ``1_000`` or an overflowing ``1.0e+400``).
    """

    for character, label in _UNSAFE_CHARACTERS:
        if character in text:
            return f"text contains a {label} character"
    try:
        documents = 0
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.DocumentStartEvent):
                documents += 1
                if documents > 1:
                    return "more than one YAML document"
                if event.version is not None or event.tags:
                    return "YAML directive"
            elif isinstance(event, yaml.DocumentEndEvent):
                if event.explicit:
                    return "explicit document end marker"
            elif isinstance(event, yaml.AliasEvent):
                return "alias"
            if isinstance(event, yaml.NodeEvent) and event.anchor is not None:
                return "anchor"
            if (
                isinstance(event, (yaml.ScalarEvent, yaml.CollectionStartEvent))
                and event.tag is not None
            ):
                return "explicit tag"
        tokens = list(yaml.scan(text, Loader=yaml.SafeLoader))
        for position, token in enumerate(tokens):
            if isinstance(token, yaml.KeyToken):
                index = token.start_mark.index
                if text[index : index + 1] == "?" and text[index + 1 : index + 2] in {
                    "",
                    " ",
                    "\n",
                }:
                    if not _is_simple_explicit_key(tokens, position):
                        return "explicit (?) mapping key"
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        if root is None:
            return None
        return _node_reuse_issue(root)
    except (yaml.YAMLError, RecursionError, TypeError, ValueError) as exc:
        return f"text cannot be read as one YAML document ({type(exc).__name__})"


_BLOCK_SCALAR_HEADER_COMMENT = re.compile(r"[|>][-+0-9]*[ ]+#")


def _text_has_comment(text: str) -> bool:
    """Whether ``text`` holds a YAML comment, on its own line or after content.

    In a text :func:`yaml12_text_reuse_issue` accepts, everything outside the
    scanner's tokens is whitespace or a comment. A block scalar's token also
    covers a comment after its ``|`` or ``>`` header, so that is read from the
    header line. Text the scanner cannot read counts as holding a comment.
    """

    spans: list[tuple[int, int]] = []
    try:
        for token in yaml.scan(text, Loader=yaml.SafeLoader):
            start, end = token.start_mark.index, token.end_mark.index
            if isinstance(token, yaml.ScalarToken) and token.style in ("|", ">"):
                header_end = text.find("\n", start)
                header = text[start : len(text) if header_end < 0 else header_end]
                if _BLOCK_SCALAR_HEADER_COMMENT.match(header):
                    return True
            spans.append((start, end))
    except yaml.YAMLError:
        return True
    position = 0
    for start, end in sorted(spans):
        if start > position and text[position:start].strip():
            return True
        position = max(position, end)
    return bool(text[position:].strip())


def _comment_starts(text: str, tokens: list[yaml.Token]) -> list[int]:
    """Where each comment outside the scanner's tokens starts in ``text``.

    A comment after a block scalar's ``|`` or ``>`` header sits inside the
    scalar's token and is not listed.
    """

    starts: list[int] = []
    position = 0
    for start, end in sorted(
        (token.start_mark.index, token.end_mark.index) for token in tokens
    ):
        if start > position:
            gap = text[position:start]
            offset = 0
            for segment in gap.split("\n"):
                stripped = segment.lstrip(" \t")
                if stripped.startswith("#"):
                    starts.append(position + offset + len(segment) - len(stripped))
                offset += len(segment) + 1
        position = max(position, end)
    tail = text[position:]
    offset = 0
    for segment in tail.split("\n"):
        stripped = segment.lstrip(" \t")
        if stripped.startswith("#"):
            starts.append(position + offset + len(segment) - len(stripped))
        offset += len(segment) + 1
    return starts


def line_reader_text_issue(text: str) -> str | None:
    """Return why a step that reads ``text`` line by line could misread it.

    Several validator and repair steps find a module's keys and imports with
    line patterns instead of parsing it (``imports:`` alone on its line, then
    one ``- target`` per line). ``safe_dump_yaml`` writes no comments, so those
    patterns never had to skip one. Kept text is refused when it holds:

    - a comment after a key, or after a lone ``-``, whose value starts on a
      later line (``imports: # note``): a pattern for the bare key line misses
      the key;
    - in the top-level ``imports`` block, a comment after an entry, a comment
      line above an entry, or an entry written over more than one line: the
      import readers end the block at a comment line and read a comment after
      an entry as part of it. Comment lines after the last entry stay.

    Text the scanner cannot read is refused.
    """

    try:
        tokens = list(yaml.scan(text, Loader=yaml.SafeLoader))
    except yaml.YAMLError:
        return "text cannot be scanned"
    comments = _comment_starts(text, tokens)
    spans = [token for token in tokens if token.end_mark.index > token.start_mark.index]

    def token_before(comment: int) -> yaml.Token | None:
        line = text.count("\n", 0, comment)
        before = [
            token
            for token in spans
            if token.end_mark.index <= comment and token.end_mark.line == line
        ]
        return max(before, key=lambda token: token.end_mark.index, default=None)

    for comment in comments:
        if isinstance(
            token_before(comment),
            (yaml.ValueToken, yaml.BlockEntryToken, yaml.KeyToken),
        ):
            return "a comment after a key or dash whose value starts on a later line"

    depth = 0
    imports: tuple[int, int] | None = None
    imports_start: int | None = None
    for position, token in enumerate(tokens):
        if isinstance(
            token,
            (
                yaml.BlockMappingStartToken,
                yaml.BlockSequenceStartToken,
                yaml.FlowMappingStartToken,
                yaml.FlowSequenceStartToken,
            ),
        ):
            depth += 1
        elif isinstance(
            token,
            (yaml.BlockEndToken, yaml.FlowMappingEndToken, yaml.FlowSequenceEndToken),
        ):
            depth -= 1
            if imports_start is not None and imports is None and depth < 1:
                imports = (imports_start, token.start_mark.index)
        elif isinstance(token, yaml.KeyToken) and depth == 1:
            if imports_start is not None and imports is None:
                imports = (imports_start, token.start_mark.index)
            following = tokens[position + 1] if position + 1 < len(tokens) else None
            if (
                imports_start is None
                and isinstance(following, yaml.ScalarToken)
                and following.value == "imports"
            ):
                imports_start = token.start_mark.index
    if imports_start is not None and imports is None:
        imports = (imports_start, len(text))
    if imports is None:
        return None
    lower, upper = imports
    for token in spans:
        if (
            lower <= token.start_mark.index < upper
            and isinstance(token, yaml.ScalarToken)
            and token.start_mark.line != token.end_mark.line
        ):
            return "an imports entry written over more than one line"
    for comment in comments:
        if not lower <= comment < upper:
            continue
        if token_before(comment) is not None:
            return "a comment after an imports entry"
        if any(comment < token.start_mark.index < upper for token in spans):
            return "a comment line above an imports entry"
    return None


def _same_yaml_value(left: object, right: object) -> bool:
    """Equality that also requires equal types and signs of zero.

    ``1``, ``1.0`` and ``True`` differ, and so do ``0.0`` and ``-0.0``, in
    values and in mapping keys.
    """

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        assert isinstance(right, dict)
        if len(left) != len(right):
            return False
        typed_right = {_typed_key(key): value for key, value in right.items()}
        if len(typed_right) != len(right):
            return False
        for key, value in left.items():
            typed_key = _typed_key(key)
            if typed_key not in typed_right or not _same_yaml_value(
                value, typed_right[typed_key]
            ):
                return False
        return True
    if isinstance(left, list):
        assert isinstance(right, list)
        return len(left) == len(right) and all(
            _same_yaml_value(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float):
        assert isinstance(right, float)
        if math.isnan(left) or math.isnan(right):
            return False
        return left == right and math.copysign(1.0, left) == math.copysign(1.0, right)
    return left == right


def _typed_key(key: object) -> tuple[object, ...]:
    """A mapping key with its type, and for a float its sign (``-0.0`` differs)."""

    if type(key) is float:
        return (float, key, math.copysign(1.0, key))
    return (type(key), key)


def _item_identity(item: object) -> tuple[str, str] | None:
    """The key the overlay merges a list item by, or None."""

    if isinstance(item, dict):
        name = item.get("name")
        if type(name) is str:
            return ("name", name)
        output = item.get("output")
        if type(output) is str and "name" not in item:
            return ("output", output)
        return None
    if type(item) is str:
        return ("str", item)
    return None


# Keys up to this many UTF-8 bytes are written as plain or single-quoted
# one-line keys. Single quoting at most doubles the text, which stays under
# the 1024-character limit PyYAML and libyaml set on such keys.
_SIMPLE_KEY_LIMIT = 256


class _OverlayTextDumper(Yaml12SafeDumper):
    """Yaml12SafeDumper that writes multi-line strings as literal blocks.

    PyYAML falls back to a quoted style whenever a literal block cannot carry
    the string exactly (trailing spaces, special characters, flow context).
    Long keys, which PyYAML writes as explicit ``? key`` entries (it counts a
    string key's implicit ``!!str`` tag toward a 128-character limit, so from
    123 characters), stay on one ``key: value`` line up to
    :data:`_SIMPLE_KEY_LIMIT` bytes, as RuleSpec test inputs write their long
    qualified names.
    """

    def check_simple_key(self) -> bool:
        if super().check_simple_key():
            return True
        event, analysis = self.event, self.analysis
        if (
            not isinstance(event, yaml.ScalarEvent)
            or event.anchor is not None
            or analysis is None
            or analysis.empty
            or analysis.multiline
            or len(analysis.scalar.encode("utf-8")) > _SIMPLE_KEY_LIMIT
        ):
            return False
        # The key must come out plain or single-quoted (see PyYAML's
        # choose_scalar_style), never double-quoted with escapes.
        plain = (
            not event.style
            and event.implicit[0]
            and not self.flow_level
            and analysis.allow_block_plain
        )
        single = event.style in (None, "", "'") and analysis.allow_single_quoted
        return bool(plain or single)


def _represent_overlay_string(dumper: yaml.SafeDumper, value: str) -> yaml.Node:
    if "\n" in value and not any(ch in value for ch in "\x85\u2028\u2029"):
        return dumper.represent_scalar(_STR, value, style="|")
    return represent_yaml12_string(dumper, value)


_OverlayTextDumper.add_representer(str, _represent_overlay_string)


def _shift_lines(
    lines: list[str],
    delta: int,
    *,
    is_comment: Callable[[int], bool] = lambda index: False,
) -> list[str] | None:
    """Move every line ``delta`` columns, or None if content would be cut."""

    if delta == 0:
        return list(lines)
    shifted: list[str] = []
    for index, line in enumerate(lines):
        if delta > 0:
            shifted.append(" " * delta + line if line else line)
            continue
        prefix = " " * -delta
        if line.startswith(prefix):
            shifted.append(line[-delta:])
        elif not line.strip():
            # Blank lines carry no indentation a YAML reader uses here.
            shifted.append("")
        elif is_comment(index):
            shifted.append(line.lstrip())
        else:
            return None
    return shifted


def _dump_lines(value: object, column: int) -> list[str]:
    text = yaml.dump(
        value, Dumper=_OverlayTextDumper, sort_keys=False, allow_unicode=True
    )
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    # PyYAML ends a document whose last string keeps its trailing line breaks
    # (`|+`) with `...`. The part is spliced into a longer text, where that
    # marker would end the document early. Every dumped part is a mapping or
    # sequence, so its content is indented and a bare `...` is the marker.
    if lines and lines[-1] == "...":
        lines.pop()
    shifted = _shift_lines(lines, column)
    assert shifted is not None  # A non-negative shift never cuts content.
    return shifted


class _Unmappable(Exception):
    """The model's text cannot be mapped onto lines with confidence."""


@dataclass
class _Entry:
    """One mapping key or sequence item and the lines it owns."""

    lead: int  # first of the comment lines directly above ``start``
    start: int  # the key's line, or the item's dash line
    last: int  # last line holding the entry's content
    end: int  # exclusive end of the entry's lines
    column: int  # key column, or dash column
    key: object
    node: yaml.Node  # mapping value node, or the item node
    value: object


class _TextDocument:
    """A YAML text with the line spans of its composed nodes."""

    def __init__(self, text: str) -> None:
        if any(character in text for character, _ in _UNSAFE_CHARACTERS):
            raise _Unmappable("text contains characters that shift line numbers")
        self.text = text
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        self.lines = lines
        self.body_start = 0
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.DocumentStartEvent):
                if event.explicit:
                    mark = event.start_mark
                    rest = (
                        lines[mark.line][3:].strip() if mark.line < len(lines) else ""
                    )
                    if (
                        mark.column != 0
                        or not lines[mark.line].startswith("---")
                        or (rest and not rest.startswith("#"))
                    ):
                        raise _Unmappable("content shares the document start line")
                    self.body_start = mark.line + 1
                break
        self.root = yaml.compose(text, Loader=yaml.SafeLoader)
        self._constructor = SafeConstructor()
        self._scalar_lines: set[int] = set()
        self._last_lines: dict[int, int] = {}
        if self.root is not None:
            self._index(self.root)

    def value_of(self, node: yaml.Node) -> object:
        return self._constructor.construct_object(node, deep=True)

    def _inclusive_end(self, mark: yaml.Mark) -> int:
        if mark.line >= len(self.lines):
            return len(self.lines) - 1
        if mark.column == 0 or not self.lines[mark.line][: mark.column].strip():
            return mark.line - 1
        return mark.line

    def _index(self, root: yaml.Node) -> None:
        """Record scalar-covered lines and each node's last content line."""

        order: list[yaml.Node] = []
        stack = [root]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            order.append(node)
            if isinstance(node, yaml.SequenceNode):
                stack.extend(node.value)
            elif isinstance(node, yaml.MappingNode):
                for key_node, value_node in node.value:
                    stack.append(key_node)
                    stack.append(value_node)
        for node in reversed(order):
            last = -1
            if isinstance(node, yaml.ScalarNode):
                if node.start_mark.index != node.end_mark.index:
                    last = self._inclusive_end(node.end_mark)
                    self._scalar_lines.update(range(node.start_mark.line, last + 1))
            else:
                children = (
                    node.value
                    if isinstance(node, yaml.SequenceNode)
                    else [child for pair in node.value for child in pair]
                )
                for child in children:
                    last = max(last, self._last_lines.get(id(child), -1))
                if node.flow_style:
                    last = max(last, self._inclusive_end(node.end_mark))
            self._last_lines[id(node)] = last

    def last_line(self, node: yaml.Node) -> int:
        return self._last_lines[id(node)]

    def is_comment(self, index: int) -> bool:
        return (
            self.lines[index].lstrip().startswith("#")
            and index not in self._scalar_lines
        )

    def is_trivia(self, index: int) -> bool:
        return not self.lines[index].strip() or self.is_comment(index)

    def _entries(
        self, starts: list[tuple[int, int, object, yaml.Node]], region: tuple[int, int]
    ) -> list[_Entry]:
        lower, upper = region
        entries: list[_Entry] = []
        previous_last = lower - 1
        for start, column, key, node in starts:
            last = max(start, self.last_line(node))
            if start <= previous_last or last >= upper:
                raise _Unmappable("entry lines overlap")
            if not all(
                self.is_trivia(index) for index in range(previous_last + 1, start)
            ):
                raise _Unmappable("unexpected content between entries")
            lead = start
            while lead - 1 > previous_last and self.is_comment(lead - 1):
                lead -= 1
            entries.append(_Entry(lead, start, last, last + 1, column, key, node, None))
            previous_last = last
        if not all(self.is_trivia(index) for index in range(previous_last + 1, upper)):
            raise _Unmappable("unexpected content after the last entry")
        for entry, following in zip(entries, entries[1:]):
            entry.end = following.lead
        return entries

    def mapping_entries(
        self, node: yaml.Node, region: tuple[int, int]
    ) -> list[_Entry] | None:
        """Entries of a block mapping whose keys each begin their own line."""

        if not isinstance(node, yaml.MappingNode) or node.flow_style or not node.value:
            return None
        column = node.value[0][0].start_mark.column
        starts: list[tuple[int, int, object, yaml.Node]] = []
        for key_node, value_node in node.value:
            mark = key_node.start_mark
            if mark.column != column or self.lines[mark.line][:column].strip():
                return None
            last_key_line = self.last_line(key_node)
            if last_key_line != mark.line:
                return None
            starts.append((mark.line, column, self.value_of(key_node), value_node))
        try:
            entries = self._entries(starts, region)
        except _Unmappable:
            return None
        for entry in entries:
            entry.value = self.value_of(entry.node)
        return entries

    def sequence_entries(
        self, node: yaml.Node, region: tuple[int, int]
    ) -> list[_Entry] | None:
        """Entries of a block sequence whose items each begin on a dash line."""

        if not isinstance(node, yaml.SequenceNode) or node.flow_style or not node.value:
            return None
        column = node.start_mark.column
        starts: list[tuple[int, int, object, yaml.Node]] = []
        for item in node.value:
            mark = item.start_mark
            if mark.index == item.end_mark.index:
                return None
            line = self.lines[mark.line]
            if (
                len(line) <= column
                or line[column] != "-"
                or line[:column].strip()
                or mark.column <= column + 1
                or line[column + 1 : mark.column].strip()
            ):
                return None
            starts.append((mark.line, column, None, item))
        try:
            entries = self._entries(starts, region)
        except _Unmappable:
            return None
        for entry in entries:
            entry.value = self.value_of(entry.node)
        return entries


def _is_empty_flow_sequence_on(doc: _TextDocument, node: yaml.Node, line: int) -> bool:
    return (
        isinstance(node, yaml.SequenceNode)
        and bool(node.flow_style)
        and not node.value
        and node.start_mark.line == line
        and node.end_mark.line == line
    )


def _without_dash(doc: _TextDocument, line: int, column: int) -> _TextDocument:
    """``doc`` read with the list item dash at ``line``, ``column`` as a space.

    Only that line's text changes, by one character in place, so every node
    mark keeps its line and column.
    """

    text = doc.lines[line]
    if text[column : column + 1] != "-":
        raise _Unmappable("no list item dash where the item starts")
    view = copy.copy(doc)
    view.lines = list(doc.lines)
    view.lines[line] = text[:column] + " " + text[column + 1 :]
    return view


class _Renderer:
    """Builds the merged text from the model's and the preserved texts."""

    def __init__(
        self, model: _TextDocument | None, preserved: _TextDocument | None
    ) -> None:
        self.model = model
        self.preserved = preserved
        # Whether the model wrote any comment: then it chose which notes to
        # keep, and a restored mapping key does not bring back the preserved
        # comment lines above it.
        self.model_has_comment = model is not None and _text_has_comment(model.text)
        self._model_lines = (
            [line.strip() for line in model.lines] if model is not None else []
        )
        # Comment blocks this render has already written above restored items.
        self._emitted_leads: list[list[str]] = []

    # Restored comment blocks ----------------------------------------------

    def _lead_block(self, entry: _Entry) -> list[str]:
        """The comment lines directly above a preserved entry, stripped."""

        assert self.preserved is not None
        return [line.strip() for line in self.preserved.lines[entry.lead : entry.start]]

    def _holds_block(self, block: list[str]) -> bool:
        """Whether the model's text or this render already holds ``block``."""

        if block in self._emitted_leads:
            return True
        size = len(block)
        return any(
            self._model_lines[index : index + size] == block
            for index in range(len(self._model_lines) - size + 1)
        )

    def _preserved_lead(self, entry: _Entry, column: int) -> list[str] | None:
        """The comment lines above a preserved entry, moved to ``column``."""

        assert self.preserved is not None
        standalone = _shift_lines(
            self.preserved.lines[entry.lead : entry.start],
            -entry.column,
            is_comment=lambda index: True,
        )
        return None if standalone is None else _shift_lines(standalone, column)

    # Preserved text -------------------------------------------------------

    def _preserved_mapping(
        self, located: tuple[yaml.Node, tuple[int, int]] | None
    ) -> dict[tuple[type, object], _Entry]:
        if self.preserved is None or located is None:
            return {}
        entries = self.preserved.mapping_entries(*located)
        if entries is None:
            return {}
        by_key: dict[tuple[type, object], _Entry] = {}
        for entry in entries:
            by_key.setdefault(_typed_key(entry.key), entry)
        return by_key

    def _preserved_items(
        self, located: tuple[yaml.Node, tuple[int, int]] | None
    ) -> tuple[dict[tuple[str, str], _Entry], _Entry | None]:
        """The preserved list's items by identity, and its first item."""

        if self.preserved is None or located is None:
            return {}, None
        entries = self.preserved.sequence_entries(*located)
        if entries is None:
            return {}, None
        by_identity: dict[tuple[str, str], _Entry] = {}
        for entry in entries:
            identity = _item_identity(entry.value)
            if identity is not None:
                by_identity.setdefault(identity, entry)
        return by_identity, entries[0]

    def _preserved_child(
        self, entry: _Entry | None
    ) -> tuple[yaml.Node, tuple[int, int]] | None:
        if entry is None or entry.node.start_mark.line <= entry.start:
            return None
        return (entry.node, (entry.start + 1, entry.last + 1))

    def _preserved_slice(
        self, entry: _Entry, column: int, *, with_lead: bool = True
    ) -> list[str] | None:
        """The preserved entry's own lines moved to ``column``, or None.

        ``with_lead`` includes the comment lines directly above the entry.
        """

        assert self.preserved is not None
        preserved = self.preserved
        first = entry.lead if with_lead else entry.start
        lines = preserved.lines[first : entry.last + 1]
        standalone = _shift_lines(
            lines,
            -entry.column,
            is_comment=lambda index: preserved.is_comment(first + index),
        )
        if standalone is None:
            return None
        if yaml12_text_reuse_issue("\n".join(standalone) + "\n") is not None:
            return None
        return _shift_lines(standalone, column)

    # Model text -----------------------------------------------------------

    def container(
        self,
        node: yaml.Node,
        region: tuple[int, int],
        target: object,
        value: object,
        preserved: tuple[yaml.Node, tuple[int, int]] | None,
    ) -> list[str] | None:
        assert self.model is not None
        if _same_yaml_value(target, value):
            return self.model.lines[region[0] : region[1]]
        if not target:
            # An empty mapping or list has no block form; the caller writes
            # `key: {}` or `key: []` instead.
            return None
        if isinstance(target, dict) and isinstance(value, dict):
            return self.mapping(node, region, target, preserved)
        if isinstance(target, list) and isinstance(value, list):
            return self.sequence(node, region, target, preserved)
        return None

    def mapping(
        self,
        node: yaml.Node,
        region: tuple[int, int],
        target: dict,
        preserved: tuple[yaml.Node, tuple[int, int]] | None,
    ) -> list[str] | None:
        assert self.model is not None
        lines = self.model.lines
        entries = self.model.mapping_entries(node, region)
        if entries is None:
            return None
        by_key: dict[tuple[type, object], _Entry] = {}
        for entry in entries:
            if _typed_key(entry.key) in by_key:
                return None
            by_key[_typed_key(entry.key)] = entry
        preserved_entries = self._preserved_mapping(preserved)
        targets = {_typed_key(key): (key, value) for key, value in target.items()}
        column = entries[0].column
        out = lines[region[0] : entries[0].lead]
        # Keys keep the model's order (the overlay only reassigns, pops or
        # appends keys); keys the overlay added follow the model's last key.
        for entry in entries:
            if _typed_key(entry.key) not in targets:
                # The overlay dropped this key (an emptied list). Its lines go
                # with the comment lines directly above them, which describe
                # it; the blank lines and comments set apart below it stay.
                out.extend(lines[entry.last + 1 : entry.end])
                continue
            key, target_value = targets[_typed_key(entry.key)]
            if _same_yaml_value(target_value, entry.value):
                out.extend(lines[entry.lead : entry.end])
            else:
                out.extend(
                    self.changed_entry(
                        entry,
                        key,
                        target_value,
                        preserved_entries.get(_typed_key(key)),
                    )
                )
        for typed_key, (key, target_value) in targets.items():
            if typed_key not in by_key:
                out.extend(
                    self.new_entry(
                        key,
                        target_value,
                        column,
                        preserved_entries.get(typed_key),
                    )
                )
        out.extend(lines[entries[-1].last + 1 : region[1]])
        return out

    def changed_entry(
        self,
        entry: _Entry,
        key: object,
        target_value: object,
        preserved_entry: _Entry | None,
    ) -> list[str]:
        assert self.model is not None
        lines = self.model.lines
        tail = lines[entry.last + 1 : entry.end]
        preserved_child = self._preserved_child(preserved_entry)
        if entry.node.start_mark.line > entry.start:
            # The value begins below its key, so the key line holds only the
            # key and perhaps a comment; keep that line and rebuild the value.
            rendered = self.container(
                entry.node,
                (entry.start + 1, entry.last + 1),
                target_value,
                entry.value,
                preserved_child,
            )
            if rendered is not None:
                return lines[entry.lead : entry.start + 1] + rendered + tail
        elif (
            isinstance(target_value, list)
            and target_value
            and _is_empty_flow_sequence_on(self.model, entry.node, entry.start)
        ):
            key_line = lines[entry.start]
            head = key_line[: entry.node.start_mark.column].rstrip()
            rest = key_line[entry.node.end_mark.column :]
            if not rest.strip() or rest.lstrip().startswith("#"):
                items = self.items(
                    None,
                    target_value,
                    entry.column + self._preserved_offset(preserved_entry),
                    preserved_child,
                )
                if items is not None:
                    return (
                        lines[entry.lead : entry.start] + [head + rest] + items + tail
                    )
        dumped = _dump_lines({key: target_value}, entry.column)
        comment = self._value_line_comment(entry)
        if comment is not None and len(dumped) == 1:
            # A one-line value written anew keeps the comment after it.
            dumped = [dumped[0] + comment]
        return lines[entry.lead : entry.start] + dumped + tail

    def _value_line_comment(self, entry: _Entry) -> str | None:
        """The comment after a value that sits wholly on its key's line.

        Returned with the whitespace before it, or None when there is none.
        """

        assert self.model is not None
        node = entry.node
        if entry.last != entry.start or node.end_mark.line != entry.start:
            return None
        rest = self.model.lines[entry.start][node.end_mark.column :]
        if rest[:1] == " " and rest.lstrip().startswith("#"):
            return rest
        return None

    def new_entry(
        self,
        key: object,
        target_value: object,
        column: int,
        preserved_entry: _Entry | None,
    ) -> list[str]:
        if preserved_entry is not None and _same_yaml_value(
            target_value, preserved_entry.value
        ):
            moved = self._preserved_slice(
                preserved_entry, column, with_lead=not self.model_has_comment
            )
            # A model that writes comments has chosen its notes, so a key it
            # left out does not come back as the preserved candidate's text
            # when that text holds a comment. A list is then restored item by
            # item: the comment after the key and the note heading the first
            # item stay out, and each later item keeps its own note. Any other
            # value is written anew.
            if moved is not None and not (
                self.model_has_comment and _text_has_comment("\n".join(moved) + "\n")
            ):
                return moved
        if isinstance(target_value, list) and target_value:
            key_lines = _dump_lines({key: 0}, column)
            if len(key_lines) == 1 and key_lines[0].endswith(": 0"):
                items = self.items(
                    None,
                    target_value,
                    column + self._preserved_offset(preserved_entry),
                    self._preserved_child(preserved_entry),
                )
                if items is not None:
                    return [key_lines[0][: -len(" 0")]] + items
        return _dump_lines({key: target_value}, column)

    def _preserved_offset(self, preserved_entry: _Entry | None) -> int:
        """Dash indentation under a key: the preserved text's, else two."""

        if (
            preserved_entry is not None
            and isinstance(preserved_entry.node, yaml.SequenceNode)
            and not preserved_entry.node.flow_style
        ):
            offset = preserved_entry.node.start_mark.column - preserved_entry.column
            if offset >= 0:
                return offset
        return 2

    def sequence(
        self,
        node: yaml.Node,
        region: tuple[int, int],
        target: list,
        preserved: tuple[yaml.Node, tuple[int, int]] | None,
    ) -> list[str] | None:
        assert self.model is not None
        entries = self.model.sequence_entries(node, region)
        if entries is None:
            return None
        model_items: dict[tuple[str, str], _Entry] = {}
        for entry in entries:
            identity = _item_identity(entry.value)
            if identity is None or identity in model_items:
                return None
            model_items[identity] = entry
        items = self.items(model_items, target, entries[0].column, preserved)
        if items is None:
            return None
        lines = self.model.lines
        return (
            lines[region[0] : entries[0].lead]
            + items
            + lines[entries[-1].last + 1 : region[1]]
        )

    def items(
        self,
        model_items: dict[tuple[str, str], _Entry] | None,
        target: list,
        column: int,
        preserved: tuple[yaml.Node, tuple[int, int]] | None,
    ) -> list[str] | None:
        preserved_items, head = self._preserved_items(preserved)
        header: list[str] = []
        out: list[str] = []
        seen: set[tuple[str, str]] = set()
        for item in target:
            identity = _item_identity(item)
            if identity is None or identity in seen:
                return None
            seen.add(identity)
            entry = (model_items or {}).get(identity)
            if entry is not None:
                assert self.model is not None
                if _same_yaml_value(item, entry.value):
                    out.extend(self.model.lines[entry.lead : entry.end])
                else:
                    out.extend(
                        self._changed_item(
                            entry, item, column, preserved_items.get(identity)
                        )
                    )
                continue
            kept = preserved_items.get(identity)
            if kept is not None and _same_yaml_value(item, kept.value):
                moved = self._restored_item(kept, column, heads_list=kept is head)
                if moved is not None:
                    lead, lines = moved
                    header.extend(lead)
                    out.extend(lines)
                    continue
            out.extend(_dump_lines([item], column))
        return header + out

    def _changed_item(
        self, entry: _Entry, item: object, column: int, kept: _Entry | None
    ) -> list[str]:
        """A model list item the target changes, keeping what it can of its text.

        The comment and blank lines around the item stay (above the first item
        they are often the file's header). The item itself is rebuilt key by
        key when it is a mapping, so only changed values are written anew;
        otherwise it is dumped whole.
        """

        assert self.model is not None
        lines = self.model.lines
        rebuilt = self._rebuilt_item(entry, item, kept)
        if rebuilt is None:
            rebuilt = _dump_lines([item], column)
        return (
            lines[entry.lead : entry.start]
            + rebuilt
            + lines[entry.last + 1 : entry.end]
        )

    def _rebuilt_item(
        self, entry: _Entry, item: object, kept: _Entry | None
    ) -> list[str] | None:
        """A mapping item rebuilt under its dash line as ``mapping`` rebuilds
        any block mapping, or None when its text does not map onto lines.

        The item's first key shares the dash line. Read with that dash as a
        space, the item is an ordinary block mapping whose keys all begin
        their own lines; the dash goes back on the first line afterwards. A
        preserved item of the same identity, read the same way, supplies the
        text of keys the target adds back.
        """

        assert self.model is not None
        node = entry.node
        if (
            not isinstance(item, dict)
            or not isinstance(node, yaml.MappingNode)
            or node.flow_style
            or not node.value
            or node.start_mark.line != entry.start
        ):
            return None
        key_column = node.start_mark.column
        try:
            model = _without_dash(self.model, entry.start, entry.column)
        except _Unmappable:
            return None
        preserved = self.preserved
        located: tuple[yaml.Node, tuple[int, int]] | None = None
        if (
            preserved is not None
            and kept is not None
            and isinstance(kept.node, yaml.MappingNode)
            and not kept.node.flow_style
            and kept.node.start_mark.line == kept.start
        ):
            try:
                preserved = _without_dash(preserved, kept.start, kept.column)
                located = (kept.node, (kept.start, kept.last + 1))
            except _Unmappable:
                preserved = self.preserved
        saved = (self.model, self.preserved)
        self.model, self.preserved = model, preserved
        try:
            rendered = self.mapping(node, (entry.start, entry.last + 1), item, located)
        finally:
            self.model, self.preserved = saved
        if not rendered:
            return None
        first = rendered[0]
        # The first line must hold a key of the item's mapping at its column,
        # where the dash line's content began.
        if (
            len(first) <= key_column
            or first[:key_column].strip()
            or first[key_column] in " #"
        ):
            return None
        dash = entry.column
        return [first[:dash] + "-" + first[dash + 1 :]] + rendered[1:]

    def _restored_item(
        self, kept: _Entry, column: int, *, heads_list: bool
    ) -> tuple[list[str], list[str]] | None:
        """A restored item's text and the lines it puts at the list's top.

        The comment lines directly above a preserved item come with it unless
        the model's text or this render already holds that block. Above the
        first preserved item they often head the whole list (a file header,
        or a note on every item), so they come only to a model that wrote no
        comment, and go back at the top of the list rather than above the
        restored item, which the overlay appends at the end.
        """

        block = self._lead_block(kept)
        keep_lead = bool(block) and not self._holds_block(block)
        if heads_list and self.model_has_comment:
            keep_lead = False
        lines = self._preserved_slice(
            kept, column, with_lead=keep_lead and not heads_list
        )
        if lines is None:
            return None
        lead: list[str] = []
        if keep_lead and heads_list:
            moved_lead = self._preserved_lead(kept, column)
            if moved_lead is None:
                return None
            lead = moved_lead
        if keep_lead:
            self._emitted_leads.append(block)
        return lead, lines

    # Documents ------------------------------------------------------------

    def document(self, target: object) -> list[str] | None:
        preserved_root = None
        if self.preserved is not None and self.preserved.root is not None:
            preserved_root = (
                self.preserved.root,
                (self.preserved.body_start, len(self.preserved.lines)),
            )
        model = self.model
        if model is None or model.root is None:
            # Nothing of the model's to keep but comment lines, if any.
            head = model.lines if model is not None else []
            if isinstance(target, list) and target:
                items = self.items(None, target, 0, preserved_root)
                return None if items is None else head + items
            if isinstance(target, dict) and target:
                preserved_entries = self._preserved_mapping(preserved_root)
                out = list(head)
                for key, target_value in target.items():
                    out.extend(
                        self.new_entry(
                            key,
                            target_value,
                            0,
                            preserved_entries.get(_typed_key(key)),
                        )
                    )
                return out
            return None
        root = model.root
        start = model.body_start
        region = (start, len(model.lines))
        if (
            isinstance(target, list)
            and target
            and isinstance(root, yaml.SequenceNode)
            and _is_empty_flow_sequence_on(model, root, root.start_mark.line)
        ):
            line = root.start_mark.line
            if model.lines[line].strip() != "[]":
                return None
            items = self.items(None, target, 0, preserved_root)
            if items is None:
                return None
            return model.lines[:line] + items + model.lines[line + 1 :]
        rendered = self.container(
            root, region, target, model.value_of(root), preserved_root
        )
        if rendered is None:
            return None
        return model.lines[:start] + rendered


def render_repair_overlay_yaml_with_reason(
    value: object,
    *,
    generated_text: str | None,
    preserved_text: str | None,
) -> tuple[str, str | None]:
    """Return the overlay's text for ``value`` and why it fell back, if it did.

    ``generated_text`` is what the model wrote for this file (None when it
    wrote no file); ``preserved_text`` is the preserved candidate's text for
    the same file, used only for the text of restored items.
    """

    fallback = safe_dump_yaml(value, sort_keys=False, allow_unicode=True)
    try:
        model: _TextDocument | None = None
        if generated_text is not None:
            issue = yaml12_text_reuse_issue(generated_text)
            if issue is not None:
                return fallback, f"generated text: {issue}"
            model = _TextDocument(generated_text)
            if model.root is not None and _same_yaml_value(
                model.value_of(model.root), value
            ):
                text = generated_text
            else:
                text = None
        else:
            text = None
        if text is None:
            preserved: _TextDocument | None = None
            if (
                preserved_text is not None
                and yaml12_text_reuse_issue(preserved_text) is None
            ):
                try:
                    preserved = _TextDocument(preserved_text)
                except (_Unmappable, yaml.YAMLError):
                    preserved = None
            lines = _Renderer(model, preserved).document(value)
            if lines is None:
                return fallback, "generated text does not map onto lines"
            text = "\n".join(lines) + "\n"
        loaded = yaml.safe_load(text)
    except Exception as exc:
        # Fail closed: any failure here keeps the overlay's previous output.
        return fallback, f"text overlay failed ({type(exc).__name__})"
    if not _same_yaml_value(loaded, value):
        return fallback, "overlay text does not load to the merged value"
    issue = yaml12_text_reuse_issue(text) or line_reader_text_issue(text)
    if issue is not None:
        return fallback, f"overlay text: {issue}"
    return text, None


def render_repair_overlay_yaml(
    value: object,
    *,
    generated_text: str | None,
    preserved_text: str | None,
) -> str:
    """Return text that loads to ``value`` and keeps the model's YAML text."""

    return render_repair_overlay_yaml_with_reason(
        value, generated_text=generated_text, preserved_text=preserved_text
    )[0]
