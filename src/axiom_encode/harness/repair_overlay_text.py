"""Add the model's top-level YAML comments back to a dump of its value.

The repair overlay, the companion-test normalizers and the ``encode --apply``
stamp load the model's YAML and write the value back with ``safe_dump_yaml``,
which keeps no comments, so each of them erased every comment the model wrote.
:func:`keep_yaml_comments` takes that dump and the text the model wrote and
returns the dump with the model's top-level comments added back: the notes a
module keeps between its top-level keys, and a companion test file's notes
between its cases. Every line of the dump stays as it is, and each comment is
a line of its own at column 0 directly above a line where the dump starts a
top-level entry, so a reader that skips comment lines reads exactly the dump,
a reader that ends a block at the next unindented line ends it where the dump
does, and the result loads to the same value and composes to the same nodes.

Which comments, and where:

- A comment line belongs to the entry that starts on the next line holding
  YAML content; a comment after content on the same line belongs to the entry
  that line starts or continues. A comment after the last entry stays at the
  end of the file.
- A comment that belongs to a top-level entry goes directly above the line
  where the dump starts that entry. A top-level entry is a key of the root
  mapping, found by its key, or an item of the root list, found by its
  ``name`` when it is a mapping whose ``name`` is a string no other item has,
  and otherwise by its position when the dump has as many items as the
  model's text.
- Any other comment is left out: one inside an entry (above a rule, after a
  value), one whose entry the dump does not hold (a removed entry loses its
  notes; an entry the overlay restores comes back as the dump writes it).

The dump comes back unchanged, with a reason, when the model's text does not
compose as one YAML document, holds a character PyYAML reads as a line break
other than LF, or a comment holds a control character, a byte order mark or a
lone surrogate.
"""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict

import yaml

_STR = "tag:yaml.org,2002:str"

# PyYAML ends a line at CR, NEL, LS and PS as well as at LF, so its line
# numbers match the text's LF-separated lines only when none of them occurs.
_OTHER_LINE_BREAKS = ("\r", "\x85", "\u2028", "\u2029")
# A comment keeps tabs and printable text; anything else a YAML reader could
# treat as a break or reject is refused.
_COMMENT_REFUSED = re.compile(
    "[\x00-\x08\x0a-\x1f\x7f-\x9f\u2028\u2029\ufeff\ud800-\udfff]"
)

_Path = tuple[tuple[object, ...], ...]


class _CommentRecordingLoader(yaml.SafeLoader):
    """A safe loader that records where each comment starts.

    ``scan_to_next_token`` is PyYAML's own (6.0), plus one line that records
    the mark of each ``#`` it skips, so the comments are exactly those PyYAML
    skips between tokens. A comment after a block scalar indicator
    (``key: |  # note``) is skipped elsewhere and is not recorded.
    """

    def __init__(self, stream: str) -> None:
        super().__init__(stream)
        self.comment_marks: list[yaml.Mark] = []

    def scan_to_next_token(self) -> None:
        if self.index == 0 and self.peek() == "\ufeff":
            self.forward()
        found = False
        while not found:
            while self.peek() == " ":
                self.forward()
            if self.peek() == "#":
                self.comment_marks.append(self.get_mark())
                while self.peek() not in "\0\r\n\x85\u2028\u2029":
                    self.forward()
            if self.scan_line_break():
                if not self.flow_level:
                    self.allow_simple_key = True
            else:
                found = True


def _typed_key(key: object) -> tuple[object, ...]:
    """A mapping key with its type, and for a float its sign (``-0.0`` differs)."""

    if type(key) is float:
        return (float, key, math.copysign(1.0, key))
    return (type(key), key)


def _item_name(node: yaml.Node) -> str | None:
    if not isinstance(node, yaml.MappingNode):
        return None
    for key_node, value_node in node.value:
        if (
            isinstance(key_node, yaml.ScalarNode)
            and key_node.tag == _STR
            and key_node.value == "name"
        ):
            if isinstance(value_node, yaml.ScalarNode) and value_node.tag == _STR:
                return value_node.value
            return None
    return None


def _entries(
    loader: yaml.SafeLoader, root: yaml.Node
) -> list[tuple[_Path, yaml.Mark, bool]]:
    """Each entry's path, start mark, and whether it is a block list item."""

    entries: list[tuple[_Path, yaml.Mark, bool]] = []
    walked: set[int] = set()

    def walk(node: yaml.Node, path: _Path) -> None:
        if id(node) in walked:
            return
        walked.add(id(node))
        if isinstance(node, yaml.MappingNode):
            for key_node, value_node in node.value:
                if not isinstance(key_node, yaml.ScalarNode):
                    continue
                try:
                    key = _typed_key(loader.construct_object(key_node, deep=True))
                    hash(key)
                except (yaml.YAMLError, TypeError, ValueError):
                    continue
                entry_path = path + (("key", *key),)
                entries.append((entry_path, key_node.start_mark, False))
                walk(value_node, entry_path)
        elif isinstance(node, yaml.SequenceNode):
            names = [_item_name(item) for item in node.value]
            counts = Counter(name for name in names if name is not None)
            for index, item in enumerate(node.value):
                name = names[index]
                identity: tuple[object, ...] = (
                    ("name", name)
                    if name is not None and counts[name] == 1
                    else ("index", index, len(node.value))
                )
                entry_path = path + (identity,)
                entries.append((entry_path, item.start_mark, not node.flow_style))
                walk(item, entry_path)

    walk(root, ())
    return entries


def _compose(text: str) -> tuple[_CommentRecordingLoader, yaml.Node] | None:
    loader = _CommentRecordingLoader(text)
    try:
        root = loader.get_single_node()
    except (yaml.YAMLError, RecursionError, ValueError):
        loader.dispose()
        return None
    if root is None:
        loader.dispose()
        return None
    return loader, root


def _same_nodes(left: yaml.Node, right: yaml.Node) -> bool:
    """Same node kinds, tags, scalar text and styles, ignoring positions."""

    if type(left) is not type(right) or left.tag != right.tag:
        return False
    if isinstance(left, yaml.ScalarNode):
        return left.value == right.value and left.style == right.style
    if isinstance(left, yaml.SequenceNode):
        return len(left.value) == len(right.value) and all(
            _same_nodes(a, b) for a, b in zip(left.value, right.value)
        )
    assert isinstance(left, yaml.MappingNode)
    return len(left.value) == len(right.value) and all(
        _same_nodes(a_key, b_key) and _same_nodes(a_value, b_value)
        for (a_key, a_value), (b_key, b_value) in zip(left.value, right.value)
    )


def keep_yaml_comments_with_reason(
    dump_text: str, model_text: str | None
) -> tuple[str, str | None]:
    """Return ``dump_text`` with ``model_text``'s comments added back.

    The reason is None when every comment found a place (or there were none),
    ``"left out N comments"`` when some entries are not in the dump, and
    otherwise names why ``dump_text`` came back unchanged.
    """

    if not model_text or "#" not in model_text:
        return dump_text, None
    if any(character in model_text for character in _OTHER_LINE_BREAKS):
        return dump_text, "the model's text holds a line break other than LF"
    if any(character in dump_text for character in _OTHER_LINE_BREAKS):
        return dump_text, "the dump holds a line break other than LF"
    model = _compose(model_text)
    if model is None:
        return dump_text, "the model's text does not compose as one document"
    model_loader, model_root = model
    try:
        model_entries = _entries(model_loader, model_root)
        comment_marks = list(model_loader.comment_marks)
    finally:
        model_loader.dispose()
    dumped = _compose(dump_text)
    if dumped is None:
        return dump_text, "the dump does not compose as one document"
    dump_loader, dump_root = dumped
    try:
        dump_entries = _entries(dump_loader, dump_root)
    finally:
        dump_loader.dispose()
    if not comment_marks:
        return dump_text, None

    model_lines = model_text.split("\n")
    dump_lines = dump_text.split("\n")

    # The shallowest model entry that starts on each line.
    model_entry_at: dict[int, _Path] = {}
    for path, mark, _block_item in model_entries:
        current = model_entry_at.get(mark.line)
        if current is None or len(path) < len(current):
            model_entry_at[mark.line] = path
    entry_lines = sorted(model_entry_at)

    # The dump lines that start a top-level entry at column 0: a key of a
    # block root mapping, or the dash of an item of a block root list.
    dump_start: dict[_Path, int] = {}
    for path, mark, block_item in dump_entries:
        if len(path) != 1:
            continue
        line_text = dump_lines[mark.line]
        if mark.column == 0 or (block_item and line_text.startswith("- ")):
            dump_start.setdefault(path, mark.line)

    above: dict[int, list[str]] = defaultdict(list)
    footer: list[str] = []
    left_out = 0
    for mark in comment_marks:
        comment = model_lines[mark.line][mark.column :].rstrip(" \t")
        if _COMMENT_REFUSED.search(comment):
            return dump_text, "a comment holds a control character"
        before = model_lines[mark.line][: mark.column]
        position = bisect.bisect_right(entry_lines, mark.line)
        if before.strip():
            anchor_line = entry_lines[position - 1] if position else None
        else:
            anchor_line = entry_lines[position] if position < len(entry_lines) else None
        if anchor_line is None:
            footer.append(comment)
            continue
        target = dump_start.get(model_entry_at[anchor_line])
        if target is None:
            left_out += 1
            continue
        above[target].append(comment)

    body = dump_lines[:-1] if dump_lines and dump_lines[-1] == "" else dump_lines
    out: list[str] = []
    for index, line_text in enumerate(body):
        out.extend(above.get(index, ()))
        out.append(line_text)
    out.extend(footer)
    result = "\n".join(out) + ("\n" if len(body) != len(dump_lines) else "")

    check = _compose(result)
    if check is None:
        return dump_text, "the result does not compose as one document"
    check_loader, check_root = check
    check_loader.dispose()
    if not _same_nodes(check_root, dump_root):
        return dump_text, "the result composes differently from the dump"
    if [
        line for line in result.split("\n") if not line.lstrip(" ").startswith("#")
    ] != [line for line in dump_lines if not line.lstrip(" ").startswith("#")]:
        return dump_text, "the result changes a line of the dump"
    return result, (f"left out {left_out} comments" if left_out else None)


def keep_yaml_comments(dump_text: str, model_text: str | None) -> str:
    """:func:`keep_yaml_comments_with_reason` without the reason."""

    return keep_yaml_comments_with_reason(dump_text, model_text)[0]
