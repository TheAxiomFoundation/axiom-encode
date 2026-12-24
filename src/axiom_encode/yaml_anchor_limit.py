"""Refuse a generated draft whose YAML anchors stand for too much text.

An alias repeats a value without its text. When anchors hold aliases of other
anchors, each level multiplies the one before: nine short lines can stand for
billions of values. PyYAML loads such a file at once, because it shares the
values. A step that copies, compares or writes them does not end, or takes all
memory. So staging measures a draft before any step loads it.
"""

from __future__ import annotations

import yaml

#: The most text one draft may stand for, in UTF-8 bytes. The merge guard reads
#: no larger file either (``content_merge_guard.MAX_BLOB_BYTES``).
MAX_WRITTEN_OUT_BYTES = 10 * 1024 * 1024

#: What each value adds to its own text: its indentation, marks and line break.
_BYTES_PER_VALUE = 4


class OversizedDraftError(Exception):
    """A draft that no step may load. Not a ``ValueError``: staging catches those."""


def written_out_size(text: str) -> int:
    """The size of ``text`` with each alias written out, about and capped.

    The result never passes ``MAX_WRITTEN_OUT_BYTES + 1``, which an alias inside
    its own anchor gives too. A file is measured up to its first syntax error.
    The parser's events need no recursion, so depth does not matter.
    """

    cap = MAX_WRITTEN_OUT_BYTES + 1
    anchors: dict[str, int] = {}
    # The anchor and the size so far of each open list or mapping.
    open_values: list[tuple[str | None, int]] = [(None, 0)]
    try:
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.CollectionStartEvent):
                if event.anchor:
                    anchors[event.anchor] = cap
                open_values.append((event.anchor, _BYTES_PER_VALUE))
                continue
            if isinstance(event, yaml.AliasEvent):
                anchor, size = None, anchors.get(event.anchor, 0)
            elif isinstance(event, yaml.ScalarEvent):
                anchor = event.anchor
                size = len(event.value.encode("utf-8", "replace")) + _BYTES_PER_VALUE
            elif isinstance(event, yaml.CollectionEndEvent):
                anchor, size = open_values.pop()
            else:
                continue
            if anchor:
                anchors[anchor] = size
            outer, before = open_values[-1]
            open_values[-1] = (outer, min(cap, before + size))
    except (yaml.YAMLError, ValueError):
        pass
    return min(cap, sum(size for _anchor, size in open_values))


def check_written_out_size(text: str | None, name: str) -> None:
    """Raise ``OversizedDraftError`` for a draft whose anchors stand for too much."""

    if not text or "&" not in text or "*" not in text:
        # Without an alias a file stands for its own text only.
        return
    if written_out_size(text) > MAX_WRITTEN_OUT_BYTES:
        raise OversizedDraftError(
            f"{name}: the YAML anchors of this draft stand for more than "
            f"{MAX_WRITTEN_OUT_BYTES // 1024**2} MiB of text. Write each value out "
            "where it is used, without an alias inside another anchor."
        )
