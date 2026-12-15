"""Identifier and path tokens of a RuleSpec formula, lexed like the engine.

Shared by the importer interface (``harness/importer_interface.py``) and the
replacement check (``replacement_check.py``). A regex that strips quoted
strings before comments reads an apostrophe in a comment as the start of a
string and loses the code after it; this lexer follows the pinned engine's
``formula.rs`` tokeniser instead.
"""

from __future__ import annotations

__all__ = ["formula_identifiers"]

_IDENT_START = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_")
_IDENT_PART = _IDENT_START | frozenset("0123456789")


def formula_identifiers(text: str) -> set[str]:
    """Identifier and path tokens of one formula, lexed like the engine.

    A port of the pinned engine's ``formula.rs`` tokeniser: a triple-quoted
    block is skipped, ``#`` outside a string starts a comment to the end of
    the line, a string literal ends at its own quote with backslash escapes,
    and ``IDENT(/IDENT)+`` is one path token (``foo/bar``), never split. An
    unterminated string does not parse in the engine; here its text is read
    as code.
    """

    names: set[str] = set()
    size = len(text)
    pos = 0
    while pos < size:
        if text.startswith('"""', pos):
            end = text.find('"""', pos + 3)
            pos = size if end < 0 else end + 3
            continue
        char = text[pos]
        if char == "#":
            end = text.find("\n", pos)
            pos = size if end < 0 else end
            continue
        if char in "\"'":
            index = pos + 1
            while index < size and text[index] != char:
                index += 2 if text[index] == "\\" else 1
            if index < size:
                pos = index + 1
            else:
                pos += 1  # unterminated: read the rest as code
            continue
        if char in _IDENT_START:
            end = pos + 1
            while end < size and text[end] in _IDENT_PART:
                end += 1
            while end + 1 < size and text[end] == "/" and text[end + 1] in _IDENT_START:
                end += 2
                while end < size and text[end] in _IDENT_PART:
                    end += 1
            names.add(text[pos:end])
            pos = end
            continue
        if char.isdigit():
            end = pos + 1
            while end < size and (text[end].isdigit() or text[end] in "_."):
                end += 1
            pos = end
            continue
        pos += 1
    return names
