"""The printed-case designations of a branch path: same result, bounded cost."""

from __future__ import annotations

import random

from axiom_encode.harness.source_completeness import (
    SourceStructureBranch,
    _with_display_paths,
    recognize_source_structure,
)


def _branch(path: tuple[str, ...], label: str) -> SourceStructureBranch:
    return SourceStructureBranch(path, "letter", label, "text", 0, 4)


def _by_definition(branches):
    """Each prefix takes the first label that spells it, else its own component."""
    printed = {}
    for branch in branches:
        designation = branch.label.strip().strip("().")
        if branch.path and designation.lower() == branch.path[-1]:
            printed.setdefault(branch.path, designation)
    return [
        tuple(
            printed.get(branch.path[: index + 1], component)
            for index, component in enumerate(branch.path)
        )
        or None
        for branch in branches
    ]


def test_each_level_takes_the_first_printed_label_of_its_own_path():
    branches = _with_display_paths(
        [
            _branch((), "source unit"),
            _branch(("a", "i", "a"), "(A)"),  # before its ancestors
            _branch(("a", "i"), " (I) "),
            _branch(("a", "i"), "(i)"),  # a repeat does not replace the first
            _branch(("a",), "definition"),  # a label that does not spell the path
            _branch(("b", "i"), "ii."),
            _branch(("b", "i", "c", "d"), "D)"),  # (b)(i)(c) has no branch
        ]
    )
    assert [branch.display_path for branch in branches] == [
        None,
        ("a", "I", "A"),
        ("a", "I"),
        ("a", "I"),
        ("a",),
        ("b", "i"),
        ("b", "i", "c", "D"),
    ]


def test_random_outlines_match_the_definition():
    draw = random.Random(2882)
    for _ in range(300):
        branches = []
        for _ in range(draw.randrange(12)):
            path = tuple(draw.choices("ai1", k=draw.randrange(5)))
            last = path[-1] if path else "a"
            forms = [
                f"({last.upper()})",
                f"({last})",
                f" {last.upper()}. ",
                "b",
                "",
                "§",
            ]
            branches.append(_branch(path, draw.choice(forms)))
        result = _with_display_paths(iter(branches))
        assert result == tuple(branches)
        assert [branch.display_path for branch in result] == _by_definition(branches)


def test_a_source_text_keeps_its_printed_case():
    text = "(a) First.\n  (1) Second.\n    (A) Third.\n    (B) Fourth.\n(b) Fifth."
    branches = recognize_source_structure(text)
    assert [(branch.path, branch.display_path) for branch in branches] == [
        (("a",), ("a",)),
        (("a", "1"), ("a", "1")),
        (("a", "1", "a"), ("a", "1", "A")),
        (("a", "1", "b"), ("a", "1", "B")),
        (("b",), ("b",)),
    ]


class _Counted(str):
    """A path component that counts how often it is hashed."""

    hashed = 0

    def __hash__(self) -> int:
        _Counted.hashed += 1
        return super().__hash__()


def test_a_nested_outline_reads_each_path_a_fixed_number_of_times():
    """Reading every prefix of every path hashes about depth cubed components."""
    for depth in (40, 160):
        names = tuple(_Counted("aibcd"[level % 5]) for level in range(depth))
        paths = [names[: level + 1] for level in range(depth)]
        branches = [_branch(path, f"({path[-1].upper()})") for path in paths]
        _Counted.hashed = 0
        last = _with_display_paths(branches)[-1]
        assert last.display_path == tuple(name.upper() for name in names)
        assert _Counted.hashed <= 4 * sum(map(len, paths))
