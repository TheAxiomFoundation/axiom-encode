"""Generated CFR section bodies: every slice is the true span or a refusal.

An independent generator builds paragraph trees on the CFR designation cycle
(including top-level letters past ``(h)`` that read as Roman numerals, chained
first children, run-in first children and italic restarts), renders them in the
eCFR block layout, records each paragraph's true span, and then applies one
adversarial decoration.  For every path the slicer must return exactly the
true span or refuse.  The trees come from a seeded ``random.Random`` per case
and an explicit list of strategies, so every run checks the same bodies.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pytest

from axiom_encode.corpus_resolver import (
    CorpusSourceSliceError,
    slice_corpus_source_text,
)

PARENT = "us/regulation/7/273/1"
KINDS = ("alpha", "arabic", "roman", "upper", "arabic", "roman")
ROMAN = (
    "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx"
).split()
SPACES = (" ", " ", " ", " ", "　")


def designation(kind: str, ordinal: int) -> str:
    if kind == "alpha":
        return "abcdefghijklmnopqrstuvwxyz"[ordinal - 1]
    if kind == "upper":
        return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[ordinal - 1]
    if kind == "roman":
        return ROMAN[ordinal - 1]
    return str(ordinal)


@dataclass
class Node:
    path: tuple[str, ...]
    level: int
    children: list[Node] = field(default_factory=list)
    # Rendering choices.
    chained: bool = False  # first child printed as "(2)(i) ..."
    run_in: str | None = None  # "—" or ". " before a run-in first child
    start: int = -1
    end: int = -1


@dataclass(frozen=True)
class Strategy:
    name: str
    top: tuple[int, ...]
    fanout: tuple[int, ...]
    max_depth: int
    decoration: str


STRATEGIES = [
    Strategy("plain", (1, 2, 3), (0, 1, 2, 3), 6, "none"),
    Strategy("roman-letters", (9, 10, 11), (0, 0, 1, 2, 3), 3, "none"),
    Strategy("deep-italic", (2,), (1, 1, 2), 6, "none"),
    Strategy("quoted", (2, 3, 9), (0, 1, 2), 4, "quoted"),
    Strategy("reference-continuation", (3, 4), (0, 1, 2), 3, "continuation"),
    Strategy("table-rows", (2, 3), (0, 1, 2), 3, "table"),
    Strategy("unicode-spaces", (2, 9), (0, 1, 2, 3), 4, "unicode"),
    Strategy("inline-siblings", (2, 3), (0, 1, 2), 3, "inline"),
    Strategy("repeated", (3, 9), (0, 1, 2, 3), 3, "repeated"),
    Strategy("missing", (3, 9), (1, 2, 3), 3, "missing"),
    Strategy("trailing-note", (2, 9), (0, 1, 2), 3, "note"),
    Strategy("flush", (2, 3), (1, 2), 3, "flush"),
    Strategy("mixed", (2, 9, 10), (0, 1, 2, 3), 4, "mixed"),
]
MIXED = ("quoted", "inline", "continuation", "table", "flush", "unicode")
SEEDS = range(60)


def build(rng: random.Random, strategy: Strategy) -> list[Node]:
    def make(level: int, prefix: tuple[str, ...], count: int) -> list[Node]:
        nodes = []
        for ordinal in range(1, count + 1):
            node = Node(prefix + (designation(KINDS[level], ordinal),), level)
            if level + 1 < strategy.max_depth:
                node.children = make(level + 1, node.path, rng.choice(strategy.fanout))
            if node.children:
                roll = rng.random()
                if roll < 0.2:
                    node.chained = True
                elif roll < 0.45:
                    node.run_in = rng.choice(("—", ". "))
            nodes.append(node)
        return nodes

    return make(0, (), rng.choice(strategy.top))


class Renderer:
    def __init__(self, rng: random.Random, strategy: Strategy) -> None:
        self.rng = rng
        self.strategy = strategy
        self.parts: list[str] = []
        self.length = 0
        self.counter = 0
        self.nodes: list[Node] = []
        self.decorated = False

    def uses(self, decoration: str) -> bool:
        if self.strategy.decoration == "mixed":
            return self.rng.random() < 0.15 and decoration in MIXED
        return self.strategy.decoration == decoration

    def space(self) -> str:
        if self.uses("unicode"):
            return self.rng.choice(SPACES)
        return " "

    def emit(self, text: str) -> None:
        self.parts.append(text)
        self.length += len(text)

    def words(self) -> str:
        self.counter += 1
        sp = self.space()
        return f"Text{sp}{self.counter}{sp}applies."

    def label(self, node: Node) -> str:
        return f"({node.path[-1]})"

    def block(self, node: Node, *, first: bool) -> None:
        if not first:
            self.emit("\n\n")
        self.open(node)

    def open(self, node: Node) -> None:
        node.start = self.length
        self.nodes.append(node)
        self.emit(self.label(node))
        if node.chained and node.children:
            self.open(node.children[0])
            self.rest(node, skip_first=True)
            return
        sp = self.space()
        if node.run_in and node.children:
            self.emit(f"{sp}Heading{self.counter}{node.run_in.rstrip()}")
            self.emit("" if node.run_in == "—" else sp)
            self.open(node.children[0])
            self.rest(node, skip_first=True)
            return
        self.emit(sp + self.body_text(node))
        self.rest(node, skip_first=False)

    def body_text(self, node: Node) -> str:
        text = self.words()
        sp = self.space()
        if self.uses("quoted") and self.rng.random() < 0.4:
            child = "1" if KINDS[node.level] == "alpha" else "i"
            text = (
                f"The{sp}notice{sp}reads{sp}“Heading.{sp}({child}){sp}Sample.”{sp}"
                + text
            )
            self.decorated = True
        if self.uses("inline") and self.rng.random() < 0.4:
            text += f"{sp}One;{sp}(2){sp}two;{sp}or{sp}(3){sp}three."
            self.decorated = True
        return text

    def rest(self, node: Node, *, skip_first: bool) -> None:
        if self.uses("continuation") and self.rng.random() < 0.3:
            self.emit(f" See{self.space()}paragraph\n\n(c) of this section.")
            self.decorated = True
        if self.uses("table") and self.rng.random() < 0.3:
            self.emit(":\n\n(1) Apples | permitted\n(2) Pears | forbidden")
            self.decorated = True
        children = node.children[1:] if skip_first else node.children
        for child in children:
            self.block(child, first=False)
        if self.uses("flush") and node.children and self.rng.random() < 0.5:
            self.emit("\n\nUnlabeled text after the list.")
            self.decorated = True


def render(seed: int, strategy: Strategy):
    rng = random.Random(f"{strategy.name}:{seed}")
    roots = build(rng, strategy)
    renderer = Renderer(rng, strategy)
    for index, root in enumerate(roots):
        renderer.block(root, first=index == 0)
    body = "".join(renderer.parts)
    limit = len(body)
    nodes = renderer.nodes
    for index, node in enumerate(nodes):
        end = limit
        for later in nodes[index + 1 :]:
            if later.level <= node.level:
                end = later.start
                break
        node.end = end
    if strategy.decoration == "note":
        body += "\n\nFor Federal Register citations affecting § 273.1, see the List."
    if strategy.decoration in {"repeated", "missing"}:
        candidates = [
            n for n in nodes if n.level == 0 or n.path[-1] not in {"a", "1", "i", "A"}
        ]
        if strategy.decoration == "missing":
            candidates = [
                n
                for n in nodes
                if n.path[-1] in {"a", "1", "i", "A"}
                and n.level > 0
                and body[n.start - 2 : n.start] == "\n\n"
            ]
        if candidates:
            victim = rng.choice(candidates)
            label = f"({victim.path[-1]})"
            assert body[victim.start : victim.start + len(label)] == label
            if strategy.decoration == "missing":
                replacement = ""
            else:
                kind = KINDS[victim.level]
                ordinal = (
                    ROMAN.index(victim.path[-1]) + 1
                    if kind == "roman"
                    else int(victim.path[-1])
                    if kind == "arabic"
                    else ord(victim.path[-1].lower()) - 96
                )
                replacement = f"({designation(kind, max(1, ordinal - 1))})"
            shift = len(replacement) - len(label)
            body = (
                body[: victim.start] + replacement + body[victim.start + len(label) :]
            )
            for node in nodes:
                if node.start > victim.start:
                    node.start += shift
                if node.end > victim.start:
                    node.end += shift
    return body, nodes


def cases():
    for strategy in STRATEGIES:
        for seed in SEEDS:
            yield pytest.param(strategy, seed, id=f"{strategy.name}-{seed}")


@pytest.mark.parametrize(("strategy", "seed"), list(cases()))
def test_every_generated_path_is_the_true_span_or_refused(strategy, seed):
    body, nodes = render(seed, strategy)
    truth = {node.path: body[node.start : node.end].strip() for node in nodes}
    probes = set(truth) | {path[:-1] + ("zz",) for path in truth}
    for path in sorted(probes):
        try:
            got = slice_corpus_source_text(
                body, target_identifier=f"{PARENT}/{'/'.join(path)}"
            )
        except CorpusSourceSliceError:
            continue
        assert got == truth.get(path), (strategy.name, seed, path, body)


def test_generator_exercises_slices_and_refusals():
    sliced = refused = 0
    for strategy in STRATEGIES:
        for seed in range(10):
            body, nodes = render(seed, strategy)
            for node in nodes:
                try:
                    slice_corpus_source_text(
                        body, target_identifier=f"{PARENT}/{'/'.join(node.path)}"
                    )
                    sliced += 1
                except CorpusSourceSliceError:
                    refused += 1
    assert sliced > 500
    assert refused > 50
