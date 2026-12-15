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
_FIRST = {"alpha": "a", "arabic": "1", "roman": "i", "upper": "A"}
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
    # Review round 2 input classes.
    Strategy("missing-eight", (8,), (1,), 3, "missing"),
    Strategy("open-quotation", (2, 3, 9), (0, 1, 2), 3, "multiquote"),
    Strategy("conjunction-wrap", (2, 3, 9), (0, 1, 2), 3, "andwrap"),
    Strategy("single-block-flush", (1,), (1, 2), 2, "flush"),
    Strategy("quoted-note", (2, 3), (0, 1, 2), 3, "quotednote"),
    # Review round 3 input classes.
    Strategy("definition-lead-in", (2, 3, 9), (0, 1, 2), 4, "definition"),
    Strategy("missing-deep", (1, 2), (1, 2), 6, "missingdeep"),
    Strategy("missing-run-in", (1, 2, 3), (1, 2), 6, "missingrunin"),
    Strategy("comma-wrap", (2, 3, 9), (0, 1, 2), 3, "commawrap"),
    Strategy("parent-table", (2, 3), (1, 2, 3), 3, "parenttable"),
    Strategy("required-note-text", (2, 3), (0, 1, 2), 3, "requirednote"),
    # Review round 4 input classes.
    Strategy("missing-nonfirst", (2, 3, 9), (1, 2, 3), 5, "missingnonfirst"),
    Strategy("run-in-spacing", (1, 2, 3), (1, 2), 6, "spacing"),
    Strategy("single-quote", (2, 3, 9), (0, 1, 2), 3, "singlequote"),
    Strategy("upper-case-wrap", (2, 3, 9), (0, 1, 2), 3, "upperwrap"),
    Strategy("note-with-designation", (2, 3), (1, 2), 3, "notemarker"),
    Strategy("lead-in-note-text", (2, 3), (0, 1, 2), 3, "leadnote"),
    # Review round 5 input classes.
    Strategy("absent-first-and-repeats", (1, 2), (1, 2), 5, "absentrepeat"),
    Strategy("possessive-quote", (2, 3, 9), (0, 1, 2), 3, "possessivequote"),
    Strategy("run-in-punctuation", (1, 2, 3), (1, 2), 6, "runinpunct"),
    Strategy("lead-in-wrap", (2, 3, 9), (0, 1, 2), 3, "leadwrap"),
    Strategy("introduced-note", (2, 3, 9), (0, 1, 2), 3, "introducednote"),
]
MIXED = (
    "quoted",
    "inline",
    "continuation",
    "table",
    "flush",
    "unicode",
    "multiquote",
    "andwrap",
    "quotednote",
    "definition",
    "commawrap",
    "parenttable",
    "singlequote",
    "upperwrap",
    "notemarker",
    "spacing",
    "possessivequote",
    "leadwrap",
)
# Run-in leads that end a heading in other ways than an em dash or a period
# (review round 5): the lead includes its own spacing.
RUN_IN_LEADS = ("? ", "! ", "; ", " – ", " -- ", ".” ", " (general) ", ".", ":")
SEEDS = range(25)


def build(rng: random.Random, strategy: Strategy) -> list[Node]:
    def make(level: int, prefix: tuple[str, ...], count: int) -> list[Node]:
        nodes = []
        # A list whose first paragraph is absent from the printed text.
        first = (
            2
            if strategy.decoration == "absentrepeat"
            and level > 0
            and rng.random() < 0.3
            else 1
        )
        for ordinal in range(first, first + count):
            node = Node(prefix + (designation(KINDS[level], ordinal),), level)
            if level + 1 < strategy.max_depth:
                node.children = make(level + 1, node.path, rng.choice(strategy.fanout))
            if node.children:
                roll = rng.random()
                if roll < 0.2:
                    node.chained = True
                elif roll < 0.45:
                    node.run_in = rng.choice(
                        RUN_IN_LEADS
                        if strategy.decoration == "runinpunct"
                        else ("—", ". ")
                    )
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
        # (offset, owner) of unlabeled text that belongs to ``owner`` itself,
        # not to its last subparagraph.
        self.flushes: list[tuple[int, Node]] = []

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
            if self.uses("spacing"):
                self.emit(self.rng.choice(("", " ", "  ", "\u00a0 ")))
            self.open(node.children[0])
            self.rest(node, skip_first=True)
            return
        sp = self.space()
        if node.run_in in RUN_IN_LEADS and node.children:
            self.emit(f"{sp}Heading{self.counter}{node.run_in}")
            self.open(node.children[0])
            self.rest(node, skip_first=True)
            return
        if node.run_in and node.children:
            self.emit(f"{sp}Heading{self.counter}{node.run_in.rstrip()}")
            if self.uses("spacing"):
                gap = self.rng.choice(("", " ", "  ", "\u2009"))
                self.emit(gap if node.run_in == "—" else (gap or " ") + " ")
            else:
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
        sibling = designation(KINDS[node.level], self.ordinal(node) + 1)
        if self.uses("multiquote") and self.rng.random() < 0.4:
            text += (
                f"{sp}The{sp}amendment{sp}reads:{sp}“\n\nIntroductory{sp}quoted{sp}text."
                f"\n\n({sibling}){sp}Quoted{sp}paragraph.”"
            )
            self.decorated = True
        if self.uses("andwrap") and self.rng.random() < 0.4:
            text += f"{sp}Paragraphs{sp}(a){sp}and\n\n({sibling}){sp}apply{sp}here."
            self.decorated = True
        if self.uses("definition") and self.rng.random() < 0.4:
            child = _FIRST[KINDS[min(node.level + 1, len(KINDS) - 1)]]
            text = (
                f"The{sp}eligibility{sp}code\n\n({child}){sp}means{sp}eligible."
                f"{sp}" + text
            )
            self.decorated = True
        if self.uses("commawrap") and self.rng.random() < 0.4:
            text += (
                f"{sp}Paragraphs{sp}(a),\n\n({sibling}){sp}of{sp}this{sp}section"
                f"{sp}apply{sp}here."
            )
            self.decorated = True
        if self.uses("singlequote") and self.rng.random() < 0.4:
            o, c = self.rng.choice((("‘", "’"), ("'", "'")))
            text += (
                f"{sp}Replace{sp}with{sp}{o}Applicants{sp}must{sp}apply.\n\n"
                f"({sibling}){sp}The{sp}agency{sp}must{sp}answer.{c}"
            )
            self.decorated = True
        if self.uses("possessivequote") and self.rng.random() < 0.4:
            o, c = self.rng.choice((("‘", "’"), ("'", "'"), ("“", "”")))
            apostrophe = self.rng.choice(("’", "'"))
            opener = self.rng.choice(("The", f"({sibling})"))
            text += (
                f"{sp}The{sp}notice{sp}reads:{sp}{o}{opener}{sp}workers{apostrophe}"
                f"{sp}rights{sp}apply.\n\n({sibling}){sp}They{sp}may{sp}appeal.{c}"
            )
            self.decorated = True
        if self.uses("leadwrap") and self.rng.random() < 0.4:
            lead = self.rng.choice((":", ";", ".", "?", "—", ""))
            wrap = self.rng.choice(
                (
                    f"{sp}and{sp}(c){sp}of{sp}this{sp}section.",
                    f"{sp}through{sp}(d){sp}of{sp}this{sp}section.",
                    f",{sp}(c),{sp}and{sp}(d).",
                    f"{sp}OF{sp}THIS{sp}SECTION.",
                    f"{sp}And{sp}(c){sp}of{sp}this{sp}section.",
                    f"–(d){sp}of{sp}this{sp}section.",
                )
            )
            text += (
                f"{sp}The{sp}applicable{sp}paragraphs{sp}are{lead}\n\n({sibling}){wrap}"
            )
            self.decorated = True
        if self.uses("upperwrap") and self.rng.random() < 0.4:
            text += (
                f"{sp}PARAGRAPHS{sp}(a),\n\n({sibling}){sp}OF{sp}THIS{sp}SECTION"
                f"{sp}APPLY{sp}HERE."
            )
            self.decorated = True
        if self.uses("notemarker") and self.rng.random() < 0.4:
            text += (
                "\n\nEditorial Note: The following publication instructions apply."
                "\n\n(2) Remove the obsolete appendix."
            )
            self.decorated = True
        if self.uses("quotednote") and self.rng.random() < 0.4:
            text += (
                f"{sp}The{sp}notice{sp}reads:{sp}“Heading.\n\nEditorial{sp}Note:"
                f"{sp}Sample{sp}notice.”"
            )
            self.decorated = True
        return text

    @staticmethod
    def ordinal(node: Node) -> int:
        token = node.path[-1]
        kind = KINDS[node.level]
        if kind == "roman":
            return ROMAN.index(token) + 1
        if kind == "arabic":
            return int(token)
        return ord(token.lower()) - 96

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
        if self.uses("parenttable") and node.children and self.rng.random() < 0.5:
            self.emit("\n\n")
            self.flushes.append((self.length, node))
            self.emit("Category | Amount\nA | 5")
            self.decorated = True
        if self.uses("flush") and node.children and self.rng.random() < 0.5:
            self.emit("\n\n")
            self.flushes.append((self.length, node))
            self.emit("Unlabeled text after the list.")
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
        for offset, owner in renderer.flushes:
            # Flush text after a list belongs to the list's parent.
            proper_ancestor = node.path[: len(owner.path)] == owner.path and (
                len(owner.path) < len(node.path)
            )
            if proper_ancestor and node.start < offset < end:
                end = offset
        node.end = end
    if strategy.decoration in {"requirednote", "leadnote", "introducednote"}:
        suffix = ":\n\nAuthority: This agency may collect data."
        if strategy.decoration == "introducednote":
            suffix = rng.choice(
                (
                    " The notice must reproduce the text below.\n\n",
                    " The notice must reproduce the text that follows.\n\n",
                    " The notice must reproduce this statement.\n\n",
                    " The notice reads as shown.\n\n",
                )
            ) + rng.choice(
                (
                    "Authority: This agency may collect data.",
                    "Editorial Note: This agency may collect data.",
                    "Effective Date Note: This agency may collect data.",
                    "For Federal Register citations affecting § 273.1, see the List.",
                )
            )
        if strategy.decoration == "leadnote":
            suffix = (
                rng.choice(
                    (
                        " The notice must end with the following text—\n\n",
                        " The notice must end with the following text.\n\n",
                        " The notice must end with this text—\n\n",
                    )
                )
                + "Authority: This agency may collect data."
            )
        old_limit = len(body)
        body += suffix
        for node in nodes:
            if node.end == old_limit:
                node.end = len(body)
    if strategy.decoration == "note":
        body += "\n\nFor Federal Register citations affecting § 273.1, see the List."
    if strategy.decoration in {
        "repeated",
        "absentrepeat",
        "missing",
        "missingdeep",
        "missingrunin",
        "missingnonfirst",
        "chainedomission",
    }:
        candidates = [
            n for n in nodes if n.level == 0 or n.path[-1] not in {"a", "1", "i", "A"}
        ]
        if strategy.decoration in {"missingnonfirst", "chainedomission"}:
            # A visible omission leaves an unlabeled block. Omitting the
            # label of a chained parent ("(2)(i) ..." printed as "(i) ...")
            # leaves no trace in the text; that class is kept apart below.
            chained = strategy.decoration == "chainedomission"
            candidates = [
                n
                for n in nodes
                if n.path[-1] not in {"a", "1", "i", "A"}
                and body[n.start - 2 : n.start] == "\n\n"
                and n.chained == chained
                and (chained or not n.run_in)
            ]
        elif strategy.decoration in {"missing", "missingdeep", "missingrunin"}:
            candidates = [
                n
                for n in nodes
                if n.path[-1] in {"a", "1", "i", "A"}
                and n.level > 0
                and body[n.start - 2 : n.start] == "\n\n"
                and (strategy.decoration != "missingdeep" or n.level >= 3)
                and (strategy.decoration != "missingrunin" or n.run_in)
            ]
        if strategy.decoration == "absentrepeat":
            # A repeated designation repeats a printed sibling; relabelling
            # the first printed child of a list whose first paragraph is
            # absent would print a valid outline of another tree.
            printed = {node.path for node in nodes}
            candidates = [
                n
                for n in candidates
                if n.level > 0
                and n.path[:-1]
                + (designation(KINDS[n.level], Renderer.ordinal(n) - 1),)
                in printed
            ]
        # Absent first paragraphs plus repeated designations: up to two
        # printed defects on top of the absent ones.
        victims = (
            rng.sample(candidates, min(len(candidates), rng.choice((1, 2))))
            if strategy.decoration == "absentrepeat"
            else [rng.choice(candidates)]
            if candidates
            else []
        )
        for victim in victims:
            label = f"({victim.path[-1]})"
            assert body[victim.start : victim.start + len(label)] == label
            if strategy.decoration not in {"repeated", "absentrepeat"}:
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
            at = victim.start
            body = body[:at] + replacement + body[at + len(label) :]
            for node in nodes:
                if node.start > at:
                    node.start += shift
                if node.end > at:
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
    asserted = 0
    for path in sorted(probes):
        try:
            got = slice_corpus_source_text(
                body, target_identifier=f"{PARENT}/{'/'.join(path)}"
            )
        except CorpusSourceSliceError:
            asserted += 1
            continue
        assert got == truth.get(path), (strategy.name, seed, path, body)
        asserted += 1
    # Every generated path, and an absent sibling of each, was asserted on.
    assert asserted == len(probes) >= len(nodes)
    assert len(truth) == len(nodes)


def test_ci_seeds_cover_every_strategy_and_the_round_2_repro():
    names = {strategy.name for strategy in STRATEGIES}
    for required in (
        "quoted",
        "reference-continuation",
        "table-rows",
        "unicode-spaces",
        "repeated",
        "missing",
        "trailing-note",
        "flush",
        "missing-eight",
        "open-quotation",
        "conjunction-wrap",
        "single-block-flush",
        "quoted-note",
        "definition-lead-in",
        "missing-deep",
        "missing-run-in",
        "comma-wrap",
        "parent-table",
        "required-note-text",
        "missing-nonfirst",
        "run-in-spacing",
        "single-quote",
        "upper-case-wrap",
        "note-with-designation",
        "lead-in-note-text",
        "absent-first-and-repeats",
        "possessive-quote",
        "run-in-punctuation",
        "lead-in-wrap",
        "introduced-note",
    ):
        assert required in names
    assert 24 in SEEDS
    missing_eight = next(s for s in STRATEGIES if s.name == "missing-eight")
    body, nodes = render(24, missing_eight)
    h = next(node for node in nodes if node.path == ("h",))
    assert "(i)" in body[h.start : h.end]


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


CHAINED_OMISSION = Strategy(
    "chained-omission", (2, 3, 9), (1, 2, 3), 5, "chainedomission"
)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known limitation: when the label of a chained parent is omitted "
        "('(2)(i) ...' printed as '(i) ...'), the printed text is a valid "
        "outline of a different tree. Reading such omissions everywhere "
        "refuses 44 of the 45 Arizona targets, so the rule is not applied."
    ),
)
def test_invisible_chained_omission_is_a_known_limitation():
    wrong = 0
    for seed in range(40):
        body, nodes = render(seed, CHAINED_OMISSION)
        for node in nodes:
            try:
                got = slice_corpus_source_text(
                    body, target_identifier=f"{PARENT}/{'/'.join(node.path)}"
                )
            except CorpusSourceSliceError:
                continue
            wrong += got != body[node.start : node.end].strip()
    assert wrong == 0


# Seeds past the CI range that found wrong spans while round 5 was fixed: a
# repeated designation that is a misprint of the next one, and a run-in
# child whose first sibling is absent.
ROUND_5_SEEDS = [
    ("repeated", 460),
    ("absent-first-and-repeats", 709),
    ("absent-first-and-repeats", 830),
    ("absent-first-and-repeats", 931),
]


@pytest.mark.parametrize(("name", "seed"), ROUND_5_SEEDS)
def test_round_5_seeds_are_the_true_span_or_refused(name, seed):
    strategy = next(s for s in STRATEGIES if s.name == name)
    test_every_generated_path_is_the_true_span_or_refused(strategy, seed)
