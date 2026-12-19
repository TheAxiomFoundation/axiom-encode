"""Scope and per-unit state of a program (questions 1 and 2). Read-only.

Scope is the set of corpus rows with body text under the program's in-scope
documents. Each unit gets its class from :mod:`axiom_encode.unit_classification`
(the one source of truth for ``encode`` / ``excluded`` / ``needs_decision``),
then one state on a ladder that stops at the first step it does not reach.

A unit that no module on the ref cites (with rules or deferred outputs; an
empty module does not count) is not landed. Its state comes from its latest
encode attempt, when attempt records are given:

``never-tried`` / ``tried-refused`` / ``passed-reviewer-no`` /
``passed-reviewer-yes``
    no attempt; the latest attempt was refused; it passed and the reviewer
    said no (or gave no result); it passed and the reviewer said yes.
``not-landed``
    used instead of those four when no attempt records are given.

A landed unit is then:

``landed-not-in-program``
    a module cites it, but no rule of that module is in the compiled program;
``landed-in-program-not-read``
    a module citing it has rules in the compiled program, but no output reads
    any of them;
``read-via-hand-written``
    an output reads a rule of a citing module, but only of a hand-written
    module (a ``composition``): no provision module that cites it is read;
``read-by-output``
    an output of the program reads a rule of a provision module that cites
    the unit.

The link from a unit to a rule is the module: a module that cites the unit
and has a rule an output reads. A module citing several units counts for each.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from ..delivery.landings import is_module_path, module_citations
from ..unit_classification import CorpusRow, classify_rows
from .reach import Reach, module_path
from .rulespec import RepoAtRef

NOT_LANDED = (
    "never-tried",
    "tried-refused",
    "passed-reviewer-no",
    "passed-reviewer-yes",
)
STATES = (
    "not-landed",
    *NOT_LANDED,
    "landed-not-in-program",
    "landed-in-program-not-read",
    "read-via-hand-written",
    "read-by-output",
)
PASS_OUTCOMES = frozenset({"clean_candidate", "deferred_module"})


@dataclass(frozen=True)
class UnitState:
    citation: str
    unit_class: str  # encode / excluded / needs_decision
    excluded_class: str | None
    state: str | None  # None for an excluded unit
    modules: tuple[str, ...]


def under(prefixes: Sequence[str], citation: str) -> bool:
    return any(citation == p or citation.startswith(p + "/") for p in prefixes)


def scope_rows(rows: Iterable[CorpusRow], documents: Sequence[str]) -> list[CorpusRow]:
    """Rows with body text under one of the in-scope documents."""
    return [r for r in rows if r.body and under(documents, r.citation_path)]


def citing_modules(repo: RepoAtRef, heads: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Unit citation -> modules on the ref that cite it and are not empty."""
    listing = repo._git(
        "-c",
        "core.quotePath=false",
        "grep",
        "-z",
        "-l",
        "corpus_citation_path",
        repo.sha,
        "--",
        *[f"{head}/**/*.yaml" for head in heads],
    )
    prefix = f"{repo.sha}:"
    paths = sorted(
        entry[len(prefix) :]
        for entry in listing.split("\0")
        if entry.startswith(prefix) and is_module_path(entry[len(prefix) :])
    )
    cites: dict[str, list[str]] = defaultdict(list)
    for path, raw in repo.read_many(paths).items():
        if raw is None:
            continue
        for unit in module_citations(raw.decode("utf-8", "replace")):
            cites[unit].append(path)
    return {unit: tuple(sorted(mods)) for unit, mods in cites.items()}


class Release:
    """The tree of a corpus release: every row path, with or without body text."""

    def __init__(self, paths: Iterable[str]) -> None:
        self.children: dict[str, set[str]] = defaultdict(set)
        for path in paths:
            parts = path.split("/")
            for end in range(1, len(parts)):
                self.children["/".join(parts[:end])].add("/".join(parts[: end + 1]))

    def is_collection(self, path: str) -> bool:
        """A path whose direct children are mostly documents (have children)."""
        kids = self.children.get(path, set())
        return bool(kids) and sum(1 for k in kids if self.children.get(k)) * 2 > len(
            kids
        )

    def document_of(self, citation: str) -> str:
        """The document of a cited path: the child of its nearest collection."""
        parts = citation.split("/")
        for end in range(len(parts) - 1, 0, -1):
            if self.is_collection("/".join(parts[:end])):
                return "/".join(parts[: end + 1])
        return citation


def program_scoped_documents(
    spec: Mapping,
    jurisdiction: str,
    layers: Sequence[str],
    module_cites: Mapping[str, Sequence[str]],
    release: Release,
) -> list[str]:
    """Documents of the units that the program file's scoped modules cite."""
    scope = spec.get("scope") or {}
    heads = {"federal": "us", "state": jurisdiction}
    documents: set[str] = set()
    for layer, head in heads.items():
        if head not in layers:
            continue
        for item in scope.get(layer) or []:
            for citation in module_cites.get(f"{head}/{item}.yaml", ()):
                documents.add(release.document_of(citation))
    return sorted(documents)


def latest_attempt_state(attempts: Sequence[Mapping]) -> str:
    if not attempts:
        return "never-tried"
    last = max(
        attempts, key=lambda a: str(a.get("ended_utc") or a.get("started_utc") or "")
    )
    if last.get("outcome") in PASS_OUTCOMES:
        return (
            "passed-reviewer-yes"
            if last.get("review") == "yes"
            else "passed-reviewer-no"
        )
    return "tried-refused"


def program_modules(artifact: Mapping) -> set[str]:
    program = artifact["program"]
    return {
        module_path(item.get("id"))
        for kind in ("derived", "parameters")
        for item in program.get(kind, [])
    }


def classify(rows: Sequence[CorpusRow]) -> dict[str, tuple[str, str | None]]:
    """Unit citation -> (status, excluded class) from unit_classification."""
    return {
        r.citation_path: (r.status, r.unit_class) for r in classify_rows(list(rows))
    }


def unit_states(
    classes: Mapping[str, tuple[str, str | None]],
    *,
    cites: Mapping[str, Sequence[str]],
    in_program: set[str],
    reach: Reach,
    provision_read: set[str],
    attempts: Mapping[str, Sequence[Mapping]] | None = None,
) -> list[UnitState]:
    """One ladder state per scope unit; ``classes`` comes from :func:`classify`.

    ``provision_read`` holds the modules of reachable provision-backed rules
    (:func:`axiom_encode.program_checklist.scorecard.provision_modules`).
    """
    read = {node.module for node in reach.rules}
    states: list[UnitState] = []
    for citation in sorted(classes):
        status, excluded_class = classes[citation]
        modules = tuple(cites.get(citation, ()))
        if status == "excluded":
            states.append(UnitState(citation, status, excluded_class, None, modules))
            continue
        if not modules:
            state = (
                "not-landed"
                if attempts is None
                else latest_attempt_state(attempts.get(citation, ()))
            )
        elif not any(m in in_program for m in modules):
            state = "landed-not-in-program"
        elif not any(m in read for m in modules):
            state = "landed-in-program-not-read"
        elif not any(m in provision_read for m in modules):
            state = "read-via-hand-written"
        else:
            state = "read-by-output"
        states.append(UnitState(citation, status, None, state, modules))
    return states
