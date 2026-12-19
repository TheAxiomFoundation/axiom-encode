"""Scope and per-unit state of a program (questions 1 and 2). Read-only.

Scope is the set of corpus rows with body text under the program's in-scope
documents. Each unit gets its class from :mod:`axiom_encode.unit_classification`
(the one source of truth for ``encode`` / ``excluded`` / ``needs_decision``),
then one state on a ladder that stops at the first step it does not reach:

``not-cited``
    no module on the ref cites the unit and has rules or deferred outputs
    (an empty module does not count);
``cited``
    a module cites it, but no rule of that module is in the compiled program;
``in-program``
    a module citing it has rules in the compiled program, but no output reads
    any of them;
``read-by-output``
    an output of the program reads a rule of a module that cites the unit.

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

STATES = ("not-cited", "cited", "in-program", "read-by-output")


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
        "grep",
        "-l",
        "corpus_citation_path",
        repo.sha,
        "--",
        *[f"{head}/**/*.yaml" for head in heads],
    )
    paths = sorted(
        line.split(":", 1)[1]
        for line in listing.splitlines()
        if ":" in line and is_module_path(line.split(":", 1)[1])
    )
    cites: dict[str, list[str]] = defaultdict(list)
    for path, raw in repo.read_many(paths).items():
        if raw is None:
            continue
        for unit in module_citations(raw.decode("utf-8", "replace")):
            cites[unit].append(path)
    return {unit: tuple(sorted(mods)) for unit, mods in cites.items()}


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
) -> list[UnitState]:
    """One ladder state per scope unit; ``classes`` comes from :func:`classify`."""
    read = {node.module for node in reach.rules}
    states: list[UnitState] = []
    for citation in sorted(classes):
        status, excluded_class = classes[citation]
        modules = tuple(cites.get(citation, ()))
        if status == "excluded":
            states.append(UnitState(citation, status, excluded_class, None, modules))
            continue
        if not modules:
            state = "not-cited"
        elif not any(m in in_program for m in modules):
            state = "cited"
        elif not any(m in read for m in modules):
            state = "in-program"
        else:
            state = "read-by-output"
        states.append(UnitState(citation, status, None, state, modules))
    return states
