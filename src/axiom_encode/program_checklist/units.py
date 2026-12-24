"""Scope and per-unit state of a program (questions 1 and 2). Read-only.

Scope is the set of corpus rows with body text under the program's in-scope
documents. Each unit gets its class from :mod:`axiom_encode.unit_classification`
(the one source of truth for ``encode`` / ``excluded`` / ``needs_decision``),
then one state on a ladder that stops at the first step it does not reach.

A unit that no module with rules on the ref cites is not landed. A module
with no rules is never progress: a unit that only such modules cite (a
deferred module with ``deferred_outputs`` and ``rules: []``) is
``landed-no-rule``; a module with neither rules nor deferred outputs does not
count at all. A unit that no module cites gets its state from its latest
encode attempt, when attempt records are given:

``never-tried`` / ``tried-not-passed`` / ``decided-no-rule`` /
``passed-no-review`` / ``passed-reviewer-no`` / ``passed-reviewer-yes``
    no attempt; the latest attempt did not pass (refused, timeout, unknown);
    the latest attempt ended in a module with no rules (a deferred module or a
    proven non-computational unit), which is never a pass and never counts as
    progress (the unit is not closed: a deferred unit stays open work until
    what it defers to exists); it passed with no reviewer result; it passed and the reviewer
    said no; it passed and the reviewer said yes. Note records of the runner
    (already cited on main, review retry not run) are not attempts.
``not-landed``
    used instead of those six when no attempt records are given.
``landed-no-rule``
    only modules with no rules cite it; not progress. When the latest
    attempt passed, the unit has that ``passed-*`` state instead.

A unit that a module with rules cites is then:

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
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import yaml

from ..delivery.attempts import NOTE_OUTCOMES
from ..delivery.landings import is_module_path, module_citations
from ..unit_classification import CorpusRow, _json_rows, classify_rows
from .reach import Reach, module_path
from .rulespec import RepoAtRef

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

NOT_LANDED = (
    "never-tried",
    "tried-not-passed",
    "decided-no-rule",
    "passed-no-review",
    "passed-reviewer-no",
    "passed-reviewer-yes",
)
# Display order: ``landed-no-rule`` is not progress, so it sits before the
# passed states.
STATES = (
    "not-landed",
    *NOT_LANDED[:3],
    "landed-no-rule",
    *NOT_LANDED[3:],
    "landed-not-in-program",
    "landed-in-program-not-read",
    "read-via-hand-written",
    "read-by-output",
)
PASS_OUTCOMES = frozenset({"clean_candidate"})
# Attempts that end in a module with no rules: a deferred module (the old
# ``status: deferred`` form or a deferral-only module) or a gate-clean module
# that proves the unit encodes nothing. Never a pass: such a module cannot
# land, and a module with zero rules never counts as progress.
NO_RULE_OUTCOMES = frozenset({"deferred_module", "non_computational"})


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
    """Unit citation -> modules on the ref that cite it and have rules."""
    return split_citing_modules(repo, heads)[0]


def module_has_rules(text: str) -> bool:
    try:
        document = yaml.load(text, Loader=_LOADER)  # noqa: S506 - safe loader
    except yaml.YAMLError:
        return False
    return isinstance(document, dict) and bool(document.get("rules"))


def split_citing_modules(
    repo: RepoAtRef, heads: Sequence[str]
) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Unit citation -> citing modules on the ref, split into modules with rules
    and modules with no rules (deferred outputs only). A module with neither
    cites nothing."""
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
    no_rule: dict[str, list[str]] = defaultdict(list)
    for path, raw in repo.read_many(paths).items():
        if raw is None:
            continue
        text = raw.decode("utf-8", "replace")
        units = module_citations(text)
        if not units:
            continue
        target = cites if module_has_rules(text) else no_rule
        for unit in units:
            target[unit].append(path)
    return (
        {unit: tuple(sorted(mods)) for unit, mods in cites.items()},
        {unit: tuple(sorted(mods)) for unit, mods in no_rule.items()},
    )


class Release:
    """The rows of a corpus release: every path, with or without body text, and
    the source document each row came from (``source_document_id``, else
    ``source_id``), when the row records it."""

    def __init__(self, rows: Iterable[tuple[str, str | None]]) -> None:
        self.source: dict[str, str] = {}
        self.children: dict[str, set[str]] = defaultdict(set)
        for path, source in rows:
            if source:
                self.source[path] = source
            parts = path.split("/")
            for end in range(1, len(parts)):
                self.children["/".join(parts[:end])].add("/".join(parts[: end + 1]))
        self.basis: set[str] = set()

    def is_collection(self, path: str) -> bool:
        """A path whose direct children are mostly documents (have children)."""
        kids = self.children.get(path, set())
        with_kids = sum(1 for k in kids if self.children.get(k))
        return bool(kids) and with_kids * 2 > len(kids)

    def document_of(self, citation: str) -> str:
        """The document of a cited path.

        By source: walking up from the citation, the highest row of the same
        source document before a row of another source. Without a recorded
        source: the child of the nearest collection (a shape guess).
        ``basis`` records which was used.
        """
        parts = citation.split("/")
        source = self.source.get(citation)
        if source:
            self.basis.add("source-document")
            document = citation
            for end in range(len(parts) - 1, 0, -1):
                prefix = "/".join(parts[:end])
                above = self.source.get(prefix)
                if above == source:
                    document = prefix
                elif above is not None:
                    break
            return document
        self.basis.add("shape")
        for end in range(len(parts) - 1, 0, -1):
            if self.is_collection("/".join(parts[:end])):
                return "/".join(parts[: end + 1])
        return citation


def read_release(paths: Iterable[Path]) -> Release:
    rows = []
    for row in _json_rows(paths):
        citation = row.get("citation_path")
        if isinstance(citation, str) and citation:
            source = row.get("source_document_id") or row.get("source_id")
            rows.append((citation, source if isinstance(source, str) else None))
    return Release(rows)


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


def real_attempts(attempts: Sequence[Mapping]) -> list[Mapping]:
    return [a for a in attempts if a.get("outcome") not in NOTE_OUTCOMES]


def latest_attempt_state(attempts: Sequence[Mapping]) -> str:
    """State from the latest attempt by time. A record with no time sorts
    before every timed record; on equal times the later record wins."""
    rows = real_attempts(attempts)
    if not rows:
        return "never-tried"
    _, _, last = max(
        (str(a.get("ended_utc") or a.get("started_utc") or ""), i, a)
        for i, a in enumerate(rows)
    )
    if last.get("outcome") in NO_RULE_OUTCOMES:
        return "decided-no-rule"
    if last.get("outcome") not in PASS_OUTCOMES:
        return "tried-not-passed"
    review = last.get("review")
    if review == "yes":
        return "passed-reviewer-yes"
    if review == "no":
        return "passed-reviewer-no"
    return "passed-no-review"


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
    no_rule_cites: Mapping[str, Sequence[str]] | None = None,
) -> list[UnitState]:
    """One ladder state per scope unit; ``classes`` comes from :func:`classify`.

    ``provision_read`` holds the modules of reachable provision-backed rules
    (:func:`axiom_encode.program_checklist.scorecard.provision_modules`).
    ``cites`` holds modules with rules; ``no_rule_cites`` modules with none
    (:func:`split_citing_modules`).
    """
    read = {node.module for node in reach.rules}
    states: list[UnitState] = []
    for citation in sorted(classes):
        status, excluded_class = classes[citation]
        modules = tuple(cites.get(citation, ()))
        no_rule = tuple((no_rule_cites or {}).get(citation, ()))
        if status == "excluded":
            listed = tuple(sorted(set(modules) | set(no_rule)))
            states.append(UnitState(citation, status, excluded_class, None, listed))
            continue
        if not modules and no_rule:
            # a newer attempt that passed is real progress; a module with no
            # rules on the ref never is
            attempt = (
                None
                if attempts is None
                else latest_attempt_state(attempts.get(citation, ()))
            )
            state = (
                attempt
                if attempt and attempt.startswith("passed-")
                else "landed-no-rule"
            )
            modules = no_rule
        elif not modules:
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
