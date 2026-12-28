"""Tier 1 scope of a program: bundle membership and the corpus units under it.

Scope rung 2 of the design: the in-scope documents of a program bundle's
screener tier (axiom-corpus ``manifests/program-bundles/<bundle>.yaml``), read
at a chosen corpus revision so that a backtest uses the membership of its
cutoff day. A unit is a corpus row with body text at or under the citation
path of an in-scope document. An in-scope document with no citation path, or
with no body row in the corpus units given, is "not ingested": it blocks the
program's completion date and adds no unit.
"""

from __future__ import annotations

import bisect
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

import yaml

from .config import Program

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
BUNDLE_PATH = "manifests/program-bundles/{bundle}.yaml"
FEDERAL = "us"


@dataclass(frozen=True)
class CorpusUnits:
    """Sorted citation paths of corpus rows with body text, with their size."""

    paths: tuple[str, ...]
    chars: Mapping[str, int]
    release: str

    def under(self, document: str) -> list[str]:
        start = bisect.bisect_left(self.paths, document)
        found: list[str] = []
        prefix = document + "/"
        # by index: a slice here copies the rest of the corpus on every call
        for index in range(start, len(self.paths)):
            path = self.paths[index]
            if path == document or path.startswith(prefix):
                found.append(path)
            elif path > prefix:
                break
        return found


@dataclass
class LayerScope:
    jurisdiction: str
    units: set[str] = field(default_factory=set)
    not_ingested: list[str] = field(default_factory=list)


@dataclass
class ProgramScope:
    program: str
    bundle: str | None
    basis: str  # "bundle-tier1", "checklist[+bundle-tier1]" or "unknown"
    scope_version: str | None
    layers: dict[str, LayerScope] = field(default_factory=dict)

    @property
    def units(self) -> set[str]:
        out: set[str] = set()
        for layer in self.layers.values():
            out |= layer.units
        return out

    @property
    def not_ingested(self) -> int:
        return sum(len(layer.not_ingested) for layer in self.layers.values())

    def state_layers(self) -> list[LayerScope]:
        return [layer for code, layer in sorted(self.layers.items()) if code != FEDERAL]


def load_corpus_units(path: str | Path, release: str | None = None) -> CorpusUnits:
    """Read corpus rows from JSONL: ``citation_path`` plus ``body`` or ``body_chars``.

    The corpus provision format (one row per provision) works as is; rows
    with no body text are not units.
    """
    chars: dict[str, int] = {}
    files = sorted(Path(path).rglob("*.jsonl")) if Path(path).is_dir() else [Path(path)]
    for file in files:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                citation = row.get("citation_path")
                if not isinstance(citation, str):
                    continue
                if "body_chars" in row:
                    size = int(row["body_chars"] or 0)
                else:
                    body = row.get("body")
                    size = len(body) if isinstance(body, str) else 0
                if size > 0:
                    chars[citation] = size
    return CorpusUnits(tuple(sorted(chars)), chars, release or str(path))


def corpus_revision_at(
    corpus_repo: str | Path, when: datetime, ref: str = "origin/main"
) -> str:
    """The last first-parent commit of the corpus repository at ``when``."""
    out = subprocess.run(
        [
            "git",
            "-C",
            str(corpus_repo),
            "rev-list",
            "--first-parent",
            "-1",
            f"--before={when.isoformat()}",
            ref,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return out


def read_bundle(corpus_repo: str | Path, bundle: str, revision: str) -> dict | None:
    """The bundle document at ``revision``, or None when it did not exist."""
    process = subprocess.run(
        [
            "git",
            "-C",
            str(corpus_repo),
            "show",
            f"{revision}:{BUNDLE_PATH.format(bundle=bundle)}",
        ],
        capture_output=True,
        text=True,
    )
    if process.returncode != 0:
        return None
    return yaml.load(process.stdout, Loader=_LOADER)  # noqa: S506 - safe loader


def bundle_scope(
    program: Program,
    bundle_document: Mapping | None,
    corpus: CorpusUnits,
    scope_version: str | None,
) -> ProgramScope:
    """Tier 1 scope of ``program`` from one bundle document."""
    if program.bundle is None or bundle_document is None:
        return ProgramScope(program.id, program.bundle, "unknown", scope_version)
    scope = ProgramScope(program.id, program.bundle, "bundle-tier1", scope_version)
    for layer in bundle_document.get("layers") or []:
        jurisdiction = layer.get("jurisdiction")
        if not isinstance(jurisdiction, str):
            continue
        is_federal = jurisdiction == FEDERAL
        if program.layers == "federal" and not is_federal:
            continue
        if program.layers == "state" and is_federal:
            continue
        documents = [
            item
            for item in layer.get("screener") or []
            if isinstance(item, Mapping) and item.get("scope") == "in"
        ]
        if not documents:
            continue
        target = scope.layers.setdefault(jurisdiction, LayerScope(jurisdiction))
        for item in documents:
            path = item.get("citation_path")
            found = corpus.under(path) if isinstance(path, str) and path else []
            if found:
                target.units.update(found)
            else:
                target.not_ingested.append(str(path or item.get("key") or "unnamed"))
    return scope


def program_scopes(
    programs: Iterable[Program],
    corpus_repo: str | Path,
    corpus: CorpusUnits,
    when: datetime,
    ref: str = "origin/main",
) -> dict[str, ProgramScope]:
    """Scope of every program with the bundle membership of ``when``."""
    revision = corpus_revision_at(corpus_repo, when, ref)
    scopes: dict[str, ProgramScope] = {}
    cache: dict[str, dict | None] = {}
    for program in programs:
        document = None
        if program.bundle is not None and revision:
            if program.bundle not in cache:
                cache[program.bundle] = read_bundle(
                    corpus_repo, program.bundle, revision
                )
            document = cache[program.bundle]
        version = f"{program.bundle}@{revision[:12]}" if document is not None else None
        scopes[program.id] = bundle_scope(program, document, corpus, version)
    return scopes


CHECKLIST_SCHEMA = "axiom-encode/program-checklist/v1"


def apply_checklist(scope: ProgramScope, card: dict) -> ProgramScope:
    """Rung 1 of the scope ladder: a program checklist replaces its layers.

    ``card`` is the JSON of ``axiom-encode program-checklist``. Each
    jurisdiction it covers gets the checklist's units to encode (excluded
    units are out) and its documents not ingested; the other layers keep
    their bundle scope. The scope basis then names the checklist.
    """
    if card.get("schema") != CHECKLIST_SCHEMA:
        raise ValueError(f"checklist: schema must be {CHECKLIST_SCHEMA}")
    # The card's program segment must equal the configured program id
    # (``us-az/snap`` is scope for ``snap``); there is no alias table.
    if str(card.get("program") or "").rsplit("/", 1)[-1] != scope.program:
        raise ValueError(
            f"checklist: a checklist of {card.get('program')!r} is not scope for {scope.program!r}"
        )
    section = card["scope"]
    covered = set(section.get("layers") or [])
    units: dict[str, set[str]] = {}
    for item in section["unit_list"]:
        code = item["citation"].split("/", 1)[0]
        covered.add(code)
        if item["class"] != "excluded":
            units.setdefault(code, set()).add(item["citation"])
    program_code = str(card["program"]).split("/", 1)[0]
    without_text: dict[str, list[str]] = {}
    for document in section.get("documents_without_text") or []:
        without_text.setdefault(document.split("/", 1)[0], []).append(document)
    for code in sorted(covered):
        # bundle screener keys carry no path: they stay with the program's layer
        missing = (
            list(section.get("documents_not_ingested") or [])
            if code == program_code
            else []
        ) + without_text.get(code, [])
        scope.layers[code] = LayerScope(code, units.get(code, set()), missing)
    # a layer the checklist does not cover keeps its units, and gains the
    # checklist's documents without text under it
    for code, documents in sorted(without_text.items()):
        if code not in covered:
            layer = scope.layers.setdefault(code, LayerScope(code))
            layer.not_ingested = list(layer.not_ingested) + documents
    scope.basis = (
        "checklist" if scope.basis == "unknown" else f"checklist+{scope.basis}"
    )
    scope.scope_version = f"{scope.scope_version or '-'}; checklist {card['program']}@{card['rulespec_ref'][:12]}"
    return scope
