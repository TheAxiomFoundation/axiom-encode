"""Derive the membership of a package. Nobody maintains the unit list by hand.

    units of a package =
        rows of the pinned corpus under the in-scope documents that the
        program bundle (``manifests/program-bundles/<program>.yaml`` in the
        corpus checkout) lists for the jurisdiction
      - units that are already on the RuleSpec main checkout
        (the module file exists, or a module cites the unit, a parent of it
        or a part of it; a parent or a part counts only when a module that
        names it has rules, see ``has_rules``)

A unit with an open candidate pull request stays in the list with
``open_pr`` set, so the queue shows it as a candidate and never hands it out.

All inputs are local checkouts and one JSON file. The build makes no network
call and no model call.
"""

from __future__ import annotations

import bisect
import json
import re
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.model import QueueError

MIN_SOURCE_CHARS = 150
MAX_SOURCE_CHARS = 3000
COMPUTATION_PARTS = frozenset({"Income", "Deductions", "Benefit amount", "Assets"})

_SKIP_HEADING = re.compile(
    r"^(Legal Authorit|Examples?$|Table of Contents|Contents$|Index$|Revision"
    r"|Quick Access)",
    re.I,
)
_MONEY_OR_PERCENT = re.compile(r"\$\s?\d|\d\s?%|percent", re.I)
_RULESPEC_FORMAT = re.compile(r"^format:\s*rulespec/", re.M)
_CITATION = re.compile(r"corpus_citation_path:\s*[\"']?([^\s\"']+)")
_CITATION_BLOCK = re.compile(r"corpus_citation_paths:\s*\n((?:\s*-\s*\S+\n?)+)")
_CITATION_ITEM = re.compile(r"-\s*[\"']?([^\s\"']+)")
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _plain(text: Any) -> str:
    """One line of printable text for a queue document."""

    cleaned = "".join(ch if ch.isprintable() else " " for ch in str(text or ""))
    return " ".join(cleaned.split())[: model.MAX_TEXT]


def load_bundle(corpus_root: Path, program: str) -> dict[str, Any]:
    path = corpus_root / "manifests" / "program-bundles" / f"{program}.yaml"
    if not path.is_file():
        raise QueueError(f"the corpus checkout has no program bundle for {program!r}")
    try:
        bundle = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise QueueError(
            f"program bundle {program!r} cannot be read: {error}"
        ) from None
    if not isinstance(bundle, dict) or not isinstance(bundle.get("layers"), list):
        raise QueueError(f"program bundle {program!r} has no layers")
    return bundle


def in_scope_documents(
    bundle: dict[str, Any], jurisdiction: str
) -> list[dict[str, Any]]:
    """The in-scope documents of one jurisdiction layer, one entry per key."""

    documents: dict[str, dict[str, Any]] = {}
    for layer in bundle["layers"]:
        if layer.get("jurisdiction") != jurisdiction:
            continue
        for value in layer.values():
            if not isinstance(value, list):
                continue
            for document in value:
                if not isinstance(document, dict) or "key" not in document:
                    continue
                entry = documents.setdefault(document["key"], dict(document))
                if document.get("scope") == "in":
                    entry["scope"] = "in"
    return [d for d in documents.values() if d.get("scope") == "in"]


def index_corpus(
    corpus_root: Path, jurisdictions: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """Index the provision rows of the given jurisdictions. No body is kept."""

    provisions = corpus_root / "data" / "corpus" / "provisions"
    index: dict[str, dict[str, Any]] = {}
    for jurisdiction in sorted(set(jurisdictions)):
        directory = provisions / jurisdiction
        if not directory.is_dir():
            continue
        for file in sorted(directory.rglob("*.jsonl")):
            with file.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    citation = row.get("citation_path")
                    if not isinstance(citation, str):
                        continue
                    body = row.get("body") or ""
                    index[citation] = {
                        "chars": len(body),
                        "heading": (row.get("heading") or "")[:80],
                        "money": bool(_MONEY_OR_PERCENT.search(body)),
                    }
    return index


def has_rules(document: Any) -> bool:
    """Whether a loaded RuleSpec module has at least one rule.

    A module has zero rules when it is a mapping and its top-level ``rules``
    is missing, ``null`` or an empty list. Nothing else counts: ``status``
    (also ``deferred``), ``module.deferred_outputs``, ``inputs`` and
    ``imports`` are not rules. Every other value (a list with any entry, a
    mapping, a text) has rules, and so does a document that is not a
    mapping (fail closed: the module keeps blocking the units above and
    below its citation).
    """

    if not isinstance(document, dict):
        return True
    rules = document.get("rules")
    return not (rules is None or (isinstance(rules, list) and not rules))


def at_own_target(path: str, citations: Iterable[str]) -> bool:
    """Whether the module file ``path`` is the target path of every citation
    it names (``model.target_path``), and it names one at least.

    A zero-rule module counts as empty only there. One at another path (it
    cites a broader or a narrower citation than its file) keeps the tree
    rule: its file blocks the unit at its own path (``target in
    main_modules``), which the attempt list of its citation would not do
    (fail closed). A citation with no target path is not at it.
    """

    named = list(citations)
    if not named:
        return False
    for citation in named:
        try:
            if model.target_path(citation) != path:
                return False
        except QueueError:
            return False
    return True


def scan_rulespec_landed(rulespec_root: Path) -> tuple[set[str], set[str], set[str]]:
    """Module files, cited corpus paths, and the cited paths that only
    modules with zero rules name (``empty``), of a RuleSpec checkout.

    A path is in ``empty`` only when every module whose text names it has
    zero rules (:func:`has_rules`) and sits at the target path of every
    citation it names (:func:`at_own_target`). A module that is not valid
    YAML counts as one with rules (fail closed).
    """

    modules: set[str] = set()
    cited: set[str] = set()
    with_rules: set[str] = set()
    for file in sorted(rulespec_root.rglob("*.yaml")):
        relative = file.relative_to(rulespec_root)
        if relative.parts[0].startswith(".") or file.name.endswith(".test.yaml"):
            continue
        text = file.read_text(errors="replace")
        if not _RULESPEC_FORMAT.search(text):
            continue
        modules.add(relative.as_posix())
        named = {match.group(1) for match in _CITATION.finditer(text)}
        for block in _CITATION_BLOCK.finditer(text):
            named.update(_CITATION_ITEM.findall(block.group(1)))
        cited.update(named)
        try:
            document = yaml.load(text, Loader=_LOADER)  # noqa: S506 - safe loader
        except yaml.YAMLError:
            document = None
        if has_rules(document) or not at_own_target(relative.as_posix(), named):
            with_rules.update(named)
    return modules, cited, cited - with_rules


def scan_rulespec(rulespec_root: Path) -> tuple[set[str], set[str]]:
    """Module files and cited corpus paths of a RuleSpec checkout."""

    modules, cited, _empty = scan_rulespec_landed(rulespec_root)
    return modules, cited


def open_pr_paths(open_prs: list[dict[str, Any]]) -> dict[str, int]:
    """Primary RuleSpec path -> lowest open pull request that touches it.

    ``open_prs`` is the output of
    ``gh pr list --state open --json number,files`` on the RuleSpec repo.
    """

    paths: dict[str, int] = {}
    for pull in open_prs:
        number = int(pull["number"])
        for file in pull.get("files") or []:
            path = file.get("path", "")
            if path.endswith(".yaml") and not path.endswith(".test.yaml"):
                paths[path] = min(number, paths.get(path, number))
    return paths


def _under(sorted_paths: list[str], document: str) -> list[str]:
    rows = []
    start = bisect.bisect_left(sorted_paths, document)
    if start < len(sorted_paths) and sorted_paths[start] == document:
        rows.append(document)
    prefix = document + "/"
    position = bisect.bisect_left(sorted_paths, prefix)
    while position < len(sorted_paths) and sorted_paths[position].startswith(prefix):
        rows.append(sorted_paths[position])
        position += 1
    return rows


def _on_main(
    citation: str,
    cited: set[str],
    sorted_cited: list[str],
    empty: AbstractSet[str] = frozenset(),
) -> bool:
    """The unit is on main: a module cites it, or a module with rules cites
    a parent or a part of it.

    A cited path in ``empty`` (only modules with zero rules name it) keeps
    its own unit off the queue, never the units above or below it.
    """

    if citation in cited:
        return True
    parts = citation.split("/")
    for n in range(len(parts) - 1, 2, -1):
        parent = "/".join(parts[:n])
        if parent in cited and parent not in empty:
            return True
    prefix = citation + "/"
    position = bisect.bisect_left(sorted_cited, prefix)
    while position < len(sorted_cited) and sorted_cited[position].startswith(prefix):
        if sorted_cited[position] not in empty:
            return True
        position += 1
    return False


def derive_package(
    program: str,
    jurisdiction: str,
    *,
    bundle: dict[str, Any],
    corpus_index: dict[str, dict[str, Any]],
    main_modules: set[str],
    main_cited: set[str],
    open_prs: dict[str, int],
    now: datetime,
    inputs: dict[str, Any],
    main_empty: AbstractSet[str] = frozenset(),
) -> dict[str, Any]:
    """The units document of one package. ``main_empty``: the cited paths
    that only modules with zero rules name (:func:`scan_rulespec_landed`)."""

    package = model.package_id(program, jurisdiction)
    documents = in_scope_documents(bundle, jurisdiction)
    sorted_paths = sorted(corpus_index)
    sorted_cited = sorted(main_cited)
    held = 0
    missing: list[str] = []
    on_main: set[str] = set()
    candidates: dict[str, dict[str, Any]] = {}
    for document in documents:
        root = document.get("citation_path")
        rows = (
            [p for p in _under(sorted_paths, root) if corpus_index[p]["chars"] > 0]
            if root
            else []
        )
        if not rows:
            missing.append(_plain(document["key"]) or "unnamed")
            continue
        held += 1
        sized = {
            p
            for p in rows
            if MIN_SOURCE_CHARS <= corpus_index[p]["chars"] <= MAX_SOURCE_CHARS
        }
        for citation in rows:
            # Documents can overlap: count and list each unit once.
            if citation not in sized or citation in candidates or citation in on_main:
                continue
            parts = citation.split("/")
            # Keep the largest unit: skip a row whose parent is itself a unit.
            if any("/".join(parts[:n]) in sized for n in range(len(parts) - 1, 2, -1)):
                continue
            row = corpus_index[citation]
            if _SKIP_HEADING.search(row["heading"].strip()):
                continue
            try:
                # The target path is computed, used here and not stored: the
                # queue computes it again from the citation at each claim.
                target = model.target_path(citation)
            except QueueError:
                continue
            if target in main_modules or _on_main(
                citation, main_cited, sorted_cited, main_empty
            ):
                on_main.add(citation)
                continue
            unit = {
                "citation": citation,
                "part": _plain(document.get("part")),
                "heading": _plain(row["heading"]),
                "source_chars": row["chars"],
                "money_or_percent": row["money"],
            }
            try:
                unit["document"] = model.check_citation(root)
            except QueueError:
                pass
            if target in open_prs:
                unit["open_pr"] = open_prs[target]
            candidates[citation] = unit
    ordered = sorted(
        candidates.values(),
        key=lambda u: (
            not u["money_or_percent"],
            u["part"] not in COMPUTATION_PARTS,
            not 300 <= u["source_chars"] <= 2500,
            u["citation"],
        ),
    )
    for rank, unit in enumerate(ordered, start=1):
        unit["rank"] = rank
    result: dict[str, Any] = {
        "schema": model.UNITS_SCHEMA,
        "package": package,
        "built_at": model.format_time(now),
        "inputs": inputs,
        "documents": {
            "in_scope": len(documents),
            "held": held,
            "missing": sorted(missing),
        },
        "on_main": len(on_main),
        "units": ordered,
    }
    if not documents:
        result["blocked"] = (
            f"program bundle: no in-scope document for {jurisdiction} in the "
            f"{program} bundle; add the documents to the bundle in axiom-corpus"
        )
    elif not held:
        result["blocked"] = (
            f"corpus: none of the {len(documents)} in-scope documents is in the "
            "pinned corpus release; a release that holds them and a pin move "
            "unblock it"
        )
    return result
