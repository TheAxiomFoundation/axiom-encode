"""Dry-run check: can a signed manifest's source attestation carry to a new release?

The guard requires ``source_attestation.corpus_release`` (and its content and
selector digests) to equal the repository's pinned release exactly. A corpus
pin move therefore turns every signed manifest into a finding, even when the
new release serves the same source bytes. This module answers, per manifest,
whether a weaker statement still holds after the move:

    everything the corpus resolver supplied for the unit (the unit object,
    including amendment discovery), every reference that validation resolves
    for the module (route, text and files), the probe paths and the
    execution adapters' fixed rows are byte-identical in the new release B
    and resolve there as they did in the attested release A.

It does NOT prove what a generation agent read outside the resolver: the
Codex sandbox (``workspace-write``) and Claude's Read tool can open corpus
files that no resolver call recorded. No rule of this module, including the
earlier same-title margin, covers such reads.

It does NOT verify manifest signatures (the guard does). It checks the
release objects' signatures, and from them:

1. A is one of the supplied verified release objects, and the attestation's
   release identity and provisions digests match it.
2. B holds the unit's provisions artifact at the attested sha256.
3. Closure: for every ``(jurisdiction, document_class)`` pair of the unit, of
   its component rows, of every corpus citation in the module files that the
   manifest binds by sha256 (proof atoms, interpretation sources,
   ``source_verification``), of every module that they import or that a
   ``restates``, ``sets`` or ``delegates`` record of theirs points to, with
   what that one imports or points to in turn, and of every corpus path that
   validation looks up for the modules' imports (only imports of stub modules,
   and stub modules themselves, are corpus lookups), each provisions artifact
   that A held for the pair is in B at the same sha256. With both corpora
   (rule 4), a closed-pair file that
   changed, left or was replaced is admitted instead when no row of it, in A
   or in B, is a reference, an ancestor of one or a descendant of one, and
   every reference resolves identically, or when rule 5 proves it and its
   successor row by row. A row is an ancestor of another by the steps of its
   path, by its number in a flat list of one regulation document in one file
   (the number that the row prints, or else the last part of its path: ``4.407``
   above ``4.407.3``, but not ``4.40`` above ``4.407``; ``surrounding_context``
   compares the numbers), or because the lower row names it as its
   ``parent_citation_path`` (``_Lineage``).
4. Resolution in materialized corpora of both A and B: the unit, every cited
   path and every import candidate resolve identically in A and B (same
   route, same text, same rows in artifacts byte-identical in both); the
   unit's A resolution equals the manifest's attestation; for a unit that is a
   block of a manual page, the page's other blocks that have their own text
   (``surrounding_context.page_blocks``) have the same numbers, headings and
   text in both, however long the page is; the unit's amendment
   context (documents and request) is absent in both or identical in both, and
   every amendment document resolves identically; and no row of an unchanged
   closed-pair artifact or of a successor file (rule 5) names another scope
   that only one of the two releases has (a dormant row: only a release that
   lists the scope reads it).
5. Successor file (rule 4 required): when the attested unit file is not in B,
   the unit is re-resolved in B by its requested citation. It carries only
   when the file it resolves to is a successor proven by the two signed
   releases (same jurisdiction and document class, a file A did not hold,
   the attested file absent from B), the two unit rows sit at
   self-consistent locations in their own files and cite byte-identical
   source document artifacts, no other provisions file of the pair in B
   holds the row's citation and the successor holds it once, every digest
   the same-file carry compares is equal (citation, text, source, the signed
   generation input, the whole unit object), with only the row's location in
   its own file masked, and every row of either file in a reference's lineage
   has an identical twin in the other, whose source document is an artifact
   with the same bytes (``_other_source_documents``). Each failed condition is
   refused with a ``SuccessorRefusal`` code. Components must still be
   byte-identical.
   The same proof holds for every citation of the module files that the
   manifest binds (``_cited_successor``), in the unit's own file or in another
   one: when the file it reads left B, every row the reading takes from that
   file must be proven against one successor file, the reading must be the same
   at the same relative place, and the lineage rows of the two files must be
   twins. Every row of the reading counts as a reference there, also one beside
   a text that is cut out of a row above it. A cited text composed of several
   rows may move, unlike the unit's own. One file takes the place of one: cited
   texts of one file that went to two, or of two files that went to one, refuse.
   Amendment documents, import candidates and probe paths get no such proof of
   their own.
   A replaced file that holds no cited text gets no proof either: with a row
   above or below one, it is refused (rule 3).

6. Earlier release (guard only, ``_earlier_release``): the guard's carry is
   opened for the protected base pin A. A manifest attested to another
   release R is classified against R instead when R's signed object is in
   the corpus tree and verifies with the same keyring, R was signed before A,
   the selector files at the axiom-corpus commit that A's object signs lead
   from A to R by declared predecessors and have the two signed selector
   digests (``corpus_selector_lineage``; description prose only, the
   lineage baseline file is not read, so a succession recorded only there
   ends the chain), and the protected base commit holds the manifest byte for
   byte. Rules 1 to 5 and 7 then apply between R and B unchanged.
7. Named sections (rule 4 required, ``_named_section_reasons``): the texts of
   the unit, of its cited texts, import candidates and amendment documents can
   name a section of the U.S. Code or of a federal rule that the module does not
   cite ("section 62 of title 26", "7 CFR 273.2(i)", "sections 1071 through
   1078"). Each such section in a file that only one of the two releases has is
   read in both, and its words must be the same; white space and headings do not
   count. A section is the same law when its rows rest on publisher's files with
   the same signed bytes in both releases, and a row that only one release has on
   the file of the nearest row above it in the other. Each paragraph that the
   text names, with the words that lead to it, is compared when both releases give
   it, or when it stands at the same place in an older release that holds the
   section as one text only; the whole section otherwise. Two texts of a section
   that are a pair of :mod:`axiom_encode.reviewed_section_changes` are the same
   law. A number without a title counts in every title, and a section of a public
   law in none. Of a section that A has in part, every row that A has must
   have its words in B; of one that A has but does not give as one text, B must
   have no new words either. A name in the text of an amending act counts when the
   unit's own section does not print the same section and title too: the act
   prints all that it adds to the section, and the unit reads its own part.

Only a verdict ``carried`` with ``resolution_checked: true`` is a carry proof
(the guard accepts nothing else). Without both corpora the classifier checks
rules 1 to 3 only: it does not compare the unit object, the derived probe
paths or the execution adapters' fixed rows, so a ``carried`` with
``resolution_checked: false`` is a triage result, not a proof.

Rule 4 is mandatory when B adds a scope to any closed pair: an added scope can
shadow a citation, re-split a section, add an amendment, activate a dormant
row or add a descendant to a composed container, all without changing an
artifact of A. Without both corpora such an attestation is
``not-verifiable``. Only when B adds nothing to the closed pairs may rules 1
to 3 alone give ``carried`` (with ``resolution_checked: false``).

Nothing calls this module from validation. ``axiom-encode
corpus-attestation-carry`` prints the verdicts and writes no file of the
RuleSpec repository. In a lock-file corpus checkout, loading a release places
verified provisions files the checkout's locks pin, as ``corpus-fetch`` does;
a plain materialized corpus is only read. A guard that adopts the rule must
verify A with the organization's trust root only (the retired release key for
A only, never for B), fetch A by the manifest's name and content sha256, and
read any list of admissible releases from the protected base. The carry is
limited to toolchain changes and an optional verified waiver ledger transition.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import sys
import tomllib
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml
from yaml.nodes import MappingNode

from axiom_encode import validation_waivers
from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.corpus_release import (
    RELEASE_OBJECT_PUBLIC_KEY_ENV,
    CorpusReleaseObjectError,
    VerifiedCorpusReleaseObject,
    verify_release_object,
)
from axiom_encode.corpus_selector_lineage import (
    SELECTOR_DIRECTORY,
    LineageError,
    prove_earlier_release,
)
from axiom_encode.reviewed_section_changes import is_reviewed_change
from axiom_encode.source_hash import RuleSpecScanError, _compose_bounded_yaml

RELEASE_IDENTITY_FIELDS = (
    "corpus_release",
    "corpus_release_content_sha256",
    "corpus_release_selector_sha256",
)
DOCUMENT_CLASSES = frozenset(
    {
        "district-plan",
        "statute",
        "regulation",
        "guidance",
        "policy",
        "manual",
        "form",
        "rulemaking",
        "other",
    }
)
_PROVISIONS_PREFIX = "data/corpus/provisions/"
_PROVISIONS_SUFFIX = ".jsonl"
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_RULESPEC_BYTES = 10 * 1024 * 1024
_MAX_RELEASE_OBJECT_BYTES = 64 * 1024 * 1024
_MAX_PROVISIONS_BYTES = 512 * 1024 * 1024
_ATTESTATION_LOCATIONS = ("", "retired_manifest", "replacement_manifest")
_YAML_SUFFIXES = (".yaml", ".yml")
_TEST_SUFFIXES = (".test.yaml", ".test.yml")


GUARD_CARRY_CANNOT_INSPECT = declare_check(
    "guard:attestation-carry/cannot-inspect",
    title="The attestation carry cannot inspect the checkout",
    requires=(
        "When the carry switch is on or unreadable, every Git read of the carry "
        "succeeds through the trusted Git wrapper."
    ),
    why=(
        "A refused or failed Git read leaves the carry undecided; running the "
        "guard as if the carry were off would hide that refusal."
    ),
    fix=(
        "Repair the checkout or the trusted Git wrapper so that the carry reads "
        "succeed, then rerun the guard."
    ),
    cause="infra",
    gate="ci",
    site="axiom_encode/cli.py:guard_generated_change_issues",
)

GUARD_CARRY_PINS_DIFFER = declare_check(
    "guard:attestation-carry/pins-differ",
    title="What a signed manifest rests on differs between two corpus pins",
    requires=(
        "When the corpus pin moves under the carry switch, a manifest that names "
        "neither pin carries to the new pin, or everything it rests on reads the "
        "same at both pins: its unit, the instruments that amend the unit, and "
        "every text that its files and their imports cite."
    ),
    why=(
        "A signed module speaks for the texts it was encoded from. A text that "
        "differs at the new pin, or that cannot be compared, leaves the module "
        "without that evidence."
    ),
    fix=(
        "Move the corpus pin in a change of its own, so that the two pins can be "
        "compared. When a text differs, pin a release that holds it unchanged."
    ),
    cause="source_corpus",
    gate="ci",
    site="axiom_encode/corpus_attestation_carry.py:guard_pin_move_issues",
)


class CarryStatus(str, Enum):
    """The verdict for one attestation against the new release."""

    CURRENT = "current"
    CARRIED = "carried"
    NOT_VERIFIABLE = "not-verifiable"
    UNIT_CHANGED = "unit-changed"
    UNIT_MISSING = "unit-missing"
    CONTEXT_CHANGED = "context-changed"
    NOT_IN_LINEAGE = "not-in-lineage"
    MALFORMED = "malformed"
    NO_ATTESTATION = "no-attestation"


@dataclass(frozen=True)
class ResolvedUnitEvidence:
    """What resolving the requested unit citation in one release produced."""

    attestation: Mapping[str, Any]
    generation_input_sha256: str
    has_amendment_context: bool
    # Everything the encoder reads besides the unit body: the discovered
    # amendment documents (citation, title, date, metadata, body, tier, role)
    # and the amendment request, in a canonical form; None when unknown.
    amendment_context: str | None = None
    amendment_citations: tuple[str, ...] = ()
    # local_corpus_row_is_repealed for the requested path; None when not read.
    repealed: bool | None = None
    # Digest of the whole resolved unit object the encoder receives (body,
    # metadata, rows, amendments, request) with the release identity masked.
    unit_digest: str | None = None
    # The same digest with the row's location in its own provisions file also
    # masked (``relocated_unit_object_digest``); None when unknown.
    relocated_unit_digest: str | None = None
    # The other blocks of the unit's manual page in page order: each path with
    # the digest of its heading and text. Empty when there are none, None when
    # not read.
    page_blocks: tuple[tuple[str, str], ...] | None = None


@dataclass(frozen=True)
class ResolvedCitationEvidence:
    """How one cited path resolved in one release, and from which files."""

    files: tuple[tuple[str, str], ...]
    route: tuple[str, ...] = ()
    text_sha256: str = ""
    # local_corpus_row_is_repealed for the path; None when not read.
    repealed: bool | None = None


@dataclass(frozen=True)
class CorpusView:
    """Resolution of one verified release over one materialized corpus."""

    unit: Callable[[str], ResolvedUnitEvidence]
    citation: Callable[[str], ResolvedCitationEvidence]
    row_scopes: Callable[[str], frozenset[str]]
    # Citation paths of every row of one provisions file; None when unknown.
    row_citations: Callable[[str], frozenset[str]] | None = None
    # local_corpus_row_is_repealed at any path; None when unknown.
    repealed: Callable[[str], bool] | None = None
    # Every row object of one provisions file, in file order; None when unknown.
    row_records: Callable[[str], tuple[Mapping[str, Any], ...]] | None = None
    # ``_row_links`` of one provisions file; None when unknown: then only the
    # steps of a path show which row stands above another.
    row_links: Callable[[str], Mapping[str, frozenset[str]]] | None = None
    # The text at any path, as ``citation`` reads it; None when unknown.
    text: Callable[[str], str] | None = None
    # The signed sha256 of the publisher's file at a row's ``source_path``, None
    # when the release does not hold it; the field is None when unknown.
    source_sha256: Callable[[object], str | None] | None = None


class UnverifiableReference(ValueError):
    """A read the carry cannot model or see; the entry is ``not-verifiable``."""


NOT_VERIFIABLE_PREFIX = "not-verifiable: "


def problems_verdict(problems: Sequence[str]) -> "CarryVerdict":
    """``not-verifiable`` when every problem is unverifiable, else ``malformed``."""

    if problems and all(NOT_VERIFIABLE_PREFIX in problem for problem in problems):
        return CarryVerdict(CarryStatus.NOT_VERIFIABLE, tuple(problems))
    return CarryVerdict(CarryStatus.MALFORMED, tuple(problems))


class CitationNotFound(ValueError):
    """A cited path that the release does not hold at all."""


@dataclass(frozen=True)
class CarryVerdict:
    status: CarryStatus
    reasons: tuple[str, ...] = ()
    resolution_checked: bool = False
    pair_gained_scopes: tuple[str, ...] = ()
    # The new release's provisions file when the unit carried from a
    # successor file (rule 5); None for a same-file carry or a refusal.
    successor_file: str | None = None
    # (attested file, successor file) of every citation that carried from a
    # successor of its own file (rule 5); empty for a refusal.
    cited_successor_files: tuple[tuple[str, str], ...] = ()


class SuccessorRefusal(str, Enum):
    """Why a unit whose attested provisions file left B does not carry (rule 5).

    Every refusal reason of rule 5 starts with one of these codes.
    """

    NEEDS_BOTH_CORPORA = "successor-needs-both-corpora"
    NOT_IN_LINEAGE = "successor-not-in-lineage"
    LOCATION_INCONSISTENT = "successor-location-inconsistent"
    SOURCE_DOCUMENT_DIFFERS = "successor-source-document-differs"
    AMBIGUOUS = "successor-ambiguous"
    CITATION_DIFFERS = "successor-citation-differs"
    TEXT_DIFFERS = "successor-text-differs"
    INPUT_DIGEST_DIFFERS = "successor-input-digest-differs"
    UNIT_OBJECT_DIFFERS = "successor-unit-object-differs"
    LINEAGE_ROWS_DIFFER = "successor-lineage-rows-differ"


def _successor_reason(code: SuccessorRefusal, detail: str) -> str:
    return f"{code.value}: {detail}"


def _scope_pair(provision_file: object) -> tuple[str, str] | None:
    """Return ``(jurisdiction, document_class)`` of a canonical provisions path."""

    if not isinstance(provision_file, str):
        return None
    if not provision_file.startswith(_PROVISIONS_PREFIX):
        return None
    if not provision_file.endswith(_PROVISIONS_SUFFIX):
        return None
    parts = provision_file[len(_PROVISIONS_PREFIX) : -len(_PROVISIONS_SUFFIX)]
    components = parts.split("/")
    if len(components) != 3 or any(not item for item in components):
        return None
    if components[1] not in DOCUMENT_CLASSES:
        return None
    return components[0], components[1]


def _citation_pair(citation_path: object) -> tuple[str, str] | None:
    """Return the pair of an exact canonical corpus citation path, else None."""

    from axiom_encode.corpus_resolver import (
        InvalidCorpusCitationError,
        require_canonical_corpus_citation_path,
    )

    if not isinstance(citation_path, str):
        return None
    try:
        if require_canonical_corpus_citation_path(citation_path) != citation_path:
            return None
    except (InvalidCorpusCitationError, ValueError):
        return None
    components = citation_path.split("/")
    if len(components) < 2 or components[1] not in DOCUMENT_CLASSES:
        return None
    return components[0], components[1]


def _provisions_by_path(release: VerifiedCorpusReleaseObject) -> dict[str, str]:
    return {
        artifact.path: artifact.sha256
        for artifact in release.artifacts
        if artifact.artifact_class == "provisions"
    }


def _scopes_in_pairs(
    release: VerifiedCorpusReleaseObject, pairs: set[tuple[str, str]]
) -> set[str]:
    return {
        f"{scope.jurisdiction}/{scope.document_class}/{scope.version}"
        for scope in release.scopes
        if (scope.jurisdiction, scope.document_class) in pairs
    }


def _attested_files(attestation: Mapping[str, Any]) -> list[tuple[str, str]] | None:
    """Return every ``(provision_file, sha256)`` the attestation binds."""

    files: list[tuple[str, str]] = []
    path = attestation.get("provision_file")
    digest = attestation.get("provision_file_sha256")
    row = attestation.get("row")
    if not isinstance(path, str) or not isinstance(digest, str):
        return None
    if not isinstance(row, Mapping):
        return None
    if row.get("provision_file") != path or row.get("provision_file_sha256") != digest:
        return None
    files.append((path, digest))
    components = attestation.get("component_rows", [])
    if not isinstance(components, list):
        return None
    for component in components:
        if not isinstance(component, Mapping):
            return None
        component_path = component.get("provision_file")
        component_digest = component.get("provision_file_sha256")
        if not isinstance(component_path, str) or not isinstance(component_digest, str):
            return None
        files.append((component_path, component_digest))
    return files


def _without_identity(attestation: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in attestation.items()
        if key not in RELEASE_IDENTITY_FIELDS
    }


def _plain(value: object, depth: int = 0) -> object:
    """A JSON-ready copy of a resolved object (dataclasses, mappings, sequences)."""

    import dataclasses as _dataclasses

    if depth > 64:
        raise ValueError("resolved object is nested too deeply")
    if _dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{
                item.name: _plain(getattr(value, item.name), depth + 1)
                for item in _dataclasses.fields(value)
            },
        }
    if isinstance(value, Mapping):
        return {str(key): _plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, frozenset, set)):
        items = [_plain(item, depth + 1) for item in value]
        return sorted(items, key=repr) if isinstance(value, (set, frozenset)) else items
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        return {
            "__type__": type(value).__name__,
            **{key: _plain(item, depth + 1) for key, item in vars(value).items()},
        }
    return repr(value)


# The release identity of a resolved unit, by key: the only values allowed to
# differ between two releases whose unit resolves identically.
_UNIT_IDENTITY_KEYS = {
    ("resolved_source",): (
        "release_name",
        "release_content_sha256",
        "release_selector_sha256",
    ),
    ("resolved_source", "selected_record"): (
        "release_name",
        "release_content_sha256",
        "release_selector_sha256",
    ),
    ("source_attestation",): RELEASE_IDENTITY_FIELDS,
}


def unit_object_digest(resolved: Any) -> str:
    """Digest of the whole resolved unit with only its release identity masked.

    The nine identity fields are masked by key; any other value, including a
    body or metadata string that happens to contain a release name or digest,
    is kept, so a change there changes the digest.
    """

    plain = _plain(resolved)
    if isinstance(plain, dict):
        for path, keys in _UNIT_IDENTITY_KEYS.items():
            node: object = plain
            for step in path:
                node = node.get(step) if isinstance(node, dict) else None
            if isinstance(node, dict):
                for key in keys:
                    if key in node:
                        node[key] = "<release identity>"
    text = json.dumps(plain, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Where a resolved unit records the location of its row in its own provisions
# file. Rule 5 masks these values, and only when they are self-consistent:
# the file is the unit's own file, the version is that file's scope version,
# and the source path lies under that version's source root.
_LOCATION_FILE_PATHS = (
    ("resolved_source",),
    ("resolved_source", "row"),
    ("resolved_source", "selected_record", "row"),
    ("source_attestation",),
    ("source_attestation", "row"),
)
_LOCATION_ROW_PATHS = (
    ("resolved_source", "row"),
    ("resolved_source", "selected_record", "row"),
    ("source_attestation", "row"),
)
_RELOCATED = "<location in its own provisions file>"


def _file_version(provision_file: str) -> str | None:
    """The scope version of a canonical provisions path, else None."""

    if _scope_pair(provision_file) is None:
        return None
    return provision_file[: -len(_PROVISIONS_SUFFIX)].rsplit("/", 1)[1]


def _file_scope(provision_file: str) -> str:
    """``<jurisdiction>/<class>/<version>`` of a canonical provisions path."""

    return provision_file[len(_PROVISIONS_PREFIX) : -len(_PROVISIONS_SUFFIX)]


def _source_root(provision_file: str) -> str | None:
    """``sources/<jurisdiction>/<class>/<version>/`` of a provisions path."""

    pair = _scope_pair(provision_file)
    version = _file_version(provision_file)
    if pair is None or version is None:
        return None
    return f"sources/{pair[0]}/{pair[1]}/{version}/"


def _relocate_row(row: dict[str, Any], provision_file: str, sha256: str) -> None:
    """Mask one row's self-consistent location in ``provision_file``, in place.

    A value that is not self-consistent is kept, so it makes the two sides
    differ. ``line_number``, ``record_id`` and ``id`` are positions and
    identifiers inside one file and are always masked; ``parent_id`` only
    when ``parent_citation_path`` names the parent (and is compared).
    """

    if row.get("provision_file") == provision_file:
        row["provision_file"] = _RELOCATED
    if row.get("provision_file_sha256") == sha256:
        row["provision_file_sha256"] = _RELOCATED
    if row.get("version") == _file_version(provision_file):
        row["version"] = _RELOCATED
    root = _source_root(provision_file)
    source_path = row.get("source_path")
    if root and isinstance(source_path, str) and source_path.startswith(root):
        row["source_path"] = _RELOCATED + "/" + source_path[len(root) :]
    for key in ("line_number", "record_id", "id"):
        if key in row:
            row[key] = _RELOCATED
    # A parent identifier is masked only when the row also names its parent
    # by citation path, which stays compared; otherwise it is compared.
    if "parent_id" in row and isinstance(row.get("parent_citation_path"), str):
        row["parent_id"] = _RELOCATED


def relocated_unit_object_digest(
    resolved: Any, provision_file: str, sha256: str
) -> str:
    """``unit_object_digest`` with the row's location in its own file masked.

    Two units with equal relocated digests differ at most in the release
    identity and in where their row sits in their own provisions file; body,
    metadata, citation, dates, amendments and request are compared whole.
    """

    plain = _plain(resolved)
    if isinstance(plain, dict):
        for path, keys in _UNIT_IDENTITY_KEYS.items():
            node: object = plain
            for step in path:
                node = node.get(step) if isinstance(node, dict) else None
            if isinstance(node, dict):
                for key in keys:
                    if key in node:
                        node[key] = "<release identity>"
        for path in _LOCATION_FILE_PATHS:
            node = plain
            for step in path:
                node = node.get(step) if isinstance(node, dict) else None
            if not isinstance(node, dict):
                continue
            if path in _LOCATION_ROW_PATHS:
                _relocate_row(node, provision_file, sha256)
            else:
                if node.get("provision_file") == provision_file:
                    node["provision_file"] = _RELOCATED
                if node.get("provision_file_sha256") == sha256:
                    node["provision_file_sha256"] = _RELOCATED
    text = json.dumps(plain, sort_keys=True, default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def adapter_fixed_paths() -> tuple[str, ...]:
    """Corpus paths the execution tier's adapters read for any module.

    ``scoped_execution.eligible_adapters`` resolves each adapter's fixed
    parent and guide rows whatever the module cites.
    """

    from axiom_encode.harness import capital_gift_capture, investment_adjustment_capture

    paths: set[str] = set()
    for module in (capital_gift_capture, investment_adjustment_capture):
        paths.update((module.PARENT, module.GUIDE))
    return tuple(sorted(paths))


def _probe(view: CorpusView, path: str) -> tuple[object, ...]:
    """Every outcome a validator read at ``path`` can see, as one value."""

    try:
        resolved: object = view.citation(path)
    except CitationNotFound:
        resolved = "absent"
    except Exception as exc:  # the same refusal in both releases is equal
        resolved = f"error: {type(exc).__name__}"
    if view.repealed is None:
        return (resolved, "status unknown")
    try:
        status: object = view.repealed(path)
    except Exception as exc:
        status = f"error: {type(exc).__name__}"
    return (resolved, status)


_SECTION_PATH = re.compile(
    r"(us/statute/\d+[a-z]?/(\d[\w-]*)|us/regulation/\d+[\w-]*/(\d+)/(\d[\w-]*))(?:/.+)?",
    re.I,
)
_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"))
_NUMBER = r"\d+(?:\.\d+)*[0-9A-Za-z]*(?:-\d+(?:\.\d+)*[0-9A-Za-z]*)*"
# The sections in "sections 1078, 1087e(q), or 1098e", "20 U.S.C. 1070 to 1087",
# "7 CFR 273.9 and 273.10" and "section 1071 of this title or 1070 of this title",
# without what is in brackets.
_TO = r"(?:through|thru|to)\b"
_JOINT = (
    r"(?:\s+notes?\b|\s*,?\s*et\s+seq\b\.?|\s*,\s*as\s+amended\b)?(?:"
    r"(?:\s*(?:[,;/&-]|\b(?:and|n?or|but\s+not|including|plus|as\s+well\s+as)\b"
    rf"|\b{_TO}))+"
    r"|\s+of\s+(?:(?:this|such|that|the)\s+(?:title|Code|Act)|title\s+\d+)"
    rf"(?:\s*,?\s*\b(?:and/or\b|n?or\b|and\b|{_TO})|\s*,(?=\s*\d[\w-]*\s+of\b))"
    r")\s*(?:§+\s*|sections?\s+)?"
)
# "7 CFR 273.2 and 42 U.S.C. 1396a" has no section 42, "§ 1(a), 108 Stat. 1450" no
# section 108.
_NO_TITLE = (
    r"(?!\d+\s*(?:U\.?\s*S\.?\s*C(?:ode)?(?![A-Za-z])"
    r"|C\.?\s*F\.?\s*R(?![A-Za-z])|Stat\.))"
)
_SECTIONS = re.compile(
    r"(?:§+|\bsec(?:tion|t)?s?(?![A-Za-z])\.?"
    r"|(?<![A-Za-z])(?:U\.?\s*S\.?\s*(?:Code\b|C\.?(?:\s*A\.?)?)"
    r"|United\s+States\s+Code\b|C\.?\s*F\.?\s*R\.?|I\.?\s*R\.?\s*C\.?))"
    rf"\s*({_NUMBER}(?:{_JOINT}{_NO_TITLE}{_NUMBER})*)",
    re.I,
)
# The title before a number ("42 U.S.C. 5304", "7 CFR § 273.2"), the paragraph
# behind it ("273.2(i)(4)(iii)") or the list of them ("273.2(j)(2)(v) and
# (4)(iii)(A)-(B)"), and the title behind both ("of title 42"). With a second
# paragraph in other words ("273.2(i) and paragraph (j)") the whole section counts.
# A section of a public law ("Pub. L. 103-286, § 1(a)") is none of the Code. "As
# amended by Public Law 117-2, section 62 of the Internal Revenue Code" is, and a
# public law has no section "273.2" or "1396a".
_LAW = r"Pub(?:lic|\.)\s*L(?:aw|\.)\s*(?:No\.\s*)?\d+-\d+"
_TITLE_BEFORE = (
    r"(?:\b(\d+)\s*(?:U\.?\s*S\.?\s*C|C\.?\s*F\.?\s*R)\b\.?\s*(?:§+\s*)?"
    rf"|(?<!by )\b({_LAW}),?\s*(?:(?:div(?:ision|\.)|title)\s+\w+,?\s*)*"
    r"(?:§+|sec(?:tion|\.))\s*(?=\d+(?![\w-]|\.\d)(?![^.;]{0,80}?"
    r"\b(?:title\s+\d|this\s+title|Code\b|I\.?\s?R\.?\s?C\b))))?"
)
_STEPS = r"(?:\(\w{1,5}\))+"
_NEXT = r"(?:\s*(?:[,;/&-]|\b(?:and|n?or|through|thru|to)\b))+\s*"
_PARAGRAPH = (
    rf"(?:\s?({_STEPS}(?:{_NEXT}{_STEPS})*)"
    r"(?!(?:[,;/&\s-]|and|n?or|through|thru|to|of\s+this\s+title"
    r"|(?:sub)*(?:section|paragraph|clause)s?)*\())?"
)
# "of title 4 of the Example Act" and "of title 4, Example Act" are no title of the
# Code; "of title 42, United States Code" is.
_NO_CODE = r"\s+of\b|,?\s+(?-i:(?!United\b|U\.)[A-Z])"
_TITLE_BEHIND = (
    rf"(?:(?:\s?\(\w{{1,5}}\))*\s+of\s+(?:title\s+(\d+)\b(?!{_NO_CODE})|({_LAW})))?"
)
_PLACE = re.compile(
    rf"{_TITLE_BEFORE}(?<![\w.-])({_NUMBER})(?![\w-]|\.\d){_PARAGRAPH}{_TITLE_BEHIND}",
    re.I,
)
# "1098e" and "273.2", which need no word before them.
_OWN_FORM = re.compile(
    r"(?<![\w.$])(?!\d+(?:st|nd|rd|th)\b)"
    r"(?:\d+[A-Za-z]{1,3}|\d+\.\d+[A-Za-z]{0,3})(?:-\d+[A-Za-z]{0,3})*(?!\w|\.\d)"
)

_LETTER_APART = re.compile(r"(?<![\w.$-])(\d{2,4})\s(o|ll?)(?![\w'])")


def _section_and_number(path: str) -> tuple[str, str] | None:
    """The section of the Code or of a federal rule that holds a path, and its
    number ("1098e", "685.209"); None for another text."""

    match = _SECTION_PATH.fullmatch(path.translate(_DASHES))
    if match is None:
        return None
    number = match[2] or f"{match[3]}.{match[4]}"
    return path[: match.end(1)], number.casefold()


def _shown(text: str) -> str:
    """A text without signs that do not show, and with plain letters and dashes."""

    if text.isascii():
        return text
    # A raised number ("1087²") and a space without width are no part of a word.
    text = "".join(
        " " if unicodedata.category(sign) == "No" or sign == "\u200b" else sign
        for sign in text
    )
    return "".join(
        sign
        for sign in unicodedata.normalize("NFKC", text)
        if unicodedata.category(sign) != "Cf"
    ).translate(_DASHES)


def _place(number: str) -> tuple[int, ...]:
    """Where a section stands in a range: 1098 for "1098e", (685, 209) for
    "685.209"."""

    return tuple(map(int, re.match(r"\d+(?:\.\d+)*", number).group().split(".")))


@functools.lru_cache(maxsize=4096)
def _sections_named(
    text: str,
) -> tuple[frozenset[tuple[str, str, str]], frozenset[tuple[tuple[int, ...], ...]]]:
    """The sections that a text names, and its ranges of them.

    Each place of a number gives the number, the steps of the paragraph that is
    named with it ("/i/4/iii") or of the list of them ("/j/2/v,/4/iii/A-/B"), and
    the title that is printed beside it, or "", or "law" for a section of a public
    law.

    A number with a letter ("1098e") or with a dot ("273.2") counts wherever it
    stands, a plain one only after a word or a sign for a section. A letter that is
    printed in italics can stand apart: "1396 o" counts as "1396o" and as "1396".
    """

    shown = _shown(text)
    named, ranges = _sections_printed(shown)
    joined = _LETTER_APART.sub(r"\1\2", shown)
    if joined != shown:
        more, between = _sections_printed(joined)
        named, ranges = named | more, ranges | between
    return named, ranges


def _steps(paragraphs: str) -> str:
    """ "/i/4/iii" for "(i)(4)(iii)", "/j/2/v,/4/iii/A-/B" for "(j)(2)(v) and
    (4)(iii)(A)-(B)"."""

    steps = ""
    for between, paragraph in re.findall(rf"([^(]*)({_STEPS})", paragraphs):
        if steps:
            steps += "-" if re.search(rf"-|\b{_TO}", between, re.I) else ","
        steps += "".join(f"/{step}" for step in re.findall(r"\w+", paragraph))
    return steps


def _kinds(step: str, level: int) -> set[str]:
    """What the mark of a paragraph can be: a number, a letter or a Roman number.
    The first level of a section has letters only."""

    kinds = set()
    if step.isdigit():
        kinds.add("number")
    elif len(step) == 1 or len({*step}) == 1 and step[0] not in "ivxIVX":
        kinds.add("letter")
    if level and re.fullmatch("[ivxIVX]+", step):
        kinds.add("roman")
    return {f"{kind}, capital" if step.isupper() else kind for kind in kinds}


def _sections_printed(
    shown: str,
) -> tuple[frozenset[tuple[str, str, str]], frozenset[tuple[tuple[int, ...], ...]]]:
    text = shown
    numbers = set(_OWN_FORM.findall(text))
    # "1071(a), (b), or (c), 1070" and "1071 (relating to loans) and 1070" are read
    # without what is in the brackets, and each bracket for itself without those in
    # it: "(as defined in section 62(a))". Then "1071 (or 1070)" without the signs,
    # but not the mark of a list: "section 1071; (2) other pay".
    marks = r"\((?:\d{1,2}|[A-Za-z]{1,5})\)"
    texts = [re.sub(r"[()]", " ", re.sub(marks, " ", text))]
    while True:
        texts += re.findall(r"\(([^()]*)\)", text)
        outer = re.sub(r"\([^()]*\)", " ", text)
        if outer == text:
            break
        text = outer
    texts.append(text)
    ranges = set()
    for match in (match for part in texts for match in _SECTIONS.finditer(part)):
        listed = re.sub(r"(?i)title\s+\d+", "", match[1])
        found = re.findall(_NUMBER, listed)
        numbers.update(found)
        for first, gap, last in zip(
            found, re.split(_NUMBER, listed)[1:], found[1:], strict=False
        ):
            if re.search(rf"-|\b{_TO}", gap, re.I):
                ranges.add((_place(first), _place(last)))
        for number in found:
            first, *rest = number.split("-")
            for last in rest:
                if last.isdigit() and "." in first:
                    # "273.1-9" ends in 273.9.
                    last = f"{first.rpartition('.')[0]}.{last}"
                elif first.isdigit():
                    # "1060-80" ends in 1080.
                    last = first[: -len(str(_place(last)[0]))] + last
                # "1396r-8" is one number.
                if _place(first) <= _place(last):
                    ranges.add((_place(first), _place(last)))
    listed_numbers = {number.casefold() for number in numbers}
    named = set()
    for before, law, number, paragraph, behind, of_law in _PLACE.findall(shown):
        if number.casefold() in listed_numbers:
            steps = _steps(paragraph)
            title = before or behind or ("law" if law or of_law else "")
            named.add((number.casefold(), steps, title))
    # A number whose place has another form ("7CFR273.2").
    lost = listed_numbers - {number for number, _steps, _title in named}
    named |= {(number, "", "") for number in lost}
    return frozenset(named), frozenset(ranges)


class _ReplacedSections:
    """The sections of the Code and of the federal rules in the files that only one
    of the two releases has, of every scope."""

    def __init__(
        self,
        files_a: Iterable[str],
        files_b: Iterable[str],
        kept: Iterable[str],
        view_a: CorpusView,
        view_b: CorpusView,
    ) -> None:
        self._kept_files = tuple(kept)
        self._kept: dict[str, tuple[dict[str, str], dict[str, str | None]]] | None = (
            None
        )
        self._views = (view_a, view_b)
        self._rows: dict[str, tuple[dict[str, str], dict[str, str]]] = {}
        # The signed publisher's file that each of these rows rests on.
        self._sources: dict[
            str, tuple[dict[str, str | None], dict[str, str | None]]
        ] = {}
        self._numbers: dict[str, set[str]] = {}
        self._differences: dict[str, str | None] = {}
        for side, (view, files) in enumerate(((view_a, files_a), (view_b, files_b))):
            for path in files:
                for row in view.row_records(path):
                    found = _section_and_number(str(row.get("citation_path")))
                    if found is None:
                        continue
                    section, number = found
                    self._numbers.setdefault(number, set()).add(section)
                    rows = self._rows.setdefault(section, ({}, {}))
                    rows[side][row["citation_path"]] = _words(row.get("body") or "")
                    sources = self._sources.setdefault(section, ({}, {}))
                    sources[side][row["citation_path"]] = self._source(view, row)

    def named(
        self,
        names: Iterable[tuple[str, str, str]],
        ranges: Iterable[tuple[tuple[int, ...], ...]],
    ) -> set[tuple[str, str]]:
        """Each section with one of these numbers, in the title that is named or
        else in any, or in a range, with the steps of its paragraphs."""

        found = {
            (section, paragraph)
            for number, paragraph, title in names
            for section in self._numbers.get(number, ())
            if title in ("", section.split("/")[2])
        }
        for number in self._numbers if ranges else ():
            place = _place(number)
            if any(
                len(first) == len(place) == len(last) and first <= place <= last
                for first, last in ranges
            ):
                found |= {(section, "") for section in self._numbers[number]}
        return found

    def difference(self, section: str, paragraph: str) -> str | None:
        """How the words differ between the releases; None when they are the same.

        White space and headings do not count. Each paragraph of a list is compared.
        One that one release does not give as a text of its own, and that does not
        stand in the older text of the whole section either, is compared with its
        section. Nothing differs when both releases took the section from the same
        publisher's file, or when its two texts are a reviewed pair
        (:mod:`axiom_encode.reviewed_section_changes`).
        """

        if self._same_source(section):
            return None
        if "," in paragraph or "-" in paragraph:
            listed = self._listed(section, paragraph)
            differences = (self.difference(section, one) for one in listed)
            return next(filter(None, differences), None)
        key = section + paragraph
        if key not in self._differences:
            self._differences[key] = self._compare(section, paragraph)
        return self._differences[key]

    def _same_source(self, section: str) -> bool:
        """Every row of the section rests on a file with the same signed bytes in
        both releases: the law is the same, only the copy of it can differ."""

        before, after = self._sources[section]
        if None in before.values() or set(before.values()) != set(after.values()):
            return False
        kept = self._kept_rows(section)[1]

        def source(row: str, rows: Mapping[str, str | None]) -> str | None:
            while row not in rows and "/" in row:
                row = row.rpartition("/")[0]
            return rows.get(row)

        # A section can rest on several files. A row that only one release has must
        # come from the file of the nearest row above it in the other one.
        return all(
            source(row, {**kept, **other}) == sha256
            for rows, other in ((after, before), (before, after))
            for row, sha256 in rows.items()
        )

    def _listed(self, section: str, paragraphs: str) -> set[str]:
        """The paragraphs of a list: "/j/2/v" and "/j/4/iii/A" for
        "/j/2/v,/4/iii/A", and the whole section when that is not clear.

        A later paragraph takes the place of a mark of its own kind in the one
        before it. Of a range the paragraph that holds both ends counts.
        """

        whole = {""}
        marks = re.split("([,-])", paragraphs)
        path = marks[0].split("/")[1:]
        listed = {marks[0]}
        for mark, paragraph in zip(marks[1::2], marks[2::2], strict=True):
            steps = paragraph.split("/")[1:]
            places = [
                [*path[:level], *steps]
                for level, step in enumerate(path)
                if _kinds(step, level) & _kinds(steps[0], level)
            ]
            # "(i)" can be a letter and a Roman number: then each must be there.
            if not places or (
                len(places) > 1
                and not all(
                    self._gives(1, f"{section}/{'/'.join(place)}") for place in places
                )
            ):
                return whole
            if mark == "-":
                if len(places) > 1 or places[0][:-1] != path[:-1]:
                    return whole
                listed.discard("".join(f"/{step}" for step in path))
                listed.add("".join(f"/{step}" for step in path[:-1]))
            else:
                listed |= {"".join(f"/{step}" for step in place) for place in places}
            # Behind a mark with two places the next one is not clear.
            path = places[0] if len(places) == 1 else []
        return listed

    def _gives(self, side: int, path: str) -> bool:
        try:
            return bool(self._views[side].text(path))
        except ValueError:
            return False

    def _compare(self, section: str, paragraph: str) -> str | None:
        path = section + paragraph
        texts: list[str | None] = []
        others: list[dict[str, str]] = []
        for view, rows in zip(self._views, self._rows[section], strict=True):
            try:
                # With the words that lead to a paragraph on each level above.
                leads = _leads(view, section, paragraph)
                text = "".join([*leads, _words(view.text(path))])
            except ValueError:
                text = None
            texts.append(text)
            # A row below the path can have words that the text does not show.
            others.append(
                {
                    row: words
                    for row, words in rows.items()
                    if f"{row}/".startswith(f"{path}/") and words not in (text or "")
                }
            )
        if paragraph and None in texts:
            if not others[1] and self._stands_in_the_older_text(section, paragraph):
                return None
            return self.difference(section, "")
        if texts[0] is None:
            # No text of the whole section: each row that the attested release has.
            before, after = self._all_rows(section)
            if texts[1] is None:
                same = all(after.get(row) == words for row, words in before.items())
            else:
                # A row of a file that stays can be behind the new text.
                new = self._rows[section][1]
                same = all(
                    new.get(row) == words or words in texts[1]
                    for row, words in before.items()
                )
            if section in before:
                # It has the section, but not as one text: no new words either.
                same = same and all(
                    any(words in other for other in before.values())
                    for words in after.values()
                )
        else:
            same = texts[0] == texts[1] and others[0] == others[1]
        if same or self._is_reviewed(section):
            return None
        return f"{path} has other words in the new release"

    def _is_reviewed(self, section: str) -> bool:
        """Whether the two whole texts of the section are a reviewed pair, and hold
        the words of every row of it."""

        try:
            old, new = (view.text(section) for view in self._views)
        except ValueError:
            return False
        return is_reviewed_change(section, old, new) and all(
            words in _words(text)
            for text, rows in zip((old, new), self._all_rows(section), strict=True)
            for words in rows.values()
        )

    def _stands_in_the_older_text(self, section: str, paragraph: str) -> bool:
        """Whether an older release that holds the section as one text only has the
        same words in the same place: the paragraph once, behind the words that lead
        to it on each level, and each of these between the same words as in the new
        text. So nothing stood before or behind it that is gone.
        """

        if {*self._all_rows(section)[0]} != {section}:
            return False
        old_view, new_view = self._views
        try:
            old, new = _words(old_view.text(section)), _words(new_view.text(section))
            leads = [*_leads(new_view, section, paragraph)]
            steps = paragraph.split("/")[1:]
            texts = [
                _words(new_view.text("/".join([section, *steps[:level]])))
                for level in range(len(steps) + 1)
            ]
        except ValueError:
            return False
        start, end, behind = 0, len(new), 0
        for level, text in enumerate(texts):
            if new.count(text, start, end) != 1:
                return False
            start = new.index(text, start, end)
            end = start + len(text)
            part = leads[level] if level < len(leads) else text
            if not part:
                continue
            if not text.startswith(part):
                return False
            if level == len(leads) and old.count(part) != 1:
                return False
            found = _places(old, new, start, start + len(part))
            if len(found) != 1 or found[0] < behind:
                return False
            behind = found[0] + len(part)
        return True

    def _all_rows(self, section: str) -> tuple[dict[str, str], dict[str, str]]:
        """The rows of a section in every file of each release."""

        kept = self._kept_rows(section)[0]
        before, after = self._rows[section]
        return {**kept, **before}, {**kept, **after}

    def _kept_rows(self, section: str) -> tuple[dict[str, str], dict[str, str | None]]:
        """The words and the sources of the rows in the files of both releases."""

        if self._kept is None:
            self._kept = {}
            for path in self._kept_files:
                for row in self._views[0].row_records(path):
                    found = _section_and_number(str(row.get("citation_path")))
                    if found is not None and found[0] in self._rows:
                        words, sources = self._kept.setdefault(found[0], ({}, {}))
                        words[row["citation_path"]] = _words(row.get("body") or "")
                        sources[row["citation_path"]] = self._source(
                            self._views[0], row
                        )
        return self._kept.get(section, ({}, {}))

    @staticmethod
    def _source(view: CorpusView, row: Mapping[str, Any]) -> str | None:
        if view.source_sha256 is None:
            return None
        return view.source_sha256(row.get("source_path"))


def _words(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _places(old: str, new: str, start: int, end: int) -> list[int]:
    """Where ``new[start:end]`` stands in the older text between the same words as
    in the new one, or at the same end of the text."""

    before, part, behind = new[max(0, start - 40) : start], new[start:end], new[end:]
    found = []
    place = old.find(before + part)
    while place >= 0:
        rest = old[place + len(before) + len(part) :]
        if (start > 40 or place == 0) and (
            not rest or (behind and rest.startswith(behind[:40]))
        ):
            found.append(place + len(before))
        place = old.find(before + part, place + 1)
    return found


# The first paragraph of a level, and not the name of one ("section 7(a)",
# "paragraph (i)(4)", "(1) of this section").
_FIRST_PARAGRAPH = re.compile(
    r"(?<![\w)])(?<!graph )(?<!graphs )(?<!section )(?<!sections )(?<!clause )"
    r"(?<!clauses )(?<!item )(?<!\d )(?<!\bor )(?<!\band )\((?:a|1|i|A)\)(?!(?:\s?\(\w{1,5}\))*\s+(?:of|and|or|through)\b)",
    re.I,
)


def _leads(view: CorpusView, section: str, paragraph: str) -> Iterator[str]:
    """The words of each text above a paragraph that stand before its first own
    paragraph: "(a) Income does not include:"."""

    path = section
    for step in paragraph.split("/")[1:]:
        text = " ".join(view.text(path).split())
        mark = f"({path.rpartition('/')[2]})"
        start = len(mark) if text.startswith(mark) else 0
        found = _FIRST_PARAGRAPH.search(text[start:])
        yield _words(text[: start + found.start()] if found else text)
        path += f"/{step}"


@functools.lru_cache(maxsize=4)
def _replaced_sections(
    files_a: frozenset[tuple[str, str]],
    files_b: frozenset[tuple[str, str]],
    view_a: CorpusView,
    view_b: CorpusView,
) -> _ReplacedSections:
    federal = {("us", "statute"), ("us", "regulation")}
    return _ReplacedSections(
        *(
            sorted(path for path, _sha256 in files if _scope_pair(path) in federal)
            for files in (files_a - files_b, files_b - files_a, files_a & files_b)
        ),
        view_a,
        view_b,
    )


def _named_section_reasons(
    requested: str,
    references: Iterable[str],
    documents: Iterable[str],
    *,
    old_files: Mapping[str, str],
    new_files: Mapping[str, str],
    view_a: CorpusView,
    view_b: CorpusView,
) -> list[str]:
    """Rule 7: the sections that the texts of the file name and that differ.

    The texts are those of the unit, of its references and of the amendment
    ``documents`` that it was signed with, all the same in both releases.
    """

    if None in (view_a.text, view_b.text, view_a.row_records, view_b.row_records):
        return ["the sections that the texts name cannot be compared"]
    names: set[tuple[str, str, str]] = set()
    ranges: set[tuple[tuple[int, ...], ...]] = set()
    # A module can also cite the act that its unit was signed with.
    documents = {*documents}
    for path in {requested, *references} - documents:
        try:
            text = view_a.text(path)
        except CitationNotFound:
            continue
        except ValueError:
            return [f"the sections that {path} names cannot be read"]
        named, between = _sections_named(text)
        names |= named
        ranges |= between
    own = _section_and_number(requested)
    for path in documents:
        named, between = _sections_named(view_a.text(path))
        if own is not None:
            # An act prints all that it adds to the unit's section. A name that
            # the section prints too counts in the unit's own and cited texts.
            section, number = own
            try:
                text = view_a.text(section)
            except ValueError:
                text = ""
            printed, printed_ranges = _sections_named(text)
            inside = {(name[0], name[2]) for name in printed}
            inside |= {(number, ""), (number, section.split("/")[2])}
            named = {name for name in named if (name[0], name[2]) not in inside}
            between -= printed_ranges
        names |= named
        ranges |= between
    replaced = _replaced_sections(
        frozenset(old_files.items()), frozenset(new_files.items()), view_a, view_b
    )
    reasons = [
        f"a text that the file rests on names a section that changed: {difference}"
        for section, paragraph in sorted(replaced.named(names, ranges))
        for difference in [replaced.difference(section, paragraph)]
        if difference is not None
    ]
    return list(dict.fromkeys(reasons))


def classify_attestation_carry(
    attestation: Mapping[str, Any],
    *,
    target: VerifiedCorpusReleaseObject,
    attested_releases: Iterable[VerifiedCorpusReleaseObject],
    cited_paths: Sequence[str] = (),
    dependency_paths: Sequence[str] = (),
    view_a: CorpusView | None = None,
    view_b: CorpusView | None = None,
    probe_paths: Sequence[str] = (),
) -> CarryVerdict:
    """Decide whether one source attestation carries to ``target``.

    ``attested_releases`` are verified release objects the attestation may
    name. ``cited_paths`` are the corpus citations of the module files that
    the manifest binds; ``dependency_paths`` the corpus paths validation looks
    up for them (``encoder_import_corpus_lookups``); one that neither release
    holds is ``not-verifiable``. ``view_a`` and ``view_b``
    resolve in materialized corpora of the attested release and of
    ``target``; rule 4 needs both.
    """

    if not isinstance(attestation, Mapping):
        return CarryVerdict(CarryStatus.MALFORMED, ("attestation is not an object",))
    # The guard's own structure check, before any verdict: an attestation it
    # would refuse (no requested citation, non-string release, ...) is never
    # ``current`` or ``carried``.
    from axiom_encode.cli import _source_attestation_structure_issues

    structure = _source_attestation_structure_issues(dict(attestation))
    if structure:
        return CarryVerdict(CarryStatus.MALFORMED, tuple(structure))
    name = attestation.get("corpus_release")
    content_sha256 = attestation.get("corpus_release_content_sha256")
    selector_sha256 = attestation.get("corpus_release_selector_sha256")
    if (
        name == target.name
        and content_sha256 == target.content_sha256
        and selector_sha256 == target.selector_sha256
    ):
        return CarryVerdict(CarryStatus.CURRENT)

    files = _attested_files(attestation)
    if not files:
        return CarryVerdict(
            CarryStatus.MALFORMED,
            ("attestation does not bind its provisions files consistently",),
        )
    pairs = {_scope_pair(path) for path, _digest in files}
    if None in pairs:
        return CarryVerdict(
            CarryStatus.MALFORMED,
            ("attestation names a non-canonical provisions path",),
        )
    cited_pairs = {_citation_pair(path) for path in (*cited_paths, *dependency_paths)}
    if None in cited_pairs:
        return CarryVerdict(
            CarryStatus.MALFORMED,
            ("a bound module cites a non-canonical corpus citation path",),
        )
    closed_pairs: set[tuple[str, str]] = {
        pair for pair in pairs | cited_pairs if pair is not None
    }

    attested = next(
        (
            release
            for release in attested_releases
            if release.name == name and release.content_sha256 == content_sha256
        ),
        None,
    )
    if attested is None:
        return CarryVerdict(
            CarryStatus.NOT_IN_LINEAGE,
            (f"no verified release object supplied for attested release {name!r}",),
        )
    if selector_sha256 != attested.selector_sha256:
        return CarryVerdict(
            CarryStatus.NOT_IN_LINEAGE,
            ("attested selector sha256 does not match the attested release",),
        )
    old_files = _provisions_by_path(attested)
    for path, digest in files:
        if old_files.get(path) != digest:
            return CarryVerdict(
                CarryStatus.NOT_IN_LINEAGE,
                (f"attested release does not hold {path} at the attested sha256",),
            )

    new_files = _provisions_by_path(target)
    unit_path, unit_digest = files[0]
    # Rule 5: a unit file that left B may be followed to its successor, but
    # only by resolution in materialized corpora of both releases.
    unit_left = unit_path not in new_files
    if unit_left and (view_a is None or view_b is None):
        return CarryVerdict(
            CarryStatus.UNIT_MISSING,
            (
                f"{unit_path} is not in the new release",
                _successor_reason(
                    SuccessorRefusal.NEEDS_BOTH_CORPORA,
                    "a successor file is followed only by resolution in "
                    "materialized corpora of both releases",
                ),
            ),
        )
    if not unit_left and new_files[unit_path] != unit_digest:
        return CarryVerdict(
            CarryStatus.UNIT_CHANGED,
            (f"{unit_path} has other bytes in the new release",),
        )
    reasons: list[str] = []
    for path, digest in files[1:]:
        if new_files.get(path) != digest:
            reasons.append(f"component file {path} changed or left")
    closed_files = sorted(
        (path, digest)
        for path, digest in old_files.items()
        if _scope_pair(path) in closed_pairs
    )
    # A's closed-pair files that changed or left B. When there are any, B's
    # closed-pair files that A does not hold byte-identically (successors and
    # added scopes) are checked with them.
    replaced_a = {
        path for path, digest in closed_files if new_files.get(path) != digest
    }
    replaced = sorted(
        replaced_a
        | (
            {
                path
                for path, digest in new_files.items()
                if _scope_pair(path) in closed_pairs and old_files.get(path) != digest
            }
            if replaced_a
            else set()
        )
    )
    if replaced and (view_a is None or view_b is None):
        reasons.extend(f"closed-pair file {path} changed or left" for path in replaced)
    if reasons:
        return CarryVerdict(CarryStatus.CONTEXT_CHANGED, tuple(reasons))
    gained = tuple(
        sorted(
            _scopes_in_pairs(target, closed_pairs)
            - _scopes_in_pairs(attested, closed_pairs)
        )
    )

    if view_a is None or view_b is None:
        if dependency_paths:
            return CarryVerdict(
                CarryStatus.NOT_VERIFIABLE,
                (
                    "import candidates must be resolved in materialized corpora "
                    "of both releases",
                ),
                pair_gained_scopes=gained,
            )
        if gained:
            return CarryVerdict(
                CarryStatus.NOT_VERIFIABLE,
                (
                    "the new release adds scopes to a closed pair; resolution in "
                    "materialized corpora of both releases is required",
                ),
                pair_gained_scopes=gained,
            )
        return CarryVerdict(CarryStatus.CARRIED)

    def checked(status: CarryStatus, *why: str) -> CarryVerdict:
        return CarryVerdict(
            status, tuple(why), resolution_checked=True, pair_gained_scopes=gained
        )

    requested = attestation.get("requested_corpus_citation_path")
    if not isinstance(requested, str) or not requested:
        return CarryVerdict(
            CarryStatus.MALFORMED,
            ("attestation has no requested citation path",),
            pair_gained_scopes=gained,
        )
    try:
        unit_a = view_a.unit(requested)
    except ValueError as exc:
        return checked(
            CarryStatus.NOT_IN_LINEAGE,
            f"requested citation does not resolve in the attested release: {exc}",
        )
    attested_view = _without_identity(unit_a.attestation)
    if {key: attestation.get(key) for key in attested_view} != attested_view or (
        attestation.get("generation_input_sha256") != unit_a.generation_input_sha256
    ):
        return checked(
            CarryStatus.NOT_IN_LINEAGE,
            "the attestation does not match its resolution in the attested release",
        )
    try:
        unit_b = view_b.unit(requested)
    except ValueError as exc:
        return checked(
            CarryStatus.UNIT_MISSING,
            f"requested citation does not resolve in the new release: {exc}",
        )
    successor: _SuccessorPair | None = None
    if unit_left:
        found = _successor_pair(
            unit_a,
            unit_b,
            attested=attested,
            target=target,
            old_files=old_files,
            new_files=new_files,
            view_b=view_b,
            unit_file=(unit_path, unit_digest),
        )
        if isinstance(found, tuple):
            return checked(*found)
        successor = found
        changed_reasons = _successor_unit_changes(
            attestation, unit_a, unit_b, successor
        )
        if changed_reasons:
            return checked(CarryStatus.UNIT_CHANGED, *changed_reasons)
    else:
        expected = _without_identity(unit_a.attestation)
        actual = _without_identity(unit_b.attestation)
        changed = sorted(
            key
            for key in set(expected) | set(actual)
            if expected.get(key) != actual.get(key)
        )
        if unit_a.generation_input_sha256 != unit_b.generation_input_sha256:
            changed.append("generation_input_sha256")
        if unit_a.repealed != unit_b.repealed:
            changed.append("repealed status")
        if unit_a.unit_digest != unit_b.unit_digest:
            changed.append("unit object")
        if changed:
            return checked(
                CarryStatus.UNIT_CHANGED,
                *(f"re-resolved {key} differs" for key in changed),
            )
    if unit_a.page_blocks != unit_b.page_blocks:
        differ = {*(unit_a.page_blocks or ())} ^ {*(unit_b.page_blocks or ())}
        return checked(
            CarryStatus.CONTEXT_CHANGED,
            "other blocks of the unit's manual page differ between the releases: "
            + ", ".join(sorted({path for path, _digest in differ})),
        )
    amendment_citations: tuple[str, ...] = ()
    if unit_a.has_amendment_context or unit_b.has_amendment_context:
        # Admitted only when the encoder would read the same amendment context
        # in both releases, and every amendment document resolves identically
        # to rows in byte-identical files (checked with the cited paths below).
        if (
            unit_a.amendment_context is None
            or unit_a.amendment_context != unit_b.amendment_context
            or unit_a.amendment_citations != unit_b.amendment_citations
            or not unit_a.amendment_citations
        ):
            return checked(
                CarryStatus.CONTEXT_CHANGED,
                "the unit's amendment context differs between the releases",
            )
        amendment_citations = unit_a.amendment_citations

    unverifiable: list[str] = []
    cited_successors: list[_SuccessorPair] = []
    read_rows: list[str] = []
    references = [
        (path, False) for path in sorted(set(cited_paths) | set(amendment_citations))
    ]
    references += [(path, True) for path in sorted(set(dependency_paths))]
    for reference, may_be_absent in references:
        outcomes = []
        for view in (view_a, view_b):
            try:
                outcomes.append(view.citation(reference))
            except CitationNotFound:
                outcomes.append("absent")
            except ValueError as exc:
                outcomes.append(f"error: {exc}")
        result_a, result_b = outcomes
        if result_a == "absent" and result_b == "absent" and may_be_absent:
            unverifiable.append(f"import candidate {reference} is in neither release")
            continue
        if not isinstance(result_a, ResolvedCitationEvidence) or not isinstance(
            result_b, ResolvedCitationEvidence
        ):
            reasons.append(f"{reference} does not resolve in both releases")
            continue
        proven = successor
        cited = not may_be_absent and reference not in amendment_citations
        if cited and result_a != result_b:
            found = _cited_successor(
                result_a,
                result_b,
                attested=attested,
                target=target,
                old_files=old_files,
                new_files=new_files,
                view_b=view_b,
            )
            if isinstance(found, str):
                reasons.append(f"{reference} resolves differently in the two releases")
                reasons.append(found)
                continue
            proven = found
            # A reading can be cut out of a row above it or put together from
            # others. Those rows are references too, as for the unit's own text.
            read_rows.extend(row["citation_path"] for row in _read_rows(result_a))
            if found not in (successor, *cited_successors):
                cited_successors.append(found)
        elif not _same_reading(result_a, result_b, successor):
            reasons.append(f"{reference} resolves differently in the two releases")
            continue
        if not result_b.files:
            reasons.append(f"{reference} resolved to no provisions file")
        for path, digest in result_b.files:
            if proven is not None and (path, digest) == proven.b_file:
                # Proven row by row against the attested file (rule 5).
                continue
            if old_files.get(path) != digest or new_files.get(path) != digest:
                reasons.append(
                    f"{reference} resolves to {path}, "
                    "which is not byte-identical in both releases"
                )
    lineage_references = (
        requested,
        *(
            value
            for value in (attestation.get("resolved_corpus_citation_path"),)
            if isinstance(value, str)
        ),
        *(
            row.get("citation_path")
            for row in attestation.get("component_rows") or []
            if isinstance(row, Mapping) and isinstance(row.get("citation_path"), str)
        ),
        *cited_paths,
        *dependency_paths,
        *amendment_citations,
        *read_rows,
    )
    # A file that stays can hold the one link between two rows of other files.
    links: dict[str, set[str]] = {}
    for view, release_files in ((view_a, old_files), (view_b, new_files)):
        if not replaced or view.row_links is None:
            continue
        for path in sorted(release_files):
            if _scope_pair(path) not in closed_pairs:
                continue
            try:
                found_links = view.row_links(path)
            except (OSError, ValueError) as exc:
                reasons.append(f"{path}: its rows cannot be read: {exc}")
                continue
            for row, rows_above in found_links.items():
                links.setdefault(row, set()).update(rows_above)
    pairs = [pair for pair in (successor, *cited_successors) if pair is not None]
    for pair in pairs:
        # The attested file and its successor are compared row by row on
        # every row in a reference's lineage; every other replaced file keeps
        # the rule that none of its rows may be in that lineage.
        reasons.extend(
            _successor_lineage_reasons(
                pair,
                view_a=view_a,
                view_b=view_b,
                references=lineage_references,
                links=links,
            )
            or _other_source_documents(
                pair,
                attested=attested,
                target=target,
                view_a=view_a,
                view_b=view_b,
                references=lineage_references,
                links=links,
            )
        )
        replaced = [
            path for path in replaced if path not in {pair.a_file[0], pair.b_file[0]}
        ]
    if replaced:
        reasons.extend(
            _replaced_file_reasons(
                replaced,
                old_files=old_files,
                new_files=new_files,
                view_a=view_a,
                view_b=view_b,
                references=lineage_references,
                links=links,
            )
        )
    # Paths a validator read can reach without citing them: the requested row
    # derived from a bound file's scope, and the execution adapters' fixed
    # rows. Every outcome (text, absence, refusal, status) must be equal.
    for probe in sorted(set(probe_paths) | set(adapter_fixed_paths())):
        probe_a, probe_b = _probe(view_a, probe), _probe(view_b, probe)
        if probe_a != probe_b and not (
            probe_a[1:] == probe_b[1:]
            and _same_reading(probe_a[0], probe_b[0], successor)
        ):
            reasons.append(f"{probe} reads differently in the two releases")
    # A release reads a row only when it lists the scope that the row names. So
    # no row of a file that stays or of a successor may name another scope that
    # only one of the two releases has. The moved file needs no look of its
    # own: its rows near a reference have their twins in the successor.
    one_sided = _scopes_in_pairs(attested, closed_pairs) ^ _scopes_in_pairs(
        target, closed_pairs
    )
    compared = [
        path
        for path, _digest in closed_files
        if path in new_files and path not in replaced
    ]
    compared += [pair.b_file[0] for pair in pairs]
    for path in compared:
        dormant = sorted((view_b.row_scopes(path) & one_sided) - {_file_scope(path)})
        if dormant:
            reasons.append(
                f"{path} holds rows of a scope that only one of the releases has: "
                + ", ".join(dormant)
            )
    if not reasons:
        reasons.extend(
            _named_section_reasons(
                requested,
                {*cited_paths, *dependency_paths},
                amendment_citations,
                old_files=old_files,
                new_files=new_files,
                view_a=view_a,
                view_b=view_b,
            )
        )
    if reasons:
        return checked(CarryStatus.CONTEXT_CHANGED, *reasons)
    if unverifiable:
        return checked(CarryStatus.NOT_VERIFIABLE, *unverifiable)
    return CarryVerdict(
        CarryStatus.CARRIED,
        resolution_checked=True,
        pair_gained_scopes=gained,
        successor_file=successor.b_file[0] if successor is not None else None,
        cited_successor_files=tuple(
            (pair.a_file[0], pair.b_file[0]) for pair in cited_successors
        ),
    )


@dataclass(frozen=True)
class _SuccessorPair:
    """The attested unit file in A and the file the unit resolves to in B."""

    a_file: tuple[str, str]
    b_file: tuple[str, str]


def _artifact_sha256(release: Any, path: str) -> str | None:
    return next(
        (artifact.sha256 for artifact in release.artifacts if artifact.path == path),
        None,
    )


def _successor_pair(
    unit_a: ResolvedUnitEvidence,
    unit_b: ResolvedUnitEvidence,
    *,
    attested: Any,
    target: Any,
    old_files: Mapping[str, str],
    new_files: Mapping[str, str],
    view_b: CorpusView,
    unit_file: tuple[str, str],
) -> _SuccessorPair | tuple[CarryStatus, ...] | tuple[Any, ...]:
    """Rule 5, part 1: prove from the two release objects that B's file is
    the successor of the attested unit file, and that it is the only one.

    Returns the pair, or ``(status, reason)`` for a refusal. Proof comes from
    the signed releases and B's own resolution, never from file names: A's
    unit file and its scope left B; the unit resolves in B to a provisions
    file of the same (jurisdiction, document class) that A did not hold, in a
    scope that B adds; both rows sit at self-consistent locations; their
    source documents are byte-identical artifacts of the two releases; and no
    other provisions file of the pair in B holds the row's citation.
    """

    def refuse(status: CarryStatus, code: SuccessorRefusal, detail: str):
        return (status, _successor_reason(code, detail))

    missing = CarryStatus.UNIT_MISSING
    a_file, a_sha = unit_file
    own_b = unit_b.attestation
    b_file = own_b.get("provision_file")
    b_sha = own_b.get("provision_file_sha256")
    if not isinstance(b_file, str) or not isinstance(b_sha, str):
        return refuse(
            missing,
            SuccessorRefusal.LOCATION_INCONSISTENT,
            "the re-resolved unit names no provisions file",
        )
    pair = _scope_pair(a_file)
    a_version, b_version = _file_version(a_file), _file_version(b_file)
    if pair is None or a_version is None or b_version is None:
        return refuse(
            missing,
            SuccessorRefusal.NOT_IN_LINEAGE,
            "a provisions path is not canonical",
        )
    if _scope_pair(b_file) != pair:
        return refuse(
            missing,
            SuccessorRefusal.NOT_IN_LINEAGE,
            f"{b_file} is in another (jurisdiction, document class) pair",
        )
    if new_files.get(b_file) != b_sha:
        return refuse(
            missing,
            SuccessorRefusal.NOT_IN_LINEAGE,
            f"the new release does not hold {b_file} at the resolved sha256",
        )
    if b_file in old_files:
        return refuse(
            missing,
            SuccessorRefusal.NOT_IN_LINEAGE,
            f"{b_file} is already in the attested release, not a successor",
        )
    rows: list[Mapping[str, Any]] = []
    for label, own, file, version in (
        ("A", unit_a.attestation, a_file, a_version),
        ("B", own_b, b_file, b_version),
    ):
        row = own.get("row")
        root = _source_root(file)
        if (
            not isinstance(row, Mapping)
            or row.get("provision_file") != file
            or own.get("provision_file") != file
            or row.get("version") != version
            or not isinstance(row.get("source_path"), str)
            or root is None
            or not row["source_path"].startswith(root)
        ):
            return refuse(
                missing,
                SuccessorRefusal.LOCATION_INCONSISTENT,
                f"the unit row in {label} is not located in its own file",
            )
        rows.append(row)
    a_rest = rows[0]["source_path"][len(_source_root(a_file) or "") :]
    b_rest = rows[1]["source_path"][len(_source_root(b_file) or "") :]
    a_source = _artifact_sha256(attested, "data/corpus/" + rows[0]["source_path"])
    b_source = _artifact_sha256(target, "data/corpus/" + rows[1]["source_path"])
    if a_rest != b_rest or a_source is None or a_source != b_source:
        return refuse(
            missing,
            SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS,
            "the unit rows' source documents are not the same artifact bytes",
        )

    citation = rows[1].get("citation_path")
    if (
        not isinstance(citation, str)
        or view_b.row_citations is None
        or view_b.row_records is None
    ):
        return refuse(
            missing,
            SuccessorRefusal.AMBIGUOUS,
            "the new release's rows cannot be read",
        )
    try:
        holders = sorted(
            path
            for path in new_files
            if _scope_pair(path) == pair and citation in view_b.row_citations(path)
        )
        exact = [
            row
            for row in view_b.row_records(b_file)
            if row.get("citation_path") == citation
        ]
    except (OSError, ValueError) as exc:
        return refuse(
            missing,
            SuccessorRefusal.AMBIGUOUS,
            f"the new release's rows cannot be read: {exc}",
        )
    if holders != [b_file] or len(exact) != 1:
        return refuse(
            CarryStatus.CONTEXT_CHANGED,
            SuccessorRefusal.AMBIGUOUS,
            f"{citation} has {sum(1 for _ in holders)} candidate file(s) and "
            f"{len(exact)} row(s) in {b_file}; exactly one of each is required",
        )
    return _SuccessorPair((a_file, a_sha), (b_file, b_sha))


def _cited_successor(
    result_a: ResolvedCitationEvidence,
    result_b: ResolvedCitationEvidence,
    *,
    attested: Any,
    target: Any,
    old_files: Mapping[str, str],
    new_files: Mapping[str, str],
    view_b: CorpusView,
) -> _SuccessorPair | str:
    """Rule 5 for one citation: the file its reading left and the successor.

    Both readings differ in exactly one provisions file, A's is not in B, and
    the readings are equal at the same relative place. Then every row that the
    reading takes from A's file is proven against its counterpart as
    ``_successor_pair`` proves the attested unit's row. Returns the pair, or
    the reason for a refusal. The lineage rows are compared by the caller.
    """

    left = [item for item in result_a.files if item not in result_b.files]
    came = [item for item in result_b.files if item not in result_a.files]
    if len(left) != 1 or len(came) != 1:
        return _successor_reason(
            SuccessorRefusal.NOT_IN_LINEAGE,
            f"the reading leaves {len(left)} file(s) for {len(came)}; "
            "exactly one of each is required",
        )
    pair = _SuccessorPair(left[0], came[0])
    if pair.a_file[0] in new_files:
        return _successor_reason(
            SuccessorRefusal.NOT_IN_LINEAGE,
            f"{pair.a_file[0]} is still in the new release",
        )
    if not _same_reading(result_a, result_b, pair):
        return _successor_reason(
            SuccessorRefusal.TEXT_DIFFERS,
            f"the reading from {pair.b_file[0]} is another one",
        )
    for row_a, row_b in zip(_read_rows(result_a), _read_rows(result_b), strict=True):
        if (row_a["provision_file"], row_a["provision_file_sha256"]) != pair.a_file:
            continue
        found = _successor_pair(
            _row_evidence(row_a),
            _row_evidence(row_b),
            attested=attested,
            target=target,
            old_files=old_files,
            new_files=new_files,
            view_b=view_b,
            unit_file=pair.a_file,
        )
        if isinstance(found, tuple):
            return str(found[1])
    return pair


_PATH_NUMBER = re.compile(r"[0-9]+(\.[0-9]+)*", re.ASCII)


def _row_links(
    records: Iterable[Mapping[str, Any]], version: str | None
) -> dict[str, frozenset[str]]:
    """The rows above each row of one file that no step of its path shows.

    A flat list keeps ``<chapter>/4.407`` above ``<chapter>/4.407.3`` by the
    number alone (``surrounding_context`` compares the two). A row that prints no
    number has the last part of its path as its number, if that is one. A row
    can also name a parent whose path is no part of its own (a subpart above a
    section). Rows without such a link are left out.
    """

    from axiom_encode.harness.surrounding_context import _ancestors_by_number

    rows: dict[str, Any] = {}
    links: dict[str, set[str]] = {}
    for record in records:
        path, parent = record.get("citation_path"), record.get("parent_citation_path")
        if not isinstance(path, str):
            continue
        above = links.setdefault(path, set())
        if isinstance(parent, str) and not path.startswith(parent + "/"):
            above.add(parent)
        if path in rows and record.get("version") != version:
            continue  # a row that this file's release does not read
        metadata = record.get("metadata")
        metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
        last = path.rpartition("/")[2]
        if not metadata.get("section_label") and _PATH_NUMBER.fullmatch(last):
            metadata["section_label"] = last
        rows[path] = SimpleNamespace(
            row=SimpleNamespace(
                citation_path=path,
                document_class=record.get("document_class"),
                source_path=record.get("source_path"),
            ),
            metadata=metadata,
        )
    for path, above in links.items():
        above.update(_ancestors_by_number(path, rows))
    return {path: frozenset(above) for path, above in links.items() if above}


def _steps_above(path: str) -> set[str]:
    """Every path that ``path`` continues by one or more steps."""

    parts = path.split("/")
    return {"/".join(parts[:end]) for end in range(1, len(parts))}


class _Lineage:
    """The rows near a set of references: each one, the rows above and below it.

    A row stands above another by the steps of their paths or by a link
    (``_row_links``), over any number of both.
    """

    def __init__(self, refs: Iterable[object], links: Mapping[str, Iterable[str]]):
        self._links = links
        self._under = {ref for ref in refs if isinstance(ref, str) and ref}
        self._over = self.over(self._under)
        while more := {
            path
            for path in links
            if path not in self._under and not self._under.isdisjoint(self._up(path))
        }:
            self._under |= more

    def _up(self, path: str) -> set[str]:
        """The rows one link above a row, with what their paths show."""

        linked = set(self._links.get(path, ()))
        return linked.union(_steps_above(path), *map(_steps_above, linked))

    def over(self, paths: Iterable[str]) -> set[str]:
        """Every path above one of ``paths``."""

        found: set[str] = set()
        todo = list(paths)
        while todo:
            more = self._up(todo.pop()) - found
            found |= more
            todo += more
        return found

    def under(self, row: str) -> bool:
        """Whether a row is a reference or stands below one."""

        return row in self._under or not self._under.isdisjoint(_steps_above(row))

    def __contains__(self, row: object) -> bool:
        return isinstance(row, str) and (row in self._over or self.under(row))


def _read_rows(result: ResolvedCitationEvidence) -> list[Mapping[str, Any]]:
    """The row a reading resolved to, then its component rows, in order."""

    row, components = json.loads(result.route[1])
    return [row, *components]


def _row_evidence(row: Mapping[str, Any]) -> ResolvedUnitEvidence:
    """One row of a reading in the form ``_successor_pair`` proves units in."""

    return ResolvedUnitEvidence(
        attestation={
            "row": row,
            "provision_file": row["provision_file"],
            "provision_file_sha256": row["provision_file_sha256"],
        },
        generation_input_sha256="",
        has_amendment_context=False,
    )


def _relocated_attestation(
    attestation: Mapping[str, Any], provision_file: tuple[str, str]
) -> dict[str, Any]:
    """An attestation without its release identity and its own file location."""

    path, sha256 = provision_file
    plain = json.loads(json.dumps(_without_identity(attestation), default=repr))
    if plain.get("provision_file") == path:
        plain["provision_file"] = _RELOCATED
    if plain.get("provision_file_sha256") == sha256:
        plain["provision_file_sha256"] = _RELOCATED
    if isinstance(plain.get("row"), dict):
        _relocate_row(plain["row"], path, sha256)
    return plain


def _successor_unit_changes(
    attestation: Mapping[str, Any],
    unit_a: ResolvedUnitEvidence,
    unit_b: ResolvedUnitEvidence,
    pair: _SuccessorPair,
) -> list[str]:
    """Rule 5, part 2: every digest the same-file carry compares, compared.

    Only the row's location in its own file may differ (see
    ``relocated_unit_object_digest``); each failed condition has its code.
    """

    own_a, own_b = unit_a.attestation, unit_b.attestation
    row_a = own_a.get("row") if isinstance(own_a.get("row"), Mapping) else {}
    row_b = own_b.get("row") if isinstance(own_b.get("row"), Mapping) else {}
    reasons: list[str] = []
    citation = [
        key
        for key in ("requested_corpus_citation_path", "resolved_corpus_citation_path")
        if own_a.get(key) != own_b.get(key) or own_b.get(key) != attestation.get(key)
    ] + [
        f"row.{key}"
        for key in ("citation_path", "jurisdiction", "document_class")
        if row_a.get(key) != row_b.get(key)
    ]
    if citation:
        reasons.append(
            _successor_reason(
                SuccessorRefusal.CITATION_DIFFERS, ", ".join(citation) + " differ"
            )
        )
    text = [
        key
        for key in ("resolved_text_sha256", "source_sha256")
        if own_a.get(key) != own_b.get(key) or own_b.get(key) != attestation.get(key)
    ] + (
        ["row.body_sha256"]
        if row_a.get("body_sha256") != row_b.get("body_sha256")
        else []
    )
    if text:
        reasons.append(
            _successor_reason(
                SuccessorRefusal.TEXT_DIFFERS, ", ".join(text) + " differ"
            )
        )
    if not (
        attestation.get("generation_input_sha256")
        == unit_a.generation_input_sha256
        == unit_b.generation_input_sha256
    ):
        reasons.append(
            _successor_reason(
                SuccessorRefusal.INPUT_DIGEST_DIFFERS,
                "the re-resolved generation input is not the signed one",
            )
        )
    whole = []
    if _relocated_attestation(own_a, pair.a_file) != _relocated_attestation(
        own_b, pair.b_file
    ):
        whole.append("the re-resolved attestation")
    if unit_a.repealed != unit_b.repealed:
        whole.append("the repealed status")
    if (
        unit_a.relocated_unit_digest is None
        or unit_a.relocated_unit_digest != unit_b.relocated_unit_digest
    ):
        whole.append("the unit object")
    if whole:
        reasons.append(
            _successor_reason(
                SuccessorRefusal.UNIT_OBJECT_DIFFERS,
                ", ".join(whole) + " differ(s) beyond the row's location",
            )
        )
    return reasons


def _relocated_route(route_row: str, provision_file: tuple[str, str]) -> str | None:
    try:
        value = json.loads(route_row)
    except ValueError:
        return None
    path, sha256 = provision_file
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "provision_file" in item or "citation_path" in item:
                _relocate_row(item, path, sha256)
        if isinstance(item, (list, dict)):
            stack.extend(item.values() if isinstance(item, dict) else item)
    return json.dumps(value, sort_keys=True)


def _same_reading(
    result_a: object, result_b: object, pair: _SuccessorPair | None
) -> bool:
    """Whether one reference reads the same in A and B.

    Exact equality, except that with a proven successor pair a reading from
    the attested file may come from its successor at the same relative place:
    route, text, status and every other file are still compared exactly.
    """

    if result_a == result_b:
        return True
    if pair is None:
        return False
    if not isinstance(result_a, ResolvedCitationEvidence) or not isinstance(
        result_b, ResolvedCitationEvidence
    ):
        return False
    mapped = tuple(
        sorted(pair.b_file if item == pair.a_file else item for item in result_a.files)
    )
    if mapped != tuple(sorted(result_b.files)):
        return False
    if (result_a.text_sha256, result_a.repealed) != (
        result_b.text_sha256,
        result_b.repealed,
    ):
        return False
    if len(result_a.route) != 3 or len(result_b.route) != 3:
        return False
    if (result_a.route[0], result_a.route[2]) != (result_b.route[0], result_b.route[2]):
        return False
    relocated_a = _relocated_route(result_a.route[1], pair.a_file)
    return relocated_a is not None and relocated_a == _relocated_route(
        result_b.route[1], pair.b_file
    )


def _successor_lineage_reasons(
    pair: _SuccessorPair,
    *,
    view_a: CorpusView,
    view_b: CorpusView,
    references: Sequence[str],
    links: Mapping[str, Iterable[str]] | None = None,
) -> list[str]:
    """Rule 5, part 3: the lineage rule for the attested file and its successor.

    Every row of either file that is a reference, an ancestor of one or a
    descendant of one (``_Lineage``) must have its twin in the other file, equal
    in every field except its location in its own file. A row added, dropped or
    changed near a reference refuses, as it would for any replaced file.
    """

    lineage = _Lineage(references, links or {})
    near: list[list[str]] = []
    for label, view, (path, sha256) in (
        ("A", view_a, pair.a_file),
        ("B", view_b, pair.b_file),
    ):
        if view.row_records is None:
            return [
                _successor_reason(
                    SuccessorRefusal.LINEAGE_ROWS_DIFFER,
                    f"{path}: its rows in {label} cannot be read",
                )
            ]
        try:
            records = view.row_records(path)
        except (OSError, ValueError) as exc:
            return [
                _successor_reason(
                    SuccessorRefusal.LINEAGE_ROWS_DIFFER,
                    f"{path}: its rows in {label} cannot be read: {exc}",
                )
            ]
        side: list[str] = []
        for record in records:
            row = record.get("citation_path")
            if not isinstance(row, str):
                return [
                    _successor_reason(
                        SuccessorRefusal.LINEAGE_ROWS_DIFFER,
                        f"{path} has a row without a citation path in {label}",
                    )
                ]
            if row in lineage:
                relocated = json.loads(json.dumps(dict(record), default=repr))
                _relocate_row(relocated, path, sha256)
                side.append(json.dumps(relocated, sort_keys=True))
        near.append(sorted(side))
    if near[0] != near[1]:
        return [
            _successor_reason(
                SuccessorRefusal.LINEAGE_ROWS_DIFFER,
                f"rows near a reference differ between {pair.a_file[0]} "
                f"({len(near[0])}) and {pair.b_file[0]} ({len(near[1])})",
            )
        ]
    return []


def _other_source_documents(
    pair: _SuccessorPair,
    *,
    attested: Any,
    target: Any,
    view_a: CorpusView,
    view_b: CorpusView,
    references: Sequence[str],
    links: Mapping[str, Iterable[str]],
) -> list[str]:
    """Rule 5, part 4: the source documents of the rows that part 3 compared.

    Each has to be an artifact with the same bytes in both releases, as the
    source document of a row that a reading takes. Part 3 found the rows equal,
    so a document has the same place under the source folders of both files.
    """

    lineage = _Lineage(references, links)
    documents: list[dict[object, str | None]] = []
    for view, release, (path, sha256) in (
        (view_a, attested, pair.a_file),
        (view_b, target, pair.b_file),
    ):
        held: dict[object, str | None] = {}
        for record in view.row_records(path) if view.row_records else ():
            if record.get("citation_path") not in lineage:
                continue
            row = dict(record)
            _relocate_row(row, path, sha256)
            if row.get("source_path") not in held:
                held[row.get("source_path")] = _artifact_sha256(
                    release, f"data/corpus/{record.get('source_path')}"
                )
        documents.append(held)
    if documents[0] == documents[1] and None not in documents[0].values():
        return []
    return [
        _successor_reason(
            SuccessorRefusal.SOURCE_DOCUMENT_DIFFERS,
            f"rows near a reference in {pair.a_file[0]} and {pair.b_file[0]} do not "
            "have source documents with the same artifact bytes",
        )
    ]


def _replaced_file_reasons(
    replaced: Sequence[str],
    *,
    old_files: Mapping[str, str],
    new_files: Mapping[str, str],
    view_a: CorpusView,
    view_b: CorpusView,
    references: Sequence[str],
    links: Mapping[str, Iterable[str]] | None = None,
) -> list[str]:
    """Why a replaced closed-pair file could affect what the unit reads.

    Resolution identity of every reference is checked separately, and so are
    the unit object and the generation input that the resolver supplied. On
    top of that, no row of a replaced file (its A version and its B version)
    may be in the lineage of a reference: the reference itself (it could
    shadow it), an ancestor (it could re-split or contain it) or a descendant
    (it could compose into it). A row elsewhere under the same title (for
    example another section of the same U.S. Code title) is in no resolver
    result for a reference, so it does not refuse. Reads that an agent makes
    outside the resolver are not covered (see the module docstring).
    """

    lineage = _Lineage(references, links or {})
    reasons: list[str] = []
    for path in replaced:
        for label, view, held in (("A", view_a, old_files), ("B", view_b, new_files)):
            if path not in held:
                continue
            if view.row_citations is None:
                reasons.append(f"{path}: its rows in {label} cannot be read")
                continue
            try:
                rows = view.row_citations(path)
            except (OSError, ValueError) as exc:
                reasons.append(f"{path}: its rows in {label} cannot be read: {exc}")
                continue
            near = sorted(row for row in rows if row in lineage)
            if near:
                reasons.append(
                    f"{path} changed and holds rows near a reference in {label}: "
                    + ", ".join(near[:3])
                )
    return reasons


@dataclass(frozen=True)
class ManifestAttestation:
    """One manifest location and what the dry run needs from it."""

    label: str
    attestation: Any
    cited_paths: tuple[str, ...] = ()
    dependency_paths: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    # Paths the validator derives from a bound file (requested row of a file's
    # sub-paragraph scope); compared as probes, may be absent in both.
    probe_paths: tuple[str, ...] = ()


class _DuplicateKey(ValueError):
    pass


class _UniqueLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader, node: MappingNode, deep: bool = False):
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            raise _DuplicateKey("YAML merge key")
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in result:
                raise _DuplicateKey(f"duplicate key {key!r}")
        except TypeError as exc:
            raise _DuplicateKey("nonscalar key") from exc
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor("tag:yaml.org,2002:map", _construct_unique_mapping)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(f"duplicate key {key!r}")
        result[key] = value
    return result


def _citations(
    value: object, problems: list[str], seen: set[int] | None = None
) -> Iterable[str]:
    if seen is None:
        seen = set()
    if isinstance(value, (Mapping, list)):
        # Shared aliases name one object; walk it once.
        if id(value) in seen:
            return
        seen.add(id(value))
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "corpus_citation_path":
                if isinstance(item, str):
                    yield item
                else:
                    problems.append("corpus_citation_path is not a string")
            elif key == "corpus_citation_paths":
                if isinstance(item, list) and all(isinstance(x, str) for x in item):
                    yield from item
                else:
                    problems.append("corpus_citation_paths is not a list of strings")
            else:
                yield from _citations(item, problems, seen)
    elif isinstance(value, list):
        for item in value:
            yield from _citations(item, problems, seen)


_RULESPEC_ROOT_RE = re.compile(r"(rulespec-[a-z]{2})/([a-z]{2}(?:-[a-z0-9_]+)*)")
_WAIVER_LEDGER_PATH = "known-validation-gaps.yaml"


def _attested_content_root(
    repo_root: Path, holder: Mapping[str, Any]
) -> tuple[Path | None, str | None]:
    """Return the content root the encoder validated, or why it is unknown.

    The encoder validates a module with ``policy_repo_path`` set to the
    jurisdiction content root of the canonical checkout (``cli.py``,
    ``ValidatorPipeline(policy_repo_path=content_root)``). The attestation's
    ``rulespec_root`` names that root; the checkout given here must match it,
    and the root is passed as an absolute path, so no result depends on the
    working directory.
    """

    attestation = holder.get("source_attestation")
    root = (
        attestation.get("rulespec_root") if isinstance(attestation, Mapping) else None
    )
    match = _RULESPEC_ROOT_RE.fullmatch(root) if isinstance(root, str) else None
    if match is None:
        return None, "the attestation names no canonical rulespec_root"
    checkout = repo_root.resolve()
    if checkout.name != match.group(1):
        return None, (
            f"--rulespec-repo is the checkout {checkout.name!r}, but the "
            f"attestation names {match.group(1)!r}"
        )
    content_root = checkout / match.group(2)
    if content_root.is_symlink() or not content_root.is_dir():
        return None, f"the attested content root {root} is not a directory"
    return content_root, None


def encoder_import_corpus_lookups(
    module_file: Path, content_root: Path, text: str
) -> tuple[str, ...]:
    """Return the corpus paths that validation looks up for one module's imports.

    This calls the encoder's own functions with the arguments that
    ``ValidatorPipeline`` passes: ``_extract_import_items`` reads the imports
    (at any indent); ``_resolve_rulespec_import_file_static`` resolves each to
    a RuleSpec file under the content root; only an import whose target is a
    stub is looked up in the corpus (``_check_imported_stub_dependencies``),
    through ``_candidate_corpus_paths_for_import_target`` with the content
    root; a stub module itself is looked up by its own path
    (``_check_promoted_stub_file``). An import of a non-stub RuleSpec module is
    not a corpus lookup; that module's bytes are covered by the rule that a
    carrying pull request changes nothing but the corpus pin. Raises
    ``ValueError`` for an import the encoder would refuse as unsafe and for an
    import that does not resolve in the checkout (validation may resolve it in
    another checkout's dependency root, whose corpus lookups this check cannot
    see).
    """

    from axiom_encode.harness.dependency_stubs import (
        UnsafeRulespecContextPath,
        _candidate_corpus_paths_for_import_target,
        rulespec_content_has_stub_status,
        rulespec_file_has_stub_status,
    )
    from axiom_encode.harness.validator_pipeline import (
        ValidatorPipeline,
        _resolve_rulespec_import_file_static,
    )

    content_root = content_root.resolve()
    module_file = module_file.resolve()
    lookups: list[str] = []
    if rulespec_content_has_stub_status(text):
        relative = module_file.relative_to(content_root).with_suffix("").as_posix()
        lookups.extend(
            _candidate_corpus_paths_for_import_target(relative, content_root)
        )
    for item in ValidatorPipeline._extract_import_items(None, text):  # type: ignore[arg-type]
        try:
            target = _resolve_rulespec_import_file_static(
                item,
                rules_file=module_file,
                policy_repo_path=content_root,
                rulespec_dependency_roots=(),
            )
        except UnsafeRulespecContextPath as exc:
            raise ValueError(f"unsafe import {item!r}: {exc}") from exc
        if target is None:
            # Validation may resolve it through a dependency root of another
            # checkout (``--rulespec-dependency-root``), which this check does
            # not see; refuse rather than skip its corpus lookups.
            raise UnverifiableReference(
                f"import {item!r} does not resolve in the attested checkout"
            )
        if not rulespec_file_has_stub_status(target):
            continue
        lookups.extend(
            _candidate_corpus_paths_for_import_target(
                item.split("#", 1)[0].strip(), content_root
            )
        )
    return tuple(sorted(set(lookups)))


_MAX_IMPORT_CLOSURE = 512


def _derived_requested_paths(citations: Iterable[str], rules_file: Path) -> set[str]:
    """Requested rows the validator derives from a file's sub-paragraph scope.

    ``_requested_corpus_citation_path`` (with no requested source, as plain
    ``validate`` runs) appends the rules file's sub-paragraph scope to a cited
    path; that row's text and repealed status are read.
    """

    from axiom_encode.harness.validator_pipeline import _requested_corpus_citation_path

    derived: set[str] = set()
    for citation in citations:
        path = _requested_corpus_citation_path(citation, None, rules_file=rules_file)
        if path and path != citation:
            derived.add(path)
    return derived


def _has_source_relation(value: object) -> bool:
    stack = [value]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if isinstance(item, (Mapping, list)):
            if id(item) in seen:  # shared aliases: walk once
                continue
            seen.add(id(item))
        if isinstance(item, Mapping):
            if "source_relation" in item:
                return True
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


# The types of source relation whose rules the carry follows, and what a record of
# each has to hold and may hold besides its type.
_FOLLOWED_RELATIONS = {
    "restates": ({"target"}, {"value", "authority"}),
    "sets": ({"target", "value", "basis"}, {"authority"}),
    "delegates": ({"target"}, {"authority"}),
}


def _pointers(relation: object) -> list[object] | None:
    """Every address that a followed relation holds, or ``None`` for another one."""

    if not isinstance(relation, Mapping):
        return None
    needed, others = _FOLLOWED_RELATIONS.get(str(relation.get("type")), (set(), set()))
    fields = set(relation) - {"type"}
    if (
        not needed
        or not needed <= fields <= needed | others
        or relation.get("authority", "state") not in ("federal", "state")
    ):
        return None
    found = [relation[key] for key in ("target", "value") if key in fields]
    if "basis" in fields:
        basis = relation["basis"]
        if not isinstance(basis, Mapping) or set(basis) != {"delegation"}:
            return None
        found.append(basis["delegation"])
    return found


def _related_rules(document: Mapping[str, Any]) -> tuple[str, ...]:
    """The rules that a module's source relations point to, as written.

    A record says that the module repeats a rule (``restates``), fills one that
    another module leaves open (``sets``), or leaves one open (``delegates``). The
    validator and the engine compare or join the rules; neither reads corpus text
    through such a record. The carry counts the texts behind every rule that it
    names as cited all the same: ``target``, ``value`` and ``basis.delegation``.
    ``authority`` names no rule. Every other ``source_relation`` is unverifiable.
    For a ``cites`` record ``collect_referral_context`` resolves the target
    module's ``source_verification``, which the carry does not model.
    """

    from axiom_encode.harness.validator_pipeline import _parse_rulespec_target

    rules = document.get("rules")
    related: list[str] = []
    rest: list[object] = [{**document, "rules": None}]
    for rule in rules if isinstance(rules, list) else [rules]:
        relation = rule.get("source_relation") if isinstance(rule, Mapping) else None
        found = _pointers(relation)
        if (
            found is not None
            and rule.get("kind") == "source_relation"
            and all(isinstance(x, str) and _parse_rulespec_target(x) for x in found)
        ):
            related += found
            # Its type and addresses leave no room for another relation.
            rest.append({k: v for k, v in rule.items() if k != "source_relation"})
        else:
            rest.append(rule)
    if _has_source_relation(rest):
        raise UnverifiableReference("has a source_relation")
    return tuple(dict.fromkeys(related))


def imported_module_citations(
    module_file: Path,
    content_root: Path,
    text: str,
    visited: list[tuple[Path, str]] | None = None,
    related: Sequence[str] = (),
) -> tuple[str, ...]:
    """Every corpus citation of every module the module imports, transitively.

    The validator reads the proof atoms and interpretation citations of each
    directly imported module (``_complete_source_unit_import_bindings`` and
    ``_complete_source_import_proof_context``), whether or not it is a stub.
    Imports are resolved exactly as ``ValidatorPipeline`` resolves them (no
    dependency roots); the closure is transitive, which is a superset. An
    import that does not resolve, an imported module that is not strict
    RuleSpec YAML, or a closure larger than the bound raises
    ``UnverifiableReference``.

    ``related`` are the rules that the module's source relations point to
    (``_related_rules``). Their modules are read as imported ones are, and so are
    those that the relations of any module of the closure point to. A module that
    lacks the rule, or that cites no corpus text of its own, raises
    ``UnverifiableReference`` too, and so do any other source relation and an
    import that the validator does not see (``_import_items``).
    """

    from axiom_encode.harness.validator_pipeline import (
        ValidatorPipeline,
        _resolve_rulespec_import_file_static,
    )

    content_root = content_root.resolve()
    seen: dict[Path, tuple[set[str], set[str]]] = {}
    found: set[str] = set()
    pointed: list[tuple[str, Path]] = []
    items = ValidatorPipeline._extract_import_items(None, text)  # type: ignore[arg-type]
    stack = [(module_file.resolve(), items, tuple(related))]
    while stack:
        current, imports, also = stack.pop()
        for item in (*imports, *also):
            target = _resolve_rulespec_import_file_static(
                item,
                rules_file=current,
                policy_repo_path=content_root,
                rulespec_dependency_roots=(),
            )
            if target is None:
                what = "import" if item in imports else "rule"
                raise UnverifiableReference(
                    f"{what} {item!r} does not resolve in the attested checkout"
                )
            target = target.resolve()
            if item in also:
                pointed.append((item, target))
            if target in seen:
                continue
            seen[target] = (set(), set())
            if len(seen) > _MAX_IMPORT_CLOSURE:
                raise UnverifiableReference("the import closure is too large")
            if target.stat().st_size > _MAX_RULESPEC_BYTES:
                raise UnverifiableReference(f"imported {target.name} is too large")
            raw_bytes = target.read_bytes()
            if visited is not None:
                visited.append((target, hashlib.sha256(raw_bytes).hexdigest()))
            raw = raw_bytes.decode("utf-8")
            try:
                _compose_bounded_yaml(raw, target)
                document = yaml.load(raw, Loader=_UniqueLoader)
            except Exception as exc:
                raise UnverifiableReference(
                    f"imported {target.name} is not strict YAML: {exc}"
                ) from exc
            try:
                follow = _related_rules(document)
                items = _import_items(document, raw)
            except UnverifiableReference as exc:
                raise UnverifiableReference(f"imported {target.name} {exc}") from exc
            problems: list[str] = []
            own = set(_citations(document, problems))
            found.update(own)
            if problems:
                raise UnverifiableReference(
                    f"imported {target.name}: " + "; ".join(problems)
                )
            seen[target] = (_rule_names(document), own)
            stack.append((target, items, follow))
    for item, target in pointed:
        names, own = seen[target]
        if item.rpartition("#")[2] not in names or not own:
            raise UnverifiableReference(
                f"{item!r} is no rule of a module that cites a corpus text"
            )
    return tuple(sorted(found))


def _import_items(document: object, text: str) -> list[str]:
    """The imports of a module as the validator reads them from its text.

    A list or a mapping of names to imports, with one plain entry per line, as
    that reader expects it. An entry in another form, in brackets for example,
    raises ``UnverifiableReference``.
    """

    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    items = ValidatorPipeline._extract_import_items(None, text)  # type: ignore[arg-type]
    listed = document.get("imports") if isinstance(document, Mapping) else None
    if isinstance(listed, Mapping):
        listed = [*listed.values()]
    for item in listed if isinstance(listed, list) else [listed]:
        if item is not None and item not in items:
            raise UnverifiableReference(
                f"lists the import {item!r} in a form that the validator does not read"
            )
    return items


def _rule_names(document: object) -> set[str]:
    rules = document.get("rules") if isinstance(document, Mapping) else None
    return {
        str(rule.get("name"))
        for rule in (rules if isinstance(rules, list) else ())
        if isinstance(rule, Mapping)
    }


def _bound_references(
    repo_root: Path,
    holder: Mapping[str, Any],
    visited: list[tuple[Path, str]] | None = None,
    probes: set[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return the citations, import candidates and problems of bound YAML files."""

    citations: set[str] = set()
    dependencies: set[str] = set()
    problems: list[str] = []
    applied = holder.get("applied_files")
    if not isinstance(applied, list):
        return (), (), ("manifest has no applied_files list",)
    resolved_root = repo_root.resolve()
    content_root, root_problem = _attested_content_root(repo_root, holder)
    for item in applied:
        if not isinstance(item, Mapping):
            problems.append("an applied_files entry is not an object")
            continue
        path = item.get("path")
        digest = item.get("sha256")
        if not isinstance(path, str):
            problems.append("an applied_files entry has no string path")
            continue
        if not path.endswith(_YAML_SUFFIXES):
            if path.lower().endswith(_YAML_SUFFIXES):
                problems.append(f"applied file {path} has an unexpected suffix case")
            continue
        if item.get("deleted") is True:
            continue
        parts = path.split("/")
        if path.startswith("/") or any(part in {"", ".", ".."} for part in parts):
            problems.append(f"applied file path {path!r} is not repository-relative")
            continue
        file_path = repo_root / path
        if (
            file_path.is_symlink()
            or not file_path.is_file()
            or not file_path.resolve().is_relative_to(resolved_root)
            or file_path.resolve() != resolved_root.joinpath(*parts)
        ):
            problems.append(f"applied file {path} is not a regular file")
            continue
        if file_path.stat().st_size > _MAX_RULESPEC_BYTES:
            problems.append(f"applied file {path} is too large")
            continue
        raw = file_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            problems.append(f"applied file {path} differs from the manifest")
            continue
        try:
            text = raw.decode("utf-8")
            # Refuses alias cycles and alias expansion before any value is built.
            _compose_bounded_yaml(text, file_path)
            document = yaml.load(text, Loader=_UniqueLoader)
        except (
            UnicodeError,
            yaml.YAMLError,
            RecursionError,
            _DuplicateKey,
            RuleSpecScanError,
        ) as exc:
            problems.append(f"applied file {path} is not strict YAML: {exc}")
            continue
        local: list[str] = []
        if path.endswith(_TEST_SUFFIXES):
            citations.update(_citations(document, local))
        elif path == _WAIVER_LEDGER_PATH:
            pass
        elif not isinstance(document, Mapping):
            local.append("is not a YAML mapping")
        elif document.get("format") != "rulespec/v1":
            local.append(f"has unsupported format {document.get('format')!r}")
        elif content_root is None:
            local.append(f"cannot be placed: {root_problem}")
        elif not file_path.resolve().is_relative_to(content_root):
            local.append(f"is outside the attested content root {content_root.name}")
        else:
            own = set(_citations(document, local))
            citations.update(own)
            if probes is not None:
                probes.update(_derived_requested_paths(own, file_path))
            try:
                related = _related_rules(document)
                _import_items(document, text)
                dependencies.update(
                    encoder_import_corpus_lookups(
                        file_path, content_root, raw.decode("utf-8")
                    )
                )
                citations.update(
                    imported_module_citations(
                        file_path, content_root, raw.decode("utf-8"), visited, related
                    )
                )
            except UnverifiableReference as exc:
                local.append(NOT_VERIFIABLE_PREFIX + str(exc))
            except ValueError as exc:
                local.append(str(exc))
            except Exception as exc:  # any other resolver failure: unverifiable
                local.append(
                    f"{NOT_VERIFIABLE_PREFIX}import resolution failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        problems.extend(f"applied file {path} {problem}" for problem in local)
    return tuple(sorted(citations)), tuple(sorted(dependencies)), tuple(problems)


def iter_manifest_attestations(manifests_root: Path) -> Iterable[ManifestAttestation]:
    """Yield every manifest under a tree, with or without an attestation."""

    repo_root = manifests_root.parent.parent
    for path in sorted(manifests_root.rglob("*.json")):
        relative = path.relative_to(manifests_root).as_posix()
        if path.is_symlink():
            yield ManifestAttestation(
                relative, None, problems=("manifest is a symlink",)
            )
            continue
        if not path.is_file():
            continue
        if path.stat().st_size > _MAX_MANIFEST_BYTES:
            yield ManifestAttestation(
                relative, None, problems=("manifest is too large",)
            )
            continue
        try:
            payload = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
        except _DuplicateKey as exc:
            yield ManifestAttestation(
                relative, None, problems=(f"manifest JSON has a {exc}",)
            )
            continue
        except (OSError, ValueError):
            yield ManifestAttestation(
                relative, None, problems=("manifest is not valid JSON",)
            )
            continue
        if not isinstance(payload, dict):
            yield ManifestAttestation(
                relative, None, problems=("manifest is not a JSON object",)
            )
            continue
        found = False
        for location in _ATTESTATION_LOCATIONS:
            holder = payload.get(location) if location else payload
            if isinstance(holder, dict) and "source_attestation" in holder:
                found = True
                if location == "retired_manifest":
                    # ``retire`` deletes the files and nests the old manifest;
                    # the guard checks it with every nested entry deleted.
                    holder = {
                        **holder,
                        "applied_files": [
                            {"path": item["path"], "deleted": True}
                            for item in holder.get("applied_files") or []
                            if isinstance(item, Mapping)
                            and isinstance(item.get("path"), str)
                        ],
                    }
                probes: set[str] = set()
                cited, dependencies, problems = _bound_references(
                    repo_root, holder, probes=probes
                )
                if not isinstance(holder["source_attestation"], dict):
                    problems = ("source_attestation is not an object", *problems)
                yield ManifestAttestation(
                    f"{relative}#{location}" if location else relative,
                    holder["source_attestation"],
                    cited,
                    dependencies,
                    problems,
                    tuple(sorted(probes)),
                )
        if not found:
            yield ManifestAttestation(relative, None)


def _load_verified_release(
    path: Path, public_keys: Sequence[str]
) -> VerifiedCorpusReleaseObject:
    if path.stat().st_size > _MAX_RELEASE_OBJECT_BYTES:
        raise CorpusReleaseObjectError(f"release object is too large: {path}")
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, dict):
        raise CorpusReleaseObjectError(f"release object is not an object: {path}")
    return verify_release_object(payload, public_key=list(public_keys))


def corpus_view(
    corpus_root: Path,
    release: VerifiedCorpusReleaseObject,
    public_keys: Sequence[str],
) -> CorpusView:
    """Resolve through the encoder's resolvers over one local corpus."""

    from axiom_encode.corpus_resolver import LocalCorpusRelease

    local = LocalCorpusRelease(
        corpus_root, release.name, release.content_sha256, list(public_keys)
    )
    return _view_of(local)


def _view_of(local: Any) -> CorpusView:
    """Resolve through the encoder's resolvers over one bound local release."""

    from axiom_encode.corpus_resolver import (
        CorpusSourceNotFoundError,
        iter_active_local_corpus_rows,
        resolve_local_corpus_source,
    )
    from axiom_encode.harness.evals import resolve_corpus_source_unit
    from axiom_encode.harness.surrounding_context import page_blocks

    @functools.cache
    def unit(requested: str) -> ResolvedUnitEvidence:
        resolved = resolve_corpus_source_unit(requested, local)
        body = resolved.body.replace("\r\n", "\n").replace("\r", "\n")
        documents = tuple(resolved.amendment_documents)
        return ResolvedUnitEvidence(
            attestation=resolved.source_attestation,
            generation_input_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
            has_amendment_context=bool(documents)
            or resolved.amendment_request is not None,
            amendment_context=json.dumps(
                {
                    "documents": [asdict(document) for document in documents],
                    "request": resolved.amendment_request,
                },
                sort_keys=True,
                default=repr,
            ),
            amendment_citations=tuple(
                sorted({document.citation_path for document in documents})
            ),
            repealed=_repealed(requested),
            unit_digest=unit_object_digest(resolved),
            relocated_unit_digest=_relocated_digest(resolved),
            page_blocks=_other_blocks(requested),
        )

    @functools.cache
    def _manual_rows(jurisdiction: str) -> Mapping[str, Any]:
        rows = iter_active_local_corpus_rows(
            local,
            jurisdiction=jurisdiction,
            document_class="manual",
            # As for the encoder: a block's text can stand in the rows below it.
            include_bodyless=True,
        )
        # Kept for every unit of the manual, without the notes that no one reads.
        return {row.row.citation_path: replace(row, metadata={}) for row in rows}

    def _other_blocks(citation_path: str) -> tuple[tuple[str, str], ...]:
        jurisdiction, document_class = citation_path.split("/")[:2]
        if document_class != "manual":
            return ()
        page = citation_path.rpartition("/")[0] + "/"
        rows = {
            path: row
            for path, row in _manual_rows(jurisdiction).items()
            if path.startswith(page)
        }
        context = page_blocks(citation_path, rows, at_any_length=True)
        return tuple(
            (
                block.citation_path,
                hashlib.sha256(
                    json.dumps([block.heading, block.body]).encode("utf-8")
                ).hexdigest(),
            )
            for block in context.page_blocks
        )

    def _relocated_digest(resolved: Any) -> str | None:
        own = resolved.source_attestation
        path = own.get("provision_file") if isinstance(own, Mapping) else None
        digest = own.get("provision_file_sha256") if isinstance(own, Mapping) else None
        if not isinstance(path, str) or not isinstance(digest, str):
            return None
        return relocated_unit_object_digest(resolved, path, digest)

    def citation(citation_path: str) -> ResolvedCitationEvidence:
        try:
            source = resolve_local_corpus_source(citation_path, local)
        except CorpusSourceNotFoundError as exc:
            raise CitationNotFound(str(exc)) from exc
        files = {(source.provision_file, source.provision_file_sha256)}
        files.update(
            (row.provision_file, row.provision_file_sha256)
            for row in source.component_rows
        )
        return ResolvedCitationEvidence(
            files=tuple(sorted(files)),
            route=(
                source.citation_path,
                json.dumps(
                    [asdict(source.row), [asdict(r) for r in source.component_rows]],
                    sort_keys=True,
                ),
                str(source.slice_required),
            ),
            text_sha256=hashlib.sha256(source.body.encode("utf-8")).hexdigest(),
            repealed=_repealed(citation_path),
        )

    def text(citation_path: str) -> str:
        try:
            return resolve_local_corpus_source(citation_path, local).body
        except CorpusSourceNotFoundError as exc:
            raise CitationNotFound(str(exc)) from exc

    sources = {
        artifact.path: artifact.sha256
        for artifact in local.artifacts
        if artifact.artifact_class == "sources"
    }

    def source_sha256(source_path: object) -> str | None:
        return sources.get(f"data/corpus/{source_path}")

    @functools.cache
    def row_links(provision_file: str) -> Mapping[str, frozenset[str]]:
        return _row_links(_rows(provision_file), _file_version(provision_file))

    @functools.cache
    def _repealed(citation_path: str) -> bool:
        # The validator's status read (_requested_corpus_row_is_repealed).
        from axiom_encode.corpus_resolver import local_corpus_row_is_repealed

        try:
            return bool(local_corpus_row_is_repealed(citation_path, local))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"repealed status unreadable: {exc}") from exc

    def _rows(provision_file: str) -> Iterable[dict[str, Any]]:
        path = local.root / provision_file
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"provisions file is not readable: {provision_file}")
        if path.stat().st_size > _MAX_PROVISIONS_BYTES:
            raise ValueError(f"provisions file is too large: {provision_file}")
        for line in path.read_bytes().splitlines():
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row

    def row_records(provision_file: str) -> tuple[Mapping[str, Any], ...]:
        return tuple(_rows(provision_file))

    def row_citations(provision_file: str) -> frozenset[str]:
        found: set[str] = set()
        for row in _rows(provision_file):
            citation = row.get("citation_path")
            if not isinstance(citation, str):
                raise ValueError(f"{provision_file} has a row without a citation path")
            found.add(citation)
        return frozenset(found)

    def row_scopes(provision_file: str) -> frozenset[str]:
        path = local.root / provision_file
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"provisions file is not readable: {provision_file}")
        if path.stat().st_size > _MAX_PROVISIONS_BYTES:
            raise ValueError(f"provisions file is too large: {provision_file}")
        scopes: set[str] = set()
        for line in path.read_bytes().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                scopes.add(
                    "{}/{}/{}".format(
                        row.get("jurisdiction"),
                        row.get("document_class"),
                        row.get("version"),
                    )
                )
        return frozenset(scopes)

    return CorpusView(
        unit=unit,
        citation=citation,
        row_scopes=row_scopes,
        row_citations=row_citations,
        repealed=_repealed,
        row_records=row_records,
        row_links=row_links,
        text=text,
        source_sha256=source_sha256,
    )


def run_corpus_attestation_carry(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="axiom-encode corpus-attestation-carry",
        description=(
            "Dry run: list, per manifest, whether its source attestation "
            "carries to a new signed corpus release. It verifies the release "
            "objects' signatures but NOT the manifests' signatures. Writes nothing in the "
            "RuleSpec repository; a lock-file corpus checkout may receive the "
            "verified provisions files its locks pin, as corpus-fetch places them."
        ),
    )
    parser.add_argument("--rulespec-repo", type=Path, required=True)
    parser.add_argument(
        "--to-release",
        type=Path,
        required=True,
        help="signed release object JSON of the release the repository would pin",
    )
    parser.add_argument(
        "--from-release",
        type=Path,
        action="append",
        default=[],
        help="signed release object JSON a manifest may attest (repeatable)",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        help="materialized corpus of --to-release",
    )
    parser.add_argument(
        "--from-corpus-path",
        type=Path,
        help="materialized corpus of the attested releases (default: --corpus-path)",
    )
    parser.add_argument(
        "--public-key",
        action="append",
        default=[],
        help=(
            f"current corpus release public key, repeatable (default: "
            f"${RELEASE_OBJECT_PUBLIC_KEY_ENV}); a guard must use the "
            "organization trust root instead"
        ),
    )
    parser.add_argument(
        "--retired-public-key",
        action="append",
        default=[],
        help="retired release key, accepted for attested releases only (repeatable)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(list(argv))

    current_keys = list(args.public_key)
    if not current_keys and os.environ.get(RELEASE_OBJECT_PUBLIC_KEY_ENV):
        current_keys = [os.environ[RELEASE_OBJECT_PUBLIC_KEY_ENV]]
    if not current_keys:
        parser.error(
            f"--public-key or {RELEASE_OBJECT_PUBLIC_KEY_ENV} is required to verify "
            "release objects"
        )
    attested_keys = [*current_keys, *args.retired_public_key]
    try:
        target = _load_verified_release(args.to_release, current_keys)
        attested = [
            _load_verified_release(path, attested_keys) for path in args.from_release
        ]
    except (OSError, ValueError) as exc:
        print(f"corpus-attestation-carry: {exc}", file=sys.stderr)
        return 2
    manifests_root = args.rulespec_repo / ".axiom" / "encoding-manifests"
    if (
        any(
            part.is_symlink()
            for part in (
                args.rulespec_repo,
                args.rulespec_repo / ".axiom",
                manifests_root,
            )
        )
        or not manifests_root.is_dir()
    ):
        print(
            f"corpus-attestation-carry: no manifest directory at {manifests_root}",
            file=sys.stderr,
        )
        return 2
    view_b: CorpusView | None = None
    views_a: dict[tuple[str, str], CorpusView] = {}
    if args.corpus_path is not None:
        from_root = args.from_corpus_path or args.corpus_path
        try:
            view_b = corpus_view(args.corpus_path, target, current_keys)
            for release in attested:
                views_a[(release.name, release.content_sha256)] = corpus_view(
                    from_root, release, attested_keys
                )
        except (OSError, ValueError) as exc:
            print(
                f"corpus-attestation-carry: cannot load a corpus: {exc}",
                file=sys.stderr,
            )
            return 2
    rows: list[dict[str, Any]] = []
    for entry in iter_manifest_attestations(manifests_root):
        attestation = entry.attestation
        if entry.problems:
            verdict = problems_verdict(entry.problems)
        elif attestation is None:
            verdict = CarryVerdict(CarryStatus.NO_ATTESTATION)
        else:
            key = (
                (
                    attestation.get("corpus_release"),
                    attestation.get("corpus_release_content_sha256"),
                )
                if isinstance(attestation, Mapping)
                and isinstance(attestation.get("corpus_release"), str)
                and isinstance(attestation.get("corpus_release_content_sha256"), str)
                else None
            )
            verdict = classify_attestation_carry(
                attestation,
                target=target,
                attested_releases=attested,
                cited_paths=entry.cited_paths,
                dependency_paths=entry.dependency_paths,
                view_a=views_a.get(key) if key else None,
                view_b=view_b,
                probe_paths=entry.probe_paths,
            )
        rows.append(
            {
                "manifest": entry.label,
                "attested_release": attestation.get("corpus_release")
                if isinstance(attestation, Mapping)
                and isinstance(attestation.get("corpus_release"), str)
                else None,
                "status": verdict.status.value,
                "resolution_checked": verdict.resolution_checked,
                "pair_gained_scopes": list(verdict.pair_gained_scopes),
                "successor_file": verdict.successor_file,
                "cited_successor_files": [
                    list(pair) for pair in verdict.cited_successor_files
                ],
                "cited_paths": len(entry.cited_paths),
                "dependency_paths": len(entry.dependency_paths),
                "reasons": list(verdict.reasons),
            }
        )
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    if args.json:
        print(
            json.dumps(
                {"to_release": target.name, "counts": counts, "manifests": rows},
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for row in rows:
            if row["status"] == CarryStatus.NO_ATTESTATION.value:
                continue
            reason = f" ({'; '.join(row['reasons'])})" if row["reasons"] else ""
            checked = str(row["resolution_checked"]).lower()
            print(
                f"{row['status']}\t{row['manifest']}\t"
                f"resolution_checked: {checked}\t"
                f"pair_gained_scopes: {len(row['pair_gained_scopes'])}"
                + (
                    f"\tsuccessor_file: {row['successor_file']}"
                    if row["successor_file"]
                    else ""
                )
                + "".join(
                    f"\tcited_successor_file: {new_file}"
                    for _old_file, new_file in row["cited_successor_files"]
                )
                + reason
            )
        summary = ", ".join(f"{key} {value}" for key, value in sorted(counts.items()))
        print(f"{target.name}: {len(rows)} manifest entries: {summary}")
    uncarried = {
        status
        for status in counts
        if status
        not in {
            CarryStatus.CURRENT.value,
            CarryStatus.CARRIED.value,
            CarryStatus.NO_ATTESTATION.value,
        }
    }
    return 1 if uncarried else 0


# ---------------------------------------------------------------------------
# Guard wiring (C1b). OFF unless the protected base of the RuleSpec repository
# declares ``[workflow_toolchain] corpus_attestation_carry = "verified-carry"``.
# ---------------------------------------------------------------------------

GUARD_SWITCH_PATH = ".axiom/workflow-toolchain.toml"
GUARD_SWITCH_KEY = "corpus_attestation_carry"
GUARD_SWITCH_ON = "verified-carry"
_GUARD_TOOLCHAIN_PATH = ".axiom/toolchain.toml"
_GUARD_PIN_PATHS = frozenset({_GUARD_TOOLCHAIN_PATH, GUARD_SWITCH_PATH})


@dataclass
class GuardCarry:
    """The base pin A, the pinned release B, both resolvers (None: not active)."""

    repo_root: Path
    attested: Any
    target: Any
    view_a: CorpusView | None
    view_b: CorpusView | None
    report: dict[str, Any]
    # Bytes of a regular file in the checked-out head commit's tree, or None.
    head_blob: Callable[[str], bytes | None] | None = None
    # Applied paths of every manifest the carry decided on, for the report.
    applied: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # What the earlier-release rule needs (``_earlier_release``). Without the
    # two readers, the base commit and A's signed time, that rule admits nothing.
    keys: tuple[str, ...] = ()
    base_ref: str | None = None
    base_created: datetime | None = None
    git_show: Callable[[Path, str, str], bytes | None] | None = None
    git_list: Callable[[Path, str, str], Sequence[str]] | None = None
    # (release name, content sha256) -> (verified object, view), or the refusal.
    earlier: dict[tuple[str, str], Any] = field(default_factory=dict)


_ACTIVE_GUARD_CARRY: ContextVar[GuardCarry | None] = ContextVar(
    "axiom_encode_active_guard_carry", default=None
)


MAX_SWITCH_BYTES = 64 * 1024
_MAX_EMBED_DEPTH = 64


def guard_carry_switch_state(raw: bytes | None) -> str:
    """``on`` or ``off`` for workflow-toolchain bytes; never raises.

    Only a parsed ``[workflow_toolchain] corpus_attestation_carry =
    "verified-carry"`` is ``on``. Anything that cannot be parsed (too large,
    not UTF-8, not TOML, too deeply nested) is ``off``, whatever its comments
    say, so the guard then runs and reports exactly as without the carry.
    """

    if raw is None or len(raw) > MAX_SWITCH_BYTES:
        return "off"
    try:
        table = tomllib.loads(raw.decode("utf-8")).get("workflow_toolchain")
    except Exception:  # RecursionError, decoding and TOML errors
        return "off"
    if isinstance(table, dict) and table.get(GUARD_SWITCH_KEY) == GUARD_SWITCH_ON:
        return "on"
    return "off"


def guard_carry_switch_on(raw: bytes | None) -> bool:
    """Whether workflow-toolchain bytes turn the carry on. Anything else is off."""

    return guard_carry_switch_state(raw) == "on"


def embeds_attestation(holder: object) -> bool:
    """Whether a manifest nests another signed manifest with an attestation.

    Iterative and bounded: a manifest nested deeper than the bound counts as
    embedding one (refused), never as a crash.
    """

    stack: list[tuple[object, int]] = [
        (item, 1)
        for key, item in (holder.items() if isinstance(holder, Mapping) else ())
        if key != "source_attestation"
    ]
    while stack:
        value, depth = stack.pop()
        if depth > _MAX_EMBED_DEPTH:
            return True
        if isinstance(value, Mapping):
            if "source_attestation" in value:
                return True
            stack.extend((item, depth + 1) for item in value.values())
        elif isinstance(value, list):
            stack.extend((item, depth + 1) for item in value)
    return False


EMBEDDED_ATTESTATION = "embedded-attestation"
CARRIED_MEANING = (
    "release-identity checks satisfied by the verified carry; "
    "not a statement that the manifest is valid"
)
HEAD_TREE_MISMATCH = "not-in-head-tree"
_MAX_BOUND_BYTES = 16 * 1024 * 1024


def _imported_binding_problem(
    carry: GuardCarry, visited: Sequence[tuple[Path, str]]
) -> str | None:
    """Why an imported module the closure read is not the head tree's blob."""

    root = carry.repo_root.resolve()
    for path, digest in visited:
        try:
            relative = path.resolve().relative_to(root).as_posix()
        except ValueError:
            return f"imported {path} is outside the checkout"
        blob = carry.head_blob(relative) if carry.head_blob else None
        if blob is None or hashlib.sha256(blob).hexdigest() != digest:
            return f"imported {relative} is not the head tree's blob"
    return None


def _head_tree_binding_problem(
    carry: GuardCarry,
    manifest_label: str,
    holder: Mapping[str, Any],
    manifest_sha256: str | None = None,
) -> str | None:
    """Why the files the guard read for this manifest are not the head tree's.

    The carry's change proof is about Git objects; the guard reads the
    filesystem. A manifest is carried only when its own bytes and every
    applied file are the head commit's blobs (deleted entries absent from
    both), so nothing outside the proven change can be carried.
    """

    if carry.head_blob is None:
        return "no head tree reader"
    root = carry.repo_root
    manifest_blob = carry.head_blob(manifest_label)
    if manifest_blob is None:
        return f"{manifest_label} is not in the head tree"
    if manifest_sha256 is not None:
        # The bytes the guard parsed, not a second read of the file.
        if hashlib.sha256(manifest_blob).hexdigest() != manifest_sha256:
            return f"{manifest_label} is not the head tree's blob"
    else:
        manifest = root / manifest_label
        if manifest.is_symlink() or not manifest.is_file():
            return f"{manifest_label} is not a regular file"
        if manifest_blob != manifest.read_bytes():
            return f"{manifest_label} is not the head tree's blob"
    applied = holder.get("applied_files")
    if not isinstance(applied, list):
        return "no applied_files list"
    paths: list[str] = []
    for item in applied:
        path = item.get("path") if isinstance(item, Mapping) else None
        if not isinstance(path, str):
            return "an applied file has no path"
        paths.append(path)
        if item.get("deleted") is True:
            if carry.head_blob(path) is not None or os.path.lexists(root / path):
                return f"deleted {path} is present"
            continue
        blob = carry.head_blob(path)
        if blob is None or hashlib.sha256(blob).hexdigest() != item.get("sha256"):
            return f"{path} is not the head tree's blob"
        file_path = root / path
        if file_path.is_symlink() or not file_path.is_file():
            return f"{path} is not a regular file"
        if file_path.read_bytes() != blob:
            return f"{path} differs from the head tree"
    carry.applied[manifest_label] = tuple(paths)
    return None


OTHER_ISSUES = "carried-with-other-issues"


def _names(text: str, path: str) -> bool:
    """Whether an issue text names a path as a whole token."""

    return re.search(rf"(?<![\w./-]){re.escape(path)}(?![\w./-])", text) is not None


def settle_guard_carry_report(
    report: dict[str, Any],
    issues: Sequence[object],
    applied: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Keep ``carried`` only for manifests the guard passed.

    A carried manifest is moved to ``carried_with_other_issues`` when any
    guard issue names it or one of its applied files. ``guard_passed`` says
    whether the guard returned no issue at all; a ``carried`` list is never
    a statement that the guard passed.
    """

    texts = [str(issue) for issue in issues]
    applied = applied or {}
    carried, other = [], []
    for label in report.get("carried", []):
        names = (label, *applied.get(label, ()))
        if any(_names(text, name) for name in names for text in texts):
            other.append(label)
        else:
            carried.append(label)
    report["carried"] = carried
    report["carried_with_other_issues"] = other
    report["guard_passed"] = not texts
    report["carried_meaning"] = CARRIED_MEANING


def _signed_created_at(raw: bytes, public_keys: Any) -> tuple[str, str, datetime]:
    """Verify one release object and return its name, digest and signed time."""

    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise CorpusReleaseObjectError("release object is not an object")
    verified = verify_release_object(payload, public_key=public_keys)
    created = payload["content"]["created_at"]
    if not isinstance(created, str) or not created.endswith("Z"):
        raise CorpusReleaseObjectError("release object has no UTC created_at")
    moment = datetime.fromisoformat(created.removesuffix("Z") + "+00:00")
    return verified.name, verified.content_sha256, moment


def open_guard_carry(
    repo_path: Path,
    *,
    base_ref: str,
    head_ref: str | None = None,
    local_corpus_release: Any,
    changed: Sequence[str],
    git_show: Callable[[Path, str, str], bytes | None],
    git_list: Callable[[Path, str, str], Sequence[str]] | None = None,
) -> tuple[GuardCarry | None, dict[str, Any] | None]:
    """Return the active carry for one guard run and its report.

    ``git_list(repo, commit, directory)`` returns the file names in one
    directory of a commit's tree. Only the earlier-release rule uses it
    (``_earlier_release``); without it that rule admits nothing.

    ``(None, None)`` when the protected base does not turn the switch on:
    the guard then behaves exactly as without this module. ``(None, report)``
    when the switch is on but a condition fails: today's refusal, with the
    reason in the report.

    The switch and the attested release A come from the protected base
    commit. A is admissible only when it is the protected base's pin, its
    release object verifies with the keyring that verified B, and it was
    signed before B. The change may touch the two toolchain files and, when
    the toolchain pin changes, a waiver ledger approved from the commit blobs.
    Ledger changes require a head ref. Every failure after the switch is on
    keeps today's refusal and is reported.
    """

    if not guard_carry_switch_on(git_show(repo_path, base_ref, GUARD_SWITCH_PATH)):
        return None, None
    report: dict[str, Any] = {
        "switch": GUARD_SWITCH_ON,
        "active": False,
        "carried": [],
        "refused": {},
    }

    changed_set = {Path(path).as_posix() for path in changed}
    waiver_path = validation_waivers.DEFAULT_WAIVER_PATH
    ledger_changed = waiver_path in changed_set

    def inactive(reason: str) -> tuple[None, dict[str, Any]]:
        report["reason"] = reason
        if ledger_changed:
            report.setdefault("ledger_transition", reason)
        return None, report

    from axiom_encode.toolchain import (
        RuleSpecToolchainError,
        parse_rulespec_toolchain_bytes,
    )

    if not changed_set:
        return inactive("the change is empty")
    pin_changes = changed_set - {waiver_path}
    if not pin_changes <= _GUARD_PIN_PATHS or (
        ledger_changed and _GUARD_TOOLCHAIN_PATH not in pin_changes
    ):
        return inactive("the change touches files other than the corpus pin")
    base_toolchain = git_show(repo_path, base_ref, _GUARD_TOOLCHAIN_PATH)
    if ledger_changed:
        if head_ref is None:
            return inactive("the waiver ledger change requires a head commit")
        issues = validation_waivers.corpus_release_repin_ledger_change_issues(
            base_toolchain or b"",
            git_show(repo_path, head_ref, _GUARD_TOOLCHAIN_PATH) or b"",
            git_show(repo_path, base_ref, waiver_path) or b"",
            git_show(repo_path, head_ref, waiver_path) or b"",
        )
        if issues:
            first = issues[0]
            return inactive(f"the waiver ledger change failed {first.check} ({first})")
        report["ledger_transition"] = "admitted"
    if base_toolchain is None:
        return inactive("the protected base has no .axiom/toolchain.toml")
    try:
        base_pin = parse_rulespec_toolchain_bytes(base_toolchain, root=repo_path)
    except RuleSpecToolchainError as exc:
        return inactive(f"the protected base toolchain is invalid: {exc}")
    target = local_corpus_release
    name, content_sha256 = (
        base_pin.corpus_release,
        base_pin.corpus_release_content_sha256,
    )
    report["attested_release"] = name
    report["target_release"] = target.name
    if (name, content_sha256) == (target.name, target.content_sha256):
        return inactive("the change does not move the corpus pin")
    keys = (
        [target.public_key]
        if isinstance(target.public_key, str)
        else list(target.public_key)
    )
    attested_file = Path(target.root) / "releases" / name / f"{content_sha256}.json"
    try:
        if attested_file.is_symlink() or not attested_file.is_file():
            return inactive(f"no release object for the base pin {name}")
        if attested_file.stat().st_size > _MAX_RELEASE_OBJECT_BYTES:
            return inactive("the base pin release object is too large")
        raw_a = attested_file.read_bytes()
        a_name, a_sha256, a_created = _signed_created_at(raw_a, keys)
        if (a_name, a_sha256) != (name, content_sha256):
            return inactive("the base pin release object names another release")
        _b_name, _b_sha256, b_created = _signed_created_at(
            Path(target.release_object_path).read_bytes(), keys
        )
        if (_b_name, _b_sha256) != (target.name, target.content_sha256):
            return inactive("the pinned release object changed while loading")
        if not a_created < b_created:
            return inactive("the base pin was not signed before the new pin")
        attested = verify_release_object(json.loads(raw_a), public_key=keys)
        view_a = corpus_view(Path(target.root), attested, keys)
        view_b = _view_of(target)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return inactive(f"cannot verify the base pin release: {exc}")
    report["active"] = True
    carry = GuardCarry(
        Path(repo_path),
        attested,
        target,
        view_a,
        view_b,
        report,
        keys=tuple(keys),
        base_ref=base_ref,
        base_created=a_created,
        git_show=git_show,
        git_list=git_list,
    )
    return carry, report


MAX_EARLIER_RELEASES = 8
_RELEASE_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")


def _earlier_release(
    carry: GuardCarry, release_id: tuple[object, object]
) -> tuple[VerifiedCorpusReleaseObject, CorpusView] | str:
    """The verified earlier release an attestation names, or why it is refused.

    A release R other than the base pin A is admitted only when all hold:

    * its signed object is in the corpus tree at ``releases/<R>/<sha>.json``,
      names exactly (R, sha), and verifies with the keyring that verified A
      and B;
    * it was signed before A;
    * R is an earlier release of A's pin line: following the declared
      predecessor through the selector files of the axiom-corpus commit that
      A's object signs reaches R, and the selector files of A and R there have
      the digests the two objects sign (``corpus_selector_lineage``).

    Every other case is a refusal, including a missing object, a missing
    reader and more than ``MAX_EARLIER_RELEASES`` distinct releases in one run.
    The result is kept for the run, so one release is verified once.
    """

    name, content_sha256 = release_id
    if (
        not isinstance(name, str)
        or not isinstance(content_sha256, str)
        or _RELEASE_NAME_RE.fullmatch(name) is None
        or _SHA256_HEX_RE.fullmatch(content_sha256) is None
    ):
        return "the attestation names no release identity"
    key = (name, content_sha256)
    if key in carry.earlier:
        return carry.earlier[key]

    label = f"{name}@{content_sha256[:12]}"

    def settle(result: Any) -> Any:
        carry.earlier[key] = result
        if isinstance(result, str):
            carry.report.setdefault("earlier_refused", {})[label] = result
        return result

    if len(carry.earlier) >= MAX_EARLIER_RELEASES:
        reason = "too many earlier releases in one guard run"
        carry.report.setdefault("earlier_refused", {})[label] = reason
        return reason
    if key == (carry.target.name, carry.target.content_sha256):
        return settle("the attestation names the new pin")
    if (
        carry.git_show is None
        or carry.git_list is None
        or carry.base_created is None
        or not carry.keys
    ):
        return settle("no reader for the selector lineage of the base pin")
    corpus_root = Path(carry.target.root)
    keys = list(carry.keys)
    try:
        releases = corpus_root / "releases"
        release_file = releases / name / f"{content_sha256}.json"
        if (
            releases.is_symlink()
            or (releases / name).is_symlink()
            or release_file.is_symlink()
            or not release_file.is_file()
        ):
            return settle(f"no release object for the earlier release {name}")
        if release_file.stat().st_size > _MAX_RELEASE_OBJECT_BYTES:
            return settle("the earlier release object is too large")
        raw = release_file.read_bytes()
        r_name, r_sha256, r_created = _signed_created_at(raw, keys)
        if (r_name, r_sha256) != key:
            return settle("the earlier release object names another release")
        if not r_created < carry.base_created:
            return settle("the earlier release was not signed before the base pin")
        verified = verify_release_object(json.loads(raw), public_key=keys)
        git_show, git_list = carry.git_show, carry.git_list
        chain = prove_earlier_release(
            read=lambda commit, path: git_show(corpus_root, commit, path),
            names=lambda commit: git_list(corpus_root, commit, SELECTOR_DIRECTORY),
            base_name=carry.attested.name,
            base_selector_sha256=carry.attested.selector_sha256,
            base_commit=carry.attested.git_commit,
            earlier_name=verified.name,
            earlier_selector_sha256=verified.selector_sha256,
        )
        view = corpus_view(corpus_root, verified, keys)
    except LineageError as exc:
        return settle(f"not in the selector lineage of the base pin: {exc}")
    except Exception as exc:  # fail closed: keep today's refusal
        return settle(f"cannot verify the earlier release: {exc}")
    carry.report.setdefault("earlier_releases", {})[label] = {
        "release": name,
        "content_sha256": content_sha256,
        "lineage": list(chain),
    }
    return settle((verified, view))


def _base_manifest_problem(
    carry: GuardCarry, manifest_label: str, attestation: Mapping[str, Any]
) -> str | None:
    """Why the protected base does not hold this manifest byte for byte.

    The earlier-release rule is for a manifest that was already on the
    protected base with the same attestation. The head's manifest bytes must
    equal the base commit's blob, and the attestation the guard decides on
    must be that blob's ``source_attestation``.
    """

    if carry.git_show is None or carry.base_ref is None or carry.head_blob is None:
        return "no reader for the protected base manifest"
    base_blob = carry.git_show(carry.repo_root, carry.base_ref, manifest_label)
    if base_blob is None:
        return "the protected base does not hold this manifest"
    if base_blob != carry.head_blob(manifest_label):
        return "the manifest differs from the protected base"
    try:
        base_manifest = json.loads(base_blob)
    except ValueError:
        return "the protected base manifest is not JSON"
    if (
        not isinstance(base_manifest, dict)
        or base_manifest.get("source_attestation") != attestation
    ):
        return "the attestation differs from the protected base manifest"
    return None


@contextmanager
def active_guard_carry(carry: GuardCarry | None) -> Iterator[None]:
    token = _ACTIVE_GUARD_CARRY.set(carry)
    try:
        yield
    finally:
        _ACTIVE_GUARD_CARRY.reset(token)


def guard_carry_accepts(
    attestation: Mapping[str, Any],
    holder: Mapping[str, Any],
    *,
    manifest_label: str,
    manifest_sha256: str | None = None,
) -> bool:
    """Whether the active guard carry admits this manifest's attestation.

    False whenever no carry is active (the switch is off, or a condition of
    ``open_guard_carry`` failed), when the attestation names a release that is
    neither the base pin nor a proven earlier release of its line
    (``_earlier_release``) on a manifest the protected base holds byte for
    byte, and for every verdict other than ``carried`` with resolution
    checked in both materialized releases.
    """

    carry = _ACTIVE_GUARD_CARRY.get()
    if carry is None or carry.view_a is None:
        return False
    try:
        if embeds_attestation(holder):
            # A retirement or replacement nests a signed manifest whose own
            # identity checks the guard runs elsewhere; no carry for either.
            carry.report["refused"][manifest_label] = EMBEDDED_ATTESTATION
            return False
        unbound = _head_tree_binding_problem(
            carry, manifest_label, holder, manifest_sha256
        )
        if unbound is not None:
            carry.report["refused"][manifest_label] = HEAD_TREE_MISMATCH
            return False
    except Exception:  # fail closed: keep today's refusal
        carry.report["refused"][manifest_label] = HEAD_TREE_MISMATCH
        return False
    earlier_name: str | None = None
    try:
        attested, view_a = carry.attested, carry.view_a
        refusal: str | None = None
        release_id = (
            attestation.get("corpus_release"),
            attestation.get("corpus_release_content_sha256"),
        )
        if release_id != (carry.attested.name, carry.attested.content_sha256):
            # Not attested to the base pin. Admissible only as an attestation
            # to a proven earlier release of the same pin line, on a manifest
            # the protected base already holds byte for byte.
            found = _earlier_release(carry, release_id)
            if isinstance(found, str):
                refusal = found
            else:
                refusal = _base_manifest_problem(carry, manifest_label, attestation)
                attested, view_a = found
                earlier_name = attested.name
        if refusal is not None:
            # Keep why: the release itself may have been proven while the
            # manifest was not the protected base's.
            carry.report.setdefault("refused_reason", {})[manifest_label] = refusal
            verdict = CarryVerdict(
                CarryStatus.NOT_IN_LINEAGE,
                ("not attested to the base pin", refusal),
            )
        else:
            visited: list[tuple[Path, str]] = []
            probes: set[str] = set()
            cited, dependencies, problems = _bound_references(
                carry.repo_root, holder, visited, probes
            )
            unbound_import = _imported_binding_problem(carry, visited)
            if unbound_import is not None:
                carry.report["refused"][manifest_label] = HEAD_TREE_MISMATCH
                return False
            if problems:
                verdict = problems_verdict(problems)
            else:
                verdict = classify_attestation_carry(
                    attestation,
                    target=carry.target,
                    attested_releases=[attested],
                    cited_paths=cited,
                    dependency_paths=dependencies,
                    view_a=view_a,
                    view_b=carry.view_b,
                    probe_paths=tuple(sorted(probes)),
                )
    except Exception as exc:  # fail closed: keep today's refusal
        verdict = CarryVerdict(CarryStatus.NOT_VERIFIABLE, (f"carry failed: {exc}",))
    accepted = (
        verdict.status is CarryStatus.CARRIED and verdict.resolution_checked is True
    )
    if accepted:
        if manifest_label not in carry.report["carried"]:
            carry.report["carried"].append(manifest_label)
        if verdict.successor_file is not None:
            carry.report.setdefault("carried_from_successor_file", {})[
                manifest_label
            ] = verdict.successor_file
        if earlier_name is not None:
            carry.report.setdefault("carried_from_earlier_release", {})[
                manifest_label
            ] = earlier_name
    else:
        carry.report["refused"][manifest_label] = verdict.status.value
    return accepted


def guard_pin_move_issues(
    attestation: Mapping[str, Any], holder: Mapping[str, Any], *, manifest_label: str
) -> list[ValidationIssue]:
    """The finding on a manifest that does not carry across a corpus pin move.

    Empty without a pin move, for a manifest that names one of the two pins,
    and when everything the manifest rests on reads the same at both. A
    comparison that fails is a finding.
    """

    carry = _ACTIVE_GUARD_CARRY.get()
    if carry is None:
        return []
    named = [attestation.get(field) for field in RELEASE_IDENTITY_FIELDS[:2]]
    if any(
        pin is not None and named == [pin.name, pin.content_sha256]
        for pin in (carry.attested, carry.target)
    ):
        return []
    try:
        reason = _pins_difference(carry, attestation, holder)
    except Exception as exc:
        reason = f"the comparison failed: {type(exc).__name__}: {exc}"
    if reason is None:
        return []
    return [
        ValidationIssue(
            f"{manifest_label} names neither corpus pin, and what it rests on is "
            f"not shown to read the same at both: {reason}",
            check=GUARD_CARRY_PINS_DIFFER,
            subject=IssueSubject(field="attestation_carry"),
        )
    ]


def _pins_difference(
    carry: GuardCarry, attestation: Mapping[str, Any], holder: Mapping[str, Any]
) -> str | None:
    """Why a manifest's texts are not shown equal at both pins; None when they are.

    The base pin's own resolution of the manifest's unit is classified against
    the new pin, with every reference of the manifest's files as the head
    commit holds them. The release that the manifest names is not read. The
    waiver ledger cites nothing and is left out.
    """

    if carry.view_a is None:
        return carry.report["reason"]
    unit = carry.view_a.unit(attestation["requested_corpus_citation_path"])
    at_base = {
        **unit.attestation,
        "generation_input_sha256": unit.generation_input_sha256,
        "rulespec_root": attestation.get("rulespec_root"),
    }
    files = [
        {**item, "sha256": hashlib.sha256(blob or b"").hexdigest()}
        for item in holder["applied_files"]
        if item["path"] != _WAIVER_LEDGER_PATH
        for blob in [carry.head_blob(item["path"])]
    ]
    visited: list[tuple[Path, str]] = []
    probes: set[str] = set()
    cited, dependencies, problems = _bound_references(
        carry.repo_root,
        {"source_attestation": at_base, "applied_files": files},
        visited,
        probes,
    )
    problem = "; ".join(problems) or _imported_binding_problem(carry, visited)
    if problem:
        return problem
    verdict = classify_attestation_carry(
        at_base,
        target=carry.target,
        attested_releases=[carry.attested],
        cited_paths=cited,
        dependency_paths=dependencies,
        view_a=carry.view_a,
        view_b=carry.view_b,
        probe_paths=tuple(sorted(probes)),
    )
    if verdict.status is CarryStatus.CARRIED and verdict.resolution_checked is True:
        return None
    return f"{verdict.status.value}: {'; '.join(verdict.reasons)}"


def guard_carry_report_text(report: Mapping[str, Any]) -> str:
    """Plain-text form of the guard's carry report (count and full list)."""

    carried = list(report.get("carried", []))
    refused = dict(report.get("refused", {}))
    reason = report.get("reason")
    ledger_transition = report.get("ledger_transition")
    lines = [
        "Corpus attestation carry: "
        + ("active" if report.get("active") else "inactive")
        + (f" ({reason})" if reason and reason != ledger_transition else "")
    ]
    if ledger_transition is not None:
        lines.append(f"Waiver ledger transition: {ledger_transition}")
    if report.get("active"):
        if "guard_passed" in report:
            lines.append("Guard passed: " + ("yes" if report["guard_passed"] else "no"))
        lines.append(f"'carried' means: {CARRIED_MEANING}")
        lines.append(
            f"Carried from {report.get('attested_release')} to "
            f"{report.get('target_release')}: {len(carried)}; "
            f"not carried: {len(refused)}"
        )
        lines.extend(f"- carried {label}" for label in carried)
        lines.extend(
            f"- carried, other issues remain {label}"
            for label in report.get("carried_with_other_issues", [])
        )
        lines.extend(
            f"- not carried ({status}) {label}"
            for label, status in sorted(refused.items())
        )
        lines.extend(
            f"- carried from earlier release {release}: {label}"
            for label, release in sorted(
                dict(report.get("carried_from_earlier_release", {})).items()
            )
        )
        lines.extend(
            f"- earlier release {release}: lineage {' -> '.join(entry['lineage'])}"
            for release, entry in sorted(
                dict(report.get("earlier_releases", {})).items()
            )
        )
        lines.extend(
            f"- earlier release refused {release}: {why}"
            for release, why in sorted(dict(report.get("earlier_refused", {})).items())
        )
    return "\n".join(lines)
