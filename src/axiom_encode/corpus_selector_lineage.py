"""Proof that one signed corpus release is an earlier release of a pin line.

The guard's attestation carry admits a manifest attested to the protected
base pin A. A manifest that was carried across an earlier pin move still
names the release R it was signed on. To admit such a manifest the guard
needs to know that R is an earlier release of the line that leads to A, and
not a release of another line (a fork, another jurisdiction, a trial cut).

What a signed release object proves: its name, its ``created_at``, the
digest of its selector (name, scopes and quality profile) and the
axiom-corpus commit it was built from (``git.commit``). It does not name its
predecessor. The predecessor is declared in the selector file's description
(``manifests/releases/<name>.json`` in axiom-corpus): the first other tracked
selector that the description names (axiom-corpus
``selector_lineage.declared_predecessor``).

So the proof reads selector files, and it reads them only from the commit
that A's signed object names:

1. the selector of A at that commit has the digest A's object signs;
2. following the declared predecessor from A reaches a selector named R,
   with no cycle, within ``MAX_EDGES`` edges;
3. that selector has the digest R's object signs.

The edges come from prose in a commit that A's signature binds. The two ends
are bound to the signed objects by digest. An intermediate selector has no
signed digest here; it must only be a well-formed selector (known fields, plain
scopes, the known quality profile). Every failure raises
``LineageError``: an unreadable commit, a missing or malformed selector, a
layered selector, a digest that differs, a chain that ends or loops.

This module reads nothing itself. The caller supplies ``read(commit, path)``
(bytes of one regular file in that commit's tree, or None) and
``names(commit)`` (the file names in ``manifests/releases`` of that commit).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Collection
from typing import Any

SELECTOR_DIRECTORY = "manifests/releases"
MAX_EDGES = 64
MAX_SELECTOR_BYTES = 4 * 1024 * 1024
MAX_TRACKED_SELECTORS = 100_000

_NAME = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_NAME_RUN = re.compile(_NAME)
_NAME_FULL = re.compile(_NAME)
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SELECTOR_KEYS = frozenset({"name", "description", "scopes", "quality_profile"})
_SCOPE_KEYS = frozenset({"jurisdiction", "document_class", "version"})
# The one quality profile a signed release object may name (corpus_release).
_QUALITY_PROFILES = frozenset({"complete-expression-dates-v1"})
_SCOPE_FIELD = {
    "jurisdiction": re.compile(r"[a-z]{2}(?:-[a-z0-9]+)*"),
    "document_class": re.compile(r"[a-z][a-z0-9_-]*"),
    "version": re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*"),
}


class LineageError(ValueError):
    """The lineage cannot be proven; the caller keeps its refusal."""


def selector_sha256(selector: dict[str, Any]) -> str:
    """Digest of a selector file's identity, as axiom-corpus signs it.

    Refuses a selector with a layered scope: this proof does not model
    layers, and an unknown field must never be hashed around.
    """

    if not isinstance(selector, dict) or not set(selector) <= _SELECTOR_KEYS:
        raise LineageError("selector has an unknown field")
    name, scopes = selector.get("name"), selector.get("scopes")
    if not isinstance(name, str) or not isinstance(scopes, list) or not scopes:
        raise LineageError("selector has no name or no scopes")
    for scope in scopes:
        if (
            not isinstance(scope, dict)
            or set(scope) != _SCOPE_KEYS
            or not all(
                isinstance(scope[field], str) and pattern.fullmatch(scope[field])
                for field, pattern in _SCOPE_FIELD.items()
            )
        ):
            raise LineageError("selector scope is not a plain primary scope")
    identity: dict[str, Any] = {"name": name, "scopes": scopes}
    profile = selector.get("quality_profile")
    if profile is not None:
        if profile not in _QUALITY_PROFILES:
            raise LineageError("selector quality_profile is not a known profile")
        identity["quality_profile"] = profile
    return hashlib.sha256(
        json.dumps(
            identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
    ).hexdigest()


def declared_predecessor(
    name: str, description: object, tracked: Collection[str]
) -> str | None:
    """The first tracked selector other than ``name`` that the description names."""

    if not isinstance(description, str):
        return None
    for match in _NAME_RUN.finditer(description):
        named = match.group(0)
        if named != name and named in tracked:
            return named
    return None


def _tracked(names: Callable[[str], Collection[str]], commit: str) -> frozenset[str]:
    listed = names(commit)
    if len(listed) > MAX_TRACKED_SELECTORS:
        raise LineageError("the corpus commit holds too many selector files")
    tracked = frozenset(
        entry.removesuffix(".json")
        for entry in listed
        if isinstance(entry, str)
        and entry.endswith(".json")
        and _NAME_FULL.fullmatch(entry.removesuffix(".json"))
    )
    if not tracked:
        raise LineageError("the corpus commit holds no selector file")
    return tracked


def _selector(
    read: Callable[[str, str], bytes | None], commit: str, name: str
) -> dict[str, Any]:
    raw = read(commit, f"{SELECTOR_DIRECTORY}/{name}.json")
    if raw is None:
        raise LineageError(f"no selector file for {name} at the base pin's commit")
    if len(raw) > MAX_SELECTOR_BYTES:
        raise LineageError(f"the selector file of {name} is too large")
    try:
        selector = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise LineageError(f"the selector file of {name} is not JSON") from exc
    if not isinstance(selector, dict) or selector.get("name") != name:
        raise LineageError(f"the selector file of {name} names another selector")
    return selector


def prove_earlier_release(
    *,
    read: Callable[[str, str], bytes | None],
    names: Callable[[str], Collection[str]],
    base_name: str,
    base_selector_sha256: str,
    base_commit: str,
    earlier_name: str,
    earlier_selector_sha256: str,
) -> tuple[str, ...]:
    """Return the chain of selector names from the base pin to the earlier release.

    Raises ``LineageError`` unless the three conditions of the module text hold.
    """

    if not isinstance(base_commit, str) or not _COMMIT.fullmatch(base_commit):
        raise LineageError("the base pin signs no full corpus commit")
    for name in (base_name, earlier_name):
        if not isinstance(name, str) or not _NAME_FULL.fullmatch(name):
            raise LineageError("a release name is not a selector name")
    if base_name == earlier_name:
        raise LineageError("the earlier release is the base pin")
    try:
        tracked = _tracked(names, base_commit)
        chain = [base_name]
        current = base_name
        while True:
            selector = _selector(read, base_commit, current)
            digest = selector_sha256(selector)
            if current == base_name and digest != base_selector_sha256:
                raise LineageError(
                    "the base pin's selector file does not have the signed digest"
                )
            predecessor = declared_predecessor(
                current, selector.get("description"), tracked
            )
            if current == earlier_name:
                if digest != earlier_selector_sha256:
                    raise LineageError(
                        "the earlier release's selector file does not have the "
                        "signed digest"
                    )
                # The earlier release may not lead back into the chain.
                if predecessor is not None and predecessor in chain:
                    raise LineageError(
                        "the selector lineage of the base pin has a cycle"
                    )
                return tuple(chain)
            if len(chain) > MAX_EDGES:
                raise LineageError(
                    f"the earlier release is not within {MAX_EDGES} predecessors "
                    "of the base pin"
                )
            if predecessor is None:
                raise LineageError(
                    f"the selector lineage of the base pin ends at {current}"
                )
            if predecessor in chain:
                raise LineageError("the selector lineage of the base pin has a cycle")
            chain.append(predecessor)
            current = predecessor
    except LineageError:
        raise
    except Exception as exc:  # fail closed: any reader failure is no proof
        raise LineageError(
            f"cannot read the selector lineage: {type(exc).__name__}: {exc}"
        ) from exc
