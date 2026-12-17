"""Refuse a rule or version key that the rules engine does not read.

The engine's RuleSpec reader ignores an unknown key in a rule and in a rule
version (``RuleDefinition`` and ``RuleVersion`` have no
``deny_unknown_fields``). A misspelt or invented key therefore compiles, and
what it was meant to say is dropped without a message. The case that showed
it: a parameter version whose end date was written ``effective_until``. The
engine reads ``effective_to`` (alias ``to``), so the version had no end and
the limit stayed in force after the date the source states.

Which keys the engine reads is not a list kept here. The engine publishes
``schemas/rulespec-module.v1.schema.json``, written by its ``src/schema.rs``
and pinned to its reader by its own golden-file and conformance tests. The
committed snapshot ``data/engine_rulespec_read_keys.json`` is derived from
that file at the engine commit this repository's CI pins
(:func:`snapshot_from_engine_checkout`). Two tests hold it there: one compares
the snapshot's engine commit with ``AXIOM_RULES_ENGINE_REF`` in
``.github/workflows/ci.yml``, and a real-engine test derives the snapshot
again from the pinned checkout and compares every byte. So a pin move without
a new snapshot fails, and the snapshot cannot be edited by hand unseen.

Scope, on purpose:

* Only ``rules[]`` and ``rules[].versions[]``. These are the levels that hold
  a rule's shape, its formula, its values and its dates, and the levels where
  the engine ignores a key silently. ``module`` is descriptive and inert in
  the engine, and the encoder keeps its own records there
  (``proof_validation``, ``deferred_outputs``); the nested blocks the engine
  already refuses (``source_verification``, ``encoding_provenance``,
  ``interpretations``) need no second check.
* ``rules[].metadata`` stays allowed. The engine documents it as a tooling
  side channel that it ignores, and the encoder writes proof atoms and
  ``private`` there. A rule-level ``proof`` stays allowed too: the encoder's
  proof readers take it where ``metadata.proof`` is absent. These two are the
  encoder-side keys at these levels (:data:`ENCODER_RULE_KEYS`); a version
  has none.
* Keys of ``versions[].values`` are table row keys, not field names, and are
  not judged here.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Iterator, Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

SNAPSHOT_SCHEMA = "axiom-encode/engine-rulespec-read-keys/v1"
SNAPSHOT_RESOURCE = "data/engine_rulespec_read_keys.json"
#: The engine's published module schema, relative to an engine checkout.
ENGINE_SCHEMA_PATH = "schemas/rulespec-module.v1.schema.json"
LEVELS = ("rule", "version")

#: Rule keys the encoder's own readers take and the engine ignores by design:
#: the ``metadata`` block, and a rule-level ``proof`` (read where
#: ``metadata.proof`` is absent). Not a list of engine keys: those come from
#: the snapshot.
ENCODER_RULE_KEYS = frozenset({"metadata", "proof"})

_SITE = "axiom_encode/harness/engine_read_keys.py"
_CATEGORY = "rulespec:engine-unread-key"

_REQUIRES = (
    "Every key of a rule and of a rule version is a key the pinned Axiom rules "
    "engine reads, or the rule's `metadata` or `proof` block."
)
_WHY = (
    "The engine ignores a key it does not know at these levels and reports "
    "nothing. A misspelt or invented key compiles, and the date, formula or "
    "attribute it was meant to state is dropped: a version whose end date is "
    "under an unknown key has no end."
)

CHECK_VERSION_KEY_UNREAD = declare_check(
    f"{_CATEGORY}/version",
    title="A rule version has a key the rules engine does not read",
    requires=_REQUIRES,
    why=_WHY,
    fix=(
        "Rename the key to the one the engine reads, or remove it. A version "
        "holds only `effective_from` (alias `from`), `effective_to` (alias "
        "`to`), `formula` and `values`. Write the last day a version applies "
        "as `effective_to: 'YYYY-MM-DD'`. Put a note or provenance in the "
        "rule's `metadata`, not in a version."
    ),
    cause="encoder_output",
    gate="ci",
    site=f"{_SITE}:find_engine_unread_key_issues",
)

CHECK_RULE_KEY_UNREAD = declare_check(
    f"{_CATEGORY}/rule",
    title="A rule has a key the rules engine does not read",
    requires=_REQUIRES,
    why=_WHY,
    fix=(
        "Rename the key to the one the engine reads, or remove it. Put a note, "
        "a proof or a tooling flag (for example `private: true`) under the "
        "rule's `metadata`; the expected field lists the keys the engine "
        "reads in a rule."
    ),
    cause="encoder_output",
    gate="ci",
    site=f"{_SITE}:find_engine_unread_key_issues",
)

_CHECKS = {"rule": CHECK_RULE_KEY_UNREAD, "version": CHECK_VERSION_KEY_UNREAD}


def _object_schema(node: Any, where: str) -> Mapping[str, Any]:
    """The schema of one object level; refuse a shape this module cannot read."""
    properties = node.get("properties") if isinstance(node, Mapping) else None
    if not isinstance(properties, Mapping) or not properties:
        raise ValueError(
            f"The engine module schema has no `properties` at {where}; its "
            "shape changed, so the read keys cannot be derived from it."
        )
    if not all(isinstance(key, str) and key for key in properties):
        raise ValueError(f"The engine module schema has a non-text key at {where}.")
    return node


def _items(node: Mapping[str, Any], name: str, where: str) -> Any:
    array = node["properties"].get(name)
    if not isinstance(array, Mapping) or "items" not in array:
        raise ValueError(
            f"The engine module schema has no `{name}` item schema at {where}; "
            "its shape changed, so the read keys cannot be derived from it."
        )
    return array["items"]


def read_keys_from_engine_schema(schema: Any) -> dict[str, list[str]]:
    """The keys the engine reads in a rule and in a rule version, sorted.

    ``schema`` is the engine's parsed ``rulespec-module.v1`` schema. Aliases
    (``from``, ``to``) are properties of that schema, so they are included.
    """
    root = _object_schema(schema, "the document root")
    rule = _object_schema(_items(root, "rules", "the document root"), "rules[]")
    version = _object_schema(_items(rule, "versions", "rules[]"), "rules[].versions[]")
    return {
        "rule": sorted(rule["properties"]),
        "version": sorted(version["properties"]),
    }


def snapshot_from_engine_checkout(engine_checkout: Path, engine_ref: str) -> str:
    """The exact text of the committed snapshot for one engine checkout.

    ``engine_ref`` is the commit of ``engine_checkout``; the caller reads it
    from the checkout (``git rev-parse HEAD``). Regenerate after a move of
    ``AXIOM_RULES_ENGINE_REF`` in ``.github/workflows/ci.yml``::

        python -m axiom_encode.harness.engine_read_keys <engine checkout> <commit>
    """
    raw = (Path(engine_checkout) / ENGINE_SCHEMA_PATH).read_bytes()
    document = {
        "schema": SNAPSHOT_SCHEMA,
        "engine_ref": engine_ref,
        "engine_schema_path": ENGINE_SCHEMA_PATH,
        "engine_schema_sha256": hashlib.sha256(raw).hexdigest(),
        "levels": read_keys_from_engine_schema(json.loads(raw)),
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


def committed_snapshot_text() -> str:
    return (
        resources.files("axiom_encode")
        .joinpath(SNAPSHOT_RESOURCE)
        .read_text(encoding="utf-8")
    )


@functools.lru_cache(maxsize=1)
def engine_read_keys() -> Mapping[str, frozenset[str]]:
    """The committed snapshot: level name to the keys the pinned engine reads."""
    document = json.loads(committed_snapshot_text())
    if document.get("schema") != SNAPSHOT_SCHEMA:
        raise ValueError(
            f"Unexpected engine read-key snapshot schema: {document.get('schema')!r}"
        )
    levels = document.get("levels")
    if not isinstance(levels, Mapping) or sorted(levels) != sorted(LEVELS):
        raise ValueError("The engine read-key snapshot does not hold both levels.")
    read: dict[str, frozenset[str]] = {}
    for level in LEVELS:
        keys = levels[level]
        if (
            not isinstance(keys, list)
            or not keys
            or not all(isinstance(key, str) and key for key in keys)
        ):
            raise ValueError(f"The engine read-key snapshot level `{level}` is empty.")
        read[level] = frozenset(keys)
    return read


def _key_text(key: object) -> str:
    """A candidate's key as one short line, safe to put in a message."""
    text = key if isinstance(key, str) else repr(key)
    text = " ".join(text.split())
    return text if len(text) <= 80 else f"{text[:77]}..."


def _issue(
    level: str,
    key: object,
    *,
    rule_name: str,
    rule_index: int,
    version_index: int | None,
    module: str | None,
    read: frozenset[str],
) -> ValidationIssue:
    shown = _key_text(key)
    if version_index is None:
        where = f"Rule `{rule_name}`"
        field = f"rules[{rule_index}].{shown}"
        allowed = sorted(read | ENCODER_RULE_KEYS)
    else:
        where = f"Version {version_index + 1} of rule `{rule_name}`"
        field = f"rules[{rule_index}].versions[{version_index}].{shown}"
        allowed = sorted(read)
    return ValidationIssue(
        f"[{_CATEGORY}] {where} has the key `{shown}`, which the Axiom rules "
        "engine does not read. The engine ignores it without a message, so "
        "what it states has no effect. Rename it to the key the engine reads "
        "or remove it.",
        check=_CHECKS[level],
        subject=IssueSubject(module=module, rule=rule_name, field=field),
        expected="only keys the engine reads: " + ", ".join(allowed),
        found=shown,
    )


def find_engine_unread_key_issues(
    content: str, *, module: str | None = None
) -> list[ValidationIssue]:
    """One issue per rule key or version key that the pinned engine ignores.

    A document that does not parse, or that is not a ``rulespec/v1`` mapping,
    gives no issue here: the YAML preflight and the compile step report it.
    """
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError):
        return []
    if not isinstance(payload, dict) or payload.get("format") != "rulespec/v1":
        return []
    rules = payload.get("rules")
    if not isinstance(rules, list):
        return []
    return list(_unread_key_issues(rules, module, engine_read_keys()))


def _unread_key_issues(
    rules: list[Any], module: str | None, read: Mapping[str, frozenset[str]]
) -> Iterator[ValidationIssue]:
    rule_keys = read["rule"] | ENCODER_RULE_KEYS
    for rule_index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            continue
        name = rule.get("name")
        rule_name = _key_text(name) if isinstance(name, str) and name else "?"
        for key in rule:
            if key not in rule_keys:
                yield _issue(
                    "rule",
                    key,
                    rule_name=rule_name,
                    rule_index=rule_index,
                    version_index=None,
                    module=module,
                    read=read["rule"],
                )
        versions = rule.get("versions")
        if not isinstance(versions, list):
            continue
        for version_index, version in enumerate(versions):
            if not isinstance(version, dict):
                continue
            for key in version:
                if key not in read["version"]:
                    yield _issue(
                        "version",
                        key,
                        rule_name=rule_name,
                        rule_index=rule_index,
                        version_index=version_index,
                        module=module,
                        read=read["version"],
                    )


if __name__ == "__main__":  # pragma: no cover - maintenance entry point
    import sys

    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: python -m axiom_encode.harness.engine_read_keys "
            "<engine checkout> <engine commit>"
        )
    sys.stdout.write(snapshot_from_engine_checkout(Path(sys.argv[1]), sys.argv[2]))
