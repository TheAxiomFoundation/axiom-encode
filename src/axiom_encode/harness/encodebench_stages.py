"""Pipeline stage of each validator check, for EncodeBench failure location.

EncodeBench reports where an encode failed, not only which gate refused it
last. The committed table ``data/encodebench_check_stages.json`` places every
declared check (``data/check_registry.json``) in exactly one stage, in
pipeline order. Untyped validator messages are placed by their message
category (``[complete-source-unit:tests] ...``), by their
``classify_validation_issue`` class, or by a listed class prefix. Anything
else is ``unmapped``: it is counted and shown, never guessed.

``tests/test_encodebench.py`` fails when the registry gains a check id that
the table does not place, and when the table names a check that no longer
exists.
"""

from __future__ import annotations

import functools
import json
import re
from importlib import resources
from typing import Any, Mapping

STAGE_TABLE_SCHEMA = "axiom-encode/encodebench-check-stages/v1"
STAGE_TABLE_RESOURCE = "data/encodebench_check_stages.json"
UNMAPPED = "unmapped"

#: Gate prefixes of the queue's ``validation_failure_counts`` keys
#: (``<gate>:<class or check id>``).
QUEUE_GATE_PREFIXES = (
    "ci:",
    "compile:",
    "numeric_occurrence:",
    "overlay:",
    "validation:",
)


@functools.lru_cache(maxsize=1)
def stage_table() -> Mapping[str, Any]:
    """The committed check-to-stage table."""
    text = (
        resources.files("axiom_encode")
        .joinpath(STAGE_TABLE_RESOURCE)
        .read_text(encoding="utf-8")
    )
    table = json.loads(text)
    if table.get("schema") != STAGE_TABLE_SCHEMA:
        raise ValueError(f"Unexpected stage table schema: {table.get('schema')!r}")
    return table


def stages() -> tuple[str, ...]:
    """All stages, in pipeline order (``unmapped`` last)."""
    return tuple(stage_table()["stages"])


def report_only_stages() -> frozenset[str]:
    """Stages whose findings are recorded but never refuse a candidate."""
    return frozenset(stage_table()["report_only_stages"])


def stage_for_check(check_id: str, *, gate: str | None = None) -> str:
    """Stage of a declared check id; ``unmapped`` when the table lacks it."""
    table = stage_table()
    stage = table["checks"].get(check_id)
    if stage is not None:
        return stage
    if gate is not None and gate in table["gate_rules"]:
        return table["gate_rules"][gate]
    return UNMAPPED


def stage_for_message_class(message_class: str) -> str:
    """Stage of an untyped message class (or a check id used as a class)."""
    table = stage_table()
    if message_class in table["checks"]:
        return table["checks"][message_class]
    if message_class in table["message_classes"]:
        return table["message_classes"][message_class]
    if message_class in table["message_categories"]:
        return table["message_categories"][message_class]
    for prefix, stage in table["message_class_prefixes"].items():
        if message_class.startswith(prefix):
            return stage
    return UNMAPPED


def stage_for_failure_key(key: str) -> str:
    """Stage of one ``<gate>:<class>`` key of a queue attempt record.

    A gate listed in ``failure_key_gates`` (the reviewer's free-text findings)
    places the key by its gate. Otherwise the gate prefix is stripped once;
    ``compile:compile:rules-engine/failed`` keeps its inner check id.
    """
    gate, _, tail = key.partition(":")
    if tail and gate in stage_table()["failure_key_gates"]:
        return stage_table()["failure_key_gates"][gate]
    rest = key
    for prefix in QUEUE_GATE_PREFIXES:
        if rest.startswith(prefix):
            rest = rest[len(prefix) :]
            break
    return stage_for_message_class(rest)


@functools.lru_cache(maxsize=1)
def _message_patterns() -> tuple[tuple[re.Pattern[str], str, frozenset[str]], ...]:
    return tuple(
        (
            re.compile(entry["pattern"]),
            entry["stage"],
            frozenset(entry.get("prevents", ())),
        )
        for entry in stage_table().get("message_patterns", [])
    )


def prevented_stages(message: str) -> frozenset[str]:
    """Stages that did not run because of this message (a CI short circuit).

    The producer stops CI at the message (validation target not canonical,
    RuleSpec YAML preflight); findings computed outside CI may still be
    appended after it. Empty for every other message.
    """
    for pattern, _stage, prevents in _message_patterns():
        if pattern.search(message):
            return prevents
    return frozenset()


def prevented_stages_for_failure_key(key: str) -> frozenset[str]:
    """``prevented_stages`` for a queue ``<gate>:<class>`` key."""
    _gate, _, rest = key.partition(":")
    for entry in stage_table().get("message_patterns", []):
        prefix = entry.get("class_prefix")
        if prefix and rest.startswith(prefix):
            return frozenset(entry.get("prevents", ()))
    return frozenset()


def stage_for_message(message: str) -> str:
    """Stage of one validator message string from an ``eval-suite`` result.

    Listed message patterns win: they place the messages after which a
    later step did not run (a malformed or missing companion test file,
    the CI preflight) where the producer means them, before the generic
    ``schema`` class would place them in ``compile``.
    """
    from axiom_encode.checks import _CATEGORY_RE
    from axiom_encode.harness.evals import classify_validation_issue

    for pattern, stage, _short in _message_patterns():
        if pattern.search(message):
            return stage
    match = _CATEGORY_RE.match(message)
    if match is not None:
        stage = stage_for_message_class(match.group(1))
        if stage != UNMAPPED:
            return stage
    return stage_for_message_class(classify_validation_issue(message))
