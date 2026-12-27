"""The entity of a result in an old rule file, written down for that exact file.

``existing-target-oracle-contract`` tells a replacement which entity each mapped
result must have. It takes that from the names of a relation, and the names don't
say which side counts (#1763). For some old files it therefore asks for the wrong
entity (#3264): a credit of a tax unit was asked for as a result about a person.

Nothing is inferred here. A line of the registry says, for one result of one exact
file, that the entity which this file declares is right, and which words of the law
show it. The check then keeps that entity. A line applies only if the path, the
SHA-256 of the file's text and the name match, and if the file declares the entity of
the line. In every other case the check does what it did before.

A new version of a file has another digest, so it needs lines of its own.
See docs/reviewed-result-entities.md.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import lru_cache
from importlib.resources import files
from typing import Any

REGISTRY_PATH = "data/reviewed_result_entities.jsonl"

_FORMS = {
    "rulespec_path": re.compile(r"[a-z]{2}(?:-[a-z]+)?(?:/[A-Za-z0-9_.-]+)+\.yaml"),
    "rulespec_sha256": re.compile(r"[0-9a-f]{64}"),
    "rule": re.compile(r"[a-z][a-z0-9_]*"),
    "entity": re.compile(r"[A-Z][A-Za-z]*"),
    "citation_path": re.compile(r"[a-z]{2}(?:-[a-z]+)?(?:/[A-Za-z0-9_.-]+)+"),
}


@dataclass(frozen=True)
class ReviewedResultEntity:
    """One line: the declared entity of one result of one exact file is right."""

    rulespec_path: str
    rulespec_sha256: str
    rule: str
    entity: str
    #: Where the law says it, the words, and what follows from them.
    citation_path: str
    words: str
    reason: str

    @classmethod
    def from_mapping(cls, value: Any) -> ReviewedResultEntity:
        names = {field.name for field in fields(cls)}
        if not isinstance(value, Mapping) or set(value) != names:
            raise ValueError("a line has missing or unknown fields")
        for name, text in value.items():
            if not isinstance(text, str) or not text.strip() or "\n" in text:
                raise ValueError(f"{name} must be one nonblank line of text")
            form = _FORMS.get(name)
            if form is not None and form.fullmatch(text) is None:
                raise ValueError(f"{name} has the wrong form: {text!r}")
        return cls(**value)


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a line names a field twice")
    return found


def parse_reviewed_result_entities(raw: str) -> tuple[ReviewedResultEntity, ...]:
    """Read the registry: one JSON object on each line, one line for each result."""

    entries = tuple(
        ReviewedResultEntity.from_mapping(
            json.loads(line, object_pairs_hook=_object_without_duplicate_keys)
        )
        for line in raw.splitlines()
    )
    keys = {(item.rulespec_path, item.rulespec_sha256, item.rule) for item in entries}
    if len(keys) != len(entries):
        raise ValueError("two lines are about the same result of the same file")
    return entries


@lru_cache(maxsize=1)
def load_reviewed_result_entities() -> tuple[ReviewedResultEntity, ...]:
    """The packaged registry."""

    return parse_reviewed_result_entities(
        files("axiom_encode.harness").joinpath(REGISTRY_PATH).read_text("utf-8")
    )


def reviewed_result_entities(target: str, content: str) -> dict[str, str]:
    """The written-down entity of each result of this exact file.

    ``target`` is the file's anchor, as in ``us:statutes/26/24``.
    """

    jurisdiction, _, relative = target.partition(":")
    path = f"{jurisdiction}/{relative}.yaml"
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {
        item.rule: item.entity
        for item in load_reviewed_result_entities()
        if item.rulespec_path == path and item.rulespec_sha256 == digest
    }
