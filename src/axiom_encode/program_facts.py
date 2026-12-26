"""What a household may be asked: the list that a program's open names stand on.

``axiom-encode programs assemble`` reads it from the RuleSpec checkout
(``.axiom/composer/facts.yaml``)::

    schema: axiom-encode/composer-facts/v1
    facts:
      - name: household_lives_in_state
        about: Household
        kind: yes or no

Each fact has the name that the rules read, whom it is about and its kind. A
checkout without the file lists no fact. A file that is there and has another
form raises ``FactsError``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

FACTS_FILE = (".axiom", "composer", "facts.yaml")
FACTS_SCHEMA = "axiom-encode/composer-facts/v1"
FACT_KINDS = ("yes or no", "amount", "date", "number", "place")
_FACT_KEYS = ("name", "about", "kind")


class FactsError(ValueError):
    """The list of facts is there and cannot be read as one."""


@dataclass(frozen=True)
class Fact:
    """One thing a household may be asked."""

    name: str
    about: str
    kind: str


def load_facts(root: Path) -> dict[str, Fact]:
    """The listed facts of the checkout ``root`` by name."""

    label = "/".join(FACTS_FILE)
    path = root.joinpath(*FACTS_FILE)
    if path.is_symlink() or any(
        folder.is_symlink() for folder in path.parents if root in folder.parents
    ):
        raise FactsError(f"{label} is a symlink or under one")
    if not path.exists():
        return {}
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise FactsError(f"{label} cannot be read: {exc}") from exc
    if not isinstance(content, Mapping) or content.get("schema") != FACTS_SCHEMA:
        raise FactsError(f"{label} is not a {FACTS_SCHEMA} file")
    entries = content.get("facts")
    if not isinstance(entries, list):
        raise FactsError(f"{label} has no list of facts")
    facts: dict[str, Fact] = {}
    for entry in entries:
        if (
            not isinstance(entry, Mapping)
            or set(entry) != set(_FACT_KEYS)
            or not all(isinstance(entry[key], str) and entry[key] for key in _FACT_KEYS)
        ):
            raise FactsError(
                f"{label}: a fact has a name, whom it is about and its kind, and "
                f"nothing else: {entry!r}"
            )
        fact = Fact(*(entry[key] for key in _FACT_KEYS))
        if fact.kind not in FACT_KINDS:
            raise FactsError(
                f"{label}: fact {fact.name} has the kind {fact.kind!r}, which is none "
                f"of {', '.join(FACT_KINDS)}"
            )
        if fact.name in facts:
            raise FactsError(f"{label}: fact {fact.name} is listed twice")
        facts[fact.name] = fact
    return facts
