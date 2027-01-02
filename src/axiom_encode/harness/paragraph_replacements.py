"""Old files for a whole section that new files replace one paragraph at a time.

A section of law can stand on main in one old file while new files for its
paragraphs are signed one after the other. Until the old file goes, both say the
same things, and two checks would refuse the old file:

* ``find_child_fragment_reencoding_issues``: a file below it asks the same question
  or, in a statute, has the same number;
* ``find_upstream_placement_issues``: a file below it has a rule of the same name
  with the same formula and the same days.

The checkout names such files in ``.axiom/paragraph-replacements.yaml``::

    format: axiom-paragraph-replacements/v1
    replacements:
      us/regulations/7-cfr/900/1.yaml:
        sha256: <the digest of this file>
        issue: https://github.com/<owner>/<repository>/issues/<number>
        paragraphs:
          - us/regulations/7-cfr/900/1/a.yaml

The two checks leave out a pair of an old and a new file only if the old file has
exactly this digest, the new file stands under it by its path and lies below it, and
neither of the two imports the other, also not through a third file. So an entry counts
only while the old file has this digest. A new file may stand there before it exists.

An entry may have one more digest, ``next_sha256``: that of the old file after a repair
that a signed run brings. It counts like the first one. So the list can name the repaired
file before the run, which can't change the list.

A list that is missing or has any other form leaves out nothing.
See docs/paragraph-replacements.md.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.harness.unique_key_yaml import safe_load_unique_keys_with_position
from axiom_encode.repo_routing import find_policy_repo_root

PARAGRAPH_REPLACEMENTS = ".axiom/paragraph-replacements.yaml"
_FORMAT = "axiom-paragraph-replacements/v1"
_ENTRY = {
    "sha256": re.compile(r"[0-9a-f]{64}", re.ASCII),
    "issue": re.compile(
        r"https://github\.com/[\w.-]+/[\w.-]+/issues/[1-9][0-9]*", re.ASCII
    ),
}
#: An entry may have this digest too. It is that of the old file after its next repair.
_NEXT = "next_sha256"
#: The path of a law file from the root of the checkout. None of its parts begins
#: with a dot.
_MODULE = re.compile(r"[a-z0-9_-]+(?:/(?!\.)[\w.-]+)+(?<!\.test)\.yaml", re.ASCII)


class ReplacementsError(ValueError):
    """What is wrong with a list, in one sentence."""


def _is(pattern: re.Pattern[str], value: object) -> bool:
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _is_entry(old: object, entry: object) -> bool:
    if not (
        _is(_MODULE, old)
        and isinstance(entry, Mapping)
        and set(entry) - {_NEXT} == {*_ENTRY, "paragraphs"}
        and all(_is(pattern, entry[key]) for key, pattern in _ENTRY.items())
    ):
        return False
    new, below = entry["paragraphs"], str(old).removesuffix(".yaml") + "/"
    return (
        isinstance(new, list)
        and len(new) > 0
        and all(_is(_MODULE, path) and path.startswith(below) for path in new)
        and len(set(new)) == len(new)
    )


def read_replacements(text: bytes) -> Mapping[str, Any]:
    """The entries of a list by the path of the old file, or a ``ReplacementsError``."""

    try:
        content = safe_load_unique_keys_with_position(text.decode("utf-8"))
    except (ValueError, yaml.YAMLError, RecursionError) as error:
        raise ReplacementsError(
            f"{PARAGRAPH_REPLACEMENTS} can't be read: {error}"
        ) from error
    whole = isinstance(content, Mapping) and set(content) == {"format", "replacements"}
    entries = content["replacements"] if whole else None
    if not isinstance(entries, Mapping) or content["format"] != _FORMAT:
        raise ReplacementsError(
            f"{PARAGRAPH_REPLACEMENTS} needs format: {_FORMAT} and a mapping under "
            "replacements, and nothing else"
        )
    for old, entry in entries.items():
        if not _is_entry(old, entry):
            raise ReplacementsError(
                f"{PARAGRAPH_REPLACEMENTS}: {old!r} needs the path of a law file, with "
                "its sha256, the address of an issue, and under paragraphs the paths of "
                "files below it, each once"
            )
        following = entry.get(_NEXT, "")
        if _NEXT in entry and (
            not _is(_ENTRY["sha256"], following) or following == entry["sha256"]
        ):
            raise ReplacementsError(
                f"{PARAGRAPH_REPLACEMENTS}: {old!r} needs another digest than its sha256 "
                f"under {_NEXT}, or no such key"
            )
    return entries


def _entries(checkout: Path) -> Mapping[str, Any]:
    """The entries of the checkout's list. None if it is missing or has another form."""

    try:
        return read_replacements((checkout / PARAGRAPH_REPLACEMENTS).read_bytes())
    except (OSError, ReplacementsError):
        return {}


def listed_paragraphs(content: str, rules_file: Path) -> frozenset[Path]:
    """The listed new files below ``rules_file``, if it holds exactly ``content``.

    None if the list doesn't name this file with the digest of this content, as the one
    that it has or as its next one.
    """

    below = rules_file.with_suffix("")
    root = find_policy_repo_root(rules_file) if below.is_dir() else None
    if root is None:
        return frozenset()
    try:
        old = rules_file.resolve().relative_to(root.parent).as_posix()
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    except ValueError:
        return frozenset()
    entry = _entries(root.parent).get(old)
    if entry is None or digest not in (entry["sha256"], entry.get(_NEXT)):
        return frozenset()
    return frozenset(root.parent / path for path in entry["paragraphs"])
