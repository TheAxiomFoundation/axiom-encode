"""A program doesn't load an old file and a new one for a paragraph of it.

``.axiom/paragraph-replacements.yaml`` names an old file for a whole section, and the new
files that replace it one paragraph at a time. The two can say different things, and a
program with both could answer from either. So both together are refused, whatever brings
them in. The digest of the old file in the list isn't asked here.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from pathlib import Path

import yaml

from axiom_encode.program_assemble import Refusal

REPLACEMENTS = ".axiom/paragraph-replacements.yaml"
PAIR = "pair"


def _pairs(text: bytes) -> Iterator[tuple[str, str]]:
    for old, entry in yaml.safe_load(text)["replacements"].items():
        if not isinstance(new := entry["paragraphs"], list):
            raise ValueError(f"{old} has no list of paragraphs")
        yield from ((str(old), str(path)) for path in new)


def old_beside_new(root: Path, loaded: Collection[str]) -> list[Refusal]:
    """A refusal for each listed pair in ``loaded``, the files of a program by address."""

    file = root / REPLACEMENTS
    if not (file.exists() or file.is_symlink()):
        return []
    try:
        pairs = list(_pairs(file.read_bytes()))
    except Exception as error:  # A broken value can give any error.
        said = " ".join(f"{type(error).__name__}: {error}".split())
        why = f"the list can't be read, so nobody knows which files it names: {said}"
        return [Refusal(REPLACEMENTS, PAIR, why)]
    files = {f"{address.replace(':', '/', 1)}.yaml" for address in loaded}
    return [
        Refusal(old, PAIR, f"{new} replaces a part of it, and the program loads both")
        for old, new in pairs
        if old in files and new in files
    ]
