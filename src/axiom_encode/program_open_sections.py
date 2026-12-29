"""Which files belong to a section of law that isn't finished yet.

A long section may land one paragraph after the other. Then the RuleSpec checkout has a
list that says which file holds each part. The one for the files below
``us-xx/regulations/1/2/`` is ``.axiom/open-sections/us-xx/regulations/1/2.yaml``::

    format: axiom-open-section/v1
    section: us-xx/regulation/1/2
    rows: {release: some-release, count: 3, paragraphs: a b b/1}
    replaces: ['us-xx:regulations/1/2']
    lines:
      - {row: a, file: a}
      - {row: b, nothing: A heading.}
      - {row: b/1, file: b/1, old: true}
    closed: {report: a link to the reading of the whole section}

A section is finished once its list has ``closed`` and marks no file ``old``. Such a file
still waits for its new text. ``replaces`` has the older files. Before the section is
finished, ``program_assemble`` lets only a program for tests load a file that a line gives.
No program loads one that is marked ``old``, or a file of the section that stands neither
on a line nor under ``replaces``. A program for tests has no older file beside one that a
line gives.

The rules repository writes these lists and judges them itself. A list that this reader
can't follow stops the command, whatever the program reads. Without the folder there are
no lists.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.program_forms import load_law_file

OPEN_SECTIONS = ".axiom/open-sections"
LIST_FORMAT = "axiom-open-section/v1"
_KEYS = frozenset("format section rows replaces lines".split())
#: What a line says about its part of the section. It says one of them.
_KINDS = frozenset("file nothing elsewhere open".split())
_LINE = _KINDS | {"row", "why", "old"}
#: What PyYAML raises for a text that isn't readable, besides its own error.
_UNREADABLE = (AttributeError, LookupError, RecursionError, TypeError, ValueError)
#: A file below the folder of the section, without its ending: d/6/iii/A.
_PART = re.compile(r"[A-Za-z0-9-]+(/[A-Za-z0-9-]+)*")


class OpenSectionsError(ValueError):
    """A list of a section is there and can't be read as one."""


@dataclass(frozen=True)
class Section:
    """What the list of a section says about its files."""

    path: str
    #: The target of each file, and whether it's marked ``old``.
    files: Mapping[str, bool]
    closed: bool
    replaces: frozenset[str]

    @property
    def unfinished(self) -> str | None:
        """Why the section isn't finished; ``None``: it is."""

        if not self.closed:
            return f"{self.path} isn't closed"
        if any(self.files.values()):
            return f"{self.path} still marks a file old"
        return None

    def is_home_of(self, target: str) -> bool:
        """Whether a file stands in the section's folder, or is the section in one file."""

        folder = self.path.removeprefix(f"{OPEN_SECTIONS}/").removesuffix(".yaml")
        return f"{target}/".startswith(f"{folder.replace('/', ':', 1)}/")


def load_sections(root: Path) -> list[Section]:
    """The lists of the checkout ``root``."""

    folder = root / OPEN_SECTIONS
    paths = [folder, *sorted(folder.rglob("*"))]
    for path in (folder.parent, *paths):
        if path.is_symlink():
            raise OpenSectionsError(f"{path.relative_to(root).as_posix()} is a symlink")
    found = []
    for path in paths if folder.exists() else ():
        if path.is_dir() or path.name == ".DS_Store":
            continue
        label = path.relative_to(root).as_posix()
        if path.suffix != ".yaml":
            raise OpenSectionsError(f"{label} is no list of a section")
        found.append(_section(label, path))
    return found


def _section(label: str, path: Path) -> Section:
    def need(right: Any, what: str) -> None:
        if not right:
            raise OpenSectionsError(f"{label}: {what}")

    try:
        data, _ = load_law_file(path.read_bytes())
    except (OSError, yaml.YAMLError, *_UNREADABLE) as error:
        raise OpenSectionsError(f"{label} can't be read: {error}") from error
    right = isinstance(data, dict) and data.get("format") == LIST_FORMAT
    need(right, f"the format isn't {LIST_FORMAT}")
    right = _KEYS <= set(data) <= _KEYS | {"closed"}
    need(right, f"it has {', '.join(sorted(_KEYS))} and may have closed, nothing else")
    if "closed" in data:
        closed = data["closed"]
        right = isinstance(closed, dict) and set(closed) == {"report"}
        need(right and str(closed["report"] or "").strip(), "closed needs its report")
    replaces = data["replaces"]
    right = isinstance(replaces, list) and all(isinstance(one, str) for one in replaces)
    need(right, "replaces isn't a list of files")
    need(isinstance(data["lines"], list), "its lines aren't a list")
    home = label.removeprefix(f"{OPEN_SECTIONS}/").removesuffix(".yaml")
    files: dict[str, bool] = {}
    for line in data["lines"]:
        right = isinstance(line, dict) and "row" in line and set(line) <= _LINE
        need(right and len(_KINDS & set(line)) == 1, f"a line of another form: {line}")
        old = "old" in line
        right = not old or (line["old"] is True and "file" in line)
        need(right, f"old is only for a file, and only true: {line}")
        if "file" not in line:
            continue
        right = isinstance(line["file"], str) and _PART.fullmatch(line["file"])
        need(right, f"the line names no file like d/6/iii/A: {line}")
        target = f"{home}/{line['file']}".replace("/", ":", 1)
        files[target] = old or files.get(target, False)
    return Section(label, files, "closed" in data, frozenset(replaces))
