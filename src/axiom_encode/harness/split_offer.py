"""The rule names of a landed section, offered to the encode of one paragraph.

A split replaces a landed section module by modules below it, one per
paragraph. Each landed rule needs a successor with the same name and the same
interface, or the readers of the section break. An encode of one paragraph
knows nothing of the section, so it chooses its own names.

``encode --split-section-file`` gives the encode the landed section module as
a file. :func:`load_split_section` reads it and refuses a section that the unit
is not below, and a checkout that still holds the section: the old and the new
module would then state the same rule twice. :func:`render_split_offer` writes
the workspace file ``split-section.txt``: the names that can belong to this
paragraph, with their interface and the inputs that they read.

The place of a landed rule is the paragraph that its ``source`` names. A rule
whose ``source`` names only paragraphs outside the unit is left out, also a
paragraph above it: a rule that joins several paragraphs is not offered to one
of them. A rule whose place cannot be read, and a rule with a place in the unit
and another one, are listed apart.

The file is context. It holds no formula and no value of the old module, and no
check depends on it: the split check compares names and interfaces with the
module on main (docs/local-reviewed-replacements.md).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import yaml

from ..replacement_check import (
    ReplacementCheckError,
    _interface,
    _module_inputs,
    _module_rules,
)
from .importer_interface import _interface_text
from .start_date_evidence import ReplacedModule

__all__ = [
    "CONTEXT_FILE_NAME",
    "SplitName",
    "SplitSection",
    "check_split_section_request",
    "load_split_section",
    "render_split_offer",
]

SCHEMA: Final = "axiom-encode/split-offer/v1"
CONTEXT_FILE_NAME: Final = "split-section.txt"
MAX_SECTION_BYTES: Final = 10 * 1024 * 1024

_PLACE = re.compile(
    r"(?P<number>[0-9][0-9A-Za-z.]*)?(?P<labels>(?:\([0-9A-Za-z]{1,5}\))+)"
)
_LABEL = re.compile(r"\(([0-9A-Za-z]{1,5})\)")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STRING = re.compile(r"'[^']*'|\"[^\"]*\"")


@dataclass(frozen=True)
class SplitName:
    """One landed rule that can belong to the unit."""

    name: str
    # Canonical JSON of the rule's interface (``replacement_check``).
    interface: str
    source: str
    # Names that the rule reads and that the section does not define.
    reads: tuple[str, ...]
    # Whether the rule's ``source`` puts it at or below the unit.
    placed: bool


@dataclass(frozen=True)
class SplitSection:
    """A landed section module, as one paragraph encode sees it."""

    module: ReplacedModule
    citation: str
    unit: str
    sha256: str
    names: tuple[SplitName, ...]

    def listed_names(self) -> frozenset[str]:
        return frozenset(item.name for item in self.names)

    def record(self) -> dict[str, Any]:
        """What the run record says about the offer."""

        return {
            "schema": SCHEMA,
            "section": self.module.path,
            "section_sha256": self.sha256,
            "listed": [item.name for item in self.names],
        }


class _UniqueKeyLoader(yaml.SafeLoader):
    """Refuses a mapping that gives one key twice."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        keys = [self.construct_object(key, deep=True) for key, _value in node.value]
        if len(keys) != len({repr(key) for key in keys}):
            raise yaml.YAMLError("the section module gives one key twice")
        return super().construct_mapping(node, deep=deep)


def _is_placed(source: str, citation: str, unit: tuple[str, ...]) -> bool | None:
    """Whether ``source`` names a place at or below ``unit``; ``None``: not known.

    A place is a group of labels that directly follows a section number:
    ``7 CFR 273.5(b)(1)``. ``False`` only when every group has a section number,
    the source names the section of ``citation``, and none of its places there is
    in the unit. "273.9(d)(6)(iii)(A) and (B)" has a group without a number and
    is not known; so is a source that names the unit and another place.
    """

    inside = own = total = 0
    for match in _PLACE.finditer(source):
        number = match["number"]
        if not number:
            return None
        total += 1
        if not f"/{citation}".lower().endswith("/" + number.lower().replace(".", "/")):
            continue
        own += 1
        labels = tuple(label.lower() for label in _LABEL.findall(match["labels"]))
        inside += labels[: len(unit)] == unit
    if own and not inside:
        return False
    return True if own and inside == total else None


def _reads(rule: dict[str, Any], known: frozenset[str]) -> tuple[str, ...]:
    """The free names of the rule's formulas, in order of first use."""

    found: dict[str, None] = {}
    versions = rule.get("versions")
    for version in versions if isinstance(versions, list) else ():
        formula = version.get("formula") if isinstance(version, dict) else None
        if not isinstance(formula, str):
            continue
        text = _STRING.sub(" ", formula)
        for match in _WORD.finditer(text):
            word = match.group(0)
            called = text[match.end() :].lstrip().startswith("(")
            if word not in known and word not in _FORMULA_WORDS and not called:
                found.setdefault(word)
    return tuple(found)


_FORMULA_WORDS: Final = frozenset(
    "and or not if elif else then in is match case true false True False None "
    "null for where".split()
)


def _names(
    payload: dict[str, Any], citation: str, unit: tuple[str, ...]
) -> tuple[SplitName, ...]:
    rules = _module_rules(payload, "the section module")
    _module_inputs(payload, "the section module")
    imports = payload.get("imports")
    known = frozenset(rules) | {
        item.rsplit("#", 1)[1]
        for item in (imports if isinstance(imports, list) else ())
        if isinstance(item, str) and "#" in item
    }
    names = []
    for name, rule in rules.items():
        source = str(rule.get("source") or "")
        placed = _is_placed(source, citation, unit)
        if placed is False:
            continue
        names.append(
            SplitName(
                name=name,
                interface=json.dumps(_interface(rule), sort_keys=True),
                source=" ".join(source.split()),
                reads=_reads(rule, known),
                placed=placed is True,
            )
        )
    return tuple(names)


_REFUSED_OPTIONS: Final = (
    ("apply", "--apply"),
    ("replace_rulespec_path", "--replace-rulespec-path"),
    ("replace_legacy_rulespec_path", "--replace-legacy-rulespec-path"),
)


def check_split_section_request(args: Any) -> None:
    """Refuse ``--split-section-file`` where it cannot hold, before any work.

    An apply signs one new module and cannot remove the section, so a carried
    start would have no replaced module there.
    """

    if getattr(args, "split_section_file", None) is None:
        return
    for attribute, flag in _REFUSED_OPTIONS:
        if getattr(args, attribute, None) not in (None, False):
            raise ValueError(f"encode --split-section-file cannot be used with {flag}")
    if getattr(args, "mode", None) != "repo-augmented":
        raise ValueError("encode --split-section-file requires --mode repo-augmented")
    if getattr(args, "sync", True) is not False:
        raise ValueError("encode --split-section-file requires --no-sync")


def load_split_section(
    section_file: Path,
    *,
    unit_citation: str,
    policy_repo_path: Path,
    module_path: Callable[[str], Path | None],
) -> SplitSection:
    """Read the landed section of a split, or raise :class:`ValueError`.

    ``unit_citation`` is the corpus citation path that this encode asks for.
    ``policy_repo_path`` is the jurisdiction root in the RuleSpec checkout, and
    ``module_path`` gives the module path of a citation below that root.
    """

    path = Path(section_file).expanduser()
    if path.is_symlink() or not path.is_file():
        raise ValueError("encode --split-section-file must name a regular file")
    if path.stat().st_size > MAX_SECTION_BYTES:
        raise ValueError("encode --split-section-file is too large")
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8")
        payload = yaml.load(content, Loader=_UniqueKeyLoader)  # noqa: S506
    except (UnicodeDecodeError, yaml.YAMLError, RecursionError, TypeError) as exc:
        raise ValueError(
            "encode --split-section-file is not UTF-8 YAML with unique keys"
        ) from exc
    if not isinstance(payload, dict) or payload.get("format") != "rulespec/v1":
        raise ValueError("encode --split-section-file must be a rulespec/v1 module")
    module = payload.get("module")
    verification = (
        module.get("source_verification") if isinstance(module, dict) else None
    )
    citation = (
        verification.get("corpus_citation_path")
        if isinstance(verification, dict)
        else None
    )
    if not isinstance(citation, str) or not citation.strip():
        raise ValueError(
            "encode --split-section-file must name one corpus citation path"
        )
    citation = citation.strip()
    if not unit_citation.startswith(citation + "/"):
        raise ValueError(
            f"encode --split-section-file is the module of {citation}, and "
            f"{unit_citation} is not below it"
        )
    relative = module_path(citation)
    unit_relative = module_path(unit_citation)
    if (
        relative is None
        or unit_relative is None
        or relative.with_suffix("") not in unit_relative.parents
    ):
        raise ValueError(
            "encode --split-section-file: the module of the unit is not below "
            "the module of the section"
        )
    target = policy_repo_path / relative
    if target.exists() or target.is_symlink():
        raise ValueError(
            f"encode --split-section-file: the RuleSpec checkout still holds "
            f"{policy_repo_path.name}/{relative.as_posix()}; encode a paragraph of "
            "a split on a tree without the section"
        )
    unit = tuple(
        label.lower() for label in unit_citation[len(citation) + 1 :].split("/")
    )
    try:
        names = _names(payload, citation, unit)
    except ReplacementCheckError as exc:
        raise ValueError(f"encode --split-section-file: {exc}") from exc
    return SplitSection(
        module=ReplacedModule(
            path=f"{policy_repo_path.name}/{relative.as_posix()}", content=content
        ),
        citation=citation,
        unit=unit_citation,
        sha256=hashlib.sha256(raw).hexdigest(),
        names=names,
    )


def _line(item: SplitName) -> str:
    text = f"- `{item.name}` ({_interface_text(item.interface)})"
    if item.source:
        text += f"; source: {item.source}"
    if item.reads:
        text += "; reads: " + ", ".join(f"`{name}`" for name in item.reads)
    return text


def render_split_offer(section: SplitSection | None) -> str:
    """The workspace file; empty when no landed name can belong to the unit."""

    if section is None or not section.names:
        return ""
    placed = [_line(item) for item in section.names if item.placed]
    other = [_line(item) for item in section.names if not item.placed]
    lines = [
        f"Rule names of the landed section module `{section.module.path}` "
        f"(schema {SCHEMA}, module sha256 {section.sha256}).",
        f"Unit of this encode: `{section.unit}`.",
    ]
    if placed:
        lines += ["", "Names that the section module places in this unit:", *placed]
    if other:
        lines += [
            "",
            "Names that the section module does not place in one unit:",
            *other,
        ]
    return "\n".join(lines) + "\n"
