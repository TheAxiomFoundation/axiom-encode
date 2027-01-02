"""The rule names of a landed section, offered to the encode of one paragraph.

A split replaces a landed section module by modules below it, one per
paragraph. Each landed rule needs a successor with the same name and the same
interface, or the readers of the section break. An encode of one paragraph
knows nothing of the section, so it chooses its own names.

``encode --split-section-file FILE --split-section-path PATH`` gives the encode
the landed section module as a file, and the path that it has on the base
branch. The path is an argument, because the citation of a module does not give
it: ``273/2/j.yaml`` cites ``us/regulation/7/273/2``.
:func:`load_split_section` reads the file and refuses a unit that is not below
the section, and a checkout that holds the section, the module of the unit or a
module between or below them: one rule would then stand twice.
:func:`render_split_offer` writes the workspace file ``split-section.txt``: the
names that belong to this paragraph, with their interface and what they read.

The place of a landed rule is the paragraph that its ``source`` names
(:func:`_place`). Only a rule whose every place in the section lies in the unit
is offered. A rule that joins paragraphs, or that lies above the unit, is not:
it belongs to the program that uses the section. A rule whose place is not
clear is not offered either. The run record names both groups.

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
from pathlib import Path, PurePosixPath
from typing import Any, Final

import yaml

from ..edition_address import file_at_its_place, place_in_the_law
from ..formula_tokens import formula_identifiers
from ..replacement_check import (
    ReplacementCheckError,
    _interface,
    _module_inputs,
    _module_rules,
)
from .start_date_evidence import ReplacedModule, doubtful_start_modules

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
_SHOWN_KEYS: Final = ("kind", "entity", "dtype", "period", "unit", "indexed_by")

IN_UNIT: Final = "in-unit"
ELSEWHERE: Final = "elsewhere"
UNCLEAR: Final = "unclear"

# A section number with the labels that directly follow it, or labels alone.
_PLACE = re.compile(
    r"(?:(?P<title>[0-9]+)\s*(?:C\.?F\.?R\.?|U\.?S\.?C\.?)\s*"
    r"(?:(?i:parts?|sections?|sec\.|§+)\s*)*)?"
    r"(?P<number>(?<![0-9A-Za-z.])[0-9][0-9A-Za-z.\-]*[0-9A-Za-z])?"
    r"(?P<labels>(?:\([0-9A-Za-z]{1,10}\))*)"
)
_LABEL = re.compile(r"\(([0-9A-Za-z]{1,10})\)")
# A range between two places. A hyphen inside a name ("119-21") is taken out first.
_RANGE = re.compile(
    r"(?<=[)0-9])\s*(?:(?:through|thru|to)\b|[-\u2010-\u2015])\s*(?=[^0-9A-Za-z]*\S)",
    re.I,
)
_INNER_HYPHEN = re.compile(r"(?<=[0-9A-Za-z])-(?=[0-9A-Za-z])")
# Words of the formula language, not names of facts.
_FORMULA_WORDS: Final = frozenset(
    "abs all and any case ceil count count_where elif else false floor if in is "
    "len match max min none not null only_related or round sum sum_where then "
    "true where".split()
)


@dataclass(frozen=True)
class SplitName:
    """One landed rule that belongs to the unit."""

    name: str
    # The shown interface keys, ``key=value; ...``.
    interface: str
    source: str
    # What the formulas read: names that the section does not define, and rules
    # of the section that are not offered to this unit.
    facts: tuple[str, ...]
    other_rules: tuple[str, ...]


@dataclass(frozen=True)
class SplitSection:
    """A landed section module, as one paragraph encode sees it."""

    module: ReplacedModule
    unit: str
    sha256: str
    names: tuple[SplitName, ...]
    elsewhere: tuple[str, ...]
    unclear: tuple[str, ...]

    def record(self) -> dict[str, Any]:
        """What the run record says about the offer."""

        return {
            "schema": SCHEMA,
            "section": self.module.path,
            "section_sha256": self.sha256,
            "offered": [item.name for item in self.names],
            "elsewhere": list(self.elsewhere),
            "unclear": list(self.unclear),
        }


class _UniqueKeyLoader(yaml.SafeLoader):
    """Refuses a mapping that gives one key twice."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        keys = [self.construct_object(key, deep=True) for key, _value in node.value]
        if len(keys) != len({repr(key) for key in keys}):
            raise yaml.YAMLError("the section module gives one key twice")
        return super().construct_mapping(node, deep=deep)


def _unit_labels(unit: str, title: str | None, number: str) -> tuple[str, ...] | None:
    """The labels of ``unit`` below the section ``number``, or ``None``.

    ``us/regulation/7/273/5/b/1`` has ``("b", "1")`` below ``273.5``, also with an
    edition at its end. ``None``: the number is another section, or the title is
    another title.
    """

    parts = place_in_the_law(unit).lower().split("/")
    if title is not None and (len(parts) < 3 or parts[2] != title):
        return None
    for end in range(4, len(parts) + 1):
        if ".".join(parts[3:end]) == number.lower():
            return tuple(parts[end:])
    return None


def _place(source: str, unit: str) -> str:
    """Where ``source`` puts a rule, as seen from ``unit``.

    ``IN_UNIT``: every place that it names in the unit's section is the unit or
    lies below it. ``ELSEWHERE``: none is. ``UNCLEAR``: some are, or the source
    names no place there, a range, or labels without a section number
    ("273.9(d)(6)(iii)(A) and (B)").
    """

    inside: list[bool] = []
    if _RANGE.search(_INNER_HYPHEN.sub("", source)):
        return UNCLEAR
    for match in _PLACE.finditer(source):
        number = match["number"]
        labels = tuple(label.lower() for label in _LABEL.findall(match["labels"]))
        if number is None:
            if labels:
                return UNCLEAR
            continue
        below = _unit_labels(unit, match["title"], number)
        if below is None:
            continue
        inside.append(bool(below) and labels[: len(below)] == below)
    if not inside:
        return UNCLEAR
    if all(inside):
        return IN_UNIT
    return UNCLEAR if any(inside) else ELSEWHERE


def _shown_interface(rule: dict[str, Any]) -> str:
    data = _interface(rule)
    parts = []
    for key in _SHOWN_KEYS:
        if key in data:
            value = data[key]
            if isinstance(value, list):
                value = ",".join(map(str, value))
            elif not isinstance(value, str):
                value = json.dumps(value, sort_keys=True)
            parts.append(f"{key}={value}")
    return "; ".join(parts)


def _reads(rule: dict[str, Any]) -> set[str]:
    """The names that the formulas of the rule read."""

    found: set[str] = set()
    versions = rule.get("versions")
    for version in versions if isinstance(versions, list) else ():
        formula = version.get("formula") if isinstance(version, dict) else None
        if isinstance(formula, str):
            found |= formula_identifiers(formula)
    return {
        name for name in found if name.lower() not in _FORMULA_WORDS and "/" not in name
    }


def _names(
    payload: dict[str, Any], unit: str
) -> tuple[tuple[SplitName, ...], tuple[str, ...], tuple[str, ...]]:
    rules = _module_rules(payload, "the section module")
    _module_inputs(payload, "the section module")
    places = {
        name: _place(str(rule.get("source") or ""), unit)
        for name, rule in rules.items()
    }
    offered = {name for name, place in places.items() if place == IN_UNIT}
    names = []
    for name, rule in rules.items():
        if name not in offered:
            continue
        reads = _reads(rule) - offered
        names.append(
            SplitName(
                name=name,
                interface=_shown_interface(rule),
                source=" ".join(str(rule.get("source") or "").split()),
                facts=tuple(sorted(reads - rules.keys())),
                other_rules=tuple(sorted(reads & rules.keys())),
            )
        )
    return (
        tuple(names),
        tuple(name for name, place in places.items() if place == ELSEWHERE),
        tuple(name for name, place in places.items() if place == UNCLEAR),
    )


_REFUSED_OPTIONS: Final = (
    ("apply", "--apply"),
    ("replace_rulespec_path", "--replace-rulespec-path"),
    ("replace_legacy_rulespec_path", "--replace-legacy-rulespec-path"),
    ("repair_candidate_root", "--repair-candidate-root"),
    ("generate_from_repair_candidate", "--generate-from-repair-candidate"),
)


def check_split_section_request(args: Any) -> None:
    """Refuse the split options where they cannot hold, before any work.

    An apply signs one new module and cannot remove the section, so a carried
    start would have no replaced module there.
    """

    given = [
        isinstance(getattr(args, name, None), (str, Path))
        for name in ("split_section_file", "split_section_path")
    ]
    if not any(given):
        return
    if not all(given):
        raise ValueError(
            "encode --split-section-file and --split-section-path must be given "
            "together"
        )
    for attribute, flag in _REFUSED_OPTIONS:
        value = getattr(args, attribute, None)
        if value is True or isinstance(value, (str, Path)):
            raise ValueError(f"encode --split-section-file cannot be used with {flag}")
    if getattr(args, "mode", None) != "repo-augmented":
        raise ValueError("encode --split-section-file requires --mode repo-augmented")
    if getattr(args, "sync", True) is not False:
        raise ValueError("encode --split-section-file requires --no-sync")


def _section_path(raw: object, jurisdiction: str) -> PurePosixPath:
    path = PurePosixPath(str(raw))
    if (
        path.is_absolute()
        or str(path) != str(raw)
        or any(part.startswith(".") for part in path.parts)
        or len(path.parts) < 3
        or path.parts[0] != jurisdiction
        or path.suffix != ".yaml"
        or path.name.endswith(".test.yaml")
    ):
        raise ValueError(
            "encode --split-section-path must be the checkout-relative path of a "
            f"primary module under {jurisdiction}/"
        )
    return path


def _held_modules(root: Path, section: PurePosixPath, unit: PurePosixPath) -> list[str]:
    """The files that a split of ``section`` with a module at ``unit`` excludes.

    The section and the unit, each module between them, their companions, and
    every module below the unit, or below its place when the unit has an edition.
    The paths are relative to ``root``.
    """

    stems = [unit.with_suffix("")]
    while stems[-1] != section.with_suffix(""):
        stems.append(stems[-1].parent)
    held = [
        f"{stem}{suffix}"
        for stem in stems
        for suffix in (".yaml", ".test.yaml")
        if (path := root / f"{stem}{suffix}").exists() or path.is_symlink()
    ]
    place = file_at_its_place(root / unit).with_suffix("")
    for below in dict.fromkeys((root / stems[0], place)):
        if below.is_symlink() or below.is_dir():
            held += [
                path.relative_to(root).as_posix()
                for path in sorted(below.rglob("*.yaml"))
            ]
    return held


def load_split_section(
    section_file: Path,
    section_path: object,
    *,
    unit_citation: str,
    policy_repo_path: Path,
    module_path: Callable[[str], Path | None],
) -> SplitSection:
    """Read the landed section of a split, or raise :class:`ValueError`.

    ``section_path`` is the path that the section has on the base branch,
    ``us/regulations/7-cfr/273/5.yaml``. ``unit_citation`` is the corpus
    citation path that this encode asks for. ``policy_repo_path`` is the
    jurisdiction root in the RuleSpec checkout, and ``module_path`` gives the
    module path of a citation below that root.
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
    landed = _section_path(section_path, policy_repo_path.name)
    section = PurePosixPath(*landed.parts[1:])
    derived = module_path(unit_citation)
    unit = PurePosixPath(derived.as_posix()) if derived is not None else None
    if unit is None or section.with_suffix("") not in unit.parents:
        raise ValueError(
            f"encode --split-section-path: the module of {unit_citation} is not "
            f"below {landed}"
        )
    # A path above the module would hide what is known of the module: the
    # checkout check and the list of doubtful starts read the path.
    top = module_path(citation)
    stem = section.with_suffix("")
    if top is None or PurePosixPath(top.as_posix()).with_suffix("") not in (
        stem,
        *stem.parents,
    ):
        raise ValueError(
            f"encode --split-section-path: {landed} is above the module of {citation}"
        )
    listed = f"{landed.with_suffix('')}/"
    if any(path.startswith(listed) for path in doubtful_start_modules()):
        raise ValueError(
            "encode --split-section-path: a module below "
            f"{landed} is on the list of doubtful starts; when the section file has "
            "another path on the base branch, give that path"
        )
    held = _held_modules(policy_repo_path, section, unit)
    if held:
        raise ValueError(
            "encode --split-section-file: the RuleSpec checkout still holds "
            + ", ".join(f"{policy_repo_path.name}/{name}" for name in held[:5])
            + "; encode a paragraph of a split on a tree without the section and "
            "without a module that nests with this one"
        )
    try:
        names, elsewhere, unclear = _names(payload, unit_citation)
    except ReplacementCheckError as exc:
        raise ValueError(f"encode --split-section-file: {exc}") from exc
    return SplitSection(
        module=ReplacedModule(
            path=str(landed),
            content=content,
            carried_names=frozenset(item.name for item in names),
        ),
        unit=unit_citation,
        sha256=hashlib.sha256(raw).hexdigest(),
        names=names,
        elsewhere=elsewhere,
        unclear=unclear,
    )


def _line(item: SplitName) -> str:
    text = f"- `{item.name}` ({item.interface}); source: {item.source}"
    if item.facts:
        text += "; reads: " + ", ".join(f"`{name}`" for name in item.facts)
    if item.other_rules:
        text += "; reads rules of other paragraphs: " + ", ".join(
            f"`{name}`" for name in item.other_rules
        )
    return text


def render_split_offer(section: SplitSection | None) -> str:
    """The workspace file; empty when no landed name belongs to the unit."""

    if section is None or not section.names:
        return ""
    lines = [
        f"Rule names of the landed section module `{section.module.path}` "
        f"(schema {SCHEMA}, module sha256 {section.sha256}).",
        f"The section module places these rules in the unit `{section.unit}`:",
        "",
        *(_line(item) for item in section.names),
    ]
    return "\n".join(lines) + "\n"
