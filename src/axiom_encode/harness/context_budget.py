"""Total budget for the RuleSpec context an eval workspace gives the model.

The selectors in ``evals.py`` each bound only what they add beyond the files
already chosen, and the base set (same-directory precedents, their companion
tests and transitive imports) has no size bound. A new unit of 7 CFR 273.1 got
22 files and 602,182 bytes of context on 2026-12-01: `273/4.yaml` (154,721)
and its test (252,610) came in as same-directory precedents, so the
cited-section bound counted them as zero added characters.

This module plans the final context set against one total budget. It is pure:
``plan_context_budget`` takes sizes and priorities and returns a decision per
file. ``render_context_module_interface`` renders the abridged view of a
module that must be present but is too large to give in full.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import yaml

# Total characters of context files in one eval workspace. Evidence: over the
# 2,066 recorded encodes under ~/axiom-encode-bulk/runs (2026-11, encoders
# 0.2.2387-0.2.2409) the largest context of a unit that produced a clean
# candidate was 226,673 bytes (us-az FAA5 eligibility block-4, 24 files); the
# 99th percentile of clean candidates was 97,331. Two encodes timed out; one
# had 602,182 bytes of context. 240,000 is the largest clean context plus 6%,
# so no recorded clean encode would have lost a file.
MAX_EVAL_CONTEXT_TOTAL_CHARS = 240_000
# Files in one workspace context. The largest recorded context of any unit,
# clean or not, had 24 files; on rulespec-us main 1aaae575 the whole sections
# 7 CFR 273.2, 273.9 and 273.11 select 31-34. 48 is twice the recorded
# maximum: the character budget is the binding bound, the file count only
# stops a context of many small files.
MAX_EVAL_CONTEXT_FILES = 48
# A module larger than this is never given in full: it is given in interface
# form when it must be present, and is left out otherwise. Evidence: in the
# same 2,066 contexts the largest module other than 7 CFR 273.4 (154,721) was
# 22,236 characters (26 USC 213), and the largest module in the context of a
# clean candidate was 14,870. 64,000 is close to three times the former.
MAX_EVAL_CONTEXT_FULL_MODULE_CHARS = 64_000
# Characters of each formula in an interface view. Evidence: over the 23,060
# latest-version formulas in rulespec-us (main 1aaae575, generated tariff
# modules left out) the 90th percentile is 286 characters (304 in 7 CFR); the
# median is 84. A rule that the unit's text cites by paragraph gets its full
# formula.
CONTEXT_INTERFACE_FORMULA_CHARS = 300

CONTEXT_INTERFACE_KIND = "implementation_interface"


class ContextPriority(IntEnum):
    """Priority classes for context files; a lower value is kept first."""

    # The existing target (replacement baseline) and the items the harness
    # resolves from the source text itself: definition stubs, canonical
    # concepts and amendment acts. These are always kept in full.
    FIXED = 0
    # Modules for provisions the unit's text cites: cited CFR sections,
    # own-section paragraphs, same-section subsections, cited sections,
    # child fragments of an aggregate target, explicit caller context.
    CITED = 1
    # Direct imports of the target and of the cited modules.
    DIRECT_IMPORT = 2
    # Same-directory precedents (`_auto_select_context_files`).
    PRECEDENT = 3
    # Everything else: transitive imports, imports of precedents.
    OTHER = 4
    # Companion tests of any context module, the lowest class.
    TEST = 5


ContextAction = Literal["full", "interface", "dropped"]


@dataclass(frozen=True)
class ContextBudgetEntry:
    """One candidate context file, in the workspace's original order."""

    chars: int
    priority: ContextPriority
    # For a test: the index of its module entry, or None when the module is
    # not in the candidate set.
    module_index: int | None = None


@dataclass(frozen=True)
class ContextBudgetDecision:
    action: ContextAction
    reason: str | None = None
    interface_chars: int | None = None


def _entry_rank(
    entries: Sequence[ContextBudgetEntry], index: int
) -> tuple[int, int, int]:
    entry = entries[index]
    if entry.priority == ContextPriority.TEST:
        module_priority = (
            entries[entry.module_index].priority
            if entry.module_index is not None
            else ContextPriority.OTHER
        )
        return (int(ContextPriority.TEST), int(module_priority), index)
    return (int(entry.priority), 0, index)


def plan_context_budget(
    entries: Sequence[ContextBudgetEntry],
    *,
    interface_chars: Callable[[int], int | None],
    max_total_chars: int = MAX_EVAL_CONTEXT_TOTAL_CHARS,
    max_files: int = MAX_EVAL_CONTEXT_FILES,
    max_full_module_chars: int = MAX_EVAL_CONTEXT_FULL_MODULE_CHARS,
    reserved_chars: int = 0,
    reserved_files: int = 0,
) -> list[ContextBudgetDecision]:
    """Decide which candidate context files the workspace keeps, and how.

    Files are taken in priority order: FIXED (the existing target and the
    harness-resolved items) > CITED > DIRECT_IMPORT > PRECEDENT > OTHER >
    TEST. Within a class the original workspace order holds; tests are taken
    in the priority order of their modules. Each file is kept in full when
    it fits the remaining total characters and file count.

    - FIXED files are always kept in full, also over the budget.
    - A module larger than ``max_full_module_chars`` is never kept in full.
    - A CITED or DIRECT_IMPORT module that is too large for the cap or for the
      remaining budget is kept in interface form (``interface_chars(index)``
      gives its size; None means no interface can be rendered) when the
      interface fits; otherwise it is dropped.
    - A PRECEDENT or OTHER module that does not fit is dropped.
    - A test is kept only when its module is kept in full and the test fits.

    When every file fits and no module is over the cap, every file is kept
    in full, so the workspace is the one the selectors produced.

    ``reserved_chars`` and ``reserved_files`` are taken by required inputs
    outside the candidate list (review findings, producer guidance) before
    any candidate; when they alone exceed the budget, only FIXED files stay.
    """

    decisions: list[ContextBudgetDecision | None] = [None] * len(entries)
    used_chars = reserved_chars
    used_files = reserved_files

    def fits(chars: int) -> str | None:
        if used_files + 1 > max_files:
            return "file_count_budget"
        if used_chars + chars > max_total_chars:
            return "total_chars_budget"
        return None

    for index in sorted(range(len(entries)), key=lambda i: _entry_rank(entries, i)):
        entry = entries[index]
        if entry.priority == ContextPriority.FIXED:
            decisions[index] = ContextBudgetDecision("full")
            used_chars += entry.chars
            used_files += 1
            continue
        if entry.priority == ContextPriority.TEST:
            module = (
                decisions[entry.module_index]
                if entry.module_index is not None
                else ContextBudgetDecision("full")
            )
            if module is None or module.action != "full":
                decisions[index] = ContextBudgetDecision(
                    "dropped", "module_not_in_full_context"
                )
                continue
            blocked = fits(entry.chars)
            if blocked is None:
                decisions[index] = ContextBudgetDecision("full")
                used_chars += entry.chars
                used_files += 1
            else:
                decisions[index] = ContextBudgetDecision("dropped", blocked)
            continue

        reason = (
            "module_exceeds_full_text_cap"
            if entry.chars > max_full_module_chars
            else fits(entry.chars)
        )
        if reason is None:
            decisions[index] = ContextBudgetDecision("full")
            used_chars += entry.chars
            used_files += 1
            continue
        if entry.priority > ContextPriority.DIRECT_IMPORT:
            decisions[index] = ContextBudgetDecision("dropped", reason)
            continue
        size = interface_chars(index)
        blocked = fits(size) if size is not None else "no_interface"
        if blocked is None:
            assert size is not None
            decisions[index] = ContextBudgetDecision(
                "interface", reason, interface_chars=size
            )
            used_chars += size
            used_files += 1
        else:
            decisions[index] = ContextBudgetDecision(
                "dropped", f"{reason}; interface {blocked}"
            )
    return [decision for decision in decisions if decision is not None]


_RULE_SOURCE_CFR_RE = re.compile(
    r"(?P<part>\d{1,4})\.(?P<section>\d{1,4})(?P<fragments>(?:\([A-Za-z0-9]{1,8}\))*)"
)


def _rule_cites_referenced_paragraph(
    source: object,
    section_key: tuple[str, str] | None,
    referenced_fragment_paths: Sequence[tuple[str, ...]],
) -> bool:
    """Whether a rule's `source` names a paragraph the unit's text cites."""
    if section_key is None or not isinstance(source, str):
        return False
    paths = [path for path in referenced_fragment_paths if path]
    if not paths:
        return False
    for match in _RULE_SOURCE_CFR_RE.finditer(source):
        if (match.group("part"), match.group("section")) != section_key:
            continue
        fragments = tuple(re.findall(r"\(([A-Za-z0-9]+)\)", match.group("fragments")))
        if not fragments:
            continue
        for path in paths:
            shorter = min(len(path), len(fragments))
            if path[:shorter] == fragments[:shorter]:
                return True
    return False


class _InterfaceDumper(yaml.SafeDumper):
    """Safe YAML dumper that writes multi-line strings as literal blocks."""


def _represent_interface_str(dumper: yaml.SafeDumper, value: str) -> yaml.Node:
    if "\n" in value:
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", value)


_InterfaceDumper.add_representer(str, _represent_interface_str)


class _EngineScalarLoader(yaml.SafeLoader):
    """SafeLoader that resolves plain scalars like the rules engine.

    The engine reads RuleSpec as YAML 1.2 (core schema): `yes`, `no`, `on`
    and `off` are strings, and dates stay strings. PyYAML's YAML 1.1
    resolvers would turn a rule named `off` into a boolean.
    """


_EngineScalarLoader.yaml_implicit_resolvers = {}
for _tag, _pattern, _first in (
    ("tag:yaml.org,2002:null", r"^(?:~|null|Null|NULL|)$", ["~", "n", "N", ""]),
    ("tag:yaml.org,2002:bool", r"^(?:true|True|TRUE|false|False|FALSE)$", list("tTfF")),
    ("tag:yaml.org,2002:int", r"^[-+]?[0-9]+$", list("-+0123456789")),
    (
        "tag:yaml.org,2002:float",
        r"^[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?$"
        r"|^[-+]?\.(?:inf|Inf|INF)$|^\.(?:nan|NaN|NAN)$",
        list("-+.0123456789"),
    ),
):
    _EngineScalarLoader.add_implicit_resolver(_tag, re.compile(_pattern), _first)


def _load_like_engine(text: str) -> object:
    return yaml.load(text, Loader=_EngineScalarLoader)  # noqa: S506 - SafeLoader


_DATE_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")


def _version_start(version: object) -> object:
    """The version's start: `effective_from`, or the engine's alias `from`."""
    if not isinstance(version, dict):
        return None
    start = version.get("effective_from")
    return start if start is not None else version.get("from")


def _calendar_date(value: object) -> datetime.date | None:
    """Parse a date as the engine does (`%Y-%m-%d`, unpadded month/day allowed)."""
    if isinstance(value, datetime.date):
        return value
    match = _DATE_RE.fullmatch(str(value).strip()) if value is not None else None
    if match is None:
        return None
    try:
        return datetime.date(*(int(part) for part in match.groups()))
    except ValueError:
        return None


def _latest_version(versions: list[object]) -> object:
    """Return the version whose start date is the latest calendar date.

    The engine selects a version by effective date, not by list position, so
    the view must too. `from` is read as `effective_from`; `2025-10-2`
    is a date before `2025-10-10`. A version without a readable date sorts
    first; among equal dates the later-listed version wins.
    """

    def key(item: tuple[int, object]) -> tuple[datetime.date, int]:
        index, version = item
        start = _calendar_date(_version_start(version))
        return (start or datetime.date.min, index)

    return max(enumerate(versions), key=key)[1]


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]} ...[{len(text) - limit} more characters]"


def render_context_module_interface(
    text: str,
    *,
    import_path: str,
    full_sha256: str,
    section_key: tuple[str, str] | None = None,
    referenced_fragment_paths: Sequence[tuple[str, ...]] = (),
    formula_chars: int = CONTEXT_INTERFACE_FORMULA_CHARS,
) -> str | None:
    """Render the abridged interface view of one RuleSpec module.

    The view has the module's import path, the hash of the full module,
    ``module.summary`` and ``source_verification``, the module's imports and
    deferred outputs, and for each rule its name, kind, entity, dtype,
    period, unit, visibility, source, the number of versions, the latest
    ``effective_from`` and the first ``formula_chars`` characters of the
    latest formula (or of the latest version's other fields). Rules whose
    `source` names a paragraph of ``section_key`` that the unit's text cites
    (``referenced_fragment_paths``) come first, with their full formula. The
    output is deterministic. None when the module is not a RuleSpec mapping.
    """
    try:
        payload = _load_like_engine(text)
    except (yaml.YAMLError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("rules"), list):
        return None
    module = payload.get("module") if isinstance(payload.get("module"), dict) else {}

    referenced: list[dict[str, object]] = []
    others: list[dict[str, object]] = []
    for rule in payload["rules"]:
        if not isinstance(rule, dict) or not str(rule.get("name") or "").strip():
            continue
        is_referenced = _rule_cites_referenced_paragraph(
            rule.get("source"), section_key, referenced_fragment_paths
        )
        view: dict[str, object] = {"name": str(rule["name"]).strip()}
        for key in (
            "kind",
            "entity",
            "dtype",
            "period",
            "unit",
            "visibility",
            "source",
        ):
            if rule.get(key) is not None:
                view[key] = rule[key]
        versions = rule.get("versions")
        if isinstance(versions, list) and versions:
            latest = _latest_version(versions)
            view["versions"] = len(versions)
            if isinstance(latest, dict):
                start = _version_start(latest)
                if start is not None:
                    view["latest_effective_from"] = str(start)
                formula = latest.get("formula")
                if isinstance(formula, str):
                    body = formula
                    key = "formula"
                else:
                    rest = {
                        k: v
                        for k, v in latest.items()
                        if k not in {"effective_from", "effective_to", "from", "to"}
                    }
                    body = (
                        yaml.safe_dump(rest, sort_keys=True, allow_unicode=True)
                        if rest
                        else ""
                    )
                    key = "value"
                if body:
                    view[key] = body if is_referenced else _excerpt(body, formula_chars)
        if is_referenced:
            view["cited_by_this_unit"] = True
        (referenced if is_referenced else others).append(view)

    header: dict[str, object] = {
        "interface_of": import_path,
        "full_module_sha256": full_sha256,
        "full_module_chars": len(text),
        "formula_excerpt_chars": formula_chars,
    }
    module_view: dict[str, object] = {}
    for key in ("summary", "status", "source_verification"):
        if module.get(key) is not None:
            module_view[key] = module[key]
    deferred = module.get("deferred_outputs")
    if isinstance(deferred, list):
        outputs = [
            str(item.get("output"))
            for item in deferred
            if isinstance(item, dict) and item.get("output")
        ]
        if outputs:
            module_view["deferred_outputs"] = outputs
    if module_view:
        header["module"] = module_view
    if isinstance(payload.get("imports"), list) and payload["imports"]:
        header["imports"] = payload["imports"]
    header["rules"] = [*referenced, *others]
    comment = (
        "# ABRIDGED INTERFACE VIEW, not the RuleSpec module and not its bytes.\n"
        f"# The full module `{import_path}` ({len(text)} characters) did not\n"
        "# fit the context budget. Import its outputs with the exact rule names\n"
        f"# below (`{import_path}#<name>`). An import proof atom cites\n"
        f"# `hash: {full_sha256}`, the hash of the full module.\n"
        "# Formulas are cut after formula_excerpt_chars characters, except for\n"
        "# rules marked cited_by_this_unit.\n"
    )
    return comment + yaml.dump(
        header, Dumper=_InterfaceDumper, sort_keys=False, allow_unicode=True, width=88
    )
