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

from axiom_encode.yaml_serialization import (
    Yaml12SafeDumper,
    is_yaml12_core_non_string,
    represent_yaml12_string,
)

# Total characters of every workspace file except `source.txt`: context
# files, source and provision metadata, review findings, producer guidance
# and `context-manifest.json` (which repeats metadata and findings).
# Evidence: over the recorded encodes under ~/axiom-encode-bulk/runs
# (2026-11, encoders 0.2.2387-0.2.2409) the largest such total of a unit
# that produced a clean candidate was 246,258 characters (us-az FAA5
# eligibility block-4: 226,529 of context, a 15,690-character manifest);
# the context alone was at most 226,673. Two encodes timed out; one had
# 602,182 bytes of context. 260,000 is the largest clean total plus 5.6%,
# so no recorded clean encode would have lost a file.
MAX_EVAL_CONTEXT_TOTAL_CHARS = 260_000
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
    """Priority classes for context files; a lower value is kept first.

    FIXED files take their room before all others, because they always stay.
    """

    REQUIRED_IMPORT = -2
    # The existing target (when there are no required imports) and items the harness
    # resolves from the source text itself: definition stubs, canonical
    # concepts and amendment acts. These are always kept in full.
    FIXED = -1
    # Keep the replacement baseline in full if space remains after required imports.
    TARGET = 0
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
    # Companion tests of any context module.
    TEST = 5
    # Modules of the other text shown beside a unit, and what they import. They
    # come after every other file. `prepare_eval_workspace` leaves them all out when
    # the plan for the other files would change.
    LIMITING = 6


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

    FIXED files are counted first, because they are kept in any case. The
    others are taken in priority order: REQUIRED_IMPORT > TARGET > CITED > DIRECT_IMPORT > PRECEDENT > OTHER >
    TEST > LIMITING. Within a class the original workspace order holds; tests are taken
    in the priority order of their modules. Each file is kept in full when
    it fits the remaining total characters and file count.

    - FIXED files are always kept in full, also over the budget.
    - TARGET can exceed the module cap, but must fit the remaining budget.
    - REQUIRED_IMPORT, TARGET, CITED and DIRECT_IMPORT modules that do not
      fit in full use interface form (``interface_chars(index)``
      gives its size; None means no interface can be rendered) when the
      interface fits; otherwise it is dropped.
    - A PRECEDENT, OTHER or LIMITING module that does not fit is dropped.
    - A test is kept only when its module is kept in full and the test fits.

    When every file fits and no module is over the cap, every file is kept
    in full, so the workspace is the one the selectors produced.

    ``reserved_chars`` and ``reserved_files`` are taken by required inputs
    outside the candidate list (review findings, producer guidance) before
    any candidate; when they alone exceed the budget, only FIXED files stay.
    """

    decisions: list[ContextBudgetDecision | None] = [None] * len(entries)
    fixed = [e.chars for e in entries if e.priority == ContextPriority.FIXED]
    used_chars = reserved_chars + sum(fixed)
    used_files = reserved_files + len(fixed)

    def smallest_form(index: int) -> int:
        chars = entries[index].chars
        view = interface_chars(index)
        if chars > max_full_module_chars:
            return view or 0  # without a view it is dropped, and takes no room
        return chars if view is None else min(chars, view)

    # Room that the required imports still to come need at the least. An earlier
    # one is given whole only beside it, so none is lost while all could be shown.
    required = [
        i
        for i, e in enumerate(entries)
        if e.priority == ContextPriority.REQUIRED_IMPORT
    ]
    later_required: dict[int, int] = {}
    room = 0
    for index in reversed(required if len(required) > 1 else []):
        later_required[index] = room
        room += smallest_form(index)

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
            if entry.priority != ContextPriority.TARGET
            and entry.chars > max_full_module_chars
            else fits(entry.chars + later_required.get(index, 0))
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


def _represent_text(dumper: yaml.SafeDumper, value: str) -> yaml.Node:
    """Quote every string a YAML 1.2 reader could take for another type.

    `represent_yaml12_string` double-quotes such strings; single quotes keep
    the quoting PyYAML's safe dumper already gave the YAML 1.1 ones (`'42'`,
    `''`), so a view only changes where a YAML 1.2 number was left plain
    (`1e3` becomes `'1e3'`).
    """
    if "\x85" not in value and (not value or is_yaml12_core_non_string(value)):
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="'")
    return represent_yaml12_string(dumper, value)


class _InterfaceDumper(Yaml12SafeDumper):
    """YAML 1.2-safe dumper that writes multi-line strings as literal blocks."""


def _represent_interface_str(dumper: yaml.SafeDumper, value: str) -> yaml.Node:
    if "\n" in value and "\x85" not in value:
        return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="|")
    return _represent_text(dumper, value)


_InterfaceDumper.add_representer(str, _represent_interface_str)


class _ValueTextDumper(Yaml12SafeDumper):
    """YAML 1.2-safe dumper for the source text of a parameter version."""


_ValueTextDumper.add_representer(str, _represent_text)


class _Scalar(str):
    """The lexical text of a YAML scalar, with its style and explicit tag.

    ``plain`` is True for an unquoted scalar; ``tag`` is the explicit tag
    (`tag:yaml.org,2002:bool` for `!!bool`), None when the scalar has none.
    """

    plain = False
    tag: str | None = None


class _PlainScalar(_Scalar):
    """An untagged plain (unquoted) scalar."""

    plain = True


class _EngineScalarLoader(yaml.SafeLoader):
    """SafeLoader that keeps every scalar as its source text.

    Every scalar loads as `_Scalar` (its lexical text, style and explicit
    tag), so the view can show each field as the engine reads it: a rule
    name lexically (the engine's `name: String`), a formula decoded
    (`_engine_string_like`). PyYAML's own resolvers and constructors would
    read `off` as False, `012` as octal 10 and `!!bool TRUE` as True, and
    fail on `09`; this loader resolves and constructs nothing.
    """

    def compose_scalar_node(self, anchor: str | None) -> yaml.ScalarNode:
        event = self.peek_event()
        explicit = event.tag is not None and event.tag != "!"
        node = super().compose_scalar_node(anchor)
        node.explicit_tag = explicit  # type: ignore[attr-defined]
        return node

    def construct_object(self, node: yaml.Node, deep: bool = False) -> object:
        if isinstance(node, yaml.ScalarNode):
            scalar = (_PlainScalar if node.style is None else _Scalar)(node.value)
            if getattr(node, "explicit_tag", False):
                scalar.tag = node.tag
                scalar.plain = node.style is None
            return scalar
        return super().construct_object(node, deep=deep)


_EngineScalarLoader.yaml_implicit_resolvers = {}


def _load_like_engine(text: str) -> object:
    return yaml.load(text, Loader=_EngineScalarLoader)  # noqa: S506 - SafeLoader


# The rules engine (axiom-rules-engine 89571cc, pinned by this encoder's
# runs) reads a rule's `formula` and other string-like fields with
# `deserialize_optional_string_like` (src/rulespec.rs:4101-4117): it parses
# the scalar as a `serde_yaml::Value` (serde_yaml 0.9.34) and turns a bool
# into `true`/`false` and a number into `Number::to_string`. serde_yaml
# resolves an untagged plain scalar in `de::visit_untagged_scalar`
# (de.rs:1118-1146): empty, `~`, `null`/`Null`/`NULL` -> null;
# `true`/`True`/`TRUE`/`false`/`False`/`FALSE` -> bool; `visit_int` (u64,
# negative i64, u128, negative i128; prefixes `0x`, `0o`, `0b`; one leading
# `+`; a leading zero before digits is a string, de.rs:1092-1097); then
# `parse_f64` (Rust `f64` syntax, finite only, plus `.inf`/`.nan` forms,
# de.rs:1066-1090); otherwise a string. `Number::to_string` writes integers
# in decimal and floats with ryu (number.rs:295-311). A rule's `name` is a
# plain `String` field (rulespec.rs:669): lexical text.
_RUST_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_U64 = (0, 2**64 - 1)
_I64 = (-(2**63), 2**63 - 1)
_U128 = (0, 2**128 - 1)
_I128 = (-(2**127), 2**127 - 1)


# Most digits a 128-bit integer has in each radix serde_yaml reads.
_MAX_SIGNIFICANT_DIGITS = {2: 128, 8: 43, 10: 39, 16: 32}


def _rust_from_str_radix(text: str, radix: int, bounds: tuple[int, int]) -> int | None:
    """Rust `from_str_radix` for one integer type: sign, digits, range."""
    negative = False
    if text.startswith("+"):
        text = text[1:]
    elif text.startswith("-"):
        if bounds[0] == 0:
            return None
        negative = True
        text = text[1:]
    if not text or any(
        not char.isascii() or not char.isalnum() or int(char, 36) >= radix
        for char in text
    ):
        return None
    # No integer type the engine reads holds more significant digits than
    # 128 bits do; a longer lexeme is out of range, and is never handed to
    # `int()` (whose digit limit would raise on a long decimal).
    significant = text.lstrip("0")
    if len(significant) > _MAX_SIGNIFICANT_DIGITS[radix]:
        return None
    value = (
        -int(significant or "0", radix) if negative else int(significant or "0", radix)
    )
    return value if bounds[0] <= value <= bounds[1] else None


def _digits_but_not_number(scalar: str) -> bool:
    if scalar[:1] in {"-", "+"}:
        scalar = scalar[1:]
    return (
        len(scalar) > 1
        and scalar[0] == "0"
        and scalar[1:].isascii()
        and (scalar[1:].isdigit())
    )


def _parse_unsigned_int(scalar: str, bounds: tuple[int, int]) -> int | None:
    unpositive = scalar[1:] if scalar.startswith("+") else scalar
    for prefix, radix in (("0x", 16), ("0o", 8), ("0b", 2)):
        if unpositive.startswith(prefix):
            rest = unpositive[len(prefix) :]
            if rest[:1] in {"+", "-"}:
                return None
            value = _rust_from_str_radix(rest, radix, bounds)
            if value is not None:
                return value
    if unpositive[:1] in {"+", "-"} or _digits_but_not_number(scalar):
        return None
    return _rust_from_str_radix(unpositive, 10, bounds)


def _parse_negative_int(scalar: str, bounds: tuple[int, int]) -> int | None:
    for prefix, radix in (("-0x", 16), ("-0o", 8), ("-0b", 2)):
        if scalar.startswith(prefix):
            value = _rust_from_str_radix("-" + scalar[len(prefix) :], radix, bounds)
            if value is not None:
                return value
    if _digits_but_not_number(scalar):
        return None
    return _rust_from_str_radix(scalar, 10, bounds)


_YAML_TAG = "tag:yaml.org,2002:"


def _engine_float_text(scalar: str) -> tuple[str | None, str]:
    """serde_yaml `parse_f64` and ryu output.

    Returns (text, "exact"), (None, "raw") for a float whose ryu text is
    not reproduced here (exponent form), or (None, "none") when the scalar
    is not a float.
    """
    unpositive = scalar[1:] if scalar.startswith("+") else scalar
    if scalar.startswith("+") and unpositive[:1] in {"+", "-"}:
        return None, "none"
    if unpositive in {".inf", ".Inf", ".INF"}:
        return ".inf", "exact"
    if scalar in {"-.inf", "-.Inf", "-.INF"}:
        return "-.inf", "exact"
    if scalar in {".nan", ".NaN", ".NAN"}:
        return ".nan", "exact"
    if not _RUST_FLOAT_RE.fullmatch(unpositive):
        return None, "none"
    number = float(unpositive)
    if number != number or abs(number) == float("inf"):
        return None, "none"
    text = repr(number)
    if "e" in text or "E" in text:
        return None, "raw"
    return text, "exact"


def _engine_int_text(scalar: str) -> str | None:
    """serde_yaml `visit_int` for the types a `Value` holds (u64, i64)."""
    integer = _parse_unsigned_int(scalar, _U64)
    if integer is None:
        integer = _parse_negative_int(scalar, _I64)
    return None if integer is None else str(integer)


def _engine_string_like(value: object) -> tuple[str | None, bool]:
    """Return (text the engine reads, whether that text is reproduced exactly).

    An untagged quoted scalar is its text. An untagged plain scalar is
    decoded as serde_yaml and `deserialize_optional_string_like` decode it
    (see above). An explicit core tag is honoured as serde_yaml honours it:
    `!!str` keeps the text, `!!bool` takes only true/false forms, `!!int`
    takes integers (`012` and `1_000` are rejected), `!!float` takes floats
    and integers (`!!float 012` is 12.0), `!!null` takes only null forms.
    Where the engine rejects the scalar, or the conversion is not reproduced
    here (a float that ryu writes in exponent form, an integer only
    `u128`/`i128` holds, any other tag), the source text is returned with
    `False`.
    """
    if not isinstance(value, _Scalar):
        if isinstance(value, str):
            return value, True
        return (None, True) if value is None else (str(value), False)
    scalar = str(value)
    tag = value.tag
    if tag is not None:
        if tag == _YAML_TAG + "str":
            return scalar, True
        if tag == _YAML_TAG + "bool":
            if scalar in {"true", "True", "TRUE"}:
                return "true", True
            if scalar in {"false", "False", "FALSE"}:
                return "false", True
            return scalar, False
        if tag == _YAML_TAG + "int":
            integer_text = _engine_int_text(scalar)
            return (scalar, False) if integer_text is None else (integer_text, True)
        if tag == _YAML_TAG + "float":
            float_text, status = _engine_float_text(scalar)
            return (float_text, True) if status == "exact" else (scalar, False)
        if tag == _YAML_TAG + "null":
            if scalar in {"~", "null", "Null", "NULL"} or (
                value.plain and scalar == ""
            ):
                return None, True
            return scalar, False
        return scalar, False
    if not value.plain:
        return scalar, True
    if scalar in {"", "~", "null", "Null", "NULL"}:
        return None, True
    if scalar in {"true", "True", "TRUE"}:
        return "true", True
    if scalar in {"false", "False", "FALSE"}:
        return "false", True
    integer_text = _engine_int_text(scalar)
    if integer_text is not None:
        return integer_text, True
    if (
        _parse_unsigned_int(scalar, _U128) is not None
        or _parse_negative_int(scalar, _I128) is not None
    ):
        return scalar, False
    if not _digits_but_not_number(scalar):
        float_text, status = _engine_float_text(scalar)
        if status == "exact":
            return float_text, True
        if status == "raw":
            return scalar, False
    return scalar, True


def _lexical(value: object) -> object:
    """Plain Python values for dumping (lexical text of every scalar)."""
    if isinstance(value, _Scalar):
        return str(value)
    if isinstance(value, dict):
        return {_lexical(k): _lexical(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_lexical(item) for item in value]
    return value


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


def render_context_module_interface_checked(
    text: str,
    **kwargs: object,
) -> tuple[str | None, str | None]:
    """Render a view without ever raising: (view or None, error or None).

    The error is the exception class name when rendering failed for an
    unexpected reason (deep nesting, a constructor error, a bug); a module
    that is not a RuleSpec mapping gives (None, None).
    """
    try:
        return render_context_module_interface(text, **kwargs), None  # type: ignore[arg-type]
    except Exception as exc:  # noqa: BLE001 - the view is advice; never abort
        return None, type(exc).__name__


def render_context_module_interface(
    text: str,
    *,
    import_path: str,
    full_sha256: str,
    section_key: tuple[str, str] | None = None,
    referenced_fragment_paths: Sequence[tuple[str, ...]] = (),
    formula_chars: int = CONTEXT_INTERFACE_FORMULA_CHARS,
    replaced_target: bool = False,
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
    output is deterministic. For the module that this encoding replaces
    (``replaced_target``) the header says never to import it. None when the module is not a RuleSpec mapping.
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
        # The engine reads a name lexically (`name: String`).
        view: dict[str, object] = {"name": str(rule["name"]).strip()}
        for key in ("kind", "visibility"):
            if rule.get(key) is not None:
                view[key] = _lexical(rule[key])
        for key in ("entity", "dtype", "period", "unit", "source"):
            if rule.get(key) is None:
                continue
            field_text, exact = _engine_string_like(rule[key])
            if field_text is not None:
                view[key if exact else f"{key}_source_text"] = field_text
        versions = rule.get("versions")
        if isinstance(versions, list) and versions:
            latest = _latest_version(versions)
            view["versions"] = len(versions)
            if isinstance(latest, dict):
                start = _version_start(latest)
                if start is not None:
                    view["latest_effective_from"] = str(start)
                body: str | None = None
                if latest.get("formula") is not None:
                    # The formula as the engine reads it; source text when
                    # that conversion is not reproduced (`formula_source_text`).
                    body, exact = _engine_string_like(latest["formula"])
                    key = "formula" if exact else "formula_source_text"
                else:
                    rest = {
                        k: v
                        for k, v in latest.items()
                        if k not in {"effective_from", "effective_to", "from", "to"}
                    }
                    # Values are shown as source text, not decoded.
                    body = (
                        yaml.dump(
                            _lexical(rest),
                            Dumper=_ValueTextDumper,
                            sort_keys=True,
                            allow_unicode=True,
                        )
                        if rest
                        else None
                    )
                    key = "value_source_text"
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
            module_view[key] = _lexical(module[key])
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
        header["imports"] = _lexical(payload["imports"])
    header["rules"] = [*referenced, *others]
    use = (
        "# fit the context budget. This encoding replaces that module: keep to its\n"
        "# rule names where they still fit, and never import it.\n"
        if replaced_target
        else "# fit the context budget. Import its outputs with the exact rule names\n"
        f"# below (`{import_path}#<name>`). An import proof atom cites\n"
        f"# `hash: {full_sha256}`, the hash of the full module.\n"
    )
    comment = (
        "# ABRIDGED INTERFACE VIEW, not the RuleSpec module and not its bytes.\n"
        f"# The full module `{import_path}` ({len(text)} characters) did not\n"
        f"{use}"
        "# Formulas are cut after formula_excerpt_chars characters, except for\n"
        "# rules marked cited_by_this_unit. A formula is shown as the engine\n"
        "# reads it; a `*_source_text` field is the raw source text, shown\n"
        "# where that reading is not reproduced here.\n"
    )
    return comment + yaml.dump(
        header, Dumper=_InterfaceDumper, sort_keys=False, allow_unicode=True, width=88
    )
