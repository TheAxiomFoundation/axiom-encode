"""Report-only PolicyEngine oracle class for each executable output of a module.

INACTIVE. Nothing in the encoder, the promotion lane, a workflow or a RuleSpec
repository calls this module. It reads files and prints a report; it changes
no verdict, runs no PolicyEngine simulation and needs no model. The only file
it writes is the ``--output`` report, which must lie outside the RuleSpec
checkout: classes are computed from files each time and are never committed
beside the rules.

Decisions and undecided classes
-------------------------------

Owner policy: an unexplained PolicyEngine difference is refused, and "nothing
to compare" must be true, never the result of a missing or blanket mapping.
So only two results are decisions, and both need an exact, non-synthetic
entry of the axiom-oracles registry for the output's own legal ID
(``detail.match == "exact"``; the item field ``decided`` is true):

* ``comparable:<mapping_type>`` with ``detail.match == "exact"`` (and, when
  a PolicyEngine tree is bound, a target that passed ``target_problem``);
* ``not_comparable:registry_declared``: an exact entry with ``mapping_type:
  not_comparable`` that names no PolicyEngine parameter or variable, has no
  ``candidate_priority`` and no ``KNOWN_DIFFERENCE_WORDS`` in its rationale.

A known difference is not "nothing to compare": it must end as a fix, an
upstream issue or a dashboard entry.

Every other result is UNDECIDED: it needs a mapping decision, and a reviewer
or a gate must treat it as "unknown", never as "not comparable". The closed
list is ``UNDECIDED_CLASSES``:

* ``unclassified`` (``detail.hint`` may carry ``interval_bound_helper`` or
  ``date_valued``, name and shape heuristics that prove nothing);
* ``proposed:parameter_value`` and ``proposed:direct_variable``;
* ``not_comparable:known_difference`` (an exact ``not_comparable`` entry
  that names a PolicyEngine target, carries ``candidate_priority`` or marks a
  difference or a pending state in its rationale;
  ``detail.known_difference_signals`` says which);
* ``registry_problem`` (an exact entry of a comparable type with no target,
  or a target that is missing from or does not fit the bound PolicyEngine
  tree; ``detail.problem`` says what);
* ``not_comparable:synthetic_mapping`` (a not-comparable mapping that the
  registry code builds from a legal-ID pattern, not a registry entry);
* ``not_comparable:blanket_prefix`` (a registry prefix that covers a whole
  manual, regulation part, statute range, module or rule-name family);
* ``not_comparable:jurisdiction_blanket_prefix`` (the prefix is a whole
  jurisdiction, such as ``us-dc:``);
* any ``comparable:<mapping_type>`` whose ``detail.match`` is not ``exact``
  (a synthetic or a prefix mapping).

Precedence
----------

For every executable output (``kind`` ``parameter``, ``derived`` or
``derived_relation``, compared as the encoder's readers compare it:
stripped and lower-cased) the first rule that holds wins. A rule whose kind
is not a string or not in ``KNOWN_RULE_KINDS``, or an executable rule without
a non-blank string name, is listed in ``skipped_rules``, never dropped
silently.

1. An exact registry entry for the legal ID (an exact mapping, or a prefix
   entry whose text is the whole legal ID, ``detail.entry == "prefix"``; the
   same text is still a rule-name blanket for longer sibling names):
   ``comparable:<mapping_type>``, ``registry_problem``,
   ``not_comparable:known_difference`` or ``not_comparable:registry_declared``.
   Every registry-backed item carries the entry's evidence in ``detail``:
   ``entry_id``, ``mapping_type``, ``named_target``, ``candidate_priority``,
   ``program`` and ``rationale``.
2. A synthetic registry mapping for the legal ID (built by
   ``PolicyEngineOracleRegistry.mapping_for_legal_id`` from a pattern):
   ``comparable:<mapping_type>`` with ``detail.match == "synthetic"`` or
   ``not_comparable:synthetic_mapping``.
3. ``proposed:parameter_value`` -- the output is a ``parameter`` rule whose
   every version is a plain numeric literal, and exactly one PolicyEngine
   parameter leaf in scope has, for every version, an entry at the same
   effective date with an equal value, in the same unit class (see
   ``UNIT_CLASSES``), and no other in-scope leaf holds the same value in
   effect on every version date without a dated entry there (that leaf could
   be the real counterpart with a date skew). Two or more matching leaves are
   ambiguous and propose nothing. Scope (``parameter_scope``): a federal
   ``us:`` output is compared only with the program subtree that its citation
   root names in the closed table ``FEDERAL_PARAMETER_SCOPES`` (no row, no
   proposal); a ``us-xx:`` output with ``gov.states.xx``, ``gov.local.xx`` and
   ``gov.territories.xx`` only. ``gov.contrib`` (reform proposals) is never
   compared. A proposal is a candidate for a person to check, not a mapping.
4. ``proposed:direct_variable`` -- the output's rule name is in the
   PolicyEngine adapter catalog and passes the existing classifier's dtype
   guard (``oracles.policyengine.classifier``; name match only), judged
   against the same registry object as every other step.
5. A registry prefix covers the legal ID: ``not_comparable:blanket_prefix``,
   or ``not_comparable:jurisdiction_blanket_prefix`` when the prefix is the
   whole jurisdiction. ``detail`` records the prefix, its scope
   (``PREFIX_SCOPES``) and its path depth. A prefix covers a legal ID only at
   a path boundary: the prefix ends in ``/``, ``#`` or ``:``, or the next
   character of the legal ID is ``/`` or ``#`` (``us:statutes/42/426`` does
   not cover ``us:statutes/42/4260/...``). A prefix that contains ``#`` is a
   rule-name prefix and matches the start of the rule name.
6. ``unclassified`` -- none of the above holds.

The heuristics ``interval_bound_helper`` (a ``*_lower_bound`` /
``*_upper_bound`` parameter indexed by a tier, band, bracket, interval or row)
and ``date_valued`` (dtype ``Date``) are recorded as ``detail.hint`` on any
undecided result. They never make a class: real bracket bounds such as an ACA
applicable-percentage tier or a state tax bracket threshold do have
PolicyEngine counterparts.

Inputs and refusals
-------------------

The report names the registry it used (``registry``: the source directory
relative to the installed package or to ``--root``, the installed
axiom-oracles revision when known, the sha256 of the mapping files and of the
resolved entries, and the entry counts per country). A missing, empty or
undecodable registry for the country of any output is an input error (exit
2), never "everything unclassified". RuleSpec modules are decoded with YAML
1.2 core-schema scalars (``yes`` and ``010`` stay text and decimal), and a
duplicate or merge key, or a rule name that is not a string, refuses the
module.

The report also records, for a person checking the proposals, two diagnostics
per constant parameter: how many in-scope leaves hold the value at any date
(date skew) and how many hold it in effect on the version date without an
entry on that exact date; and, for each proposal, whether the PolicyEngine
leaf changes value after the last encoded version and on or before that
version's ``effective_to`` (when stated), or is uprated (indexing skew).

Usage::

    python -m axiom_encode.oracle_classification --root RULESPEC_CHECKOUT \\
        [--rev GIT_REV] [--policyengine-parameters DIR] \\
        [--mappings-dir DIR] [--json | --output REPORT.json] MODULE...
    python -m axiom_encode.oracle_classification --root RULESPEC_CHECKOUT \\
        --legal-ids-from FILE [...]

``MODULE`` is a checkout-relative path such as ``us-dc/statutes/4/4-261/04.yaml``.
With ``--rev`` the module bytes are read from that Git revision (``git show``),
never from the worktree; a revision that starts with ``-`` is refused.
``--policyengine-parameters`` is the ``policyengine_us/parameters`` directory
of the PolicyEngine-US version to compare with; without it no parameter
proposal is made and the report says so. ``--mappings-dir`` reads the
registry mapping files from that directory instead of the installed
axiom-oracles package. ``--json`` prints the full report and ``--output``
writes it to a file outside ``--root``, both in one byte form
(``serialize_report``: sorted keys, two-space indent, UTF-8, trailing newline)
that depends only on the inputs. The report names the code that produced it
(``classifier_code``: the sha256 of this module, the encoder's adapter
classifier and the axiom-oracles registry, coverage and adapter modules).
Exit status: 0 with a report; 1 with the full report when one or more of
several modules were refused (``refused_modules``: path and reason, for
example a duplicate key); 2 on an input error, including a refused module in
a single-module run. It never fails on a class.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

SCHEMA = "axiom-encode/oracle-classification/v2"

EXECUTABLE_RULE_KINDS = frozenset({"parameter", "derived", "derived_relation"})
# Rule kinds that are not outputs. Any other kind is reported in
# ``skipped_rules``, never dropped silently.
KNOWN_RULE_KINDS = EXECUTABLE_RULE_KINDS | frozenset(
    {"source_relation", "data_relation"}
)

NOT_COMPARABLE_REASONS = (
    "registry_declared",
    "known_difference",
    "synthetic_mapping",
    "blanket_prefix",
    "jurisdiction_blanket_prefix",
)

CLASS_ORDER = (
    "comparable",
    "proposed:parameter_value",
    "proposed:direct_variable",
    *(f"not_comparable:{reason}" for reason in NOT_COMPARABLE_REASONS),
    "registry_problem",
    "unclassified",
)

# The classes a reviewer or a gate must treat as "undecided -- needs a
# mapping decision". A ``comparable:*`` result is undecided too unless its
# ``detail.match`` is ``exact`` (see ``is_decision``).
UNDECIDED_CLASSES = (
    "unclassified",
    "proposed:parameter_value",
    "proposed:direct_variable",
    "not_comparable:known_difference",
    "registry_problem",
    "not_comparable:synthetic_mapping",
    "not_comparable:blanket_prefix",
    "not_comparable:jurisdiction_blanket_prefix",
)

DECISION_RULE = (
    "decided only when the class is comparable:<mapping_type> or "
    "not_comparable:registry_declared and detail.match is 'exact' (an exact, "
    "non-synthetic registry entry for the output's legal ID); "
    "registry_declared needs mapping_type not_comparable with no named "
    "PolicyEngine target, no candidate_priority and no pending wording "
    "(else not_comparable:known_difference); every other result is "
    "undecided and needs a mapping decision"
)

# Secondary known-difference signal: words in an exact not_comparable entry's
# rationale that mark a difference or a pending/temporary state. Text inside
# backticks (identifiers, quoted source) is ignored. Structured fields
# (named target, candidate_priority) are checked first.
KNOWN_DIFFERENCE_WORDS = (
    "pending",
    "until",
    "temporary",
    "temporarily",
    "interim",
    "hold",
    "sentinel",
    "not yet",
    "differ",
    "differs",
    "different",
    "difference",
    "omits",
    "omit",
    "does not include",
    "upstream",
    "workaround",
    "mismatch",
    "discrepancy",
)
_KNOWN_DIFFERENCE_RE = re.compile(
    r"\b(" + "|".join(re.escape(word) for word in KNOWN_DIFFERENCE_WORDS) + r")\b",
    re.IGNORECASE,
)
_BACKTICK_SPAN = re.compile(r"`[^`]*`")

# Name and shape heuristics; recorded as ``detail.hint``, never a class.
HINTS = ("interval_bound_helper", "date_valued")

# ``detail.prefix_scope`` of a covering registry prefix.
PREFIX_SCOPES = ("jurisdiction", "directory", "path_stem", "module", "rule_name")

# PolicyEngine ``metadata.unit`` spellings grouped into unit classes. A
# RuleSpec output is compared only with leaves of its own class. A count is
# compared only when both sides state the same dimension (days with days):
# a RuleSpec ``Integer`` or ``Count`` without a ``unit`` has no class.
UNIT_CLASSES: Mapping[str, frozenset[str]] = {
    "money": frozenset({"currency-usd", "currency_usd", "usd"}),
    "rate": frozenset({"/1"}),
    "count:day": frozenset({"day", "days"}),
    "count:week": frozenset({"week", "weeks"}),
    "count:month": frozenset({"month", "months"}),
    "count:year": frozenset({"year", "years"}),
    "count:hour": frozenset({"hour", "hours"}),
    "count:person": frozenset({"person", "persons", "people"}),
    "count:child": frozenset({"child", "children"}),
}

_NUMERIC_LITERAL = re.compile(r"-?(?:\d+|\d{1,3}(?:_\d{3})+)(?:\.\d+)?")
_STATE_PREFIX = re.compile(r"us-([a-z]{2})")
_NON_LEAF_KEYS = frozenset(
    {"metadata", "description", "reference", "documentation", "label"}
)
_BRACKET_FIELDS = ("threshold", "amount", "rate", "average_rate")

_BASE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class _TextDateLoader(_BASE_LOADER):
    """Safe loader that keeps YAML timestamps as text.

    For the PolicyEngine parameter tree, which PolicyEngine itself reads with
    PyYAML (YAML 1.1). PolicyEngine uses ``0000-01-01`` as a start date, which
    ``datetime.date`` cannot hold, and text dates compare correctly in ISO
    form.
    """


_TextDateLoader.add_constructor(
    "tag:yaml.org,2002:timestamp",
    lambda loader, node: loader.construct_scalar(node),
)


class _RuleSpecLoader(_BASE_LOADER):
    """Strict YAML 1.2 core-schema loader for RuleSpec modules.

    The engine reads RuleSpec as YAML 1.2: ``yes``/``no``/``on``/``off`` are
    text, ``010`` is decimal ten, ``1_000`` and ``1:30`` are text and there is
    no timestamp type (dates stay text). Duplicate keys and merge keys are
    refused, so a module the engine would reject never gets a class.
    """


_RuleSpecLoader.yaml_implicit_resolvers = {}
for _tag, _pattern, _first in (
    (
        "tag:yaml.org,2002:bool",
        r"^(?:true|True|TRUE|false|False|FALSE)$",
        list("tTfF"),
    ),
    (
        "tag:yaml.org,2002:int",
        r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$",
        list("-+0123456789"),
    ),
    (
        "tag:yaml.org,2002:float",
        r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$",
        list("-+0123456789."),
    ),
    ("tag:yaml.org,2002:null", r"^(?:~|null|Null|NULL|)$", ["~", "n", "N", ""]),
):
    _RuleSpecLoader.add_implicit_resolver(_tag, re.compile(_pattern), _first)


def _construct_yaml12_int(loader: Any, node: Any) -> int:
    text = loader.construct_scalar(node)
    if text.startswith("0o"):
        return int(text[2:], 8)
    if text.startswith("0x"):
        return int(text[2:], 16)
    return int(text, 10)


def _construct_unique_mapping(loader: Any, node: Any) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge" or (
            isinstance(key_node, yaml.ScalarNode) and key_node.value == "<<"
        ):
            raise yaml.constructor.ConstructorError(
                None, None, "YAML merge keys are not allowed", key_node.start_mark
            )
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                None, None, "unhashable mapping key", key_node.start_mark
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r}", key_node.start_mark
            )
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_RuleSpecLoader.add_constructor("tag:yaml.org,2002:int", _construct_yaml12_int)
_RuleSpecLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_rulespec_yaml(raw: bytes, label: str) -> Any:
    """Decode RuleSpec YAML strictly (see ``_RuleSpecLoader``)."""

    try:
        return yaml.load(raw.decode("utf-8"), Loader=_RuleSpecLoader)
    except (yaml.YAMLError, UnicodeDecodeError, RecursionError) as exc:
        raise OracleClassificationError(
            f"Unreadable RuleSpec YAML: {label} ({_short_reason(exc)})"
        ) from exc


def _short_reason(exc: BaseException) -> str:
    problem = getattr(exc, "problem", None)
    return str(problem or type(exc).__name__)


class OracleClassificationError(ValueError):
    """The inputs cannot be classified (bad path, unreadable file, bad tree)."""


# --------------------------------------------------------------------------
# PolicyEngine parameter tree
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ParameterLeaf:
    """One dated numeric PolicyEngine parameter leaf."""

    path: str
    unit: str | None
    values: tuple[tuple[str, float], ...]
    uprated: bool = False

    def value_on(self, date: str) -> float | None:
        """Return the value in effect on ``date`` (latest entry on or before)."""

        current = None
        for entry_date, value in self.values:
            if entry_date <= date:
                current = value
            else:
                break
        return current


@dataclass(frozen=True)
class ParameterIndex:
    """All numeric leaves of one PolicyEngine-US ``parameters`` tree."""

    leaves: tuple[ParameterLeaf, ...]
    content_sha256: str
    file_count: int
    by_value: Mapping[float, tuple[ParameterLeaf, ...]] = field(default_factory=dict)
    # Every parameter node path (files, keys, bracket rows and fields), any
    # value type: used to check that a registry target exists.
    node_paths: frozenset[str] = frozenset()
    # Variable class names of the sibling ``variables`` directory, when the
    # tree is a PolicyEngine-US source checkout; ``None`` when not available.
    variable_names: frozenset[str] | None = None
    variables_sha256: str | None = None


_VARIABLE_CLASS = re.compile(r"^class\s+(\w+)\s*\(\s*Variable\s*\)", re.MULTILINE)


def _node_paths(node: Any, path: str, out: set[str]) -> None:
    out.add(path)
    if not isinstance(node, dict):
        return
    if "brackets" in node and isinstance(node["brackets"], list):
        # A scale read at an instant exposes its columns by these names
        # (``parameters(period).<scale>.thresholds``).
        out.update(f"{path}.{name}" for name in ("thresholds", "rates", "amounts"))
        for index, bracket in enumerate(node["brackets"]):
            out.add(f"{path}[{index}]")
            if isinstance(bracket, dict):
                for name in bracket:
                    out.add(f"{path}[{index}].{name}")
        return
    if "values" in node or _dated_values(node) is not None:
        return
    for key, child in node.items():
        if not isinstance(key, (str, int)) or str(key) in _NON_LEAF_KEYS:
            continue
        _node_paths(child, f"{path}.{key}", out)


def _load_variable_names(variables_dir: Path) -> tuple[frozenset[str], str] | None:
    if not variables_dir.is_dir():
        return None
    digest = hashlib.sha256()
    names: set[str] = set()
    for file in sorted(variables_dir.rglob("*.py")):
        if not file.is_file() or file.is_symlink():
            continue
        raw = file.read_bytes()
        relative = file.relative_to(variables_dir).as_posix()
        digest.update(relative.encode() + b"\0" + hashlib.sha256(raw).digest())
        names.update(_VARIABLE_CLASS.findall(raw.decode("utf-8", "replace")))
    return frozenset(names), digest.hexdigest()


def _iso_date(value: Any) -> str | None:
    if isinstance(value, _dt.datetime):
        return value.date().isoformat()
    if isinstance(value, _dt.date):
        return value.isoformat()
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return value.strip()
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _dated_values(node: Any) -> tuple[tuple[str, float], ...] | None:
    """Return sorted (date, value) pairs when ``node`` is a dated value map."""

    if not isinstance(node, dict) or not node:
        return None
    pairs: list[tuple[str, float]] = []
    for key, raw in node.items():
        date = _iso_date(key)
        if date is None:
            return None
        if isinstance(raw, dict):
            raw = raw.get("value")
        number = _number(raw)
        if number is None:
            continue
        pairs.append((date, number))
    return tuple(sorted(pairs)) if pairs else ()


def _normalize_unit(unit: Any) -> str | None:
    if not isinstance(unit, str):
        return None
    text = unit.strip().lower()
    return text or None


def _leaves_from_node(
    node: Any, path: str, unit: str | None, uprated: bool
) -> Iterable[ParameterLeaf]:
    if not isinstance(node, dict):
        return
    metadata = node.get("metadata") if isinstance(node.get("metadata"), dict) else {}
    unit = _normalize_unit(metadata.get("unit")) or unit
    uprated = uprated or bool(metadata.get("uprating"))
    if "values" in node:
        values = _dated_values(node["values"])
        if values:
            yield ParameterLeaf(path, unit, values, uprated)
        return
    if "brackets" in node and isinstance(node["brackets"], list):
        for index, bracket in enumerate(node["brackets"]):
            if not isinstance(bracket, dict):
                continue
            for name in _BRACKET_FIELDS:
                raw = bracket.get(name)
                field_uprated = uprated
                # A field may wrap its dates in ``values:`` with its own
                # metadata (for example an uprated EITC maximum amount).
                if isinstance(raw, dict) and "values" in raw:
                    field_meta = raw.get("metadata")
                    if isinstance(field_meta, dict) and field_meta.get("uprating"):
                        field_uprated = True
                    raw = raw["values"]
                values = _dated_values(raw)
                if values:
                    bracket_unit = _normalize_unit(metadata.get(f"{name}_unit"))
                    yield ParameterLeaf(
                        f"{path}[{index}].{name}",
                        bracket_unit or (unit if name != "rate" else "/1"),
                        values,
                        field_uprated,
                    )
        return
    values = _dated_values(node)
    if values is not None:
        if values:
            yield ParameterLeaf(path, unit, values, uprated)
        return
    for key, child in node.items():
        if not isinstance(key, (str, int)) or str(key) in _NON_LEAF_KEYS:
            continue
        yield from _leaves_from_node(child, f"{path}.{key}", unit, uprated)


def load_parameter_index(parameters_dir: Path) -> ParameterIndex:
    """Read every ``gov/**.yaml`` leaf of a PolicyEngine-US parameters tree."""

    root = Path(parameters_dir)
    gov = root / "gov"
    if not gov.is_dir():
        raise OracleClassificationError(
            f"Not a PolicyEngine-US parameters directory (no gov/): {root}"
        )
    digest = hashlib.sha256()
    leaves: list[ParameterLeaf] = []
    nodes: set[str] = set()
    files = sorted(
        path for path in gov.rglob("*.yaml") if path.is_file() and not path.is_symlink()
    )
    for file in files:
        raw = file.read_bytes()
        relative = file.relative_to(root).as_posix()
        digest.update(relative.encode() + b"\0" + hashlib.sha256(raw).digest())
        if file.name == "index.yaml":
            continue
        try:
            payload = yaml.load(raw, Loader=_TextDateLoader)
        except yaml.YAMLError as exc:
            raise OracleClassificationError(
                f"Unreadable PolicyEngine YAML: {relative}"
            ) from exc
        dotted = relative[: -len(".yaml")].replace("/", ".")
        leaves.extend(_leaves_from_node(payload, dotted, None, False))
        parts = dotted.split(".")
        nodes.update(".".join(parts[:end]) for end in range(1, len(parts)))
        _node_paths(payload, dotted, nodes)
    by_value: dict[float, list[ParameterLeaf]] = {}
    for leaf in leaves:
        for value in {value for _date, value in leaf.values}:
            by_value.setdefault(value, []).append(leaf)
    variables = _load_variable_names(root.parent / "variables")
    return ParameterIndex(
        leaves=tuple(leaves),
        content_sha256=digest.hexdigest(),
        file_count=len(files),
        by_value={key: tuple(value) for key, value in by_value.items()},
        node_paths=frozenset(nodes),
        variable_names=variables[0] if variables else None,
        variables_sha256=variables[1] if variables else None,
    )


# --------------------------------------------------------------------------
# RuleSpec outputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModuleOutput:
    """One executable output of a RuleSpec module."""

    legal_id: str
    module: str
    rule_name: str
    kind: str
    dtype: str | None
    unit: str | None
    rule: Mapping[str, Any]

    @property
    def jurisdiction(self) -> str:
        return self.legal_id.split(":", 1)[0]


def legal_id_prefix_for_module(module: str) -> tuple[str, str]:
    """Return (jurisdiction prefix, legal-ID path) for a checkout-relative module.

    ``us-dc/statutes/4/4-261/04.yaml`` -> (``us-dc``, ``statutes/4/4-261/04``).
    The same derivation as the axiom-oracles coverage report.
    """

    pure = PurePosixPath(module.strip())
    if pure.is_absolute() or ".." in pure.parts or len(pure.parts) < 2:
        raise OracleClassificationError(
            f"Module must be a checkout-relative path under a jurisdiction: {module}"
        )
    if pure.suffix not in {".yaml", ".yml"} or pure.name.endswith(".test.yaml"):
        raise OracleClassificationError(f"Not a RuleSpec module path: {module}")
    jurisdiction = pure.parts[0]
    if not re.fullmatch(r"[a-z]{2}(-[a-z0-9]+)*", jurisdiction):
        raise OracleClassificationError(
            f"First path part is not a jurisdiction directory: {module}"
        )
    return jurisdiction, PurePosixPath(*pure.parts[1:]).with_suffix("").as_posix()


def module_for_legal_id(legal_id: str) -> str:
    """Return the checkout-relative module path of a legal ID (``.yaml``)."""

    prefix, sep, rest = legal_id.partition(":")
    path, hash_sep, _name = rest.partition("#")
    if not sep or not hash_sep or not prefix or not path:
        raise OracleClassificationError(f"Malformed legal ID: {legal_id}")
    return f"{prefix}/{path}.yaml"


def normalized_kind(kind: Any) -> str | None:
    """A rule ``kind`` compared the way the encoder's readers compare it.

    The validator pipeline and the CLI read ``str(rule.get("kind") or "")
    .strip().lower()``; a non-string kind is ``None`` here (reported, never
    coerced).
    """

    if not isinstance(kind, str):
        return None
    return kind.strip().lower()


def module_outputs(
    module: str, payload: Any, skipped: list[dict[str, Any]] | None = None
) -> list[ModuleOutput]:
    """Return the executable outputs of one parsed RuleSpec module.

    A rule that is not a mapping, has a ``kind`` that is not a string or not
    in ``KNOWN_RULE_KINDS``, or is executable but has a missing, non-string
    or blank ``name`` is appended to ``skipped`` (module, index, reason), so
    no rule leaves the report without a trace.
    """

    prefix, path = legal_id_prefix_for_module(module)

    def skip(index: int | None, reason: str, rule: Any = None) -> None:
        if skipped is None:
            return
        name = rule.get("name") if isinstance(rule, dict) else None
        skipped.append(
            {
                "module": module,
                "index": index,
                "name": name if isinstance(name, str) else repr(name),
                "reason": reason,
            }
        )

    if not isinstance(payload, dict):
        if payload is not None:
            skip(None, "module root is not a mapping")
        return []
    rules = payload.get("rules")
    if rules is None:
        return []
    if not isinstance(rules, list):
        skip(None, "rules is not a list")
        return []
    outputs: list[ModuleOutput] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            skip(index, "rule is not a mapping")
            continue
        kind = normalized_kind(rule.get("kind"))
        if kind is None:
            skip(index, f"kind is not a string: {rule.get('kind')!r}", rule)
            continue
        if kind not in KNOWN_RULE_KINDS:
            skip(index, f"unknown kind {kind!r}", rule)
            continue
        if kind not in EXECUTABLE_RULE_KINDS:
            continue
        raw_name = rule.get("name")
        if not isinstance(raw_name, str):
            skip(index, f"name is not a string: {raw_name!r}", rule)
            continue
        name = raw_name.strip()
        if not name:
            skip(index, "name is blank", rule)
            continue
        dtype = rule.get("dtype")
        unit = rule.get("unit")
        outputs.append(
            ModuleOutput(
                legal_id=f"{prefix}:{path}#{name}",
                module=module,
                rule_name=name,
                kind=kind,
                dtype=str(dtype) if dtype is not None else None,
                unit=str(unit) if unit is not None else None,
                rule=rule,
            )
        )
    return outputs


def constant_versions(rule: Mapping[str, Any]) -> tuple[tuple[str, float], ...] | None:
    """Return (effective_from, value) for a parameter whose versions are literals.

    ``None`` when any version is missing a date or is not a plain numeric
    literal (an expression, a table, a boolean), so it is not a constant.
    """

    versions = rule.get("versions")
    if not isinstance(versions, list) or not versions:
        return None
    pairs: list[tuple[str, float]] = []
    for version in versions:
        if not isinstance(version, dict):
            return None
        date = _iso_date(version.get("effective_from"))
        formula = version.get("formula")
        if date is None or isinstance(formula, bool):
            return None
        if isinstance(formula, (int, float)):
            number = _number(formula)
        elif isinstance(formula, str) and _NUMERIC_LITERAL.fullmatch(formula.strip()):
            number = float(formula.strip().replace("_", ""))
        else:
            return None
        if number is None:
            return None
        pairs.append((date, number))
    return tuple(sorted(pairs))


def output_unit_class(output: ModuleOutput) -> tuple[str | None, float]:
    """Return (unit class, scale to the PolicyEngine unit) or (None, 1)."""

    dtype = (output.dtype or "").strip()
    unit = (output.unit or "").strip().lower()
    if dtype == "Money" or unit in UNIT_CLASSES["money"]:
        return "money", 1.0
    if unit == "percent":
        return "rate", 0.01
    if dtype == "Rate" or unit in {"/1", "rate"}:
        return "rate", 1.0
    if dtype in {"Integer", "Count", "Number", "Decimal"} and unit:
        for name, units in UNIT_CLASSES.items():
            if name.startswith("count:") and unit in units:
                return name, 1.0
    return None, 1.0


# Federal scope: the PolicyEngine subtree that models the program a federal
# citation root governs. A federal output whose legal-ID path matches no row
# gets no parameter proposal (it has no positive scope). Longest row first.
FEDERAL_PARAMETER_SCOPES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("statutes/26/", ("gov.irs.",)),
    ("regulations/26-cfr/", ("gov.irs.",)),
    ("policies/irs/", ("gov.irs.",)),
    ("statutes/7/20", ("gov.usda.snap.",)),
    ("regulations/7-cfr/27", ("gov.usda.snap.",)),
    ("policies/usda/fns/snap", ("gov.usda.snap.",)),
    ("regulations/7-cfr/246", ("gov.usda.wic.",)),
    ("statutes/42/138", ("gov.ssa.ssi.",)),
    ("regulations/20-cfr/416/", ("gov.ssa.ssi.",)),
    ("policies/ssa/poms/si/", ("gov.ssa.ssi.",)),
    ("statutes/42/1396", ("gov.hhs.medicaid.",)),
    ("regulations/42-cfr/435/", ("gov.hhs.medicaid.",)),
    ("statutes/42/60", ("gov.hhs.tanf.",)),
    ("regulations/45-cfr/26", ("gov.hhs.tanf.",)),
)


def parameter_scope(legal_id: str) -> tuple[str, ...]:
    """Return the PolicyEngine path prefixes an output may be compared with.

    ``us:`` outputs: the subtree of the first matching
    ``FEDERAL_PARAMETER_SCOPES`` row, or nothing. ``us-xx:`` outputs:
    ``gov.states.xx``, ``gov.local.xx`` and ``gov.territories.xx``.
    ``gov.contrib`` (reform proposals) is never in scope.
    """

    jurisdiction, _sep, rest = legal_id.partition(":")
    if jurisdiction == "us":
        path = rest.partition("#")[0]
        for root, subtrees in FEDERAL_PARAMETER_SCOPES:
            if path.startswith(root):
                return subtrees
        return ()
    match = _STATE_PREFIX.fullmatch(jurisdiction)
    if match is None:
        return ()
    state = match.group(1)
    return tuple(
        f"{root}{state}." for root in ("gov.states.", "gov.local.", "gov.territories.")
    )


def _leaf_in_scope(leaf_path: str, scope: tuple[str, ...]) -> bool:
    # No scope names gov.contrib, so reform proposals are never compared.
    return bool(scope) and leaf_path.startswith(scope)


def _leaf_unit_class(leaf: ParameterLeaf) -> str | None:
    for name, units in UNIT_CLASSES.items():
        if leaf.unit in units:
            return name
    return None


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


@dataclass(frozen=True)
class ParameterMatch:
    """The result of comparing one constant parameter with the PE tree."""

    exact: tuple[ParameterLeaf, ...]
    in_effect_only: int
    value_any_date: int
    unit_class: str | None


def match_parameter(
    output: ModuleOutput, index: ParameterIndex
) -> ParameterMatch | None:
    """Compare a constant parameter output with every in-scope leaf.

    ``None`` when the output is not a constant parameter with a known unit
    class. ``exact`` holds the leaves with an entry on every version's exact
    date and an equal value; ``in_effect_only`` counts further leaves whose
    value in effect on every version date is equal although some date has no
    entry; ``value_any_date`` counts leaves holding the first version's value
    at any date.
    """

    if output.kind != "parameter":
        return None
    versions = constant_versions(output.rule)
    unit_class, scale = output_unit_class(output)
    if versions is None or unit_class is None:
        return None
    scope = parameter_scope(output.legal_id)
    scaled = tuple((date, value * scale) for date, value in versions)
    first_value = scaled[0][1]
    candidates: dict[str, ParameterLeaf] = {}
    for value, leaves in index.by_value.items():
        if not _close(value, first_value):
            continue
        for leaf in leaves:
            if _leaf_unit_class(leaf) == unit_class and _leaf_in_scope(
                leaf.path, scope
            ):
                candidates[leaf.path] = leaf
    exact: list[ParameterLeaf] = []
    in_effect = 0
    for leaf in candidates.values():
        entries = dict(leaf.values)
        if all(
            date in entries and _close(entries[date], value) for date, value in scaled
        ):
            exact.append(leaf)
        elif all(
            (current := leaf.value_on(date)) is not None and _close(current, value)
            for date, value in scaled
        ):
            in_effect += 1
    exact.sort(key=lambda leaf: leaf.path)
    return ParameterMatch(
        exact=tuple(exact),
        in_effect_only=in_effect,
        value_any_date=len(candidates),
        unit_class=unit_class,
    )


def encoded_until(rule: Mapping[str, Any]) -> str | None:
    """Return the last day the rule's latest version covers, ``None`` if open.

    The latest version (by ``effective_from``) ends at its ``effective_to``
    when it states one. A rule that ends on 2026-12-31 says nothing about
    2027, so a counterpart change after that day is not a skew.
    """

    versions = rule.get("versions")
    if not isinstance(versions, list):
        return None
    dated = [
        (date, version)
        for version in versions
        if isinstance(version, dict)
        and (date := _iso_date(version.get("effective_from"))) is not None
    ]
    if not dated:
        return None
    _date, last = max(dated, key=lambda pair: pair[0])
    return _iso_date(last.get("effective_to"))


def indexing_skew(output: ModuleOutput, leaf: ParameterLeaf) -> dict[str, Any]:
    """Flags a person needs to judge a proposal: later PE changes, uprating.

    Only PolicyEngine changes after the last encoded ``effective_from`` and
    on or before the last version's ``effective_to`` (when stated) count:
    outside the encoded period there is nothing to disagree with.
    """

    versions = constant_versions(output.rule) or ()
    last_date = versions[-1][0] if versions else ""
    until = encoded_until(output.rule)
    last_value = leaf.value_on(last_date) if last_date else None
    later = [
        (date, value)
        for date, value in leaf.values
        if date > last_date
        and (until is None or date <= until)
        and last_value is not None
        and not _close(value, last_value)
    ]
    return {
        "pe_changes_after_last_version": bool(later),
        "pe_first_later_change": list(later[0]) if later else None,
        "pe_uprated": leaf.uprated,
        "encoded_until": until,
    }


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OutputClass:
    legal_id: str
    module: str
    rule_name: str
    kind: str
    dtype: str | None
    oracle_class: str
    target: str | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def group(self) -> str:
        if self.oracle_class.startswith("comparable:"):
            return "comparable"
        return self.oracle_class

    @property
    def decided(self) -> bool:
        return is_decision(self.oracle_class, self.detail)

    def as_dict(self) -> dict[str, Any]:
        return {
            "legal_id": self.legal_id,
            "module": self.module,
            "rule_name": self.rule_name,
            "kind": self.kind,
            "dtype": self.dtype,
            "class": self.oracle_class,
            "decided": self.decided,
            "target": self.target,
            "detail": dict(self.detail),
        }


def is_decision(oracle_class: str, detail: Mapping[str, Any]) -> bool:
    """True only for an exact, non-synthetic registry entry (``DECISION_RULE``)."""

    if detail.get("match") != "exact":
        return False
    return oracle_class == "not_comparable:registry_declared" or (
        oracle_class.startswith("comparable:")
    )


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

REGISTRY_PACKAGE_DIR = "axiom_oracles/bridges/mappings"
_COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class RegistryBinding:
    """The one registry object every step uses, and where it came from."""

    registry: Any
    source: str
    revision: str | None = None
    files_sha256: str | None = None
    files: tuple[str, ...] = ()

    def entry_counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for mapping in self.registry.mappings_by_legal_id.values():
            row = counts.setdefault(str(mapping.country), {"exact": 0, "prefix": 0})
            row["exact"] += 1
        for mapping in self.registry.prefix_mappings:
            row = counts.setdefault(str(mapping.country), {"exact": 0, "prefix": 0})
            row["prefix"] += 1
        return dict(sorted(counts.items()))

    def content_sha256(self) -> str:
        """sha256 of the resolved entries (exact by legal ID, then prefixes)."""

        rows = [
            ["exact", _mapping_row(mapping)]
            for _legal_id, mapping in sorted(self.registry.mappings_by_legal_id.items())
        ] + [
            ["prefix", _mapping_row(mapping)]
            for mapping in self.registry.prefix_mappings
        ]
        text = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(text.encode()).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        counts = self.entry_counts()
        return {
            "source": self.source,
            "revision": self.revision,
            "files": list(self.files),
            "files_sha256": self.files_sha256,
            "content_sha256": self.content_sha256(),
            "exact_entries": sum(row["exact"] for row in counts.values()),
            "prefix_entries": sum(row["prefix"] for row in counts.values()),
            "entries_by_country": counts,
        }


def _mapping_row(mapping: Any) -> Any:
    if dataclasses.is_dataclass(mapping) and not isinstance(mapping, type):
        return dataclasses.asdict(mapping)
    return repr(mapping)


def bind_registry(registry: Any, source: str = "injected") -> RegistryBinding:
    """Wrap a registry object built elsewhere (tests, a caller's own read)."""

    if isinstance(registry, RegistryBinding):
        return registry
    return RegistryBinding(registry=registry, source=source)


class _RegistryLoader(_BASE_LOADER):
    """The axiom-oracles registry loader's scalars, refusing duplicate keys."""


_RegistryLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _installed_oracles_revision() -> str | None:
    import importlib.metadata

    try:
        direct = importlib.metadata.distribution("axiom-oracles").read_text(
            "direct_url.json"
        )
        commit = (json.loads(direct or "{}").get("vcs_info") or {}).get("commit_id")
    except (importlib.metadata.PackageNotFoundError, json.JSONDecodeError):
        return None
    return commit if isinstance(commit, str) and _COMMIT.fullmatch(commit) else None


def registry_from_files(files: Mapping[str, bytes]) -> Any:
    """Build the registry from mapping files the way axiom-oracles loads it.

    The same construction as ``load_policyengine_registry`` (files in name
    order, exact mappings by legal ID, prefixes longest first, ``validate``),
    but over bytes the caller has hashed, refusing duplicate keys and any
    payload that is not a mapping.
    """

    from axiom_oracles.bridges.registry import (
        PolicyEngineOracleRegistry,
        _mapping_from_payload,
    )

    mappings: dict[str, Any] = {}
    prefixes: list[Any] = []
    for name in sorted(files):
        try:
            payload = yaml.load(files[name].decode("utf-8"), Loader=_RegistryLoader)
        except (yaml.YAMLError, UnicodeDecodeError, RecursionError) as exc:
            raise OracleClassificationError(
                f"Undecodable registry file {name} ({_short_reason(exc)})"
            ) from exc
        payload = payload or {}
        if not isinstance(payload, dict):
            raise OracleClassificationError(f"Registry file {name} is not a mapping")
        raw_mappings = payload.get("mappings", [])
        raw_prefixes = payload.get("prefixes", [])
        if not isinstance(raw_mappings, list) or not isinstance(raw_prefixes, list):
            raise OracleClassificationError(
                f"Registry file {name}: mappings and prefixes must be lists"
            )
        try:
            for raw in raw_mappings:
                if not isinstance(raw, dict):
                    raise ValueError("a mapping is not an object")
                mapping = _mapping_from_payload(raw)
                if mapping.legal_id in mappings:
                    raise ValueError(f"duplicate legal_id {mapping.legal_id}")
                mappings[mapping.legal_id] = mapping
            for raw in raw_prefixes:
                if not isinstance(raw, dict):
                    raise ValueError("a prefix is not an object")
                prefixes.append(_mapping_from_payload({**raw, "match_type": "prefix"}))
        except (ValueError, TypeError) as exc:
            raise OracleClassificationError(
                f"Undecodable registry file {name} ({exc})"
            ) from exc
    registry = PolicyEngineOracleRegistry(
        mappings,
        tuple(
            sorted(prefixes, key=lambda mapping: len(mapping.legal_id), reverse=True)
        ),
    )
    issues = registry.validate()
    if issues:
        raise OracleClassificationError("Invalid registry: " + "; ".join(issues[:5]))
    return registry


def load_registry_binding(
    mapping_dir: Path | None = None, *, root: Path | None = None
) -> RegistryBinding:
    """Read the registry once and record its identity.

    Without ``mapping_dir`` the installed axiom-oracles package's
    ``bridges/mappings`` directory is read. A ``mapping_dir`` is named relative
    to ``root`` when it lies inside it, else by its last path part only, so no
    machine-local path enters the report.
    """

    if mapping_dir is None:
        import axiom_oracles.bridges.registry as registry_module

        directory = Path(registry_module.__file__).with_name("mappings")
        source = f"package:{REGISTRY_PACKAGE_DIR}"
        revision = _installed_oracles_revision()
    else:
        directory = Path(mapping_dir).expanduser()
        revision = None
        source = f"external:{directory.name}"
        if root is not None:
            try:
                relative = directory.resolve().relative_to(Path(root).resolve())
                source = f"checkout:{relative.as_posix()}"
            except ValueError:
                pass
    if not directory.is_dir():
        raise OracleClassificationError(f"Registry directory missing: {source}")
    paths = sorted(
        path
        for path in directory.glob("*.yaml")
        if path.is_file() and not path.is_symlink()
    )
    files = {path.name: path.read_bytes() for path in paths}
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    return RegistryBinding(
        registry=registry_from_files(files),
        source=source,
        revision=revision,
        files_sha256=digest.hexdigest(),
        files=tuple(sorted(files)),
    )


def require_registry_for(binding: RegistryBinding, countries: Iterable[str]) -> None:
    """Refuse when the registry has no exact entry for a country to classify."""

    counts = binding.entry_counts()
    for country in sorted(set(countries)):
        if counts.get(country, {}).get("exact", 0) == 0:
            raise OracleClassificationError(
                f"Registry {binding.source} has no mappings for country "
                f"'{country}' (missing or empty {country}.yaml); refusing to "
                "classify, since every output would read as unclassified"
            )


def prefix_covers(prefix: str, legal_id: str) -> bool:
    """True when a registry prefix covers ``legal_id`` at a path boundary.

    A prefix that ends in ``/``, ``#`` or ``:``, or contains ``#`` (a rule-name
    prefix such as ``...#savers_credit_``), covers every legal ID that starts
    with it. Any other prefix (``us:statutes/42/426``) covers only legal IDs
    whose next character is ``/`` or ``#``, never ``us:statutes/42/4260``.
    """

    if not prefix or not legal_id.startswith(prefix):
        return False
    if prefix.endswith(("/", "#", ":")) or "#" in prefix:
        return True
    rest = legal_id[len(prefix) :]
    return rest == "" or rest[0] in "/#"


def prefix_scope(prefix: str) -> str:
    """The ``PREFIX_SCOPES`` entry naming what a registry prefix covers."""

    path = prefix.partition(":")[2]
    if not path:
        return "jurisdiction"
    if path.endswith("#"):
        return "module"
    if "#" in path:
        return "rule_name"
    if path.endswith("/"):
        return "directory"
    return "path_stem"


def lookup_mapping(
    registry: Any, legal_id: str, country: str
) -> tuple[Any, str] | tuple[None, None]:
    """Return (mapping, match) with match ``exact``, ``synthetic`` or ``prefix``.

    Exact entries and synthetic mappings come from the registry itself; the
    prefix step is done here so that it respects a path boundary. A prefix
    entry that is exactly the output's legal ID names that one output, so it
    is an exact match.
    """

    exact = registry.mappings_by_legal_id.get(legal_id)
    if exact is not None and exact.country == country:
        return exact, "exact"
    found = registry.mapping_for_legal_id(legal_id, country=country)
    if found is not None and found.match_type != "prefix":
        return found, "synthetic"
    for mapping in registry.prefix_mappings:
        if mapping.country == country and prefix_covers(mapping.legal_id, legal_id):
            return mapping, "exact" if mapping.legal_id == legal_id else "prefix"
    return None, None


def heuristic_hint(output: ModuleOutput) -> str | None:
    """A name/shape hint for a person (never a class): see ``HINTS``."""

    from axiom_oracles.bridges.coverage import _is_interval_bound_helper_rule

    if _is_interval_bound_helper_rule(output.rule_name, dict(output.rule)):
        return "interval_bound_helper"
    if (output.dtype or "").strip() == "Date":
        return "date_valued"
    return None


def _adapter_proposal(
    output: ModuleOutput, rule_index: Mapping[str, Any], registry: Any
) -> str | None:
    """Return the PE variable when the existing classifier would map by name."""

    from axiom_encode.oracles.policyengine.classifier import _classify_one

    if output.rule_name not in rule_index:
        return None
    result = _classify_one(
        rule_name=output.rule_name,
        legal_id=output.legal_id,
        dtype=output.dtype,
        source_text=None,
        rule_index=dict(rule_index),
        registry=registry,
    )
    if result.mapping_type != "direct_variable":
        return None
    return result.policyengine_variable


def _mapping_target(mapping: Any) -> str | None:
    return (
        mapping.policyengine_variable
        or mapping.policyengine_parameter
        or mapping.expression
    )


def registry_evidence(mapping: Any) -> dict[str, Any]:
    """The registry fields a report reader needs to judge a registry-backed class."""

    named = {
        key: value
        for key, value in (
            ("variable", mapping.policyengine_variable),
            ("parameter", mapping.policyengine_parameter),
            ("expression", mapping.expression),
        )
        if value
    }
    return {
        "entry_id": mapping.legal_id,
        "mapping_type": mapping.mapping_type,
        "named_target": named or None,
        "candidate_priority": mapping.candidate_priority,
        "program": mapping.program,
        "rationale": mapping.rationale,
    }


def known_difference_signals(mapping: Any) -> list[str]:
    """Why an exact ``not_comparable`` entry records a difference, not an absence.

    Structured fields first: a named PolicyEngine parameter or variable
    (``pe_target``) and a ``candidate_priority``. Then, as a secondary signal,
    ``KNOWN_DIFFERENCE_WORDS`` in the rationale outside backticks
    (``rationale:<word>``). An empty list means a plain "no counterpart".
    """

    signals: list[str] = []
    if mapping.policyengine_parameter or mapping.policyengine_variable:
        signals.append("pe_target")
    if mapping.candidate_priority:
        signals.append(f"candidate_priority:{mapping.candidate_priority}")
    text = _BACKTICK_SPAN.sub(" ", str(mapping.rationale or ""))
    words = sorted({match.lower() for match in _KNOWN_DIFFERENCE_RE.findall(text)})
    signals.extend(f"rationale:{word}" for word in words)
    return signals


def target_problem(
    output: ModuleOutput, mapping: Any, parameter_index: ParameterIndex | None
) -> tuple[str | None, list[str]]:
    """Check a comparable mapping's target against the bound PolicyEngine tree.

    Returns (problem, checks). Checked: a ``comparison`` recorded in the
    registry against the output dtype (the adapter classifier's dtype
    guard); with a parameter tree, that a named parameter path exists and,
    for ``parameter_value`` without a ``result_multiplier``, that its leaves'
    unit class agrees with the output's; with a PolicyEngine source checkout
    (sibling ``variables`` directory), that a named variable class exists.
    Not checked: expressions, variable value types and entities, and
    parameter keys chosen at run time.
    """

    from axiom_encode.oracles.policyengine.classifier import (
        _DECISION_DTYPES,
        _MONEY_DTYPES,
        _RATE_DTYPES,
    )

    checks: list[str] = []
    dtype = (output.dtype or "").strip()
    comparison = (mapping.comparison or "").strip().lower()
    allowed = {
        "money": _MONEY_DTYPES,
        "decision": _DECISION_DTYPES,
        "boolean": _DECISION_DTYPES,
        "rate": _RATE_DTYPES,
    }.get(comparison)
    if dtype and allowed is not None:
        checks.append("comparison_dtype")
        if dtype not in allowed:
            return f"comparison {comparison!r} does not fit dtype {dtype!r}", checks
    if parameter_index is None:
        return None, checks
    parameter = mapping.policyengine_parameter
    if parameter:
        checks.append("parameter_exists")
        if parameter not in parameter_index.node_paths:
            return f"parameter {parameter} not in the PolicyEngine tree", checks
        out_class, _scale = output_unit_class(output)
        if (
            mapping.mapping_type == "parameter_value"
            and mapping.result_multiplier is None
            and out_class is not None
        ):
            leaf_classes = {
                _leaf_unit_class(leaf)
                for leaf in parameter_index.leaves
                if leaf.path == parameter
                or leaf.path.startswith((f"{parameter}.", f"{parameter}["))
            } - {None}
            checks.append("parameter_unit")
            if leaf_classes and out_class not in leaf_classes:
                return (
                    f"unit class {out_class} does not fit parameter {parameter} "
                    f"({', '.join(sorted(leaf_classes))})",
                    checks,
                )
    variable = mapping.policyengine_variable
    if variable and parameter_index.variable_names is not None:
        checks.append("variable_exists")
        if variable not in parameter_index.variable_names:
            return f"variable {variable} not in the PolicyEngine variables", checks
    return None, checks


def classify_output(
    output: ModuleOutput,
    *,
    registry: Any,
    rule_index: Mapping[str, Any],
    parameter_index: ParameterIndex | None,
) -> OutputClass:
    """Assign the one oracle class of ``output`` (see the module docstring)."""

    if isinstance(registry, RegistryBinding):
        registry = registry.registry
    base = {
        "legal_id": output.legal_id,
        "module": output.module,
        "rule_name": output.rule_name,
        "kind": output.kind,
        "dtype": output.dtype,
    }
    country = output.jurisdiction.split("-", 1)[0]
    mapping, match = lookup_mapping(registry, output.legal_id, country)
    if mapping is not None and match in {"exact", "synthetic"}:
        exact_detail: dict[str, Any] = {"match": match, **registry_evidence(mapping)}
        if mapping.match_type == "prefix":
            exact_detail["entry"] = "prefix"
        if mapping.mapping_type == "not_comparable":
            if match == "synthetic":
                oracle_class = "not_comparable:synthetic_mapping"
            else:
                signals = known_difference_signals(mapping)
                if signals:
                    exact_detail["known_difference_signals"] = signals
                oracle_class = (
                    "not_comparable:known_difference"
                    if signals
                    else "not_comparable:registry_declared"
                )
            return OutputClass(**base, oracle_class=oracle_class, detail=exact_detail)
        if not mapping.comparable:
            return OutputClass(
                **base,
                oracle_class="registry_problem",
                detail={
                    **exact_detail,
                    "problem": (
                        f"mapping_type {mapping.mapping_type} names no "
                        "PolicyEngine target"
                    ),
                },
            )
        problem, checks = target_problem(output, mapping, parameter_index)
        exact_detail["target_checks"] = checks
        if problem is not None:
            return OutputClass(
                **base,
                oracle_class="registry_problem",
                target=_mapping_target(mapping),
                detail={**exact_detail, "problem": problem},
            )
        return OutputClass(
            **base,
            oracle_class=f"comparable:{mapping.mapping_type}",
            target=_mapping_target(mapping),
            detail=exact_detail,
        )

    hint = heuristic_hint(output)
    detail: dict[str, Any] = {"hint": hint} if hint else {}
    if parameter_index is not None:
        found = match_parameter(output, parameter_index)
        if found is not None:
            detail.update(
                {
                    "unit_class": found.unit_class,
                    "exact_leaf_matches": len(found.exact),
                    "in_effect_only_matches": found.in_effect_only,
                    "value_any_date_matches": found.value_any_date,
                }
            )
            if len(found.exact) == 1 and found.in_effect_only == 0:
                leaf = found.exact[0]
                return OutputClass(
                    **base,
                    oracle_class="proposed:parameter_value",
                    target=leaf.path,
                    detail={
                        **detail,
                        "versions": [
                            list(pair) for pair in constant_versions(output.rule) or ()
                        ],
                        "pe_unit": leaf.unit,
                        **indexing_skew(output, leaf),
                    },
                )
            if len(found.exact) > 1:
                detail["ambiguous_leaves"] = [leaf.path for leaf in found.exact[:5]]

    variable = _adapter_proposal(output, rule_index, registry)
    if variable is not None:
        return OutputClass(
            **base,
            oracle_class="proposed:direct_variable",
            target=variable,
            detail={**detail, "match": "adapter_rule_name"},
        )

    if mapping is not None and match == "prefix":
        scope = prefix_scope(mapping.legal_id)
        prefix_detail = {
            **detail,
            **registry_evidence(mapping),
            "match": "prefix",
            "prefix": mapping.legal_id,
            "prefix_scope": scope,
            "prefix_depth": len(
                [part for part in mapping.legal_id.partition(":")[2].split("/") if part]
            ),
        }
        if mapping.comparable:
            return OutputClass(
                **base,
                oracle_class=f"comparable:{mapping.mapping_type}",
                target=_mapping_target(mapping),
                detail=prefix_detail,
            )
        return OutputClass(
            **base,
            oracle_class=(
                "not_comparable:jurisdiction_blanket_prefix"
                if scope == "jurisdiction"
                else "not_comparable:blanket_prefix"
            ),
            detail=prefix_detail,
        )
    return OutputClass(**base, oracle_class="unclassified", detail=detail)


CLASSIFIER_CODE_MODULES = (
    "axiom_encode.oracle_classification",
    "axiom_encode.oracles.policyengine.classifier",
    "axiom_oracles.bridges.registry",
    "axiom_oracles.bridges.coverage",
    "axiom_oracles.bridges.adapters",
)


def classifier_code_digest() -> dict[str, Any]:
    """sha256 of the code that produced a report (this module and its helpers).

    Files are named by their package-relative path, so no machine-local path
    enters the report. ``sha256`` covers the sorted (name, file sha256) list.
    """

    import importlib

    files: dict[str, str] = {}
    for name in CLASSIFIER_CODE_MODULES:
        module = importlib.import_module(name)
        source = Path(str(module.__file__))
        relative = name.replace(".", "/") + source.suffix
        files[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    digest = hashlib.sha256(
        json.dumps(sorted(files.items()), separators=(",", ":")).encode()
    ).hexdigest()
    return {"sha256": digest, "files": dict(sorted(files.items()))}


def _default_rule_index() -> dict[str, Any]:
    from axiom_oracles.bridges.adapters import (
        PE_US_PROGRAM_VAR_ADAPTERS,
        PE_US_VAR_ADAPTERS,
    )

    from axiom_encode.oracles.policyengine.classifier import _build_rule_name_index

    adapters = list(PE_US_VAR_ADAPTERS)
    for program_adapters in PE_US_PROGRAM_VAR_ADAPTERS.values():
        adapters.extend(program_adapters)
    return _build_rule_name_index(adapters)


def classify_modules(
    modules: Mapping[str, bytes],
    *,
    registry: Any = None,
    rule_index: Mapping[str, Any] | None = None,
    parameter_index: ParameterIndex | None = None,
    pending_legal_ids: frozenset[str] | None = None,
    only_legal_ids: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Classify the executable outputs of ``modules`` (path -> YAML bytes).

    Pure over its inputs. ``registry`` is a ``RegistryBinding`` or a registry
    object (bound as ``injected``); without it the installed package's
    mapping files are read once. The one registry object is used by every
    step. ``pending_legal_ids`` marks outputs declared in
    ``oracle-coverage-pending.yaml``; ``only_legal_ids`` keeps only those
    outputs (a sample of pending entries).
    """

    binding = (
        bind_registry(registry) if registry is not None else load_registry_binding()
    )
    rule_index = rule_index if rule_index is not None else _default_rule_index()
    per_module: list[tuple[str, list[ModuleOutput]]] = []
    refused: list[dict[str, str]] = []
    skipped: list[dict[str, Any]] = []
    for module in sorted(modules):
        try:
            payload = load_rulespec_yaml(modules[module], module)
            module_skipped: list[dict[str, Any]] = []
            outputs = module_outputs(module, payload, module_skipped)
        except OracleClassificationError as exc:
            refused.append({"module": module, "reason": str(exc)})
            continue
        skipped.extend(module_skipped)
        if only_legal_ids is not None:
            outputs = [out for out in outputs if out.legal_id in only_legal_ids]
        per_module.append((module, outputs))
    require_registry_for(
        binding,
        (
            output.jurisdiction.split("-", 1)[0]
            for _module, outputs in per_module
            for output in outputs
        ),
    )
    rows: list[OutputClass] = []
    module_rows: list[dict[str, Any]] = []
    for module, outputs in per_module:
        classes = [
            classify_output(
                output,
                registry=binding.registry,
                rule_index=rule_index,
                parameter_index=parameter_index,
            )
            for output in outputs
        ]
        rows.extend(classes)
        module_rows.append(
            {
                "module": module,
                "outputs": len(classes),
                "undecided": sum(not row.decided for row in classes),
                "classes": _ordered(Counter(row.group for row in classes)),
            }
        )
    counts = Counter(row.group for row in rows)
    hints = Counter(
        row.detail["hint"] for row in rows if not row.decided and row.detail.get("hint")
    )
    items = []
    for row in rows:
        item = row.as_dict()
        if pending_legal_ids is not None:
            item["pending"] = row.legal_id in pending_legal_ids
        items.append(item)
    missing = []
    if only_legal_ids is not None:
        found = {row.legal_id for row in rows}
        missing = sorted(only_legal_ids - found)
    decided = sum(row.decided for row in rows)
    known = [
        row for row in rows if row.oracle_class == "not_comparable:known_difference"
    ]
    return {
        "schema": SCHEMA,
        "report_only": True,
        "comparison_executed": False,
        "registry": binding.as_dict(),
        "classifier_code": classifier_code_digest(),
        "parameter_tree": (
            {
                "content_sha256": parameter_index.content_sha256,
                "file_count": parameter_index.file_count,
                "leaf_count": len(parameter_index.leaves),
            }
            if parameter_index is not None
            else None
        ),
        "decision_rule": DECISION_RULE,
        "undecided_classes": list(UNDECIDED_CLASSES),
        "module_count": len(module_rows),
        "output_count": len(rows),
        "decided_count": decided,
        "undecided_count": len(rows) - decided,
        "classes": _ordered(counts),
        "known_differences": {
            "by_program": _top(
                Counter(str(row.detail.get("program") or "unknown") for row in known)
            ),
            "by_jurisdiction": _top(
                Counter(row.legal_id.split(":", 1)[0] for row in known)
            ),
            "by_signal": _top(
                Counter(
                    signal.split(":", 1)[0]
                    if signal.startswith("rationale:")
                    else signal
                    for row in known
                    for signal in row.detail.get("known_difference_signals", ())
                )
            ),
        },
        "refused_modules": refused,
        "skipped_rules": skipped,
        "undecided_hints": {name: int(hints.get(name, 0)) for name in HINTS},
        "legal_ids_not_found": missing,
        "modules": module_rows,
        "items": items,
    }


def _top(counts: Counter[str]) -> dict[str, int]:
    return {
        name: int(count)
        for name, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    }


def _ordered(counts: Counter[str]) -> dict[str, int]:
    return {name: int(counts.get(name, 0)) for name in CLASS_ORDER} | {
        name: int(value)
        for name, value in sorted(counts.items())
        if name not in CLASS_ORDER
    }


# --------------------------------------------------------------------------
# File access and CLI
# --------------------------------------------------------------------------


def _check_rev(rev: str) -> None:
    if not rev or rev.startswith("-") or any(ch.isspace() for ch in rev):
        raise OracleClassificationError(f"Refused Git revision: {rev!r}")


def _git_show(root: Path, rev: str, path: str) -> bytes | None:
    _check_rev(rev)
    result = subprocess.run(
        ["git", "-C", str(root), "show", "--end-of-options", f"{rev}:{path}"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout


def read_module_bytes(root: Path, module: str, rev: str | None) -> bytes | None:
    legal_id_prefix_for_module(module)
    if rev is not None:
        return _git_show(root, rev, module)
    path = root / module
    if not path.is_file():
        return None
    return path.read_bytes()


def load_pending_legal_ids(root: Path, rev: str | None) -> frozenset[str] | None:
    name = "oracle-coverage-pending.yaml"
    raw = _git_show(root, rev, name) if rev is not None else None
    if rev is None and (root / name).is_file():
        raw = (root / name).read_bytes()
    if raw is None:
        return None
    payload = load_rulespec_yaml(raw, name) or {}
    entries = payload.get("entries") if isinstance(payload, dict) else None
    return frozenset(
        str(entry["legal_id"])
        for entry in entries or []
        if isinstance(entry, dict) and entry.get("legal_id")
    )


def serialize_report(report: Mapping[str, Any]) -> bytes:
    """The one byte form of a report: sorted keys, two-space indent, UTF-8, LF."""

    return (
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _output_path(path: Path, root: Path) -> Path:
    """Refuse an output path inside the RuleSpec checkout (nothing is written there)."""

    target = path.expanduser().resolve()
    checkout = root.resolve()
    if target == checkout or checkout in target.parents:
        raise OracleClassificationError(
            "Refused --output inside the RuleSpec checkout; write the report elsewhere"
        )
    if not target.parent.is_dir():
        raise OracleClassificationError("--output directory does not exist")
    return target


def format_report(report: Mapping[str, Any]) -> str:
    lines = [
        "Oracle class per executable output (report only; no PolicyEngine "
        "comparison was run)",
        f"Modules: {report['module_count']}  Executable outputs: {report['output_count']}",
        f"Decided (exact registry entry): {report['decided_count']}  "
        f"Undecided (needs a mapping decision): {report['undecided_count']}",
    ]
    registry = report["registry"]
    lines.append(
        f"Registry: {registry['source']} "
        f"revision {registry['revision'] or 'unknown'}, "
        f"content sha256 {registry['content_sha256'][:16]}, "
        f"{registry['exact_entries']} exact and "
        f"{registry['prefix_entries']} prefix entries"
    )
    if report["parameter_tree"] is None:
        lines.append(
            "PolicyEngine parameter tree: not given; no parameter proposal was made"
        )
    else:
        tree = report["parameter_tree"]
        lines.append(
            f"PolicyEngine parameter tree: sha256 {tree['content_sha256'][:16]}, "
            f"{tree['leaf_count']} numeric leaves"
        )
    lines.append(f"Classifier code: sha256 {report['classifier_code']['sha256'][:16]}")
    for name, count in report["classes"].items():
        lines.append(f"  {name}: {count}")
    for name, count in report["undecided_hints"].items():
        if count:
            lines.append(f"  (hint on undecided) {name}: {count}")
    if report["legal_ids_not_found"]:
        lines.append(f"Legal IDs not found: {len(report['legal_ids_not_found'])}")
    if report["skipped_rules"]:
        lines.append(
            f"Rules skipped (not classified; see skipped_rules): "
            f"{len(report['skipped_rules'])}"
        )
    if report["refused_modules"]:
        lines.append(
            f"REFUSED modules (not classified; exit status 1): "
            f"{len(report['refused_modules'])}"
        )
        for entry in report["refused_modules"]:
            lines.append(f"  {entry['module']}: {entry['reason']}")
    proposals = [
        item for item in report["items"] if item["class"].startswith("proposed:")
    ]
    if proposals:
        lines.append("Proposals (a person must check each one):")
        for item in proposals:
            lines.append(f"  {item['legal_id']} -> {item['class']} {item['target']}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m axiom_encode.oracle_classification",
        description=(__doc__ or "").splitlines()[0],
    )
    parser.add_argument("--root", type=Path, required=True, help="RuleSpec checkout")
    parser.add_argument("--rev", help="read modules from this Git revision")
    parser.add_argument(
        "--policyengine-parameters",
        type=Path,
        help="policyengine_us/parameters directory to propose parameter mappings from",
    )
    parser.add_argument(
        "--mappings-dir",
        type=Path,
        help="read the registry mapping files from this directory instead of "
        "the installed axiom-oracles package",
    )
    parser.add_argument(
        "--legal-ids-from",
        type=Path,
        help="file with one legal ID per line; classify only those outputs",
    )
    parser.add_argument("--json", action="store_true", help="print the JSON report")
    parser.add_argument(
        "--output",
        type=Path,
        help="write the full JSON report to this file (must be outside --root); "
        "stdout then gets the text summary",
    )
    parser.add_argument("modules", nargs="*", help="checkout-relative module paths")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        root = args.root.expanduser()
        if not root.is_dir():
            raise OracleClassificationError(f"Root is not a directory: {root}")
        if args.rev is not None:
            _check_rev(args.rev)
        output = _output_path(args.output, root) if args.output is not None else None
        wanted: list[str] = list(args.modules)
        only: frozenset[str] | None = None
        if args.legal_ids_from is not None:
            ids = [
                line.strip()
                for line in args.legal_ids_from.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            only = frozenset(ids)
            wanted.extend(module_for_legal_id(legal_id) for legal_id in ids)
        if not wanted:
            raise OracleClassificationError(
                "Give at least one module or --legal-ids-from"
            )
        modules: dict[str, bytes] = {}
        for module in dict.fromkeys(wanted):
            raw = read_module_bytes(root, module, args.rev)
            if raw is None:
                if only is not None:
                    continue
                raise OracleClassificationError(f"Module not found: {module}")
            modules[module] = raw
        index = (
            load_parameter_index(args.policyengine_parameters)
            if args.policyengine_parameters is not None
            else None
        )
        binding = load_registry_binding(args.mappings_dir, root=root)
        report = classify_modules(
            modules,
            registry=binding,
            parameter_index=index,
            pending_legal_ids=load_pending_legal_ids(root, args.rev),
            only_legal_ids=only,
        )
        if len(modules) == 1 and report["refused_modules"]:
            raise OracleClassificationError(report["refused_modules"][0]["reason"])
    except (OracleClassificationError, OSError, UnicodeDecodeError) as exc:
        print(json.dumps({"schema": SCHEMA, "error": str(exc)}), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - refuse with JSON, never a traceback
        error = f"refused: input the classifier cannot handle ({type(exc).__name__})"
        print(json.dumps({"schema": SCHEMA, "error": error}), file=sys.stderr)
        return 2
    if output is not None:
        try:
            output.write_bytes(serialize_report(report))
        except OSError as exc:
            error = f"Cannot write --output ({exc.strerror or type(exc).__name__})"
            print(json.dumps({"schema": SCHEMA, "error": error}), file=sys.stderr)
            return 2
    if args.json:
        sys.stdout.write(serialize_report(report).decode("utf-8"))
    else:
        print(format_report(report))
    return 1 if report["refused_modules"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
