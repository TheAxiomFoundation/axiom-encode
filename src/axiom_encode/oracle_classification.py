"""Report-only PolicyEngine oracle class for each executable output of a module.

INACTIVE. Nothing in the encoder, the promotion lane, a workflow or a RuleSpec
repository calls this module. It reads files and prints a report; it changes
no verdict, writes no file, runs no PolicyEngine simulation and needs no model.

For every executable output (``kind`` ``parameter``, ``derived`` or
``derived_relation``) of the given RuleSpec modules it assigns exactly one
class. The precedence is fixed and the first rule that holds wins:

1. ``comparable:<mapping_type>`` -- the pinned axiom-oracles registry has an
   exact mapping for the output's legal ID and the mapping is comparable.
2. ``not_comparable:registry_declared`` -- the pinned registry has an exact
   ``not_comparable`` mapping for the legal ID (a reviewed decision).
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
   guard (``oracles.policyengine.classifier``; name match only).
5. ``not_comparable:no_counterpart_model`` -- a ``not_comparable`` prefix
   mapping of the pinned registry that names a path inside a jurisdiction
   (``us-dc:statutes/4/4-205/49#``) covers the legal ID.
   ``not_comparable:jurisdiction_blanket_prefix`` -- the covering prefix is
   the whole jurisdiction (``us-dc:``). It is kept apart because such a
   prefix is a default for a whole state, not a decision about this output.
6. ``not_comparable:interval_bound_helper`` -- the output is a generated
   interval-bound helper, which the coverage report already counts as known
   not comparable.
7. ``not_comparable:date_valued`` -- the output's dtype is ``Date``.
   PolicyEngine parameters and variables hold numbers, booleans, strings and
   enums, not dates, so no one-to-one target can exist.
8. ``unclassified`` -- none of the above holds.

The ``not_comparable`` reasons form the closed list ``NOT_COMPARABLE_REASONS``.
Each has a positive definition that the files alone decide. There is no
``procedural`` reason: no definition of "procedural" can be checked from the
module file without judgment, so such outputs stay ``unclassified``.

The report also records, for a person checking the proposals, two diagnostics
per constant parameter: how many in-scope leaves hold the value at any date
(date skew) and how many hold it in effect on the version date without an
entry on that exact date; and, for each proposal, whether the PolicyEngine
leaf changes value after the last encoded version and on or before that
version's ``effective_to`` (when stated), or is uprated (indexing skew).

Usage::

    python -m axiom_encode.oracle_classification --root RULESPEC_CHECKOUT \\
        [--rev GIT_REV] [--policyengine-parameters DIR] [--json] MODULE...
    python -m axiom_encode.oracle_classification --root RULESPEC_CHECKOUT \\
        --legal-ids-from FILE [...]

``MODULE`` is a checkout-relative path such as ``us-dc/statutes/4/4-261/04.yaml``.
With ``--rev`` the module bytes are read from that Git revision (``git show``),
never from the worktree. ``DIR`` is the ``policyengine_us/parameters``
directory of the PolicyEngine-US version to compare with; without it no
parameter proposal is made and the report says so. Exit status: 0 with a
report, 2 on an input error. It never fails on a class.
"""

from __future__ import annotations

import argparse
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

SCHEMA = "axiom-encode/oracle-classification/v1"

EXECUTABLE_RULE_KINDS = frozenset({"parameter", "derived", "derived_relation"})

NOT_COMPARABLE_REASONS = (
    "registry_declared",
    "no_counterpart_model",
    "jurisdiction_blanket_prefix",
    "interval_bound_helper",
    "date_valued",
)

CLASS_ORDER = (
    "comparable",
    "proposed:parameter_value",
    "proposed:direct_variable",
    *(f"not_comparable:{reason}" for reason in NOT_COMPARABLE_REASONS),
    "unclassified",
)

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

    PolicyEngine uses ``0000-01-01`` as a start date, which ``datetime.date``
    cannot hold, and text dates compare correctly in ISO form.
    """


_TextDateLoader.add_constructor(
    "tag:yaml.org,2002:timestamp",
    lambda loader, node: loader.construct_scalar(node),
)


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
                values = _dated_values(bracket.get(name))
                if values:
                    bracket_unit = _normalize_unit(metadata.get(f"{name}_unit"))
                    yield ParameterLeaf(
                        f"{path}[{index}].{name}",
                        bracket_unit or (unit if name != "rate" else "/1"),
                        values,
                        uprated,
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
    by_value: dict[float, list[ParameterLeaf]] = {}
    for leaf in leaves:
        for value in {value for _date, value in leaf.values}:
            by_value.setdefault(value, []).append(leaf)
    return ParameterIndex(
        leaves=tuple(leaves),
        content_sha256=digest.hexdigest(),
        file_count=len(files),
        by_value={key: tuple(value) for key, value in by_value.items()},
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


def module_outputs(module: str, payload: Any) -> list[ModuleOutput]:
    """Return the executable outputs of one parsed RuleSpec module."""

    prefix, path = legal_id_prefix_for_module(module)
    if not isinstance(payload, dict):
        return []
    rules = payload.get("rules")
    if not isinstance(rules, list):
        return []
    outputs: list[ModuleOutput] = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        kind = str(rule.get("kind") or "").strip()
        name = str(rule.get("name") or "").strip()
        if kind not in EXECUTABLE_RULE_KINDS or not name:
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

    def as_dict(self) -> dict[str, Any]:
        return {
            "legal_id": self.legal_id,
            "module": self.module,
            "rule_name": self.rule_name,
            "kind": self.kind,
            "dtype": self.dtype,
            "class": self.oracle_class,
            "target": self.target,
            "detail": dict(self.detail),
        }


def _is_interval_bound_helper(output: ModuleOutput) -> bool:
    from axiom_oracles.bridges.coverage import _is_interval_bound_helper_rule

    return bool(_is_interval_bound_helper_rule(output.rule_name, dict(output.rule)))


def _adapter_proposal(
    output: ModuleOutput, rule_index: Mapping[str, Any]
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
    )
    if result.mapping_type != "direct_variable":
        return None
    return result.policyengine_variable


def classify_output(
    output: ModuleOutput,
    *,
    registry: Any,
    rule_index: Mapping[str, Any],
    parameter_index: ParameterIndex | None,
) -> OutputClass:
    """Assign the one oracle class of ``output`` (see the module docstring)."""

    base = {
        "legal_id": output.legal_id,
        "module": output.module,
        "rule_name": output.rule_name,
        "kind": output.kind,
        "dtype": output.dtype,
    }
    country = output.jurisdiction.split("-", 1)[0]
    found = registry.mapping_for_legal_id(output.legal_id, country=country)
    exact = found if found is not None and found.match_type != "prefix" else None
    prefix = found if found is not None and found.match_type == "prefix" else None
    if exact is not None:
        if exact.comparable:
            target = (
                exact.policyengine_variable
                or exact.policyengine_parameter
                or exact.expression
            )
            return OutputClass(
                **base,
                oracle_class=f"comparable:{exact.mapping_type}",
                target=target,
                detail={"match": "exact"},
            )
        return OutputClass(**base, oracle_class="not_comparable:registry_declared")

    detail: dict[str, Any] = {}
    if parameter_index is not None:
        match = match_parameter(output, parameter_index)
        if match is not None:
            detail = {
                "unit_class": match.unit_class,
                "exact_leaf_matches": len(match.exact),
                "in_effect_only_matches": match.in_effect_only,
                "value_any_date_matches": match.value_any_date,
            }
            if len(match.exact) == 1 and match.in_effect_only == 0:
                leaf = match.exact[0]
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
            if len(match.exact) > 1:
                detail["ambiguous_leaves"] = [leaf.path for leaf in match.exact[:5]]

    variable = _adapter_proposal(output, rule_index)
    if variable is not None:
        return OutputClass(
            **base,
            oracle_class="proposed:direct_variable",
            target=variable,
            detail={**detail, "match": "adapter_rule_name"},
        )

    if prefix is not None:
        if prefix.comparable:
            return OutputClass(
                **base,
                oracle_class=f"comparable:{prefix.mapping_type}",
                target=prefix.policyengine_variable or prefix.policyengine_parameter,
                detail={**detail, "match": "prefix", "prefix": prefix.legal_id},
            )
        blanket = prefix.legal_id == f"{output.jurisdiction}:"
        return OutputClass(
            **base,
            oracle_class=(
                "not_comparable:jurisdiction_blanket_prefix"
                if blanket
                else "not_comparable:no_counterpart_model"
            ),
            detail={**detail, "prefix": prefix.legal_id},
        )
    if _is_interval_bound_helper(output):
        return OutputClass(
            **base, oracle_class="not_comparable:interval_bound_helper", detail=detail
        )
    if (output.dtype or "").strip() == "Date":
        return OutputClass(
            **base, oracle_class="not_comparable:date_valued", detail=detail
        )
    return OutputClass(**base, oracle_class="unclassified", detail=detail)


def _default_registry() -> Any:
    from axiom_oracles.bridges.registry import load_policyengine_registry

    return load_policyengine_registry()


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

    Pure over its inputs. ``pending_legal_ids`` marks outputs declared in
    ``oracle-coverage-pending.yaml``; ``only_legal_ids`` keeps only those
    outputs (a sample of pending entries).
    """

    registry = registry if registry is not None else _default_registry()
    rule_index = rule_index if rule_index is not None else _default_rule_index()
    rows: list[OutputClass] = []
    module_rows: list[dict[str, Any]] = []
    for module in sorted(modules):
        try:
            payload = yaml.load(modules[module], Loader=_TextDateLoader)
        except yaml.YAMLError as exc:
            raise OracleClassificationError(
                f"Unreadable RuleSpec YAML: {module}"
            ) from exc
        outputs = module_outputs(module, payload)
        if only_legal_ids is not None:
            outputs = [out for out in outputs if out.legal_id in only_legal_ids]
        classes = [
            classify_output(
                output,
                registry=registry,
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
                "classes": _ordered(Counter(row.group for row in classes)),
            }
        )
    counts = Counter(row.group for row in rows)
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
    return {
        "schema": SCHEMA,
        "report_only": True,
        "comparison_executed": False,
        "parameter_tree": (
            {
                "content_sha256": parameter_index.content_sha256,
                "file_count": parameter_index.file_count,
                "leaf_count": len(parameter_index.leaves),
            }
            if parameter_index is not None
            else None
        ),
        "module_count": len(module_rows),
        "output_count": len(rows),
        "classes": _ordered(counts),
        "legal_ids_not_found": missing,
        "modules": module_rows,
        "items": items,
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


def _git_show(root: Path, rev: str, path: str) -> bytes | None:
    result = subprocess.run(
        ["git", "-C", str(root), "show", f"{rev}:{path}"],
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
    payload = yaml.load(raw, Loader=_TextDateLoader) or {}
    entries = payload.get("entries") if isinstance(payload, dict) else None
    return frozenset(
        str(entry["legal_id"])
        for entry in entries or []
        if isinstance(entry, dict) and entry.get("legal_id")
    )


def format_report(report: Mapping[str, Any]) -> str:
    lines = [
        "Oracle class per executable output (report only; no PolicyEngine "
        "comparison was run)",
        f"Modules: {report['module_count']}  Executable outputs: {report['output_count']}",
    ]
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
    for name, count in report["classes"].items():
        lines.append(f"  {name}: {count}")
    if report["legal_ids_not_found"]:
        lines.append(f"Legal IDs not found: {len(report['legal_ids_not_found'])}")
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
        "--legal-ids-from",
        type=Path,
        help="file with one legal ID per line; classify only those outputs",
    )
    parser.add_argument("--json", action="store_true", help="print the JSON report")
    parser.add_argument("modules", nargs="*", help="checkout-relative module paths")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        root = args.root.expanduser()
        if not root.is_dir():
            raise OracleClassificationError(f"Root is not a directory: {root}")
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
        report = classify_modules(
            modules,
            parameter_index=index,
            pending_legal_ids=load_pending_legal_ids(root, args.rev),
            only_legal_ids=only,
        )
    except (OracleClassificationError, OSError, UnicodeDecodeError) as exc:
        print(json.dumps({"schema": SCHEMA, "error": str(exc)}), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - refuse with JSON, never a traceback
        error = f"refused: input the classifier cannot handle ({type(exc).__name__})"
        print(json.dumps({"schema": SCHEMA, "error": error}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
