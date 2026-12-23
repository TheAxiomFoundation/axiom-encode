"""Resolve an imported Judgment for one companion case from its provider.

The formula-branch witness of the companion-test gate
(``complete-source-unit:tests/formula-branch-unwitnessed``) proves that a case
reaches a dated rate by swapping the rate and evaluating the reached formula
again. When that formula reads an imported Judgment, the local evaluator has
no value for it, the baseline is unresolved, and every case is dropped.

This module gives one positive structural way to resolve such a value. All of
these must hold, or the name stays unresolved and the gate stays strict:

* The import is bound by identity: a local rule's proof names the import
  (target, output and ``sha256`` digest), the resolver returned exactly those
  bytes (the same resolver that compile uses), and the consumer imports the
  export once.
* The provider is a plain ``rulespec/v1`` module: no ``module.kind``, no
  imports of its own. The export is a ``derived`` ``Judgment``.
* Every rule on the export's path is a ``derived`` rule with only the fields
  in ``PLAIN_RULE_FIELDS`` (no ``rounding``, ``default``, ``indexed_by`` or other
  field the local evaluator does not model) and the export's ``period``. Its
  formula for the case period is one expression (no ``if``/``match``
  statement), evaluated by the decimal-faithful RuleSpec evaluator. Its names
  are provider rules or provider inputs; a provider parameter stays
  unresolved. ``count_where(R, P)`` and ``len(R)`` are read when ``R`` is a
  ``data_relation`` rule of the provider and ``P`` is a provider input or
  provider rule; other calls go to the evaluator as they are.
* Every value comes from the case itself, under the provider's canonical
  module key: ``<provider>#input.<name>`` for the root, and the rows of
  ``<provider>#relation.<R>`` for each member. A name missing from the case is
  unresolved (no defaults). A member is evaluated only from its own row. A
  truth value is a YAML Boolean or ``holds``/``not_holds``.

The caller must also check, for each case, that the assertion of the consumer
rule pins the value: the consumer leaf with the resolved value gives the
asserted value, and with the opposite value it does not. The only other caller,
``imported_existence_witness``, reads the count behind the Judgment and asks for
its own pair of cases.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from .imported_export_evidence import ResolvedImportedExport

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_DEPTH = 16
_MAX_ROWS = 64
_OTHER_LINE_SEPARATORS = (
    "\x0b",
    "\x0c",
    "\x1c",
    "\x1d",
    "\x1e",
    "\x85",
    "\u2028",
    "\u2029",
)
PLAIN_RULE_FIELDS = frozenset(
    {
        "name",
        "kind",
        "entity",
        "dtype",
        "period",
        "unit",
        "source",
        "metadata",
        "versions",
        "description",
        "label",
        "note",
    }
)
_VERSION_FIELDS = frozenset({"effective_from", "effective_to", "formula"})


class _Unresolved(Exception):
    pass


@dataclass(frozen=True)
class ImportedJudgmentProvider:
    """One identity-bound provider module and the export it supplies."""

    export_name: str
    module_keys: frozenset[str]
    rules: Mapping[str, Mapping[str, Any]]
    relations: frozenset[str]


_PROVIDERS: contextvars.ContextVar[Mapping[str, ImportedJudgmentProvider]] = (
    contextvars.ContextVar("imported_judgment_providers", default={})
)


def _wanted_identities(payload: Mapping[str, Any]) -> set[tuple[str, str, str]]:
    from .source_completeness import _rule_external_imports

    rules = payload.get("rules")
    if not isinstance(rules, list):
        return set()
    return {
        identity
        for rule in rules
        if isinstance(rule, dict)
        for identities in _rule_external_imports(rule).values()
        for identity in identities
    }


def _provider_for_binding(
    binding: ResolvedImportedExport,
    wanted: set[tuple[str, str, str]],
) -> ImportedJudgmentProvider | None:
    from .source_completeness import _ImportedEvidenceLoader

    name = binding.export_name
    digest = f"sha256:{binding.content_sha256}"
    targets = {
        target
        for target in (binding.import_uri, binding.canonical_target)
        if target and (target, name, digest) in wanted
    }
    if (
        not targets
        or hashlib.sha256(binding.content.encode()).hexdigest()
        != binding.content_sha256
        or sum(
            item.rpartition("#")[2].strip() == name for item in binding.consumer_imports
        )
        != 1
    ):
        return None
    try:
        provider = yaml.load(binding.content, Loader=_ImportedEvidenceLoader)
    except (yaml.YAMLError, TypeError, ValueError, RecursionError):
        return None
    if (
        not isinstance(provider, dict)
        or provider.get("format") != "rulespec/v1"
        or provider.get("imports", []) not in ([], None)
    ):
        return None
    module = provider.get("module", {})
    if not isinstance(module, dict) or "kind" in module:
        return None
    declared = provider.get("rules")
    if not isinstance(declared, list):
        return None
    rules: dict[str, Mapping[str, Any]] = {}
    relations: set[str] = set()
    for item in declared:
        rule_name = item.get("name") if isinstance(item, dict) else None
        if (
            not isinstance(rule_name, str)
            or not _IDENTIFIER.fullmatch(rule_name)
            or rule_name in rules
            or rule_name in relations
        ):
            return None
        if item.get("kind") == "data_relation" or "data_relation" in item:
            relations.add(rule_name)
        else:
            rules[rule_name] = item
    export = rules.get(name)
    if (
        export is None
        or export.get("kind") != "derived"
        or export.get("dtype") != "Judgment"
    ):
        return None
    # Case keys are read only under the canonical target the resolver
    # computed (`prefix:path`), never under an import string as written.
    canonical_module = (binding.canonical_target or "").rpartition("#")[0]
    if ":" not in canonical_module:
        return None
    module_keys = frozenset({canonical_module})
    return ImportedJudgmentProvider(
        export_name=name,
        module_keys=module_keys,
        rules=rules,
        relations=frozenset(relations),
    )


def imported_judgment_providers(
    payload: Mapping[str, Any],
    bindings: Sequence[ResolvedImportedExport],
) -> dict[str, ImportedJudgmentProvider]:
    """Bind each provable imported Judgment export to its provider module."""

    wanted = _wanted_identities(payload)
    if not wanted:
        return {}
    providers: dict[str, ImportedJudgmentProvider] = {}
    ambiguous: set[str] = set()
    for binding in bindings:
        provider = _provider_for_binding(binding, wanted)
        if provider is None:
            continue
        previous = providers.get(provider.export_name)
        if previous is not None and previous != provider:
            ambiguous.add(provider.export_name)
        providers[provider.export_name] = provider
    for name in ambiguous:
        providers.pop(name, None)
    return providers


@contextlib.contextmanager
def imported_judgment_scope(
    payload: Any,
    bindings: Sequence[ResolvedImportedExport],
) -> Iterator[None]:
    """Expose the bound providers to the two witnesses that evaluate them."""

    providers = (
        imported_judgment_providers(payload, bindings)
        if isinstance(payload, dict) and bindings
        else {}
    )
    token = _PROVIDERS.set(providers)
    try:
        yield
    finally:
        _PROVIDERS.reset(token)


def scoped_imported_judgment_providers() -> Mapping[str, ImportedJudgmentProvider]:
    return _PROVIDERS.get()


def _truth(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value == "holds":
        return True
    if value == "not_holds":
        return False
    return None


def _case_values(
    provider: ImportedJudgmentProvider, case: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    def normalized(value: Any) -> Any:
        truth = _truth(value)
        return truth if truth is not None else value

    inputs = case.get("input")
    if not isinstance(inputs, dict):
        raise _Unresolved
    root: dict[str, Any] = {}
    relations: dict[str, list[dict[str, Any]]] = {}
    for key, value in inputs.items():
        module, separator, reference = str(key).rpartition("#")
        if not separator or module not in provider.module_keys:
            continue
        kind, dot, name = reference.partition(".")
        if not dot or not _IDENTIFIER.fullmatch(name):
            raise _Unresolved
        if kind == "input":
            if name in root or isinstance(value, (list, dict)):
                raise _Unresolved
            root[name] = normalized(value)
        elif kind == "relation":
            if (
                name not in provider.relations
                or name in relations
                or not isinstance(value, list)
                or len(value) > _MAX_ROWS
            ):
                raise _Unresolved
            rows: list[dict[str, Any]] = []
            for row in value:
                if not isinstance(row, dict):
                    raise _Unresolved
                member: dict[str, Any] = {}
                for row_key, row_value in row.items():
                    row_module, row_separator, row_reference = str(row_key).rpartition(
                        "#"
                    )
                    if not row_separator or row_module not in provider.module_keys:
                        continue
                    row_kind, row_dot, row_name = row_reference.partition(".")
                    if (
                        row_kind != "input"
                        or not row_dot
                        or not _IDENTIFIER.fullmatch(row_name)
                        or row_name in member
                        or isinstance(row_value, (list, dict))
                    ):
                        raise _Unresolved
                    member[row_name] = normalized(row_value)
                rows.append(member)
            relations[name] = rows
        else:
            raise _Unresolved
    return root, relations


def _replace_call_spans(expression: ast.expr, calls: Mapping[int, str]) -> str | None:
    """Write each resolved call's placeholder over its span in the parsed text.

    The rest of the formula keeps its exact characters (parentheses, decimal
    lexemes, quotes), so the RuleSpec evaluator reads the authored text.
    """

    source = getattr(expression, "_rulespec_source_text", None)
    # `ast` positions count only `\n`, `\r\n` and `\r` as line breaks, while
    # `str.splitlines` also breaks at other separators; such text stays open.
    if not isinstance(source, str) or any(
        separator in source for separator in _OTHER_LINE_SEPARATORS
    ):
        return None
    lines = source.splitlines(keepends=True)

    def offset(line: int | None, column: int | None) -> int | None:
        if line is None or column is None or not 0 < line <= len(lines):
            return None
        try:
            prefix = lines[line - 1].encode()[:column].decode()
        except UnicodeDecodeError:
            return None
        return sum(len(text) for text in lines[: line - 1]) + len(prefix)

    spans: list[tuple[int, int, str]] = []
    for node in ast.walk(expression):
        if id(node) not in calls:
            continue
        start = offset(node.lineno, node.col_offset)
        end = offset(node.end_lineno, node.end_col_offset)
        if start is None or end is None or end <= start:
            return None
        spans.append((start, end, calls[id(node)]))
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        return None
    text = source
    for start, end, placeholder in reversed(spans):
        text = text[:start] + placeholder + text[end:]
    return text


def resolve_imported_judgment(
    provider: ImportedJudgmentProvider, case: Mapping[str, Any]
) -> bool | None:
    """Evaluate the export for this case, or ``None`` when anything is open."""

    return evaluate_imported_judgment(provider, case, {}, {})


def evaluate_imported_judgment(
    provider: ImportedJudgmentProvider,
    case: Mapping[str, Any],
    expressions: dict[str, ast.expr],
    counts: dict[ast.Call, int],
) -> bool | None:
    """Record reached expressions and counts, usable only on success."""

    from .source_completeness import (
        _UNRESOLVED_CONDITION_VALUE,
        _evaluate_rulespec_formula,
        _parse_formula_expression,
        _rule_formula_text_for_case,
    )

    try:
        root, relations = _case_values(provider, case)
    except _Unresolved:
        return None
    export_period = provider.rules[provider.export_name].get("period")
    reserved = set(provider.rules) | provider.relations | set(root)
    reserved.update(name for rows in relations.values() for row in rows for name in row)

    def evaluate(
        name: str,
        values: Mapping[str, Any],
        rows: Mapping[str, list[dict[str, Any]]] | None,
        depth: int,
        visiting: frozenset[str],
    ) -> Any:
        rule = provider.rules.get(name)
        if rule is None:
            if name in provider.relations or name not in values:
                raise _Unresolved
            return values[name]
        versions = rule.get("versions")
        if (
            depth > _MAX_DEPTH
            or name in visiting
            or rule.get("kind") != "derived"
            or not set(rule) <= PLAIN_RULE_FIELDS
            or rule.get("period") != export_period
            or not isinstance(versions, list)
            or not all(
                isinstance(version, dict) and set(version) <= _VERSION_FIELDS
                for version in versions
            )
        ):
            raise _Unresolved
        text = _rule_formula_text_for_case(dict(rule), dict(case))
        expression = _parse_formula_expression(text) if text is not None else None
        if expression is None:
            raise _Unresolved
        expressions[name] = expression
        environment: dict[str, Any] = {}
        calls: dict[int, str] = {}
        skipped: set[int] = set()
        for node in ast.walk(expression):
            if not isinstance(node, ast.Call):
                continue
            skipped.add(id(node.func))
            function = node.func.id if isinstance(node.func, ast.Name) else None
            if function not in {"count_where", "len"}:
                continue
            arguments = node.args
            if (
                rows is None
                or node.keywords
                or len(arguments) != (2 if function == "count_where" else 1)
                or not all(isinstance(argument, ast.Name) for argument in arguments)
                or arguments[0].id not in provider.relations
                or arguments[0].id not in rows
            ):
                raise _Unresolved
            members = rows[arguments[0].id]
            if function == "len":
                result = len(members)
            else:
                result = 0
                for member in members:
                    held = _truth(
                        evaluate(
                            arguments[1].id,
                            member,
                            None,
                            depth + 1,
                            visiting | {name},
                        )
                    )
                    if held is None:
                        raise _Unresolved
                    result += int(held)
                counts[node] = result
            placeholder = f"resolved_call_{len(calls)}"
            while placeholder in reserved:
                placeholder += "_"
            calls[id(node)] = placeholder
            environment[placeholder] = result
            skipped.update(id(argument) for argument in arguments)
        for node in ast.walk(expression):
            if (
                isinstance(node, ast.Name)
                and id(node) not in skipped
                and node.id not in {"true", "false"}
                and node.id not in environment
            ):
                environment[node.id] = evaluate(
                    node.id, values, rows, depth + 1, visiting | {name}
                )

        resolved_text = _replace_call_spans(expression, calls) if calls else text
        if resolved_text is None:
            raise _Unresolved
        value = _evaluate_rulespec_formula(resolved_text, environment=environment)
        if value is _UNRESOLVED_CONDITION_VALUE:
            raise _Unresolved
        return value

    try:
        value = evaluate(provider.export_name, root, relations, 0, frozenset())
    except (_Unresolved, RecursionError):
        return None
    return _truth(value)
