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
* The provider is a plain ``rulespec/v1`` module with no imports of its own,
  and the export is a ``derived`` ``Judgment``.
* Every formula on the export's path is one expression (no ``if``/``match``
  statement) for the case period. Its names are provider rules or provider
  inputs. The only calls are ``count_where(R, P)`` and ``len(R)``, where ``R``
  is a ``data_relation`` rule of the provider and ``P`` is a provider input or
  provider rule. Other calls are evaluated by the existing condition
  evaluator, or stay unresolved.
* Every value comes from the case itself, under the provider's own module
  key: ``<provider>#input.<name>`` for the root, and the rows of
  ``<provider>#relation.<R>`` for each member. A name missing from the case is
  unresolved (no defaults). A member is evaluated only from its own row.

The caller must also check that the consumer formula, with the resolved
value, gives the value the case asserts for the consumer rule. This module
never evaluates a provider for any other check.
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
    if not isinstance(module, dict) or module.get("kind") == "composition":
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
    module_keys = frozenset(
        target.rpartition("#")[0]
        for target in (binding.import_uri, binding.canonical_target)
        if target and target.rpartition("#")[0]
    )
    if not module_keys:
        return None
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
    """Expose the bound providers to the formula-branch witness only."""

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


def _case_values(
    provider: ImportedJudgmentProvider, case: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    from .source_completeness import _boolean_value

    def normalized(value: Any) -> Any:
        boolean = _boolean_value(value)
        return boolean if boolean is not None else value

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


def resolve_imported_judgment(
    provider: ImportedJudgmentProvider, case: Mapping[str, Any]
) -> bool | None:
    """Evaluate the export for this case, or ``None`` when anything is open."""

    from .source_completeness import (
        _UNRESOLVED_CONDITION_VALUE,
        _boolean_value,
        _evaluate_condition_expression,
        _parse_formula_expression,
        _rule_formula_text_for_case,
    )

    try:
        root, relations = _case_values(provider, case)
    except _Unresolved:
        return None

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
        if depth > _MAX_DEPTH or name in visiting or rule.get("kind") != "derived":
            raise _Unresolved
        text = _rule_formula_text_for_case(dict(rule), dict(case))
        expression = _parse_formula_expression(text) if text is not None else None
        if expression is None:
            raise _Unresolved
        calls: dict[int, Any] = {}
        call_arguments: set[int] = set()
        for node in ast.walk(expression):
            if not isinstance(node, ast.Call):
                continue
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
                calls[id(node)] = len(members)
            else:
                predicate = arguments[1].id
                count = 0
                for member in members:
                    held = _boolean_value(
                        evaluate(
                            predicate,
                            member,
                            None,
                            depth + 1,
                            visiting | {name},
                        )
                    )
                    if held is None:
                        raise _Unresolved
                    count += int(held)
                calls[id(node)] = count
            call_arguments.update(id(argument) for argument in arguments)
            call_arguments.add(id(node.func))
        environment: dict[str, Any] = {}
        for node in ast.walk(expression):
            if (
                isinstance(node, ast.Name)
                and id(node) not in call_arguments
                and node.id not in {"true", "false"}
                and node.id not in environment
            ):
                environment[node.id] = evaluate(
                    node.id, values, rows, depth + 1, visiting | {name}
                )

        class _ResolvedCalls(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                if id(node) in calls:
                    return ast.copy_location(ast.Constant(calls[id(node)]), node)
                return self.generic_visit(node)

        value = _evaluate_condition_expression(
            _ResolvedCalls().visit(expression), environment
        )
        if value is _UNRESOLVED_CONDITION_VALUE:
            raise _Unresolved
        return value

    try:
        value = evaluate(provider.export_name, root, relations, 0, frozenset())
    except (_Unresolved, RecursionError):
        return None
    return _boolean_value(value)
