#!/usr/bin/env python3
"""Report how an encoder change moves the verifier's findings on stored RuleSpec.

Report only. The job that runs this script never fails a pull request on the
drift it finds; it fails only when the script itself cannot run.

Three steps, each a subcommand:

``select``
    Compare the top-level code of the base and head ``src/axiom_encode`` trees
    (the AST, so comment and formatting edits do not count) and walk the name
    graph back from every changed definition. The result names the RuleSpec CI
    checks the change can reach. Only checks that ``_run_rulespec_ci_impl``
    calls unconditionally with the module text, the module path and the
    jurisdiction root are measurable without an engine or a corpus. A change
    that reaches any other check, other pipeline code or the waiver
    fingerprint code is listed as not measured.
``scan``
    Run the selected checks of one tree over every stored module of a pinned
    rulespec-us checkout (the file selection of the shared validator's
    ``validate-roots: auto``) and write one JSON line per module and check.
``compare``
    Compare the base and head scans and write the drift summary: modules that
    gain a finding, modules that lose findings, waiver fingerprints that move
    (finding set changed versus text only) and counts.

A waiver fingerprint (``validation_waivers.fingerprint_outcome``) hashes the
text of every issue of every failing validator. So a module's fingerprint
moves when the issue texts of a measured check change, and only the size of
that change decides the class: "finding set changed" when a (check, rule)
finding appears or disappears, "text only" when the same findings carry other
words.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = "axiom-encode/verifier-drift/v1"
PIPELINE_MODULE = "axiom_encode.harness.validator_pipeline"
CI_CLASS = "ValidatorPipeline"
CI_METHOD = "_run_rulespec_ci_impl"
# Arguments the scan can supply without an engine, a corpus or pipeline state.
MEASURABLE_ARGS = frozenset({"content", "rules_file"})
MEASURABLE_KWARGS = {
    "rules_file": "rules_file",
    "policy_repo_path": "self.policy_repo_path",
}
# The canonicalization of a validation outcome into waiver fingerprint bytes.
# A change anywhere in their forward closure moves fingerprints without any
# finding change. (The fingerprint commands also call the whole pipeline; that
# path is what the scan measures, so it is not a sink.)
FINGERPRINT_SINKS = (
    "axiom_encode.validation_waivers:canonicalize_outcome",
    "axiom_encode.validation_waivers:fingerprint_outcome",
    "axiom_encode.cli:_validation_waiver_validate_outcome",
    "axiom_encode.cli:_validation_waiver_path_replacements",
)
# Roots of everything else that decides a waiver outcome.
UNMEASURED_ROOTS = (
    f"{PIPELINE_MODULE}:{CI_CLASS}.validate",
    f"{PIPELINE_MODULE}:{CI_CLASS}.{CI_METHOD}",
    "axiom_encode.cli:_fingerprint_validation_waiver_modules_impl",
    "axiom_encode.cli:_validation_waiver_companion_outcome",
    "axiom_encode.cli:_validation_waiver_validate_outcome",
)
DEPENDENCY_FILES = ("uv.lock", "pyproject.toml")
# Context set up only by a full validate; a check that reads it is unmeasured.
CONTEXT_BINDINGS = (
    "_AUTHORITATIVE_CORPUS_RELEASE",
    "_AUTHORITATIVE_RULESPEC_DEPENDENCY_ROOTS",
)
JURISDICTION_RE = re.compile(r"^[a-z]{2}(-[a-z0-9-]+)*$")
CONTENT_DIRS = ("statutes", "regulations", "policies", "legislation")
BACKTICK_RE = re.compile(r"`([^`\n]+)`")
MESSAGE_LIMIT = 220
# Per check and module. A check that raises or overruns is not measured on that
# module; the summary counts such modules and never prints "No drift" then.
CHECK_SECONDS = 20
UNMEASURED_MARK = "<check not measured:"
ROOT_NAME_RE = re.compile(r"^rulespec-[a-z]{2}$")
COUNT_ORDER = (
    "files_scanned",
    "jurisdictions",
    "checks_measured",
    "files_with_any_change",
    "findings_gained",
    "files_gaining",
    "findings_gained_unwaived",
    "files_gaining_unwaived",
    "findings_lost",
    "files_clearing_all_measured_findings",
    "waiver_fingerprints_moved",
    "moved_finding_set_changed",
    "moved_text_only",
    "pending_fingerprints_moved",
    "module_checks_not_measured",
    "scan_seconds_base",
    "scan_seconds_head",
)


# --------------------------------------------------------------------------
# select: the AST name graph
# --------------------------------------------------------------------------


def _module_name(package_root: Path, path: Path) -> str:
    parts = list(path.relative_to(package_root.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative(
    module: str, is_package: bool, level: int, target: str | None
) -> str:
    if level == 0:
        return target or ""
    base = module.split(".")
    if not is_package:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join([*base, target] if target else base)


class _Node:
    __slots__ = ("key", "dump", "refs")

    def __init__(self, key: str, dump: str, refs: set[str]):
        self.key = key
        self.dump = dump
        self.refs = refs


def _imports_in(tree: ast.AST, module: str, is_package: bool) -> dict[str, str]:
    """Map local alias -> ``module`` or ``module:name`` for every import in ``tree``."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    aliases[alias.asname] = alias.name
                else:
                    aliases[alias.name.split(".")[0]] = alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            source = _resolve_relative(module, is_package, node.level, node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                aliases[alias.asname or alias.name] = f"{source}:{alias.name}"
    return aliases


def _references(tree: ast.AST) -> tuple[set[str], set[tuple[str, ...]], set[str]]:
    names: set[str] = set()
    chains: set[tuple[str, ...]] = set()
    self_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            chain: list[str] = [node.attr]
            value = node.value
            while isinstance(value, ast.Attribute):
                chain.append(value.attr)
                value = value.value
            if isinstance(value, ast.Name):
                chain.append(value.id)
                chain.reverse()
                chains.add(tuple(chain))
                if chain[0] in ("self", "cls"):
                    self_attrs.add(chain[1])
    return names, chains, self_attrs


def _assigned_names(statement: ast.stmt) -> list[str]:
    targets: list[ast.expr] = []
    if isinstance(statement, ast.Assign):
        targets = list(statement.targets)
    elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        targets = [statement.target]
    elif isinstance(statement, getattr(ast, "TypeAlias", ())):
        targets = [statement.name]
    names: list[str] = []
    for target in targets:
        for node in ast.walk(target):
            if isinstance(node, ast.Name):
                names.append(node.id)
    return names


def build_graph(package_root: Path) -> dict[str, _Node]:
    """Nodes ``module:name`` (``module:Class.method`` for methods) with references."""
    raw: dict[str, tuple[str, ast.AST, str, bool, dict[str, str], str | None]] = {}
    modules: set[str] = set()
    module_names: dict[str, set[str]] = {}
    for path in sorted(package_root.rglob("*.py")):
        module = _module_name(package_root, path)
        is_package = path.name == "__init__.py"
        modules.add(module)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        import_statements = _top_level_imports(tree.body)
        top_imports = _imports_in(
            ast.Module(body=import_statements, type_ignores=[]),
            module,
            is_package,
        )
        defined = module_names.setdefault(module, set())
        # Each imported name is a node too, so a re-export (``from .a import
        # f`` in ``b``, then ``from .b import f``) leads on to the definition.
        for alias, target in top_imports.items():
            raw[f"{module}:{alias}"] = (
                module,
                ast.Constant(value=f"import {target}"),
                alias,
                is_package,
                {alias: target},
                None,
            )
            defined.add(alias)
        unnamed = 0
        for statement in tree.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(statement, ast.ClassDef):
                header = ast.ClassDef(
                    name=statement.name,
                    bases=statement.bases,
                    keywords=statement.keywords,
                    body=[
                        s
                        for s in statement.body
                        if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    or [ast.Pass()],
                    decorator_list=statement.decorator_list,
                    type_params=getattr(statement, "type_params", []),
                )
                raw[f"{module}:{statement.name}"] = (
                    module,
                    header,
                    statement.name,
                    is_package,
                    top_imports,
                    statement.name,
                )
                defined.add(statement.name)
                for member in statement.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        key = f"{module}:{statement.name}.{member.name}"
                        raw[key] = (
                            module,
                            member,
                            member.name,
                            is_package,
                            top_imports,
                            statement.name,
                        )
                continue
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                raw[f"{module}:{statement.name}"] = (
                    module,
                    statement,
                    statement.name,
                    is_package,
                    top_imports,
                    None,
                )
                defined.add(statement.name)
                continue
            names = _assigned_names(statement)
            if names:
                for name in names:
                    key = f"{module}:{name}"
                    if key in raw:  # several assignments of one name: keep them all
                        previous = raw[key]
                        statement = ast.Module(
                            body=[previous[1], statement], type_ignores=[]
                        )  # type: ignore[list-item]
                    raw[key] = (module, statement, name, is_package, top_imports, None)
                    defined.add(name)
            else:
                # An unnamed top-level statement (a registration call, an
                # ``if`` block): its change is charged to the whole module.
                raw[f"{module}:<statement {unnamed}>"] = (
                    module,
                    statement,
                    "",
                    is_package,
                    top_imports,
                    None,
                )
                unnamed += 1

    methods: dict[str, set[str]] = {}
    for key, (module, _tree, name, _pkg, _imports, owner) in raw.items():
        if owner is not None and key != f"{module}:{owner}":
            methods.setdefault(f"{module}:{owner}", set()).add(key)
    nodes: dict[str, _Node] = {}
    for key, (module, tree, _name, is_package, top_imports, owner) in raw.items():
        if isinstance(tree, ast.Constant):  # an import alias node
            [(alias, target)] = top_imports.items()
            nodes[key] = _Node(key, tree.value, {_target_node(target, modules)})
            continue
        local = dict(top_imports)
        local.update(_imports_in(tree, module, is_package))
        names, chains, self_attrs = _references(tree)
        refs: set[str] = set()
        for name in names:
            if name in local:
                refs.add(_target_node(local[name], modules))
            elif name in module_names.get(module, ()):
                refs.add(f"{module}:{name}")
        for chain in chains:
            head = chain[0]
            target = local.get(head)
            if target is None or ":" in target:
                continue
            dotted = [target, *chain[1:]]
            for cut in range(len(dotted), 0, -1):
                candidate = ".".join(dotted[:cut])
                if candidate in modules and cut < len(dotted):
                    refs.add(f"{candidate}:{dotted[cut]}")
                    break
        if owner is not None:
            refs.add(f"{module}:{owner}")
            for attribute in self_attrs:
                refs.add(f"{module}:{owner}.{attribute}")
        # A class depends on all of its methods: a user that builds the class
        # or calls a method through an instance refers only to the class.
        refs.update(methods.get(key, ()))
        refs.discard(key)
        nodes[key] = _Node(key, ast.dump(tree, include_attributes=False), refs)
    return nodes


def _top_level_imports(body: list[ast.stmt]) -> list[ast.stmt]:
    """Imports of a module body, also inside ``if``/``try``/``with`` blocks."""
    found: list[ast.stmt] = []
    for statement in body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            found.append(statement)
        elif isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        else:
            for field in ("body", "orelse", "finalbody", "handlers"):
                inner = getattr(statement, field, None)
                if isinstance(inner, list):
                    nested = [
                        item
                        for part in inner
                        for item in (
                            part.body if isinstance(part, ast.ExceptHandler) else [part]
                        )
                    ]
                    found.extend(_top_level_imports(nested))
    return found


def _target_node(target: str, modules: set[str]) -> str:
    if ":" not in target:
        return f"{target}:*"
    module, name = target.split(":", 1)
    if f"{module}.{name}" in modules:
        return f"{module}.{name}:*"
    return target


def changed_nodes(base: Mapping[str, _Node], head: Mapping[str, _Node]) -> set[str]:
    changed = {
        key
        for key in set(base) | set(head)
        if key not in base or key not in head or base[key].dump != head[key].dump
    }
    # A changed unnamed statement may rebind anything in its module.
    for key in list(changed):
        module, _, name = key.partition(":")
        if name.startswith("<statement"):
            changed.update(
                k for k in (set(base) | set(head)) if k.startswith(f"{module}:")
            )
    return changed


_MODULE_INDEX: dict[int, tuple[Mapping[str, _Node], dict[str, list[str]]]] = {}


def _nodes_by_module(graph: Mapping[str, _Node]) -> dict[str, list[str]]:
    cached = _MODULE_INDEX.get(id(graph))
    if cached is not None and cached[0] is graph:
        return cached[1]
    index: dict[str, list[str]] = {}
    for key in graph:
        index.setdefault(key.partition(":")[0], []).append(key)
    # The graph is kept with its index, so a reused id never meets a stale one.
    _MODULE_INDEX[id(graph)] = (graph, index)
    return index


def forward_closure(
    seeds: Iterable[str],
    graphs: Iterable[Mapping[str, _Node]],
    stops: frozenset[str] | set[str] = frozenset(),
) -> set[str]:
    """Everything ``seeds`` can use; a node in ``stops`` is not entered."""
    graphs = list(graphs)
    indexes = [_nodes_by_module(graph) for graph in graphs]
    reached: set[str] = set()
    entered_modules: set[str] = set()
    stack = list(seeds)
    while stack:
        key = stack.pop()
        if key in reached or key in stops:
            continue
        reached.add(key)
        module, _, name = key.partition(":")
        first = module not in entered_modules
        members = (
            [k for index in indexes for k in index.get(module, ())]
            if first or name == "*"
            else []
        )
        # A module-level call (a registration, a constructor hook) is used by
        # whoever uses its module; nothing refers to it by name.
        if first:
            entered_modules.add(module)
            stack.extend(
                k for k in members if k.partition(":")[2].startswith("<statement ")
            )
        for graph in graphs:
            node = graph.get(key)
            if node is not None:
                stack.extend(node.refs - reached)
        if name == "*":
            stack.extend(k for k in members if k not in reached)
    return reached


def reverse_closure(seeds: set[str], graphs: Iterable[Mapping[str, _Node]]) -> set[str]:
    reverse: dict[str, set[str]] = {}
    for graph in graphs:
        for key, node in graph.items():
            for ref in node.refs:
                reverse.setdefault(ref, set()).add(key)
    reached = set(seeds)
    # A whole-module reference (``import x``) depends on every node of x.
    by_module: dict[str, set[str]] = {}
    for key in reached:
        by_module.setdefault(key.partition(":")[0], set()).add(key)
    stack = list(reached) + [f"{module}:*" for module in by_module]
    while stack:
        key = stack.pop()
        for user in reverse.get(key, ()):
            if user not in reached:
                reached.add(user)
                stack.append(user)
                module = user.partition(":")[0]
                if f"{module}:*" not in reached:
                    reached.add(f"{module}:*")
                    stack.append(f"{module}:*")
    return reached


def ci_entries(package_root: Path) -> dict[str, Any]:
    """The checks ``_run_rulespec_ci_impl`` runs, split into measurable and not."""
    path = package_root / "harness" / "validator_pipeline.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method = None
    for statement in tree.body:
        if isinstance(statement, ast.ClassDef) and statement.name == CI_CLASS:
            for member in statement.body:
                if isinstance(member, ast.FunctionDef) and member.name == CI_METHOD:
                    method = member
    if method is None:
        raise SystemExit(f"{CI_CLASS}.{CI_METHOD} not found in {path}")
    measurable: dict[str, dict[str, Any]] = {}
    top_level_calls: set[int] = set()
    for statement in method.body:
        call = _issue_call(statement)
        if call is not None:
            top_level_calls.add(id(call))
    unmeasurable: list[str] = []
    for node in ast.walk(method):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("extend", "append")
            and node.args
            and isinstance(node.args[0], ast.Call)
        ):
            continue
        call = node.args[0]
        name = ast.unparse(call.func)
        args = [ast.unparse(a) for a in call.args]
        kwargs = {k.arg: ast.unparse(k.value) for k in call.keywords}
        ok = (
            id(call) in top_level_calls
            and isinstance(call.func, ast.Name)
            and all(a in MEASURABLE_ARGS for a in args)
            and all(MEASURABLE_KWARGS.get(k) == v for k, v in kwargs.items())
        )
        if ok:
            measurable[name] = {"args": args, "kwargs": sorted(kwargs)}
        else:
            unmeasurable.append(name)
    return {
        "measurable": measurable,
        "unmeasurable": sorted(set(unmeasurable) - set(measurable)),
    }


def _issue_call(statement: ast.stmt) -> ast.Call | None:
    if (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Attribute)
        and isinstance(statement.value.func.value, ast.Name)
        and statement.value.func.value.id == "issues"
        and statement.value.func.attr in ("extend", "append")
        and statement.value.args
        and isinstance(statement.value.args[0], ast.Call)
    ):
        return statement.value.args[0]
    return None


def _entry_node(name: str) -> str:
    if name.startswith("self."):
        return f"{PIPELINE_MODULE}:{CI_CLASS}.{name[5:]}"
    return f"{PIPELINE_MODULE}:{name}"


def _file_changes(base_root: Path, head_root: Path) -> list[str]:
    """Non-Python package files and dependency files that differ."""

    def files(root: Path) -> dict[str, bytes]:
        found = {
            path.relative_to(root.parent.parent).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix not in (".py", ".pyc")
            and "__pycache__" not in path.parts
        }
        for name in DEPENDENCY_FILES:
            path = root.parent.parent / name
            if path.is_file():
                found[name] = path.read_bytes()
        return found

    base, head = files(base_root), files(head_root)
    return sorted(k for k in set(base) | set(head) if base.get(k) != head.get(k))


def select(base_root: Path, head_root: Path) -> dict[str, Any]:
    graphs = (build_graph(base_root), build_graph(head_root))
    changed = changed_nodes(*graphs)
    base_entries = ci_entries(base_root)
    head_entries = ci_entries(head_root)
    entries = sorted(set(base_entries["measurable"]) | set(head_entries["measurable"]))
    entry_nodes = frozenset(_entry_node(name) for name in entries)
    bindings = {f"{PIPELINE_MODULE}:{name}" for name in CONTEXT_BINDINGS}
    measurable_set: set[str] = set()
    unmeasured_checks: set[str] = set()
    for name in entries:
        closure = forward_closure({_entry_node(name)}, graphs)
        one_sided = (name in base_entries["measurable"]) != (
            name in head_entries["measurable"]
        )
        if closure & bindings:
            # The check reads the corpus or dependency-root binding that only
            # a full validate sets up: the scan cannot run it faithfully.
            if closure & changed or one_sided:
                unmeasured_checks.add(name)
        elif one_sided and all(_entry_node(name) in graph for graph in graphs):
            # Measurable on one side only while the function exists on both
            # (its arguments changed, or CI now calls it another way):
            # scanning one side would report every finding as gained or lost.
            unmeasured_checks.add(name)
        elif closure & changed or one_sided:
            measurable_set.add(name)
    measurable = sorted(measurable_set)
    # Everything else that decides a waiver outcome: the CI method and its
    # callers up to ``validate`` (other checks, post-filters, wrappers) and
    # the waiver commands' outcome code. The measured checks are not entered,
    # so a change counts here only when unmeasured code can reach it.
    unmeasured = sorted(
        key
        for key in forward_closure(UNMEASURED_ROOTS, graphs, entry_nodes) & changed
        if not key.endswith(":*")
    )
    # The canonicalization code, without the pipeline it is fed from (that
    # is the subject of the two lists above).
    pipeline_nodes = frozenset(
        key
        for graph in graphs
        for key in graph
        if key.startswith(f"{PIPELINE_MODULE}:")
    ) | {f"{PIPELINE_MODULE}:*"}
    fingerprint_code = sorted(
        key
        for key in forward_closure(FINGERPRINT_SINKS, graphs, pipeline_nodes) & changed
        if not key.endswith(":*")
    )
    file_changes = _file_changes(base_root, head_root)
    entry_list_changed = f"{PIPELINE_MODULE}:{CI_CLASS}.{CI_METHOD}" in changed
    changed_display = sorted(k for k in changed if not k.endswith(":*"))
    run = bool(measurable)
    if run:
        reason = f"verifier change reaches {len(measurable)} measurable check(s)"
    elif unmeasured or unmeasured_checks or fingerprint_code or file_changes:
        reason = "the change reaches only code or files this job cannot measure"
    else:
        reason = "the changed code is not reachable from RuleSpec validation or the waiver fingerprint"
    return {
        "schema": SCHEMA,
        "run_scan": run,
        "reason": reason,
        "changed_definitions": changed_display,
        "measurable_checks": measurable,
        "unmeasured_reach": unmeasured,
        "unmeasured_checks": sorted(unmeasured_checks),
        "ci_entry_list_changed": entry_list_changed,
        "fingerprint_code_reached": fingerprint_code,
        "file_changes": file_changes,
        "base_measurable": base_entries["measurable"],
        "head_measurable": head_entries["measurable"],
    }


# --------------------------------------------------------------------------
# scan
# --------------------------------------------------------------------------


def stored_modules(root: Path) -> list[str]:
    """Module files the shared validator selects with ``validate-roots: auto``."""
    files: list[str] = []
    for jurisdiction in sorted(p for p in root.iterdir() if p.is_dir()):
        if not JURISDICTION_RE.match(jurisdiction.name):
            continue
        for content in CONTENT_DIRS:
            base = jurisdiction / content
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                rel = path.relative_to(root).as_posix()
                if not path.is_file() or path.suffix not in (".yaml", ".yml"):
                    continue
                if path.name.endswith((".test.yaml", ".test.yml")):
                    continue
                if "/programs/" in f"/{rel}":
                    continue
                files.append(rel)
    return files


_SCAN_STATE: dict[str, Any] = {}


def _scan_init(
    src: str, root: str, checks: list[str], signatures: Mapping[str, Any]
) -> None:
    sys.path.insert(0, src)
    import importlib

    pipeline = importlib.import_module(PIPELINE_MODULE)
    module_file = Path(pipeline.__file__).resolve()
    if not module_file.is_relative_to(Path(src).resolve()):
        raise SystemExit(f"{PIPELINE_MODULE} loaded from {module_file}, not from {src}")
    loaded = {}
    for name in checks:
        function = getattr(pipeline, name, None)
        if not callable(function):
            # A selected check that does not load would read as "no drift".
            raise SystemExit(f"{PIPELINE_MODULE} has no callable {name}")
        loaded[name] = (function, signatures[name])
    # CI keeps only blocking issues for the waiver outcome; apply the same
    # partition, from the tree under test, when the tree has one.
    try:
        partition = importlib.import_module(
            "axiom_encode.checks"
        ).partition_by_enforcement
    except (ImportError, AttributeError):
        partition = None
    signal.signal(signal.SIGALRM, _on_alarm)
    _SCAN_STATE.update(
        root=Path(root),
        checks=loaded,
        module_file=str(module_file),
        partition=partition,
    )


def _scan_one(rel: str) -> list[dict[str, Any]]:
    root: Path = _SCAN_STATE["root"]
    partition = _SCAN_STATE["partition"]
    path = root / rel
    content = path.read_text(encoding="utf-8")
    values = {
        "content": content,
        "rules_file": path,
        "policy_repo_path": root / rel.split("/", 1)[0],
    }
    rows = []
    for name, (function, signature) in _SCAN_STATE["checks"].items():
        args = [values[a] for a in signature["args"]]
        kwargs = {k: values[k] for k in signature["kwargs"]}
        typed: list[str] = []
        started = time.monotonic()
        overrun = f"{UNMEASURED_MARK} exceeded {CHECK_SECONDS} s>"
        try:
            signal.alarm(CHECK_SECONDS)
            try:
                raw = list(function(*args, **kwargs))
                if partition is not None:
                    raw = list(partition(raw)[0])
            finally:
                # Cleared before any handler below runs; an alarm that fires
                # in this block still lands in the outer handler.
                signal.alarm(0)
            issues = [str(issue) for issue in raw]
            typed = [str(getattr(issue, "check", "") or "") for issue in raw]
        except _Overrun:
            issues = [overrun]
        except Exception as exc:
            issues = [
                f"{UNMEASURED_MARK} raised {type(exc).__name__}: {str(exc)[:200]}>"
            ]
        # Also by the clock: a check may swallow the alarm in a broad handler.
        if time.monotonic() - started >= CHECK_SECONDS:
            issues, typed = [overrun], []
        if issues:
            row = {
                "file": rel,
                "check": name,
                "issues": [_scrub(i, root) for i in issues],
            }
            if any(typed):
                row["typed"] = typed
            rows.append(row)
    return rows


class _Overrun(BaseException):
    """Not an ``Exception``, so a check's ``except Exception`` cannot catch it."""


def _on_alarm(_signum, _frame):
    raise _Overrun()


def _scrub(text: str, root: Path) -> str:
    return text.replace(str(root.resolve()), "<root>").replace(str(root), "<root>")


def scan(
    src: Path, root: Path, plan: Mapping[str, Any], side: str, out: Path, workers: int
) -> dict[str, Any]:
    if not ROOT_NAME_RE.match(root.name):
        # The checks refuse a checkout that is not named like the country
        # repository, and every refusal would read as "not measured".
        raise SystemExit(
            f"the rulespec checkout must be named rulespec-<country>: {root}"
        )
    signatures = plan[f"{side}_measurable"]
    checks = [c for c in plan["measurable_checks"] if c in signatures]
    files = stored_modules(root)
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    if checks:
        # Load and check the tree in this process first: a pool initializer
        # that fails would only be restarted.
        _scan_init(str(src), str(root), checks, signatures)
        if workers > 1:
            import multiprocessing

            context = multiprocessing.get_context("spawn")
            with context.Pool(
                workers, _scan_init, (str(src), str(root), checks, signatures)
            ) as pool:
                for result in pool.imap(_scan_one, files, chunksize=32):
                    rows.extend(result)
        else:
            for rel in files:
                rows.extend(_scan_one(rel))
    rows.sort(key=lambda r: (r["file"], r["check"]))
    summary = {
        "side": side,
        "files": len(files),
        "jurisdictions": len({f.split("/", 1)[0] for f in files}),
        "checks": checks,
        "seconds": round(time.monotonic() - started, 1),
    }
    with out.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"summary": summary}) + "\n")
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return summary


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------


def _read_scan(
    path: Path, typed: dict[tuple[str, str, str], str] | None = None
) -> tuple[dict[str, Any], dict[str, dict[str, list[str]]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    summary = json.loads(lines[0])["summary"]
    findings: dict[str, dict[str, list[str]]] = {}
    for line in lines[1:]:
        row = json.loads(line)
        findings.setdefault(row["file"], {})[row["check"]] = row["issues"]
        if typed is not None:
            for text, check_id in zip(row["issues"], row.get("typed", ())):
                if check_id:
                    typed[(row["file"], row["check"], text)] = check_id
    return summary, findings


def declared_rule_names(text: str) -> set[str]:
    try:
        import yaml

        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        document = yaml.load(text, Loader=loader)
    except Exception:
        return set()
    names: set[str] = set()
    rules = document.get("rules") if isinstance(document, dict) else None
    if isinstance(rules, list):
        for rule in rules:
            if isinstance(rule, dict) and isinstance(rule.get("name"), str):
                names.add(rule["name"])
    return names


def finding_key(check: str, message: str, rules: set[str]) -> tuple[str, str, str]:
    """(check, rule, template) of one finding.

    The rule is the first backticked token that names a rule of the module. A
    finding that names no rule keeps its message template (backticked tokens
    and numbers blanked), so two unrelated findings of one check never share a
    key; a wording change of such a finding then counts as a changed finding
    set, the strict reading.
    """
    for token in BACKTICK_RE.findall(message):
        if token in rules:
            return (check, token, "")
    template = re.sub(r"\d+", "#", BACKTICK_RE.sub("`…`", " ".join(message.split())))
    return (check, "", template)


def _key(rel, check, text, rules, typed) -> tuple[str, str, str, str]:
    # The typed check id keeps two findings on one rule apart.
    return (*finding_key(check, text, rules), typed.get((rel, check, text), ""))


def load_waivers(ledger: Path | None) -> dict[str, str]:
    if ledger is None or not ledger.is_file():
        return {}
    import yaml

    document = yaml.safe_load(ledger.read_text(encoding="utf-8")) or {}
    waivers: dict[str, str] = {}
    for path, record in (document.get("validate_failures") or {}).items():
        if isinstance(record, dict) and isinstance(record.get("active"), dict):
            waivers[str(path)] = str(record["active"].get("fingerprint", ""))
    return waivers


def load_pending(pending: Path | None) -> dict[str, str]:
    """``modules.<path>.fingerprint`` of the pending fingerprint file."""
    if pending is None or not pending.is_file():
        return {}
    document = json.loads(pending.read_text(encoding="utf-8"))
    modules = document.get("modules") if isinstance(document, dict) else None
    if not isinstance(modules, dict):
        raise SystemExit(f"{pending}: no 'modules' mapping")
    return {
        str(path): str(record.get("fingerprint", ""))
        for path, record in modules.items()
        if isinstance(record, dict)
    }


def _one_line(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MESSAGE_LIMIT else text[: MESSAGE_LIMIT - 1] + "…"


def _measured(checks: Mapping[str, list[str]], skip: set[str]) -> dict[str, list[str]]:
    """The findings of the checks that were measured on both sides."""
    return {check: issues for check, issues in checks.items() if check not in skip}


def _waiver_state(
    rel: str, waivers: Mapping[str, str], pending: Mapping[str, str]
) -> str:
    if rel in waivers:
        return "active"
    return "pending only" if rel in pending else "none"


def compare(
    base_scan: Path,
    head_scan: Path,
    root: Path,
    plan: Mapping[str, Any],
    ledger: Path | None,
    pending: Path | None,
) -> dict[str, Any]:
    typed: dict[tuple[str, str, str], str] = {}
    base_summary, base = _read_scan(base_scan, typed)
    head_summary, head = _read_scan(head_scan, typed)
    unmeasured_pairs = sorted(
        {
            (rel, check)
            for side in (base, head)
            for rel, checks in side.items()
            for check, issues in checks.items()
            if any(text.startswith(UNMEASURED_MARK) for text in issues)
        }
    )
    waivers = load_waivers(ledger)
    pending_records = load_pending(pending)
    gained: list[dict[str, Any]] = []
    lost: list[dict[str, Any]] = []
    cleared: list[dict[str, Any]] = []
    moved: list[dict[str, Any]] = []
    changed_files = 0
    for rel in sorted(set(base) | set(head)):
        # A pair that was not measured is listed under "Not measured" only;
        # its marker text is no finding.
        skip = {check for (path, check) in unmeasured_pairs if path == rel}
        before = _measured(base.get(rel, {}), skip)
        after = _measured(head.get(rel, {}), skip)
        if before == after:
            continue
        changed_files += 1
        state = _waiver_state(rel, waivers, pending_records)
        before_texts = Counter((c, t) for c, issues in before.items() for t in issues)
        after_texts = Counter((c, t) for c, issues in after.items() for t in issues)
        rules = declared_rule_names((root / rel).read_text(encoding="utf-8"))
        before_keys = Counter(
            _key(rel, c, t, rules, typed) for (c, t) in before_texts.elements()
        )
        after_keys = Counter(
            _key(rel, c, t, rules, typed) for (c, t) in after_texts.elements()
        )
        new_keys = after_keys - before_keys
        gone_keys = before_keys - after_keys
        for check, text in (after_texts - before_texts).elements():
            key = _key(rel, check, text, rules, typed)
            if new_keys[key] > 0:
                new_keys[key] -= 1
                gained.append(
                    {
                        "file": rel,
                        "check": check,
                        "rule": key[1],
                        "message": _one_line(text),
                        "waiver": state,
                    }
                )
        for check, text in (before_texts - after_texts).elements():
            key = _key(rel, check, text, rules, typed)
            if gone_keys[key] > 0:
                gone_keys[key] -= 1
                lost.append(
                    {
                        "file": rel,
                        "check": check,
                        "rule": key[1],
                        "message": _one_line(text),
                        "waiver": state,
                    }
                )
        if before_texts and not after_texts:
            cleared.append({"file": rel, "waiver": state})
        if after_keys != before_keys:
            kind = "finding set changed"
        elif after_texts != before_texts:
            kind = "text only"
        else:
            # Same texts in another order. The outcome's ``error`` field is the
            # validator's first issue, so this moves the fingerprint when a
            # measured check emits that first issue.
            kind = "text only (order)"
        for record, fingerprints in (("ledger", waivers), ("pending", pending_records)):
            if rel in fingerprints:
                moved.append(
                    {
                        "file": rel,
                        "record": record,
                        "kind": kind,
                        "fingerprint": fingerprints[rel],
                    }
                )
    counts = {
        "files_scanned": head_summary["files"],
        "jurisdictions": head_summary["jurisdictions"],
        "checks_measured": len(plan["measurable_checks"]),
        "files_with_any_change": changed_files,
        "findings_gained": len(gained),
        "files_gaining": len({g["file"] for g in gained}),
        "findings_gained_unwaived": sum(1 for g in gained if g["waiver"] != "active"),
        "files_gaining_unwaived": len(
            {g["file"] for g in gained if g["waiver"] != "active"}
        ),
        "findings_lost": len(lost),
        "files_clearing_all_measured_findings": len(cleared),
        "waiver_fingerprints_moved": sum(1 for m in moved if m["record"] == "ledger"),
        "moved_finding_set_changed": sum(
            1
            for m in moved
            if m["record"] == "ledger" and m["kind"] == "finding set changed"
        ),
        "moved_text_only": sum(
            1
            for m in moved
            if m["record"] == "ledger" and m["kind"].startswith("text only")
        ),
        "pending_fingerprints_moved": sum(1 for m in moved if m["record"] == "pending"),
        "module_checks_not_measured": len(unmeasured_pairs),
        "scan_seconds_base": base_summary["seconds"],
        "scan_seconds_head": head_summary["seconds"],
    }
    return {
        "schema": SCHEMA,
        "counts": counts,
        "gained": gained,
        "lost": lost,
        "cleared": cleared,
        "moved": moved,
        "not_measured": [{"file": f, "check": c} for f, c in unmeasured_pairs],
    }


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------


def render(
    plan: Mapping[str, Any], result: Mapping[str, Any] | None, inputs: Mapping[str, str]
) -> str:
    out: list[str] = ["## Verifier drift on stored RuleSpec (report only)", ""]
    out.append("This job never fails the pull request because of the drift it reports.")
    out.append("")
    out.append("**Pinned inputs**")
    for key, value in inputs.items():
        out.append(f"- {key}: `{value}`")
    out.append(
        "- corpus: not used (only checks that read the module text and the checkout run)"
    )
    out.append("- engine: not used")
    out.append("")
    if not plan["run_scan"]:
        out.append(f"**Skipped:** {plan['reason']}.")
    elif result is None:
        out.append("**The scan did not finish.** See the job log; no drift result.")
    _not_measured(out, plan)
    if result is None:
        _changed(out, plan)
        return "\n".join(out) + "\n"
    c = result["counts"]
    out += ["", "### Counts", ""]
    out.append("| Measure | Count |")
    out.append("|---|---|")
    for key in COUNT_ORDER:
        out.append(f"| {key.replace('_', ' ')} | {c[key]} |")
    if c["module_checks_not_measured"]:
        shown = result["not_measured"][:10]
        out += [
            "",
            f"**Not measured on {c['module_checks_not_measured']} module and check "
            "pair(s)**: the check raised or overran there (on either side), so its "
            "drift on those modules is unknown. For example: "
            + ", ".join(f"`{x['file']}` ({x['check']})" for x in shown),
        ]
    elif c["files_with_any_change"] == 0:
        out += ["", "**No drift** in the measured checks."]
    _table(
        out,
        "(a) Modules that gain a finding",
        ["File", "Check", "Rule", "Waiver", "Message"],
        [
            [
                g["file"],
                g["check"],
                g["rule"] or "-",
                g["waiver"] if g["waiver"] != "none" else "**none**",
                g["message"],
            ]
            for g in result["gained"]
        ],
    )
    _table(
        out,
        "(b) Modules that lose every measured finding (a waiver here may go stale)",
        ["File", "Waiver"],
        [[x["file"], x["waiver"]] for x in result["cleared"]],
    )
    _table(
        out,
        "(b') Findings lost",
        ["File", "Check", "Rule", "Waiver", "Message"],
        [
            [x["file"], x["check"], x["rule"] or "-", x["waiver"], x["message"]]
            for x in result["lost"]
        ],
    )
    _table(
        out,
        "(c) Waiver fingerprints that move (ledger and pending records)",
        ["File", "Record", "Class", "Recorded fingerprint"],
        [
            [m["file"], m["record"], m["kind"], m["fingerprint"][:19] + "…"]
            for m in result["moved"]
        ],
    )
    _changed(out, plan)
    return "\n".join(out) + "\n"


def _not_measured(out: list[str], plan: Mapping[str, Any]) -> None:
    out += [
        "",
        f"Measured checks: {', '.join(f'`{c}`' for c in plan['measurable_checks']) or 'none'}.",
    ]
    notes = []
    if plan.get("unmeasured_checks"):
        notes.append(
            "checks whose code changed but that need the corpus, dependency "
            "roots or arguments this job cannot supply: "
            + ", ".join(f"`{c}`" for c in plan["unmeasured_checks"])
        )
    if plan["unmeasured_reach"]:
        shown = plan["unmeasured_reach"][:15]
        more = len(plan["unmeasured_reach"]) - len(shown)
        notes.append(
            "changed code that RuleSpec CI or the waiver commands can also reach "
            "through code this job does not run (engine, corpus, other checks, "
            "pipeline wrappers, companion tests): "
            + ", ".join(f"`{c}`" for c in shown)
            + (f" and {more} more" if more > 0 else "")
        )
    if plan["ci_entry_list_changed"]:
        notes.append(f"the check list of `{CI_METHOD}` itself")
    if plan["fingerprint_code_reached"]:
        notes.append(
            "**the waiver fingerprint code** (every waiver fingerprint can move): "
            + ", ".join(f"`{c}`" for c in plan["fingerprint_code_reached"])
        )
    if plan["file_changes"]:
        notes.append(
            "changed data or dependency files (both trees run with the head's "
            "dependencies): " + ", ".join(f"`{c}`" for c in plan["file_changes"][:15])
        )
    if notes:
        out += ["", "**Not measured.** The change also reaches:"]
        out += [f"- {n}" for n in notes]


def _changed(out: list[str], plan: Mapping[str, Any]) -> None:
    shown = plan["changed_definitions"][:30]
    more = len(plan["changed_definitions"]) - len(shown)
    out += ["", "<details><summary>Changed definitions</summary>", ""]
    out += [f"- `{k}`" for k in shown]
    if more > 0:
        out.append(f"- and {more} more")
    out += ["", "</details>"]


def _table(
    out: list[str], title: str, header: list[str], rows: list[list[str]]
) -> None:
    out += ["", f"### {title}", ""]
    if not rows:
        out.append("None.")
        return
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "---|" * len(header))
    for row in rows:
        out.append(
            "| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |"
        )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select")
    p.add_argument("--base-src", type=Path, required=True)
    p.add_argument("--head-src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("scan")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--side", choices=("base", "head"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p = sub.add_parser("compare")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--ledger", type=Path)
    p.add_argument("--pending", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("render")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--result", type=Path)
    p.add_argument(
        "--input",
        action="append",
        default=[],
        help="name=value, shown as a pinned input",
    )
    args = parser.parse_args(argv)

    if args.command == "select":
        plan = select(args.base_src.resolve(), args.head_src.resolve())
        args.out.write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(plan["reason"])
    elif args.command == "scan":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        summary = scan(
            args.src.resolve(),
            args.root.resolve(),
            plan,
            args.side,
            args.out,
            args.workers,
        )
        print(json.dumps(summary))
    elif args.command == "compare":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        result = compare(
            args.base, args.head, args.root.resolve(), plan, args.ledger, args.pending
        )
        args.out.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(result["counts"]))
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        result = (
            json.loads(args.result.read_text(encoding="utf-8")) if args.result else None
        )
        inputs = dict(item.split("=", 1) for item in args.input)
        sys.stdout.write(render(plan, result, inputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
