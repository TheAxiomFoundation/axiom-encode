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
JURISDICTION_RE = re.compile(r"^[a-z]{2}(-[a-z0-9-]+)*$")
CONTENT_DIRS = ("statutes", "regulations", "policies", "legislation")
BACKTICK_RE = re.compile(r"`([^`\n]+)`")
MESSAGE_LIMIT = 220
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
        top_imports = _imports_in(
            ast.Module(
                body=[
                    s for s in tree.body if isinstance(s, (ast.Import, ast.ImportFrom))
                ],
                type_ignores=[],
            ),
            module,
            is_package,
        )
        defined = module_names.setdefault(module, set())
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

    nodes: dict[str, _Node] = {}
    for key, (module, tree, _name, is_package, top_imports, owner) in raw.items():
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
        refs.discard(key)
        nodes[key] = _Node(key, ast.dump(tree, include_attributes=False), refs)
    return nodes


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


def forward_closure(
    seeds: Iterable[str], graphs: Iterable[Mapping[str, _Node]]
) -> set[str]:
    graphs = list(graphs)
    reached: set[str] = set()
    stack = list(seeds)
    while stack:
        key = stack.pop()
        if key in reached:
            continue
        reached.add(key)
        for graph in graphs:
            node = graph.get(key)
            if node is not None:
                stack.extend(node.refs - reached)
        module, _, name = key.partition(":")
        if name == "*":
            for graph in graphs:
                stack.extend(
                    k for k in graph if k.startswith(f"{module}:") and k not in reached
                )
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


def select(base_root: Path, head_root: Path) -> dict[str, Any]:
    base_graph = build_graph(base_root)
    head_graph = build_graph(head_root)
    changed = changed_nodes(base_graph, head_graph)
    reached = reverse_closure(changed, (base_graph, head_graph))
    base_entries = ci_entries(base_root)
    head_entries = ci_entries(head_root)

    def entry_reached(
        name: str, graph: Mapping[str, _Node], entries: Mapping[str, Any]
    ) -> bool:
        if _entry_node(name) in reached:
            return True
        # An entry imported into validator_pipeline: match the defining node
        # by name in any module (over-selection only costs scan time).
        return any(node_key.endswith(f":{name}") for node_key in reached)

    measurable = sorted(
        {
            name
            for entries, graph in (
                (base_entries, base_graph),
                (head_entries, head_graph),
            )
            for name in entries["measurable"]
            if entry_reached(name, graph, entries)
        }
        | (set(head_entries["measurable"]) ^ set(base_entries["measurable"]))
    )
    unmeasurable = sorted(
        {
            name
            for entries, graph in (
                (base_entries, base_graph),
                (head_entries, head_graph),
            )
            for name in entries["unmeasurable"]
            if entry_reached(name, graph, entries)
        }
        | (set(head_entries["unmeasurable"]) ^ set(base_entries["unmeasurable"]))
    )
    ci_node = f"{PIPELINE_MODULE}:{CI_CLASS}.{CI_METHOD}"
    # Methods reached only because they call the CI method are not drift.
    callers = reverse_closure({ci_node}, (base_graph, head_graph))
    pipeline_other = sorted(
        key.partition(":")[2]
        for key in reached - callers
        if key.startswith(f"{PIPELINE_MODULE}:{CI_CLASS}.")
        and f"self.{key.partition(':')[2].split('.', 1)[1]}" not in unmeasurable
    )
    entry_list_changed = f"{PIPELINE_MODULE}:{CI_CLASS}.{CI_METHOD}" in changed
    fingerprint_code = sorted(
        key
        for key in forward_closure(FINGERPRINT_SINKS, (base_graph, head_graph))
        & changed
    )
    changed_display = sorted(k for k in changed if not k.endswith(":*"))
    run = bool(measurable)
    if run:
        reason = f"verifier change reaches {len(measurable)} measurable check(s)"
    elif unmeasurable or pipeline_other or fingerprint_code or entry_list_changed:
        reason = "verifier change reaches only code this job cannot measure (see below)"
    else:
        reason = (
            "no RuleSpec CI check or fingerprint code is reached by the changed code"
        )
    return {
        "schema": SCHEMA,
        "run_scan": run,
        "reason": reason,
        "changed_definitions": changed_display,
        "measurable_checks": measurable,
        "unmeasurable_checks": unmeasurable,
        "unmeasured_pipeline_code": pipeline_other,
        "ci_entry_list_changed": entry_list_changed,
        "fingerprint_code_reached": fingerprint_code,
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
    loaded = {}
    for name in checks:
        function = getattr(pipeline, name, None)
        if function is not None and name in signatures:
            loaded[name] = (function, signatures[name])
    module_file = Path(pipeline.__file__).resolve()
    if not module_file.is_relative_to(Path(src).resolve()):
        raise SystemExit(f"{PIPELINE_MODULE} loaded from {module_file}, not from {src}")
    _SCAN_STATE.update(root=Path(root), checks=loaded, module_file=str(module_file))


def _scan_one(rel: str) -> list[dict[str, Any]]:
    root: Path = _SCAN_STATE["root"]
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
        try:
            issues = [str(issue) for issue in function(*args, **kwargs)]
        except Exception as exc:  # recorded as a finding of its own
            issues = [f"<check raised {type(exc).__name__}>"]
        if issues:
            rows.append(
                {
                    "file": rel,
                    "check": name,
                    "issues": [_scrub(i, root) for i in issues],
                }
            )
    return rows


def _scrub(text: str, root: Path) -> str:
    return text.replace(str(root.resolve()), "<root>").replace(str(root), "<root>")


def scan(
    src: Path, root: Path, plan: Mapping[str, Any], side: str, out: Path, workers: int
) -> dict[str, Any]:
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


def _read_scan(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, list[str]]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    summary = json.loads(lines[0])["summary"]
    findings: dict[str, dict[str, list[str]]] = {}
    for line in lines[1:]:
        row = json.loads(line)
        findings.setdefault(row["file"], {})[row["check"]] = row["issues"]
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


def finding_key(check: str, message: str, rules: set[str]) -> tuple[str, str]:
    """(check, rule): the first backticked token that names a rule of the module."""
    for token in BACKTICK_RE.findall(message):
        if token in rules:
            return (check, token)
    return (check, "")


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


def load_pending(pending: Path | None) -> set[str]:
    if pending is None or not pending.is_file():
        return set()
    try:
        document = json.loads(pending.read_text(encoding="utf-8"))
    except ValueError:
        return set()
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(key, str) and key.endswith((".yaml", ".yml")):
                    found.add(key)
                if key == "path" and isinstance(item, str):
                    found.add(item)
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(document)
    return found


def _one_line(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MESSAGE_LIMIT else text[: MESSAGE_LIMIT - 1] + "…"


def compare(
    base_scan: Path,
    head_scan: Path,
    root: Path,
    plan: Mapping[str, Any],
    ledger: Path | None,
    pending: Path | None,
) -> dict[str, Any]:
    base_summary, base = _read_scan(base_scan)
    head_summary, head = _read_scan(head_scan)
    waivers = load_waivers(ledger)
    pending_paths = load_pending(pending)
    gained: list[dict[str, Any]] = []
    lost: list[dict[str, Any]] = []
    cleared: list[dict[str, Any]] = []
    moved: list[dict[str, Any]] = []
    changed_files = 0
    for rel in sorted(set(base) | set(head)):
        before = base.get(rel, {})
        after = head.get(rel, {})
        before_texts = Counter((c, t) for c, issues in before.items() for t in issues)
        after_texts = Counter((c, t) for c, issues in after.items() for t in issues)
        if before_texts == after_texts:
            continue
        changed_files += 1
        rules = declared_rule_names((root / rel).read_text(encoding="utf-8"))
        before_keys = Counter(
            finding_key(c, t, rules) for (c, t) in before_texts.elements()
        )
        after_keys = Counter(
            finding_key(c, t, rules) for (c, t) in after_texts.elements()
        )
        new_keys = after_keys - before_keys
        gone_keys = before_keys - after_keys
        waived = rel in waivers
        for check, text in (after_texts - before_texts).elements():
            key = finding_key(check, text, rules)
            if new_keys[key] > 0:
                new_keys[key] -= 1
                gained.append(
                    {
                        "file": rel,
                        "check": check,
                        "rule": key[1],
                        "message": _one_line(text),
                        "waived": waived,
                        "pending": rel in pending_paths,
                    }
                )
        for check, text in (before_texts - after_texts).elements():
            key = finding_key(check, text, rules)
            if gone_keys[key] > 0:
                gone_keys[key] -= 1
                lost.append(
                    {
                        "file": rel,
                        "check": check,
                        "rule": key[1],
                        "message": _one_line(text),
                        "waived": waived,
                    }
                )
        if before_texts and not after_texts:
            cleared.append({"file": rel, "waived": waived})
        if waived:
            finding_set_changed = (after_keys - before_keys) or (
                before_keys - after_keys
            )
            moved.append(
                {
                    "file": rel,
                    "kind": "finding set changed"
                    if finding_set_changed
                    else "text only",
                    "fingerprint": waivers[rel],
                }
            )
    counts = {
        "files_scanned": head_summary["files"],
        "jurisdictions": head_summary["jurisdictions"],
        "checks_measured": len(plan["measurable_checks"]),
        "files_with_any_change": changed_files,
        "findings_gained": len(gained),
        "files_gaining": len({g["file"] for g in gained}),
        "findings_gained_unwaived": sum(1 for g in gained if not g["waived"]),
        "files_gaining_unwaived": len({g["file"] for g in gained if not g["waived"]}),
        "findings_lost": len(lost),
        "files_clearing_all_measured_findings": len(cleared),
        "waiver_fingerprints_moved": len(moved),
        "moved_finding_set_changed": sum(
            1 for m in moved if m["kind"] == "finding set changed"
        ),
        "moved_text_only": sum(1 for m in moved if m["kind"] == "text only"),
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
    if not (result["gained"] or result["lost"] or result["moved"]):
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
                "active"
                if g["waived"]
                else ("pending only" if g["pending"] else "**none**"),
                g["message"],
            ]
            for g in result["gained"]
        ],
    )
    _table(
        out,
        "(b) Modules that lose every measured finding (a waiver here may go stale)",
        ["File", "Waiver"],
        [[x["file"], "active" if x["waived"] else "none"] for x in result["cleared"]],
    )
    _table(
        out,
        "(b') Findings lost",
        ["File", "Check", "Rule", "Waiver", "Message"],
        [
            [
                x["file"],
                x["check"],
                x["rule"] or "-",
                "active" if x["waived"] else "none",
                x["message"],
            ]
            for x in result["lost"]
        ],
    )
    _table(
        out,
        "(c) Waiver fingerprints that move",
        ["File", "Class", "Recorded fingerprint"],
        [[m["file"], m["kind"], m["fingerprint"][:19] + "…"] for m in result["moved"]],
    )
    _changed(out, plan)
    return "\n".join(out) + "\n"


def _not_measured(out: list[str], plan: Mapping[str, Any]) -> None:
    out += [
        "",
        f"Measured checks: {', '.join(f'`{c}`' for c in plan['measurable_checks']) or 'none'}.",
    ]
    notes = []
    if plan["unmeasurable_checks"]:
        notes.append(
            "checks that need the engine, the corpus or pipeline state: "
            + ", ".join(f"`{c}`" for c in plan["unmeasurable_checks"])
        )
    if plan["unmeasured_pipeline_code"]:
        shown = plan["unmeasured_pipeline_code"][:15]
        more = len(plan["unmeasured_pipeline_code"]) - len(shown)
        notes.append(
            "other pipeline code: "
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
