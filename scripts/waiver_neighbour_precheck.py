#!/usr/bin/env python3
"""Refuse new RuleSpec modules that change the validation outcome of another module.

A merge-queue train of rulespec-us failed because one new module,
``us/statutes/26/32/e.yaml``, moved the waiver fingerprint of
``us/statutes/26/32.yaml`` (the parent's child walk reported "Child fragment
re-encoded"). The promotion lane cannot carry a ledger change, so this defect
must be found before a candidate is signed. This script finds it locally.

It is a pre-check. The merge-queue waiver audit stays the complete check.

Run it with the Python interpreter of the encoder that the tree pins in
``.axiom/workflow-toolchain.toml`` (``axiom_encode_version`` and
``axiom_encode_ref``). The script refuses any other encoder, and any composer
checkout other than ``axiom_compose_ref``. Fingerprints bind the tree's
``axiom_rules_engine_ref``.

Modes
-----
``check``  one base tree and one candidate tree (both directories named
           ``rulespec-us``; the candidate adds files to the base).
``train``  staged groups (JSON list of ``{"short", "base", "head"}``) from one
           rulespec-us repository. The default run puts the added files of
           every group on one combined tree on ``--train-base`` (a commit
           such as the current main, or ``group-base``), so effects between
           groups and modules that landed since the groups were built are
           seen. ``--each-group`` also checks each group alone,
           ``--prefixes`` each cumulative prefix in staged order, and
           ``--leave-one-out`` the train without each group (what lands when
           the queue removes an entry).

What is fingerprinted (each run fails closed)
---------------------------------------------
1. Every new module, on the candidate. A new module must pass.
2. Every module that the waiver scope selector selects, over all modules and
   ledger paths of the tree, for any reason other than "validation searches
   changed module": a changed module or companion, a module whose validation
   reads a changed path, a module whose read set could not be established,
   and any reason kind this script does not know. The selector runs in
   ``--selector-python`` (default: the pinned encoder), which must not be
   older than the pinned encoder.
3. Static reader classes, computed by this script with the pinned encoder:
     ancestor     ``<dir>.yaml`` above a new module (child walks);
     sibling      every module in its directory (rule name collision check);
     descendant   every module below ``<new module>/``;
     section      every module of its statute or regulation section, in every
                  jurisdiction (same-section imports and output terms);
     upstream     every module with an executable rule of the same name and
                  executable signature (placement index of the whole tree);
     mention      every module whose text contains the new module's path or
                  the path of a directory that the change creates (a directory
                  counts as an existing import or citation target);
     closure      every module whose import closure (module and companion
                  target strings, any depth) reaches a new module or a
                  mention module;
     citation     for a new statute module, every statute module whose text
                  has its section number as a token; for a new CFR module,
                  every module whose text has ``<part>.<section>`` as a token
                  (statute placeholder and cross-statute definition checks);
     composition  every composition module (its validation reads the closure
                  of every module).
4. The reader-site guard: the script parses the pinned encoder's validator
   module, the package modules it imports directly and a few more, and
   refuses when a directory scan (or, in the validator module, an existence
   check of a path) appears in a function that ``REVIEWED_SITES`` does not
   list, when the source of a listed function changed since review (a re-pin
   refuses until the table is reviewed again), or when a function that is
   reviewed as not called by validation gets called.
5. A run that would fingerprint no existing module refuses.

Verdict per fingerprinted module
--------------------------------
new module            must pass on the candidate.
active waiver         candidate fingerprint equals the ledger fingerprint
                      (``--compare ledger``, default; the base must also equal
                      it) or equals the base fingerprint (``--compare base``,
                      for a corpus checkout that is not the ledger's).
passing on the base   must pass on the candidate.
failing, no waiver    the candidate fingerprint must equal the base one.
A missing fingerprint, a failed run, or a module missing from the output
refuses. Exit 0 = PASS, 1 = REFUSE, 2 = tool error (also a refusal).

Fingerprints run in parallel (``--jobs``), in chunks of modules per process
(``--chunk``), cheap direct readers first and compositions last. The first
refusal stops the run (no later result can turn it into a pass); pass
``--complete`` to fingerprint every reader anyway. Each result is cached under
``<out>/cache`` by tree identity (base commit, added bytes, toolchain, inputs
and the runner code) and module, and each analysis by tree, encoder checkout
and script bytes, so a second run with the same ``--out`` resumes.

Inputs that change the validator are refused unless accepted explicitly and
are written to the report: ``--preload`` needs ``--allow-preload``; ``--env``
values are recorded. Empty directories under the RuleSpec roots refuse (git
cannot see them, but the validator counts a directory as a source).

Known limits: the guard reads only the guarded files; a scan elsewhere in the
encoder is not seen. A path that a reader computes from text in a form that
the mention and citation screens do not match (for example a citation in
words) is not covered. The merge-queue audit stays the complete check.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import hashlib
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "axiom-encode/waiver-neighbour-precheck/v1"
ATOMIC_ROOTS = ("statutes", "regulations", "policies")
TOOLCHAIN_FILE = ".axiom/workflow-toolchain.toml"
LEDGER_FILE = "known-validation-gaps.yaml"
MANIFEST_PREFIX = ".axiom/encoding-manifests/"
REQUIRED_PINS = (
    "axiom_encode_version",
    "axiom_encode_ref",
    "axiom_rules_engine_ref",
    "axiom_compose_ref",
)
OPTIONAL_PINS = ("axiom_corpus_ref",)
SEARCHES_REASON = "validation searches changed module"
SCAN_CALLS = frozenset(
    {"rglob", "glob", "iglob", "iterdir", "walk", "fwalk", "scandir", "listdir"}
)
EXISTENCE_CALLS = frozenset(
    {"exists", "is_file", "is_dir", "isfile", "isdir", "lexists"}
)
VALIDATOR_FILE = "harness/validator_pipeline.py"
# Guarded files: the validator module, every package module it imports
# directly, and these (package-relative; a missing required file refuses). Directory scans are guarded in all
# of them; existence checks of computed paths in the validator module.
REQUIRED_GUARDED_FILES = (
    "harness/dependency_stubs.py",
    "harness/same_case_execution.py",
    "validation_waivers.py",
)
# Present only in later encoders; guarded when present.
OPTIONAL_GUARDED_FILES = (
    "harness/importer_interface.py",
    "harness/pre_encode_gate.py",
)
# Every guarded function that scans a directory or checks a computed path,
# with a hash of its source and the reader class that covers it. Reviewed for
# encoder 0.2.2248 (2bdc3b42), the pinned encoder of rulespec-us on
# 2026-12-19. A new site, or a reviewed function whose source changed (for
# example after a re-pin), refuses until this table is reviewed again.
REVIEWED_SITES: Mapping[str, tuple[str, str]] = {
    "exist harness/validator_pipeline.py:ValidatorPipeline._build_import_advisories": (
        "18614f5d3f538503",
        "not called",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._compile_rulespec_to_artifact_impl": (
        "ed6b71202b0e7042",
        "engine and artifact paths; no tree module",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._compose_rulespec_module": (
        "60c9072fcb84da7e",
        "composition",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._copy_validation_import_closure": (
        "4036ed445b47d65b",
        "closure, mention",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._owning_program_specs_snapshot": (
        "abea68a2c5d9addb",
        "composition",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._pythonpath_env": (
        "e3ee35b2c06935d3",
        "runtime environment; no tree module",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._read_test_content": (
        "02ac7dcf318363d8",
        "own companion",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._rulespec_companion_input_entities": (
        "e7bb3c622248db08",
        "own module and companion",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._rulespec_import_target_exists": (
        "056d0e29f00bb07d",
        "citation, mention (a directory counts)",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._run_reviewer": (
        "03ab2c78cc730f17",
        "reviewer runtime; no tree module",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._run_rulespec_ci_impl": (
        "84c23b48a19968c9",
        "own companion",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._run_rulespec_derived_test_case": (
        "a972e8536f0d64d2",
        "own companion and temporary files",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._same_section_candidate_roots": (
        "2eb89fd8c7d1e3f6",
        "section",
    ),
    "exist harness/validator_pipeline.py:ValidatorPipeline._unverified_axiom_rules_binary": (
        "fd13afed1894b1a4",
        "engine binary; no tree module",
    ),
    "exist harness/validator_pipeline.py:_candidate_upstream_rulespec_roots.add": (
        "3d157de2854522fb",
        "jurisdiction roots; a new root is refused",
    ),
    "exist harness/validator_pipeline.py:_extract_source_relation_target_values": (
        "4cbae96c8dd68069",
        "closure, mention",
    ),
    "exist harness/validator_pipeline.py:_imported_rulespec_exports": (
        "35eff0de7a155e3f",
        "closure, mention",
    ),
    "exist harness/validator_pipeline.py:_resolve_rulespec_import_file_static.validated_existing": (
        "144a6f55a59d7eab",
        "closure, mention",
    ),
    "exist harness/validator_pipeline.py:_resolve_rulespec_target_file": (
        "2e1fa4a0693a3fa5",
        "closure, mention",
    ),
    "exist harness/validator_pipeline.py:_rulespec_executable_index_for_roots": (
        "676217e3c5a5b9a8",
        "upstream",
    ),
    "exist harness/validator_pipeline.py:_rulespec_path_or_child_exists_static": (
        "c939488fe8f0e2eb",
        "section (a directory counts)",
    ),
    "exist harness/validator_pipeline.py:_validate_explicit_rulespec_directory": (
        "37e1924c79c41c15",
        "configured root directories; a new root is refused",
    ),
    "exist harness/validator_pipeline.py:find_child_fragment_reencoding_issues": (
        "37b81be81702acec",
        "ancestor",
    ),
    "exist harness/validator_pipeline.py:find_missing_child_exception_import_issues": (
        "78b23ff40d7effe3",
        "ancestor",
    ),
    "exist harness/validator_pipeline.py:find_proof_import_hash_consistency_issues": (
        "328a6a33d97eac97",
        "closure, mention",
    ),
    "scan harness/dependency_stubs.py:resolve_canonical_concepts_from_text": (
        "241c13fe18cb22a6",
        "named by validation only in a check that is not called",
    ),
    "scan harness/policyengine_runtime.py:_hash_protected_tree.walk": (
        "7f9713a42485ccad",
        "oracle runtime tree; no RuleSpec module",
    ),
    "scan harness/policyengine_runtime.py:_validate_startup_surface": (
        "86000640fcf1b6b9",
        "oracle runtime tree; no RuleSpec module",
    ),
    "scan harness/same_case_execution.py:_materialize_snapshot": (
        "7beed57e8d7885b1",
        "closure (copies the import closure)",
    ),
    "scan harness/validator_pipeline.py:ValidatorPipeline._build_import_advisories": (
        "18614f5d3f538503",
        "not called",
    ),
    "scan harness/validator_pipeline.py:ValidatorPipeline._owning_program_specs_snapshot": (
        "abea68a2c5d9addb",
        "composition",
    ),
    "scan harness/validator_pipeline.py:ValidatorPipeline._same_section_output_terms": (
        "bfa00b16bf6a4a89",
        "section",
    ),
    "scan harness/validator_pipeline.py:_reject_rulespec_checkout_symlinks": (
        "f2236a0506a398b4",
        "symlink scan; an added symlink or non-regular file is refused",
    ),
    "scan harness/validator_pipeline.py:_rulespec_executable_index_for_roots": (
        "676217e3c5a5b9a8",
        "upstream",
    ),
    "scan harness/validator_pipeline.py:find_child_fragment_reencoding_issues": (
        "37b81be81702acec",
        "ancestor",
    ),
    "scan harness/validator_pipeline.py:find_missing_child_exception_import_issues": (
        "78b23ff40d7effe3",
        "ancestor",
    ),
    "scan harness/validator_pipeline.py:find_sibling_rule_name_collision_issues": (
        "6f4f2901ef6487ee",
        "sibling",
    ),
    "scan repo_routing.py:jurisdiction_subdir_names": (
        "dac48daaa3cddf8e",
        "jurisdiction directories; a new jurisdiction is refused",
    ),
}
# Functions that must stay uncalled for the review above to hold:
# {function: functions allowed to name it (besides its own definition)}.
NOT_CALLED: Mapping[str, frozenset[str]] = {
    "ValidatorPipeline._build_import_advisories": frozenset(),
    "ValidatorPipeline._check_resolved_canonical_concept_imports": frozenset(),
    "ValidatorPipeline._check_cross_statute_definition_imports": frozenset(),
}
NAME_ONLY_FROM: Mapping[str, frozenset[str]] = {
    # validator_pipeline may name this only inside the uncalled check above.
    "resolve_canonical_concepts_from_text": frozenset(
        {"ValidatorPipeline._check_resolved_canonical_concept_imports", "<import>"}
    ),
}


class Refusal(Exception):
    """An input that the pre-check does not admit."""


# --------------------------------------------------------------------------
# Paths and classes (pure functions; no encoder import)
# --------------------------------------------------------------------------


def is_jurisdiction(name: str) -> bool:
    return name == "us" or name.startswith("us-")


def is_module_path(rel: str) -> bool:
    parts = rel.split("/")
    return (
        len(parts) >= 3
        and is_jurisdiction(parts[0])
        and parts[1] in ATOMIC_ROOTS
        and rel.endswith(".yaml")
        and not rel.endswith(".test.yaml")
    )


def is_companion_path(rel: str) -> bool:
    parts = rel.split("/")
    return (
        len(parts) >= 3
        and is_jurisdiction(parts[0])
        and parts[1] in ATOMIC_ROOTS
        and rel.endswith(".test.yaml")
    )


def all_module_paths(root: Path) -> list[str]:
    out: list[str] = []
    for jur in sorted(
        p for p in root.iterdir() if p.is_dir() and is_jurisdiction(p.name)
    ):
        for atomic in ATOMIC_ROOTS:
            base = jur / atomic
            if not base.is_dir():
                continue
            for path in base.rglob("*.yaml"):
                rel = path.relative_to(root).as_posix()
                if is_module_path(rel):
                    out.append(rel)
    return sorted(out)


def section_parts(rel: str) -> tuple[str, ...] | None:
    """The section of a statute or regulation path, without the jurisdiction.

    us/regulations/7-cfr/273/5/b/4.yaml -> ("regulations", "7-cfr", "273", "5")
    us/statutes/26/32/e.yaml           -> ("statutes", "26", "32")
    """

    parts = rel.removesuffix(".yaml").split("/")
    if len(parts) < 4:
        return None
    if parts[1] == "statutes":
        return tuple(parts[1:4])
    if parts[1] == "regulations":
        if parts[2].endswith("-cfr") and len(parts) >= 5:
            return tuple(parts[1:5])
        return tuple(parts[1:4])
    return None


def new_directories(base: Path, added: Iterable[str]) -> list[str]:
    """Directories that the added files create (relative, below an atomic root)."""

    out: set[str] = set()
    for rel in added:
        parts = rel.split("/")
        for i in range(3, len(parts)):
            d = "/".join(parts[:i])
            if not (base / d).is_dir():
                out.add(d)
    return sorted(out)


def mention_tokens(new_modules: Sequence[str], new_dirs: Sequence[str]) -> list[str]:
    """Path text after the atomic root: 7-cfr/273/5/b/4, 26/32/e, des/faa3/x/block-4."""

    tokens = {"/".join(m.removesuffix(".yaml").split("/")[2:]) for m in new_modules}
    tokens |= {"/".join(d.split("/")[2:]) for d in new_dirs}
    return sorted(t for t in tokens if t)


def citation_patterns(
    new_modules: Sequence[str],
) -> list[tuple[str, re.Pattern[str], bool]]:
    """(label, pattern, statutes_only) for the citation class."""

    out: dict[str, tuple[str, re.Pattern[str], bool]] = {}
    for m in new_modules:
        sec = section_parts(m)
        if sec is None:
            continue
        if sec[0] == "statutes":
            token = sec[2]
            out[f"statute section {token}"] = (
                f"statute section {token}",
                re.compile(
                    rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", re.IGNORECASE
                ),
                True,
            )
        elif sec[0] == "regulations" and sec[1].endswith("-cfr") and len(sec) == 4:
            token = f"{sec[2]}.{sec[3]}"
            out[f"CFR section {token}"] = (
                f"CFR section {token}",
                re.compile(rf"(?<![0-9.]){re.escape(token)}(?![0-9])"),
                False,
            )
    return list(out.values())


def place_neighbours(
    modules: Sequence[str], new_modules: Sequence[str]
) -> dict[str, list[str]]:
    """ancestor, sibling, descendant and section classes."""

    module_set = set(modules)
    new = set(new_modules)
    by_dir: dict[str, list[str]] = {}
    for m in modules:
        by_dir.setdefault(m.rsplit("/", 1)[0], []).append(m)
    reasons: dict[str, set[str]] = {}

    def add(path: str, why: str) -> None:
        if path in module_set and path not in new:
            reasons.setdefault(path, set()).add(why)

    sections: dict[tuple[str, ...], list[str]] = {}
    for m in modules:
        sec = section_parts(m)
        if sec is not None:
            sections.setdefault(sec, []).append(m)
    for n in new_modules:
        parts = n.removesuffix(".yaml").split("/")
        for i in range(3, len(parts)):
            add("/".join(parts[:i]) + ".yaml", f"ancestor of {n}")
        for sib in by_dir.get(n.rsplit("/", 1)[0], []):
            add(sib, f"sibling of {n}")
        prefix = n.removesuffix(".yaml") + "/"
        for m in modules:
            if m.startswith(prefix):
                add(m, f"descendant of {n}")
        sec = section_parts(n)
        if sec is not None:
            for m in sections.get(sec, []):
                add(m, f"section of {n}")
    return {k: sorted(v) for k, v in sorted(reasons.items())}


def text_neighbours(
    root: Path,
    modules: Sequence[str],
    new_modules: Sequence[str],
    new_dirs: Sequence[str],
) -> dict[str, list[str]]:
    """mention and citation classes (text screens over every module)."""

    tokens = mention_tokens(new_modules, new_dirs)
    patterns = citation_patterns(new_modules)
    new = set(new_modules)
    reasons: dict[str, set[str]] = {}
    for m in modules:
        if m in new:
            continue
        text = (root / m).read_text(encoding="utf-8", errors="replace")
        companion = root / (m.removesuffix(".yaml") + ".test.yaml")
        if companion.is_file():
            text += "\n" + companion.read_text(encoding="utf-8", errors="replace")
        for token in tokens:
            if token in text:
                reasons.setdefault(m, set()).add(f"mention: {token}")
        is_statute = m.split("/")[1] == "statutes"
        for label, pattern, statutes_only in patterns:
            if statutes_only and not is_statute:
                continue
            if pattern.search(text):
                reasons.setdefault(m, set()).add(f"citation: {label}")
    return {k: sorted(v) for k, v in sorted(reasons.items())}


# The target syntax of _parse_rulespec_target: <prefix>:<atomic root>/<path>[#symbol].
_TARGET = re.compile(
    r"(?<![A-Za-z0-9_-])([a-z]{2}(?:-[a-z0-9]+)*):(statutes|regulations|policies)/([^\s#'\"\],}]+)"
)


def import_targets(text: str) -> set[str]:
    """Module paths that RuleSpec target strings in ``text`` name (any field)."""

    out: set[str] = set()
    for prefix, atomic, rest in _TARGET.findall(text):
        rest = rest.rstrip("/.")
        if rest:
            out.add(f"{prefix}/{atomic}/{rest.removesuffix('.yaml')}.yaml")
    return out


def closure_neighbours(
    root: Path, modules: Sequence[str], seeds: Iterable[str], new_modules: Sequence[str]
) -> dict[str, list[str]]:
    """Modules whose import closure reaches a seed (transitive importers).

    A seed is a module whose text names a new path. Validation copies and
    compiles the whole import closure, so an importer of a seed reads the new
    module too, at any depth.
    """

    importers: dict[str, set[str]] = {}
    for m in modules:
        text = (root / m).read_text(encoding="utf-8", errors="replace")
        companion = root / (m.removesuffix(".yaml") + ".test.yaml")
        if companion.is_file():
            text += "\n" + companion.read_text(encoding="utf-8", errors="replace")
        for target in import_targets(text):
            importers.setdefault(target, set()).add(m)
    new = set(new_modules)
    seen: dict[str, str] = {}
    todo = [(x, x) for x in sorted(set(seeds))]
    while todo:
        node, origin = todo.pop()
        for imp in sorted(importers.get(node, ())):
            if imp not in seen and imp not in new:
                seen[imp] = origin
                todo.append((imp, origin))
    return {
        m: [f"closure: imports {o} (transitively)"] for m, o in sorted(seen.items())
    }


def composition_neighbours(root: Path, modules: Sequence[str]) -> dict[str, list[str]]:
    """Every composition: its validation reads every module of the repository."""

    import yaml

    out: dict[str, list[str]] = {}
    for m in modules:
        text = (root / m).read_text(encoding="utf-8", errors="replace")
        if "composition" not in text:
            continue
        try:
            payload = yaml.safe_load(text)
            module = payload.get("module") if isinstance(payload, dict) else None
            kind = module.get("kind") if isinstance(module, dict) else None
        except Exception:  # noqa: BLE001 - unreadable: treat as a composition
            kind = "composition"
        if kind == "composition":
            out[m] = ["composition: reads the closure of every module"]
    return out


def merge_reasons(*maps: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {}
    for mp in maps:
        for k, v in mp.items():
            out.setdefault(k, set()).update(v)
    return {k: sorted(v) for k, v in sorted(out.items())}


def selector_fingerprint_set(
    selected: Mapping[str, Sequence[str]], new_modules: Sequence[str]
) -> dict[str, list[str]]:
    """Selected paths with any reason other than the "searches" kind."""

    new = set(new_modules)
    out: dict[str, list[str]] = {}
    for path, reasons in selected.items():
        if path in new:
            continue
        kinds = [r for r in reasons if r.split(":", 1)[0] != SEARCHES_REASON]
        if kinds or not reasons:
            out[path] = [f"selector: {r}" for r in (kinds or ["no reason given"])]
    return out


# --------------------------------------------------------------------------
# Scan-site guard (runs on the encoder's own source files)
# --------------------------------------------------------------------------


def _normalized_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).encode()).hexdigest()[:16]


def guard_sites(source: str, calls: frozenset[str]) -> dict[str, str]:
    """{qualified function: source hash} for functions that make one of ``calls``.

    The hash covers the outermost enclosing function (a method counts as
    outermost) with its decorators, so a change around a nested reader or in
    a cache decorator is seen. A call outside any function hashes the
    top-level statement. ``ast.walk`` and calls of a name ``walk`` that the
    module defines itself are not directory scans; ``Path.walk``,
    ``os.walk`` and an imported ``walk`` are.
    """

    tree = ast.parse(source)
    lines = source.splitlines()
    local_defs = {
        n.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    out: dict[str, str] = {}

    def segment(node: ast.AST) -> str:
        decorators = getattr(node, "decorator_list", [])
        start = min([d.lineno for d in decorators] + [node.lineno])  # type: ignore[attr-defined]
        return "\n".join(lines[start - 1 : node.end_lineno])  # type: ignore[attr-defined]

    def visit(
        node: ast.AST, stack: list[str], outer: ast.AST | None, top: ast.AST | None
    ) -> None:
        for child in ast.iter_child_nodes(node):
            is_func = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            named = is_func or isinstance(child, ast.ClassDef)
            nxt = stack + [child.name] if named else stack  # type: ignore[attr-defined]
            nouter = child if outer is None and is_func else outer
            ntop = child if node is tree else top
            if isinstance(child, ast.Call):
                fn = child.func
                is_attr = isinstance(fn, ast.Attribute)
                name = (
                    fn.attr if is_attr else fn.id if isinstance(fn, ast.Name) else None
                )
                base = (
                    fn.value.id if is_attr and isinstance(fn.value, ast.Name) else None
                )
                local_walk = name == "walk" and not is_attr and "walk" in local_defs
                if (
                    name in calls
                    and not (name == "walk" and base == "ast")
                    and not local_walk
                ):
                    anchor = outer if outer is not None else ntop
                    key = ".".join(stack) or "<module>"
                    out[key] = _normalized_hash(
                        segment(anchor) if anchor is not None else ""
                    )
            visit(child, nxt, nouter, ntop)

    visit(tree, [], None, None)
    return out


def scan_sites(source: str) -> dict[str, str]:
    return guard_sites(source, SCAN_CALLS)


def guarded_files(package_dir: Path) -> list[str]:
    """The validator module, its direct package imports and the listed extras."""

    files = {VALIDATOR_FILE, *REQUIRED_GUARDED_FILES}
    files |= {f for f in OPTIONAL_GUARDED_FILES if (package_dir / f).is_file()}
    for node in ast.walk(ast.parse((package_dir / VALIDATOR_FILE).read_text())):
        modules: list[str] = []
        if isinstance(node, ast.ImportFrom):
            if node.level == 1:
                modules.append("harness" + ("." + node.module if node.module else ""))
            elif node.level == 2:
                modules.append(node.module or "")
            elif (node.module or "").startswith("axiom_encode."):
                modules.append(node.module.split(".", 1)[1])
        elif isinstance(node, ast.Import):
            modules += [
                a.name.split(".", 1)[1]
                for a in node.names
                if a.name.startswith("axiom_encode.")
            ]
        for module in modules:
            rel = module.replace(".", "/")
            for candidate in (f"{rel}.py", f"{rel}/__init__.py"):
                if rel and (package_dir / candidate).is_file():
                    files.add(candidate)
    return sorted(files)


def name_users(source: str, names: Iterable[str]) -> dict[str, set[str]]:
    """{simple name: qualified functions that reference it ("<import>" for imports)}."""

    wanted = set(names)
    tree = ast.parse(source)
    out: dict[str, set[str]] = {n: set() for n in wanted}

    def visit(node: ast.AST, stack: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            named = isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            )
            nxt = stack + [child.name] if named else stack  # type: ignore[attr-defined]
            ref = None
            if isinstance(child, ast.Name):
                ref = child.id
            elif isinstance(child, ast.Attribute):
                ref = child.attr
            elif isinstance(child, (ast.ImportFrom, ast.Import)):
                for alias in child.names:
                    if alias.name.rsplit(".", 1)[-1] in wanted:
                        out[alias.name.rsplit(".", 1)[-1]].add("<import>")
            if ref in wanted:
                out[ref].add(".".join(stack) or "<module>")
            visit(child, nxt)

    visit(tree, [])
    return out


def guard_issues(package_dir: Path) -> list[str]:
    if not (package_dir / VALIDATOR_FILE).is_file():
        return [f"the encoder has no {VALIDATOR_FILE}; the scan-site guard cannot run"]
    issues: list[str] = []
    found: dict[str, str] = {}
    for rel in guarded_files(package_dir):
        path = package_dir / rel
        if not path.is_file():
            issues.append(f"guarded encoder file is missing: {rel}")
            continue
        source = path.read_text()
        found.update(
            {f"scan {rel}:{k}": h for k, h in guard_sites(source, SCAN_CALLS).items()}
        )
        if rel == VALIDATOR_FILE:
            found.update(
                {
                    f"exist {rel}:{k}": h
                    for k, h in guard_sites(source, EXISTENCE_CALLS).items()
                }
            )
    for key, digest in sorted(found.items()):
        if key not in REVIEWED_SITES:
            issues.append(f"unreviewed reader site in the encoder: {key}")
        elif REVIEWED_SITES[key][0] != digest:
            issues.append(f"reviewed reader site changed since review: {key}")
    pkg_sources = {
        p.relative_to(package_dir).as_posix(): p.read_text()
        for p in package_dir.rglob("*.py")
    }
    simple = {q.rsplit(".", 1)[-1]: q for q in NOT_CALLED}
    for rel, source in pkg_sources.items():
        users = name_users(source, simple)
        for name, funcs in users.items():
            qual = simple[name]
            bad = {f for f in funcs if f != qual and f not in NOT_CALLED[qual]}
            if bad:
                issues.append(
                    f"{qual} is reviewed as not called by validation, "
                    f"but {rel} names it in {sorted(bad)}"
                )
    vp = pkg_sources.get(VALIDATOR_FILE, "")
    for name, allowed in NAME_ONLY_FROM.items():
        bad = name_users(vp, [name])[name] - allowed
        if bad:
            issues.append(
                f"{VALIDATOR_FILE} names {name} in {sorted(bad)}; "
                "its scan is reviewed only as not called by validation"
            )
    return issues


# --------------------------------------------------------------------------
# Git, toolchain and change set
# --------------------------------------------------------------------------


def git(tree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(tree), *args], capture_output=True, text=True, check=True
    ).stdout


def read_pins(tree: Path) -> dict[str, str]:
    path = tree / TOOLCHAIN_FILE
    if not path.is_file():
        raise Refusal(f"{TOOLCHAIN_FILE} is missing in {tree.name}")
    table = tomllib.loads(path.read_text()).get("workflow_toolchain")
    if not isinstance(table, dict):
        raise Refusal(f"{TOOLCHAIN_FILE} has no [workflow_toolchain] table")
    missing = [k for k in REQUIRED_PINS if not isinstance(table.get(k), str)]
    if missing:
        raise Refusal(f"{TOOLCHAIN_FILE} does not declare {missing}")
    pins = {k: table[k] for k in REQUIRED_PINS}
    for k in OPTIONAL_PINS:
        if isinstance(table.get(k), str):
            pins[k] = table[k]
    return pins


def repo_head(path: Path) -> tuple[str | None, bool]:
    """(HEAD commit, no tracked change) of the git checkout at ``path``."""

    try:
        head = git(path, "rev-parse", "HEAD").strip()
        dirty = git(path, "status", "--porcelain", "--untracked-files=no").strip()
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None, False
    return head, not dirty


def checkout_head(path: Path) -> tuple[str | None, bool]:
    """(HEAD commit, clean) of the git checkout that contains ``path``.

    Clean means: no change of a tracked file in the checkout, and no untracked
    or ignored file below ``path`` itself (the package directory), and
    ``path`` is tracked.
    """

    try:
        top = Path(git(path, "rev-parse", "--show-toplevel").strip())
        head = git(top, "rev-parse", "HEAD").strip()
        dirty = git(top, "status", "--porcelain", "--untracked-files=no").strip()
        rel = path.resolve().relative_to(top.resolve()).as_posix() or "."
        stray = git(
            top,
            "status",
            "--porcelain",
            "--ignored",
            "--untracked-files=all",
            "--",
            rel,
        )
        stray = "\n".join(
            line
            for line in stray.splitlines()
            if not line.endswith(".pyc") and "/__pycache__/" not in line
        ).strip()
        tracked = git(top, "ls-files", "--", rel).strip()
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
    ):
        return None, False
    return head, not dirty and not stray and bool(tracked)


def compose_checkout(compose_path: Path) -> Path | None:
    """The source checkout of an editable axiom-compose install."""

    venv = compose_path.resolve().parent.parent
    for url_file in venv.glob(
        "lib/python*/site-packages/axiom_compose*.dist-info/direct_url.json"
    ):
        data = json.loads(url_file.read_text())
        url = data.get("url", "")
        if url.startswith("file://"):
            source = Path(url.removeprefix("file://"))
            package = source / "src" / "axiom_compose"
            return package if package.is_dir() else source
    return None


def change_set(base: Path, cand: Path) -> tuple[list[str], list[str]]:
    """(added paths, refusals) of the candidate against the base."""

    refusals: list[str] = []
    base_sha = git(base, "rev-parse", "HEAD").strip()
    try:
        git(cand, "cat-file", "-e", base_sha + "^{commit}")
    except subprocess.CalledProcessError:
        return [], [f"candidate does not contain the base commit {base_sha}"]
    added: list[str] = []
    for line in git(
        cand, "diff", "--name-status", "--no-renames", base_sha
    ).splitlines():
        status, path = line.split("\t", 1)
        if status != "A":
            refusals.append(f"changed path is not an added file: {status} {path}")
        else:
            added.append(path)
    for line in git(
        cand, "status", "--porcelain", "--ignored", "--untracked-files=all"
    ).splitlines():
        code, path = line[:2], line[3:]
        if code == "??":
            added.append(path)
        elif code == "!!":
            refusals.append(f"ignored file in the candidate: {path}")
        elif code.strip():
            refusals.append(f"uncommitted change of a tracked file: {code} {path}")
    added = sorted(set(added))
    new_modules = {p for p in added if is_module_path(p)}
    for p in added:
        full = cand / p
        parts = p.split("/")
        if is_module_path(p) or is_companion_path(p):
            if full.is_symlink() or not full.is_file():
                refusals.append(f"added path is not a regular file: {p}")
            if not (base / parts[0] / parts[1]).is_dir():
                refusals.append(f"added path creates a jurisdiction or root: {p}")
            if (
                is_companion_path(p)
                and p.removesuffix(".test.yaml") + ".yaml" not in new_modules
            ):
                refusals.append(f"added companion of a module that is not new: {p}")
        elif (
            p.startswith(MANIFEST_PREFIX)
            and p.endswith(".json")
            and "/" not in p[len(MANIFEST_PREFIX) :]
        ):
            if full.is_symlink() or not full.is_file():
                refusals.append(f"added path is not a regular file: {p}")
        else:
            refusals.append(
                f"added path is not a RuleSpec module, companion or manifest: {p}"
            )
    return added, refusals


# --------------------------------------------------------------------------
# Encoder-side analysis (runs inside the pinned encoder's interpreter)
# --------------------------------------------------------------------------


def encoder_identity() -> dict[str, Any]:
    import axiom_encode

    package_dir = Path(axiom_encode.__file__).resolve().parent
    head, clean = checkout_head(package_dir)
    return {
        "version": getattr(axiom_encode, "__version__", None),
        "package_dir": str(package_dir),
        "head": head,
        "clean": clean,
    }


def upstream_neighbours(
    root: Path, modules: Sequence[str], new_modules: Sequence[str]
) -> dict[str, list[str]]:
    import yaml

    from axiom_encode.harness.validator_pipeline import (
        _is_executable_rulespec_rule,
        _rulespec_executable_signature,
        _rulespec_rule_name,
    )

    def rules_of(path: Path) -> dict[str, str]:
        try:
            payload = yaml.safe_load(path.read_text())
        except Exception:  # noqa: BLE001 - an unreadable module has no index entry
            return {}
        if not isinstance(payload, dict) or not isinstance(payload.get("rules"), list):
            return {}
        out: dict[str, str] = {}
        for rule in payload["rules"]:
            if _is_executable_rulespec_rule(rule):
                sig = _rulespec_executable_signature(rule)
                if sig is not None:
                    out[_rulespec_rule_name(rule)] = sig
        return out

    new = set(new_modules)
    new_rules = {n: rules_of(root / n) for n in new_modules}
    reasons: dict[str, list[str]] = {}
    if not any(new_rules.values()):
        return reasons
    for m in modules:
        if m in new:
            continue
        rules = rules_of(root / m)
        for n, nr in new_rules.items():
            same = sorted(k for k, s in nr.items() if rules.get(k) == s)
            if same:
                reasons.setdefault(m, []).append(
                    f"upstream: same name and signature as {n}: {', '.join(same[:4])}"
                )
    return reasons


def analyse(cand: Path, base: Path, added: Sequence[str]) -> dict[str, Any]:
    """Static reader classes, the encoder identity and the scan-site guard."""

    identity = encoder_identity()
    guard = guard_issues(Path(identity["package_dir"]))
    modules = all_module_paths(cand)
    new_modules = [p for p in added if is_module_path(p)]
    dirs = new_directories(base, added)
    text = text_neighbours(cand, modules, new_modules, dirs)
    mentions = [m for m, r in text.items() if any(x.startswith("mention:") for x in r)]
    classes = merge_reasons(
        place_neighbours(modules, new_modules),
        upstream_neighbours(cand, modules, new_modules),
        text,
        closure_neighbours(cand, modules, [*mentions, *new_modules], new_modules),
        composition_neighbours(cand, [m for m in modules if m not in set(new_modules)]),
    )
    return {
        "encoder": identity,
        "guard_issues": guard,
        "guarded_files": guarded_files(Path(identity["package_dir"]))
        if (Path(identity["package_dir"]) / VALIDATOR_FILE).is_file()
        else [],
        "modules": len(modules),
        "new_modules": new_modules,
        "new_directories": dirs,
        "classes": classes,
    }


def select(cand: Path, added: Sequence[str]) -> dict[str, Any]:
    """The waiver scope selector over every module and ledger path of the tree."""

    import yaml

    from axiom_encode.validation_waiver_scope import select_validation_waiver_scope

    modules = all_module_paths(cand)
    new_modules = [p for p in added if is_module_path(p)]
    ledger = yaml.safe_load((cand / LEDGER_FILE).read_text())["validate_failures"]
    t0 = time.time()
    selection = select_validation_waiver_scope(
        sorted(set(modules) | set(ledger)), root=cand, changed_paths=set(added)
    )
    selected = {p: list(selection.reasons.get(p, [])) for p in selection.paths}
    return {
        "encoder": encoder_identity(),
        "scope": selection.scope,
        "fallback_reason": getattr(selection, "fallback_reason", None),
        "selected": len(selected),
        "seconds": round(time.time() - t0, 1),
        "reason_kinds": _kinds(selected),
        "fingerprint": selector_fingerprint_set(selected, new_modules),
    }


def _kinds(selected: Mapping[str, Sequence[str]]) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for reasons in selected.values():
        for r in reasons:
            k = r.split(":", 1)[0]
            kinds[k] = kinds.get(k, 0) + 1
    return dict(sorted(kinds.items()))


# --------------------------------------------------------------------------
# Fingerprint runner (child process inside the pinned encoder's interpreter)
# --------------------------------------------------------------------------


def run_fingerprint_child(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="waiver_neighbour_precheck.py _fingerprint")
    ap.add_argument("--trust-roots", required=True, type=Path)
    ap.add_argument("--engine-ref", required=True)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--preload", type=Path)
    ap.add_argument("cli_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    import runpy

    import axiom_encode.engine_binding as eb
    import axiom_encode.harness.validator_pipeline as vp
    from axiom_encode import toolchain
    from axiom_encode.cli import main as cli_main

    declared = eb.load_declared_engine_pin(a.root)
    if declared is not None and declared.sha != a.engine_ref:
        print(
            f"declared engine pin {declared.sha} differs from {TOOLCHAIN_FILE} {a.engine_ref}",
            file=sys.stderr,
        )
        return 2
    pin = eb.EnginePin(sha=a.engine_ref, source=Path(TOOLCHAIN_FILE))
    eb.load_declared_engine_pin = lambda _p: pin
    vp.load_declared_engine_pin = lambda _p: pin
    roots = json.loads(a.trust_roots.read_text())
    if a.preload is not None:
        runpy.run_path(str(a.preload), run_name="waiver_neighbour_precheck_preload")
    args = [x for x in a.cli_args if x != "--"]
    sys.argv = ["axiom-encode", *args]
    with toolchain.local_corpus_release_verification(
        roots["corpus_release_ed25519_public_key"],
        apply_public_key=roots.get("apply_ed25519_public_key"),
        eval_public_key=roots.get("eval_ed25519_public_key"),
    ):
        rc = cli_main()
    return int(rc or 0)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


class Settings:
    def __init__(self, a: argparse.Namespace):
        self.python = Path(a.encoder_python or sys.executable)
        self.selector_python = (
            Path(a.selector_python) if a.selector_python else self.python
        )
        self.corpus = Path(a.corpus_path).resolve()
        self.engine = Path(a.axiom_rules_engine_path).resolve()
        self.compose = Path(a.axiom_compose_path).resolve()
        self.trust_roots = Path(a.trust_roots).resolve()
        self.preload = Path(a.preload).resolve() if a.preload else None
        if self.preload is not None and not a.allow_preload:
            raise Refusal(
                "--preload changes the validator; pass --allow-preload to accept that"
            )
        self.compare = a.compare
        self.jobs = max(1, a.jobs)
        self.chunk = max(1, a.chunk)
        self.nice = a.nice
        self.complete = a.complete
        self.env = dict(kv.split("=", 1) for kv in a.extra_variables)
        fixed = sorted(set(self.env) & set(FIXED_ENV))
        if fixed:
            raise Refusal(f"--env may not override {fixed}")
        self.out = Path(a.out).resolve()

    def provenance(self) -> dict[str, Any]:
        """What a PASS depends on besides the pinned toolchain (recorded in the report)."""

        return {
            "preload": str(self.preload) if self.preload else None,
            "preload_sha256": hashlib.sha256(self.preload.read_bytes()).hexdigest()
            if self.preload
            else None,
            "env_sha256": {
                k: hashlib.sha256(v.encode()).hexdigest()[:16]
                for k, v in sorted(self.env.items())
            },
            "selector_python": str(self.selector_python),
            "compare": self.compare,
        }


def _script_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def tree_identity(
    base_sha: str,
    tree: Path,
    added: Sequence[str],
    pins: Mapping[str, str],
    s: Settings,
) -> str:
    """Cache key of a tree for fingerprint records: base commit, added bytes,
    toolchain, inputs and the code that runs the fingerprint (not the HEAD
    commit, so a rebuilt combined tree finds the records of an earlier run)."""

    h = hashlib.sha256(SCHEMA.encode())
    h.update(base_sha.encode())
    for p in added:
        h.update(
            b"\0"
            + p.encode()
            + b"\0"
            + hashlib.sha256((tree / p).read_bytes()).digest()
        )
    for k in sorted(pins):
        h.update(f"\0{k}={pins[k]}".encode())
    h.update(f"\0corpus={s.corpus}\0engine={s.engine}\0compose={s.compose}".encode())
    for checkout in (s.corpus, s.engine):
        h.update(f"\0{repo_head(checkout)}".encode())
    h.update(f"\0env={sorted(s.env.items())}\0python={s.python}".encode())
    h.update(
        f"\0trust={hashlib.sha256(s.trust_roots.read_bytes()).hexdigest()}".encode()
    )
    if s.preload is not None:
        h.update(hashlib.sha256(s.preload.read_bytes()).digest())
    for func in (run_fingerprint_child, run_fingerprint_chunk):
        h.update(inspect.getsource(func).encode())
    return h.hexdigest()[:32]


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class _Processes:
    """Running fingerprint processes, so that an early stop can end them."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running: set[subprocess.Popen[str]] = set()
        self.stopped = False

    def stop(self) -> None:
        with self.lock:
            self.stopped = True
            for proc in self.running:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGTERM)


def run_fingerprint_chunk(
    tree: Path,
    chunk: Sequence[str],
    pins: Mapping[str, str],
    s: Settings,
    procs: _Processes,
) -> tuple[dict[str, Any] | None, str]:
    """One ``validation-waivers fingerprint`` process for a chunk of modules."""

    tmp = Path(tempfile.mkdtemp(prefix="wnp-"))
    try:
        cmd = [
            "nice",
            "-n",
            str(s.nice),
            str(s.python),
            "-I",
            str(Path(__file__).resolve()),
            "_fingerprint",
            "--trust-roots",
            str(s.trust_roots),
            "--engine-ref",
            pins["axiom_rules_engine_ref"],
            "--root",
            str(tree),
        ]
        if s.preload is not None:
            cmd += ["--preload", str(s.preload)]
        cmd += [
            "--",
            "validation-waivers",
            "fingerprint",
            *chunk,
            "--root",
            str(tree),
            "--corpus-path",
            str(s.corpus),
            "--axiom-rules-engine-path",
            str(s.engine),
            "--axiom-compose-path",
            str(s.compose),
            "--json",
        ]
        env = child_env(s, tmp)
        with procs.lock:
            if procs.stopped:
                return None, "stopped"
            proc = subprocess.Popen(
                cmd,
                cwd=str(tree),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            procs.running.add(proc)
        try:
            stdout, stderr = proc.communicate()
        finally:
            with procs.lock:
                procs.running.discard(proc)
        if procs.stopped:
            return None, "stopped"
        if proc.returncode != 0:
            return None, f"exit {proc.returncode}: {stderr.strip()[-600:]}"
        try:
            return json.loads(stdout), ""
        except json.JSONDecodeError as exc:
            return None, f"output is not JSON: {exc}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def verdict(
    path: str,
    *,
    new: bool,
    base: Mapping[str, Any] | None,
    cand: Mapping[str, Any] | None,
    ledger: str | None,
    compare: str,
) -> str:
    """ "ok" or "refuse: ..." for one module (see the module docstring)."""

    cand = cand or {}
    if new:
        return (
            "ok" if cand.get("passed") is True else "refuse: new module does not pass"
        )
    base = base or {}
    if not base.get("fingerprint") or not cand.get("fingerprint"):
        return "refuse: no fingerprint"
    if not isinstance(base.get("passed"), bool) or not isinstance(
        cand.get("passed"), bool
    ):
        return "refuse: no pass/fail result"
    if ledger is not None:
        if compare == "ledger" and base["fingerprint"] != ledger:
            return (
                "refuse: base already differs from the ledger (the local inputs are not "
                "the ones the ledger was made with; use --compare base)"
            )
        if cand["fingerprint"] != base["fingerprint"]:
            return (
                f"refuse: waiver fingerprint drift (expected {base['fingerprint'][:19]}, "
                f"got {cand['fingerprint'][:19]})"
            )
        return "ok"
    if base["passed"]:
        return (
            "ok"
            if cand["passed"]
            else "refuse: passing module fails with the new module(s)"
        )
    if base["fingerprint"] != cand["fingerprint"]:
        return "refuse: failure of a module without an active waiver changed"
    return "ok"


def fingerprint_and_judge(
    base: Path,
    cand: Path,
    ids: tuple[str, str],
    order: Sequence[str],
    new_modules: Sequence[str],
    active: Mapping[str, str],
    pins: Mapping[str, str],
    s: Settings,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str], int]:
    """Fingerprint ``order`` (new modules on the candidate only) on both trees.

    Results are cached per tree identity and module (resumable). Chunks run in
    ``order``; unless ``--complete`` is given, the first refusal stops the run,
    because no later result can turn a refusal into a pass.
    Returns (base records, candidate records, errors, modules not run).
    """

    new = set(new_modules)
    records: dict[str, dict[str, dict[str, Any]]] = {"base": {}, "candidate": {}}
    trees = {"base": (base, ids[0]), "candidate": (cand, ids[1])}

    def cache_file(label: str, m: str) -> Path:
        return (
            s.out
            / "cache"
            / trees[label][1]
            / (hashlib.sha256(m.encode()).hexdigest()[:24] + ".json")
        )

    work: list[tuple[str, list[str]]] = []
    for label in ("base", "candidate"):
        todo = []
        for m in order:
            if label == "base" and m in new:
                continue
            f = cache_file(label, m)
            if f.is_file():
                rec = json.loads(f.read_text())
                if rec.get("path") == m:
                    records[label][m] = rec
                    continue
            todo.append(m)
        work += [(label, todo[i : i + s.chunk]) for i in range(0, len(todo), s.chunk)]
    rank = {m: i for i, m in enumerate(order)}
    work.sort(key=lambda w: (min(rank[m] for m in w[1]), w[0]))
    print(
        f"  fingerprint: {sum(len(c) for _, c in work)} to run, "
        f"{sum(len(r) for r in records.values())} cached, {len(work)} process(es), "
        f"{s.jobs} at a time",
        flush=True,
    )
    procs = _Processes()
    errors: list[str] = []

    def refused() -> bool:
        for m in order:
            mb, mc = records["base"].get(m), records["candidate"].get(m)
            if mc is not None and (m in new or mb is not None):
                if (
                    verdict(
                        m,
                        new=m in new,
                        base=mb,
                        cand=mc,
                        ledger=active.get(m),
                        compare=s.compare,
                    )
                    != "ok"
                ):
                    return True
        return False

    if not s.complete and refused():
        work = []  # cached records already refuse
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=s.jobs)
    futures: dict[concurrent.futures.Future[Any], tuple[str, list[str]]] = {}
    try:
        for label, chunk in work:
            future = pool.submit(
                run_fingerprint_chunk, trees[label][0], chunk, pins, s, procs
            )
            futures[future] = (label, chunk)
        for future in concurrent.futures.as_completed(futures):
            label, chunk = futures[future]
            if future.cancelled():
                continue
            data, err = future.result()
            if data is None:
                if err != "stopped":
                    errors.append(f"{label} {chunk}: {err}")
            else:
                got = {
                    m.get("path"): m
                    for m in data.get("modules", [])
                    if isinstance(m, dict)
                }
                if data.get("success") is not True or set(got) != set(chunk):
                    errors.append(
                        f"{label} {chunk}: success={data.get('success')!r}, "
                        f"modules returned {sorted(got)}"
                    )
                else:
                    for m in chunk:
                        records[label][m] = got[m]
                        write_atomic(cache_file(label, m), json.dumps(got[m]))
            if not s.complete and (errors or refused()):
                procs.stop()
                for f in futures:
                    f.cancel()
    finally:
        # Also on an exception or Ctrl-C: end the children (they run in
        # their own session) and drop the queued chunks.
        procs.stop()
        pool.shutdown(wait=True, cancel_futures=True)
    not_run = sum(
        1
        for label in records
        for m in order
        if not (label == "base" and m in new) and m not in records[label]
    )
    return records["base"], records["candidate"], errors, not_run


FIXED_ENV = {
    "AXIOM_CORPUS_NO_FETCH": "1",
    "AXIOM_ENCODE_REFUSE_ENGINE_BUILD": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def child_env(s: Settings, tmp: Path) -> dict[str, str]:
    """The same small environment for every encoder process (analysis and fingerprints)."""

    return {
        "HOME": os.environ.get("HOME", str(tmp)),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "en_US.UTF-8",
        "TMPDIR": str(tmp) + "/",
        **s.env,
        **FIXED_ENV,
    }


def run_encoder(s: Settings, *args: str, python: Path | None = None) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="wnp-"))
    try:
        return _run_encoder(s, tmp, *args, python=python)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_encoder(
    s: Settings, tmp: Path, *args: str, python: Path | None
) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "nice",
            "-n",
            str(s.nice),
            str(python or s.python),
            "-I",
            str(Path(__file__).resolve()),
            *args,
        ],
        capture_output=True,
        text=True,
        env=child_env(s, tmp),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"encoder analysis failed: {proc.stderr.strip()[-1500:]}")
    return json.loads(proc.stdout)


def _version_key(version: object) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in str(version).split("."))
    except ValueError:
        return ()


def cached_encoder_run(
    s: Settings, python: Path, cand_id: str, sub: str, *args: str
) -> dict[str, Any]:
    """Run an analysis subcommand once per tree, encoder checkout and script (resumable)."""

    identity = run_encoder(s, "_identity", python=python)
    key = hashlib.sha256(
        json.dumps(
            [cand_id, str(python), identity, _script_sha256()], sort_keys=True
        ).encode()
    )
    cached = s.out / "cache" / cand_id / f"{sub.strip('_')}-{key.hexdigest()[:16]}.json"
    if cached.is_file():
        return json.loads(cached.read_text())
    result = run_encoder(s, sub, *args, python=python)
    write_atomic(cached, json.dumps(result))
    return result


def empty_directories(tree: Path) -> list[str]:
    """Empty directories below the RuleSpec roots (git cannot see them, but the
    validator counts a directory as an existing source)."""

    out = []
    for top in sorted(
        p
        for p in tree.iterdir()
        if p.is_dir() and (is_jurisdiction(p.name) or p.name == "programs")
    ):
        for dirpath, dirnames, filenames in os.walk(top):
            if not dirnames and not filenames:
                out.append(Path(dirpath).relative_to(tree).as_posix())
    return out


def _priority(reasons: Sequence[str]) -> int:
    if any(r.startswith("composition") for r in reasons):
        return 2
    if any(
        r.startswith(("ancestor", "section", "sibling", "descendant")) for r in reasons
    ):
        return 0
    return 1


def check_trees(base: Path, cand: Path, s: Settings, out: Path) -> dict[str, Any]:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "script_sha256": _script_sha256(),
        "base_tree": str(base),
        "candidate_tree": str(cand),
        "provenance": s.provenance(),
        "failures": [],
    }
    fail = report["failures"]
    for tree in (base, cand):
        if tree.name != "rulespec-us":
            fail.append(f"tree directory must be named rulespec-us: {tree}")
        for d in empty_directories(tree):
            fail.append(f"empty directory under a RuleSpec root in {tree}: {d}")
    if git(base, "status", "--porcelain", "--untracked-files=all", "--ignored").strip():
        fail.append("base tree is not clean (untracked or ignored files count)")
    report["base_sha"] = git(base, "rev-parse", "HEAD").strip()
    try:
        pins = read_pins(cand)
        if read_pins(base) != pins:
            fail.append("base and candidate declare different workflow toolchains")
    except Refusal as exc:
        fail.append(str(exc))
        return finish(report, out, t0)
    report["pins"] = pins
    added, refusals = change_set(base, cand)
    report["added"] = added
    fail += refusals
    if not any(is_module_path(p) for p in added):
        fail.append("no new RuleSpec module in the change set")
    src = compose_checkout(s.compose)
    head, clean = checkout_head(src) if src is not None else (None, False)
    if head != pins["axiom_compose_ref"] or not clean:
        fail.append(
            f"composer checkout is {head} (clean={clean}); "
            f"{TOOLCHAIN_FILE} pins {pins['axiom_compose_ref']}"
        )
    for label, checkout, pin in (
        ("rules engine", s.engine, "axiom_rules_engine_ref"),
        ("corpus", s.corpus, "axiom_corpus_ref"),
    ):
        want = pins.get(pin)
        if want is None:
            continue  # the corpus ref is optional; the trust roots verify the release
        got, ok = repo_head(checkout)
        if got != want or not ok:
            fail.append(
                f"{label} checkout is {got} (clean={ok}); {TOOLCHAIN_FILE} pins {want}"
            )
    for tree in (base, cand):
        hidden = [
            line[2:]
            for line in git(tree, "ls-files", "-v").splitlines()
            if line[:1] == "S" or line[:1].islower()
        ]
        sparse = subprocess.run(
            ["git", "-C", str(tree), "config", "--bool", "core.sparseCheckout"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if hidden or sparse == "true":
            fail.append(
                f"{tree}: skip-worktree, assume-unchanged or sparse files hide changes"
            )
    if fail:
        return finish(report, out, t0)
    base_id = tree_identity(report["base_sha"], base, [], pins, s)
    cand_id = tree_identity(report["base_sha"], cand, added, pins, s)
    write_atomic(out / "added.json", json.dumps(added))
    tree_args = (
        "--base-tree",
        str(base),
        "--candidate-tree",
        str(cand),
        "--added",
        str(out / "added.json"),
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(
            cached_encoder_run, s, s.python, cand_id, "_analyse", *tree_args
        )
        fs = pool.submit(
            cached_encoder_run, s, s.selector_python, cand_id, "_select", *tree_args
        )
        an, sel = fa.result(), fs.result()
    enc = an["encoder"]
    report["encoder"] = enc
    if (
        enc["version"] != pins["axiom_encode_version"]
        or enc["head"] != pins["axiom_encode_ref"]
        or not enc["clean"]
    ):
        fail.append(
            f"encoder is {enc['version']} at {enc['head']} (clean={enc['clean']}); "
            f"{TOOLCHAIN_FILE} pins {pins['axiom_encode_version']} at {pins['axiom_encode_ref']}"
        )
    fail += an["guard_issues"]
    report["selector"] = {k: v for k, v in sel.items() if k != "fingerprint"}
    sel_enc = sel["encoder"]
    if (
        _version_key(sel_enc["version"]) < _version_key(pins["axiom_encode_version"])
        or not sel_enc["clean"]
    ):
        fail.append(
            f"selector encoder is {sel_enc['version']} (clean={sel_enc['clean']}); it must be "
            f"clean and not older than the pinned {pins['axiom_encode_version']}"
        )
    if sel["fallback_reason"] is not None:
        fail.append(
            f"waiver scope selector fell back to a full audit: {sel['fallback_reason']}"
        )
    new_modules = an["new_modules"]
    neighbours = merge_reasons(an["classes"], sel["fingerprint"])
    report["new_modules"] = new_modules
    report["new_directories"] = an["new_directories"]
    report["neighbours"] = neighbours
    report["class_counts"] = _class_counts(neighbours)
    if not neighbours:
        fail.append("no existing module to fingerprint: the reader set is empty")
    if fail:
        return finish(report, out, t0)
    import yaml

    ledger = yaml.safe_load((cand / LEDGER_FILE).read_text())["validate_failures"]
    active = {
        p: v["active"].get("fingerprint")
        for p, v in ledger.items()
        if isinstance(v, dict) and isinstance(v.get("active"), dict)
    }
    pending_only = {
        p
        for p, v in ledger.items()
        if isinstance(v, dict) and v.get("pending") and p not in active
    }
    # Direct place readers first, other non-compositions next, compositions
    # (the slowest: each runs the composer) last.
    existing = sorted(neighbours, key=lambda p: (_priority(neighbours[p]), p))
    base_fp, cand_fp, errors, not_run = fingerprint_and_judge(
        base,
        cand,
        (base_id, cand_id),
        [*new_modules, *existing],
        new_modules,
        active,
        pins,
        s,
    )
    rows = []
    for p in [*new_modules, *existing]:
        mb, mc = base_fp.get(p), cand_fp.get(p)
        if mc is None or (p not in new_modules and mb is None):
            continue
        row = {
            "path": p,
            "kind": "new"
            if p in new_modules
            else "waived"
            if p in active
            else "pending-only"
            if p in pending_only
            else "module",
            "reasons": neighbours.get(p, ["new module"]),
            "ledger": active.get(p),
            "base": (mb or {}).get("fingerprint"),
            "candidate": mc.get("fingerprint"),
            "base_passed": (mb or {}).get("passed"),
            "candidate_passed": mc.get("passed"),
        }
        row["verdict"] = verdict(
            p,
            new=p in new_modules,
            base=mb,
            cand=mc,
            ledger=active.get(p),
            compare=s.compare,
        )
        rows.append(row)
    fail += [f"{r['path']}: {r['verdict']}" for r in rows if r["verdict"] != "ok"]
    fail += [f"fingerprint run failed: {e}" for e in errors]
    report["not_fingerprinted"] = not_run
    if not_run and not fail:
        fail.append(f"{not_run} fingerprint(s) missing")
    report["rows"] = rows
    report["finding_diff"] = finding_diff(base_fp, cand_fp)
    return finish(report, out, t0)


def _class_counts(neighbours: Mapping[str, Sequence[str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reasons in neighbours.values():
        for k in {r.split(":", 1)[0].split(" ", 1)[0] for r in reasons}:
            counts[k] = counts.get(k, 0) + 1
    return dict(sorted(counts.items()))


def findings(record: Mapping[str, Any]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    outcome = record.get("outcome") or {}
    validators = (outcome.get("validate") or {}).get("validators") or {}
    for name, v in validators.items():
        for issue in (v or {}).get("issues") or []:
            out.add((name, str(issue)))
        if (v or {}).get("error"):
            out.add((name, str(v["error"])))
    for failure in (outcome.get("companion") or {}).get("failures") or []:
        out.add(
            (
                "companion",
                json.dumps(failure, sort_keys=True)
                if not isinstance(failure, str)
                else failure,
            )
        )
    return out


def finding_diff(
    base_fp: Mapping[str, Any], cand_fp: Mapping[str, Any]
) -> list[dict[str, Any]]:
    out = []
    for p in sorted(set(base_fp) & set(cand_fp)):
        b, c = findings(base_fp[p]), findings(cand_fp[p])
        if b != c:
            out.append(
                {
                    "path": p,
                    "added": [
                        {"validator": v, "check": t.split(":", 1)[0], "text": t[:400]}
                        for v, t in sorted(c - b)
                    ],
                    "removed": [
                        {"validator": v, "check": t.split(":", 1)[0], "text": t[:400]}
                        for v, t in sorted(b - c)
                    ],
                }
            )
    return out


def finish(report: dict[str, Any], out: Path, t0: float) -> dict[str, Any]:
    report["seconds"] = round(time.time() - t0)
    report["result"] = "PASS" if not report["failures"] else "REFUSE"
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "precheck.json", json.dumps(report, indent=1))
    print(
        f"precheck {report['result']}: {len(report.get('added', []))} added path(s), "
        f"{len(report.get('neighbours', {}))} existing reader(s), "
        f"{report.get('not_fingerprinted', 0)} fingerprint(s) not run, "
        f"{report['seconds']} s  [{out / 'precheck.json'}]"
    )
    prov = report.get("provenance") or {}
    if prov.get("preload") or prov.get("env_sha256"):
        print(
            f"  WARN preload {prov.get('preload')} (sha256 {prov.get('preload_sha256')}), "
            f"env {sorted(prov.get('env_sha256') or {})}"
        )
    if report.get("selector"):
        sc = report["selector"]
        print(
            f"  selector: {sc['scope']}, {sc['selected']} selected, {sc['reason_kinds']}"
        )
    if report.get("class_counts"):
        print(f"  classes: {report['class_counts']}")
    for r in report.get("rows", []):
        if r["verdict"] != "ok" or r["kind"] == "new":
            print(f"  {r['verdict'][:60]:<60} {r['path']}")
    for d in report.get("finding_diff", []):
        for x in d["added"]:
            print(f"    + {d['path']} [{x['validator']}] {x['check']}")
        for x in d["removed"]:
            print(f"    - {d['path']} [{x['validator']}] {x['check']}")
    for f in report["failures"][:40]:
        print(f"  REFUSE {f}")
    if len(report["failures"]) > 40:
        print(f"  ... {len(report['failures']) - 40} more in precheck.json")
    return report


# --------------------------------------------------------------------------
# Train mode
# --------------------------------------------------------------------------


def load_groups(staged: Path, wanted: Sequence[str]) -> list[dict[str, Any]]:
    groups = json.loads(staged.read_text())
    if not isinstance(groups, list) or not groups:
        raise Refusal("staged file must be a non-empty JSON list")
    names = [g.get("short") or g.get("group") for g in groups]
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(
        names
    ):
        raise Refusal("every staged group needs a unique short name")
    bad = [n for n in names if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", n)]
    if bad:
        raise Refusal(f"group short names must match [A-Za-z0-9._-]+: {bad}")
    for g in groups:
        for key in ("base", "head"):
            if not re.fullmatch(r"[0-9a-f]{40}", str(g.get(key, ""))):
                raise Refusal(f"group {g.get('short')}: {key} must be a full commit id")
    if wanted:
        unknown = sorted(set(wanted) - set(names))
        if unknown:
            raise Refusal(f"unknown --group name(s): {unknown}")
        groups = [
            g for g in groups if (g.get("short") or g.get("group")) in set(wanted)
        ]
    return groups


def group_added(repo: Path, g: Mapping[str, Any]) -> list[str]:
    lines = git(
        repo, "diff", "--name-status", "--no-renames", g["base"], g["head"]
    ).splitlines()
    added = []
    for line in lines:
        status, path = line.split("\t", 1)
        if status != "A":
            raise Refusal(
                f"group {g.get('short')}: changed path is not an added file: {status} {path}"
            )
        added.append(path)
    return added


def resolve_train_base(
    repo: Path, groups: Sequence[Mapping[str, Any]], train_base: str
) -> str:
    """The commit that every tree of the train is built on.

    ``group-base`` accepts the shared base of the groups. Any other value is a
    commit (for example the current main): every group base must be one of its
    ancestors, and the added files are put on it.
    """

    bases = {g["base"] for g in groups}
    if train_base == "group-base":
        if len(bases) != 1:
            raise Refusal(
                f"groups have {len(bases)} different bases; give --train-base <commit>"
            )
        return next(iter(bases))
    try:
        sha = git(repo, "rev-parse", "--verify", f"{train_base}^{{commit}}").strip()
    except subprocess.CalledProcessError as exc:
        raise Refusal(f"--train-base {train_base} is not a commit of {repo}") from exc
    for b in sorted(bases):
        ok = subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", b, sha]
        ).returncode
        if ok != 0:
            raise Refusal(f"group base {b} is not an ancestor of the train base {sha}")
    return sha


def build_combined(
    repo: Path, groups: Sequence[Mapping[str, Any]], tree: Path, base_sha: str
) -> None:
    owner: dict[str, tuple[str, str]] = {}
    for g in groups:
        for p in group_added(repo, g):
            entry = git(repo, "ls-tree", g["head"], "--", p).split()
            if len(entry) < 3 or entry[0] != "100644" or entry[1] != "blob":
                raise Refusal(
                    f"group {g.get('short')}: {p} is not a regular file (git mode {entry[:1]})"
                )
            blob = entry[2]
            if p in owner and owner[p][1] != blob:
                raise Refusal(
                    f"{p} is added by {owner[p][0]} and {g.get('short')} with different bytes"
                )
            owner[p] = (str(g.get("short")), blob)
    for p in sorted(owner):
        if git(repo, "ls-tree", base_sha, "--", p).strip():
            raise Refusal(f"{p} already exists on the train base {base_sha}")
    git(repo, "worktree", "add", "-q", "--detach", str(tree), base_sha)
    for p, (_short, blob) in sorted(owner.items()):
        target = tree / p
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(
            subprocess.run(
                ["git", "-C", str(repo), "cat-file", "blob", blob],
                capture_output=True,
                check=True,
            ).stdout
        )
    git(tree, "add", "--", *sorted(owner))
    git(
        tree,
        "-c",
        "user.name=waiver-neighbour-precheck",
        "-c",
        "user.email=precheck@invalid",
        "commit",
        "-q",
        "--no-verify",
        "-m",
        "combined staged groups (local pre-check only)",
    )


def train_plans(
    groups: Sequence[Mapping[str, Any]],
    each_group: bool,
    prefixes: bool,
    leave_one_out: bool,
) -> list[tuple[str, list[Mapping[str, Any]]]]:
    def name(g: Mapping[str, Any]) -> str:
        return str(g.get("short") or g.get("group"))

    plans: list[tuple[str, list[Mapping[str, Any]]]] = [("combined", list(groups))]
    if each_group:
        plans += [(f"group-{name(g)}", [g]) for g in groups]
    if prefixes:
        plans += [(f"prefix-{i:02d}", list(groups[:i])) for i in range(1, len(groups))]
    if leave_one_out and len(groups) >= 2:
        plans += [
            (f"without-{name(g)}", [x for x in groups if x is not g]) for g in groups
        ]
    seen: set[tuple[str, ...]] = set()
    unique = []
    for plan_name, members in plans:
        key = tuple(sorted(name(g) for g in members))
        if key not in seen:
            seen.add(key)
            unique.append((plan_name, members))
    return unique


def run_train(a: argparse.Namespace, s: Settings) -> int:
    repo = Path(a.repo).resolve()
    groups = load_groups(Path(a.staged), a.group)
    plans = train_plans(groups, a.each_group, a.prefixes, a.leave_one_out)
    base_sha = resolve_train_base(repo, groups, a.train_base)
    work = s.out / "trees"
    made: list[Path] = []
    results = []
    # A killed earlier run can leave its worktrees under <out>/trees; they are
    # this tool's own, so remove them before the new run.
    for line in git(repo, "worktree", "list", "--porcelain").splitlines():
        if line.startswith("worktree "):
            path = Path(line.removeprefix("worktree ")).resolve()
            if work.resolve() in path.parents:
                git(repo, "worktree", "remove", "--force", str(path))
    try:
        base_tree = work / "base" / "rulespec-us"
        if base_tree.exists():
            raise Refusal(f"worktree path exists: {base_tree}")
        base_tree.parent.mkdir(parents=True, exist_ok=True)
        git(repo, "worktree", "add", "-q", "--detach", str(base_tree), base_sha)
        made.append(base_tree)
        trees = []
        # Create every tree before any fingerprint run: git writes to the
        # shared repository while the validator reads it make the run unsafe.
        for plan_name, members in plans:
            t = work / plan_name / "rulespec-us"
            if t.exists():
                raise Refusal(f"worktree path exists: {t}")
            t.parent.mkdir(parents=True, exist_ok=True)
            made.append(t)
            build_combined(repo, members, t, base_sha)
            trees.append((plan_name, members, t))
        for plan_name, members, t in trees:
            print(f"== {plan_name}: {len(members)} group(s)", flush=True)
            r = check_trees(base_tree, t, s, s.out / plan_name)
            r["groups"] = [g.get("short") or g.get("group") for g in members]
            results.append(r)
    finally:
        for t in made:
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(t)],
                check=False,
                capture_output=True,
            )
    summary = {
        "schema": SCHEMA,
        "train_base": base_sha,
        "runs": [
            {"name": n, "result": r["result"], "failures": len(r["failures"])}
            for (n, _m), r in zip(plans, results)
        ],
    }
    write_atomic(s.out / "train.json", json.dumps(summary, indent=1))
    ok = len(results) == len(plans) and all(r["result"] == "PASS" for r in results)
    print(
        f"train {'PASS' if ok else 'REFUSE'} on {base_sha[:12]}: "
        + ", ".join(f"{x['name']}={x['result']}" for x in summary["runs"])
    )
    return 0 if ok else 1


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def _common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--encoder-python", help="interpreter of the pinned encoder (default: this one)"
    )
    ap.add_argument(
        "--selector-python",
        help="interpreter of the encoder whose waiver scope selector runs (default: the pinned "
        "one; it must not be older). Encoder 0.2.2248 took more than 10 minutes for 200 "
        "ledger paths; a newer encoder selects the whole tree in minutes.",
    )
    ap.add_argument("--corpus-path", required=True)
    ap.add_argument("--axiom-rules-engine-path", required=True)
    ap.add_argument("--axiom-compose-path", required=True)
    ap.add_argument(
        "--trust-roots",
        required=True,
        help="JSON with the public corpus/apply/eval verification keys",
    )
    ap.add_argument(
        "--preload", help="Python file run in each fingerprint process first"
    )
    ap.add_argument(
        "--allow-preload",
        action="store_true",
        help="accept --preload (it can change the validator; the report records it)",
    )
    ap.add_argument(
        "--complete",
        action="store_true",
        help="fingerprint every reader even after the first refusal (diagnostics)",
    )
    ap.add_argument(
        "--env",
        dest="extra_variables",
        action="append",
        default=[],
        help="KEY=VALUE for every encoder process (recorded as a hash)",
    )
    ap.add_argument("--compare", choices=("ledger", "base"), default="ledger")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=6)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--out", required=True)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_fingerprint"]:
        return run_fingerprint_child(argv[1:])
    if argv[:1] == ["_identity"]:
        print(json.dumps(encoder_identity()))
        return 0
    if argv[:1] == ["_analyse"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("--base-tree", required=True, type=Path)
        ap.add_argument("--candidate-tree", required=True, type=Path)
        ap.add_argument("--added", required=True, type=Path)
        a = ap.parse_args(argv[1:])
        print(
            json.dumps(
                analyse(
                    a.candidate_tree.resolve(),
                    a.base_tree.resolve(),
                    json.loads(a.added.read_text()),
                )
            )
        )
        return 0
    if argv[:1] == ["_select"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("--base-tree", required=True, type=Path)
        ap.add_argument("--candidate-tree", required=True, type=Path)
        ap.add_argument("--added", required=True, type=Path)
        a = ap.parse_args(argv[1:])
        print(
            json.dumps(
                select(a.candidate_tree.resolve(), json.loads(a.added.read_text()))
            )
        )
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("check", help="one base tree and one candidate tree")
    c.add_argument("--base-tree", required=True)
    c.add_argument("--candidate-tree", required=True)
    _common(c)
    t = sub.add_parser("train", help="staged groups on one combined tree")
    t.add_argument("--repo", required=True)
    t.add_argument("--staged", required=True)
    t.add_argument("--group", action="append", default=[])
    t.add_argument("--each-group", action="store_true")
    t.add_argument("--prefixes", action="store_true")
    t.add_argument("--leave-one-out", action="store_true")
    t.add_argument(
        "--train-base",
        required=True,
        help="commit to build every tree on (for example the current main), or "
        "'group-base' for the shared base of the groups",
    )
    _common(t)
    a = ap.parse_args(argv)
    try:
        s = Settings(a)
        if a.mode == "check":
            r = check_trees(
                Path(a.base_tree).resolve(), Path(a.candidate_tree).resolve(), s, s.out
            )
            return 0 if r["result"] == "PASS" else 1
        return run_train(a, s)
    except Refusal as exc:
        print(f"precheck REFUSE: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - any tool error refuses
        print(f"precheck ERROR (refuse): {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
