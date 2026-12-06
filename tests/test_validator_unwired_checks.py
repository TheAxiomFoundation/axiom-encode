"""Every ``ValidatorPipeline._check_*`` method is called by encoder code.

The RuleSpec migration (``f20a36393``, 2026-04-26) replaced the body of
``_run_ci`` and dropped the call of every check in the old one. The methods
stayed, so for seven months a prompt sentence could name a "CI failure" that no
validator raised. This test fails when a ``_check_*`` method has no caller in
``src/axiom_encode`` or ``scripts``, so a check cannot lose its call unseen
again.
"""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE = REPO_ROOT / "src" / "axiom_encode" / "harness" / "validator_pipeline.py"

#: Methods with no caller that still await a decision: wire each as a
#: report-only (``enforcement="advisory"``) check, or delete it with its tests.
#: Do not add a name here; remove a name when its method is wired or deleted.
KNOWN_UNWIRED = frozenset(
    {
        # Called by tests only. Both need a corpus release, and no
        # ``module.status: stub`` file is on ``rulespec-us`` main.
        "_check_promoted_stub_file",
        "_check_imported_stub_dependencies",
        # Called by tests only.
        "_check_cross_statute_definition_imports",
        # No caller at all.
        "_check_resolved_canonical_concept_imports",
        "_check_resolved_defined_term_imports",
    }
)


@cache
def _check_method_names() -> frozenset[str]:
    tree = ast.parse(PIPELINE.read_text(encoding="utf-8"))
    pipeline_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ValidatorPipeline"
    )
    return frozenset(
        node.name
        for node in pipeline_class.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_check_")
    )


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """Ids of the string constants that are docstrings."""
    nodes: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = node.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            nodes.add(id(body[0].value))
    return nodes


@cache
def _referenced_names() -> frozenset[str]:
    """Names used as an attribute or a bare name in encoder code.

    A ``def`` is not a use, so a method that only defines itself is absent.
    A name inside a string counts too (``getattr(self, "_check_x")``), but a
    mention in a docstring does not.

    Limits: a use is matched by name alone, so a same-named attribute of
    another class counts, and so does a call from a method that itself has no
    caller.
    """
    used: set[str] = set()
    roots = (REPO_ROOT / "src" / "axiom_encode", REPO_ROOT / "scripts")
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            docstrings = _docstring_nodes(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    used.add(node.attr)
                elif isinstance(node, ast.Name):
                    used.add(node.id)
                elif (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstrings
                ):
                    used.update(re.findall(r"\b_check_[a-z0-9_]+\b", node.value))
    return frozenset(used)


def test_every_check_method_has_a_caller_in_encoder_code():
    unwired = _check_method_names() - _referenced_names()

    assert unwired - KNOWN_UNWIRED == set(), (
        "ValidatorPipeline check methods with no caller in src/axiom_encode or "
        "scripts: wire each as a check or delete it"
    )


def test_known_unwired_list_holds_only_unwired_methods():
    """A name leaves the list when its method is wired or deleted."""
    unwired = _check_method_names() - _referenced_names()

    assert KNOWN_UNWIRED - unwired == set()
