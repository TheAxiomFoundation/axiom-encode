"""Fix text for a YAML parse failure at a `: ` inside a plain scalar."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import validator_pipeline as vp

PREFIX = "rules.yaml YAML parse failed: mapping values are not allowed here"
FORMULA_FIX = "writes a formula as a plain YAML scalar"
GENERIC_FIX = "Fix: if the value on that line holds `: `"


def _issue(content: str) -> str | None:
    try:
        vp._safe_load_unique_keys(content)
    except (yaml.YAMLError, ValueError) as exc:
        return vp._yaml_parse_issue(Path("rules.yaml"), exc)
    return None


@pytest.mark.parametrize(
    ("content", "line"),
    [
        ("rules:\n  - name: a\n    formula: if gate: amount else: 0\n", 3),
        ("rules:\n  - formula: if gate: amount else: 0\n", 2),
        (
            "versions:\n  - effective_from: '2025-01-01'\n    formula:   if a: b else: c\n",
            3,
        ),
    ],
)
def test_plain_formula_line_gets_the_block_scalar_fix_with_its_line(content, line):
    issue = _issue(content)

    assert issue is not None
    # The eval-time repair recognizes the failure by this exact prefix.
    assert issue.startswith(PREFIX)
    assert f"\nFix: line {line} {FORMULA_FIX}" in issue
    assert "`formula: |-`" in issue
    assert GENERIC_FIX not in issue
    assert evals.classify_validation_issue(issue) == "schema"


@pytest.mark.parametrize(
    "content",
    [
        "rules:\n  - description: see: this\n",
        "rules:\n  - formula: amount +\n      if gate: 1 else: 0\n",
        "rules:\n  - formulae: if gate: 1 else: 0\n",
        # The mark is at the `formula:` key itself: an indentation error.
        "rules:\n  - name: a\n    description: some text\n      formula: a + b\n",
        "rules:\n  - description: see the\n      formula: if a: b else: 0\n",
    ],
)
def test_other_plain_scalar_colon_gets_the_conditional_fix(content):
    issue = _issue(content)

    assert issue is not None
    assert issue.startswith(PREFIX)
    assert GENERIC_FIX in issue
    assert "correct its indentation" in issue
    assert FORMULA_FIX not in issue
    assert evals.classify_validation_issue(issue) == "schema"


@pytest.mark.parametrize(
    "content",
    [
        "rules: [1\n",
        "rules:\n  - name: a\n  name: b\n  name: c\n",
        "rules:\n\t- name: a\n",
        "rules:\n  - {name: a, formula: [1}\n",
    ],
)
def test_other_parse_failures_get_no_fix_text(content):
    issue = _issue(content)

    assert issue is not None
    assert issue.startswith("rules.yaml YAML parse failed: ")
    assert "Fix:" not in issue


@pytest.mark.parametrize(
    "content",
    [
        "rules:\n  - formula: |-\n      if gate: amount else: 0\n",
        "rules:\n  - formula: 'if gate: amount else: 0'\n",
        'rules:\n  - formula: "if gate: amount else: 0"\n',
        "rules:\n  - formula: >-\n      if gate: amount else: 0\n",
    ],
)
def test_block_and_quoted_formulas_parse(content):
    assert _issue(content) is None


def test_hint_reads_only_the_parser_problem_and_mark():
    class Other(Exception):
        problem = "found duplicate key 'rules'"

    class NoMark(Exception):
        problem = "mapping values are not allowed here"

    assert vp._yaml_plain_scalar_colon_hint(ValueError("bad")) == ""
    assert vp._yaml_plain_scalar_colon_hint(Other()) == ""
    assert vp._yaml_plain_scalar_colon_hint(NoMark()).startswith(f"\n{GENERIC_FIX}")


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\x85", "\u2028"])
def test_the_marked_line_is_found_after_any_yaml_line_break(line_break):
    content = line_break.join(
        ["rules:", "  - name: a", "    formula: if gate: amount else: 0", ""]
    )

    issue = _issue(content)

    assert issue is not None
    assert f"\nFix: line 3 {FORMULA_FIX}" in issue
