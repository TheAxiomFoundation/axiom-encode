"""Fix text for a duplicate key that a YAML merge key causes."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import validator_pipeline as vp

NOTE = "Fix: this mapping holds a YAML merge key (`<<`)"

# The shape a model wrote to shorten a long module: one anchored rule, then
# rules that merge it and write their own `name`.
MERGED_RULES = (
    "rules:\n"
    "  - &person_rule\n"
    "    name: first\n"
    "    entity: Person\n"
    "  - <<: *person_rule\n"
    "    name: second\n"
)


def _issue(content: str) -> str | None:
    try:
        vp._safe_load_unique_keys(content)
    except (yaml.YAMLError, ValueError) as exc:
        return vp._yaml_parse_issue(Path("rules.yaml"), exc)
    return None


@pytest.mark.parametrize(
    "content",
    [
        MERGED_RULES,
        # The merge key after the key it repeats.
        "base: &base\n  k: 1\ncase:\n  k: 2\n  <<: *base\n",
        # A list of merged mappings.
        "a: &a\n  k: 1\nb: &b\n  j: 2\ncase:\n  <<: [*a, *b]\n  j: 3\n",
        # The key repeats only between two merged mappings.
        "a: &a\n  k: 1\nb: &b\n  k: 2\ncase:\n  <<: [*a, *b]\n  j: 3\n",
    ],
)
def test_duplicate_from_a_merge_key_is_refused_with_the_fix_text(content):
    issue = _issue(content)

    assert issue is not None
    assert issue.startswith("rules.yaml YAML parse failed: ")
    assert "found duplicate key" in issue
    assert NOTE in issue
    assert "do not use YAML anchors" in issue
    assert "write every rule and every case in full" in issue
    assert evals.classify_validation_issue(issue) == "schema"


def test_the_refusal_names_the_key_and_its_line():
    issue = _issue(MERGED_RULES)

    assert issue is not None
    assert "found duplicate key 'name'" in issue
    assert "line 6, column 5" in issue


@pytest.mark.parametrize(
    "content",
    [
        "rules:\n  - name: a\n    name: b\n",
        "a: 1\na: 2\n",
        # An alias without a merge key: a literal duplicate beside it.
        "base: &base\n  k: 1\ncase:\n  ref: *base\n  x: 1\n  x: 2\n",
        # A merge key in the mapping, but the repeated key is not a merged one.
        "base: &base\n  k: 1\ncase:\n  <<: *base\n  x: 1\n  x: 2\n",
    ],
)
def test_literal_duplicate_keys_keep_the_bare_message(content):
    issue = _issue(content)

    assert issue is not None
    assert "found duplicate key" in issue
    assert NOTE not in issue


@pytest.mark.parametrize(
    "content",
    [
        # No key is repeated: the strict loader still reads these.
        "base: &base\n  k: 1\ncase:\n  <<: *base\n  j: 2\n",
        "base: &base\n  k: 1\ncase: *base\n",
    ],
)
def test_merge_keys_and_aliases_without_a_repeated_key_still_load(content):
    assert _issue(content) is None
