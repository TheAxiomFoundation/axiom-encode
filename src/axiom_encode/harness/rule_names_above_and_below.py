"""A rule name can stand in one module only along a path of provisions.

``273/2/j.yaml`` holds paragraph (j) and ``273/2/j/2/i.yaml`` a paragraph of
it. A program that needs both loads both files. The compiler refuses a second
derived rule with one name ("duplicate derived rule"), and newer compilers
refuse a parameter or a relation with the name of a derived rule. The sibling
check compares the modules of one directory, so it does not see such a pair.

Two relations of one arity are not refused. The compiler names a relation by
its module and binds each formula to the relation of its own module, so each
module that aggregates over a relation declares it under the same name. With
different arity, the compiler refuses a formula over them.

The modules above are read where the file is stored. ``encode --apply
--apply-target-only`` takes them out of its overlay, except those that the
candidate imports, so the check does not see them there. The path ends at the
nearest folder of modules (``statutes``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from axiom_encode.checks import ValidationIssue, declare_check
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS

CHECK_NAME_ABOVE_OR_BELOW = declare_check(
    "module:rule-name/taken-above-or-below",
    title="A rule has the name of a rule of a module above or below it",
    requires=(
        "No rule has the name of a rule in a module of a provision that "
        "contains this one, or of a provision that this one contains. Two "
        "relations of one arity and a `source_relation` can share a name."
    ),
    why=(
        "A program that loads both modules can fail to compile, or a formula "
        "can read the wrong one of the two rules."
    ),
    fix=(
        "If the rule states another result than the rule of the named module, "
        "give it a name that says what this provision states. If it states the "
        "same result, keep one rule: import the rule of a module below this one. "
        "A module above can't be imported, so declare an input with that name."
    ),
    cause="encoder_output",
    gate="ci",
    site=(
        "axiom_encode/harness/rule_names_above_and_below.py:"
        "find_rule_names_taken_above_or_below"
    ),
)


def modules_above(rules_file: Path) -> list[Path] | None:
    """Return where the modules of the containing provisions would be stored.

    ``None`` means that the file does not stand below a folder of modules.
    """

    folders = list(rules_file.parents)
    for depth, folder in enumerate(folders):
        if folder.name in RULESPEC_ATOMIC_MODULE_ROOTS:
            return [below.with_name(f"{below.name}.yaml") for below in folders[:depth]]
    return None


def _declarations(content: str, name: str) -> list[tuple[str, Any]]:
    """Return the kind and the arity of each rule of the module with the name."""

    found = []
    for rule in yaml.safe_load(content)["rules"]:
        if isinstance(rule, dict) and str(rule.get("name") or "").strip() == name:
            kind = str(rule.get("kind") or "").strip().lower()
            relation = rule.get(kind)
            arity = relation.get("arity") if isinstance(relation, dict) else None
            found.append((kind, arity))
    return found


def _can_share_a_name(first: tuple[str, Any], second: tuple[str, Any]) -> bool:
    """Whether the compiler takes both rules in one program."""

    kinds = {first[0], second[0]}
    return "source_relation" in kinds or (
        kinds <= {"data_relation", "derived_relation"}
        and first[1] is not None
        and first[1] == second[1]
    )


def find_rule_names_taken_above_or_below(
    content: str, rules_file: Path
) -> list[ValidationIssue]:
    """Reject a rule name that a module above or below this one has too."""

    from axiom_encode.harness.validator_pipeline import (
        _rulespec_rule_names_from_content,
        _rulespec_rule_names_from_file,
    )

    names = _rulespec_rule_names_from_content(content)
    above = modules_above(rules_file)
    if above is None:
        return []
    below = sorted(rules_file.with_suffix("").rglob("*.yaml"))
    jurisdiction = rules_file.parents[len(above) + 1]
    return [
        ValidationIssue(
            "Rule name taken above or below: "
            f"rule `{name}` is also a rule of "
            f"`{other.relative_to(jurisdiction).as_posix()}`. "
            "A program that loads both modules can fail to compile. If this rule "
            "states another result, give it a name that says what this provision "
            f"states. If it states the same result, {same}.",
            check=CHECK_NAME_ABOVE_OR_BELOW,
        )
        for others, same in (
            (
                above,
                "remove it and declare an input with that name if another rule "
                "here needs the result; a module above can't be imported",
            ),
            (below, "import that rule instead"),
        )
        for other in others
        if not other.name.endswith(".test.yaml")
        for name in sorted(names & _rulespec_rule_names_from_file(other))
        if not all(
            _can_share_a_name(own, taken)
            for own in _declarations(content, name)
            for taken in _declarations(other.read_text(), name)
        )
    ]
