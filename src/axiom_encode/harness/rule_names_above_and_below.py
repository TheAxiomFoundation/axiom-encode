"""A rule name can stand in one module only along a path of provisions.

``273/2/j.yaml`` holds paragraph (j) and ``273/2/j/2/i.yaml`` a paragraph of
it. A program that needs both loads both files, and the compiler refuses a
second rule with the same name ("duplicate derived rule"). The sibling check
compares the modules of one directory, so it does not see such a pair.

Relations are other than rules that compute. Two modules that aggregate over
one data relation must both declare it, and the compiler reads two equal
declarations as one. A source relation has a name of its own for the compiler.

The modules above are read where the file is stored. ``encode --apply
--apply-target-only`` takes them out of its overlay, so there only the
validation of the whole repository sees such a pair.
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
        "contains this one, or of a provision that this one contains. Two equal "
        "`data_relation` declarations and a `source_relation` can share a name."
    ),
    why=(
        "A program that loads both modules does not compile: the compiler "
        "refuses the second rule with the name. It still merges two equal "
        "parameters, with a warning."
    ),
    fix=(
        "If the rule states the same result as the rule of the named module, "
        "import that rule. If it states another result, give it a name that "
        "says what this provision states. A data relation that both modules use "
        "needs the same declaration in both."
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
    """Return the kind and the relation of each rule of the module with the name."""

    return [
        (str(rule.get("kind") or "").strip().lower(), rule.get("data_relation"))
        for rule in yaml.safe_load(content)["rules"]
        if isinstance(rule, dict) and str(rule.get("name") or "").strip() == name
    ]


def _can_share_a_name(first: tuple[str, Any], second: tuple[str, Any]) -> bool:
    """Whether the compiler takes both rules in one program."""

    kinds = {first[0], second[0]}
    return "source_relation" in kinds or (
        kinds == {"data_relation"} and first[1] == second[1]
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
    others = above
    # An absent folder is not listed: the waiver audit cannot place such a read.
    if (below := rules_file.with_suffix("")).is_dir():
        others = [*above, *sorted(below.rglob("*.yaml"))]
    jurisdiction = rules_file.parents[len(above) + 1]
    return [
        ValidationIssue(
            "Rule name taken above or below: "
            f"rule `{name}` is also a rule of "
            f"`{other.relative_to(jurisdiction).as_posix()}`. "
            "A program that loads both modules does not compile. If the two "
            "rules state the same result, import that rule; if not, give this "
            "rule a name that says what this provision states. A data relation "
            "that both modules use needs the same declaration in both.",
            check=CHECK_NAME_ABOVE_OR_BELOW,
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
