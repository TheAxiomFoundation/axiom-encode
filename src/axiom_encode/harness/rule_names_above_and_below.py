"""A rule name can stand in one module only along a path of provisions.

``273/2/j.yaml`` holds paragraph (j) and ``273/2/j/2/i.yaml`` a paragraph of
it. A program that needs both loads both files, and the compiler refuses a
second rule with the same name ("duplicate derived rule"). The sibling check
compares the modules of one directory, so it does not see such a pair.
"""

from __future__ import annotations

from pathlib import Path

from axiom_encode.checks import ValidationIssue, declare_check
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS

CHECK_NAME_ABOVE_OR_BELOW = declare_check(
    "module:rule-name/taken-above-or-below",
    title="A rule has the name of a rule of a module above or below it",
    requires=(
        "No rule has the name of a rule in a module of a provision that "
        "contains this one, or of a provision that this one contains."
    ),
    why=(
        "A program that loads both modules does not compile: the compiler "
        "refuses the second rule with the name."
    ),
    fix=(
        "If the rule states the same result as the rule of the named module, "
        "import that rule. If it states another result, give it a name that "
        "says what this provision states."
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
    others = [path for path in above if path.is_file()]
    # An absent folder is not listed: the waiver audit cannot place such a read.
    if (below := rules_file.with_suffix("")).is_dir():
        others += sorted(below.rglob("*.yaml"))
    jurisdiction = rules_file.parents[len(above) + 1]
    return [
        ValidationIssue(
            "Rule name taken above or below: "
            f"rule `{name}` is also a rule of "
            f"`{other.relative_to(jurisdiction).as_posix()}`. "
            "A program that loads both modules does not compile. If the two "
            "rules state the same result, import that rule; if not, give this "
            "rule a name that says what this provision states.",
            check=CHECK_NAME_ABOVE_OR_BELOW,
        )
        for other in others
        if not other.name.endswith(".test.yaml")
        for name in sorted(names & _rulespec_rule_names_from_file(other))
    ]
