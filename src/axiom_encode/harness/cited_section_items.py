"""An item of a formula that another section of the Act works out.

"Net income is the net income, calculated using the formula in section ME 3" makes a
list of items look like a computation of its own, but the arithmetic is in section
ME 3, and so is its proof. The list needs no case of its own when the module imports
that amount from the module of section ME 3 and uses it in every amount that it gives.
An input keeps the demand, and so does a list with arithmetic, a condition or a limit.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .imported_export_evidence import ResolvedImportedExport, _named, _payload
from .same_case_execution import SameCaseEvidence

# A whole section of the same Act: not "section ME 3(2)", "section 8 of the Tax Act"
# or "section ME 3 or ME 4".
_ELSEWHERE = re.compile(
    r"\b(?:calculated|computed)\s+(?:using\s+the\s+formula\s+in|under)\s+section\s+"
    r"(?P<section>(?:[A-Z]{1,3}\s)?\d+[A-Z]{0,3})\b"
    r"(?!\s*\(|\s+(?:of|in)\s+(?:the|that|an?)\s|,?\s+(?:and|or|to)\s+(?:[A-Z]{1,3}\s)?\d)"
)
_IS = re.compile(r"\b(?:is|are|means)\s[^.:;]*\Z", re.IGNORECASE)
# A condition or a limit in words that the shared readers of operations don't know.
_MORE = re.compile(
    r"\b(?:if|unless|except|when|where|while|until|only|but|not|no|nil|zero|provided"
    r"|however|instead|otherwise|without|ignor\w*|disregard\w*|treat\w*|limit\w*"
    r"|(?:max|min)imum|at\s+(?:least|most)|half|double|twice|nearest|round\w*"
    r"|calculated|computed|determined)\b",
    re.IGNORECASE,
)
_NO_AMOUNT = frozenset(("judgment", "boolean", "bool", "text", "string", "date"))


def cited_sections(clause: str, citation: str) -> tuple[str, ...]:
    """The other sections that work out an item, if the clause states nothing else.

    The clause has to say what something is: "a person with an amount calculated under
    section ME 3 must file a return" gives no item.
    """
    from . import source_completeness as s

    act, _, own = citation.strip("/").rpartition("/section/")
    rest = _ELSEWHERE.sub(" ", clause)
    more = (_MORE, s._UNREAD_OPERATION, *s._MARKED_CLAUSE_OPERATIONS.values())
    items = list(_ELSEWHERE.finditer(clause))
    sections = [item["section"].lower().replace(" ", "-") for item in items]
    if (
        not act.startswith("nz/statute/")
        or not all(_IS.search(clause[: item.start()]) for item in items)
        or own.split("/")[0] in sections
        or s.source_states_explicit_computation(rest)
        or s._formula_operation_kinds(rest)
        or any(words.search(rest) for words in more)
    ):
        return ()
    return tuple(f"{act}/section/{section}" for section in sections)


def _given_amounts(rules: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """The amounts that a module gives: numeric rules that no other rule reads."""
    from . import source_completeness as s

    read = {
        (name, other)
        for other, rule in rules.items()
        for version in rule.get("versions") or ()
        for name in s._formula_read_names(str(version.get("formula")))
        if name != other
    }
    return {
        name
        for name, rule in rules.items()
        if rule.get("kind") == "derived"
        and str(rule.get("dtype")).lower() not in _NO_AMOUNT
        and name not in {name for name, _other in read}
    }


def _imported_from(section: str, exports: Sequence[ResolvedImportedExport]) -> set[str]:
    """The imported names of the amounts that the module of a section gives."""
    from . import source_completeness as s

    names = set()
    for export in exports:
        module = (export.canonical_target or export.import_uri).partition("#")[0]
        if module in s._own_unit_targets(section):
            rules = _named(_payload(export.content) or {}, "rules") or {}
            names |= _given_amounts(rules) & {export.export_name}
    return names


def uses_amounts_of(
    sections: Sequence[str],
    *,
    exports: Sequence[ResolvedImportedExport],
    rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    formula_environment: dict[str, Any],
    evidence: SameCaseEvidence | None,
    content: str,
) -> bool:
    """Whether every amount that the module gives uses an import from each section."""
    from . import source_completeness as s

    def used(name: str) -> set[str]:
        """What an amount is made of in some case, past the rules that it reads.

        A name in a condition doesn't count, and neither does one times zero.
        """
        names: set[str] = set()
        for case in asserted_by_rule.get(name, ()):
            recorded = evidence.values(case, content) if evidence is not None else None
            environment = {**formula_environment, **(recorded[0] if recorded else {})}
            known = s._case_asserted_dependency_environment(
                rules, case, formula_environment=environment
            )
            reached = {
                "formula_environment": environment,
                "dependency_environment": known,
            }
            execution = s._case_formula_execution(rules[name], case, **reached)
            if execution is None:
                continue
            written_out = s._expand_reached_formula_dependencies(
                execution.leaf, principal_rules=rules, case=case, **reached
            )
            constants = s._formula_environment_for_case(formula_environment, case)
            names |= s._formula_read_names(
                s._simplified_formula_text(written_out, environment=constants)
            )
        return names

    amounts = [used(name) for name in _given_amounts(rules)]
    imported = [_imported_from(section, exports) for section in sections]
    return bool(amounts and imported) and all(
        names & amount for names in imported for amount in amounts
    )
