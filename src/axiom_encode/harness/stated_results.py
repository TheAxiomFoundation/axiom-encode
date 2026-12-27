"""Count the imported results that a case states as known values.

Beside its own results, a case may assert a result of an imported file under `output`, by
its full address. The engine works that result out from the facts of the case, so it is as
sure as a fact, and here the case is read as if the result stood under `input`. A result
isn't free of the facts behind it, nor of another result that shares a fact with it: once
a check changes one of them, the other isn't known any more.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import yaml

from axiom_encode.checks import (
    IssueSubject,
    ValidationIssue,
    advisory_issue_records,
    advisory_review_context,
    declare_check,
)
from axiom_encode.harness.unique_key_yaml import safe_load_unique_keys_with_position

if TYPE_CHECKING:
    from axiom_encode.harness.import_reads import ImportedProgram

Facts = dict[str, Any]

#: Beside `input`, in a case as :class:`StatedResults` reads it: its facts, and for each of
#: them the ones that it isn't free of.
TIES = "ties of the stated results"

CHECK_STATED_RESULT = declare_check(
    "complete-source-unit:tests/stated-imported-result",
    title="Test cases rest on a stated imported result",
    requires=(
        "The named rule reads the named imported result as the page says: it is the "
        "result that the page means, for the same person or household and the same time, "
        "and the rule reads it the right way round. No other result that the page takes "
        "from elsewhere is missing in the rule."
    ),
    why=(
        "The named cases show a condition of the rule by a result of another file. Only "
        "a reader of both pages can tell whether it is the right one."
    ),
    fix=(
        "Import the result that the page names, and correct the formula and the cases. "
        "Change nothing if the rule reads the result as the page says."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/stated_results.py:StatedResults.for_the_reviewer",
    severity="info",
    enforcement="advisory",
)


def known_facts(case: Mapping[str, Any]) -> Any:
    """The facts of a case that are still known after a check has changed some."""

    facts = case.get("input")
    if TIES not in case or not isinstance(facts, dict):
        return facts
    given, ties = case[TIES]
    changed = {
        key
        for key in facts.keys() | given.keys()
        if key not in facts
        or key not in given
        or (type(facts[key]), facts[key]) != (type(given[key]), given[key])
    }
    return {k: v for k, v in facts.items() if changed.isdisjoint(ties.get(k, ()))}


def _name(address: Any) -> str:
    return str(address).rpartition("#")[2].rpartition(".")[2]


def _value(value: Any) -> Any:
    """One yes, no or number as a fact has it; None for anything else."""

    if value in ("holds", "not_holds"):
        return value == "holds"
    return value if isinstance(value, (bool, int, float)) else None


def _names(facts: Any) -> set[str]:
    """The names of the facts under `input`, those in its rows included."""

    if isinstance(facts, list):
        return set().union(*map(_names, facts))
    if not isinstance(facts, dict):
        return set()
    return {_name(key) for key in facts} | _names(list(facts.values()))


def _imports(module: Facts) -> list[str]:
    items = module.get("imports")
    return [i for i in items if isinstance(i, str)] if isinstance(items, list) else []


def states_a_result(module: Facts, cases: Sequence[Any] | None) -> bool:
    """Whether a case asserts, by its address, something that the module imports."""

    imports = set(_imports(module))
    return any(
        isinstance(case, dict)
        and isinstance(case.get("output"), dict)
        and not imports.isdisjoint(case["output"])
        for case in cases or ()
    )


def _notes(
    stated: Mapping[str, list[Any]], readers: Callable[[str], Iterable[Any]]
) -> tuple[ValidationIssue, ...]:
    return tuple(
        ValidationIssue(
            f"[complete-source-unit:tests] Rule `{rule}` reads the imported result "
            f"`{address}`, which these test cases state: "
            + ", ".join(f"`{case}`" for case in stated[address]),
            check=CHECK_STATED_RESULT,
            subject=IssueSubject(rule=str(rule)),
        )
        for address in sorted(stated)
        for rule in readers(address)
    )


def _loaded(text: bytes | None) -> Any:
    try:
        return safe_load_unique_keys_with_position((text or b"").decode())
    except (yaml.YAMLError, ValueError, RecursionError):
        return None


def review_notes(rulespec: bytes, companion: bytes | None) -> str:
    """The same list for a review without the page check: every stated result."""

    from axiom_encode.harness.import_reads import words

    module, cases = _loaded(rulespec), _loaded(companion)
    cases = cases.get("cases") if isinstance(cases, dict) else cases
    if (
        not isinstance(module, dict)
        or not isinstance(cases, list)
        or not states_a_result(module, cases)
    ):
        return ""
    rules = module.get("rules")
    reads = {
        str(rule.get("name")): words(rule)
        for rule in (rules if isinstance(rules, list) else ())
        if isinstance(rule, dict)
    }
    stated: dict[str, list[Any]] = {}
    for case in cases:
        output = case.get("output") if isinstance(case, dict) else None
        for address in _imports(module) if isinstance(output, dict) else ():
            if address in output:
                stated.setdefault(address, []).append(case.get("name"))
    notes = _notes(stated, lambda a: [r for r, w in reads.items() if _name(a) in w])
    return advisory_review_context(advisory_issue_records(notes), source_in_prompt=True)


class StatedResults:
    """The cases of a file with the imported results that they state."""

    def __init__(self, module: Facts, program: ImportedProgram, cases: Sequence[Any]):
        rules, inputs = module.get("rules") or [], module.get("inputs") or []
        self.entities = {str(rule.get("name")): rule.get("entity") for rule in rules}
        own = self.entities.keys() | {
            str(item.get("name") if isinstance(item, dict) else item) for item in inputs
        }
        self.words = program.words
        given = _names([c.get("input") for c in cases if isinstance(c, dict)])
        #: The facts behind each import.
        self.behind = {
            address: program.behind([address]) & given for address in _imports(module)
        }
        #: The imports that can be a known value, with their entity.
        self.results = {
            address: program.rules[address].get("entity")
            for address in self.behind
            if program.rules.get(address, {}).get("kind") == "derived"
            and _name(address) not in own
        }
        # An import of a whole file reads more than its address says. And a word that has
        # no place in the program may stand for a fact.
        if not all("#" in address for address in self.behind) or not program.all_placed(
            self.behind, given
        ):
            self.results = {}
        self.cases = [self._read(case) for case in cases]

    def _readers(self, address: Any) -> list[str]:
        """The rules of the file that read this name."""

        return [r for r in self.entities if _name(address) in self.words.get(r, ())]

    def for_the_reviewer(self) -> tuple[ValidationIssue, ...]:
        """Each rule that reads a stated result, with the result and its cases."""

        cases: dict[str, list[Any]] = {}
        for case in self.cases:
            if isinstance(case, dict) and TIES in case:
                for address in self.results.keys() & case["input"].keys():
                    cases.setdefault(address, []).append(case.get("name"))
        return _notes(cases, self._readers)

    def _read(self, case: Any) -> Any:
        """The case with the imported results that it states among its facts."""

        if not isinstance(case, dict) or "tables" in case:
            return case
        facts, output = case.get("input"), case.get("output")
        if not isinstance(facts, dict) or not isinstance(output, dict):
            return case
        about = {
            self.entities[_name(key)]
            for key in output
            if key not in self.results and _name(key) in self.entities
        }
        names = _names(facts)
        known = {
            address: _value(output[address])
            for address, entity in self.results.items()
            if about == {entity}
            and _name(address) not in names
            and _value(output.get(address)) is not None
        }
        if not known:
            return case
        kept = dict(known)
        ties = {
            address: {
                other
                for other in known
                if other != address and self.behind[address] & self.behind[other]
            }
            for address in known
        }
        for key, value in facts.items():
            on = {a for a, behind in self.behind.items() if _name(key) in behind}
            if on and on <= known.keys() and not self._readers(key):
                continue  # The file reads this fact only through the stated results.
            kept[key] = value
            ties[key] = on & known.keys()
            for address in ties[key]:
                ties[address].add(key)
        return {
            **case,
            "input": kept,
            "output": {key: v for key, v in output.items() if key not in known},
            TIES: (dict(kept), ties),
        }
