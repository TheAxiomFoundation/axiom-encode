"""Facts that a companion case borrows from another case.

A file that builds on long files needs every fact behind them in each of its cases. Such
a case may name the imported result under ``given`` instead, beside ``input`` or among
the facts of a row of a list::

    - name: only the work requirement keeps the person out
      period: 2026-10
      input:
        us:manual/page-1#input.lives_in_a_hospital: false
      given:
        us:manual/page-2#meets_work_requirement: not_holds
      output:
        us:manual/page-1#may_take_part: not_holds

The test runners put the facts behind the result in its place. They take them from the
first case that asserts this value and agrees with every fact given here: first among the
cases of this companion that have only facts and assert only results of page-2, then in
the companion of page-2, where a case may borrow in turn. The program works everything
out, the named result included. A program, a request and a rule file don't know the key.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.checks import ValidationIssue, declare_check

Facts = dict[str, Any]
#: The key of a case, or of a row of a list.
GIVEN = "given"
#: More companions than this never stand behind one another.
DEEPEST = 30

INSTRUCTION = (
    "- If the imports of this file bring many facts, a case may borrow them. Name the "
    f"imported result under `{GIVEN}`, beside `input` or in the person's row of a list: "
    f"`{GIVEN}: {{<jurisdiction>:<repo-path>#<imported_rule>: not_holds}}`, an amount to "
    "the cent. The test runner takes the facts behind it from the first case that "
    "asserts this value and agrees with every fact you give, and works everything out "
    "as if you had written them. That case stands in the `.test.yaml` of the imported "
    "file, or in this one: then it gives every fact under `input` and asserts only the "
    "imported result. One case lends for all results of the same file. Give every fact "
    "that this file reads itself, also if it stands behind the result too, and the facts "
    "of all other imports. Never put a result under `input`.\n"
)

CHECK_BORROWED_FACTS = declare_check(
    "tests:borrowed-facts/refused",
    title="A companion case borrows facts that no case lends",
    requires=(
        "One case asserts all values that stand under `given` for the same imported file "
        "and agrees with every fact given here. A fact that the case's own results also "
        "read is given here. A rule file never has the key."
    ),
    why="Without a case that lends them, the facts behind the named result are missing.",
    fix=(
        "Name values that a case in the companion of the imported file asserts, or add "
        "a case here that gives the facts and asserts only the imported result. Give a "
        "fact that this file reads itself under `input`."
    ),
    cause="encoder_output",
    gate="tests",
    site="axiom_encode/borrowed_facts.py:whole",
)


class Refused(ValueError):
    """Why a case can't lend its facts, or can't borrow what it names."""


def _load(text: str | bytes) -> Any:
    return yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def cases_of(companion: str | bytes | None) -> list[Any]:
    """The cases of a companion, or none if it can't be read."""

    try:
        cases = _load(companion or "")
    except (yaml.YAMLError, ValueError):
        return []
    cases = cases.get("cases") if isinstance(cases, dict) else cases
    return cases if isinstance(cases, list) else []


def used(cases: Any) -> bool:
    """Whether one of the cases, or a row of its lists, has the key."""

    return isinstance(cases, list) and any(
        isinstance(case, dict) and _borrowers(case) for case in cases
    )


def _borrowers(case: Facts) -> list[tuple[tuple[str, int] | None, Facts]]:
    """The rows of a case that have the key, by list and number, and last the case."""

    facts = case.get("input")
    rows = [
        ((key, number), row)
        for key, value in (facts.items() if isinstance(facts, dict) else ())
        if isinstance(value, list)
        for number, row in enumerate(value)
        if isinstance(row, dict)
    ]
    return [holder for holder in [*rows, (None, case)] if GIVEN in holder[1]]


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _same(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_same, left, right))
    if {type(left), type(right)} <= {int, float}:
        return Decimal(str(left)) == Decimal(str(right))
    return type(left) is type(right) and left == right


@dataclass(frozen=True)
class Loan:
    """The facts that one case lends to a case or a row, for results of one file."""

    place: tuple[str, int] | None
    own: Facts
    lender: str
    results: Facts
    facts: Facts


class Companions:
    """The companions of a checkout, and every fact of their cases."""

    def __init__(self, checkout: Path, file: str, cases: Sequence[Any]):
        self.checkout = checkout
        self.cases = {file: cases}
        self.lent: dict[int, Facts | Refused] = {}

    def _of(self, file: str) -> Sequence[Any]:
        if file not in self.cases:
            companion = self.checkout / f"{file.replace(':', '/', 1)}.test.yaml"
            found = ".." not in companion.parts and companion.is_file()
            self.cases[file] = cases_of(companion.read_bytes()) if found else []
        return self.cases[file]

    def facts(
        self,
        case: Facts,
        behind: tuple[str, ...],
        part: Callable[[Loan], Facts] = lambda loan: loan.facts,
    ) -> tuple[Facts, list[Loan]]:
        """Every fact of a case, with the part it needs of each loan, and the loans."""

        given = case.get("input") or {}
        if not isinstance(given, dict):
            raise Refused("`input` isn't a mapping")
        facts, loans = dict(given), []
        for place, holder in _borrowers(case):
            own = given if place is None else holder
            own = {name: value for name, value in own.items() if name != GIVEN}
            lent: Facts = {}
            for loan in self._loans(place, own, holder[GIVEN], behind):
                loans.append(loan)
                lent = {**part(loan), **lent}
            if place is None:
                facts = {**lent, **facts}
            else:
                facts[place[0]] = list(facts[place[0]])
                facts[place[0]][place[1]] = {**lent, **own}
        return facts, loans

    def _loans(
        self, place: Any, own: Facts, given: Any, behind: tuple[str, ...]
    ) -> Iterator[Loan]:
        files: dict[str, Facts] = {}
        for name, value in given.items() if isinstance(given, dict) else ():
            files.setdefault(str(name).split("#")[0], {})[name] = value
            if value is None or isinstance(value, (dict, list)):
                raise Refused(f"`{name}` needs one value")
        if not files:
            raise Refused(f"`{GIVEN}` names no result")
        agree = own
        for file, results in files.items():
            if file in behind:
                chain = " -> ".join((*behind, file))
                raise ValueError(f"the companions borrow in a circle: {chain}")
            if len(behind) > DEEPEST:
                raise ValueError(f"more than {DEEPEST} companions borrow in a row")
            lender, facts = self._lender(agree, file, results, behind)
            agree = {**facts, **agree}
            yield Loan(place, own, lender, results, facts)

    def _lender(
        self, agree: Facts, file: str, results: Facts, behind: tuple[str, ...]
    ) -> tuple[str, Facts]:
        why = ""
        for home in (behind[-1], file):
            for case in self._of(home):
                output = _output(case)
                if not all(
                    k in output and _same(output[k], results[k]) for k in results
                ):
                    continue
                if home != file and (
                    used([case])
                    or {str(name).split("#")[0] for name in output} != {file}
                ):
                    continue
                where = (
                    f"the companion of `{file}`" if home == file else "this companion"
                )
                lender = f"`{case.get('name')}` in {where}"
                try:
                    facts = self._every_fact(case, (*behind, file))
                    for name in agree:
                        if name in facts and not _same(agree[name], facts[name]):
                            raise Refused(
                                f"`{name}` is {facts[name]} there and {agree[name]} here"
                            )
                    return lender, facts
                except Refused as refusal:
                    why = why or f" ({lender}: {refusal})"
        named = " and ".join(f"`{name}` as {value}" for name, value in results.items())
        raise Refused(f"no case shows {named} with the facts given here{why}")

    def _every_fact(self, case: Facts, behind: tuple[str, ...]) -> Facts:
        if id(case) not in self.lent:
            try:
                if extra := {"tables", "expected_refusal"} & set(case):
                    raise Refused(f"it has `{min(extra)}`")
                self.lent[id(case)] = self.facts(case, behind)[0]
            except Refused as refusal:
                self.lent[id(case)] = refusal
        found = self.lent[id(case)]
        if isinstance(found, Refused):
            raise found
        return found


def _output(case: Any) -> Facts:
    output = case.get("output") if isinstance(case, dict) else None
    return output if isinstance(output, dict) else {}


class _Program:
    """What the rules of a compiled program read."""

    def __init__(self, compiled: Mapping[str, Any]):
        program = compiled["program"]
        self.names = {rule["id"]: rule["name"] for rule in program["derived"]}
        self.nodes = {
            (kind, item["name"]): item
            for kind, table in (("derived", "derived"), ("relation", "relations"))
            for item in program[table]
        }
        self.slots = {
            name: entry["slot"]
            for entry in compiled["metadata"]["input_catalog"]
            for name in entry["request_names"]
        }

    def reads(self, results: Iterable[str], past: Iterable[str] = ()) -> set[str]:
        """The facts and lists behind these results, but not those behind ``past``."""

        done = {("derived", self.names.get(result)) for result in past}
        queue = [("derived", self.names.get(result)) for result in results]
        while queue:
            item = queue.pop()
            if item not in done:
                done.add(item)
                queue += _named(self.nodes.get(item))
        return {name for kind, name in done if kind != "derived"}

    def only(self, facts: Facts, read: set[str]) -> Facts:
        return {
            name: [self.only(row, read) for row in value]
            if isinstance(value, list)
            else value
            for name, value in facts.items()
            if self.slots.get(name, name) in read | {"id", "entity_id"}
        }


def _named(node: Any) -> Iterator[tuple[str, str]]:
    """The rules, facts and lists that a part of the program names."""

    if isinstance(node, dict):
        kind = {"input_or_else": "input"}.get(node.get("kind"), node.get("kind"))
        if kind in ("derived", "input"):
            yield kind, node["name"]
        for key in ("relation", "source_relation", "member_relation"):
            if isinstance(node.get(key), str):
                yield "relation", node[key]
        node = list(node.values())
    for part in node if isinstance(node, list) else ():
        yield from _named(part)


def _plain(
    case: Facts, companions: Companions, file: str, program: _Program
) -> list[Facts]:
    """The case with every fact in place, and a case that checks each loan.

    A case asserts results about one kind of person or household only. So the borrowed
    values are asserted in cases of their own.
    """

    if extra := set(case) - {"name", "period", "input", GIVEN, "output"}:
        raise Refused(f"such a case can't have `{min(extra)}`")
    given = {place: holder[GIVEN] for place, holder in _borrowers(case)}

    def needed(loan: Loan) -> Facts:
        """The facts behind the results, if the rest of the case reads none of them.

        Otherwise its answer would hang on the case that lends them.
        """

        behind = program.reads(loan.results)
        if loan.place and any(("relation", name) in program.nodes for name in behind):
            raise Refused("a row can't hold the list that stands behind this result")
        cut = [*(given.get(None) or ()), *given[loan.place]]
        rest = program.reads(_output(case), past=cut)
        own = {program.slots.get(name, name) for name in loan.own}
        found = {
            name: value
            for name, value in program.only(loan.facts, behind).items()
            if program.slots.get(name, name) not in own
        }
        for name in found:
            if program.slots.get(name, name) in rest:
                raise Refused(
                    f"this case's own results also read `{name}`: give it here"
                )
        return found

    facts, loans = companions.facts(case, (file,), needed)
    checks = []
    for loan in loans:
        place = facts if loan.place is None else facts[loan.place[0]][loan.place[1]]
        place = {k: v for k, v in place.items() if k not in ("id", "entity_id")}
        name = f"{case.get('name')}, checking {loan.lender}"
        period = case.get("period")
        checks.append(dict(name=name, period=period, input=place, output=loan.results))
    plain = {key: value for key, value in case.items() if key != GIVEN}
    return [{**plain, "input": facts}, *checks]


def whole(
    cases: list[Any],
    *,
    rules_file: Path,
    content_root: Path,
    compiled: Mapping[str, Any],
) -> tuple[list[Any], list[str]]:
    """The cases of a file with every fact in place, and why some can't borrow theirs."""

    if not used(cases):
        return cases, []
    root = content_root.resolve()
    path = rules_file.resolve().relative_to(root).with_suffix("").as_posix()
    file, program = f"{root.name}:{path}", _Program(compiled)
    companions = Companions(root.parent, file, cases)
    found: list[Any] = []
    refused: list[str] = []
    for case in cases:
        try:
            found += _plain(case, companions, file, program) if used([case]) else [case]
        except (OSError, ValueError) as why:
            refused.append(
                issue(f"Test case `{case.get('name')}` can't borrow: {why}.")
            )
    return found, refused


def issue(message: str) -> str:
    return ValidationIssue(
        f"[tests:borrowed-facts] {message}", check=CHECK_BORROWED_FACTS
    )


def outside_a_test(rule_file: Any) -> list[str]:
    """The engine passes over the key in a rule file without a word."""

    found = isinstance(rule_file, dict) and GIVEN in rule_file
    return [issue(f"Only a companion test can have `{GIVEN}`.")] if found else []


def reviewer_note(companion: str | None, checkout: Path) -> str:
    """Who lends facts to the cases of a companion, for which results, and which facts."""

    cases = cases_of(companion)
    companions = Companions(checkout, "", cases)
    borrowers: list[str] = []
    lenders: dict[str, str] = {}
    rules: dict[str, str] = {}
    for case in cases:
        try:
            loans = companions.facts(case, ("",))[1] if used([case]) else ()
        except (OSError, ValueError):
            continue  # The test runner has refused it.
        for loan in loans:
            named = " and ".join(f"`{k}` as {v}" for k, v in loan.results.items())
            borrowers.append(
                f"- `{case.get('name')}` takes {named} from {loan.lender}. "
                f"It gives {_short(loan.own)}"
            )
            lenders[loan.lender] = f"- {loan.lender}: {_short(loan.facts)}"
            for name in loan.results:
                rules[name] = rules.get(name) or f"- `{name}`: {_said(checkout, name)}"
    if not borrowers:
        return ""
    return "\n".join(
        (
            "\n## Borrowed facts",
            f"A case with `{GIVEN}` names an imported result, and the test runner takes "
            "the facts behind it from the case shown here. The program works everything "
            "out. Ask two things. Do the facts of both cases describe the same person, "
            "family and month? Does the imported rule say what this file takes it for: "
            "the same person, month and unit, and the right way round? A difference is a "
            "blocking issue.",
            *borrowers,
            "The cases that lend, with their facts:",
            *lenders.values(),
            "What the imported rules say:",
            *rules.values(),
            "",
        )
    )


def _short(facts: Facts) -> str:
    return "; ".join(
        f"{str(name).split('#')[-1].removeprefix('input.')}: "
        f"{[_short(row) for row in value] if isinstance(value, list) else value}"
        for name, value in facts.items()
        if name != GIVEN
    )


def _said(checkout: Path, reference: str) -> str:
    """What a rule says: its description, or its formulas, its place and its quotes."""

    file, _, name = reference.partition("#")
    source = checkout / f"{file.replace(':', '/', 1)}.yaml"
    rules = _load(source.read_bytes())["rules"] if source.is_file() else ()
    for rule in rules:
        if rule.get("name") != name:
            continue
        said = rule.get("description")
        if not said:
            formulas = [
                version.get("formula") for version in rule.get("versions") or ()
            ]
            proof = ((rule.get("metadata") or {}).get("proof") or {}).get("atoms") or ()
            quotes = [(atom.get("source") or {}).get("excerpt") for atom in proof]
            said = f"{formulas} ({rule.get('source')}) {[q for q in quotes if q]}"
        about = [str(rule[key]) for key in ("entity", "period", "dtype") if key in rule]
        return f"{said} ({', '.join(about)})"
    return "no such rule"
