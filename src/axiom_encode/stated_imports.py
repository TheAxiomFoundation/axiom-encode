"""Results of imported rules that a companion test states under ``given``.

A file that builds on long files would have to give every fact behind them in each case.
Such a case may state the imported result instead, beside its own facts or in a row of a
relation::

    - name: only the work requirement keeps the person out
      period: 2026-10
      input:
        us:manual/page-1#input.lives_in_a_hospital: false
      given:
        us:manual/page-2#meets_work_requirement: not_holds
      output:
        us:manual/page-1#may_take_part: not_holds

Only the test runners read the key. They copy the file and its imports into a temporary
folder, replace the formula of the stated rule by an input of that copy, and run the case
there. The compiled copy has to equal the compiled program in everything else. A program,
a request and the files of the checkout don't know such an input.

What isn't clearly allowed is refused. A refused case counts for nothing.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.checks import ValidationIssue, declare_check
from axiom_encode.dated_rule_join import refuse_scalars_a_rewrite_changes
from axiom_encode.yaml_serialization import safe_dump_yaml

#: The key of a case, or of a row of a relation.
GIVEN = "given"

# --- the limits --------------------------------------------------------------------
# A file that imports nothing states nothing. Another one may if one of the two lines
# holds, and then only results with enough facts behind them.

#: 1. The rules of the file reach more facts than this.
FACTS_MORE_THAN = 50
#: 2. Its cases have more characters than this with every fact written out. A judgment,
#: not a law of the numbers: the longest companion that a run has written so far.
CHARACTERS_MORE_THAN = 134_000
#: ... and the imports bring at least so many of the facts.
IMPORTED_FACTS_AT_LEAST = 15
#: A result may be stated if more facts than this stand behind it.
FACTS_BEHIND_MORE_THAN = 10

INSTRUCTION = (
    f"- `{GIVEN}` is the one exception for imported results, and only for files whose "
    "cases would be too long. If the rules of this file reach more than "
    f"{FACTS_MORE_THAN} facts, or its test file would be longer than "
    f"{CHARACTERS_MORE_THAN:,} characters and the imports bring at least "
    f"{IMPORTED_FACTS_AT_LEAST} of the facts, a case may state the result of an imported "
    f"derived rule with more than {FACTS_BEHIND_MORE_THAN} facts behind it. Write it "
    f"under the key `{GIVEN}` of the case, beside `input`, or under `{GIVEN}` in the "
    "person's row of a relation, never under `input`: "
    f"`{GIVEN}: {{<jurisdiction>:<repo-path>#<imported_rule>: not_holds}}`. State a "
    "result only if this file imports that rule, reads it in a formula, and the case "
    "asserts a rule of this file that depends on it. Leave out the facts that only the "
    "stated result needs, and give the facts of every other import as usual. Assert "
    "rules of this file only. State no result that stands behind another stated one. If "
    "a case states two results of the same imported file for one person, take values "
    "that one case of that file's own companion test asserts together.\n"
)

CHECK_STATED_IMPORT = declare_check(
    "tests:stated-import/refused",
    title="A companion case states an imported result that it may not state",
    requires=(
        "`given` stands in a companion test only. It states results of derived rules that "
        "the tested file imports and reads, if that file is over the limit and enough "
        "facts stand behind each result. The case asserts "
        "rules of this file only and gives no fact that only a stated result needs. Two "
        "results of one imported file stand together in a case of that file's own "
        "companion test, and no stated result stands behind another one."
    ),
    why=(
        "A stated result is not computed from facts. Outside these limits a case could "
        "show an answer that the files together don't give."
    ),
    fix=(
        "Take the result out of `given` and give the facts behind the imported rule "
        "under `input`, or change the case so that every part of the requirement holds."
    ),
    cause="encoder_output",
    gate="tests",
    site="axiom_encode/stated_imports.py:read",
)

_REFERENCE = re.compile(r"[a-z][a-z-]*:[^#\s]+#[A-Za-z_][A-Za-z0-9_]*")
_WRITTEN = re.compile(rf"\b{GIVEN}['\"]?\s*:")
_LISTS = ("relation", "source_relation", "member_relation")
_HOLDS = {"holds": True, "not_holds": False}


class StatedImportError(ValueError):
    """Why a case may not state what it states."""


# --- a case ------------------------------------------------------------------------


def _mentions(value: Any) -> bool:
    if isinstance(value, Mapping):
        return GIVEN in value or any(map(_mentions, value.values()))
    return isinstance(value, list) and any(map(_mentions, value))


def used(cases: Any) -> bool:
    """Whether the key stands anywhere in these cases, in a right place or not."""

    return isinstance(cases, list) and any(map(_mentions, cases))


def outside_a_test(rulespec: str) -> list[str]:
    """A rule file computes everything. The engine passes over the key without a word."""

    if not _WRITTEN.search(rulespec):
        return []
    try:
        found = _mentions(yaml.safe_load(rulespec))
    except (yaml.YAMLError, ValueError):
        return []
    message = (
        f"[tests:stated-import] A rule file can't use `{GIVEN}`, only its test can."
    )
    return [ValidationIssue(message, check=CHECK_STATED_IMPORT)] if found else []


def _rows(facts: Mapping[Any, Any]) -> Iterator[Mapping[Any, Any]]:
    for value in facts.values():
        for row in value if isinstance(value, list) else ():
            if isinstance(row, Mapping):
                yield row
                yield from _rows(row)


def _places(case: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """What the case states: once for itself and once for each row that states something."""

    facts = case.get("input") or {}
    stated = [case[GIVEN]] if GIVEN in case else []
    stated += [row[GIVEN] for row in _rows(facts) if GIVEN in row]
    left = {key: value for key, value in case.items() if key not in ("input", GIVEN)}
    if _mentions(left) or _count(case) != len(stated):
        raise StatedImportError(
            f"`{GIVEN}` stands beside `input` or in a row of a relation, nowhere else"
        )
    if not all(isinstance(place, Mapping) and place for place in stated):
        raise StatedImportError(f"`{GIVEN}` is a mapping of imported rules to values")
    return stated


def _count(value: Any) -> int:
    if isinstance(value, Mapping):
        return (GIVEN in value) + sum(map(_count, value.values()))
    return sum(map(_count, value)) if isinstance(value, list) else 0


def _translated(
    case: Mapping[str, Any], key: Callable[[str], str] | None
) -> dict[str, Any]:
    """The case without ``given``; with ``key``, each stated result is a fact of that name."""

    def facts(place: Mapping[Any, Any], given: Any) -> dict[Any, Any]:
        found = {
            name: [
                facts(row, row.get(GIVEN)) if isinstance(row, Mapping) else row
                for row in value
            ]
            if isinstance(value, list)
            else value
            for name, value in place.items()
            if name != GIVEN
        }
        if key is not None:
            for reference, value in (given or {}).items():
                found[key(reference)] = _HOLDS.get(value, value)
        return found

    left = {name: value for name, value in case.items() if name != GIVEN}
    if isinstance(left.get("input") or {}, Mapping):
        left["input"] = facts(left.get("input") or {}, case.get(GIVEN))
    return left


def without_given(cases: Iterable[Any]) -> list[Any]:
    """The cases with the key taken out, for a check that reads only facts and outputs."""

    return [_translated(case, None) if _mentions(case) else case for case in cases]


def as_facts_of(target: str, cases: Iterable[Any]) -> list[Any]:
    """The cases as the source checks of ``target`` read them.

    To the rules of this file an imported result is an operand like a fact of its own. It
    says nothing about the file that it comes from.
    """

    def name(reference: str) -> str:
        return f"{target}#input.{reference.split('#')[1]}"

    return [_translated(case, name) if _mentions(case) else case for case in cases]


def stated(companion: str) -> list[Any]:
    """What a companion states, case by case, for a comparison before and after a repair."""

    try:
        cases = yaml.safe_load(companion)
    except (yaml.YAMLError, ValueError):
        return []
    cases = cases.get("cases") if isinstance(cases, dict) else cases
    found = []
    for case in cases if isinstance(cases, list) else ():
        if _mentions(case):
            given: list[Any] = []
            _collect(case, given)
            found.append(
                [str(case.get("name")) if isinstance(case, dict) else "", given]
            )
    return json.loads(json.dumps(found, default=str))


def _collect(value: Any, given: list[Any]) -> None:
    if isinstance(value, Mapping):
        given += [value[GIVEN]] if GIVEN in value else []
        value = list(value.values())
    for item in value if isinstance(value, list) else ():
        _collect(item, given)


# --- the compiled program ----------------------------------------------------------


@dataclass(frozen=True)
class _Reach:
    facts: frozenset[str]
    rules: frozenset[str]
    lists: frozenset[str]


class _Program:
    """The rules of a compiled program by name, as the engine binds them."""

    def __init__(self, compiled: Mapping[str, Any]):
        self.program = compiled["program"]
        self.rules = {rule["name"]: rule for rule in self.program["derived"]}
        self.names = {rule["id"]: rule["name"] for rule in self.program["derived"]}
        self.lists = {item["name"]: item for item in self.program["relations"]}
        self.requests = {
            entry["slot"]: entry["canonical_request_name"]
            for entry in compiled["metadata"]["input_catalog"]
        }

    def reach(self, names: Iterable[str], stop: Collection[str] = ()) -> _Reach:
        """What these rules read, directly or not. The formula of a ``stop`` isn't read."""

        facts: set[str] = set()
        rules: set[str] = set()
        lists: set[str] = set()
        queue = list(names)
        while queue:
            rule = queue.pop()
            if rule in rules:
                continue
            rules.add(rule)
            nodes: list[Any] = [] if rule in stop else [self.rules[rule]]
            while nodes:
                node = nodes.pop()
                if isinstance(node, dict):
                    if node.get("kind") in ("input", "input_or_else"):
                        facts.add(node["name"])
                    elif node.get("kind") == "derived":
                        queue.append(node["name"])
                    for field in _LISTS:
                        name = node.get(field)
                        if isinstance(name, str) and name not in lists:
                            lists.add(name)
                            nodes.append(self.lists.get(name))
                    nodes += node.values()
                elif isinstance(node, list):
                    nodes += node
        return _Reach(frozenset(facts), frozenset(rules), frozenset(lists))


def _difference(
    real: _Program, copy: _Program, replaced: Collection[str]
) -> str | None:
    """What a compiled copy changed besides the formulas of the replaced rules."""

    for part in ("units", "relations", "parameters"):
        if real.program[part] != copy.program[part]:
            return f"the {part}"
    if set(real.rules) != set(copy.rules):
        return "the set of rules"

    def shown(rule: Mapping[str, Any], bare: bool) -> Any:
        if not bare:
            return rule
        days = [
            {key: value for key, value in version.items() if key != "expr"}
            for version in rule.get("versions") or ()
        ]
        return {**rule, "expr": None, "versions": days}

    for name, rule in real.rules.items():
        if shown(rule, name in replaced) != shown(copy.rules[name], name in replaced):
            return f"the rule `{name}`"
    return None


# --- what a companion may state ----------------------------------------------------


@dataclass(frozen=True)
class Run:
    """Cases that state the same results, and the copy that they run on."""

    references: tuple[str, ...]
    cases: tuple[dict[str, Any], ...]
    _checkout: Path
    _rules_file: Path
    _files: Mapping[str, Path]
    _program: _Program

    def stage(self, folder: Path) -> tuple[Path, Path]:
        """Write the copy into ``folder``: this file there, and its content root."""

        # The engine resolves a checkout by its name, so the copy keeps it.
        root = Path(folder).resolve() / self._checkout.name
        for target, source in self._files.items():
            copy = root / source.relative_to(self._checkout)
            copy.parent.mkdir(parents=True, exist_ok=True)
            names = [
                name
                for file, name in (item.split("#") for item in self.references)
                if file == target
            ]
            if not names:
                shutil.copyfile(source, copy)
                continue
            refuse_scalars_a_rewrite_changes(source)
            payload = yaml.safe_load(source.read_text(encoding="utf-8"))
            for name in names:
                _replace_formula(payload, name)
            copy.write_text(
                safe_dump_yaml(payload, sort_keys=False, width=4096), encoding="utf-8"
            )
        copied = self._rules_file.relative_to(self._checkout)
        return root / copied, root / copied.parts[0]

    def difference(self, compiled: Mapping[str, Any]) -> str | None:
        """Why the compiled copy isn't the program with these results stated, or None."""

        replaced = [self._program.names[item] for item in self.references]
        what = _difference(self._program, _Program(compiled), replaced)
        return (
            None if what is None else f"the copy for the stated results changed {what}"
        )

    def refusal(self, why: str) -> str:
        """What the runner says when these cases can't run on their copy."""

        names = ", ".join(str(case.get("name")) for case in self.cases)
        return _message(names, StatedImportError(why))


@dataclass(frozen=True)
class Companion:
    """A companion's cases: those without ``given``, the runs, and why others don't run."""

    plain: list[Any]
    runs: list[Run]
    refused: list[str]


def _input_name(rule: str) -> str:
    return f"stated_import__{rule}"


def _input_key(reference: str) -> str:
    file, rule = reference.split("#")
    return f"{file}#input.{_input_name(rule)}"


def _replace_formula(payload: Mapping[str, Any], name: str) -> None:
    """Let one rule read an input of its own. Its days, entity, period and unit stay."""

    [rule] = [rule for rule in payload["rules"] if rule.get("name") == name]
    versions = rule.get("versions")
    if (
        rule.get("kind") != "derived"
        or not isinstance(versions, list)
        or not all(isinstance(item.get("formula"), str) for item in versions)
    ):
        raise StatedImportError(f"`{name}` is no rule with a formula in each version")
    for version in versions:
        version["formula"] = _input_name(name)
    fact = {
        "name": _input_name(name),
        "entity": rule["entity"],
        "period": rule["period"],
        "dtype": "Boolean" if rule["dtype"] == "Judgment" else rule["dtype"],
        "description": "The result that a companion case states.",
    }
    if rule.get("unit"):
        fact["unit"] = rule["unit"]
    payload.setdefault("inputs", []).append(fact)  # type: ignore[attr-defined]


def _fits(rule: Mapping[str, Any], value: Any) -> bool:
    kind = rule["dtype"]
    if kind == "judgment":
        return isinstance(value, str) and value in _HOLDS
    if kind == "bool":
        return isinstance(value, bool)
    if kind in ("integer", "decimal"):
        whole = isinstance(value, int) and not isinstance(value, bool)
        return whole or (kind == "decimal" and isinstance(value, float))
    return False


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float, str)):
        try:
            return Decimal(str(left)) == Decimal(str(right))
        except InvalidOperation:
            return False
    return type(left) is type(right) and left == right


class _Reader:
    def __init__(
        self,
        rules_file: Path,
        checkout: Path,
        compiled: Mapping[str, Any],
        resolve: Callable[[str, Path], Path | None],
    ):
        self.checkout, self.rules_file = checkout.resolve(), rules_file.resolve()
        self.target = self._target(rules_file)
        self.files = self._closure(resolve)
        self.program = _Program(compiled)
        self.own = [
            name
            for reference, name in self.program.names.items()
            if reference.split("#")[0] == self.target
        ]
        payload = yaml.safe_load(rules_file.read_text(encoding="utf-8"))
        self.imports = set(payload.get("imports") or ())

    def _target(self, path: Path) -> str:
        jurisdiction, *rest = path.relative_to(self.checkout).with_suffix("").parts
        return f"{jurisdiction}:{'/'.join(rest)}"

    def _closure(self, resolve: Callable[[str, Path], Path | None]) -> dict[str, Path]:
        """This file and every file behind it, as they stand in the checkout."""

        files: dict[str, Path] = {}
        queue = [self.rules_file]
        while queue:
            path = queue.pop().resolve()
            if not path.is_relative_to(self.checkout):
                raise StatedImportError("an import lies outside this checkout")
            if (target := self._target(path)) in files:
                continue
            files[target] = path
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            if (payload.get("module") or {}).get("kind") == "composition":
                raise StatedImportError(
                    "a composition is part of a program, and a program computes every "
                    "result from facts"
                )
            for item in payload.get("imports") or ():
                found = resolve(item, path) if isinstance(item, str) else None
                if found is None:
                    raise StatedImportError(f"the import {item!r} can't be resolved")
                queue.append(found)
        return files

    # --- the limits

    def over_the_limit(self, cases: Sequence[Any]) -> None:
        foreign = set(self.program.rules) - set(self.own)
        reached = self.program.reach(self.own).facts
        brought = reached - self.program.reach(self.own, stop=foreign).facts
        if brought and len(reached) > FACTS_MORE_THAN:
            return
        length = 0
        if len(brought) >= IMPORTED_FACTS_AT_LEAST:
            length = self._length(cases)
            if length > CHARACTERS_MORE_THAN:
                return
        raise StatedImportError(
            f"the rules of this file reach {len(reached)} facts, {len(brought)} of them "
            f"through imports. A file may state imported results if they reach more than "
            f"{FACTS_MORE_THAN}, or if its test file has more than "
            f"{CHARACTERS_MORE_THAN:,} characters with every fact written out and the "
            f"imports bring at least {IMPORTED_FACTS_AT_LEAST}"
            + (f" (this one has {length:,})" if length else "")
        )

    def _length(self, cases: Sequence[Any]) -> int:
        """The characters of the cases, with the facts behind each stated result."""

        length = len(safe_dump_yaml(list(cases), sort_keys=False, width=4096))
        for case in cases:
            found: list[Any] = []
            _collect(case, found)
            asserted = self._known(case.get("output")) if found else set()
            for place in found:
                stop = self._known(place)
                hidden = self.program.reach(stop).facts
                hidden -= self.program.reach(asserted, stop=stop).facts
                length += sum(
                    len(f"    {self.program.requests[name]}: false\n")
                    for name in hidden
                )
        return length

    def _known(self, references: Any) -> set[str]:
        names = (self.program.names.get(str(item)) for item in references or ())
        return {name for name in names if name}

    # --- one case

    def check(self, case: Any) -> tuple[str, ...]:
        """The results that the case states, if it may state them."""

        if not isinstance(case, dict) or not isinstance(case.get("input") or {}, dict):
            raise StatedImportError("the case or its `input` is no mapping")
        if "tables" in case or "expected_refusal" in case:
            raise StatedImportError(
                f"`{GIVEN}` doesn't go together with `tables` or `expected_refusal`"
            )
        places = _places(case)
        references = sorted({str(item) for place in places for item in place})
        for reference in references:
            self._check_reference(reference)
        for place in places:
            for reference, value in place.items():
                rule = self.program.rules[self.program.names[reference]]
                if not _fits(rule, value):
                    raise StatedImportError(
                        f"`{reference}` is of the type {rule['dtype']}, and "
                        f"{value!r} isn't a value of it that a case can state"
                    )
        stated = {self.program.names[reference] for reference in references}
        self._check_use(case, stated)
        self._check_together(places)
        return tuple(references)

    def _check_reference(self, reference: str) -> None:
        file = reference.split("#")[0]
        if not _REFERENCE.fullmatch(reference) or reference not in self.program.names:
            raise StatedImportError(
                f"`{reference}` is no derived rule of an imported file, written as "
                "`<jurisdiction>:<repo-path>#<rule>`"
            )
        if file == self.target:
            raise StatedImportError(f"`{reference}` is a rule of this file")
        if not {reference, file} & self.imports:
            raise StatedImportError(f"this file doesn't import `{reference}` itself")
        behind = len(self.program.reach([self.program.names[reference]]).facts)
        if behind <= FACTS_BEHIND_MORE_THAN:
            raise StatedImportError(
                f"{behind} facts stand behind `{reference}`. Give them: only a result "
                f"with more than {FACTS_BEHIND_MORE_THAN} may be stated"
            )

    def _check_use(self, case: Mapping[str, Any], stated: set[str]) -> None:
        outputs = case.get("output")
        if not isinstance(outputs, dict) or not outputs:
            raise StatedImportError("the case asserts nothing")
        asserted = {self.program.names.get(str(output)) for output in outputs}
        if not asserted <= set(self.own):
            raise StatedImportError(
                f"a case with `{GIVEN}` asserts derived rules of this file only"
            )
        needed = self.program.reach(asserted, stop=stated)
        read = set()
        for name in needed.rules & set(self.own):
            read |= self.program.reach(
                [name], stop=set(self.program.rules) - {name}
            ).rules
        if unread := sorted(stated - read):
            raise StatedImportError(
                f"no rule of this file on the way to the asserted ones reads `{unread[0]}`"
            )
        for name in sorted(stated):
            behind = self.program.reach([name]).rules
            if other := sorted((stated & behind) - {name}):
                raise StatedImportError(
                    f"`{other[0]}` stands behind `{name}`, so one decides the other. "
                    "State the first and give the facts of the second"
                )
        spare = self.program.reach(stated).facts - needed.facts
        facts = case.get("input") or {}
        given = {
            str(key).split("#input.")[-1]
            for place in (facts, *_rows(facts))
            for key in place
        }
        if both := sorted(spare & given):
            raise StatedImportError(
                f"`{both[0]}` is a fact behind a stated result. Give the fact or state "
                "the result, never both"
            )

    def _check_together(self, places: Sequence[Mapping[str, Any]]) -> None:
        """Results of one file belong together in a case that this file computes itself."""

        files: dict[str, list[dict[str, Any]]] = {}
        for place in places:
            found: dict[str, dict[str, Any]] = {}
            for reference, value in place.items():
                found.setdefault(reference.split("#")[0], {})[reference] = value
            for file, results in found.items():
                files.setdefault(file, []).append(results)
        for file, several in files.items():
            rules = {
                self.program.names[item] for results in several for item in results
            }
            if len(several) > 1:
                about = {self.program.rules[name]["entity"] for name in rules}
                if len(about) > 1 or self.program.reach(rules).lists:
                    raise StatedImportError(
                        f"results of `{file}` are stated in more than one place, and one "
                        "can depend on the other: they are about different entities or "
                        "read a list"
                    )
            for results in several:
                if len(results) > 1 and not self._computed_together(file, results):
                    raise StatedImportError(
                        f"no case of the companion of `{file}` that gives every fact "
                        f"asserts these values together: {', '.join(sorted(results))}"
                    )

    def _computed_together(self, file: str, results: Mapping[str, Any]) -> bool:
        path = self.files[file]
        companion = path.with_name(f"{path.stem}.test.yaml")
        if not companion.is_file():
            return False
        cases = yaml.safe_load(companion.read_text(encoding="utf-8"))
        cases = cases.get("cases") if isinstance(cases, dict) else cases
        return any(
            isinstance(case, dict)
            and not _mentions(case)
            and "expected_refusal" not in case
            and isinstance(output := case.get("output"), dict)
            and all(
                key in output and _same(value, output[key])
                for key, value in results.items()
            )
            for case in (cases if isinstance(cases, list) else ())
        )


def read(
    cases: Sequence[Any],
    *,
    rules_file: Path,
    checkout: Path,
    compiled: Mapping[str, Any],
    resolve: Callable[[str, Path], Path | None],
) -> Companion:
    """Sort a companion's cases: which run as they are, which on a copy, which not at all.

    ``compiled`` is the program of ``rules_file`` with every formula in place, and
    ``resolve`` finds the file of an import that a file names.
    """

    plain = [case for case in cases if not _mentions(case)]
    stating = [case for case in cases if _mentions(case)]
    if not stating:
        return Companion(plain, [], [])
    try:
        if any(isinstance(case, dict) and "expected_refusal" in case for case in cases):
            raise StatedImportError(f"a companion with refusals uses no `{GIVEN}`")
        reader = _Reader(rules_file, checkout, compiled, resolve)
        taken = {_input_name(name) for name in reader.program.rules}
        if taken & (set(reader.program.rules) | set(reader.program.requests)):
            raise StatedImportError("a name of the copy is taken")
        reader.over_the_limit(cases)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        yaml.YAMLError,
    ) as why:
        return Companion(plain, [], [_message(None, why)])
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    refused = []
    for case in stating:
        name = str(case.get("name")) if isinstance(case, dict) else "?"
        try:
            groups.setdefault(reader.check(case), []).append(
                _translated(case, _input_key)
            )
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as why:
            refused.append(_message(name, why))
    runs = [
        Run(
            references,
            tuple(group),
            reader.checkout,
            reader.rules_file,
            reader.files,
            reader.program,
        )
        for references, group in groups.items()
    ]
    return Companion(plain, runs, refused)


def _message(case: str | None, why: Exception) -> str:
    where = "The companion" if case is None else f"Test case `{case}`"
    said = str(why) if isinstance(why, ValueError) else f"{type(why).__name__}: {why}"
    return f"[tests:stated-import] {where} may not use `{GIVEN}`: {said}."


# --- the reviewer ------------------------------------------------------------------


def reviewer_note(rulespec: str, companion: str | None, checkout: Path | None) -> str:
    """What the reviewer has to compare for the stated results, or nothing without any."""

    references = sorted(
        {
            str(reference)
            for _, places in stated(companion or "")
            for place in places
            if isinstance(place, Mapping)
            for reference in place
        }
    )
    if not references:
        return ""
    try:
        payload = yaml.safe_load(rulespec)
    except (yaml.YAMLError, ValueError):
        payload = None
    readers = payload.get("rules") if isinstance(payload, dict) else None
    lines = []
    for reference in references:
        file, _, name = reference.partition("#")
        lines.append(f"- `{reference}`")
        lines.append(f"  - Its own file says: {_description(checkout, file, name)}")
        for rule in readers if isinstance(readers, list) else ():
            formulas = [
                str(version.get("formula"))
                for version in (rule.get("versions") if isinstance(rule, dict) else ())
                or ()
                if isinstance(version, dict)
            ]
            for formula in formulas:
                if name and re.search(rf"\b{re.escape(name)}\b", formula):
                    lines.append(
                        f"  - `{rule.get('name')}` reads it in: `{formula.strip()}`"
                    )
    return (
        "\n## Imported results that the companion states\n"
        f"Cases with the key `{GIVEN}` state the result of an imported rule. They show what "
        "this file does with that result, and nothing about the imported file. For each "
        "result below, compare what its own file says with the way this file uses it: the "
        "same person, the same month, the same unit, and the right way round (does a yes "
        "let the person in or keep the person out?). A difference is a blocking issue.\n"
        + "\n".join(lines)
        + "\n"
    )


def _description(checkout: Path | None, file: str, name: str) -> str:
    jurisdiction, _, path = file.partition(":")
    unknown = "not at hand here; judge the name and say so"
    if checkout is None or not path or ".." in Path(path).parts:
        return unknown
    try:
        source = Path(checkout) / jurisdiction / f"{path}.yaml"
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
        [rule] = [rule for rule in payload["rules"] if rule.get("name") == name]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        return unknown
    about = f"{rule.get('entity')}, {rule.get('period')}, {rule.get('dtype')}"
    return f"{about}. {rule.get('description') or 'It has no description.'}"
