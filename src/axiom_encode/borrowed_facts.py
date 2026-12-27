"""Write out the facts behind an imported result that a draft names.

Beside ``input``, a case of a draft may have ``given``: results of imported files, by
their address, with the value that each has. Before the first check the encoder copies
the facts behind them from cases that assert them, and adds them to ``output``. From
then on it is a case like any other. A case that can't be written out stays as it is,
and `validator_pipeline.given_key_issues` refuses the key.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.unique_key_yaml import safe_load_unique_keys
from axiom_encode.yaml_anchor_limit import (
    MAX_WRITTEN_OUT_BYTES,
    OversizedDraftError,
    check_written_out_size,
)
from axiom_encode.yaml_serialization import Yaml12SafeDumper, safe_dump_yaml

Facts = dict[str, Any]

OWN_CASE = "Let one case here give every fact under `input` and assert this result too"

#: More sets of cases than this are never tried for one case.
MOST_TRIES = 1000

INSTRUCTION = (
    "- If the imports of this file bring many facts, a case may leave them out and name "
    "the imported result under `given`, beside `input`: "
    "`given: {<jurisdiction>:<repo-path>#<imported_rule>: not_holds}`. The encoder then "
    "copies the facts behind it into the case and adds the result to its `output`. It "
    "takes them from the first case that asserts this value and has no other answer for "
    "a fact that you give: a case of this file that gives every fact under `input` and "
    "asserts the imported result beside its own results, or a case in the `.test.yaml` "
    "of the imported file. Give every fact that this file reads itself, also if it "
    "stands behind the result too, and the facts of all other imports. Both cases of a "
    "pair name the same results. Never put a result under `input`, and never put "
    "`given` in a row of a list.\n"
)


class Refused(ValueError):
    """Why a case can't be written out."""


class _WithoutAliases(Yaml12SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def _asks(case: Any) -> bool:
    """Whether a case names results in the one form that counts."""

    return (
        isinstance(case, dict)
        and all(isinstance(case.get(k), dict) and case[k] for k in ("given", "output"))
        and isinstance(case.get("input", {}), dict)
        and "tables" not in case
    )


def _name(reference: Any) -> str:
    """The name that the engine reads for a fact, a list or a rule."""

    reference = str(reference)
    name = vp._rulespec_runtime_name_from_absolute_test_reference(reference)
    return name or reference


def _words(rule: Facts) -> set[str]:
    """Every word of a rule that may name what it reads."""

    apart = ("name", "description", "source", "metadata")
    reads = {key: value for key, value in rule.items() if key not in apart}
    return set(re.findall(r"[A-Za-z_]\w*", repr(reads)))


class _Program:
    """The rules of a file and of its imports, and what stands behind each.

    The rule files say it, because nothing is compiled yet when the encoder asks.
    """

    def __init__(self, pipeline: vp.ValidatorPipeline, file: str, path: Path):
        self.paths = {file: path}
        self.rules: dict[str, Facts] = {}
        self.words: dict[str, set[str]] = {}
        queue = [file]
        for name in queue:
            module = safe_load_unique_keys(self.paths[name].read_text("utf-8"))
            module = module if isinstance(module, dict) else {}
            imports, rules = module.get("imports") or [], module.get("rules")
            about = module.get("module") or {}
            if not (
                all(isinstance(items, list) for items in (imports, rules))
                and all(isinstance(item, str) for item in imports)
                and all(isinstance(rule, dict) for rule in rules)
                and isinstance(about, dict)
                and "kind" not in about
            ):
                # The program of a composition has rules that no import names.
                raise Refused(f"what `{name}` reads can't be followed from here")
            for rule in rules:
                self.rules[f"{name}#{rule.get('name')}"] = rule
                # A rule may also fill a slot of an imported file.
                slot = rule.get("source_relation")
                slot = slot.get("target") if isinstance(slot, dict) else None
                for key in {str(rule.get("name")), _name(slot)}:
                    self.words.setdefault(key, set()).update(_words(rule))
            for other in [item.partition("#")[0] for item in imports]:
                if other not in self.paths:
                    self.paths[other] = vp._resolve_rulespec_import_file_static(
                        other,
                        rules_file=self.paths[name],
                        policy_repo_path=pipeline.policy_repo_path,
                        rulespec_dependency_roots=pipeline.rulespec_dependency_roots,
                    )
                    if self.paths[other] is None:
                        raise Refused(f"the import `{other}` isn't there")
                    queue.append(other)

    def behind(self, results: Iterable[str]) -> set[str]:
        """The name of everything that these results read, at any depth."""

        found: set[str] = set()
        queue = [_name(result) for result in results]
        while queue:
            if (name := queue.pop()) not in found:
                found.add(name)
                queue += self.words.get(name, ())
        return found


class _Draft:
    """The cases of a draft, and the cases that can lend facts to them."""

    def __init__(self, file: str, path: Path, cases: list[Any], paths: Facts):
        self.pipeline = vp.ValidatorPipeline(
            local_corpus_release=None, enable_oracles=False, **paths
        )
        self.file, self.cases = file, {file: cases}
        self.program = _Program(self.pipeline, file, path)

    def written_out(self, case: Facts) -> Facts:
        """The case with the facts behind the named results, which it now asserts."""

        files: dict[str, Facts] = {}
        for result, value in case["given"].items():
            file, _, name = str(result).partition("#")
            if result not in self.program.rules or file == self.file:
                raise Refused(f"`{result}` isn't a rule of an imported file")
            if f"{self.file}#{name}" in self.program.rules:
                raise Refused(f"this file has a rule `{name}` itself")
            if not self._same(case["output"].get(result, value), value):
                raise Refused(f"`{result}` needs one value, the same as under `output`")
            files.setdefault(file, {})[result] = value
        lenders = [self._lenders(*named) for named in files.items()]
        why = None
        for chosen in itertools.islice(itertools.product(*lenders), MOST_TRIES):
            try:
                facts = self._joined(case, [*zip(files.values(), chosen)])
            except Refused as refusal:
                why = why or refusal
            else:
                own = case["output"]
                output = {**own, **case["given"], **own}
                plain = {key: value for key, value in case.items() if key != "given"}
                return {**plain, "input": facts, "output": output}
        raise Refused(f"{why}. {OWN_CASE}")

    def _lenders(self, file: str, results: Facts) -> list[Facts]:
        """The plain cases that assert these results, first those of the draft."""

        if file not in self.cases:
            path = self.program.paths[file]
            path = path.with_name(f"{path.stem}.test.yaml")
            readable = path.is_file() and not path.is_symlink()
            self.cases[file] = _cases(path.read_bytes() if readable else b"")
        found = [
            case
            for case in (*self.cases[self.file], *self.cases[file])
            if isinstance(case, dict)
            and not {"given", "tables", "expected_refusal"} & case.keys()
            and all(isinstance(case.get(key), dict) for key in ("input", "output"))
            and all(self._same(case["output"].get(n), v) for n, v in results.items())
        ]
        if not found:
            asked = " and ".join(f"`{name}` as {results[name]}" for name in results)
            raise Refused(f"no case asserts {asked}. {OWN_CASE}")
        return found

    def _joined(self, case: Facts, chosen: list[tuple[Facts, Facts]]) -> Facts:
        """The facts of the case and of these lenders, if they all agree."""

        facts = dict(case.get("input", {}))
        for results, lender in chosen:
            behind, here = self.program.behind(results), self._by_name(facts)
            for name, value in self._by_name(lender["input"]).items():
                if name in behind & here.keys() and not self._same(here[name], value):
                    raise Refused(
                        f"`{name}` is {value} in the case `{lender.get('name')}` and "
                        f"{here[name]} here"
                    )
            for address, value in lender["input"].items():
                if _name(address) in behind - here.keys():
                    facts[address] = value
        return facts

    def _by_name(self, entries: Facts) -> Facts:
        """What a mapping gives, by the names that the engine reads."""

        facts: Facts = {}
        for address, value in entries.items():
            name = _name(address)
            if name in facts and not self._same(facts[name], value):
                raise Refused(f"`{name}` has two values in one case")
            facts[name] = value
        return facts

    def _same(self, left: Any, right: Any) -> bool:
        """Whether two values are the same for the runner. A list has to be in full."""

        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(map(self._same, left, right))
        if isinstance(left, dict) and isinstance(right, dict):
            left, right = self._by_name(left), self._by_name(right)
            return left.keys() == right.keys() and all(
                self._same(left[name], right[name]) for name in left
            )
        read = self.pipeline._rulespec_scalar_value
        try:
            return self.pipeline._rulespec_scalar_values_equal(read(left), read(right))
        except ValueError:
            return False


def _cases(text: bytes) -> list[Any]:
    try:
        companion = safe_load_unique_keys(text.decode())
    except (yaml.YAMLError, ValueError, RecursionError):
        return []
    cases = companion.get("cases") if isinstance(companion, dict) else companion
    return cases if isinstance(cases, list) else []


def write_facts(
    file: str, rules_file: Path, test_file: Path, **paths: Any
) -> tuple[int, list[str]]:
    """Write out the cases of a draft: how many, and why each other one stays.

    ``file`` is its address, and the validator resolves imports with ``paths``.
    """

    raw = test_file.read_bytes()
    cases = _cases(raw) if b"given" in raw else []
    draft, written, stays = None, list(cases), []
    for number, case in enumerate(cases):
        if _asks(case):
            try:
                draft = draft or _Draft(file, rules_file, cases, paths)
                written[number] = draft.written_out(case)
            except (OSError, ValueError, yaml.YAMLError, RecursionError) as why:
                stays.append(f"Test case `{case.get('name')}` keeps `given`: {why}.")
    count = sum(new is not old for new, old in zip(written, cases))
    if count:
        try:
            # Two cases can hold the same list. So first the size, then the text.
            check_written_out_size(safe_dump_yaml(written), test_file.name)
            text = yaml.dump(
                written, Dumper=_WithoutAliases, sort_keys=False, allow_unicode=True
            )
            if len(text.encode()) > MAX_WRITTEN_OUT_BYTES:
                raise OversizedDraftError(test_file.name)
        except OversizedDraftError:
            size = MAX_WRITTEN_OUT_BYTES // 1024**2
            return 0, [
                *stays,
                f"With their facts, the cases have more than {size} MiB.",
            ]
        test_file.write_text(text, "utf-8")
    return count, stays
