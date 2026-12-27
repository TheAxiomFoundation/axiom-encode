"""What stands behind the results that a file imports, read from the rule files."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.source_completeness import _rulespec_formula_tokens
from axiom_encode.harness.unique_key_yaml import safe_load_unique_keys_with_position

#: Fields of a rule that tell about it. Every other field may name what the rule reads.
_ABOUT = frozenset(
    "name kind entity dtype period unit rounding label description status source "
    "source_url sources metadata verification".split()
)


class NotFollowed(ValueError):
    """Why the program of a file can't be read."""


def words(rule: Mapping[str, Any]) -> set[str]:
    """Every word in a rule that may name what it reads: too many, never too few."""

    found: set[str] = set()
    queue = [value for field, value in rule.items() if field not in _ABOUT]
    for value in queue:
        if isinstance(value, str):
            found.update(re.findall(r"[A-Za-z_]\w*", value))
        elif isinstance(value, dict):
            queue += value.values()
        elif isinstance(value, list):
            queue += value
    return found


def _formulas(rule: Mapping[str, Any]) -> list[str]:
    versions = rule.get("versions")
    parts = [rule, *(versions if isinstance(versions, list) else ())]
    found = [part.get("formula") for part in parts if isinstance(part, dict)]
    return [str(formula) for formula in found if formula is not None]


def _name(reference: Any) -> str:
    """The name that the engine reads for a fact, a list or a rule."""

    reference = str(reference)
    name = vp._rulespec_runtime_name_from_absolute_test_reference(reference)
    return name or reference


class ImportedProgram:
    """The rules of a file and of all its imports, and what stands behind each."""

    def __init__(self, pipeline: vp.ValidatorPipeline, path: Path):
        #: Each rule by its address; those of the file itself by its path.
        self.rules: dict[str, dict[str, Any]] = {}
        #: By a rule's name, every word of it that may name what it reads.
        self.words: dict[str, set[str]] = {}
        self._formulas: dict[str, list[str]] = {}
        self._inputs: set[str] = set()
        paths = {str(path): path}
        queue = list(paths)
        for file in queue:
            module = safe_load_unique_keys_with_position(paths[file].read_text("utf-8"))
            module = module if isinstance(module, dict) else {}
            imports, rules = module.get("imports") or [], module.get("rules")
            inputs, about = module.get("inputs") or [], module.get("module") or {}
            if not (
                all(isinstance(items, list) for items in (imports, rules, inputs))
                and all(isinstance(item, str) for item in imports)
                and all(isinstance(rule, dict) for rule in rules)
                and isinstance(about, dict)
                and "kind" not in about
            ):
                # The program of a composition has rules that no import names.
                raise NotFollowed(f"what `{file}` reads can't be followed from here")
            self._inputs |= {str(i.get("name")) for i in inputs if isinstance(i, dict)}
            for rule in rules:
                self.rules[f"{file}#{rule.get('name')}"] = rule
                # A rule may also fill a slot of an imported file.
                slot = rule.get("source_relation")
                slot = slot.get("target") if isinstance(slot, dict) else None
                for name in {str(rule.get("name")), _name(slot)}:
                    self.words.setdefault(name, set()).update(words(rule))
                    self._formulas.setdefault(name, []).extend(_formulas(rule))
            for other in [item.partition("#")[0] for item in imports]:
                if other in paths:
                    continue
                found = vp._resolve_rulespec_import_file_static(
                    other,
                    rules_file=paths[file],
                    policy_repo_path=pipeline.policy_repo_path,
                    rulespec_dependency_roots=pipeline.rulespec_dependency_roots,
                )
                if found is None:
                    raise NotFollowed(f"the import `{other}` isn't there")
                paths[other] = found
                queue.append(other)

    def all_placed(self, results: Iterable[str], facts: set[str]) -> bool:
        """Whether every word of the formulas behind these results is a known one.

        It is a rule, a declared input, one of these facts or a word of the language.
        """

        known = {*self.words, *self._inputs, *facts, *vp._RULESPEC_FORMULA_BUILTINS}
        for name in self.behind(results):
            for formula in self._formulas.get(name, ()):
                tokens = _rulespec_formula_tokens(formula)
                if tokens is None or not known.issuperset(
                    text for kind, text, *_ in tokens if kind in ("IDENT", "PATH")
                ):
                    return False
        return True

    def behind(self, results: Iterable[str]) -> set[str]:
        """The name of everything that these results read, at any depth."""

        found: set[str] = set()
        queue = [_name(result) for result in results]
        while queue:
            if (name := queue.pop()) not in found:
                found.add(name)
                queue += self.words.get(name, ())
        return found
