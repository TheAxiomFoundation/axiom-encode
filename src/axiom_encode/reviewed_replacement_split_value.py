"""Proof by value for a declared rename pair of a reviewed replacement split.

**Switched off.** Every public entry point refuses first unless
``reviewed_replacement_split.enabled()`` is true, and nothing in the encoder
imports this module (the check registry loads it to read its declarations).

The split content rules (``reviewed_replacement_split_content``) give each
rule of the replaced module one successor only by name: the new rule of
the same name. A re-encode also writes a rule under another name, with the
same or another formula. Such a pair is never derived, also not from an
equal definition. It is DECLARED, and it is admitted only when all of this
holds:

1. **The pair can be compared** (``split-declared-pair``). The old rule has
   no same-name successor, the new rule is a rule of one new module and is
   not the same-name successor of another old rule, the pairs are one to
   one, and both rules have an equal interface (every key of the rule but
   its name, source, summary and versions, and the proof atoms of its
   metadata) and one version each, with each date under one key, equal in
   every key but the formula or the values. A test case witnesses one date,
   so an end date that only one side has is a difference that no case
   proves away.
2. **The old module's cases hold on the new modules** (``split-value-proof``).
   Each case of the old module's companion test is translated by the move
   map: an asserted output goes to the module that states its successor,
   under the successor's name, and each translated case sets every input at
   each new module that declares it (or, when no new module declares it, at
   each one that reads it). The
   expected values do not change. Every case passes on the base tree, and
   every translated case passes on the candidate tree, with the validation
   engine. One case that differs refuses.
3. **Each declared pair has a witness**: a case asserts the old rule, or
   asserts an old rule whose version formulas read it (through other
   rules too) and whose successor reads the new rule of the pair in the same
   way. A formula is lexed as the engine lexes it. The new name is not also
   an input of a new module. A pair that no case reaches on both sides has no evidence.
4. **The importers' tests give the same outcome** on the base tree and on
   the candidate tree, case by case, with no file error on either.

Equal values on the cases do not prove equal values for every input. The
record lists each pair, how it is witnessed and by which cases, so that the
reviewer of the replacement reads the difference of the two definitions.

This module is pure: it runs no engine and reads no file. The caller runs
the old companion on the base tree, each translated companion on a copy of
the candidate tree, and the importers' companions on both, and passes the
outcomes (the result shape of
``reviewed_replacement_universe.run_companion_tests``).
"""

from __future__ import annotations

import datetime
import functools
import math
from collections.abc import Collection
from dataclasses import InitVar, dataclass, fields
from types import MappingProxyType
from typing import Final, Mapping

from . import reviewed_replacement_split_content as content
from .checks import ValidationIssue, declare_check
from .reviewed_replacement_split_content import (
    MoveMap,
    SplitContentError,
    _split_content_issue,
)

_SITE: Final = "axiom_encode/reviewed_replacement_split_value.py"
_WHY: Final = (
    "A re-encode writes a rule in another shape. Its successor is not "
    "derived, so it is declared, and a declared pair is trusted only as far "
    "as the old module's cases and the importers' tests give the same values "
    "on both trees."
)

CHECK_SPLIT_DECLARED_PAIR = declare_check(
    "manifest:reviewed-replacement/split-declared-pair",
    title="A declared rename pair of a split cannot be compared",
    requires=(
        "Each declared pair names an old rule with no same-name successor "
        "and one rule of one new module, the pairs are one to one, and both "
        "rules have an equal interface and one version each, equal in every "
        "key but the formula or the values."
    ),
    why=_WHY,
    fix=(
        "Declare only a pair whose rules differ in the shape of the formula "
        "or of the values. A change of interface or of dates is a behaviour "
        "change and is declared as one."
    ),
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":value_plan",
)

CHECK_SPLIT_VALUE_PROOF = declare_check(
    "manifest:reviewed-replacement/split-value-proof",
    title="A declared rename pair of a split is not proven by value",
    requires=(
        "Every case of the old module's companion test passes on the base "
        "tree and, translated by the move map, on the candidate tree; each "
        "declared pair is reached by a case; and every importer's test gives "
        "the same outcome on both trees."
    ),
    why=_WHY,
    fix=(
        "Encode the new module so that it gives the old module's values on "
        "the old module's cases, or declare the difference as a behaviour "
        "change."
    ),
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":value_proof_issues",
)

VALUE_PROOF_SCHEMA: Final = "axiom-encode/reviewed-replacement-split-value-proof/v1"
MAX_PAIRS: Final = 512
MAX_CASES: Final = 4096
WITNESS_DIRECT: Final = "asserted"
WITNESS_READER: Final = "read by an asserted rule"
_PAIR_KEYS: Final = frozenset({"old", "module", "name"})
# A case of another shape (relation tables, an entity id) is not translated.
_CASE_KEYS: Final = frozenset({"name", "period", "input", "output"})
_OUTCOMES: Final = frozenset({"pass", "fail"})


def _refuse(check, message: str, *, module: str | None = None, rule: str | None = None):
    raise SplitContentError(
        [_split_content_issue(check, message, module=module, rule=rule)]
    )


# Only ``value_plan`` holds it: a plan that a caller builds by hand (or with
# ``dataclasses.replace``) is refused, so every plan has checked pairs.
_VALUE_PLAN_SEAL: Final = object()


@dataclass(frozen=True)
class ValuePlan:
    """What to run for the value proof of one split, and what must hold.

    Sealed: only ``value_plan`` builds one.
    """

    move_map: MoveMap
    # (old rule, new module, new name) of each declared pair, by old rule.
    pairs: tuple[tuple[str, str, str], ...]
    # Case keys (``<index>:<name>``, as the outcome of a run has them) of the
    # old module's companion test.
    base_cases: tuple[str, ...]
    # New module path -> the translated companion test to run for it.
    companions: Mapping[str, bytes]
    # New module path -> the case keys of its translated companion.
    cases: Mapping[str, tuple[str, ...]]
    # Declared old rule -> (how it is witnessed, the base case keys).
    witnesses: Mapping[str, tuple[str, tuple[str, ...]]]
    # Path -> SHA-256 of each file that the plan was made from: the replaced
    # module, its companion test and the new modules.
    sources: Mapping[str, str]
    _seal: InitVar[object] = None

    def __post_init__(self, _seal: object) -> None:
        if _seal is not _VALUE_PLAN_SEAL:
            _refuse(
                CHECK_SPLIT_DECLARED_PAIR,
                "a value plan is made by value_plan, not built",
            )
        # Read-only: the record is made from these mappings, so an item
        # assignment after the plan was made must not change the proof.
        for field in fields(self):
            current = getattr(self, field.name)
            if isinstance(current, Mapping):
                object.__setattr__(self, field.name, MappingProxyType(dict(current)))

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("a value plan is sealed: it has no subclass")


_DEFINITION_KEYS: Final = frozenset({"formula", "values"})
_DATE_ALIASES: Final = {"from": "effective_from", "to": "effective_to"}


def _version_frame(rule: Mapping, label: str) -> object:
    """Every key of the one version but its definition, or refuse.

    The dates of a version under their one name, and any other key as it is
    spelled: a key that only one side has (an end date, or a key that the
    engine does not read) is a difference.
    """
    from .replacement_check import _normal_scalar

    versions = rule.get("versions")
    if (
        not isinstance(versions, list)
        or len(versions) != 1
        or not isinstance(versions[0], Mapping)
        or not all(type(key) is str for key in versions[0])
    ):
        _refuse(
            CHECK_SPLIT_DECLARED_PAIR,
            f"{label} does not have exactly one version; a pair is proven by "
            "value only for one version, because a case witnesses one date",
            rule=label,
        )
    if any(
        short in versions[0] and long in versions[0]
        for short, long in _DATE_ALIASES.items()
    ):
        _refuse(
            CHECK_SPLIT_DECLARED_PAIR,
            f"{label} states one date of its version under two keys",
            rule=label,
        )
    return _normal_scalar(
        {
            _DATE_ALIASES.get(key, key): item
            for key, item in versions[0].items()
            if key not in _DEFINITION_KEYS
        }
    )


def _checked_pairs(
    pairs: object,
    replaced: str,
    old_rules: Mapping[str, dict],
    new_rules: Mapping[str, Mapping[str, dict]],
    new_inputs: Collection[str],
) -> dict[str, tuple[str, str]]:
    from .replacement_check import _interface

    if (
        not isinstance(pairs, list)
        or not pairs
        or len(pairs) > MAX_PAIRS
        or not all(
            isinstance(item, Mapping)
            and set(item) == _PAIR_KEYS
            and all(type(value) is str for value in item.values())
            for item in pairs
        )
    ):
        _refuse(
            CHECK_SPLIT_DECLARED_PAIR,
            "declared pairs are a list of {old, module, name} with text values",
        )
    stated = {name for rules in new_rules.values() for name in rules}
    issues: list[ValidationIssue] = []
    declared: dict[str, tuple[str, str]] = {}
    taken: dict[tuple[str, str], str] = {}

    def bad(old: str, message: str) -> None:
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_DECLARED_PAIR, message, module=replaced, rule=old
            )
        )

    for item in pairs:
        old, path, name = item["old"], item["module"], item["name"]
        label = f"the pair {old} -> {path}#{name}"
        if old in declared:
            bad(old, f"{old} is declared in two pairs")
            continue
        if old not in old_rules:
            bad(old, f"{label}: {old} is not a rule of {replaced}")
            continue
        if old in stated:
            bad(
                old,
                f"{label}: a new module states {old} by name; that rule is its "
                "successor and no pair is declared",
            )
            continue
        if path not in new_rules or name not in new_rules[path]:
            bad(old, f"{label}: {name} is not a rule of a new module {path}")
            continue
        if name in old_rules:
            bad(
                old,
                f"{label}: {name} is the name of a rule of {replaced}; it is that "
                "rule's successor",
            )
            continue
        if name in new_inputs:
            bad(
                old,
                f"{label}: {name} is also an input of a new module; a read of "
                "the name is not a read of the rule",
            )
            continue
        if (path, name) in taken:
            bad(old, f"{label}: {path}#{name} is also the pair of {taken[path, name]}")
            continue
        before, after = _interface(old_rules[old]), _interface(new_rules[path][name])
        differs = sorted(
            key
            for key in {*before, *after}
            if not content._same(before.get(key), after.get(key))
        )
        if differs:
            bad(
                old,
                f"{label}: the interface differs ({', '.join(differs)}); a pair "
                "is proven by value only for an equal interface",
            )
            continue
        if not content._same(
            _version_frame(old_rules[old], old),
            _version_frame(new_rules[path][name], name),
        ):
            bad(
                old,
                f"{label}: the version dates differ; a test case does not "
                "witness a date",
            )
            continue
        declared[old] = (path, name)
        taken[path, name] = old
    if issues:
        raise SplitContentError(issues)
    return declared


def _cases(raw: bytes, path: str) -> list[dict]:
    import yaml

    # Refuses a repeated key and a document that is too deep or too large.
    content._load(raw, path, CHECK_SPLIT_VALUE_PROOF)
    # The values as the test executor reads them (``yaml.safe_load``).
    try:
        payload = yaml.safe_load(raw.decode("utf-8"))
    except yaml.YAMLError as exc:
        _refuse(
            CHECK_SPLIT_VALUE_PROOF,
            f"{path} cannot be read as the test executor reads it: {exc}",
            module=path,
        )
    cases = payload.get("cases") if isinstance(payload, Mapping) else payload
    if (
        not isinstance(cases, list)
        or not cases
        or len(cases) > MAX_CASES
        or not all(isinstance(case, Mapping) for case in cases)
    ):
        _refuse(CHECK_SPLIT_VALUE_PROOF, f"{path} has no list of cases", module=path)
    return cases


def _case_names(cases: list, path: str) -> tuple[str, ...]:
    # As the test executor names a case: its name, or case_<index>.
    names = tuple(
        str(case.get("name") or f"case_{index}") for index, case in enumerate(cases)
    )
    if len(set(names)) != len(names):
        _refuse(
            CHECK_SPLIT_VALUE_PROOF, f"{path} has two cases of one name", module=path
        )
    return names


def _keys(names) -> tuple[str, ...]:
    # The key of a case in the outcome of a run: its index and its name.
    return tuple(f"{index}:{name}" for index, name in enumerate(names))


def _block(case: Mapping, key: str, label: str, path: str) -> dict:
    block = case.get(key)
    if block is None:
        return {}
    if not isinstance(block, Mapping) or not all(type(ref) is str for ref in block):
        _refuse(
            CHECK_SPLIT_VALUE_PROOF,
            f"{label}: {key} is not a mapping of references",
            module=path,
        )
    return dict(block)


def _refuse_case(label: str, companion: str, message: str) -> None:
    _refuse(CHECK_SPLIT_VALUE_PROOF, f"{label}: {message}", module=companion)


def _formula_reads(rule: Mapping) -> set[str]:
    """Each name that the formulas of the rule's versions read.

    Lexed as the engine lexes a formula: a comment, a string literal and a
    path token read no rule. A ``formula`` key that is not the formula of a
    version (in metadata, in a note) reads nothing.
    """
    from .formula_tokens import formula_identifiers

    found: set[str] = set()
    versions = rule.get("versions")
    for version in versions if isinstance(versions, list) else ():
        formula = version.get("formula") if isinstance(version, Mapping) else None
        if isinstance(formula, str):
            found |= {name for name in formula_identifiers(formula) if "/" not in name}
    return found


def _readers(rules: Mapping[str, dict]) -> dict[str, set[str]]:
    """Rule -> every name that it reads, through the rules that it reads."""
    direct = {name: _formula_reads(rule) for name, rule in rules.items()}
    closed: dict[str, set[str]] = {}
    for name in direct:
        seen: set[str] = set()
        todo = [name]
        while todo:
            for read in direct.get(todo.pop(), ()):
                if read not in seen:
                    seen.add(read)
                    todo.append(read)
        closed[name] = seen
    return closed


@content._typed_arguments
def value_plan(
    replaced: str,
    old_raw: bytes,
    old_test_raw: bytes,
    new: Mapping[str, bytes],
    pairs: list,
) -> ValuePlan:
    """The move map with the declared pairs, and the translated cases.

    Refuses a pair that cannot be compared, a rule that is still lost with
    the pairs, a case that cannot be translated, and a declared pair that no
    case reaches. The result admits nothing: ``value_proof_record`` does,
    from the outcomes of the runs.
    """
    content._require_enabled()
    content._require_files({replaced: old_raw} if type(replaced) is str else None, new)
    if type(old_test_raw) is not bytes:
        content._malformed()
    old_rules, _old_inputs = content._names(old_raw, replaced)
    named = {path: content._names(new[path], path) for path in sorted(new)}
    new_rules = {path: named[path][0] for path in named}
    new_inputs = {name for path in named for name in named[path][1]}
    declared = _checked_pairs(pairs, replaced, old_rules, new_rules, new_inputs)
    move_map = content._derive_move_map(replaced, old_raw, new, declared)
    successor = {old: (path, name) for old, path, name in move_map.rules}
    declared_homes = dict(move_map.inputs)
    reads_new = {
        path: set().union(
            *(content._reads(rule, name) for name, rule in new_rules[path].items())
        )
        for path in new_rules
    }
    companion = replaced.removesuffix(".yaml") + ".test.yaml"
    target = content.target_of(replaced)
    names_old = content._references(replaced, companion)
    cases = _cases(old_test_raw, companion)
    case_names = _case_names(cases, companion)
    base_cases = _keys(case_names)
    translated: dict[str, list[dict]] = {}
    asserted: dict[str, list[str]] = {}
    for key, case_name, case in zip(base_cases, case_names, cases):
        label = f"{companion} case {case_name}"
        refuse = functools.partial(_refuse_case, label, companion)
        extra = sorted(str(key) for key in set(case) - _CASE_KEYS)
        if extra:
            refuse(f"the key {extra[0]} is not translated")
        outputs = _block(case, "output", label, companion)
        inputs = _block(case, "input", label, companion)
        if not outputs:
            refuse("asserts no output")
        for text in content._strings([list(inputs.values()), list(outputs.values())]):
            if names_old(text):
                refuse("a value names the replaced module")
        by_module: dict[str, dict] = {}
        for ref, value in outputs.items():
            symbol = ref.removeprefix(target + "#")
            if symbol == ref or symbol not in successor:
                refuse(f"the output {ref} is not a rule of the replaced module")
            path, name = successor[symbol]
            by_module.setdefault(path, {})[f"{content.target_of(path)}#{name}"] = value
            asserted.setdefault(symbol, []).append(key)
        own: dict[str, list[tuple[str, object]]] = {path: [] for path in by_module}
        for ref, value in inputs.items():
            symbol = ref.removeprefix(target + "#")
            if symbol == ref:
                if names_old(ref):
                    refuse(f"the input {ref} names the replaced module in another form")
                if "#" not in ref:
                    refuse(f"the input {ref} names no module")
                for path in own:
                    own[path].append((ref, value))
                continue
            name = symbol.removeprefix("input.")
            if name == symbol or content._IDENTIFIER.fullmatch(name) is None:
                refuse(f"the input {ref} is not an input of the replaced module")
            homes = declared_homes.get(name) or tuple(
                path for path in sorted(reads_new) if name in reads_new[path]
            )
            if not homes:
                refuse(f"the input {name} is declared and read by no new module")
            # Each translated case of the old case sets the input at each of
            # its homes: a module reads an input of a module that it imports.
            for path in own:
                own[path] += [
                    (f"{content.target_of(home)}#input.{name}", value) for home in homes
                ]
        for path in sorted(by_module):
            item: dict = {"name": case_name}
            if "period" in case:
                item["period"] = case["period"]
            if own[path]:
                item["input"] = dict(own[path])
                if len(item["input"]) != len(own[path]):
                    refuse("sets one input of a new module twice")
            item["output"] = by_module[path]
            translated.setdefault(path, []).append(item)
    readers = _readers(old_rules)
    # A rule name is stated by one new module, so the new rules read each
    # other by name across the new modules.
    new_readers = _readers(
        {name: item for rules in new_rules.values() for name, item in rules.items()}
    )
    witnesses: dict[str, tuple[str, tuple[str, ...]]] = {}
    issues: list[ValidationIssue] = []
    for old in sorted(declared):
        if old in asserted:
            witnesses[old] = (WITNESS_DIRECT, tuple(asserted[old]))
            continue
        through = sorted(
            {
                case_name
                for reader, case_names in asserted.items()
                # On both sides: the asserted old rule reads the old rule,
                # and its successor reads the new rule of the pair.
                if old in readers.get(reader, ())
                and declared[old][1] in new_readers.get(successor[reader][1], ())
                for case_name in case_names
            }
        )
        if through:
            witnesses[old] = (WITNESS_READER, tuple(through))
            continue
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_VALUE_PROOF,
                f"the declared pair of {old} has no witness: no case of {companion} "
                "asserts it, or a rule that reads it and whose successor reads the "
                "new rule",
                module=replaced,
                rule=old,
            )
        )
    if issues:
        raise SplitContentError(issues)
    return ValuePlan(
        move_map=move_map,
        pairs=tuple((old, *declared[old]) for old in sorted(declared)),
        base_cases=base_cases,
        companions={path: _dump(translated[path], path) for path in sorted(translated)},
        cases={
            path: _keys([item["name"] for item in translated[path]])
            for path in sorted(translated)
        },
        witnesses=witnesses,
        sources={
            path: content._sha256(raw)
            for path, raw in sorted(
                {replaced: old_raw, companion: old_test_raw, **new}.items()
            )
        },
        _seal=_VALUE_PLAN_SEAL,
    )


_PLAIN: Final = (str, bool, int, datetime.date, type(None))


def _plain(node: object) -> bool:
    """Only values that the plan can compare: no set, no bytes, no NaN."""
    todo = [node]
    while todo:
        item = todo.pop()
        if isinstance(item, Mapping):
            todo += [*item, *item.values()]
        elif isinstance(item, list):
            todo += item
        elif isinstance(item, float):
            if not math.isfinite(item):
                return False
        elif not isinstance(item, _PLAIN):
            return False
    return True


def _dump(cases: list[dict], path: str) -> bytes:
    import yaml

    from .yaml_serialization import safe_dump_yaml

    try:
        # The YAML 1.2-safe dumper: a string such as '1e5' stays a string
        # for the engine.
        raw = safe_dump_yaml(
            cases, sort_keys=False, allow_unicode=True, default_flow_style=False
        ).encode("utf-8")
        # Read back as the test executor reads it. A set, bytes and a
        # number that is not finite are not compared.
        same = yaml.safe_load(raw.decode("utf-8")) == cases and _plain(cases)
    except (yaml.YAMLError, RecursionError, UnicodeError) as exc:
        same = False
        raw = repr(exc).encode("utf-8")
    if not same:
        _refuse(
            CHECK_SPLIT_VALUE_PROOF,
            f"the translated cases of {path} do not read back equal",
            module=path,
        )
    return raw


def _outcome_issues(
    outcome: object, expected: Collection[str], label: str, module: str
) -> tuple[list[ValidationIssue], dict[str, str]]:
    """Issues of one run that must pass whole, and its case outcomes."""

    def one(message: str):
        return [
            _split_content_issue(
                CHECK_SPLIT_VALUE_PROOF, f"{label}: {message}", module=module
            )
        ]

    if (
        not isinstance(outcome, Mapping)
        or "file_error" not in outcome
        or not isinstance(outcome.get("cases"), Mapping)
        or not all(
            type(name) is str and type(result) is str and result in _OUTCOMES
            for name, result in outcome["cases"].items()
        )
    ):
        return one("the outcome of the run is malformed"), {}
    cases = dict(outcome["cases"])
    if outcome["file_error"] is not None:
        return one("the run has a file error; no case gives a value"), cases
    if expected is not None and set(cases) != set(expected):
        return one("the cases that ran are not the cases of the plan"), cases
    return [], cases


@content._typed_arguments
def value_proof_issues(
    plan: ValuePlan,
    base_outcome: Mapping,
    candidate_outcomes: Mapping[str, Mapping],
    required_importers: Collection[str],
    importer_outcomes: Mapping[str, Mapping],
) -> list[ValidationIssue]:
    """Why the runs do not prove the declared pairs, as issues.

    ``base_outcome`` is the old module's companion on the base tree.
    ``candidate_outcomes`` maps each new module of ``plan.companions`` to
    the outcome of its translated companion on the candidate tree.
    ``importer_outcomes`` maps each module of ``required_importers`` (every
    module with a companion test that names the replaced module, in the
    module or in the test) to ``{"base": outcome, "candidate": outcome}``.
    """
    content._require_enabled()
    if type(plan) is not ValuePlan:
        content._malformed()
    replaced = plan.move_map.replaced
    # Every rename of the map is a checked declared pair, and every pair is a
    # rename of the map: the record binds the map by its digest and lists
    # the pairs, so they must name the same renames.
    # Both are sorted by old rule.
    renames = tuple(
        (old, path, name) for old, path, name in plan.move_map.rules if old != name
    )
    if renames != plan.pairs:
        return [
            _split_content_issue(
                CHECK_SPLIT_DECLARED_PAIR,
                "the plan's move map renames other rules than its declared "
                "pairs; a rename is admitted only as a checked declared pair",
                module=replaced,
            )
        ]
    issues, cases = _outcome_issues(
        base_outcome,
        plan.base_cases,
        "the old module's cases on the base tree",
        replaced,
    )
    issues += [
        _split_content_issue(
            CHECK_SPLIT_VALUE_PROOF,
            f"case {name} of the old module does not pass on the base tree; its "
            "expected values are not the old module's values",
            module=replaced,
        )
        for name in sorted(cases)
        if cases[name] != "pass" and not issues
    ]
    if not isinstance(candidate_outcomes, Mapping) or set(candidate_outcomes) != set(
        plan.companions
    ):
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_VALUE_PROOF,
                "the translated cases did not run for exactly the new modules "
                "of the plan",
                module=replaced,
            )
        )
    else:
        for path in sorted(plan.companions):
            found, cases = _outcome_issues(
                candidate_outcomes[path],
                plan.cases[path],
                f"the translated cases of {path} on the candidate tree",
                path,
            )
            issues += found or [
                _split_content_issue(
                    CHECK_SPLIT_VALUE_PROOF,
                    f"case {name} of the old module gives another value on {path}",
                    module=path,
                )
                for name in sorted(cases)
                if cases[name] != "pass"
            ]
    required = _importers(required_importers)
    if not isinstance(importer_outcomes, Mapping) or set(importer_outcomes) != required:
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_VALUE_PROOF,
                "the importers' tests did not run for exactly the importers of "
                "the replaced module",
                module=replaced,
            )
        )
        return issues
    for path in sorted(required):
        both = importer_outcomes[path]
        if not isinstance(both, Mapping) or set(both) != {"base", "candidate"}:
            content._malformed()
        found, before = _outcome_issues(
            both["base"], None, f"the tests of {path} on the base tree", path
        )
        more, after = _outcome_issues(
            both["candidate"], None, f"the tests of {path} on the candidate tree", path
        )
        if found or more:
            issues += found + more
            continue
        issues += [
            _split_content_issue(
                CHECK_SPLIT_VALUE_PROOF,
                f"case {name} of the tests of {path} is "
                f"{before.get(name, 'absent')} on the base tree and "
                f"{after.get(name, 'absent')} on the candidate tree",
                module=path,
            )
            for name in sorted({*before, *after})
            if before.get(name) != after.get(name)
        ]
    return issues


def _importers(required: object) -> set[str]:
    if (
        isinstance(required, (str, bytes, Mapping))
        or not isinstance(required, Collection)
        or not all(
            type(path) is str
            and path.endswith(".yaml")
            and not path.endswith(".test.yaml")
            for path in required
        )
    ):
        content._malformed()
    return set(required)


@content._typed_arguments
def value_proof_record(
    plan: ValuePlan,
    base_outcome: Mapping,
    candidate_outcomes: Mapping[str, Mapping],
    required_importers: Collection[str],
    importer_outcomes: Mapping[str, Mapping],
) -> dict:
    """The record of a proven value proof, or refuse with every issue.

    The record binds the move map by its digest and each translated
    companion by its digest. ``unwitnessed`` names the cases of an
    importer's test that fail on both trees: they are equal and give no
    value.
    """
    content._require_enabled()
    issues = value_proof_issues(
        plan, base_outcome, candidate_outcomes, required_importers, importer_outcomes
    )
    if issues:
        raise SplitContentError(issues)
    return {
        "base_cases": list(plan.base_cases),
        "companions": {
            path: {
                "cases": list(plan.cases[path]),
                "sha256": content._sha256(plan.companions[path]),
            }
            for path in sorted(plan.companions)
        },
        "importers": {
            path: {
                "cases": len(importer_outcomes[path]["base"]["cases"]),
                "passing": sum(
                    result == "pass"
                    for result in importer_outcomes[path]["base"]["cases"].values()
                ),
                "unwitnessed": sorted(
                    name
                    for name, result in importer_outcomes[path]["base"]["cases"].items()
                    if result != "pass"
                ),
            }
            for path in sorted(_importers(required_importers))
        },
        "move_map_sha256": plan.move_map.sha256(),
        "pairs": [
            {
                "cases": list(plan.witnesses[old][1]),
                "module": path,
                "name": name,
                "old": old,
                "witness": plan.witnesses[old][0],
            }
            for old, path, name in plan.pairs
        ],
        "replaced": plan.move_map.replaced,
        "schema": VALUE_PROOF_SCHEMA,
        "sources": dict(plan.sources),
    }
