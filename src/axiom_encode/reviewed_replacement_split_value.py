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
   every key but the formula or the values, unless the difference is
   declared (below). A test case witnesses one date, so an end date that
   only one side has is a difference that no case proves away.
2. **The old module's cases hold on the new modules** (``split-value-proof``).
   Each case of the old module's companion test is translated by the move
   map: an asserted output goes to the module that states its successor,
   under the successor's name, and each translated case sets every input at
   each new module that declares it (or, when no new module declares it, at
   each one that reads it). The
   expected values do not change. Every case passes on the base tree, and
   every translated case passes on the candidate tree, with the validation
   engine. One case that differs refuses.
3. **Each declared pair has a witness**: a case of the old companion
   asserts the old rule with a value (a truth value, a number or text; no
   value, a list and a mapping prove nothing) for a period that lies in a
   version of the old rule (a case with no period proves no date). There
   is no other witness: equal text of the two
   rules is not one (a name in it can be another thing on the new side),
   and a rule that is only read by an asserted rule has none (a read can be
   dead). The new name is not also an input of a new module, and no module
   states one name as a rule and as an input.
4. **The importers' tests give the same outcome** on the base tree and on
   the candidate tree, case by case, with no file error on either.

**Declared difference** (``split-declared-difference``, owner decision F9).
A pair may carry ``differences``: at most one of kind ``interface`` (the
interface keys that differ, such as an added ``period``) and one of kind
``behaviour`` (the version keys that differ, such as an end date; no key
when the formulas differ only outside the old cases). Each names a reason
and a source span. The rules must differ in exactly the declared keys: a
second, undeclared difference refuses, and so does a declared key that does
not differ. A version key that one side does not have differs from a key
with no value. The unit of a difference is one top-level key (``metadata`` whole;
its proof atoms are not interface). The span has at least 12 characters
that are not spaces and 3 word tokens, and must be text of the new module's
source unit from token boundary to token boundary, in one normal form
(NFKC, no zero-width character, single spaces). A number with its sign,
currency mark, separators, decimal part, percent sign, fraction or range is
one token, and so is a hyphenated word. An edge is refused when the two
tokens at it (also over one comma) can be parts of one number: a number
beside ``%``, ``/`` or a dash, or digits before a group of three digits, a
fraction or a decimal tail. A span does not begin or end with such a mark.
Two other neighbouring numbers are two numbers, as in a table row (the
caller passes the unit text; the record binds its digest). The lane does not judge whether the span supports
the difference: the reviewer does. Everything in 2
to 4 still holds, so a declared interface change that also changes a value
on an old case refuses. The record carries each difference with the values
of its keys on both sides, for the reviewer.

**An old rule that no old case asserts** (``unasserted_old_rule``, owner
decision of 2026-12-17). A pair may carry one difference of this kind, with
no key, a reason and a source span under the span rule above. It stands
alone on its pair. Nothing is inferred: an old rule with no successor and
no declaration is a lost rule and refuses. A rule is not removed by
declaration: a pair with no ``name`` refuses (a removal would need no case
on the new side; it waits for an owner decision).

- The kind is admitted only when no case of the old companion names the
  old rule in its output, whatever the form of the period or of the value
  (no value, a list, a period that proves no date). A case that names the
  rule is a case of the rule: the pair is proven by a case or not at all.
  A rule that is only read by an asserted rule is not named (owner-confirmed
  reading; the translated case still runs the read on the new side).
- The two rules are one rule with another formula or other values: the
  interface (entity, dtype, unit, period, kind and every other interface
  key) and the one version's frame are equal, as for any pair, and no key
  is declared. A new rule of another interface is not its successor.
- The new rule states a number (its formula is one plain number, or its
  values are a table of numbers), and the span states each of them as a
  value: a token with a currency mark or a percent (``130%``, ``130
  percent``; a percent is also its rate), or a bare number that is not
  alone in brackets, not a list marker (``2.``, ``(a) 5.``, ``①``,
  ``⒈``), not a part of a date, not a footnote mark, not after a
  capitalised word, ``§`` or ``¶``, also over a full stop, a colon or a
  closing quote (``Page 12``, ``Size: 1``, ``CFR 273.9``, ``U.S.C. 1382``,
  ``Sec. 5``), and not before a capitalised word (``7 CFR``, ``1.3 Income
  limits``). Thousands separators and the zeros of cents are not
  compared; ``1.300`` is not ``1.3``, and ``1.300%`` is neither ``1.3``
  nor ``0.013`` (a rate has two decimal digits more than its percent and
  is compared exactly). Not closed by this rule:
  another amount in the same span that happens to be equal, and a bare
  number after a lowercase label (``section 1.3``); the reviewer reads the
  span beside both definitions. A rule that states no number is not
  replaced under this kind. The lane does not bind the unit text to the
  corpus: the caller passes it.
- The new rule has one version (a rule with several versions refuses under
  this kind, by the pair rule), and a case of the new module's own
  companion test (given by the caller, bound by its digest) asserts the new
  rule with a value, for a period in that version, without setting the
  rule. The reader of the new side answers for each version, so a
  later change of the pair rule cannot leave a version with no case. A
  case that asserts the rule for a period that begins before
  the rule does refuses. Every case of that companion has only the keys of
  an old case (``name``, ``period``, ``input``, ``output``): a tolerance or
  an expected refusal makes a case pass for another reason. The caller runs
  the companion on the candidate tree and every case passes.

A case period is a year, a month, a day, or the mapping form of the test
executor (``period_kind``, ``start``, ``end``); the days are read from
``start`` and ``end``. The record states the class of each pair
(``asserted_old_rule`` or ``unasserted_old_rule``) and carries the old
definition (``before``) and the new one (``after``) whole. 2 and 4 still
hold: the old cases pass translated, and the importers' tests give the same
outcome on both trees.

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

import calendar
import datetime
import functools
import math
import re
import unicodedata
from collections.abc import Collection
from dataclasses import InitVar, dataclass, fields
from decimal import Decimal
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

CHECK_SPLIT_DECLARED_DIFFERENCE = declare_check(
    "manifest:reviewed-replacement/split-declared-difference",
    title="A declared difference of a rename pair is not exact or has no source",
    requires=(
        "Each difference of a declared pair names its kind (interface or "
        "behaviour), exactly the keys that differ, a reason, and a span that "
        "is text of the new module's source unit. The rules differ in the "
        "declared keys and in no other key. An old rule that no old case "
        "asserts is replaced only under the kind "
        "unasserted_old_rule: no old case names it, the rules differ only in "
        "the formula or the values of their one version, the span states the "
        "new value, and a case of the new module's own companion test "
        "asserts the new rule and passes."
    ),
    why=(
        "A re-encode can be right where the old module was not (an end date "
        "that the source states, a period that the old parameter lacked). "
        "Such a difference is admitted only when it is named, when the "
        "source supports it, and when it hides no second difference."
    ),
    fix=(
        "Declare every key that differs, each with the source text that "
        "supports the new rule, or encode the new rule without the "
        "difference."
    ),
    cause="encoder_output",
    gate="manifest",
    site=_SITE + ":value_plan",
)

VALUE_PROOF_SCHEMA: Final = "axiom-encode/reviewed-replacement-split-value-proof/v4"
MAX_PAIRS: Final = 512
MAX_CASES: Final = 4096
WITNESS_DIRECT: Final = "asserted"
# The witness of an old rule that no old case asserts: a case of the new
# module's own companion asserts the new rule. No old value is compared.
WITNESS_NEW_SIDE: Final = "asserted on the new side only"
CLASS_ASSERTED: Final = "asserted_old_rule"
CLASS_UNASSERTED: Final = "unasserted_old_rule"
_PAIR_KEYS: Final = frozenset({"old", "module", "name"})
# A pair with no new name would remove the old rule: read, and refused.
_REMOVAL_KEYS: Final = frozenset({"old", "module"})
_DIFFERENCES: Final = "differences"
_DIFFERENCE_KEYS: Final = frozenset({"kind", "keys", "reason", "source_span"})
KIND_INTERFACE: Final = "interface"
KIND_BEHAVIOUR: Final = "behaviour"
# Owner decision of 2026-12-17: an old rule that no old case asserts is
# replaced under this declared difference.
KIND_UNASSERTED: Final = CLASS_UNASSERTED
MAX_KEYS: Final = 32
MAX_TEXT: Final = 4000
# A span shorter than this (without spaces) supports nothing.
MIN_SPAN: Final = 12
MIN_SPAN_WORDS: Final = 3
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
    # Declared old rule -> its declared differences, each with the values of
    # the differing keys on both sides. Empty for a pair with no difference.
    differences: Mapping[str, tuple[Mapping, ...]]
    # New module path -> SHA-256 of the source text that a span was found in.
    source_texts: Mapping[str, str]
    # New module path -> the case keys of its own companion test, for each
    # new module with a rule that is witnessed on the new side only.
    new_cases: Mapping[str, tuple[str, ...]] = MappingProxyType({})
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
    source_texts: Mapping[str, str],
) -> tuple[dict[str, tuple[str, str | None]], dict[str, tuple[Mapping, ...]]]:
    """Old rule -> (new module, new name), and old rule -> its declared
    differences."""
    from .replacement_check import _interface, _normal_scalar

    if (
        not isinstance(pairs, list)
        or not pairs
        or len(pairs) > MAX_PAIRS
        or not all(
            isinstance(item, Mapping)
            and set(item) - {_DIFFERENCES} in (_PAIR_KEYS, _REMOVAL_KEYS)
            and all(type(item[key]) is str for key in set(item) - {_DIFFERENCES})
            for item in pairs
        )
    ):
        _refuse(
            CHECK_SPLIT_DECLARED_PAIR,
            "declared pairs are a list of {old, module, name} with text values "
            "(no name for a rule that the split removes)",
        )
    if not isinstance(source_texts, Mapping) or not all(
        type(path) is str and type(text) is str for path, text in source_texts.items()
    ):
        content._malformed()
    # Each text is read, normalized and split into tokens once.
    texts = {path: _SourceText(text) for path, text in source_texts.items()}
    differences: dict[str, tuple[Mapping, ...]] = {}
    stated = {name for rules in new_rules.values() for name in rules}
    issues: list[ValidationIssue] = []
    declared: dict[str, tuple[str, str | None]] = {}
    taken: dict[tuple[str, str], str] = {}

    def span_issue(old: str, label: str, path: str, kind: str, raw: str) -> None:
        span = _SourceText(raw)
        if len(span.text.replace(" ", "")) < MIN_SPAN or span.words < MIN_SPAN_WORDS:
            bad(
                old,
                f"{label}: the declared {kind} difference has no source span",
                CHECK_SPLIT_DECLARED_DIFFERENCE,
            )
        elif path not in texts or not texts[path].holds(span.text):
            bad(
                old,
                f"{label}: the source span of the declared {kind} difference "
                f"is not text of the source unit of {path}",
                CHECK_SPLIT_DECLARED_DIFFERENCE,
            )

    def bad(old: str, message: str, check=CHECK_SPLIT_DECLARED_PAIR) -> None:
        issues.append(_split_content_issue(check, message, module=replaced, rule=old))

    for item in pairs:
        old, path, name = item["old"], item["module"], item.get("name")
        label = f"the pair {old} -> {path}#{name}"
        if name is None:
            # Not approved: a declared removal needs no case on the new
            # side, so it would be a way around the new-side case.
            bad(
                old,
                f"the pair of {old} names no new rule; a rule is not removed "
                "by declaration, and a split loses no rule",
            )
            continue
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
        stated_differences = _stated_differences(item.get(_DIFFERENCES, []), label)
        unasserted = stated_differences.get(KIND_UNASSERTED)
        sides = {
            KIND_INTERFACE: (
                _interface(old_rules[old]),
                _interface(new_rules[path][name]),
            ),
            KIND_BEHAVIOUR: (
                _version_frame(old_rules[old], old),
                _version_frame(new_rules[path][name], name),
            ),
        }
        found: list[Mapping] = []
        for kind, (before, after) in sides.items():
            differs = sorted(
                key
                for key in {*before, *after}
                # A key with no value (null) is not an absent key.
                if (key in before) != (key in after)
                or not content._same(before.get(key), after.get(key))
            )
            named = stated_differences.get(kind)
            undeclared = sorted(set(differs) - set(named["keys"] if named else ()))
            if undeclared and unasserted is not None:
                # The class stands alone, so it declares no key: the two
                # rules are one rule with another formula or other values.
                bad(
                    old,
                    f"{label}: the {'interface' if kind == KIND_INTERFACE else 'version'}"
                    f" differs ({', '.join(undeclared)}); under {KIND_UNASSERTED} "
                    "only the formula or the values differ",
                    CHECK_SPLIT_DECLARED_DIFFERENCE,
                )
            elif undeclared and kind == KIND_INTERFACE:
                bad(
                    old,
                    f"{label}: the interface differs ({', '.join(undeclared)}); a "
                    "pair is proven by value only for an equal interface or a "
                    "declared difference",
                )
            elif undeclared:
                bad(
                    old,
                    f"{label}: the version dates differ ({', '.join(undeclared)}); "
                    "a test case does not witness a date, and no difference is "
                    "declared",
                )
            if named is None:
                continue
            absent = sorted(set(named["keys"]) - set(differs))
            if absent:
                bad(
                    old,
                    f"{label}: the declared {kind} difference names "
                    f"{', '.join(absent)}, and the rules do not differ there",
                    CHECK_SPLIT_DECLARED_DIFFERENCE,
                )
            if kind == KIND_INTERFACE and not named["keys"]:
                bad(
                    old,
                    f"{label}: a declared interface difference names no key",
                    CHECK_SPLIT_DECLARED_DIFFERENCE,
                )
            span_issue(old, label, path, kind, named["source_span"])
            found.append(
                {
                    # A key that a side does not have is absent here too.
                    "after": {key: after[key] for key in named["keys"] if key in after},
                    "before": {
                        key: before[key] for key in named["keys"] if key in before
                    },
                    "keys": list(named["keys"]),
                    "kind": kind,
                    "reason": named["reason"],
                    "source_span": named["source_span"],
                }
            )
        if unasserted is not None:
            # No old case gives a value to compare. The interface and the
            # version frame are equal (above); the record carries both
            # definitions whole, side by side.
            span_issue(old, label, path, KIND_UNASSERTED, unasserted["source_span"])
            numbers = _stated_numbers(new_rules[path][name])
            # The values of the span are read once, not once per number.
            span_values = _span_values(unasserted["source_span"])
            absent = (
                None
                if numbers is None
                else sorted(
                    number for number in numbers if not span_values.states(number)
                )
            )
            if numbers is None:
                bad(
                    old,
                    f"{label}: {name} states no number (its formula is not one "
                    "number and its values are not numbers), so no source span "
                    f"holds its value; such a rule is not replaced under "
                    f"{KIND_UNASSERTED}",
                    CHECK_SPLIT_DECLARED_DIFFERENCE,
                )
            elif absent:
                bad(
                    old,
                    f"{label}: the source span of the declared {KIND_UNASSERTED} "
                    f"difference does not hold the value of {name} "
                    f"({', '.join(format(number, 'f') for number in absent[:8])})",
                    CHECK_SPLIT_DECLARED_DIFFERENCE,
                )
            found = [
                {
                    "after": _normal_scalar(new_rules[path][name]),
                    "before": _normal_scalar(old_rules[old]),
                    "keys": [],
                    "kind": KIND_UNASSERTED,
                    "reason": unasserted["reason"],
                    "source_span": unasserted["source_span"],
                }
            ]
        differences[old] = tuple(found)
        declared[old] = (path, name)
        taken[path, name] = old
    if issues:
        raise SplitContentError(issues)
    return declared, differences


def _encodes(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeError:
        return False
    return True


# Marks that open or close a phrase. They are tokens of their own at the ends
# of a run of characters that has no space; anything else in the run stays
# with it. So a number with its sign, currency mark, separators, decimal
# part, percent sign, fraction or range (``-5``, ``$1,305``, ``.5``, ``10%``,
# ``1/2``, ``1-2``) is one token, and so is a hyphenated word. A quote mark
# before a digit stays with the number (``'5``).
_OPENING: Final = frozenset("([{\"'\u2018\u201c\u00ab")
_QUOTES: Final = frozenset("\"'\u2018\u201c")
_CLOSING: Final = frozenset(".,;:!?)]}\"'\u2019\u201d\u00bb")
# A token that joins two parts of one number when it stands alone.
_JOINS: Final = frozenset(
    {"%", "/", "\u2044", "-", "\u2010", "\u2013", "\u2014", "\u2212"}
)
# What can continue the number before it: a group of three digits (a
# thousands group), a fraction, a decimal tail.
_CONTINUES: Final = re.compile(r"\d{3}(?!\d)|\d+[/\u2044]\d|\.\d")


def _numeric(token: str) -> bool:
    # NFKC writes a vulgar fraction and a superscript with digits.
    return any(unicodedata.category(c).startswith("N") for c in token)


_MONTH: Final = re.compile(
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
    r"|january|february|march|april|june|july|august|september|october"
    r"|november|december",
    re.IGNORECASE,
)
_DAY: Final = re.compile(r"\d{1,2}(?:st|nd|rd|th)?")
_YEAR: Final = re.compile(r"\d{4}(?!\d)")


# A token that states one number: a sign, a currency mark, digits (with
# thousands separators or without), a decimal part, a percent sign.
_NUMBER_TOKEN: Final = re.compile(
    r"(?P<sign>-?)(?P<mark>[$\u00a3\u20ac]?)"
    r"(?P<digits>(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)"
    r"(?P<percent>%?)"
)
_BRACKETS: Final = {"(": ")", "[": "]", "{": "}"}
# What may stand between a label and its number: the full stop of a short
# form (``U.S.C.``, ``Sec.``, ``No.``), a colon, a closing quote.
_LABEL_MARKS: Final = frozenset(".:\"'\u2019\u201d\u00bb")
# What may stand before a list marker: the start of the text, the end of a
# sentence or a clause, the closing bracket of an outer marker (``(a) 5.``).
_BEFORE_MARKER: Final = frozenset({"", ".", ";", ":", ")", "]"})
_PLAIN_NUMBER: Final = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


def _number(value: object) -> Decimal | None:
    """The number that a definition states: a number, or text that is one
    plain decimal. A truth value and any other text are no number."""
    if isinstance(value, (int, float)):
        # ``True`` and a number that is not finite are no plain decimal.
        value = repr(value)
    if type(value) is str and _PLAIN_NUMBER.fullmatch(value.strip()):
        return Decimal(value.strip())
    return None


def _stated_numbers(rule: Mapping) -> set[Decimal] | None:
    """Every number that the one version of ``rule`` states: its formula
    when that is one number, or each value of its table of values. None
    when the version states another thing (an expression, a truth value,
    text), and when it has a formula and values."""
    versions = rule.get("versions")
    if (
        not isinstance(versions, list)
        or len(versions) != 1
        or not isinstance(versions[0], Mapping)
        or len(_DEFINITION_KEYS & set(versions[0])) != 1
    ):
        return None
    if "formula" in versions[0]:
        number = _number(versions[0]["formula"])
        return None if number is None else {number}
    todo, found = [versions[0]["values"]], set()
    if not isinstance(todo[0], Mapping):
        return None
    while todo:
        item = todo.pop()
        if isinstance(item, Mapping):
            todo += item.values()
            continue
        number = _number(item)
        if number is None:
            return None
        found.add(number)
    return found or None


def _span_values(raw: str) -> "_SourceText":
    """The span as a text to read values from: a superscript or subscript
    character (a footnote mark) and a circled, bracketed or stopped number
    character (a list marker: ``①``, ``⑴``, ``⒈``) are no digit of a
    value."""
    return _SourceText("".join(" " if _number_mark(c) else c for c in raw))


def _number_mark(c: str) -> bool:
    """``c`` is a footnote mark or a list marker that NFKC writes with
    digits: a superscript or subscript, or a circled, bracketed or stopped
    number (a fraction is not one: it is no value at all)."""
    decomposition = unicodedata.decomposition(c)
    return decomposition.startswith(("<super>", "<sub>")) or (
        unicodedata.category(c) == "No"
        and decomposition.startswith(("<circle>", "<compat>"))
    )


class _SourceText:
    """A source text (or a span) in one normal form, with its tokens.

    The form is NFKC without format characters (zero width) and with single
    spaces. ``tokens`` are the tokens in order, ``starts`` and ``ends`` map
    the offset where a token starts or ends to its index, and ``words`` is
    the number of tokens that hold a letter.
    """

    def __init__(self, raw: str) -> None:
        normal = unicodedata.normalize("NFKC", raw)
        self.text = " ".join(
            "".join(c for c in normal if unicodedata.category(c) != "Cf").split()
        )
        spans: list[tuple[int, int]] = []
        for run in re.finditer(r"\S+", self.text):
            start, end = run.span()
            tail: list[tuple[int, int]] = []
            while (
                start < end
                and self.text[start] in _OPENING
                and not (
                    self.text[start] in _QUOTES
                    and _numeric(self.text[start + 1 : start + 2])
                )
            ):
                spans.append((start, start + 1))
                start += 1
            while start < end and self.text[end - 1] in _CLOSING:
                tail.append((end - 1, end))
                end -= 1
            if start < end:
                spans.append((start, end))
            spans += tail[::-1]
        self.tokens = [self.text[start:end] for start, end in spans]
        self.starts = {start: index for index, (start, _end) in enumerate(spans)}
        self.ends = {end: index for index, (_start, end) in enumerate(spans)}
        self.words = sum(any(c.isalpha() for c in token) for token in self.tokens)
        self._values: list[tuple[Decimal, int, bool]] | None = None

    def _token(self, index: int, step: int) -> str:
        """The token at ``index``, or the next one in direction ``step``
        when that token is a comma; empty outside the text."""
        if 0 <= index < len(self.tokens) and self.tokens[index] == ",":
            index += step
        return self.tokens[index] if 0 <= index < len(self.tokens) else ""

    def _one_number(self, left: int, right: int) -> bool:
        """The tokens at ``left`` and ``right`` (neighbours, also over one
        comma) can be parts of one number: a number and a mark that joins
        (``%``, ``/``, a dash), or digits and what can continue them (a
        group of three digits, a fraction, a decimal tail). Any other two
        numbers are two numbers."""
        before = self._token(left, -1)
        after = self._token(right, 1)
        if before in _JOINS or after in _JOINS:
            return _numeric(before) or _numeric(after)
        if self._one_date(left, right):
            return True
        return (
            before[-1:].isdigit()
            and "/" not in before
            and "\u2044" not in before
            and _CONTINUES.match(after) is not None
        )

    def _one_date(self, left: int, right: int) -> bool:
        """The token at ``right`` (also over one comma) is the year of a
        date that ends at ``left``: a month name and a day (``September 30,
        2026``) or a day and a month name (``30 September 2026``)."""
        if self.tokens[left : left + 1] == [","]:
            left -= 1
        if left < 1 or _YEAR.match(self._token(right, 1)) is None:
            return False
        first, second = self.tokens[left - 1], self.tokens[left]
        if first == "." and left > 1:
            # The full stop of a short month name is a token of its own.
            first = self.tokens[left - 2]
        return (
            _MONTH.fullmatch(first) is not None and _DAY.fullmatch(second) is not None
        ) or (
            _DAY.fullmatch(first) is not None and _MONTH.fullmatch(second) is not None
        )

    def values(self) -> list[tuple[Decimal, int, bool]]:
        """(number, digits of its decimal part, it is a percent) of each
        token of this text that states a VALUE. A token states a value when
        it is one number (a range, a fraction and a token with a letter are
        none), no neighbour is a mark that joins two parts of a number, and
        it has a currency mark or a percent (``10%``, ``10 percent``), or it
        is a bare number in none of these places:

        - alone in brackets (``(2)``), or before a full stop or a closing
          bracket at the start of the text or after ``.``, ``;``, ``:``,
          ``)`` or ``]`` (a list marker: ``2.``, ``(a) 5.``);
        - a part of a date: beside a month name, or the year of a date;
        - a part of a label: after a word that begins with a capital
          letter, or after ``§`` or ``¶``, also over a full stop, a colon or
          a closing quote between them (``Page 12``, ``Size: 1``, ``CFR
          273.9``, ``U.S.C. 1382``, ``Sec. 5``, ``October 1``); or before a
          word that begins with a capital letter (``7 CFR``, ``42 U.S.C.``,
          ``1.3 Income limits``).

        The values are read once and kept.
        """
        if self._values is not None:
            return self._values
        found: list[tuple[Decimal, int, bool]] = []
        for index, token in enumerate(self.tokens):
            match = _NUMBER_TOKEN.fullmatch(token)
            before = self.tokens[index - 1] if index else ""
            after = self.tokens[index + 1] if index + 1 < len(self.tokens) else ""
            if match is None or before in _JOINS or after in _JOINS:
                continue
            percent = bool(match["percent"]) or after.lower() == "percent"
            if not (match["mark"] or percent) and (
                (before in _BRACKETS and after in _BRACKETS.values())
                or (after in (".", *_BRACKETS.values()) and before in _BEFORE_MARKER)
                or self._date_part(index)
                or self._label_part(index)
            ):
                continue
            digits = match["digits"].replace(",", "")
            found.append(
                (
                    Decimal(match["sign"] + digits),
                    len(digits.partition(".")[2]),
                    percent,
                )
            )
        self._values = found
        return found

    def _label_part(self, index: int) -> bool:
        """The bare number at ``index`` is a part of a label: the token
        before it (over full stops, colons and closing quotes) begins with a
        capital letter, ``§`` or ``¶``, or the token after it begins with a
        capital letter."""
        back = index - 1
        while back >= 0 and self.tokens[back] in _LABEL_MARKS:
            back -= 1
        before = self.tokens[back] if back >= 0 else ""
        after = self.tokens[index + 1] if index + 1 < len(self.tokens) else ""
        return (
            before.startswith(("\u00a7", "\u00b6"))
            or before[:1].isupper()
            or after[:1].isupper()
        )

    def _date_part(self, index: int) -> bool:
        """The token at ``index`` is the day or the year of a date."""
        before = self.tokens[index - 1] if index else ""
        if before == "." and index > 1:
            before = self.tokens[index - 2]
        after = self.tokens[index + 1 : index + 2]
        return (
            _MONTH.fullmatch(before) is not None
            or (bool(after) and _MONTH.fullmatch(after[0]) is not None)
            or self._one_date(index - 1, index)
        )

    def states(self, number: Decimal) -> bool:
        """A token of this text states the value ``number``: the number
        itself, or a percent of which it is the rate, written with no more
        decimal digits than ``number`` has (or two, as an amount with
        cents). A percent has two decimal digits more as a rate (``1.3%``
        is ``0.013``; ``1.300%`` is neither ``1.3`` nor ``0.013``). The rate
        is compared exactly: it is the digits of the percent with the
        decimal point two places to the left, not a rounded quotient."""
        precision = max(2, -int(number.as_tuple().exponent))
        for value, digits, percent in self.values():
            if value == number and digits <= precision:
                return True
            if percent and digits + 2 <= precision:
                sign, coefficient, exponent = value.as_tuple()
                if Decimal((sign, coefficient, int(exponent) - 2)) == number:
                    return True
        return False

    def holds(self, span: str) -> bool:
        """``span`` (normal form) is text of this text from a token boundary
        to a token boundary, no edge cuts a number, and the span does not
        begin or end with a mark that joins."""
        start = self.text.find(span)
        while start != -1:
            first = self.starts.get(start)
            last = self.ends.get(start + len(span))
            if (
                first is not None
                and last is not None
                and self.tokens[first] not in _JOINS
                and self.tokens[last] not in _JOINS
                and not self._one_number(first - 1, first)
                and not self._one_number(last, last + 1)
            ):
                return True
            start = self.text.find(span, start + 1)
        return False


def _stated_differences(stated: object, label: str) -> dict[str, Mapping]:
    """Kind -> the declared difference of that kind, or refuse its shape."""
    if (
        not isinstance(stated, list)
        or not all(
            isinstance(item, Mapping)
            and set(item) == _DIFFERENCE_KEYS
            and item["kind"] in (KIND_INTERFACE, KIND_BEHAVIOUR, KIND_UNASSERTED)
            and type(item["kind"]) is str
            and type(item["reason"]) is str
            and item["reason"].strip()
            and len(item["reason"]) <= MAX_TEXT
            and type(item["source_span"]) is str
            and len(item["source_span"]) <= MAX_TEXT
            and _encodes(item["reason"])
            and _encodes(item["source_span"])
            and isinstance(item["keys"], list)
            and len(item["keys"]) <= MAX_KEYS
            and all(type(key) is str for key in item["keys"])
            and item["keys"] == sorted(set(item["keys"]))
            for item in stated
        )
        or len({item["kind"] for item in stated}) != len(stated)
        # The class of an old rule that no case asserts covers the whole
        # definition: it names no key and stands alone.
        or any(
            item["kind"] == KIND_UNASSERTED and (item["keys"] or len(stated) != 1)
            for item in stated
        )
    ):
        _refuse(
            CHECK_SPLIT_DECLARED_DIFFERENCE,
            f"{label}: the declared differences are a list of {{kind, keys, "
            "reason, source_span}, one of each kind, with sorted keys and a "
            f"reason; kind {KIND_UNASSERTED} names no key and stands alone",
        )
    return {item["kind"]: item for item in stated}


def _cases(raw: bytes, path: str) -> list[dict]:
    import yaml

    # Refuses a repeated key and a document that is too deep or too large.
    content._load(raw, path, CHECK_SPLIT_VALUE_PROOF)
    # The values as the test executor reads them (``yaml.safe_load``).
    try:
        payload = yaml.safe_load(raw.decode("utf-8"))
    except (yaml.YAMLError, ValueError) as exc:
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


_PERIOD: Final = re.compile(r"([0-9]{4})(?:-([0-9]{2})(?:-([0-9]{2}))?)?")


def _days(period: object) -> tuple[datetime.date, datetime.date] | None:
    """The first and the last day of a case period (a year, a month, a day)."""
    if isinstance(period, datetime.datetime):
        return None
    if isinstance(period, datetime.date):
        return period, period
    if isinstance(period, int):
        period = str(period)
    found = _PERIOD.fullmatch(period) if type(period) is str else None
    if found is None:
        return None
    year, month, day = (int(part) if part else None for part in found.groups())
    try:
        if day:
            return (datetime.date(year, month, day),) * 2
        first = datetime.date(year, month or 1, 1)
        last_month = month or 12
        return first, datetime.date(
            year, last_month, calendar.monthrange(year, last_month)[1]
        )
    except ValueError:
        return None


_PERIOD_KEYS: Final = frozenset({"period_kind", "start", "end"})


def _period_days(period: object) -> tuple[datetime.date, datetime.date] | None:
    """The first and the last day of a case period: a year, a month or a
    day, or the mapping form of the test executor (``period_kind``,
    ``start`` and ``end``, each one day; a custom period also has a
    ``name``). The days are read from ``start`` and ``end`` alone."""
    if not isinstance(period, Mapping):
        return _days(period)
    if (
        not all(type(key) is str for key in period)
        or set(period) - {"name"} != _PERIOD_KEYS
        or type(period["period_kind"]) is not str
    ):
        return None
    start, end = _days(period["start"]), _days(period["end"])
    if (
        start is None
        or end is None
        or start[0] != start[1]
        or end[0] != end[1]
        or start[0] > end[0]
    ):
        return None
    return start[0], end[0]


def _version_spans(rule: Mapping) -> list[tuple[datetime.date, datetime.date] | None]:
    """The first and the last day of each version of ``rule``, in order;
    None for a version whose dates cannot be read."""
    versions = rule.get("versions")
    spans: list[tuple[datetime.date, datetime.date] | None] = []
    for version in versions if isinstance(versions, list) else ():
        span = None
        if isinstance(version, Mapping):
            dates = {
                _DATE_ALIASES.get(key, key): version[key]
                for key in version
                if _DATE_ALIASES.get(key, key) in ("effective_from", "effective_to")
            }
            # A date of a version is one value, never a period mapping.
            start = _days(dates.get("effective_from"))
            # No end date, or an end date with no value: the version is open.
            end = dates.get("effective_to")
            end = _days(datetime.date.max if end is None else end)
            if start is not None and end is not None:
                span = (start[0], end[1])
        spans.append(span)
    return spans


def _valued(value: object) -> bool:
    """A truth value, a number or text that is not empty: no value, a list
    and a mapping prove nothing."""
    if not isinstance(value, (bool, int, float, str)):
        return False
    return not isinstance(value, str) or bool(value.strip())


def _proved_versions(value: object, period: object, rule: Mapping) -> list[int]:
    """The versions of ``rule`` (by index) that a case with ``value`` for
    ``period`` witnesses: the whole period lies in the version."""
    days = _period_days(period)
    if days is None or not _valued(value):
        return []
    return [
        index
        for index, span in enumerate(_version_spans(rule))
        if span is not None and span[0] <= days[0] and days[1] <= span[1]
    ]


def _proves(value: object, period: object, rule: Mapping) -> bool:
    """A case that asserts ``value`` for the rule is a witness: the value
    is a truth value, a number or text that is not empty (no value, a list
    and a mapping prove nothing), and the whole period of the case lies in
    one version of the rule (a case with no period proves no date).
    """
    return bool(_proved_versions(value, period, rule))


def _module(raw: bytes, path: str) -> tuple[dict[str, dict], tuple[str, ...]]:
    """({rule name: rule}, input names) of one module; a name is one thing."""
    rules, inputs = content._names(raw, path)
    both = sorted(set(rules) & set(inputs))
    if both:
        _refuse(
            CHECK_SPLIT_DECLARED_PAIR,
            f"{path} states {both[0]} as a rule and as an input; a read of the "
            "name is not one thing",
            module=path,
        )
    return rules, inputs


def _companion(path: str) -> str:
    return path.removesuffix(".yaml") + ".test.yaml"


def _new_side_cases(
    path: str, name: str, rules: Mapping[str, Mapping], new_tests: Mapping[str, bytes]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """(every case key of the companion test of ``path``, the keys of the
    cases that assert rule ``name`` of ``rules`` with a value at a date of
    the rule, the start of each version of the rule that no such case
    lies in). Refuses a case with a key that is not translated, and a case
    that asserts the rule for a period before the rule begins."""
    companion = _companion(path)
    rule = rules[name]
    if path not in new_tests:
        _refuse(
            CHECK_SPLIT_DECLARED_DIFFERENCE,
            f"{path} has a rule that is declared as {KIND_UNASSERTED}, and its "
            "companion test is not given",
            module=path,
            rule=name,
        )
    cases = _cases(new_tests[path], companion)
    keys = _keys(_case_names(cases, companion))
    ref = f"{content.target_of(path)}#{name}"
    spans = _version_spans(rule)
    begins = min((span[0] for span in spans if span is not None), default=None)
    proving = []
    reached: set[int] = set()
    for key, case in zip(keys, cases):
        label = f"{companion} case {key}"
        # The same shape as an old case: a tolerance, an expected refusal
        # and any other key make a case pass for another reason.
        extra = sorted(str(item) for item in set(case) - _CASE_KEYS)
        if extra:
            _refuse(
                CHECK_SPLIT_DECLARED_DIFFERENCE,
                f"{label}: the key {extra[0]} is not a key of a case that "
                f"witnesses a rule declared as {KIND_UNASSERTED}",
                module=companion,
                rule=name,
            )
        outputs = _block(case, "output", label, companion)
        inputs = _block(case, "input", label, companion)
        # A case that sets the rule (by its name or as an input) does not
        # read its definition.
        if any(
            item.rpartition("#")[2].removeprefix("input.") == name for item in inputs
        ):
            continue
        if ref not in outputs:
            continue
        days = _period_days(case.get("period"))
        if days is not None and begins is not None and days[0] < begins:
            _refuse(
                CHECK_SPLIT_DECLARED_DIFFERENCE,
                f"{label}: asserts {name} for a period that begins before the "
                f"rule does ({begins.isoformat()})",
                module=companion,
                rule=name,
            )
        versions = _proved_versions(outputs[ref], case.get("period"), rule)
        if versions:
            proving.append(key)
            reached.update(versions)
    missing = tuple(
        "a version with no date" if span is None else span[0].isoformat()
        for index, span in enumerate(spans)
        if index not in reached
    )
    return keys, tuple(proving), missing


@content._typed_arguments
def value_plan(
    replaced: str,
    old_raw: bytes,
    old_test_raw: bytes,
    new: Mapping[str, bytes],
    pairs: list,
    source_texts: Mapping[str, str],
    new_tests: Mapping[str, bytes],
) -> ValuePlan:
    """The move map with the declared pairs, and the translated cases.

    Refuses a pair that cannot be compared, a rule that is still lost with
    the pairs, a case that cannot be translated, and a declared pair with no
    witness. The result admits nothing: ``value_proof_record`` does,
    from the outcomes of the runs.

    ``new_tests`` maps a new module to its own companion test on the
    candidate tree. It is read only for a module with a rule that is
    declared under ``unasserted_old_rule``.
    """
    content._require_enabled()
    content._require_files({replaced: old_raw} if type(replaced) is str else None, new)
    if type(old_test_raw) is not bytes or not all(
        type(path) is str and type(raw) is bytes for path, raw in new_tests.items()
    ):
        content._malformed()
    new_tests = dict(new_tests)  # read once
    old_rules, _old_inputs = _module(old_raw, replaced)
    named = {path: _module(new[path], path) for path in sorted(new)}
    new_rules = {path: named[path][0] for path in named}
    new_inputs = {name for path in named for name in named[path][1]}
    if isinstance(source_texts, Mapping):
        source_texts = dict(source_texts)  # read once
    declared, differences = _checked_pairs(
        pairs, replaced, old_rules, new_rules, new_inputs, source_texts
    )
    unasserted = {
        old
        for old in declared
        if differences[old][:1] and differences[old][0]["kind"] == KIND_UNASSERTED
    }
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
    # Old rule -> the cases that name it in their output, with a value that
    # proves or with any other value, for any period.
    named: dict[str, list[str]] = {}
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
            named.setdefault(symbol, []).append(key)
            if _proves(value, case.get("period"), old_rules[symbol]):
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
    witnesses: dict[str, tuple[str, tuple[str, ...]]] = {}
    issues: list[ValidationIssue] = []
    new_cases: dict[str, tuple[str, ...]] = {}
    for old in sorted(declared):
        path, name = declared[old]
        if old in unasserted:
            if old in named:
                # Not a way around a witness: a case of the old companion
                # names the rule, whatever the form of its period or of its
                # value. The pair is proven by a case or not at all.
                issues.append(
                    _split_content_issue(
                        CHECK_SPLIT_DECLARED_DIFFERENCE,
                        f"{old} is declared as {KIND_UNASSERTED}, and a case of "
                        f"{companion} names it in its output ({named[old][0]}); "
                        "the pair is proven by a case of the old module and not "
                        "by a declared difference",
                        module=replaced,
                        rule=old,
                    )
                )
            else:
                found = _new_side_cases(path, name, new_rules[path], new_tests)
                if path not in new_cases:
                    new_cases[path] = found[0]
                if found[1] and not found[2]:
                    witnesses[old] = (WITNESS_NEW_SIDE, found[1])
                else:
                    issues.append(
                        _split_content_issue(
                            CHECK_SPLIT_DECLARED_DIFFERENCE,
                            f"{old} is declared as {KIND_UNASSERTED}, and no case "
                            f"of the companion test of {path} asserts {name} with "
                            "a value, for a period in "
                            + (
                                f"the version from {', '.join(found[2])}"
                                if found[1]
                                else "a version of the rule"
                            ),
                            module=path,
                            rule=name,
                        )
                    )
            continue
        if old in asserted:
            witnesses[old] = (WITNESS_DIRECT, tuple(asserted[old]))
            continue
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_VALUE_PROOF,
                f"the declared pair of {old} has no witness: no case of {companion} "
                "asserts it with a value, for a period in a version of the rule",
                module=replaced,
                rule=old,
            )
        )
    if issues:
        raise SplitContentError(issues)
    return ValuePlan(
        move_map=move_map,
        pairs=tuple((old, *declared[old]) for old in sorted(declared)),
        new_cases=new_cases,
        base_cases=base_cases,
        companions={path: _dump(translated[path], path) for path in sorted(translated)},
        cases={
            path: _keys([item["name"] for item in translated[path]])
            for path in sorted(translated)
        },
        witnesses=witnesses,
        differences=differences,
        source_texts={
            path: content._sha256(source_texts[path].encode("utf-8"))
            for path in sorted(
                {declared[old][0] for old in differences if differences[old]}
            )
        },
        sources={
            path: content._sha256(raw)
            for path, raw in sorted(
                {
                    replaced: old_raw,
                    companion: old_test_raw,
                    **new,
                    **{_companion(path): new_tests[path] for path in sorted(new_cases)},
                }.items()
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
    outcome: object,
    expected: Collection[str],
    label: str,
    module: str,
    check=CHECK_SPLIT_VALUE_PROOF,
) -> tuple[list[ValidationIssue], dict[str, str]]:
    """Issues of one run that must pass whole, and its case outcomes."""

    def one(message: str):
        return [_split_content_issue(check, f"{label}: {message}", module=module)]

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
    new_side_outcomes: Mapping[str, Mapping],
) -> list[ValidationIssue]:
    """Why the runs do not prove the declared pairs, as issues.

    ``base_outcome`` is the old module's companion on the base tree.
    ``candidate_outcomes`` maps each new module of ``plan.companions`` to
    the outcome of its translated companion on the candidate tree.
    ``importer_outcomes`` maps each module of ``required_importers`` (every
    module with a companion test that names the replaced module, in the
    module or in the test) to ``{"base": outcome, "candidate": outcome}``.
    ``new_side_outcomes`` maps each new module of ``plan.new_cases`` to the
    outcome of its own companion test on the candidate tree.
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
    if not isinstance(new_side_outcomes, Mapping) or set(new_side_outcomes) != set(
        plan.new_cases
    ):
        issues.append(
            _split_content_issue(
                CHECK_SPLIT_DECLARED_DIFFERENCE,
                "the companion tests of the new modules did not run for exactly "
                f"the modules with a rule that is declared as {KIND_UNASSERTED}",
                module=replaced,
            )
        )
    else:
        for path in sorted(plan.new_cases):
            found, cases = _outcome_issues(
                new_side_outcomes[path],
                plan.new_cases[path],
                f"the companion test of {path} on the candidate tree",
                path,
                CHECK_SPLIT_DECLARED_DIFFERENCE,
            )
            issues += found or [
                _split_content_issue(
                    CHECK_SPLIT_DECLARED_DIFFERENCE,
                    f"case {name} of the companion test of {path} does not pass; "
                    f"a rule that is declared as {KIND_UNASSERTED} has no "
                    "executed case",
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
    new_side_outcomes: Mapping[str, Mapping],
) -> dict:
    """The record of a proven value proof, or refuse with every issue.

    The record binds the move map by its digest and each translated
    companion by its digest. ``unwitnessed`` names the cases of an
    importer's test that fail on both trees: they are equal and give no
    value.
    """
    content._require_enabled()
    issues = value_proof_issues(
        plan,
        base_outcome,
        candidate_outcomes,
        required_importers,
        importer_outcomes,
        new_side_outcomes,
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
        "new_side": {
            path: {
                "cases": list(plan.new_cases[path]),
                "sha256": plan.sources[_companion(path)],
            }
            for path in sorted(plan.new_cases)
        },
        # ``class`` says how the pair is trusted. For ``unasserted_old_rule``
        # no old value is compared: the difference carries the old
        # definition (``before``) and the new one (``after``) whole, for the
        # reviewer.
        "pairs": [
            {
                "cases": list(plan.witnesses[old][1]),
                "class": (
                    CLASS_ASSERTED
                    if plan.witnesses[old][0] == WITNESS_DIRECT
                    else CLASS_UNASSERTED
                ),
                "differences": [dict(item) for item in plan.differences[old]],
                "module": path,
                "name": name,
                "old": old,
                "witness": plan.witnesses[old][0],
            }
            for old, path, name in plan.pairs
        ],
        "replaced": plan.move_map.replaced,
        "schema": VALUE_PROOF_SCHEMA,
        "source_texts": dict(plan.source_texts),
        "sources": dict(plan.sources),
    }
