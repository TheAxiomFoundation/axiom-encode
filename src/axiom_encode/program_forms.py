"""How a law file may be written, and which forms it may have if a program loads it.

PyYAML reads the files for the assembler, and the engine has another reader. A sign that
the two may take for different things isn't followed: the file isn't read any further, and
no request may have it in its pool.

The engine also reads more forms than the assembler follows. A closed list says what a
file may hold, without understanding any of it: which keys, which kind of value under
each, and one body for each version. A form that isn't here is refused with its file and
its rule. What a formula reads, and on which days, the engine is asked itself
(``program_readings``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from datetime import date
from typing import Any

import yaml

from axiom_encode.yaml_serialization import is_yaml12_core_non_string

#: Why another form is refused.
NOT_FOLLOWED = "the assembler doesn't follow it, so no program loads the file"
#: The kind of these refusals. A program with one isn't built.
FORM = "form"

FILE = frozenset("format module imports inputs rules".split())
#: ``kind`` says that a file is a composition, which has a refusal of its own.
MODULE = frozenset(
    "source_verification summary proof_validation status deferred_outputs "
    "deferred_reason source_claims unsupported_reason interpretations "
    "status_reason kind".split()
)
#: The keys of a rule of each kind.
RULES = {
    "parameter": frozenset(
        "name kind dtype period unit indexed_by source versions metadata".split()
    ),
    "derived": frozenset(
        "name kind entity dtype period unit source versions metadata".split()
    ),
    "data_relation": frozenset("name kind data_relation source metadata".split()),
    "source_relation": frozenset(
        "name kind source_relation source verification".split()
    ),
}
#: Keys of a rule that change no result, whatever its kind. The engine takes a
#: ``description`` for a text and doesn't read ``visibility``. Here each has to be a text.
WITHOUT_EFFECT = frozenset({"description", "visibility"})
#: The keys of the part that is named like its kind.
BODIES = {
    "data_relation": frozenset("arity predicate arguments".split()),
    "source_relation": frozenset("type target authority".split()),
}
#: What a file may say about its sources. For ``sets`` the engine puts one rule in the
#: place of another. The assembler follows that for a rule of this file only (``_set``).
#: The others change no result. A ``value`` of ``restates`` names the parameter of this
#: file that says again what the target says.
SOURCES = {
    "delegates": frozenset(),
    "restates": frozenset({"value"}),
    "sets": frozenset({"value", "basis"}),
}
#: What the ``basis`` of a ``sets`` may say.
BASIS = frozenset({"delegation"})
VERSION = frozenset("effective_from effective_to formula values".split())
_BODY = ("formula", "values")
#: What the assembler reads as text.
_TEXTS = ("entity", "dtype", "period", "unit", "indexed_by")
_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
#: Words without quotes that aren't text, and that both readers take for the same.
_ALIKE = re.compile(
    r"|~|true|false|\d{4}-\d{2}-\d{2}|-?((0|[1-9]\d*)(\.\d*)?|\.\d+)", re.ASCII
)
#: The engine rounds a number with more digits.
_DIGITS = 15
_TEXT = "tag:yaml.org,2002:str"
_A_DAY = "tag:yaml.org,2002:timestamp"


#: The engine's reader is built on libyaml, and so is this one.
_LIBYAML = getattr(yaml, "CSafeLoader", None)


class NotRead(ValueError):
    """Why a law file isn't read."""


def _not_read(sign: str, at: yaml.Event | yaml.Node) -> NotRead:
    return NotRead(f"{sign} in line {at.start_mark.line + 1}")


class _LawFile(_LIBYAML or yaml.SafeLoader):
    def construct_mapping(self, node: Any, deep: bool = False) -> dict:
        made = super().construct_mapping(node, deep)
        if len(made) < len(node.value):
            raise _not_read("a key that is there twice, in the table", node)
        if any(key.tag == _A_DAY for key, _ in node.value):  # The engine: text.
            raise _not_read("a key that is a day without quotes, in the table", node)
        return made


def load_strictly(text: bytes) -> Any:
    """What a file says. No key may stand twice in one table."""

    return yaml.load(text, Loader=_LawFile)  # noqa: S506 - a SafeLoader


def _refuse_other_writing(text: bytes) -> None:
    file, inside = _LawFile(text), []
    while file.check_event():
        event = file.get_event()
        if isinstance(event, yaml.CollectionStartEvent):
            inside.append(event.anchor)
        elif isinstance(event, yaml.CollectionEndEvent):
            inside.pop()
        if isinstance(event, yaml.AliasEvent):
            if event.anchor in inside:  # It would stand in itself.
                raise _not_read(f"the alias *{event.anchor}", event)
        elif getattr(event, "tag", None) is not None:
            raise _not_read(f"the tag {event.tag}", event)
        elif isinstance(event, yaml.ScalarEvent) and event.implicit[0]:
            tag = file.resolve(yaml.ScalarNode, event.value, event.implicit)
            if not _alike(event.value, tag == _TEXT):
                raise _not_read(f"{event.value} without quotes", event)


def _alike(word: str, a_text: bool) -> bool:
    if a_text:
        return not is_yaml12_core_non_string(word)
    # A merge key isn't here either.
    return bool(_ALIKE.fullmatch(word)) and sum(map(str.isdigit, word)) <= _DIGITS


def load_law_file(
    text: bytes, target: str = ""
) -> tuple[Any, tuple[tuple[str, str], ...]]:
    """What a file says, and (rule, form) of each form that isn't on the list. A form of
    the file itself has no rule. ``target`` is the file's own address. The names of such
    a file still count: no program loads it, but a reader may mean it.
    """

    if _LIBYAML is None:
        raise NotRead("this PyYAML is built without libyaml, on which the engine reads")
    _refuse_other_writing(text)
    data = load_strictly(text)
    shown = _other_forms(data, target) if isinstance(data, Mapping) else ()
    # An unresolved name can cite the first refusal of a file.
    return data, tuple(sorted(set(shown)))


def address(said: Any) -> str:
    """A rule's address as the encoder reads it, which takes the file with ``.yaml`` too."""

    file, sign, name = str(said or "").strip().partition("#")
    return f"{file.removesuffix('.yaml')}{sign}{name}"


def _quotes(value: Any) -> str:
    """The advice for a field of text, where quotes are all that it needs."""

    return "; write it in quotes" if isinstance(value, bool | int | float) else ""


def _other_forms(data: Mapping[Any, Any], target: str) -> Iterator[tuple[str, str]]:
    module, rules = data.get("module") or {}, data.get("rules") or []
    yield from (("", f"the key {key}") for key in data if key not in FILE)
    if isinstance(module, Mapping):
        yield from (
            ("", f"the key module.{key}") for key in module if key not in MODULE
        )
        source = module.get("source_verification")
        if isinstance(source, Mapping):
            path = source.get("corpus_citation_path", "")
            if not isinstance(path, str):
                sign = f"corpus_citation_path is {path} for PyYAML, and no text"
                raise NotRead(sign + _quotes(path))
    else:
        yield "", "a module that isn't a mapping"
    rules = rules if isinstance(rules, list) else []
    names = Counter(
        str(rule.get("name")) for rule in rules if isinstance(rule, Mapping)
    )
    for name in names:
        if names[name] > 1:  # The assembler finds a rule by its name.
            yield name, "a name that two entries of the file have"
    own = {
        f"{target}#{rule.get('name')}"
        for rule in rules
        if isinstance(rule, Mapping) and rule.get("kind") == "parameter"
    }
    for rule in rules:
        if isinstance(rule, Mapping):
            yield from ((str(rule.get("name")), form) for form in _of_a_rule(rule, own))
        else:
            yield "", "a rule that isn't a mapping"


def _of_a_rule(rule: Mapping[Any, Any], own: Collection[str]) -> Iterator[str]:
    name, kind = rule.get("name", ""), rule.get("kind")
    if not isinstance(name, str):  # A report has to say it as the file does.
        raise NotRead("a rule name that isn't text")
    if not _NAME.fullmatch(name):
        yield "a name that isn't one word"
    if not isinstance(kind, str) or kind not in RULES:
        yield f"the kind {kind}"
        return
    listed = RULES[kind] | WITHOUT_EFFECT
    yield from (f"the key {key}" for key in rule if key not in listed)
    for key in (*_TEXTS, *sorted(WITHOUT_EFFECT)):
        if key in rule and not isinstance(rule[key], str):
            # An entity has to be one word, and 5 in quotes isn't.
            advice = "" if key == "entity" else _quotes(rule[key])
            yield f"a value of {key} that isn't text{advice}"
        elif key == "entity" and not _NAME.fullmatch(rule.get(key, "none")):
            # The engine copies it into a text of its own, where a line break counts.
            yield "an entity that isn't one word"
    body, versions = rule.get(kind, {}), rule.get("versions", [])
    if not isinstance(body, Mapping) or not isinstance(versions, list):
        yield f"a {kind} or versions of another shape"
        return
    keys, said = BODIES.get(kind, frozenset()), str(body.get("type"))
    if kind == "source_relation" and said not in SOURCES:
        yield f"a source_relation of the type {said}"
    elif kind == "source_relation":
        keys |= SOURCES[said]
        if said == "restates" and "value" in body and address(body["value"]) not in own:
            yield (
                "a source_relation.value that names no parameter of this file; write "
                "the address of one, or leave the key out"
            )
        for key in ("target", "value") if said == "sets" else ():
            if not address(body.get(key)):
                yield f"a source_relation of the type sets without a {key}"
            elif str(body[key]).strip() != address(body[key]):
                yield (
                    f"a source_relation.{key} with the .yaml of its file, under which "
                    "the engine finds no rule"
                )
        basis = body.get("basis", {})
        if said == "sets" and not isinstance(basis, Mapping):
            yield "a source_relation.basis that isn't a mapping"
        elif said == "sets":
            yield from (
                f"the key source_relation.basis.{key}"
                for key in basis
                if key not in BASIS
            )
    yield from (f"the key {kind}.{key}" for key in body if key not in keys)
    pair = body.get("arguments", [])
    if not isinstance(pair, list) or not all(isinstance(one, str) for one in pair):
        yield f"a value of {kind}.arguments that isn't a list of texts"
    if "versions" not in RULES[kind]:
        if not body:
            yield f"no {kind}"
        return
    if not versions:
        yield "no version"
    stated = [key for one in versions if isinstance(one, Mapping) for key in one]
    if "indexed_by" in rule and "values" not in stated:
        yield "an index without a table"
    if all(body in stated for body in _BODY):
        yield "a formula and a table in one rule"
    for version in versions:
        if isinstance(version, Mapping):
            yield from _of_a_version(version)
        else:
            yield "a version that isn't a mapping"


def _of_a_version(version: Mapping[Any, Any]) -> Iterator[str]:
    yield from (f"the key versions.{key}" for key in version if key not in VERSION)
    for key in ("effective_from", "effective_to"):
        day = version.get(key, "0001-01-01")
        if not isinstance(day, str) or not is_a_day(day):
            empty = key == "effective_to" and day in (None, "")
            advice = "; without a last day, leave out effective_to" if empty else ""
            yield f"a value of {key} that isn't a day in quotes{advice}"
    formula = version.get("formula", "")
    if not isinstance(formula, str | int | float):
        yield "a formula that is neither text nor a number"
    elif isinstance(formula, float) and "e" in str(formula):
        # The assembler takes a number as Python writes it.
        yield (
            f"a formula that is {formula} for Python; write the decimal number in "
            "quotes, as it stands in the file"
        )
    if not isinstance(version.get("values", {}), Mapping):
        yield "values that aren't a table"
    # False and 0 are formulas.
    if all(version.get(key) in (None, "", {}) for key in _BODY):
        yield "a version without a formula or a table"


def is_a_day(value: Any) -> bool:
    """Whether it's written like 2026-01-31, and a day of the calendar."""

    if value is None or type(value) is date:
        return True
    if not isinstance(value, str) or not _DAY.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True
