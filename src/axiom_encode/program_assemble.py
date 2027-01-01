"""Assemble a program file from a slot map and the landed modules (dry run).

A program file (``programs/<jurisdiction>/<program>/<period>.yaml``) is an
output node: it names the outputs, the modules whose rules the outputs read,
and the wiring between names. It should hold no rule of its own. Today every
program file is written by hand, and its ``transformations`` hold legal
content that no encoder unit states (eligibility joins, sums, arithmetic).

This module computes the program file from two inputs:

* the **slot map** (``axiom-encode/program-slot-map/v3``), a small reviewed
  file that names the outputs, the root modules that define them and the module
  pool to search. It connects nothing: a link kept by hand is refused;
* the **landed modules** of a RuleSpec checkout (their rules, entities,
  formulas, imports and signed manifests);

and from two lists of the checkout: the **facts** (``.axiom/composer/facts.yaml``,
read by ``program_facts``), which say what a household may be asked and which list
of people fills which relations, and the **yearly series**
(``.axiom/dated-rule-series.json``, read by ``program_years``).

Every program that it writes is a new one and follows all rules below. The
hand-written program files before it are not written, changed or judged here.

What the command derives:

* the **slots**: every name that a rule on the output path reads and that no
  rule in scope defines;
* the **by-name fills**: a slot that exactly one pool module defines under
  the same name is filled by scoping that module, when the rule is what its
  readers need (entity, month, and the kind and unit that the readers' formulas
  show) and rests on the page of its readers. The name alone fills nothing. The
  same holds for names that the engine would bind by itself between two loaded
  files: the reader's imports have to bring the rule's file, or both rest on
  one page;
* the **days** of each answer: a program covers whole months, from the first day of its
  ``period`` to ``until``, and twelve at most, because an amount of its first year may
  be too old for the next one. It begins in one of the years 1 to 9998. An answer is for
  a month or for these twelve months. It begins on the first day and ends with the last
  one on which its period can begin. On the first day, every rule that it rests on has a
  version. What it rests on is asked anew for each later day of the program, because a
  later version can read what is new;
* the **years**: a program that loads one year of a declared series loads every
  later declared year, and the rules of one name are one rule with dated
  versions, joined as the build joins them. Two homes of one name that no series
  declares are refused, and the refusal says what to declare;
* the **scope**: the modules that hold a rule on the output path, the root
  modules, the joined years and the files that supply accepted delegations. All
  of them are files of the program's own State or of its country;
* the **pages left out**: every file of the program's State and of its country is
  asked whether it sets a rule on a day on which an output depends on that rule,
  in the pool or not. Such a page is loaded, or another page is loaded for the
  rule and the slot map names this one under ``unfilled`` with a reason.
  Otherwise the refusal names the rule and each such page.

A program file holds no rule of law. A sum, a condition over several rules, a formula,
another name for a rule, a read across entities: all of that is legal content,
and its rule must come from an encoded page.

**Nobody stated.** The engine stops on a fact that nobody stated, but it counts
the people that somebody stated. Asked about a household of which nobody is
stated, it finds no one who is barred and no income, which can look like a yes.
So whatever a formula does with such a count, the program stops first
(``program_stops``): it holds entries of the script's own, and gives its answers
under names of its own, ``answer_<output>``. These are the only outputs that it
lists. A page's rule can still be asked by its full address, without the stop.

A program has lists of its own for these stops, ``stated_in_...``. The engine takes people
for them too, and then asks nobody whether they are stated. So a request may fill only the
lists that the program asks for.

The stops need to know who is meant. Each relation of people that an answer
counts has to stand in one list of ``.axiom/composer/facts.yaml``, which says
whether it holds everybody or only some of the people, and which other relations
hold the same people. Some counts have no stop at all, and are refused: in a
relation that the reader's own file doesn't declare, where the engine may find
nobody; of a person's household, unless that person was counted in it; of the
people of somebody else than the answer is about.

The command writes no program and no report into the checkout. ``--dry-run`` or
``--check`` is required. ``--dry-run`` prints the report (slots, fills, unfilled slots,
landed modules that no output reads, refusals) and the difference against the hand-written program
file, with each removed hand-written transformation mapped to the unit the
slot map names for it or to "unfilled". ``--emit PATH`` writes the generated
program file outside the checkout, for a compile check, if nothing in it is refused. The
output is the same bytes for the same inputs.

``--check`` is the regeneration check, the binding control of a generated
program file that lands by reviewed PR (owner decision 2026-12-19). It
passes only when all of these hold, and lists every reason otherwise:

* the committed program file (``programs/<program>/<period>.yaml``, no
  symlink) is exactly the generated bytes, generated by this generator
  version (``GENERATOR_VERSION``) from this slot map;
* every input module (the scope and its import closure) is a RuleSpec
  module indexed under the pool, and a root encoding manifest of the
  current signed schema (``applied-rulespec/v5``, no ``manual_exception``)
  lists its current sha256 with an ed25519 signature that verifies against
  the apply-manifest trust root (``--apply-public-key`` or the signing
  broker's), and the newest signed record of the file is the one that lists it
  (``--base-ref`` adds the records of the base commit). It counts only
  signatures that name an encoder run; earlier manifests (v1 HMAC,
  jurisdiction-local) do not. There is no exception, wherever below the program
  the file stands;
* no input module is a hand-written composition;
* the assembly has no refusal, and the file holds no entry but the stops;
* no slot has two or more producers that its readers could mean (the walk
  leaves such a slot unfilled until the reader's page imports one);
* every name that nothing answers is a listed fact, about the entity and of the
  kind that its readers need, for one period and in one unit.

Each program is built once with the composer and the engine, so the command needs both
(``program_build``). The composed file has to have each rule and each list that the
assembler wrote as it wrote them. In the compiled program only the days of these rules
are compared, that a stop is still the stop, and that the formula of an answer still
names its page's rule and its checks and that of a check its stops. The rest of a
compiled formula rests on the engine's commit, which rulespec-us pins and this command
doesn't check. Each rule of the pages is compared with what the engine has read there: its
days, its names and what it's about (``program_readings``). A page with a form that the
assembler doesn't follow is refused before that (``program_forms``).

``--check-all`` runs ``--check`` for every slot map under ``.axiom/composer/``.
``programs/<program>/<period>.yaml`` has its slot map at
``.axiom/composer/<program>/<period>.slot-map.yaml``, because ``programs/`` holds
program files only. It fails on a slot map in another place and on a generated
program file without its slot map. It names every other file
under ``programs/`` that it does not check. With ``--base-ref``
it also fails when a slot map of the base was removed while its program
file stays. Both refuse a checkout whose ``.axiom/workflow-toolchain.toml``
pins another commit as ``composer_ref`` than the one that runs.

Exit code: 0 no refusal (``--check``: pass), 1 at least one refusal, an open
name included (``--check``: any failure, inputs that do not load included), 2 bad
command line (``--dry-run``: also bad input).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import chain, pairwise
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml

from axiom_encode.constants import (
    RULESPEC_ATOMIC_MODULE_ROOTS,
    RULESPEC_FILE_SUFFIX,
    RULESPEC_TEST_FILE_SUFFIX,
)
from axiom_encode.dated_rule_join import SERIES_PATH, DatedRuleJoinError
from axiom_encode.formula_tokens import formula_identifiers
from axiom_encode.program_facts import (
    EVERYBODY,
    FACTS_FILE,
    Fact,
    StatedList,
    load_facts,
    load_lists,
)
from axiom_encode.program_forms import (
    FORM,
    NOT_FOLLOWED,
    NotRead,
    address,
    is_a_day,
    load_law_file,
    load_strictly,
)
from axiom_encode.program_formula_use import (
    MONEY,
    NUMBER,
    YES_NO,
    Lookup,
    Measure,
    Use,
    formula_names,
    formula_relations,
    formula_uses,
    measure_of,
    misfit,
)
from axiom_encode.program_stops import (
    ANSWER,
    HEADER,
    PERSON,
    Answer,
    People,
    program_entries,
)
from axiom_encode.program_years import (
    HOW_TO_DECLARE,
    Years,
    joined_homes,
    load_years,
)
from axiom_encode.yaml_serialization import safe_dump_yaml

if TYPE_CHECKING:
    from axiom_encode.program_build import Means

SLOT_MAP_SCHEMA = "axiom-encode/program-slot-map/v3"
REPORT_SCHEMA = "axiom-encode/program-assemble-report/v2"
GENERATOR_MARK = "axiom-encode programs assemble"
FEDERAL_JURISDICTION = "us"
#: Version of the generation algorithm and output format. Bump it with any
#: change that can change the generated bytes; ``--check`` refuses a file
#: generated by another version.
GENERATOR_VERSION = 5
GENERATOR_LINE = f"# Generator: programs-assemble/v{GENERATOR_VERSION}"
#: How a request names a page that sets a rule and that it leaves out.
_LEFT_OUT = (
    "with this rule as the slot, the page as the unit and the reason as the note"
)


def _one_home(targets: Sequence[str]) -> str:
    """Why two homes of one name are refused, and what to do about it."""

    for whole in targets:
        for part in targets:
            if part.startswith(f"{whole}/"):
                return f". A program holds one of them: {part} is a part of {whole}"
    return f". A program holds one of them. {HOW_TO_DECLARE}"


_VALUE_KINDS = frozenset({"derived", "derived_relation", "data_relation"})
_RELATION_KINDS = frozenset({"data_relation", "derived_relation"})
_PARAMETER_KIND = "parameter"
#: What every rule on the way to an output has to state.
_DECLARED = ("entity", "dtype", "period")
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_SCALAR_ENTITIES = frozenset({None, "", "Scalar"})

#: Words of the formula language that are not rule names.
_FORMULA_WORDS = frozenset(
    {
        "and",
        "or",
        "not",
        "if",
        "elif",
        "else",
        "in",
        "is",
        "true",
        "false",
        "True",
        "False",
        "None",
        "null",
        "match",
        "case",
        "entity",
        "amend",
        "from",
        "to",
        "period_start",
        "period_end",
    }
)
_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")

_SLOT_MAP_KEYS = frozenset(
    {
        "schema",
        "program",
        "period",
        "until",
        "program_file",
        "outputs",
        "roots",
        "pool",
        "report_unread",
        "acknowledged_incomplete",
        "unfilled",
    }
)
_UNFILLED_KEYS = frozenset({"slot", "unit", "replaces", "note"})


class AssembleError(ValueError):
    """Raised when an input cannot be read or is outside the closed schema."""


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str
    entity: str | None
    dtype: str | None
    period: str | None
    unit: str | None
    reads: tuple[str, ...]
    module: str
    #: The formula of each version, as the file writes it.
    formulas: tuple[str, ...] = ()
    #: The first day of each version ("" when it states none) and its last.
    days: tuple[tuple[str, str | None], ...] = ()
    #: What the formula of each version reads, in the order of ``days``.
    version_reads: tuple[tuple[str, ...], ...] = field(default=(), compare=False)
    #: A relation's two entities, in the order of its file.
    members: tuple[str, str] | None = None
    #: The relation that a derived relation filters, as its file writes it.
    source: str | None = None
    #: The relations whose members the formulas count or add up.
    counts: tuple[str, ...] = ()
    #: What a table is indexed by.
    index: str | None = None
    #: Where the rule begins in its file; 0 for a rule that stands in none.
    line: int = field(default=0, compare=False)
    #: The rule that a ``sets`` replaces, and the one that comes in its place.
    sets: tuple[str, str] | None = None
    #: The record that a ``sets`` names: it leaves that rule to the page.
    record: str = ""
    #: The rule that a ``delegates`` record leaves to somebody else.
    leaves: str | None = None
    #: The rule that a ``restates`` says again, and the parameter that says it.
    restates: tuple[str, str] | None = None

    @property
    def ref(self) -> str:
        return f"{self.module}#{self.name}"

    def version_on(self, day: str) -> int | None:
        """The version that the engine takes on ``day``: the latest one in force."""

        in_force = [
            (start, index)
            for index, (start, end) in enumerate(self.days)
            if start <= day and (end is None or day <= end)
        ]
        return max(in_force)[1] if in_force else None

    def reads_on(self, day: str) -> tuple[str, ...]:
        """What the rule reads on ``day``. The engine drops the days of a filter."""

        if self.kind == "derived_relation":
            return self.reads
        version = self.version_on(day)
        return () if version is None else self.version_reads[version]


@dataclass(frozen=True)
class Module:
    target: str
    path: str
    kind: str | None
    citation: str | None
    imports: tuple[str, ...]
    rules: tuple[Rule, ...]
    signed: bool
    #: The module's ``format`` value (``rulespec/v1`` for a RuleSpec module).
    format: str | None = None
    #: sha256 of the module file's bytes.
    sha256: str = ""
    #: (rule, form) of each form that the assembler doesn't follow.
    other_forms: tuple[tuple[str, str], ...] = ()

    @property
    def provision_backed(self) -> bool:
        return self.kind != "composition" and bool(self.citation)

    def value_rules(self) -> tuple[Rule, ...]:
        return tuple(rule for rule in self.rules if rule.kind in _VALUE_KINDS)


@dataclass(frozen=True)
class Unfilled:
    """A name that nothing fills yet. With the address of a rule as its slot: a page
    that sets this rule, and that the program leaves out for the reason in the note."""

    slot: str
    unit: str
    replaces: tuple[str, ...] = ()
    note: str = ""

    @property
    def leaves_out_a_page(self) -> bool:
        return "#" in self.slot


@dataclass(frozen=True)
class SlotMap:
    path: str
    sha256: str
    program: str
    period: str
    #: The last day that the program answers for.
    until: str
    program_file: str
    outputs: tuple[str, ...]
    roots: tuple[str, ...]
    pool: tuple[str, ...]
    report_unread: tuple[str, ...]
    acknowledged_incomplete: tuple[str, ...]
    unfilled: tuple[Unfilled, ...]


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise AssembleError(f"{where} must be a string or a list of strings")
    return tuple(item.strip() for item in value)


def _places(value: Any, where: str) -> tuple[str, ...]:
    """Files and folders, each in the one form of the docs: ``us-xx:policies/agency``."""

    places = _strings(value, where)
    for place in places:
        if place != (written := address(_normalize_target(place))):
            raise AssembleError(f"{where} has {place!r}: write {written!r}")
    return places


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AssembleError(f"{where} must be a non-empty string")
    return value.strip()


def load_slot_map(path: Path) -> SlotMap:
    raw_bytes = path.read_bytes()
    try:
        raw = load_strictly(raw_bytes) or {}
    except (yaml.YAMLError, ValueError) as exc:  # ValueError: a day like 2027-02-30
        raise AssembleError(f"the slot map cannot be read: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise AssembleError("slot map root must be a mapping")
    if "fills" in raw:
        raise AssembleError(
            "slot map has fills: only an encoded page connects one name with another"
        )
    unknown = sorted(set(raw) - _SLOT_MAP_KEYS)
    if unknown:
        raise AssembleError(f"slot map has unknown keys: {', '.join(unknown)}")
    if raw.get("schema") != SLOT_MAP_SCHEMA:
        raise AssembleError(f"slot map schema must be {SLOT_MAP_SCHEMA!r}")
    unfilled: list[Unfilled] = []
    for index, item in enumerate(raw.get("unfilled") or []):
        where = f"unfilled[{index}]"
        if not isinstance(item, Mapping):
            raise AssembleError(f"{where} must be a mapping")
        extra = sorted(set(item) - _UNFILLED_KEYS)
        if extra:
            raise AssembleError(f"{where} has unknown keys: {', '.join(extra)}")
        slot = _string(item.get("slot"), f"{where}.slot")
        if "#" in slot and ("replaces" in item or "note" not in item):
            raise AssembleError(
                f"{where} names a page that the program leaves out: it needs a slot, a "
                "unit and a note with the reason, and nothing else"
            )
        unfilled.append(
            Unfilled(
                slot=slot,
                unit=_string(item.get("unit"), f"{where}.unit"),
                replaces=_strings(item.get("replaces"), f"{where}.replaces"),
                note=_string(item["note"], f"{where}.note") if "note" in item else "",
            )
        )
    program = _string(raw.get("program"), "program")
    period = _string(raw.get("period"), "period")
    until = _last_day(raw.get("until"), _program_day(period))
    outputs = _strings(raw.get("outputs"), "outputs")
    roots = _strings(raw.get("roots"), "roots")
    if not outputs or not roots:
        raise AssembleError("slot map needs outputs and roots")
    return SlotMap(
        path=str(path),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        program=program,
        period=period,
        until=until,
        program_file=_string(raw.get("program_file"), "program_file"),
        outputs=outputs,
        roots=tuple(_normalize_target(item) for item in roots),
        # What the request names as its roots is in the pool too.
        pool=(*_places(raw.get("pool"), "pool"), *map(_normalize_target, roots)),
        report_unread=_places(raw.get("report_unread"), "report_unread"),
        acknowledged_incomplete=_strings(
            raw.get("acknowledged_incomplete"), "acknowledged_incomplete"
        ),
        unfilled=tuple(unfilled),
    )


def _normalize_target(target: str) -> str:
    target = target.strip()
    module, _, _ = target.partition("#")
    jurisdiction, separator, path = module.partition(":")
    if not separator or not jurisdiction or not path:
        raise AssembleError(f"not a module target: {target!r}")
    return f"{jurisdiction}:{path.strip('/')}"


def formula_reads(text: str) -> set[str]:
    """The names that a formula reads, from its tree.

    A formula that does not parse gives the identifiers of its text; the walk
    refuses the rule that holds it.
    """

    parsed = formula_names(text or "")
    if parsed is not None:
        return {name for name in parsed if name not in _FORMULA_WORDS}
    names = formula_identifiers(text or "")
    called = set(_CALL.findall(text or ""))
    reads: set[str] = set()
    for name in names:
        if "/" in name or name in _FORMULA_WORDS or name in called:
            continue
        reads.add(name)
    return reads


def _version_reads(rule: Mapping[str, Any]) -> tuple[tuple[str, ...], ...]:
    own = {str(rule.get("name") or "")}
    return tuple(
        tuple(sorted(formula_reads(str(version.get("formula") or "")) - own))
        for version in _versions(rule)
    )


def _rule_reads(rule: Mapping[str, Any]) -> tuple[str, ...]:
    if not isinstance(rule.get("versions") or [], list):
        raise AssembleError(f"rule {rule.get('name')!r}: versions must be a list")
    reads = {name for version in _version_reads(rule) for name in version}
    relation = rule.get("derived_relation")
    if isinstance(relation, Mapping):
        source = relation.get("source_relation")
        if isinstance(source, str):
            reads.add(_short(source))
    reads.discard(str(rule.get("name") or ""))
    return tuple(sorted(reads))


def _versions(rule: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    versions = rule.get("versions") or []
    return [version for version in versions if isinstance(version, Mapping)]


def _version_days(rule: Mapping[str, Any]) -> tuple[tuple[str, str | None], ...]:
    found = []
    for version in _versions(rule):
        start = version.get("effective_from", version.get("from"))
        end = version.get("effective_to", version.get("to"))
        # No program loads a file with another one, and nothing is worked out from it.
        start, end = (day if is_a_day(day) else None for day in (start, end))
        found.append(
            ("" if start is None else str(start), None if end is None else str(end))
        )
    return tuple(found)


def _short(relation: str) -> str:
    """A relation's name without the address of its file."""

    return relation.rpartition("#")[2].removeprefix("relation.")


def _source_relation(rule: Mapping[str, Any]) -> str | None:
    body = rule.get("derived_relation")
    source = body.get("source_relation") if isinstance(body, Mapping) else None
    return source.strip() if isinstance(source, str) and source.strip() else None


def _counted_relations(rule: Mapping[str, Any]) -> tuple[str, ...]:
    found = set()
    for version in _versions(rule):
        found |= formula_relations(str(version.get("formula") or ""))
    source = _source_relation(rule)
    return tuple(sorted(found | ({_short(source)} if source else set())))


def _relation_members(rule: Mapping[str, Any]) -> tuple[str, str] | None:
    """The two entities that a relation relates, when its file names them.

    The files name them in either order: ``[Person, Household]`` for a home,
    ``[TaxUnit, Person]`` for a tax return. A derived relation states whom it
    relates first. One with another order, or a relation under another name than
    its rule, has no answer here.
    """

    for key, names in (
        ("data_relation", "arguments"),
        ("derived_relation", "slot_entities"),
    ):
        body = rule.get(key)
        if not isinstance(body, Mapping):
            continue
        pair = body.get(names)
        if (
            body.get("arity") == 2
            and isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(item, str) and item for item in pair)
            and body.get("predicate", rule.get("name")) == rule.get("name")
            and body.get("current_slot", 1) == 1
            and body.get("related_slot", 0) == 0
        ):
            return pair[0], pair[1]
    return None


def _manifest_hashes(root: Path) -> dict[str, set[str]]:
    hashes: dict[str, set[str]] = {}
    base = root / ".axiom" / "encoding-manifests"
    if not base.is_dir():
        return hashes
    for path in sorted(base.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        applied = payload.get("applied_files") if isinstance(payload, Mapping) else None
        for item in applied if isinstance(applied, list) else []:
            if isinstance(item, Mapping):
                file_path, digest = item.get("path"), item.get("sha256")
                if isinstance(file_path, str) and isinstance(digest, str):
                    hashes.setdefault(_manifest_file_path(file_path), set()).add(digest)
    return hashes


def _manifest_file_path(file_path: str) -> str:
    """The checkout path of a file that a root encoding manifest lists.

    Federal manifests of the earlier layout list a file relative to the
    federal content root (``regulations/...``), not to the checkout.
    """

    if file_path.split("/", 1)[0] in RULESPEC_ATOMIC_MODULE_ROOTS:
        return f"{FEDERAL_JURISDICTION}/{file_path}"
    return file_path


def _is_relation(rule: Rule) -> bool:
    return rule.kind in _RELATION_KINDS


def _target_matches(target: str, prefixes: Sequence[str]) -> bool:
    return any(
        target == prefix or target.startswith(prefix + "/") for prefix in prefixes
    )


def index_modules(root: Path, prefixes: Sequence[str]) -> dict[str, Module]:
    """Read every module of the checkout whose target is under one of ``prefixes``."""

    hashes = _manifest_hashes(root)
    modules: dict[str, Module] = {}
    jurisdictions = sorted({prefix.partition(":")[0] for prefix in prefixes})
    for jurisdiction in jurisdictions:
        base = root / jurisdiction
        if not base.is_dir():
            continue
        for module_root in sorted(RULESPEC_ATOMIC_MODULE_ROOTS):
            top = base / module_root
            if not top.is_dir():
                continue
            for path in sorted(top.rglob(f"*{RULESPEC_FILE_SUFFIX}")):
                if path.name.endswith(RULESPEC_TEST_FILE_SUFFIX):
                    continue
                rel = path.relative_to(base).as_posix()[: -len(RULESPEC_FILE_SUFFIX)]
                target = f"{jurisdiction}:{rel}"
                if not _target_matches(target, prefixes):
                    continue
                modules[target] = _read_module(root, path, target, hashes)
    return modules


def _read_module(
    root: Path, path: Path, target: str, hashes: Mapping[str, set[str]]
) -> Module:
    try:
        data_bytes = path.read_bytes()
    except OSError as exc:  # a link to nothing, a folder with the name of a file
        raise AssembleError(f"{path}: cannot be read: {exc.strerror}") from exc
    try:
        data, other_forms = load_law_file(data_bytes, target)
    except NotRead as exc:
        raise AssembleError(f"{path}: {exc}") from exc
    except (AttributeError, LookupError, ValueError, yaml.YAMLError) as exc:
        # PyYAML has no error of its own for a value like ``!!bool maybe``.
        raise AssembleError(f"{path}: not YAML: {exc}") from exc
    data = data or {}
    if not isinstance(data, Mapping):
        raise AssembleError(f"{path}: module root must be a mapping")
    meta = data.get("module") if isinstance(data.get("module"), Mapping) else {}
    verification = meta.get("source_verification")
    citation = None
    if isinstance(verification, Mapping):
        value = verification.get("corpus_citation_path")
        if isinstance(value, str) and value.strip():
            citation = value.strip()
    imports = data.get("imports") or meta.get("imports") or []
    if not isinstance(imports, list) or not all(
        isinstance(item, str) for item in imports
    ):
        raise AssembleError(f"{path}: imports must be a list of strings")
    rel_path = path.relative_to(root).as_posix()
    digest = hashlib.sha256(data_bytes).hexdigest()
    return Module(
        target=target,
        path=rel_path,
        kind=meta.get("kind"),
        citation=citation,
        imports=tuple(_normalize_target(item) for item in imports),
        rules=_module_rules(data, target, str(path), _rule_lines(data_bytes)),
        signed=digest in hashes.get(rel_path, set()),
        format=data.get("format") if isinstance(data.get("format"), str) else None,
        sha256=digest,
        other_forms=other_forms,
    )


_RULE_NAME = re.compile(rb"^ *(?:- +)?name: *[\"']?(\w+)", re.MULTILINE)


def _rule_lines(data_bytes: bytes) -> dict[str, int]:
    """The first line of the file on which each name is given to something."""

    lines: dict[str, int] = {}
    at, line = 0, 1
    for match in _RULE_NAME.finditer(data_bytes):
        line += data_bytes.count(b"\n", at, match.start())
        at = match.start()
        lines.setdefault(match[1].decode(), line)
    return lines


def _sets(rule: Mapping[str, Any]) -> tuple[str, str] | None:
    body = rule.get("source_relation")
    if not isinstance(body, Mapping) or body.get("type") != "sets":
        return None
    return address(body.get("target")), address(body.get("value"))


def _record(rule: Mapping[str, Any]) -> str:
    body = rule.get("source_relation")
    basis = body.get("basis") if isinstance(body, Mapping) else None
    return address(basis.get("delegation")) if isinstance(basis, Mapping) else ""


def _leaves(rule: Mapping[str, Any]) -> str | None:
    body = rule.get("source_relation")
    if not isinstance(body, Mapping) or body.get("type") != "delegates":
        return None
    return address(body.get("target"))


def _restates(rule: Mapping[str, Any]) -> tuple[str, str] | None:
    body = rule.get("source_relation")
    if not isinstance(body, Mapping) or body.get("type") != "restates":
        return None
    return address(body.get("target")), address(body.get("value"))


def _as_text(value: Any) -> str | None:
    return None if value is None else str(value)


def _module_rules(
    data: Mapping[str, Any],
    target: str,
    where: str,
    lines: Mapping[str, int] | None = None,
) -> tuple[Rule, ...]:
    raw_rules = data.get("rules") or []
    if not isinstance(raw_rules, list):
        raise AssembleError(f"{where}: rules must be a list")
    rules: list[Rule] = []
    for raw in raw_rules:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("name"), str):
            continue
        rules.append(
            Rule(
                name=str(raw["name"]),  # Not ``_AsWritten``, which YAML can't write.
                kind=str(raw.get("kind") or "derived"),
                **{key: _as_text(raw.get(key)) for key in _DECLARED + ("unit",)},
                reads=_rule_reads(raw),
                module=target,
                formulas=tuple(
                    str(version["formula"])
                    for version in _versions(raw)
                    if version.get("formula") is not None
                ),
                days=_version_days(raw),
                version_reads=_version_reads(raw),
                members=_relation_members(raw),
                source=_source_relation(raw),
                counts=_counted_relations(raw),
                index=_as_text(raw.get("indexed_by")),
                line=(lines or {}).get(raw["name"], 0),
                sets=_sets(raw),
                record=_record(raw),
                leaves=_leaves(raw),
                restates=_restates(raw),
            )
        )
    return tuple(rules)


# --------------------------------------------------------------------------
# Program files (the hand-written one, for the comparison)
# --------------------------------------------------------------------------


def _transformation_reads(item: Mapping[str, Any]) -> tuple[str, ...]:
    reads: set[str] = set()
    for key in ("terms", "conditions"):
        for value in item.get(key) or []:
            if isinstance(value, str):
                reads |= formula_reads(value)
    for key in (
        "condition",
        "when_true",
        "when_false",
        "relation",
        "predicate",
        "index",
        "table",
        "extension",
        "source_relation",
        "member_relation",
    ):
        value = item.get(key)
        if isinstance(value, str):
            reads |= formula_reads(value)
    if isinstance(item.get("formula"), str):
        reads |= formula_reads(item["formula"])
    reads.discard(str(item.get("name") or ""))
    return tuple(sorted(reads))


def program_scope_targets(program: str, spec: Mapping[str, Any]) -> tuple[str, ...]:
    """The module targets a program file scopes, as the composer reads them."""

    state = program.split("/", 1)[0]
    targets: list[str] = []
    scope = spec.get("scope") or {}
    if isinstance(scope, Mapping):
        for key, paths in scope.items():
            if key in {"jurisdictions", "include", "exclude"}:
                continue
            prefix = {"federal": "us", "state": state}.get(str(key), str(key))
            for path in paths or []:
                if isinstance(path, str):
                    targets.append(
                        _normalize_target(path if ":" in path else f"{prefix}:{path}")
                    )
    return tuple(targets)


def program_transformations(program: str, spec: Mapping[str, Any]) -> tuple[Rule, ...]:
    target = f"program:{program}"
    rules: list[Rule] = []
    for item in spec.get("transformations") or []:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            rules.append(
                Rule(
                    name=item["name"],
                    kind="transformation:" + str(item.get("pattern")),
                    entity=item.get("entity"),
                    dtype=item.get("dtype"),
                    period=item.get("period"),
                    unit=item.get("unit"),
                    reads=_transformation_reads(item),
                    module=target,
                )
            )
    return tuple(rules)


# --------------------------------------------------------------------------
# What a reader needs, and whether a rule is that
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Need:
    """What the readers of one name need its value to be."""

    #: The entities on whose records the name is read.
    entities: frozenset[str] = frozenset()
    periods: frozenset[str] = frozenset()
    #: (reader, what its formula needs), where the formula shows it.
    measures: tuple[tuple[str, Measure], ...] = ()
    #: Why the entity or the use cannot be told, one sentence for each reader.
    unclear: tuple[str, ...] = ()


def _uses_of(name: str, reader: Rule, measure: Lookup) -> list[Use] | None:
    """How ``reader`` uses ``name``; ``None`` when a formula cannot be read."""

    result = (
        Measure(YES_NO)
        if _is_relation(reader)
        else measure_of(reader.dtype, reader.unit)
    )
    found: list[Use] = []
    for formula in reader.formulas:
        uses = formula_uses(formula, result, measure)
        if uses is None:
            return None
        found += [use for use in uses if use.name == name]
    return found


def _measures(rules: Mapping[str, Rule]) -> Lookup:
    def measure(name: str) -> Measure | None:
        rule = rules.get(name)
        return None if rule is None else measure_of(rule.dtype, rule.unit)

    return measure


def _own_entity(reader: Rule) -> str | None:
    """On whose record a rule's formula is worked out."""

    return reader.members[0] if reader.members else reader.entity


def _the_other(pair: tuple[str, str], own: str | None) -> str | None:
    """Of the two that a relation names, the one that ``own`` is not."""

    if own not in pair:
        return None
    return pair[0] if pair[1] == own else pair[1]


def _relation_of(
    reader: Rule, name: str, homes: Mapping[str, Sequence[Rule]]
) -> Rule | None:
    """The relation that the engine gives ``reader`` under ``name``.

    That is the one of the reader's own file. Without one the answer depends on the
    engine. The one that this encoder is tested with looks in an imported file only
    if the counted value is a rule of an imported file, and counts nobody otherwise.
    A newer one always takes the relation of an imported file. So there is none
    here, which is right for both. A derived relation filters the one that its file names with its
    address, or one of its own file.
    """

    wanted = reader.module
    if reader.source is not None and _short(reader.source) == name:
        wanted = (reader.source.partition("#")[0] if "#" in reader.source else "") or (
            reader.module
        )
    return next((home for home in homes.get(name, ()) if home.module == wanted), None)


def _need(
    name: str,
    readers: Sequence[Rule],
    known: Mapping[str, Rule],
    homes: Mapping[str, Sequence[Rule]],
) -> Need:
    entities: set[str | None] = set()
    periods: set[str | None] = set()
    measures: list[tuple[str, Measure]] = []
    unclear: list[str] = []
    lookup = _measures(known)
    for reader in readers:
        own = _own_entity(reader)
        periods.add(reader.period)
        if reader.kind == _PARAMETER_KIND:
            unclear.append(f"{reader.ref} is a parameter, which belongs to nobody")
        uses = _uses_of(name, reader, lookup)
        if uses is None:
            unclear.append(f"the formula of {reader.ref} cannot be read")
        for use in uses or ():
            if use.needs is not None:
                measures.append((reader.ref, use.needs))
            if use.members_of is None:
                entities.add(own)
                continue
            relation = _relation_of(reader, use.members_of, homes)
            pair = relation.members if relation is not None else None
            # The members are the ones that the reader is not about.
            member = _the_other(pair, own) if pair is not None else None
            if member is not None:
                entities.add(member)
            else:
                unclear.append(
                    f"{reader.ref} reads it about the members of {use.members_of}, "
                    "and no file says who they are"
                )
        if not uses:
            entities.add(own)
    return Need(
        entities=frozenset(entities - _SCALAR_ENTITIES),  # type: ignore[arg-type]
        periods=frozenset(periods - {None}),  # type: ignore[arg-type]
        measures=tuple(dict.fromkeys(measures)),
        unclear=tuple(dict.fromkeys(unclear)),
    )


def _of_nobody(rule: Rule) -> bool:
    """A parameter, unless it names an entity: the engine then takes it for a rule about
    that one."""

    return rule.kind == _PARAMETER_KIND and rule.entity in _SCALAR_ENTITIES


def _misfits(rule: Rule, need: Need) -> list[str]:
    """Why ``rule`` is not what its readers need; empty when nothing speaks against it."""

    found: list[str] = []
    if need.entities - {rule.entity} and not _of_nobody(rule):
        found.append(
            f"it is on {rule.entity} and is read on {sorted(need.entities)}: "
            "a read across entities needs an encoded aggregation"
        )
    if need.periods - {rule.period} and rule.kind != _PARAMETER_KIND:
        found.append(
            f"it has period {rule.period} and is read with period "
            f"{sorted(need.periods)}"
        )
    measure = measure_of(rule.dtype, rule.unit)
    for reader, needed in need.measures:
        why = misfit(needed, measure)
        if why:
            found.append(f"in {reader} {why}")
    return found


# --------------------------------------------------------------------------
# The walk
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Loaded:
    """The modules that a program loads, and its declared years as one."""

    #: The import closure, with every later declared year.
    scoped: list[str]
    #: Every indexed module; a joined rule stands in the module of its first year.
    modules: Mapping[str, Module]
    #: Each joined name -> the modules whose files state it.
    homes: Mapping[str, set[str]] = field(default_factory=dict)
    #: The modules of the joined years.
    members: tuple[str, ...] = ()
    #: What was joined, for the report.
    years: tuple[Mapping[str, Any], ...] = ()
    #: Why the declared years cannot be joined.
    trouble: str | None = None
    #: (rule, why) of each ``sets`` that can't be carried out.
    not_set: tuple[tuple[str, str], ...] = ()
    #: Each rule that a page sets, with the page's days.
    set_rules: tuple[Rule, ...] = ()
    #: The same rules by their addresses -> the page's record that sets each of them.
    setters: Mapping[str, Rule] = field(default_factory=dict)
    #: Files that supply the delegation records of accepted replacements.
    delegations: frozenset[str] = frozenset()


def _load(
    targets: Iterable[str], modules: Mapping[str, Module], years: Years
) -> Loaded:
    scoped = _import_closure(targets, modules)
    while more := years.missing(scoped):
        scoped = _import_closure([*scoped, *more], modules)
    try:
        join = years.join(scoped)
    except DatedRuleJoinError as exc:
        return Loaded(scoped, modules, trouble=str(exc))
    if join is None:
        return Loaded(scoped, modules)
    joined = {
        target: replace(
            modules[target],
            rules=_module_rules(
                payload,
                target,
                modules[target].path,
                {rule.name: rule.line for rule in modules[target].rules},
            ),
        )
        for target, payload in join.payloads.items()
        if target in modules
    }
    return Loaded(
        scoped,
        {**modules, **joined},
        homes=joined_homes(
            join, {t: {rule.name for rule in modules[t].rules} for t in joined}
        ),
        members=tuple(sorted(join.payloads)),
        years=join.report,
    )


def _set(
    loaded: Loaded, originals: Mapping[str, Module], pool: Sequence[str]
) -> Loaded:
    """The files with each rule that a page sets, as the engine makes it.

    The rule loses its versions and gets those of the page's rule. So here it reads that
    one, on its days, and all that is asked of a rule on the way is asked of both.
    """

    files = [loaded.modules[one] for one in loaded.scoped if one in loaded.modules]
    rules = {rule.ref: rule for file in files for rule in file.rules}
    setters: dict[str, list[Rule]] = {}
    for rule in rules.values():
        if rule.sets is not None:
            setters.setdefault(rule.sets[0], []).append(rule)
    modules, trouble, done = dict(loaded.modules), [], []
    accepted: dict[str, Rule] = {}
    for target, by in sorted(setters.items()):
        [_, value] = by[0].sets
        old, new = rules.get(target), rules.get(value)
        if len(by) > 1:
            refs = sorted(rule.ref for rule in by)
            why = f"{' and '.join(refs)} set it, and only one can: "
            if len({rule.module for rule in by}) == 1:
                why += "have that page encoded again with one record for this rule"
            else:
                why += "load one of these pages, and name each other one under "
                why += f"unfilled, {_LEFT_OUT}. If the program needs more than one of "
                why += "them, no request can do it: each other one has to be encoded "
                why += "again without its record for this rule"
        elif old is None or new is None or new.module != by[0].module:
            why = f"{by[0].ref} sets it to {value}: the program has to load the first one, "
            why += "and the second one has to stand in the file that sets it"
        elif value in setters:
            # The engine sets one rule after the other, so the order would decide.
            why = f"{by[0].ref} sets it to {value}, which is set itself"
        elif _set_kind(old) != _set_kind(new) or old.kind != "derived":
            why = f"{by[0].ref} sets it to {value}, which is another kind of value"
        elif len({start for start, _ in new.days}) < len(new.days):
            why = f"{by[0].ref} sets it to {value}, and two versions of that begin on "
            why += "one day"
        elif why := _not_left(target, by[0], loaded.scoped, originals, pool):
            why = f"{by[0].ref} sets it, and {why}"
        else:
            reads = (new.name,)
            now = replace(
                old,
                reads=reads,
                counts=(),
                formulas=reads * len(new.days),
                days=_until_the_next(new.days),
                version_reads=(reads,) * len(new.days),
            )
            home = modules[old.module]
            changed = tuple(now if rule is old else rule for rule in home.rules)
            modules[old.module] = replace(home, rules=changed)
            done.append(now)
            accepted[target] = by[0]
            continue
        trouble.append((target, why))
    return replace(
        loaded,
        modules=modules,
        not_set=tuple(trouble),
        set_rules=tuple(done),
        setters=accepted,
        delegations=frozenset(
            page.record.partition("#")[0] for page in accepted.values()
        ),
    )


def _not_left(
    place: str,
    page: Rule,
    scoped: Collection[str],
    originals: Mapping[str, Module],
    pool: Sequence[str],
) -> str | None:
    """Look up the cited record before the join drops a later year's copy."""

    file, _, name = page.record.partition("#")
    if page.record and not _target_matches(file, pool):
        return f"rests on {page.record}, and {file} isn't in the request's pool"
    if page.record and file not in originals:
        return f"rests on {page.record}, and {file} wasn't read"
    rules = originals[file].rules if page.record else ()
    found = next((rule for rule in rules if rule.name == name), None)
    if not page.record:
        why = "names no source_relation.basis.delegation"
    elif found is None:
        why = f"rests on {page.record}, which no file that was read has"
    elif found.leaves is None:
        why = f"rests on {page.record}, which isn't a source_relation of the type "
        why += "delegates"
    elif found.leaves != place:
        why = f"rests on {page.record}, which is about {found.leaves}"
    elif file.partition(":")[0] != place.partition(":")[0]:
        why = f"rests on {page.record}, and only a file of {place.partition(':')[0]} "
        why += "can leave this rule to a page"
    elif file == page.module:
        why = f"rests on {page.record}, which stands on that page itself"
    elif file not in scoped:
        return (
            f"rests on {page.record}, and the program doesn't load {file}: load it too"
        )
    else:
        return None
    law = place.partition("#")[0]
    given = [
        rule.ref
        for target in sorted(originals, key=lambda target: (target != law, target))
        if target.partition(":")[0] == law.partition(":")[0]
        and target != page.module
        and _target_matches(target, pool)
        for rule in originals[target].rules
        if rule.leaves == place
    ]
    if not given:
        return (
            f"{why}. {law} has no delegates record for {place}: have that file encoded "
            "with one first, and then the page so that its "
            "source_relation.basis.delegation is this record"
        )
    return (
        f"{why}: have the page encoded so that its source_relation.basis.delegation is "
        f"{given[0]}, the delegates record of the law for {place}"
    )


def _years_without(
    loaded: Loaded,
    modules: Mapping[str, Module],
    years: Years,
    days: tuple[str, str],
) -> Iterator[Refusal]:
    """A record in the file of one year is about this year only. So each declared year
    that the program covers has to have one: in the page's file the record that sets the
    rule, and in the law's file the one that leaves it to a page."""

    def covered(file: str) -> Iterator[tuple[str, list[Rule]]]:
        for item in years.series:
            if any(file in period.modules for period in item.periods):
                for period in item.periods:
                    if str(period.start) <= days[1] and days[0] <= str(period.end):
                        files = (modules.get(target) for target in period.modules)
                        yield (
                            period.label,
                            [rule for one in files if one for rule in one.rules],
                        )

    for place, page in sorted(loaded.setters.items()):
        file, copies = page.record.partition("#")[0], years.copies(place)
        for label, rules in covered(page.module):
            if not any(rule.sets and rule.sets[0] in copies for rule in rules):
                yield Refusal(
                    place,
                    "set",
                    f"{page.ref} sets it, and the page's files for {label} have no "
                    "sets record for it: have them encoded with one first. If the page "
                    "doesn't set it on these days, the program has to answer for other "
                    "days only",
                )
        for label, rules in covered(file):
            if not any(rule.leaves in copies for rule in rules):
                yield Refusal(
                    place,
                    "set",
                    f"{page.ref} sets it and rests on {page.record}, and the law's "
                    f"files for {label} have no delegates record for it: have "
                    "them encoded with one first. If the law of these days has none, "
                    "the program has to answer for other days only",
                )


def _first_gap(rule: Rule, days: tuple[str, str]) -> str | None:
    """The first of the program's days on which a rule has no version."""

    day: str | None = days[0]
    while day is not None and day <= days[1]:
        version = rule.version_on(day)
        if version is None:
            return day
        day = _day_after(rule.days[version][1])
    return None


def _until_the_next(
    days: Sequence[tuple[str, str | None]],
) -> tuple[tuple[str, str | None], ...]:
    """The days of a rule's versions, each at most until the next one begins.

    For the engine, an older version without a last day comes back when a later one ends.
    An amount that a page has replaced isn't its amount for the time after.
    """

    found = []
    for start, end in days:
        if later := [other for other, _ in days if other > start]:
            last = (date.fromisoformat(min(later)) - timedelta(days=1)).isoformat()
            end = last if end is None else min(end, last)
        found.append((start, end))
    return tuple(found)


def _set_kind(rule: Rule) -> tuple[str | None, ...]:
    return rule.kind, rule.entity, rule.dtype, rule.unit, rule.period


@dataclass
class Walk:
    scoped: list[str]
    reached: dict[str, Rule]
    parameters: set[str]
    slots: dict[str, set[str]]
    by_name: dict[str, str]
    conflicts: dict[str, list[str]]
    ambiguous: dict[str, list[str]]
    entity_mismatch: dict[str, list[str]] = field(default_factory=dict)
    read_on_entities: dict[str, list[str]] = field(default_factory=dict)
    #: Rules of the slot's name that are something else, each with why.
    mismatch: dict[str, list[str]] = field(default_factory=dict)
    #: Rules that fit, but that only the name ties to the readers.
    name_alone: dict[str, list[str]] = field(default_factory=dict)
    #: The files that may have the rule, if one of them has a form that isn't followed.
    untold: dict[str, list[str]] = field(default_factory=dict)
    #: The scoped parameters and relations by name.
    parameter_rules: dict[str, Rule] = field(default_factory=dict)
    relations: dict[str, tuple[Rule, ...]] = field(default_factory=dict)
    #: Every rule on the way to an output, by the name that it reads.
    readers: dict[str, tuple[Rule, ...]] = field(default_factory=dict)
    #: What the program loads, with the rules of joined years as one.
    loaded: Loaded = field(default_factory=lambda: Loaded([], {}))

    def known(self) -> dict[str, Rule]:
        """The rule that each bound name reads: a parameter goes first, as in the engine."""

        return {**self.reached, **self.parameter_rules}


def _tie(
    reader: Rule,
    rule: Rule,
    modules: Mapping[str, Module],
    brought: dict[str, set[str]],
) -> str | None:
    """What ties a reader to a rule of another file, apart from the name.

    ``import``: the reader's own imports bring the rule's file, so the reader
    was encoded and tested with it. ``page``: both files rest on one page. A
    composition states no page of its own: the one it names is a convention
    that many share, and it ties nothing.
    """

    if reader.module == rule.module:
        return "file"
    if reader.module not in modules or rule.module not in modules:
        return None
    if reader.module not in brought:
        brought[reader.module] = set(_import_closure([reader.module], modules))
    if rule.module in brought[reader.module]:
        return "import"
    ends = modules[reader.module], modules[rule.module]
    if all(end.provision_backed for end in ends) and (
        ends[0].citation == ends[1].citation
    ):
        return "page"
    return None


def _import_closure(targets: Iterable[str], modules: Mapping[str, Module]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    stack = list(reversed(list(targets)))
    while stack:
        target = stack.pop()
        if target in seen:
            continue
        seen.add(target)
        ordered.append(target)
        module = modules.get(target)
        if module is not None:
            stack.extend(reversed(module.imports))
    return ordered


def walk(
    outputs: Sequence[str],
    start: Sequence[str],
    modules: Mapping[str, Module],
    extra_rules: Sequence[Rule] = (),
    *,
    discover: bool,
    pool: Sequence[str] = (),
    years: Years | None = None,
) -> Walk:
    """Walk the output closure; with ``discover`` fill unbound names by name.

    Names bind as the engine binds them: a name resolves to the one rule of
    that name in a scoped module (or an extra rule, the program's own). With
    ``discover``, a name that no scoped rule defines is filled by the one pool
    module that defines it as its readers need it (entity, month, unit) and
    that rests on the same page as every reader; the walk then starts again
    until the scope is stable. A rule that only the name ties to its readers is
    never brought in: it is reported (``name_alone``). A program that loads one
    year of a declared series loads the later ones too, joined as in the build.

    With ``discover`` the walk also follows what a parameter reads, and the
    relation of the reader's own file where several files have one of that name.
    Without it (a program file written by hand) it stops at a parameter and
    takes the first file's relation.
    """

    years = years or Years()
    files = modules
    brought: dict[str, set[str]] = {}

    def load(targets: Sequence[str]) -> Loaded:
        loaded = _load(targets, files, years)
        return _set(loaded, files, pool) if discover else loaded

    loaded = load(start)
    by_name: dict[str, str] = {}
    pool_index: dict[str, list[Rule]] = {}
    # A file that nobody can follow stays in doubt, also if a later one has the name.
    untold: dict[str, list[str]] = {}
    refused: dict[str, list[str]] = {}
    if discover:
        for target in sorted(files):
            if _target_matches(target, pool):
                for rule in files[target].rules if files[target].other_forms else ():
                    refused.setdefault(rule.name, []).append(target)
                for rule in files[target].value_rules():
                    pool_index.setdefault(rule.name, []).append(rule)
    while True:
        scoped, modules = loaded.scoped, loaded.modules
        producers: dict[str, list[Rule]] = {}
        parameters: set[str] = set()
        parameter_rules: dict[str, Rule] = {}
        for target in scoped:
            module = modules.get(target)
            if module is None:
                continue
            for rule in module.rules:
                if rule.kind == _PARAMETER_KIND:
                    parameters.add(rule.name)
                    parameter_rules.setdefault(rule.name, rule)
                elif rule.kind in _VALUE_KINDS:
                    producers.setdefault(rule.name, []).append(rule)
        for rule in extra_rules:
            producers.setdefault(rule.name, []).append(rule)
        relations = {
            name: tuple(sorted(found, key=lambda r: r.module))
            for name, rules in producers.items()
            if (found := [rule for rule in rules if _is_relation(rule)])
        }
        reached: dict[str, Rule] = {}
        slots: dict[str, set[str]] = {}
        conflicts: dict[str, list[str]] = {}
        ambiguous: dict[str, list[str]] = {}
        entity_mismatch: dict[str, list[str]] = {}
        read_on_entities: dict[str, list[str]] = {}
        mismatch: dict[str, list[str]] = {}
        name_alone: dict[str, list[str]] = {}
        added: list[str] = []
        queue = sorted(set(outputs))
        consumers: dict[str, set[Rule]] = {name: set() for name in queue}
        followed: set[Rule] = set()

        def follow(rule: Rule) -> None:
            if rule in followed:
                return
            followed.add(rule)
            for read in rule.reads:
                consumers.setdefault(read, set()).add(rule)
                home = _relation_of(rule, read, relations) if discover else None
                if home is not None:
                    follow(home)
                if read not in reached:
                    queue.append(read)

        while queue:
            queue.sort()
            name = queue.pop(0)
            if name in reached or name in slots:
                continue
            if name in parameters:
                if discover:
                    follow(parameter_rules[name])
                continue
            candidates = producers.get(name, [])
            if len(candidates) > 1 and all(_is_relation(r) for r in candidates):
                # The engine addresses a relation by its qualified name.
                candidates = sorted(candidates, key=lambda r: r.module)[:1]
            if len(candidates) > 1:
                conflicts[name] = sorted(r.module for r in candidates)
                continue
            if candidates:
                reached[name] = candidates[0]
                if not discover or not _is_relation(candidates[0]):
                    follow(candidates[0])
                continue
            slots[name] = set()
        # Readers found later in the pass count too: decide with the final set.
        readers_of = {
            name: tuple(sorted(rules, key=lambda r: r.ref))
            for name, rules in consumers.items()
        }
        for name in slots:
            slots[name] = {rule.name for rule in readers_of.get(name, ())}
        for name in sorted(slots) if discover else ():
            readers = readers_of.get(name, ())
            need = _need(name, readers, {**reached, **parameter_rules}, relations)
            named = [r for r in pool_index.get(name, []) if r.module not in scoped]
            if len(need.entities) > 1:
                # Read on two entities: never filled by name.
                read_on_entities[name] = sorted(need.entities)
                continue
            fitting: list[Rule] = []
            for rule in named:
                why = _misfits(rule, need)
                if need.entities - {rule.entity}:
                    # Same name, another entity: a direct read across entities is
                    # a defect (program-entity-reads), never a fill.
                    entity_mismatch.setdefault(name, []).append(
                        f"{rule.module} ({rule.entity})"
                    )
                elif why:
                    mismatch.setdefault(name, []).append(f"{rule.module}: {why[0]}")
                else:
                    fitting.append(rule)
            tied = [
                rule
                for rule in fitting
                if readers
                and not need.unclear
                and all(_tie(reader, rule, files, brought) for reader in readers)
            ]
            if odd := set(refused.get(name, ())) - set(scoped):
                untold[name] = sorted({*odd, *(r.module for r in fitting)})
            elif len(fitting) > 1 and not years.one_rule(r.module for r in fitting):
                ambiguous[name] = sorted(r.module for r in fitting)
            elif tied:
                added.append(tied[0].module)
            elif fitting:
                name_alone[name] = sorted(r.module for r in fitting)
        added = sorted(set(added) - set(scoped))
        if not added:
            return Walk(
                scoped=scoped,
                reached=reached,
                parameters=parameters,
                slots=slots,
                by_name=by_name,
                conflicts=conflicts,
                ambiguous=ambiguous,
                entity_mismatch=entity_mismatch,
                read_on_entities=read_on_entities,
                mismatch=mismatch,
                name_alone=name_alone,
                untold=untold,
                parameter_rules=parameter_rules,
                relations=relations,
                readers=readers_of,
                loaded=loaded,
            )
        loaded = load([*scoped, *added])
        for target in sorted(set(loaded.scoped) - set(scoped)):
            module = loaded.modules.get(target)
            for rule in module.value_rules() if module else ():
                if rule.name in slots and rule.name not in by_name:
                    by_name[rule.name] = target


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Refusal:
    slot: str
    op: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"slot": self.slot, "op": self.op, "reason": self.reason}


#: The refusal of a program that couldn't be built. Nothing is written then.
NOT_BUILT = "build"


@dataclass
class Assembly:
    spec: dict[str, Any]
    text: bytes
    report: dict[str, Any]
    refusals: list[Refusal] = field(default_factory=list)


def _rule_kind(rule: Rule, modules: Mapping[str, Module]) -> str:
    if rule.module.startswith("program:"):
        return "wiring" if rule.kind.startswith("transformation:") else "program"
    module = modules.get(rule.module)
    if module is None:
        return "unknown"
    if module.kind == "composition":
        return "hand-written composition"
    return "provision" if module.citation else "no provision home"


def reach_summary(result: Walk, modules: Mapping[str, Module]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    rules = [r for r in result.reached.values() if not _is_relation(r)]
    for rule in rules:
        kind = _rule_kind(rule, modules)
        counts[kind] = counts.get(kind, 0) + 1
    reached_modules = sorted(
        {rule.module for rule in result.reached.values() if rule.module in modules}
    )
    return {
        "reachable_rules": len(rules),
        "by_kind": dict(sorted(counts.items())),
        "modules_read": reached_modules,
        "unsigned_modules_read": [
            target for target in reached_modules if not modules[target].signed
        ],
        "input_slots": len(result.slots),
    }


def _render(
    slot_map: SlotMap, spec: Mapping[str, Any], answers: Sequence[Answer]
) -> bytes:
    days = f"from {_program_day(slot_map.period)} to {slot_map.until}"
    what = {"Month": "a whole month", "Year": "the year"}
    asks = [f"#   {ANSWER}{one.name}: {what[one.period]} {days}\n" for one in answers]
    header = (
        f"# GENERATED by `{GENERATOR_MARK}` from slot map schema v3.\n"
        f"{GENERATOR_LINE}\n"
        f"# Slot map sha256: {slot_map.sha256}\n"
        "# Do not edit by hand: change the slot map or the landed modules and\n"
        "# generate again. Legal content is refused here; it comes from encoded units.\n"
        + (HEADER if asks else "# REFUSED: only a preview. The command says why.\n")
        + "".join(asks)
    )
    body = safe_dump_yaml(
        dict(spec),
        sort_keys=False,
        default_flow_style=False,
        width=4096,
        allow_unicode=False,
    )
    return (header + body).encode("utf-8")


def _scope_mapping(program: str, targets: Iterable[str]) -> dict[str, list[str]]:
    state = program.split("/", 1)[0]
    scope: dict[str, list[str]] = {}
    for target in sorted(set(targets)):
        jurisdiction, _, path = target.partition(":")
        # A federal program has no state: its own files are federal.
        key = {state: "state", "us": "federal"}.get(jurisdiction, jurisdiction)
        scope.setdefault(key, []).append(path)
    ordered = {key: scope[key] for key in ("federal", "state") if key in scope}
    ordered.update(
        {key: value for key, value in sorted(scope.items()) if key not in ordered}
    )
    return ordered


def _own_folders(program: str) -> tuple[str, ...]:
    """The folders whose files a program may load: its State's and its country's."""

    parts = program.split("/", 1)[0].split("-")
    return tuple("-".join(parts[:end]) for end in range(len(parts), 0, -1))


_TWICE = "is a name that two entries of the script's own would get"


def _duplicate_names(
    scope_targets: Sequence[str],
    modules: Mapping[str, Module],
    kept: Iterable[str],
) -> list[Refusal]:
    """The engine rejects a name that two rules define anywhere in the program."""

    owners: dict[str, set[str]] = {}
    values: set[str] = set()
    for target in _import_closure(scope_targets, modules):
        module = modules.get(target)
        for rule in module.rules if module else ():
            if _is_relation(rule):
                continue
            owners.setdefault(rule.name, set()).add(target)
            if rule.kind != "source_relation":
                values.add(rule.name)
    taken = set(kept) & {
        name
        for target in _import_closure(scope_targets, modules)
        if target in modules
        for rule in modules[target].rules
        for name in (rule.name, *rule.reads)
    }
    return [
        Refusal(name, "scope", "is a name that the script keeps for its own stops")
        for name in sorted(taken)
    ] + [
        Refusal(
            name,
            "scope",
            "defined by more than one module in the program: "
            + ", ".join(sorted(targets))
            + ("" if name in values else ". Each record needs a name of its own")
            + _one_home(sorted(targets)),
        )
        for name, targets in sorted(owners.items())
        if len(targets) > 1
    ]


def _outside(
    targets: Sequence[str], modules: Mapping[str, Module], pool: Sequence[str]
) -> list[str]:
    """What these files import and the request's pool doesn't have. Not everything that
    was read is in it: a declared year isn't."""

    imports = {item for target in targets for item in modules[target].imports}
    return sorted(
        item
        for item in imports
        if item not in modules or not _target_matches(item, pool)
    )


def _request_refusals(
    slot_map: SlotMap, modules: Mapping[str, Module]
) -> Iterator[Refusal]:
    """Each entry of the request that names no file of the repository."""

    named = (("pool", slot_map.pool), ("report_unread", slot_map.report_unread))
    for key, places in named:
        for place in sorted(set(places)):
            if not any(_target_matches(target, [place]) for target in modules):
                why = f"{key} names it, and no file that the assembler reads is there"
                yield Refusal(place, "request", why)


def _file_refusals(
    targets: Sequence[str],
    modules: Mapping[str, Module],
    pool: Sequence[str],
    program: str,
) -> list[Refusal]:
    """Why no program, or not this one, loads one of these files."""

    why = (
        "a file imports it, and it isn't in the request's pool, so no program loads it"
    )
    refusals = [
        Refusal(target, FORM, why) for target in _outside(targets, modules, pool)
    ]
    own = _own_folders(program)
    refusals.extend(
        Refusal(
            target,
            "scope",
            f"is a file of {target.partition(':')[0]}, and a program of {own[0]} loads "
            f"only files of {' and '.join(own)}",
        )
        for target in targets
        if target.partition(":")[0] not in own
    )
    refusals.extend(
        Refusal(
            target,
            "scope",
            "is a composition written by hand: a program rests on encoded pages only",
        )
        for target in targets
        if modules[target].kind == "composition"
    )
    refusals.extend(
        Refusal(f"{target}#{rule}" if rule else target, FORM, f"{form}: {NOT_FOLLOWED}")
        for target in targets
        for rule, form in modules[target].other_forms
    )
    return refusals


def _set_refusals(loaded: Loaded, days: tuple[str, str]) -> list[Refusal]:
    """Why the declared years aren't one rule, or a page's rule doesn't count."""

    why = f"the declared years are not one rule: {loaded.trouble}"
    found = [Refusal(str(SERIES_PATH), "years", why)] if loaded.trouble else []
    found += [Refusal(rule, "set", why) for rule, why in loaded.not_set]
    return found + [
        Refusal(
            rule.ref,
            "set",
            f"{loaded.setters[rule.ref].sets[1]} sets it and has no amount on {gap}",
        )
        for rule in loaded.set_rules
        if (gap := _first_gap(rule, days)) is not None
    ]


def _program_day(period: str) -> str:
    """The first day of a program's period, which is a year, a month or a day."""

    day = period + {4: "-01-01", 7: "-01"}.get(len(period), "")
    if not _DAY.fullmatch(day):
        raise AssembleError(f"period {period!r} is no year, month or day")
    return day


def _month_ends(first: str) -> list[str]:
    """The last day of each of the twelve months that begin with ``first``."""

    year, month, day = map(int, first.split("-"))
    if not 1 <= year < 9999:
        raise AssembleError(f"a program is for a year from 1 to 9998, not for {year}")
    if day != 1 or not 1 <= month <= 12:
        raise AssembleError(f"a program begins on the first of a month, not on {first}")
    after = (date(year + n // 12, n % 12 + 1, 1) for n in range(month, month + 12))
    return [(day - timedelta(days=1)).isoformat() for day in after]


def _last_day(value: Any, first: str) -> str:
    """The last day of a program that begins on ``first``: twelve whole months at most."""

    # YAML reads a day without quotes as a date.
    until = str(value) if type(value) is date else _string(value, "until")
    if until not in _month_ends(first):
        raise AssembleError(
            f"until {until!r} is not the last day of one of the twelve months from "
            f"{first} on"
        )
    return until


def _last_start(period: str | None, days: tuple[str, str]) -> str | None:
    """The last day on which an answer's period can begin; ``None``: it has no answer.

    The engine looks at the first day of a period only. An answer that stays in force
    until the program's last day would also be given for a year that goes on after it.
    """

    if period == "Month":
        return f"{days[1][:7]}-01"
    return days[0] if period == "Year" and _month_ends(days[0])[-1] == days[1] else None


def _not_in_force(rule: Rule, day: str) -> str | None:
    """Why a rule has no version on ``day``; ``None`` when it has one."""

    if rule.version_on(day) is not None:
        return None
    if not rule.days:
        return None if rule.kind == "data_relation" else "states no version"
    ordered = sorted(rule.days, key=lambda days: days[0])
    first, last = ordered[0], ordered[-1]
    if day < first[0]:
        return f"begins on {first[0]}"
    if last[1] is not None and last[1] < day:
        return f"ended on {last[1]}"
    return "has a gap between its versions on that day"


@dataclass(frozen=True)
class Way:
    """What the outputs rest on, for each day anew.

    A rule reads on a day what its version of that day reads. So a rule that only
    next year's formula reads is no part of this year's answer.
    """

    known: Mapping[str, Rule]
    homes: Mapping[str, Sequence[Rule]]

    def _read(self, reader: Rule, names: Iterable[str]) -> Iterable[Rule]:
        for name in names:
            rule = self.known.get(name)
            if rule is not None and _is_relation(rule):
                rule = _relation_of(reader, name, self.homes) or rule
            if rule is not None:
                yield rule

    def on(self, outputs: Iterable[Rule], day: str | None) -> dict[Rule, Rule | None]:
        """Each rule on the way on ``day``, or on any day, with one of its readers."""

        found: dict[Rule, Rule | None] = dict.fromkeys(outputs)
        queue = list(found)
        while queue:
            reader = queue.pop()
            names = reader.reads if day is None else reader.reads_on(day)
            for rule in self._read(reader, names):
                if rule not in found:
                    found[rule] = reader
                    queue.append(rule)
        return found


def _day_after(day: str | None) -> str | None:
    if day is None:
        return None
    try:
        return (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    except (OverflowError, ValueError):
        return None


def _way(result: Walk) -> Way:
    return Way(result.known(), result.relations)


def _dated_rules(
    outputs: Sequence[Rule], result: Walk, days: tuple[str, str]
) -> tuple[dict[Rule, list[str]], dict[str, list[tuple[str, str]]]]:
    """Date refusals and the intervals on which the outputs rest on each rule.

    On the program's first day every rule on the way needs a version. On the first
    day of a version that begins later in the program, what that one reads must have
    begun. What has ended by then needs its next edition, and the engine stops for
    whoever needs it.
    """

    way, day = _way(result), days[0]
    found: dict[Rule, list[str]] = {}
    initial = way.on(outputs, day)
    for rule in initial:
        if gone := _not_in_force(rule, day):
            found[rule] = [f"{gone}, and the program begins on {day}"]
    everything = way.on(outputs, None)
    for rule in everything:
        ends = [end for _, end in rule.days if end is not None]
        if rule.kind == "derived_relation" and ends:
            found.setdefault(rule, []).append(
                f"is a filter with a last day, {max(ends)}, and the engine goes on "
                "counting after it: the rule that counts has to name the last day"
            )
    later = {
        turn
        for rule in everything
        for start, end in rule.days
        for turn in (start, _day_after(end))
        if turn is not None and day < turn <= days[1]
    }
    # Between version boundaries the same rules are read, including parameters.
    intervals: dict[str, list[tuple[str, str]]] = {}
    for start, turn in pairwise([day, *sorted(later), None]):
        last = days[1]
        if turn is not None:
            last = (date.fromisoformat(turn) - timedelta(days=1)).isoformat()
        readers = initial if start == day else way.on(outputs, start)
        for rule, reader in readers.items():
            intervals.setdefault(rule.ref, []).append((start, last))
            if start == day or rule in found or not rule.days or reader is None:
                continue
            first = min(first for first, _ in rule.days)
            if first > start:
                found[rule] = [
                    f"begins on {first}, and {reader.ref} needs it on {start}"
                ]
    return found, intervals


def _rule_refusals(result: Walk, dated: Mapping[Rule, list[str]]) -> list[Refusal]:
    """What a rule on the way to an output has to state, and when it applies."""

    refusals = []
    rules = {rule for readers in result.readers.values() for rule in readers}
    rules |= {result.known()[name] for name in result.readers if name in result.known()}
    rules |= set(dated)
    for rule in sorted(rules, key=lambda r: r.ref):
        why = []
        if rule.kind == "derived":
            why += [f"states no {key}" for key in _DECLARED if not getattr(rule, key)]
            if measure_of(rule.dtype, rule.unit) == Measure(MONEY):
                why.append("states no unit")
        if any(formula_names(formula) is None for formula in rule.formulas):
            why.append("has a formula that cannot be read")
        why += dated.get(rule, ())
        if rule.kind == _PARAMETER_KIND:
            others = [read for read in rule.reads if read in result.reached]
            why += [
                f"is a parameter, which belongs to nobody, and reads {read}"
                for read in others
            ]
        if why:
            refusals.append(
                Refusal(rule.name, "rule", f"{rule.ref} {'; it '.join(why)}")
            )
    return refusals


def _output_refusals(slot_map: SlotMap, result: Walk) -> list[Refusal]:
    """An output is a rule of a page. The engine answers nothing else."""

    refusals = []
    days = _program_day(slot_map.period), slot_map.until
    for name in slot_map.outputs:
        rule = result.reached.get(name)
        if name in result.conflicts:
            continue
        if name in _FORMULA_WORDS:
            why = "is a word of the formula language, and the assembler takes no such name"
            refusals.append(Refusal(name, "output", why))
            continue
        if rule is not None and rule.kind == "derived":
            if rule.period and _last_start(rule.period, days) is None:
                why = (
                    "an answer is for a Month, or for a Year if the program has twelve"
                )
                refusals.append(
                    Refusal(name, "output", f"is for a {rule.period}: {why}")
                )
            continue
        what = "a relation" if rule is not None else "a parameter"
        if name in result.slots:
            what = "worked out by none of the program's pages"
        refusals.append(Refusal(name, "output", f"is {what}, so nothing can answer it"))
    return refusals


#: Whom a program may answer for, and whom its lists may name.
_UNITS = frozenset(
    {
        PERSON,
        "AssistanceUnit",
        "Family",
        "Household",
        "SnapUnit",
        "TanfUnit",
        "TaxUnit",
    }
)
_NO_THINGS = f": a program is only about {', '.join(sorted(_UNITS))}"
_ONE_KIND = (
    ": a filter can take the one for the other, and the program can't ask for both"
)


def _thing_refusals(
    asked: Iterable[Rule], result: Walk, loaded: Iterable[Module]
) -> list[Refusal]:
    """What the program has to do with things that are neither people nor their units.

    The engine takes a list that nobody gave for an empty one. And it works out a rule
    about a payment on the record of the household whose rule reads it. So two things are
    refused: a list with such a thing among the indexed declarations of the loaded files,
    in the forms that the assembler follows, and a rule about one that the walk from the
    outputs finds. An unused scalar adds no refusal of its own.
    """

    found = []
    for rule in (rule for module in loaded for rule in module.rules):
        if not _is_relation(rule):
            continue
        if rule.members is None:
            why = (
                "is a list, and its file doesn't say which two it relates in a form "
                "that can be read here"
            )
        elif things := sorted(set(rule.members) - _UNITS):
            why = f"is a list with {' and '.join(things)}"
        elif len(set(rule.members)) == 1:
            why = f"relates two of one kind ({rule.members[0]})"
            found.append(Refusal(rule.name, "list", f"{rule.ref} {why}{_ONE_KIND}"))
            continue
        else:
            continue
        found.append(Refusal(rule.name, "list", f"{rule.ref} {why}{_NO_THINGS}"))
    for rule in sorted(_way(result).on(asked, None), key=lambda rule: rule.ref):
        if rule.entity is not None and rule.entity not in _UNITS:
            why = f"is about {rule.entity}, and an output rests on it"
            found.append(Refusal(rule.name, "rule", f"{rule.ref} {why}{_NO_THINGS}"))
    return found


def _base_relation(
    relation: Rule, homes: Mapping[str, Sequence[Rule]]
) -> tuple[Rule | None, str]:
    """The relation that somebody states below ``relation``, or why there is none."""

    seen = {relation}
    while relation.source is not None:
        below = _relation_of(relation, _short(relation.source), homes)
        if below is None or below in seen:
            return None, f"{relation.ref} filters a relation that no loaded file has"
        if below.members != relation.members:
            return None, f"{relation.ref} and {below.ref} don't relate the same two"
        seen.add(below)
        relation = below
    if relation.members is None:
        return None, f"no file says whom {relation.ref} relates"
    return relation, ""


def _count_misfit(
    reader: Rule, base: Rule, output: Rule, through: Rule | None
) -> str | None:
    """Why the program has no stop for what ``reader`` counts in ``base``."""

    own = _own_entity(reader)
    assert base.members is not None
    member = _the_other(base.members, own)
    pair = f"{base.members[0]} and {base.members[1]}"
    if member is None:
        return f"{reader.ref} is about {own}, and {base.ref} relates {pair}"
    if member != PERSON:
        # Somebody who is counted in this relation has at least that household. A list
        # of anything but people and their units is refused as a whole.
        if member not in _UNITS or through == base:
            return None
        way_out = (
            f"ask about the {member} instead, with a rule that counts the {own} in "
            f"{base.ref}"
            if own == PERSON
            else f"if {member} means a person, the page has to call it {PERSON}"
        )
        return (
            f"{reader.ref} asks for the {member} of a {own}, the engine finds none if "
            f"nobody states one, and the program has no stop for that: {way_out}"
        )
    if own != output.entity:
        return (
            f"{reader.ref} counts the people of a {own}, and {output.ref} is about a "
            f"{output.entity}, so the program has no place for its stop: ask for "
            f"{reader.name} in a program about a {own}, or let the page count in a "
            f"relation of the {output.entity}"
        )
    if base.members[0] != PERSON:
        return (
            f"{base.ref} names {pair} in this order, which axiom-compose can't hand on "
            "to the engine, so the program can't count its people"
        )
    return None


def _people_counted(
    output: Rule, result: Walk
) -> tuple[set[Rule], list[tuple[str, str]]]:
    """The relations of people that somebody has to fill for ``output``.

    Also (relation, why) for each count on the way that the program cannot stop.
    """

    known, homes = result.known(), result.relations
    people: set[Rule] = set()
    against: list[tuple[str, str]] = []
    # Each rule with the relation through which its person was counted, if any.
    queue: list[tuple[Rule, Rule | None]] = [(output, None)]
    seen: set[tuple[Rule, Rule | None]] = set()
    while queue:
        reader, through = queue.pop(0)
        if (reader, through) in seen:
            continue
        seen.add((reader, through))
        bases: set[Rule] = set()
        for name in reader.reads:
            if name not in homes:
                continue
            home = _relation_of(reader, name, homes)
            if home is None:
                files = " and ".join(item.module for item in homes[name])
                why = (
                    f"{reader.ref} (line {reader.line}) counts it, it stands in "
                    f"{files}, and its own file doesn't declare it. An engine may find "
                    f"nobody then: declare it in {reader.module}, or count there and "
                    "import the result"
                )
                against.append((name, why))
                continue
            base, why = _base_relation(home, homes)
            if base is None:
                against.append((name, why))
                continue
            bases.add(base)
            queue.append((home, base))
            if reader.source is not None and _short(reader.source) == name:
                continue  # what a filter filters is counted by its reader
            if stopless := _count_misfit(reader, base, output, through):
                against.append((name, stopless))
            elif _the_other(base.members or ("", ""), _own_entity(reader)) == PERSON:
                people.add(base)
        inside = next(iter(bases)) if len(bases) == 1 else None
        for name in reader.reads:
            rule = known.get(name) if name not in homes else None
            if rule is None:
                continue
            same = _own_entity(rule) in (None, _own_entity(reader))
            queue.append((rule, through if same else inside))
    return people, list(dict.fromkeys(against))


def _address(relation: Rule) -> str:
    return f"{relation.module}#relation.{relation.name}"


def _filters_of_one_name(loaded: Iterable[Module]) -> list[Refusal]:
    """Relations of one name, if one of them filters another list. The engine may count
    the one for the other. Two plain ones are filled from one list."""

    by_name: dict[str, list[Rule]] = {}
    for file in loaded:
        for rule in filter(_is_relation, file.rules):
            by_name.setdefault(rule.name, []).append(rule)
    why = "have one name, and one of them is a filter: it needs a name of its own"
    return [
        Refusal(name, "scope", f"{' and '.join(map(_address, homes))} {why}")
        for name, homes in sorted(by_name.items())
        if len(homes) > 1 and any(rule.kind == "derived_relation" for rule in homes)
    ]


def _filled(
    counted: Iterable[Rule], lists: Mapping[str, StatedList]
) -> tuple[dict[Rule, People], list[Refusal]]:
    """The list that fills each relation of people, and each one without a right list."""

    label = "/".join(FACTS_FILE)
    refusals: list[Refusal] = []
    stated: dict[Rule, StatedList] = {}
    by_name: dict[str, StatedList] = {}
    everybody: dict[str, StatedList] = {}
    for relation in sorted(set(counted), key=lambda rule: rule.ref):
        ref, entry = _address(relation), lists.get(_address(relation))
        if entry is None:
            why = f"no list in {label} fills {ref}, so nobody would be asked for it"
        elif entry.nobody and formula_reads(entry.nobody) != {entry.nobody}:
            why = (
                f"the list {entry.name} in {label} names {entry.nobody} as the fact that "
                "nobody is on it, and in a formula that is no name"
            )
        elif (entry.of, entry.about) != relation.members:
            pair = " and ".join(relation.members or ())
            why = (
                f"{ref} relates {pair}, and the list {entry.name} in {label} is of "
                f"{entry.of} about {entry.about}"
            )
        elif (other := by_name.setdefault(relation.name, entry)) != entry:
            why = (
                f"two files have a relation of this name, and {label} fills them from "
                f"two lists, {other.name} and {entry.name}: the same people have to be "
                "stated in both, or one page needs another name"
            )
        elif (
            entry.holds == EVERYBODY
            and (other := everybody.setdefault(entry.about, entry)) != entry
        ):
            why = (
                f"{other.name} and {entry.name} in {label} both hold everybody of a "
                f"{entry.about}: that is one list"
            )
        else:
            stated[relation] = entry
            continue
        refusals.append(Refusal(relation.name, "people", why))
    return {
        relation: People(
            name=entry.name,
            holder=entry.about,
            relations=tuple(_address(item) for item in stated if stated[item] == entry),
            nobody=entry.nobody,
        )
        for relation, entry in stated.items()
    }, refusals


def _answers(
    outputs: Iterable[Rule],
    result: Walk,
    lists: Mapping[str, StatedList],
    days: tuple[str, str],
) -> tuple[list[Answer], list[Refusal]]:
    """The program's answers with their stops, and each one that has none."""

    refusals: list[Refusal] = []
    counted: dict[Rule, set[Rule]] = {}
    for rule in outputs:
        counted[rule], against = _people_counted(rule, result)
        refusals += [Refusal(relation, "people", why) for relation, why in against]
    # A list is one for the whole program: an answer that rests on one of its
    # relations stops also when another one holds other people.
    filled, without = _filled({item for way in counted.values() for item in way}, lists)
    refusals += without
    answers = []
    for rule, relations in counted.items():
        people = {filled[relation] for relation in relations if relation in filled}
        measure = measure_of(rule.dtype, rule.unit)
        kind = measure.kind if measure else ""
        if kind == YES_NO:
            kind = "yes" if str(rule.dtype).lower() == "judgment" else "truth"
        elif kind in (MONEY, NUMBER):
            kind = "number"
        elif relations:
            why = f"counts people, and the program has no stop for a {rule.dtype}"
            refusals.append(Refusal(rule.name, "output", why))
        answers.append(
            Answer(
                name=rule.name,
                ref=rule.ref,
                entity=str(rule.entity),
                dtype=str(rule.dtype),
                period=str(rule.period),
                unit=rule.unit,
                kind=kind,
                people=tuple(sorted(people, key=lambda item: item.name)),
                start=days[0],
                end=_last_start(rule.period, days) or days[0],
                until=days[1],
            )
        )
    return answers, list(dict.fromkeys(refusals))


def _name_bindings(modules: Mapping[str, Module], result: Walk) -> list[Refusal]:
    """Reads that the engine would bind across files by the name alone.

    The engine puts all loaded files into one program and binds a name to the
    one rule that has it, wherever that stands. A read counts only when the
    reader's imports bring that file or both rest on one page. That goes for
    every rule of every loaded file, also for one that no output reads. Where an
    output reads the rule, it also has to be what the reader needs, whatever
    ties them. Inside one file, only whom the rule is about is asked.

    ``modules`` holds the files as they are. A rule of joined years has a home in
    each year's file, and a reader has to be tied to one of them.
    """

    refusals: list[Refusal] = []
    brought: dict[str, set[str]] = {}
    loaded = [
        rule
        for target in sorted(result.scoped)
        if target in modules
        for rule in modules[target].rules
    ]
    # A rule of joined years has a home in each year's file.
    homes: dict[str, list[Rule]] = {}
    for rule in loaded:
        if not _is_relation(rule):
            homes.setdefault(rule.name, []).append(rule)
    joined = {
        rule.name: rule
        for target in result.loaded.members
        for rule in result.loaded.modules[target].rules
        if target in result.loaded.modules
    }
    known = {**{rule.name: rule for rule in loaded}, **joined, **result.known()}
    on_the_way = {rule for readers in result.readers.values() for rule in readers}
    for reader in loaded:
        one = joined.get(reader.name) if reader.name in result.loaded.homes else None
        read = reader in on_the_way or (
            one in on_the_way
            and reader.module in result.loaded.homes.get(reader.name, ())
        )
        for name in reader.reads:
            rule = known.get(name)
            found = homes.get(name, [])
            if rule is not None and _is_relation(rule):
                rule = _relation_of(reader, name, result.relations)
                found = [rule] if rule is not None else []
            if rule is None or rule.module not in modules:
                continue
            if any(own.name == name for own in modules[reader.module].rules):
                if read and (why := _of_somebody_else(reader, rule, known, result)):
                    refusals.append(Refusal(name, "name", why))
                continue
            if not any(_tie(reader, home, modules, brought) for home in found):
                reason = (
                    f"{reader.ref} would get {rule.ref} only because the names are "
                    "equal: its imports do not bring that file and the pages differ"
                )
            else:
                if _is_relation(rule) or not read:
                    continue
                misfits = _misfits(rule, _need(name, [reader], known, result.relations))
                if not misfits:
                    continue
                reason = (
                    f"{reader.ref} reads {rule.ref}, which is not what it needs: "
                    f"{misfits[0]}"
                )
            refusals.append(Refusal(name, "name", reason))
    return refusals


def _of_somebody_else(
    reader: Rule, rule: Rule, known: Mapping[str, Rule], result: Walk
) -> str | None:
    """Why a rule of the reader's own file is about somebody else than its reader. The
    engine would work it out on the reader's record."""

    if _is_relation(rule) or _of_nobody(rule):
        return None
    need = _need(rule.name, [reader], known, result.relations)
    if not need.entities - {rule.entity}:
        return None
    return (
        f"{reader.ref} reads {rule.ref} on {' and '.join(sorted(need.entities))}, and "
        f"it's about {rule.entity or 'nobody'}: a read across entities needs an encoded "
        "aggregation"
    )


def _near(name: str, result: Walk) -> str:
    """The pool's rules of an open name, and why each one doesn't answer it."""

    near = [
        *(f"{module} has the name alone" for module in result.name_alone.get(name, [])),
        *result.mismatch.get(name, []),
        *(
            f"{module} is about somebody else"
            for module in result.entity_mismatch.get(name, [])
        ),
    ]
    return f" ({'; '.join(near)})" if near else ""


def _inputs_of(name: str, loaded: Iterable[Module]) -> dict[str, Rule]:
    """The first rule of each loaded file that reads ``name``, by the input's address."""

    return {
        f"{module.target}#input.{name}": rule
        for module in loaded
        for rule in reversed(module.rules)
        if name in rule.reads
    }


def _only_a_filters(name: str, loaded: Iterable[Module]) -> str | None:
    """Why nobody can answer a fact that no rule reads, but only a filter. The engine
    does take an answer for what a loaded table is indexed by."""

    rules = [rule for module in loaded for rule in module.rules]
    readers = [rule for rule in rules if name in rule.reads]
    if not readers or not all(map(_is_relation, readers)):
        return None
    if any(rule.index == name for rule in rules):
        return None
    return (
        f"only the filter {readers[0].ref} reads it, and the engine for published "
        "programs takes no answer for that: the filter has to name a rule, which reads "
        "the fact"
    )


def _not_filled(fact: Fact, inputs: Mapping[str, Rule]) -> str | None:
    """Why the checkout doesn't say that all ``inputs`` of this name are the fact."""

    if fact.fills is None and len(inputs) < 2:
        return None
    missing = [ref for ref in inputs if ref not in (fact.fills or ())]
    if not missing:
        return None
    where = {ref: f"{rule.ref} (line {rule.line})" for ref, rule in inputs.items()}
    label = "/".join(FACTS_FILE)
    if fact.fills is None:
        return (
            f"{' and '.join(where.values())} read an input of this name, the engine "
            f"gives them one value, and {label} doesn't say that they mean the same. "
            f"If they do, write under the fact: fills: [{', '.join(inputs)}]. If not, "
            "one page needs another name"
        )
    others = " and ".join(where[ref] for ref in inputs if ref not in missing)
    beside = f", beside {others}" if others else ""
    return (
        f"{' and '.join(where[ref] for ref in missing)} reads an input of this name "
        f"that the fact in {label} doesn't fill{beside}. If it means the same, add "
        f"under fills: {', '.join(missing)}. If not, its page needs another name"
    )


def _left_out(
    slot_map: SlotMap,
    asked: Collection[str],
    elsewhere: Mapping[str, Sequence[tuple[str, str]]],
) -> Iterator[Refusal]:
    """Each fact that a page outside the pool works out: a program asks for no result.

    Federal pages count, and those of the program's own State. The request may leave
    such a result open on purpose: ``unfilled`` names it, the page and the reason.
    """

    own = _own_folders(slot_map.program)
    on_purpose = {(item.slot, item.unit) for item in slot_map.unfilled if item.note}
    for name in sorted(asked):
        for page, does in elsewhere.get(name, ()):
            if does == WORKS_IT_OUT and page.partition(":")[0] in own:
                if (name, page) not in on_purpose:
                    why = f"it is asked as a fact, and {page} works it out: take that "
                    why += "page into the pool, or name the fact under unfilled, with "
                    why += "that page as its unit and a note on why it stays open"
                    yield Refusal(name, "open", why)


def _open_names(
    outputs: Sequence[str],
    result: Walk,
    facts: Mapping[str, Fact],
    loaded: Sequence[Module],
    modules: Mapping[str, Module],
    refused: Collection[str],
) -> list[Refusal]:
    """Each name that nothing answers, unless a listed fact stands for it. ``refused``
    are the rules that a page sets and that are refused for that."""

    refusals = []
    for name in sorted({*result.slots, *result.untold}):
        readers = result.readers.get(name, ())
        if name in outputs and not readers:
            continue  # said about the output
        asked = ", ".join(reader.ref for reader in readers)
        counted = [reader.ref for reader in readers if name in reader.counts]
        if name in result.untold:
            files = result.untold[name]
            odd = next(one for one in files if modules[one].other_forms)
            _, form = modules[odd].other_forms[0]
            why = (
                f"{' and '.join(files)} may work it out, and nobody can tell, because "
                f"{odd} has {form}, which the assembler doesn't follow"
            )
        elif name in result.ambiguous:
            why = (
                f"{' and '.join(result.ambiguous[name])} both work it out; the "
                "reader's page has to import the one that it means"
            )
        elif counted:
            why = (
                f"{counted[0]} counts its members, and no loaded file says who they are"
            )
        elif name not in facts:
            why = _left_open(readers, loaded, refused) or (
                f"it is not on the list of facts{_near(name, result)}"
            )
        elif name in result.name_alone:
            why = (
                f"it is on the list of facts, and {result.name_alone[name][0]} works it "
                "out; the reader's page has to import that, or the fact needs a name "
                "of its own"
            )
        else:
            need = _need(name, readers, result.known(), result.relations)
            why = (
                _fact_misfit(facts[name], need)
                or _only_a_filters(name, loaded)
                or _not_filled(facts[name], _inputs_of(name, loaded))
            )
        if why is not None:
            rule = result.known().get(name)
            answers = "nothing" if rule is None else f"not only {rule.ref}"
            why = f"read by {asked}, and {answers} answers it: {why}"
            refusals.append(Refusal(name, "open", why))
    return refusals


def _left_open(
    readers: Sequence[Rule], loaded: Sequence[Module], refused: Collection[str]
) -> str | None:
    """What to say about a name that only rules read which the law leaves to a page."""

    left = {rule.leaves for file in loaded for rule in file.rules}
    places = {reader.ref for reader in readers}
    if not places <= left | refused:
        return None
    if places <= refused:
        names = " and ".join(sorted(places))
        return f"a page has to set {names}, and the refusal of that says what to do"
    return (
        f"the law leaves {' and '.join(sorted(places - refused))} to a page that sets "
        "it, and no file of the pool does. A question on the list of facts can answer "
        "instead"
    )


def _forgotten(
    slot_map: SlotMap,
    intervals: Mapping[str, Sequence[tuple[str, str]]],
    loaded: Loaded,
    modules: Mapping[str, Module],
    around: Around,
    years: Years,
) -> Iterator[Refusal]:
    """The pages that set a rule while it's read, and that the program doesn't load.

    A page counts by its record. Whether it would pass the other checks is asked when
    it's loaded.
    """

    for target, why in around.unread:
        why = f"it can't be read, so it may set a rule that the program reads: {why}"
        yield Refusal(target, "set", why)
    own = _own_folders(slot_map.program)
    inside = {name: modules[name] for name in modules if name.partition(":")[0] in own}
    pages: dict[str, set[str]] = {}
    for target, module in {**around.pages, **inside}.items():
        if target in loaded.scoped:
            continue
        for rule in module.rules:
            if rule.sets is None:
                continue
            place, value = rule.sets
            amounts = [one for one in module.rules if one.ref == value and one.days]
            for read in years.copies(place) & intervals.keys():
                if not amounts or any(
                    start <= last and (end is None or first <= end)
                    for amount in amounts
                    for start, end in _until_the_next(amount.days)
                    for first, last in intervals[read]
                ):
                    pages.setdefault(read, set()).add(target)
    # A loaded page either took effect or has a refusal of its own.
    done = {*loaded.setters, *(place for place, _ in loaded.not_set)}
    named = {(item.slot, item.unit) for item in slot_map.unfilled}
    for item in slot_map.unfilled:
        if not item.leaves_out_a_page:
            continue
        if item.unit in loaded.scoped:
            why = f"unfilled names {item.unit} for it, and the program loads that page"
            yield Refusal(item.slot, "set", why)
        elif item.unit not in pages.get(item.slot, ()):
            why = f"unfilled names {item.unit} for it, and that is no page of "
            why += (
                f"{' or '.join(own)} that sets this rule on a day on which an output "
            )
            why += "depends on it, and that the program leaves out"
            yield Refusal(item.slot, "set", why)
        elif item.slot in done:
            pages[item.slot].discard(item.unit)
    for place, targets in sorted(pages.items()):
        if not targets:
            continue
        sets = f"{' and '.join(sorted(targets))} set{'s' * (len(targets) == 1)} it"
        each = "it" if len(targets) == 1 else "each of them"
        if place in done:
            why = f"{sets} too, and the program loads another page for it: name {each} "
            why += f"under unfilled, {_LEFT_OUT}, if that other page is the right one"
        elif len(targets) == 1:
            why = f"{sets}, and the program doesn't load that page: load it"
        else:
            why = f"{sets}, and the program loads none of them: load one, and name "
            why += f"each other one under unfilled, {_LEFT_OUT}"
        if any((place, one) in named for one in targets):
            why += ". A reason isn't enough while no other page is loaded for this rule"
        if outside := sorted(one for one in targets if not _in_a_root(one)):
            roots = ", ".join(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
            why += f". A program loads files of the folders {roots} only, and so not "
            why += " and ".join(outside)
        yield Refusal(place, "set", why)


def _in_a_root(target: str) -> bool:
    inside = target.partition(":")[2]
    return inside.split("/", 1)[0] in RULESPEC_ATOMIC_MODULE_ROOTS


_PLAIN = re.compile(r"-?(\d+(\.\d*)?|\.\d+)", re.ASCII)


def _number(rule: Rule, day: str) -> Decimal | None:
    """The plain number that a rule is on ``day``."""

    version = rule.version_on(day)
    if version is None or len(rule.formulas) != len(rule.days):
        return None
    formula = rule.formulas[version].strip()
    return Decimal(formula) if _PLAIN.fullmatch(formula) else None


def _restated(
    loaded: Sequence[Module], around: Around, years: Years, days: tuple[str, str]
) -> Iterator[str]:
    """What to say about a rule that a loaded file says again."""

    rules = {rule.ref: rule for file in loaded for rule in file.rules}
    for page in rules.values():
        if page.restates is None:
            continue
        target, value = page.restates
        again = rules.get(value)
        law = next(
            (rules[one] for one in sorted(years.copies(target) & set(rules))), None
        )
        if law is None:
            if not around.has(target):
                yield f"{page.ref} restates {target}, which stands nowhere"
            continue
        if again is None:
            continue
        turns = {start for rule in (again, law) for start, _ in rule.days}
        for day in sorted({days[0], *(t for t in turns if days[0] < t <= days[1])}):
            here, there = _number(again, day), _number(law, day)
            if here is not None and there is not None and here != there:
                yield (
                    f"{again.ref} is {here} on {day} and restates {law.ref}, which is "
                    f"{there}"
                )
                break


_FACT_MEASURES = {"yes or no": YES_NO, "amount": MONEY, "place": "text"}


def _fact_misfit(fact: Fact, need: Need) -> str | None:
    """Why a listed fact does not answer this read, in one sentence."""

    if need.unclear:
        return f"nobody can tell whether the listed fact is meant: {need.unclear[0]}"
    if need.entities - {fact.about}:
        return (
            f"the listed fact is about a {fact.about}, and the name is read on "
            f"{sorted(need.entities)}"
        )
    if len(need.periods) > 1:
        return (
            "a listed fact has one period, and the name is read for "
            f"{' and for '.join(sorted(need.periods))}"
        )
    units = {
        str(measure)
        for _, measure in need.measures
        if measure.unit is not None or measure.kind == MONEY
    }
    if len(units) > 1:
        return (
            "a listed fact has one unit, and the name is read as "
            f"{' and as '.join(sorted(units))}"
        )
    kind = _FACT_MEASURES.get(fact.kind, fact.kind)
    for reader, measure in need.measures:
        if measure.kind != kind:
            return (
                f"the listed fact is of the kind {fact.kind}, and the formula of "
                f"{reader} needs {measure}"
            )
    return None


def assemble(
    slot_map: SlotMap,
    modules: Mapping[str, Module],
    facts: Mapping[str, Fact] | None = None,
    lists: Mapping[str, StatedList] | None = None,
    elsewhere: Mapping[str, Sequence[tuple[str, str]]] | None = None,
    around: Around | None = None,
    years: Years | None = None,
) -> Assembly:
    for root in slot_map.roots:
        if root not in modules:
            raise AssembleError(f"root {root} is not a landed module under the pool")

    around, years = around or Around(), years or Years()
    final = walk(
        slot_map.outputs,
        slot_map.roots,
        modules,
        discover=True,
        pool=slot_map.pool,
        years=years,
    )
    days = _program_day(slot_map.period), slot_map.until
    refusals = [*_request_refusals(slot_map, modules)]
    refusals.extend(_set_refusals(final.loaded, days))
    refusals.extend(_years_without(final.loaded, modules, years, days))
    for name, targets in sorted(final.conflicts.items()):
        refusals.append(
            Refusal(
                name,
                "scope",
                "defined by more than one scoped module: "
                + ", ".join(targets)
                + _one_home(targets),
            )
        )

    on_the_way = {rule for readers in final.readers.values() for rule in readers}
    on_the_way |= {rule for rule in final.reached.values() if not _is_relation(rule)}
    for reader in list(on_the_way):
        homes = (_relation_of(reader, name, final.relations) for name in reader.reads)
        on_the_way |= {home for home in homes if home is not None}
    read_modules = sorted({rule.module for rule in on_the_way} & set(modules))
    # Nothing imports a later year, so the program names its modules.
    scope = set(read_modules) | set(slot_map.roots) | set(final.loaded.members)
    # Discovery can lose the read that brought a delegation in when a page
    # replaces the original formula. Keep the record even then.
    if final.loaded.delegations:
        scope.update(
            final.loaded.delegations.difference(_import_closure(scope, modules))
        )
    scope_targets = sorted(scope)
    refusals.extend(_output_refusals(slot_map, final))
    # An output that is no rule of a page is refused above.
    asked = [
        rule
        for name in slot_map.outputs
        if (rule := final.reached.get(name)) is not None and rule.kind == "derived"
    ]
    dated, intervals = _dated_rules(asked, final, days)
    refusals.extend(_rule_refusals(final, dated))
    answers, without = _answers(asked, final, lists or {}, days)
    refusals.extend(without)
    entries = program_entries(answers)
    stated = sorted(
        {people for item in answers for people in item.people}, key=lambda p: p.name
    )
    nobody = {people.nobody for people in stated if people.nobody is not None}
    kept = [*(entry["name"] for entry in entries), *sorted(nobody)]
    refusals.extend(
        Refusal(name, "scope", f"{_TWICE}: a list needs another name")
        for name in sorted({name for name in kept if kept.count(name) > 1})
    )
    refusals.extend(
        item
        for item in _duplicate_names(scope_targets, final.loaded.modules, kept)
        if item.slot not in final.conflicts
    )
    every = sorted(_import_closure(scope_targets, modules))
    closure = [target for target in every if target in modules]
    refusals.extend(_file_refusals(closure, modules, slot_map.pool, slot_map.program))
    refusals.extend(_name_bindings(modules, final))
    facts = facts or {}
    refusals.extend(_left_out(slot_map, final.slots.keys() & facts, elsewhere or {}))
    # Joined years are read as the one rule that the engine gets.
    loaded = [final.loaded.modules[target] for target in closure]
    refusals.extend(_filters_of_one_name(loaded))
    refusals.extend(_thing_refusals(asked, final, loaded))
    refusals.extend(
        _forgotten(slot_map, intervals, final.loaded, modules, around, years)
    )
    refused = {item.slot for item in refusals if item.op == "set"}
    refusals.extend(
        _open_names(slot_map.outputs, final, facts, loaded, modules, refused)
    )
    spec: dict[str, Any] = {
        "program": slot_map.program,
        "period": slot_map.period,
        "outputs": [f"{ANSWER}{name}" for name in slot_map.outputs],
    }
    if slot_map.acknowledged_incomplete:
        spec["acknowledged_incomplete"] = [
            f"{ANSWER}{name}" if name in slot_map.outputs else name
            for name in slot_map.acknowledged_incomplete
        ]
    spec["scope"] = _scope_mapping(slot_map.program, scope_targets)
    spec["transformations"] = entries
    # Without answers, the file says that it's only a preview.
    text = _render(slot_map, spec, [] if refusals else answers)

    declared_unfilled = {item.slot: item for item in slot_map.unfilled}
    refused = {item.slot: item.reason for item in refusals if item.op == "open"}
    unfilled = []
    for name in sorted(final.slots):
        readers = sorted(final.slots[name])
        entry: dict[str, Any] = {"slot": name, "read_by": readers}
        if name in refused:
            entry["unanswered"] = refused[name]
        if name in declared_unfilled:
            entry["unit"] = declared_unfilled[name].unit
        if name in final.ambiguous:
            entry["ambiguous_producers"] = final.ambiguous[name]
        if name in final.entity_mismatch:
            entry["same_name_other_entity"] = final.entity_mismatch[name]
        if name in final.read_on_entities:
            entry["read_on_entities"] = final.read_on_entities[name]
        if name in final.mismatch:
            entry["same_name_other_value"] = final.mismatch[name]
        if name in final.name_alone:
            entry["same_name_alone"] = final.name_alone[name]
        unfilled.append(entry)

    unread = []
    for target in sorted(modules):
        if not _target_matches(target, slot_map.report_unread):
            continue
        if target in read_modules:
            continue
        module = modules[target]
        rules = module.value_rules()
        names = {rule.name for rule in rules}
        reached_names = sorted(names & set(final.reached))
        unread.append(
            {
                "module": target,
                "in_scope": target in scope_targets,
                "signed": module.signed,
                "citation": module.citation,
                "rules": len(rules),
                "entities": sorted({str(rule.entity) for rule in rules}),
                "shadowed_names": reached_names,
            }
        )

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "program": slot_map.program,
        "slot_map_sha256": slot_map.sha256,
        "program_sha256": hashlib.sha256(text).hexdigest(),
        "outputs": list(slot_map.outputs),
        "scope": scope_targets,
        "fills": {"by_name": dict(sorted(final.by_name.items()))},
        "years": [dict(entry) for entry in final.loaded.years],
        "refusals": [item.to_dict() for item in refusals],
        # What the request leaves out or open, in its own words.
        "request": {
            "unfilled": [
                {"slot": item.slot, "unit": item.unit, "note": item.note}
                for item in slot_map.unfilled
            ],
            "acknowledged_incomplete": list(slot_map.acknowledged_incomplete),
        },
        # Each list of people that an answer counts: the relations that have to be
        # filled from it, and the fact that says that nobody is on it.
        "lists": [
            {"name": item.name, "about": item.holder, "fills": list(item.relations)}
            | ({"nobody": item.nobody} if item.nobody is not None else {})
            for item in stated
        ],
        # Each fact that is asked: the inputs of the program that it fills.
        "facts": {
            name: sorted(_inputs_of(name, loaded))
            for name in sorted(final.slots)
            if name in facts
        },
        "notes": [
            f"{name} is asked as a fact; the pool has the name too{near}"
            for name in sorted(final.slots)
            if name not in refused and (near := _near(name, final))
        ]
        + [
            f"{name} is asked as a fact, and outside the slot map's pool "
            f"{' and '.join(f'{page} {does}' for page, does in found)}"
            for name in sorted(final.slots)
            if (found := (elsewhere or {}).get(name))
        ]
        + [
            f"{rule.ref} is set by {final.loaded.setters[rule.ref].sets[1]}, whose own "
            "days are asked here, and not the days of a number that it reads"
            for rule in final.loaded.set_rules
        ]
        + [*_restated(loaded, around, years, days)]
        + [
            f"the years of {series} are declared until {last}; later months need the "
            "next year"
            for series, last in years.declared_until(final.loaded.scoped)
        ],
        # It answers from the first to the last of these days.
        "from": days[0],
        "until": days[1],
        "unfilled_slots": unfilled,
        "unread_landed_modules": unread,
        "reach": reach_summary(final, modules),
        # Each is refused above.
        "imports_outside_pool": _outside(closure, modules, slot_map.pool),
    }
    return Assembly(spec=spec, text=text, report=report, refusals=refusals)


# --------------------------------------------------------------------------
# Regeneration check (`--check`): the binding control of a generated file
# --------------------------------------------------------------------------

#: Highest number of diff lines a failed check prints.
CHECK_DIFF_LINES = 60
RULESPEC_FORMAT = "rulespec/v1"
PROGRAMS_ROOT = "programs"
#: The only manifests that count as signing an input module: the canonical
#: signed apply manifests at the checkout's root manifest directory. Every
#: change to one of them is verified by ``axiom-encode guard-generated`` in
#: the same pull request; ``--check`` verifies each signature again. Earlier
#: manifests (v1 HMAC, ``manual_exception``, jurisdiction-local directories)
#: do not count: the encoder classes them as untrusted.
SIGNED_MANIFEST_DIR = (".axiom", "encoding-manifests")


@dataclass
class SigningEvidence:
    """The manifests that sign each (file, sha256), and why others do not."""

    #: (path, sha256) -> manifests whose verified signature lists it.
    signed: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    #: (path, sha256) -> manifests that list it but do not count, with why.
    weak: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def _apply_verifier(public_key: str | None) -> Any:
    """The apply-manifest trust root: ``--apply-public-key`` or the broker's."""

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if public_key is not None:
        try:
            raw = base64.b64decode(public_key, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise AssembleError("--apply-public-key must be canonical base64") from exc
        if len(raw) != 32 or base64.b64encode(raw).decode("ascii") != public_key:
            raise AssembleError("--apply-public-key must encode exactly 32 bytes")
        return Ed25519PublicKey.from_public_bytes(raw)
    from axiom_encode import cli

    return cli._applied_encoding_manifest_verifier()


def _names_an_encoder_run(payload: Mapping[str, Any]) -> bool:
    """Whether a signed record says which encoder run wrote the file.

    A run signs its own output, and a reviewed promotion names the run that it
    promotes. Every other record signs bytes without one.
    """

    from axiom_encode import cli

    kind = cli._applied_manifest_owner_kind(payload)
    if kind == cli._OWNER_REVIEWED_PROMOTION:
        return bool(payload.get("run_id"))
    return kind == cli._OWNER_MODEL_RUN


def _claims(payload: Any, wanted: Iterable[str]) -> dict[str, set[str]]:
    """The wanted files that a manifest lists, each with its sha256."""

    applied = payload.get("applied_files") if isinstance(payload, dict) else None
    found: dict[str, set[str]] = {}
    for item in applied if isinstance(applied, list) else ():
        if not isinstance(item, Mapping):
            continue
        path, digest = item.get("path"), item.get("sha256")
        if isinstance(path, str) and isinstance(digest, str):
            path = _manifest_file_path(path)
            if path in wanted:
                found.setdefault(path, set()).add(digest)
    return found


def _signature_issue(payload: Mapping[str, Any], verifier: Any) -> str | None:
    """Why a manifest is no verified signature of the current schema."""

    from axiom_encode import cli

    signature = payload.get("signature")
    if payload.get("schema_version") != cli.APPLIED_ENCODING_MANIFEST_SCHEMA:
        return f"schema {payload.get('schema_version')!r}"
    if "manual_exception" in payload:
        return "manual_exception"
    if (
        not isinstance(signature, dict)
        or signature.get("algorithm") != cli.APPLIED_ENCODING_SIGNATURE_ALGORITHM
    ):
        return "no ed25519 signature"
    if not verifier:
        return "signature not verified (no trust root)"
    return cli._applied_encoding_manifest_signature_issue(payload, verifier) or None


def _signed_at(payload: Mapping[str, Any]) -> datetime | None:
    try:
        at = datetime.fromisoformat(str(payload.get("generated_at")))
    except ValueError:
        return None
    return at if at.tzinfo is not None else at.replace(tzinfo=UTC)


def signing_evidence(
    root: Path,
    wanted: Mapping[str, str],
    verifier: Any,
    base: Sequence[tuple[str, Any]] = (),
) -> SigningEvidence:
    """Decide, for each wanted file and its current sha256, which manifests sign it.

    A manifest counts only when it is a root manifest of the current signed
    schema with an ed25519 signature that verifies against ``verifier``, has no
    ``manual_exception``, names an encoder run, and is the newest signed record
    of the file, also among the records of the base commit (``base``). A manifest
    that does not parse fails the check: the evidence cannot be decided.
    """

    evidence = SigningEvidence()
    if not verifier:
        evidence.failures.append(
            "no apply-manifest trust root: run under the signing supervisor or "
            "pass --apply-public-key; no input module counts as signed"
        )
    records: list[tuple[str, Any]] = []
    folder = root.joinpath(*SIGNED_MANIFEST_DIR)
    for path in sorted(folder.rglob("*.json")) if folder.is_dir() else ():
        label = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.is_file():
            evidence.failures.append(f"manifest {label} is not a regular file")
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            evidence.failures.append(f"manifest {label} does not parse: {exc}")
            continue
        applied = payload.get("applied_files") if isinstance(payload, dict) else None
        if not isinstance(applied, list):
            evidence.failures.append(
                f"manifest {label} is not an apply manifest (no applied_files list)"
            )
            continue
        records.append((label, payload))

    newest: dict[str, tuple[datetime, set[str], str]] = {}
    found = []
    for here, (label, payload) in [
        *((True, record) for record in records),
        *((False, record) for record in base),
    ]:
        claims = _claims(payload, wanted)
        if not claims:
            continue
        reason = _signature_issue(payload, verifier)
        at = _signed_at(payload)
        if reason is None and at is None:
            reason = "it states no time"
        for path, digests in claims.items():
            if reason is None and at is not None:
                if path not in newest or newest[path][0] < at:
                    newest[path] = (at, digests, label)
            if here and wanted[path] in digests:
                found.append((path, label, payload, reason))
    for path, label, payload, reason in found:
        pair = (path, wanted[path])
        if reason is None and not _names_an_encoder_run(payload):
            reason = "it names no encoder run"
        if reason is None and wanted[path] not in newest[path][1]:
            reason = f"{newest[path][2]} is newer and lists another version of the file"
        if reason is None:
            evidence.signed.setdefault(pair, []).append(label)
        else:
            evidence.weak.setdefault(pair, []).append(f"{label} ({reason})")
    return evidence


def _program_file_issue(root: Path, slot_map: SlotMap) -> str | None:
    rel = PurePosixPath(slot_map.program_file)
    prefix = PurePosixPath(PROGRAMS_ROOT, *slot_map.program.split("/"))
    if (
        rel.is_absolute()
        or any(part in {"", ".", ".."} for part in rel.parts)
        or rel.parent != prefix
        or rel.suffix != ".yaml"
    ):
        return (
            f"program_file {slot_map.program_file!r} must be a .yaml file directly "
            f"under {prefix.as_posix()}/"
        )
    path = root.joinpath(*rel.parts)
    if any(
        candidate.is_symlink()
        for candidate in [path, *path.parents]
        if candidate == root or root in candidate.parents
    ):
        return f"program_file {slot_map.program_file} is a symlink or under one"
    return None


class _NoAliasLoader(yaml.SafeLoader):
    """Safe loader that refuses YAML aliases (no alias expansion on PR input)."""

    def compose_node(self, parent: Any, index: Any) -> Any:  # type: ignore[override]
        if self.check_event(yaml.AliasEvent):
            event = self.peek_event()
            raise yaml.composer.ComposerError(
                None, None, "aliases are refused here", event.start_mark
            )
        return super().compose_node(parent, index)


#: The protected toolchain pin of a RuleSpec checkout.
WORKFLOW_TOOLCHAIN = (".axiom", "workflow-toolchain.toml")


#: The pin of this command in that file: a full commit of axiom-encode. The
#: encoder has pins of its own (``axiom_encode_version``, ``axiom_encode_ref``),
#: which name the encoder that writes rules and move with it.
COMPOSER_PIN = "composer_ref"


def running_commit() -> str | None:
    """The commit of the running code, or ``None`` when it cannot be shown."""

    from axiom_encode.validation_waiver_existence_trace import (
        running_verifier_commit,
    )

    return running_verifier_commit()


def tool_pin_issue(root: Path) -> str | None:
    """Why the running code is not the checkout's pinned composer, if it is not."""

    label = "/".join(WORKFLOW_TOOLCHAIN)
    path = root.joinpath(*WORKFLOW_TOOLCHAIN)
    try:
        table = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, RecursionError, ValueError) as exc:
        return f"tool pin cannot be read from {label}: {exc}"
    section = table.get("workflow_toolchain")
    pinned = section.get(COMPOSER_PIN) if isinstance(section, dict) else None
    if not isinstance(pinned, str) or re.fullmatch(r"[0-9a-f]{40}", pinned) is None:
        return (
            f"tool pin mismatch: {label} has no {COMPOSER_PIN} with a full commit of "
            f"axiom-encode (it has {pinned!r})"
        )
    running = running_commit()
    if running is None:
        return (
            f"tool pin mismatch: {label} pins the composer {pinned}, and the running "
            "code is no unchanged checkout or install of one commit"
        )
    if running != pinned:
        return (
            f"tool pin mismatch: {label} pins the composer {pinned}; this is {running}"
        )
    return None


def input_modules(assembly: Assembly, modules: Mapping[str, Module]) -> list[str]:
    """Every module the generated program loads: its scope and their imports."""

    scope = list(assembly.report["scope"])
    return sorted(set(scope) | set(_import_closure(scope, modules)))


def _committed_header(text: str) -> list[str]:
    header: list[str] = []
    for line in text.splitlines():
        if not line.startswith("#"):
            break
        header.append(line)
    return header


def _not_built(assembly: Assembly) -> bool:
    return any(item.op == NOT_BUILT for item in assembly.refusals)


def _refused(assembly: Assembly) -> list[str]:
    return [f"refused {one.op} {one.slot}: {one.reason}" for one in assembly.refusals]


def check_generated(
    slot_map: SlotMap,
    modules: Mapping[str, Module],
    assembly: Assembly,
    root: Path,
    evidence: SigningEvidence,
    pinned: bool = True,
) -> list[str]:
    """Every reason the committed program file is not this tool's output.

    Fails closed: an empty list is the only pass. The committed file must be
    the generated bytes exactly, generated by this generator version from this
    slot map; every input module must be a RuleSpec module that the pool
    indexes, signed by a verified root manifest (``evidence``); the assembly
    must have no refusal, a name that nothing answers included; and the file may
    hold no entry but the script's own stops.
    """

    location = _program_file_issue(root, slot_map)
    if location is not None:
        return [location]
    committed_path = root / slot_map.program_file
    failures = input_failures(modules, assembly, root, evidence, pinned)
    try:
        committed = committed_path.read_bytes()
    except OSError as exc:
        return [
            *failures,
            f"committed program file {slot_map.program_file} unreadable: {exc}",
        ]
    try:
        committed_text = committed.decode("utf-8")
    except UnicodeDecodeError:
        return [
            *failures,
            f"committed program file {slot_map.program_file} is not UTF-8",
        ]

    header = _committed_header(committed_text)
    if not any(
        line.startswith(f"# GENERATED by `{GENERATOR_MARK}`") for line in header
    ):
        failures.append(
            f"{slot_map.program_file} is not a generated program file "
            f"(no `# GENERATED by {GENERATOR_MARK}` header)"
        )
    generator = [line for line in header if line.startswith("# Generator:")]
    if generator != [GENERATOR_LINE]:
        failures.append(
            "generator pin mismatch: the file says "
            + (", ".join(repr(line) for line in generator) or "no generator line")
            + f"; this tool is {GENERATOR_LINE!r}"
        )
    slot_lines = [line for line in header if line.startswith("# Slot map sha256:")]
    if slot_lines != [f"# Slot map sha256: {slot_map.sha256}"]:
        failures.append(
            "the file was not generated from this slot map: "
            + (", ".join(slot_lines) or "no slot map line")
            + f"; the slot map is {slot_map.sha256}"
        )
    return [
        *failures,
        *_content_failures(slot_map, assembly, committed, committed_text),
    ]


def input_failures(
    modules: Mapping[str, Module],
    assembly: Assembly,
    root: Path,
    evidence: SigningEvidence,
    pinned: bool = True,
) -> list[str]:
    """What is wrong whatever the committed file says: refusals, pins, signatures."""

    failures = [*_refused(assembly), *evidence.failures]
    pin = tool_pin_issue(root) if pinned else None
    if pin is not None:
        failures.append(pin)
    for target in input_modules(assembly, modules):
        module = modules.get(target)
        if module is None:
            failures.append(
                f"input module {target} is not indexed under the slot map's pool: "
                "its signature cannot be checked"
            )
            continue
        if module.format != RULESPEC_FORMAT:
            failures.append(
                f"input module {target} does not load as RuleSpec "
                f"(format {module.format!r}, expected {RULESPEC_FORMAT!r})"
            )
        module_file = root / module.path
        if any(
            candidate.is_symlink()
            for candidate in [module_file, *module_file.parents]
            if root in candidate.parents
        ):
            failures.append(
                f"input module {target} ({module.path}) is a symlink or under one"
            )
            continue
        pair = (module.path, module.sha256)
        if not evidence.signed.get(pair):
            weak = evidence.weak.get(pair)
            failures.append(
                f"input module {target} ({module.path}) is not signed: "
                + (
                    "only " + "; ".join(weak) + " list its current sha256"
                    if weak
                    else "no root encoding manifest lists its current sha256"
                )
            )
    return failures


def _content_failures(
    slot_map: SlotMap, assembly: Assembly, committed: bytes, committed_text: str
) -> list[str]:
    """How the committed file differs from what the script writes."""

    failures = []
    try:
        spec = yaml.load(committed_text, Loader=_NoAliasLoader) or {}  # noqa: S506
    except yaml.YAMLError as exc:
        spec = {}
        failures.append(f"committed program file is not YAML: {exc}")
    raw_nodes = spec.get("transformations") if isinstance(spec, Mapping) else None
    for item in raw_nodes if isinstance(raw_nodes, list) else []:
        if item in assembly.spec["transformations"]:
            continue
        name = item.get("name") if isinstance(item, Mapping) else None
        failures.append(
            f"the program file holds a rule of its own, {name!r}: only an encoded page "
            "states a rule"
        )

    if committed != assembly.text:
        diff = list(
            difflib.unified_diff(
                committed_text.splitlines(),
                assembly.text.decode("utf-8").splitlines(),
                fromfile=f"committed/{slot_map.program_file}",
                tofile=f"generated/{slot_map.program_file}",
                lineterm="",
            )
        )
        shown = diff[:CHECK_DIFF_LINES]
        more = len(diff) - len(shown)
        failures.append(
            "the committed bytes differ from the generated bytes "
            f"(committed sha256 {hashlib.sha256(committed).hexdigest()}, generated "
            f"{assembly.report['program_sha256']}):\n"
            + "\n".join(shown)
            + (f"\n... {more} more diff lines" if more > 0 else "")
        )
    return failures


# --------------------------------------------------------------------------
# Comparison with the hand-written program file
# --------------------------------------------------------------------------


def _normalized_transformation(item: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "pattern",
        "name",
        "entity",
        "dtype",
        "period",
        "unit",
        "terms",
        "conditions",
        "formula",
    )
    return {key: item.get(key) for key in keep if item.get(key) is not None}


def compare(
    slot_map: SlotMap,
    modules: Mapping[str, Module],
    assembly: Assembly,
    current_path: Path,
    years: Years | None = None,
) -> dict[str, Any]:
    current_text = current_path.read_text(encoding="utf-8")
    current = yaml.safe_load(current_text) or {}
    current_scope = set(program_scope_targets(slot_map.program, current))
    new_scope = set(assembly.report["scope"])
    hand_rules = program_transformations(slot_map.program, current)
    before = walk(
        slot_map.outputs,
        sorted(current_scope),
        modules,
        hand_rules,
        discover=False,
        years=years,
    )
    declared = {}
    for item in slot_map.unfilled:
        declared[item.slot] = item
        for name in item.replaces:
            declared.setdefault(name, item)
    by_name = assembly.report["fills"]["by_name"]
    nodes = []
    for raw in current.get("transformations") or []:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("name"), str):
            continue
        name = raw["name"]
        entry: dict[str, Any] = {"name": name, "pattern": raw.get("pattern")}
        if name in by_name:
            entry["replaced_by"] = f"{by_name[name]}#{name} (by name)"
        elif name in declared:
            entry["replaced_by"] = f"unfilled: unit {declared[name].unit}"
        else:
            entry["replaced_by"] = "unfilled"
        nodes.append(entry)
    # The scope rule (modules that hold a rule on the output path) applied with
    # the hand-written transformations kept: shows what the scope rule alone
    # removes. The kept transformations are never emitted.
    with_hand = walk(
        slot_map.outputs,
        list(slot_map.roots),
        modules,
        hand_rules,
        discover=True,
        pool=slot_map.pool,
        years=years,
    )
    scope_with_hand = sorted(
        {rule.module for rule in with_hand.reached.values() if rule.module in modules}
        | set(slot_map.roots)
    )
    diff = "".join(
        difflib.unified_diff(
            current_text.splitlines(keepends=True),
            assembly.text.decode("utf-8").splitlines(keepends=True),
            fromfile=f"a/{slot_map.program_file}",
            tofile=f"b/{slot_map.program_file} (generated)",
        )
    )
    return {
        "program_file": slot_map.program_file,
        "scope_added": sorted(new_scope - current_scope),
        "scope_removed": sorted(current_scope - new_scope),
        "hand_written_transformations": nodes,
        # Settings of the hand-written file that are not wiring (for example an
        # automatic AND-gate over the outputs) are dropped, never carried.
        "removed_settings": sorted(
            key
            for key in current
            if key not in ("program", "period", "outputs", "scope", "transformations")
            and key not in assembly.spec
        ),
        "reach_before": reach_summary(before, modules),
        "scope_with_hand_written_transformations": scope_with_hand,
        "reach_with_hand_written_transformations": reach_summary(with_hand, modules),
        "unread_in_scope_before": sorted(
            target
            for target in current_scope
            if target in modules
            and _target_matches(target, slot_map.report_unread)
            and target not in {rule.module for rule in before.reached.values()}
        ),
        "diff": diff,
    }


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs assemble",
        description=(
            "Generate a program file from a slot map and the landed modules (dry run). "
            "It connects rules through their pages only and writes no rule."
        ),
    )
    parser.add_argument("--root", type=Path, required=True, help="RuleSpec checkout")
    parser.add_argument("--slot-map", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="required: the command writes no program into the checkout",
    )
    parser.add_argument("--json", type=Path, help="write the report as JSON")
    parser.add_argument(
        "--emit",
        type=Path,
        help="write the generated program file here (outside --root), unless it's refused",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="do not compare with the hand-written program file",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "regeneration check (read-only): exit 0 only when the committed program "
            "file is exactly this tool's output from signed inputs"
        ),
    )
    parser.add_argument(
        "--check-all",
        action="store_true",
        help=(
            "run --check for every slot map under .axiom/composer/ (at the path that "
            "its program has under programs/), and fail on a generated file without one"
        ),
    )
    parser.add_argument(
        "--base-ref",
        help=(
            "with --check/--check-all: the protected base commit; no signed record "
            "there may be newer than the one of the checkout, and with --check-all a "
            "slot map present there must still exist while its program file exists"
        ),
    )
    parser.add_argument(
        "--apply-public-key",
        help=(
            "with --check/--check-all: the apply-manifest public key (canonical "
            "base64, 32 bytes); default: the signing broker's"
        ),
    )
    for tool in ("composer", "engine"):
        parser.add_argument(
            f"--{tool}",
            type=Path,
            required=True,
            help=(
                f"the {tool} that builds the program, at the commit that rulespec-us "
                "pins; the command doesn't check the commit"
            ),
        )
    return parser


def _said(report: Mapping[str, Any]) -> list[str]:
    """What a report says beside its refusals: what lists and facts fill, and notes."""

    refused = {item["slot"] for item in report["refusals"] if item["op"] == "open"}
    request = report.get("request", {"unfilled": [], "acknowledged_incomplete": []})
    return [
        *(
            f"request: unfilled {item['slot']}, {item['unit']}"
            + (f": {' '.join(item['note'].split())}" if item["note"] else "")
            for item in request["unfilled"]
        ),
        *(
            f"request: acknowledged as incomplete: {name}"
            for name in request["acknowledged_incomplete"]
        ),
        *(
            f"list {item['name']} fills {', '.join(item['fills'])}"
            for item in report["lists"]
        ),
        *(
            f"fact {name} fills {', '.join(inputs)}"
            for name, inputs in report["facts"].items()
            if len(inputs) > 1 and name not in refused
        ),
        *(f"note: {note}" for note in report["notes"]),
    ]


def _print_report(
    report: Mapping[str, Any], comparison: Mapping[str, Any] | None
) -> None:
    reach = report["reach"]
    print(f"program {report['program']}  generated sha256 {report['program_sha256']}")
    print(
        f"reach: {reach['reachable_rules']} rules {reach['by_kind']}, "
        f"{len(reach['modules_read'])} modules, {reach['input_slots']} input slots"
    )
    print(f"by-name fills: {len(report['fills']['by_name'])}")
    for entry in report["years"]:
        spans = ", ".join(f"{p['from']} to {p['to']}" for p in entry["periods"])
        print(f"years of {entry['series']} as one rule: {spans}")
        for period in entry["periods"]:
            for name, reason in period["carried_forward"].items():
                print(f"  no new amount after {period['to']} for {name}: {reason}")
    for item in report["refusals"]:
        print(f"REFUSED {item['op']} {item['slot']}: {item['reason']}")
    for line in _said(report):
        print(line)
    if not report["refusals"]:
        print(f"it answers from {report['from']} to {report['until']}")
    declared = [item for item in report["unfilled_slots"] if "unit" in item]
    print(
        f"unfilled slots: {len(report['unfilled_slots'])} ({len(declared)} with a named unit)"
    )
    for item in declared:
        print(f"  unfilled {item['slot']} -> unit {item['unit']}")
    unread = report["unread_landed_modules"]
    print(f"landed modules that no output reads: {len(unread)}")
    for item in unread:
        print(
            f"  unread {item['module']} rules={item['rules']} entities={','.join(item['entities'])}"
            f"{' (in scope today)' if item['in_scope'] else ''}"
        )
    if comparison:
        before = comparison["reach_before"]
        print(
            f"hand-written file: {before['reachable_rules']} reachable rules {before['by_kind']}"
        )
        print(
            f"scope: +{len(comparison['scope_added'])} -{len(comparison['scope_removed'])}"
        )
        for node in comparison["hand_written_transformations"]:
            print(f"  removed {node['name']}: {node['replaced_by']}")
        print(comparison["diff"], end="")


SLOT_MAP_SUFFIX = ".slot-map.yaml"
#: Where the slot maps stand, each at the path that its program file has under
#: ``programs/``. The facts stand there too.
SLOT_MAPS_ROOT = ".axiom/composer"


def slot_map_of(program_file: str) -> str:
    """Where the slot map of a program file stands."""

    inside = program_file.removeprefix(f"{PROGRAMS_ROOT}/")
    if inside == program_file or not inside.endswith(RULESPEC_FILE_SUFFIX):
        raise AssembleError(f"{program_file} is no .yaml file under {PROGRAMS_ROOT}/")
    return (
        f"{SLOT_MAPS_ROOT}/{inside.removesuffix(RULESPEC_FILE_SUFFIX)}{SLOT_MAP_SUFFIX}"
    )


def _program_of(slot_map: str) -> str:
    """The program file that belongs to a path under ``.axiom/composer/``."""

    inside = slot_map.removeprefix(f"{SLOT_MAPS_ROOT}/").removesuffix(SLOT_MAP_SUFFIX)
    return f"{PROGRAMS_ROOT}/{inside}{RULESPEC_FILE_SUFFIX}"


_JURISDICTION = re.compile(r"[a-z]{2}(-[a-z0-9]+)*")
#: What a page outside the pool has to do with a fact.
WORKS_IT_OUT = "works it out"


def _worked_out_elsewhere(
    root: Path, names: Iterable[str], modules: Collection[str]
) -> dict[str, list[tuple[str, str]]]:
    """(file, what it does) for each of ``names`` that a file works out which
    ``modules`` doesn't have.

    Such a file is no part of the program. One that can't be read is named and
    stops nothing.
    """

    wanted = set(names)
    if not wanted:
        return {}
    words = "|".join(re.escape(name) for name in sorted(wanted)).encode()
    defines = re.compile(rb"\bname:\s*[\"']?(" + words + rb")\b")
    found: dict[str, list[tuple[str, str]]] = {}
    for base in sorted(root.iterdir()):
        if not _JURISDICTION.fullmatch(base.name) or not base.is_dir():
            continue
        for path in sorted(base.rglob(f"*{RULESPEC_FILE_SUFFIX}")):
            target = f"{base.name}:{path.relative_to(base).as_posix()}"
            target = target[: -len(RULESPEC_FILE_SUFFIX)]
            if path.name.endswith(RULESPEC_TEST_FILE_SUFFIX) or target in modules:
                continue
            try:
                named = {
                    match[1].decode() for match in defines.finditer(path.read_bytes())
                }
            except OSError:  # a link to nothing, a folder with the name of a file
                named = wanted
            if not named:
                continue
            try:
                module = _read_module(root, path, target, {})
            except (AssembleError, RecursionError, ValueError):
                says = "can't be read, so it may work it out"
            else:
                named &= {rule.name for rule in module.value_rules()}
                says = WORKS_IT_OUT
                if module.kind == "composition":
                    says += ", and is a composition written by hand"
            for name in sorted(named):
                found.setdefault(name, []).append((target, says))
    return found


@dataclass(frozen=True)
class Around:
    """What the repository says outside the files that the request names."""

    root: Path | None = None
    #: The other files of the program's State and of its country with a ``sets`` record.
    pages: Mapping[str, Module] = field(default_factory=dict)
    #: (file, why) of each one there that may have such a record and can't be read.
    unread: tuple[tuple[str, str], ...] = ()

    def has(self, rule: str) -> bool:
        """Whether a file has a rule at this address. One that can't be read may."""

        file, _, name = rule.partition("#")
        jurisdiction, _, inside = file.partition(":")
        if self.root is None:
            return True
        if not _JURISDICTION.fullmatch(jurisdiction) or ".." in inside.split("/"):
            return False
        path = self.root / jurisdiction / f"{inside}{RULESPEC_FILE_SUFFIX}"
        if not path.is_file():
            return False
        try:
            rules = _read_module(self.root, path, file, {}).rules
        except (AssembleError, RecursionError, ValueError):
            return True
        return any(rule.name == name for rule in rules)


#: A file without this has no ``sets`` record: the word itself, or a sign that can stand
#: for one of its letters or divide it over two lines.
_MAY_SET = re.compile(rb"\bsets\b|\\[xuU\r\n\xc2\xe2]")


def _around(root: Path, slot_map: SlotMap, modules: Collection[str]) -> Around:
    pages: dict[str, Module] = {}
    unread: list[tuple[str, str]] = []
    for jurisdiction in _own_folders(slot_map.program):
        base = root / jurisdiction
        for path in sorted(base.rglob(f"*{RULESPEC_FILE_SUFFIX}")):
            target = f"{jurisdiction}:{path.relative_to(base).as_posix()}"
            target = target[: -len(RULESPEC_FILE_SUFFIX)]
            if path.name.endswith(RULESPEC_TEST_FILE_SUFFIX) or target in modules:
                continue
            if not path.is_file():  # A link to nothing or a folder holds no record.
                continue
            try:
                text = path.read_bytes()
                text.decode()  # The word is looked for in this writing only.
                if not _MAY_SET.search(text):
                    continue
                module = _read_module(root, path, target, {})
            except (AssembleError, OSError, RecursionError, ValueError) as exc:
                why = str(exc).removeprefix(f"{path}: ")
                unread.append((target, why.replace(str(root), ".")))
                continue
            if any(rule.sets is not None for rule in module.rules):
                pages[target] = module
    return Around(root, pages, tuple(unread))


def _load_inputs(
    root: Path, slot_map: SlotMap
) -> tuple[
    dict[str, Module],
    dict[str, Fact],
    dict[str, StatedList],
    dict[str, list[tuple[str, str]]],
    Around,
    Years,
]:
    """The modules, the facts and lists, who else works out a fact, other files of the
    repository, and the years."""

    years = load_years(root)
    named = sorted({*slot_map.pool, *slot_map.report_unread})
    modules = index_modules(root, sorted({*named, *years.modules()}))
    facts = load_facts(root)
    # A file that is read for the join or the report isn't in the pool for that.
    pool = {target for target in modules if _target_matches(target, slot_map.pool)}
    elsewhere = _worked_out_elsewhere(root, facts, pool)
    around = _around(root, slot_map, modules)
    return modules, facts, load_lists(root), elsewhere, around, years


def check_one(
    root: Path,
    slot_map_path: Path,
    verifier: Any,
    means: Means,
    base: Sequence[tuple[str, Any]] = (),
    pinned: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """``--check`` for one slot map: (failures, report). Never raises.

    With ``pinned=False`` the checkout isn't asked which commit of this code it pins.
    The check of a pull request fixes its own commit (``program_check``).
    When the inputs do not load, that is the report's one refusal.
    """

    from axiom_encode.program_build import assemble_and_build

    try:
        slot_map = load_slot_map(slot_map_path)
        inputs = _load_inputs(root, slot_map)
        modules = inputs[0]
        assembly = assemble_and_build(root, slot_map, inputs, means)
    except Exception as exc:  # fail closed: any error is a failure
        why = f"inputs do not load: {type(exc).__name__}: {exc}"
        refusal = Refusal(slot_map_path.name, "inputs", why)
        report = {"lists": [], "facts": {}, "notes": []}
        return [why], {"refusals": [refusal.to_dict()], **report}
    report = dict(assembly.report)
    try:
        wanted = {
            modules[target].path: modules[target].sha256
            for target in input_modules(assembly, modules)
            if target in modules
        }
        evidence = signing_evidence(root, wanted, verifier, base)
        if not _not_built(assembly):
            return (
                check_generated(slot_map, modules, assembly, root, evidence, pinned),
                report,
            )
        failures = input_failures(modules, assembly, root, evidence, pinned)
        if (location := _program_file_issue(root, slot_map)) is not None:
            failures.append(location)
        return failures, report
    except Exception as exc:  # What the assembler has refused is said all the same.
        why = f"the check stopped: {type(exc).__name__}: {exc}"
        return [*_refused(assembly), why], report


def _git(root: Path, *args: str, text: bytes | None = None) -> bytes | None:
    """The output of one Git command that reads objects; ``None`` when it fails."""

    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    ran = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        env=env,
        input=text,
        check=False,
    )
    return ran.stdout if ran.returncode == 0 else None


def _base_commit(root: Path, base_ref: str) -> str:
    out = _git(
        root,
        *("rev-parse", "--verify", "--quiet", "--end-of-options"),
        f"{base_ref}^{{commit}}",
    )
    commit = (out or b"").decode("ascii", "replace").strip()
    if re.fullmatch(r"[0-9a-f]{40,64}", commit) is None:
        raise AssembleError(f"--base-ref {base_ref!r} is not a commit of the checkout")
    return commit


def _base_files(root: Path, base_ref: str, folder: str) -> list[tuple[str, str]]:
    """(object, path) of each file under ``folder`` at ``base_ref``."""

    commit = _base_commit(root, base_ref)
    out = _git(root, "ls-tree", "-r", "-z", commit, "--", folder)
    if out is None:
        raise AssembleError(f"cannot list {folder}/ at {base_ref}")
    entries = [line for line in out.decode("utf-8", "replace").split("\0") if line]
    return [
        (kind.split()[2], path)
        for kind, _, path in (entry.partition("\t") for entry in entries)
    ]


def _base_slot_maps(root: Path, base_ref: str) -> list[str]:
    """The slot maps at ``base_ref`` (immutable Git objects)."""

    files = _base_files(root, base_ref, SLOT_MAPS_ROOT)
    return sorted(path for _, path in files if path.endswith(SLOT_MAP_SUFFIX))


def _base_records(root: Path, base_ref: str | None) -> list[tuple[str, Any]]:
    """The encoding manifests at ``base_ref``, to find a file's newest record."""

    if base_ref is None:
        return []
    files = [
        (blob, path)
        for blob, path in _base_files(root, base_ref, "/".join(SIGNED_MANIFEST_DIR))
        if path.endswith(".json")
    ]
    if not files:
        return []
    out = _git(
        root, "cat-file", "--batch", text="\n".join(blob for blob, _ in files).encode()
    )
    if out is None:
        raise AssembleError(f"cannot read the encoding manifests at {base_ref}")
    records, at = [], 0
    for _, path in files:
        end = out.index(b"\n", at)
        size = int(out[at:end].split()[2])
        try:
            payload = json.loads(out[end + 1 : end + 1 + size])
        except (ValueError, RecursionError) as exc:
            raise AssembleError(f"{path} at {base_ref} does not parse: {exc}") from exc
        records.append((f"{path} at {base_ref}", payload))
        at = end + 1 + size + 1
    return records


def not_checked(root: Path) -> list[str]:
    """Every file under programs/ that ``--check-all`` does not look into.

    It checks the program file of each slot map, and nothing else.
    """

    files = {
        path.relative_to(root).as_posix()
        for path in (root / PROGRAMS_ROOT).rglob("*")
        if path.is_file() and not path.name.endswith(SLOT_MAP_SUFFIX)
    }
    maps = (root / SLOT_MAPS_ROOT).rglob(f"*{SLOT_MAP_SUFFIX}")
    return sorted(
        files - {_program_of(path.relative_to(root).as_posix()) for path in maps}
    )


def check_all(
    root: Path,
    verifier: Any,
    means: Means,
    base_ref: str | None = None,
    said: dict[str, list[str]] | None = None,
) -> dict[str, list[str]]:
    """``--check-all``: failures per program file or slot map.

    ``said`` gets what each report says beside its refusals.

    Each slot map must name the program file of its own path (``slot_map_of``) and
    pass ``--check``. A program file with the generated header must have its
    slot map, so a generated file is never left unchecked. Hand-written
    program files without a slot map are not this check's subject.
    """

    results: dict[str, list[str]] = {}
    base, slot_maps_root = root / PROGRAMS_ROOT, root / SLOT_MAPS_ROOT
    for folder in (base, slot_maps_root.parent, slot_maps_root):
        if folder.is_symlink():
            label = folder.relative_to(root).as_posix()
            return {label: [f"{label}/ is a symlink"]}
    if not base.is_dir() or not root.joinpath(*SIGNED_MANIFEST_DIR).is_dir():
        return {
            str(root): [
                f"not a RuleSpec checkout: no {PROGRAMS_ROOT}/ or "
                f"{'/'.join(SIGNED_MANIFEST_DIR)}/ directory"
            ]
        }
    pin = tool_pin_issue(root)
    if pin is not None:
        results[str(root)] = [pin]
    try:
        records = _base_records(root, base_ref)
    except (AssembleError, OSError, ValueError) as exc:
        return {**results, f"{PROGRAMS_ROOT}@{base_ref}": [str(exc)]}
    # rglob does not enter a symlinked directory: refuse every symlink in both
    # folders, so no generated file or slot map can hide behind one.
    for tree in (base, slot_maps_root):
        for folder, dirs, files in os.walk(tree, followlinks=False):
            for name in sorted([*dirs, *files]):
                path = Path(folder) / name
                if path.is_symlink():
                    label = path.relative_to(root).as_posix()
                    under = tree.relative_to(root).as_posix()
                    results[label] = [f"{label} is a symlink: refused under {under}/"]
    if base_ref is not None:
        # A slot map is sticky: removing it would turn its generated file
        # into an unchecked hand-written one.
        try:
            for label in _base_slot_maps(root, base_ref):
                if (root / label).is_file():
                    continue
                # Sticky per program directory: a rename of the program file
                # must not turn it into a hand-written one either.
                folder = (root / _program_of(label)).parent
                programs = sorted(
                    path.relative_to(root).as_posix()
                    for path in (
                        folder.glob(f"*{RULESPEC_FILE_SUFFIX}")
                        if folder.is_dir()
                        else ()
                    )
                    if not path.name.endswith(SLOT_MAP_SUFFIX)
                )
                # A file with its own current slot map is fully checked.
                remaining = [
                    name
                    for name in programs
                    if not (root / slot_map_of(name)).is_file()
                ]
                if remaining:
                    results.setdefault(label, []).append(
                        f"slot map removed while {', '.join(remaining)} stay: a "
                        "generated program cannot become hand-written in place"
                    )
        except (AssembleError, OSError) as exc:
            results.setdefault(f"{PROGRAMS_ROOT}@{base_ref}", []).append(str(exc))
    slot_maps = sorted(slot_maps_root.rglob(f"*{SLOT_MAP_SUFFIX}"))
    for path in slot_maps:
        label = path.relative_to(root).as_posix()
        sibling = _program_of(label)
        failures: list[str] = []
        try:
            named = load_slot_map(path).program_file
        except Exception as exc:  # fail closed
            named = None
            failures.append(f"slot map does not load: {type(exc).__name__}: {exc}")
        if named is not None and named != sibling:
            failures.append(
                f"slot map names program_file {named!r}; it must be {sibling!r}"
            )
        if not failures and not results.get(label):
            failures, report = check_one(root, path, verifier, means, records)
            if said is not None:
                said[label] = _said(report)
        # Merge: a symlink failure recorded above must never be overwritten.
        results.setdefault(label, []).extend(failures)
    for path in sorted(base.rglob(f"*{RULESPEC_FILE_SUFFIX}")):
        label = path.relative_to(root).as_posix()
        if path.name.endswith(SLOT_MAP_SUFFIX):
            why = f"a slot map stands under {SLOT_MAPS_ROOT}/, not {PROGRAMS_ROOT}/"
            results.setdefault(label, []).append(why)
            continue
        slot_map = slot_map_of(label)
        if slot_map in results:
            continue
        try:
            head = path.read_bytes()[:4096].decode("utf-8", errors="replace")
        except OSError as exc:
            results.setdefault(label, []).append(f"unreadable: {exc}")
            continue
        if f"GENERATED by `{GENERATOR_MARK}`" in head:
            results.setdefault(label, []).append(
                f"generated program file without its slot map {slot_map}: it "
                "cannot be checked"
            )
    return results


def _run_check(options: argparse.Namespace) -> int:
    """``--check`` / ``--check-all``: 0 pass, 1 any failure, 2 bad command line."""

    from axiom_encode.program_build import load_means

    root = options.root.resolve()
    if options.emit is not None:
        print("programs assemble: --check takes no --emit", file=sys.stderr)
        return 2
    if options.check == options.check_all:
        print(
            "programs assemble: give exactly one of --check and --check-all",
            file=sys.stderr,
        )
        return 2
    if options.check and options.slot_map is None:
        print("programs assemble: --check needs --slot-map", file=sys.stderr)
        return 2
    if options.check_all and options.slot_map is not None:
        print("programs assemble: --check-all takes no --slot-map", file=sys.stderr)
        return 2
    if options.json is not None and is_inside(options.json, root):
        print("programs assemble: --json must be outside --root", file=sys.stderr)
        return 2
    try:
        verifier = _apply_verifier(options.apply_public_key)
    except AssembleError as exc:
        print(f"programs assemble: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # no trust root: every input counts as unsigned
        print(
            f"programs assemble: no apply-manifest trust root: {exc}", file=sys.stderr
        )
        verifier = None
    try:
        means = load_means(options)
    except (OSError, ValueError) as exc:
        print(f"programs assemble: {exc}", file=sys.stderr)
        return 2
    if options.check:
        try:
            records = _base_records(root, options.base_ref)
        except (AssembleError, OSError, ValueError) as exc:
            print(f"programs assemble: {exc}", file=sys.stderr)
            return 2
        failures, report = check_one(root, options.slot_map, verifier, means, records)
        said = {"": _said(report)}
        results = {str(options.slot_map): failures}
        payload: dict[str, Any] = {
            "check": "fail" if failures else "pass",
            "failures": failures,
            "report": report,
        }
    else:
        said = {}
        results = check_all(root, verifier, means, options.base_ref, said)
        payload = {
            "check": "fail" if any(results.values()) else "pass",
            "results": results,
            "not_checked": not_checked(root),
            "said": said,
        }
        for name in payload["not_checked"]:
            print(f"not checked: {name}")
    for label, lines in said.items():
        for line in lines:
            print(f"{label}: {line}" if label else line)
    payload["generator"] = GENERATOR_LINE.removeprefix("# Generator: ")
    payload["axiom_encode_version"] = _encoder_version()
    no_program = f"refused {NOT_BUILT} "
    built = not any(why.startswith(no_program) for why in chain(*results.values()))
    if options.json is not None and built:
        options.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    failed = {label: items for label, items in results.items() if items}
    if failed:
        count = sum(len(items) for items in failed.values())
        print(f"programs assemble --check: FAIL ({count})", file=sys.stderr)
        for label, items in failed.items():
            print(f"  {label}:", file=sys.stderr)
            for failure in items:
                print(f"  - {failure}", file=sys.stderr)
        return 1
    print(
        f"programs assemble --check: pass ({len(results)} checked, "
        f"{payload['generator']}, axiom-encode {payload['axiom_encode_version']})"
    )
    return 0


def _encoder_version() -> str:
    try:
        from axiom_encode import __version__
    except ImportError:  # pragma: no cover
        return "unknown"
    return str(__version__)


def is_inside(path: Path, folder: Path) -> bool:
    """Whether a path is a folder or below it. The disk may know the folder by other
    spellings too, so the files are compared and not the names."""

    path = path.resolve()
    there = (one for one in (path, *path.parents) if one.exists())
    return folder.exists() and any(one.samefile(folder) for one in there)


def _are_one_file(one: Path, other: Path) -> bool:
    """Whether both names are one file. Only the disk knows which names it takes for one,
    so it's asked in a new folder beside them. The named files aren't touched."""

    one, other = one.resolve(), other.resolve()
    if one.exists() or other.exists():
        return one.exists() and other.exists() and one.samefile(other)
    if not one.parent.samefile(other.parent):
        return False
    with tempfile.TemporaryDirectory(dir=one.parent) as folder:
        (Path(folder) / one.name).touch()
        return (Path(folder) / other.name).exists()


def run_programs(argv: Iterable[str]) -> int:
    """Entry point of ``axiom-encode programs``."""

    args = list(argv)
    if args and args[0] == "slots":
        from axiom_encode.program_slots import run_slots

        return run_slots(args[1:])
    if args and args[0] == "amounts":
        from axiom_encode.program_amounts import run_amounts

        return run_amounts(args[1:])
    if args and args[0] == "entries":
        from axiom_encode.program_entries import run_entries

        return run_entries(args[1:])
    if not args or args[0] != "assemble":
        print(
            "usage: axiom-encode programs assemble --root R --slot-map S "
            "--composer C --engine E (--dry-run | --check)\n"
            "       axiom-encode programs slots --root R --program P\n"
            "       axiom-encode programs amounts --root R --program-file P "
            "--composer C --engine E --from DAY --to DAY\n"
            "       axiom-encode programs entries (propose | join | check) ...",
            file=sys.stderr,
        )
        return 2
    options = _parser().parse_args(args[1:])
    if options.check or options.check_all:
        return _run_check(options)
    if options.slot_map is None:
        print("programs assemble: --slot-map is required", file=sys.stderr)
        return 2
    if not options.dry_run:
        print(
            "programs assemble: only --dry-run or --check is available; the command "
            "writes no program into the checkout",
            file=sys.stderr,
        )
        return 2
    from axiom_encode.program_build import assemble_and_build, load_means

    root = options.root.resolve()
    for flag, path in (("--emit", options.emit), ("--json", options.json)):
        if path is not None and is_inside(path, root):
            print(f"programs assemble: {flag} must be outside --root", file=sys.stderr)
            return 2
    try:
        if options.emit and options.json and _are_one_file(options.emit, options.json):
            raise AssembleError("--emit and --json name one file")
        slot_map = load_slot_map(options.slot_map)
        inputs = _load_inputs(root, slot_map)
        modules, *_, years = inputs
        means = load_means(options)
        assembly = assemble_and_build(root, slot_map, inputs, means)
        if _not_built(assembly):
            _print_report(assembly.report, None)
            return 1
        comparison = None
        if not options.no_compare:
            current = root / slot_map.program_file
            if current.is_file():
                comparison = compare(slot_map, modules, assembly, current, years)
    except (OSError, ValueError) as exc:
        print(f"programs assemble: {exc}", file=sys.stderr)
        return 2
    if options.emit is not None and not assembly.refusals:
        options.emit.write_bytes(assembly.text)
    if options.json is not None:
        payload = dict(assembly.report)
        if comparison is not None:
            payload["comparison"] = comparison
        options.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _print_report(assembly.report, comparison)
    return 1 if assembly.refusals else 0
