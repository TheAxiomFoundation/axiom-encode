"""Find direct reads across entities in a compiled program.

A composed program binds rules of many modules by name. Each rule is declared
on one entity. The rules engine evaluates a rule that another rule reads
directly in the entity context of the reader: it does not move to the entity
that the read rule is declared on. So when a ``Person`` rule reads a
``Household`` rule directly, the engine evaluates the household formula on the
person record. The household's own facts are not read. The result is a
``missing input`` error for that person, or, when the person record carries
facts of the same names, a value that is computed from the wrong record with
no error.

The engines compile such a program without a message (measured on the
validation engine pin ``89571cc2`` and the program engine pin ``98af0dce`` of
rulespec-us, December 2026). A module-level check cannot see the read either:
the read rule and its reader are in different modules, and only the
composition binds the name.

The rule that this module checks:

    A derived rule reads another derived rule directly only when both are
    declared on the same entity. A value of another entity is read through
    a relation aggregate (``sum_related``, ``count_related`` and the other
    expression nodes that name a ``relation``).

A rule on the entity-free ``Scalar`` entity has no record of its own: the
engine evaluates it on the record of the rule that reads it. So a ``Scalar``
rule is transparent to the check. It is never reported as a reader, and a
read of a ``Scalar`` rule is followed to the rules that the ``Scalar`` rule
reads directly: ``Household`` to ``Scalar`` to ``Household`` computes on the
household and is no finding; ``Person`` to ``Scalar`` to ``Household`` is a
finding, reported with the ``Scalar`` rules on the way (``via``).

Report only. The check is declared ``advisory``: a finding never refuses a
candidate, also when a caller puts the issues in a validation issue list. A
test pins this.

Not covered: a relation aggregate whose filter or value names a rule of an
entity that is not the related entity; the predicate of a derived relation
(``program.relations[].derivation``), which is not scanned and which the
``--output`` closure does not walk through.

The check reads only the compiled artifact, which is what the engine executes.
It decides nothing from rule names or source text. Reads inside a relation
aggregate are not examined: the relation moves the evaluation to the related
entity, and the slot entities of a relation are outside this check.

Use::

    axiom-encode program-entity-reads --artifact <compiled program json>
        [--output <rule name> ...] [--json]

With ``--output`` the command reports only the reads that the named outputs
reach. Exit code 0: no finding. 1: at least one finding. 2: the artifact
cannot be read.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from axiom_encode.checks import (
    ADVISORY,
    IssueSubject,
    ValidationIssue,
    declare_check,
)

_SITE = "axiom_encode/program_entity_reads.py"

#: The engine's entity of a rule that belongs to no entity
#: (``SCALAR_ENTITY`` in axiom-rules-engine ``src/model.rs``).
SCALAR_ENTITY = "Scalar"

#: The module label of a rule that the program spec itself defines (a compiled
#: transformation carries no ``id``).
PROGRAM_SPEC_MODULE = "program spec"

CHECK_CROSS_ENTITY_READ = declare_check(
    "program:entity/cross-entity-read",
    title="A program rule reads a rule of another entity without a relation",
    requires=(
        "In a compiled program, a derived rule reads another derived rule "
        "directly, or through `Scalar` rules, only when both are declared on "
        "the same entity. A value of another entity is read through a "
        "relation aggregate."
    ),
    why=(
        "The engine evaluates a directly read rule on the reader's record, "
        "not on the record of the entity that the rule is declared on. The "
        "result is a missing-input error, or a value from the wrong record "
        "with no error."
    ),
    fix=(
        "Do not edit the rule text. Find which side the source states: "
        "re-encode the module whose rule is declared on the wrong entity, or, "
        "when both declarations are right, bind the name in the program "
        "through a relation aggregate over the read rule's entity."
    ),
    cause="encoder_output",
    # Report only. `advisory` is the one enforcement that the generic issue
    # paths (`partition_by_enforcement`) never treat as a refusal, and
    # `checks.py` permits it only for the `ci` gate.
    gate="ci",
    site=f"{_SITE}:cross_entity_read_issues",
    enforcement=ADVISORY,
)


class ProgramArtifactError(ValueError):
    """The compiled program artifact does not have the shape the check reads."""


@dataclass(frozen=True)
class CrossEntityRead:
    """One direct read of a derived rule that is declared on another entity."""

    reader: str
    reader_entity: str
    reader_module: str
    read: str
    read_entity: str
    read_module: str
    reached_by_outputs: bool | None
    #: The `Scalar` rules between the reader and the read rule, in order.
    via: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["via"] = list(self.via)
        return data


def _derived_entries(artifact: Any) -> list[Mapping[str, Any]]:
    if not isinstance(artifact, Mapping):
        raise ProgramArtifactError("the artifact is not a JSON object")
    program = artifact.get("program")
    if not isinstance(program, Mapping):
        raise ProgramArtifactError("the artifact has no `program` object")
    derived = program.get("derived")
    if not isinstance(derived, list):
        raise ProgramArtifactError("the program has no `derived` list")
    entries: list[Mapping[str, Any]] = []
    for position, entry in enumerate(derived):
        if not isinstance(entry, Mapping):
            raise ProgramArtifactError(f"derived entry {position} is not an object")
        for key in ("name", "entity"):
            value = entry.get(key)
            if not isinstance(value, str) or not value:
                raise ProgramArtifactError(
                    f"derived entry {position} has no `{key}` string"
                )
        entries.append(entry)
    return entries


def _module_of(entry: Mapping[str, Any]) -> str:
    identity = entry.get("id")
    if isinstance(identity, str) and "#" in identity:
        return identity.partition("#")[0]
    return PROGRAM_SPEC_MODULE


def _expressions(entry: Mapping[str, Any]) -> list[Any]:
    """The expression trees of a compiled rule (base form and dated versions)."""

    expressions = [entry.get("expr")]
    versions = entry.get("versions")
    if isinstance(versions, list):
        expressions.extend(
            version.get("expr") for version in versions if isinstance(version, Mapping)
        )
    return expressions


def _derived_reads(node: Any, *, direct: set[str], every: set[str]) -> None:
    """Collect the derived-rule names that an expression reads.

    ``direct`` gets the reads outside every relation aggregate. ``every`` gets
    all reads. A node that names a ``relation`` is a relation aggregate: all
    that it holds is evaluated on the related entity.
    """

    stack: list[tuple[Any, bool]] = [(node, False)]
    while stack:
        current, related = stack.pop()
        if isinstance(current, list):
            stack.extend((item, related) for item in current)
            continue
        if not isinstance(current, Mapping):
            continue
        name = current.get("name")
        if current.get("kind") == "derived" and isinstance(name, str):
            every.add(name)
            if not related:
                direct.add(name)
        inside = related or "relation" in current
        stack.extend((value, inside) for value in current.values())


def find_cross_entity_reads(
    artifact: Any, outputs: Sequence[str] = ()
) -> list[CrossEntityRead]:
    """The direct reads across entities of a compiled program artifact.

    ``outputs`` are rule names. When given, only the reads of rules that the
    outputs reach are returned, and an output that the program does not
    define is an error.
    """

    entries = _derived_entries(artifact)
    entities: dict[str, set[str]] = {}
    for entry in entries:
        entities.setdefault(entry["name"], set()).add(entry["entity"])
    by_name = {entry["name"]: entry for entry in entries}

    direct_reads: dict[str, set[str]] = {}
    all_reads: dict[str, set[str]] = {}
    for entry in entries:
        direct: set[str] = set()
        every: set[str] = set()
        for expression in _expressions(entry):
            _derived_reads(expression, direct=direct, every=every)
        direct_reads.setdefault(entry["name"], set()).update(direct)
        all_reads.setdefault(entry["name"], set()).update(every)

    reached: set[str] | None = None
    if outputs:
        unknown = sorted(name for name in outputs if name not in by_name)
        if unknown:
            raise ProgramArtifactError(
                "the program defines no derived rule named "
                + ", ".join(f"`{name}`" for name in unknown)
            )
        reached = set()
        pending = list(outputs)
        while pending:
            name = pending.pop()
            if name in reached or name not in by_name:
                continue
            reached.add(name)
            pending.extend(all_reads.get(name, ()))

    def entity_of(name: str) -> str | None:
        declared = entities.get(name)
        if declared is None or len(declared) != 1:
            # Not a derived rule of this program, or declared twice: the
            # artifact does not say which entity the engine reads.
            return None
        return next(iter(declared))

    found: list[CrossEntityRead] = []
    for entry in entries:
        reader = entry["name"]
        reader_entity = entity_of(reader)
        if reader_entity is None or reader_entity == SCALAR_ENTITY:
            # A `Scalar` rule is evaluated on the record of its reader; the
            # walk below reaches its reads from each rule that reads it.
            continue
        if reached is not None and reader not in reached:
            continue
        seen: set[str] = set()
        pending: list[tuple[str, tuple[str, ...]]] = [
            (name, ()) for name in sorted(direct_reads.get(reader, ()), reverse=True)
        ]
        while pending:
            read, via = pending.pop()
            if read in seen:
                continue
            seen.add(read)
            read_entity = entity_of(read)
            if read_entity is None or read_entity == reader_entity:
                continue
            if read_entity == SCALAR_ENTITY:
                pending.extend(
                    (name, (*via, read))
                    for name in sorted(direct_reads.get(read, ()), reverse=True)
                )
                continue
            found.append(
                CrossEntityRead(
                    reader=reader,
                    reader_entity=reader_entity,
                    reader_module=_module_of(entry),
                    read=read,
                    read_entity=read_entity,
                    read_module=_module_of(by_name[read]),
                    reached_by_outputs=True if reached is not None else None,
                    via=via,
                )
            )
    return sorted(found, key=lambda item: (item.reader_module, item.reader, item.read))


def cross_entity_read_issues(
    artifact: Any, outputs: Sequence[str] = ()
) -> list[ValidationIssue]:
    """Typed, advisory issues for the reads across entities of a program."""

    issues: list[ValidationIssue] = []
    for item in find_cross_entity_reads(artifact, outputs):
        issues.append(
            ValidationIssue(
                f"[program:entity] `{item.reader}` is declared on "
                f"`{item.reader_entity}` ({item.reader_module}) and reads "
                f"`{item.read}`, which is declared on `{item.read_entity}` "
                f"({item.read_module}), "
                + (
                    "through the `Scalar` rule(s) "
                    + ", ".join(f"`{name}`" for name in item.via)
                    + ", "
                    if item.via
                    else ""
                )
                + "with no relation. The engine evaluates "
                f"`{item.read}` on the `{item.reader_entity}` record. Re-encode "
                "the module whose rule is declared on the wrong entity, or bind "
                "the name through a relation aggregate.",
                check=CHECK_CROSS_ENTITY_READ,
                subject=IssueSubject(module=item.reader_module, rule=item.reader),
                expected=f"{item.read} on {item.reader_entity}",
                found=f"{item.read} on {item.read_entity} ({item.read_module})",
            )
        )
    return issues


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode program-entity-reads",
        description=(
            "Report the rules of a compiled program that read a rule of "
            "another entity directly, with no relation."
        ),
    )
    parser.add_argument(
        "--artifact",
        required=True,
        type=Path,
        help="Compiled program artifact (JSON) of the Axiom rules engine",
    )
    parser.add_argument(
        "--output",
        action="append",
        default=[],
        metavar="RULE",
        help="Report only the reads that this output reaches (repeatable)",
    )
    parser.add_argument("--json", action="store_true", help="Print a JSON report")
    return parser


def run_program_entity_reads(argv: Iterable[str]) -> int:
    """Entry point of ``axiom-encode program-entity-reads``."""

    args = _parser().parse_args(list(argv))
    try:
        artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
        reads = find_cross_entity_reads(artifact, args.output)
        issues = cross_entity_read_issues(artifact, args.output)
    except (OSError, ValueError) as exc:
        print(f"program-entity-reads: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                {
                    "schema": "axiom-encode/program-entity-reads/v1",
                    "check": CHECK_CROSS_ENTITY_READ.id,
                    "outputs": list(args.output),
                    "findings": [item.to_dict() for item in reads],
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for issue in issues:
            print(issue)
        print(f"program-entity-reads: {len(issues)} finding(s)")
    return 1 if issues else 0
