"""Restate waiver fingerprints after a verifier change that only appended text.

A validation waiver fingerprint (``rulespec-validation-failure/v1``) hashes the
full text of each finding. When a new verifier version appends a sentence to a
finding message, every waived module that shows that finding gets a new
fingerprint, although its failure is the same failure. A verifier switch may
restate such fingerprints (``verifier_restate_transition_issues``), and the
audit of that switch then checks each restated value against what the running
verifier observes. This command prepares that restate and shows, record by
record, that nothing but declared text changed.

It is a preparation tool, not a gate. The gate is the audit of the ledger
change in CI (``validation-waivers audit --verifier-restate``), which measures
every restated fingerprint and every removed module again. That audit accepts
any fingerprint that equals the current failure, so a ledger edited by hand
after this command ran also passes it. What this command adds is evidence for
the reviewer of the ledger change: the proof summary and the deleted-text file
name the exact input bytes, and a rerun on those bytes must give the same
ledger digest. With crafted reports the command can restate only "approved
failure plus a declared suffix", and a crafted pass only retires an entry
whose module CI then requires to pass.

Input:

* the reports of ``validation-waivers audit --json`` that the new verifier
  wrote, one for each audit partition. The audit's expected fingerprints come
  from the ledger of the commit the run tested;
* that ledger;
* a file of declared text transforms.

A transform names one family of finding messages (``applies_to``, the literal
text every message of the family starts with) and the text the new verifier
appends to it (``delete``, a regular expression). A transform can only delete
one piece of text at the END of a message of its family, judged on the
message as the verifier wrote it, without a line break unless it declares
``multiline``; at most one transform may touch a message. It writes no words.
A transform may declare ``ends_with`` (literal text every deletion must end
with) and ``max_deleted_chars``; a ``multiline`` transform MUST declare
``ends_with``, because nothing else bounds a deletion that may cross lines: it
names the fixed sentence the verifier's addition ends with, and its pattern
must end with that sentence, never with ``.*$``. A declaration can still be
wrong (a ``delete`` wide enough to eat a second finding appended to a
message), so every declaration is printed in the proof summary, and EVERY
distinct deleted text is written to the deleted-text file with the paths of
the records that hold it: a reviewer reads what was removed, and where.

Evidence for one record (the v1 hash-equality check): the measured failure, with
the declared text deleted, must hash to the active fingerprint of the ledger.
The hash covers every validator, every finding and the companion-test result,
so an added finding, a removed finding or any other changed text makes the
check fail. Such a record is not restated. It is listed for a single approval.

The run as a whole is refused, and nothing is written, when

* a report record does not hash to its own fingerprint, is not in canonical
  order, or carries a ``passed`` flag that contradicts its hashed outcome;
* the reports are not of one audit run (``load_audit_records``), or do not
  name the run that ``--expect-run-id`` / ``--expect-head-sha`` ask for;
* the reports were not measured against this ledger, or do not cover every
  active record of it;
* a transform matches a message outside its declared family, or anywhere but
  once at the end of a message, or a whole message, or companion-test text,
  or deletes a line break without declaring ``multiline``; two transforms
  match one message; a ``delete`` can match the empty string.

Output: a copy of the ledger in which only proven fingerprints changed and
active-only records of modules that now pass are removed, the proof summary
(counts, input digests, run identity, tool version, declarations), the
deleted-text file, and the sha256 of the restated ledger
(``validation_waiver_set_sha256``). The output ledger is accepted only if it
parses to exactly the intended change and is a legal verifier restate of the
input ledger. The command changes no input file and has no option that skips
a check. All outputs are written, or none.

Limits: the proof has the resolution of the approved fingerprint and no
more. Two failures that the old verifier reported with the same text (and so
with the same fingerprint) stay equal here, also when the new verifier's
appended text tells them apart. A message with changed or inserted text
(not appended text) has no end deletion that restores the old text; its
records are left for single approval. A report names no CI run, and the
``run-identity.json`` beside it is written by the same job: it tells runs
apart, it does not authenticate one. Use reports only from a run whose
workflow file is the protected one.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.validation_waivers import (
    FINGERPRINT_RE,
    OUTCOME_SCHEMA,
    ValidationWaiverError,
    ValidationWaiverSet,
    WaiverEntry,
    load_validation_waivers_bytes,
    verifier_restate_transition_issues,
)

TRANSFORMS_SCHEMA = "axiom-encode/waiver-restate-transforms/v1"
TRANSFORM_KEYS = frozenset({"name", "reference", "applies_to", "delete"})
TRANSFORM_OPTIONAL_KEYS = frozenset({"multiline", "ends_with", "max_deleted_chars"})
# Every character that ends a line or a paragraph: the line boundaries of
# str.splitlines, which include the verifier's paragraph separators
# (harness/proof_validator.py _PARAGRAPH_SEPARATOR_PATTERN).
LINE_BREAK_RE = re.compile("[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
MAX_INPUT_BYTES = 256_000_000
MAX_LISTED = 50

EXIT_PROVEN = 0
EXIT_LEFT_FOR_APPROVAL = 1
EXIT_REFUSED = 2


class RestateRefused(ValueError):
    """The inputs cannot support a restate; nothing is written."""


@dataclass(frozen=True, slots=True)
class Transform:
    name: str
    reference: str
    # A literal prefix of the messages of the one family, not a pattern.
    applies_to: str
    delete: re.Pattern[str]
    # Whether a deletion may hold a line break (declared, off by default).
    multiline: bool = False
    # Literal text every deletion must end with (required with multiline).
    ends_with: str | None = None
    # Longest deletion allowed, in characters (optional bound).
    max_deleted_chars: int | None = None


@dataclass(frozen=True, slots=True)
class Restated:
    path: str
    old: str
    new: str
    transforms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RestatePlan:
    same: tuple[str, ...]
    restated: tuple[Restated, ...]
    retired: tuple[str, ...]
    left: tuple[tuple[str, str], ...]
    # Restated records in which each transform deleted text.
    deletions: Mapping[str, int]
    # transform name -> distinct deleted text -> paths of the restated records
    # that hold it.
    deleted_text: Mapping[str, Mapping[str, tuple[str, ...]]]


def fingerprint_canonical_outcome(outcome: Mapping[str, Any]) -> str:
    """Fingerprint an already canonical outcome, as ``fingerprint_outcome`` does."""
    data = (
        json.dumps(outcome, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    )
    return "sha256:" + hashlib.sha256(data.encode("utf-8")).hexdigest()


def _compile(raw: object, *, name: str, multiline: bool) -> re.Pattern[str]:
    if not isinstance(raw, str) or not raw:
        raise RestateRefused(f"transform {name}: delete must be a non-empty string")
    try:
        # Without the declaration "." stops at a line break.
        return re.compile(raw, re.DOTALL if multiline else 0)
    except re.error as error:
        raise RestateRefused(
            f"transform {name}: delete is not a regular expression: {error}"
        ) from error


def parse_transforms(raw: bytes) -> tuple[Transform, ...]:
    """Parse the declared transforms; refuse anything outside the schema."""
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise RestateRefused(f"transforms file is not UTF-8 JSON: {error}") from error
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schema", "transforms"}
        or payload["schema"] != TRANSFORMS_SCHEMA
        or not isinstance(payload["transforms"], list)
        or not payload["transforms"]
    ):
        raise RestateRefused(
            f"transforms file must be {{schema: {TRANSFORMS_SCHEMA}, transforms: "
            "[one or more]}"
        )
    transforms: list[Transform] = []
    seen: set[str] = set()
    for item in payload["transforms"]:
        if (
            not isinstance(item, dict)
            or not TRANSFORM_KEYS <= set(item)
            or not set(item) <= TRANSFORM_KEYS | TRANSFORM_OPTIONAL_KEYS
            or not isinstance(item.get("multiline", False), bool)
        ):
            raise RestateRefused(
                "each transform has exactly the keys "
                + ", ".join(sorted(TRANSFORM_KEYS))
                + " and the optional multiline (boolean), ends_with (text) and "
                "max_deleted_chars (whole number)"
            )
        name = item["name"]
        if not isinstance(name, str) or not NAME_RE.fullmatch(name) or name in seen:
            raise RestateRefused(f"transform name is invalid or repeated: {name!r}")
        seen.add(name)
        reference = item["reference"]
        if not isinstance(reference, str) or not reference.strip():
            raise RestateRefused(
                f"transform {name}: reference must name the change that added the text"
            )
        applies_to = item["applies_to"]
        if not isinstance(applies_to, str) or not applies_to.strip():
            raise RestateRefused(
                f"transform {name}: applies_to must be the literal text that every "
                "message of the family starts with"
            )
        multiline = item.get("multiline", False)
        delete = _compile(item["delete"], name=name, multiline=multiline)
        if delete.search("") is not None:
            raise RestateRefused(f"transform {name}: delete can match the empty string")
        ends_with = item.get("ends_with")
        if ends_with is not None and (
            not isinstance(ends_with, str) or not ends_with.strip()
        ):
            raise RestateRefused(f"transform {name}: ends_with must be literal text")
        if multiline and ends_with is None:
            # A multi-line deletion is bounded by nothing but its pattern, so
            # the fixed text the verifier's addition ends with must be named.
            raise RestateRefused(
                f"transform {name}: a multiline transform must declare ends_with, "
                "the literal text every deletion ends with"
            )
        limit = item.get("max_deleted_chars")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
        ):
            raise RestateRefused(
                f"transform {name}: max_deleted_chars must be a whole number above 0"
            )
        transforms.append(
            Transform(name, reference, applies_to, delete, multiline, ends_with, limit)
        )
    return tuple(transforms)


_COMPANION_KEYS = frozenset({"present", "passed", "path", "cases", "failures"})


def _outcome_texts(outcome: Mapping[str, Any]) -> list[str]:
    """Every free text of one outcome that a deletion must not reach by accident."""
    texts: list[str] = []
    for failure in outcome["companion"]["failures"]:
        for key in ("case", "file", "message"):
            if isinstance(failure.get(key), str):
                texts.append(failure[key])
    if isinstance(outcome["companion"].get("path"), str):
        texts.append(outcome["companion"]["path"])
    return texts


def _check_outcome_shape(path: str, outcome: object) -> Mapping[str, Any]:
    if (
        not isinstance(outcome, dict)
        or set(outcome) != {"schema", "validate", "companion"}
        or outcome["schema"] != OUTCOME_SCHEMA
        or not isinstance(outcome["validate"], dict)
        or set(outcome["validate"]) != {"passed", "validators"}
        or not isinstance(outcome["validate"]["validators"], dict)
        or not isinstance(outcome["companion"], dict)
        or set(outcome["companion"]) != _COMPANION_KEYS
        or not isinstance(outcome["companion"]["failures"], list)
        or not isinstance(outcome["companion"]["present"], bool)
        or isinstance(outcome["companion"]["cases"], bool)
        or not isinstance(outcome["companion"]["cases"], int)
        or not (
            outcome["companion"]["path"] is None
            or isinstance(outcome["companion"]["path"], str)
        )
    ):
        raise RestateRefused(f"{path}: the report outcome is not {OUTCOME_SCHEMA}")
    for name, result in outcome["validate"]["validators"].items():
        if (
            not isinstance(result, dict)
            or set(result) != {"error", "issues"}
            or not (result["error"] is None or isinstance(result["error"], str))
            or not isinstance(result["issues"], list)
            or not all(isinstance(issue, str) for issue in result["issues"])
        ):
            raise RestateRefused(
                f"{path}: validator {name} of the report outcome is not {OUTCOME_SCHEMA}"
            )
    failures = outcome["companion"]["failures"]
    if not all(
        isinstance(item, dict) and set(item) == {"case", "file", "message"}
        for item in failures
    ):
        raise RestateRefused(f"{path}: companion failures are not {OUTCOME_SCHEMA}")
    # The audit writes issues and failures in canonical order. Another order
    # hashes to another fingerprint than the verifier computes.
    ordered = sorted(
        failures,
        key=lambda item: json.dumps(
            item, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ),
    )
    if failures != ordered or any(
        result["issues"] != sorted(result["issues"])
        for result in outcome["validate"]["validators"].values()
    ):
        raise RestateRefused(f"{path}: the report outcome is not in canonical order")
    if not isinstance(outcome["validate"].get("passed"), bool) or not isinstance(
        outcome["companion"].get("passed"), bool
    ):
        raise RestateRefused(f"{path}: the report outcome holds no pass state")
    return outcome


def outcome_passed(outcome: Mapping[str, Any]) -> bool:
    """Whether the hashed outcome itself says that the module passes."""
    return (
        outcome["validate"]["passed"] is True
        and outcome["companion"]["passed"] is True
        and not outcome["validate"]["validators"]
        and not outcome["companion"]["failures"]
    )


def remove_declared_text(
    path: str,
    outcome: Mapping[str, Any],
    transforms: Sequence[Transform],
) -> tuple[dict[str, Any], dict[str, set[str]]]:
    """Return the outcome with declared text deleted, and what was deleted.

    The second value maps each transform that deleted text to the distinct
    texts it deleted. Every transform is judged on the measured message as
    the verifier wrote it, never on the result of another transform. A
    transform may delete one piece of text at the end of a message that
    starts with its literal ``applies_to`` prefix, without a line break
    unless it declares ``multiline``, and at most one transform may touch a
    message. Raises ``RestateRefused`` for any other match: the declaration
    is wider than what it says.
    """
    result = copy.deepcopy(dict(outcome))
    deleted: dict[str, set[str]] = {}

    def reduce(text: str) -> str:
        matching = [t for t in transforms if t.delete.search(text) is not None]
        if not matching:
            return text
        if len(matching) > 1:
            raise RestateRefused(
                f"{path}: transforms {', '.join(t.name for t in matching)} match "
                f"one message: {text[:200]!r}"
            )
        transform = matching[0]
        if not text.startswith(transform.applies_to):
            raise RestateRefused(
                f"{path}: transform {transform.name} deletes text in a message "
                f"outside its declared family: {text[:200]!r}"
            )
        matches = list(transform.delete.finditer(text))
        if (
            len(matches) != 1
            or matches[0].end() != len(text)
            or matches[0].start() == matches[0].end()
        ):
            raise RestateRefused(
                f"{path}: transform {transform.name} does not delete exactly one "
                f"piece of text at the end of the message: {text[:200]!r}"
            )
        removed = text[matches[0].start() :]
        if not transform.multiline and LINE_BREAK_RE.search(removed) is not None:
            raise RestateRefused(
                f"{path}: transform {transform.name} deletes text with a line "
                "break and does not declare multiline"
            )
        if transform.ends_with is not None and not removed.endswith(
            transform.ends_with
        ):
            raise RestateRefused(
                f"{path}: transform {transform.name} deletes text that does not "
                f"end with its declared ends_with: {removed[-200:]!r}"
            )
        if (
            transform.max_deleted_chars is not None
            and len(removed) > transform.max_deleted_chars
        ):
            raise RestateRefused(
                f"{path}: transform {transform.name} deletes {len(removed)} "
                f"characters, above its declared max_deleted_chars"
            )
        reduced = text[: matches[0].start()]
        if not reduced.strip() or len(reduced) < len(transform.applies_to):
            raise RestateRefused(
                f"{path}: transform {transform.name} deletes a whole message"
            )
        deleted.setdefault(transform.name, set()).add(removed)
        return reduced

    for text in _outcome_texts(outcome):
        for transform in transforms:
            if transform.delete.search(text) is not None:
                raise RestateRefused(
                    f"{path}: transform {transform.name} matches companion-test "
                    f"text, which is outside every declared family: {text[:200]!r}"
                )
    for validator in result["validate"]["validators"].values():
        if validator["error"] is not None:
            validator["error"] = reduce(validator["error"])
        validator["issues"] = sorted(reduce(issue) for issue in validator["issues"])
    return result, deleted


def _report_files(inputs: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            found = sorted(
                p
                for p in item.rglob("*.json")
                if p.is_file() and p.name != RUN_IDENTITY_FILE
            )
            if not found:
                raise RestateRefused(
                    f"{item.name}: the directory holds no .json report"
                )
            files.extend(found)
        elif item.is_file():
            files.append(item)
        else:
            raise RestateRefused(f"{item.name}: audit report not found")
    if not files:
        raise RestateRefused("no audit report was given")
    return files


RUN_IDENTITY_FILE = "run-identity.json"
# Fields that all report directories of one run must agree on. The last two
# are optional in the file; when one directory has them, all must, equal.
RUN_IDENTITY_KEYS = ("repository", "run_id", "head_sha")
RUN_IDENTITY_OPTIONAL_KEYS = ("github_sha", "verifier_ref")


def _run_identity(file: Path) -> dict[str, str] | None:
    """What the report's directory says about its CI run, if anything.

    The shared validator writes ``run-identity.json`` beside the report in
    the same job, so it is a label, not evidence: it tells reports of
    different runs apart when nobody forged it. The gate for a restate is the
    audit of the ledger change itself.
    """
    identity_file = file.parent / RUN_IDENTITY_FILE
    if not identity_file.is_file():
        return None
    try:
        if identity_file.stat().st_size > 65_536:
            raise ValueError("too large")
        identity = json.loads(identity_file.read_bytes().decode("utf-8"))
        values = {key: identity[key] for key in RUN_IDENTITY_KEYS}
        for key in (*RUN_IDENTITY_OPTIONAL_KEYS, "run_attempt", "shard"):
            if key in identity:
                values[key] = identity[key]
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        raise RestateRefused(
            f"{file.parent.name}/{RUN_IDENTITY_FILE} is not a run identity"
        ) from error
    if not all(isinstance(value, str) and value for value in values.values()):
        raise RestateRefused(
            f"{file.parent.name}/{RUN_IDENTITY_FILE} is not a run identity"
        )
    return values


def _same_run(identity: dict[str, str] | None) -> tuple[Any, ...] | None:
    if identity is None:
        return None
    keys = (*RUN_IDENTITY_KEYS, *RUN_IDENTITY_OPTIONAL_KEYS)
    return tuple(identity.get(key) for key in keys)


def load_audit_records(
    files: Sequence[Path], run: dict[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """Read active-waiver records of the reports of ONE audit run.

    ``run``, when given, receives ``identity`` (the agreed run identity, or
    None), ``attempts`` (the distinct run attempts the directories name) and
    ``report_sha256`` (the sha256 of each report's bytes as parsed).

    The reports must describe one run: the same root, ledger name and scope;
    either one unpartitioned report, or one report for each partition of one
    partition plan (same count and total, every index once, each report
    naming its own partition key, the results adding up to the plan's total,
    the same cost table); and, where a report
    directory carries a ``run-identity.json``, the same repository, run,
    head commit, tested commit and verifier in all of them, each naming the
    shard of its own partition (a re-run of some legs gives mixed attempts;
    they are listed, not refused). A report holds no identity of its own, so
    reports without that file are bound only by these structural checks.
    """
    records: dict[str, dict[str, Any]] = {}
    shapes: set[tuple[Any, ...]] = set()
    identities: set[tuple[Any, ...] | None] = set()
    identity: dict[str, str] | None = None
    attempts: set[str] = set()
    report_sha256: list[str] = []
    partitions: dict[int, str] = {}
    partition_keys: set[Any] = set()
    result_total = 0
    for file in files:
        if file.stat().st_size > MAX_INPUT_BYTES:
            raise RestateRefused(f"{file.name}: report exceeds {MAX_INPUT_BYTES} bytes")
        raw = file.read_bytes()
        report_sha256.append(hashlib.sha256(raw).hexdigest())
        try:
            report = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise RestateRefused(
                f"{file.name}: not a JSON audit report: {error}"
            ) from error
        if not isinstance(report, dict) or not isinstance(report.get("results"), list):
            raise RestateRefused(f"{file.name}: not a validation-waivers audit report")
        if report.get("scope") != "full":
            raise RestateRefused(
                f"{file.name}: a restate needs --scope full audit reports"
            )
        partition = report.get("partition")
        if partition is None:
            plan: tuple[Any, ...] = ()
        else:
            if (
                not isinstance(partition, dict)
                or not isinstance(partition.get("index"), int)
                or isinstance(partition.get("index"), bool)
                or not isinstance(partition.get("count"), int)
                or not isinstance(partition.get("total_paths"), int)
                or not 0 <= partition["index"] < partition["count"]
                or not isinstance(partition.get("key"), str)
                or not (
                    partition.get("cost_table_sha256") is None
                    or isinstance(partition.get("cost_table_sha256"), str)
                )
            ):
                raise RestateRefused(f"{file.name}: the partition record is malformed")
            if partition["index"] in partitions:
                raise RestateRefused(
                    f"{file.name}: partition {partition['index']} is also in "
                    f"{partitions[partition['index']]}"
                )
            partitions[partition["index"]] = file.name
            partition_keys.add(partition.get("key"))
            result_total += len(report["results"])
            plan = (
                partition["count"],
                partition["total_paths"],
                partition.get("cost_table_sha256"),
            )
        root, waivers = report.get("root"), report.get("waivers")
        if not isinstance(root, str) or not isinstance(waivers, str):
            raise RestateRefused(f"{file.name}: the report names no root or ledger")
        shapes.add((root, waivers, plan))
        identity = _run_identity(file)
        identities.add(_same_run(identity))
        if identity is not None:
            if "run_attempt" in identity:
                attempts.add(identity["run_attempt"])
            if (
                partition is not None
                and "shard" in identity
                and identity["shard"] != partition["key"]
            ):
                raise RestateRefused(
                    f"{file.name}: the run identity names shard {identity['shard']}, "
                    f"the report is of partition {partition['key']}"
                )
        if len(shapes) > 1 or len(identities) > 1:
            raise RestateRefused(
                f"{file.name}: the reports are not of one audit run (root, ledger, "
                "partition plan or run identity differs)"
            )
        for record in report["results"]:
            if not isinstance(record, dict) or not isinstance(record.get("path"), str):
                raise RestateRefused(f"{file.name}: a result has no path")
            path = record["path"]
            if record.get("kind") != "active":
                continue
            if record.get("unverified_discrepancy"):
                raise RestateRefused(
                    f"{path}: the audit could not verify this result (systemic "
                    "discrepancy); measure again"
                )
            if path in records:
                raise RestateRefused(f"{path}: two reports hold this module")
            records[path] = record
    plan = next(iter(shapes))[2] if shapes else ()
    if plan:
        count, total, _cost_table = plan
        if sorted(partitions) != list(range(count)):
            raise RestateRefused(
                f"the reports cover {len(partitions)} of {count} audit partitions"
            )
        if len(files) != count or len(partition_keys) != count:
            raise RestateRefused(
                "the reports are not one for each audit partition, each with its "
                "own partition key"
            )
        if result_total != total:
            raise RestateRefused(
                f"the reports hold {result_total} results, the partition plan "
                f"names {total} waiver paths"
            )
    elif len(files) != 1:
        raise RestateRefused("more than one unpartitioned audit report was given")
    if run is not None:
        run["identity"] = (
            None
            if identity is None
            else {
                k: v for k, v in identity.items() if k not in ("run_attempt", "shard")
            }
        )
        run["attempts"] = sorted(attempts)
        run["report_sha256"] = report_sha256
    return records


def plan_restate(
    ledger: ValidationWaiverSet,
    records: Mapping[str, Mapping[str, Any]],
    transforms: Sequence[Transform],
) -> RestatePlan:
    """Classify every active ledger record; raise when the inputs do not bind."""
    active = sorted(path for path, entry in ledger.entries.items() if entry.active)
    missing = [path for path in active if path not in records]
    if missing:
        raise RestateRefused(
            f"{len(missing)} active record(s) have no audit result, for example "
            + ", ".join(missing[:5])
        )
    unknown = sorted(set(records) - set(active))
    if unknown:
        raise RestateRefused(
            f"{len(unknown)} audit result(s) name no active ledger record, for "
            "example " + ", ".join(unknown[:5])
        )
    same: list[str] = []
    restated: list[Restated] = []
    retired: list[str] = []
    left: list[tuple[str, str]] = []
    deletions: dict[str, int] = {transform.name: 0 for transform in transforms}
    deleted_text: dict[str, dict[str, list[str]]] = {t.name: {} for t in transforms}
    for path in active:
        entry = ledger.entries[path]
        record = records[path]
        expected = record.get("expected_fingerprint")
        measured = record.get("fingerprint")
        passed = record.get("passed")
        if expected != entry.active.fingerprint:
            raise RestateRefused(
                f"{path}: the audit expected {expected}, the ledger holds "
                f"{entry.active.fingerprint}; the reports were not measured "
                "against this ledger"
            )
        if (
            not isinstance(passed, bool)
            or not isinstance(measured, str)
            or FINGERPRINT_RE.fullmatch(measured) is None
        ):
            raise RestateRefused(f"{path}: the audit result holds no measured failure")
        outcome = _check_outcome_shape(path, record.get("outcome"))
        if fingerprint_canonical_outcome(outcome) != measured:
            raise RestateRefused(
                f"{path}: the reported outcome does not hash to the reported "
                "fingerprint"
            )
        if passed != outcome_passed(outcome):
            # ``passed`` is outside the hash. Only the hashed outcome decides.
            raise RestateRefused(
                f"{path}: the audit result's passed flag contradicts its outcome"
            )
        reduced, deleted = remove_declared_text(path, outcome, transforms)
        used = tuple(sorted(deleted))
        if passed:
            if entry.pending is None:
                retired.append(path)
            else:
                left.append(
                    (path, "the module passes and the entry has a pending record")
                )
            continue
        if measured == expected:
            same.append(path)
            continue
        if entry.pending is not None:
            left.append(
                (path, "the fingerprint drifted and the entry has a pending record")
            )
            continue
        if not used:
            left.append(
                (path, "the fingerprint drifted and no declared text is present")
            )
            continue
        if fingerprint_canonical_outcome(reduced) != expected:
            left.append(
                (
                    path,
                    "with the declared text removed the failure does not hash to "
                    "the active fingerprint: a finding was added, removed or "
                    "changed in undeclared text",
                )
            )
            continue
        restated.append(Restated(path, expected, measured, used))
        for name, texts in deleted.items():
            deletions[name] += 1
            for text in texts:
                deleted_text[name].setdefault(text, []).append(path)
    return RestatePlan(
        tuple(same),
        tuple(restated),
        tuple(retired),
        tuple(left),
        deletions,
        {
            name: {text: tuple(paths) for text, paths in texts.items()}
            for name, texts in deleted_text.items()
        },
    )


_ENTRY_KEY_RE = re.compile(
    r"^  (?:\"((?:[^\"\\]|\\.)*)\"|'([^']*)'|([^\s\"'#][^:]*?))\s*:\s*(?:#.*)?$"
)


def _entry_spans(lines: Sequence[str]) -> dict[str, tuple[int, int]]:
    """Line span [start, end) of each two-space-indented ledger entry."""
    starts: list[tuple[str, int]] = []
    boundaries: list[int] = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent > 2:
            continue
        boundaries.append(index)
        match = _ENTRY_KEY_RE.match(line.rstrip("\n"))
        if indent == 2 and match:
            try:
                # The key as YAML reads it (escapes of quoted scalars included).
                parsed = yaml.safe_load(line)
            except yaml.YAMLError:
                continue
            if isinstance(parsed, dict) and len(parsed) == 1:
                key = next(iter(parsed))
                if isinstance(key, str):
                    starts.append((key, index))
    spans: dict[str, tuple[int, int]] = {}
    for key, start in starts:
        later = [b for b in boundaries if b > start]
        end = later[0] if later else len(lines)
        if key in spans:
            raise RestateRefused(f"{key}: the ledger text names this entry twice")
        spans[key] = (start, end)
    return spans


def rewrite_ledger(raw: bytes, plan: RestatePlan) -> bytes:
    """Apply the plan to the ledger text, keeping every other byte."""
    lines = raw.decode("utf-8").splitlines(keepends=True)
    spans = _entry_spans(lines)
    drop: set[int] = set()
    for item in plan.restated:
        if item.path not in spans:
            raise RestateRefused(f"{item.path}: entry not found in the ledger text")
        start, end = spans[item.path]
        hits = [
            index
            for index in range(start + 1, end)
            if re.match(r"^\s+fingerprint:\s", lines[index])
            and item.old in lines[index]
        ]
        if len(hits) != 1 or lines[hits[0]].count(item.old) != 1:
            raise RestateRefused(
                f"{item.path}: the ledger text does not hold the active "
                "fingerprint on exactly one line"
            )
        lines[hits[0]] = lines[hits[0]].replace(item.old, item.new)
    for path in plan.retired:
        if path not in spans:
            raise RestateRefused(f"{path}: entry not found in the ledger text")
        start, end = spans[path]
        # Only the entry's own lines: a comment or blank line after its last
        # field may belong to what follows, and stays.
        while end > start + 1 and (
            not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")
        ):
            end -= 1
        drop.update(range(start, end))
    return "".join(
        line for index, line in enumerate(lines) if index not in drop
    ).encode("utf-8")


def intended_ledger(
    ledger: ValidationWaiverSet, plan: RestatePlan
) -> dict[str, WaiverEntry]:
    entries = dict(ledger.entries)
    for item in plan.restated:
        entry = entries[item.path]
        entries[item.path] = replace(
            entry, active=replace(entry.active, fingerprint=item.new)
        )
    for path in plan.retired:
        del entries[path]
    return entries


def _load_ledger(raw: bytes, *, label: str) -> ValidationWaiverSet:
    try:
        return load_validation_waivers_bytes(
            raw, source=label, allow_expired=True, require_paths=False
        )
    except ValidationWaiverError as error:
        raise RestateRefused(f"{label}: {error}") from error


def restate(
    ledger_raw: bytes,
    records: Mapping[str, Mapping[str, Any]],
    transforms: Sequence[Transform],
) -> tuple[RestatePlan, bytes]:
    """Plan the restate and return the proven output ledger bytes."""
    ledger = _load_ledger(ledger_raw, label="ledger")
    plan = plan_restate(ledger, records, transforms)
    if plan.retired and len(plan.retired) == len(ledger.entries):
        raise RestateRefused(
            "every entry of the ledger would be retired; the ledger text cannot "
            "be rewritten to an empty section by this command"
        )
    out_raw = rewrite_ledger(ledger_raw, plan)
    head = _load_ledger(out_raw, label="restated ledger")
    if dict(head.entries) != intended_ledger(ledger, plan):
        raise RestateRefused(
            "the rewritten ledger text does not parse to exactly the proven changes"
        )
    issues = verifier_restate_transition_issues(ledger, head)
    if issues:
        raise RestateRefused(
            "the rewritten ledger is not a legal verifier restate: " + str(issues[0])
        )
    return plan, out_raw


def proof_summary(
    plan: RestatePlan,
    transforms: Sequence[Transform],
    *,
    ledger_sha256: str,
    inputs: Mapping[str, Any],
) -> str:
    """The proof summary. ``inputs`` binds it to the bytes the run read."""
    from axiom_encode import __version__

    identity = inputs.get("identity")
    lines = [
        "# Waiver restate: proof summary",
        "",
        "Rule: a fingerprint is restated only when the measured failure, with the",
        "declared text deleted, hashes to the active fingerprint of the ledger",
        f"({OUTCOME_SCHEMA}). No other record changes.",
        "",
        "| Result | Records |",
        "|---|---:|",
        f"| unchanged | {len(plan.same)} |",
        f"| restated (proven) | {len(plan.restated)} |",
        f"| retired (module passes) | {len(plan.retired)} |",
        f"| left for single approval | {len(plan.left)} |",
        "",
        f"validation_waiver_set_sha256 of the restated ledger: `{ledger_sha256}`",
        "",
        "## Inputs (rerun the command on these bytes to get the same ledger)",
        "",
        f"- axiom-encode version: `{__version__}`",
        f"- input ledger sha256: `{inputs['ledger_sha256']}`",
        f"- transforms file sha256: `{inputs['transforms_sha256']}`",
        f"- audit reports: {inputs['report_count']}, digest `{inputs['reports_sha256']}`"
        " (sha256 over the sorted sha256 of each report file)",
        f"- deleted-text file sha256: `{inputs['deleted_text_sha256']}`",
    ]
    if identity is None:
        lines.append(
            "- run identity: none (the reports are bound by their structure only)"
        )
    else:
        lines += [f"- run {key}: `{identity[key]}`" for key in sorted(identity)]
        for key, label in (
            ("verifier_ref", "verifier"),
            ("github_sha", "tested commit"),
        ):
            if key not in identity:
                lines.append(f"- {label}: not named")
        lines.append(
            "- run attempts: "
            + (", ".join(inputs.get("attempts") or []) or "not named")
        )
    lines += ["", "## Declared transforms", ""]
    for transform in transforms:
        distinct = plan.deleted_text.get(transform.name, {})
        lines += [
            f"- `{transform.name}` ({transform.reference}): text deleted in "
            f"{plan.deletions.get(transform.name, 0)} restated record(s), "
            f"{len(distinct)} distinct deleted text(s), longest "
            f"{max((len(text) for text in distinct), default=0)} characters "
            "(each one is in the deleted-text file)",
            f"  - applies_to (literal prefix): `{transform.applies_to}`",
            f"  - delete: `{transform.delete.pattern}`",
            f"  - multiline: {'yes' if transform.multiline else 'no'}",
            f"  - ends_with: {transform.ends_with!r}",
            f"  - max_deleted_chars: {transform.max_deleted_chars}",
        ]
    lines += ["", "## Left for single approval", ""]
    lines += [f"- `{path}`: {why}" for path, why in plan.left] or ["- none"]
    lines += ["", "## Retired (module passes)", ""]
    lines += [f"- `{path}`" for path in plan.retired] or ["- none"]
    lines += ["", "## Restated (path, old, new, transforms)", ""]
    lines += [
        f"- `{item.path}` `{item.old}` -> `{item.new}` ({', '.join(item.transforms)})"
        for item in plan.restated
    ] or ["- none"]
    return "\n".join(lines) + "\n"


def deleted_text_document(plan: RestatePlan) -> bytes:
    """Every distinct text the run deleted, for review against the declarations."""
    document = {
        "schema": "axiom-encode/waiver-restate-deleted-text/v1",
        "transforms": {
            name: [
                {"text": text, "restated_records": len(paths), "paths": list(paths)}
                for text, paths in sorted(texts.items())
            ]
            for name, texts in sorted(plan.deleted_text.items())
        },
    }
    return (
        json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def add_restate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--audit-json",
        type=Path,
        action="append",
        required=True,
        help=(
            "A --scope full 'validation-waivers audit --json' report of the new "
            "verifier, or a directory of them (repeatable)"
        ),
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        required=True,
        help="The waiver ledger the reports were measured against",
    )
    parser.add_argument(
        "--transforms",
        type=Path,
        required=True,
        help=f"Declared text transforms ({TRANSFORMS_SCHEMA})",
    )
    parser.add_argument(
        "--out-ledger",
        type=Path,
        required=True,
        help="Where to write the restated ledger",
    )
    parser.add_argument(
        "--summary", type=Path, required=True, help="Where to write the proof summary"
    )
    parser.add_argument(
        "--deleted-text",
        type=Path,
        required=True,
        help="Where to write every distinct deleted text (JSON), for review",
    )
    parser.add_argument(
        "--expect-run-id",
        help="Refuse unless every report directory names this CI run id",
    )
    parser.add_argument(
        "--expect-head-sha",
        help="Refuse unless every report directory names this head commit",
    )
    parser.add_argument(
        "--expect-verifier-ref",
        help="Refuse unless every report directory names this verifier commit",
    )


def _write_all(outputs: Sequence[tuple[Path, bytes]]) -> None:
    """Write every output or none: temporary files first, then the renames."""
    staged: list[tuple[Path, Path]] = []
    for target, _data in outputs:
        # A rename onto a directory fails after earlier renames were done.
        if target.is_dir() or not target.parent.is_dir():
            raise RestateRefused(
                f"{target.name}: an output path is a directory or has no directory"
            )
    try:
        for target, data in outputs:
            temporary = target.with_name(f".{target.name}.restate-{os.getpid()}.tmp")
            temporary.write_bytes(data)
            staged.append((temporary, target))
        for temporary, target in staged:
            os.replace(temporary, target)
    finally:
        for temporary, _target in staged:
            if temporary.exists():
                temporary.unlink()


def run_restate(args: argparse.Namespace) -> int:
    try:
        out_paths = (args.out_ledger, args.summary, args.deleted_text)
        if len({path.resolve() for path in out_paths}) != len(out_paths):
            raise RestateRefused("two output paths are the same file")
        report_files = _report_files(args.audit_json)
        protected = [args.ledger, args.transforms, *report_files]
        protected += [file.parent / RUN_IDENTITY_FILE for file in report_files]
        for output in out_paths:
            for existing in protected:
                # samefile also catches a hard link to an input.
                if (
                    output.exists()
                    and existing.exists()
                    and os.path.samefile(output, existing)
                ) or output.resolve() == existing.resolve():
                    raise RestateRefused(
                        "an output path is also an input (ledger, transforms, "
                        "audit report or run identity)"
                    )
        transforms_raw = args.transforms.read_bytes()
        transforms = parse_transforms(transforms_raw)
        run: dict[str, Any] = {}
        records = load_audit_records(report_files, run)
        identity = run.get("identity")
        for option, key in (
            (args.expect_run_id, "run_id"),
            (args.expect_head_sha, "head_sha"),
            (args.expect_verifier_ref, "verifier_ref"),
        ):
            if option is not None and (identity is None or identity.get(key) != option):
                raise RestateRefused(
                    f"the reports do not name the expected {key.replace('_', ' ')}"
                )
        ledger_raw = args.ledger.read_bytes()
        plan, out_raw = restate(ledger_raw, records, transforms)
        deleted_raw = deleted_text_document(plan)
        ledger_sha256 = hashlib.sha256(out_raw).hexdigest()
        # The digests of the bytes that were parsed, not of a second read.
        report_digests = sorted(run["report_sha256"])
        summary = proof_summary(
            plan,
            transforms,
            ledger_sha256=ledger_sha256,
            inputs={
                "ledger_sha256": hashlib.sha256(ledger_raw).hexdigest(),
                "transforms_sha256": hashlib.sha256(transforms_raw).hexdigest(),
                "report_count": len(report_files),
                "reports_sha256": hashlib.sha256(
                    "\n".join(report_digests).encode("ascii")
                ).hexdigest(),
                "deleted_text_sha256": hashlib.sha256(deleted_raw).hexdigest(),
                "identity": identity,
                "attempts": run.get("attempts"),
            },
        )
        _write_all(
            [
                (args.out_ledger, out_raw),
                (args.deleted_text, deleted_raw),
                (args.summary, summary.encode("utf-8")),
            ]
        )
    except (RestateRefused, OSError) as error:
        print(f"validation-waivers restate: refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    print(
        json.dumps(
            {
                "unchanged": len(plan.same),
                "restated": len(plan.restated),
                "retired": len(plan.retired),
                "left_for_single_approval": [path for path, _ in plan.left][
                    :MAX_LISTED
                ],
                "left_count": len(plan.left),
                "deletions": dict(plan.deletions),
                "distinct_deleted_texts": {
                    name: len(texts) for name, texts in plan.deleted_text.items()
                },
                "run_identity": identity,
                "validation_waiver_set_sha256": ledger_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return EXIT_LEFT_FOR_APPROVAL if plan.left else EXIT_PROVEN
