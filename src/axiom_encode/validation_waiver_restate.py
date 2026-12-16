"""Restate waiver fingerprints after a verifier change that only added text.

A validation waiver fingerprint (``rulespec-validation-failure/v1``) hashes the
full text of each finding. When a new verifier version appends a sentence to a
finding message, every waived module that shows that finding gets a new
fingerprint, although its failure is the same failure. A verifier switch may
restate such fingerprints (``verifier_restate_transition_issues``), and the
audit of that switch then checks each restated value against what the running
verifier observes. This command prepares that restate and proves, record by
record, that nothing but declared text changed.

Input:

* the reports of ``validation-waivers audit --json`` that the new verifier
  wrote against the protected-base ledger (one file for each audit partition);
* that ledger;
* a file of declared text transforms.

A transform names one family of finding messages (``applies_to``, a regular
expression matched at the start of a message) and the text the new verifier
adds to it (``delete``, a regular expression). A transform can only delete
text. It never rewrites a message, so it cannot turn one finding into another
by writing new words.

Proof for one record (the v1 hash-equality proof): the measured failure, with
the declared text deleted, must hash to the active fingerprint of the ledger.
The hash covers every validator, every finding and the companion-test result,
so an added finding, a removed finding or any other changed text makes the
proof fail. Such a record is not restated. It is listed for a single approval.

The run as a whole is refused, and nothing is written, when

* a report record does not hash to its own fingerprint, or two reports
  disagree about one module;
* the reports were not measured against this ledger, or do not cover every
  active record of it;
* a transform deletes text in a message outside its declared family (the
  transform is wider than its declaration), or deletes a whole message, or can
  match the empty string.

Output: a copy of the ledger in which only proven fingerprints changed and
active-only records of modules that now pass are removed, a proof summary, and
the sha256 of the restated ledger (``validation_waiver_set_sha256``). The
output ledger is accepted only if it parses to exactly the intended change and
is a legal verifier restate of the input ledger. The command changes no input
file and has no option that skips a check.

Limit: a reworded message (changed, not appended, text) has no deletion that
restores the old text. Records with such a message are left for single
approval.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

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
    applies_to: re.Pattern[str]
    delete: re.Pattern[str]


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
    deletions: Mapping[str, int]


def fingerprint_canonical_outcome(outcome: Mapping[str, Any]) -> str:
    """Fingerprint an already canonical outcome, as ``fingerprint_outcome`` does."""
    data = (
        json.dumps(outcome, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    )
    return "sha256:" + hashlib.sha256(data.encode("utf-8")).hexdigest()


def _compile(raw: object, *, field: str, name: str) -> re.Pattern[str]:
    if not isinstance(raw, str) or not raw:
        raise RestateRefused(f"transform {name}: {field} must be a non-empty string")
    try:
        return re.compile(raw, re.DOTALL)
    except re.error as error:
        raise RestateRefused(
            f"transform {name}: {field} is not a regular expression: {error}"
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
        if not isinstance(item, dict) or set(item) != TRANSFORM_KEYS:
            raise RestateRefused(
                "each transform has exactly the keys "
                + ", ".join(sorted(TRANSFORM_KEYS))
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
        applies_to = _compile(item["applies_to"], field="applies_to", name=name)
        delete = _compile(item["delete"], field="delete", name=name)
        if delete.search("") is not None:
            raise RestateRefused(f"transform {name}: delete can match the empty string")
        if applies_to.match("") is not None:
            raise RestateRefused(f"transform {name}: applies_to matches every message")
        transforms.append(Transform(name, reference, applies_to, delete))
    return tuple(transforms)


def _outcome_texts(outcome: Mapping[str, Any]) -> list[str]:
    """Every free text of one outcome that a deletion must not reach by accident."""
    texts: list[str] = []
    for failure in outcome["companion"]["failures"]:
        for key in ("case", "file", "message"):
            if isinstance(failure.get(key), str):
                texts.append(failure[key])
    return texts


def _check_outcome_shape(path: str, outcome: object) -> Mapping[str, Any]:
    if (
        not isinstance(outcome, dict)
        or set(outcome) != {"schema", "validate", "companion"}
        or outcome["schema"] != OUTCOME_SCHEMA
        or not isinstance(outcome["validate"], dict)
        or not isinstance(outcome["validate"].get("validators"), dict)
        or not isinstance(outcome["companion"], dict)
        or not isinstance(outcome["companion"].get("failures"), list)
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
    if not all(isinstance(item, dict) for item in outcome["companion"]["failures"]):
        raise RestateRefused(f"{path}: companion failures are not {OUTCOME_SCHEMA}")
    return outcome


def remove_declared_text(
    path: str,
    outcome: Mapping[str, Any],
    transforms: Sequence[Transform],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Return the outcome with declared text deleted, and the transforms used.

    Raises ``RestateRefused`` when a transform is wider than its declaration.
    """
    result = copy.deepcopy(dict(outcome))
    used: set[str] = set()

    def reduce(text: str) -> str:
        for transform in transforms:
            reduced, count = transform.delete.subn("", text)
            if count == 0:
                continue
            if transform.applies_to.match(text) is None:
                raise RestateRefused(
                    f"{path}: transform {transform.name} deletes text in a message "
                    f"outside its declared family: {text[:200]!r}"
                )
            if not reduced.strip():
                raise RestateRefused(
                    f"{path}: transform {transform.name} deletes a whole message"
                )
            used.add(transform.name)
            text = reduced
        return text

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
    return result, tuple(sorted(used))


def _report_files(inputs: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_dir():
            found = sorted(p for p in item.rglob("*.json") if p.is_file())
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


def load_audit_records(files: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Read active-waiver records of audit reports; refuse inconsistent data."""
    records: dict[str, dict[str, Any]] = {}
    for file in files:
        raw = file.read_bytes()
        if len(raw) > MAX_INPUT_BYTES:
            raise RestateRefused(f"{file.name}: report exceeds {MAX_INPUT_BYTES} bytes")
        try:
            report = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise RestateRefused(
                f"{file.name}: not a JSON audit report: {error}"
            ) from error
        if not isinstance(report, dict) or not isinstance(report.get("results"), list):
            raise RestateRefused(f"{file.name}: not a validation-waivers audit report")
        if report.get("scope", "full") != "full":
            raise RestateRefused(
                f"{file.name}: a restate needs --scope full audit reports"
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
            if path in records and records[path] != record:
                raise RestateRefused(f"{path}: two reports disagree about this module")
            records[path] = record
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
        reduced, used = remove_declared_text(path, outcome, transforms)
        for name in used:
            deletions[name] += 1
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
    return RestatePlan(
        tuple(same), tuple(restated), tuple(retired), tuple(left), deletions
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
            if match.group(1) is not None:
                key = json.loads('"' + match.group(1) + '"')
            else:
                key = match.group(2) if match.group(2) is not None else match.group(3)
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
    plan: RestatePlan, transforms: Sequence[Transform], *, ledger_sha256: str
) -> str:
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
        "## Declared transforms",
        "",
    ]
    for transform in transforms:
        lines += [
            f"- `{transform.name}` ({transform.reference}): "
            f"text deleted in {plan.deletions.get(transform.name, 0)} record(s)",
            f"  - applies_to: `{transform.applies_to.pattern}`",
            f"  - delete: `{transform.delete.pattern}`",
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


def run_restate(args: argparse.Namespace) -> int:
    try:
        outputs = {args.out_ledger.resolve(), args.summary.resolve()}
        inputs = {args.ledger.resolve(), args.transforms.resolve()}
        if len(outputs) != 2 or outputs & inputs:
            raise RestateRefused("an output path is also an input or the other output")
        transforms = parse_transforms(args.transforms.read_bytes())
        records = load_audit_records(_report_files(args.audit_json))
        plan, out_raw = restate(args.ledger.read_bytes(), records, transforms)
    except (RestateRefused, OSError) as error:
        print(f"validation-waivers restate: refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    ledger_sha256 = hashlib.sha256(out_raw).hexdigest()
    args.out_ledger.write_bytes(out_raw)
    args.summary.write_text(
        proof_summary(plan, transforms, ledger_sha256=ledger_sha256), encoding="utf-8"
    )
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
                "validation_waiver_set_sha256": ledger_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return EXIT_LEFT_FOR_APPROVAL if plan.left else EXIT_PROVEN
