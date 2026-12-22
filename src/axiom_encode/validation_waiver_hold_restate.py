"""Restate waiver fingerprints when the encoder-main verifier hold moves.

A rules repository that verifies with encoder main holds one encoder commit
(``encoder_verifier_hold``). A later commit can add a check. A waived module
that the new check also refuses then fails with one more finding, so its
fingerprint changes although its bytes do not. The ledger can only follow in
the change that moves the hold: before it, the held verifier still observes
the old fingerprint, and after it, the audit refuses the ledger.

Such a change carries one record file, ``.axiom/verifier-hold-restate.json``.
For each restated module it names both verifier commits, the digest of the
module and its companion test, both measured outcomes, and the findings that
the new verifier adds. The record proves itself against protected data:

* the base outcome hashes to the fingerprint of the protected-base ledger, so
  it is the failure that was approved;
* the head outcome hashes to the fingerprint of the head ledger, and the waiver
  audit of the same change requires the new verifier to observe that
  fingerprint;
* the head outcome is the base outcome with added findings. A finding that is
  gone, a changed text or a changed companion result is refused;
* the head ledger is the protected-base ledger with exactly the named
  fingerprints replaced, byte for byte.

The audit compares every active record with what the new verifier observes, so
a module that the record omits is refused there, and so is one that the new
verifier does not refuse differently. A module that passes under the new
verifier needs its waiver retired and is not part of this transition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Final

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.corpus_resolver import read_bounded_regular_file
from axiom_encode.validation_waiver_restate import (
    Restated,
    RestatePlan,
    RestateRefused,
    _check_outcome_shape,
    _load_ledger,
    _write_all,
    fingerprint_canonical_outcome,
    outcome_passed,
    rewrite_ledger,
)
from axiom_encode.validation_waivers import DEFAULT_WAIVER_PATH

RECORD_PATH: Final = ".axiom/verifier-hold-restate.json"
RECORD_SCHEMA: Final = "axiom-encode/verifier-hold-restate/v1"
RECORD_BYTES_LIMIT: Final = 16 * 1024 * 1024
WORKFLOW_TOOLCHAIN_PATH: Final = ".axiom/workflow-toolchain.toml"
TOOLCHAIN_PATH: Final = ".axiom/toolchain.toml"
# A hold move may adopt the workflow that knows this record. No other key may
# move: a failure that another pin changes is not a verifier change.
FREE_WORKFLOW_KEYS: Final = frozenset({"encoder_verifier_hold", "shared_workflow_ref"})
# Every file that such a change may hold. The record proves the ledger.
CHANGED_PATHS: Final = frozenset(
    {
        DEFAULT_WAIVER_PATH,
        TOOLCHAIN_PATH,
        WORKFLOW_TOOLCHAIN_PATH,
        RECORD_PATH,
        ".github/workflows/repository-checks.yml",
    }
)

_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_MODULE_KEYS = {
    "path",
    "module_sha256",
    "companion_sha256",
    "base",
    "head",
    "added_findings",
}
_SIDE_KEYS = {"verifier", "fingerprint", "outcome"}

HOLD_RESTATE_INVALID = declare_check(
    "validation-waivers:verifier-restate/hold-record-invalid",
    title="A verifier-hold restate is not proven by its record",
    requires=(
        "A ledger change that rides with a move of the encoder-main verifier hold "
        "restates exactly the modules of its record; each has unchanged bytes and "
        "fails at the new hold with the approved findings and at least one more."
    ),
    why=(
        "A new check can add a finding to a module that a waiver already covers. "
        "Any other ledger change would hide a changed module, a lost finding or "
        "an unmeasured record behind the verifier move."
    ),
    fix=(
        "Measure the waived modules with both held verifiers and write the ledger, "
        "the hold and the record with `axiom-encode validation-waivers hold-restate`. "
        "Submit any other ledger change in its own pull request."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/validation_waiver_hold_restate.py:hold_restate_issues",
)


def _refusal(reason: str) -> ValidationIssue:
    return ValidationIssue(
        f"RuleSpec verifier hold restate is invalid: {reason}",
        check=HOLD_RESTATE_INVALID,
        subject=IssueSubject(field=RECORD_PATH),
    )


def _workflow_table(raw: bytes | None) -> dict[str, Any] | None:
    import tomllib

    try:
        table = tomllib.loads((raw or b"").decode("utf-8")).get("workflow_toolchain")
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    return table if isinstance(table, dict) else None


def verifier_hold_move(
    base_raw: bytes | None, head_raw: bytes | None
) -> tuple[str, str] | None:
    """Return (base hold, head hold) when a change moves only the held verifier."""

    base, head = _workflow_table(base_raw), _workflow_table(head_raw)
    if base is None or head is None:
        return None
    holds = []
    for table in (base, head):
        hold = table.get("encoder_verifier_hold")
        if (
            table.get("encoder_verifier") != "main"
            or not isinstance(hold, str)
            or _COMMIT_RE.fullmatch(hold) is None
        ):
            return None
        holds.append(hold)
    if holds[0] == holds[1]:
        return None
    for key in (set(base) | set(head)) - FREE_WORKFLOW_KEYS:
        if (type(base.get(key)), base.get(key)) != (type(head.get(key)), head.get(key)):
            return None
    return holds[0], holds[1]


def record_bytes(record: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _findings(outcome: Mapping[str, Any]) -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    for name, result in outcome["validate"]["validators"].items():
        found.update((name, issue) for issue in result["issues"])
    return found


def added_findings(
    path: str, base: Mapping[str, Any], head: Mapping[str, Any]
) -> list[dict[str, str]]:
    """Return the findings that ``head`` adds; refuse any other difference."""

    before, after = _findings(base), _findings(head)
    lost = before - after
    if lost:
        raise RestateRefused(
            f"{path}: the new verifier no longer reports a finding that the "
            f"waiver covers: {min(lost)[1]}"
        )
    added = after - before
    if not added:
        raise RestateRefused(f"{path}: the new verifier adds no finding")
    if base["companion"] != head["companion"]:
        raise RestateRefused(f"{path}: the companion test result differs")
    for name, result in head["validate"]["validators"].items():
        # The error of a validator repeats one of its findings, or it is text
        # of its own, which must then be the approved text.
        approved = base["validate"]["validators"].get(name, {}).get("error")
        if result["error"] != approved and result["error"] not in result["issues"]:
            raise RestateRefused(
                f"{path}: the error of validator {name} is no finding of it"
            )
    if set(base["validate"]["validators"]) - set(head["validate"]["validators"]):
        raise RestateRefused(f"{path}: a failing validator is gone")
    return [
        {"validator": name, "finding": finding}
        for name, finding in sorted(added.elements())
    ]


def restated_ledger(
    base_ledger: bytes, changes: Iterable[tuple[str, str, str]]
) -> bytes:
    """The base ledger with exactly the (path, old, new) fingerprints replaced."""

    items = tuple(
        Restated(path=path, old=old, new=new, transforms=())
        for path, old, new in changes
    )
    return rewrite_ledger(base_ledger, RestatePlan((), items, (), (), {}, {}))


def _replace_once(raw: bytes, key: str, old: str, new: str) -> bytes:
    before, after = f'{key} = "{old}"'.encode(), f'{key} = "{new}"'.encode()
    if raw.splitlines().count(before) != 1:
        raise RestateRefused(f"{key} is not on exactly one line")
    return b"".join(
        line.replace(before, after) if line.rstrip(b"\n") == before else line
        for line in raw.splitlines(keepends=True)
    )


def _restated_toolchain(
    toolchain: bytes, *, base_ledger: bytes, head_ledger: bytes
) -> bytes:
    return _replace_once(
        toolchain,
        "validation_waiver_set_sha256",
        hashlib.sha256(base_ledger).hexdigest(),
        hashlib.sha256(head_ledger).hexdigest(),
    )


def toolchain_restates_digest(
    base: bytes, head: bytes, *, base_ledger: bytes, head_ledger: bytes
) -> bool:
    try:
        return head == _restated_toolchain(
            base, base_ledger=base_ledger, head_ledger=head_ledger
        )
    except RestateRefused:
        return False


def _checked_module(raw: object) -> Mapping[str, Any]:
    if not isinstance(raw, dict) or set(raw) != _MODULE_KEYS:
        raise RestateRefused(f"a module entry must hold {sorted(_MODULE_KEYS)}")
    path = raw["path"]
    if not isinstance(path, str) or not path:
        raise RestateRefused("a module path must be text")
    for key in ("module_sha256", "companion_sha256"):
        value = raw[key]
        if value is None and key == "companion_sha256":
            continue
        if not isinstance(value, str) or _DIGEST_RE.fullmatch(value) is None:
            raise RestateRefused(f"{path}: {key} is not a sha256 digest")
    for side in ("base", "head"):
        entry = raw[side]
        if not isinstance(entry, dict) or set(entry) != _SIDE_KEYS:
            raise RestateRefused(f"{path}: {side} must hold {sorted(_SIDE_KEYS)}")
        outcome = _check_outcome_shape(path, entry["outcome"])
        if fingerprint_canonical_outcome(outcome) != entry["fingerprint"]:
            raise RestateRefused(
                f"{path}: the {side} outcome does not hash to its fingerprint"
            )
        if outcome_passed(outcome) or outcome["validate"]["passed"]:
            raise RestateRefused(f"{path}: the {side} outcome is no failure")
    if raw["added_findings"] != added_findings(
        path, raw["base"]["outcome"], raw["head"]["outcome"]
    ):
        raise RestateRefused(f"{path}: added_findings is not the measured difference")
    return raw


def parse_record(raw: bytes) -> list[Mapping[str, Any]]:
    """Return the checked module entries of a canonical record."""

    try:
        record = json.loads(raw.decode("utf-8"))
        # One spelling only: no repeated key and no other layout.
        canonical = record_bytes(record) == raw
    except (ValueError, RecursionError) as error:
        raise RestateRefused(f"{RECORD_PATH} is not JSON: {error}") from error
    if (
        not isinstance(record, dict)
        or set(record) != {"schema", "modules"}
        or record["schema"] != RECORD_SCHEMA
        or not isinstance(record["modules"], list)
        or not record["modules"]
    ):
        raise RestateRefused(f"{RECORD_PATH} is not a {RECORD_SCHEMA} record")
    if not canonical:
        raise RestateRefused(f"{RECORD_PATH} is not in its canonical form")
    modules = [_checked_module(entry) for entry in record["modules"]]
    paths = [entry["path"] for entry in modules]
    if paths != sorted(set(paths)):
        raise RestateRefused(f"{RECORD_PATH} must list each module once, in order")
    return modules


def _companion(path: str) -> str:
    return Path(path).with_suffix("").as_posix() + ".test.yaml"


def hold_restate_issues(
    record_raw: bytes | None,
    *,
    base_ledger: bytes,
    head_ledger: bytes,
    holds: tuple[str, str] | None,
    head_hold: str | None = None,
    read_sides: Iterable[Callable[[str], bytes | None]],
) -> list[ValidationIssue]:
    """Return why a ledger change is not the restate that its record proves.

    ``holds`` is the measured move of the hold; the audit, which does not see
    the base configuration, passes None and only ``head_hold``. ``read_sides``
    read a repository file on each side of the change.
    """

    if record_raw is None:
        return [
            _refusal(
                f"a ledger change with a move of the verifier hold needs {RECORD_PATH}"
            )
        ]
    try:
        modules = parse_record(record_raw)
        ledger = _load_ledger(base_ledger, label="protected-base ledger")
        for entry in modules:
            named = (entry["base"]["verifier"], entry["head"]["verifier"])
            if named != (holds or (named[0], head_hold)):
                raise RestateRefused(
                    f"{entry['path']}: the record names other verifier commits "
                    "than the change of encoder_verifier_hold"
                )
            if _COMMIT_RE.fullmatch(str(named[0])) is None or named[0] == named[1]:
                raise RestateRefused(f"{entry['path']}: the base verifier is invalid")
            # Before any read, so that only the path of a waived module is ever read.
            approved = ledger.entries.get(entry["path"])
            if (
                approved is None
                or approved.active is None
                or approved.active.fingerprint != entry["base"]["fingerprint"]
            ):
                raise RestateRefused(
                    f"{entry['path']}: the base outcome is not the failure that the "
                    "protected-base ledger waives"
                )
            for path, digest in (
                (entry["path"], entry["module_sha256"]),
                (_companion(entry["path"]), entry["companion_sha256"]),
            ):
                for read in read_sides:
                    raw = read(path)
                    actual = None if raw is None else hashlib.sha256(raw).hexdigest()
                    if actual != digest:
                        raise RestateRefused(
                            f"{path}: its bytes are not the measured bytes"
                        )
        expected = restated_ledger(
            base_ledger,
            (
                (e["path"], e["base"]["fingerprint"], e["head"]["fingerprint"])
                for e in modules
            ),
        )
        if expected != head_ledger:
            raise RestateRefused(
                f"{DEFAULT_WAIVER_PATH} is not the protected-base ledger with exactly "
                "the fingerprints of the record replaced"
            )
    except RestateRefused as error:
        return [_refusal(str(error))]
    return []


def guard_hold_restate_issues(
    *,
    at_base: Callable[[str], bytes | None],
    at_head: Callable[[str], bytes | None],
    changed: Iterable[str],
    checkout_ledger_sha256: str,
) -> list[ValidationIssue] | None:
    """Judge a guarded ledger change; None when it does not move the hold."""

    holds = verifier_hold_move(
        at_base(WORKFLOW_TOOLCHAIN_PATH), at_head(WORKFLOW_TOOLCHAIN_PATH)
    )
    if holds is None:
        return None
    ledgers = {
        "base_ledger": at_base(DEFAULT_WAIVER_PATH) or b"",
        "head_ledger": at_head(DEFAULT_WAIVER_PATH) or b"",
    }
    other = sorted(set(changed) - CHANGED_PATHS)
    head_digest = hashlib.sha256(ledgers["head_ledger"]).hexdigest()
    problems = {
        # The digest that the guard uses comes from the checkout. The Git
        # change must authorize that same ledger.
        "the checkout ledger differs from the head Git blob": (
            head_digest != checkout_ledger_sha256
        ),
        "the change cannot also change " + ", ".join(other): bool(other),
        f"{TOOLCHAIN_PATH} may change only its ledger digest": (
            not toolchain_restates_digest(
                at_base(TOOLCHAIN_PATH) or b"",
                at_head(TOOLCHAIN_PATH) or b"",
                **ledgers,
            )
        ),
    }
    issues = [_refusal(text) for text, found in problems.items() if found]
    issues.extend(
        hold_restate_issues(
            at_head(RECORD_PATH), holds=holds, read_sides=(at_base, at_head), **ledgers
        )
    )
    return issues


def record_without_restate() -> ValidationIssue:
    return _refusal(
        f"{RECORD_PATH} may change only with the ledger in a change that moves "
        "encoder_verifier_hold"
    )


def checkout_reader(root: Path) -> Callable[[str], bytes | None]:
    def read(path: str) -> bytes | None:
        target = root / path
        if not target.exists() and not target.is_symlink():
            return None
        return read_bounded_regular_file(
            root, target, label=path, max_bytes=RECORD_BYTES_LIMIT
        )

    return read


def audit_hold_restate_issues(
    root: Path, *, base_ledger: bytes, verifier_commit: str | None
) -> list[ValidationIssue]:
    """Check the record against the head checkout, for the waiver audit."""

    read = checkout_reader(root)
    hold = (_workflow_table(read(WORKFLOW_TOOLCHAIN_PATH)) or {}).get(
        "encoder_verifier_hold"
    )
    if verifier_commit is not None and verifier_commit != hold:
        return [_refusal("the running verifier is not the held verifier of the change")]
    return hold_restate_issues(
        read(RECORD_PATH),
        base_ledger=base_ledger,
        head_ledger=read(DEFAULT_WAIVER_PATH) or b"",
        holds=None,
        head_hold=hold,
        read_sides=(read,),
    )


# --------------------------------------------------------------------------
# Command
# --------------------------------------------------------------------------


def _measurements(files: Iterable[Path]) -> dict[str, Mapping[str, Any]]:
    """Read ``validation-waivers fingerprint --json`` outputs."""

    found: dict[str, Mapping[str, Any]] = {}
    for file in files:
        report = json.loads(file.read_bytes())
        if not isinstance(report, dict) or report.get("success") is not True:
            raise RestateRefused(f"{file.name}: not a successful fingerprint report")
        for row in report["modules"]:
            path = row["path"]
            outcome = _check_outcome_shape(path, row["outcome"])
            if fingerprint_canonical_outcome(outcome) != row["fingerprint"]:
                raise RestateRefused(f"{path}: the outcome is not its fingerprint")
            if found.setdefault(path, row) != row:
                raise RestateRefused(f"{path}: two measurements differ")
    return found


def build_hold_restate(
    root: Path,
    *,
    base_measurements: Iterable[Path],
    head_measurements: Iterable[Path],
    head_hold: str,
) -> dict[str, bytes]:
    """Return the four files of the change, computed from the present checkout."""

    read = checkout_reader(root)
    ledger_raw = read(DEFAULT_WAIVER_PATH) or b""
    workflow_raw = read(WORKFLOW_TOOLCHAIN_PATH) or b""
    base_hold = (_workflow_table(workflow_raw) or {}).get("encoder_verifier_hold")
    if not isinstance(base_hold, str):
        raise RestateRefused(f"{WORKFLOW_TOOLCHAIN_PATH} holds no verifier")
    workflow = _replace_once(
        workflow_raw, "encoder_verifier_hold", base_hold, head_hold
    )
    holds = verifier_hold_move(workflow_raw, workflow)
    if holds is None:
        raise RestateRefused("the hold does not move from one commit to another")

    ledger = _load_ledger(ledger_raw, label=DEFAULT_WAIVER_PATH)
    before, after = _measurements(base_measurements), _measurements(head_measurements)
    unmeasured = sorted(set(ledger.entries) - set(after))
    if unmeasured:
        raise RestateRefused(
            f"{len(unmeasured)} waived modules have no measurement at the new hold, "
            f"first {unmeasured[0]}"
        )
    modules = []
    for path, entry in sorted(ledger.entries.items()):
        measured = after[path]
        if entry.active is None:
            if not measured["passed"]:
                raise RestateRefused(f"{path}: a module with no active waiver fails")
            continue
        if measured["passed"]:
            raise RestateRefused(f"{path}: passes at the new hold; retire its waiver")
        if measured["fingerprint"] == entry.active.fingerprint:
            continue
        if path not in before:
            raise RestateRefused(f"{path}: has no measurement at the present hold")
        if before[path]["fingerprint"] != entry.active.fingerprint:
            raise RestateRefused(
                f"{path}: the measurement at the present hold is not the failure "
                "that the ledger waives"
            )
        module, companion = read(path), read(_companion(path))
        if module is None:
            raise RestateRefused(f"{path}: the module does not exist")
        sides = {
            side: {
                "verifier": hold,
                "fingerprint": row["fingerprint"],
                "outcome": row["outcome"],
            }
            for side, hold, row in (
                ("base", holds[0], before[path]),
                ("head", holds[1], measured),
            )
        }
        modules.append(
            {
                "path": path,
                "module_sha256": hashlib.sha256(module).hexdigest(),
                "companion_sha256": (
                    None if companion is None else hashlib.sha256(companion).hexdigest()
                ),
                **sides,
                "added_findings": added_findings(
                    path, before[path]["outcome"], measured["outcome"]
                ),
            }
        )
    if not modules:
        raise RestateRefused("no waived module fails differently at the new hold")
    record = record_bytes({"schema": RECORD_SCHEMA, "modules": modules})
    head_ledger = restated_ledger(
        ledger_raw,
        (
            (m["path"], m["base"]["fingerprint"], m["head"]["fingerprint"])
            for m in modules
        ),
    )
    issues = hold_restate_issues(
        record,
        base_ledger=ledger_raw,
        head_ledger=head_ledger,
        holds=holds,
        read_sides=(read,),
    )
    if issues:
        raise RestateRefused(issues[0])
    return {
        DEFAULT_WAIVER_PATH: head_ledger,
        TOOLCHAIN_PATH: _restated_toolchain(
            read(TOOLCHAIN_PATH) or b"",
            base_ledger=ledger_raw,
            head_ledger=head_ledger,
        ),
        WORKFLOW_TOOLCHAIN_PATH: workflow,
        RECORD_PATH: record,
    }


def add_hold_restate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, required=True, help="Rules checkout")
    parser.add_argument(
        "--head-hold", required=True, help="New encoder_verifier_hold commit"
    )
    for side, text in (("base", "present"), ("head", "new")):
        parser.add_argument(
            f"--{side}-measurement",
            dest=f"{side}_measurements",
            type=Path,
            action="append",
            required=True,
            help=(
                "`validation-waivers fingerprint --json` output of the verifier at "
                f"the {text} hold (repeatable)"
            ),
        )


def run_hold_restate(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    files = build_hold_restate(
        root,
        base_measurements=args.base_measurements,
        head_measurements=args.head_measurements,
        head_hold=args.head_hold,
    )
    _write_all([(root / path, raw) for path, raw in files.items()])
    for entry in json.loads(files[RECORD_PATH])["modules"]:
        for item in entry["added_findings"]:
            print(f"{entry['path']}: {item['validator']}: {item['finding']}")
    return 0
