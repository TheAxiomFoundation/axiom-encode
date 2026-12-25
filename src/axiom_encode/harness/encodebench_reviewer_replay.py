"""Reviewer replays: a reviewer on stored modules whose right answer is known.

A replay makes no encoder attempt, so it has its own record, one per call
(``axiom-encode/encodebench-reviewer-replay/v1``). The known cases stand in an
index by digest (``axiom-encode/encodebench-reviewer-cases/v1``); the modules and
texts stay in the kit. A finished reviewer kit is this folder::

    units.jsonl                      unit, citation, reps, digests of its files
    units/<unit>/surrounding.json    read when units.jsonl does not say "incomplete"
    src.sha256                       digest (or list of digests) of the reviewer's source
    results/<backend>.jsonl          one line per call
    reader/KEY-<backend>.json        line id -> [unit, arm, rep]
    reader/<backend>/SCORES.tsv      blind reading of each "no": the known fault?

A unit of the kit is a case when its module, tests and source are those of the
case. The surrounding text belongs to the call: another reviewer may see more.
Nothing here calls a model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from axiom_encode.harness.encodebench_check_cases import _yaml
from axiom_encode.harness.encodebench_starts import is_calendar_date
from axiom_encode.harness.encodebench_stats import mcnemar_exact_p, wilson_interval

CASES_SCHEMA = "axiom-encode/encodebench-reviewer-cases/v1"
RECORD_SCHEMA = "axiom-encode/encodebench-reviewer-replay/v1"

KNOWN_BAD, KNOWN_GOOD = "known_bad", "known_good"
YES, NO, ERROR, VOID = "yes", "no", "error", "void"
#: How a case was found. A case found through a reviewer's answer compares two
#: reviewers; it says nothing about how often a reviewer is wrong.
REVIEWER_ANSWER, INDEPENDENT = "reviewer_answer", "independent"

_FILES = {
    "module_sha256": "module.yaml",
    "tests_sha256": "module.test.yaml",
    "source_sha256": "source.txt",
}
#: The neighbour text that the reviewer saw. It differs between reviewers, so it
#: stands in the record and not in the case.
_SURROUNDING = "surrounding.json"
_HEX64 = re.compile(r"[0-9a-f]{64}")
#: What the blind reader said about the reason of a "no" on a known-bad case.
UNCLEAR = "unclear"
_REASONS = {"true": True, "false": False, UNCLEAR: UNCLEAR}


class ReplayError(ValueError):
    """An index, a kit or a record that cannot be used."""


@dataclass(frozen=True)
class ReviewerCase:
    case_id: str
    citation: str
    label: str
    found_by: str
    label_source: Mapping[str, Any]
    digests: Mapping[str, str]


@dataclass
class KitRun:
    """One backend of a kit, on the known cases."""

    records: list[dict[str, Any]]
    #: arm -> case id -> the calls that the kit planned
    planned: dict[str, dict[str, int]]
    #: unit without a case -> arm -> verdicts, so that nothing drops out unseen
    left_out: dict[str, dict[str, Counter]] = field(default_factory=dict)


def _need(condition: Any, where: str, message: str) -> None:
    if not condition:
        raise ReplayError(f"{where}: {message}")


def _keys(value: Any, keys: set[str], where: str) -> Mapping[str, Any]:
    _need(isinstance(value, Mapping), where, "expected a mapping")
    _need(set(value) == keys, where, f"expected exactly the keys {sorted(keys)}")
    return value


def _text(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _amount(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= value < float("inf")
    )


def _check_label_source(value: Any, where: str) -> None:
    value = _keys(value, {"from", "readers", "agree", "read_on"}, where)
    _need(value["from"] == "readers", where, "from: readers")
    _need(_count(value["readers"]) and value["readers"] >= 2, where, "two readers")
    _need(
        _count(value["agree"]) and 2 <= value["agree"] <= value["readers"],
        where,
        "agree: two readers or more, and not more than all",
    )
    _need(is_calendar_date(value["read_on"]), where, "read_on: a date")


def _check_case(value: Mapping[str, Any], where: str) -> None:
    _need(_text(value["id"]) and _text(value["citation"]), where, "id and citation")
    _need(value["label"] in (KNOWN_BAD, KNOWN_GOOD), where, "label: known_bad or _good")
    _need(
        value["found_by"] in (REVIEWER_ANSWER, INDEPENDENT),
        where,
        f"found_by: {REVIEWER_ANSWER} or {INDEPENDENT}",
    )
    _check_label_source(value["labels"], f"{where}: labels")


def load_cases(path: Path) -> tuple[ReviewerCase, ...]:
    data = _keys(
        _yaml(Path(path).read_text(encoding="utf-8"), str(path)),
        {"schema", "cases"},
        str(path),
    )
    _need(data["schema"] == CASES_SCHEMA, str(path), f"schema is not {CASES_SCHEMA}")
    _need(isinstance(data["cases"], list) and data["cases"], str(path), "no cases")
    cases = []
    for number, value in enumerate(data["cases"], start=1):
        where = f"{path}: case {number}"
        value = _keys(
            value, {"id", "citation", "label", "found_by", "inputs", "labels"}, where
        )
        _check_case(value, where)
        digests = _keys(value["inputs"], set(_FILES), f"{where}: inputs")
        _need(all(map(_sha, digests.values())), where, "inputs: three sha256")
        cases.append(
            ReviewerCase(
                value["id"],
                value["citation"],
                value["label"],
                value["found_by"],
                value["labels"],
                dict(digests),
            )
        )
    _need(len({c.case_id for c in cases}) == len(cases), str(path), "repeated id")
    inputs = {tuple(sorted(c.digests.items())) for c in cases}
    _need(len(inputs) == len(cases), str(path), "two cases have the same files")
    return tuple(cases)


def validate_record(record: Any) -> None:
    where = "reviewer replay record"
    record = _keys(
        record,
        {
            "schema",
            "case",
            "inputs",
            "reviewer",
            "run_id",
            "arm",
            "rep",
            "attempt",
            "verdict",
            "score",
            "reason_match",
            "tokens",
            "timing",
        },
        where,
    )
    _need(record["schema"] == RECORD_SCHEMA, where, f"schema is not {RECORD_SCHEMA}")
    case = _keys(
        record["case"], {"id", "citation", "label", "found_by", "labels"}, where
    )
    _check_case(case, where)
    views = ("surrounding_sha256", "guidance_sha256")
    names = {*_FILES, *views, "context_incomplete"}
    inputs = _keys(record["inputs"], names, where)
    _need(all(_sha(inputs[name]) for name in _FILES), where, "inputs: three sha256")
    for name in views:
        _need(inputs[name] is None or _sha(inputs[name]), where, f"{name}: a sha256")
    _need(isinstance(inputs["context_incomplete"], bool), where, "context_incomplete")
    reviewer = _keys(
        record["reviewer"],
        {
            "backend",
            "model",
            "code_sha256",
            "prompt_sha256",
            "cli_version",
            "cli_sha256",
        },
        where,
    )
    _need(_sha(reviewer["code_sha256"]), where, "reviewer.code_sha256: a sha256")
    for name in ("prompt_sha256", "cli_sha256"):
        _need(
            reviewer[name] is None or _sha(reviewer[name]), where, f"{name}: a sha256"
        )
    _need(
        reviewer["cli_version"] is None or _text(reviewer["cli_version"]),
        where,
        "cli_version: a text",
    )
    _need(_text(record["run_id"]) and _text(record["arm"]), where, "run_id and arm")
    _need(_count(record["rep"]) and _count(record["attempt"]), where, "rep, attempt")
    verdict, score = record["verdict"], record["score"]
    _need(verdict in (YES, NO, ERROR, VOID), where, f"verdict {verdict!r}")
    if verdict in (YES, NO):
        _need(_amount(score), where, "a verdict needs its score")
        _need(
            _text(reviewer["backend"]) and _text(reviewer["model"]),
            where,
            "a verdict needs the backend and the model that gave it",
        )
        _need(not inputs["context_incomplete"], where, "a cut-off view is void")
    _need(score is None or _amount(score), where, "score: a number")
    reason = record["reason_match"]
    _need(
        reason is None or isinstance(reason, bool) or reason == UNCLEAR,
        where,
        "reason_match: true, false, unclear or null",
    )
    _need(
        reason is None or (verdict == NO and case["label"] == KNOWN_BAD),
        where,
        "reason_match: only for a no on a known-bad case",
    )
    if record["tokens"] is not None:
        tokens = _keys(record["tokens"], {"input", "output"}, where)
        _need(all(map(_amount, tokens.values())), where, "tokens: numbers")
    timing = _keys(record["timing"], {"ended_at", "wall_seconds"}, where)
    _need(_amount(timing["wall_seconds"]), where, "timing.wall_seconds: a number")
    try:
        aware = datetime.fromisoformat(timing["ended_at"]).tzinfo is not None
    except (TypeError, ValueError):
        aware = False
    _need(aware, where, "timing.ended_at: a time with its zone")


def _lines(path: Path) -> list[dict[str, Any]]:
    _need(path.is_file(), path.name, "not in the kit")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _reasons(kit: Path, backend: str, column: str) -> dict[tuple, bool | str]:
    """(unit, arm, rep) -> did the reader find the known fault in this "no"?"""
    key = json.loads((kit / "reader" / f"KEY-{backend}.json").read_text("utf-8"))
    path = kit / "reader" / backend / "SCORES.tsv"
    out: dict[tuple, bool | str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            for name in ("id", column):
                _need(row.get(name) is not None, path.name, f"no column {name}")
            _need(row["id"] in key, path.name, f"the key has no line {row['id']}")
            answer = row[column].strip().lower()
            _need(answer in _REASONS, path.name, f"{row['id']}: true, false or unclear")
            cell = tuple(key[row["id"]])
            _need(cell not in out, path.name, f"{row['id']} stands twice")
            out[cell] = _REASONS[answer]
    return out


def _code_digest(kit: Path) -> str:
    """The kit's own digest of the reviewer's source, or the digest of its list."""
    raw = (kit / "src.sha256").read_bytes()
    text = raw.decode("utf-8").strip()
    return text if _sha(text) else hashlib.sha256(raw).hexdigest()


def _incomplete(kit: Path, unit: Mapping[str, Any]) -> bool:
    """Was the view cut off? From the unit's line, else from its stored view."""
    if "incomplete" in unit:
        return bool(unit["incomplete"])
    path = kit / "units" / unit["unit"] / _SURROUNDING
    where = f"unit {unit['unit']}"
    _need(path.is_file(), where, "nothing says whether its view was cut off")
    raw = path.read_bytes()
    _need(
        hashlib.sha256(raw).hexdigest() == unit["sha256"].get(_SURROUNDING),
        where,
        f"{_SURROUNDING} is another file than the kit names",
    )
    view = json.loads(raw)
    _need("incomplete" in view, where, "nothing says whether its view was cut off")
    return bool(view["incomplete"])


def _zone(value: Any) -> Any:
    """``+0100`` as ``+01:00``, the form that every reader of ISO times takes."""
    if not isinstance(value, str):
        return value
    return re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", value)


def _units(kit: Path) -> dict[str, dict[str, Any]]:
    """The kit's units, each with the calls that it planned: one number or by arm."""
    units: dict[str, dict[str, Any]] = {}
    for number, unit in enumerate(_lines(kit / "units.jsonl"), start=1):
        missing = sorted({"unit", "citation", "sha256"} - set(unit))
        _need(not missing, "units.jsonl", f"line {number} lacks {missing}")
        _need(isinstance(unit["sha256"], Mapping), "units.jsonl", "sha256: by file")
        name = unit["unit"]
        _need(name not in units, "units.jsonl", f"{name} stands twice")
        reps = unit.get("reps")
        counts = list(reps.values()) if isinstance(reps, Mapping) else [reps]
        _need(
            all(n == 0 or _count(n) for n in counts),
            "units.jsonl",
            f"{name}: reps is the number of calls, or that number for each arm",
        )
        units[name] = unit
    return units


_ROW = {
    "unit",
    "arm",
    "rep",
    "attempt",
    "score",
    "verdict",
    "prompt_sha256",
    "backend",
    "model",
    "seconds",
    "ended",
}


def _results(kit: Path, backend: str) -> list[dict[str, Any]]:
    """The calls in the order of their attempts; only an error is repeated."""
    rows = _lines(kit / "results" / f"{backend}.jsonl")
    for number, row in enumerate(rows, start=1):
        missing = sorted(_ROW - set(row))
        _need(not missing, "results", f"line {number} lacks {missing}")
        _need(_count(row["attempt"]), "results", f"line {number}: attempt")
    rows.sort(key=lambda row: row["attempt"])
    last: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        cell = (row["unit"], row["arm"], row["rep"])
        before = last.get(cell)
        if before is not None:
            _need(
                before["attempt"] != row["attempt"],
                "results",
                f"the call {cell} stands twice",
            )
            _need(
                before["verdict"] == ERROR,
                "results",
                f"the call {cell} was repeated after an answer",
            )
        last[cell] = row
    return rows


def read_kit(
    kit: Path,
    backend: str,
    cases: Sequence[ReviewerCase],
    *,
    reason_column: str | None = None,
    cli_version: str | None = None,
    cli_sha256: str | None = None,
) -> KitRun:
    """The records of the known cases, the plan, and what the kit's other units gave."""
    kit = Path(kit)
    by_files = {tuple(sorted(c.digests.items())): c for c in cases}
    rows = _results(kit, backend)
    units = _units(kit)
    known: dict[str, tuple[ReviewerCase, bool]] = {}
    arms = {row["arm"] for row in rows}
    for unit in units.values():
        # An arm that has no call yet is planned all the same.
        arms |= set(unit["reps"]) if isinstance(unit["reps"], Mapping) else set()
    run = KitRun([], {arm: {} for arm in sorted(arms)})
    for name, unit in units.items():
        digests = {key: unit["sha256"].get(file) for key, file in _FILES.items()}
        case = by_files.get(tuple(sorted(digests.items())))
        if case is None:
            run.left_out[name] = {}
            continue
        _need(unit["citation"] == case.citation, case.case_id, "another citation")
        _need(
            all(case != other for other, _cut in known.values()),
            case.case_id,
            "two units of the kit are this case",
        )
        known[name] = (case, _incomplete(kit, unit))
        for arm, plan in run.planned.items():
            reps = unit["reps"]
            planned = reps.get(arm, 0) if isinstance(reps, Mapping) else reps
            plan[case.case_id] = planned
    reasons = _reasons(kit, backend, reason_column) if reason_column else {}
    code = _code_digest(kit)
    for row in rows:
        name, arm = row["unit"], row["arm"]
        _need(name in units, "results", f"unknown unit {name}")
        if name not in known:
            verdicts = run.left_out[name].setdefault(arm, Counter())
            verdicts[row["verdict"]] += 1
            continue
        case, incomplete = known[name]
        verdict = row["verdict"]
        if incomplete and verdict != ERROR:
            verdict = VOID
        reason = None
        if verdict == NO and case.label == KNOWN_BAD:
            reason = reasons.get((name, arm, row["rep"]))
        record = {
            "schema": RECORD_SCHEMA,
            "case": {
                "id": case.case_id,
                "citation": case.citation,
                "label": case.label,
                "found_by": case.found_by,
                "labels": dict(case.label_source),
            },
            "inputs": {
                **case.digests,
                "surrounding_sha256": units[name]["sha256"].get(_SURROUNDING),
                "guidance_sha256": (units[name].get("guidance_sha256") or {}).get(arm),
                "context_incomplete": incomplete,
            },
            "reviewer": {
                "backend": row["backend"],
                "model": row["model"],
                "code_sha256": code,
                "prompt_sha256": row["prompt_sha256"],
                "cli_version": cli_version,
                "cli_sha256": cli_sha256,
            },
            "run_id": f"{kit.resolve().name}/{backend}",
            "arm": arm,
            "rep": row["rep"],
            "attempt": row["attempt"],
            "verdict": verdict,
            "score": row["score"],
            "reason_match": reason,
            "tokens": None,
            "timing": {"ended_at": _zone(row["ended"]), "wall_seconds": row["seconds"]},
        }
        validate_record(record)
        run.records.append(record)
    _need(run.records, backend, "no call of the kit is on a known case")
    return run


def _rate(hits: int, total: int) -> dict[str, Any]:
    if not total:
        return {"n": 0, "of": 0, "rate": None, "interval": None}
    low, high = wilson_interval(hits, total)
    return {
        "n": hits,
        "of": total,
        "rate": round(hits / total, 4),
        "interval": [round(low, 4), round(high, 4)],
    }


def _arm_summary(
    records: Sequence[Mapping[str, Any]], planned: Mapping[str, int]
) -> tuple[dict[str, Any], dict[str, bool]]:
    last: dict[tuple, Mapping[str, Any]] = {}
    for record in records:  # in the order of their attempts
        last[(record["case"]["id"], record["rep"])] = record
    by_case: dict[str, list[Mapping[str, Any]]] = {
        case_id: [] for case_id, calls in planned.items() if calls
    }
    for (case_id, _rep), record in last.items():
        by_case.setdefault(case_id, []).append(record)

    bad, right, good, unanswered = [], [], [], []
    refused: dict[str, bool] = {}
    reasons: Counter = Counter()
    answered = 0
    for case_id, group in sorted(by_case.items()):
        answers = [r for r in group if r["verdict"] in (YES, NO)]
        answered += len(answers)
        if not answers:
            unanswered.append(case_id)
            continue
        noes = [r for r in answers if r["verdict"] == NO]
        refused[case_id] = 2 * len(noes) > len(answers)
        if group[0]["case"]["label"] == KNOWN_GOOD:
            good.append(refused[case_id])
            continue
        bad.append(refused[case_id])
        named = sum(r["reason_match"] is True for r in noes)
        right.append(2 * named > len(answers))
        reasons.update(str(r["reason_match"]) for r in noes)
    unread = reasons["None"]
    return {
        "calls": dict(Counter(r["verdict"] for r in last.values())),
        "calls_planned": sum(planned.values()),
        "calls_answered": answered,
        "repeated_errors": len(records) - len(last),
        "known_bad_refused": _rate(sum(bad), len(bad)),
        "known_bad_refused_for_the_right_reason": (
            None if unread else _rate(sum(right), len(right))
        ),
        "noes_without_a_read_reason": unread,
        "noes_with_an_unclear_reason": reasons[UNCLEAR],
        "known_good_refused": _rate(sum(good), len(good)),
        "unanswered": unanswered,
    }, refused


def summarize(run: KitRun) -> dict[str, Any]:
    """One result per case and arm: refused when more than half of its answers say no.

    A repeated call counts once, with its last attempt. An error or a void view is no
    answer. A planned case without an answer stands in ``unanswered`` and in no rate.
    """
    arms, refused = {}, {}
    for arm, planned in run.planned.items():
        records = [r for r in run.records if r["arm"] == arm]
        arms[arm], refused[arm] = _arm_summary(records, planned)
    out: dict[str, Any] = {
        "arms": arms,
        "units_without_a_case": {
            unit: {arm: dict(verdicts) for arm, verdicts in by_arm.items()}
            for unit, by_arm in run.left_out.items()
        },
        "rates_describe_the_reviewer": all(
            r["case"]["found_by"] == INDEPENDENT for r in run.records
        ),
    }
    if len(refused) == 2:
        labels = {r["case"]["id"]: r["case"]["label"] for r in run.records}
        out["paired"] = {
            label: _paired(refused, [c for c in labels if labels[c] == label])
            for label in (KNOWN_BAD, KNOWN_GOOD)
        }
    return out


def _paired(
    refused: Mapping[str, Mapping[str, bool]], cases: Sequence[str]
) -> dict[str, Any]:
    first, second = sorted(refused)
    a, b = refused[first], refused[second]
    both = sorted(c for c in cases if c in a and c in b)
    only_a = [c for c in both if a[c] and not b[c]]
    only_b = [c for c in both if b[c] and not a[c]]
    return {
        "cases": len(both),
        f"refused_only_by_{first}": only_a,
        f"refused_only_by_{second}": only_b,
        "exact_p": round(mcnemar_exact_p(len(only_b), len(only_a)), 4),
    }
