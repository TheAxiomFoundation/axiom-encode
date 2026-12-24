"""Blind content read, second half: the readers, the votes and the fold.

:mod:`axiom_encode.harness.encodebench_content_packets` writes the packets. This
module starts a reader on each one, settles the votes under protocol 1, and
folds a finished read into one ledger row. Files that a person or an agent who
is no reader of this read adds to the folder:

``decisions.jsonl``
    ``{"case", "readers": ["A", "B"], "same": true, "why", "by"}``: do two
    ``FAULT`` votes name the same error in the same output? For a control:
    ``{"case", "readers": ["A"], "same": true, ...}``: is it the known fault?
``engine.jsonl``
    ``{"case", "stage": 1, "result": "shown", "mapping", "by"}``: the test case
    of a settled fault in the rules engine. ``result`` is ``shown``,
    ``not_shown`` or ``not_mapped``. Stage 2 is the case of reader D.

A file is only added to: an answer that is there twice is refused.

Settling: two equal votes decide. A split, or two faults that differ, goes to a
third fresh reader (C). When the engine does not show a settled fault, both
votes fall and a fresh reader (D) reads the case again.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

from axiom_encode import __version__
from axiom_encode.harness.encodebench_content_packets import (
    CONTROL_TYPES,
    KEY_SCHEMA,
    PACKET_CASES,
    PRODUCTION,
    QUEUE_RESULTS,
    READER_PROGRAMS,
    ContentReadError,
    _bins,
    brief,
    sha256,
    write_json,
    write_reader,
)
from axiom_encode.harness.encodebench_stats import wilson_interval

ROW_SCHEMA = "axiom-encode/encodebench-content-read/v1"
PROTOCOL_VERSION = 1
#: The reader gets the prompt on standard input and no tool, no setting, no
#: memory and no server, in an empty folder. So it cannot see another file.
SYSTEM_PROMPT = (
    "You check rule modules against the text they were made from. "
    "Follow the brief in the message."
)
READER_COMMAND = (
    "claude",
    "--print",
    "--safe-mode",
    "--strict-mcp-config",
    "--no-session-persistence",
    "--output-format",
    "json",
    "--tools",
    "",
    "--system-prompt",
    SYSTEM_PROMPT,
)
#: Short names that the command accepts for its models.
_CLAUDE_NAMES = frozenset({"claude", "opus", "sonnet", "haiku", "fable"})
VERDICTS = ("RIGHT", "FAULT", "UNSURE")
START_ANSWERS = ("right", "wrong", "unsure")
_PROOF = ("output", "error", "inputs", "by_text", "by_module", "quote")
_VERDICT_KEYS = {"case", "verdict", *_PROOF, "close", "start", "program", "reason"}
_TOKENS = {
    "input": "input_tokens",
    "cache_write": "cache_creation_input_tokens",
    "cache_read": "cache_read_input_tokens",
    "output": "output_tokens",
}
ENGINE_RESULTS = ("shown", "not_shown", "not_mapped")
MIN_CELL = 20

RIGHT, FAULT, UNSETTLED, OPEN = "right", "fault", "unsettled", "open"


def protocol_sha256() -> str:
    """The brief and the launch of a reader. Another one is another protocol."""
    launch = {
        "version": PROTOCOL_VERSION,
        "brief_sha256": sha256(brief()),
        "command": list(READER_COMMAND),
    }
    return sha256(json.dumps(launch, sort_keys=True))


# -- readers ---------------------------------------------------------------------


def parse_verdicts(text: str, cases: int) -> list[dict[str, Any]]:
    """The answer of a reader: one line per case, in order, nothing left out.

    A ``FAULT`` without a full test case counts as ``UNSURE``, as the brief says.
    """
    verdicts = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        try:
            verdict = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContentReadError(f"not a JSON line: {line[:80]!r}") from exc
        if not isinstance(verdict, dict) or set(verdict) != _VERDICT_KEYS:
            raise ContentReadError(f"a verdict has the keys {sorted(_VERDICT_KEYS)}")
        number = len(verdicts) + 1
        if verdict["case"] != number:
            raise ContentReadError(f"verdict {number} is for case {verdict['case']!r}")
        for key, allowed in (
            ("verdict", VERDICTS),
            ("close", (True, False)),
            ("start", START_ANSWERS),
            ("program", READER_PROGRAMS),
        ):
            if verdict[key] not in allowed:
                raise ContentReadError(f"case {number}: {key} is {verdict[key]!r}")
        if verdict["verdict"] == "FAULT" and not all(
            verdict[key] not in (None, "") for key in _PROOF
        ):
            verdict = {**verdict, "verdict": "UNSURE", "fault_without_proof": True}
        verdicts.append(verdict)
    if len(verdicts) != cases:
        raise ContentReadError(f"{len(verdicts)} verdicts for {cases} cases")
    return verdicts


def load_key(folder: Path) -> dict[str, Any]:
    key = json.loads((Path(folder) / "key.json").read_text(encoding="utf-8"))
    if key.get("schema") != KEY_SCHEMA:
        raise ContentReadError(f"{folder}: not a content read")
    if key["brief_sha256"] != sha256(brief()):
        raise ContentReadError(
            "the brief changed since the packets were built; finish this read with "
            "the code that built it"
        )
    return key


def _family(model: str) -> str:
    name = re.split(r"[-.\d]", model.lower(), maxsplit=1)[0]
    return "claude" if name in _CLAUDE_NAMES else name


def run_readers(
    folder: Path,
    *,
    model: str,
    only: Sequence[str] = (),
    command: Sequence[str] = READER_COMMAND,
    timeout: float = 1_800,
) -> dict[str, int]:
    """Start one fresh reader for each packet without an answer. Model calls.

    Each reader runs in a new empty folder and gets the prompt on standard input.
    An answer that does not fit is kept as ``rejected-<n>.json``; the packet stays
    open for another fresh reader.
    """
    folder = Path(folder)
    key = load_key(folder)
    makers = {c.get("encoder_model") for c in key["cases"].values()} - {None}
    makers |= {s["reviewer_model"] for s in key["streams"]}
    if _family(model) in {_family(m) for m in makers}:
        raise ContentReadError(
            f"{model} is of the family of the encoder or its reviewer ({sorted(makers)})"
        )
    unknown = set(only) - {r["folder"] for r in key["readers"]}
    if unknown:
        raise ContentReadError(f"no such reader folder: {sorted(unknown)}")
    counts: Counter[str] = Counter(answered=0, rejected=0)
    for reader in key["readers"]:
        target = folder / "readers" / reader["folder"]
        if (only and reader["folder"] not in only) or (target / "reader.json").exists():
            continue
        prompt = (target / "prompt.txt").read_text(encoding="utf-8")
        if sha256(prompt) != reader["prompt_sha256"]:
            raise ContentReadError(f"{reader['folder']}: the prompt was changed")
        started = time.monotonic()
        stdout = stderr = ""
        tokens = dict.fromkeys(_TOKENS, 0)
        try:
            with tempfile.TemporaryDirectory(prefix="reader-") as empty:
                done = subprocess.run(
                    [*command, "--model", model],
                    input=prompt,
                    capture_output=True,
                    text=True,
                    cwd=empty,
                    timeout=timeout,
                )
            stdout, stderr = done.stdout, done.stderr
            if done.returncode != 0:
                raise ContentReadError(f"the reader ended with {done.returncode}")
            answer = json.loads(stdout)
            if isinstance(answer, dict):
                usage = answer.get("usage") or {}
                tokens = {k: usage.get(v, 0) for k, v in _TOKENS.items()}
            if not isinstance(answer, dict) or answer.get("is_error"):
                raise ContentReadError("the reader reports an error")
            if answer.get("num_turns") != 1:
                raise ContentReadError("the reader took more than one turn")
            models = sorted(answer.get("modelUsage") or {})
            if not models:
                raise ContentReadError("the answer names no model")
            verdicts = parse_verdicts(str(answer.get("result")), len(reader["cases"]))
        except (
            ContentReadError,
            json.JSONDecodeError,
            subprocess.TimeoutExpired,
        ) as exc:
            number = len(list(target.glob("rejected-*.json"))) + 1
            write_json(
                target / f"rejected-{number}.json",
                {
                    "why": str(exc),
                    "tokens": tokens,
                    "stdout": stdout,
                    "stderr": stderr,
                },
            )
            counts["rejected"] += 1
            continue
        (target / "verdicts.jsonl").write_text(
            "".join(json.dumps(v, sort_keys=True) + "\n" for v in verdicts), "utf-8"
        )
        write_json(
            target / "reader.json",
            {
                "models": models,
                "protocol_sha256": protocol_sha256(),
                "seconds": round(time.monotonic() - started, 1),
                "tokens": tokens,
            },
        )
        counts["answered"] += 1
    return dict(counts)


# -- votes -----------------------------------------------------------------------


@dataclass
class CaseState:
    """One case of a read: its votes and where they stand."""

    case_id: str
    entry: Mapping[str, Any]
    votes: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    result: str = OPEN
    #: What is missing: ``reader A``, ``decision A B``, ``engine 2``.
    waits_for: str | None = None
    engine: str | None = None
    #: The readers whose equal votes make the fault, or the reader D.
    fault_by: tuple[str, ...] = ()

    @property
    def close(self) -> bool:
        """Settled, and a reader whose vote decided calls it a close reading."""
        if self.result == FAULT:
            return any(self.votes[r]["close"] for r in self.fault_by)
        return self.result == RIGHT and any(
            v["close"] for v in self.votes.values() if v["verdict"] == "RIGHT"
        )

    @property
    def start_wrong(self) -> bool:
        return sum(v["start"] == "wrong" for v in self.votes.values()) >= 2


@dataclass
class ReadState:
    key: Mapping[str, Any]
    cases: dict[str, CaseState]
    readers: list[Mapping[str, Any]]
    rejected: list[Mapping[str, Any]]

    @property
    def open(self) -> list[CaseState]:
        return [c for c in self.cases.values() if c.waits_for]


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def _load_answers(
    folder: Path, cases: Mapping[str, Any]
) -> tuple[dict[tuple[str, tuple[str, ...]], bool], dict[tuple[str, int], str]]:
    same: dict[tuple[str, tuple[str, ...]], bool] = {}
    for line in _lines(folder / "decisions.jsonl"):
        case = cases.get(line.get("case"))
        size = 1 if case and case["stream"] == "control" else 2
        place = (line.get("case"), tuple(sorted(line.get("readers") or ())))
        if (
            case is None
            or set(line) != {"case", "readers", "same", "why", "by"}
            or len(set(place[1])) != size
            or not isinstance(line["same"], bool)
            or not (line["why"] and line["by"])
        ):
            raise ContentReadError(f"decisions.jsonl: a line does not fit: {line}")
        if place in same:
            raise ContentReadError(f"decisions.jsonl: {place} is decided twice")
        same[place] = line["same"]
    engine: dict[tuple[str, int], str] = {}
    for line in _lines(folder / "engine.jsonl"):
        spot = (line.get("case"), line.get("stage"))
        if (
            spot[0] not in cases
            or spot[1] not in (1, 2)
            or set(line) != {"case", "stage", "result", "mapping", "by"}
            or line["result"] not in ENGINE_RESULTS
            or not line["by"]
            or (line["result"] != "not_mapped" and not line["mapping"])
        ):
            raise ContentReadError(f"engine.jsonl: a line does not fit: {line}")
        if spot in engine:
            raise ContentReadError(f"engine.jsonl: {spot} is there twice")
        engine[spot] = line["result"]
    return same, engine


def _settle(
    case: CaseState,
    same: Mapping[tuple[str, tuple[str, ...]], bool],
    engine: Mapping[tuple[str, int], str],
) -> None:
    """Protocol 1 for one case. Sets the result, or what it waits for."""
    votes = {r: case.votes[r]["verdict"] for r in "ABC" if r in case.votes}
    for reader in "AB":
        if reader not in votes:
            case.waits_for = f"reader {reader}"
            return
    undecided = None
    result = None
    for pair in combinations(sorted(votes), 2):
        if votes[pair[0]] != votes[pair[1]]:
            continue
        verdict = votes[pair[0]]
        if verdict != "FAULT":
            result = RIGHT if verdict == "RIGHT" else UNSETTLED
            break
        decision = same.get((case.case_id, pair))
        if decision is None:
            undecided = undecided or pair
        elif decision:
            result = FAULT
            case.fault_by = pair
            break
    if result is None and undecided:
        case.waits_for = f"decision {' '.join(undecided)}"
        return
    if result is None and "C" not in votes:
        case.waits_for = "reader C"
        return
    case.result = result or UNSETTLED
    if case.result != FAULT:
        return
    case.engine = engine.get((case.case_id, 1))
    if case.engine != "not_shown":
        return
    # The case ran and does not show the fault: both votes fall.
    case.result, case.fault_by = OPEN, ()
    if "D" not in case.votes:
        case.waits_for = "reader D"
    elif case.votes["D"]["verdict"] != "FAULT":
        case.result = UNSETTLED
    elif (case.case_id, 2) not in engine:
        case.waits_for = "engine 2"
    else:
        case.engine = engine[(case.case_id, 2)]
        case.result = FAULT if case.engine == "shown" else UNSETTLED
        case.fault_by = ("D",) if case.result == FAULT else ()


def read_state(folder: Path) -> ReadState:
    """Every vote, decision and engine result of a read, settled as far as it goes."""
    folder = Path(folder)
    key = load_key(folder)
    cases = {i: CaseState(i, entry) for i, entry in key["cases"].items()}
    readers = []
    rejected = []
    for reader in key["readers"]:
        target = folder / "readers" / reader["folder"]
        rejected += [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(target.glob("rejected-*.json"))
        ]
        if not (target / "reader.json").is_file():
            continue
        if sha256((target / "prompt.txt").read_bytes()) != reader["prompt_sha256"]:
            raise ContentReadError(f"{reader['folder']}: the prompt was changed")
        about = json.loads((target / "reader.json").read_text(encoding="utf-8"))
        if about["protocol_sha256"] != protocol_sha256():
            raise ContentReadError(f"{reader['folder']}: read under another protocol")
        readers.append(about)
        lines = _lines(target / "verdicts.jsonl")
        if [v["case"] for v in lines] != list(range(1, len(reader["cases"]) + 1)):
            raise ContentReadError(f"{reader['folder']}: the verdicts do not fit")
        for case_id, verdict in zip(reader["cases"], lines):
            cases[case_id].votes[reader["reader"]] = verdict
    same, engine = _load_answers(folder, key["cases"])
    for case_id, pair in same:
        votes = cases[case_id].votes
        if any(r not in votes or votes[r]["verdict"] != "FAULT" for r in pair):
            raise ContentReadError(
                f"decisions.jsonl: {case_id} has no FAULT of each of {pair}"
            )
    for case in cases.values():
        if case.entry.get("not_read"):
            case.result = UNSETTLED
        elif case.entry["stream"] == "control":
            for reader in "AB":
                if reader not in case.votes:
                    case.waits_for = f"reader {reader}"
                elif (
                    case.votes[reader]["verdict"] == "FAULT"
                    and (case.case_id, (reader,)) not in same
                ):
                    case.waits_for = f"decision {reader}"
            case.fault_by = tuple(
                r for r in "AB" if same.get((case.case_id, (r,))) and r in case.votes
            )
        else:
            _settle(case, same, engine)
    for case_id, stage in engine:
        case = cases[case_id]
        fourth = case.votes.get("D", {}).get("verdict")
        if case.engine is None or (stage == 2 and fourth != "FAULT"):
            raise ContentReadError(
                f"engine.jsonl: {case_id} has no settled fault for stage {stage}"
            )
    return ReadState(key, cases, readers, rejected)


def next_packets(folder: Path) -> list[str]:
    """Write packets for the cases that wait for a reader C or D."""
    folder = Path(folder)
    state = read_state(folder)
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    made = []
    for reader in "CD":
        given = {i for r in key["readers"] if r["reader"] == reader for i in r["cases"]}
        wait = sorted(
            c.case_id
            for c in state.open
            if c.waits_for == f"reader {reader}" and c.case_id not in given
        )
        if not wait:
            continue
        start = sum(r["reader"] == reader for r in key["readers"])
        random.Random(f"{key['seed']}-{reader}-{start}").shuffle(wait)
        sizes = {i: (folder / "cases" / f"{i}.txt").stat().st_size for i in wait}
        for number, packet in enumerate(
            _bins(sizes, wait, room=PACKET_CASES), start + 1
        ):
            write_reader(folder, key, f"q{number:02}", reader, packet)
            made.append(key["readers"][-1]["folder"])
    if made:
        partial = folder / "key.json.new"
        write_json(partial, key)
        shutil.move(partial, folder / "key.json")
    return made


def to_do(state: ReadState) -> list[dict[str, Any]]:
    """What each open case waits for, with what a decision needs."""
    lines = []
    for case in state.open:
        line: dict[str, Any] = {"case": case.case_id, "waits_for": case.waits_for}
        if case.waits_for.startswith("decision"):
            line["faults"] = {
                reader: {k: case.votes[reader][k] for k in ("output", "error")}
                for reader in case.waits_for.split()[1:]
            }
            if case.entry["stream"] == "control":
                line["known_fault"] = case.entry["fault"]
        lines.append(line)
    return lines


# -- fold ------------------------------------------------------------------------


def weighted_rate(groups: Sequence[tuple[float, int, int]]) -> dict[str, Any] | None:
    """Rate of ``(weight of a case, cases read, faults)`` groups, with its interval.

    The interval is Wilson's on the effective sample, ``(sum w)^2 / sum w^2``.
    """
    total = sum(w * n for w, n, _ in groups)
    if total <= 0:
        return None
    rate = sum(w * k for w, _, k in groups) / total
    effective = total**2 / sum(w * w * n for w, n, _ in groups)
    low, high = wilson_interval(rate * effective, effective)
    return {
        "rate": round(rate, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "effective_cases": round(effective, 1),
    }


def _count(cases: Sequence[CaseState]) -> dict[str, int]:
    faults = [c for c in cases if c.result == FAULT]
    return {
        "read": sum(c.result in (RIGHT, FAULT) for c in cases),
        "fault": len(faults),
        "fault_run": sum(c.engine == "shown" for c in faults),
        "unsettled": sum(c.result == UNSETTLED for c in cases),
        "close": sum(c.close for c in cases),
        "start_wrong": sum(c.start_wrong for c in cases),
    }


def fold_read(folder: Path, *, read_on: date) -> dict[str, Any]:
    """The ledger row of a finished read. An open case stops the fold."""
    state = read_state(folder)
    if state.open:
        waits = Counter(c.waits_for for c in state.open)
        raise ContentReadError(f"the read is not finished: {dict(waits)}")
    models = sorted({m for r in state.readers for m in r["models"]})
    if len({tuple(r["models"]) for r in state.readers}) != 1:
        raise ContentReadError(f"the readers are not of one model: {models}")
    row: dict[str, Any] = {
        "schema": ROW_SCHEMA,
        "read_id": state.key["read_id"],
        "read_on": read_on.isoformat(),
        "protocol": {"version": PROTOCOL_VERSION, "sha256": protocol_sha256()},
        "reader_models": models,
        "folded_with": __version__,
        "seed": state.key["seed"],
        "corpus": state.key["corpus"],
        "streams": {},
    }
    for about in state.key["streams"]:
        cases = [
            c for c in state.cases.values() if c.entry["stream"] == about["stream"]
        ]
        block: dict[str, Any] = {"cases": len(cases), **_count(cases)}
        block["not_read"] = dict(
            Counter(c.entry["not_read"] for c in cases if c.entry.get("not_read"))
        )
        # Both readers name one program and the path rule names another.
        block["program_differs"] = sum(
            len(names := {c.votes[r]["program"] for r in "AB" if r in c.votes}) == 1
            and c.entry["program"] in READER_PROGRAMS
            and c.entry["program"] not in names
            for c in cases
        )
        if about["stream"] == PRODUCTION:
            weight = cases[0].entry["weight"]
            cells: dict[str, list[CaseState]] = defaultdict(list)
            for case in cases:
                cells[f"{case.entry['program']}|{case.entry['source_kind']}"].append(
                    case
                )
            block |= {
                "window": about["window"],
                "population": about["population"],
                "case_weight": round(weight, 6),
                "weighted_rate": weighted_rate(
                    [(weight, block["read"], block["fault"])]
                ),
                "cells": {
                    name: {
                        "population": about["strata"].get(name, 0),
                        "queue": about["queue"][name],
                        **_count(cells.get(name, [])),
                    }
                    for name in sorted(about["queue"])
                },
            }
        else:
            block |= {
                "reference_run_id": about["reference_run_id"],
                "units": {c.entry["citation"]: c.result for c in cases},
            }
        row["streams"][about["stream"]] = block
    controls = [c for c in state.cases.values() if c.entry["stream"] == "control"]
    row["controls"] = {
        kind: {
            # Each control is shown to two readers.
            "shown": 2 * sum(c.entry["type"] == kind for c in controls),
            "found": sum(len(c.fault_by) for c in controls if c.entry["type"] == kind),
        }
        for kind in CONTROL_TYPES
    }
    row["cost"] = {
        "readers": len(state.readers),
        "rejected": len(state.rejected),
        **{
            f"{name}_tokens": sum(
                r["tokens"][name] for r in (*state.readers, *state.rejected)
            )
            for name in _TOKENS
        },
    }
    return row


def case_results(state: ReadState) -> list[dict[str, Any]]:
    """One line per case with its votes. It holds texts and paths: local only."""
    return [
        {
            "case": c.case_id,
            **{k: v for k, v in c.entry.items()},
            "result": c.result,
            "fault_by": list(c.fault_by),
            "engine": c.engine,
            "close": c.close,
            "start_wrong": c.start_wrong,
            "votes": c.votes,
        }
        for c in state.cases.values()
    ]


# -- ledger and report -----------------------------------------------------------


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = _lines(Path(path))
    if any(r.get("schema") != ROW_SCHEMA for r in rows):
        raise ContentReadError(f"{path}: not a ledger of content reads")
    return rows


def append_row(path: Path, row: Mapping[str, Any]) -> None:
    """Add a read once. Two production windows may not share a day."""
    window = row["streams"].get(PRODUCTION, {}).get("window")
    runs = {b["reference_run_id"] for n, b in row["streams"].items() if n != PRODUCTION}
    for other in read_rows(path):
        if other["read_id"] == row["read_id"]:
            raise ContentReadError(f"the ledger already has read {row['read_id']!r}")
        for name, block in other["streams"].items():
            if name != PRODUCTION and block["reference_run_id"] in runs:
                raise ContentReadError(
                    f"read {other['read_id']!r} already holds run "
                    f"{block['reference_run_id']!r}"
                )
        theirs = other["streams"].get(PRODUCTION, {}).get("window")
        if (
            window
            and theirs
            and window["first_day"] < theirs["end_day"]
            and theirs["first_day"] < window["end_day"]
        ):
            raise ContentReadError(
                f"the window overlaps with read {other['read_id']!r}; its units would "
                "count twice"
            )
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def _rate_text(rate: Mapping[str, Any] | None) -> str:
    if rate is None:
        return "no case settled"
    return f"{_percent(rate['rate'])} ({_percent(rate['low'])} to {_percent(rate['high'])})"


def _queue_rate(items: Sequence[Mapping[str, Sequence[str]]]) -> str:
    """Pass rate over several windows. A unit counts once, with its best result."""
    units: dict[str, str] = {}
    for result in reversed(QUEUE_RESULTS):
        for item in items:
            units.update(dict.fromkeys(item[result], result))
    counts = Counter(units.values())
    total = counts["passed"] + counts["not_passed"]
    if not total:
        return "no unit"
    low, high = wilson_interval(counts["passed"], total)
    return (
        f"{_percent(counts['passed'] / total)} "
        f"({_percent(low)} to {_percent(high)}) of {total}"
    )


def report(rows: Sequence[Mapping[str, Any]], reads: int = 4) -> str:
    """The headline table over the last reads of one protocol and reader model."""
    if not rows:
        raise ContentReadError("the ledger is empty")
    rows = sorted(rows, key=lambda r: (r["read_on"], r["read_id"]))
    last = rows[-1]
    line = [
        r
        for r in rows
        if (r["protocol"], r["reader_models"])
        == (last["protocol"], last["reader_models"])
    ]
    used = [r for r in line if PRODUCTION in r["streams"]][-reads:]
    out = [f"# Content read, {len(used)} reads up to {last['read_on']}", ""]
    if used:
        cells: dict[str, list[tuple[float, Mapping[str, int]]]] = defaultdict(list)
        for row in used:
            block = row["streams"][PRODUCTION]
            for name, cell in block["cells"].items():
                cells[name].append((block["case_weight"], cell))
        everything = [item for items in cells.values() for item in items]

        def table_row(name: str, items: Sequence[tuple[float, Mapping[str, int]]]):
            total: Counter[str] = Counter()
            for _, cell in items:
                total.update({k: v for k, v in cell.items() if k != "queue"})
            passed = _queue_rate([cell["queue"] for _, cell in items])
            fault = "fewer than 20 cases"
            if total["read"] >= MIN_CELL or name.startswith("**"):
                fault = _rate_text(
                    weighted_rate([(w, c["read"], c["fault"]) for w, c in items])
                )
            return (
                f"| {name} | {passed} | {fault} | {total['fault']} of {total['read']} "
                f"| {total['fault_run']} | {total['close']} | {total['unsettled']} "
                f"| {total['start_wrong']} |"
            )

        out += [
            "| Program and source | Pass rate of the queue | Fault rate behind a yes "
            "| Faults of cases read | Shown in the engine | Close | Unsettled | Start wrong |",
            "|---|---|---|---:|---:|---:|---:|---:|",
            table_row("**All**", everything),
            *(
                table_row(name.replace("|", ", "), items)
                for name, items in sorted(cells.items())
            ),
            "",
            "Pass rate: units with a gate pass and a reviewer yes, of the units that "
            "the queue ran in the same days, without the units that have no rule. A "
            "unit counts once. "
            "Fault rate: weighted, 95% interval, a lower bound.",
            "",
        ]
    out += ["| Control cases | Found of shown |", "|---|---:|"]
    pooled = used or [last]
    for kind in CONTROL_TYPES:
        found = sum(r["controls"][kind]["found"] for r in pooled)
        shown = sum(r["controls"][kind]["shown"] for r in pooled)
        out.append(f"| {kind.replace('_', ' ')} | {found} of {shown} |")
    core = [r["streams"]["core"] for r in line if "core" in r["streams"]]
    if core:
        now = core[-1]
        out += ["", f"Core: {now['fault']} faults of {now['read']} cases read."]
    if len(core) > 1:
        before, now = core[-2]["units"], core[-1]["units"]
        pairs = {
            c: (before[c], now[c])
            for c in before.keys() & now.keys()
            if {before[c], now[c]} <= {RIGHT, FAULT}
        }
        fixed = sum(p == (FAULT, RIGHT) for p in pairs.values())
        broken = sum(p == (RIGHT, FAULT) for p in pairs.values())
        dropped = len(before.keys() | now.keys()) - len(pairs)
        out.append(
            f"Same units in the read before: {len(pairs)} pairs, {fixed} better, "
            f"{broken} worse. {dropped} units have no pair; the rest are the easier "
            "ones."
        )
    cell_reads = [r["streams"]["cells"] for r in line if "cells" in r["streams"]]
    if cell_reads:
        out += [
            "",
            f"Cells: {sum(b['fault'] for b in cell_reads)} faults of "
            f"{sum(b['read'] for b in cell_reads)} cases read in "
            f"{len(cell_reads)} runs.",
        ]
    return "\n".join(out) + "\n"
