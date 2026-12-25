"""Engine cases: landed modules with the answer that the text gives for one case.

No model. An index names each case by digest and stands in Git; the case itself
(period, inputs, right answers, the answer of the module, the words of the text) stays in a local bundle::

    <bundle>/<case id>.json

A run takes the module from one commit of the policy repository and computes the
output on the engine. So the same case shows the fault of today's module, and later
that a new encode has cured it.

A case is ``active`` or ``known_open``, as a check case: a known open case shows a
fault that is not fixed. Its wrong answer is counted, and the right answer fails with
"set the case to active".

A new encode can use other input names or another kind of output. Then the case cannot
judge it, and that is not a wrong answer of the module: the result is ``rewrite`` and
the command fails.

A case enters only when the module has an input for every fact that decides the answer.
Without that input, the module is right for what is entered, and no run shows the fault.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from axiom_encode import __version__
from axiom_encode.harness.encodebench_check_cases import (
    ACTIVE,
    FAIL,
    FIXED,
    KNOWN_OPEN,
    OPEN,
    PASS,
    CheckCaseError,
    _keys,
    _need,
    _number,
    _yaml,
)
from axiom_encode.harness.encodebench_engine_check import PolicyTree, same_value
from axiom_encode.harness.encodebench_starts import is_calendar_date

INDEX_SCHEMA = "axiom-encode/encodebench-engine-cases/v1"
REWRITE = "rewrite: the case does not fit the module"
DIFFER = "the engines differ"
CHANGED = "changed: the module of the index gives another value than the case says"
#: Results that make the command fail.
BAD = (FAIL, FIXED, REWRITE, DIFFER, CHANGED)

_ID = re.compile(r"[a-z0-9][a-z0-9.-]*")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_FILE = re.compile(r"us(-[a-z]{2})?/[A-Za-z0-9_./-]+\.yaml")

#: ``(tree, path, output, period, inputs)`` -> (value, problem)
Runner = Callable[..., tuple[Any, str | None]]


@dataclass(frozen=True)
class EngineCase:
    case_id: str
    file: str
    output: str
    status: str
    case_sha256: str
    module_sha256: str
    policy_commit: str


@dataclass(frozen=True)
class EngineIndex:
    cases: tuple[EngineCase, ...]
    sha256: str


def _parse_case(value: Any, where: str) -> EngineCase:
    names = {"id", "file", "output", "status", "inputs", "labels"}
    value = _keys(value, where, names, set())
    case_id = value["id"]
    _need(
        isinstance(case_id, str) and _ID.fullmatch(case_id) is not None,
        where,
        "id: small letters, digits, dot and hyphen only",
    )
    where = f"case {case_id}"
    file = value["file"]
    _need(
        isinstance(file, str)
        and _FILE.fullmatch(file) is not None
        and ".." not in file.split("/"),
        where,
        "file: the path of a module in the policy repository",
    )
    _need(
        isinstance(value["output"], str) and value["output"].isidentifier(),
        where,
        "output: the name of a rule",
    )
    _need(value["status"] in (ACTIVE, KNOWN_OPEN), where, "status: active, known_open")
    forms = {"case_sha256": _HEX64, "module_sha256": _HEX64, "policy_commit": _HEX40}
    inputs = _keys(value["inputs"], where, set(forms), set())
    for name, form in forms.items():
        _need(
            isinstance(inputs[name], str) and form.fullmatch(inputs[name]) is not None,
            where,
            f"inputs.{name}: {'a commit' if form is _HEX40 else 'a sha256'}",
        )
    labels = _keys(value["labels"], where, {"from", "people", "read_on"}, set())
    # The answer needs two who read the text and did not write the module.
    _need(labels["from"] in ("readers", "reviewers"), where, "labels.from")
    _need(
        _number(labels["people"]) and labels["people"] >= 2,
        where,
        "labels.people: two or more",
    )
    _need(is_calendar_date(labels["read_on"]), where, "labels.read_on: a date")
    return EngineCase(
        case_id=case_id,
        file=file,
        output=value["output"],
        status=value["status"],
        **inputs,
    )


def load_index(path: Path) -> EngineIndex:
    raw = Path(path).read_bytes()
    data = _keys(
        _yaml(raw.decode("utf-8"), str(path)), str(path), {"schema", "cases"}, set()
    )
    _need(data["schema"] == INDEX_SCHEMA, str(path), f"schema is not {INDEX_SCHEMA}")
    _need(isinstance(data["cases"], list) and data["cases"], str(path), "no cases")
    cases = tuple(
        _parse_case(value, f"{path}: case {number}")
        for number, value in enumerate(data["cases"], start=1)
    )
    for name in ("case_id", "case_sha256"):
        counted = Counter(getattr(case, name) for case in cases)
        twice = [value for value, n in counted.items() if n > 1]
        _need(not twice, str(path), f"{name} stands twice: {twice}")
    return EngineIndex(cases, hashlib.sha256(raw).hexdigest())


def _case_of(case: EngineCase, bundle: Path) -> dict[str, Any]:
    """The body of a case, only with the digest of the index."""
    where = f"case {case.case_id}"
    path = Path(bundle) / f"{case.case_id}.json"
    _need(path.is_file(), where, "not in the bundle")
    raw = path.read_bytes()
    _need(
        hashlib.sha256(raw).hexdigest() == case.case_sha256,
        where,
        "the bundle has another case than the index names",
    )
    body = _keys(
        json.loads(raw),
        where,
        {"period", "inputs", "answers", "module_answer", "quote", "place"},
        {"module_problem"},
    )
    # The fault of a table without the row is one message of the engine, not any error.
    _need(
        (body["module_answer"] is None)
        == (
            isinstance(body.get("module_problem"), str) and body["module_problem"] != ""
        ),
        where,
        "module_problem: the message of the engine, only when it gives no value",
    )
    _need(isinstance(body["inputs"], dict), where, "inputs: expected a mapping")
    # Two answers stand here only when the text leaves both open.
    _need(
        isinstance(body["answers"], list)
        and body["answers"] != []
        and all(isinstance(a, (bool, int, float, str)) for a in body["answers"]),
        where,
        "answers: a list of values",
    )
    return body


def full_commit(policy_repo: Path, name: str) -> str:
    """The commit of a name, once: the scratch clone can read a branch name otherwise."""
    done = subprocess.run(
        ["git", "-C", str(policy_repo), "rev-parse", "--verify", "-q"]
        + ["--end-of-options", f"{name}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    _need(done.returncode == 0, str(policy_repo), f"no commit {name}")
    return done.stdout.strip()


def _module_at(policy_repo: Path, commit: str, file: str) -> bytes | None:
    done = subprocess.run(
        ["git", "-C", str(policy_repo), "show", f"{commit}:{file}"], capture_output=True
    )
    return done.stdout if done.returncode == 0 else None


def result_of(case: EngineCase, right: bool) -> str:
    if case.status == ACTIVE:
        return PASS if right else FAIL
    return FIXED if right else OPEN


def run_case(
    case: EngineCase,
    bundle: Path,
    policy_repo: Path,
    tree: PolicyTree,
    engines: Sequence[Runner],
    commit: str | None = None,
) -> dict[str, Any]:
    """One case on the module of ``commit`` (or of the commit of the index)."""
    body = _case_of(case, bundle)
    commit = full_commit(policy_repo, commit or case.policy_commit)
    line: dict[str, Any] = {
        "id": case.case_id,
        "file": case.file,
        "output": case.output,
        "policy_commit": commit,
    }
    module = _module_at(policy_repo, commit, case.file)
    if module is None:
        return {**line, "result": REWRITE, "why": "the module is not in that commit"}
    same_module = hashlib.sha256(module).hexdigest() == case.module_sha256
    _need(
        same_module or commit != case.policy_commit,
        f"case {case.case_id}",
        "the commit of the index has another module than the index names",
    )
    # The file alone: a module that it imports can have changed.
    line["module_file"] = "as in the index" if same_module else "changed"
    stored = tree.root.parent / "module.yaml"
    stored.write_bytes(module)
    claim = {"id": case.case_id, "policy_commit": commit, "target": case.file}
    tree.default = commit  # also a module without imports is judged at this commit
    results = []
    for run in engines:
        path = tree.place(claim, stored)
        value, problem = run(
            tree.root, path, case.output, body["period"], body["inputs"]
        )
        line.setdefault("answers", []).append(value)
        if problem:
            line["why"] = problem
            wanted = body.get("module_problem")
            known = same_module and wanted is not None and wanted in problem
            results.append(result_of(case, False) if known else REWRITE)
            continue
        same = [same_value(wanted, value) for wanted in body["answers"]]
        if None in same or value == "undetermined":
            line["why"] = "the answer and the value are not of one kind"
            results.append(REWRITE)
        elif commit == case.policy_commit and not (
            body["module_answer"] is not None
            and same_value(body["module_answer"], value)
        ):
            results.append(CHANGED)
        else:
            results.append(result_of(case, True in same))
    # Two wrong values can also differ, and then one engine computes the module wrong.
    first = line["answers"][0]
    agree = all(
        value is first or (None not in (value, first) and same_value(first, value))
        for value in line["answers"]
    )
    line["result"] = results[0] if agree and len(set(results)) == 1 else DIFFER
    return line


def summary(index: EngineIndex, lines: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "checked_with": __version__,
        "index_sha256": index.sha256,
        "cases": len(lines),
        "results": dict(Counter(line["result"] for line in lines)),
        "failed": [line["id"] for line in lines if line["result"] in BAD],
    }


__all__ = [
    "BAD",
    "INDEX_SCHEMA",
    "CheckCaseError",
    "EngineCase",
    "EngineIndex",
    "full_commit",
    "load_index",
    "result_of",
    "run_case",
    "summary",
]
