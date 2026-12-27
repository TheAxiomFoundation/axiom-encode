"""A trial that is never merged: a stop on the engine that compiles the programs.

``tests/test_program_stops.py`` asks the engine of the checks. This asks the engine
that rulespec-us pins for its program files (``axiom_artifact_rules_engine_ref``),
about a household of which nobody is stated and no fact is given.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.real_engine import require_program_tools
from tests.test_program_stops import (
    FORMS,
    MONTH,
    PROGRAM_FILE,
    STOP,
    Program,
    _forms,
    _running,  # noqa: F401
    program,  # noqa: F401
)


def test_the_program_engine_stops(
    program: Program,  # noqa: F811
    tmp_path: Path,
) -> None:
    root, tools = program.root, require_program_tools()
    _forms(program)
    assert program.check() == []
    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"

    def run(*command, text: str | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(part) for part in command],
            input=text,
            capture_output=True,
            text=True,
            check=False,
            cwd=tmp_path,
            env={**os.environ, "AXIOM_RULESPEC_REPO_ROOTS": str(root)},
            timeout=HANG_TIMEOUT_SECONDS,
        )

    file = root / PROGRAM_FILE
    made = run(tools.composer, file, "-o", composed, "--rulespec-root", root)
    assert made.returncode == 0, made.stderr
    options = ("--program", composed, "--output", artifact)
    made = run(tools.program_engine, "compile", *options)
    assert made.returncode == 0, made.stderr
    compiled = json.loads(artifact.read_text())
    print("engine", tools.program_engine_commit)
    for rule in compiled["program"]["derived"]:
        if rule["name"] in (STOP, "member_of_home_is_stated", "answer_help"):
            print(json.dumps(rule))
    said = {}
    for name in FORMS:
        query = {
            "entity_id": "home",
            "period": {"period_kind": "month", **MONTH},
            "outputs": [f"answer_{name}"],
        }
        dataset = {"inputs": [], "relations": []}
        asked = {"mode": "explain", "dataset": dataset, "queries": [query]}
        options = ("run-compiled", "--artifact", artifact)
        ran = run(tools.program_engine, *options, text=json.dumps(asked))
        if ran.returncode:
            said[name] = f"stopped: {ran.stderr.strip()[-400:]}"
        else:
            [result] = json.loads(ran.stdout)["results"]
            said[name] = f"answered: {json.dumps(result['outputs'])[:400]}"
        print(name, said[name])
    wrong = {
        name: answer
        for name, answer in said.items()
        if not (answer.startswith("stopped") and STOP in answer)
    }
    assert wrong == {}
