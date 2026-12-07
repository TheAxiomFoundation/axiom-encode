"""The program tools of CI's real-engine job, executed.

The pinned composer composes a ProgramSpec and the program engine (RuleSpec
pin ``axiom_artifact_rules_engine_ref``) compiles it with the exact command of
rulespec-us ``tools/build_program_artifacts.py``. The validation engine then
executes that artifact, as the API does (axiom-api #358), and compiles the
same composition itself; both runs must give the same output. No stub: every
step runs a real binary.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from tests.process_limits import HANG_TIMEOUT_SECONDS

RATE = """\
format: rulespec/v1
module:
  summary: Demo rate.
rules:
  - name: demo_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '0.25'
"""
AMOUNT = """\
format: rulespec/v1
module:
  summary: Demo amount.
imports:
  - us:statutes/1/rate
rules:
  - name: demo_amount
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: demo_income * demo_rate
"""
PROGRAM = """\
program: us/demo
period: '2026'
outputs:
  - demo_amount
scope:
  federal:
    - statutes/1/amount
"""
OUTPUT = "us:statutes/1/amount#demo_amount"
REQUEST = {
    "mode": "explain",
    "dataset": {
        "inputs": [
            {
                "name": "us:statutes/1/amount#input.demo_income",
                "entity": "Person",
                "entity_id": "p1",
                "interval": {"start": "2026-01-01", "end": "2026-12-31"},
                "value": {"kind": "decimal", "value": "1000"},
            }
        ],
        "relations": [],
    },
    "queries": [
        {
            "entity_id": "p1",
            "period": {
                "period_kind": "tax_year",
                "start": "2026-01-01",
                "end": "2026-12-31",
            },
            "outputs": [OUTPUT],
        }
    ],
}


def _tree(tmp_path: Path) -> Path:
    root = (tmp_path / "checkout" / "rulespec-us").resolve()
    (root / "us" / "statutes" / "1").mkdir(parents=True)
    (root / "programs" / "us" / "demo").mkdir(parents=True)
    (root / "us" / "statutes" / "1" / "rate.yaml").write_text(RATE)
    (root / "us" / "statutes" / "1" / "amount.yaml").write_text(AMOUNT)
    (root / "programs" / "us" / "demo" / "fy-2026.yaml").write_text(PROGRAM)
    return root


def _env(**extra: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("AXIOM_RULESPEC_REPO_ROOTS")
    }
    env.update(extra)
    return env


def _run(
    command: list[str], *, cwd: Path, env: dict[str, str], stdin: str | None = None
):
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
        timeout=HANG_TIMEOUT_SECONDS,
    )


def _amount(engine: Path, artifact: Path, cwd: Path) -> str:
    result = _run(
        [str(engine), "run-compiled", "--artifact", str(artifact)],
        cwd=cwd,
        env=_env(),
        stdin=json.dumps(REQUEST),
    )
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)["results"][0]["outputs"][OUTPUT]
    return output["value"]["value"]


def test_program_engine_compiles_what_the_validation_engine_executes(
    tmp_path, real_engine, real_program_tools
):
    root = _tree(tmp_path)
    work = (tmp_path / "work").resolve()
    work.mkdir()
    composed = work / "composed.yaml"
    compose = _run(
        [
            str(real_program_tools.composer),
            str(root / "programs" / "us" / "demo" / "fy-2026.yaml"),
            "-o",
            str(composed),
            "--rulespec-root",
            str(root),
        ],
        cwd=work,
        env=_env(),
    )
    assert compose.returncode == 0, compose.stderr

    # The publishing build's command, roots from the environment, neutral cwd.
    published = work / "published.json"
    compiled = _run(
        [
            str(real_program_tools.program_engine),
            "compile",
            "--program",
            str(composed),
            "--output",
            str(published),
        ],
        cwd=work,
        env=_env(AXIOM_RULESPEC_REPO_ROOTS=str(root)),
    )
    assert compiled.returncode == 0, compiled.stderr
    artifact = json.loads(published.read_text())
    assert artifact["artifact_format_version"] == 2
    origins = {
        item["id"].partition("#")[0]
        for kind in ("derived", "parameters")
        for item in artifact["program"][kind]
    }
    # The engine, not the composer, resolved the recursive import.
    assert origins == {"us:statutes/1/amount", "us:statutes/1/rate"}

    # The validation engine compiles the same composition itself.
    validated = work / "validated.json"
    own = _run(
        [
            str(real_engine.binary),
            "compile-composed",
            "--program",
            str(composed),
            "--rulespec-root",
            str(root),
            "--output",
            str(validated),
        ],
        cwd=work,
        env=_env(),
    )
    assert own.returncode == 0, own.stderr

    assert _amount(real_engine.binary, published, work) == "250"
    assert _amount(real_engine.binary, validated, work) == "250"
