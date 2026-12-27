"""A trial that is never merged: stops on the engine that compiles the programs.

One assembled example goes through the assembler with the real composer and the engine
that rulespec-us pins for its program files. Then it is asked about a household of which
nobody is stated, where it has to stop, and about one with a person, where it answers.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode.program_compiled import CompileError, Tools
from axiom_encode.program_left_out import Means, assemble_what_stays
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.real_engine import require_program_tools
from tests.test_program_assemble_check import COMMIT
from tests.test_program_stops import (
    FORMS,
    HELPERS,
    MANUAL,
    MONTH,
    PROGRAM_FILE,
    STOP,
    Program,
)

#: The composer that rulespec-us pins loses the last day of a rule.
PINNED = "fabe0b3b3fd6e90d3e8f075516f9b668f524f711"
#: What the pages say about one adult with a pay of 300.
ANN = {
    "none_barred": "not_holds",
    "all_adult": "holds",
    "poor": "holds",
    "help": "700",
    "nobody_grown": "not_holds",
    "not_one": "not_holds",
    "size": "1",
}


def _until_december(rule: dict) -> dict:
    dated = [
        {"effective_from": "2026-01-01", "effective_to": "2026-12-31", **version}
        for version in rule.get("versions", ())
    ]
    return rule | {"versions": dated} if dated else rule


def test_the_program_engine_stops_and_answers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    program, tools = Program(tmp_path), require_program_tools()
    # This engine forgets the day of a page's rule too, if the rule has no last day.
    # Then its numbers count as older, and the output is left out.
    program.file("root", *map(_until_december, [*HELPERS, *FORMS.values()]))
    program.map(outputs=tuple(FORMS))
    root, slot_map = program.root, pa.load_slot_map(program.slots)
    means = Means(Tools(tools.composer, tools.program_engine))
    asked = root, slot_map, pa._load_inputs(root, slot_map), means
    if os.environ.get("AXIOM_COMPOSE_REF", PINNED) == PINNED:
        with pytest.raises(
            CompileError, match="a rule that the assembler writes"
        ) as no:
            assemble_what_stays(*asked)
        print("refused:", no.value)
        return
    assembly = assemble_what_stays(*asked)
    assert assembly.refusals == []
    file = root / PROGRAM_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(assembly.text)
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

    made = run(tools.composer, file, "-o", composed, "--rulespec-root", root)
    assert made.returncode == 0, made.stderr
    options = ("--program", composed, "--output", artifact)
    made = run(tools.program_engine, "compile", *options)
    assert made.returncode == 0, made.stderr
    print("engine", tools.program_engine_commit)
    for rule in json.loads(artifact.read_text())["program"]["derived"]:
        if rule["name"] in (STOP, "member_of_home_is_stated"):
            print(rule["name"], json.dumps(rule.get("versions"))[:300])

    def answer(name: str, inputs: list, relations: list) -> str:
        query = {
            "entity_id": "home",
            "period": {"period_kind": "month", **MONTH},
            "outputs": [f"answer_{name}"],
        }
        dataset = {"inputs": inputs, "relations": relations}
        text = json.dumps({"mode": "explain", "dataset": dataset, "queries": [query]})
        ran = run(
            *(tools.program_engine, "run-compiled", "--artifact", artifact), text=text
        )
        if ran.returncode:
            return f"stopped: {ran.stderr.strip()[-400:]}"
        [result] = json.loads(ran.stdout)["results"]
        [value] = result["outputs"].values()
        return str(value.get("outcome") or value["value"]["value"])

    facts = {"adult": ("bool", True), "counted_pay": ("decimal", "300")}
    inputs = [
        {
            "name": f"{MANUAL}/root#input.{name}",
            "entity": "Person",
            "entity_id": "ann",
            "interval": MONTH,
            "value": {"kind": kind, "value": value},
        }
        for name, (kind, value) in facts.items()
    ]
    relation = f"{MANUAL}/root#relation.member_of_home"
    people = [{"name": relation, "tuple": ["ann", "home"], "interval": MONTH}]
    nobody = {name: answer(name, [], []) for name in FORMS}
    ann = {name: answer(name, inputs, people) for name in FORMS}
    print("nobody:", json.dumps(nobody, indent=1))
    print("ann:", json.dumps(ann, indent=1))
    assert [
        name for name, said in nobody.items() if not said.startswith("stopped")
    ] == []
    assert [name for name, said in nobody.items() if STOP not in said] == []
    assert ann == ANN
