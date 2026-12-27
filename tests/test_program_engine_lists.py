"""A trial that is never merged: an imported list is read once.

Small made-up files, built with the real composer and the engine that compiles the
programs. It prints which relation each rule reads, and what the rule counts when the
list is given under one file's address, under two, or under none.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from axiom_encode import program_assemble as pa
from axiom_encode import program_left_out
from axiom_encode.program_compiled import Tools
from axiom_encode.program_left_out import Means, assemble_what_stays
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.real_engine import require_program_tools
from tests.test_program_assemble_check import COMMIT
from tests.test_program_stops import (
    MANUAL,
    MONTH,
    PROGRAM_FILE,
    RELATION,
    Program,
    _of,
    _rule,
)


OLD_COMPOSER = os.environ.get("AXIOM_COMPOSE_REF", "fabe0b3b").startswith("fabe0b3b")


def _relations(node) -> set[str]:
    if isinstance(node, dict):
        found = {str(node["relation"])} if "relation" in node else set()
        return found.union(*map(_relations, node.values()))
    if isinstance(node, list):
        return set().union(*map(_relations, node))
    return set()


@pytest.fixture
def built(tmp_path: Path, monkeypatch):
    """Assemble and compile a program: (what the assembler refuses, a way to ask)."""

    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    if OLD_COMPOSER:  # It loses the last day of the assembler's own rules.
        monkeypatch.setattr(program_left_out, "_need_as_written", lambda *_: None)
    tools, program = require_program_tools(), Program(tmp_path)
    root = program.root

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

    def build(label: str):
        slot_map = pa.load_slot_map(program.slots)
        means = Means(Tools(tools.composer, tools.program_engine))
        inputs = pa._load_inputs(root, slot_map)
        assembly = assemble_what_stays(root, slot_map, inputs, means)
        reasons = [f"{one.op} {one.slot}: {one.reason}" for one in assembly.refusals]
        print(f"\\n== {label}: refused {json.dumps(reasons, indent=1)}")
        file = root / PROGRAM_FILE
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(assembly.text)
        composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"
        made = run(tools.composer, file, "-o", composed, "--rulespec-root", root)
        assert made.returncode == 0, made.stderr
        options = ("--program", composed, "--output", artifact)
        made = run(tools.program_engine, "compile", *options)
        assert made.returncode == 0, made.stderr
        compiled = json.loads(artifact.read_text())["program"]
        for rule in compiled["derived"]:
            if rule.get("id") and (read := _relations(rule)):
                print(f"{rule['id']} reads {sorted(read)}")

        def count(output: str, *lists: str) -> str:
            given = [
                {"name": name, "tuple": [who, "home"], "interval": MONTH}
                for name in lists
                for who in ("ann", "bo")
            ]
            query = {
                "entity_id": "home",
                "period": {"period_kind": "month", **MONTH},
                "outputs": [output],
            }
            dataset = {"inputs": [], "relations": given}
            asked = {"mode": "explain", "dataset": dataset, "queries": [query]}
            options = ("run-compiled", "--artifact", artifact)
            ran = run(tools.program_engine, *options, text=json.dumps(asked))
            if ran.returncode:
                said = f"stopped: {ran.stderr.strip()[-300:]}"
            else:
                [value] = json.loads(ran.stdout)["results"][0]["outputs"].values()
                said = str(value["value"]["value"])
            shown = [name.removeprefix(f"{MANUAL}/") for name in lists]
            print(f"{output.removeprefix(MANUAL)} with {shown}: {said}")
            return said

        return reasons, count

    return program, build


def _size(name: str, relation: str = "member_of_home") -> dict:
    return _rule(name, "Household", "Integer", f"len({relation})")


def _list(file: str) -> str:
    return f"{MANUAL}/{file}#relation.member_of_home"


def test_each_file_reads_its_own_list_once(built) -> None:
    program, build = built
    program.file("kin", RELATION, _size("kin_size"))
    program.file("root", RELATION, _size("size"), imports=("kin",))
    program.map(outputs=("size", "kin_size"))
    reasons, count = build("two files, each with its list")
    both = _list("root"), _list("kin")
    said = {
        output: [count(output, *lists) for lists in (both, both[:1], both[1:], ())]
        for output in ("answer_size", "answer_kin_size")
    }
    for page in ("root#size", "kin#kin_size"):
        for lists in (both, both[:1], both[1:], ("member_of_home",), ()):
            count(f"{MANUAL}/{page}", *lists)
    assert reasons == [] or OLD_COMPOSER
    for answers in said.values():
        assert answers[0] == "2"
        assert all(answer.startswith("stopped") for answer in answers[1:])


@pytest.mark.parametrize("what", ["kin#member_of_home", "kin"])
def test_an_imported_list_is_read_once(built, what: str) -> None:
    program, build = built
    program.file("kin", RELATION, _size("kin_size"))
    program.file("third", RELATION, _size("third_size"))
    program.file("root", _size("size"), imports=(what, "third"))
    program.map(outputs=("size", "third_size"))
    reasons, count = build(f"a list imported as {what}")
    kin, third = _list("kin"), _list("third")
    for lists in ((kin,), (third,), (kin, third), ("member_of_home",), ()):
        count(f"{MANUAL}/root#size", *lists)
        count("answer_size", *lists)
    assert any("its own file doesn't declare it" in reason for reason in reasons)


def test_a_list_of_things_that_nobody_gives(built) -> None:
    program, build = built
    payments = _of("payment_of_home", "Payment", "Household")
    program.file("root", payments, _size("size", "payment_of_home"))
    program.map(outputs=("size",))
    reasons, count = build("a list of payments")
    said = count("answer_size")
    assert reasons != [] or said.startswith("stopped")
