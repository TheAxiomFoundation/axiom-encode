"""A trial that is never merged: one person on the lists of two files.

File ``part`` has a list and says who takes part. File ``root`` has a list of its own
and adds up the pay of those who take part. Three people, and one of them doesn't.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_left_out
from axiom_encode.program_compiled import Tools
from axiom_encode.program_left_out import Means, assemble_what_stays
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.real_engine import require_program_tools
from tests.test_program_assemble import STATE, write_facts
from tests.test_program_assemble_check import COMMIT
from tests.test_program_stops import (
    MANUAL,
    MONTH,
    PROGRAM_FILE,
    RELATION,
    Program,
    _rule,
    _usd,
    _yes,
)

OLD_COMPOSER = os.environ.get("AXIOM_COMPOSE_REF", "fabe0b3b").startswith("fabe0b3b")
PAY = {"ann": "100", "bo": "20", "cy": "3"}
#: ``bo`` doesn't take part, because of a fact that only file ``part`` reads.
BARRED = {"ann": False, "bo": True, "cy": False}


@pytest.fixture
def ask(tmp_path: Path, monkeypatch, request):
    """Ask the assembled program, with each file's list as given: (part's, root's)."""

    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    if OLD_COMPOSER:  # It loses the last day of the assembler's own rules.
        monkeypatch.setattr(program_left_out, "_need_as_written", lambda *_: None)
    tools, program = require_program_tools(), Program(tmp_path)
    root = program.root
    takes_part = _yes("takes_part", "not barred", entity="Person")
    size = _rule(
        "size", "Household", "Integer", "count_where(member_of_home, takes_part)"
    )
    program.file("part", RELATION, takes_part, size)
    counted = _usd("counted", "if takes_part: pay else: 0", entity="Person")
    out = _usd("out", "sum(member_of_home.counted)")
    program.file("root", RELATION, counted, out, imports=("part#takes_part",))
    for file in ("part", "root"):
        # This engine forgets the first day of a rule that has no last day.
        path = root / STATE / f"{file}.yaml"
        page = yaml.safe_load(path.read_text())
        for rule in page["rules"]:
            for version in rule.get("versions", ()):
                version["effective_to"] = "2026-12-31"
        path.write_text(yaml.safe_dump(page, sort_keys=False))
    program.map(outputs=("out", "size"))
    facts = {"barred": ("Person", "yes or no"), "pay": ("Person", "amount")}
    write_facts(root, facts, program.lists())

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

    slot_map = pa.load_slot_map(program.slots)
    means = Means(Tools(tools.composer, tools.program_engine))
    inputs = pa._load_inputs(root, slot_map)
    assembly = assemble_what_stays(root, slot_map, inputs, means)
    print(
        "\nrefused:",
        [f"{one.op} {one.slot}: {one.reason}" for one in assembly.refusals],
    )
    print("asked for:", json.dumps(assembly.report["lists"]))
    file = root / PROGRAM_FILE
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(assembly.text)
    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"
    made = run(tools.composer, file, "-o", composed, "--rulespec-root", root)
    assert made.returncode == 0, made.stderr
    options = ("--program", composed, "--output", artifact)
    made = run(tools.program_engine, "compile", *options)
    assert made.returncode == 0, made.stderr

    def answer(part: str, own: str, output: str = "answer_out", without=()) -> str:
        people = [*part.split(), *own.split()]
        inputs = [
            {
                "name": f"{MANUAL}/{name}",
                "entity": "Person",
                "entity_id": who,
                "interval": MONTH,
                "value": {"kind": kind, "value": values[who]},
            }
            for name, kind, values in (
                ("part#input.barred", "bool", BARRED),
                ("root#input.pay", "decimal", PAY),
            )
            for who in dict.fromkeys(people)
            if (name.rpartition(".")[2], who) not in without
        ]
        relations = [
            {
                "name": f"{MANUAL}/{file}#relation.member_of_home",
                "tuple": [who, "home"],
                "interval": MONTH,
            }
            for file, given in (("part", part), ("root", own))
            for who in given.split()
        ]
        query = {
            "entity_id": "home",
            "period": {"period_kind": "month", **MONTH},
            "outputs": [output],
        }
        dataset = {"inputs": inputs, "relations": relations}
        asked = {"mode": "explain", "dataset": dataset, "queries": [query]}
        options = ("run-compiled", "--artifact", artifact)
        ran = run(tools.program_engine, *options, text=json.dumps(asked))
        if ran.returncode:
            said = f"stopped: {ran.stderr.strip()[-260:]}"
        else:
            [value] = json.loads(ran.stdout)["results"][0]["outputs"].values()
            said = str(value["value"]["value"])
        print(f"{output} | part: {part} | root: {own} | {said}")
        return said

    return answer


def test_a_person_is_the_same_on_both_lists(ask) -> None:
    # Everybody but bo: 100 + 3.
    for own in ("ann bo cy", "cy bo ann", "bo cy ann"):
        assert ask("ann bo cy", own) == "103"
    assert ask("ann cy", "cy ann") == "103"
    assert ask("ann bo", "bo ann") == "100"


def test_somebody_on_one_list_only(ask) -> None:
    same = "state_the_same_people_in_every_relation_of_member_of_home"
    for part, own in (("ann bo", "ann bo cy"), ("ann bo cy", "ann bo")):
        assert same in ask(part, own)
    # As many people on both lists, and not the same ones: the program doesn't see it.
    # The sum is the one of the people on root's own list.
    assert [ask("ann bo", "ann cy"), ask("ann cy", "ann bo")] == ["103", "100"]
    # Nobody said whether cy takes part.
    silent = ask("ann bo cy", "ann bo cy", without={("barred", "cy")})
    assert silent.startswith("stopped")
