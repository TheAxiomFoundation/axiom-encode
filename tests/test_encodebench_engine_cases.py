"""Engine cases: the index, the bundle and the result of a case.

Modules and cases are invented, and a small function takes the place of the engine.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import encodebench_cli
from axiom_encode.harness import encodebench_engine_cases as ec
from axiom_encode.yaml_serialization import safe_dump_yaml

INDEX = Path(__file__).resolve().parents[1] / "benchmarks/encodebench_engine_cases.yaml"
FILE = "us-xx/policies/m/page-1.yaml"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _module(amount) -> str:
    return safe_dump_yaml({"format": "rulespec/v1", "amount": amount})


@pytest.fixture
def world(tmp_path):
    """A policy repository with a wrong and a cured module, a bundle and an index."""
    repo = tmp_path / "rulespec-us"
    (repo / FILE).parent.mkdir(parents=True)

    def git(*words):
        who = ("-c", "user.name=x", "-c", "user.email=x@example.org")
        run = ["git", "-C", str(repo), *who, *words]
        return subprocess.run(run, check=True, capture_output=True, text=True).stdout

    def land(text):
        (repo / FILE).write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "x")
        return git("rev-parse", "HEAD").strip()

    git("init", "-q")
    wrong = land(_module(155))

    class World:
        commit = wrong
        bundle = tmp_path / "bundle"
        index = tmp_path / "index.yaml"

        def __init__(self):
            self.repo, self.land, self.git = repo, land, git
            self.write()

        def write(self, body=None, **over):
            self.bundle.mkdir(exist_ok=True)
            case = {
                "period": "2026-01",
                "inputs": {"earned": 600},
                "answers": [200],
                "module_answer": "155",
                "quote": "words of the text",
                "place": "page 1",
                **(body or {}),
            }
            raw = json.dumps(case).encode()
            (self.bundle / "case-1.json").write_bytes(raw)
            self.entry = {
                "id": "case-1",
                "file": FILE,
                "output": "countable_income",
                "status": "known_open",
                "inputs": {
                    "case_sha256": _sha(raw),
                    "module_sha256": _sha(_module(155).encode()),
                    "policy_commit": wrong,
                },
                "labels": {"from": "readers", "people": 2, "read_on": "2026-12-24"},
                **over,
            }
            self.save(self.entry)

        def save(self, *cases):
            data = {"schema": ec.INDEX_SCHEMA, "cases": list(cases)}
            self.index.write_text(safe_dump_yaml(data))

        def run(self, monkeypatch, capsys, *words, engines=("one",)):
            monkeypatch.setattr(encodebench_cli, "engine_runner", _engine)
            args = ["--index", str(self.index), "--bundle", str(self.bundle)]
            args += ["--policy-repo", str(repo)]
            for engine in engines:
                args += ["--engine", engine]
            code = encodebench_cli.main(["engine-cases", *args, *words])
            said = capsys.readouterr()
            lines = [json.loads(line) for line in said.out.splitlines()]
            return code, lines, said.err

    return World()


def _engine(name):
    """Answers with the amount of the module that stands in the tree."""

    def run(tree, path, output, period, inputs):
        assert path.is_relative_to(tree / "us-xx")
        assert (output, period) == ("countable_income", "2026-01")
        amount = yaml.safe_load(path.read_text())["amount"]
        if imports := yaml.safe_load(path.read_text()).get("imports"):
            amount = yaml.safe_load((tree / imports[0]).read_text())["amount"]
        if amount in ("no row", "broken"):
            return None, f"does not run: {amount}"
        if isinstance(amount, (bool, str)):
            return amount, None
        return str(amount + (1 if str(name) == "other" else 0)), None

    return run


def test_a_known_open_fault_is_counted_and_does_not_fail(world, monkeypatch, capsys):
    code, (line, total), _ = world.run(monkeypatch, capsys)
    assert code == 0
    assert (line["result"], line["answers"]) == (ec.OPEN, ["155"])
    assert line["module_file"] == "as in the index"
    assert total["results"] == {ec.OPEN: 1} and total["failed"] == []


def test_a_new_encode_that_cures_the_fault_must_change_the_index(
    world, monkeypatch, capsys
):
    # The module has no import: it must come from the asked commit all the same.
    cured = world.land(_module(200))
    code, (line, total), _ = world.run(monkeypatch, capsys, "--policy-commit", cured)
    assert code == 1 and line["result"] == ec.FIXED
    assert (line["module_file"], line["policy_commit"]) == ("changed", cured)
    assert total["failed"] == ["case-1"]
    world.save({**world.entry, "status": "active"})
    code, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", cured)
    assert (code, line["result"]) == (0, ec.PASS)
    code, (line, _), _ = world.run(monkeypatch, capsys)
    assert (code, line["result"]) == (1, ec.FAIL)


def test_two_answers_when_the_text_leaves_both_open(world, monkeypatch, capsys):
    world.write({"answers": [200, 155]})
    assert world.run(monkeypatch, capsys)[1][0]["result"] == ec.FIXED


def test_two_engines_must_agree(world, monkeypatch, capsys):
    world.write({"answers": [156]})
    code, (line, _), _ = world.run(monkeypatch, capsys, engines=("one", "other"))
    assert (code, line["result"]) == (1, ec.DIFFER)
    assert line["answers"] == ["155", "156"]
    # Two wrong answers that are not equal also differ, on a later module too.
    world.write()
    later = world.land(_module(170))
    for commit in (world.commit, later):
        words = ("--policy-commit", commit)
        code, (line, _), _ = world.run(
            monkeypatch, capsys, *words, engines=("one", "other")
        )
        assert (code, line["result"]) == (1, ec.DIFFER)


def _on(world, amount, body, *, known=True):
    """The case on a new module; ``known``: the index names that module."""
    commit = world.land(_module(amount))
    world.write(body)
    if known:
        digest = _sha(_module(amount).encode())
        inputs = {"module_sha256": digest, "policy_commit": commit}
        world.save({**world.entry, "inputs": {**world.entry["inputs"], **inputs}})
    return commit


NO_ROW = {"module_answer": None, "module_problem": "no row"}


@pytest.mark.parametrize(
    "amount, known, code, result",
    [
        ("no row", True, 0, ec.OPEN),
        ("no row", False, 1, ec.REWRITE),
        # Another error of the engine is not the known fault.
        ("broken", True, 1, ec.REWRITE),
        (156, True, 1, ec.CHANGED),
    ],
)
def test_no_value_is_a_wrong_answer_only_where_the_case_says_so(
    world, monkeypatch, capsys, amount, known, code, result
):
    commit = _on(world, amount, NO_ROW, known=known)
    got, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", commit)
    assert (got, line["result"]) == (code, result)


@pytest.mark.parametrize("amount", [True, "undetermined"])
def test_a_value_of_another_kind_needs_a_new_case(world, monkeypatch, capsys, amount):
    commit = _on(world, amount, {}, known=False)
    code, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", commit)
    assert (code, line["result"]) == (1, ec.REWRITE)


def test_an_undetermined_answer_is_no_wrong_yes(world, monkeypatch, capsys):
    commit = _on(world, "undetermined", {"answers": ["text"]}, known=False)
    code, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", commit)
    assert (code, line["result"]) == (1, ec.REWRITE)


def test_the_module_of_the_index_must_give_the_known_value(world, monkeypatch, capsys):
    world.write({"module_answer": "154"})
    code, (line, _), _ = world.run(monkeypatch, capsys)
    assert (code, line["result"]) == (1, ec.CHANGED)


TABLE = "us-xx/policies/m/table.yaml"


def test_an_import_comes_from_the_asked_commit(world, monkeypatch, capsys):
    """Also with a branch name that the scratch clone would read otherwise."""
    importing = safe_dump_yaml({"imports": [TABLE], "amount": 0})
    (world.repo / TABLE).write_text(_module(155))
    wrong = world.land(importing)
    inputs = {"module_sha256": _sha(importing.encode()), "policy_commit": wrong}
    world.write()
    world.save({**world.entry, "inputs": {**world.entry["inputs"], **inputs}})
    (world.repo / TABLE).write_text(_module(200))
    cured = world.land(importing)
    world.git("update-ref", "refs/remotes/origin/main", cured)
    world.git("reset", "-q", "--hard", wrong)
    assert world.run(monkeypatch, capsys)[1][0]["result"] == ec.OPEN
    for name in (cured, "origin/main"):
        code, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", name)
        assert (code, line["result"]) == (1, ec.FIXED)
        assert (line["policy_commit"], line["module_file"]) == (
            cured,
            "as in the index",
        )


def test_nothing_of_the_case_before_stays(world, monkeypatch, capsys):
    """The second module imports a table that only the first commit has."""
    first = dict(world.entry)
    importing = safe_dump_yaml({"imports": [FILE], "amount": 0})
    other = "us-xx/policies/m/page-2.yaml"
    (world.repo / other).write_text(importing)
    commit = world.land(_module(170))
    inputs = {"module_sha256": _sha(importing.encode()), "policy_commit": commit}
    world.write({"module_answer": "170"})
    raw = (world.bundle / "case-1.json").read_bytes()
    (world.bundle / "case-2.json").write_bytes(raw)
    inputs["case_sha256"] = _sha(raw)
    second = {**world.entry, "id": "case-2", "file": other, "inputs": inputs}
    world.write()
    world.save(first, second)
    code, (one, two, _), _ = world.run(monkeypatch, capsys)
    assert (code, one["answers"], two["answers"]) == (0, ["155"], ["170"])


@pytest.mark.parametrize(
    "body",
    [
        {"answers": []},
        {"answers": 200},
        {"answers": [None]},
        {"inputs": []},
        {"module_answer": None},
        {"module_problem": "no row"},
    ],
)
def test_a_wrong_case_body_stops_the_run(world, monkeypatch, capsys, body):
    world.write(body)
    assert world.run(monkeypatch, capsys)[0] == 2


def test_a_module_that_is_gone_needs_a_new_case(world, monkeypatch, capsys):
    world.git("rm", "-q", FILE)
    world.git("commit", "-q", "-m", "x")
    gone = world.git("rev-parse", "HEAD").strip()
    code, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", gone)
    assert (code, line["result"]) == (1, ec.REWRITE)


def test_wrong_files_and_commits_stop_the_run(world, monkeypatch, capsys):
    for name in ("0" * 40, ""):
        code, _, error = world.run(monkeypatch, capsys, "--policy-commit", name)
        assert code == 2 and "no commit" in error
    changed = {**world.entry["inputs"], "module_sha256": "1" * 64}
    world.save({**world.entry, "inputs": changed})
    code, _, error = world.run(monkeypatch, capsys)
    assert code == 2 and "another module" in error
    world.save(world.entry)
    path = world.bundle / "case-1.json"
    path.write_bytes(path.read_bytes() + b"\n")
    code, _, error = world.run(monkeypatch, capsys)
    assert code == 2 and "another case" in error
    path.unlink()
    code, _, error = world.run(monkeypatch, capsys)
    assert code == 2 and "not in the bundle" in error
    code, _, error = world.run(monkeypatch, capsys, "--only", "none")
    assert code == 2 and "no case" in error


@pytest.mark.parametrize(
    "over",
    [
        {"id": "Case 1"},
        {"file": "us-xx/../secret.yaml"},
        {"file": "/us-xx/page.yaml"},
        {"output": "two words"},
        {"status": "open"},
        {"labels": {"from": "readers", "people": 1, "read_on": "2026-12-24"}},
        {"labels": {"from": "author", "people": 2, "read_on": "2026-12-24"}},
        {"labels": {"from": "readers", "people": 2, "read_on": "2026-13-24"}},
        {"inputs": {"case_sha256": "0" * 64, "module_sha256": "0" * 64}},
        {"answers": [200]},
    ],
)
def test_the_index_refuses_a_wrong_case(world, over):
    world.save({**world.entry, **over})
    with pytest.raises(ec.CheckCaseError):
        ec.load_index(world.index)


def test_one_case_stands_once(world):
    world.save(world.entry, world.entry)
    with pytest.raises(ec.CheckCaseError, match="stands twice"):
        ec.load_index(world.index)
    world.save(world.entry, {**world.entry, "id": "case-2"})
    with pytest.raises(ec.CheckCaseError, match="stands twice"):
        ec.load_index(world.index)


def test_the_stored_index_is_valid_and_holds_no_answer():
    index = ec.load_index(INDEX)
    assert len(index.cases) == 15
    assert {case.status for case in index.cases} == {ec.KNOWN_OPEN}
    stored = yaml.safe_load(INDEX.read_text())["cases"]
    names = {"id", "file", "output", "status", "inputs", "labels"}
    assert all(set(case) == names for case in stored)
