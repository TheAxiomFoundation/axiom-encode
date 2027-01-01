"""Programs of the composer: the request waits on main, the script writes the file.

A made-up State with signed pages, and a stand-in for the composer and the engine.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode import program_build
from axiom_encode.program_check import __main__ as command
from axiom_encode.program_check import composed
from axiom_encode.program_check.change import CheckError, changes
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_check_repo import RulesRepo
from tests.program_stand_in import stand_in, without_the_tools  # noqa: F401
from tests.test_program_assemble import _slot_map, _tree
from tests.test_program_assemble_check import (
    PROGRAM_FILE,
    _commit_generated,
    _sign,
)
from tests.test_program_assemble_check import SLOT_MAP_FILE as STANDS

WAITS = ".axiom/composer/waiting/us-xx/snap/fy-2026.request.yaml"
FACTS = ".axiom/composer/facts.yaml"
PINS = ".axiom/workflow-toolchain.toml"
REFS = {
    "axiom_assembled_compose_ref": "a" * 40,
    "axiom_artifact_rules_engine_ref": "b" * 40,
}
WRITER = composed.Writer(
    *(Path("/bin/sh"), Path("/bin/sh"), "rulespec-us"), TEST_APPLY_PUBLIC_KEY_B64
)


def _pinned(**other: str) -> str:
    """Main's pins. None of them names this check."""
    lines = "".join(f'{key} = "{ref}"\n' for key, ref in {**REFS, **other}.items())
    return f"[workflow_toolchain]\n{lines}"


class Repo(RulesRepo):
    """Main has the pages, the facts and a request that waits."""

    writer: composed.Writer | None = WRITER

    def __init__(self, folder: Path) -> None:
        # The clone has another name than the repository, as in the workflow.
        self.root = folder / "rules"
        made = folder / "rulespec-us"
        _tree(made)
        _sign(made)
        slots = _slot_map(folder / "slots.yaml")
        self.request = slots.read_text()
        self.program = _commit_generated(made, slots).decode()
        (made / PROGRAM_FILE).unlink()
        made.rename(self.root)
        self.git("init", "-q", "-b", "main")
        for name, value in (("user.name", "t"), ("user.email", "t@example.org")):
            self.git("config", name, value)
        self.write({WAITS: self.request, PINS: _pinned()})
        self.commit("pages, facts and a request")

    def check(self, head: str, key: str | None = TEST_APPLY_PUBLIC_KEY_B64):
        steps = changes(self.root, head, "refs/heads/main")
        return [
            point
            for step in steps
            for point in command.refusals(step, key, self.writer)
        ]

    @property
    def built(self) -> dict[str, str | None]:
        """What the change with the program does."""

        return {WAITS: None, STANDS: self.request, PROGRAM_FILE: self.program}


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def one(refused: list[str]) -> str:
    assert len(refused) == 1, refused
    return refused[0]


def test_a_program_comes_with_the_request_that_waited(repo) -> None:
    assert repo.refused(repo.built) == []
    # Nothing is left behind in the clone.
    assert len(repo.git("worktree", "list").splitlines()) == 1


def test_a_request_waits_at_one_place(repo) -> None:
    stands = f"this one stands at {STANDS}, or waits at {WAITS}"
    for path in (
        *("snap.yaml", STANDS.replace("6", "7"), WAITS.replace("6", "7")),
        WAITS.replace(".request", ".slot-map"),
    ):
        repo.again()
        said = one(repo.refused({path: repo.request}))
        assert said == f"{path}: a request of the composer; {stands}"


def test_a_request_that_waits_may_change_or_go(repo) -> None:
    repo.writer = None
    assert repo.refused({WAITS: f"{repo.request}# more\n"}) == []
    repo.again()
    assert repo.refused({WAITS: None}) == []


def test_request_and_program_are_two_changes(repo) -> None:
    repo.refused({WAITS: None})
    repo.land()
    why = f"its request {STANDS} doesn't wait on main, at {WAITS}"
    built = {path: text for path, text in repo.built.items() if text}
    assert repo.refused(built) == [f"{PROGRAM_FILE}: {why}"]


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({STANDS: "# more"}, f"its request {STANDS} doesn't wait on main, at {WAITS}"),
        ({WAITS: ""}, f"its request stands at {STANDS} now, so {WAITS} goes"),
        (
            {PROGRAM_FILE: None},
            f"there is no such program yet, so its request waits at {WAITS}",
        ),
    ],
)
def test_the_request_moves_as_it_waited(repo, change, why) -> None:
    built = repo.built
    for path, more in change.items():
        built[path] = None if more is None else repo.request + more
    built = {path: text for path, text in built.items() if text or path == WAITS}
    assert repo.refused(built) == [f"{PROGRAM_FILE}: {why}"]


def test_a_program_that_the_script_does_not_write_is_refused(repo) -> None:
    built = repo.built | {PROGRAM_FILE: repo.program.replace("outputs:", "outputs: ")}
    said = one(repo.refused(built))
    assert said.startswith(f"{PROGRAM_FILE}: the committed bytes differ")


def test_the_tools_find_the_rules_by_the_repositorys_name(repo, monkeypatch) -> None:
    names = []

    def build(root: Path, *rest):
        names.append(root.name)
        return stand_in(root, *rest)

    monkeypatch.setattr(program_build, "compile_program", build)
    assert repo.refused(repo.built) == []
    assert set(names) == {"rulespec-us"}


@pytest.mark.parametrize(
    "path",
    [
        *(FACTS, PINS, ".axiom/dated-rule-series.json", "us-xx/policies/a.test.yaml"),
        *("tools/extend_program_years.py", "tests/test_guard.py", "README.txt"),
        *(".github/workflows/checks.yml", ".axiom/encoding-manifests/us-xx/new.json"),
    ],
)
def test_nothing_else_comes_with_the_program(repo, path) -> None:
    said, *_ = repo.refused({**repo.built, path: "{}\n"})
    assert said.startswith(f"{PROGRAM_FILE}: {path} can't change together with")


def test_texts_and_other_programs_come_with_the_program(repo) -> None:
    old = PROGRAM_FILE.replace("fy-2026", "fy-2025")
    repo.write({old: "program: us-xx/snap\noutputs: [x]\n"})
    repo.commit("a program by hand")
    later = WAITS.replace("fy-2026", "fy-2027")
    waits = repo.request.replace("fy-2026.yaml", "fy-2027.yaml")
    more = {old: None, "README.md": "More\n", later: waits}
    assert repo.refused({**repo.built, **more}) == []


def test_the_script_reads_facts_and_pages_from_main(repo) -> None:
    # The list of facts loses one that the program asks for.
    facts = yaml.safe_load(repo.read(FACTS))
    fewer = yaml.safe_dump(facts | {"facts": facts["facts"][1:]})
    assert repo.refused({FACTS: fewer}) == []
    repo.land()
    assert any(
        "committed bytes differ" in why or "fact" in why
        for why in repo.refused(repo.built)
    )


def test_a_program_may_be_written_again_for_the_same_request(repo) -> None:
    assert repo.refused({**repo.built, PROGRAM_FILE: repo.program + "# more\n"})
    repo.land()
    assert repo.refused({PROGRAM_FILE: repo.program}) == []
    repo.again()
    assert one(repo.refused({PROGRAM_FILE: repo.program + "# again\n"}))


def test_a_program_goes_with_its_request(repo) -> None:
    repo.refused(repo.built)
    repo.land()
    said = one(repo.refused({STANDS: None}))
    assert said == f"{PROGRAM_FILE}: its request {STANDS} is gone, or no ordinary file"
    repo.again()
    said = one(repo.refused({PROGRAM_FILE: None}))
    assert said.endswith(
        f"there is no such program yet, so its request waits at {WAITS}"
    )
    repo.again()
    assert repo.refused({PROGRAM_FILE: None, STANDS: None}) == []


def test_a_program_that_stood_there_before_is_written_again_too(repo) -> None:
    repo.refused(repo.built)
    repo.land()
    repo.refused({PROGRAM_FILE: None, STANDS: None})
    repo.land()
    repo.refused({"README.md": "Main is more than a step further.\n"})
    repo.land()
    said = one(repo.refused({PROGRAM_FILE: repo.program}))
    assert said == f"{PROGRAM_FILE}: a program of the composer comes with its request"
    repo.again()
    back = {PROGRAM_FILE: repo.program, STANDS: repo.request}
    said = one(repo.refused(back))
    assert said.endswith(f"its request {STANDS} doesn't wait on main, at {WAITS}")
    repo.again()
    assert repo.refused({WAITS: repo.request}) == []
    repo.land()
    assert repo.refused(repo.built) == []
    repo.again()
    repo.writer = None
    assert "are needed to write it again" in one(repo.refused(repo.built))


def test_a_page_without_a_signature_refuses_the_program(repo) -> None:
    for record in (repo.root / ".axiom/encoding-manifests").rglob("*.json"):
        record.unlink()
    repo.commit("no records")
    said = repo.refused(repo.built)
    assert said and all("is not signed" in point for point in said)


def test_a_marked_test_may_not_drop_out_with_a_new_program(repo) -> None:
    page = "us-xx/policies/agency/manual/payments.yaml"
    rules = yaml.safe_load(repo.read(page))
    marked = {"requirement": {"benefit": "snap", "puts_out": "household"}}
    rules["rules"][0]["metadata"] = marked
    asks = {"outputs": ["program_benefit", "payment_allowed_amount"]}
    scope = {"scope": {"state": ["policies/agency/manual/payments"]}}
    by_hand = yaml.safe_dump({"program": "us-xx/snap", **asks, **scope})
    repo.write({page: yaml.safe_dump(rules), PROGRAM_FILE: by_hand})
    _sign(repo.root)
    repo.write({PINS: _pinned()})
    repo.commit("a program by hand, with a marked test")
    said = one(repo.refused(repo.built))
    assert "payment_allowed_amount" in said and "drops out" in said


def test_a_program_with_a_request_has_no_record_of_later_years(repo) -> None:
    record = ".axiom/program-years/us-xx/snap/fy-2026.json"
    said = one(repo.refused({**repo.built, record: "{}"}))
    assert record in said and "it has a request" in said


def test_a_request_of_another_program_does_not_count(repo) -> None:
    # Main got it before this check, or without it.
    other = repo.request.replace("fy-2026.yaml", "fy-2027.yaml")
    assert other != repo.request
    repo.write({STANDS: other, PROGRAM_FILE: "program: x\noutputs: [y]\n"})
    repo.commit("by hand")
    said = one(repo.refused({PROGRAM_FILE: repo.program}))
    assert said == f"{PROGRAM_FILE}: {STANDS} is the request of another program"


def test_nothing_is_written_again_from_a_change_that_is_refused(repo) -> None:
    built = repo.built | {PROGRAM_FILE: repo.program + "# more\n"}
    said = one(repo.refused(built | {"snap.yaml": repo.program}))
    assert said.startswith("snap.yaml: a program file")


def test_without_the_tools_the_program_is_refused(repo) -> None:
    repo.writer = None
    said = one(repo.refused(repo.built))
    assert said.endswith("the composer and the engine are needed to write it again")


@pytest.mark.parametrize(
    "change", [{"public_key": None}, {"composer": Path("/bin/there-is-none")}]
)
def test_a_script_that_cannot_run_refuses(repo, change) -> None:
    repo.writer = composed.Writer(**{**vars(WRITER), **change})
    assert "no program can be written again: " in one(repo.refused(repo.built))
    assert len(repo.git("worktree", "list").splitlines()) == 1


# --- the commits of the tools ------------------------------------------------------


def _pins(repo: Repo, edit: dict[str, str | None]) -> int:
    repo.refused(edit)
    head = ["--head", repo.merged(), "--main-ref", "refs/heads/main"]
    return command.main(["--repo", str(repo.root), *head, "--pins"])


def test_main_names_the_tools(repo, capsys) -> None:
    # The change can't name others.
    others = _pinned(**dict.fromkeys(REFS, "e" * 40))
    assert _pins(repo, {**repo.built, PINS: others}) == 0
    said = dict(line.split("=") for line in capsys.readouterr().out.splitlines())
    assert said == {"composer": "a" * 40, "engine": "b" * 40}
    repo.again()
    # A request that only waits, or another file, needs none.
    assert _pins(repo, {WAITS: f"{repo.request}# more\n", "README.md": "x"}) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (_pinned(axiom_assembled_compose_ref="main"), "no whole commit"),
        (_pinned(axiom_artifact_rules_engine_ref="B" * 40), "no whole commit"),
        ("[workflow_toolchain]\naxiom_assembled_compose_ref = 7\n", "can't be read"),
        ("x", "can't be read"),
        (None, "can't be read"),
    ],
)
def test_a_tool_that_main_does_not_name_stops_the_check(
    repo, capsys, text, why
) -> None:
    repo.write({PINS: text})
    repo.commit("tools")
    assert _pins(repo, repo.built) == 2
    said = capsys.readouterr()
    assert said.out == "" and why in said.err
    repo.again()
    assert why in one(repo.refused(repo.built))


def test_a_tool_that_moves_ahead_in_the_queue_stops_the_program(repo) -> None:
    repo.git("checkout", "-q", "-b", "queue")
    repo.write({PINS: _pinned(axiom_assembled_compose_ref="e" * 40)})
    repo.commit("another composer")
    repo.write(repo.built)
    found = repo.check(repo.commit("the program"))
    assert "a change ahead of this one moves the composer" in one(found)


def test_a_text_that_is_no_request_has_no_place() -> None:
    with pytest.raises(CheckError):
        composed.places(b"program: x")
