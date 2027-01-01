"""Programs of the composer: the request waits on main, the script writes the file.

A made-up State with signed pages, and a stand-in for the composer and the engine.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_build
from axiom_encode.program_check import __main__ as command
from axiom_encode.program_check import composed
from axiom_encode.program_check.change import CheckError, changes
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_check_repo import YEARS, YEARS_SCRIPT, RulesRepo
from tests.program_stand_in import stand_in, without_the_tools  # noqa: F401
from tests.test_program_assemble import PAGE, STATE, _module, _rule, _slot_map, _tree
from tests.test_program_assemble import _write as _write_page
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

    def write_again(self, request: str) -> str:
        """What the script writes from this request and the files that are here."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder, "rulespec-us")
            shutil.copytree(self.root, root, ignore=shutil.ignore_patterns(".git"))
            slots = Path(folder, "slots.yaml")
            slots.write_text(request)
            (root / PROGRAM_FILE).parent.mkdir(parents=True, exist_ok=True)
            return _commit_generated(root, slots).decode()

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
        # Where requests wait, but no request.
        *(WAITS.replace(".request.yaml", ".txt"), WAITS.replace("2026", "2027")),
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


def test_a_page_that_sets_a_rule_comes_into_the_program(repo) -> None:
    """Main gets a page of the pool that sets a rule of the program, and the file that
    leaves this rule to the page."""
    manual = STATE.replace("/", ":", 1)
    place, law = f"{manual}/allowance#state_allowance", f"{manual}/law"
    page = f"{manual}/sets"
    gives = {"type": "delegates", "target": place}
    sets = {
        "type": "sets",
        "target": place,
        "value": f"{page}#amount",
        "basis": {"delegation": f"{law}#gives"},
    }
    amount = _rule("amount", "Household", "Money", "rent_paid + 1", unit="USD")
    for file, name, said, imports, *rules in (
        ("law", "gives", gives, []),
        ("sets", "sets", sets, [law], amount),
    ):
        record = {"name": name, "kind": "source_relation", "source_relation": said}
        payload = _module(PAGE, [record, *rules], imports=imports)
        _write_page(repo.root, f"{STATE}/{file}.yaml", payload)
    _sign(repo.root)
    repo.write({PINS: _pinned()})
    repo.commit("two more pages")
    reason = f"{page} sets it, and the program doesn't load that page"
    assert reason in repo.refused(repo.built)[0]
    repo.again()
    request = repo.request.replace("roots:\n", f"roots:\n- {page}\n")
    assert repo.refused({WAITS: request}) == []
    repo.land()
    written = repo.write_again(request)
    assert "policies/agency/manual/sets" in written
    assert repo.refused({WAITS: None, STANDS: request, PROGRAM_FILE: written}) == []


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
    # Main's last change took both away, so they may come back together.
    back = {PROGRAM_FILE: repo.program, STANDS: repo.request}
    assert repo.refused(back) == []
    repo.again()
    said = one(repo.refused({**back, PROGRAM_FILE: f"{repo.program}# more\n"}))
    assert "the committed bytes differ" in said
    repo.again()
    assert repo.refused({WAITS: repo.request}) == []
    repo.land()
    assert repo.refused(repo.built) == []
    repo.again()
    repo.writer = None
    assert "are needed to write it again" in one(repo.refused(repo.built))


# --- main's last change is undone ---------------------------------------------------

OLDER = PROGRAM_FILE.replace("fy-2026", "fy-2025")
BY_HAND = "program: us-xx/snap\noutputs: [x]\n"


def test_the_whole_change_may_be_taken_back(repo) -> None:
    """The new program takes the place of one by hand, and the way back is open, also
    when main has moved on."""
    repo.write({OLDER: BY_HAND})
    repo.commit("a program by hand")
    assert repo.refused({**repo.built, OLDER: None}) == []
    repo.land()
    repo.refused({"README.md": "Main is a step further.\n"})
    repo.land()
    back = {PROGRAM_FILE: None, STANDS: None, WAITS: repo.request, OLDER: BY_HAND}
    assert repo.refused(back) == []
    # The one by hand doesn't come back beside the new one.
    repo.again()
    said = one(repo.refused({OLDER: BY_HAND}))
    assert said.startswith(f"{OLDER}: {PROGRAM_FILE} has the same name (us-xx-snap)")


def test_a_program_by_hand_comes_back_to_the_same_place(repo) -> None:
    repo.write({PROGRAM_FILE: BY_HAND})
    repo.commit("a program by hand")
    assert repo.refused(repo.built) == []
    repo.land()
    repo.refused({"README.md": "Main is a step further.\n"})
    repo.land()
    back = {PROGRAM_FILE: BY_HAND, STANDS: None}
    # Not with its request, and not in another form.
    assert repo.refused({PROGRAM_FILE: BY_HAND})
    repo.again()
    said = one(repo.refused({**back, PROGRAM_FILE: f"{BY_HAND}# more\n"}))
    assert said.endswith("is gone, or no ordinary file")
    repo.again()
    assert repo.refused(back) == []
    # Only main's last change is undone. What stood there before that is over.
    repo.git("switch", "-q", "main")
    repo.write({PROGRAM_FILE: f"{repo.program}# by hand\n"})
    repo.commit("one more change of main")
    assert one(repo.refused(back)) == said


def test_a_program_by_hand_comes_back_with_its_record(repo) -> None:
    record = ".axiom/program-years/us-xx/snap/fy-2026.json"
    repo.write({PROGRAM_FILE: BY_HAND, record: "{}"})
    repo.commit("a program by hand and its record")
    assert repo.refused({**repo.built, record: None}) == []
    repo.land()
    back = {PROGRAM_FILE: BY_HAND, STANDS: None}
    assert one(repo.refused(back)).endswith("is gone, or no ordinary file")
    repo.again()
    assert repo.refused({**back, record: "{}"}) == []


def test_an_older_request_comes_back_with_its_program(repo) -> None:
    repo.refused(repo.built)
    repo.land()
    later = f"{repo.request}# later\n"
    repo.refused({WAITS: later})
    repo.land()
    written = repo.write_again(later)
    assert repo.refused({WAITS: None, STANDS: later, PROGRAM_FILE: written}) == []
    repo.land()
    repo.refused({"README.md": "Main is a step further.\n"})
    repo.land()
    back = {STANDS: repo.request, PROGRAM_FILE: repo.program}
    assert repo.refused({**back, WAITS: later}) == []
    repo.again()
    assert repo.refused(back) == []
    # The program is written again all the same.
    repo.again()
    said = one(repo.refused({**back, PROGRAM_FILE: f"{repo.program}# more\n"}))
    assert "the committed bytes differ" in said
    # A request that never stood there, or stood there before that, has to wait.
    waits = f"its request {STANDS} doesn't wait on main, at {WAITS}"
    repo.again()
    said = one(repo.refused({**back, STANDS: f"{repo.request}# more\n"}))
    assert said.endswith(waits)
    repo.again()
    repo.writer = None
    assert "are needed to write it again" in one(repo.refused(back))
    repo.writer = WRITER
    repo.git("switch", "-q", "main")
    latest = f"{repo.request}# the latest\n"
    repo.write({STANDS: latest, PROGRAM_FILE: repo.write_again(latest)})
    repo.commit("one more change of main")
    assert one(repo.refused(back)).endswith(waits)


def test_what_main_had_from_the_start_was_not_changed(repo) -> None:
    repo.git("checkout", "-q", "--orphan", "alone")
    repo.write({STANDS: repo.request, PROGRAM_FILE: repo.program})
    repo.commit("the first commit")
    repo.git("branch", "-M", "main")
    said = one(repo.refused({STANDS: f"{repo.request}# more\n"}))
    assert said.endswith(f"its request {STANDS} doesn't wait on main, at {WAITS}")


# --- a waiver that begins -----------------------------------------------------------

GAPS, TOOLCHAIN = "known-validation-gaps.yaml", ".axiom/toolchain.toml"
GAP = "us-xx/policies/agency/manual/payments.yaml"


def _record(state: str, sign: str, days: int = 30) -> str:
    until = date.today() + timedelta(days=days)
    return (
        f'    {state}:\n      fingerprint: "sha256:{sign * 64}"\n'
        '      owner: "@Owner"\n      issue: '
        '"https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
        f'      expires: "{until}"\n'
    )


def _gaps(*records: str, other: str = _record("active", "9")) -> str:
    entry = f'  "{GAP}":\n{"".join(records)}' if records else ""
    return f'validate_failures:\n  "us/policies/other.yaml":\n{other}{entry}'


def _toolchain(gaps: str, release: str = "one", more: str = "") -> str:
    digest = hashlib.sha256(gaps.encode()).hexdigest()
    return (
        f'[toolchain]\naxiom_corpus_release = "{release}"\n'
        f'axiom_corpus_release_content_sha256 = "{"c" * 64}"\n'
        f'validation_waiver_set_sha256 = "{digest}"\n{more}'
    )


def _waivers(gaps: str, **more: str) -> dict[str, str]:
    return {GAPS: gaps, TOOLCHAIN: _toolchain(gaps, **more)}


APPROVED = _gaps(_record("active", "1"), _record("pending", "2"))


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (APPROVED, _gaps(_record("active", "2"))),
        (_gaps(_record("pending", "2")), _gaps(_record("active", "2"))),
        (_gaps(_record("active", "1")), _gaps()),
    ],
)
def test_a_waiver_that_main_has_approved_begins_with_the_program(
    repo, before, after
) -> None:
    repo.write(_waivers(before))
    repo.commit("waivers")
    assert repo.refused({**repo.built, **_waivers(after)}) == []


@pytest.mark.parametrize(
    ("change", "left"),
    [
        (_waivers(_gaps(_record("active", "3"))), (TOOLCHAIN, GAPS)),
        (_waivers(_gaps()), (TOOLCHAIN, GAPS)),
        (_waivers(_gaps(_record("active", "2"), other="")), (TOOLCHAIN, GAPS)),
        (_waivers(_gaps(_record("active", "2")), release="two"), (TOOLCHAIN, GAPS)),
        (_waivers(_gaps(_record("active", "2")), more="# x\n"), (TOOLCHAIN, GAPS)),
        (_waivers("- no list\n"), (TOOLCHAIN, GAPS)),
        ({GAPS: _gaps(_record("active", "2"))}, (GAPS,)),
        ({TOOLCHAIN: _toolchain("x")}, (TOOLCHAIN,)),
        ({**_waivers(_gaps(_record("active", "2"))), "x.yaml": "{}\n"}, ("x.yaml",)),
    ],
)
def test_no_other_change_of_the_waivers_comes_with_the_program(
    repo, change, left
) -> None:
    repo.write(_waivers(APPROVED))
    repo.commit("waivers")
    said = one(repo.refused({**repo.built, **change}))
    assert said.startswith(f"{PROGRAM_FILE}: {', '.join(left)} can't change together")


def test_a_first_list_of_waivers_does_not_come_with_it(repo) -> None:
    said = one(repo.refused({**repo.built, **_waivers(_gaps(_record("active", "2")))}))
    assert "can't change together" in said


def test_an_expired_or_executable_list_does_not_come_with_it(repo) -> None:
    late = _gaps(_record("active", "1"), _record("pending", "2", days=0))
    repo.write(_waivers(late))
    repo.commit("waivers")
    begins = _waivers(_gaps(_record("active", "2", days=0)))
    assert "can't change together" in one(repo.refused({**repo.built, **begins}))
    repo.git("switch", "-q", "main")
    repo.write(_waivers(APPROVED))
    repo.commit("waivers")
    repo.git("switch", "-q", "--detach")
    repo.write({**repo.built, **_waivers(_gaps(_record("active", "2")))})
    (repo.root / GAPS).chmod(0o755)
    assert "can't change together" in one(repo.refused())


# --- more than one program ----------------------------------------------------------

RELIEF = PROGRAM_FILE.replace("/snap/", "/relief/")


@pytest.mark.parametrize("name", ["us-xx/snap", "us-xx/food/snap", "us/xx-snap"])
def test_no_two_programs_have_one_name(repo, name) -> None:
    repo.write({OLDER: BY_HAND.replace("us-xx/snap", name)})
    repo.commit("a program by hand")
    said = one(repo.refused(repo.built))
    assert said.startswith(f"{PROGRAM_FILE}: {OLDER} has the same name (us-xx-snap)")
    repo.again()
    assert repo.refused({**repo.built, OLDER: None}) == []
    # Two parts make the name.
    repo.git("switch", "-q", "main")
    repo.write({OLDER: BY_HAND.replace("us-xx/snap", "us-xx/snap/relief")})
    repo.commit("another program by hand")
    assert repo.refused(repo.built) == []


def test_two_new_programs_of_one_name_are_refused(repo) -> None:
    later = {path: path.replace("2026", "2027") for path in repo.built}
    request = repo.request.replace("fy-2026.yaml", "fy-2027.yaml")
    repo.write({later[WAITS]: request})
    repo.commit("a second request")
    second = {later[WAITS]: None, later[STANDS]: request}
    said = repo.refused({**repo.built, **second, later[PROGRAM_FILE]: repo.program})
    assert [one.partition(",")[0] for one in said] == [
        f"{new}: {other} has the same name (us-xx-snap)"
        for new, other in (
            (PROGRAM_FILE, later[PROGRAM_FILE]),
            (later[PROGRAM_FILE], PROGRAM_FILE),
        )
    ]


def _two(repo: Repo) -> dict[str, str | None]:
    """A change with a second program, whose request waits on main too."""
    request = repo.request.replace("us-xx/snap", "us-xx/relief")
    waits = WAITS.replace("/snap/", "/relief/")
    repo.write({waits: request})
    repo.commit("another request")
    stands = STANDS.replace("/snap/", "/relief/")
    return {waits: None, stands: request, RELIEF: repo.write_again(request)}


def test_each_of_two_programs_is_written_again(repo) -> None:
    second = _two(repo)
    assert repo.refused({**repo.built, **second}) == []
    for changed in (PROGRAM_FILE, RELIEF):
        repo.again()
        both = {**repo.built, **second}
        said = one(repo.refused({**both, changed: f"{both[changed]}# more\n"}))
        assert said.startswith(f"{changed}: the committed bytes differ")
    repo.again()
    said = one(repo.refused({**repo.built, **second, "README.txt": "More\n"}))
    programs = ", ".join(sorted([PROGRAM_FILE, RELIEF]))
    assert said.startswith(f"{programs}: README.txt can't change together with")


@pytest.mark.parametrize("path", [PROGRAM_FILE, STANDS])
def test_an_executable_program_or_request_is_refused(repo, path) -> None:
    repo.git("switch", "-q", "--detach")
    repo.write(repo.built)
    (repo.root / path).chmod(0o755)
    assert "ordinary file" in one(repo.refused())


def test_the_script_for_later_years_has_nothing_against_it(repo) -> None:
    """That script refuses every program that it didn't write itself."""
    record = ".axiom/program-years/us-zz/relief/fy-2026.json"
    repo.write({YEARS_SCRIPT: YEARS, record: '{"amounts": null}'})
    repo.commit("the script and a record")
    assert repo.refused(repo.built) == []
    repo.again()
    (said,) = repo.refused({OLDER: BY_HAND})
    assert said == f"{OLDER}: no record"


# --- what the request leaves out ----------------------------------------------------


def test_what_the_script_has_to_say_is_a_note(repo) -> None:
    note = (
        "rent_paid is asked as a fact, and outside the slot map's pool "
        "us-xy:regulations/part works it out"
    )
    repo.write({"us-xy/regulations/part.yaml": "rules:\n  - name: rent_paid\n"})
    repo.commit("a page of another State")
    repo.refused(repo.built)
    [step] = changes(repo.root, repo.merged(), "refs/heads/main")
    assert command.refusals(step, TEST_APPLY_PUBLIC_KEY_B64, WRITER) == []
    assert step.notes == [f"{PROGRAM_FILE}: {note}"]


def test_a_result_that_the_request_leaves_out_is_refused(repo) -> None:
    repo.write({"us/regulations/part.yaml": "rules:\n  - name: rent_paid\n"})
    repo.commit("a federal page")
    said, *_ = repo.refused(repo.built)
    assert said.startswith(f"{PROGRAM_FILE}: refused open rent_paid: ")
    assert "us:regulations/part works it out" in said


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


# --- the command --------------------------------------------------------------------


def _command(repo: Repo, head: str, *more: str) -> int:
    line = ["--repo", str(repo.root), "--head", head, "--main-ref", "refs/heads/main"]
    return command.main([*line, *more])


SHELL = ("--composer", "/bin/sh", "--engine", "/bin/sh")


def test_the_command_gives_the_script_its_tools(repo, monkeypatch, capsys) -> None:
    monkeypatch.setenv(command.KEY, TEST_APPLY_PUBLIC_KEY_B64)
    repo.write({"us-xy/regulations/part.yaml": "rules:\n  - name: rent_paid\n"})
    repo.commit("a page of another State")
    repo.refused(repo.built)
    head = repo.merged()
    assert _command(repo, head, *SHELL, "--repository", "rulespec-us") == 0
    said = capsys.readouterr().out
    title = "::notice title=Program files::"
    assert f"{title}{PROGRAM_FILE}: rent_paid is asked as a fact" in said
    # Each tool, the name of the repository and the key are needed.
    for fewer in (SHELL[:2], SHELL[2:]):
        assert _command(repo, head, *fewer, "--repository", "rulespec-us") == 1
        assert "are needed to write it again" in capsys.readouterr().err
    names = []
    monkeypatch.setattr(
        command.composed.Writer,
        "differences",
        lambda self, *_: names.append(self.repository) or iter(()),
    )
    assert _command(repo, head, *SHELL) == 0
    assert _command(repo, head, *SHELL, "--repository", "another-name") == 0
    assert names == [repo.root.name, "another-name"]
    monkeypatch.undo()
    monkeypatch.delenv(command.KEY, raising=False)
    assert _command(repo, head, *SHELL, "--repository", "rulespec-us") == 1
    assert "no program can be written again: " in capsys.readouterr().err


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


def test_a_program_anywhere_in_the_queue_needs_the_tools(repo, capsys) -> None:
    for place in range(3):
        repo.git("switch", "-q", "-C", "queue", "main")
        for step in range(3):
            files = repo.built if step == place else {f"{step}.md": "x\n"}
            repo.write(files)
            head = repo.commit(f"step {step}")
        assert _command(repo, head, "--pins") == 0
        assert capsys.readouterr().out.startswith("composer=")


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
