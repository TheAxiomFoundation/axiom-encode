"""Program files: what may change, and what is refused (axiom_encode.program_check)."""

from __future__ import annotations

import json
import os
import subprocess

import pytest
import yaml

from axiom_encode import program_assemble
from axiom_encode.program_check import __main__ as command
from axiom_encode.program_check import change, scripts
from axiom_encode.program_check.change import CheckError, changes
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_check_repo import (
    AMOUNTS,
    CHAPTER,
    CHAPTER_RULES,
    CHAPTER_SCRIPT,
    MARK,
    PAGE,
    RECORD,
    RESIDENCE,
    SERIES,
    SNAP,
    TANF,
    YEARS_SCRIPT,
    RulesRepo,
    program,
    rules,
)

BY_HAND = program("snap", "poor", "lives_here")
RESIDENCE_TARGET = "us:regulations/7-cfr/273/3"


@pytest.fixture(scope="module")
def first_repo(tmp_path_factory):
    return RulesRepo(tmp_path_factory.mktemp("first") / "rulespec-us")


@pytest.fixture
def repo(tmp_path, first_repo):
    return RulesRepo(tmp_path / "rulespec-us", first_repo)


def one(refused: list[str]) -> str:
    assert len(refused) == 1, refused
    return refused[0]


# --- what goes on working ---------------------------------------------------


def test_a_change_of_the_readme_passes(repo) -> None:
    assert repo.refused({"README.md": "More\n", "docs/new.md": "x\n"}, key=None) == []


def test_a_program_may_be_deleted(repo) -> None:
    assert repo.refused({SNAP: None}) == []


def test_a_program_may_go_back_to_a_version_of_main(repo) -> None:
    repo.write({SNAP: BY_HAND})
    repo.commit("a later version")
    older = repo.git("show", f"main~1:{SNAP}")
    assert repo.refused({SNAP: older + "\n"}) == []


def test_a_deleted_program_may_come_back_as_it_was(repo) -> None:
    text = repo.read(SNAP)
    repo.write({SNAP: None})
    repo.commit("gone")
    assert repo.refused({SNAP: text}) == []


def test_a_later_year_by_the_script_passes(repo) -> None:
    assert repo.refused(repo.later_year) == []
    assert "amounts-2027" in repo.read(SNAP)


def test_a_new_series_passes_if_the_script_writes_it(repo) -> None:
    assert repo.refused({SERIES: '{"series": ["right"]}'}) == []


def test_a_repair_may_bring_its_own_record(repo) -> None:
    """The record names a commit of the pull request."""
    repo.refused(repo.later_year)
    repo.land()
    repo.again()
    repo.signed({AMOUNTS: rules("allotment", "minimum")})
    repo.commit("the rule file")
    assert repo.refused(lambda: repo.later_year(commit="HEAD")) == []


def test_a_tariff_chapter_by_the_generator_passes(repo) -> None:
    text = repo.read(CHAPTER) + "  - us:policies/overlay\n"
    imports = ("us:policies/table", "us:policies/overlay")
    repo.git("switch", "-q", "--detach")
    repo.signed({CHAPTER_RULES: rules("duty", imports=imports)})
    assert repo.refused({CHAPTER: text}) == []


def test_the_script_isnt_asked_about_what_is_allowed_anyway(repo) -> None:
    """It knows no deletion, no older version and no tariff chapter."""
    for name in ("snap", "tanf"):
        repo.refused(lambda name=name: repo.later_year(name))
        repo.land()
    imports = ("us:policies/table", "us:policies/overlay")
    older = {SNAP: repo.show("main~2", SNAP), RECORD: None}
    chapter = {CHAPTER: repo.read(CHAPTER) + "  - us:policies/overlay\n"}
    repo.again()
    repo.signed({CHAPTER_RULES: rules("duty", imports=imports)})
    assert repo.refused({**older, **chapter, "tests/conftest.py": "x = 1\n"}) == []
    assert "tanf" in one(repo.refused({TANF: repo.read(TANF) + "\n"}))


def test_each_pull_request_of_a_merge_group_is_one_step(repo) -> None:
    """The first may change the script, and the second a program."""
    repo.refused({YEARS_SCRIPT: "raise SystemExit('the script of the queue ran')\n"})
    first = repo.merged()
    repo.again()
    repo.later_year()
    repo.commit("the second")
    repo.git("checkout", "-q", first, "--", YEARS_SCRIPT)
    repo.commit("as in the group")
    assert repo.check(repo.merged(into=first)) == []
    repo.write({SNAP: repo.read(SNAP) + "\n"})
    repo.commit("and one byte more")
    assert "something else" in one(repo.check(repo.merged(into=first)))


def test_putting_main_back_as_it_was_passes(repo) -> None:
    """Also what no single rule would let through: here an unsigned rule file."""
    repo.signed({RESIDENCE: rules("lives_here", "more", **MARK)})
    repo.commit("a signed page takes the place of an unsigned one")

    def back() -> None:
        repo.git("rm", "-rq", ".")
        repo.git("checkout", "-q", "main~1", "--", ".")

    assert repo.refused(back) == []
    assert repo.refused({SNAP: BY_HAND})


def test_only_the_last_commits_of_main_count_as_put_back(repo, monkeypatch) -> None:
    assert change.EARLIER_COMMITS == 20
    repo.signed({RESIDENCE: rules("lives_here", "more", **MARK)})
    repo.commit("a signed page takes the place of an unsigned one")
    repo.write({"README.md": "x\n"})
    repo.commit("something else")

    def back() -> None:
        repo.git("rm", "-rq", ".")
        repo.git("checkout", "-q", "main~2", "--", ".")

    assert repo.refused(back) == []
    monkeypatch.setattr(change, "EARLIER_COMMITS", 1)
    assert RESIDENCE in one(repo.check(repo.merged()))


# --- a program changed by hand ----------------------------------------------


CHANGES = {
    "another_order": lambda text: BY_HAND,
    "a_comment": lambda text: "# Better\n" + text,
    "a_blank_line": lambda text: text + "\n",
    "one_test_less": lambda text: text.replace("  - poor\n", ""),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_program_changed_by_hand_is_refused(repo, change) -> None:
    text = CHANGES[change](repo.read(SNAP))
    assert text != repo.read(SNAP)
    assert one(repo.refused({SNAP: text})) == f"{SNAP}: no record"


def test_the_check_takes_nothing_from_the_change(repo) -> None:
    """The change also brings its own check, pin, workflow and scripts."""
    lenient = "print('[]')\n"
    refused = repo.refused(
        {
            SNAP: BY_HAND,
            YEARS_SCRIPT: lenient,
            CHAPTER_SCRIPT: lenient,
            ".github/workflows/checks.yml": "on: push\n",
            ".github/workflows/verify-program.yml": "on: push\n",
            ".axiom/workflow-toolchain.toml": 'axiom_encode_ref = "2"\n',
            "src/axiom_encode/program_check/programs.py": "problems = list\n",
            "yaml.py": "raise SystemExit(0)\n",
        }
    )
    assert refused == [
        "tools/ changes together with a program file",
        f"{SNAP}: no record",
    ]


def test_a_new_program_beside_the_old_ones_is_refused(repo) -> None:
    new = "programs/us-zz/snap-signed/fy-2026.yaml"
    assert one(repo.refused({new: BY_HAND})) == f"{new}: no record"


@pytest.mark.parametrize(
    "path",
    [
        "programs/us-zz/snap/notes.txt",
        "programs/us-zz/snap/fy-2026.yml",
        "us-zz/programs/snap/fy-2026.yaml",
    ],
)
def test_nothing_else_comes_under_programs(repo, path) -> None:
    assert path in one(repo.refused({path: "x: 1\n"}))


def test_the_folder_in_another_case_is_the_same_folder(repo) -> None:
    refused = one(repo.placed("Programs/us-zz/snap/fy-2027.yaml"))
    assert refused.startswith("Programs/us-zz/snap/fy-2027.yaml: only program files")


def test_a_renamed_program_is_refused(repo) -> None:
    new = SNAP.replace("2026", "2027")
    refused = repo.refused(lambda: repo.git("mv", SNAP, new))
    assert one(refused) == f"{new}: no record"


@pytest.mark.parametrize(
    "place", ["us-zz/snap.yaml", "programs2/fy.yaml", "old/fy.txt"]
)
def test_a_program_moved_out_of_its_folder_is_refused(repo, place) -> None:
    (repo.root / place).parent.mkdir(parents=True, exist_ok=True)
    refused = one(repo.refused(lambda: repo.git("mv", SNAP, place)))
    assert refused == f"{place}: a program file; they stand under programs/ only"


@pytest.mark.parametrize(
    "path", ["other/p.yaml", "p.yml", "docs/p.md", "other/p.json", "p.txt", "program"]
)
@pytest.mark.parametrize("written", [str, lambda t: json.dumps(yaml.safe_load(t))])
def test_the_content_says_what_a_program_is(repo, path, written) -> None:
    refused = one(repo.refused({path: written(BY_HAND)}))
    assert refused == f"{path}: a program file; they stand under programs/ only"


REQUEST = {
    "schema": program_assemble.SLOT_MAP_SCHEMA,
    "program": "us-zz/snap",
    "period": "2026-01",
    "until": "2026-12-31",
    "program_file": SNAP,
    "outputs": ["snap_benefit"],
    "roots": ["us-zz:policies/manual/page-1"],
}
ITS_PLACE = ".axiom/composer/us-zz/snap/fy-2026.slot-map.yaml"


def test_a_request_of_the_composer_has_one_place(repo) -> None:
    text = yaml.safe_dump(REQUEST)
    assert repo.refused({ITS_PLACE: text}) == []
    other = ("snap.yaml", ".axiom/composer/fy-2026.yaml", ITS_PLACE.replace("6", "7"))
    for path in other:
        repo.again()
        said = one(repo.refused({path: text}))
        assert (
            said == f"{path}: a request of the composer; this one stands at {ITS_PLACE}"
        )
    repo.again()
    beside = SNAP.replace(".yaml", ".slot-map.yaml")
    assert beside in one(repo.refused({beside: text}))


FOR_TESTS = ".axiom/composer/tests-only/us-zz/snap/fy-2026"


def test_a_request_for_tests_has_one_place_and_its_program_none(repo) -> None:
    program_file = f"{FOR_TESTS}.yaml"
    request = {**REQUEST, "tests_only": True, "program_file": program_file}
    text, place = yaml.safe_dump(request), f"{FOR_TESTS}.slot-map.yaml"
    assert repo.refused({place: text}) == []
    repo.again()
    said = f"{ITS_PLACE}: a request of the composer; this one stands at {place}"
    assert one(repo.refused({ITS_PLACE: text})) == said
    repo.again()
    refused = one(repo.refused({place: yaml.safe_dump(REQUEST)}))
    assert refused.endswith(f"this one stands at {ITS_PLACE}")
    # Its program can't be written again here yet, so it isn't kept.
    repo.again()
    marked = yaml.safe_dump({"tests_only": True, **yaml.safe_load(BY_HAND)})
    refused = one(repo.refused({program_file: marked}))
    assert refused.startswith(f"{program_file}: no request of the composer: ")


@pytest.mark.parametrize(
    ("document", "why"),
    [
        (yaml.safe_load(BY_HAND), "slot map has unknown keys: "),
        (
            {**yaml.safe_load(BY_HAND), "schema": program_assemble.SLOT_MAP_SCHEMA},
            "slot map has unknown keys: ",
        ),
        ({**REQUEST, "scope": {"federal": []}}, "slot map has unknown keys: scope"),
        (
            {**REQUEST, "transformations": []},
            "slot map has unknown keys: transformations",
        ),
        (
            {**REQUEST, "schema": "x"},
            f"slot map schema must be {program_assemble.SLOT_MAP_SCHEMA!r}",
        ),
        (
            {key: value for key, value in REQUEST.items() if key != "roots"},
            "slot map needs outputs and roots",
        ),
        (
            {**REQUEST, "program_file": "us-zz/snap.yaml"},
            "us-zz/snap.yaml is no .yaml file under programs/",
        ),
    ],
)
def test_nothing_else_with_outputs_stands_there(repo, document, why) -> None:
    refused = one(repo.refused({ITS_PLACE: yaml.safe_dump(document)}))
    assert refused.startswith(f"{ITS_PLACE}: no request of the composer: {why}")
    assert refused.endswith(". Program files: they stand under programs/ only")
    repo.again()
    refused = one(repo.refused({"snap.yaml": yaml.safe_dump(document)}))
    assert refused == "snap.yaml: a program file; they stand under programs/ only"


@pytest.mark.parametrize("text", ["!!bool x", "!!int x", "? [a]\n: 1", "!!timestamp x"])
def test_a_text_that_yaml_cant_read_stops_nothing_else(repo, text) -> None:
    assert repo.refused({"notes.txt": text}) == []
    assert "not readable as YAML" in one(repo.refused({"notes.yaml": text}))


def test_other_files_are_no_programs(repo) -> None:
    files = {
        "a.json": '{"program": "us-zz/snap"}',
        "b.json": '[{"program": "us-zz/snap", "outputs": []}]',
        "c.md": "# program\n\noutputs: [x\n",
        "d.py": 'program = {"outputs": 1}\n',
        "e.txt": "",
    }
    assert repo.refused(files) == []
    (repo.root / "f.bin").write_bytes(bytes(range(256)))
    assert repo.refused() == []


@pytest.mark.parametrize("path", [SNAP, "programs/us-yy", "us-yy"])
def test_a_symlink_is_refused(repo, path) -> None:
    def link() -> None:
        (repo.root / path).unlink(missing_ok=True)
        (repo.root / path).symlink_to("../README.md")

    refused = repo.refused(link)
    assert any("a symlink" in point for point in refused)


def test_a_submodule_is_refused(repo) -> None:
    refused = repo.placed("more", "160000", repo.git("rev-parse", "main"))
    assert "a submodule" in one(refused)


def test_another_mode_is_refused(repo) -> None:
    refused = repo.refused(lambda: (repo.root / SNAP).chmod(0o755))
    assert "ordinary files" in one(refused)


# --- only what stood on main ------------------------------------------------


def test_a_version_of_a_merged_branch_never_stood_on_main(repo) -> None:
    """The branch had it for a while, and main has its commits now."""
    old = repo.read(SNAP)
    repo.git("switch", "-q", "-c", "branch")
    repo.write({SNAP: BY_HAND})
    by_hand = repo.commit("by hand")
    repo.write({SNAP: old, "README.md": "branch\n"})
    repo.commit("and back")
    repo.git("switch", "-q", "main")
    repo.git("merge", "-q", "--no-ff", "-m", "merge", "branch")
    assert SNAP in one(repo.refused({SNAP: BY_HAND}))
    # A history that starts at the commit of the branch is compared with main too.
    repo.git("switch", "-q", "--detach", by_hand)
    assert SNAP in one(repo.check(repo.commit("on top")))


def test_a_version_of_another_program_is_refused(repo) -> None:
    assert SNAP in repo.refused({SNAP: repo.read(TANF)})[0]


def test_a_file_and_its_record_stood_there_together(repo) -> None:
    old = repo.read(SNAP)
    repo.refused(repo.later_year)
    repo.land()
    assert SNAP in one(repo.refused({SNAP: old}))
    repo.again()
    assert SNAP in one(repo.refused({RECORD: None}))
    repo.again()
    assert "its record" in repo.refused({SNAP: None})[0]
    repo.again()
    assert repo.refused({SNAP: old, RECORD: None}) == []
    repo.again()
    assert repo.refused({SNAP: None, RECORD: None}) == []


# --- main's script for later years ------------------------------------------


def test_a_record_changed_alone_is_refused(repo) -> None:
    made = {"commit": repo.git("rev-parse", "main"), "amounts": repo.read(AMOUNTS)}
    assert SNAP in one(repo.refused({RECORD: json.dumps(made)}))
    repo.again()
    repo.refused(repo.later_year)
    repo.land()
    assert SNAP in one(repo.refused({RECORD: repo.read(RECORD) + "\n"}))


def test_a_record_that_no_longer_fits_is_refused(repo) -> None:
    repo.refused(repo.later_year)
    repo.land()
    repo.again()
    repo.signed({AMOUNTS: rules("allotment", "minimum")})
    assert "doesn't fit the rule files" in one(repo.refused())


@pytest.fixture
def stale(repo):
    """Main has a record of a later year that no longer fits its rule files."""
    repo.refused(repo.later_year)
    repo.land()
    repo.signed({AMOUNTS: rules("allotment", "minimum")})
    repo.commit("the amounts are read again")
    repo.again()
    return repo


def test_a_stale_record_on_main_is_a_note_for_other_changes(
    stale, capsys, monkeypatch
) -> None:
    monkeypatch.setitem(os.environ, command.KEY, TEST_APPLY_PUBLIC_KEY_B64)
    stale.signed({PAGE: rules("poor", "more", imports=(RESIDENCE_TARGET,))})
    assert stale.refused() == []
    line = ["--repo", str(stale.root), "--main-ref", "refs/heads/main", "--head"]
    assert command.main([*line, stale.merged()]) == 0
    said = capsys.readouterr().out
    assert f"::notice title=Program files::On main already: {RECORD}: " in said


def test_touching_a_program_refuses_its_stale_record(stale, monkeypatch):
    sentence = f"{RECORD}: the amounts have changed"
    monkeypatch.setattr(
        scripts, "years_check", lambda change, before, after: [sentence]
    )
    assert stale.refused({SNAP: stale.read(SNAP) + "\n"}) == [sentence]


def test_a_stale_record_is_refused_if_the_change_touches_what_it_is_about(
    stale,
) -> None:
    stale.signed({AMOUNTS: rules("allotment", "minimum", "maximum")})
    assert RECORD in one(stale.refused())
    stale.again()
    assert stale.refused({RECORD: stale.read(RECORD) + "\n"})
    stale.again()
    assert stale.refused(stale.later_year) == []
    stale.again()
    assert stale.refused({SNAP: None, RECORD: None}) == []


@pytest.mark.parametrize("path", [SNAP, RECORD])
def test_one_byte_beside_the_script_is_refused(repo, path) -> None:
    def edit() -> None:
        repo.later_year()
        repo.write({path: repo.read(path) + "\n"})

    assert "something else" in one(repo.refused(edit))


def test_a_later_year_from_an_older_main_is_refused_if_main_moved_on(repo) -> None:
    """Main has changed the page since, and the program is the same as before."""
    repo.signed({AMOUNTS: rules("allotment", "minimum")})
    repo.commit("another page")
    refused = repo.refused(lambda: repo.later_year(commit="main~1"))
    assert "doesn't fit the rule files" in one(refused)


def test_an_executable_record_is_refused(repo) -> None:
    def edit() -> None:
        repo.later_year()
        (repo.root / RECORD).chmod(0o755)

    assert "ordinary files" in one(repo.refused(edit))


def test_an_unreadable_record_is_refused(repo) -> None:
    assert one(repo.refused({SNAP: BY_HAND, RECORD: "["}))


def test_a_record_that_names_a_side_commit_is_refused(repo) -> None:
    repo.git("switch", "-q", "-c", "side")
    repo.commit("never on main")
    repo.git("switch", "-q", "main")
    refused = repo.refused(lambda: repo.later_year(commit="side"))
    assert "its commit isn't here" in one(refused)


@pytest.mark.parametrize("text", ['{"series": [], "more": 1}', "[", None])
def test_the_yearly_series_isnt_changed_by_hand(repo, text) -> None:
    assert one(repo.refused({SERIES: text})).startswith(f"{SERIES}: ")


def test_without_a_script_on_main_nobody_adds_a_year(repo) -> None:
    repo.write({YEARS_SCRIPT: None})
    repo.commit("no script")
    repo.refused(repo.later_year)
    refused = repo.refused({SERIES: "x", YEARS_SCRIPT: "print('[]')\n"})
    why = "changed, but main has no script that writes it. Leave it as main has it"
    other = ", put back an earlier version of main, or delete it with its record"
    assert refused == [f"{SNAP}: {why}{other}", f"{SERIES}: {why}"]


@pytest.mark.parametrize(
    ("script", "why"),
    [
        ("raise SystemExit('error: no')\n", "says: error: no"),
        ("print('fine')\n", "gave no list"),
        ("print('{}')\n", "gave no list"),
        ("print('[1]')\n", "gave no list"),
        ("import time\ntime.sleep(60)\n", "didn't finish"),
        ("import argparse\nargparse.ArgumentParser().parse_args()\n", "unrecognized"),
    ],
)
def test_a_script_that_gives_no_answer_refuses(repo, monkeypatch, script, why) -> None:
    monkeypatch.setattr(scripts, "TIMEOUT_SECONDS", 5)
    repo.write({YEARS_SCRIPT: script})
    repo.commit("another script")
    assert why in one(repo.refused({SNAP: BY_HAND}))


def test_a_script_gets_nothing_of_the_runs_environment(repo, monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    monkeypatch.setenv("PYTHONPATH", str(repo.root))
    says = "import os\nraise SystemExit(','.join(sorted(os.environ)))\n"
    repo.write({YEARS_SCRIPT: says})
    repo.commit("says what it sees")
    said = one(repo.refused({SNAP: BY_HAND}))
    assert "PATH" in said and "TOKEN" not in said and "PYTHONPATH" not in said


# --- main's generator for tariff chapters -----------------------------------


def test_a_chapter_changed_by_hand_is_refused(repo) -> None:
    text = repo.read(CHAPTER) + "  - us:policies/overlay\n"
    assert f"isn't what {CHAPTER_SCRIPT} writes" in one(repo.refused({CHAPTER: text}))


@pytest.mark.parametrize("chapter", ["02", "77"])
def test_a_new_chapter_needs_its_rule_file_and_the_generator(repo, chapter) -> None:
    new = CHAPTER.replace("01", chapter)
    text = repo.read(CHAPTER).replace("01", chapter)
    assert "has no list of imports" in one(repo.refused({new: text}))
    repo.signed({CHAPTER_RULES.replace("01", chapter): repo.read(CHAPTER_RULES)})
    assert len(repo.refused()) == (chapter == "77")


def test_a_chapter_with_a_record_isnt_the_generators_alone(repo) -> None:
    record = ".axiom/program-years/us/us-tariff-schedule/ch01.json"
    refused = repo.refused({record: '{"commit": "x", "amounts": "x"}'})
    assert any(point.startswith(f"{CHAPTER}: ") for point in refused)


# --- marked tests -----------------------------------------------------------


def test_a_marked_test_may_not_drop_out(repo) -> None:
    """Not by an older version of the program, also if all of main goes back with it."""
    repo.write({SNAP: program("snap", "poor")})
    repo.commit("before the test was there")
    repo.write({SNAP: program("snap", "poor", "lives_here")})
    repo.commit("with the test")
    for more in ({}, {"README.md": "x\n"}):
        refused = one(repo.refused({SNAP: program("snap", "poor"), **more}))
        assert "lives_here" in refused and "drops out. Keep it in" in refused
    repo.again()
    assert repo.refused({SNAP: None}) == []


def test_a_marked_test_may_not_drop_out_in_two_steps(repo) -> None:
    """Delete the program, then put back an older version without the test."""
    repo.write({SNAP: program("snap", "poor")})
    repo.commit("before the test was there")
    newest = program("snap", "poor", "lives_here")
    repo.write({SNAP: newest})
    repo.commit("with the test")
    repo.refused({SNAP: None})
    repo.land()
    repo.write({"README.md": "x\n"})
    repo.commit("something else")
    assert "drops out" in one(repo.refused({SNAP: program("snap", "poor")}))
    repo.again()
    assert repo.refused({SNAP: newest}) == []
    repo.git("switch", "-q", "main")
    repo.signed({RESIDENCE: rules("lives_here")})
    repo.commit("the page has no mark any more")
    assert repo.refused({SNAP: program("snap", "poor")}) == []


@pytest.mark.parametrize(
    "metadata", [{}, {"requirement": {"benefit": "snap", "puts_out": "person"}}]
)
def test_a_mark_may_not_change_under_a_program(repo, metadata) -> None:
    repo.git("switch", "-q", "--detach")
    repo.signed({RESIDENCE: rules("lives_here", **metadata)})
    assert "lives_here" in one(repo.refused())


@pytest.mark.parametrize(
    "key",
    ["requirement :", '"requirement":', "'requirement' :", "? requirement\n    :"],
)
def test_a_mark_counts_however_it_is_written(repo, key) -> None:
    text = rules("lives_here", **MARK)
    marked = text.replace("requirement:", key)
    assert yaml.safe_load(marked) == yaml.safe_load(text)
    repo.write({RESIDENCE: marked})
    repo.commit("written in another way")
    repo.git("switch", "-q", "--detach")
    repo.signed({RESIDENCE: rules("lives_here")})
    assert "drops out" in one(repo.refused())


def test_a_page_of_main_that_nobody_can_read_stops_no_other_change(repo) -> None:
    repo.write({PAGE: "a: ["})
    repo.commit("not readable")
    repo.git("switch", "-q", "--detach")
    repo.signed({AMOUNTS: rules("allotment", "minimum")})
    assert repo.refused() == []


def test_a_page_may_change_while_its_mark_stays(repo) -> None:
    repo.git("switch", "-q", "--detach")
    repo.signed({RESIDENCE: rules("lives_here", "vacation", **MARK)})
    assert repo.refused() == []


def test_a_marked_test_is_found_through_an_import(repo) -> None:
    text = repo.read(SNAP).replace("  - regulations/7-cfr/273/3\n", "")
    repo.write({SNAP: text})
    repo.commit("only the page names the regulation")
    repo.git("switch", "-q", "--detach")
    repo.signed({PAGE: rules("poor")})
    assert "lives_here" in one(repo.refused())


# --- a base that can't be seen ----------------------------------------------


def test_a_shallow_clone_is_refused(repo, tmp_path) -> None:
    clone = tmp_path / "shallow"
    line = ["git", "clone", "-q", "--depth=1", f"file://{repo.root}", str(clone)]
    subprocess.run(line, check=True, capture_output=True)
    with pytest.raises(CheckError, match="history isn't complete"):
        changes(clone, "HEAD")


def test_a_history_of_its_own_is_refused(repo) -> None:
    repo.git("switch", "-q", "--orphan", "alone")
    repo.write({"README.md": "x\n"})
    repo.commit("alone")
    with pytest.raises(CheckError, match="contains no commit of main"):
        changes(repo.root, "HEAD", "refs/heads/main")


def test_a_replaced_object_isnt_followed(repo) -> None:
    main = repo.git("rev-parse", "main")
    repo.git("switch", "-q", "--detach")
    repo.write({SNAP: BY_HAND})
    head = repo.commit()
    repo.git("replace", head, main)
    assert changes(repo.root, head, "refs/heads/main")[0].changed == [SNAP]


# --- the command ------------------------------------------------------------


def test_the_command_says_what_it_compared(repo, capsys, monkeypatch) -> None:
    monkeypatch.setitem(os.environ, command.KEY, TEST_APPLY_PUBLIC_KEY_B64)
    main = repo.git("rev-parse", "main")
    repo.refused({"README.md": "x\n"})
    line = ["--repo", str(repo.root), "--head", "HEAD", "--main-ref", "refs/heads/main"]
    assert command.main(line) == 0
    assert main in capsys.readouterr().out
    assert command.main([*line[:3], main, *line[4:]]) == 0
    assert "Nothing was compared: the commit is on main" in capsys.readouterr().out
    repo.refused({SNAP: BY_HAND})
    assert command.main(line) == 1
    assert SNAP in capsys.readouterr().err
    assert command.main([*line[:-1], "refs/heads/none"]) == 2
    assert "can't be checked, so it is refused" in capsys.readouterr().err
