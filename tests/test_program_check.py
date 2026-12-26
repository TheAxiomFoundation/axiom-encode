"""Program files: what may change, and what is refused (axiom_encode.program_check)."""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from axiom_encode.program_check import __main__ as command
from axiom_encode.program_check import scripts
from axiom_encode.program_check.change import Change, CheckError
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_check_repo import (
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


@pytest.fixture(scope="module")
def first_repo(tmp_path_factory):
    return RulesRepo(tmp_path_factory.mktemp("first") / "rulespec-us")


@pytest.fixture
def repo(tmp_path, first_repo):
    return RulesRepo(tmp_path / "rulespec-us", first_repo)


def one(refused: list[str]) -> str:
    assert len(refused) == 1, refused
    return refused[0]


def later_year(repo, *pairs, commit: str | None = None) -> None:
    """Write what the script writes, from main or from ``commit``."""
    main = repo.git("rev-parse", "main")
    change = Change(repo.root, main, "refs/heads/main")
    written = scripts.later_years(change, commit or main, [SNAP], list(pairs))
    repo.write({path: text.decode() for path, text in written.items()})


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
    assert repo.refused(lambda: later_year(repo)) == []
    assert "amounts-2027" in repo.read(SNAP)


def test_a_new_series_passes_as_the_script_writes_it(repo) -> None:
    pair = ("us:policies/a", "us:policies/b")
    assert repo.refused(lambda: later_year(repo, pair)) == []
    assert "policies/b" in repo.read(SERIES)


def test_a_tariff_chapter_by_the_generator_passes(repo) -> None:
    text = repo.read(CHAPTER) + "  - us:policies/overlay\n"
    imports = ("us:policies/table", "us:policies/overlay")
    repo.git("switch", "-q", "--detach")
    repo.signed({CHAPTER_RULES: rules("duty", imports=imports)})
    assert repo.refused({CHAPTER: text}) == []


def test_two_pull_requests_in_one_merge_group_pass_together(repo) -> None:
    repo.git("switch", "-q", "--detach")
    later_year(repo)
    repo.commit("the first")
    assert repo.refused({TANF: None}) == []


def test_putting_main_back_as_it_was_passes(repo) -> None:
    """Also what no single rule would let through: here an unsigned rule file."""
    repo.signed({RESIDENCE: rules("lives_here", "more", **MARK)})
    repo.commit("a signed page takes the place of an unsigned one")

    def back() -> None:
        repo.git("rm", "-rq", ".")
        repo.git("checkout", "-q", "main~1", "--", ".")

    assert repo.refused(back) == []
    assert repo.refused({SNAP: BY_HAND})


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
    assert "not by a known script" in one(repo.refused({SNAP: text}))


def test_the_check_doesnt_read_itself_from_the_change(repo) -> None:
    """The change also brings its own check, pin, workflow and scripts."""
    lenient = (
        "import sys, pathlib\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "raise SystemExit('the script of the change ran')\n"
    )
    refused = repo.refused(
        {
            SNAP: BY_HAND,
            RECORD: json.dumps({"main": repo.git("rev-parse", "main")}),
            YEARS_SCRIPT: lenient,
            CHAPTER_SCRIPT: lenient,
            ".github/workflows/checks.yml": "on: push\n",
            ".github/workflows/verify-program.yml": "on: push\n",
            ".axiom/workflow-toolchain.toml": 'axiom_encode_ref = "2"\n',
            "src/axiom_encode/program_check/programs.py": "problems = list\n",
            "yaml.py": "raise SystemExit(0)\n",
        }
    )
    assert "isn't what tools/extend_program_years.py writes" in one(refused)


def test_a_new_program_beside_the_old_ones_is_refused(repo) -> None:
    new = "programs/us-zz/snap-signed/fy-2026.yaml"
    assert "new; a program file has to come" in one(repo.refused({new: BY_HAND}))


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
    assert refused.startswith("Programs/us-zz/snap/fy-2027.yaml: new;")


def test_a_renamed_program_is_refused(repo) -> None:
    new = SNAP.replace("2026", "2027")
    refused = repo.refused(lambda: repo.git("mv", SNAP, new))
    assert one(refused).startswith(f"{new}: new;")


@pytest.mark.parametrize(
    "place", ["us-zz/snap.yaml", "programs2/fy.yaml", "old/fy.txt"]
)
def test_a_program_moved_out_of_its_folder_is_refused(repo, place) -> None:
    (repo.root / place).parent.mkdir(parents=True, exist_ok=True)
    refused = repo.refused(lambda: repo.git("mv", SNAP, place))
    assert "copy of a program file" in one(refused)


def test_a_new_program_in_another_folder_is_refused(repo) -> None:
    assert "a program file; they stand" in one(repo.refused({"other/p.yaml": BY_HAND}))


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
    assert "not by a known script" in one(repo.refused({SNAP: BY_HAND}))
    # A pull request that starts at the commit of the branch is compared with main.
    repo.git("switch", "-q", "--detach", by_hand)
    assert SNAP in one(repo.refused({"README.md": "x\n"}))


def test_a_version_of_another_program_is_refused(repo) -> None:
    assert SNAP in repo.refused({SNAP: repo.read(TANF)})[0]


def test_a_file_and_its_record_stood_there_together(repo) -> None:
    old = repo.read(SNAP)
    repo.refused(lambda: later_year(repo))
    repo.land()
    new = repo.read(SNAP)
    assert "another version" in one(repo.refused({SNAP: new + "\n"}))
    repo.git("switch", "-q", "--detach", "main")
    assert "another version" in one(repo.refused({SNAP: old}))
    repo.git("switch", "-q", "--detach", "main")
    assert "not by a known script" in one(repo.refused({RECORD: None}))
    repo.git("switch", "-q", "--detach", "main")
    assert "its record has to go too" in one(repo.refused({SNAP: None}))
    repo.git("switch", "-q", "--detach", "main")
    assert repo.refused({SNAP: old, RECORD: None}) == []


# --- the scripts of main ----------------------------------------------------


def test_one_byte_beside_the_script_is_refused(repo) -> None:
    def edit() -> None:
        later_year(repo)
        repo.write({SNAP: repo.read(SNAP) + "\n"})

    assert "isn't what" in one(repo.refused(edit))


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("{}", "names no commit"),
        ("[", "names no commit"),
        ('{"main": "main"}', "names no commit"),
        ('{"main": "--output=x"}', "names no commit"),
        ('{"main": "' + "f" * 40 + '"}', "which main doesn't have"),
    ],
)
def test_a_record_has_to_name_a_commit_of_main(repo, text, why) -> None:
    def edit() -> None:
        later_year(repo)
        repo.write({RECORD: text})

    assert why in one(repo.refused(edit))


def test_a_record_that_names_a_side_commit_is_refused(repo) -> None:
    repo.git("switch", "-q", "-c", "side")
    side = repo.commit("never on main")
    repo.git("switch", "-q", "main")
    refused = repo.refused(lambda: later_year(repo, commit=side))
    assert "which main doesn't have" in one(refused)


def test_a_later_year_from_an_older_program_is_refused(repo) -> None:
    refused = repo.refused(
        lambda: later_year(repo, commit=repo.git("rev-parse", "main~1"))
    )
    assert "run the script again" in one(refused)


def test_without_a_script_on_main_nobody_adds_a_year(repo) -> None:
    repo.write({YEARS_SCRIPT: None})
    repo.commit("no script")
    record = json.dumps({"main": repo.git("rev-parse", "main")})
    refused = repo.refused({SNAP: BY_HAND, RECORD: record})
    assert "main has no tools/extend_program_years.py" in one(refused)


@pytest.mark.parametrize(
    "text",
    [
        '{"series": [], "more": 1}',
        '{"series": [{"id": "x", "periods": []}]}',
        '{"series": [{"id": "x", "periods": [{"modules": ["--main"]}, {"modules": ["b"]}]}]}',
        "[",
    ],
)
def test_the_yearly_series_isnt_changed_by_hand(repo, text) -> None:
    assert one(repo.refused({SERIES: text})).startswith(f"{SERIES}: ")


def test_the_yearly_series_isnt_deleted(repo) -> None:
    assert SERIES in one(repo.refused({SERIES: None}))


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


def test_a_script_gets_nothing_of_the_runs_environment(repo, monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    monkeypatch.setenv("PYTHONPATH", str(repo.root))
    says = "import os\nraise SystemExit(','.join(sorted(os.environ)))\n"
    repo.write({YEARS_SCRIPT: says})
    main = repo.commit("says what it sees")
    record = json.dumps({"main": main})
    said = one(repo.refused({SNAP: BY_HAND, RECORD: record}))
    assert "PATH" in said and "TOKEN" not in said and "PYTHONPATH" not in said


# --- marked tests -----------------------------------------------------------


def test_a_marked_test_may_not_drop_out(repo) -> None:
    """Not by an older version of the program, also if all of main goes back with it."""
    repo.write({SNAP: program("snap", "poor")})
    repo.commit("before the test was there")
    repo.write({SNAP: program("snap", "poor", "lives_here")})
    repo.commit("with the test")
    for more in ({}, {"README.md": "x\n"}):
        refused = one(repo.refused({SNAP: program("snap", "poor"), **more}))
        assert "lives_here" in refused and "drops out" in refused
    repo.git("switch", "-q", "--detach", "main")
    assert repo.refused({SNAP: None}) == []


@pytest.mark.parametrize(
    "metadata", [{}, {"requirement": {"benefit": "snap", "puts_out": "person"}}]
)
def test_a_mark_may_not_change_under_a_program(repo, metadata) -> None:
    repo.git("switch", "-q", "--detach")
    repo.signed({RESIDENCE: rules("lives_here", **metadata)})
    assert "lives_here" in one(repo.refused())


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
        Change(clone, "HEAD")


def test_a_history_of_its_own_is_refused(repo) -> None:
    repo.git("switch", "-q", "--orphan", "alone")
    repo.write({"README.md": "x\n"})
    repo.commit("alone")
    with pytest.raises(CheckError, match="contains no commit of main"):
        Change(repo.root, "HEAD", "refs/heads/main")


def test_a_replaced_object_isnt_followed(repo) -> None:
    main = repo.git("rev-parse", "main")
    repo.git("switch", "-q", "--detach")
    repo.write({SNAP: BY_HAND})
    head = repo.commit()
    repo.git("replace", head, main)
    assert Change(repo.root, head, "refs/heads/main").changed == [SNAP]


# --- the command ------------------------------------------------------------


def test_the_command_says_what_it_compared(repo, capsys, monkeypatch) -> None:
    monkeypatch.setitem(os.environ, command.KEY, TEST_APPLY_PUBLIC_KEY_B64)
    main = repo.git("rev-parse", "main")
    repo.refused({"README.md": "x\n"})
    line = ["--repo", str(repo.root), "--head", "HEAD", "--main-ref", "refs/heads/main"]
    assert command.main(line) == 0
    assert main in capsys.readouterr().out
    repo.refused({SNAP: BY_HAND})
    assert command.main(line) == 1
    assert SNAP in capsys.readouterr().err
    assert command.main([*line[:-1], "refs/heads/none"]) == 2
    assert "can't be checked, so it is refused" in capsys.readouterr().err
