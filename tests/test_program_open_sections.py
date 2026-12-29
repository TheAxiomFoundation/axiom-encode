"""A program rests on finished law, unless it's for tests only.

Made-up files with made-up names: ``root`` imports ``part``, ``part`` imports ``far``, and
``far`` imports ``unread``, of which no rule is read. Those in the folder ``law`` are a
section with a list, and what it says about each decides.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build, program_open_sections
from axiom_encode.program_open_sections import (
    LIST_FORMAT,
    OPEN_SECTIONS,
    OpenSectionsError,
    Section,
    load_sections,
)
from tests import program_stand_in
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_stand_in import (
    MEANS,
    TOOLS,
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import STATE, write_facts
from tests.test_program_assemble_check import COMMIT, KEY, _sign
from tests.test_program_assemble_joins import (
    MANUAL,
    PROGRAM_FILE,
    Program,
    _since,
    _usd,
)
from tests.test_program_years import FIRST, SECOND, _declare

LAW = f"{MANUAL}/law"
LIST = f"{OPEN_SECTIONS}/{STATE}/law.yaml"
FOR_TESTS = ".axiom/composer/tests-only/us-xx/relief/fy-2026.yaml"
REQUEST = FOR_TESTS.replace(".yaml", ".slot-map.yaml")
TESTS = {"tests_only": True, "program_file": FOR_TESTS}
CLOSED = {"closed": {"report": "a reading"}}


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    _pages(made, "part")
    return made


def _pages(program: Program, *in_the_section: str) -> tuple[str, ...]:
    """Write the four files, map the program, and say what its root is."""

    rules = {
        "root": _usd("out", "part + 1"),
        "part": _usd("part", "far + 1"),
        "far": _usd("far", "asked"),
        "unread": _usd("unread", "asked"),
    }
    shutil.rmtree(program.root / STATE, ignore_errors=True)
    imports: tuple[str, ...] = ()
    for name in reversed(rules):
        file = f"law/{name}" if name in in_the_section else name
        program.file(file, rules[name], imports=imports)
        imports = (file,)
    program.map(roots=imports)
    return imports


def _line(file: str, **more) -> dict:
    return {"row": file, "file": file, **more}


def _list(*lines: object, **more) -> dict:
    rows = {"release": "some-release", "count": 1, "paragraphs": "a"}
    made = {"format": LIST_FORMAT, "section": "us-xx/manual", "rows": rows}
    return {**made, "replaces": [], "lines": list(lines), **more}


def _write(program: Program, content: object, place: str = LIST) -> None:
    path = program.root / place
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if isinstance(content, str) else yaml.safe_dump(content)
    path.write_text(text)


# --- which programs may rest on what -----------------------------------------------


@pytest.mark.parametrize(
    ("file", "by"),
    [("root", None), ("part", "root"), ("far", "part"), ("unread", "far")],
)
def test_only_a_program_for_tests_rests_on_an_open_section(
    program: Program, file: str, by: str | None
) -> None:
    roots = _pages(program, file)
    _write(program, _list(_line(file), {"row": "b", "nothing": "A heading."}))
    way = f" (imported by {MANUAL}/{by})" if by else ""
    assert program.reasons() == [
        f"section {LAW}/{file}: {LIST} isn't closed, so only a program with "
        f"tests_only: true may rest on it{way}"
    ]
    program.map(roots=roots, **TESTS)
    result = program.assemble()
    assert result.refusals == []
    note = f"{LAW}/{file} is only for tests: {LIST} isn't closed{way}"
    assert result.report["notes"] == [note]

    _write(program, _list(_line(file), **CLOSED))
    assert program.assemble().report["notes"] == []
    program.map(roots=roots)
    assert program.reasons() == []


@pytest.mark.parametrize("file", ["fill", "two"])
def test_a_file_that_nothing_imports_counts_too(program: Program, file: str) -> None:
    """``fill`` has a name that its page's other file asks for. ``two`` is a later year."""

    page = {"page": "us-xx/manual/one-page"}
    fill, two = (f"law/{name}" if name == file else name for name in ("fill", "two"))
    program.file("root", _usd("out", "year + fill"), imports=("one",), **page)
    program.file(fill, _usd("fill", "asked"), **page)
    program.file("one", _since(_usd("year", "12"), *FIRST))
    program.file(two, _since(_usd("year", "13"), *SECOND))
    _declare(program.root, (FIRST, ["one"]), (SECOND, [two]))
    assert program.reasons() == []
    _write(program, _list(_line(file)))
    assert program.reasons() == [
        f"section {LAW}/{file}: {LIST} isn't closed, so only a program with "
        "tests_only: true may rest on it"
    ]


def test_what_the_list_isnt_about_stops_nothing(program: Program) -> None:
    # A file that the program doesn't load, and an older one that the list replaces.
    _write(program, _list(_line("aside"), replaces=[f"{LAW}/part"]))
    assert program.reasons() == []
    # A folder whose name only begins like the one of the section.
    program.file("law-of-old/part", _usd("part", "asked"))
    program.file("root", _usd("out", "part + 1"), imports=("law-of-old/part",))
    _write(program, _list(_line("aside")))
    assert program.reasons() == []


@pytest.mark.parametrize("closed", [{}, CLOSED])
@pytest.mark.parametrize("file", ["law/part", "law/b/1", "law"])
def test_no_program_rests_on_a_file_of_the_section_that_the_list_doesnt_name(
    program: Program, file: str, closed: dict
) -> None:
    program.file(file, _usd("part", "asked"))
    program.file("root", _usd("out", "part + 1"), imports=(file,))
    _write(program, _list(_line("aside"), **closed))
    for request in ({}, TESTS):
        program.map(**request)
        assert program.reasons() == [
            f"section {MANUAL}/{file}: {LIST} doesn't name it, so nobody says whether "
            f"it's finished (imported by {MANUAL}/root)"
        ]


def test_a_section_isnt_finished_while_a_file_of_it_is_marked_old(
    program: Program,
) -> None:
    _write(program, _list(_line("part"), _line("aside", old=True), **CLOSED))
    way = f"(imported by {MANUAL}/root)"
    assert program.reasons() == [
        f"section {LAW}/part: {LIST} still marks a file old, so only a program with "
        f"tests_only: true may rest on it {way}"
    ]
    program.map(**TESTS)
    result = program.assemble()
    assert result.refusals == []
    note = f"{LAW}/part is only for tests: {LIST} still marks a file old {way}"
    assert result.report["notes"] == [note]


@pytest.mark.parametrize("closed", [{}, CLOSED])
def test_no_program_rests_on_a_file_whose_new_text_is_still_to_come(
    program: Program, closed: dict
) -> None:
    _write(program, _list(_line("part", old=True), **closed))
    for request in ({}, TESTS):
        program.map(**request)
        assert program.reasons() == [
            f"section {LAW}/part: {LIST} marks it old: its new text is still to come "
            f"(imported by {MANUAL}/root)"
        ]


@pytest.mark.parametrize("closed", [{}, CLOSED])
def test_a_program_for_tests_has_no_older_file_beside_its_new_one(
    program: Program, closed: dict
) -> None:
    _pages(program, "part", "unread")
    _write(program, _list(_line("part"), replaces=[f"{LAW}/unread"], **closed))
    program.map(**TESTS)
    twice = (
        f"section {LAW}/unread: {LIST} replaces it, and the program has {LAW}/part too: "
        f"one amount could count twice (imported by {MANUAL}/far)"
    )
    assert program.reasons() == [twice]
    # The rules repository judges the other programs itself.
    program.map()
    assert twice not in program.reasons()
    program.map(**TESTS)
    # Without a file of the list, the older ones stand alone.
    older = [f"{LAW}/part", f"{LAW}/unread"]
    _write(program, _list(_line("aside"), replaces=older, **closed))
    assert program.reasons() == []


def test_a_program_for_tests_says_so_and_is_the_same_otherwise(
    program: Program, monkeypatch
) -> None:
    built = []

    def noted(root: Path, file: Path, *more):
        built.append(file.read_bytes())
        return program_stand_in.stand_in(root, file, *more)

    monkeypatch.setattr(program_build, "compile_program", noted)
    plain = program.assemble()
    program.map(**TESTS)
    marked = program.assemble()
    assert [one.refusals for one in (plain, marked)] == [[], []]
    assert [one.report["tests_only"] for one in (plain, marked)] == [False, True]
    assert b"tests" not in plain.text
    assert b"\n# For tests only: " in marked.text

    said = yaml.safe_load(marked.text)
    assert next(iter(said.items())) == ("tests_only", True)
    assert said == {"tests_only": True, **yaml.safe_load(plain.text)}
    # The composer knows no such key. All else reaches it as it's written.
    assert built[0] == plain.text
    assert built[1] == marked.text.replace(b"\ntests_only: true\n", b"\n")
    assert yaml.safe_load(built[1]) == yaml.safe_load(plain.text)


def test_a_program_for_tests_has_all_other_rules(program: Program) -> None:
    _write(program, _list(_line("part")))
    program.map(**TESTS)
    _sign(program.root, skip=(f"{STATE}/law/part.yaml",))
    [unsigned] = program.checked()
    assert f"{LAW}/part ({STATE}/law/part.yaml) is not signed" in unsigned
    write_facts(program.root, {}, [])
    [reason] = program.reasons()
    assert reason.startswith("open asked: ")
    assert reason.endswith("it is not on the list of facts")


# --- the request -------------------------------------------------------------------


@pytest.mark.parametrize("value", [False, "true", 1, None])
def test_the_mark_is_true_or_it_isnt_there(program: Program, value: object) -> None:
    program.map(**TESTS | {"tests_only": value})
    with pytest.raises(pa.AssembleError, match="tests_only is true, or it isn't there"):
        pa.load_slot_map(program.slots)
    program.map(test_only=True)
    with pytest.raises(pa.AssembleError, match="unknown keys: test_only"):
        pa.load_slot_map(program.slots)


@pytest.mark.parametrize(
    ("request_says", "why"),
    [
        (
            {"tests_only": True},
            "stands under .axiom/composer/tests-only/, and no other",
        ),
        ({"program_file": FOR_TESTS}, "stands under .axiom/composer/tests-only/, and"),
        (
            {"program_file": "programs/tests-only/us-xx/relief/fy-2026.yaml"},
            "no program stands under programs/tests-only/",
        ),
    ],
)
def test_programs_for_tests_have_a_folder_of_their_own(
    program: Program, tmp_path: Path, capsys, request_says: dict, why: str
) -> None:
    program.map(**request_says)
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--dry-run", "--emit", str(tmp_path / "out.yaml")]
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 2
    assert why in capsys.readouterr().err
    assert not (tmp_path / "out.yaml").exists()


def test_a_request_for_tests_stands_beside_its_program() -> None:
    assert pa.slot_map_of(FOR_TESTS) == REQUEST
    assert pa._program_of(REQUEST) == FOR_TESTS
    assert pa._program_of(pa.slot_map_of(PROGRAM_FILE)) == PROGRAM_FILE
    why = "is no .yaml file under .axiom/composer/tests-only/"
    with pytest.raises(pa.AssembleError, match=why):
        pa.slot_map_of(FOR_TESTS.replace(".yaml", ".yml"))


# --- the check of the checkout -----------------------------------------------------


@pytest.fixture
def checkout(program: Program) -> Program:
    """The request for tests at its place, and signed pages. Its program isn't kept."""

    _write(program, _list(_line("part")))
    program.slots = program.root / REQUEST
    program.slots.parent.mkdir(parents=True)
    program.map(**TESTS)
    (program.root / "programs").mkdir()
    _sign(program.root)
    return program


def _notes(program: Program) -> list[str]:
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    return pa.check_one(program.root, program.slots, verifier, MEANS)[1]["notes"]


def _all(program: Program) -> dict[str, list[str]]:
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    return pa.check_all(program.root, verifier, MEANS)


def test_a_request_for_tests_may_stand_alone(checkout: Program, capsys) -> None:
    assert _all(checkout) == {REQUEST: []}
    # The check says that it had no program to compare.
    said = f"note: {FOR_TESTS} isn't there, so no program was compared"
    check = ["assemble", *TOOLS, *KEY, "--root", str(checkout.root)]
    for command in (["--check-all"], ["--check", "--slot-map", str(checkout.slots)]):
        assert pa.run_programs([*check, *command]) == 0
        assert said in capsys.readouterr().out
    checkout.file("law/part", _usd("part", "far + 2"), imports=("far",))
    [reason] = _all(checkout)[REQUEST]
    assert f"{LAW}/part ({STATE}/law/part.yaml) is not signed" in reason


def test_a_program_for_tests_that_is_kept_is_compared(checkout: Program) -> None:
    kept = checkout.root / FOR_TESTS
    kept.write_bytes(checkout.assemble().text)
    assert _all(checkout) == {REQUEST: []}
    assert not any("isn't there" in note for note in _notes(checkout))
    assert pa.not_checked(checkout.root) == []

    kept.write_bytes(kept.read_bytes().replace(b"\ntests_only: true\n", b"\n"))
    assert "committed bytes differ" in _all(checkout)[REQUEST][0]
    checkout.map(tests_only=True)
    assert "slot map does not load" in _all(checkout)[REQUEST][0]
    checkout.map()
    assert f"it must be '{FOR_TESTS}'" in _all(checkout)[REQUEST][0]
    checkout.slots.unlink()
    without = f"a program for tests without its slot map {REQUEST}"
    assert _all(checkout) == {FOR_TESTS: [without]}


def test_nothing_hides_in_the_folder_for_tests(
    checkout: Program, tmp_path: Path
) -> None:
    folder = checkout.root / ".axiom/composer/tests-only"
    (folder / "note.txt").write_text("a note")
    assert pa.not_checked(checkout.root) == [
        f"{folder.relative_to(checkout.root)}/note.txt"
    ]
    (folder / "one.test.yaml").write_bytes(checkout.assemble().text)
    [found] = _all(checkout)[".axiom/composer/tests-only/one.test.yaml"]
    assert found.startswith("a program for tests without its slot map ")
    (folder / "one.yaml").symlink_to(tmp_path / "elsewhere.yaml")
    found = _all(checkout)[".axiom/composer/tests-only/one.yaml"]
    assert "is a symlink" in found[0]


def test_no_program_stands_where_its_request_would_be_one_for_tests(
    checkout: Program,
) -> None:
    file = "programs/tests-only/us-xx/relief/fy-2026.yaml"
    (checkout.root / file).parent.mkdir(parents=True)
    (checkout.root / file).write_bytes(checkout.assemble().text)
    found = _all(checkout)
    assert found[REQUEST] == []
    assert found[file] == [
        "no program stands here; one for tests stands under .axiom/composer/tests-only/"
    ]


# --- the lists ---------------------------------------------------------------------


def test_the_files_of_every_list(program: Program) -> None:
    assert load_sections(program.root) == []
    lines = [_line("a"), _line("b/1/iii/A", why="It stays."), {"row": "c", "open": "?"}]
    lines.append({"row": "d", "elsewhere": "x", "why": "There."})
    # One file may hold two parts.
    lines.append({"row": "f", "file": "a"})
    _write(program, _list(*lines, replaces=[LAW]))
    other = f"{OPEN_SECTIONS}/us/statutes/1/2.yaml"
    _write(program, _list(_line("e", old=True), _line("f"), **CLOSED), other)
    (program.root / OPEN_SECTIONS / ".DS_Store").write_bytes(b"\0")
    files = {f"{LAW}/a": False, f"{LAW}/b/1/iii/A": False}
    others = {"us:statutes/1/2/e": True, "us:statutes/1/2/f": False}
    assert load_sections(program.root) == [
        Section(other, others, True, frozenset()),
        Section(LIST, files, False, frozenset({LAW})),
    ]


@pytest.mark.parametrize(
    ("content", "why"),
    [
        ("[", "can't be read"),
        ("!!bool maybe", "can't be read"),
        ("? [a]\n: 1", "can't be read"),
        ("lines: []\nlines: []", "a key that is there twice"),
        ([], "the format isn't"),
        (_list(format="axiom-open-section/v2"), "the format isn't"),
        (_list(later=[]), "nothing else"),
        ({"format": LIST_FORMAT, "lines": []}, "nothing else"),
        (_list(closed=True), "closed needs its report"),
        (_list(closed={"report": ""}), "closed needs its report"),
        (_list(closed=None), "null without quotes"),
        (_list() | {"lines": "a"}, "its lines aren't a list"),
        (_list(replaces="a"), "replaces isn't a list of files"),
        (_list(replaces=[1]), "replaces isn't a list of files"),
        (_list("a"), "a line of another form"),
        (_list({"file": "a"}), "a line of another form"),
        (_list({"row": "a"}), "a line of another form"),
        (_list(_line("a", nothing="A heading.")), "a line of another form"),
        (_list(_line("a", instead_of="b")), "a line of another form"),
        (_list(_line("a", old=False)), "old is only for a file"),
        (_list({"row": "a", "open": "?", "old": True}), "old is only for a file"),
        (_list(_line("../a")), "names no file"),
        (_list(_line("a.yaml")), "names no file"),
        (_list({"row": "a", "file": 1}), "names no file"),
    ],
)
def test_a_list_that_cant_be_followed_stops_every_program(
    program: Program, capsys, content: object, why: str
) -> None:
    _write(program, content, f"{OPEN_SECTIONS}/us/statutes/1/2.yaml")
    program.map(**TESTS)
    with pytest.raises(OpenSectionsError, match=why):
        program.assemble()
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    assert pa.run_programs(["assemble", *TOOLS, *options, "--dry-run"]) == 2
    assert why in capsys.readouterr().err
    assert any(why in reason for reason in program.checked())


@pytest.mark.parametrize("error", [AttributeError, KeyError, TypeError])
def test_any_error_of_the_yaml_reader_is_said_in_a_sentence(
    program: Program, monkeypatch, error: type[Exception]
) -> None:
    def fails(text: bytes) -> None:
        raise error("a reason")

    _write(program, _list())
    monkeypatch.setattr(program_open_sections, "load_law_file", fails)
    with pytest.raises(OpenSectionsError, match="can't be read: .*a reason"):
        load_sections(program.root)


def test_no_list_hides_behind_a_link_or_another_name(
    program: Program, tmp_path: Path
) -> None:
    folder = program.root / OPEN_SECTIONS
    _write(program, _list(_line("root")), f"{OPEN_SECTIONS}/us-xx/notes.yml")
    with pytest.raises(OpenSectionsError, match="notes.yml is no list of a section"):
        load_sections(program.root)
    folder.rename(tmp_path / "lists")
    folder.write_text("")
    with pytest.raises(OpenSectionsError, match="is no list of a section"):
        load_sections(program.root)
    folder.unlink()
    folder.symlink_to(tmp_path / "lists")
    with pytest.raises(OpenSectionsError, match="is a symlink"):
        load_sections(program.root)
    folder.unlink()
    folder.mkdir()
    (folder / "us-xx").symlink_to(tmp_path / "lists")
    with pytest.raises(OpenSectionsError, match="us-xx is a symlink"):
        load_sections(program.root)
