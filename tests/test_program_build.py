"""Each assembled program is built once, and its own rules have to come out as written.

A stand-in for the composer and the engine builds the programs here. The real two are
asked in ``test_program_engine_stops.py``.
"""

from __future__ import annotations

import copy
import errno
import io
import os
import threading
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build, program_compiled
from axiom_encode.program_compiled import CompileError, Tools, compile_program
from axiom_encode.program_compiled import Program as Compiled
from tests import program_stand_in
from tests.environment_assertions import hides_environment
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.program_stand_in import (
    TOOLS,
    _is,
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import _rule, write_facts
from tests.test_program_assemble_check import COMMIT, KEY
from tests.test_program_assemble_joins import MANUAL, PROGRAM_FILE, STATE
from tests.test_program_stops import FORMS, HELPERS, STOP, Program


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    made.file("root", *HELPERS, FORMS["help"])
    made.map(outputs=("help",))
    return made


@pytest.mark.parametrize("missing", ["composer", "engine"])
def test_without_a_tool_nothing_is_assembled(
    program: Program, tmp_path: Path, capsys, missing: str
) -> None:
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    tools = [*TOOLS, f"--{missing}", str(tmp_path / "none")]
    for command in ("--dry-run", "--check"):
        assert pa.run_programs(["assemble", *options, *tools, command]) == 2
        assert f"the {missing} is missing" in capsys.readouterr().err


def test_a_program_that_cannot_be_built_is_refused(
    program: Program, tmp_path: Path, monkeypatch, capsys
) -> None:
    assert program.check() == []
    monkeypatch.setattr(program_build, "compile_program", _no_program)
    failed = "build us-xx/relief: the engine refuses the program: a reason"
    assert program.reasons() == [failed]
    assert any("a reason" in why for why in program.checked())
    # What the assembler refuses itself stands before it, and nothing is written.
    write_facts(program.root, {}, program.lists())
    outputs = [tmp_path / name for name in ("out", "report")]
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--emit", str(outputs[0]), "--json", str(outputs[1])]
    assert pa.run_programs(["assemble", *TOOLS, *options, "--dry-run"]) == 1
    said = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("REFUSED")
    ]
    assert len(said) > 1
    assert "it is not on the list of facts" in said[0]
    assert said[-1] == f"REFUSED {failed}"
    assert not any(path.exists() for path in outputs)


ARTIFACT = '{"artifact_format_version": 2, "program": {}}'


@pytest.mark.parametrize(
    ("composer", "engine"),
    [
        # What an earlier tool left is no result of the engine.
        (f"cp $1 $3; echo '{ARTIFACT}' > compiled.json", ":"),
        ("cp $1 $3", ": > $5"),
        ("cp $1 $3", "echo '{' > $5"),
        ("cp $1 $3", "printf '\\377' > $5"),
        (":", "echo later"),
        (": > $3", "echo later"),
        # A pipe: whoever reads it waits for somebody who writes.
        ("mkfifo $3", "echo later"),
        ("cp $1 $3", "mkfifo $5"),
    ],
)
def test_a_missing_or_broken_result_is_no_program(
    tmp_path: Path, composer: str, engine: str
) -> None:
    file = tmp_path / "p.yaml"
    file.write_text("outputs: [out]")
    (tmp_path / "rulespec-us").mkdir()
    scripts = tmp_path / "composer", tmp_path / "engine"
    for path, script in zip(scripts, (composer, engine), strict=True):
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
    said = []

    def run() -> None:
        try:
            compile_program(tmp_path / "rulespec-us", file, Tools(*scripts))
        except CompileError as error:
            said.append(str(error))

    # Whoever reads a pipe waits for ever, and the test must not.
    waits = threading.Thread(target=run, daemon=True)
    waits.start()
    waits.join(HANG_TIMEOUT_SECONDS)
    [why] = said
    assert "no program came out" in why


def test_each_tool_runs_once_and_not_for_ever(
    program: Program, monkeypatch, tmp_path: Path
) -> None:
    runs, run = [], program_compiled.subprocess.run

    @hides_environment
    def noted(command, **options):
        runs.append((Path(command[0]).name, options["timeout"]))
        return run(command, **options)

    text = _composed(program)
    monkeypatch.setattr(program_compiled.subprocess, "run", noted)
    assert "returns -9" in _refused(program, monkeypatch, tmp_path, text)
    assert [name for name, _ in runs] == ["one", "two"]
    assert all(limit > 0 for _, limit in runs)


def test_a_program_is_built_once(program: Program, monkeypatch) -> None:
    built = []

    def noted(*given):
        built.append(given)
        return program_stand_in.stand_in(*given)

    monkeypatch.setattr(program_build, "compile_program", noted)
    assert program.reasons() == []
    assert len(built) == 1


def _refused(program: Program, monkeypatch, tmp_path: Path, text: str) -> str:
    """Why nothing is built if a composer writes this text and the engine then dies.

    A fact is missing on the list too, and that has to stay the first reason.
    """

    write_facts(program.root, {}, program.lists())
    file, scripts = tmp_path / "composed.yaml", (tmp_path / "one", tmp_path / "two")
    file.write_text(text)
    for path, script in zip(scripts, (f"cp '{file}' $3", "kill -9 $$"), strict=True):
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
    monkeypatch.setattr(program_build, "compile_program", compile_program)
    slot_map = pa.load_slot_map(program.slots)
    inputs = pa._load_inputs(program.root, slot_map)
    means = program_build.Means(Tools(*scripts))
    refusals = program_build.assemble_and_build(
        program.root, slot_map, inputs, means
    ).refusals
    assert "it is not on the list of facts" in refusals[0].reason
    assert [one.op for one in refusals].index(pa.NOT_BUILT) == len(refusals) - 1
    return refusals[-1].reason


def _composed(program: Program) -> str:
    result = program.assemble()
    entries, imports = result.spec["transformations"], result.report["scope"]
    rules = [program_build._as_composed(entry) for entry in entries]
    return yaml.safe_dump({"imports": imports, "rules": rules}, width=1000)


def test_the_build_compares_what_the_composer_wrote(
    program: Program, monkeypatch, tmp_path: Path
) -> None:
    text = _composed(program)
    # As it was written, the engine gets it. Its days need no quotes.
    dies = "the engine refuses the program: it says nothing and returns -9"
    assert "'9999-12-31'" in text
    for same in (text, text.replace("'9999-12-31'", "9999-12-31")):
        assert _refused(program, monkeypatch, tmp_path, same) == dies
    timed = text.replace("'9999-12-31'", "9999-12-31T00:00:00")
    assert STOP in _refused(program, monkeypatch, tmp_path, timed)
    # Zero people are at least zero people.
    assert text.count(") > 0") == 1
    changed = _refused(program, monkeypatch, tmp_path, text.replace(") > 0", ") >= 0"))
    assert "hasn't member_of_home_is_stated as" in changed


@pytest.mark.parametrize(
    ("imports", "odd"),
    [
        (("root", "aside"), ["aside"]),
        # Another page gives an answer of the same name.
        (("aside",), ["aside", "root"]),
        ((), ["root"]),
    ],
)
def test_the_composed_file_loads_what_the_assembler_has_read(
    program: Program, monkeypatch, tmp_path: Path, imports: tuple, odd: list[str]
) -> None:
    program.file("aside", _rule("help", "Household", "Money", "999", unit="USD"))
    composed = yaml.safe_load(_composed(program))
    composed["imports"] = [f"{MANUAL}/{name}" for name in imports]
    text = yaml.safe_dump(composed, width=1000)
    files = ", ".join(f"{MANUAL}/{name}" for name in odd)
    assert _refused(program, monkeypatch, tmp_path, text) == (
        f"the composer and the assembler don't load the same files: {files}"
    )


@pytest.mark.parametrize(
    "text",
    [
        "imports: []",
        "rules: [answer_help]",
        "rules: 5",
        "[",
        "",
    ],
)
def test_a_composed_file_that_isnt_whole_hides_no_other_refusal(
    program: Program, monkeypatch, tmp_path: Path, text: str
) -> None:
    why = _refused(program, monkeypatch, tmp_path, text)
    assert why.startswith("no program came out: ")


@pytest.mark.parametrize("key", ["extends", "imports", "rules", "another"])
def test_nothing_else_stands_at_the_top_of_a_composed_file(
    program: Program, monkeypatch, tmp_path: Path, key: str
) -> None:
    # The engine loads what an ``extends`` names. A second ``imports`` is no other key.
    text = f"{_composed(program)}{key}: [{MANUAL}/root]\n"
    why = _refused(program, monkeypatch, tmp_path, text)
    assert why.startswith(f"the composed program has {key} at the top. ")


def test_what_no_terminal_can_print_is_said_in_signs(
    program: Program, monkeypatch, tmp_path: Path
) -> None:
    # Not each terminal has an accent.
    text = 'rules: [{name: "a\\uD800\\e\\u00e9"}]'
    why = _refused(program, monkeypatch, tmp_path, text)
    assert "a\\ud800\\x1b\\xe9, " in why
    assert why.isprintable() and why.isascii()


def test_temporary_files_dont_belong_into_the_checkout(
    program: Program, monkeypatch, tmp_path: Path
) -> None:
    folder = program.root / "_tmp"
    folder.mkdir()
    text = _composed(program)
    monkeypatch.setattr(program_build.tempfile, "tempdir", str(folder))
    why = _refused(program, monkeypatch, tmp_path, text)
    assert why == (
        f"the folder for temporary files, {folder}, is in the checkout: set TMPDIR to "
        "one outside it"
    )
    assert list(folder.iterdir()) == []


def _by_another_name(root: Path) -> Path:
    other = root.parent / root.name.upper()
    if not other.exists():
        pytest.skip("this disk tells capital letters apart")
    return other


def test_the_checkout_is_known_by_another_spelling_too(
    program: Program, monkeypatch, tmp_path: Path, capsys
) -> None:
    root = _by_another_name(program.root)
    before = sorted(program.root.rglob("*"))
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    for flag, mode in (("--emit", []), ("--json", []), ("--json", ["--check", *KEY])):
        out = [flag, str(root / "none" / "out"), *(mode or ["--dry-run"])]
        assert pa.run_programs(["assemble", *TOOLS, *options, *out]) == 2
        assert f"{flag} must be outside --root" in capsys.readouterr().err
    text = _composed(program)
    monkeypatch.setattr(program_build.tempfile, "tempdir", str(root))
    assert "is in the checkout" in _refused(program, monkeypatch, tmp_path, text)
    assert sorted(program.root.rglob("*")) == before


@pytest.mark.parametrize("later", ["the pin", "the signatures", "the folder"])
def test_what_fails_after_a_failed_build_hides_nothing(
    program: Program, monkeypatch, tmp_path: Path, capsys, later: str
) -> None:
    assert program.check() == []
    if later == "the pin":
        file = program.root.joinpath(*pa.WORKFLOW_TOOLCHAIN)
        # More digits than Python makes a number of.
        file.write_text(f"{file.read_text()}\nbig = {'9' * 5000}\n")
        why = "tool pin cannot be read"
    elif later == "the signatures":
        monkeypatch.setattr(pa, "signing_evidence", _no_evidence)
        why = "the check stopped: RuntimeError: no evidence"
    else:
        request = program.slots.read_text()
        assert PROGRAM_FILE in request
        elsewhere = request.replace(PROGRAM_FILE, "programs/us/else/y.yaml")
        program.slots.write_text(elsewhere)
        why = "must be a .yaml file directly under"
    write_facts(program.root, {}, program.lists())
    monkeypatch.setattr(program_build, "compile_program", _no_program)
    report = tmp_path / "report"
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--check", "--json", str(report), *KEY]
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 1
    said = capsys.readouterr().err
    fact, failed = "it is not on the list of facts", "the engine refuses the program"
    assert 0 < said.index(fact) < said.index(failed) < said.index(why)
    assert not report.exists()


@pytest.mark.parametrize("mode", ["--check", "--check-all"])
def test_a_failed_build_hides_no_missing_signature(
    program: Program, monkeypatch, capsys, mode: str
) -> None:
    unsigned = f"input module {MANUAL}/root ({STATE}/root.yaml) is not signed"
    assert any(why.startswith(unsigned) for why in program.check(unsigned=("root",)))
    slots = program.root / pa.slot_map_of(PROGRAM_FILE)
    slots.parent.mkdir(parents=True, exist_ok=True)
    slots.write_bytes(program.slots.read_bytes())
    write_facts(program.root, {}, program.lists())
    monkeypatch.setattr(program_build, "compile_program", _no_program)
    options = ["--root", str(program.root), mode, *KEY]
    if mode == "--check":
        options += ["--slot-map", str(program.slots)]
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 1
    printed = capsys.readouterr()
    said = printed.out + printed.err
    for why in ("it is not on the list of facts", "the engine refuses", unsigned):
        assert why in said


def test_without_room_for_the_build_the_other_refusals_stay(
    program: Program, monkeypatch, tmp_path: Path
) -> None:
    def full(*_, **__):
        raise OSError(errno.ENOSPC, "No space left on device")

    text = _composed(program)
    monkeypatch.setattr(program_build.tempfile, "TemporaryDirectory", full)
    assert "No space left" in _refused(program, monkeypatch, tmp_path, text)


@pytest.mark.parametrize("mode", ["--check", "--check-all", "--dry-run"])
@pytest.mark.parametrize("committed", ["as it was", "no text", "gone", "locked"])
def test_a_failed_build_is_said_before_anything_is_read_or_written(
    program: Program, monkeypatch, tmp_path: Path, capsys, mode: str, committed: str
) -> None:
    assert program.check() == []
    file = program.root / PROGRAM_FILE
    if committed == "no text":
        file.write_bytes(b"\xff\xfe")
    elif committed == "gone":
        file.unlink()
    asked, read = [], Path.read_bytes

    def noted(path: Path) -> bytes:
        if path.name == file.name and PROGRAM_FILE in path.as_posix():
            asked.append(path)
            if committed == "locked":
                raise PermissionError(errno.EACCES, "Permission denied")
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", noted)
    slots = program.root / pa.slot_map_of(PROGRAM_FILE)
    slots.parent.mkdir(parents=True, exist_ok=True)
    slots.write_bytes(program.slots.read_bytes())
    write_facts(program.root, {}, program.lists())
    monkeypatch.setattr(program_build, "compile_program", _no_program)
    report = tmp_path / "report"
    options = ["--root", str(program.root), "--json", str(report), mode]
    if mode != "--check-all":
        options += ["--slot-map", str(program.slots)]
    if mode != "--dry-run":
        options += KEY
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 1
    printed = capsys.readouterr()
    said = printed.out + printed.err
    fact, failed = "it is not on the list of facts", "the engine refuses the program"
    assert 0 < said.index(fact) < said.index(failed)
    assert not report.exists()
    assert asked == []


def _no_evidence(*_):
    raise RuntimeError("no evidence")


def _no_program(*_):
    raise CompileError("the engine refuses the program: a reason")


def _once_more(versions: list[dict]) -> None:
    versions.append(dict(versions[0]))


def _version(rule: dict, **change) -> None:
    rule["versions"][0].update(change)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        (STOP, lambda rule: _version(rule, effective_to="2026-12-31")),
        (STOP, lambda rule: rule["versions"][0].pop("effective_to")),
        (STOP, lambda rule: rule.update(period="Year")),
        ("member_of_home_is_stated", lambda rule: rule.update(entity="TaxUnit")),
        ("member_of_home_is_stated", lambda rule: rule.update(source="a page")),
        ("person_is_stated", lambda rule: _version(rule, formula="false")),
        ("stated_in_member_of_home", lambda rule: _version(rule, formula="adult")),
        (
            "stated_in_member_of_home",
            lambda rule: rule["derived_relation"].update(source_relation="another"),
        ),
        ("answer_help", lambda rule: _version(rule, formula="help")),
        ("answer_help", lambda rule: rule.update(unit="Cents")),
        ("answer_help", lambda rule: rule.update(name="answer_other")),
        ("answer_help", lambda rule: rule.update(rounding="up")),
        ("answer_help", lambda rule: rule.pop("versions")),
        ("answer_help", lambda rule: _once_more(rule["versions"])),
        (STOP, lambda rule: _once_more(rule["versions"])),
        (
            "stated_in_member_of_home",
            lambda rule: rule["derived_relation"].update(arity="2"),
        ),
    ],
)
def test_the_composed_file_has_the_rules_as_a_whole(
    program: Program, tmp_path: Path, name: str, change
) -> None:
    assembly, composed = program.assemble(), tmp_path / "composed.yaml"
    entries = assembly.spec["transformations"]
    rules = {entry["name"]: program_build._as_composed(entry) for entry in entries}

    def refused(rules: list[dict]) -> str:
        composed.write_text(yaml.safe_dump({"imports": [], "rules": rules}))
        with pytest.raises(CompileError) as error:
            program_build.composed_as_written(assembly, composed)
        return str(error.value)

    composed.write_text(yaml.safe_dump({"rules": list(rules.values())}))
    program_build.composed_as_written(assembly, composed)
    assert name in refused([rule for rule in rules.values() if rule["name"] != name])
    assert f"hasn't {name} as" in refused([*rules.values(), rules[name]])
    changed = copy.deepcopy(rules[name])
    change(changed)
    assert name in refused([changed if key == name else rules[key] for key in rules])
    assert changed["name"] in refused([*rules.values(), changed])


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        # A page's name that YAML 1.1 takes for yes, and a day.
        ("{name: on}", "{'name': 'on'}", True),
        ("{to: 2026-12-31}", "{to: '2026-12-31'}", True),
        ("{to: 2026-12-31}", "{to: 2026-12-31T00:00:00}", False),
        # A number isn't its text, nor the same number written otherwise.
        ("{arity: 2}", "{arity: '2'}", False),
        ("{arity: 2}", "{arity: 0b10}", False),
        ("{unit: null}", "{unit: 'null'}", False),
        ("{arity: 2}", "{arity: [no text, '2']}", False),
        # The composer gives no tag, so one is another file.
        ("{arity: 2}", "{arity: !!int 2}", False),
        ("{to: bm9uZQ==}", "{to: !!binary bm9uZQ==}", False),
        ("{a: b, c: d}", "{c: d, a: b}", True),
        ("{a: b}", "{a: b, a: b}", False),
        ("{a: [b], c: [b]}", "{a: &one [b], c: *one}", True),
        ("{unit: }", "{unit: ''}", False),
    ],
)
def test_a_composed_file_is_read_as_the_engine_reads_it(
    one: str, other: str, same: bool
) -> None:
    one, other = (program_build._by_text(f"rules: [{rule}]") for rule in (one, other))
    assert (one == other) is same


def _writes_both(program: Program, one: Path, other: Path) -> int:
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    options += ["--dry-run", "--emit", str(one), "--json", str(other)]
    return pa.run_programs(["assemble", *TOOLS, *options])


@pytest.mark.parametrize("target", ["out", "gone/out"])
def test_a_link_in_the_place_of_a_new_file_stays(
    program: Program, tmp_path: Path, target: str
) -> None:
    link, report = tmp_path / "out", tmp_path / "report"
    link.symlink_to(tmp_path / target)
    before = sorted(path.name for path in tmp_path.iterdir())
    try:
        assert _writes_both(program, link, report) == 2
    except OSError:  # Nobody can write there.
        pass
    assert os.readlink(link) == str(tmp_path / target)
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_two_names_of_one_file_are_one_file(
    program: Program, tmp_path: Path, capsys
) -> None:
    one, other = tmp_path / "one", tmp_path / "other"
    one.write_text("of somebody else")
    os.link(one, other)
    assert _writes_both(program, one, other) == 2
    assert "--emit has a second name on the disk" in capsys.readouterr().err
    assert one.read_text() == "of somebody else"


def test_a_second_name_of_a_page_is_no_place_to_write(
    program: Program, tmp_path: Path, capsys
) -> None:
    page = next(path for path in sorted(program.root.rglob("root.yaml")))
    before = page.read_bytes()
    link = tmp_path / "link"
    link.hardlink_to(page)
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    for flag, mode in (
        ("--emit", ["--dry-run"]),
        ("--json", ["--dry-run"]),
        ("--json", ["--check", *KEY]),
    ):
        argv = ["assemble", *TOOLS, *options, flag, str(link), *mode]
        assert pa.run_programs(argv) == 2
        assert f"{flag} has a second name on the disk" in capsys.readouterr().err
    assert page.read_bytes() == before


@pytest.mark.parametrize("flag", ["--emit", "--json", "--check", "both"])
@pytest.mark.parametrize("place", ["none/out", "loop"])
def test_a_place_where_nobody_can_write_hides_no_result(
    program: Program, tmp_path: Path, capsys, flag: str, place: str
) -> None:
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    if flag == "--check":
        options += ["--check", *KEY, "--json", str(tmp_path / place)]
    elif flag == "both":
        options += ["--dry-run", "--emit", str(tmp_path / "program.yaml")]
        options += ["--json", str(tmp_path / place)]
    else:
        options += ["--dry-run", flag, str(tmp_path / place)]
    if flag != "--emit":
        write_facts(program.root, {}, program.lists())
    assert pa.run_programs(["assemble", *TOOLS, *options]) == 2
    said = capsys.readouterr()
    assert f"{tmp_path / place} can't be written: " in said.err
    if flag == "--emit":
        assert "it answers from " in said.out
    else:
        assert "it is not on the list of facts" in said.out + said.err


def test_the_report_is_out_before_a_file_is_written(
    program: Program, monkeypatch, tmp_path: Path
) -> None:
    screen, said = io.TextIOWrapper(io.BytesIO(), encoding="utf-8"), []
    monkeypatch.setattr(pa.sys, "stdout", screen)

    class Place(type(tmp_path)):
        def write_bytes(self, data: bytes) -> int:
            said.append(screen.buffer.getvalue().decode())
            return super().write_bytes(data)

    print("the report")
    assert pa.write_all("a command", (Place(tmp_path / "out"), b"the file"))
    assert said == ["the report\n"]
    assert (tmp_path / "out").read_bytes() == b"the file"


def test_a_terminal_that_only_knows_ascii_gets_every_refusal(
    program: Program, monkeypatch
) -> None:
    write_facts(program.root, {}, program.lists())
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    screen = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(pa.sys, "stdout", screen)
    print_report = pa._print_report

    def with_an_accent(report, comparison) -> None:
        print("caf\u00e9")
        print_report(report, comparison)

    monkeypatch.setattr(pa, "_print_report", with_an_accent)
    assert pa.run_programs(["assemble", *TOOLS, *options, "--dry-run"]) == 1
    screen.flush()
    said = screen.buffer.getvalue().decode("ascii")
    assert "caf\\xe9" in said and "it is not on the list of facts" in said


@pytest.mark.parametrize(
    "names", [("out", "out"), ("out", "OUT"), ("caf\u00e9", "cafe\u0301")]
)
@pytest.mark.parametrize("folder", ["here", "other/../here", "link"])
def test_the_disk_says_whether_two_new_names_are_one_file(
    program: Program, tmp_path: Path, capsys, names: tuple[str, str], folder: str
) -> None:
    for name in ("here", "other", "probe"):
        (tmp_path / name).mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "here")
    (tmp_path / "probe" / names[0]).touch()
    one_file = (tmp_path / "probe" / names[1]).exists()
    one, other = tmp_path / "here" / names[0], tmp_path / folder / names[1]
    assert _writes_both(program, one, other) == (2 if one_file else 0)
    assert ("name one file" in capsys.readouterr().err) is one_file
    assert len(list((tmp_path / "here").iterdir())) == (0 if one_file else 2)


CHECK = {"kind": "derived", "name": "member_of_home_is_stated"}


def _anywhere(rule: dict, **change) -> None:
    rule.update(change)
    for version in rule["versions"]:
        version.update(change)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        # A stop that lost its days is a number at any time.
        (STOP, lambda rule: rule.update(versions=[])),
        (STOP, lambda rule: rule["versions"][0].pop("effective_to")),
        (STOP, lambda rule: rule["versions"][0].update(effective_from="2026-01-01")),
        (STOP, lambda rule: _anywhere(rule, expr=_is(41))),
        (STOP, lambda rule: rule.update(source="a page")),
        (STOP, lambda rule: _once_more(rule["versions"])),
        ("answer_help", lambda rule: _once_more(rule["versions"])),
        ("member_of_home_is_stated", lambda rule: rule.update(versions=[])),
        (
            "member_of_home_is_stated",
            lambda rule: rule["versions"][0].update(effective_from="2025-01-01"),
        ),
        # A number stands where the stop was, or nothing asks the check.
        ("member_of_home_is_stated", lambda rule: _anywhere(rule, expr=_is(1))),
        ("answer_help", lambda rule: _anywhere(rule, expr=_is(1000))),
        ("answer_help", lambda rule: rule["versions"][0].pop("effective_to")),
        # It asks the check, and says nothing of the page's rule.
        ("answer_help", lambda rule: _anywhere(rule, expr=CHECK)),
        # A list doesn't ask who is stated, or another relation stands behind it.
        (
            "stated_in_member_of_home",
            lambda rule: rule["derivation"].update(predicate=_is(True)),
        ),
        (
            "stated_in_member_of_home_by_person",
            lambda rule: rule["derivation"].update(source_relation=rule["name"]),
        ),
        ("stated_in_member_of_home", lambda rule: rule.pop("derivation")),
        # It's read from the other side, or a judgment is about somebody else.
        (
            "stated_in_member_of_home_by_person",
            lambda rule: rule["derivation"].update(current_slot=1, related_slot=0),
        ),
        (
            "stated_in_member_of_home_by_person",
            lambda rule: rule["derivation"]["slot_entities"].reverse(),
        ),
        ("stated_in_member_of_home_once", lambda rule: rule.update(entity="Household")),
    ],
)
def test_no_tool_may_change_the_scripts_own_rules(
    program: Program, monkeypatch, capsys, name: str, change
) -> None:
    assert program.check() == []

    def another(compiled: dict) -> Compiled:
        tables = compiled["program"]["derived"], compiled["program"]["relations"]
        [rule] = [one for table in tables for one in table if one["name"] == name]
        change(rule)
        return Compiled(compiled)

    monkeypatch.setattr(program_stand_in, "Program", another)
    [why] = program.reasons()
    assert f"{name}, a rule that the assembler writes" in why


def test_without_the_names_of_a_formula_nothing_is_known(
    program: Program, monkeypatch
) -> None:
    assert program.check() == []
    monkeypatch.setattr(program_build, "formula_names", lambda _: None)
    [why] = program.reasons()
    assert "a rule that the assembler writes, is another one" in why
