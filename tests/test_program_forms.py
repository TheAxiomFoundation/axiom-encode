"""Forms of a law file that the assembler doesn't follow: no program loads the file."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build
from axiom_encode.program_compiled import CompileError
from axiom_encode.program_forms import NOT_FOLLOWED, load_law_file
from tests.program_stand_in import TOOLS, without_the_tools  # noqa: F401
from tests.test_program_assemble import _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import MANUAL, RELATION, Program, _usd

ROOT = f"{MANUAL}/root"
MERGE = "a YAML merge key (<<)"
CAP = _rule("cap", None, "Money", "5", kind="parameter", unit="USD")
SETS = {"type": "sets", "target": f"{MANUAL}/part#cap", "value": f"{ROOT}#raised"}
DAYS = {"effective_from": "2026-01-01"}


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    made.map()
    return made


def _only_these(program: Program, monkeypatch, *forms: str) -> None:
    """These are refused, and no tool is started."""

    starts = []

    def started(*_: object) -> None:
        starts.append("a tool")
        raise CompileError("a tool was started")

    with monkeypatch.context() as patch:
        patch.setattr(program_build, "compile_program", started)
        refused = [one for one in program.assemble().refusals if one.op == "form"]
    assert starts == []
    assert [f"{one.slot}: {one.reason}" for one in refused] == [
        f"{form}: {NOT_FOLLOWED}" for form in forms
    ]


@pytest.mark.parametrize(
    ("line", "merged"),
    [
        ("format: rulespec/v1", "format: rulespec/v1\n<<: {inputs: []}"),
        ("  entity: Household", "  <<: {entity: Household}"),
        ("    formula: asked", "    <<: {formula: asked}"),
        ("    formula: asked", "    ? !!merge other\n    : {formula: asked}"),
    ],
)
def test_a_merge_key_is_refused_wherever_it_stands(
    program: Program, monkeypatch, line: str, merged: str
) -> None:
    path = program.file("root", _usd("out", "asked"))
    text = path.read_text()
    assert text.count(f"{line}\n") == 1
    path.write_text(text.replace(line, merged))
    # PyYAML reads the same rule as before.
    assert yaml.safe_load(path.read_bytes())["rules"] == yaml.safe_load(text)["rules"]
    _only_these(program, monkeypatch, f"{ROOT}: {MERGE}")


def test_a_file_with_a_value_that_yaml_cannot_make_is_named(program: Program) -> None:
    """PyYAML has no error of its own for it."""

    path = program.file("root", _usd("out", "asked"))
    path.write_text(f"{path.read_text()}note: !!bool maybe\n")
    with pytest.raises(pa.AssembleError, match=r"root\.yaml: not YAML: "):
        program.assemble()


def test_an_imported_file_counts_and_another_one_does_not(
    program: Program, monkeypatch
) -> None:
    part = program.file("part", CAP)
    part.write_text(part.read_text() + "<<: {inputs: []}\n")
    program.file("root", _usd("out", "asked"), imports=("part#cap",))
    _only_these(program, monkeypatch, f"{MANUAL}/part: {MERGE}")
    program.file("root", _usd("out", "asked"))
    assert program.reasons() == []


@pytest.mark.parametrize(
    ("rule", "form"),
    [
        (
            {"name": "set_cap", "kind": "source_relation", "source_relation": SETS},
            "an amount that a page sets for a rule of another one (sets)",
        ),
        (
            {"name": "short", "kind": "parameter", **DAYS, "formula": "12"},
            "a version that isn't under versions",
        ),
        (
            {**RELATION, "name": "aside", "versions": [{**DAYS, "formula": "true"}]},
            "a data_relation with versions",
        ),
        (_usd("aside", "1", entity="Household # one"), "an entity that isn't one word"),
        (_usd("aside", "1", entity=True), "an entity that isn't one word"),
        *(
            (
                {**_usd("aside", "1"), body: {}},
                f"a {body} on a rule of the kind derived",
            )
            for body in ("data_relation", "derived_relation", "source_relation")
        ),
        (
            {**RELATION, "name": "aside", "source_relation": {"type": "cites"}},
            "a source_relation on a rule of the kind data_relation",
        ),
        *(
            (
                {
                    "name": "grown",
                    "kind": "derived_relation",
                    "derived_relation": {"arity": 2, key: "member_of_home"},
                    "versions": [{**DAYS, "formula": "adult"}],
                },
                f"a filter with {key}",
            )
            for key in ("source", "entity", "member_relation")
        ),
    ],
)
def test_a_form_is_refused_with_its_rule(
    program: Program, monkeypatch, rule: dict, form: str
) -> None:
    program.file("part", CAP)
    raised = {**CAP, "name": "raised"}
    program.file("root", _usd("out", "asked"), raised, rule, imports=("part#cap",))
    _only_these(program, monkeypatch, f"{ROOT}#{rule['name']}: {form}")


@pytest.mark.parametrize("kind", ["delegates", "restates"])
def test_what_a_file_says_about_its_sources_is_no_reason(
    program: Program, kind: str
) -> None:
    says = {"type": kind, "target": "us:statutes/1/1"}
    about = {"name": "says", "kind": "source_relation", "source_relation": says}
    program.file("root", _usd("out", "asked"), about)
    assert program.reasons() == []


WORDS = ["on", "no", "TRUE", "12", "0.5", "~", "2026-01-01", "!!timestamp 2026-1-1"]


@pytest.mark.parametrize("name", WORDS)
def test_a_name_that_yaml_does_not_read_as_text_is_refused(
    program: Program, monkeypatch, name: str
) -> None:
    path = program.file("root", _usd("out", "asked"), _usd("aside", "asked"))
    path.write_text(path.read_text().replace("name: aside", f"name: {name}"))
    form = f"{ROOT}#{name.split()[-1]}: a name that YAML doesn't read as text"
    _only_these(program, monkeypatch, form)


def test_such_a_name_still_counts(program: Program) -> None:
    """For the engine, both files have a rule ``on``."""

    page = "us-xx/manual/one-page"
    program.file("one", _usd("on", "5"), page=page)
    two = program.file("two", _usd("on", "9"), page=page)
    program.file("root", _usd("out", "on + 1"), page=page)
    two.write_text(two.read_text().replace("name: 'on'", "name: on"))
    [reason] = program.reasons()
    assert reason == (
        f"open on: read by {ROOT}#out, and nothing answers it: {MANUAL}/one and "
        f"{MANUAL}/two may work it out, and nobody can tell, because {MANUAL}/two has a "
        "name that YAML doesn't read as text, which the assembler doesn't follow"
    )


@pytest.mark.parametrize("merge", ["", "<<: {inputs: []}\n"])
def test_such_a_name_counts_through_an_alias_too(program: Program, merge: str) -> None:
    """PyYAML makes the value of the anchor first. It has to be the text by then."""

    page = "us-xx/manual/one-page"
    program.file("one", _usd("on", "5"), page=page)
    two = program.file("two", _usd("on", "9"), page=page)
    program.file("root", _usd("out", "on + 1"), page=page)
    text = two.read_text().replace("name: 'on'", "name: *it")
    two.write_text(f"title: &it on\n{text}{merge}")
    [reason] = program.reasons()
    assert reason.startswith(f"open on: read by {ROOT}#out, and nothing answers it: ")
    form = MERGE if merge else "a name that YAML doesn't read as text"
    assert f"nobody can tell, because {MANUAL}/two has {form}, which" in reason


def test_such_a_name_may_be_an_output(program: Program, monkeypatch) -> None:
    path = program.file("root", _usd("on", "asked"))
    path.write_text(path.read_text().replace("name: 'on'", "name: on"))
    program.map(outputs=("on",))
    form = f"{ROOT}#on: a name that YAML doesn't read as text"
    _only_these(program, monkeypatch, form)


@pytest.mark.parametrize("read", [True, False])
def test_an_entity_that_is_no_text_is_refused_by_its_name(
    program: Program, monkeypatch, read: bool
) -> None:
    aside = _usd("aside", "asked", entity=["Household"])
    program.file("root", _usd("out", "aside" if read else "asked"), aside)
    form = f"{ROOT}#aside: an entity that isn't one word"
    _only_these(program, monkeypatch, form)


@pytest.mark.parametrize(
    "day",
    [
        "+2026-01-01",
        " 2026-01-01",
        "2026-1-1",
        "26-01-01",
        "2026-02-30",
        "0000-01-01",
        "2026-01-01T00:00:00",
        20260101,
        "\uff12\uff10\uff12\uff16-01-01",
    ],
)
@pytest.mark.parametrize("key", ["effective_from", "effective_to", "from", "to"])
def test_a_day_in_another_form_is_refused(
    program: Program, monkeypatch, key: str, day: object
) -> None:
    out = _usd("out", "asked")
    out["versions"][0] |= {key: day}
    program.file("root", out)
    form = f"{ROOT}#out: a day that isn't written like 2026-01-31"
    _only_these(program, monkeypatch, form)


@pytest.mark.parametrize(
    ("day", "right"),
    [
        ("2026-01-01", True),
        ("!!timestamp 2026-01-01", True),
        ("2026-01-01 00:00:00", False),
        ("20260101", False),
        ("2026-02-30", False),
        ("!!timestamp 2026-1-1", False),
        ("!!timestamp +2027-01-01", False),
    ],
)
def test_a_day_without_quotes_has_the_same_form(day: str, right: bool) -> None:
    text = f"rules: [{{name: a, versions: [{{effective_from: {day}}}]}}]"
    assert (load_law_file(text.encode())[1] == ()) is right


@pytest.mark.parametrize("day", ["2026-02-30", "!!timestamp +2027-01-01"])
def test_such_a_day_in_a_file_that_no_answer_needs_stops_nothing(
    program: Program, day: str
) -> None:
    aside = program.file("aside", _usd("aside", "asked"))
    aside.write_text(aside.read_text().replace("'2026-01-01'", day))
    assert f"effective_from: {day}\n" in aside.read_text()
    program.file("root", _usd("out", "asked"))
    assert program.reasons() == []


@pytest.mark.parametrize(
    "change",
    [
        lambda text: f"{text}<<: {{inputs: []}}\n",
        lambda text: text.replace("entity: Household", "entity: 'Household # one'"),
    ],
)
def test_a_file_with_such_a_form_may_be_the_one_that_a_reader_means(
    program: Program, change: Callable[[str], str]
) -> None:
    """Without the form, two files have the amount, and nobody says which one is meant."""

    page = "us-xx/manual/one-page"
    program.file("one", _usd("pay", "5"), page=page)
    two = program.file("two", _usd("pay", "9"), page=page)
    program.file("root", _usd("out", "pay"), page=page)
    [reason] = program.reasons()
    assert f"{MANUAL}/one and {MANUAL}/two both work it out" in reason
    two.write_text(change(two.read_text()))
    [reason] = program.reasons()
    assert reason.startswith(
        f"open pay: read by {ROOT}#out, and nothing answers it: {MANUAL}/one and "
        f"{MANUAL}/two may work it out, and nobody can tell, because {MANUAL}/two has "
    )


def test_such_a_file_counts_also_if_a_later_one_has_the_name(program: Program) -> None:
    """``bonus`` brings in a file that has the amount too."""

    page = "us-xx/manual/one-page"
    one = program.file("one", _usd("pay", "5"), page=page)
    far = program.file("far", _usd("pay", "9"), page=page)
    away = program.root / "us-xx/regulations/far.yaml"
    away.parent.mkdir(parents=True)
    far.rename(away)
    bonus = program.file("two", _usd("bonus", "1"), page=page)
    text = bonus.read_text()
    bonus.write_text(f"imports: ['us-xx:regulations/far']\n{text}")
    program.file("root", _usd("out", "pay + bonus"), page=page)
    program.map(report_unread=["us-xx:regulations"])
    [reason] = program.reasons()
    assert reason.startswith("scope pay: defined by more than one scoped module: ")
    one.write_text(f"{one.read_text()}<<: {{inputs: []}}\n")
    assert program.reasons() == [
        f"open pay: read by {ROOT}#out, and not only us-xx:regulations/far#pay answers "
        f"it: {MANUAL}/one may work it out, and nobody can tell, because {MANUAL}/one "
        f"has {MERGE}, which the assembler doesn't follow"
    ]


def test_an_import_that_nobody_has_read_is_refused(
    program: Program, monkeypatch
) -> None:
    program.file("root", _usd("out", "asked"), imports=("gone",))
    with monkeypatch.context() as patch:
        starts = []
        patch.setattr(program_build, "compile_program", starts.append)
        [refused] = program.assemble().refusals
    assert (refused.op, refused.slot, starts) == ("form", f"{MANUAL}/gone", [])


def test_a_word_of_the_formulas_is_no_output(program: Program) -> None:
    program.file("root", _usd("period_start", "asked"))
    program.map(outputs=("period_start",))
    why = "is a word of the formula language, and the assembler takes no such name"
    assert f"output period_start: {why}" in program.reasons()


def test_a_refused_program_is_not_written(program: Program, tmp_path: Path) -> None:
    out = tmp_path / "program.yaml"
    slots = ["--root", str(program.root), "--slot-map", str(program.slots)]
    argv = ["assemble", *TOOLS, *slots, "--dry-run", "--emit", str(out)]
    for formula, code in (("case", 1), ("open_name", 1), ("asked", 0)):
        program.file("root", _usd("out", formula))
        assert pa.run_programs(argv) == code
        assert out.exists() is (code == 0)
