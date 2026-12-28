"""A program loads only files whose forms the assembler follows, each by a closed list."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build
from axiom_encode import program_forms as forms
from axiom_encode.program_compiled import CompileError
from axiom_encode.program_forms import NOT_FOLLOWED
from tests.program_stand_in import TOOLS, without_the_tools  # noqa: F401
from tests.test_program_assemble import _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    MANUAL,
    RELATION,
    Program,
    _since,
    _usd,
)

ROOT = f"{MANUAL}/root"
MERGE, TAG = "the merge key <<", "the tag tag:yaml.org,2002:merge"


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    made.map()
    return made


def _says(type_: str, target: str = f"{MANUAL}/root#out", **more) -> dict:
    said = {"type": type_, "target": target, "authority": "state", **more}
    return {"name": "says", "kind": "source_relation", "source_relation": said}


def _table(**change) -> dict:
    rule = _rule("cap", None, "Money", "5", kind="parameter")
    rule["versions"][0].pop("formula")
    rule["versions"][0] |= {"values": {1: 5}, **change}
    return {**rule, "indexed_by": "size"}


def _more() -> dict:
    return {"source": "a page", "metadata": {"proof": {}}}


#: A file in which every form of the list stands once.
FILE = [
    {**_usd("out", "match asked:\n  0 => 1\n  _ => asked / 2  # a/b"), **_more()},
    {**_table(effective_to="2026-12-31"), "unit": "USD", "period": "Year", **_more()},
    {
        **RELATION,
        **_more(),
        "data_relation": RELATION["data_relation"] | {"predicate": "member_of_home"},
    },
    {**_says("restates"), "source": "a page", "verification": {"status": "read"}},
    {**_says("delegates"), "name": "gives"},
]


def test_a_file_with_a_value_that_yaml_cannot_make_is_named(program: Program) -> None:
    """PyYAML has no error of its own for it."""

    path = program.file("root", _usd("out", "asked"))
    path.write_text(f"{path.read_text()}note: !!bool maybe\n")
    with pytest.raises(pa.AssembleError, match=r"root\.yaml: not YAML: "):
        program.assemble()


def _stated(rules: list[dict]) -> set[tuple[str, str]]:
    """Every key of a rule, of its body and of its versions, with its place."""

    found = {(rule["kind"], key) for rule in rules for key in rule}
    for rule in rules:
        found |= {(f"{rule['kind']}.", key) for key in rule.get(rule["kind"], ())}
        found |= {("versions", key) for one in rule.get("versions", ()) for key in one}
    return found


def test_what_stands_on_the_list_is_no_reason(program: Program) -> None:
    path: Path = program.file("root", *FILE)
    payload = yaml.safe_load(path.read_text())
    payload |= {"imports": [], "inputs": []}
    said = forms.MODULE - {"kind", "source_verification"}
    payload["module"] |= dict.fromkeys(said, "a word")
    path.write_text(yaml.safe_dump(payload))
    program.map()
    assert program.reasons() == []

    # Nothing of the list is missing here. A composition has a refusal of its own.
    assert {*payload} == forms.FILE
    assert {*payload["module"]} | {"kind"} == forms.MODULE
    listed = {(kind, key) for kind, keys in forms.RULES.items() for key in keys}
    listed |= {(f"{kind}.", key) for kind, keys in forms.BODIES.items() for key in keys}
    listed |= {("versions", key) for key in forms.VERSION}
    assert _stated(FILE) == listed


def _version(**change) -> dict:
    rule = _usd("odd", "1")
    rule["versions"][0] |= change
    return rule


def _two_bodies() -> dict:
    """An older version with a formula, and a newer one with a table."""

    old = {"effective_from": "2025-01-01", "effective_to": "2025-12-31", "formula": "7"}
    table = _table()
    return {**table, "versions": [old, *table["versions"]]}


@pytest.mark.parametrize(
    ("rule", "form"),
    [
        ({**_usd("odd", "1"), "name": False}, "a name that isn't text"),
        ({**_usd("odd", "1"), "name": "a/b"}, "a name that isn't one word"),
        ({**_usd("odd", "1"), "kind": "amount"}, "the kind amount"),
        ({"name": "odd", "dtype": "Money"}, "the kind None"),
        ({**_usd("odd", "1"), "formula": "2"}, "the key formula"),
        (
            {**_usd("odd", "1"), "effective_from": "2027-01-01"},
            "the key effective_from",
        ),
        ({**RELATION, "versions": []}, "the key versions"),
        # The engine keeps the index of a table alone.
        ({**_says("restates"), "indexed_by": "size"}, "the key indexed_by"),
        ({**_says("restates"), "versions": _table()["versions"]}, "the key versions"),
        ({**_usd("odd", "1"), "rounding": "up"}, "the key rounding"),
        ({**_usd("odd", "1"), "derived": {"formula": "2"}}, "the key derived"),
        (_says(["sets"]), "a source_relation of the type ['sets']"),
        ({**RELATION, "derived_relation": {"arity": 2}}, "the key derived_relation"),
        (
            {**RELATION, "kind": "derived_relation", "derived_relation": {"arity": 2}},
            "the kind derived_relation",
        ),
        (
            {**RELATION, "data_relation": {"arity": 2, "source": "rows"}},
            "the key data_relation.source",
        ),
        (_says("cites"), "a source_relation of the type cites"),
        (_says("restates", value="x"), "the key source_relation.value"),
        (
            {**_usd("odd", "1"), "entity": ["Household"]},
            "a value of entity that isn't text",
        ),
        (
            {**_usd("odd", "1"), "entity": "Household\n    unit: GBP"},
            "an entity that isn't one word",
        ),
        *(
            (_version(**{key: day}), f"a value of {key} that isn't a day in quotes")
            for key in ("effective_from", "effective_to")
            for day in (20260101, "+2026-01-01", "2026-1-1", "2026-02-30", None)
        ),
        (_version(to="2026-12-31"), "the key versions.to"),
        (_version(formula=1.5), "a formula that isn't text (1.5)"),
        (_version(formula=["1"]), "a formula that isn't text (a list or a table)"),
        (_version(formula=""), "a version without a formula or a table"),
        (_version(values={1: 5}), "a formula and a table in one rule"),
        (_two_bodies(), "a formula and a table in one rule"),
        (_table(values={}), "a version without a formula or a table"),
        (_table(values=[5]), "values that aren't a table"),
        (
            {
                **RELATION,
                "data_relation": {"arity": 2, "arguments": ["Payment", False]},
            },
            "a value of data_relation.arguments that isn't a list of texts",
        ),
        (_version(until="2026-12-31"), "the key versions.until"),
    ],
)
def test_another_form_is_refused_by_its_name(
    program: Program,
    rule: dict,
    form: str,
) -> None:
    # Nothing reads the rule, and the file that has it is only imported.
    program.file("other", rule)
    program.file("root", _usd("out", "asked"), imports=("other",))
    program.map()
    refused = f"form {MANUAL}/other#{rule['name']}: {form}"
    assert any(reason.startswith(refused) for reason in program.reasons())


@pytest.mark.parametrize("key", ["extends", "sets", "module"])
def test_another_key_of_the_file_is_refused(program: Program, key: str) -> None:
    path: Path = program.file("root", _usd("out", "asked"))
    program.map()
    assert program.reasons() == []
    payload = yaml.safe_load(path.read_text())
    if key == "module":
        payload["module"]["extends"], key = "other", "module.extends"
    else:
        payload[key] = f"{MANUAL}/other"
    path.write_text(yaml.safe_dump(payload))
    [reason] = program.reasons()
    assert reason.startswith(f"form {MANUAL}/root: the key {key}: ")


@pytest.mark.parametrize(
    ("text", "sign"),
    [
        ("rules: !!seq []", "the tag tag:yaml.org,2002:seq"),
        ("rules: []\nimports: []\nimports: []", "the key imports twice"),
        ("rules: []\nmodule: {<<: {status: a}}", "the merge key <<"),
    ],
)
def test_a_sign_that_the_engine_reads_in_another_way_is_refused(
    program: Program, text: str, sign: str
) -> None:
    path = program.file("other", _usd("odd", "1"))
    program.file("root", _usd("out", "asked"), imports=("other",))
    program.map()
    assert program.reasons() == []
    path.write_text(f"format: rulespec/v1\n{text}\n")
    assert f"form {MANUAL}/other: {sign}: {NOT_FOLLOWED}" in program.reasons()


_VERSIONS = "rules: [{name: odd, kind: derived, versions: "
ODD = (
    _VERSIONS + "[{effective_from: '2025-01-01', <<: {formula: 3}}]}]",
    _VERSIONS + "[{formula: {a: 1}}]}]",
    "rules: [{name: odd, kind: source_relation, source_relation: {type: cites}}]",
    "module: a word",
)


@pytest.mark.parametrize("text", ODD)
def test_only_a_file_that_the_program_loads_can_refuse_it(
    program: Program, text: str
) -> None:
    path = program.file("other", _usd("odd", "1"))
    path.write_text(f"format: rulespec/v1\n{text}\n")
    program.file("root", _usd("out", "asked"))
    program.map()
    assert program.reasons() == []
    program.file("root", _usd("out", "asked"), imports=("other",))
    assert any(reason.startswith("form ") for reason in program.reasons())


@pytest.mark.parametrize("merge", ["", "<<: {inputs: []}\n"])
def test_such_a_name_counts_through_an_alias_too(program: Program, merge: str) -> None:
    """PyYAML makes the value of the anchor first. It has to be the text by then."""

    page = "us-xx/manual/one-page"
    program.file("one", _usd("on", "5"), page=page)
    two = program.file("two", _usd("on", "9"), page=page)
    program.file("root", _usd("out", "on + 1"), page=page)
    text = two.read_text().replace("name: 'on'", "name: *it")
    two.write_text(text.replace("module:\n", "module:\n  status: &it on\n") + merge)
    [reason] = program.reasons()
    assert reason.startswith(f"open on: read by {ROOT}#out, and nothing answers it: ")
    form = "the merge key <<" if merge else "a name that isn't text"
    assert f"nobody can tell, because {MANUAL}/two has {form}, which" in reason


def test_such_a_name_may_be_an_output(program: Program, monkeypatch) -> None:
    path = program.file("root", _usd("on", "asked"))
    path.write_text(path.read_text().replace("name: 'on'", "name: on"))
    program.map(outputs=("on",))
    _only_these(
        program, monkeypatch, f"{ROOT}#True: a name that isn't text: {NOT_FOLLOWED}"
    )


@pytest.mark.parametrize(
    "rules", [["a rule"], [{"name": "a", "kind": "derived", "versions": 1}]]
)
def test_a_file_of_another_shape_is_no_crash(rules: list) -> None:
    assert len(forms.load_law_file(yaml.safe_dump({"rules": rules}).encode())[1]) == 1


@pytest.mark.parametrize(
    ("word", "alike"),
    [
        *((word, True) for word in ("true", "false", "0", "120", "'yes'")),
        *((word, False) for word in ("yes", "on", "True", "010", "1_000", "1.5", "~")),
    ],
)
def test_a_bare_formula_is_a_word_that_the_engine_reads_alike(
    word: str, alike: bool
) -> None:
    text = f"rules: [{{name: a, kind: derived, versions: [{{formula: {word}}}]}}]"
    found = forms.load_law_file(text.encode())[1]
    assert (
        found == () if alike else ("a", f"a formula that isn't text ({word})") in found
    )


@pytest.mark.parametrize("read_too", [False, True])
def test_an_import_is_in_the_pool_that_the_request_names(
    program: Program, read_too: bool
) -> None:
    # What is read besides, for the report or for a declared year, is in nobody's pool.
    program.file("other", _usd("aside", "1"))
    program.file("root", _usd("out", "asked"), imports=("other",))
    beside = {"report_unread": [f"{MANUAL}/other"]} if read_too else {}
    program.map(pool=[f"{MANUAL}/root"], **beside)
    assembly = program.assemble()
    assert assembly.report["imports_outside_pool"] == [f"{MANUAL}/other"]
    refused = [one.slot for one in assembly.refusals if one.op == "form"]
    assert refused == [f"{MANUAL}/other"]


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
    assert [f"{one.slot}: {one.reason}" for one in refused] == [*forms]


@pytest.mark.parametrize(
    ("line", "merged", "sign"),
    [
        ("format: rulespec/v1", "format: rulespec/v1\n<<: {inputs: []}", MERGE),
        ("  entity: Household", "  <<: {entity: Household}", MERGE),
        ("    formula: asked", "    <<: {formula: asked}", MERGE),
        ("    formula: asked", "    ? !!merge other\n    : {formula: asked}", TAG),
    ],
)
def test_a_merge_key_is_refused_wherever_it_stands(
    program: Program, monkeypatch, line: str, merged: str, sign: str
) -> None:
    path = program.file("root", _usd("out", "asked"))
    text = path.read_text()
    assert text.count(f"{line}\n") == 1
    path.write_text(text.replace(line, merged))
    # PyYAML reads the same rule as before.
    assert yaml.safe_load(path.read_bytes())["rules"] == yaml.safe_load(text)["rules"]
    _only_these(program, monkeypatch, f"{ROOT}: {sign}: {NOT_FOLLOWED}")


def test_an_import_that_isnt_there_is_refused_before_a_tool_starts(
    program: Program, monkeypatch
) -> None:
    program.file("root", _usd("out", "asked"), imports=("gone",))
    why = (
        "a file imports it, and it isn't in the request's pool, so no program loads it"
    )
    _only_these(program, monkeypatch, f"{MANUAL}/gone: {why}")


@pytest.mark.parametrize(
    "change",
    [
        lambda text: f"{text}<<: {{inputs: []}}\n",
        lambda text: text.replace("  kind: derived\n", ""),
        lambda text: f"{text}rules: []\n",
        lambda text: text.replace("- name: pay\n", "- name: pay\n  name: other\n"),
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
    text = two.read_text()
    assert change(text) != text
    two.write_text(change(text))
    [reason] = program.reasons()
    assert reason.startswith(
        f"open pay: read by {ROOT}#out, and nothing answers it: {MANUAL}/one and "
        f"{MANUAL}/two may work it out, and nobody can tell, because {MANUAL}/two has "
    )


def test_a_name_that_isnt_text_still_counts(program: Program) -> None:
    """For the engine, both files have a rule ``on``."""

    page = "us-xx/manual/one-page"
    program.file("one", _usd("on", "5"), page=page)
    two = program.file("two", _usd("on", "9"), page=page)
    program.file("root", _usd("out", "on + 1"), page=page)
    two.write_text(two.read_text().replace("name: 'on'", "name: on"))
    [reason] = program.reasons()
    assert reason.startswith(f"open on: read by {ROOT}#out, and nothing answers it: ")
    assert f"nobody can tell, because {MANUAL}/two has a name that isn't text" in reason


@pytest.mark.parametrize("day", ["2026-02-30", "!!timestamp +2027-01-01"])
def test_an_odd_day_in_a_file_that_no_answer_needs_stops_nothing(
    program: Program, day: str
) -> None:
    aside = program.file("aside", _usd("aside", "asked"))
    aside.write_text(aside.read_text().replace("'2026-01-01'", day))
    assert f"effective_from: {day}\n" in aside.read_text()
    program.file("root", _usd("out", "asked"))
    assert program.reasons() == []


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
    twice = "scope pay: defined by more than one scoped module: "
    assert [one for one in program.reasons() if one.startswith(twice)]
    one.write_text(f"{one.read_text()}<<: {{inputs: []}}\n")
    [reason] = [one for one in program.reasons() if one.startswith("open")]
    assert reason.startswith(
        f"open pay: read by {ROOT}#out, and not only us-xx:regulations/far#pay answers "
        f"it: {MANUAL}/one may work it out, and nobody can tell, because {MANUAL}/one has "
    )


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


LAW = f"{MANUAL}/law#allowance"


def _sets(value: str, target: str = LAW, name: str = "says") -> dict:
    basis = {"delegation": f"{MANUAL}/law#gives"}
    return {**_says("sets", target, value=value, basis=basis), "name": name}


def _state(program: Program, *rules: dict) -> None:
    """A law that says 0, and the State's page that sets its amount."""

    program.file("law", _usd("allowance", "0"), _usd("out", "allowance + 1"))
    program.file("page", *rules, imports=("law",))
    program.map(roots=("law", "page"))


def test_what_a_page_sets_is_read_in_the_place_of_the_law(program: Program) -> None:
    _state(program, _sets(f"{MANUAL}/page#amount"), _usd("amount", "asked * 2"))
    assert program.check() == []
    assert program.slot("asked")["read_by"] == ["amount"]
    [note] = program.assemble().report["notes"]
    assert note.startswith(f"{LAW} is set by the page's amount, whose own days")
    # Before it, the law's own 0 asked for nothing.
    _state(program, _usd("amount", "asked * 2"))
    assert program.assemble().report["unfilled_slots"] == []


def test_the_pages_rule_counts_the_list_of_its_own_file(program: Program) -> None:
    pay = _usd("amount", "sum(member_of_home.counted_pay)")
    _state(program, RELATION, _sets(f"{MANUAL}/page#amount"), pay)
    law = _usd("allowance", "0"), _usd("out", "allowance + len(member_of_home)")
    program.file("law", RELATION, *law)
    assert program.reasons() == []


def test_a_rule_about_a_thing_behind_a_set_is_refused(program: Program) -> None:
    late = _usd("late", "3", entity="Payment")
    _state(program, _sets(f"{MANUAL}/page#other"), _usd("other", "late"), late)
    assert any("Payment" in why and "late" in why for why in program.reasons())


@pytest.mark.parametrize(
    ("first", "last", "day"),
    [("2026-03-01", None, "2026-01-01"), ("2026-01-01", "2026-06-30", "2026-07-01")],
)
def test_a_gap_in_the_pages_days_is_refused_with_the_day(
    program: Program,
    first: str,
    last: str | None,
    day: str,
) -> None:
    amount = _since(_usd("amount", "5"), first, last)
    _state(program, _sets(f"{MANUAL}/page#amount"), amount)
    refused = f"set {LAW}: the page's amount has no amount on {day}"
    assert refused in program.reasons()


def test_an_older_amount_of_the_page_never_comes_back(program: Program) -> None:
    amount = _usd("amount", "5")
    first, second, third = (dict(*amount["versions"]) for _ in range(3))
    first |= {"effective_from": "2020-01-01", "formula": "3"}
    second |= {"effective_from": "2024-01-01", "formula": "4"}
    third |= {"effective_from": "2026-01-01"}
    amount["versions"] = [first, second, third]
    _state(program, _sets(f"{MANUAL}/page#amount"), amount)
    assert program.reasons() == []
    # From July on, the engine would take the amount of 2024 again.
    third["effective_to"] = "2026-06-30"
    _state(program, _sets(f"{MANUAL}/page#amount"), amount)
    refused = f"set {LAW}: the page's amount has no amount on 2026-07-01"
    assert refused in program.reasons()


@pytest.mark.parametrize(
    ("rules", "why"),
    [
        (
            [_sets(f"{MANUAL}/page#a"), _sets(f"{MANUAL}/page#a", name="again")],
            f"{MANUAL}/page#again and {MANUAL}/page#says set it",
        ),
        ([_sets(f"{MANUAL}/page#gone")], "the second one has to stand in the file"),
        ([_sets("a")], "the second one has to stand in the file"),
        ([_sets(f"{MANUAL}/law#out")], "the second one has to stand in the file"),
        ([_sets(f"{MANUAL}/page#a", f"{MANUAL}/no#rule")], "has to load the first one"),
        ([_sets(f"{MANUAL}/page#a", "allowance")], "has to load the first one"),
        (
            [
                _sets(f"{MANUAL}/page#a"),
                _sets(f"{MANUAL}/page#b", f"{MANUAL}/page#a", "b_"),
            ],
            "which is set itself",
        ),
        ([_sets(f"{MANUAL}/page#a", f"{MANUAL}/page#a")], "which is set itself"),
        ([_sets(f"{MANUAL}/page#person")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#year")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#count")], "another kind of value"),
    ],
)
def test_no_other_set_is_carried_out(
    program: Program,
    rules: list[dict],
    why: str,
) -> None:
    amounts = [
        _usd("a", "5"),
        _usd("b", "6"),
        _usd("person", "5", entity="Person"),
        _usd("year", "5", period="Year"),
        _rule("count", "Household", "Integer", "5"),
    ]
    _state(program, *rules, *amounts)
    refused = [reason for reason in program.reasons() if reason.startswith("set ")]
    assert len(refused) == 1 and why in refused[0]
