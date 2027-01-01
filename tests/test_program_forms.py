"""A program loads only files whose forms the assembler follows, each by a closed list."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build
from axiom_encode import program_forms as forms
from axiom_encode.harness import engine_read_keys
from axiom_encode.program_compiled import CompileError
from tests.program_stand_in import TOOLS, without_the_tools  # noqa: F401
from tests.test_program_assemble import _rule, write_facts
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    MANUAL,
    RELATION,
    Program,
    _since,
    _usd,
    _yes,
)

ROOT = f"{MANUAL}/root"
INDEX = "an index without a table"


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
    path = program.file("root", _usd("out", "asked"))
    path.write_text(f"{path.read_text()}note: 2026-02-30\n")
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

    # A key without an effect may stand in a rule of each kind.
    assert {rule["kind"] for rule in FILE} == {*forms.RULES}
    more = {"description": "What it is.", "visibility": "public"}
    assert {*more} == forms.WITHOUT_EFFECT
    program.file("root", *(rule | more for rule in FILE))
    assert program.reasons() == []


#: The keys that the engine reads in a rule of any kind and that no rule may have here.
REFUSED = frozenset(
    "arity default derived_relation effective_from effective_to formula from label "
    "rounding source_url sources status to".split()
)
#: Those that one kind has and another may not. With an entity, the engine takes a
#: parameter for a rule about that one.
REFUSED_FOR = {
    "parameter": {"entity", "data_relation", "source_relation", "verification"},
    "derived": {"indexed_by", "data_relation", "source_relation", "verification"},
}


def test_each_key_of_the_engine_is_followed_or_without_effect_or_refused(
    program: Program,
) -> None:
    read = engine_read_keys.engine_read_keys()
    followed = frozenset().union(*forms.RULES.values())
    assert not followed & forms.WITHOUT_EFFECT
    known = read["rule"] | engine_read_keys.ENCODER_RULE_KEYS
    # A new key of the engine belongs on one of the two lists, or here.
    assert known - followed - forms.WITHOUT_EFFECT == REFUSED | {"proof"}
    assert read["version"] - forms.VERSION == {"from", "to"}
    for kind, more in REFUSED_FOR.items():
        assert (read["rule"] & followed) - forms.RULES[kind] == more
        rule = _usd("odd", "1") if kind == "derived" else _table()
        for key in sorted(REFUSED | {"proof"} | more):
            value = {} if key == "data_relation" else "Household"
            program.file("root", _usd("out", "asked"), {**rule, key: value})
            refused = f"form {MANUAL}/root#{rule['name']}: the key {key}"
            assert any(why.startswith(refused) for why in program.reasons()), key


SAME = _says("restates", f"{MANUAL}/other#cap", value=f"{MANUAL}/root#cap")


def test_a_page_may_say_which_of_its_parameters_says_the_same(program: Program) -> None:
    program.file("root", _usd("out", "asked"), _table(), SAME)
    assert program.reasons() == []


def test_an_address_with_the_ending_of_its_file_is_the_same(program: Program) -> None:
    value = f" {MANUAL}/root.yaml#cap"
    said = _says("restates", f"{MANUAL}/other#cap", value=value)
    program.file("root", _usd("out", "asked"), _table(), said)
    assert program.reasons() == []


@pytest.mark.parametrize(
    "value",
    [
        f"{MANUAL}/other#cap",
        f"{MANUAL}/other.yaml#cap",
        f"{MANUAL}/root#gone",
        f"{MANUAL}/root.yaml#gone",
        f"{MANUAL}/root#out",
        "cap",
        5,
        [],
    ],
)
def test_such_a_value_names_a_parameter_of_its_own_file(
    program: Program, value: object
) -> None:
    program.file("other", _table())
    said = _says("restates", f"{MANUAL}/other#cap", value=value)
    program.file("root", _usd("out", "asked"), _table(), said)
    form = "a source_relation.value that names no parameter of this file; write the "
    form += "address of one, or leave the key out"
    refused = f"form {MANUAL}/root#says: {form}"
    assert any(why.startswith(refused) for why in program.reasons())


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
        ({**_usd("odd", "1"), "name": "a/b"}, "a name that isn't one word"),
        ({**_usd("odd", "1"), "kind": "amount"}, "the kind amount"),
        ({"name": "odd", "dtype": "Money"}, "the kind None"),
        ({**_usd("odd", "1"), "formula": "2"}, "the key formula"),
        (
            {**_usd("odd", "1"), "effective_from": "2027-01-01"},
            "the key effective_from",
        ),
        ({**RELATION, "versions": []}, "the key versions"),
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
        ({**_usd("odd", "1"), "versions": []}, "no version"),
        ({"name": "odd", "kind": "parameter"}, "no version"),
        ({"name": "odd", "kind": "data_relation"}, "no data_relation"),
        ({"name": "odd", "kind": "source_relation"}, "no source_relation"),
        ({**_table(), "versions": _usd("odd", "1")["versions"]}, INDEX),
        (_says("cites"), "a source_relation of the type cites"),
        (_says("delegates", value="x"), "the key source_relation.value"),
        (_says("restates", basis={}), "the key source_relation.basis"),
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
            for day in (20260101, "+2026-01-01", "2026-1-1", "2026-02-30", "")
        ),
        (_version(to="2026-12-31"), "the key versions.to"),
        (_version(formula=["1"]), "a formula that is neither text nor a number"),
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


PAGE = """format: rulespec/v1
module: {source_verification: {corpus_citation_path: us-xx/manual/other}}
rules:
- {name: pay, kind: derived, entity: Household, dtype: Money, period: Month,
   unit: USD, versions: [{effective_from: '2026-01-01', formula: 5}]}
- {name: rates, kind: parameter, dtype: Money, unit: USD, indexed_by: size,
   metadata: {proof: {here: 1}},
   versions: [{effective_from: '2026-01-01', values: {1: 5, 2: -7.25}}]}
"""


@pytest.mark.parametrize(
    ("written", "instead", "sign"),
    [
        # PyYAML puts what a merge key names in its place, and the engine doesn't.
        ("rules:", "<<: {inputs: []}\nrules:", "<< without quotes in line 3"),
        ("entity: Household", "<<: {entity: Household}", "<< without quotes in line 4"),
        ("formula: 5", "? !!merge other\n   : {formula: 5}", "the tag tag:yaml.org,2"),
        ("name: pay", "name: !!str pay", "the tag tag:yaml.org,2002:str in line 4"),
        ("name: pay", "name: on", "on without quotes in line 4"),
        # A report would say True or None here, and not what the file says.
        ("name: pay", "name: true", "a rule name that isn't text"),
        ("name: pay", "name: ", "a rule name that isn't text"),
        (
            "us-xx/manual/other",
            "123",
            "corpus_citation_path is 123 for PyYAML, and no ",
        ),
        (
            "{here: 1}",
            "{2026-01-01: 1}",
            "a key that is a day without quotes, in the table in line 7",
        ),
        ("name: pay", "name: pay, name: other", "a key that is there twice, in the "),
        ("{here: 1}", "{here: 1, 1: a, true: b}", "a key that is there twice, in the "),
        # PyYAML reads 8 here, and the engine 10.
        ("-7.25", "010", "010 without quotes in line 8"),
        ("2: -7.25", "02: -7.25", "02 without quotes in line 8"),
        # Text for PyYAML, and for the engine a number, which it rounds.
        (
            "formula: 5",
            "formula: 9007199254740993e0",
            "9007199254740993e0 without quot",
        ),
        ("formula: 5", "formula: 9007199254740993", "9007199254740993 without quotes "),
        *(
            (old, f"{old.partition(' ')[0]} {word}", f"{word} without quotes in line ")
            for old in ("formula: 5", "2: -7.25")
            for word in ("yes", "True", "1_000", "+5", "-.5", "0x1F", "0o17", "08")
            + (
                "1:30",
                ".inf",
                "-.INF",
                ".nan",
                "5e3",
                "null",
                "=",
                "2026-01-01T00:00:00Z",
            )
        ),
        ("{proof: {here: 1}}", "&all {proof: [*all]}", "the alias *all in line 7"),
        ("{here: 1}", "{here: &all {one: {two: *all}}}", "the alias *all in line 7"),
    ],
)
def test_a_file_that_two_readers_may_take_in_two_ways_is_not_read(
    program: Program, capsys, written: str, instead: str, sign: str
) -> None:
    """It stops each program in whose pool it lies, also if none loads it."""

    program.file("root", _usd("out", "asked"))
    path = program.file("other", _usd("aside", "1"))
    path.write_text(PAGE)
    program.map()
    assert program.reasons() == []
    assert written in PAGE
    path.write_text(PAGE.replace(written, instead, 1))
    options = ["--root", str(program.root), "--slot-map", str(program.slots)]
    assert pa.run_programs(["assemble", *TOOLS, *options, "--dry-run"]) == 2
    said = capsys.readouterr().err
    assert f"other.yaml: {sign}" in said
    # Outside the pool it stops nothing.
    program.map(pool=[f"{MANUAL}/root"])
    assert program.reasons() == []


@pytest.mark.parametrize(
    ("written", "instead"),
    [
        ("{here: 1}", "{'<<': 1, 'yes': 010a, 1: a, '1': b, on it: 5 to 6, no: ~}"),
        (
            "{here: 1}",
            "{one: &it {a: [1.50, -0]}, two: *it, three: *it, four: ~, five: }",
        ),
        ("formula: 5", "formula: -5 + 1e3x"),
        ("formula: 5", "formula: 0.0506"),
        ("formula: 5", "formula: -0.5"),
        ("formula: 5", "formula: 5."),
        ("-7.25", "123456789.012345"),
        ("-7.25", "7."),
        ("-7.25", ".5"),
        ("{here: 1}", "{here: &one 1, there: *one}"),
        ("unit: USD, versions", "unit: &it USD, source: *it, versions"),
        ("-7.25", "'010'"),
    ],
)
def test_what_both_readers_take_alike_is_read(written: str, instead: str) -> None:
    assert written in PAGE
    text = PAGE.replace(written, instead, 1).replace("no: ~", "'no': ~")
    assert forms.load_law_file(text.encode()) == (yaml.safe_load(text), ())


@pytest.mark.parametrize(
    ("written", "instead", "message"),
    [
        ("name: pay", "name: 5", "a rule name that isn't text"),
        ("name: pay", "name: false", "a rule name that isn't text"),
        (
            "{proof: {here: 1}}",
            "{proof: {first: 1, first: 2}}",
            "a key that is there twice, in the table in line 7",
        ),
        ("unit: USD,", "source: !!str 'a note',", f"the tag {forms._TEXT} in line 5"),
        (
            "{proof: {here: 1}}",
            "{first: &d 2026-05-20, proof:\n     {second: 1,\n     *d : 2}}",
            "a key that is a day without quotes, in the table in line 8",
        ),
        (
            "us-xx/manual/other",
            "123",
            "corpus_citation_path is 123 for PyYAML, and no text; write it in quotes",
        ),
        (
            "us-xx/manual/other",
            "~",
            "corpus_citation_path is None for PyYAML, and no text",
        ),
    ],
)
def test_a_file_is_not_read_with_these_words(
    written: str, instead: str, message: str
) -> None:
    assert written in PAGE
    with pytest.raises(forms.NotRead) as error:
        forms.load_law_file(PAGE.replace(written, instead, 1).encode())
    assert str(error.value) == message


@pytest.mark.parametrize(
    ("written", "instead", "form"),
    [
        (
            "effective_from: '2026-01-01', formula",
            "effective_from: ~, effective_to: '2026-12-31', formula",
            "a value of effective_from that isn't a day in quotes",
        ),
        (
            "effective_from: '2026-01-01', formula",
            "effective_from: 2026-01-01, formula",
            "a value of effective_from that isn't a day in quotes",
        ),
        *(
            (
                "formula: 5",
                f"effective_to: {nothing}, formula: 5",
                "a value of effective_to that isn't a day in quotes; without a last day, "
                "leave out effective_to",
            )
            for nothing in ("~", "", "''")
        ),
        (
            "formula: 5",
            "formula: 0.00001",
            "a formula that is 1e-05 for Python; write the decimal number in quotes, as "
            "it stands in the file",
        ),
        *(
            (
                "dtype: Money",
                f"dtype: {word}",
                "a value of dtype that isn't text; write it in quotes",
            )
            for word in ("true", "5", "0.5")
        ),
        ("dtype: Money", "dtype: [Money]", "a value of dtype that isn't text"),
        (
            "dtype: Money",
            "dtype: Money, description: 5",
            "a value of description that isn't text; write it in quotes",
        ),
        (
            "dtype: Money",
            "dtype: Money, visibility: false",
            "a value of visibility that isn't text; write it in quotes",
        ),
        (
            "dtype: Money",
            "dtype: Money, description: ",
            "a value of description that isn't text",
        ),
        ("entity: Household", "entity: 5", "a value of entity that isn't text"),
    ],
)
def test_a_form_is_refused_with_these_words(
    written: str, instead: str, form: str
) -> None:
    assert written in PAGE
    text = PAGE.replace(written, instead, 1)
    assert forms.load_law_file(text.encode())[1] == (("pay", form),)


@pytest.mark.parametrize(
    ("written", "instead"),
    [
        ("us-xx/manual/other", "'123'"),
        ("formula: 5", "formula: '0.00001'"),
        ("dtype: Money", "dtype: '5'"),
    ],
)
def test_the_advice_is_enough(written: str, instead: str) -> None:
    text = PAGE.replace(written, instead, 1)
    assert text != PAGE
    assert forms.load_law_file(text.encode())[1] == ()


def test_a_version_on_one_line_stays_without_its_last_day() -> None:
    old = "{effective_from: '2025-01-01', effective_to: '2025-12-31', formula: 4},\n   "
    empty = "effective_to: '', formula: 5"
    text = PAGE.replace("[{", f"[{old}{{", 1).replace("formula: 5", empty, 1)
    assert "leave out effective_to" in forms.load_law_file(text.encode())[1][0][1]
    data, others = forms.load_law_file(text.replace("effective_to: '', ", "").encode())
    assert others == ()
    assert [one["formula"] for one in data["rules"][0]["versions"]] == [4, 5]


def test_without_the_reader_of_the_engine_no_file_is_read(
    program: Program, monkeypatch
) -> None:
    """The locked PyYAML has it."""

    assert yaml.__with_libyaml__
    program.file("root", _usd("out", "asked"))
    program.map()
    monkeypatch.setattr(forms, "_LIBYAML", None)
    with pytest.raises(
        pa.AssembleError, match="root.yaml: this PyYAML is built without"
    ):
        program.assemble()


_VERSIONS = "rules: [{name: odd, kind: derived, versions: "
ODD = (
    _VERSIONS + "[{effective_from: '2026-02-30', formula: '3'}]}]",
    _VERSIONS + "[]}]",
    _VERSIONS + "[{formula: {a: 1}}]}]",
    "rules: [{name: odd, kind: source_relation, source_relation: {type: cites}}]",
    "rules: [{name: odd, kind: parameter, indexed_by: size, versions: [5]}]",
    "rules: [{name: odd, kind: parameter, indexed_by: size, versions: [~]}]",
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


@pytest.mark.parametrize(
    "rules", [["a rule"], [{"name": "a", "kind": "derived", "versions": 1}]]
)
def test_a_file_of_another_shape_is_no_crash(rules: list) -> None:
    assert len(forms.load_law_file(yaml.safe_dump({"rules": rules}).encode())[1]) == 1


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
        lambda text: f"{text}extends: other\n",
        lambda text: text.replace("  kind: derived\n", ""),
        lambda text: text.replace("  kind: derived\n", "  kind: parameter\n"),
        lambda text: text[: text.index("  versions:")] + "  versions: []\n",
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
    one.write_text(f"{one.read_text()}extends: other\n")
    [reason] = [one for one in program.reasons() if one.startswith("open")]
    assert reason.startswith(
        f"open pay: read by {ROOT}#out, and not only us-xx:regulations/far#pay answers "
        f"it: {MANUAL}/one may work it out, and nobody can tell, because {MANUAL}/one has "
    )


def test_a_file_beneath_a_root_is_in_the_pool_too(program: Program) -> None:
    page = "us-xx/manual/one-page"
    program.file("one", _usd("pay", "5"), page=page)
    program.file("root", _usd("out", "pay"), page=page)
    program.map(pool=[f"{MANUAL}/one"])
    assert program.reasons() == []
    program.file("root/below", _usd("pay", "9"), page=page)
    [reason] = program.reasons()
    assert f"{MANUAL}/one and {MANUAL}/root/below both work it out" in reason


def test_a_file_outside_the_pool_stops_nothing(program: Program) -> None:
    """Also if it has the name of a fact that is asked."""

    program.file("root", _usd("out", "asked"))
    path = program.file("aside", _usd("asked", "1"))
    left = {"slot": "asked", "unit": f"{MANUAL}/aside", "note": "on purpose"}
    program.map(pool=[f"{MANUAL}/root"], unfilled=[left])
    for text in (*ODD, PAGE.replace("name: pay", "name: on")):
        path.write_text(text.replace("name: odd", "name: asked"))
        assert program.reasons() == []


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


def _sets(
    value: str, target: str = LAW, name: str = "says", record: str = "law#gives"
) -> dict:
    basis = {"delegation": f"{MANUAL}/{record}"}
    return {**_says("sets", target, value=value, basis=basis), "name": name}


GIVES = _says("delegates", LAW) | {"name": "gives"}


def _omitted(place: str = LAW, page: str = "page") -> str:
    return (
        f"set {place}: {MANUAL}/{page} sets it, and the program doesn't load that page: "
        "load it"
    )


#: How a request names a page that it leaves out.
LEFT_OUT = (
    "under unfilled, with this rule as the slot, the page as the unit and the reason as "
    "the note"
)


def _too(place: str = LAW, page: str = "page") -> str:
    return (
        f"set {place}: {MANUAL}/{page} sets it too, and the program loads another page "
        f"for it: name it {LEFT_OUT}, if that other page is the right one"
    )


def _state(program: Program, *rules: dict) -> None:
    """A law that says 0, and the State's page that sets its amount."""

    law = _usd("allowance", "0"), _usd("out", "allowance + 1")
    program.file("law", GIVES, *law)
    program.file("page", *rules, imports=("law",))
    program.map(roots=("law", "page"))


def test_a_delegation_discovered_through_the_replaced_formula_stays_in_scope(
    program: Program, monkeypatch
) -> None:
    program.file("law", _usd("allowance", "helper"), _usd("out", "allowance + 1"))
    program.file("authority", GIVES, _usd("helper", "3"), page="us-xx/manual/law")
    said = _sets(f"{MANUAL}/page#amount", record="authority#gives")
    program.file("page", said, _usd("amount", "5"), imports=("law",))
    program.map(roots=("law", "page"))

    slots = pa.load_slot_map(program.slots)
    modules, *rest = pa._load_inputs(program.root, slots)
    result = pa.assemble(slots, modules, *rest)
    assert result.refusals == []
    authority = f"{MANUAL}/authority"
    assert authority in pa.program_scope_targets(slots.program, result.spec)
    assert authority in pa.input_modules(result, modules)
    monkeypatch.setattr(pa, "tool_pin_issue", lambda root: None)
    evidence = pa.SigningEvidence(
        signed={
            (m.path, m.sha256): ["test"] for t, m in modules.items() if t != authority
        }
    )
    [failure] = pa.input_failures(modules, result, program.root, evidence)
    assert authority in failure and "is not signed" in failure


def test_an_unread_delegation_file_is_not_a_missing_record(program: Program) -> None:
    program.file("law", _usd("allowance", "0"), _usd("out", "allowance + 1"))
    authority = f"{MANUAL}/authority"
    said = _sets(f"{MANUAL}/page#amount", record="authority#gives")
    program.file("page", said, _usd("amount", "5"), imports=("law", "authority"))
    roots = ("law", "page")
    start = f"set {LAW}: {MANUAL}/page#says sets it, and rests on "
    start += f"{authority}#gives, and "
    program.map(roots=roots)
    assert program.reasons()[0] == f"{start}{authority} wasn't read"

    program.file("authority", GIVES)
    for beside in ([], [authority]):
        program.map(roots=roots, pool=[], report_unread=beside)
        delegation, imported = program.reasons()
        assert delegation == f"{start}{authority} isn't in the request's pool"
        assert imported.startswith(f"form {authority}: a file imports it")
    program.map(roots=roots)
    assert program.reasons() == []


@pytest.mark.parametrize(
    ("read", "extra", "op"),
    [
        ("unknown", [], "open"),
        ("late", [_since(_usd("late", "2"), "2027-01-01")], "rule"),
        ("pay", [_usd("pay", "3", entity="Person")], "name"),
    ],
)
def test_an_omitted_page_makes_no_prediction_about_its_reads(
    program: Program, read: str, extra: list[dict], op: str
) -> None:
    _state(program, _sets(f"{MANUAL}/page#amount"), _usd("amount", read), *extra)
    program.map(roots=("law",))
    assert program.reasons() == [_omitted()]
    program.map(roots=("law", "page"))
    assert any(why.startswith(f"{op} {read}: ") for why in program.reasons())


def test_the_order_of_unsupported_keys_and_rules_changes_no_refusal(
    program: Program,
) -> None:
    out = _usd("out", "9")
    keys = {"label": "Amount", "default": "0"}
    extra = _usd("extra", "5") | {"status": "final"}
    program.file("root", out | keys, extra)
    first = program.reasons()
    program.file("root", extra, out | dict(reversed(keys.items())))
    assert len(first) == 3
    assert program.reasons() == first


def test_a_page_setting_two_rules_is_named_for_both(program: Program) -> None:
    other = f"{MANUAL}/law#other"
    gives = _says("delegates", other) | {"name": "gives_other"}
    law = [GIVES, gives, _usd("allowance", "0"), _usd("other", "0")]
    law.append(_usd("out", "allowance + other"))
    a = [
        _sets(f"{MANUAL}/a#five"),
        _usd("five", "5"),
        _sets(f"{MANUAL}/a#six", other, "second", "law#gives_other"),
        _usd("six", "6"),
    ]
    b = [
        _sets(f"{MANUAL}/b#seven", other, "third", "law#gives_other"),
        _usd("seven", "7"),
    ]
    both = (
        f"set {other}: {MANUAL}/a and {MANUAL}/b set it, and the program loads none of "
        f"them: load one, and name each other one {LEFT_OUT}"
    )
    files = [("law", law), ("a", a), ("b", b)]
    for order in (1, -1):
        for name, rules in files[::order]:
            ordered = (dict(list(rule.items())[::order]) for rule in rules[::order])
            program.file(name, *ordered)
        pool = [f"{MANUAL}/a", f"{MANUAL}/b"][::order]
        program.map(roots=("law",), pool=pool)
        slots = pa.load_slot_map(program.slots)
        modules, *rest = pa._load_inputs(program.root, slots)
        ordered_modules = dict(list(modules.items())[::order])
        result = pa.assemble(slots, ordered_modules, *rest)
        assert [f"{r.op} {r.slot}: {r.reason}" for r in result.refusals] == [
            _omitted(LAW, "a"),
            both,
        ]
        program.map(roots=("law", "a")[::order], pool=pool)
        assert program.reasons() == [_too(other, "b")]
        program.map(roots=("law", "b")[::order], pool=pool)
        assert program.reasons() == [_omitted(LAW, "a"), _too(other, "a")]
        program.map(roots=("law", "a", "b")[::order], pool=pool)
        assert program.reasons() == [
            f"set {other}: {MANUAL}/a#second and {MANUAL}/b#third set it, and only one "
            f"can: load one of these pages, and name each other one {LEFT_OUT}. If the "
            "program needs more than one of them, no request can do it: each other one "
            "has to be encoded again without its record for this rule"
        ]


def test_an_unread_parameter_needs_no_page(program: Program) -> None:
    place = f"{MANUAL}/law#cap"
    gives = _says("delegates", place) | {"name": "gives"}
    cap = _rule("cap", None, "Money", "5", kind="parameter")
    program.file("law", gives, cap, _usd("out", "9"))
    amount = _rule("amount", None, "Money", "6", kind="parameter")
    program.file("page", _sets(f"{MANUAL}/page#amount", place), amount)
    program.map(roots=("law",))
    assert program.reasons() == []


@pytest.mark.parametrize("first", ["2026-01-01", "2027-01-01"])
def test_a_read_outside_the_request_needs_no_page(program: Program, first: str) -> None:
    out = _usd("out", "9")
    out["versions"] += [
        {
            "effective_from": "2025-01-01",
            "effective_to": "2025-12-31",
            "formula": "allowance",
        },
        {"effective_from": "2027-01-01", "formula": "allowance"},
    ]
    program.file("law", GIVES, _usd("allowance", "0"), out)
    amount = _since(_usd("amount", "5"), first)
    program.file("page", _sets(f"{MANUAL}/page#amount"), amount)
    program.map(roots=("law",))
    assert program.reasons() == []


@pytest.mark.parametrize(
    ("start", "end", "counts"),
    [
        ("2025-01-01", "2025-12-31", False),
        ("2027-01-01", None, False),
        ("2026-01-01", "2026-06-29", False),
        ("2026-07-01", None, False),
        ("2026-06-30", "2026-06-30", True),
    ],
)
def test_the_read_and_the_page_have_to_share_a_day(
    program: Program, start: str, end: str | None, counts: bool
) -> None:
    # An older formula comes back for one day when a later version ends.
    middle = _since(_usd("middle", "allowance"), "2025-01-01")
    middle["versions"] += [
        {"effective_from": "2026-01-01", "effective_to": "2026-06-29", "formula": "0"},
        {"effective_from": "2026-07-01", "formula": "0"},
    ]
    program.file("law", GIVES, _usd("allowance", "0"), middle, _usd("out", "middle"))
    amount = _since(_usd("amount", "5"), start, end)
    program.file("page", _sets(f"{MANUAL}/page#amount"), amount)
    program.map(roots=("law",))
    assert program.reasons() == ([_omitted()] if counts else [])


def test_what_a_page_sets_is_read_in_the_place_of_the_law(program: Program) -> None:
    _state(program, _sets(f"{MANUAL}/page#amount"), _usd("amount", "asked * 2"))
    assert program.check() == []
    assert program.slot("asked")["read_by"] == ["amount"]
    [note] = program.assemble().report["notes"]
    assert note.startswith(f"{LAW} is set by {MANUAL}/page#amount, whose own days")
    # Before it, the law's own 0 asked for nothing.
    _state(program, _usd("amount", "asked * 2"))
    assert program.assemble().report["unfilled_slots"] == []


@pytest.mark.parametrize(
    "second",
    [
        _says("restates", f"{MANUAL}/law#out"),
        _sets(f"{MANUAL}/page#other", f"{MANUAL}/page#amount"),
        RELATION | {"name": "says"},
    ],
)
def test_no_second_entry_of_the_name_hides_what_a_page_sets(
    program: Program, second: dict
) -> None:
    amount = _since(_usd("amount", "asked"), "2026-06-01")
    entries = [_sets(f"{MANUAL}/page#amount"), second, amount, _usd("other", "6")]
    for one, other in ((0, 1), (1, 0)):
        _state(program, entries[one], entries[other], *entries[2:])
        why = f"form {MANUAL}/page#says: a name that two entries of the file have"
        assert any(reason.startswith(why) for reason in program.reasons())


def test_the_pages_rule_counts_the_list_of_its_own_file(program: Program) -> None:
    pay = _usd("amount", "sum(member_of_home.counted_pay)")
    _state(program, RELATION, _sets(f"{MANUAL}/page#amount"), pay)
    law = _usd("allowance", "0"), _usd("out", "allowance + len(member_of_home)")
    program.file("law", RELATION, GIVES, *law)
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
    refused = f"set {LAW}: {MANUAL}/page#amount sets it and has no amount on {day}"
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
    refused = f"set {LAW}: {MANUAL}/page#amount sets it and has no amount on 2026-07-01"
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
                _sets(f"{MANUAL}/page#b", f"{MANUAL}/page#a", "b_", "other#gives"),
            ],
            "which is set itself",
        ),
        ([_sets(f"{MANUAL}/page#a", f"{MANUAL}/page#a")], "which is set itself"),
        ([_sets(f"{MANUAL}/page#person")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#year")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#count")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#euros")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#share")], "another kind of value"),
        ([_sets(f"{MANUAL}/page#twice")], "two versions of that begin on one day"),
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
        _rule("euros", "Household", "Money", "5", unit="EUR"),
        _rule("share", "Household", "Rate", "5", unit="USD"),
        _usd("twice", "5"),
    ]
    [older] = amounts[-1]["versions"]
    amounts[-1]["versions"].append(older | {"effective_to": "2026-06-30"})
    _state(program, *rules, *amounts)
    program.file("other", _says("delegates", f"{MANUAL}/page#a") | {"name": "gives"})
    program.map(roots=("law", "page", "other"))
    refused = [reason for reason in program.reasons() if reason.startswith("set ")]
    assert len(refused) == 1 and why in refused[0]


ENCODE = (
    "have the page encoded so that its source_relation.basis.delegation is "
    f"{MANUAL}/law#gives, the delegates record of the law for {LAW}"
)


@pytest.mark.parametrize(
    ("record", "law", "why"),
    [
        (None, [], "names no source_relation.basis.delegation"),
        (f"{MANUAL}/law#nothing", [], "law#nothing, which no file that was read has"),
        (f"{MANUAL}/law#out", [], "law#out, which isn't a source_relation of the type"),
        (
            f"{MANUAL}/law#other",
            [_says("restates", LAW) | {"name": "other"}],
            "law#other, which isn't a source_relation of the type delegates",
        ),
        (
            f"{MANUAL}/law#other",
            [_says("delegates", f"{MANUAL}/law#out") | {"name": "other"}],
            f"law#other, which is about {MANUAL}/law#out",
        ),
        (
            f"{MANUAL}/law#other",
            [_says("delegates", f"{MANUAL}/law2#allowance") | {"name": "other"}],
            f"law#other, which is about {MANUAL}/law2#allowance",
        ),
        (f"{MANUAL}/page#own", [], "page#own, which stands on that page itself"),
    ],
)
def test_a_page_sets_only_what_the_law_leaves_to_it(
    program: Program, record: str | None, law: list[dict], why: str
) -> None:
    said = _sets(f"{MANUAL}/page#amount")
    said["source_relation"]["basis"] = {"delegation": record} if record else {}
    own = _says("delegates", LAW) | {"name": "own"}
    _state(program, said, own, _usd("amount", "5"))
    rules = _usd("allowance", "0"), _usd("out", "allowance + 1")
    program.file("law", GIVES, *law, *rules)
    [refused] = program.reasons()
    said_why = refused.removeprefix(f"set {LAW}: {MANUAL}/page#says sets it, and ")
    assert why in said_why and said_why.endswith(f": {ENCODE}")
    # Only loading the page checks its record.
    program.map(roots=("law",))
    assert program.reasons() == [_omitted()]
    # The place is open for that reason, and not because no page sets it.
    rules = _usd("allowance", "amount_of_the_state"), _usd("out", "allowance + 1")
    program.file("law", GIVES, *law, *rules)
    for roots in (("law",), ("law", "page")):
        program.map(roots=roots)
        [refused] = [one for one in program.reasons() if one.startswith("open ")]
        assert refused.endswith(
            f"a page has to set {LAW}, and the refusal of that says what to do"
        )


@pytest.mark.parametrize("basis", ["law#gives", [], {}, {"delegation": []}])
def test_a_basis_of_another_shape_names_no_record(
    program: Program, basis: object
) -> None:
    said = _sets(f"{MANUAL}/page#amount")
    said["source_relation"]["basis"] = basis
    _state(program, said, _usd("amount", "5"))
    refused, *form = program.reasons()
    assert (
        f"sets it, and names no source_relation.basis.delegation: {ENCODE}" in refused
    )
    why = f"form {MANUAL}/page#says: a source_relation.basis that isn't a mapping: "
    assert [one.startswith(why) for one in form] == [True] * (type(basis) is not dict)


def test_a_record_of_the_law_may_write_the_ending_of_a_file(program: Program) -> None:
    said = _sets(f"{MANUAL}/page#amount", record="law.yaml#gives")
    _state(program, said, _usd("amount", "5"))
    gives = _says("delegates", f" {MANUAL}/law.yaml#allowance ") | {"name": "gives"}
    program.file("law", gives, _usd("allowance", "0"), _usd("out", "allowance + 1"))
    assert program.reasons() == []


@pytest.mark.parametrize("key", ["target", "value"])
def test_the_engine_finds_no_rule_under_the_ending_of_a_file(
    program: Program, key: str
) -> None:
    said = _sets(f"{MANUAL}/page#amount")
    body = said["source_relation"]
    body[key] = body[key].replace("#", ".yaml#")
    _state(program, said, _usd("amount", "5"))
    form = f"a source_relation.{key} with the .yaml of its file, under which the engine"
    assert any(
        one.startswith(f"form {MANUAL}/page#says: {form} finds no rule")
        for one in program.reasons()
    )
    # The same address still identifies the omitted page.
    program.map(roots=("law",))
    assert program.reasons() == [_omitted()]


@pytest.mark.parametrize("formula", ["0", "asked"])
def test_no_page_of_the_pool_that_sets_a_rule_on_the_way_is_forgotten(
    program: Program, formula: str
) -> None:
    """Also if the law has an amount of its own, or a listed fact could answer."""

    _state(program, _sets(f"{MANUAL}/page#amount"), _usd("amount", "5"))
    law = _usd("allowance", formula), _usd("out", "allowance + 1")
    program.file("law", GIVES, *law)
    assert program.reasons() == []
    program.map(roots=("law",))
    omitted = _omitted()
    assert program.reasons() == [omitted]
    # The page counts regardless of its imports or another refusal.
    page = _sets(f"{MANUAL}/page#amount"), _usd("amount", "5")
    program.file("page", *page)
    assert program.reasons() == [omitted]
    program.file("law", GIVES, *law, _usd("odd", "0") | {"label": "Odd"})
    [odd] = [one for one in program.reasons() if one != omitted]
    assert odd.startswith(f"form {MANUAL}/law#odd: the key label: ")
    assert omitted in program.reasons()
    # Also if the record stands in a third file, which only the page brings.
    program.file("law", *law)
    program.file("authority", GIVES)
    said = _sets(f"{MANUAL}/page#amount", record="authority#gives")
    program.file("page", said, _usd("amount", "5"), imports=("law", "authority"))
    assert program.reasons() == [omitted]
    program.map(roots=("law", "page"))
    assert program.reasons() == []
    # Or if nothing brings it.
    program.file("page", said, _usd("amount", "5"), imports=("law",))
    rests = f"{MANUAL}/page#says sets it, and rests on {MANUAL}/authority#gives, and "
    rests += f"the program doesn't load {MANUAL}/authority: load it too"
    assert program.reasons() == [f"set {LAW}: {rests}"]
    program.map(roots=("law",))
    assert program.reasons() == [omitted]
    # The pool doesn't say which pages count.
    for beside in ({}, {"report_unread": [f"{MANUAL}/page"]}):
        program.map(roots=("law",), pool=[f"{MANUAL}/law"], **beside)
        assert program.reasons() == [omitted]


def test_a_page_about_another_rule_is_no_reason(program: Program) -> None:
    """Of that name in another file, or of this file and not on the way."""

    law = _usd("allowance", "asked"), _usd("out", "allowance + 1"), _usd("more", "0")
    program.file("law", GIVES, *law)
    program.file("law2", GIVES, _usd("allowance", "0"))
    for place in (f"{MANUAL}/law2#allowance", f"{MANUAL}/law#more"):
        said = _sets(f"{MANUAL}/page#amount", place)
        program.file("page", said, _usd("amount", "5"))
        program.map(roots=("law",))
        assert program.reasons() == []


def test_each_rule_has_its_own_list_of_omitted_pages(program: Program) -> None:
    other = f"{MANUAL}/law#other"
    gives = [GIVES, _says("delegates", other) | {"name": "gives_other"}]
    rules = [_usd("allowance", "asked"), _usd("other", "asked")]
    program.file("law", *gives, *rules, _usd("out", "allowance + other"))
    amounts = [_usd("five", "5"), _usd("six", "6")]
    said = _sets(f"{MANUAL}/five#five", name="sets_five")
    program.file("five", said, amounts[0], imports=("law",))
    said = _sets(f"{MANUAL}/six#six", other, "sets_six", "law#gives_other")
    program.file("six", said, amounts[1], imports=("law",))
    program.map(roots=("law",))
    first, second = _omitted(LAW, "five"), _omitted(other, "six")
    assert program.reasons() == [first, second]
    program.map(roots=("law", "five"))
    assert program.reasons() == [second]
    program.map(roots=("law", "five", "six"))
    assert program.reasons() == []
    # Both pages count, even if one covers only part of the year.
    more = _usd("seven", "7")
    said = _sets(f"{MANUAL}/seven#seven", name="sets_seven")
    program.file("seven", said, more, imports=("law",))
    program.map(roots=("law", "six"))
    both = (
        f"set {LAW}: {MANUAL}/five and {MANUAL}/seven set it, and the program loads none "
        f"of them: load one, and name each other one {LEFT_OUT}"
    )
    assert program.reasons() == [both]
    program.map(roots=("law", "six", "five"))
    assert program.reasons() == [_too(LAW, "seven")]
    late = _since(more, "2026-03-01")
    program.file("seven", said, late, imports=("law",))
    program.map(roots=("law", "six"))
    assert program.reasons() == [both]


@pytest.mark.parametrize(
    ("change", "slot", "why"),
    [
        (
            {"rules": [_since(_usd("amount", "5"), "2026-03-01")]},
            LAW,
            f"{MANUAL}/page#amount sets it and has no amount on 2026-01-01",
        ),
        (
            {"rules": [_usd("amount", "5") | {"label": "Amount"}]},
            f"{MANUAL}/page#amount",
            "the key label: the assembler doesn't follow it",
        ),
        (
            {"rules": [_usd("amount", "5"), _usd("out", "6")]},
            "out",
            "defined by more than one scoped module: ",
        ),
        (
            {"rules": [_usd("amount", "5"), _usd("answer_out", "6")]},
            "answer_out",
            "is a name that the script keeps for its own stops",
        ),
        (
            {"rules": [_usd("amount", "5")], "imports": ("law", "gone")},
            f"{MANUAL}/gone",
            "a file imports it, and it isn't in the request's pool",
        ),
        (
            {"rules": [_usd("amount", "5")], "kind": "composition"},
            f"{MANUAL}/page",
            "is a composition written by hand",
        ),
        (
            {
                "rules": [
                    _usd("amount", "5"),
                    _sets(f"{MANUAL}/page#gone", f"{MANUAL}/law#out", "more"),
                ]
            },
            f"{MANUAL}/law#out",
            f"{MANUAL}/page#more sets it to {MANUAL}/page#gone: the program has to",
        ),
    ],
)
def test_a_page_is_checked_when_loaded(
    program: Program, change: dict, slot: str, why: str
) -> None:
    law = _usd("allowance", "asked"), _usd("out", "allowance + 1")
    program.file("law", GIVES, *law)
    change = {"imports": ("law",), **change}
    rules = change.pop("rules")
    program.file("page", _sets(f"{MANUAL}/page#amount"), *rules, **change)
    program.map(roots=("law",))
    assert _omitted() in program.reasons()
    program.map(roots=("law", "page"))
    assert any(
        one.split(" ", 1)[1].startswith(f"{slot}: {why}") for one in program.reasons()
    )


def test_a_number_of_the_law_that_a_page_sets_is_not_forgotten(
    program: Program,
) -> None:
    cap = _rule("cap", None, "Money", "5", kind="parameter")
    place = f"{MANUAL}/law#cap"
    gives = _says("delegates", place) | {"name": "gives"}
    program.file("law", gives, cap, _usd("out", "cap + 1"))
    said = _sets(f"{MANUAL}/page#amount", place)
    amount = _rule("amount", None, "Money", "6", kind="parameter")
    program.file("page", said, amount, imports=("law",))
    program.map(roots=("law",))
    assert program.reasons() == [_omitted(place)]
    program.map(roots=("law", "page"))
    [refused] = program.reasons()
    assert refused.endswith("another kind of value")


def test_an_open_place_without_a_page_asks_for_one_or_for_a_question(
    program: Program,
) -> None:
    rules = _usd("allowance", "amount_of_the_state"), _usd("out", "allowance + 1")
    program.file("law", GIVES, *rules)
    program.map(roots=("law",))
    [refused] = program.reasons()
    assert refused.startswith("open amount_of_the_state: ")
    assert refused.endswith(
        f"nothing answers it: the law leaves {LAW} to a page that sets it, and no file "
        "of the pool does. A question on the list of facts can answer instead"
    )
    # Of two such rules, one may have a page, also if its record isn't loaded.
    other = f"{MANUAL}/law#other"
    two = rules[0], _usd("other", "amount_of_the_state")
    program.file("law", GIVES, *two, _usd("out", "allowance + other"))
    said = _sets(f"{MANUAL}/page#amount", other, record="authority#more")
    program.file("page", said, _usd("amount", "5"), imports=("law", "authority"))
    program.file("authority", _says("delegates", other) | {"name": "more"})
    page, asks = program.reasons()
    assert page == _omitted(other)
    assert f"the law leaves {LAW} to a page that sets it, and no file of" in asks
    program.file("law", *two, _usd("out", "other"))
    assert program.reasons()[0] == page
    assert program.reasons()[1].endswith(
        f"a page has to set {other}, and the refusal of that says what to do"
    )
    # A rule that isn't left to a page needs the question anyway, and so does this one
    # without the record, also if it's refused for something else.
    for law in (
        [GIVES, rules[0], _usd("out", "allowance + amount_of_the_state")],
        [*rules],
        [rules[0] | {"label": "Allowance"}, rules[1]],
    ):
        program.file("law", *law)
        refused = program.reasons()[-1]
        assert "it is not on the list of facts" in refused


def test_a_yes_or_no_that_three_files_import_is_set_once(program: Program) -> None:
    """The law decides one way into a status and leaves the other one to a page."""

    place = f"{MANUAL}/law#by_the_page"
    gives = _says("delegates", place) | {"name": "gives"}
    status = _yes("status", "(by_law or by_the_page) and not barred")
    program.file("law", gives, _yes("by_the_page", "asked_of_the_page"), status)
    program.file("income", _yes("income_ok", "status or low_pay"), imports=("law",))
    program.file("savings", _yes("savings_ok", "status or saves"), imports=("law",))
    poor = _yes("poor", "status or (income_ok and savings_ok)")
    program.file("root", poor, imports=("law", "income", "savings"))
    said = _sets(f"{MANUAL}/page#by_choice", place)
    program.file("page", said, _yes("by_choice", "chosen"), imports=("law",))
    names = "barred by_law chosen low_pay saves asked_of_the_page".split()
    facts = {name: ("Household", "yes or no") for name in names}
    write_facts(program.root, facts, program.lists())

    program.map(outputs=("poor",), roots=("root", "page"))
    assert program.check() == []
    asked = program.assemble().report["facts"]
    assert set(asked) == {*names} - {"asked_of_the_page"}
    # The list has a question for the place too. It never hides a page that is there.
    program.map(outputs=("poor",))
    assert program.reasons() == [_omitted(place)]
    # Without a page, the question answers.
    program.file("page", _yes("by_choice", "chosen"), imports=("law",))
    assert program.check() == []
    asked = program.assemble().report["facts"]
    assert set(asked) == {*names} - {"chosen"}


def test_a_place_that_the_section_and_its_paragraph_have_is_never_filled_twice(
    program: Program,
) -> None:
    whole, part = f"{MANUAL}/law", f"{MANUAL}/law/a"
    program.file("law", GIVES, _usd("allowance", "0"), _usd("out", "allowance"))
    program.file("law/a", GIVES, _usd("allowance", "0"), _usd("more", "allowance"))
    for page in (whole, part):
        said = _sets(f"{MANUAL}/page#amount", f"{page}#allowance")
        program.file("page", said, _usd("amount", "5"), imports=("law", "law/a"))
        program.map(roots=("page",))
        twice = "scope allowance: defined by more than one scoped module: "
        refused = [one for one in program.reasons() if one.startswith(twice)]
        assert len(refused) == 1 and f"{whole}, {part}" in refused[0]


def test_a_section_and_its_paragraph_are_no_years_of_one_document(
    program: Program,
) -> None:
    program.file("law", _usd("allowance", "1"), _usd("out", "allowance"))
    program.file("law/a", _usd("allowance", "2"))
    program.map(roots=("law", "law/a"))
    reasons = " ".join(program.reasons())
    whole, part = f"{MANUAL}/law", f"{MANUAL}/law/a"
    assert f"A program holds one of them: {part} is a part of {whole}" in reasons
    assert "years of one document" not in reasons
    # Also for a name that no output reads.
    program.file("law", _usd("more", "1"), _usd("out", "1"))
    program.file("law/a", _usd("more", "2"))
    [refused] = program.reasons()
    assert refused.endswith(f"holds one of them: {part} is a part of {whole}")
