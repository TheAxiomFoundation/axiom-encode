"""Proof by value for a declared rename pair of a reviewed replacement split.

The module is inactive. Tests turn both switches on only through the ``on``
fixture; everything else runs with the shipped values. No test runs an
engine: the module is pure, and the outcomes of the runs are its input.
"""

from __future__ import annotations

import dataclasses
import datetime
import inspect
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import reviewed_replacement_admission as rra
from axiom_encode import reviewed_replacement_split as split
from axiom_encode import reviewed_replacement_split_content as content
from axiom_encode import reviewed_replacement_split_value as value
from axiom_encode.checks import ValidationIssue, load_checks
from axiom_encode.harness.encodebench_stages import stage_for_check
from axiom_encode.reviewed_replacement_split_content import (
    CHECK_SPLIT_ADMISSION,
    CHECK_SPLIT_MOVE_MAP,
    SplitContentError,
)
from axiom_encode.reviewed_replacement_split_value import (
    CHECK_SPLIT_DECLARED_DIFFERENCE,
    CHECK_SPLIT_DECLARED_PAIR,
    CHECK_SPLIT_VALUE_PROOF,
)

OLD = "us/policies/usda/snap/standards.yaml"
OLD_TEST = "us/policies/usda/snap/standards.test.yaml"
P1 = "us/policies/usda/snap/standards/page-1.yaml"
P2 = "us/policies/usda/snap/standards/page-2.yaml"
P3 = "us/policies/usda/snap/standards/page-3.yaml"
T = "us:policies/usda/snap/standards"
IMPORTER = "us/regulations/7-cfr/273/9.yaml"


def rule(
    name, formula, *, kind="derived", until=None, end="effective_to", **keys
) -> str:
    lines = [f"  - name: {name}", f"    kind: {kind}"]
    lines += [f"    {key}: {item}" for key, item in keys.items()]
    lines += ["    versions:", "      - effective_from: '2025-10-01'"]
    if until:
        lines.append(f"        {end}: '{until}'")
    lines.append(f"        formula: {json.dumps(formula)}")
    return "\n".join(lines)


def module(*rules: str, inputs=()) -> bytes:
    lines = ["format: rulespec/v1", "rules:", *rules]
    if inputs:
        lines.append("inputs:")
        for name in inputs:
            lines += [f"  - name: {name}", "    dtype: Count"]
    return ("\n".join(lines) + "\n").encode()


MONEY = {"entity": "Household", "dtype": "Money", "unit": "USD", "period": "Month"}
OLD_MODULE = module(
    rule("net_step", "459", kind="parameter", dtype="Money"),
    rule("net_limit", "1305 + max(size - 1, 0) * net_step", **MONEY),
    rule("gross_step", "757", kind="parameter", dtype="Money"),
    rule("gross_limit", "2152 + max(size - 1, 0) * gross_step", **MONEY),
)
# Page 1 and page 2 keep the names of the steps. Page 2 renames the limit,
# which has another formula shape: the one declared pair.
NEW_1 = module(
    rule("net_step", "459", kind="parameter", dtype="Money"),
    rule("net_limit", "1305 + max(size - 1, 0) * net_step", **MONEY),
    inputs=("size",),
)
NEW_2 = module(
    rule("gross_step", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * gross_step",
        **MONEY,
    ),
    inputs=("size",),
)
PAIRS = [{"old": "gross_limit", "module": P2, "name": "separate_limit"}]
OLD_CASES = (
    "- name: one\n"
    "  period: 2026-01\n"
    "  input:\n"
    f"    {T}#input.size: 1\n"
    "  output:\n"
    f"    {T}#net_limit: 1305\n"
    f"    {T}#gross_limit: 2152\n"
    "- name: three\n"
    "  period: 2026-01\n"
    "  input:\n"
    f"    {T}#input.size: 3\n"
    "    us:statutes/7/2014#input.elderly: true\n"
    "  output:\n"
    f"    {T}#gross_limit: 3666\n"
).encode()
PASS_BASE = {"file_error": None, "cases": {"0:one": "pass", "1:three": "pass"}}
PASS_NEW = {
    P1: {"file_error": None, "cases": {"0:one": "pass"}},
    P2: {"file_error": None, "cases": {"0:one": "pass", "1:three": "pass"}},
}
PASS_IMPORTERS = {
    IMPORTER: {
        "base": {"file_error": None, "cases": {"a": "pass", "b": "fail"}},
        "candidate": {"file_error": None, "cases": {"a": "pass", "b": "fail"}},
    }
}


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(split, "REPLACEMENT_SPLIT_ENABLED", True)
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", True)


def plan(
    old=OLD_MODULE, cases=OLD_CASES, new=None, pairs=PAIRS, texts=None, tests=None
):
    return value.value_plan(
        OLD,
        old,
        cases,
        {P1: NEW_1, P2: NEW_2} if new is None else new,
        pairs,
        {} if texts is None else texts,
        {} if tests is None else tests,
    )


def typed(error: SplitContentError, check) -> SplitContentError:
    assert error.issues
    for issue in error.issues:
        assert isinstance(issue, ValidationIssue)
        assert issue.check == check.id, str(issue)
    return error


def refused(match: str, check, **arguments) -> SplitContentError:
    with pytest.raises(SplitContentError, match=match) as caught:
        plan(**arguments)
    return typed(caught.value, check)


def proof_issues(base=PASS_BASE, new=PASS_NEW, required=(IMPORTER,), importers=None):
    return value.value_proof_issues(
        plan(),
        base,
        new,
        required,
        PASS_IMPORTERS if importers is None else importers,
        {},
    )


# --- Switch ---------------------------------------------------------------------


class _Unreadable:
    def __getattribute__(self, name):
        raise AssertionError("an argument was read with the switch off")


def _entry_points():
    x = _Unreadable()
    return {
        "value_plan": lambda: value.value_plan(x, x, x, x, x, x, x),
        "value_proof_issues": lambda: value.value_proof_issues(x, x, x, x, x, x),
        "value_proof_record": lambda: value.value_proof_record(x, x, x, x, x, x),
    }


def test_the_entry_points_are_the_public_functions():
    public = {
        name
        for name, item in vars(value).items()
        if inspect.isfunction(item)
        and item.__module__ == value.__name__
        and not name.startswith("_")
    }
    assert public == set(_entry_points())


@pytest.mark.parametrize("name", sorted(_entry_points()))
@pytest.mark.parametrize(
    "own,lane", [(False, False), (True, False), (False, True), (1, True)]
)
def test_switch_not_exactly_true_refuses_without_reading(monkeypatch, name, own, lane):
    monkeypatch.setattr(split, "REPLACEMENT_SPLIT_ENABLED", own)
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", lane)
    with pytest.raises(SplitContentError, match="switched off") as caught:
        _entry_points()[name]()
    typed(caught.value, CHECK_SPLIT_ADMISSION)


def test_shipped_switches_refuse_a_valid_plan():
    assert split.REPLACEMENT_SPLIT_ENABLED is False
    assert rra.REVIEWED_REPLACEMENT_ENABLED is False
    with pytest.raises(SplitContentError, match="switched off"):
        plan()


def test_every_entry_point_checks_the_switch_before_anything_else():
    for name in _entry_points():
        source = inspect.getsource(getattr(value, name))
        body = source.split('"""', 2)[2]
        assert body.lstrip().splitlines()[0] == "content._require_enabled()", name


def test_nothing_imports_the_module():
    name = "reviewed_replacement_split_value"
    root = Path(value.__file__).resolve().parents[2]
    for path in [*(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py")]:
        if path.name == name + ".py":
            continue
        text = path.read_text()
        if path == root / "src" / "axiom_encode" / "checks.py":
            assert text.count(name) == 1
            assert f'    "axiom_encode.{name}",\n' in text
            continue
        assert name not in text, path
    for path in (root / ".github" / "workflows").glob("*.y*ml"):
        assert name not in path.read_text(), path


def test_the_static_derivation_takes_no_declared_pair():
    source = inspect.getsource(content.derive_move_map)
    assert "_derive_move_map(replaced, old_raw, new, {})" in source
    root = Path(value.__file__).resolve().parent
    callers = [
        path.name
        for path in root.rglob("*.py")
        if "_derive_move_map(" in path.read_text()
    ]
    assert sorted(callers) == [
        "reviewed_replacement_split_content.py",
        "reviewed_replacement_split_value.py",
    ]


def test_checks_are_declared_and_staged():
    for check in (
        CHECK_SPLIT_DECLARED_PAIR,
        CHECK_SPLIT_VALUE_PROOF,
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ):
        assert load_checks()[check.id] == check
        assert stage_for_check(check.id) == "out_of_encoder"
        assert inspect.isfunction(getattr(value, check.site.split(":")[1]))


def test_the_document_states_the_contract():
    text = (
        Path(value.__file__).resolve().parents[2]
        / "docs/local-reviewed-replacements.md"
    ).read_text()
    section = text.split("## Split value proof (inactive)", 1)[1].split("\n## ")[0]
    for check in (
        CHECK_SPLIT_DECLARED_PAIR,
        CHECK_SPLIT_VALUE_PROOF,
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ):
        assert f"`{check.id}`" in section
    assert f"`{value.VALUE_PROOF_SCHEMA}`" in section
    assert "`REPLACEMENT_SPLIT_ENABLED`" in section


# --- Plan -----------------------------------------------------------------------


def test_without_the_pair_the_static_map_loses_the_rule(on):
    with pytest.raises(SplitContentError, match="gross_limit") as caught:
        content.derive_move_map(OLD, OLD_MODULE, {P1: NEW_1, P2: NEW_2})
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)


def test_plan_maps_declared_and_derived_rules_and_translates_the_cases(on):
    made = plan()
    assert made.pairs == (("gross_limit", P2, "separate_limit"),)
    assert made.move_map.rules == (
        ("gross_limit", P2, "separate_limit"),
        ("gross_step", P2, "gross_step"),
        ("net_limit", P1, "net_limit"),
        ("net_step", P1, "net_step"),
    )
    assert made.base_cases == ("0:one", "1:three")
    assert made.cases == {P1: ("0:one",), P2: ("0:one", "1:three")}
    assert yaml.safe_load(made.companions[P1]) == [
        {
            "name": "one",
            "period": "2026-01",
            "input": {f"{T}/page-1#input.size": 1, f"{T}/page-2#input.size": 1},
            "output": {f"{T}/page-1#net_limit": 1305},
        }
    ]
    assert yaml.safe_load(made.companions[P2]) == [
        {
            "name": "one",
            "period": "2026-01",
            "input": {f"{T}/page-1#input.size": 1, f"{T}/page-2#input.size": 1},
            "output": {f"{T}/page-2#separate_limit": 2152},
        },
        {
            "name": "three",
            "period": "2026-01",
            "input": {
                f"{T}/page-1#input.size": 3,
                f"{T}/page-2#input.size": 3,
                "us:statutes/7/2014#input.elderly": True,
            },
            "output": {f"{T}/page-2#separate_limit": 3666},
        },
    ]
    assert made.witnesses == {"gross_limit": ("asserted", ("0:one", "1:three"))}


def test_input_that_no_new_module_declares_goes_to_each_module_that_reads_it(on):
    made = plan(
        new={
            P1: NEW_1.split(b"inputs:")[0],
            P2: NEW_2.split(b"inputs:")[0],
        }
    )
    both = {f"{T}/page-1#input.size": 1, f"{T}/page-2#input.size": 1}
    assert yaml.safe_load(made.companions[P1])[0]["input"] == both
    assert yaml.safe_load(made.companions[P2])[0]["input"] == both


def test_pair_that_is_only_read_by_an_asserted_rule_has_no_witness(on):
    # A read can be dead (``0 * added_member``), so it is no evidence.
    new_2 = module(
        rule("added_member", "757 + 0", kind="parameter", dtype="Money"),
        rule("gross_limit", "2152 + max(size - 1, 0) * added_member", **MONEY),
        inputs=("size",),
    )
    pairs = [{"old": "gross_step", "module": P2, "name": "added_member"}]
    refused(
        "has no witness",
        CHECK_SPLIT_VALUE_PROOF,
        new={P1: NEW_1, P2: new_2},
        pairs=pairs,
    )


def test_pair_with_the_old_formula_and_a_declared_difference_needs_a_case(on):
    # The step is never asserted. Its formula is the old one, but the pair
    # declares an end date: equal text is no witness of a declared difference.
    new_2 = module(
        rule(
            "added_member", "757", kind="parameter", dtype="Money", until="2026-09-30"
        ),
        rule("gross_limit", "2152 + max(size - 1, 0) * added_member", **MONEY),
        inputs=("size",),
    )
    pairs = [
        {
            "old": "gross_step",
            "module": P2,
            "name": "added_member",
            "differences": [difference()],
        }
    ]
    refused(
        "has no witness",
        CHECK_SPLIT_VALUE_PROOF,
        new={P1: NEW_1, P2: new_2},
        pairs=pairs,
        texts=TEXTS,
    )


def test_formula_over_a_renamed_rule_needs_a_case(on):
    # The limit reads the renamed step and has an end date.
    new_2 = module(
        rule("gross_step", "757", kind="parameter", dtype="Money"),
        rule(
            "separate_limit",
            "2152 + max(size - 1, 0) * gross_step",
            until="2026-09-30",
            **MONEY,
        ),
        inputs=("size",),
    )
    cases = OLD_CASES.replace(f"    {T}#gross_limit: 2152\n".encode(), b"").split(
        b"- name: three"
    )[0]
    refused(
        "has no witness",
        CHECK_SPLIT_VALUE_PROOF,
        cases=cases,
        new={P1: NEW_1, P2: new_2},
        pairs=with_differences(difference()),
        texts=TEXTS,
    )


def test_pair_that_no_case_reaches_is_refused(on):
    cases = OLD_CASES.replace(f"    {T}#gross_limit: 2152\n".encode(), b"").split(
        b"- name: three"
    )[0]
    refused("has no witness", CHECK_SPLIT_VALUE_PROOF, cases=cases)


BAD_PAIRS = {
    "not-a-list": ({"old": "gross_limit"}, "are a list"),
    "empty": ([], "are a list"),
    "extra-key": ([{**PAIRS[0], "reason": "x"}], "are a list"),
    "value-not-text": ([{**PAIRS[0], "name": 1}], "are a list"),
    "old-unknown": ([{**PAIRS[0], "old": "nothing"}], "is not a rule of"),
    "old-has-same-name-successor": (
        [{"old": "net_limit", "module": P2, "name": "separate_limit"}],
        "states net_limit by name",
    ),
    "new-module-unknown": ([{**PAIRS[0], "module": OLD}], "is not a rule of a new"),
    "new-rule-unknown": ([{**PAIRS[0], "name": "nothing"}], "is not a rule of a new"),
    "new-rule-is-an-old-name": (
        [{"old": "gross_limit", "module": P1, "name": "net_limit"}],
        "it is that rule's successor",
    ),
    "old-twice": ([PAIRS[0], PAIRS[0]], "is declared in two pairs"),
}


def test_two_pairs_of_one_new_rule_are_refused(on):
    old = OLD_MODULE + (rule("other_limit", "1", **MONEY) + "\n").encode()
    refused(
        "is also the pair of gross_limit",
        CHECK_SPLIT_DECLARED_PAIR,
        old=old,
        pairs=[
            PAIRS[0],
            {"old": "other_limit", "module": P2, "name": "separate_limit"},
        ],
    )


@pytest.mark.parametrize("name", sorted(BAD_PAIRS))
def test_pair_that_cannot_be_compared_is_refused(on, name):
    pairs, match = BAD_PAIRS[name]
    refused(match, CHECK_SPLIT_DECLARED_PAIR, pairs=pairs)


@pytest.mark.parametrize(
    "change",
    [
        {"dtype": "Count"},
        {"unit": "EUR"},
        {"entity": "Person"},
        {"period": "Year"},
        {"metadata": "{private: true}"},
    ],
)
def test_pair_with_another_interface_is_refused(on, change):
    new_2 = module(
        rule("gross_step", "757", kind="parameter", dtype="Money"),
        rule("separate_limit", "2152 + (size - 1) * gross_step", **{**MONEY, **change}),
        inputs=("size",),
    )
    error = refused(
        "the interface differs", CHECK_SPLIT_DECLARED_PAIR, new={P1: NEW_1, P2: new_2}
    )
    assert f"({next(iter(change))})" in str(error)


def test_pair_with_another_kind_is_refused(on):
    new_2 = module(
        rule("gross_step", "757", kind="parameter", dtype="Money"),
        rule("separate_limit", "2152", kind="parameter", **MONEY),
        inputs=("size",),
    )
    refused(
        r"the interface differs \(kind\)",
        CHECK_SPLIT_DECLARED_PAIR,
        new={P1: NEW_1, P2: new_2},
    )


@pytest.mark.parametrize("end", ["effective_to", "to", "effective_until"])
def test_pair_with_an_end_date_on_one_side_is_refused(on, end):
    # ``effective_until`` is no key of the engine; a real candidate had it.
    new_2 = module(
        rule("gross_step", "757", kind="parameter", dtype="Money"),
        rule(
            "separate_limit",
            "2152 + (size - 1) * gross_step",
            until="2026-09-30",
            end=end,
            **MONEY,
        ),
        inputs=("size",),
    )
    refused(
        "the version dates differ",
        CHECK_SPLIT_DECLARED_PAIR,
        new={P1: NEW_1, P2: new_2},
    )


def test_pair_with_the_same_end_date_under_both_spellings_is_compared(on):
    old = OLD_MODULE.replace(
        b'        formula: "2152 + max(size - 1, 0) * gross_step"',
        b"        to: '2026-09-30'\n"
        b'        formula: "2152 + max(size - 1, 0) * gross_step"',
    )
    assert old != OLD_MODULE
    new_2 = module(
        rule("gross_step", "757", kind="parameter", dtype="Money"),
        rule(
            "separate_limit",
            "2152 + (size - 1) * gross_step",
            until="2026-09-30",
            **MONEY,
        ),
        inputs=("size",),
    )
    assert plan(old=old, new={P1: NEW_1, P2: new_2}).pairs == (
        ("gross_limit", P2, "separate_limit"),
    )


def test_pair_with_two_versions_is_refused(on):
    second = (
        "      - effective_from: '2026-10-01'\n"
        '        formula: "2200 + (size - 1) * added_member"\n'
    ).encode()
    new_2 = NEW_2.replace(b"inputs:", second + b"inputs:")
    old = OLD_MODULE + second.replace(b"added_member", b"gross_step")
    refused(
        "does not have exactly one version",
        CHECK_SPLIT_DECLARED_PAIR,
        old=old,
        new={P1: NEW_1, P2: new_2},
    )


def test_rule_still_lost_with_the_pairs_is_refused(on):
    new_2 = module(
        rule("added_member", "758", kind="parameter", dtype="Money"),
        rule("separate_limit", "2152 + (size - 1) * added_member", **MONEY),
        inputs=("size",),
    )
    error = refused("gross_step", CHECK_SPLIT_MOVE_MAP, new={P1: NEW_1, P2: new_2})
    assert "loses no rule" in str(error)


BAD_CASES = {
    "relation-tables": (
        OLD_CASES.replace(b"  period: 2026-01\n", b"  tables: {}\n", 1),
        "the key tables is not translated",
    ),
    "no-output": (
        f"- name: one\n  input:\n    {T}#input.size: 1\n".encode(),
        "asserts no output",
    ),
    "output-of-another-module": (
        OLD_CASES.replace(
            f"    {T}#net_limit: 1305\n".encode(), b"    us:statutes/7/2014#x: 1\n"
        ),
        "is not a rule of the replaced module",
    ),
    "output-not-a-rule": (
        OLD_CASES.replace(b"#net_limit: 1305", b"#nothing: 1305"),
        "is not a rule of the replaced module",
    ),
    "output-with-a-space-after-the-country": (
        OLD_CASES.replace(
            f"{T}#net_limit".encode(), b"'us: " + T[3:].encode() + b"#net_limit'"
        ),
        "is not a rule of the replaced module",
    ),
    "rule-set-as-input": (
        OLD_CASES.replace(b"#input.size: 1", b"#net_step: 1"),
        "is not an input of the replaced module",
    ),
    "input-in-another-form": (
        OLD_CASES.replace(
            b"    us:statutes/7/2014#input.elderly: true\n",
            b"    us/policies/usda/snap/standards.yaml#input.size: 3\n",
        ),
        "names the replaced module in another form",
    ),
    "input-with-no-home": (
        OLD_CASES.replace(b"#input.size: 3", b"#input.gone: 3"),
        "is declared and read by no new module",
    ),
    "value-names-the-old-module": (
        OLD_CASES.replace(b"elderly: true", f"elderly: '{T}#net_limit'".encode()),
        "a value names the replaced module",
    ),
    "input-that-names-no-module": (
        OLD_CASES.replace(b"us:statutes/7/2014#input.elderly", b"elderly"),
        "names no module",
    ),
    "value-not-a-number": (
        OLD_CASES.replace(b"#gross_limit: 3666", b"#gross_limit: .nan"),
        "do not read back equal",
    ),
    "tab-in-a-plain-scalar": (
        OLD_CASES.replace(b"- name: three", b"- name: th\tree"),
        "cannot be read as the test executor reads it",
    ),
    "set-value": (
        OLD_CASES.replace(b"elderly: true", b"elderly: !!set {a}"),
        "do not read back equal",
    ),
    "binary-value": (
        OLD_CASES.replace(b"elderly: true", b"elderly: !!binary aGk="),
        "do not read back equal",
    ),
    "input-set-twice": (
        OLD_CASES.replace(
            b"    us:statutes/7/2014#input.elderly: true\n",
            f"    {T}/page-1#input.size: 1\n".encode(),
        ),
        "sets one input of a new module twice",
    ),
    "two-cases-of-one-name": (
        OLD_CASES.replace(b"- name: three", b"- name: one"),
        "two cases of one name",
    ),
    "no-list": (b"cases: 3\n", "has no list of cases"),
    "repeated-key": (
        OLD_CASES.replace(
            b"  period: 2026-01\n", b"  period: 2026-01\n  period: 2026-02\n", 1
        ),
        "cannot be read as YAML",
    ),
}


@pytest.mark.parametrize("name", sorted(BAD_CASES))
def test_case_that_cannot_be_translated_is_refused(on, name):
    cases, match = BAD_CASES[name]
    refused(match, CHECK_SPLIT_VALUE_PROOF, cases=cases)


def test_cases_under_a_cases_key_are_read(on):
    wrapped = b"cases:\n" + OLD_CASES
    assert plan(cases=wrapped).companions == plan().companions


@pytest.mark.parametrize(
    "arguments",
    [
        {"old": "text"},
        {"cases": "text"},
        {"new": {P1: "text"}},
        {"new": [P1]},
        {"pairs": None},
    ],
)
def test_hostile_argument_is_a_typed_refusal(on, arguments):
    with pytest.raises(SplitContentError) as caught:
        plan(**arguments)
    assert all(isinstance(issue, ValidationIssue) for issue in caught.value.issues)


# --- Outcomes -------------------------------------------------------------------


def test_equal_values_on_every_run_give_the_record(on):
    assert proof_issues() == []
    made = plan()
    record = value.value_proof_record(
        made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, {}
    )
    assert record == {
        "base_cases": ["0:one", "1:three"],
        "companions": {
            P1: {"cases": ["0:one"], "sha256": content._sha256(made.companions[P1])},
            P2: {
                "cases": ["0:one", "1:three"],
                "sha256": content._sha256(made.companions[P2]),
            },
        },
        "importers": {IMPORTER: {"cases": 2, "passing": 1, "unwitnessed": ["b"]}},
        "move_map_sha256": made.move_map.sha256(),
        "new_side": {},
        "pairs": [
            {
                "cases": ["0:one", "1:three"],
                "class": "asserted_old_rule",
                "differences": [],
                "module": P2,
                "name": "separate_limit",
                "old": "gross_limit",
                "witness": "asserted",
            }
        ],
        "replaced": OLD,
        "schema": value.VALUE_PROOF_SCHEMA,
        "source_texts": {},
        "sources": {
            OLD: content._sha256(OLD_MODULE),
            OLD_TEST: content._sha256(OLD_CASES),
            P1: content._sha256(NEW_1),
            P2: content._sha256(NEW_2),
        },
    }


def outcome(cases=None, error=None):
    return {"file_error": error, "cases": cases or {}}


def importers(base, candidate):
    return {IMPORTER: {"base": base, "candidate": candidate}}


BAD_OUTCOMES = {
    "old-case-fails-on-base": (
        {"base": outcome({"0:one": "pass", "1:three": "fail"})},
        "case 1:three of the old module does not pass on the base tree",
    ),
    "old-module-file-error": (
        {"base": outcome(error="does not compile")},
        "the old module's cases on the base tree: the run has a file error",
    ),
    "old-case-did-not-run": (
        {"base": outcome({"0:one": "pass"})},
        "are not the cases of the plan",
    ),
    "translated-case-fails": (
        {"new": {**PASS_NEW, P2: outcome({"0:one": "pass", "1:three": "fail"})}},
        f"case 1:three of the old module gives another value on {P2}",
    ),
    "translated-file-error": (
        {"new": {**PASS_NEW, P2: outcome(error="no such rule")}},
        "on the candidate tree: the run has a file error",
    ),
    "translated-case-did-not-run": (
        {"new": {**PASS_NEW, P2: outcome({"0:one": "pass"})}},
        "are not the cases of the plan",
    ),
    "new-module-did-not-run": (
        {"new": {P2: PASS_NEW[P2]}},
        "did not run for exactly the new modules",
    ),
    "another-module-ran": (
        {"new": {**PASS_NEW, OLD: PASS_BASE}},
        "did not run for exactly the new modules",
    ),
    "importer-did-not-run": (
        {"importers": {}},
        "did not run for exactly the importers",
    ),
    "importer-not-required-ran": (
        {"required": ()},
        "did not run for exactly the importers",
    ),
    "importer-case-changes-to-fail": (
        {"importers": importers(outcome({"a": "pass"}), outcome({"a": "fail"}))},
        "case a of the tests of us/regulations/7-cfr/273/9.yaml is pass on the base",
    ),
    "importer-case-changes-to-pass": (
        {"importers": importers(outcome({"a": "fail"}), outcome({"a": "pass"}))},
        "is fail on the base tree and pass on the candidate tree",
    ),
    "importer-case-absent-on-candidate": (
        {"importers": importers(outcome({"a": "pass"}), outcome({}))},
        "is pass on the base tree and absent on the candidate tree",
    ),
    "importer-file-error-on-candidate": (
        {"importers": importers(outcome({"a": "pass"}), outcome(error="x"))},
        "on the candidate tree: the run has a file error",
    ),
    "importer-file-error-on-both": (
        {"importers": importers(outcome(error="x"), outcome(error="x"))},
        "on the base tree: the run has a file error",
    ),
    "outcome-of-another-word": (
        {"base": outcome({"0:one": "pass", "1:three": "skipped"})},
        "the outcome of the run is malformed",
    ),
    "outcome-without-file-error-key": (
        {"base": {"cases": {"0:one": "pass", "1:three": "pass"}}},
        "the outcome of the run is malformed",
    ),
}


@pytest.mark.parametrize("name", sorted(BAD_OUTCOMES))
def test_run_that_does_not_prove_the_pairs_is_refused(on, name):
    arguments, match = BAD_OUTCOMES[name]
    issues = proof_issues(**arguments)
    assert issues and match in "; ".join(str(issue) for issue in issues)
    assert {issue.check for issue in issues} == {CHECK_SPLIT_VALUE_PROOF.id}
    with pytest.raises(SplitContentError):
        value.value_proof_record(
            plan(),
            arguments.get("base", PASS_BASE),
            arguments.get("new", PASS_NEW),
            arguments.get("required", (IMPORTER,)),
            arguments.get("importers", PASS_IMPORTERS),
            {},
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {"required": IMPORTER},
        {"required": [OLD_TEST]},
        {"required": [1]},
        {"importers": {IMPORTER: None}},
        {"new": None},
        {"base": None},
    ],
)
def test_hostile_outcome_is_a_typed_refusal_or_an_issue(on, arguments):
    try:
        issues = proof_issues(**arguments)
    except SplitContentError as error:
        issues = error.issues
    assert issues and all(isinstance(issue, ValidationIssue) for issue in issues)


def test_value_plan_is_made_only_by_value_plan(on):
    """A hand-built plan, a replaced field or a foreign seal is refused."""
    made = plan()
    fields = {
        field.name: getattr(made, field.name) for field in dataclasses.fields(made)
    }
    forged = {
        "by-hand": lambda: value.ValuePlan(**(fields | {"pairs": ()})),
        "replace": lambda: dataclasses.replace(made, pairs=()),
        "foreign-seal": lambda: value.ValuePlan(**fields, _seal=object()),
    }
    for name, build in forged.items():
        with pytest.raises(SplitContentError, match="not built") as caught:
            build()
        typed(caught.value, CHECK_SPLIT_DECLARED_PAIR)


def test_value_plan_mappings_are_read_only_and_it_has_no_subclass(on):
    made = plan()
    for name in ("companions", "cases", "witnesses", "sources"):
        with pytest.raises(TypeError):
            getattr(made, name)["x"] = ()
    with pytest.raises(TypeError, match="sealed"):

        class Unsealed(value.ValuePlan):  # noqa: F841
            pass


@pytest.mark.parametrize(
    "pairs",
    [
        (),
        (("gross_limit", P1, "separate_limit"),),
        (("gross_limit", P2, "separate_limit"), ("gross_limit", P2, "separate_limit")),
        [("gross_limit", P2, "separate_limit")],
    ],
)
def test_plan_whose_pairs_are_not_the_renames_of_its_map_is_refused(on, pairs):
    """The record binds the map by digest and lists the pairs: they agree."""
    made = plan()
    assert (
        value.value_proof_issues(
            made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, {}
        )
        == []
    )
    object.__setattr__(made, "pairs", pairs)
    issues = value.value_proof_issues(
        made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, {}
    )
    assert [issue.check for issue in issues] == [CHECK_SPLIT_DECLARED_PAIR.id]
    assert "renames other rules than its declared pairs" in str(issues[0])
    with pytest.raises(SplitContentError, match="than its declared pairs"):
        value.value_proof_record(
            made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, {}
        )


def test_plan_of_another_type_is_refused(on):
    with pytest.raises(SplitContentError, match="input is malformed"):
        value.value_proof_issues(
            {}, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, {}
        )


def test_declared_successor_is_not_also_the_static_successor_of_another_rule(on):
    # ``twin`` has the definition of the new rule that the pair takes.
    old = (
        OLD_MODULE
        + (
            rule(
                "twin",
                "if size <= 1: 2152 else: 2152 + (size - 1) * gross_step",
                **MONEY,
            )
            + "\n"
        ).encode()
    )
    error = refused("twin", CHECK_SPLIT_MOVE_MAP, old=old)
    assert "loses no rule" in str(error)


@pytest.mark.parametrize(
    "declared",
    [
        {"net_limit": (P2, "separate_limit")},
        {"gross_limit": (P1, "net_limit")},
        {"gross_limit": (P2, "nothing")},
    ],
)
def test_the_derivation_refuses_a_pair_that_the_caller_did_not_check(on, declared):
    with pytest.raises(SplitContentError, match="malformed"):
        content._derive_move_map(OLD, OLD_MODULE, {P1: NEW_1, P2: NEW_2}, declared)


def test_companion_test_path_is_not_an_importer(on):
    with pytest.raises(SplitContentError, match="malformed"):
        proof_issues(
            required=[OLD_TEST], importers={OLD_TEST: PASS_IMPORTERS[IMPORTER]}
        )


def test_reader_witness_needs_the_new_rule_to_be_read_too(on):
    # The old limit reads the old step. Its same-name successor reads no
    # rule, so no translated case runs the new rule of the pair.
    old = module(
        rule("step", "757", kind="parameter", dtype="Money"),
        rule("limit", "2152 + max(size - 1, 0) * step", **MONEY),
    )
    new_1 = module(rule("limit", "2152 + max(size - 1, 0) * 757", **MONEY))
    new_2 = module(rule("added", "999999", kind="parameter", dtype="Money"))
    cases = (
        f"- name: three\n  input:\n    {T}#input.size: 3\n"
        f"  output:\n    {T}#limit: 3666\n"
    ).encode()
    refused(
        "has no witness",
        CHECK_SPLIT_VALUE_PROOF,
        old=old,
        cases=cases,
        new={P1: new_1, P2: new_2},
        pairs=[{"old": "step", "module": P2, "name": "added"}],
    )


@pytest.mark.parametrize(
    "formula,keys",
    [
        ("2152 + max(size - 1, 0) * 757 # added", {}),
        ('2152 + max(size - 1, 0) * 757 + len("added")', {}),
        ("2152 + max(size - 1, 0) * 757 + x/added", {}),
        ("2152 + max(size - 1, 0) * 757", {"metadata": "{formula: added}"}),
    ],
)
def test_reader_witness_reads_the_formula_as_the_engine_does(on, formula, keys):
    old = module(
        rule("step", "757", kind="parameter", dtype="Money"),
        rule("limit", "2152 + max(size - 1, 0) * step", **MONEY, **keys),
    )
    new_1 = module(rule("limit", formula, **MONEY, **keys))
    new_2 = module(rule("added", "999999", kind="parameter", dtype="Money"))
    cases = (
        f"- name: three\n  input:\n    {T}#input.size: 3\n"
        f"  output:\n    {T}#limit: 3666\n"
    ).encode()
    refused(
        "has no witness",
        CHECK_SPLIT_VALUE_PROOF,
        old=old,
        cases=cases,
        new={P1: new_1, P2: new_2},
        pairs=[{"old": "step", "module": P2, "name": "added"}],
    )


def test_new_name_that_is_also_an_input_is_refused(on):
    new_1 = NEW_1.replace(
        b"  - name: size\n",
        b"  - name: size\n    dtype: Count\n  - name: separate_limit\n",
    )
    assert new_1 != NEW_1
    refused(
        "is also an input of a new module",
        CHECK_SPLIT_DECLARED_PAIR,
        new={P1: new_1, P2: NEW_2},
    )


@pytest.mark.parametrize(
    "first,second",
    [("effective_from", "from"), ("from", "effective_from")],
)
def test_version_with_one_date_under_two_keys_is_refused(on, first, second):
    new_2 = NEW_2.replace(
        b"      - effective_from: '2025-10-01'\n        formula: \"if",
        f"      - {first}: '2031-01-01'\n        {second}: '2025-10-01'\n"
        '        formula: "if'.encode(),
    )
    assert new_2 != NEW_2
    refused("under two keys", CHECK_SPLIT_DECLARED_PAIR, new={P1: NEW_1, P2: new_2})


def test_end_date_under_two_keys_is_refused(on):
    new_2 = NEW_2.replace(
        b'        formula: "if',
        b"        effective_to: '2025-12-31'\n        to: '2026-09-30'\n"
        b'        formula: "if',
    )
    old = OLD_MODULE.replace(
        b'        formula: "2152 + max(size - 1, 0) * gross_step"',
        b"        to: '2026-09-30'\n"
        b'        formula: "2152 + max(size - 1, 0) * gross_step"',
    )
    assert new_2 != NEW_2 and old != OLD_MODULE
    refused(
        "under two keys",
        CHECK_SPLIT_DECLARED_PAIR,
        old=old,
        new={P1: NEW_1, P2: new_2},
    )


def test_values_are_read_as_the_test_executor_reads_them(on):
    cases = OLD_CASES.replace(b"#gross_limit: 3666", b"#gross_limit: 3666.5").replace(
        b"elderly: true", b"elderly: 1_000"
    )
    case = yaml.safe_load(plan(cases=cases).companions[P2])[1]
    assert case["output"] == {f"{T}/page-2#separate_limit": 3666.5}
    assert case["input"]["us:statutes/7/2014#input.elderly"] == 1000


def test_importer_outcome_needs_both_trees(on):
    with pytest.raises(SplitContentError, match="input is malformed"):
        proof_issues(importers={IMPORTER: {"base": PASS_IMPORTERS[IMPORTER]["base"]}})
    with pytest.raises(SplitContentError, match="input is malformed"):
        proof_issues(
            importers={IMPORTER: {**PASS_IMPORTERS[IMPORTER], "other": PASS_BASE}}
        )


# --- Declared difference (F9) ---------------------------------------------------

SOURCE = (
    "Table 3: Gross Monthly Income Limit (165% of Federal Poverty Level), "
    "effective October 1, 2025 through September 30, 2026. Household Size 1 "
    "$2,152 Each Additional Member $757"
)
TEXTS = {P2: SOURCE}
END_SPAN = "effective October 1, 2025   through\nSeptember 30, 2026"
# Page 2 with an end date that the old rule does not have.
NEW_2_END = module(
    rule("gross_step", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * gross_step",
        until="2026-09-30",
        **MONEY,
    ),
    inputs=("size",),
)
# Page 2 with another period on the limit.
NEW_2_PERIOD = module(
    rule("gross_step", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * gross_step",
        **{**MONEY, "period": "Year"},
    ),
    inputs=("size",),
)


def difference(kind="behaviour", keys=("effective_to",), span=END_SPAN, reason="r"):
    return {"kind": kind, "keys": list(keys), "reason": reason, "source_span": span}


def with_differences(*items):
    return [{**PAIRS[0], "differences": list(items)}]


def test_declared_end_date_with_a_source_span_is_admitted_and_recorded(on):
    made = plan(
        new={P1: NEW_1, P2: NEW_2_END},
        pairs=with_differences(difference()),
        texts=TEXTS,
    )
    assert made.differences == {
        "gross_limit": (
            {
                "after": {"effective_to": "2026-09-30"},
                "before": {},
                "keys": ["effective_to"],
                "kind": "behaviour",
                "reason": "r",
                "source_span": END_SPAN,
            },
        )
    }
    assert made.source_texts == {P2: content._sha256(SOURCE.encode())}
    record = value.value_proof_record(
        made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, {}
    )
    assert record["pairs"][0]["differences"] == [
        dict(made.differences["gross_limit"][0])
    ]
    assert record["source_texts"] == made.source_texts


def test_declared_interface_change_is_admitted_and_recorded(on):
    made = plan(
        new={P1: NEW_1, P2: NEW_2_PERIOD},
        pairs=with_differences(
            difference("interface", ("period",), "Gross Monthly Income Limit")
        ),
        texts=TEXTS,
    )
    assert made.differences["gross_limit"][0]["before"] == {"period": "Month"}
    assert made.differences["gross_limit"][0]["after"] == {"period": "Year"}


def test_pair_with_no_difference_has_none_in_the_plan(on):
    assert plan().differences == {"gross_limit": ()}
    assert plan().source_texts == {}


def test_declared_interface_change_that_also_changes_a_value_is_refused(on):
    made = plan(
        new={P1: NEW_1, P2: NEW_2_PERIOD},
        pairs=with_differences(
            difference("interface", ("period",), "Gross Monthly Income Limit")
        ),
        texts=TEXTS,
    )
    changed = {**PASS_NEW, P2: outcome({"0:one": "pass", "1:three": "fail"})}
    issues = value.value_proof_issues(
        made, PASS_BASE, changed, [IMPORTER], PASS_IMPORTERS, {}
    )
    assert [issue.check for issue in issues] == [CHECK_SPLIT_VALUE_PROOF.id]
    assert "gives another value" in str(issues[0])


NEW_2_BOTH = module(
    rule("gross_step", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * gross_step",
        until="2026-09-30",
        **{**MONEY, "period": "Year"},
    ),
    inputs=("size",),
)
NEW_2_UNIT = module(
    rule("gross_step", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * gross_step",
        **{**MONEY, "period": "Year", "unit": "EUR"},
    ),
    inputs=("size",),
)
PERIOD = difference("interface", ("period",), "Gross Monthly Income Limit")
BAD_DIFFERENCES = {
    # A declared difference that hides a second, undeclared one.
    "interface-declared-end-date-not": (
        NEW_2_BOTH,
        [PERIOD],
        TEXTS,
        "the version dates differ (effective_to)",
        CHECK_SPLIT_DECLARED_PAIR,
    ),
    "end-date-declared-interface-not": (
        NEW_2_BOTH,
        [difference()],
        TEXTS,
        r"the interface differs (period)",
        CHECK_SPLIT_DECLARED_PAIR,
    ),
    "second-interface-key-not-declared": (
        NEW_2_UNIT,
        [PERIOD],
        TEXTS,
        "the interface differs (unit)",
        CHECK_SPLIT_DECLARED_PAIR,
    ),
    "declared-key-does-not-differ": (
        NEW_2_PERIOD,
        [difference("interface", ("period", "unit"), "Gross Monthly Income Limit")],
        TEXTS,
        "names unit, and the rules do not differ there",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "difference-declared-for-equal-rules": (
        NEW_2,
        [difference()],
        TEXTS,
        "names effective_to, and the rules do not",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "interface-difference-with-no-key": (
        NEW_2,
        [difference("interface", (), "Gross Monthly Income Limit")],
        TEXTS,
        "names no key",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    # A declared difference with no source span.
    "empty-span": (
        NEW_2_END,
        [difference(span="")],
        TEXTS,
        "has no source span",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-of-spaces": (
        NEW_2_END,
        [difference(span="  \n ")],
        TEXTS,
        "has no source span",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-too-short": (
        NEW_2_END,
        [difference(span="September")],
        TEXTS,
        "has no source span",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-of-two-words": (
        NEW_2_END,
        [difference(span="Household Size")],
        TEXTS,
        "has no source span",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-ends-inside-a-number": (
        NEW_2_END,
        [difference(span="October 1, 2025 through September 3")],
        TEXTS,
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-ends-before-a-thousands-separator": (
        NEW_2_END,
        [difference(span="September 30, 2026. Household Size 1 $2")],
        TEXTS,
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-starts-inside-a-word": (
        NEW_2_END,
        [difference(span="ffective October 1, 2025 through")],
        TEXTS,
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    # A span that is not text of the unit.
    "span-not-in-the-unit": (
        NEW_2_END,
        [difference(span="October 1, 2025 through September 30, 2027")],
        TEXTS,
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-in-another-unit-only": (
        NEW_2_END,
        [difference()],
        {P1: SOURCE},
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "no-source-text-given": (
        NEW_2_END,
        [difference()],
        {},
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
}


@pytest.mark.parametrize("name", sorted(BAD_DIFFERENCES))
def test_declared_difference_that_is_not_exact_or_has_no_source_is_refused(on, name):
    new_2, items, texts, match, check = BAD_DIFFERENCES[name]
    with pytest.raises(SplitContentError) as caught:
        plan(new={P1: NEW_1, P2: new_2}, pairs=with_differences(*items), texts=texts)
    assert match in str(caught.value)
    typed(caught.value, check)


@pytest.mark.parametrize(
    "items",
    [
        "text",
        [difference(), difference()],
        [difference(), PERIOD, difference()],
        [{**difference(), "extra": 1}],
        [{key: item for key, item in difference().items() if key != "reason"}],
        [difference(kind="other")],
        [difference(reason=" ")],
        [difference(keys=("b", "a"))],
        [difference(keys=("a", "a"))],
        [{**difference(), "keys": "effective_to"}],
        [{**difference(), "keys": [1]}],
        [{**difference(), "source_span": None}],
        [difference(reason="r" * 4001)],
        [difference(span="s" * 4001)],
        [difference(reason="\ud800")],
        [None],
    ],
)
def test_declared_difference_of_another_shape_is_refused(on, items):
    with pytest.raises(
        SplitContentError, match="the declared differences are"
    ) as caught:
        plan(
            new={P1: NEW_1, P2: NEW_2_END},
            pairs=[{**PAIRS[0], "differences": items}],
            texts=TEXTS,
        )
    typed(caught.value, CHECK_SPLIT_DECLARED_DIFFERENCE)


@pytest.mark.parametrize("texts", ["text", {P2: 1}, {1: "text"}, [P2]])
def test_source_texts_of_another_shape_are_refused(on, texts):
    with pytest.raises(SplitContentError, match="input is malformed"):
        plan(texts=texts)


def test_key_with_no_value_is_not_an_absent_key(on):
    new_2 = NEW_2.replace(
        b'        formula: "if', b'        effective_to:\n        formula: "if'
    )
    assert new_2 != NEW_2
    refused(
        r"the version dates differ \(effective_to\)",
        CHECK_SPLIT_DECLARED_PAIR,
        new={P1: NEW_1, P2: new_2},
    )
    made = plan(
        new={P1: NEW_1, P2: new_2}, pairs=with_differences(difference()), texts=TEXTS
    )
    assert made.differences["gross_limit"][0]["before"] == {}
    assert made.differences["gross_limit"][0]["after"] == {"effective_to": None}


def test_companion_with_a_value_that_the_executor_refuses_is_a_typed_refusal(on):
    refused(
        "cannot be read as the test executor reads it",
        CHECK_SPLIT_VALUE_PROOF,
        cases=OLD_CASES.replace(b"elderly: true", b"elderly: !!int abc"),
    )


def test_text_that_yaml_1_2_reads_as_a_number_stays_text(on):
    cases = OLD_CASES.replace(b"elderly: true", b"elderly: '1e5'")
    raw = plan(cases=cases).companions[P2]
    assert b'"1e5"' in raw
    assert yaml.safe_load(raw)[1]["input"]["us:statutes/7/2014#input.elderly"] == "1e5"


def _unasserted_limit(
    new_formula,
    *,
    inputs=("size",),
    p1_inputs=("size",),
    old_formula="2152 + gross_step + net_step",
    bonus=False,
):
    """The old limit is never asserted; page 2 states it with an end date."""
    old = module(
        rule("net_step", "459", kind="parameter", dtype="Money"),
        rule("net_limit", "1305 + max(size - 1, 0) * net_step", **MONEY),
        rule("gross_step", "757", kind="parameter", dtype="Money"),
        rule("gross_limit", old_formula, **MONEY),
    )
    new_1 = module(
        rule("net_step", "459", kind="parameter", dtype="Money"),
        rule("net_limit", "1305 + max(size - 1, 0) * net_step", **MONEY),
        inputs=p1_inputs,
    )
    new_2 = module(
        rule("gross_step", "757", kind="parameter", dtype="Money"),
        rule("separate_limit", new_formula, until="2026-09-30", **MONEY),
        *([rule("bonus", "5", kind="parameter", dtype="Money")] if bonus else []),
        inputs=inputs,
    )
    cases = (
        f"- name: one\n  input:\n    {T}#input.size: 1\n"
        f"  output:\n    {T}#net_limit: 1305\n"
    ).encode()
    return {
        "old": old,
        "cases": cases,
        "new": {P1: new_1, P2: new_2},
        "pairs": with_differences(difference()),
        "texts": TEXTS,
    }


def test_unasserted_pair_with_the_old_formula_over_successors_needs_a_case(on):
    with pytest.raises(SplitContentError, match="has no witness") as caught:
        plan(**_unasserted_limit("2152 + gross_step + net_step"))
    typed(caught.value, CHECK_SPLIT_VALUE_PROOF)


@pytest.mark.parametrize(
    "arguments",
    [
        # A name that was a rule is an input of a new module now.
        {
            "new_formula": "2152 + gross_step + net_step",
            "inputs": ("size", "net_step"),
        },
        {
            "new_formula": "2152 + gross_step + net_step",
            "p1_inputs": ("size", "gross_step"),
        },
        # A name that was an input of the old module is a rule now.
        {
            "new_formula": "2152 + gross_step + net_step + gross_step",
            "old_formula": "2152 + gross_step + net_step + gross_step",
        },
        {
            "new_formula": "2152 + gross_step + net_step + bonus",
            "old_formula": "2152 + gross_step + net_step + bonus",
            "bonus": True,
        },
        # Not compared as text: a comment, a string literal, a path token.
        {
            "new_formula": "2152 + gross_step + net_step # note",
            "old_formula": "2152 + gross_step + net_step # note",
        },
        {
            "new_formula": "2152 + gross_step + net_step + len('x')",
            "old_formula": "2152 + gross_step + net_step + len('x')",
        },
        {
            "new_formula": "2152 + tables/gross_step + net_step",
            "old_formula": "2152 + tables/gross_step + net_step",
        },
    ],
)
def test_equal_text_that_may_read_another_thing_is_no_witness(on, arguments):
    if "inputs" in arguments or "p1_inputs" in arguments:
        # A rule of one new module is an input of another: the move map
        # refuses it first (review round 8 of the split content, F5).
        with pytest.raises(
            SplitContentError, match="is declared as an input by"
        ) as caught:
            plan(**_unasserted_limit(**arguments))
        typed(caught.value, CHECK_SPLIT_MOVE_MAP)
        return
    with pytest.raises(SplitContentError, match="has no witness") as caught:
        plan(**_unasserted_limit(**arguments))
    typed(caught.value, CHECK_SPLIT_VALUE_PROOF)


def test_pair_with_no_formula_and_no_values_has_no_definition_witness(on):
    arguments = _unasserted_limit("2152 + gross_step + net_step")

    def strip(raw: bytes) -> bytes:
        for name in (b"gross_step", b"gross_step"):
            raw = raw.replace(
                b'        formula: "2152 + ' + name + b' + net_step"\n', b""
            )
        return raw

    arguments["old"] = strip(arguments["old"])
    arguments["new"] = {P1: arguments["new"][P1], P2: strip(arguments["new"][P2])}
    with pytest.raises(SplitContentError, match="has no witness"):
        plan(**arguments)


# --- Source span: token alignment (review round 5) ------------------------------

NO_SPAN = "has no source span"
NOT_TEXT = "is not text of the source unit"
SPANS_REFUSED = {
    # A number with its separators, decimal part, sign and marks is one token.
    "ends-after-a-thousands-comma": (
        "the net limit is $1,",
        "the net limit is $1,305 dollars",
        NOT_TEXT,
    ),
    "ends-before-a-thousands-comma": (
        "the net limit is $1",
        "the net limit is $1,305 dollars",
        NOT_TEXT,
    ),
    "ends-inside-a-second-group": (
        "the net limit is 1,305",
        "the net limit is 1,305,000 dollars",
        NOT_TEXT,
    ),
    "ends-after-a-decimal-point": (
        "the net rate is 1.",
        "the net rate is 1.5 percent",
        NOT_TEXT,
    ),
    "starts-at-a-thousands-comma": (
        ",305 dollars per month",
        "the net limit is $1,305 dollars per month",
        NOT_TEXT,
    ),
    "starts-at-a-decimal-point": (
        ".5 percent of income",
        "the rate is 1.5 percent of income",
        NOT_TEXT,
    ),
    "starts-after-a-leading-point": (
        "5 percent of income",
        "the rate is .5 percent of income",
        NOT_TEXT,
    ),
    "starts-after-a-leading-point-at-the-start": (
        "5 percent of income",
        ".5 percent of income applies",
        NOT_TEXT,
    ),
    "starts-inside-a-currency-amount": (
        "50 for each member",
        "add $.50 for each member",
        NOT_TEXT,
    ),
    "drops-a-percent-sign": (
        "the deduction is 10",
        "the deduction is 10% of income",
        NOT_TEXT,
    ),
    "ends-inside-a-fraction": (
        "the deduction is 1",
        "the deduction is 1/2 of income",
        NOT_TEXT,
    ),
    "starts-inside-a-fraction": (
        "2 of the shelter cost",
        "deduct 1/2 of the shelter cost",
        NOT_TEXT,
    ),
    "ends-inside-a-range-with-a-dash": (
        "households of size 1",
        "households of size 1\u20132 persons",
        NOT_TEXT,
    ),
    "ends-inside-a-range-with-a-hyphen": (
        "households of size 1",
        "households of size 1-2 persons",
        NOT_TEXT,
    ),
    "drops-a-minus-sign": (
        "5 dollars per month",
        "adjust by -5 dollars per month",
        NOT_TEXT,
    ),
    "ends-before-a-space-separator": (
        "the net limit is 1",
        "the net limit is 1 305 dollars",
        NOT_TEXT,
    ),
    "ends-before-a-no-break-space-separator": (
        "the net limit is 1",
        "the net limit is 1\u00a0305 dollars",
        NOT_TEXT,
    ),
    "ends-before-a-thin-space-separator": (
        "the net limit is 1",
        "the net limit is 1\u2009305 dollars",
        NOT_TEXT,
    ),
    "ends-before-an-apostrophe-separator": (
        "the net limit is 1",
        "the net limit is 1'305 dollars",
        NOT_TEXT,
    ),
    "ends-inside-a-full-width-number": (
        "the net limit is \uff11",
        "the net limit is \uff11\uff0c\uff13\uff10\uff15 dollars",
        NOT_TEXT,
    ),
    "ends-inside-a-ratio": (
        "applies a ratio of 1",
        "applies a ratio of 1:3 here",
        NOT_TEXT,
    ),
    "ends-inside-an-ordinal": (
        "payment is due on the 1",
        "payment is due on the 1st day of the month",
        NOT_TEXT,
    ),
    "starts-inside-a-section-number": (
        "305 dollars per month",
        "under \u00a71305 dollars per month",
        NOT_TEXT,
    ),
    # An edge does not cut a number that is written in parts.
    "ends-before-a-comma-and-a-group": (
        "the net limit is 1",
        "the net limit is 1, 305 dollars",
        NOT_TEXT,
    ),
    "ends-at-a-comma-before-a-group-on-the-next-line": (
        "the net limit is 1,",
        "the net limit is 1,\n305 dollars",
        NOT_TEXT,
    ),
    "ends-before-a-group-on-the-next-line": (
        "the net limit is 1",
        "the net limit is 1,\n305 dollars",
        NOT_TEXT,
    ),
    "starts-after-a-comma-and-a-number": (
        "305 dollars per month",
        "the limit is 1, 305 dollars per month",
        NOT_TEXT,
    ),
    "starts-at-a-comma-after-a-number": (
        ", 305 dollars per month",
        "the limit is 1 , 305 dollars per month",
        NOT_TEXT,
    ),
    "ends-before-a-mixed-fraction": (
        "the interest rate is 1",
        "the interest rate is 1 1/2 percent",
        NOT_TEXT,
    ),
    "ends-before-a-vulgar-fraction": (
        "the interest rate is 1",
        "the interest rate is 1 \u00bd percent",
        NOT_TEXT,
    ),
    "ends-inside-a-glued-vulgar-fraction": (
        "the interest rate is 1",
        "the interest rate is 1\u00bd percent",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-percent-sign": (
        "the deduction is 10",
        "the deduction is 10 % of income",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-fraction": (
        "the deduction is 1",
        "the deduction is 1 / 2 of income",
        NOT_TEXT,
    ),
    "starts-after-a-spaced-fraction": (
        "2 of the shelter cost",
        "deduct 1 / 2 of the shelter cost",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-range": (
        "households of size 1",
        "households of size 1 \u2013 2 persons",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-fraction-slash": (
        "households of size 1",
        "households of size 1 \u2044 2 persons",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-hyphen": (
        "households of size 1",
        "households of size 1 \u2010 2 persons",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-em-dash": (
        "households of size 1",
        "households of size 1 \u2014 2 persons",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-minus-sign": (
        "households of size 1",
        "households of size 1 \u2212 2 persons",
        NOT_TEXT,
    ),
    "ends-before-a-spaced-hyphen-minus": (
        "households of size 1",
        "households of size 1 - 2 persons",
        NOT_TEXT,
    ),
    "starts-after-a-spaced-minus-sign": (
        "5 dollars per month",
        "adjust by - 5 dollars per month",
        NOT_TEXT,
    ),
    "starts-after-a-quote-mark-before-a-number": (
        "5 dollars per month",
        "adjust by '5 dollars per month",
        NOT_TEXT,
    ),
    "starts-after-a-double-quote-mark-before-a-number": (
        "5 dollars per month",
        'adjust by "5 dollars per month',
        NOT_TEXT,
    ),
    "ends-before-a-group-of-other-digits": (
        "the net limit is \u0661",
        "the net limit is \u0661 \u0663\u0660\u0665 dollars",
        NOT_TEXT,
    ),
    # A date is one thing: no cut before its year.
    "ends-before-the-year-of-a-date": (
        "effective through September 30",
        "effective through September 30, 2026 only",
        NOT_TEXT,
    ),
    "ends-before-the-year-of-a-date-with-no-comma": (
        "the limit ends on Sept. 30th",
        "the limit ends on Sept. 30th 2026.",
        NOT_TEXT,
    ),
    "ends-before-the-year-of-a-day-first-date": (
        "the limit ends on 30 September",
        "the limit ends on 30 September, 2026.",
        NOT_TEXT,
    ),
    "starts-with-the-year-of-a-date": (
        "2026 is the last year",
        "through Sep 30, 2026 is the last year",
        NOT_TEXT,
    ),
    "ends-before-a-decimal-tail": (
        "the net rate is 1",
        "the net rate is 1 .5 percent",
        NOT_TEXT,
    ),
    "ends-before-a-group-with-a-decimal-part": (
        "the net limit is 1",
        "the net limit is 1 305.50 dollars",
        NOT_TEXT,
    ),
    "starts-with-a-fraction-after-an-integer": (
        "1/2 percent of the income",
        "the rate is 1 1/2 percent of the income",
        NOT_TEXT,
    ),
    # A span does not begin or end with a mark that joins.
    "ends-with-a-dash": (
        "households of size 1 \u2013",
        "households of size 1 \u2013 2 persons",
        NOT_TEXT,
    ),
    "ends-with-a-dash-after-a-word": (
        "the households of size -",
        "the households of size - two persons",
        NOT_TEXT,
    ),
    "starts-with-a-percent-sign": (
        "% of the net income",
        "deduct ten % of the net income",
        NOT_TEXT,
    ),
    "starts-with-a-slash": (
        "/ 2 of the shelter cost",
        "deduct 1 / 2 of the shelter cost",
        NOT_TEXT,
    ),
    "table-label-before-its-cell": (
        "Maximum allotment for size 1",
        "Maximum allotment for size 1 291 size 2 535",
        NOT_TEXT,
    ),
    # Refused though the two numbers are not one (stated in the document).
    "ends-before-another-number": (
        "for household size 1",
        "for household size 1 305 households qualify",
        NOT_TEXT,
    ),
    # A hyphenated word is one token.
    "drops-the-first-part-of-a-hyphenated-word": (
        "exempt households shall",
        "non-exempt households shall comply",
        NOT_TEXT,
    ),
    "ends-inside-a-hyphenated-word": (
        "the households are non",
        "the households are non-exempt",
        NOT_TEXT,
    ),
    "starts-inside-a-word-of-zero-width-parts": (
        "exempt households shall",
        "non\u200bexempt households shall comply",
        NOT_TEXT,
    ),
    # A span holds words.
    "punctuation-only": ("." * 12, "Size 1 ............ $2,152", NO_SPAN),
    "zero-width-only": ("\u200b" * 12, "abc " + "\u200b" * 12 + " def", NO_SPAN),
    "numbers-only": ("$2,152 $2,909 $3,666", "1 $2,152 $2,909 $3,666", NO_SPAN),
    "three-short-words": ("due on the", "payment is due on the 1st day", NO_SPAN),
    "two-words-and-numbers": (
        "Household Size 1 $2,152",
        "Household Size 1 $2,152",
        NO_SPAN,
    ),
}


@pytest.mark.parametrize("name", sorted(SPANS_REFUSED))
def test_span_that_is_not_token_aligned_or_has_no_words_is_refused(on, name):
    span, text, match = SPANS_REFUSED[name]
    with pytest.raises(SplitContentError) as caught:
        plan(
            new={P1: NEW_1, P2: NEW_2_END},
            pairs=with_differences(difference(span=span)),
            texts={P2: text},
        )
    typed(caught.value, CHECK_SPLIT_DECLARED_DIFFERENCE)
    assert [str(issue).split(": ", 1)[-1] for issue in caught.value.issues] == [
        "the declared behaviour difference has no source span"
        if match == NO_SPAN
        else "the source span of the declared behaviour difference is not text "
        f"of the source unit of {P2}"
    ]


SPANS_HELD = {
    "whole-amount": ("the net limit is $1,305", "the net limit is $1,305 dollars"),
    "amount-at-a-sentence-end": (
        "the net limit is $1,305",
        "(the net limit is $1,305.)",
    ),
    "amount-before-a-comma": (
        "the net limit is 1",
        "the net limit is 1, and 305 dollars",
    ),
    "whole-decimal": ("the net rate is 1.5", "the net rate is 1.5 percent"),
    "whole-leading-point": (
        ".5 percent of income",
        "the rate is .5 percent of income",
    ),
    "whole-percent": ("the deduction is 10%", "the deduction is 10% of income"),
    "whole-range": ("households of size 1-2", "households of size 1-2 persons"),
    "whole-space-separated-number": (
        "the net limit is 1 305",
        "the net limit is 1\u2009305 dollars",
    ),
    "number-after-a-word": (
        "please see the table",
        "please see the table 305 dollars",
    ),
    "number-before-a-word-and-a-number": (
        "the net limit is 1",
        "the net limit is 1 or 305 dollars",
    ),
    "number-before-two-commas": (
        "the net limit is 1",
        "the net limit is 1,, 305 dollars",
    ),
    "number-before-a-dash-of-words": (
        "the households are 5",
        "the households are 5 of ten - not more",
    ),
    "word-before-a-dash": (
        "the net limit applies",
        "the net limit applies - 5 dollars more",
    ),
    "word-before-a-number": (
        "the net limit applies",
        "the net limit applies 305 times",
    ),
    "quote-mark-before-a-word": (
        "exempt households shall",
        "the 'exempt households shall' rule",
    ),
    "number-at-the-end-of-the-text": (
        "the net limit is 1,305",
        "the net limit is 1,305",
    ),
    "number-before-a-group-of-four-digits": (
        "the net limit is 1",
        "the net limit is 1 3050 dollars",
    ),
    "number-before-a-second-decimal-group": (
        "the net limit is 1 305",
        "the net limit is 1 305 50 dollars",
    ),
    "number-before-a-year-that-is-no-date": (
        "the rule of paragraph 30",
        "the rule of paragraph 30 2026 households only",
    ),
    "date-with-no-year-before-a-count": (
        "counted through September 30",
        "counted through September 30, 12345 cases",
    ),
    "day-before-a-month-and-a-year": (
        "the limit ends on 30",
        "the limit ends on 30 September 2026 only",
    ),
    "month-before-a-year-with-no-day": (
        "the limit ends in September",
        "the limit ends in September 2026 only",
    ),
    # Two neighbouring numbers that are two numbers: a table row.
    "table-row-before-the-next-row": (
        "Net income size 1 $1,305",
        "Net income size 1 $1,305 2 $1,763",
    ),
    "amount-before-a-footnote-mark": (
        "the net limit is $1,305",
        "the net limit is $1,305 [1] per month",
    ),
    "amount-before-a-spaced-footnote-number": (
        "the net limit is $1,305",
        "the net limit is $1,305 \u00b9 per month",
    ),
    "number-before-a-semicolon-and-a-number": (
        "the net rate is 1",
        "the net rate is 1; 305 percent",
    ),
    "number-before-a-sentence-end-and-a-number": (
        "the net rate is 1",
        "the net rate is 1.\n305 percent",
    ),
    "number-before-a-number-in-brackets": (
        "the net limit is 1",
        "the net limit is 1 (305) dollars",
    ),
    "number-before-a-plus-sign": (
        "the net limit is 1",
        "the net limit is 1 + 305 dollars",
    ),
    "number-before-a-times-sign": (
        "multiply the base by 2",
        "multiply the base by 2 x 305 members",
    ),
    "fraction-before-a-fraction": (
        "the two rates are 1/2",
        "the two rates are 1/2 3/4 of income",
    ),
    "vulgar-fraction-before-a-vulgar-fraction": (
        "the two rates are \u00bd",
        "the two rates are \u00bd \u00be of income",
    ),
    "percent-before-a-group": (
        "the two rates are 10%",
        "the two rates are 10% 305 of income",
    ),
    "group-at-the-start-of-the-text": (
        "305 households get the limit",
        "305 households get the limit of 12",
    ),
    "group-after-an-opening-mark": (
        "the net limit is 1",
        "the net limit is 1 (305 dollars)",
    ),
    "whole-hyphenated-word": (
        "non-exempt households shall",
        "non-exempt households shall comply",
    ),
    "quoted-words": ("exempt households shall", "'exempt households shall' comply"),
    "full-width-text": (
        "the net limit is 1,305",
        "the net limit is \uff11\uff0c\uff13\uff10\uff15 dollars",
    ),
    "zero-width-and-no-break-space-in-the-text": (
        "limit ends on September",
        "The limit ends\u00a0on Sep\u200btember 30, 2026.",
    ),
    "second-occurrence-is-aligned": (
        "the net limit is 1",
        "the net limit is 1,305 or the net limit is 1 dollar",
    ),
}


@pytest.mark.parametrize("name", sorted(SPANS_HELD))
def test_span_from_token_boundary_to_token_boundary_is_admitted(on, name):
    span, text = SPANS_HELD[name]
    made = plan(
        new={P1: NEW_1, P2: NEW_2_END},
        pairs=with_differences(difference(span=span)),
        texts={P2: text},
    )
    assert made.differences["gross_limit"][0]["source_span"] == span


# --- No definition witness: every pair needs a case (review rounds 5 and 6) ------

SIBLING = f"imports:\n  - {T}/page-1\n"
STATUTE = "imports:\n  - us:statutes/7/2014\n"
TABLE = "values:\n          1: 100\n          2: 200\n"
PARAMETER = {"kind": "parameter", "dtype": "Money"}


def _unasserted(
    old_limit="2152 + 5",
    new_limit=None,
    *,
    old_head="",
    p1_head="",
    p2_head="",
    old_inputs=("size",),
    p1_inputs=("size",),
    p2_inputs=("size",),
    old_keys=None,
    new_keys=None,
    extra=(),
    old_body=None,
    new_body=None,
    differences=(),
    third=None,
):
    """No case asserts the old limit; page 2 states it as ``separate_limit``.

    ``old_body`` and ``new_body`` replace the formula line of the limit.
    """
    old_keys = MONEY if old_keys is None else old_keys
    new_keys = old_keys if new_keys is None else new_keys
    steps = (
        rule("net_step", "459", kind="parameter", dtype="Money"),
        rule("net_limit", "1305 + max(size - 1, 0) * net_step", **MONEY),
    )
    old = module(*steps, rule("gross_limit", "X", **old_keys), inputs=old_inputs)
    new_1 = module(*steps, inputs=p1_inputs)
    new_2 = module(rule("separate_limit", "X", **new_keys), *extra, inputs=p2_inputs)
    new_limit = old_limit if new_limit is None else new_limit
    old_body = f"formula: {json.dumps(old_limit)}\n" if old_body is None else old_body
    if new_body is None:
        new_body = (
            f"formula: {json.dumps(new_limit)}\n" if old_limit != "X" else old_body
        )
    line = b'formula: "X"\n'
    assert old.count(line) == 1 and new_2.count(line) == 1
    arguments = {
        "old": old_head.encode() + old.replace(line, old_body.encode()),
        "cases": (
            f"- name: one\n  period: 2026-01\n  input:\n    {T}#input.size: 1\n"
            f"  output:\n    {T}#net_limit: 1305\n"
        ).encode(),
        "new": {
            P1: p1_head.encode() + new_1,
            P2: p2_head.encode() + new_2.replace(line, new_body.encode()),
        },
        "pairs": [{**PAIRS[0], "differences": list(differences)}]
        if differences
        else PAIRS,
    }
    if differences:
        arguments["texts"] = {P2: "The limit applies per person and per year."}
    if third is not None:
        # A third new module: (text before the module, rule name, inputs).
        head, stated, inputs = third
        arguments["new"][P3] = head.encode() + module(
            rule(stated, "1", kind="parameter", dtype="Count"), inputs=inputs
        )
    return arguments


def _per(*keys):
    return difference("interface", keys, "applies per person and per year")


def _needs_a_case(arguments):
    with pytest.raises(SplitContentError) as caught:
        plan(**arguments)
    typed(caught.value, CHECK_SPLIT_VALUE_PROOF)
    assert [(issue.subject.rule, str(issue)) for issue in caught.value.issues] == [
        (
            "gross_limit",
            "the declared pair of gross_limit has no witness: no case of "
            f"{OLD_TEST} asserts it with a value, for a period in a version of "
            "the rule",
        )
    ]
    # The same pair with a case that asserts it is planned.
    with_case = dict(arguments)
    with_case["cases"] += f"    {T}#gross_limit: 2157\n".encode()
    assert plan(**with_case).witnesses == {"gross_limit": ("asserted", ("0:one",))}


def _redefined(arguments, path, old, new):
    assert arguments["new"][path].count(old) == 1
    arguments["new"][path] = arguments["new"][path].replace(old, new)
    return arguments


DEFINITION_WITNESS = {
    # Round 6: equal text of the pair, and something that it reads changed.
    "read-rule-of-another-new-module-has-another-definition": _redefined(
        _unasserted("2152 + net_step", p2_head=SIBLING), P1, b'"459"', b'"999"'
    ),
    "read-rule-of-the-same-module-has-another-definition": _redefined(
        _unasserted(
            "2152 + bonus",
            extra=(rule("bonus", "5", kind="parameter", dtype="Money"),),
        ),
        P2,
        b'formula: "5"',
        b'formula: "6"',
    ),
    "module-block-differs": _redefined(
        _unasserted("2152 + size"),
        P2,
        b"format: rulespec/v1\n",
        b"module:\n  default_entity: Person\n  period: Year\nformat: rulespec/v1\n",
    ),
    "format-and-entities-differ": _redefined(
        _unasserted("2152 + size"),
        P2,
        b"format: rulespec/v1\n",
        b"format: rulespec/v2\nentities:\n  - name: Household\n",
    ),
    "imported-new-module-declares-the-input-otherwise": _redefined(
        _unasserted("2152 + size", p2_head=SIBLING),
        P1,
        b"dtype: Count",
        b"dtype: Money",
    ),
    "no-name": _unasserted(),
    "input-with-the-same-declaration": _unasserted("2152 + size"),
    "rule-of-the-same-module": _unasserted(
        "2152 + bonus",
        extra=(rule("bonus", "5", kind="parameter", dtype="Money"),),
        old_head="",
    ),
    "rule-of-a-new-module-that-is-imported-whole": _unasserted(
        "2152 + net_step", p2_head=SIBLING
    ),
    "name-of-neither-side-with-equal-imports": _unasserted(
        "2152 + ext", old_head=STATUTE, p2_head=STATUTE
    ),
    "new-modules-that-import-each-other": _unasserted(
        "2152 + net_step",
        p1_head=f"imports:\n  - {T}/page-2\n",
        p2_head=SIBLING,
    ),
    "values-in-another-order": _unasserted(
        "X",
        old_keys=PARAMETER,
        old_body="values:\n          1: 100\n          2: 200\n",
        new_body="values:\n          2: 200\n          1: 100\n",
    ),
    "table-indexed-by-an-input-with-the-same-declaration": _unasserted(
        "X", old_keys={**PARAMETER, "indexed_by": "size"}, old_body=TABLE
    ),
    "number-as-a-formula": _unasserted("X", old_body="formula: 757\n"),
    "one-symbol-of-a-new-module-is-imported": _unasserted(
        p2_head=f"imports:\n  - {T}/page-1#net_step\n"
    ),
    "proof-atoms-that-name-a-rule": _unasserted(
        old_keys={**MONEY, "metadata": "{proof: {claim: net_limit}}"}
    ),
    "new-module-that-is-not-reached-has-another-import": _unasserted(
        "2152 + ext", third=(STATUTE, "page_3_note", ())
    ),
}
# The same-module rule exists in the old module too.
DEFINITION_WITNESS["rule-of-the-same-module"]["old"] = DEFINITION_WITNESS[
    "rule-of-the-same-module"
]["old"].replace(
    b"rules:\n",
    b"rules:\n" + rule("bonus", "5", kind="parameter", dtype="Money").encode() + b"\n",
)


@pytest.mark.parametrize("name", sorted(DEFINITION_WITNESS))
def test_equal_definition_is_no_witness(on, name):
    # Six review rounds each found equal text that is another thing on the
    # new side. Equal text is no witness; only a case is.
    _needs_a_case(DEFINITION_WITNESS[name])


def _other_input(arguments, path, declaration):
    arguments["new"][path] = arguments["new"][path].replace(
        b"  - name: size\n    dtype: Count\n",
        b"  - name: size\n" + declaration,
    )
    return arguments


NO_DEFINITION_WITNESS = {
    # Another text.
    "another-number": _unasserted("2152 + 5", "2153 + 5"),
    "another-spelling-of-a-number": _unasserted("2152 + 5", "2152 + 5.0"),
    "read-of-a-renamed-rule": _unasserted(
        "2152 + net_step",
        "2152 + step",
        extra=(rule("step", "459", kind="parameter", dtype="Money"),),
    ),
    "values-with-a-key-of-another-type": _unasserted(
        "X",
        old_keys=PARAMETER,
        old_body="values:\n          1: 100\n",
        new_body="values:\n          '1': 100\n",
    ),
    # Nothing is stated.
    "formula-with-no-value": _unasserted("X", old_body="formula: null\n"),
    "blank-formula": _unasserted("X", old_body="formula: '  '\n"),
    "formula-that-is-a-mapping": _unasserted(
        "X", old_body="formula:\n          formula: '2152 + 5'\n"
    ),
    "formula-that-is-a-truth-value": _unasserted("X", old_body="formula: true\n"),
    "values-with-no-entry": _unasserted("X", old_body="values: {}\n"),
    "values-with-no-value": _unasserted("X", old_body="values: null\n"),
    "values-that-are-text": _unasserted("X", old_body="values: text\n"),
    "formula-with-empty-values": _unasserted(
        "X", old_body="formula: '5'\n        values: {}\n"
    ),
    "no-formula-and-no-values": _unasserted("X", old_body="note: x\n"),
    # A name that is another thing on the new side.
    "old-rule-is-an-input-of-the-new-module": _unasserted(
        "X",
        old_keys={**PARAMETER, "indexed_by": "net_step"},
        old_body=TABLE,
        p2_inputs=("size", "net_step"),
        p2_head=SIBLING,
    ),
    "old-rule-is-an-input-of-another-new-module": _unasserted(
        "2152 + net_step", p2_head=SIBLING, third=("", "page_3_note", ("net_step",))
    ),
    "old-rule-of-a-new-module-that-is-not-imported": _unasserted("2152 + net_step"),
    "old-rule-of-a-new-module-imported-by-one-symbol": _unasserted(
        "2152 + net_step", p2_head=f"imports:\n  - {T}/page-1#net_step\n"
    ),
    "old-rule-of-a-new-module-beside-another-import": _unasserted(
        "2152 + net_step",
        old_head=STATUTE,
        p2_head=STATUTE + f"  - {T}/page-1\n",
    ),
    "old-input-is-a-new-rule": _unasserted(
        "X",
        old_keys={**PARAMETER, "indexed_by": "size"},
        old_body=TABLE,
        p1_inputs=(),
        p2_inputs=(),
        extra=(rule("size", "7", kind="parameter", dtype="Count"),),
    ),
    "old-input-is-a-rule-of-another-new-module": _unasserted(
        "2152 + ext",
        old_inputs=("size", "ext"),
        p2_inputs=("size", "ext"),
        third=("", "ext", ()),
    ),
    "old-input-is-not-declared-in-the-new-module": _unasserted(
        "2152 + size", p2_inputs=()
    ),
    "old-input-is-declared-in-another-new-module-only": _unasserted(
        "2152 + size", p2_inputs=(), p2_head=SIBLING
    ),
    "old-input-with-another-declaration": _other_input(
        _unasserted("2152 + size"),
        P2,
        b"    dtype: Money\n    entity: Person\n    period: Year\n",
    ),
    "name-of-neither-old-kind-is-a-new-input": _unasserted(
        "2152 + ext", p2_inputs=("size", "ext")
    ),
    "name-of-neither-old-kind-is-an-input-of-another-new-module": _unasserted(
        "2152 + ext", p1_inputs=("size", "ext")
    ),
    "name-of-neither-old-kind-is-a-new-rule": _unasserted(
        "2152 + max(size, 1)",
        extra=(rule("max", "7", kind="parameter", dtype="Count"),),
    ),
    "undeclared-old-name-is-a-new-input": _unasserted("2152 + size", old_inputs=()),
    "name-in-a-version-key": _unasserted(
        "X",
        old_body='formula: "5"\n        when: "net_step > 1"\n',
        p2_inputs=("size", "net_step"),
    ),
    "name-in-text-under-values": _unasserted(
        "X",
        old_keys=PARAMETER,
        old_body='values:\n          a: "net_step + 1"\n',
        p2_inputs=("size", "net_step"),
    ),
    "name-in-a-key-under-values": _unasserted(
        "X",
        old_keys=PARAMETER,
        old_body="values:\n          net_step: 1\n",
        p2_inputs=("size", "net_step"),
    ),
    "name-in-a-formula-nested-under-values": _unasserted(
        "X",
        old_keys=PARAMETER,
        old_body='values:\n          a:\n            formula: "net_step + 1"\n',
        p2_inputs=("size", "net_step"),
    ),
    "name-in-a-string-literal": _unasserted(
        "2152 + len('net_step')", p2_inputs=("size", "net_step")
    ),
    "name-beside-a-number": _unasserted(
        "2152 + 2e3",
        extra=(rule("e3", "7", kind="parameter", dtype="Count"),),
    ),
    "name-in-full-width-letters": _unasserted(
        "2152 + \uff4e\uff45\uff54_step", p2_inputs=("size", "net_step")
    ),
    "name-in-a-rule-key": _unasserted(
        "2152 + 5",
        old_keys={**MONEY, "unit": "net_step"},
        p2_inputs=("size", "net_step"),
    ),
    "name-in-the-metadata": _unasserted(
        "2152 + 5",
        old_keys={**MONEY, "metadata": "{scope: net_step}"},
        p2_inputs=("size", "net_step"),
    ),
    # Imports that a name can resolve through.
    "another-import": _unasserted(
        "2152 + ext",
        old_head=STATUTE,
        p2_head="imports:\n  - us:statutes/9/9999\n",
    ),
    "import-added": _unasserted("2152 + ext", p2_head=STATUTE),
    "import-removed": _unasserted("2152 + ext", old_head=STATUTE),
    "imports-in-another-order": _unasserted(
        "2152 + ext",
        old_head=STATUTE + "  - us:statutes/9/9999\n",
        p2_head="imports:\n  - us:statutes/9/9999\n  - us:statutes/7/2014\n",
    ),
    "old-input-now-resolved-by-an-import": _unasserted(
        "2152 + ext",
        old_inputs=("size", "ext"),
        p2_head="imports:\n  - us:statutes/9/9999\n",
    ),
    "import-of-an-imported-new-module": _unasserted(
        "2152 + ext", p1_head=STATUTE, p2_head=SIBLING
    ),
    "import-of-a-new-module-that-is-reached-through-another": _unasserted(
        "2152 + ext",
        p1_head=f"imports:\n  - {T}/page-3\n",
        p2_head=SIBLING,
        third=(STATUTE, "page_3_note", ()),
    ),
    "old-imports-that-are-not-a-list-of-text": _unasserted(
        "2152 + ext", old_head="imports:\n  a: 1\n", p2_head="imports:\n  a: 1\n"
    ),
    "new-imports-that-are-not-a-list-of-text": _unasserted(
        "2152 + ext", p2_head="imports:\n  - 1\n"
    ),
    "imports-of-an-imported-new-module-that-are-not-a-list": _unasserted(
        "2152 + ext", p1_head="imports: text\n", p2_head=SIBLING
    ),
    # A declared difference always needs a case.
    "declared-entity": _unasserted(
        "2152 + size",
        new_keys={**MONEY, "entity": "Person"},
        differences=[_per("entity")],
    ),
    "declared-period": _unasserted(
        "2152 + size",
        new_keys={**MONEY, "period": "Year"},
        differences=[_per("period")],
    ),
    "declared-unit": _unasserted(
        "2152 + size", new_keys={**MONEY, "unit": "EUR"}, differences=[_per("unit")]
    ),
    "declared-dtype": _unasserted(
        "2152 + size", new_keys={**MONEY, "dtype": "Rate"}, differences=[_per("dtype")]
    ),
    "declared-indexed-by": _unasserted(
        "X",
        old_keys={**PARAMETER, "indexed_by": "size"},
        new_keys={**PARAMETER, "indexed_by": "net_step"},
        old_body=TABLE,
        p2_head=SIBLING,
        differences=[_per("indexed_by")],
    ),
}


# These shapes state a name as a rule of one new module and as an input of
# another. The move map refuses them before any witness is read (review
# round 8 of the split content, F5), with or without an asserting case.
RULE_AND_INPUT_ACROSS_NEW_MODULES = frozenset(
    {
        "name-in-a-formula-nested-under-values",
        "name-in-a-key-under-values",
        "name-in-a-rule-key",
        "name-in-a-string-literal",
        "name-in-a-version-key",
        "name-in-full-width-letters",
        "name-in-text-under-values",
        "name-in-the-metadata",
        "old-input-is-a-rule-of-another-new-module",
        "old-rule-is-an-input-of-another-new-module",
        "old-rule-is-an-input-of-the-new-module",
    }
)


def _rule_and_input_refused(arguments):
    for with_case in (False, True):
        current = dict(arguments)
        if with_case:
            current["cases"] += f"    {T}#gross_limit: 2157\n".encode()
        with pytest.raises(SplitContentError) as caught:
            plan(**current)
        typed(caught.value, CHECK_SPLIT_MOVE_MAP)
        assert any(
            "is declared as an input by" in str(issue)
            and "a split states a name as a rule or as an input" in str(issue)
            for issue in caught.value.issues
        )


# The same shapes without the rule-and-input clash still reach the witness
# rule: each needs an asserting case (confirm review round 9).
_PAGE_3_HEAD = f"imports:\n  - {T}/page-3\n"
NO_DEFINITION_WITNESS_WITHOUT_A_CLASH = {
    "old-input-is-a-rule-of-another-new-module-read-not-declared": _unasserted(
        "2152 + ext", old_inputs=("size", "ext"), third=("", "ext", ())
    ),
    "old-input-is-a-rule-of-another-new-module-imported": _unasserted(
        "2152 + ext",
        old_inputs=("size", "ext"),
        p2_head=_PAGE_3_HEAD,
        third=("", "ext", ()),
    ),
    "name-in-the-metadata": _unasserted(
        "2152 + 5", old_keys={**MONEY, "metadata": "{scope: net_step}"}
    ),
    "name-in-the-metadata-with-the-sibling-import": _unasserted(
        "2152 + 5",
        old_keys={**MONEY, "metadata": "{scope: net_step}"},
        p2_head=SIBLING,
    ),
    "name-in-a-rule-key": _unasserted(
        "2152 + 5", old_keys={**MONEY, "unit": "net_step"}
    ),
    "name-in-a-string-literal": _unasserted("2152 + len('net_step')"),
    "name-in-a-key-under-values": _unasserted(
        "X", old_keys=PARAMETER, old_body="values:\n          net_step: 1\n"
    ),
    "old-rule-indexed-by-with-the-sibling-import": _unasserted(
        "X",
        old_keys={**PARAMETER, "indexed_by": "net_step"},
        old_body=TABLE,
        p2_head=SIBLING,
    ),
}


@pytest.mark.parametrize("name", sorted(NO_DEFINITION_WITNESS_WITHOUT_A_CLASH))
def test_pair_without_a_clash_that_no_case_asserts_needs_a_case(on, name):
    _needs_a_case(NO_DEFINITION_WITNESS_WITHOUT_A_CLASH[name])


@pytest.mark.parametrize("name", sorted(NO_DEFINITION_WITNESS))
def test_pair_that_no_case_asserts_needs_a_case(on, name):
    if name in RULE_AND_INPUT_ACROSS_NEW_MODULES:
        _rule_and_input_refused(NO_DEFINITION_WITNESS[name])
    else:
        _needs_a_case(NO_DEFINITION_WITNESS[name])


def test_there_is_one_witness_kind():
    assert value.WITNESS_DIRECT == "asserted"
    assert not hasattr(value, "WITNESS_DEFINITION")
    assert "equal definition and names" not in Path(value.__file__).read_text()


@pytest.mark.parametrize("side", ["old", P1, P2])
def test_module_with_a_rule_and_an_input_of_one_name_is_refused(on, side):
    arguments = _unasserted("2152 + net_step", p2_head=SIBLING)
    clash = b"inputs:\n  - name: net_step\n    dtype: Count\n"
    if side == "old":
        arguments["old"] = arguments["old"].replace(b"inputs:\n", clash)
        path = OLD
    elif side == P1:
        arguments["new"][P1] = arguments["new"][P1].replace(b"inputs:\n", clash)
        path = P1
    else:
        arguments["new"][P2] = arguments["new"][P2].replace(
            b"inputs:\n", b"inputs:\n  - name: separate_limit\n    dtype: Count\n"
        )
        path = P2
    name = "separate_limit" if side == P2 else "net_step"
    with pytest.raises(SplitContentError) as caught:
        plan(**arguments)
    typed(caught.value, CHECK_SPLIT_DECLARED_PAIR)
    assert [
        (issue.subject.module, str(issue).split(": ", 1)[-1])
        for issue in caught.value.issues
    ] == [
        (
            path,
            f"{path} states {name} as a rule and as an input; a read of the name "
            "is not one thing",
        )
    ]


# --- A case that proves nothing is no witness (review round 7) ------------------


def _asserting(value="2157", period="2026-01", until=None):
    arguments = _unasserted()
    if until:
        for key, path in (("old", None), ("new", P2)):
            raw = arguments[key] if path is None else arguments[key][path]
            line = b'        formula: "2152 + 5"\n'
            assert raw.count(line) == 1
            raw = raw.replace(line, f"        effective_to: {until}\n".encode() + line)
            if path is None:
                arguments[key] = raw
            else:
                arguments[key][path] = raw
    head = "- name: two\n" + (f"  period: {period}\n" if period else "")
    arguments["cases"] += (
        f"{head}  input:\n    {T}#input.size: 1\n"
        f"  output:\n    {T}#gross_limit: {value}\n"
    ).encode()
    return arguments


NO_PROOF = {
    "no-value": _asserting("null"),
    "tilde": _asserting("~"),
    "empty-list": _asserting("[]"),
    "empty-mapping": _asserting("{}"),
    "empty-text": _asserting("''"),
    "blank-text": _asserting("'  '"),
    "list": _asserting("[2157]"),
    "mapping-with-a-tolerance": _asserting("{value: 2157, tolerance: 1000000}"),
    "no-period": _asserting(period=None),
    "period-with-no-value": _asserting(period="null"),
    "period-before-the-version": _asserting(period="1900-01"),
    "month-before-the-first-day": _asserting(period="2025-09"),
    "year-that-starts-before-the-version": _asserting(period="2025"),
    "day-before-the-version": _asserting(period="2025-09-30"),
    "month-after-the-end": _asserting(period="2026-10", until="2026-09-30"),
    "year-that-ends-after-the-end": _asserting(period="2026", until="2026-09-30"),
    "month-that-ends-after-the-end": _asserting(period="2026-09", until="2026-09-15"),
    "period-that-is-no-date": _asserting(period="2026-13"),
    "period-in-another-form": _asserting(period="2026-Q1"),
    "period-that-is-a-truth-value": _asserting(period="true"),
    "period-that-is-a-time": _asserting(period="2026-01-01T00:00:00"),
    "mapping-with-no-kind": _asserting(period="{start: 2026-01-01, end: 2026-01-31}"),
    "mapping-with-another-key": _asserting(
        period="{period_kind: month, start: 2026-01-01, end: 2026-01-31, x: 1}"
    ),
    "mapping-with-a-kind-that-is-no-text": _asserting(
        period="{period_kind: 1, start: 2026-01-01, end: 2026-01-31}"
    ),
    "mapping-that-ends-before-it-starts": _asserting(
        period="{period_kind: month, start: 2026-01-31, end: 2026-01-01}"
    ),
    "mapping-with-a-month-as-its-start": _asserting(
        period="{period_kind: month, start: 2026-01, end: 2026-01-31}"
    ),
    "mapping-with-a-month-as-its-end": _asserting(
        period="{period_kind: month, start: 2026-01-01, end: 2026-01}"
    ),
    "mapping-with-no-end": _asserting(
        period="{period_kind: month, start: 2026-01-01, end: null}"
    ),
    "mapping-that-starts-before-the-version": _asserting(
        period="{period_kind: month, start: 2025-09-30, end: 2025-10-31}"
    ),
    "mapping-that-ends-after-the-end": _asserting(
        period="{period_kind: month, start: 2026-09-01, end: 2026-10-01}",
        until="2026-09-30",
    ),
    "end-date-that-is-a-period-mapping": _asserting(
        until="{period_kind: tax_year, start: 2026-01-01, end: 2026-12-31}"
    ),
    "end-date-that-is-no-date": _asserting(until="never"),
}


@pytest.mark.parametrize("name", sorted(NO_PROOF))
def test_case_that_proves_nothing_is_no_witness(on, name):
    with pytest.raises(SplitContentError) as caught:
        plan(**NO_PROOF[name])
    typed(caught.value, CHECK_SPLIT_VALUE_PROOF)
    assert [str(issue) for issue in caught.value.issues] == [
        f"the declared pair of gross_limit has no witness: no case of {OLD_TEST} "
        "asserts it with a value, for a period in a version of the rule"
    ]


PROOF = {
    "end-date-with-no-value": _asserting(until="null"),
    "number": _asserting(),
    "zero": _asserting("0"),
    "decimal": _asserting("2157.5"),
    "truth-value": _asserting("false"),
    "text": _asserting("'2157'"),
    "first-month": _asserting(period="2025-10"),
    "first-day": _asserting(period="2025-10-01"),
    "whole-year": _asserting(period="2026"),
    "last-month": _asserting(period="2026-09", until="2026-09-30"),
    "last-day": _asserting(period="2026-09-30", until="2026-09-30"),
    "mapping-period": _asserting(
        period="{period_kind: month, start: 2026-01-01, end: 2026-01-31}"
    ),
    "mapping-period-with-text-days": _asserting(
        period="{period_kind: tax_year, start: '2026-01-01', end: '2026-12-31'}"
    ),
    "mapping-period-with-a-name": _asserting(
        period="{period_kind: custom, name: q, start: 2025-10-01, end: 2025-12-31}"
    ),
    "mapping-period-to-the-last-day": _asserting(
        period="{period_kind: month, start: 2026-09-01, end: 2026-09-30}",
        until="2026-09-30",
    ),
}


@pytest.mark.parametrize("name", sorted(PROOF))
def test_case_with_a_value_at_a_date_of_the_rule_is_a_witness(on, name):
    assert plan(**PROOF[name]).witnesses == {"gross_limit": ("asserted", ("1:two",))}


def test_one_proving_case_beside_one_that_proves_nothing_is_the_witness(on):
    arguments = _asserting("null")
    arguments["cases"] += (
        f"- name: three\n  period: 2026-02\n  input:\n    {T}#input.size: 1\n"
        f"  output:\n    {T}#gross_limit: 2157\n"
    ).encode()
    assert plan(**arguments).witnesses == {"gross_limit": ("asserted", ("2:three",))}


# --- An old rule that no old case asserts (owner decision of 2026-12-17) ----------

P2_TEST = "us/policies/usda/snap/standards/page-2.test.yaml"
T2 = "us:policies/usda/snap/standards/page-2"
# The old module with a rule that no old case asserts.
OLD_EXTRA = (
    OLD_MODULE
    + (rule("extra_step", "99", kind="parameter", dtype="Money") + "\n").encode()
)


def new_2_extra(formula="100", name="added_amount", lines=(), **keys):
    """Page 2 with one more rule (a Money parameter unless ``keys`` say
    another thing), and ``lines`` in its one version."""
    keys = {"kind": "parameter", "dtype": "Money", **keys}
    text = rule(name, formula, **keys)
    for line in lines:
        text = text.replace("        formula:", f"        {line}\n        formula:")
    made = NEW_2.replace(b"inputs:", (text + "\ninputs:").encode())
    assert made != NEW_2
    return made


# Page 2 states it under another name and with another amount.
NEW_2_EXTRA = new_2_extra()
UNASSERTED_SPAN = "Extra Member Amount $100"
EXTRA_SOURCE = (
    SOURCE
    + " "
    + UNASSERTED_SPAN
    + " (30 percent of the 1,000.50 base amount) or sizes 1-2 only"
)
EXTRA_TEXTS = {P2: EXTRA_SOURCE}


def unasserted(span=UNASSERTED_SPAN, reason="the source states it", **keys):
    return {
        "kind": "unasserted_old_rule",
        "keys": [],
        "reason": reason,
        "source_span": span,
        **keys,
    }


EXTRA_PAIR = {
    "old": "extra_step",
    "module": P2,
    "name": "added_amount",
    "differences": [unasserted()],
}
EXTRA_REMOVAL = {"old": "extra_step", "module": P2, "differences": [unasserted()]}


def new_case(
    name="added", period="2026-01", value_="100", ref=f"{T2}#added_amount", inputs=""
):
    head = f"- name: {name}\n" + (f"  period: {period}\n" if period else "")
    return (f"{head}{inputs}  output:\n    {ref}: {value_}\n").encode()


NEW_CASES = new_case()
PASS_NEW_SIDE = {P2: {"file_error": None, "cases": {"0:added": "pass"}}}


def extra_plan(**keys):
    arguments = {
        "old": OLD_EXTRA,
        "new": {P1: NEW_1, P2: NEW_2_EXTRA},
        "pairs": [PAIRS[0], EXTRA_PAIR],
        "texts": EXTRA_TEXTS,
        "tests": {P2: NEW_CASES},
        **keys,
    }
    return plan(**arguments)


def extra_refused(match, check=CHECK_SPLIT_DECLARED_DIFFERENCE, **keys):
    with pytest.raises(SplitContentError, match=match) as caught:
        extra_plan(**keys)
    return typed(caught.value, check)


def test_unasserted_old_rule_is_replaced_under_a_declared_difference(on):
    made = extra_plan()
    assert made.pairs == (
        ("extra_step", P2, "added_amount"),
        ("gross_limit", P2, "separate_limit"),
    )
    assert made.witnesses == {
        "extra_step": ("asserted on the new side only", ("0:added",)),
        "gross_limit": ("asserted", ("0:one", "1:three")),
    }
    assert made.new_cases == {P2: ("0:added",)}
    assert made.sources[P2_TEST] == content._sha256(NEW_CASES)
    assert made.source_texts == {P2: content._sha256(EXTRA_SOURCE.encode())}
    record = value.value_proof_record(
        made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, PASS_NEW_SIDE
    )
    assert record["schema"].endswith("/v4")
    assert record["new_side"] == {
        P2: {"cases": ["0:added"], "sha256": content._sha256(NEW_CASES)}
    }
    by_old = {item["old"]: item for item in record["pairs"]}
    assert by_old["gross_limit"]["class"] == "asserted_old_rule"
    pair = by_old["extra_step"]
    assert pair["class"] == "unasserted_old_rule"
    assert pair["witness"] == "asserted on the new side only"
    assert pair["cases"] == ["0:added"]
    # Both definitions whole, side by side, for the reviewer.
    (stated,) = pair["differences"]
    assert stated["kind"] == "unasserted_old_rule" and stated["keys"] == []
    assert stated["reason"] == "the source states it"
    assert stated["source_span"] == UNASSERTED_SPAN
    assert stated["before"]["name"] == "extra_step"
    assert stated["before"]["dtype"] == "Money"
    assert stated["before"]["versions"][0]["formula"] == "99"
    assert stated["after"]["name"] == "added_amount"
    assert stated["after"]["dtype"] == "Money"
    assert stated["after"]["versions"][0]["formula"] == "100"
    json.dumps(record)


def test_undeclared_unasserted_rule_is_still_a_lost_rule(on):
    # Nothing is inferred: without the declaration the split loses the rule.
    with pytest.raises(
        SplitContentError, match="extra_step .* a split loses no rule"
    ) as caught:
        extra_plan(pairs=PAIRS)
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)


def test_unasserted_pair_without_the_class_has_no_witness(on):
    # The same pair as a plain pair is not admitted: no old case asserts it.
    plain = {key: EXTRA_PAIR[key] for key in ("old", "module", "name")}
    new_2 = NEW_2.replace(
        b"inputs:",
        (
            rule("added_amount", "99", kind="parameter", dtype="Money") + "\ninputs:"
        ).encode(),
    )
    extra_refused(
        "the declared pair of extra_step has no witness",
        CHECK_SPLIT_VALUE_PROOF,
        new={P1: NEW_1, P2: new_2},
        pairs=[PAIRS[0], plain],
    )


ASSERTING_OLD = (
    OLD_CASES
    + (
        f"- name: extra\n  period: 2026-01\n  output:\n    {T}#extra_step: 99\n"
    ).encode()
)


def test_class_is_refused_when_an_old_case_asserts_the_rule(on):
    # Not a way around a witness.
    error = extra_refused(
        "extra_step is declared as unasserted_old_rule, and a case of .* names it "
        r"in its output \(2:extra\)",
        cases=ASSERTING_OLD,
    )
    assert [issue.subject.rule for issue in error.issues] == ["extra_step"]


def _naming(value_="99", period="period: 2026-01\n  "):
    return (
        OLD_CASES
        + (f"- name: extra\n  {period}output:\n    {T}#extra_step: {value_}\n").encode()
    )


# Review round 6: a case that names the rule is a case of the rule, also
# when its period or its value has a form that proves nothing.
NAMING_OLD = {
    "no-value": _naming("null"),
    "list-value": _naming("[99]"),
    "mapping-value": _naming("{value: 99}"),
    "empty-text": _naming("''"),
    "mapping-period": _naming(
        period="period: {period_kind: month, start: '2026-01-01', end: '2026-01-31'}\n  "
    ),
    "period-that-is-a-time": _naming(period="period: 2026-01-15T00:00:00\n  "),
    "period-before-the-version": _naming(period="period: 1999-01\n  "),
    "period-in-another-form": _naming(period="period: 2026-Q1\n  "),
    "no-period": _naming(period=""),
}


@pytest.mark.parametrize("name", sorted(NAMING_OLD))
def test_class_is_refused_when_an_old_case_names_the_rule(on, name):
    error = extra_refused(
        "extra_step is declared as unasserted_old_rule, and a case of .* names it "
        r"in its output \(2:extra\); the pair is proven by a case of the old module",
        cases=NAMING_OLD[name],
    )
    assert [issue.subject.rule for issue in error.issues] == ["extra_step"]


def test_parameter_that_only_feeds_an_asserted_output_counts_as_unasserted(on):
    # Decision B: net_step is read by net_limit, which the old cases assert
    # only for size 1 (a dead read). No old case names net_step, so the
    # class applies; the translated case still runs on the new side.
    new_1 = NEW_1.replace(b"net_step", b"net_extra").replace(b'"459"', b'"460"')
    pair = {
        "old": "net_step",
        "module": P1,
        "name": "net_extra",
        "differences": [unasserted(span="Each Net Member $460")],
    }
    made = plan(
        new={P1: new_1, P2: NEW_2},
        pairs=[PAIRS[0], pair],
        texts={P1: "Table 1: Each Net Member $460"},
        tests={P1: new_case(ref=f"{T}/page-1#net_extra", value_="460")},
    )
    assert made.witnesses["net_step"] == (
        "asserted on the new side only",
        ("0:added",),
    )
    assert made.cases[P1] == ("0:one",)


# --- Decision A: the class changes the formula or the values only ---------------

OTHER_RULE = {
    "dtype": ({"dtype": "Count"}, "the interface differs \\(dtype\\)"),
    "entity": ({"entity": "Household"}, "the interface differs \\(entity\\)"),
    "unit": ({"unit": "USD"}, "the interface differs \\(unit\\)"),
    "period": ({"period": "Month"}, "the interface differs \\(period\\)"),
    "kind": ({"kind": "derived"}, "the interface differs \\(kind\\)"),
    "indexed-by": ({"indexed_by": "size"}, "the interface differs \\(indexed_by\\)"),
    "truth-valued-helper": (
        {
            "formula": True,
            "kind": "derived",
            "dtype": "Boolean",
            "entity": "Household",
            "period": "Month",
        },
        "the interface differs \\(dtype, entity, kind, period\\)",
    ),
    "end-date": (
        {"lines": ("effective_to: '2026-09-30'",)},
        "the version differs \\(effective_to\\)",
    ),
    "end-date-under-another-key": (
        {"lines": ("effective_until: '2026-09-30'",)},
        "the version differs \\(effective_until\\)",
    ),
    "key-with-no-value": (
        {"lines": ("effective_to: null",)},
        "the version differs \\(effective_to\\)",
    ),
}


@pytest.mark.parametrize("name", sorted(OTHER_RULE))
def test_class_refuses_a_new_rule_with_another_interface_or_frame(on, name):
    keys, match = OTHER_RULE[name]
    error = extra_refused(
        match + "; under unasserted_old_rule only the formula or the values differ",
        new={P1: NEW_1, P2: new_2_extra(**keys)},
    )
    assert {issue.subject.rule for issue in error.issues} == {"extra_step"}


def test_class_refuses_a_new_rule_that_begins_at_another_date(on):
    new_2 = new_2_extra().replace(
        b"'2025-10-01'\n        formula: \"100\"",
        b"'2025-11-01'\n        formula: \"100\"",
    )
    assert new_2 != NEW_2_EXTRA
    extra_refused(
        "the version differs \\(effective_from\\); under unasserted_old_rule",
        new={P1: NEW_1, P2: new_2},
        tests={P2: new_case(period="2026-01")},
    )


def test_class_refuses_a_rule_with_two_versions(on):
    two = new_2_extra().replace(
        b'        formula: "100"\n',
        b"        effective_to: '2026-09-30'\n"
        b'        formula: "100"\n'
        b"      - effective_from: '2026-10-01'\n"
        b'        formula: "123456"\n',
    )
    assert two != NEW_2_EXTRA
    extra_refused(
        "added_amount does not have exactly one version",
        CHECK_SPLIT_DECLARED_PAIR,
        new={P1: NEW_1, P2: two},
    )


def test_class_admits_another_formula_of_one_interface_and_frame(on):
    assert extra_plan(new={P1: NEW_1, P2: new_2_extra("100.00")}).witnesses[
        "extra_step"
    ] == ("asserted on the new side only", ("0:added",))


# --- Decision C: the source span holds the new value ----------------------------

SPAN_WITHOUT_THE_VALUE = {
    "another-amount": ("100", "Each Additional Member $757", "100"),
    "a-part-of-a-number": ("75", "Each Additional Member $757", "75"),
    "the-digits-with-another-decimal-part": (
        "1000",
        "30 percent of the 1,000.50 base",
        "1000",
    ),
    "a-rate-beside-a-plain-number": ("0.3", "Extra Member Amount $100", "0.3"),
    "a-percent-read-as-its-hundredfold": (
        "3000",
        "30 percent of the 1,000.50 base",
        "3000",
    ),
    "a-range": ("1", "amount) or sizes 1-2 only", "1"),
    "a-negative-amount": ("-100", "Extra Member Amount $100", "-100"),
    "one-value-of-a-table": (
        None,
        "Household Size 1 $2,152 Each",
        "757",
    ),
}


@pytest.mark.parametrize("name", sorted(SPAN_WITHOUT_THE_VALUE))
def test_class_refuses_a_span_that_does_not_hold_the_new_value(on, name):
    formula, span, absent = SPAN_WITHOUT_THE_VALUE[name]
    new_2 = (
        new_2_extra("0").replace(
            b'        formula: "0"\n',
            b"        values:\n          1: 2152\n          2: 757\n",
        )
        if formula is None
        else new_2_extra(formula)
    )
    error = extra_refused(
        "the source span of the declared unasserted_old_rule difference does not "
        f"hold the value of added_amount \\({absent}\\)",
        new={P1: NEW_1, P2: new_2},
        pairs=[PAIRS[0], {**EXTRA_PAIR, "differences": [unasserted(span=span)]}],
        tests={P2: new_case(value_=formula or "2152")},
    )
    assert [issue.subject.rule for issue in error.issues] == ["extra_step"]


SPAN_WITH_THE_VALUE = {
    "amount-with-a-currency-mark": ("100", UNASSERTED_SPAN),
    "amount-with-a-decimal-part-of-zeros": ("100.00", UNASSERTED_SPAN),
    "number-that-yaml-reads": (100, UNASSERTED_SPAN),
    "amount-with-a-thousands-separator": ("2152", "Household Size 1 $2,152 Each"),
    "amount-with-a-decimal-part": ("1000.5", "30 percent of the 1,000.50 base"),
    "percent-sign-as-a-rate": ("1.65", "Income Limit (165% of Federal Poverty Level)"),
    "percent-sign-as-a-number": ("165", "Income Limit (165% of Federal Poverty Level)"),
    "percent-word-as-a-rate": ("0.30", "30 percent of the 1,000.50 base"),
}


@pytest.mark.parametrize("name", sorted(SPAN_WITH_THE_VALUE))
def test_class_admits_a_span_that_holds_the_new_value(on, name):
    formula, span = SPAN_WITH_THE_VALUE[name]
    made = extra_plan(
        new={P1: NEW_1, P2: new_2_extra(formula)},
        pairs=[PAIRS[0], {**EXTRA_PAIR, "differences": [unasserted(span=span)]}],
        tests={P2: new_case(value_=str(formula))},
    )
    assert made.witnesses["extra_step"][0] == "asserted on the new side only"


def test_class_admits_a_table_when_the_span_holds_every_value(on):
    new_2 = new_2_extra("0").replace(
        b'        formula: "0"\n',
        b"        values:\n          1: 2152\n          2: 757\n",
    )
    old = OLD_EXTRA.replace(
        b'        formula: "99"\n', b"        values:\n          1: 1\n"
    )
    assert old != OLD_EXTRA
    span = "Household Size 1 $2,152 Each Additional Member $757"
    made = extra_plan(
        old=old,
        new={P1: NEW_1, P2: new_2},
        pairs=[PAIRS[0], {**EXTRA_PAIR, "differences": [unasserted(span=span)]}],
    )
    assert made.witnesses["extra_step"][0] == "asserted on the new side only"


NO_NUMBER = {
    "expression": "100 + 0",
    "name": "gross_step",
    "truth-value": True,
    "text": "'a hundred'",
    "number-in-another-spelling": "1e2",
    "number-with-a-sign": "+100",
}


@pytest.mark.parametrize("name", sorted(NO_NUMBER))
def test_class_refuses_a_new_rule_that_states_no_number(on, name):
    extra_refused(
        "added_amount states no number .* such a rule is not replaced under "
        "unasserted_old_rule",
        new={P1: NEW_1, P2: new_2_extra(NO_NUMBER[name])},
    )


@pytest.mark.parametrize(
    "version",
    [
        {"values": {1: 100, 2: "x"}},
        {"values": {1: True}},
        {"values": [100]},
        {"values": {}},
        {"values": 100},
        {"formula": "100", "values": {1: 100}},
        {},
    ],
    ids=repr,
)
def test_definition_of_another_shape_states_no_number(version):
    assert value._stated_numbers({"versions": [version]}) is None
    assert value._stated_numbers({"versions": [{"formula": "100"}] * 2}) is None
    assert value._stated_numbers({"versions": [{"values": {1: {2: 3.5}}}]}) == {
        value.Decimal("3.5")
    }


def test_values_of_a_text_are_read_token_by_token():
    values = value._SourceText(
        "$1,305 or 2,50 and 10% of -7.50 plus 3 percent, 1/2, 1-2, 12a, .5 (USD 40) "
        "then 1 - 2 and 3 / 4 and 6 % of it"
    ).values()
    assert values == [
        (value.Decimal("1305"), 0, False),
        (value.Decimal("10"), 0, True),
        (value.Decimal("-7.50"), 2, False),
        (value.Decimal("3"), 0, True),
    ]


def test_a_full_stop_at_the_start_is_no_label_and_no_date():
    # The look back of a date and of a label stops at the start of the text.
    assert value._SourceText(". 5 members in October").values() == [
        (value.Decimal("5"), 0, False)
    ]
    assert value._SourceText(": 5 members In all").values() == [
        (value.Decimal("5"), 0, False)
    ]


def test_values_of_a_span_are_read_once():
    text = value._span_values("each member pays $100 and $200 as due")
    assert text.values() is text.values()
    assert text.states(value.Decimal("100")) and text.states(value.Decimal("200"))


def test_rate_of_a_percent_is_compared_exactly():
    text = value._span_values("the amount is 1234567890123456789012345678099% of it")
    assert not text.states(value.Decimal("12345678901234567890123456780"))
    assert text.states(value.Decimal("12345678901234567890123456780.99"))
    assert text.states(value.Decimal("1234567890123456789012345678099"))


# Review round 7: a number of the span that is no value does not hold the
# value of the rule. (formula, span, text after the source)
NO_VALUE_TOKEN = {
    "paragraph-marker": (
        "2",
        "under paragraph (2) of this section",
        "A household under paragraph (2) of this section is eligible.",
    ),
    "square-brackets": (
        "2",
        "see note [2] of this table",
        "Then see note [2] of this table.",
    ),
    "list-marker": (
        "2",
        "table. 2. Each added member",
        "End of table. 2. Each added member pays.",
    ),
    "list-marker-with-a-bracket": (
        "2",
        "table; 2) each added member",
        "End of table; 2) each added member pays.",
    ),
    "list-marker-at-the-start": (
        "2",
        "2. Each added member",
        "2. Each added member pays.",
    ),
    "year-of-a-date": ("2025", "effective October 1, 2025 through", ""),
    "day-of-a-date": ("1", "effective October 1, 2025 through", ""),
    "day-before-the-month": (
        "30",
        "ends on 30 september 2026 for",
        "It ends on 30 september 2026 for all.",
    ),
    "year-after-the-month": (
        "2026",
        "ends on 30 september 2026 for",
        "It ends on 30 september 2026 for all.",
    ),
    "day-after-a-short-month": (
        "30",
        "ends on sept. 30, 2026 for",
        "It ends on sept. 30, 2026 for all.",
    ),
    "citation": (
        "273.9",
        "as 7 CFR 273.9 provides for",
        "The limit is as 7 CFR 273.9 provides for households.",
    ),
    "section-sign": (
        "273.9",
        "as in § 273.9 for households",
        "The limit is as in § 273.9 for households.",
    ),
    "page-number": (
        "12",
        "continued on Page 12 of",
        "Table continued on Page 12 of 40.",
    ),
    "row-label": ("1", "Household Size 1 $2,152 Each", ""),
    "more-decimal-digits": (
        "1.3",
        "the factor is 1.300 for each",
        "Here the factor is 1.300 for each member.",
    ),
    "footnote-mark": (
        "1",
        "each member \u00b9 pays the amount",
        "Here each member \u00b9 pays the amount due.",
    ),
    "footnote-mark-on-an-amount": (
        "1001",
        "each member pays $100\u00b9 as due",
        "Here each member pays $100\u00b9 as due.",
    ),
    "range-in-parts": ("1", "for sizes 1 - 2 only", "Applies for sizes 1 - 2 only."),
    "number-without-a-percent": (
        "1.3",
        "the factor is 130 for each",
        "Here the factor is 130 for each member.",
    ),
    "percent-of-the-next-sentence": (
        "0.5",
        "is 50. Percent values are",
        "The amount is 50. Percent values are elsewhere.",
    ),
    "amount-of-the-other-sign": (
        "-5",
        "an amount of $5 dollars",
        "With an amount of $5 dollars.",
    ),
    "number-in-braces": (
        "2",
        "see note {2} of this table",
        "Then see note {2} of this table.",
    ),
    "list-marker-after-a-colon": (
        "5",
        "the items: 5. each member pays",
        "Here the items: 5. each member pays.",
    ),
    "subscript-mark-on-an-amount": (
        "1301",
        "each member pays $130\u2081 as due",
        "Here each member pays $130\u2081 as due.",
    ),
}

# Review round 8: a label whose last part is a full stop, a colon or a
# closing quote, a number before a capitalised word, more signs of a
# section or a paragraph, an outer list marker, a circled or stopped number,
# and a percent with more decimal digits than the value. Each of these was
# a value before. (formula, span, text after the source)
NO_VALUE_TOKEN_R8 = {
    "citation-with-full-stops": (
        "1382",
        "as 42 U.S.C. 1382 provides for",
        "The limit is as 42 U.S.C. 1382 provides for households.",
    ),
    "title-of-a-citation-with-full-stops": (
        "42",
        "as 42 U.S.C. 1382 provides for",
        "The limit is as 42 U.S.C. 1382 provides for households.",
    ),
    "section-of-a-citation-with-full-stops": (
        "273.9",
        "as 7 C.F.R. 273.9 provides for",
        "The limit is as 7 C.F.R. 273.9 provides for households.",
    ),
    "title-of-a-citation": (
        "7",
        "as 7 CFR 273.9 provides for",
        "The limit is as 7 CFR 273.9 provides for households.",
    ),
    "short-form-label": (
        "5",
        "as Sec. 5 of the act provides",
        "The limit is as Sec. 5 of the act provides.",
    ),
    "number-label": (
        "12",
        "see No. 12 of the table",
        "For the limit see No. 12 of the table.",
    ),
    "label-of-two-short-forms": (
        "117",
        "under Pub. L. 117 of the act",
        "It applies under Pub. L. 117 of the act.",
    ),
    "label-with-a-colon": (
        "1",
        "Household Size: 1 member only",
        "Household Size: 1 member only.",
    ),
    "label-in-quotes": (
        "1",
        "the 'Size' 1 member only",
        "It is the 'Size' 1 member only.",
    ),
    "label-in-double-quotes": (
        "1",
        'the "Size" 1 member only',
        'It is the "Size" 1 member only.',
    ),
    "label-in-curly-quotes": (
        "1",
        "the \u2018Size\u2019 1 member only",
        "It is the \u2018Size\u2019 1 member only.",
    ),
    "label-in-curly-double-quotes": (
        "1",
        "the \u201cSize\u201d 1 member only",
        "It is the \u201cSize\u201d 1 member only.",
    ),
    "label-in-guillemets": (
        "1",
        "the \u00abSize\u00bb 1 member only",
        "It is the \u00abSize\u00bb 1 member only.",
    ),
    "label-in-quotes-with-a-colon": (
        "1",
        "the 'Size': 1 member only",
        "It is the 'Size': 1 member only.",
    ),
    "heading-number": (
        "1.3",
        "1.3 Income limits for households",
        "1.3 Income limits for households apply.",
    ),
    "two-section-signs": (
        "273.9",
        "as in \u00a7\u00a7 273.9 for households",
        "The limit is as in \u00a7\u00a7 273.9 for households.",
    ),
    "paragraph-sign": (
        "5",
        "as in \u00b6 5 for households",
        "The limit is as in \u00b6 5 for households.",
    ),
    "list-marker-after-an-outer-marker": (
        "5",
        "(a) 5. each added member",
        "Here (a) 5. each added member pays.",
    ),
    "list-marker-after-an-outer-square-marker": (
        "5",
        "[a] 5. each added member",
        "Here [a] 5. each added member pays.",
    ),
    "circled-number": (
        "1",
        "\u2460 each member pays the amount",
        "\u2460 each member pays the amount due.",
    ),
    "stopped-number": (
        "1",
        "each member \u2488 pays the amount",
        "Here each member \u2488 pays the amount due.",
    ),
    "percent-with-more-decimal-digits": (
        "1.3",
        "the rate is 1.300% of income",
        "Here the rate is 1.300% of income.",
    ),
    "rate-with-more-decimal-digits": (
        "0.013",
        "the rate is 1.300% of income",
        "Here the rate is 1.300% of income.",
    ),
    "rate-with-one-more-decimal-digit": (
        "0.013",
        "the rate is 1.30% of income",
        "Here the rate is 1.30% of income.",
    ),
    "rate-that-a-rounded-quotient-would-equal": (
        "12345678901234567890123456780",
        "the amount is 1234567890123456789012345678099% of income",
        "Here the amount is 1234567890123456789012345678099% of income.",
    ),
}


def _with_span(formula, span, tail):
    return {
        "new": {P1: NEW_1, P2: new_2_extra(formula)},
        "pairs": [PAIRS[0], {**EXTRA_PAIR, "differences": [unasserted(span=span)]}],
        "texts": {P2: SOURCE + " " + tail},
        "tests": {P2: new_case(value_=formula)},
    }


@pytest.mark.parametrize("name", sorted(NO_VALUE_TOKEN))
def test_class_refuses_a_span_whose_number_is_no_value(on, name):
    formula, span, tail = NO_VALUE_TOKEN[name]
    extra_refused(
        "the source span of the declared unasserted_old_rule difference does not "
        f"hold the value of added_amount \\({formula}\\)",
        **_with_span(formula, span, tail),
    )


@pytest.mark.parametrize("name", sorted(NO_VALUE_TOKEN_R8))
def test_class_refuses_a_span_whose_number_is_a_label_part_or_more_digits(on, name):
    formula, span, tail = NO_VALUE_TOKEN_R8[name]
    extra_refused(
        "the source span of the declared unasserted_old_rule difference does not "
        f"hold the value of added_amount \\({formula}\\)",
        **_with_span(formula, span, tail),
    )


VALUE_TOKEN = {
    "bare-number-after-a-plain-word": (
        "60",
        "a member of age 60 or older",
        "It covers a member of age 60 or older.",
    ),
    "amount-in-brackets": (
        "100",
        "the amount due ($100) each month",
        "Pay the amount due ($100) each month.",
    ),
    "amount-after-a-label": ("100", "Extra Member Amount $100", UNASSERTED_SPAN),
    "amount-with-cents": (
        "100",
        "the amount is $100.00 for each",
        "Here the amount is $100.00 for each member.",
    ),
    "ratio-with-its-own-zeros": (
        "1.30",
        "the factor is 1.30 for each",
        "Here the factor is 1.30 for each member.",
    ),
    "ratio-with-three-digits": (
        "1.300",
        "the factor is 1.300 for each",
        "Here the factor is 1.300 for each member.",
    ),
    "amount-with-a-footnote-mark": (
        "100",
        "each member pays $100\u00b9 as due",
        "Here each member pays $100\u00b9 as due.",
    ),
    "number-after-an-opening-bracket": (
        "8",
        "a group (8 members or more) applies",
        "Then a group (8 members or more) applies.",
    ),
    "amount-before-a-footnote-mark-and-an-amount": (
        "100",
        "each member pays $100\u00b9$200 as due",
        "Here each member pays $100\u00b9$200 as due.",
    ),
    "percent-in-brackets": (
        "0.3",
        "a share (30%) of the income",
        "Take a share (30%) of the income.",
    ),
    "sentence-end": (
        "60",
        "the age limit is 60. Members",
        "Here the age limit is 60. Members follow.",
    ),
    "cell-after-an-amount": (
        "8",
        "members $2,152 8 or more",
        "For members $2,152 8 or more apply.",
    ),
    "number-after-a-sentence-of-plain-words": (
        "60",
        "the limit is high. 60 members apply",
        "Here the limit is high. 60 members apply.",
    ),
    "number-after-a-colon-and-a-plain-word": (
        "5",
        "the amount in 2026: 5 for each",
        "Here the amount in 2026: 5 for each member.",
    ),
    "amount-in-pounds": (
        "5",
        "the fee is \u00a35 for each",
        "Here the fee is \u00a35 for each member.",
    ),
    "amount-in-euros": (
        "5",
        "the fee is \u20ac5 for each",
        "Here the fee is \u20ac5 for each member.",
    ),
    "percent-word-with-a-capital": (
        "0.05",
        "the rate is 5 Percent of income",
        "Here the rate is 5 Percent of income.",
    ),
    "percent-word-in-capitals": (
        "0.05",
        "the rate is 5 PERCENT of income",
        "Here the rate is 5 PERCENT of income.",
    ),
    "rate-of-a-percent-with-a-decimal-part": (
        "0.013",
        "the rate is 1.3% of income",
        "Here the rate is 1.3% of income.",
    ),
    "percent-with-the-zeros-of-cents": (
        "1.3",
        "the rate is 1.30% of income",
        "Here the rate is 1.30% of income.",
    ),
    "rate-of-a-percent-of-many-digits": (
        "1.2345678901234567890123456789",
        "the rate is 123.45678901234567890123456789% of income",
        "Here the rate is 123.45678901234567890123456789% of income.",
    ),
    "ratio-with-a-one-dot-leader": (
        "1.5",
        "the factor is 1\u20245 for each",
        "Here the factor is 1\u20245 for each member.",
    ),
}


@pytest.mark.parametrize("name", sorted(VALUE_TOKEN))
def test_class_admits_a_span_whose_number_is_a_value(on, name):
    formula, span, tail = VALUE_TOKEN[name]
    made = extra_plan(**_with_span(formula, span, tail))
    assert made.witnesses["extra_step"][0] == "asserted on the new side only"


NO_NEW_SIDE_CASE = {
    "another-rule": new_case(ref=f"{T2}#gross_step", value_="757"),
    "rule-of-another-module": new_case(ref=f"{T}/page-1#added_amount"),
    "no-value": new_case(value_="null"),
    "list": new_case(value_="[100]"),
    "empty-text": new_case(value_="''"),
    "no-period": new_case(period=None),
    "period-in-another-form": new_case(period="2026-Q1"),
    "rule-set-as-an-input": new_case(
        inputs=f"  input:\n    {T2}#input.added_amount: 100\n"
    ),
    "rule-set-by-its-name": new_case(inputs=f"  input:\n    {T2}#added_amount: 100\n"),
}


@pytest.mark.parametrize("name", sorted(NO_NEW_SIDE_CASE))
def test_class_needs_an_asserting_case_on_the_new_side(on, name):
    error = extra_refused(
        "no case of the companion test of .*page-2.yaml asserts added_amount with a value",
        tests={P2: NO_NEW_SIDE_CASE[name]},
    )
    assert [(issue.subject.module, issue.subject.rule) for issue in error.issues] == [
        (P2, "added_amount")
    ]


BEFORE_THE_RULE = {
    "month": "2025-09",
    "day": "2025-09-30",
    "year-that-starts-before": "2025",
    "mapping": "{period_kind: month, start: 2025-09-01, end: 2025-10-31}",
}


@pytest.mark.parametrize("name", sorted(BEFORE_THE_RULE))
def test_new_side_case_dated_before_the_rule_begins_is_refused(on, name):
    # Review round 6: also beside a case that is a witness.
    before = new_case(name="early", period=BEFORE_THE_RULE[name])
    for tests in (before, NEW_CASES + before):
        error = extra_refused(
            "case .*:early: asserts added_amount for a period that begins before "
            r"the rule does \(2025-10-01\)",
            tests={P2: tests},
        )
        assert [(i.subject.module, i.subject.rule) for i in error.issues] == [
            (P2_TEST, "added_amount")
        ]


@pytest.mark.parametrize("period", ["2025-10", "2025-10-01", "2025-10-31"])
def test_new_side_case_from_the_first_day_of_the_rule_is_a_witness(on, period):
    made = extra_plan(tests={P2: new_case(period=period)})
    assert made.witnesses["extra_step"][1] == ("0:added",)


def test_plan_refuses_a_new_rule_with_no_version_and_no_case(on, monkeypatch):
    monkeypatch.setattr(value, "_new_side_cases", lambda *_: (("0:added",), (), ()))
    extra_refused(
        "no case of the companion test of .*page-2.yaml asserts added_amount with a "
        "value, for a period in a version of the rule"
    )


@pytest.mark.parametrize(
    "version",
    [
        {
            "effective_from": {
                "period_kind": "month",
                "start": "2025-10-01",
                "end": "2025-10-31",
            }
        },
        {
            "effective_from": "2025-10-01",
            "effective_to": {
                "period_kind": "month",
                "start": "2026-12-01",
                "end": "2026-12-31",
            },
        },
    ],
    ids=["start", "end"],
)
def test_date_of_a_version_is_never_a_period_mapping(version):
    assert value._version_spans({"versions": [version]}) == [None]
    assert not value._proves(1, "2025-10", {"versions": [version]})
    assert value._proves(1, "2025-10", {"versions": [{"effective_from": "2025-10-01"}]})


@pytest.mark.parametrize(
    "number", [True, False, float("inf"), float("nan"), 1e30, None]
)
def test_value_that_is_no_plain_decimal_states_no_number(number):
    assert value._stated_numbers({"versions": [{"formula": number}]}) is None
    assert value._stated_numbers({"versions": [{"values": {1: number}}]}) is None


def test_new_side_case_under_a_mapping_period_is_a_witness(on):
    made = extra_plan(
        tests={
            P2: new_case(
                period="{period_kind: month, start: 2026-01-01, end: 2026-01-31}"
            )
        }
    )
    assert made.witnesses["extra_step"][1] == ("0:added",)


TWO_VERSIONS = {
    "versions": [
        {"effective_from": "2025-10-01", "to": "2026-09-30", "formula": "100"},
        {"from": datetime.date(2026, 10, 1), "formula": "123456"},
    ]
}


@pytest.mark.parametrize(
    "periods, proving, missing",
    [
        (["2026-01"], ("0:c0",), ("2026-10-01",)),
        (["2026-10"], ("0:c0",), ("2025-10-01",)),
        (["2026-01", "2026-12"], ("0:c0", "1:c1"), ()),
        (["2026-01", "2026-02"], ("0:c0", "1:c1"), ("2026-10-01",)),
        # A period over both versions lies in neither.
        (["2026"], (), ("2025-10-01", "2026-10-01")),
        ([None], (), ("2025-10-01", "2026-10-01")),
    ],
    ids=repr,
)
def test_each_version_of_the_new_rule_needs_its_own_case(periods, proving, missing):
    # Review round 6: one case for one version is no witness of the other.
    tests = b"".join(
        new_case(name=f"c{index}", period=period)
        for index, period in enumerate(periods)
    )
    keys, found, absent = value._new_side_cases(
        P2, "added_amount", {"added_amount": TWO_VERSIONS}, {P2: tests}
    )
    assert (found, absent) == (proving, missing)
    assert len(keys) == len(periods)


def test_version_with_no_readable_date_has_no_case():
    rules = {"added_amount": {"versions": [{"formula": "100"}, "text"]}}
    assert value._new_side_cases(P2, "added_amount", rules, {P2: NEW_CASES}) == (
        ("0:added",),
        (),
        ("a version with no date", "a version with no date"),
    )


def test_plan_reads_the_missing_versions_that_the_new_side_reports(on, monkeypatch):
    # A rule with two versions refuses under the class before this point
    # (test_class_refuses_a_rule_with_two_versions). This proves only that
    # the plan does not drop a missing version that the reader reports.
    monkeypatch.setattr(
        value,
        "_new_side_cases",
        lambda *_: (("0:added",), ("0:added",), ("2026-10-01",)),
    )
    error = extra_refused(
        "no case of the companion test of .*page-2.yaml asserts added_amount with a "
        "value, for a period in the version from 2026-10-01"
    )
    assert [(i.subject.module, i.subject.rule) for i in error.issues] == [
        (P2, "added_amount")
    ]


def test_new_side_reads_the_new_rule_and_not_the_old_one(on, monkeypatch):
    seen = []
    real = value._new_side_cases

    def spy(path, name, rules, tests):
        seen.append((path, name, rules[name]["versions"][0]["formula"]))
        return real(path, name, rules, tests)

    monkeypatch.setattr(value, "_new_side_cases", spy)
    extra_plan()
    assert seen == [(P2, "added_amount", "100")]


@pytest.mark.parametrize(
    "line",
    ["tolerance: 1000", "expected_refusal: {x: 1}", "anything: true", "tables: {}"],
)
def test_new_side_case_takes_no_other_key_than_an_old_case(on, line):
    # Review round 6: on the case that asserts the rule and on any other
    # case of the companion (every case must pass).
    key = line.partition(":")[0]
    other = new_case(name="other", ref=f"{T2}#gross_step", value_="757")
    for tests in (
        NEW_CASES + f"  {line}\n".encode(),
        NEW_CASES + other + f"  {line}\n".encode(),
        other + f"  {line}\n".encode() + NEW_CASES,
    ):
        error = extra_refused(
            f"the key {key} is not a key of a case that witnesses a rule declared "
            "as unasserted_old_rule",
            tests={P2: tests},
        )
        assert [(i.subject.module, i.subject.rule) for i in error.issues] == [
            (P2_TEST, "added_amount")
        ]


def test_two_unasserted_old_rules_do_not_share_one_new_rule(on):
    # Review round 6: the pairs are one to one under the class too.
    old = (
        OLD_EXTRA
        + (rule("extra_two", "98", kind="parameter", dtype="Money") + "\n").encode()
    )
    error = extra_refused(
        f"the pair extra_two -> {P2}#added_amount: {P2}#added_amount is also the "
        "pair of extra_step",
        CHECK_SPLIT_DECLARED_PAIR,
        old=old,
        pairs=[PAIRS[0], EXTRA_PAIR, {**EXTRA_PAIR, "old": "extra_two"}],
    )
    assert [issue.subject.rule for issue in error.issues] == ["extra_two"]


def test_one_asserting_new_case_beside_others_is_the_witness(on):
    made = extra_plan(
        tests={P2: NO_NEW_SIDE_CASE["no-value"] + new_case(name="second")}
    )
    assert made.witnesses["extra_step"][1] == ("1:second",)
    assert made.new_cases == {P2: ("0:added", "1:second")}


def test_class_needs_the_companion_test_of_the_new_module(on):
    extra_refused("its companion test is not given", tests={})
    extra_refused("its companion test is not given", tests={P1: NEW_CASES})


@pytest.mark.parametrize("tests", [None, [], {P2: "text"}, {1: NEW_CASES}], ids=repr)
def test_new_tests_of_another_shape_are_malformed(on, tests):
    with pytest.raises(SplitContentError) as caught:
        value.value_plan(
            OLD,
            OLD_EXTRA,
            OLD_CASES,
            {P1: NEW_1, P2: NEW_2_EXTRA},
            [PAIRS[0], EXTRA_PAIR],
            EXTRA_TEXTS,
            tests,
        )
    typed(caught.value, CHECK_SPLIT_ADMISSION)


BAD_CLASS = {
    "no-span": (unasserted(span="$100"), "has no source span"),
    "span-not-in-the-text": (
        unasserted(span="Extra Member Amount $101"),
        "is not text of the source unit",
    ),
    "span-cuts-a-number": (
        unasserted(span="Extra Member Amount $1"),
        "is not text of the source unit",
    ),
    "names-a-key": (
        {**unasserted(), "keys": ["dtype"]},
        "names no key and stands alone",
    ),
    "no-reason": (unasserted(reason=" "), "names no key and stands alone"),
}


@pytest.mark.parametrize("name", sorted(BAD_CLASS))
def test_class_needs_a_source_span_and_a_reason_and_names_no_key(on, name):
    stated, match = BAD_CLASS[name]
    extra_refused(match, pairs=[PAIRS[0], {**EXTRA_PAIR, "differences": [stated]}])


def test_class_stands_alone_on_its_pair(on):
    extra_refused(
        "names no key and stands alone",
        pairs=[
            PAIRS[0],
            {
                **EXTRA_PAIR,
                "differences": [
                    unasserted(),
                    difference("interface", ("dtype",), UNASSERTED_SPAN),
                ],
            },
        ],
    )


def test_class_needs_the_source_text_of_the_new_module(on):
    extra_refused("is not text of the source unit", texts={})
    extra_refused("is not text of the source unit", texts={P1: EXTRA_SOURCE})


BAD_CLASS_PAIRS = {
    "new-name-is-an-old-rule": (
        {**EXTRA_PAIR, "name": "gross_step"},
        "is the name of a rule of",
    ),
    "new-name-is-no-rule": (
        {**EXTRA_PAIR, "name": "nothing"},
        "is not a rule of a new module",
    ),
    "new-rule-taken": (
        {**EXTRA_PAIR, "name": "separate_limit"},
        "is also the pair of gross_limit",
    ),
    "old-is-no-rule": ({**EXTRA_PAIR, "old": "nothing"}, "is not a rule of"),
    "old-has-a-same-name-successor": (
        {**EXTRA_PAIR, "old": "gross_step"},
        "that rule is its successor",
    ),
}


@pytest.mark.parametrize("name", sorted(BAD_CLASS_PAIRS))
def test_class_does_not_change_which_pair_can_be_declared(on, name):
    pair, match = BAD_CLASS_PAIRS[name]
    extra_refused(match, CHECK_SPLIT_DECLARED_PAIR, pairs=[PAIRS[0], pair])


# --- The new-side run -----------------------------------------------------------

BAD_NEW_SIDE = {
    "did-not-run": ({}, "did not run for exactly the modules"),
    "another-module-ran": (
        {P1: PASS_NEW_SIDE[P2]},
        "did not run for exactly the modules",
    ),
    "one-more-module-ran": (
        {**PASS_NEW_SIDE, P1: PASS_NEW_SIDE[P2]},
        "did not run for exactly the modules",
    ),
    "case-fails": (
        {P2: outcome({"0:added": "fail"})},
        "case 0:added of the companion test of",
    ),
    "file-error": (
        {P2: outcome({"0:added": "pass"}, "compile error")},
        "the run has a file error",
    ),
    "another-case-ran": (
        {P2: outcome({"0:other": "pass"})},
        "the cases that ran are not the cases of the plan",
    ),
    "no-case-ran": (
        {P2: outcome({})},
        "the cases that ran are not the cases of the plan",
    ),
    "malformed": (
        {P2: {"cases": {"0:added": "pass"}}},
        "the outcome of the run is malformed",
    ),
    "no-mapping": (None, "did not run for exactly the modules"),
}


@pytest.mark.parametrize("name", sorted(BAD_NEW_SIDE))
def test_class_needs_the_executed_case_of_the_new_module(on, name):
    new_side, match = BAD_NEW_SIDE[name]
    made = extra_plan()
    issues = value.value_proof_issues(
        made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, new_side
    )
    assert issues and match in "; ".join(str(issue) for issue in issues)
    assert {issue.check for issue in issues} == {CHECK_SPLIT_DECLARED_DIFFERENCE.id}
    with pytest.raises(SplitContentError):
        value.value_proof_record(
            made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, new_side
        )


def test_plan_with_no_such_rule_takes_no_new_side_run(on):
    issues = value.value_proof_issues(
        plan(), PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS, PASS_NEW_SIDE
    )
    assert [issue.check for issue in issues] == [CHECK_SPLIT_DECLARED_DIFFERENCE.id]


@pytest.mark.parametrize(
    "importer_outcomes, match",
    [
        (
            importers(outcome({"a": "pass"}), outcome({"a": "fail"})),
            "is pass on the base tree and fail on the candidate tree",
        ),
        (
            importers(
                outcome({"a": "pass"}),
                outcome({"a": "pass"}, "unknown name extra_step"),
            ),
            "the run has a file error",
        ),
        ({}, "did not run for exactly the importers"),
    ],
    ids=["case-changes", "file-error-on-candidate", "did-not-run"],
)
def test_importers_must_still_pass_for_an_unasserted_rule(on, importer_outcomes, match):
    for made in (extra_plan(),):
        new_side = PASS_NEW_SIDE if made.new_cases else {}
        issues = value.value_proof_issues(
            made, PASS_BASE, PASS_NEW, [IMPORTER], importer_outcomes, new_side
        )
        assert issues and match in "; ".join(str(issue) for issue in issues)
        with pytest.raises(SplitContentError):
            value.value_proof_record(
                made, PASS_BASE, PASS_NEW, [IMPORTER], importer_outcomes, new_side
            )


# --- A declared removal is not approved: it refuses ------------------------------


@pytest.mark.parametrize(
    "pair",
    [
        EXTRA_REMOVAL,
        {"old": "extra_step", "module": P2},
        {"old": "extra_step", "module": P2, "differences": [difference()]},
        {"old": "gross_step", "module": P2, "differences": [unasserted()]},
    ],
    ids=["with-the-class", "bare", "with-another-difference", "rule-with-a-successor"],
)
def test_declared_removal_is_refused(on, pair):
    # A removal would need no case on the new side, also when a new module
    # states the amount under another name.
    for new_2, tests in ((NEW_2, {}), (NEW_2_EXTRA, {P2: NEW_CASES})):
        error = extra_refused(
            "names no new rule; a rule is not removed by declaration, and a split "
            "loses no rule",
            CHECK_SPLIT_DECLARED_PAIR,
            pairs=[PAIRS[0], pair],
            new={P1: NEW_1, P2: new_2},
            tests=tests,
        )
        assert [issue.subject.rule for issue in error.issues] == [pair["old"]]


def test_no_plan_and_no_map_states_a_removed_rule(on):
    made = extra_plan()
    assert not hasattr(made, "removed") and not hasattr(made.move_map, "removed")
    assert made.move_map.record()["schema"] == content.MOVE_MAP_SCHEMA
    assert {old for old, _path, _name in made.move_map.rules} == set(
        content._names(OLD_EXTRA, OLD)[0]
    )
