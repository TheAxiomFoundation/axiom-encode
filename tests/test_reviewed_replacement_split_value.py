"""Proof by value for a declared rename pair of a reviewed replacement split.

The module is inactive. Tests turn both switches on only through the ``on``
fixture; everything else runs with the shipped values. No test runs an
engine: the module is pure, and the outcomes of the runs are its input.
"""

from __future__ import annotations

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
# Page 1 keeps the names. Page 2 renames both rules; the step is equal by
# definition (a static rename), the limit has another formula shape.
NEW_1 = module(
    rule("net_step", "459", kind="parameter", dtype="Money"),
    rule("net_limit", "1305 + max(size - 1, 0) * net_step", **MONEY),
    inputs=("size",),
)
NEW_2 = module(
    rule("added_member", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * added_member",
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


def plan(old=OLD_MODULE, cases=OLD_CASES, new=None, pairs=PAIRS, texts=None):
    return value.value_plan(
        OLD,
        old,
        cases,
        {P1: NEW_1, P2: NEW_2} if new is None else new,
        pairs,
        {} if texts is None else texts,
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
        plan(), base, new, required, PASS_IMPORTERS if importers is None else importers
    )


# --- Switch ---------------------------------------------------------------------


class _Unreadable:
    def __getattribute__(self, name):
        raise AssertionError("an argument was read with the switch off")


def _entry_points():
    x = _Unreadable()
    return {
        "value_plan": lambda: value.value_plan(x, x, x, x, x, x),
        "value_proof_issues": lambda: value.value_proof_issues(x, x, x, x, x),
        "value_proof_record": lambda: value.value_proof_record(x, x, x, x, x),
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
        ("gross_step", P2, "added_member"),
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


def test_pair_with_the_old_formula_and_a_declared_difference_needs_no_case(on):
    # The step is never asserted. Its formula is the old one; the pair
    # exists for the declared end date.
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
    made = plan(new={P1: NEW_1, P2: new_2}, pairs=pairs, texts=TEXTS)
    assert made.witnesses == {"gross_step": ("equal formula or values", ())}


def test_formula_over_a_renamed_rule_is_the_old_formula(on):
    # The limit reads the renamed step and has an end date.
    new_2 = module(
        rule("added_member", "757", kind="parameter", dtype="Money"),
        rule(
            "separate_limit",
            "2152 + max(size - 1, 0) * added_member",
            until="2026-09-30",
            **MONEY,
        ),
        inputs=("size",),
    )
    cases = OLD_CASES.replace(f"    {T}#gross_limit: 2152\n".encode(), b"").split(
        b"- name: three"
    )[0]
    made = plan(
        cases=cases,
        new={P1: NEW_1, P2: new_2},
        pairs=with_differences(difference()),
        texts=TEXTS,
    )
    assert made.witnesses == {"gross_limit": ("equal formula or values", ())}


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
    "new-twice": (
        [PAIRS[0], {"old": "gross_step", "module": P2, "name": "separate_limit"}],
        "is also the pair of gross_limit",
    ),
}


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
        rule("added_member", "757", kind="parameter", dtype="Money"),
        rule(
            "separate_limit", "2152 + (size - 1) * added_member", **{**MONEY, **change}
        ),
        inputs=("size",),
    )
    error = refused(
        "the interface differs", CHECK_SPLIT_DECLARED_PAIR, new={P1: NEW_1, P2: new_2}
    )
    assert f"({next(iter(change))})" in str(error)


def test_pair_with_another_kind_is_refused(on):
    new_2 = module(
        rule("added_member", "757", kind="parameter", dtype="Money"),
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
        rule("added_member", "757", kind="parameter", dtype="Money"),
        rule(
            "separate_limit",
            "2152 + (size - 1) * added_member",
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
        rule("added_member", "757", kind="parameter", dtype="Money"),
        rule(
            "separate_limit",
            "2152 + (size - 1) * added_member",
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
        made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS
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
        "pairs": [
            {
                "cases": ["0:one", "1:three"],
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


def test_plan_of_another_type_is_refused(on):
    with pytest.raises(SplitContentError, match="input is malformed"):
        value.value_proof_issues({}, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS)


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
    rule("added_member", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * added_member",
        until="2026-09-30",
        **MONEY,
    ),
    inputs=("size",),
)
# Page 2 with another period on the limit.
NEW_2_PERIOD = module(
    rule("added_member", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * added_member",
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
        made, PASS_BASE, PASS_NEW, [IMPORTER], PASS_IMPORTERS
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
        made, PASS_BASE, changed, [IMPORTER], PASS_IMPORTERS
    )
    assert [issue.check for issue in issues] == [CHECK_SPLIT_VALUE_PROOF.id]
    assert "gives another value" in str(issues[0])


NEW_2_BOTH = module(
    rule("added_member", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * added_member",
        until="2026-09-30",
        **{**MONEY, "period": "Year"},
    ),
    inputs=("size",),
)
NEW_2_UNIT = module(
    rule("added_member", "757", kind="parameter", dtype="Money"),
    rule(
        "separate_limit",
        "if size <= 1: 2152 else: 2152 + (size - 1) * added_member",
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
    "span-ends-inside-a-number": (
        NEW_2_END,
        [difference(span="through September 3")],
        TEXTS,
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-ends-before-a-thousands-separator": (
        NEW_2_END,
        [difference(span="Household Size 1 $2")],
        TEXTS,
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    "span-starts-inside-a-word": (
        NEW_2_END,
        [difference(span="ffective October 1, 2025")],
        TEXTS,
        "is not text of the source unit",
        CHECK_SPLIT_DECLARED_DIFFERENCE,
    ),
    # A span that is not text of the unit.
    "span-not-in-the-unit": (
        NEW_2_END,
        [difference(span="through September 30, 2027")],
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
        rule("added_member", "757", kind="parameter", dtype="Money"),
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


def test_unasserted_pair_with_the_old_formula_over_successors_needs_no_case(on):
    made = plan(**_unasserted_limit("2152 + added_member + net_step"))
    assert made.witnesses == {"gross_limit": ("equal formula or values", ())}


@pytest.mark.parametrize(
    "arguments",
    [
        # A name that was a rule is an input of a new module now.
        {
            "new_formula": "2152 + added_member + net_step",
            "inputs": ("size", "net_step"),
        },
        {
            "new_formula": "2152 + added_member + net_step",
            "p1_inputs": ("size", "added_member"),
        },
        # A name that was an input of the old module is a rule now.
        {
            "new_formula": "2152 + added_member + net_step + added_member",
            "old_formula": "2152 + gross_step + net_step + added_member",
        },
        {
            "new_formula": "2152 + added_member + net_step + bonus",
            "old_formula": "2152 + gross_step + net_step + bonus",
            "bonus": True,
        },
        # Not compared as text: a comment, a string literal, a path token.
        {
            "new_formula": "2152 + added_member + net_step # note",
            "old_formula": "2152 + gross_step + net_step # note",
        },
        {
            "new_formula": "2152 + added_member + net_step + len('x')",
            "old_formula": "2152 + gross_step + net_step + len('x')",
        },
        {
            "new_formula": "2152 + tables/added_member + net_step",
            "old_formula": "2152 + tables/gross_step + net_step",
        },
    ],
)
def test_equal_text_that_may_read_another_thing_is_no_witness(on, arguments):
    with pytest.raises(SplitContentError, match="has no witness") as caught:
        plan(**_unasserted_limit(**arguments))
    typed(caught.value, CHECK_SPLIT_VALUE_PROOF)


def test_pair_with_no_formula_and_no_values_has_no_definition_witness(on):
    arguments = _unasserted_limit("2152 + added_member + net_step")

    def strip(raw: bytes) -> bytes:
        for name in (b"gross_step", b"added_member"):
            raw = raw.replace(
                b'        formula: "2152 + ' + name + b' + net_step"\n', b""
            )
        return raw

    arguments["old"] = strip(arguments["old"])
    arguments["new"] = {P1: arguments["new"][P1], P2: strip(arguments["new"][P2])}
    with pytest.raises(SplitContentError, match="has no witness"):
        plan(**arguments)
