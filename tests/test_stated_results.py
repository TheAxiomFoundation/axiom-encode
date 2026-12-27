"""Imported results that a case states count as known values in the page check.

The page and the files are made up.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from axiom_encode.checks import issue_is_advisory, partition_by_enforcement
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import stated_results
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.import_reads import ImportedProgram, words

CITATION = "us/statute/99/9999"
PAGE, OTHER = "us:statutes/99/9999", "us:statutes/99/9998"
SOURCE = (
    "Each class of income keeps its proportion unless the terms of the trust "
    "allocate classes of income to beneficiaries."
)
RESULT, SECOND = f"{OTHER}#terms_allocate_classes", f"{OTHER}#trust_is_covered"
WRITTEN, SIGNED, AGE = (
    f"{OTHER}#input.{name}" for name in ("written", "signed", "age")
)
OWN = f"{PAGE}#proportion_applies"
YES, NO = "holds", "not_holds"
TERMS = "trust_terms_allocate_classes_of_income_to_beneficiaries"
SOME = {WRITTEN: True, SIGNED: True, AGE: 4}


def _rule(name: str, formula: str, **changes: Any) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "derived",
        "entity": "TaxUnit",
        "dtype": "Judgment",
        "period": "Year",
        "source": CITATION,
        "versions": [{"effective_from": "2025-01-01", "formula": formula}],
        **changes,
    }


def _fact(name: str, dtype: str = "Boolean") -> dict[str, Any]:
    return {"name": name, "entity": "TaxUnit", "dtype": dtype, "period": "Year"}


def _files(root: Path, **changes: Any) -> dict[str, Any]:
    """The page's module; the other file has two results that share a fact."""

    other = {
        "format": "rulespec/v1",
        "inputs": [_fact("written"), _fact("signed"), _fact("age", "Count")],
        "rules": [
            _rule("terms_allocate_classes", "written and signed"),
            _rule("trust_is_covered", "written and age > 3"),
        ],
    }
    page = {
        "format": "rulespec/v1",
        "imports": [RESULT],
        "rules": [_rule("proportion_applies", "not terms_allocate_classes")],
    }
    for key, change in changes.items():
        module, _, field = key.partition("_")
        {"page": page, "other": other}[module][field] = change
    for name, module in (("9998", other), ("9999", page)):
        file = root / f"rulespec-us/us/statutes/99/{name}.yaml"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(yaml.safe_dump(module, sort_keys=False))
    return page


def _case(name: str, facts: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "period": "2025", "input": facts, "output": output}


def _pair(**stated: Any) -> list[dict[str, Any]]:
    """Both sides of the exception, with what the other file answers."""

    given = {"stated": {RESULT: (YES, NO)}, **stated}["stated"]
    sides = ({**SOME}, {**SOME, SIGNED: False})
    return [
        _case(
            ("they allocate", "nobody signed")[side],
            facts,
            {OWN: (NO, YES)[side], **{key: both[side] for key, both in given.items()}},
        )
        for side, facts in enumerate(sides)
    ]


PAGE_FILE = "rulespec-us/us/statutes/99/9999.yaml"


def _program(root: Path) -> ImportedProgram:
    pipeline = SimpleNamespace(
        policy_repo_path=root / "rulespec-us/us", rulespec_dependency_roots=()
    )
    return ImportedProgram(pipeline, root / PAGE_FILE)


def _analysis(module: dict[str, Any], cases: list, program: Any = None) -> Any:
    return sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        SOURCE,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        imported_program=program,
    )


def _pairs_missing(analysis: Any) -> list[Any]:
    check = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return [i for i in analysis.issues if getattr(i, "check", None) == check]


def _notes(analysis: Any) -> list[Any]:
    check = stated_results.CHECK_STATED_RESULT.id
    return [i for i in analysis.issues if getattr(i, "check", None) == check]


def test_a_pair_counts_by_a_result_that_both_cases_state(tmp_path):
    module = _files(tmp_path)
    assert _pairs_missing(_analysis(module, _pair()))
    known = _analysis(module, _pair(), lambda: _program(tmp_path))
    assert not _pairs_missing(known)
    [note] = _notes(known)
    assert issue_is_advisory(note)
    assert note == (
        "[complete-source-unit:tests] Rule `proportion_applies` reads the imported "
        f"result `{RESULT}`, which these test cases state: `they allocate`, "
        "`nobody signed`"
    )


@pytest.mark.parametrize(
    ("files", "cases"),
    [
        ({}, _pair(stated={})),
        ({}, _pair(stated={"terms_allocate_classes": (YES, NO)})),
        ({}, [_pair()[0], _pair(stated={})[1]]),
        ({}, [{**case, "tables": {}} for case in _pair()]),
        (
            {},
            [
                {**c, "input": {**c["input"], "terms_allocate_classes": True}}
                for c in _pair()
            ],
        ),
        ({}, _pair(stated={RESULT: ([True], [False])})),
        ({"page_imports": [OTHER, RESULT]}, _pair()),
        (
            {
                "other_rules": [
                    _rule("terms_allocate_classes", "true", kind="parameter")
                ]
            },
            _pair(),
        ),
        (
            {
                "other_rules": [
                    _rule("terms_allocate_classes", "written", entity="Person")
                ]
            },
            _pair(),
        ),
        ({"page_inputs": [_fact("terms_allocate_classes")]}, _pair()),
    ],
    ids=[
        "not-stated",
        "short-name",
        "one-case-only",
        "tables",
        "a-fact-has-its-name",
        "a-list",
        "a-whole-file-imported",
        "parameter",
        "of-somebody-else",
        "the-file-has-the-name",
    ],
)
def test_where_nothing_is_known_the_finding_stays(tmp_path, files, cases):
    module = _files(tmp_path, **files)
    plain = _analysis(module, cases)
    assert _pairs_missing(plain)
    assert _analysis(module, cases, lambda: _program(tmp_path)).issues == plain.issues


def test_the_program_is_read_only_for_a_stated_result_and_a_finding(tmp_path):
    def never():
        raise AssertionError("read")

    module = _files(tmp_path)
    plain = _pair(stated={})
    assert _analysis(module, plain, never) == _analysis(module, plain)
    own = _files(
        tmp_path,
        page_imports=[RESULT],
        page_inputs=[_fact(TERMS)],
        page_rules=[_rule("proportion_applies", f"not {TERMS}")],
    )
    cases = [
        _case(name, {f"{PAGE}#input.{TERMS}": gate, **SOME}, {OWN: out, RESULT: YES})
        for name, gate, out in (("a", True, NO), ("b", False, YES))
    ]
    done = _analysis(own, cases)
    assert not partition_by_enforcement(done.issues)[0]
    assert _analysis(own, cases, never) == done


def test_a_date_that_stands_behind_the_result_is_no_changed_value(tmp_path):
    module = _files(
        tmp_path,
        other_rules=[_rule("terms_allocate_classes", "signed and day >= '2025-01-01'")],
        page_inputs=[_fact("day", "Date")],
        page_rules=[
            _rule("proportion_applies", "not terms_allocate_classes"),
            _rule("early", "day < '2024-01-01'"),
        ],
    )
    cases = [
        {**case, "input": {SIGNED: signed, f"{PAGE}#input.day": "2025-06-01"}}
        for case, signed in zip(_pair(), (True, False), strict=True)
    ]
    assert _pairs_missing(_analysis(module, cases))
    assert not _pairs_missing(_analysis(module, cases, lambda: _program(tmp_path)))


def test_a_program_that_cant_be_followed_leaves_the_finding(tmp_path):
    module = _files(tmp_path)
    assert _analysis(module, _pair(), lambda: None) == _analysis(module, _pair())


@pytest.mark.parametrize(
    "broken",
    [
        None,
        "- [",
        "imports: us:statutes/99/9997\nrules: []",
        "rules: {}",
        "rules: [text]",
        "module: {kind: composition}\nrules: []",
        "rules: [{name: a, kind: derived, versions: [{formula: !!bool tru}]}]",
        "rules: []\nrules: []",
        "imports: ['us:statutes/99/9997#a']\nrules: []",
    ],
)
def test_a_file_that_cant_be_followed_gives_no_program(tmp_path, broken):
    module = _files(tmp_path)
    pipeline = SimpleNamespace(
        policy_repo_path=tmp_path / "rulespec-us/us", rulespec_dependency_roots=()
    )
    program = partial(
        vp.ValidatorPipeline._imported_program, pipeline, tmp_path / PAGE_FILE
    )
    assert program().rules[RESULT]["name"] == "terms_allocate_classes"
    assert not _pairs_missing(_analysis(module, _pair(), program))
    other = tmp_path / PAGE_FILE.replace("9999", "9998")
    other.unlink() if broken is None else other.write_text(broken)
    assert program() is None
    assert _analysis(module, _pair(), program) == _analysis(module, _pair())


def test_without_a_file_there_is_no_program():
    assert vp.ValidatorPipeline._imported_program(SimpleNamespace(), None) is None


@pytest.mark.parametrize(
    ("formula", "known"),
    [
        ("written and\nsigned", True),
        ("if signed: written else: false", True),
        ("written and signed and seal == 'wax'", False),
        ("written and seal(signed)", False),
        ("written and signed and §", False),
    ],
    ids=["two-lines", "if", "unknown-word", "unknown-function", "no-formula"],
)
def test_a_word_without_a_place_makes_every_result_unknown(tmp_path, formula, known):
    rules = [
        _rule("terms_allocate_classes", formula),
        _rule("trust_is_covered", "written and age > 3"),
    ]
    module = _files(tmp_path, other_rules=rules)
    analysis = _analysis(module, _pair(), lambda: _program(tmp_path))
    assert bool(_pairs_missing(analysis)) is not known


def test_every_fact_behind_a_result_is_found(tmp_path):
    rule = _rule("a", "b >= 16 and\n  c >= 20 or\tlen(d) > e")
    rule |= {"indexed_by": "f", "versions": [*rule["versions"], {"formula": "g"}]}
    rule["source_relation"] = {"target": f"{OTHER}#h"}
    assert {*"bcdefgh"} <= words(rule)
    assert words({**rule, "versions": [], "source_relation": None}) == {"f"}
    _files(
        tmp_path,
        other_inputs=[_fact("b"), _fact("c")],
        other_rules=[
            rule,
            _rule("terms_allocate_classes", "h and\nx"),
            _rule("x", "c"),
        ],
    )
    assert {"h", "x", *"bcdefg"} <= _program(tmp_path).behind([RESULT])


def _read(root: Path, output: dict[str, Any], facts: dict[str, Any] = SOME) -> Any:
    module = yaml.safe_load((root / PAGE_FILE).read_text())
    [case] = stated_results.StatedResults(
        module, _program(root), [_case("one", facts, output)]
    ).cases
    return case


def test_a_changed_value_takes_what_isnt_free_of_it_along(tmp_path):
    gate = _rule("proportion_applies", "terms_allocate_classes and trust_is_covered")
    reads = _rule("somebody_signed", "signed")
    _files(tmp_path, page_imports=[RESULT, SECOND], page_rules=[gate, reads])
    case = _read(tmp_path, {OWN: YES, RESULT: YES, SECOND: YES})
    facts = {RESULT: True, SECOND: True, SIGNED: True}
    # The file reads `signed` itself; the other facts stand only behind the results.
    assert case["input"] == facts
    assert case["output"] == {OWN: YES}
    assert stated_results.known_facts(case) == facts
    for key, stays in (
        (RESULT, {}),  # `written` stands behind both results.
        (SECOND, {SIGNED: True}),
        (SIGNED, {SECOND: True}),
    ):
        changed = {**case, "input": {**facts, key: False}}
        assert stated_results.known_facts(changed) == {**stays, key: False}
        left_out = {k: value for k, value in facts.items() if k != key}
        assert stated_results.known_facts({**case, "input": left_out}) == stays
    # `True` and 1 are two values.
    assert stated_results.known_facts({**case, "input": {**facts, SIGNED: 1}}) == {
        SIGNED: 1,
        SECOND: True,
    }


def test_a_fact_behind_an_unstated_result_stays(tmp_path):
    gate = _rule("proportion_applies", "terms_allocate_classes and trust_is_covered")
    _files(tmp_path, page_imports=[RESULT, SECOND], page_rules=[gate])
    case = _read(tmp_path, {OWN: YES, RESULT: YES})
    assert case["input"] == {RESULT: True, WRITTEN: True, AGE: 4}


def test_a_case_without_a_stated_result_is_the_same_object(tmp_path):
    _files(tmp_path)
    case = _case("one", SOME, {OWN: NO})
    module = yaml.safe_load((tmp_path / PAGE_FILE).read_text())
    results = stated_results.StatedResults(
        module, _program(tmp_path), [case, "no case"]
    )
    assert results.cases[0] is case
    assert results.cases[1] == "no case"
    assert results.for_the_reviewer() == ()
    assert stated_results.known_facts(case) is case["input"]


def test_a_review_without_the_page_check_names_every_stated_result(tmp_path):
    module = yaml.safe_dump(_files(tmp_path)).encode()
    notes = stated_results.review_notes(module, yaml.safe_dump(_pair()).encode())
    assert f"[{stated_results.CHECK_STATED_RESULT.id}]" in notes
    assert f"Rule `proportion_applies` reads the imported result `{RESULT}`" in notes
    assert "`they allocate`, `nobody signed`" in notes
    for companion in (None, b"", b"- [", yaml.safe_dump(_pair(stated={})).encode()):
        assert stated_results.review_notes(module, companion) == ""
    assert stated_results.review_notes(b"- [", b"") == ""
