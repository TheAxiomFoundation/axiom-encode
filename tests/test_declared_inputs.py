"""The `inputs` list of a new module names the inputs that its rules read."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness.declared_inputs import (
    UNDECLARED_INPUT,
    UNREAD_INPUT,
    find_declared_input_issues,
)
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.release_object_fixtures import bind_test_corpus_release

PREFIX = "us:statutes/7/2015/f#input."
READ = "noncitizen_status_under_section_1641"
UNREAD = "[rulespec:unread-input] Declared inputs missing from the compiled catalog: "


def _module(*declared: object, rules: tuple[str, ...] = ("eligible",)) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "entity": "Person", "dtype": "Boolean"}
                if isinstance(name, str)
                else name
                for name in declared
            ],
            "rules": [{"name": name, "kind": "derived"} for name in rules],
        }
    )


def _compiled(
    *slots: str, labels: tuple[str, ...] = (), prefix: str = PREFIX, **imported: str
) -> dict:
    """A compiled file whose formulas read the slots. No formula reads the labels."""
    module = prefix.partition("#")[0]
    reads = [(module, slot) for slot in slots]
    reads += [(other, slot) for slot, other in imported.items()]
    return {
        "program": {
            "derived": [
                {"id": f"{file}#rule_{slot}", "expr": {"kind": "input", "name": slot}}
                for file, slot in reads
            ]
        },
        "metadata": {
            "input_catalog": [
                {"slot": slot, "request_names": [f"{prefix}{slot}"]}
                for slot in (*slots, *labels)
            ]
            + [
                {"slot": slot, "request_names": [f"{module}#input.{slot}"]}
                for slot, module in imported.items()
            ]
        },
    }


def _found(content: str, compiled: dict, prefix: str = PREFIX) -> list[str]:
    return [
        str(issue)
        for issue in find_declared_input_issues(
            content, compiled, input_prefix=prefix, module_path="us/statutes/7/2015/f"
        )
    ]


def test_a_module_that_declares_what_it_reads_has_no_finding():
    assert _found(_module("age", READ), _compiled("age", READ)) == []
    assert _found(_module(), _compiled()) == []


@pytest.mark.parametrize(
    "declared",
    [
        "non citizen_status_under_section_1641",
        "non_citizen_status_under_section_1641",
        "Noncitizen_status_under_section_1641",
        "nonci\u00adtizen_status_under_section_1641",
    ],
)
def test_one_input_in_two_spellings_gives_one_finding_with_both(declared):
    (issue,) = _found(_module("age", declared), _compiled("age", READ))

    assert issue.startswith(f"[rulespec:undeclared-input] A formula reads `{READ}`, ")
    assert f" It declares `{declared}`. Give the input one name" in issue


def test_a_name_that_no_rule_can_read_is_unread():
    (issue,) = _found(_module("age", "sf pss_member"), _compiled("age"))

    assert issue.startswith(f"{UNREAD}`sf pss_member`. ")


def test_two_names_with_other_digits_are_two_inputs():
    undeclared, unread = _found(_module("age_18"), _compiled("age_60"))

    assert "reads `age_60`" in undeclared and "It declares" not in undeclared
    assert unread.startswith(f"{UNREAD}`age_18`. ")


def test_unread_and_undeclared_names_are_told_apart():
    undeclared, unread = _found(_module("b", "a", "age"), _compiled("age", "income"))

    assert "reads `income`" in undeclared and "It declares" not in undeclared
    assert unread.startswith(f"{UNREAD}`a`, `b`. ")


def test_a_table_label_that_no_formula_reads_may_be_declared_or_not():
    compiled = _compiled("age", labels=("age_band",))

    assert _found(_module("age"), compiled) == []
    assert _found(_module("age", "age_band"), compiled) == []
    assert len(_found(_module("age"), _compiled("age", "age_band"))) == 1


def test_inputs_of_an_imported_module_are_not_inputs_of_this_module():
    imported = _compiled("age", income="us:statutes/7/2014/d")

    assert _found(_module("age"), imported) == []
    (issue,) = _found(_module("age", "income"), imported)
    assert issue.startswith(f"{UNREAD}`income`. ")


def test_a_module_without_an_inputs_list_has_nothing_to_compare():
    assert _found("format: rulespec/v1\nrules: []\n", _compiled("age")) == []
    assert _found("format: rulespec/v1\ninputs:\nrules: []\n", {}) == []
    assert len(_found(_module(), _compiled("age"))) == 1


def test_the_findings_are_in_the_order_of_the_names():
    declared, slots = [f"b_a_{n}" for n in "hdgbface"], list("hdgbface")

    found = _found(_module(*declared), _compiled(*slots))
    assert [issue.split("`")[1] for issue in found[:-1]] == sorted(slots)
    assert found[-1].startswith(f"{UNREAD}`b_a_a`, `b_a_b`, `b_a_c`, ")

    spellings = ["a__g_e", "a_g_e", "A_ge", "ag e", "ag_e", "a ge", "Age", "AGE"]
    (issue,) = _found(_module(*spellings), _compiled("age"))
    assert re.findall(r"`([^`]*)`", issue.split(". Give")[0])[2:] == sorted(spellings)


@pytest.mark.parametrize("value", ["age", "5"])
def test_an_inputs_field_of_another_type_declares_nothing(value):
    content = f"format: rulespec/v1\ninputs: {value}\nrules: []\n"

    assert len(_found(content, _compiled("age"))) == 1
    assert _found("- age\n", _compiled("age")) == []


def test_an_entry_without_a_name_declares_nothing():
    for entry in ({"entity": "Person"}, {"name": 7}, ["age"]):
        (issue,) = _found(_module(entry), _compiled("age"))
        assert "reads `age`" in issue


@pytest.mark.parametrize(
    "compiled",
    [
        {},
        {"metadata": None},
        {"metadata": ["input_catalog"]},
        {"metadata": {}},
        {"metadata": {"input_catalog": "none"}},
        {"metadata": {"input_catalog": []}},
    ],
)
def test_a_compiled_module_without_a_catalog_is_refused(compiled):
    (issue,) = _found(_module("age"), compiled)

    assert "has no usable input catalog" in issue


PATH = "statutes/7/2015/f.yaml"
IMPORTED = "statutes/7/2014/a.yaml"


def _pipeline(tmp_path: Path, *, new: bool, engine: Path) -> ValidatorPipeline:
    corpus = tmp_path / "axiom-corpus"
    provisions = corpus / "data/corpus/provisions/us/statute/v1.jsonl"
    provisions.parent.mkdir(parents=True)
    provisions.write_text(
        json.dumps(
            {
                "id": "1",
                "jurisdiction": "us",
                "document_class": "statute",
                "version": "v1",
                "citation_path": "us/statute/7/2015/f",
                "body": "Text.",
                "source_path": "sources/us/statute/7.xml",
                "source_format": "uslm",
                "source_as_of": "2026-01-01",
                "expression_date": "2026-01-01",
            }
        )
        + "\n"
    )
    return ValidatorPipeline(
        policy_repo_path=tmp_path / "rulespec-us" / "us",
        axiom_rules_path=engine,
        enable_oracles=False,
        enforce_repository_layout=False,
        require_complete_source_unit=new,
        source_citation_path="us/statute/7/2015/f",
        local_corpus_release=bind_test_corpus_release(
            corpus, "test-release", [("us", "statute", "v1")]
        ),
    )


def _input_findings(pipeline: ValidatorPipeline, modules: dict[str, str]) -> list:
    """Store the modules and return the findings of the first one."""

    files = [Path(pipeline.policy_repo_path) / path for path in modules]
    for file, content in zip(files, modules.values(), strict=True):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content)
    return [
        issue for issue in pipeline._run_ci(files[0]).issues if "-input] " in str(issue)
    ]


def _compiles_to(pipeline: ValidatorPipeline, payload: dict | None) -> None:
    done = subprocess.CompletedProcess([], 1 if payload is None else 0, "", "")
    pipeline._compile_rulespec_to_artifact = lambda *_: (  # type: ignore[method-assign]
        done,
        payload,
    )


def test_a_module_that_does_not_compile_gets_the_compile_finding_only(tmp_path):
    pipeline = _pipeline(tmp_path, new=True, engine=tmp_path / "no-engine")
    _compiles_to(pipeline, None)

    assert _input_findings(pipeline, {PATH: _module("age")}) == []


def test_a_file_outside_the_module_folders_is_not_compared(tmp_path):
    pipeline = _pipeline(tmp_path, new=True, engine=tmp_path / "no-engine")
    program = {"program": {"parameters": [], "derived": [], "relations": []}}
    _compiles_to(pipeline, {**program, **_compiled("age", prefix="us:f#input.")})

    assert _input_findings(pipeline, {"programs/f.yaml": _module("age")}) == []


def test_only_a_new_module_is_compared(tmp_path):
    program = {"program": {"parameters": [], "derived": [], "relations": []}}
    compiled = {**program, **_compiled("noncitizen")}

    for new, count in ((True, 1), (False, 0)):
        pipeline = _pipeline(tmp_path / str(new), new=new, engine=tmp_path)
        _compiles_to(pipeline, compiled)
        assert len(_input_findings(pipeline, {PATH: _module("non citizen")})) == count


def _rule(name: str, formula: str, dtype: str = "Judgment") -> dict:
    version = {"effective_from": "2024-01-01", "formula": formula}
    frame = {"entity": "Household", "dtype": dtype, "period": "Month"}
    return {"name": name, "kind": "derived", **frame, "versions": [version]}


def _table(name: str, index: str) -> dict:
    version = {"effective_from": "2024-01-01", "values": {1: 10, 2: 20}}
    frame = {"kind": "parameter", "dtype": "Integer", "indexed_by": index}
    return {"name": name, **frame, "versions": [version]}


def _source(inputs: list[str], *rules: dict, imports: tuple[str, ...] = ()) -> str:
    frame = {"entity": "Household", "dtype": "Integer", "period": "Month"}
    verification = {"corpus_citation_path": "us/statute/7/2015/f"}
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": verification},
            "imports": list(imports),
            "inputs": [{"name": name, **frame} for name in inputs],
            "rules": list(rules),
        },
        sort_keys=False,
    )


MEMBERS = {
    "name": "member_of_household",
    "kind": "data_relation",
    "data_relation": {"arity": 2, "arguments": ["Person", "Household"]},
}
RATE = {
    "name": "rate",
    "kind": "parameter",
    "dtype": "Integer",
    "versions": [{"effective_from": "2024-01-01", "formula": "1"}],
}
BAND = _source(["age"], _rule("band", "age", "Integer"))
CAP_AT_RATE = _rule("amount", "cap[rate]", "Integer")
CAP_OF_MEMBERS = _rule("amount", "cap[len(member_of_household)]", "Integer")
CAP = [_table("cap", "band"), _rule("amount", "cap[band]", "Integer")]


@pytest.mark.parametrize(
    ("content", "undeclared", "declared_as"),
    [
        (_source(["age"], _rule("old", "age > 60")), None, []),
        (_source(["Age"], _rule("old", "age > 60")), "age", ["Age"]),
        (_source(["age"], _rule("old", "age > limit")), "limit", []),
        # A table index: an imported rule or a local rule computes it, or nothing.
        (_source([], *CAP, imports=("us:statutes/7/2014/a#band",)), None, []),
        (_source(["age"], _rule("band", "age", "Integer"), *CAP), None, []),
        (_source([], *CAP), "band", []),
        # The label is a parameter, or a mere name. No formula reads it as an input.
        (_source([], RATE, _table("cap", "rate"), CAP_AT_RATE), None, []),
        (_source([], MEMBERS, _table("cap", "size"), CAP_OF_MEMBERS), None, []),
        # A parameter has the name, but the sum reads an input of each member.
        (
            _source(
                [],
                MEMBERS,
                RATE,
                _table("cap", "rate"),
                _rule("total", "sum(member_of_household.rate)", "Integer"),
            ),
            "rate",
            [],
        ),
        # The name of a relation is no value: the formula reads an input.
        (
            _source(["age"], MEMBERS, _rule("old", "age > 1 and member_of_household")),
            "member_of_household",
            [],
        ),
    ],
    ids=[
        "declared",
        "another spelling",
        "no entry",
        "index from an import",
        "index of a local rule",
        "index that nothing computes",
        "label is a parameter",
        "label is a mere name",
        "sum over the name of a parameter",
        "name of a relation",
    ],
)
def test_the_real_engine_and_the_check_agree(
    real_engine, tmp_path, content, undeclared, declared_as
):
    pipeline = _pipeline(tmp_path, new=True, engine=real_engine.root)

    found = _input_findings(pipeline, {PATH: content, IMPORTED: BAND})

    assert [(issue.check, issue.found) for issue in found] == (
        [(UNDECLARED_INPUT.id, json.dumps(declared_as) if declared_as else "no entry")]
        if undeclared
        else []
    )
    for issue in found:
        assert issue.expected == f"an `inputs` entry with the name `{undeclared}`"
        assert issue.subject.module == "us/statutes/7/2015/f.yaml"


def test_the_real_engine_names_a_declared_input_that_nothing_reads(
    real_engine, tmp_path
):
    pipeline = _pipeline(tmp_path, new=True, engine=real_engine.root)
    content = _source(["age", "sf pss"], _rule("old", "age > 60"))

    (issue,) = _input_findings(pipeline, {PATH: content})

    assert (issue.check, issue.found) == (UNREAD_INPUT.id, '["sf pss"]')


def test_a_path_that_the_engine_does_not_take_gives_no_input_finding(
    real_engine, tmp_path
):
    # On main as us/statutes/42/1437c\u20131.yaml: git prints this path in quotes.
    pipeline = _pipeline(tmp_path, new=True, engine=real_engine.root)
    path = "statutes/42/1437c\u20131.yaml"

    assert (
        _input_findings(pipeline, {path: _source(["Age"], _rule("old", "age"))}) == []
    )
    assert any(
        "compile failed" in str(issue)
        for issue in pipeline._run_ci(Path(pipeline.policy_repo_path) / path).issues
    )
