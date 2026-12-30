"""The `inputs` list of a new module names the inputs that its rules read."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness.declared_inputs import find_declared_input_issues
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


def _compiled(*slots: str, prefix: str = PREFIX, **imported: str) -> dict:
    return {
        "metadata": {
            "input_catalog": [
                {"slot": slot, "request_names": [f"{prefix}{slot}"]} for slot in slots
            ]
            + [
                {"slot": slot, "request_names": [f"{module}#input.{slot}"]}
                for slot, module in imported.items()
            ]
        }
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

    assert issue.startswith(f"[rulespec:undeclared-input] A rule reads `{READ}`, ")
    assert f" It declares `{declared}`. Give the input one name" in issue


def test_a_name_that_no_rule_can_read_is_unread():
    (issue,) = _found(_module("age", "sf pss_member"), _compiled("age"))

    assert issue.startswith(f"{UNREAD}`sf pss_member`. ")


def test_unread_and_undeclared_names_are_told_apart():
    undeclared, unread = _found(_module("b", "a", "age"), _compiled("age", "income"))

    assert "reads `income`" in undeclared and "It declares" not in undeclared
    assert unread.startswith(f"{UNREAD}`a`, `b`. ")


def test_a_table_index_that_a_rule_computes_needs_no_declaration():
    compiled = _compiled("age", "age_band")

    assert _found(_module("age", rules=("age_band", "cap")), compiled) == []
    assert len(_found(_module("age", rules=("cap",)), compiled)) == 1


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
    assert issue.split("`")[5:-2:2] == sorted(spellings)


def test_a_mapping_from_name_to_entry_declares_its_names():
    content = "format: rulespec/v1\ninputs:\n  age: {entity: Person}\nrules: []\n"

    assert _found(content, _compiled("age")) == []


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
    ],
)
def test_a_compiled_module_without_a_catalog_is_refused(compiled):
    (issue,) = _found(_module("age"), compiled)

    assert "has no usable input catalog" in issue


def test_a_path_that_is_not_ascii_is_compared_like_any_other():
    # On main as us/statutes/42/1437c\u20131.yaml: git prints this path in quotes.
    prefix = "us:statutes/42/1437c\u20131#input."

    assert _found(_module("age"), _compiled("age", prefix=prefix), prefix) == []
    (issue,) = _found(_module("age"), _compiled("ages", prefix=prefix), prefix)[:1]
    assert "reads `ages`" in issue


def _pipeline_findings(
    tmp_path: Path, relative: str, *, new: bool, compiles: bool = True
) -> list[str]:
    root = tmp_path / "rulespec-us" / "us"
    rules_file = root / relative
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(_module("non citizen"))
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
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        enforce_repository_layout=False,
        require_complete_source_unit=new,
        source_citation_path="us/statute/7/2015/f",
        local_corpus_release=bind_test_corpus_release(
            corpus, "test-release", [("us", "statute", "v1")]
        ),
    )
    prefix = f"us:{relative.removesuffix('.yaml')}#input."
    program = {
        "program": {"parameters": [], "derived": [], "relations": []},
        **_compiled("noncitizen", prefix=prefix),
    }
    pipeline._compile_rulespec_to_artifact = lambda *_: (  # type: ignore[method-assign]
        subprocess.CompletedProcess(
            ["axiom-rules-engine"], 0 if compiles else 1, "", ""
        ),
        program if compiles else None,
    )
    return [
        str(issue)
        for issue in pipeline._run_ci(rules_file).issues
        if "-input] " in str(issue)
    ]


@pytest.mark.parametrize(
    "relative", ["statutes/7/2015/f.yaml", "statutes/42/1437c\u20131.yaml"]
)
def test_the_validation_of_a_new_module_compares_the_two(tmp_path, relative):
    (issue,) = _pipeline_findings(tmp_path, relative, new=True)

    assert "reads `noncitizen`" in issue and "It declares `non citizen`." in issue


def test_the_validation_of_a_landed_module_does_not(tmp_path):
    assert _pipeline_findings(tmp_path, "statutes/7/2015/f.yaml", new=False) == []


def test_a_module_that_does_not_compile_gets_the_compile_finding_only(tmp_path):
    path = "statutes/7/2015/f.yaml"

    assert _pipeline_findings(tmp_path, path, new=True, compiles=False) == []
