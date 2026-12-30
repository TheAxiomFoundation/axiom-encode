"""No rule takes the name of a rule of a containing or a contained provision."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from axiom_encode.harness import rule_names_above_and_below as names
from axiom_encode.harness.rule_names_above_and_below import (
    find_rule_names_taken_above_or_below,
    modules_above,
)
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.release_object_fixtures import bind_test_corpus_release

# Modules that are on main for a whole subsection, and a paragraph of each.
PARENTS = [
    (
        "us/regulations/7-cfr/273/2/j.yaml",
        "us/regulations/7-cfr/273/2/j/2/i.yaml",
        "snap_regular_categorically_eligible",
    ),
    (
        "us/regulations/7-cfr/273/5.yaml",
        "us/regulations/7-cfr/273/5/b/1.yaml",
        "snap_student_enrollment_status_active",
    ),
    (
        "us/statutes/7/2015/e.yaml",
        "us/statutes/7/2015/e/8.yaml",
        "student_minimum_employment_hours_per_week",
    ),
]


def _module(*rules: str) -> str:
    return "format: rulespec/v1\nrules:\n" + "".join(
        f"  - name: {rule}\n    kind: derived\n" for rule in rules
    )


def _store(root: Path, relative: str, *rules: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_module(*rules))
    return path


def _found(root: Path, relative: str, *rules: str) -> list[str]:
    return [
        str(issue)
        for issue in find_rule_names_taken_above_or_below(
            _module(*rules), root / relative
        )
    ]


@pytest.mark.parametrize(("parent", "child", "name"), PARENTS)
def test_a_name_of_the_containing_provision_is_refused(tmp_path, parent, child, name):
    _store(tmp_path, parent, "other_rule", name)

    (issue,) = _found(tmp_path, child, "own_rule", name)

    assert issue.startswith(f"Rule name taken above or below: rule `{name}` is also")
    assert f"`{parent.partition('/')[2]}`" in issue


@pytest.mark.parametrize(("parent", "child", "name"), PARENTS)
def test_a_name_of_a_contained_provision_is_refused(tmp_path, parent, child, name):
    _store(tmp_path, child, name)

    (issue,) = _found(tmp_path, parent, "other_rule", name)

    assert f"rule `{name}` is also a rule of `{child.partition('/')[2]}`" in issue


@pytest.mark.parametrize(("parent", "child", "name"), PARENTS)
def test_other_names_pass(tmp_path, parent, child, name):
    _store(tmp_path, parent, name)
    _store(tmp_path, child, f"{name}_by_paragraph")

    assert _found(tmp_path, child, f"{name}_by_paragraph") == []
    assert _found(tmp_path, parent, name) == []


def test_every_level_above_and_below_is_read(tmp_path):
    _store(tmp_path, "us/statutes/26/63.yaml", "first")
    _store(tmp_path, "us/statutes/26/63/c.yaml", "second")
    _store(tmp_path, "us/statutes/26/63/c/6/A.yaml", "third")
    _store(tmp_path, "us/statutes/26/63/c/6/A/i/I.yaml", "fourth")

    found = _found(
        tmp_path, "us/statutes/26/63/c/6.yaml", "first", "second", "third", "fourth"
    )

    assert [issue.split("`")[1:4:2] for issue in found] == [
        ["second", "statutes/26/63/c.yaml"],
        ["first", "statutes/26/63.yaml"],
        ["fourth", "statutes/26/63/c/6/A/i/I.yaml"],
        ["third", "statutes/26/63/c/6/A.yaml"],
    ]


def test_a_module_directly_below_the_root_is_compared_with_those_below(tmp_path):
    _store(tmp_path, "us-xx/policies/manual/1.yaml", "shared")

    (issue,) = _found(tmp_path, "us-xx/policies/manual.yaml", "shared")

    assert "`policies/manual/1.yaml`" in issue


@pytest.mark.parametrize(
    "other",
    [
        # Not on the path: a neighbour, a provision with a like name, another
        # jurisdiction, another root.
        "us/statutes/7/2015/d.yaml",
        "us/statutes/7/2015/e/7.yaml",
        "us/statutes/7/2015/e/80.yaml",
        "us/statutes/7/20.yaml",
        "us-xx/statutes/7/2015/e.yaml",
        "us/regulations/7/2015/e.yaml",
        # A companion test holds no rule of the program.
        "us/statutes/7/2015/e.test.yaml",
        "us/statutes/7/2015/e/8/A.test.yaml",
        # The file itself.
        "us/statutes/7/2015/e/8.yaml",
    ],
)
def test_a_module_that_is_not_on_the_path_is_not_read(tmp_path, other):
    _store(tmp_path, other, "shared")

    assert _found(tmp_path, "us/statutes/7/2015/e/8.yaml", "shared") == []


HOUSEHOLD = "{predicate: member_of_household, arity: 2, arguments: [Household, Person]}"
TAX_UNIT = HOUSEHOLD.replace("[Household", "[TaxUnit")


def _pair(root: Path, above: tuple[str, str], below: tuple[str, str]) -> int:
    """Count the findings in the module below and in the module above."""

    texts = [
        "format: rulespec/v1\nrules:\n"
        f"  - name: shared\n    kind: {kind}\n    data_relation: {relation}\n"
        for kind, relation in (above, below)
    ]
    paths = [root / "us/statutes/7/2015/e.yaml", root / "us/statutes/7/2015/e/8.yaml"]
    paths[1].parent.mkdir(parents=True, exist_ok=True)
    for path, text in zip(paths, texts, strict=True):
        path.write_text(text)
    first, second = (
        len(find_rule_names_taken_above_or_below(text, path))
        for path, text in zip(paths, texts, strict=True)
    )
    assert first == second
    return first


@pytest.mark.parametrize(
    ("above", "below"),
    [
        (("parameter", "null"), ("derived", "null")),
        (("parameter", "null"), ("parameter", "null")),
        (("derived_relation", "null"), ("derived_relation", "null")),
        (("data_relation", HOUSEHOLD), ("derived", "null")),
        (("data_relation", HOUSEHOLD), ("parameter", HOUSEHOLD)),
        (("data_relation", HOUSEHOLD), ("derived_relation", "null")),
        # One name for two relations: the compiler refuses the program.
        (("data_relation", HOUSEHOLD), ("data_relation", TAX_UNIT)),
        (("data_relation", HOUSEHOLD), ("data_relation", "null")),
        ((" Derived ", "null"), ("derived", "null")),
        (("null", "null"), ("null", "null")),
    ],
)
def test_every_kind_of_rule_that_the_compiler_refuses_counts(tmp_path, above, below):
    assert _pair(tmp_path, above, below) == 1


@pytest.mark.parametrize(
    ("above", "below"),
    [
        # Each module that aggregates over a data relation must declare it.
        (("data_relation", HOUSEHOLD), ("data_relation", HOUSEHOLD)),
        ((" Data_Relation ", HOUSEHOLD), ("data_relation", HOUSEHOLD)),
        # The compiler does not take a source relation for a rule.
        (("source_relation", "null"), ("source_relation", "null")),
        (("source_relation", "null"), ("derived", "null")),
        (("source_relation", "null"), ("data_relation", HOUSEHOLD)),
    ],
)
def test_relations_that_the_compiler_takes_together_pass(tmp_path, above, below):
    assert _pair(tmp_path, above, below) == 0


def test_blanks_around_a_name_do_not_hide_it(tmp_path):
    _store(tmp_path, "us/statutes/7/2015/e.yaml", "' shared '")

    for name in ("shared", "' shared '"):
        assert len(_found(tmp_path, "us/statutes/7/2015/e/8.yaml", name)) == 1


def test_a_second_rule_with_the_name_counts(tmp_path):
    relation = (
        f"  - name: shared\n    kind: data_relation\n    data_relation: {HOUSEHOLD}\n"
    )
    parent = _store(tmp_path, "us/statutes/7/2015/e.yaml")
    parent.write_text(_module("shared") + relation)
    content = f"format: rulespec/v1\nrules:\n  - other\n{relation}"

    (issue,) = find_rule_names_taken_above_or_below(
        content, tmp_path / "us/statutes/7/2015/e/8.yaml"
    )

    assert "rule `shared` is also a rule of `statutes/7/2015/e.yaml`" in issue


@pytest.mark.parametrize("content", ["", "rules: {}\n", "rules: [", "- a\n"])
def test_a_module_that_cannot_be_read_gives_no_finding(tmp_path, content):
    parent = _store(tmp_path, "us/statutes/7/2015/e.yaml")
    parent.write_text(content)

    assert _found(tmp_path, "us/statutes/7/2015/e/8.yaml", "shared") == []


def test_the_findings_of_one_module_are_in_the_order_of_the_names(tmp_path):
    rules = [f"rule_{letter}" for letter in "hbgacfed"]
    _store(tmp_path, "us/statutes/7/2015/e.yaml", *rules)

    found = _found(tmp_path, "us/statutes/7/2015/e/8.yaml", *rules)

    assert [issue.split("`")[1] for issue in found] == sorted(rules)


def test_a_file_outside_the_module_folders_is_not_compared(tmp_path):
    _store(tmp_path, "scratch/a.yaml", "shared")

    assert modules_above(Path("scratch/a/b.yaml")) is None
    assert _found(tmp_path, "scratch/a/b.yaml", "shared") == []


def test_the_nearest_folder_of_modules_ends_the_path(tmp_path):
    _store(tmp_path, "statutes/us.yaml", "shared")

    path = tmp_path / "statutes/us/statutes/7/2015.yaml"

    assert modules_above(path) == [tmp_path / "statutes/us/statutes/7.yaml"]
    assert _found(tmp_path, "statutes/us/statutes/7/2015.yaml", "shared") == []


def test_the_finding_has_the_declared_check(tmp_path):
    _store(tmp_path, "us/statutes/7/2015/e.yaml", "shared")

    (issue,) = find_rule_names_taken_above_or_below(
        _module("shared"), tmp_path / "us/statutes/7/2015/e/8.yaml"
    )

    assert issue.check == names.CHECK_NAME_ABOVE_OR_BELOW.id


def test_validation_runs_the_check(tmp_path):
    root = tmp_path / "rulespec-us/us"
    _store(root, "statutes/7/2015/e.yaml", "shared")
    child = _store(root, "statutes/7/2015/e/8.yaml", "shared", "own_rule")
    corpus = tmp_path / "axiom-corpus"
    provisions = corpus / "data/corpus/provisions/us/statute/v1.jsonl"
    provisions.parent.mkdir(parents=True)
    provisions.write_text(
        '{"id": "1", "jurisdiction": "us", "document_class": "statute", '
        '"version": "v1", "citation_path": "us/statute/7/2015/e", "body": "Text."}\n'
    )
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        enforce_repository_layout=False,
        local_corpus_release=bind_test_corpus_release(
            corpus, "test-release", [("us", "statute", "v1")]
        ),
    )
    program = {"program": {"parameters": [], "derived": [], "relations": []}}
    pipeline._compile_rulespec_to_artifact = lambda *_: (  # type: ignore[method-assign]
        subprocess.CompletedProcess(["axiom-rules-engine"], 0, "", ""),
        program,
    )

    found = [
        issue
        for issue in pipeline._run_ci(child).issues
        if str(issue).startswith("Rule name taken above or below: ")
    ]

    assert len(found) == 1
