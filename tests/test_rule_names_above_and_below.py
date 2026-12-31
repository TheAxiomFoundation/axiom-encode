"""No rule takes the name of a rule of a containing or a contained provision."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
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
    # `compile:import/ancestor-module` refuses an import of the module above.
    assert "declare an input with that name" in issue and "import that" not in issue


@pytest.mark.parametrize(("parent", "child", "name"), PARENTS)
def test_a_name_of_a_contained_provision_is_refused(tmp_path, parent, child, name):
    _store(tmp_path, child, name)

    (issue,) = _found(tmp_path, parent, "other_rule", name)

    assert f"rule `{name}` is also a rule of `{child.partition('/')[2]}`" in issue
    assert "import that rule instead" in issue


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


# The two forms that landed modules and the prompt use for one relation.
LANDED = "{predicate: member_of_household, arity: 2, arguments: [Household, Person]}"
PROMPT = "{arity: 2, arguments: [Household, Person]}"
TAX_UNIT = "{arity: 2, arguments: [TaxUnit, Person]}"
THREE = "{arity: 3, arguments: [Household, Person, Person]}"
DERIVED = "{arity: 2, source_relation: base}"


def _pair(root: Path, above: tuple[str, str], below: tuple[str, str]) -> int:
    """Count the findings in the module below and in the module above."""

    texts = [
        "format: rulespec/v1\nrules:\n"
        f"  - name: shared\n    kind: {kind}\n    {kind.strip(' "').lower()}: {relation}\n"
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
        (("data_relation", LANDED), ("derived", "null")),
        (("data_relation", LANDED), ("parameter", "{arity: 2}")),
        (("derived_relation", DERIVED), ("derived", "{arity: 2}")),
        # Two relations, but the compiler can refuse a formula over them.
        (("data_relation", LANDED), ("data_relation", THREE)),
        (("data_relation", LANDED), ("derived_relation", "{source_relation: base}")),
        # Relations that do not say their arity.
        (("data_relation", "null"), ("data_relation", "null")),
        (("data_relation", "{}"), ("data_relation", "{}")),
        (("data_relation", "[2]"), ("data_relation", "two")),
        (('" Derived "', "null"), ("derived", "null")),
        (("null", "null"), ("null", "null")),
    ],
)
def test_every_other_pair_of_rules_counts(tmp_path, above, below):
    assert _pair(tmp_path, above, below) == 1


@pytest.mark.parametrize(
    ("above", "below"),
    [
        # Each module that aggregates over a relation declares it.
        (("data_relation", LANDED), ("data_relation", LANDED)),
        (("data_relation", LANDED), ("data_relation", PROMPT)),
        (("data_relation", LANDED), ("data_relation", TAX_UNIT)),
        (("data_relation", LANDED), ("derived_relation", DERIVED)),
        (("derived_relation", DERIVED), ("derived_relation", DERIVED)),
        (('" Data_Relation "', LANDED), ("data_relation", LANDED)),
        # The compiler does not take a source relation for a rule.
        (("source_relation", "null"), ("source_relation", "null")),
        (("source_relation", "null"), ("derived", "null")),
        (("source_relation", "null"), ("data_relation", LANDED)),
    ],
)
def test_relations_that_the_compiler_takes_together_pass(tmp_path, above, below):
    assert _pair(tmp_path, above, below) == 0


def test_a_folder_name_with_a_dot_is_read_whole(tmp_path):
    # On main: us-mi/statutes/206.30.yaml.
    _store(tmp_path, "us-mi/statutes/206.30.yaml", "shared")
    _store(tmp_path, "us-mi/statutes/206.yaml", "shared")

    (issue,) = _found(tmp_path, "us-mi/statutes/206.30/7.yaml", "shared")

    assert "`statutes/206.30.yaml`" in issue


def test_a_path_that_is_not_ascii_is_read_like_any_other(tmp_path):
    # On main: us/statutes/42/1437c\u20131.yaml. Git prints this path in quotes.
    _store(tmp_path, "us/statutes/42/1437c\u20131.yaml", "shared")

    (issue,) = _found(tmp_path, "us/statutes/42/1437c\u20131/a.yaml", "shared")

    assert "`statutes/42/1437c\u20131.yaml`" in issue


@pytest.mark.parametrize("folder", sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
def test_each_folder_of_modules_is_known(tmp_path, folder):
    _store(tmp_path, f"us/{folder}/7.yaml", "shared")

    assert len(_found(tmp_path, f"us/{folder}/7/a.yaml", "shared")) == 1


def test_the_modules_below_come_in_the_order_of_their_paths(tmp_path):
    for name in "cab":
        _store(tmp_path, f"us/statutes/7/2015/e/{name}.yaml", "shared")

    found = _found(tmp_path, "us/statutes/7/2015/e.yaml", "shared")

    assert [issue.split("`")[3][-6] for issue in found] == ["a", "b", "c"]


def test_blanks_around_a_name_do_not_hide_it(tmp_path):
    _store(tmp_path, "us/statutes/7/2015/e.yaml", "' shared '")

    for name in ("shared", "' shared '"):
        assert len(_found(tmp_path, "us/statutes/7/2015/e/8.yaml", name)) == 1


def test_a_second_rule_with_the_name_counts(tmp_path):
    relation = (
        f"  - name: shared\n    kind: data_relation\n    data_relation: {LANDED}\n"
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
    _store(tmp_path, "scratch/a/b/c.yaml", "shared")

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


@pytest.mark.parametrize(("new", "count"), [(True, 1), (False, 0)])
def test_the_validation_of_a_new_module_runs_the_check(tmp_path, new, count):
    root = tmp_path / "rulespec-us/us"
    _store(root, "statutes/7/2015/e.yaml", "shared")
    child = _store(root, "statutes/7/2015/e/8.yaml", "shared", "own_rule")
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
                "citation_path": "us/statute/7/2015/e",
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
        source_citation_path="us/statute/7/2015/e",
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

    assert len(found) == count
