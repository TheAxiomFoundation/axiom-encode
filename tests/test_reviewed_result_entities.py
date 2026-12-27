"""The written-down entities of results in old rule files (#3264)."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import reviewed_result_entities as registry
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.validator_pipeline import (
    build_existing_target_oracle_contract,
    find_existing_target_oracle_contract_issues,
)

FIXTURES = Path(__file__).parent / "fixtures" / "reviewed_result_entities"
LINES = registry.load_reviewed_result_entities()
# These files have no copy among the fixtures; any other file without one fails
# the test. Their results are named here a second time, so that a misspelled line
# is noticed: it would do nothing.
WITHOUT_COPY = {
    "us/statutes/26/24.yaml": {
        "ctc_before_advance_payments",
        "ctc_maximum_before_phaseout",
        "ctc_qualifying_children_count",
    },
    "us/statutes/26/32.yaml": {
        "eitc",
        "eitc_child_count",
        "eitc_demographic_eligible",
        "eitc_maximum",
        "eitc_phase_in_rate",
        "eitc_phase_out_rate",
        "eitc_phase_out_start",
        "eitc_phased_in",
        "eitc_reduction",
    },
}
COPIED = [line for line in LINES if line.rulespec_path not in WITHOUT_COPY]
PATHS = sorted({line.rulespec_path for line in COPIED})
GOOD = {
    "rulespec_path": "us/statutes/99/1.yaml",
    "rulespec_sha256": "0" * 64,
    "rule": "credit",
    "entity": "TaxUnit",
    "citation_path": "us/statute/99/1",
    "words": "the taxpayer",
    "reason": "One credit for one return.",
}


def old_file(path):
    return (FIXTURES / path).read_bytes().decode("utf-8")


def anchor(path):
    return path.removesuffix(".yaml").replace("/", ":", 1)


def contract(content, target):
    """The contract of a file, as if every rule of it were mapped."""
    names = [rule["name"] for rule in yaml.safe_load(content)["rules"]]
    return build_existing_target_oracle_contract(
        content,
        target=target,
        policyengine_registry=SimpleNamespace(
            mappings_by_legal_id={f"{target}#{name}": object() for name in names}
        ),
    )


def asked(content, target):
    """The other entity that the check asks for, for each result that has one."""
    return {
        surface.name: surface.replacement_entity
        for surface in contract(content, target).surfaces
        if surface.replacement_entity
    }


def with_entity(content, name, entity):
    payload = yaml.safe_load(content)
    for rule in payload["rules"]:
        if rule["name"] == name:
            rule["entity"] = entity
    return yaml.safe_dump(payload)


def use(monkeypatch, entities):
    """Let the check read these entities in place of the registry's."""
    monkeypatch.setattr(
        validator_pipeline, "reviewed_result_entities", lambda *_args: entities
    )


def test_every_other_file_has_a_copy_and_every_copy_has_a_line():
    copies = {
        path.relative_to(FIXTURES).as_posix() for path in FIXTURES.rglob("*.yaml")
    }
    assert copies == set(PATHS)


@pytest.mark.parametrize("path", sorted(WITHOUT_COPY))
def test_the_lines_of_a_file_without_a_copy_are_the_ones_named_here(path):
    lines = [line for line in LINES if line.rulespec_path == path]
    assert {line.rule for line in lines} == WITHOUT_COPY[path]
    assert {line.entity for line in lines} == {"TaxUnit"}


def test_a_file_has_one_digest():
    digests = {(line.rulespec_path, line.rulespec_sha256) for line in LINES}
    assert len(digests) == len({path for path, _digest in digests})


@pytest.mark.parametrize("line", COPIED, ids=lambda line: line.rule)
def test_a_line_says_what_the_old_file_declares(line):
    content = old_file(line.rulespec_path)
    declared = [
        rule["entity"]
        for rule in yaml.safe_load(content)["rules"]
        if rule["name"] == line.rule
    ]
    assert declared == [line.entity]
    found = registry.reviewed_result_entities(anchor(line.rulespec_path), content)
    assert found[line.rule] == line.entity


@pytest.mark.parametrize("line", COPIED, ids=lambda line: line.rule)
def test_the_check_keeps_the_entity_of_a_line_and_refuses_another(line):
    content = old_file(line.rulespec_path)
    old = contract(content, anchor(line.rulespec_path))
    place = f"`{anchor(line.rulespec_path)}#{line.rule}`"
    for entity, refused in ((line.entity, False), ("Person", True)):
        replacement = with_entity(content, line.rule, entity)
        issues = find_existing_target_oracle_contract_issues(replacement, old)
        assert any(place in issue for issue in issues) is refused


@pytest.mark.parametrize("path", PATHS)
def test_only_the_results_of_the_lines_change(path, monkeypatch):
    content, target = old_file(path), anchor(path)
    now = contract(content, target)
    use(monkeypatch, {})
    before = contract(content, target)
    assert now.inputs == before.inputs
    changed = {
        old.name
        for old, new in zip(before.surfaces, now.surfaces, strict=True)
        if old != new
    }
    # Each line is needed: without it the check asks for a person.
    assert changed == {line.rule for line in LINES if line.rulespec_path == path}
    assert {asked(content, target)[name] for name in changed} == {"Person"}


@pytest.mark.parametrize("path", PATHS)
def test_a_line_holds_for_one_exact_file_only(path):
    content, target = old_file(path), anchor(path)
    rules = {line.rule for line in LINES if line.rulespec_path == path}
    assert not rules & asked(content, target).keys()
    for other_content, other_target in (
        (content + "\n", target),
        (content, f"{target}/a"),
        (content, target.replace("us:", "us-ny:")),
    ):
        assert rules <= asked(other_content, other_target).keys()


def test_a_line_with_another_entity_than_the_file_changes_nothing(monkeypatch):
    path = "us/statutes/26/21.yaml"
    content, target = old_file(path), anchor(path)
    use(monkeypatch, {})
    before = asked(content, target)
    use(monkeypatch, dict.fromkeys(before, "Household"))
    assert before and asked(content, target) == before


def test_every_result_of_these_files_that_is_mapped_accepts_itself():
    """The real mappings: a replacement that keeps the old labels passes."""
    mappings = validator_pipeline.load_policyengine_registry()
    for path in PATHS:
        content = old_file(path)
        old = build_existing_target_oracle_contract(
            content, target=anchor(path), policyengine_registry=mappings
        )
        assert find_existing_target_oracle_contract_issues(content, old) == []


@pytest.mark.parametrize(
    "change",
    [
        {"entity": ""},
        {"entity": "taxunit "},
        {"rule": "a*"},
        {"rulespec_path": "us/statutes/99/1"},
        {"rulespec_path": "us statutes/99/1.yaml"},
        {"rulespec_sha256": "0" * 63},
        {"rulespec_sha256": "A" * 64},
        {"citation_path": "26 USC 24"},
        {"words": " "},
        {"reason": "two\nlines"},
        {"reason": None},
        {"note": "an unknown field"},
    ],
)
def test_a_malformed_line_is_refused(change):
    with pytest.raises(ValueError):
        registry.parse_reviewed_result_entities(json.dumps({**GOOD, **change}))


def test_the_reader_refuses_missing_and_double_entries():
    good = json.dumps(GOOD)
    assert len(registry.parse_reviewed_result_entities(good)) == 1
    short = json.dumps({key: GOOD[key] for key in GOOD if key != "words"})
    twice_named = good[:-1] + ', "rule": "other"}'
    for raw in (short, twice_named, f"{good}\n{good}", f"{good}\n\n", "[]"):
        with pytest.raises(ValueError):
            registry.parse_reviewed_result_entities(raw)
    other = json.dumps({**GOOD, "rule": "other"})
    assert len(registry.parse_reviewed_result_entities(f"{good}\n{other}")) == 2


def test_the_registry_is_packaged():
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert re.search(
        r'"src/axiom_encode/harness/data/reviewed_result_entities\.jsonl"', pyproject
    )
