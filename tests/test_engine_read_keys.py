"""A rule or version key the rules engine does not read is refused.

The read keys are derived from the engine's published module schema at the
commit CI pins; see ``axiom_encode/harness/engine_read_keys.py``.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.checks import ValidationIssue, load_checks
from axiom_encode.harness import engine_read_keys as erk
from axiom_encode.harness.engine_read_keys import (
    ENCODER_RULE_KEYS,
    engine_read_keys,
    find_engine_unread_key_issues,
    read_keys_from_engine_schema,
    snapshot_from_engine_checkout,
)
from tests.process_limits import HANG_TIMEOUT_SECONDS

REPO = Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"
CATEGORY = "rulespec:engine-unread-key"
RULE_CHECK = f"{CATEGORY}/rule"
VERSION_CHECK = f"{CATEGORY}/version"
MERGE_CHECK = f"{CATEGORY}/merge-key"
BESIDE_VERSIONS_CHECK = f"{CATEGORY}/rule-field-beside-versions"
BESIDE_VALUES_CHECK = f"{CATEGORY}/formula-beside-values"
ALL_CHECKS = (
    RULE_CHECK,
    VERSION_CHECK,
    MERGE_CHECK,
    BESIDE_VERSIONS_CHECK,
    BESIDE_VALUES_CHECK,
)
ENGINE_SCHEMA_FIXTURE = (
    REPO / "tests/fixtures/engine_read_keys/rulespec-module.v1.schema.json"
)

#: A sample value for each key the engine reads, so the known-good cases hold
#: every one of them. The key lists come from the snapshot, not from here: a
#: key the snapshot gains without a sample fails ``_sample``.
_SAMPLES = {
    "arity": 1,
    "data_relation": {"arity": 1},
    "default": "0",
    "derived_relation": {"arity": 2},
    "description": "text",
    "dtype": "Money",
    "effective_from": "2025-10-01",
    "effective_to": "2026-09-30",
    "entity": "Household",
    "formula": "1",
    "from": "2025-10-01",
    "indexed_by": "household_size",
    "kind": "parameter",
    "label": "text",
    "name": "limit",
    "period": "Month",
    "rounding": "nearest",
    "source": "text",
    "source_relation": {"type": "sets"},
    "source_url": "https://example.test/",
    "sources": [{"citation": "text"}],
    "status": "encoded",
    "to": "2026-09-30",
    "unit": "USD",
    "values": {1: 2152},
    "verification": {"note": "text"},
    "versions": [{"effective_from": "2025-10-01", "formula": "1"}],
}


def _sample(key: str):
    assert key in _SAMPLES, f"add a sample value for the engine key `{key}`"
    return _SAMPLES[key]


def _module(version_extra: dict | None = None, rule_extra: dict | None = None) -> str:
    version = {"effective_from": "2025-10-01", "formula": "1.65"}
    version.update(version_extra or {})
    rule = {
        "name": "gross_income_limit_rate",
        "kind": "parameter",
        "dtype": "Rate",
        "versions": [version],
    }
    rule.update(rule_extra or {})
    return yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]}, sort_keys=False)


def _checks(content: str) -> list[tuple[str, str]]:
    issues = find_engine_unread_key_issues(content, module="us/policies/x/page-2.yaml")
    assert all(isinstance(issue, ValidationIssue) for issue in issues)
    return [(issue.check, issue.found) for issue in issues]


# --- known-bad ---------------------------------------------------------------


def test_an_end_date_under_an_unknown_key_is_refused():
    # The observed case: the end date of a parameter version, written under a
    # key the engine ignores, so the version never ends.
    content = _module(version_extra={"effective_until": "2026-09-30"})
    (issue,) = find_engine_unread_key_issues(content, module="us/p/page-2.yaml")
    assert issue.check == VERSION_CHECK
    assert issue.found == "effective_until"
    assert issue.subject.rule == "gross_income_limit_rate"
    assert issue.subject.module == "us/p/page-2.yaml"
    assert issue.subject.field == "rules[0].versions[0].effective_until"
    assert issue.startswith("[rulespec:engine-unread-key] Version 1 of rule ")
    assert "effective_to" in issue.expected


def test_a_misspelt_start_date_key_is_refused():
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "limit",
                    "kind": "parameter",
                    "versions": [{"effective_form": "2025-10-01", "formula": "1"}],
                }
            ],
        }
    )
    assert _checks(content) == [(VERSION_CHECK, "effective_form")]


@pytest.mark.parametrize("key", ["condition", "applies_if", "note", "value", "source"])
def test_an_unknown_key_beside_a_formula_is_refused(key):
    assert _checks(_module(version_extra={key: "text"})) == [(VERSION_CHECK, key)]


@pytest.mark.parametrize("key", ["visibility", "private", "effective_until"])
def test_an_unknown_rule_key_is_refused(key):
    assert _checks(_module(rule_extra={key: "text"})) == [(RULE_CHECK, key)]


def test_every_unknown_key_is_reported_at_its_own_place():
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {"name": "a", "kind": "parameter", "versions": [{"formula": "1"}]},
                {
                    "name": "b",
                    "kind": "parameter",
                    "note": "x",
                    "versions": [
                        {"effective_from": "2024-10-01", "formula": "1"},
                        {"effective_from": "2025-10-01", "until": "x", "formula": "2"},
                    ],
                },
            ],
        },
        sort_keys=False,
    )
    issues = find_engine_unread_key_issues(content)
    assert [(issue.check, issue.subject.field) for issue in issues] == [
        (RULE_CHECK, "rules[1].note"),
        (VERSION_CHECK, "rules[1].versions[1].until"),
    ]
    assert len({issue.fingerprint for issue in issues}) == 2


def test_a_key_that_is_not_plain_text_is_refused_and_shown_on_one_line():
    content = (
        "format: rulespec/v1\n"
        "rules:\n"
        "- name: limit\n"
        "  kind: parameter\n"
        "  2027: x\n"
        "  versions:\n"
        "  - effective_from: '2025-10-01'\n"
        "    formula: '1'\n"
        "    2026: x\n"
        '    "two\\nlines": x\n'
        '    "effective_to ": x\n'
        '    "": x\n'
    )
    assert _checks(content) == [
        (RULE_CHECK, "2027"),
        (VERSION_CHECK, "2026"),
        (VERSION_CHECK, '"two\\nlines"'),
        # Not shown as the key the engine reads.
        (VERSION_CHECK, '"effective_to "'),
        (VERSION_CHECK, '""'),
    ]
    for issue in find_engine_unread_key_issues(content):
        # A candidate's key cannot add a line to the message or the locator.
        assert "\n" not in issue
        assert "\n" not in issue.subject.field
    padded = find_engine_unread_key_issues(content)[3]
    assert "`effective_to`" not in padded and '`"effective_to "`' in padded


def test_the_expected_text_lists_the_keys_of_its_own_level():
    rule_issue, version_issue = find_engine_unread_key_issues(
        _module(version_extra={"note": "x"}, rule_extra={"note": "x"})
    )
    assert (rule_issue.check, version_issue.check) == (RULE_CHECK, VERSION_CHECK)
    assert "metadata" in rule_issue.expected and "proof" in rule_issue.expected
    assert "metadata" not in version_issue.expected
    assert "proof" not in version_issue.expected
    assert version_issue.expected == (
        "only keys the engine reads: effective_from, effective_to, formula, "
        "from, to, values"
    )


def test_a_rule_without_a_usable_name_is_still_reported():
    content = (
        "format: rulespec/v1\n"
        "rules:\n"
        "- kind: parameter\n"
        "  note: x\n"
        "- name: ''\n"
        "  note: x\n"
        "- name: 7\n"
        "  note: x\n"
    )
    issues = find_engine_unread_key_issues(content)
    assert [issue.subject.rule for issue in issues] == ["?", "?", "?"]
    assert all(issue.startswith(f"[{CATEGORY}] Rule `?` has") for issue in issues)


def test_rules_after_a_rule_without_a_version_list_are_still_judged():
    content = (
        "format: rulespec/v1\n"
        "rules:\n"
        "- name: a\n"
        "  versions: text\n"
        "- name: b\n"
        "  versions:\n"
        "  - text\n"
        "  - effective_until: x\n"
        "- name: c\n"
        "  note: x\n"
    )
    assert _checks(content) == [
        (VERSION_CHECK, "effective_until"),
        (RULE_CHECK, "note"),
    ]


@pytest.mark.parametrize("key", ["values", "value"])
def test_a_legacy_table_key_in_a_rule_is_refused(key):
    # The engine reads `values` in a version only.
    assert _checks(_module(rule_extra={key: {1: 10}})) == [(RULE_CHECK, key)]


def test_a_version_level_source_is_refused():
    # Decided: the engine reads `source` in a rule only.
    assert _checks(_module(version_extra={"source": "7 CFR 273.9"})) == [
        (VERSION_CHECK, "source")
    ]
    assert _checks(_module(rule_extra={"source": "7 CFR 273.9"})) == []


# --- keys the engine knows and still drops -----------------------------------

MERGE_VERSION = """format: rulespec/v1
rules:
- name: limit
  kind: parameter
  dtype: Rate
  versions:
  - effective_from: '2025-10-01'
    <<: {effective_to: '2026-09-30'}
    formula: '1000'
"""
MERGE_RULE = """format: rulespec/v1
rules:
- name: limit
  kind: parameter
  dtype: Rate
  <<: {source: 7 CFR 273.9}
  versions:
  - effective_from: '2025-10-01'
    formula: '1000'
"""
PLAIN = """format: rulespec/v1
rules:
- name: limit
  kind: parameter
  dtype: Rate
  versions:
  - effective_from: '2025-10-01'
    formula: '1000'
"""
TABLE = """format: rulespec/v1
rules:
- name: limit_by_size
  kind: parameter
  dtype: Money
  indexed_by: size
  versions:
  - effective_from: '2025-10-01'
    values:
      1: 10
      2: 20
"""
TABLE_FORMULA_BESIDE_VALUES = TABLE.replace(
    "    values:\n", "    formula: '999'\n    values:\n"
)
TABLE_FORMULA_VERSION = TABLE + "  - effective_from: '2026-10-01'\n    formula: '999'\n"


def _rule_line(line: str) -> str:
    return PLAIN.replace("  versions:\n", f"  {line}\n  versions:\n")


def test_a_merge_key_in_a_version_is_refused():
    # PyYAML applies the merge, so the key check alone sees `effective_to`.
    (issue,) = find_engine_unread_key_issues(MERGE_VERSION, module="us/p/x.yaml")
    assert issue.check == MERGE_CHECK
    assert issue.found == "<<"
    assert issue.subject.field == "rules[0].versions[0].<<"
    assert issue.subject.rule == "limit"
    assert issue.subject.module == "us/p/x.yaml"
    assert issue.startswith(f"[{CATEGORY}] Version 1 of rule `limit` uses")


def test_a_merge_key_in_a_rule_is_refused():
    (issue,) = find_engine_unread_key_issues(MERGE_RULE)
    assert (issue.check, issue.subject.field) == (MERGE_CHECK, "rules[0].<<")
    assert issue.startswith(f"[{CATEGORY}] Rule `limit` uses")


@pytest.mark.parametrize(
    "content",
    [
        # An alias, an explicit merge tag, a merge of several mappings.
        "x: &v {effective_to: '2026-09-30'}\n"
        + PLAIN.replace("    formula", "    <<: *v\n    formula"),
        PLAIN.replace("    formula", "    !!merge <<: {to: '2026-09-30'}\n    formula"),
        PLAIN.replace("    formula", "    <<: [{to: '2026-09-30'}, {}]\n    formula"),
    ],
)
def test_every_form_of_a_merge_key_is_refused(content):
    assert [issue.check for issue in find_engine_unread_key_issues(content)] == [
        MERGE_CHECK
    ]


def test_a_quoted_key_with_the_merge_tag_is_a_merge_key():
    content = PLAIN.replace(
        "    formula", "    !!merge '<<': {to: '2026-09-30'}\n    formula"
    )
    assert [issue.check for issue in find_engine_unread_key_issues(content)] == [
        MERGE_CHECK
    ]


def test_every_check_goes_on_after_a_rule_it_cannot_read():
    # Before each defect: an item that is no mapping, a rule without a
    # version list, a rule with an empty one, and a rule with no table.
    content = """format: rulespec/v1
rules:
- text
- name: a
- name: b
  versions: text
- name: c
  versions: []
- name: d
  versions:
  - effective_from: '2025-10-01'
    formula: '1'
- name: merged
  <<: {source: x}
  versions:
  - effective_from: '2025-10-01'
    <<: {to: '2026-09-30'}
    formula: '1'
- name: unread
  note: x
  versions:
  - effective_from: '2025-10-01'
    note: x
    formula: '1'
- name: dated
  effective_to: '2026-09-30'
  versions:
  - effective_from: '2025-10-01'
    formula: '1'
- name: table
  versions:
  - effective_from: '2025-10-01'
    formula: '1'
    values: {1: 10}
"""
    issues = find_engine_unread_key_issues(content)
    assert [(issue.check, issue.subject.field) for issue in issues] == [
        (MERGE_CHECK, "rules[5].<<"),
        (MERGE_CHECK, "rules[5].versions[0].<<"),
        (RULE_CHECK, "rules[6].note"),
        (VERSION_CHECK, "rules[6].versions[0].note"),
        (BESIDE_VERSIONS_CHECK, "rules[7].effective_to"),
        (BESIDE_VALUES_CHECK, "rules[8].versions[0].formula"),
    ]


def test_a_merge_key_elsewhere_and_a_quoted_key_are_not_this_checks():
    # Rule metadata is not read by the engine; a quoted `<<` is a plain key,
    # which the version key check refuses as any unknown key.
    in_metadata = PLAIN.replace(
        "  versions:\n", "  metadata:\n    <<: {private: true}\n  versions:\n"
    )
    assert find_engine_unread_key_issues(in_metadata) == []
    quoted = PLAIN.replace("    formula", "    '<<': {to: '2026-09-30'}\n    formula")
    assert _checks(quoted) == [(VERSION_CHECK, "<<")]


@pytest.mark.parametrize("key", ["effective_from", "from", "effective_to", "to"])
def test_a_rule_level_date_beside_versions_is_refused(key):
    (issue,) = find_engine_unread_key_issues(_rule_line(f"{key}: '2026-09-30'"))
    assert issue.check == BESIDE_VERSIONS_CHECK
    assert issue.found == key
    assert issue.subject.field == f"rules[0].{key}"
    assert issue.startswith(f"[{CATEGORY}] Rule `limit` has a rule-level `{key}`")


def test_a_rule_level_formula_beside_versions_is_refused():
    assert _checks(_rule_line("formula: '5'")) == [(BESIDE_VERSIONS_CHECK, "formula")]


def test_rule_level_dates_and_formula_without_versions_pass():
    # The engine reads them for a rule that has no versions.
    for versions in ("", "  versions: []\n"):
        content = (
            "format: rulespec/v1\n"
            "rules:\n"
            "- name: limit\n"
            "  kind: parameter\n"
            "  effective_from: '2025-10-01'\n"
            "  effective_to: '2026-09-30'\n"
            "  formula: '1000'\n" + versions
        )
        assert find_engine_unread_key_issues(content) == []


def test_a_formula_beside_values_is_refused():
    (issue,) = find_engine_unread_key_issues(TABLE_FORMULA_BESIDE_VALUES)
    assert issue.check == BESIDE_VALUES_CHECK
    assert issue.subject.field == "rules[0].versions[0].formula"
    assert issue.startswith(f"[{CATEGORY}] Version 1 of rule `limit_by_size` has")


def test_a_formula_version_of_a_table_rule_is_refused():
    (issue,) = find_engine_unread_key_issues(TABLE_FORMULA_VERSION)
    assert issue.check == BESIDE_VALUES_CHECK
    assert issue.subject.field == "rules[0].versions[1].formula"


def test_tables_and_formulas_in_their_own_rules_pass():
    assert find_engine_unread_key_issues(TABLE) == []
    assert find_engine_unread_key_issues(PLAIN) == []
    # Empty `values` make no table: the engine reads the formula.
    empty = PLAIN.replace("    formula", "    values: {}\n    formula")
    assert find_engine_unread_key_issues(empty) == []
    # Another rule's table does not make this rule a table.
    both = TABLE + PLAIN.split("rules:\n", 1)[1]
    assert find_engine_unread_key_issues(both) == []


def test_a_long_key_is_cut_in_the_message():
    (issue,) = find_engine_unread_key_issues(_module(version_extra={"k" * 300: 1}))
    assert issue.found == "k" * 77 + "..."
    assert "k" * 78 not in issue


# --- known-good --------------------------------------------------------------


def test_every_key_the_engine_reads_in_a_version_passes():
    # `formula` and `values` in separate rules: the engine reads one of them.
    keys = sorted(engine_read_keys()["version"])
    formula = {key: _sample(key) for key in keys if key != "values"}
    table = {key: _sample(key) for key in keys if key != "formula"}
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {"name": "limit", "versions": [formula]},
                {"name": "table", "versions": [table]},
            ],
        }
    )
    assert find_engine_unread_key_issues(content) == []


def test_every_key_the_engine_reads_in_a_rule_passes():
    # The rule-level dates and formula are read for a rule without versions.
    keys = sorted(engine_read_keys()["rule"])
    without_versions = {key: _sample(key) for key in keys if key != "versions"}
    with_versions = {
        key: _sample(key)
        for key in keys
        if key not in erk.RULE_KEYS_DROPPED_BESIDE_VERSIONS
    }
    assert set(without_versions) | set(with_versions) == set(keys)
    content = yaml.safe_dump(
        {"format": "rulespec/v1", "rules": [without_versions, with_versions]}
    )
    assert find_engine_unread_key_issues(content) == []
    assert set(erk.RULE_KEYS_DROPPED_BESIDE_VERSIONS) <= engine_read_keys()["rule"]


def test_the_keys_the_encoder_writes_for_itself_pass():
    # Proof atoms and `private` live under rule metadata; the encoder keeps
    # its own records in `module` and declares inputs at the root.
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": {"household_size": {"entity": "Household"}},
            "module": {
                "proof_validation": {"status": "passed"},
                "deferred_outputs": [{"output": "x", "reason": "y"}],
                "source_verification": {"corpus_citation_path": "us/guidance/x"},
            },
            "rules": [
                {
                    "name": "limit",
                    "kind": "parameter",
                    "metadata": {
                        "private": True,
                        "effective_until": "kept: metadata is not read",
                        "proof": {"atoms": [{"kind": "value", "anything": 1}]},
                    },
                    "versions": [
                        {"effective_from": "2025-10-01", "values": {1: 2152, 2: 2909}}
                    ],
                }
            ],
        }
    )
    assert find_engine_unread_key_issues(content) == []
    # A rule-level `proof` is read by the encoder's proof readers.
    assert _checks(_module(rule_extra={"proof": {"atoms": []}})) == []
    assert ENCODER_RULE_KEYS == {"metadata", "proof"}
    assert not ENCODER_RULE_KEYS & engine_read_keys()["rule"]


def test_a_recorded_candidate_with_the_unread_end_date_key_is_refused():
    # A model wrote this candidate (replay fixture of run 38131544124): two
    # versions give their end date under `effective_until`.
    content = (
        REPO / "tests/fixtures/us_replay_benchmark/38131544124/candidate.yaml"
    ).read_text(encoding="utf-8")
    issues = find_engine_unread_key_issues(content)
    assert [(issue.check, issue.found) for issue in issues] == [
        (VERSION_CHECK, "effective_until"),
        (VERSION_CHECK, "effective_until"),
    ]
    assert len({issue.subject.field for issue in issues}) == 2


@pytest.mark.parametrize(
    "content",
    [
        "format: rulespec/v1\nrules: [\n",  # does not parse: the preflight reports it
        # PyYAML raises a plain ValueError for this date.
        "format: rulespec/v1\nrules:\n- name: a\n  note: 2025-99-99\n",
        "- not\n- a mapping\n",
        "format: other/v1\nrules:\n- name: a\n  unknown: 1\n",
        "format: rulespec/v1\n",
        "format: rulespec/v1\nrules: text\n",
        "format: rulespec/v1\nrules:\n- text\n- name: a\n  versions: text\n",
        "format: rulespec/v1\nrules:\n- name: a\n  versions:\n  - text\n",
    ],
)
def test_a_document_without_rule_mappings_gives_no_issue(content):
    assert find_engine_unread_key_issues(content) == []


# --- the read keys come from the engine ---------------------------------------


def _ci_engine_ref() -> str:
    refs = set(
        re.findall(
            r"^\s*AXIOM_RULES_ENGINE_REF:\s*([0-9a-f]{40})\s*$",
            CI_WORKFLOW.read_text(encoding="utf-8"),
            re.M,
        )
    )
    assert len(refs) == 1, refs
    return refs.pop()


def test_the_snapshot_is_of_the_engine_commit_ci_pins():
    document = json.loads(erk.committed_snapshot_text())
    assert set(document) == {
        "schema",
        "engine_ref",
        "engine_schema_path",
        "engine_schema_sha256",
        "levels",
    }
    assert document["engine_ref"] == _ci_engine_ref(), (
        "AXIOM_RULES_ENGINE_REF moved: regenerate "
        "src/axiom_encode/data/engine_rulespec_read_keys.json with "
        "`python -m axiom_encode.harness.engine_read_keys <engine checkout> <commit>`"
    )
    assert set(document["levels"]) == set(erk.LEVELS)
    for level in erk.LEVELS:
        assert document["levels"][level] == sorted(set(document["levels"][level]))
        assert engine_read_keys()[level] == frozenset(document["levels"][level])
    # The keys the observed case turns on.
    assert {
        "effective_from",
        "effective_to",
        "formula",
        "values",
    } <= engine_read_keys()["version"]
    assert "effective_until" not in engine_read_keys()["version"]
    assert "metadata" not in engine_read_keys()["rule"]


def test_the_snapshot_equals_the_committed_copy_of_the_engine_schema(tmp_path):
    # Without an engine: the fixture is the engine's own schema file at the
    # pinned commit, byte for byte (the snapshot records its SHA-256, and the
    # real-engine test compares that with the pinned checkout). A key added
    # to or removed from the snapshot by hand differs from what it gives.
    target = tmp_path / erk.ENGINE_SCHEMA_PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(ENGINE_SCHEMA_FIXTURE.read_bytes())
    assert snapshot_from_engine_checkout(tmp_path, _ci_engine_ref()) == (
        erk.committed_snapshot_text()
    )


def _schema(rule_properties: dict, version_properties: dict) -> dict:
    return {
        "properties": {
            "format": {},
            "rules": {
                "type": "array",
                "items": {
                    "properties": {
                        **rule_properties,
                        "versions": {"items": {"properties": version_properties}},
                    }
                },
            },
        }
    }


def test_read_keys_are_the_properties_of_the_engine_schema():
    schema = _schema({"name": {}, "kind": {}}, {"to": {}, "formula": {}})
    assert read_keys_from_engine_schema(schema) == {
        "rule": ["kind", "name", "versions"],
        "version": ["formula", "to"],
    }


@pytest.mark.parametrize(
    "schema",
    [
        {},
        {"properties": {"rules": {"type": "array"}}},
        {"properties": {"rules": {"items": {"properties": {"name": {}}}}}},
        {
            "properties": {
                "rules": {"items": {"properties": {"versions": {"items": {}}}}}
            }
        },
        _schema({"name": {}}, {}),
    ],
)
def test_an_engine_schema_of_another_shape_is_refused(schema):
    with pytest.raises(ValueError, match="engine module schema"):
        read_keys_from_engine_schema(schema)


def test_snapshot_text_binds_the_schema_bytes_and_the_commit(tmp_path):
    schema = _schema({"name": {}}, {"formula": {}})
    target = tmp_path / erk.ENGINE_SCHEMA_PATH
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(schema), encoding="utf-8")
    first = json.loads(snapshot_from_engine_checkout(tmp_path, "a" * 40))
    assert first["engine_ref"] == "a" * 40
    assert first["levels"] == {"rule": ["name", "versions"], "version": ["formula"]}
    target.write_text(json.dumps(schema) + "\n", encoding="utf-8")
    second = json.loads(snapshot_from_engine_checkout(tmp_path, "a" * 40))
    assert second["engine_schema_sha256"] != first["engine_schema_sha256"]


@pytest.mark.parametrize(
    "document",
    [
        {"schema": "other", "levels": {"rule": ["a"], "version": ["b"]}},
        {"schema": erk.SNAPSHOT_SCHEMA, "levels": {"rule": ["a"]}},
        {"schema": erk.SNAPSHOT_SCHEMA, "levels": {"rule": ["a"], "version": []}},
        {"schema": erk.SNAPSHOT_SCHEMA, "levels": {"rule": ["a"], "version": [1]}},
    ],
)
def test_a_malformed_snapshot_is_refused(monkeypatch, document):
    # An empty or partial snapshot would refuse every key, or none: fail loudly.
    monkeypatch.setattr(erk, "committed_snapshot_text", lambda: json.dumps(document))
    erk.engine_read_keys.cache_clear()
    try:
        with pytest.raises(ValueError, match="snapshot"):
            erk.engine_read_keys()
    finally:
        erk.engine_read_keys.cache_clear()


# --- registry and wiring -------------------------------------------------------


def test_both_checks_are_declared_blocking_ci_checks():
    declared = load_checks()
    assert {
        check_id for check_id in declared if check_id.startswith(f"{CATEGORY}/")
    } == set(ALL_CHECKS)
    for check_id in ALL_CHECKS:
        check = declared[check_id]
        assert check.gate == "ci"
        assert check.cause == "encoder_output"
        assert check.enforcement == "blocking"
    assert "effective_to" in declared[VERSION_CHECK].fix


def test_the_ci_step_refuses_a_candidate_with_an_unread_key(tmp_path, monkeypatch):
    from axiom_encode.harness import validator_pipeline as vp

    def compile_failure(self, rules_file, output_path):
        return SimpleNamespace(returncode=1, stdout="", stderr="stopped here"), None

    monkeypatch.setattr(
        vp.ValidatorPipeline, "_compile_rulespec_to_artifact", compile_failure
    )
    content_root = tmp_path / "rulespec-us" / "us"
    rules_file = content_root / "policies/usda/snap/page-2.yaml"
    rules_file.parent.mkdir(parents=True)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=content_root,
        axiom_rules_path=tmp_path / "nonexistent-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )

    def unread(content: str) -> list[ValidationIssue]:
        rules_file.write_text(content, encoding="utf-8")
        result = pipeline._run_rulespec_ci_impl(rules_file)
        assert not result.passed  # the stubbed compile always fails
        return [
            issue
            for issue in result.issues
            if isinstance(issue, ValidationIssue)
            and issue.check.startswith("rulespec:engine-unread-key/")
        ]

    (issue,) = unread(_module(version_extra={"effective_until": "2026-09-30"}))
    assert issue.check == VERSION_CHECK
    assert issue.subject.module == "us/policies/usda/snap/page-2.yaml"
    assert str(tmp_path) not in issue
    assert unread(_module(version_extra={"effective_to": "2026-09-30"})) == []


# --- the pinned engine itself ---------------------------------------------------


def test_the_snapshot_equals_the_pinned_engine_schema(real_engine):
    head = subprocess.run(
        ["git", "-C", str(real_engine.root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        timeout=HANG_TIMEOUT_SECONDS,
    ).stdout.strip()
    assert snapshot_from_engine_checkout(real_engine.root, head) == (
        erk.committed_snapshot_text()
    )


def _compiled(engine, tmp_path: Path, name: str, content: str) -> dict:
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    root = tmp_path / name / "rulespec-us" / "us"
    rules_file = root / "policies/usda/snap/page-2.yaml"
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(content, encoding="utf-8")
    pipeline = ValidatorPipeline(
        root, engine.root, local_corpus_release=None, enable_oracles=False
    )
    output = tmp_path / name / "compiled.json"
    result, payload = pipeline._compile_rulespec_to_artifact(rules_file, output)
    assert result.returncode == 0, result.stderr
    assert isinstance(payload, dict)
    return payload


def test_the_pinned_engine_ignores_the_key_the_check_refuses(real_engine, tmp_path):
    # The premise of the check, on the real engine: an end date under an
    # unknown key changes nothing, and the same date under `effective_to` does.
    plain = _compiled(real_engine, tmp_path, "plain", _module())
    unknown = _compiled(
        real_engine,
        tmp_path,
        "unknown",
        _module(version_extra={"effective_until": "2026-09-30"}),
    )
    bounded = _compiled(
        real_engine,
        tmp_path,
        "bounded",
        _module(version_extra={"effective_to": "2026-09-30"}),
    )
    assert unknown == plain
    assert bounded != plain


def _same(engine, tmp_path: Path, name: str, first: str, second: str) -> bool:
    return _compiled(engine, tmp_path, f"{name}-a", first) == _compiled(
        engine, tmp_path, f"{name}-b", second
    )


def test_the_pinned_engine_drops_what_a_merge_key_supplies(real_engine, tmp_path):
    bounded = PLAIN.replace(
        "    formula", "    effective_to: '2026-09-30'\n    formula"
    )
    assert _same(real_engine, tmp_path, "version", MERGE_VERSION, PLAIN)
    assert not _same(real_engine, tmp_path, "bounded", bounded, PLAIN)
    sourced = _rule_line("source: 7 CFR 273.9")
    assert _same(real_engine, tmp_path, "rule", MERGE_RULE, PLAIN)
    assert not _same(real_engine, tmp_path, "sourced", sourced, PLAIN)


@pytest.mark.parametrize(
    "line",
    [
        "effective_to: '2026-09-30'",
        "to: '2026-09-30'",
        "effective_from: '2030-01-01'",
        "from: '2030-01-01'",
        "formula: '5'",
    ],
)
def test_the_pinned_engine_drops_a_rule_level_field_beside_versions(
    real_engine, tmp_path, line
):
    assert _same(real_engine, tmp_path, "beside", _rule_line(line), PLAIN)


def test_the_pinned_engine_reads_rule_level_fields_without_versions(
    real_engine, tmp_path
):
    # The counterpart: the fields are not inert by themselves.
    def alone(start: str, formula: str, end: str = "") -> str:
        return (
            "format: rulespec/v1\nrules:\n- name: limit\n  kind: parameter\n"
            f"  dtype: Rate\n  effective_from: '{start}'\n  formula: '{formula}'\n"
            + end
        )

    base = alone("2025-10-01", "1000")
    for name, other in (
        ("start", alone("2030-01-01", "1000")),
        ("formula", alone("2025-10-01", "5")),
        ("end", alone("2025-10-01", "1000", "  effective_to: '2026-09-30'\n")),
    ):
        assert not _same(real_engine, tmp_path, name, other, base)


def test_the_pinned_engine_drops_a_formula_of_a_table_rule(real_engine, tmp_path):
    assert _same(real_engine, tmp_path, "beside", TABLE_FORMULA_BESIDE_VALUES, TABLE)
    assert _same(real_engine, tmp_path, "version", TABLE_FORMULA_VERSION, TABLE)
    other = TABLE.replace("2: 20", "2: 21")
    assert not _same(real_engine, tmp_path, "values", other, TABLE)
