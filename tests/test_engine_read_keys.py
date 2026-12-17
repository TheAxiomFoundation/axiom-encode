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
RULE_CHECK = "rulespec:engine-unread-key/rule"
VERSION_CHECK = "rulespec:engine-unread-key/version"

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


def test_a_key_that_is_not_text_is_refused_and_shown_on_one_line():
    content = (
        "format: rulespec/v1\n"
        "rules:\n"
        "- name: limit\n"
        "  kind: parameter\n"
        "  versions:\n"
        "  - effective_from: '2025-10-01'\n"
        "    formula: '1'\n"
        "    2026: x\n"
        '    "two\\nlines": x\n'
    )
    assert _checks(content) == [(VERSION_CHECK, "2026"), (VERSION_CHECK, "two lines")]
    for issue in find_engine_unread_key_issues(content):
        # A candidate's key cannot add a line to the message or the locator.
        assert "\n" not in issue
        assert "\n" not in issue.subject.field


def test_a_long_key_is_cut_in_the_message():
    (issue,) = find_engine_unread_key_issues(_module(version_extra={"k" * 300: 1}))
    assert issue.found == "k" * 77 + "..."
    assert "k" * 78 not in issue


# --- known-good --------------------------------------------------------------


def test_every_key_the_engine_reads_in_a_version_passes():
    version = {key: _sample(key) for key in sorted(engine_read_keys()["version"])}
    content = yaml.safe_dump(
        {"format": "rulespec/v1", "rules": [{"name": "limit", "versions": [version]}]}
    )
    assert find_engine_unread_key_issues(content) == []


def test_every_key_the_engine_reads_in_a_rule_passes():
    rule = {key: _sample(key) for key in sorted(engine_read_keys()["rule"])}
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]})
    assert find_engine_unread_key_issues(content) == []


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
    for check_id in (RULE_CHECK, VERSION_CHECK):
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
