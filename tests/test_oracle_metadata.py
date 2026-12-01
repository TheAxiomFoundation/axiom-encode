"""Tests for the tool-written ``metadata.oracle`` block and its typed check."""

from __future__ import annotations

import pytest
import yaml
from axiom_oracles.bridges.registry import (
    PolicyEngineMapping,
    PolicyEngineOracleRegistry,
)

from axiom_encode import oracle_metadata as om

BASIS = om.classifier_basis(registry_files={"a.yaml": b"x"}, adapter_files={})
OTHER_BASIS = om.classifier_basis(registry_files={"a.yaml": b"y"}, adapter_files={})
MODULE = "us/statutes/7/2014/e/2/B.yaml"
LEGAL = "us:statutes/7/2014/e/2/B#"

REGISTRY = PolicyEngineOracleRegistry(
    {
        LEGAL + "snap_earned_income_deduction_rate": PolicyEngineMapping(
            legal_id=LEGAL + "snap_earned_income_deduction_rate",
            country="us",
            mapping_type="parameter",
            policyengine_parameter="gov.usda.snap.income.deductions.earned_income",
        ),
        LEGAL + "notice_flag": PolicyEngineMapping(
            legal_id=LEGAL + "notice_flag",
            country="us",
            mapping_type="not_comparable",
        ),
    },
    (),
)

SOURCE = """\
format: rulespec/v1
module:
  summary: |-
    A household with earned income shall be allowed a deduction of 20 percent.
rules:
  - name: snap_earned_income_deduction_rate
    kind: parameter
    dtype: Rate
    source: 7 USC 2014(e)(2)(B)
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: parameter
    versions:
      - effective_from: '2008-10-01'
        formula: |-
          0.20
  - name: notice_flag
    kind: derived
    entity: Household
    dtype: Boolean
    period: Month
    versions:
      - effective_from: '2008-10-01'
        formula: |-
          true
  - name: earned_income
    kind: data_relation
    entity: Household
"""


def _apply(content: str = SOURCE, **kwargs) -> str:
    return om.apply_oracle_metadata(
        content, module=MODULE, basis=BASIS, registry=REGISTRY, rule_index={}, **kwargs
    )


def _issues(content: str, basis: str = BASIS) -> list[str]:
    return om.oracle_metadata_issues(
        content, module=MODULE, basis=basis, registry=REGISTRY, rule_index={}
    )


def _rules(content: str) -> dict[str, dict]:
    return {rule["name"]: rule for rule in yaml.safe_load(content)["rules"]}


def test_writes_the_computed_block_on_every_executable_rule_only():
    rules = _rules(_apply())
    assert rules["snap_earned_income_deduction_rate"]["metadata"]["oracle"] == {
        "class": "comparable:parameter",
        "reason": om.REASONS["comparable"],
        "basis": BASIS,
        "target": "gov.usda.snap.income.deductions.earned_income",
    }
    # The proof atoms stay where they were.
    assert rules["snap_earned_income_deduction_rate"]["metadata"]["proof"]["atoms"]
    assert rules["notice_flag"]["metadata"] == {
        "oracle": {
            "class": "not_comparable:registry_declared",
            "reason": om.REASONS["not_comparable:registry_declared"],
            "basis": BASIS,
        }
    }
    assert "metadata" not in rules["earned_income"]


def test_result_passes_the_typed_check_and_is_idempotent():
    once = _apply()
    assert _issues(once) == []
    assert _apply(once) == once


def test_changes_nothing_but_the_oracle_blocks():
    written = _apply()
    assert om._strip_oracle(written) == yaml.safe_load(SOURCE)
    assert written.startswith(SOURCE.split("rules:")[0])


def test_replaces_a_model_written_block():
    forged = SOURCE.replace(
        "    metadata:\n      proof:",
        "    metadata:\n      oracle:\n        class: comparable:direct_variable\n"
        "        reason: model says so\n      proof:",
    )
    assert _issues(forged)  # the forged block is refused as it stands
    assert _apply(forged) == _apply()


def test_source_without_executable_rules_is_unchanged():
    only_input = "format: rulespec/v1\nrules:\n  - name: x\n    kind: data_relation\n"
    assert _apply(only_input) == only_input


def test_check_refuses_missing_block():
    issues = _issues(SOURCE)
    assert any("is missing; the encoder writes it" in issue for issue in issues)


def test_check_refuses_unknown_key():
    bad = _apply().replace(
        f'        basis: "{BASIS}"\n        target:',
        f'        basis: "{BASIS}"\n        confidence: "high"\n        target:',
    )
    assert bad != _apply()
    assert any("must hold exactly class, reason, basis" in i for i in _issues(bad))


def test_check_refuses_non_string_value():
    bad = _apply().replace(
        '        class: "comparable:parameter"', "        class: [1, 2]"
    )
    assert any("values must be strings" in i for i in _issues(bad))


def test_check_refuses_disagreeing_class():
    bad = _apply().replace('"not_comparable:registry_declared"', '"unclassified"', 1)
    assert any("disagrees with the tool" in i for i in _issues(bad))


def test_check_refuses_disagreeing_target():
    bad = _apply().replace(
        "gov.usda.snap.income.deductions.earned_income", "gov.usda.snap.other"
    )
    assert any("disagrees with the tool" in i for i in _issues(bad))


def test_check_refuses_block_on_non_executable_rule():
    bad = _apply() + "    metadata:\n      oracle:\n        class: unclassified\n"
    assert any("only allowed on an executable rule" in i for i in _issues(bad))


def test_stale_basis_is_reported_apart():
    issues = _issues(_apply(), basis=OTHER_BASIS)
    assert issues and all(i.startswith(om.STALE_BASIS_PREFIX) for i in issues)


def test_basis_is_content_addressed():
    assert BASIS != OTHER_BASIS
    assert BASIS == om.classifier_basis(
        registry_files={"a.yaml": b"x"}, adapter_files={}
    )
    with pytest.raises(om.OracleMetadataError):
        om.classifier_basis(registry_files={}, adapter_files={})


def test_malformed_basis_is_refused():
    with pytest.raises(om.OracleMetadataError):
        om.compute_oracle_metadata(SOURCE, module=MODULE, basis="sha256:xyz")


def test_inline_metadata_fails_closed():
    inline = SOURCE.replace(
        "    metadata:\n      proof:\n        atoms:\n"
        "          - path: versions[0].formula\n            kind: parameter\n",
        "    metadata: {proof: {atoms: [{path: x, kind: parameter}]}}\n",
    )
    with pytest.raises(om.OracleMetadataError, match="inline metadata"):
        _apply(inline)


def test_default_registry_and_basis_run_on_a_real_module():
    written = om.apply_oracle_metadata(SOURCE, module=MODULE)
    assert om.oracle_metadata_issues(written, module=MODULE) == []
    assert om.classifier_basis().startswith("sha256:")


def test_writer_fails_closed_when_its_edit_changes_other_content(monkeypatch):
    real = om._render_block

    def corrupting(block, indent):
        # On the rule without metadata the block is appended at its end, so a
        # trailing key at rule level parses and, as a later duplicate, would
        # change that rule's dtype.
        if block["class"] != "not_comparable:registry_declared":
            return real(block, indent)
        return [*real(block, indent), f"{' ' * (indent - 2)}dtype: Money"]

    monkeypatch.setattr(om, "_render_block", corrupting)
    with pytest.raises(om.OracleMetadataError, match="changed other content"):
        _apply()
