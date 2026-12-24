"""A written proof requirement must be a real true or false.

``required: "true"`` turned the proof checks off without an error. The values
are read by the YAML parser that the validator uses, so ``yes`` is a real true
and ``no`` a real false.
"""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from axiom_encode import cli
from axiom_encode.harness.proof_validator import (
    find_rulespec_proof_issues,
    validate_rulespec_proofs,
)

FIELD = "`module.proof_validation.required`"
MALFORMED = "Proof requirement malformed"
MISSING = "Proof missing"


def document(module):
    return f"""format: rulespec/v1
module:
{module}
rules:
  - name: sample_amount
    kind: parameter
    dtype: Money
    unit: USD
    versions:
      - effective_from: '2026-01-01'
        formula: '12'
"""


def required(value):
    return document(f"  proof_validation:\n    required: {value}")


WRITTEN_WRONG = [
    '"true"',
    "'true'",
    '"false"',
    '"yes"',
    "!!str true",
    "1",
    "0",
    "1.0",
    "",
    "null",
    "y",
    "tru",
    "[true]",
    "{value: true}",
    "2026-01-01",
    pytest.param("0x" + "f" * 4000, id="huge"),
    pytest.param("!!set {? 0x" + "f" * 4000 + "}", id="huge-in-set"),
]


@pytest.mark.parametrize("require_policy_proofs", [False, True])
@pytest.mark.parametrize("value", WRITTEN_WRONG)
def test_a_requirement_that_is_no_boolean_is_an_error(value, require_policy_proofs):
    result = validate_rulespec_proofs(
        required(value), require_policy_proofs=require_policy_proofs
    )
    assert not result.passed
    assert sum(MALFORMED in issue and FIELD in issue for issue in result.issues) == 1


def test_the_error_shows_the_value():
    (issue,) = find_rulespec_proof_issues(required('"true"'))
    assert "not str 'true'" in issue
    (issue,) = find_rulespec_proof_issues(required("1"))
    assert "not int '1'" in issue


def test_the_error_is_reported_when_the_module_has_no_rules():
    content = required('"true"').partition("rules:")[0]
    assert not validate_rulespec_proofs(content).passed


@pytest.mark.parametrize("value", ["true", "True", "yes", "on"])
def test_a_real_true_turns_the_checks_on(value):
    result = validate_rulespec_proofs(required(value))
    assert result.proof_required
    assert [MISSING in issue for issue in result.issues] == [True]


@pytest.mark.parametrize("value", ["false", "no", "off"])
def test_a_real_false_leaves_them_off(value):
    result = validate_rulespec_proofs(required(value))
    assert result.passed and not result.proof_required


@pytest.mark.parametrize(
    "module", ["  summary: No requirement.", "  proof_validation: {}"]
)
def test_a_module_that_writes_no_requirement_still_passes(module):
    result = validate_rulespec_proofs(document(module))
    assert result.passed and not result.proof_required


@pytest.mark.parametrize("value", ["true", '"true"', "", "[]", "[{required: true}]"])
def test_a_requirement_block_that_is_no_mapping_is_an_error(value):
    result = validate_rulespec_proofs(document(f"  proof_validation: {value}"))
    assert not result.passed
    assert "`module.proof_validation` must be a mapping" in result.issues[0]


@pytest.mark.parametrize(
    "value", ["{required:true}", "{require: true}", "{Required: true}"]
)
def test_a_requirement_block_with_a_mistyped_key_is_an_error(value):
    result = validate_rulespec_proofs(document(f"  proof_validation: {value}"))
    assert not result.passed
    assert "has no `required` key" in result.issues[0]


@pytest.mark.parametrize("as_json", [False, True])
def test_proof_validate_names_the_file_and_the_field(
    tmp_path, monkeypatch, capsys, as_json
):
    module = tmp_path / "module.yaml"
    module.write_text(required('"true"'))
    monkeypatch.setattr(
        cli, "_canonical_validation_checkout_root", Mock(return_value=tmp_path)
    )
    monkeypatch.setattr(
        cli,
        "load_rulespec_local_corpus_release",
        Mock(return_value=SimpleNamespace(content_sha256="a" * 64)),
    )
    monkeypatch.setattr(
        cli, "_authoritative_corpus_scope", lambda _release: nullcontext()
    )
    with pytest.raises(SystemExit) as stopped:
        cli.cmd_proof_validate(
            SimpleNamespace(files=[module], corpus_path=tmp_path, json=as_json)
        )
    assert stopped.value.code == 1
    out = capsys.readouterr().out
    if as_json:
        entry = json.loads(out)
        assert entry["file"] == str(module) and not entry["passed"]
        assert FIELD in entry["issues"][0]
    else:
        assert f"File: {module}" in out and FIELD in out
