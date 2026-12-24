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
    assert "has the unknown key" in result.issues[0]


@pytest.mark.parametrize("key", ["Required", "require", "note"])
def test_an_unknown_key_beside_a_real_boolean_is_an_error(key):
    block = f'  proof_validation: {{required: false, {key}: "true"}}'
    (issue,) = find_rulespec_proof_issues(document(block))
    assert f"has the unknown key str '{key}'" in issue


ONCE = "  proof_validation:\n    required: {}"
REPEATED = {
    "required": ONCE.format('"true"') + "\n    required: false",
    "required-reversed": ONCE.format("false") + '\n    required: "true"',
    "block": ONCE.format("true") + "\n  proof_validation: {}",
    "module": ONCE.format("true") + "\nmodule:\n  summary: No requirement.",
}


@pytest.mark.parametrize("module", REPEATED.values(), ids=REPEATED)
def test_a_repeated_key_is_an_error(module):
    result = validate_rulespec_proofs(document(module))
    assert not result.passed
    assert any("is written more than once" in issue for issue in result.issues)


def test_other_repeated_keys_are_left_to_the_other_checks():
    module = "  summary: One.\n  summary: Two.\nmodule:\n  summary: Three."
    assert validate_rulespec_proofs(document(module)).passed


@pytest.mark.parametrize("value", ["tru", "1"])
def test_a_tag_that_does_not_fit_the_value_names_the_field(value):
    (issue,) = find_rulespec_proof_issues(required(f"!!bool {value}"))
    assert issue.startswith(f"{MALFORMED}: {FIELD} must be true or false")
    assert f"str '{value}'" in issue


def test_a_long_value_is_cut():
    (issue,) = find_rulespec_proof_issues(required("x" * 41))
    assert f"str '{'x' * 40}' (cut)" in issue
    assert "(cut)" not in find_rulespec_proof_issues(required("x" * 40))[0]


@pytest.mark.parametrize(
    "module", ["module:\n  summary: a", "module: [proof_validation]", ""]
)
def test_a_document_without_a_requirement_block_passes(module):
    assert validate_rulespec_proofs(
        f"format: rulespec/v1\n{module}\nrules: []\n"
    ).passed


@pytest.mark.parametrize(
    ("module", "field", "found"),
    [
        ("  proof_validation: true", "module.proof_validation", "bool 'True'"),
        (
            "  proof_validation: {require: true}",
            "module.proof_validation",
            "str 'require'",
        ),
        (ONCE.format("null"), "module.proof_validation.required", "null"),
        (ONCE.format("1.5"), "module.proof_validation.required", "float '1.5'"),
        (
            ONCE.format("2026-01-01"),
            "module.proof_validation.required",
            "date '2026-01-01'",
        ),
        (ONCE.format("!!bool tru"), "module.proof_validation.required", "str 'tru'"),
        (REPEATED["block"], "module.proof_validation", None),
    ],
)
def test_the_typed_issue(module, field, found):
    (issue,) = find_rulespec_proof_issues(document(module))
    assert issue.check == "proof:requirement/malformed"
    assert issue.subject.field == field
    assert issue.expected == "true or false"
    assert issue.found == found


@pytest.mark.parametrize("value", ['"true"', "!!bool tru"])
@pytest.mark.parametrize("as_json", [False, True])
def test_proof_validate_names_the_file_and_the_field(
    tmp_path, monkeypatch, capsys, as_json, value
):
    module = tmp_path / "module.yaml"
    module.write_text(required(value))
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


@pytest.mark.parametrize(
    "block",
    [
        "{required: false}",
        "{}",
        "{required: 'true'}",
        "{required: 1}",
        "{required: 1.0}",
    ],
)
def test_the_proof_repair_writes_one_requirement(block):
    content = document(
        "  source_verification:\n    corpus_citation_path: us/statute/99/1\n"
        f"  proof_validation: {block}"
    )
    repaired, rules = cli._repair_missing_source_proof_atoms(content)
    assert rules == ["sample_amount"]
    result = validate_rulespec_proofs(repaired, require_policy_proofs=True)
    assert result.issues == []
    assert validate_rulespec_proofs(repaired).proof_required


def test_another_reason_why_the_file_does_not_load_is_kept():
    content = document(REPEATED["required"]).replace("2026-01-01", "2026-02-31")
    content = content.replace("'2026-02-31'", "2026-02-31")
    repeated, parse_failure = find_rulespec_proof_issues(content)
    assert "is written more than once" in repeated
    assert "YAML parse failed" in parse_failure
