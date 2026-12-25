"""Synthetic proof anchors for issue #2148."""

from datetime import date

import pytest
import yaml

from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from tests import test_check_enforcement as ci


def candidate(path, *, kind="effective_period", owned=False, start="0001-01-01"):
    version = {"effective_from": start, "formula": "true"}
    rule = {"name": "example", "versions": [version]}
    owner = version if owned else rule
    owner["proof"] = {
        "atoms": [
            {
                "path": path,
                "kind": kind,
                "source": {"corpus_citation_path": ci.CITATION, "excerpt": ci.SOURCE},
            }
        ]
    }
    module = {"source_verification": {"corpus_citation_path": ci.CITATION}}
    return yaml.safe_dump({"format": "rulespec/v1", "module": module, "rules": [rule]})


@pytest.mark.parametrize("generated", [True, False])
@pytest.mark.parametrize("field", ["effective_from", "effective_to", "unknown"])
def test_ci_anchor_scope(tmp_path, monkeypatch, caplog, generated, field):
    path = f"versions[0].{field}"
    monkeypatch.setattr(ci, "CONTENT", candidate(path))
    # This synthetic module has no companion suite.
    monkeypatch.setattr(
        ci.ValidatorPipeline, "_is_nonassertable_rulespec_artifact", lambda *_: True
    )
    monkeypatch.setattr(
        ci.validator_pipeline, "_fetch_corpus_proof_evidence_text", lambda _: ci.SOURCE
    )
    _, _, result = ci._ci(tmp_path, monkeypatch, [], require_version_coverage=generated)
    notes = result.details.get("proof_anchor_notes", [])
    assert result.passed is not generated, result.issues
    assert len(result.issues) + len(notes) == 1
    assert any(path in issue for issue in result.issues) is generated
    assert any(path in note for note in notes) is not generated
    assert (path in caplog.text) is not generated


@pytest.mark.parametrize("owned", [True, False])
@pytest.mark.parametrize(
    ("path", "kind", "reason"),
    [
        (
            "versions.effective_from",
            "effective_period",
            "write that date into the version and anchor this atom on it; "
            "otherwise remove the atom",
        ),
        ("versions[0].absent.cell", "amount", "absent"),
    ],
)
def test_proof_notes(owned, path, kind, reason):
    content = candidate(path, kind=kind, owned=owned, start=date.min)
    result = validate_rulespec_proofs(content)
    assert result.passed
    assert len(result.anchor_notes) == 1
    assert reason in result.anchor_notes[0]


@pytest.mark.parametrize(
    ("path", "kind", "start"),
    [
        ("versions[0].effective_from", "effective_period", "2024-01-01"),
        ("versions[0].effective_from", "condition", "0001-01-01"),
        ("versions[0].formula.part", "condition", "0001-01-01"),
        ("effective_from", "effective_period", "0001-01-01"),
    ],
)
def test_supported_anchors(path, kind, start):
    result = validate_rulespec_proofs(candidate(path, kind=kind, start=start))
    assert result.passed
    assert not result.anchor_notes


@pytest.mark.parametrize(
    ("dates", "field", "reason"),
    [
        ({"from": "2024-01-01"}, "effective_from", None),
        ({"effective_from": "2024-01-01"}, "from", None),
        ({"from": "0001-01-01", "to": "2022-12-31"}, "effective_to", None),
        ({"from": "0001-01-01"}, "from", "0001-01-01"),
        ({"from": "0001-01-01"}, "effective_from", "0001-01-01"),
        ({"from": "2024-01-01"}, "to", "declares no `effective_to`"),
    ],
)
def test_engine_date_aliases(dates, field, reason):
    payload = yaml.safe_load(candidate(f"versions[0].{field}"))
    payload["rules"][0]["versions"] = [{"formula": "true", **dates}]
    result = validate_rulespec_proofs(yaml.safe_dump(payload))
    assert result.passed
    assert len(result.anchor_notes) == (reason is not None)
    assert reason is None or reason in result.anchor_notes[0]


def test_metadata_uses_the_indexed_version_only():
    payload = yaml.safe_load(candidate("versions[1].effective_from"))
    rule = payload["rules"][0]
    rule["metadata"] = {"proof": rule.pop("proof")}
    rule["versions"].append({"effective_from": "2020-01-01", "formula": "false"})
    rule["versions"][0]["effective_to"] = "2019-12-31"
    assert not validate_rulespec_proofs(yaml.safe_dump(payload)).anchor_notes

    atom = rule["metadata"]["proof"]["atoms"][0]
    atom["path"] = "versions[1].effective_to"
    result = validate_rulespec_proofs(yaml.safe_dump(payload))
    assert result.passed
    assert len(result.anchor_notes) == 1
    assert "versions[1].effective_to" in result.anchor_notes[0]
