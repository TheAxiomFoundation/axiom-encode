"""Tests for the per-module oracle-class sidecar (owner decision A, 2026-12-02)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from axiom_oracles.bridges.registry import (
    PolicyEngineMapping,
    PolicyEngineOracleRegistry,
)

from axiom_encode import oracle_classification as oc
from axiom_encode import oracle_sidecar as os_

MODULE = "us/statutes/7/2014/e/2/B.yaml"
LEGAL = "us:statutes/7/2014/e/2/B#"
SOURCE = MODULE_BYTES = b"""\
format: rulespec/v1
rules:
  - name: snap_earned_income_deduction_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2008-10-01'
        formula: '0.20'
  - name: notice_flag
    kind: derived
    entity: Household
    dtype: Boolean
    period: Month
    versions:
      - effective_from: '2008-10-01'
        formula: 'true'
  - name: a_date
    kind: derived
    dtype: Date
    versions:
      - effective_from: '2008-10-01'
        formula: '2008-10-01'
  - name: earned_income
    kind: data_relation
    entity: Household
"""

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
    (
        PolicyEngineMapping(
            legal_id="us-dc:",
            country="us",
            mapping_type="not_comparable",
            match_type="prefix",
        ),
    ),
)
SOURCE_A = os_.MappingSource("1" * 40, os_.mapping_content_sha256({"a.yaml": b"x"}, {}))
SOURCE_B = os_.MappingSource("2" * 40, SOURCE_A.content_sha256)
SOURCE_C = os_.MappingSource("1" * 40, os_.mapping_content_sha256({"a.yaml": b"y"}, {}))


def _build(module: str = MODULE, raw: bytes = MODULE_BYTES, **kwargs):
    kwargs.setdefault("mapping_source", SOURCE_A)
    return os_.build_sidecar(module, raw, registry=REGISTRY, rule_index={}, **kwargs)


def _raw(**kwargs) -> bytes:
    return os_.serialize_sidecar(_build(**kwargs))


# ---------------------------------------------------------------- path


@pytest.mark.parametrize(
    ("module", "sidecar"),
    [
        (MODULE, ".axiom/oracle-class/us/statutes/7/2014/e/2/B.json"),
        (
            "us-dc/regulations/29/1700.yaml",
            ".axiom/oracle-class/us-dc/regulations/29/1700.json",
        ),
    ],
)
def test_sidecar_path_mirrors_the_owner_manifest_layout(module, sidecar):
    assert os_.sidecar_path(module) == sidecar
    assert os_.module_for_sidecar(sidecar) == module


@pytest.mark.parametrize(
    "module",
    [
        "us/statutes/7/2014.test.yaml",
        "us/statutes/7/2014.yml",
        "programs/us/snap.yaml",
        "us/sources/7/2014.yaml",
        "us/statutes.yaml",
        "/abs/us/statutes/1.yaml",
        "us/../x/statutes/1.yaml",
    ],
)
def test_sidecar_path_refuses_what_is_not_a_module(module):
    with pytest.raises(os_.OracleSidecarError):
        os_.sidecar_path(module)


@pytest.mark.parametrize(
    "sidecar",
    [
        ".axiom/encoding-manifests/us/statutes/1.json",
        ".axiom/oracle-class/us/statutes/1.yaml",
        ".axiom/oracle-class/us/statutes/1.test.json",
        "us/statutes/1.oracle.json",
    ],
)
def test_module_for_sidecar_refuses_other_paths(sidecar):
    with pytest.raises(os_.OracleSidecarError):
        os_.module_for_sidecar(sidecar)


def test_sidecar_is_never_read_as_a_module_test_or_manifest():
    path = os_.sidecar_path(MODULE)
    # Not a .yaml file (module enumerators and the guard-generated check take
    # *.yaml), not a companion test, not under .axiom/encoding-manifests.
    assert not path.endswith(".yaml") and ".test." not in path
    assert path.startswith(".axiom/oracle-class/")
    assert not path.lower().startswith(".axiom/encoding-manifests")
    with pytest.raises(oc.OracleClassificationError):
        oc.legal_id_prefix_for_module(path)


# ---------------------------------------------------------------- build


def test_build_records_class_mapping_id_target_and_bindings():
    document = _build()
    assert document["schema"] == os_.SCHEMA
    assert document["rule_sha256"] == hashlib.sha256(MODULE_BYTES).hexdigest()
    assert document["mapping_source"] == {
        "repository": "TheAxiomFoundation/axiom-oracles",
        "revision": "1" * 40,
        "content_sha256": SOURCE_A.content_sha256,
    }
    assert document["policyengine"] is None
    assert document["outputs"] == [
        {
            "legal_id": LEGAL + "a_date",
            "rule_name": "a_date",
            "class": "not_comparable:date_valued",
            "mapping_id": None,
            "target": None,
        },
        {
            "legal_id": LEGAL + "notice_flag",
            "rule_name": "notice_flag",
            "class": "not_comparable:registry_declared",
            "mapping_id": LEGAL + "notice_flag",
            "target": None,
        },
        {
            "legal_id": LEGAL + "snap_earned_income_deduction_rate",
            "rule_name": "snap_earned_income_deduction_rate",
            "class": "comparable:parameter",
            "mapping_id": LEGAL + "snap_earned_income_deduction_rate",
            "target": "gov.usda.snap.income.deductions.earned_income",
        },
    ]


def test_prefix_mapping_id_is_the_prefix():
    module = "us-dc/statutes/4/4-261/04.yaml"
    document = _build(module=module)
    assert {item["mapping_id"] for item in document["outputs"]} == {"us-dc:"}
    # The prefix comes before the date-valued class in the precedence.
    assert {item["class"] for item in document["outputs"]} == {
        "not_comparable:jurisdiction_blanket_prefix"
    }


def test_serialization_is_deterministic_and_canonical():
    first, second = _raw(), _raw()
    assert first == second
    assert first.endswith(b"}\n") and not first.endswith(b"\n\n")
    document = json.loads(first)
    assert list(document) == sorted(document)
    assert os_.read_sidecar(first) == document
    for variant in (
        json.dumps(document).encode(),
        json.dumps(document, indent=2).encode(),
        first.rstrip(b"\n"),
    ):
        with pytest.raises(os_.OracleSidecarError, match="canonical"):
            os_.read_sidecar(variant)


def test_rule_bytes_are_not_changed_and_no_rule_metadata_is_written(tmp_path):
    module_file = tmp_path / MODULE
    module_file.parent.mkdir(parents=True)
    module_file.write_bytes(MODULE_BYTES)
    written = os_.write_sidecar(
        tmp_path,
        MODULE,
        MODULE_BYTES,
        mapping_source=SOURCE_A,
        registry=REGISTRY,
        rule_index={},
    )
    assert module_file.read_bytes() == MODULE_BYTES
    assert written == tmp_path / ".axiom/oracle-class/us/statutes/7/2014/e/2/B.json"
    assert written.read_bytes() == _raw()
    assert sorted(p.name for p in written.parent.iterdir()) == ["B.json"]
    assert "oracle" not in yaml.safe_load(MODULE_BYTES)["rules"][0]


def test_writer_refuses_a_symlinked_sidecar_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    checkout = tmp_path / "checkout"
    (checkout / ".axiom").mkdir(parents=True)
    (checkout / ".axiom" / "oracle-class").symlink_to(outside, target_is_directory=True)
    with pytest.raises(os_.OracleSidecarError):
        os_.write_sidecar(
            checkout,
            MODULE,
            MODULE_BYTES,
            mapping_source=SOURCE_A,
            registry=REGISTRY,
            rule_index={},
        )
    assert list(outside.iterdir()) == []


def test_writer_refuses_a_symlink_inside_the_checkout(tmp_path):
    checkout = tmp_path / "checkout"
    elsewhere = checkout / "elsewhere"
    elsewhere.mkdir(parents=True)
    (checkout / ".axiom").mkdir()
    (checkout / ".axiom" / "oracle-class").symlink_to(
        elsewhere, target_is_directory=True
    )
    with pytest.raises(os_.OracleSidecarError, match="symlink"):
        os_.write_sidecar(
            checkout,
            MODULE,
            MODULE_BYTES,
            mapping_source=SOURCE_A,
            registry=REGISTRY,
            rule_index={},
        )
    assert list(elsewhere.iterdir()) == []


def _index(tmp_path: Path) -> oc.ParameterIndex:
    leaf = tmp_path / "parameters" / "gov" / "usda" / "snap" / "x.yaml"
    leaf.parent.mkdir(parents=True)
    leaf.write_text(
        yaml.safe_dump({"values": {"2008-10-01": 0.2}, "metadata": {"unit": "/1"}})
    )
    return oc.load_parameter_index(tmp_path / "parameters")


def test_policyengine_binding_goes_with_a_parameter_tree(tmp_path):
    index = _index(tmp_path)
    engine = os_.PolicyEngineBinding("2.157.1", index.content_sha256)
    document = _build(policyengine=engine, parameter_index=index)
    assert document["policyengine"] == {
        "package": "policyengine-us",
        "version": "2.157.1",
        "parameters_sha256": index.content_sha256,
    }
    with pytest.raises(os_.OracleSidecarError):
        _build(policyengine=engine)
    with pytest.raises(os_.OracleSidecarError):
        _build(parameter_index=index)
    with pytest.raises(os_.OracleSidecarError):
        _build(
            policyengine=os_.PolicyEngineBinding("2.157.1", "0" * 64),
            parameter_index=index,
        )


# ---------------------------------------------------------------- staleness


def _status(raw, module_bytes=MODULE_BYTES, **kwargs):
    kwargs.setdefault("mapping_source", SOURCE_A)
    return os_.sidecar_status(raw, MODULE, module_bytes, **kwargs)


def test_current_only_when_every_binding_matches():
    assert _status(_raw()) == os_.SidecarStatus("current")
    recompute = os_.classify_outputs(
        MODULE, MODULE_BYTES, registry=REGISTRY, rule_index={}
    )
    assert _status(_raw(), recompute=recompute).state == "current"


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"module_bytes": MODULE_BYTES + b"\n"}, "rule bytes changed"),
        ({"mapping_source": SOURCE_B}, "mapping source"),
        ({"mapping_source": SOURCE_C}, "mapping source"),
        (
            {"policyengine": os_.PolicyEngineBinding("2.158.0", "0" * 64)},
            "PolicyEngine binding",
        ),
    ],
)
def test_any_changed_binding_is_stale_never_pass(kwargs, reason):
    status = _status(_raw(), **kwargs)
    assert status.state == "stale"
    assert any(reason in item for item in status.reasons), status


def test_classifier_schema_change_is_stale(monkeypatch):
    raw = _raw()
    monkeypatch.setattr(oc, "SCHEMA", "axiom-encode/oracle-classification/v2")
    status = _status(raw)
    assert status.state == "stale" and "classifier schema" in status.reasons[0]


def test_a_sidecar_with_a_policyengine_binding_is_stale_without_one(tmp_path):
    index = _index(tmp_path)
    engine = os_.PolicyEngineBinding("2.157.1", index.content_sha256)
    raw = os_.serialize_sidecar(_build(policyengine=engine, parameter_index=index))
    assert _status(raw).state == "stale"
    assert _status(raw, policyengine=engine).state == "current"


def test_missing_invalid_and_mismatch():
    assert _status(None).state == "missing"
    assert _status(b"{").state == "invalid"
    other = os_.serialize_sidecar(_build(module="us/statutes/7/2014/e/2/A.yaml"))
    assert _status(other).state == "invalid"
    wrong = [dict(item, **{"class": "unclassified"}) for item in _build()["outputs"]]
    assert _status(_raw(), recompute=wrong).state == "mismatch"
    with pytest.raises(ValueError):
        os_.SidecarStatus("pass")
    assert "pass" not in os_.STATES


def _mutated(change) -> bytes:
    document = _build()
    change(document)
    return os_.serialize_sidecar(document)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(schema="axiom-encode/oracle-class-sidecar/v2"),
        lambda d: d.update(extra=1),
        lambda d: d.pop("policyengine"),
        lambda d: d.update(rule_sha256="ABC"),
        lambda d: d.update(module="us/statutes/x.test.yaml"),
        lambda d: d["mapping_source"].update(repository="someone/else"),
        lambda d: d["mapping_source"].update(revision="main"),
        lambda d: d["mapping_source"].update(content_sha256="0"),
        lambda d: d["mapping_source"].pop("revision"),
        lambda d: d.update(policyengine={"package": "policyengine-us"}),
        lambda d: d.update(
            policyengine={
                "package": "pe",
                "version": "1",
                "parameters_sha256": "0" * 64,
            }
        ),
        lambda d: d.update(
            policyengine={
                "package": "policyengine-us",
                "version": "latest",
                "parameters_sha256": "0" * 64,
            }
        ),
        lambda d: d.update(outputs={}),
        lambda d: d["outputs"].reverse(),
        lambda d: d["outputs"].append(dict(d["outputs"][-1])),
        lambda d: d["outputs"][0].update({"class": "comparable"}),
        lambda d: d["outputs"][0].update({"class": "fine"}),
        lambda d: d["outputs"][0].update({"class": "comparable:"}),
        lambda d: d["outputs"][0].update(rule_name="other"),
        lambda d: d["outputs"][0].update(target=3),
        lambda d: d["outputs"][0].pop("mapping_id"),
    ],
)
def test_reader_refuses_schema_violations(change):
    with pytest.raises(os_.OracleSidecarError):
        os_.read_sidecar(_mutated(change))
    assert _status(_mutated(change)).state == "invalid"


def test_revision_may_be_unknown_but_content_digest_is_required():
    source = os_.MappingSource(None, SOURCE_A.content_sha256)
    raw = _raw(mapping_source=source)
    assert json.loads(raw)["mapping_source"]["revision"] is None
    assert _status(raw, mapping_source=source).state == "current"
    with pytest.raises(os_.OracleSidecarError):
        os_.mapping_content_sha256({}, {})


def test_installed_mapping_source_reads_the_pinned_package():
    source = os_.installed_mapping_source()
    assert len(source.content_sha256) == 64
    assert source.revision is None or len(source.revision) == 40
