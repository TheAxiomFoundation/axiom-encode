# ruff: noqa: F811 - tests take the imported frozen_repo fixture
"""Signed-manifest admission with per-file waiver bindings (#2092).

These tests run the real manifest verifier. They show that a waiver change
for a file that a manifest does not cover leaves the manifest admissible,
that drift of a covered file's waiver still fails, that old-format manifests
with the repository waiver-set digest still verify, and that malformed
bindings fail closed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path

import pytest

from axiom_encode import cli, signing_lane, signing_maintenance
from axiom_encode import validation_waivers as waivers_module
from tests.generalist_review_fixtures import whole_review_coverage
from tests.signing_lane_patch import patch_cli_and_lane
from tests.test_cli import TEST_PINNED_ENCODER_IDENTITY
from tests.test_retired_apply_paths import (
    _commit,
    _set_producer_identity,
    frozen_repo,  # noqa: F401 - fixture
)

OTHER = "us-ma/regulations/106-cmr/1.yaml"


@pytest.fixture(autouse=True)
def _clear_waiver_ledger_caches():
    """The ledger caches are process-global; keep tests order-independent."""

    signing_lane._VALIDATION_WAIVER_SETS_BY_SHA256.clear()
    signing_lane._VALIDATION_WAIVER_LEDGER_BYTES_BY_SHA256.clear()
    yield
    signing_lane._VALIDATION_WAIVER_SETS_BY_SHA256.clear()
    signing_lane._VALIDATION_WAIVER_LEDGER_BYTES_BY_SHA256.clear()


EXPIRES = "2026-12-21"


def _record(marker: str, *, state: str = "active", expires: str = EXPIRES) -> str:
    return (
        f"    {state}:\n"
        f'      fingerprint: "sha256:{marker * 64}"\n'
        '      owner: "@MaxGhenis"\n'
        '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1980"\n'
        f'      expires: "{expires}"\n'
    )


def _write_ledger(
    fixture,
    *,
    covered: str | None,
    other: str | None,
    covered_expires: str = EXPIRES,
    covered_pending: str | None = None,
) -> str:
    """Write the waiver ledger, rebind the toolchain digest, return it."""

    text = "validate_failures:\n"
    if covered is not None:
        text += f"  {fixture.rule_relative}:\n" + _record(
            covered, expires=covered_expires
        )
        if covered_pending is not None:
            text += _record(covered_pending, state="pending")
    if other is not None:
        text += f"  {OTHER}:\n" + _record(other)
    if covered is None and other is None:
        text = "validate_failures: {}\n"
    ledger = fixture.repo / waivers_module.DEFAULT_WAIVER_PATH
    ledger.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
    toolchain = fixture.repo / ".axiom" / "toolchain.toml"
    updated, count = re.subn(
        r'(?m)^validation_waiver_set_sha256 = "[0-9a-f]{64}"$',
        f'validation_waiver_set_sha256 = "{digest}"',
        toolchain.read_text(encoding="utf-8"),
    )
    assert count == 1
    toolchain.write_text(updated, encoding="utf-8")
    return digest


def _sign(fixture, payload: dict) -> None:
    _set_producer_identity(payload, dict(TEST_PINNED_ENCODER_IDENTITY))
    signing_lane._sign_applied_encoding_manifest(payload, fixture.broker)
    fixture.manifest.write_text(json.dumps(payload) + "\n")


def _per_file_payload(fixture, ledger_digest: str) -> dict:
    payload = copy.deepcopy(fixture.payload)
    payload.pop("signature", None)
    del payload[signing_lane.VALIDATION_WAIVER_SET_SHA256_FIELD]
    policy = payload["validation_execution"]["policy_pre_apply"]
    policy["validation_waiver_set_sha256"] = ledger_digest
    ledger = waivers_module.load_validation_waivers_bytes(
        (fixture.repo / waivers_module.DEFAULT_WAIVER_PATH).read_bytes(),
        allow_expired=True,
        require_paths=False,
    )
    payload[signing_lane.VALIDATION_WAIVER_BINDINGS_FIELD] = (
        waivers_module.build_file_waiver_bindings(ledger, {fixture.rule_relative})
    )
    if payload.get("backend") == "codex":
        # New Codex manifests always carry CLI provenance; only historical
        # set-digest receipts may omit it.
        payload["codex_cli_version"] = "codex-cli 0.0.0"
        payload["codex_cli_sha256"] = "c" * 64
    return payload


def _set_digest_payload(fixture, ledger_digest: str) -> dict:
    payload = copy.deepcopy(fixture.payload)
    payload.pop("signature", None)
    payload[signing_lane.VALIDATION_WAIVER_SET_SHA256_FIELD] = ledger_digest
    payload["validation_execution"]["policy_pre_apply"][
        "validation_waiver_set_sha256"
    ] = ledger_digest
    return payload


def _admission_issues(fixture) -> list[str]:
    expected = signing_lane.verify_rulespec_validation_waiver_set(fixture.repo)
    _payload, _prefix, _digest, issues = (
        cli._load_verified_applied_encoding_manifest_payload(
            fixture.repo,
            fixture.manifest_relative,
            signing_broker=fixture.broker,
            expected_waiver_set_sha256=expected,
            local_corpus_release=fixture.release,
        )
    )
    return issues


def test_per_file_manifest_is_admissible(frozen_repo):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _per_file_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "per-file manifest")
    assert _admission_issues(frozen_repo) == []


@pytest.mark.parametrize("other_after", ["c", None])
def test_uncovered_waiver_change_keeps_per_file_manifest_admissible(
    frozen_repo, other_after
):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _per_file_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "per-file manifest")
    _write_ledger(frozen_repo, covered="a", other=other_after)
    _commit(frozen_repo.repo, "renew or drop an unrelated waiver")
    assert _admission_issues(frozen_repo) == []


def test_uncovered_waiver_change_still_rejects_set_digest_manifest(frozen_repo):
    """The old binding is the behavior that #2092 removes for new manifests."""

    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _set_digest_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "set-digest manifest")
    assert _admission_issues(frozen_repo) == []
    _write_ledger(frozen_repo, covered="a", other="c")
    _commit(frozen_repo.repo, "renew an unrelated waiver")
    assert any(
        "toolchain-bound waiver set" in issue
        for issue in _admission_issues(frozen_repo)
    )


@pytest.mark.parametrize("covered_after", ["c", None])
def test_covered_waiver_drift_fails_per_file_manifest(frozen_repo, covered_after):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _per_file_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "per-file manifest")
    _write_ledger(frozen_repo, covered=covered_after, other="b")
    _commit(frozen_repo.repo, "change the covered file's waiver")
    issues = _admission_issues(frozen_repo)
    assert any(
        f"waiver identity for {frozen_repo.rule_relative} is not current" in issue
        for issue in issues
    ), issues


def test_new_waiver_on_unwaived_covered_file_fails(frozen_repo):
    digest = _write_ledger(frozen_repo, covered=None, other="b")
    _sign(frozen_repo, _per_file_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "per-file manifest without a covered waiver")
    assert _admission_issues(frozen_repo) == []
    _write_ledger(frozen_repo, covered="a", other="b")
    _commit(frozen_repo.repo, "waive the covered file after signing")
    issues = _admission_issues(frozen_repo)
    assert any(
        f"waiver identity for {frozen_repo.rule_relative} is not current" in issue
        for issue in issues
    ), issues


def test_covered_waiver_renewal_makes_per_file_manifest_stale(frozen_repo):
    """A renewal binds a new record (owner, issue, expires), so it re-signs."""

    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _per_file_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "per-file manifest")
    _write_ledger(frozen_repo, covered="a", other="b", covered_expires="2027-01-15")
    _commit(frozen_repo.repo, "renew the covered file's waiver")
    issues = _admission_issues(frozen_repo)
    assert any(
        f"waiver identity for {frozen_repo.rule_relative} is not current" in issue
        for issue in issues
    ), issues


def test_pending_record_on_covered_file_keeps_per_file_manifest_admissible(
    frozen_repo,
):
    """A pending record never waives a failure, so it is not bound."""

    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _per_file_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "per-file manifest")
    _write_ledger(frozen_repo, covered="a", other="b", covered_pending="d")
    _commit(frozen_repo.repo, "stage a pending record for the covered file")
    assert _admission_issues(frozen_repo) == []


def test_per_file_codex_manifest_requires_cli_provenance(frozen_repo):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    payload = _per_file_payload(frozen_repo, digest)
    assert payload["backend"] == "codex"
    del payload["codex_cli_version"]
    del payload["codex_cli_sha256"]
    _sign(frozen_repo, payload)
    _commit(frozen_repo.repo, "per-file Codex manifest without CLI provenance")
    issues = _admission_issues(frozen_repo)
    assert any(
        issue.endswith("does not match the exact model v5 schema") for issue in issues
    ), issues


def test_old_format_set_digest_manifest_still_verifies(frozen_repo):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _set_digest_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "set-digest manifest")
    assert _admission_issues(frozen_repo) == []


def _malformed_both_fields(payload: dict, digest: str) -> None:
    payload[signing_lane.VALIDATION_WAIVER_SET_SHA256_FIELD] = digest


def _malformed_schema(payload: dict, _digest: str) -> None:
    payload[signing_lane.VALIDATION_WAIVER_BINDINGS_FIELD]["schema"] = "v0"


def _malformed_extra_file(payload: dict, _digest: str) -> None:
    payload[signing_lane.VALIDATION_WAIVER_BINDINGS_FIELD]["files"].append(
        {"path": "zz/unrelated.yaml", "fingerprint": None, "record_sha256": None}
    )


def _malformed_no_files(payload: dict, _digest: str) -> None:
    payload[signing_lane.VALIDATION_WAIVER_BINDINGS_FIELD]["files"] = []


def _malformed_bad_record(payload: dict, _digest: str) -> None:
    payload[signing_lane.VALIDATION_WAIVER_BINDINGS_FIELD]["files"][0][
        "record_sha256"
    ] = "not-a-digest"


def _malformed_null_bindings(payload: dict, _digest: str) -> None:
    payload[signing_lane.VALIDATION_WAIVER_BINDINGS_FIELD] = None


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (
            _malformed_both_fields,
            "unsupported both validation_waiver_set_sha256 and "
            "validation_waiver_bindings",
        ),
        (_malformed_schema, "validation_waiver_bindings.schema is not supported"),
        (
            _malformed_extra_file,
            "validation_waiver_bindings binds files it does not cover: "
            "zz/unrelated.yaml",
        ),
        (_malformed_no_files, "validation_waiver_bindings.files is malformed"),
        (
            _malformed_bad_record,
            "validation_waiver_bindings.files[0] waiver record identity is invalid",
        ),
        (_malformed_null_bindings, "validation_waiver_bindings is malformed"),
    ],
)
def test_malformed_bindings_fail_closed_at_admission(frozen_repo, mutate, expected):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    payload = _per_file_payload(frozen_repo, digest)
    mutate(payload, digest)
    _sign(frozen_repo, payload)
    _commit(frozen_repo.repo, "malformed per-file manifest")
    issues = _admission_issues(frozen_repo)
    assert any(expected in issue for issue in issues), issues


def test_per_file_manifest_fails_when_validated_ledger_is_unavailable(frozen_repo):
    """Admission reads the expected ledger by digest and fails if it is absent."""

    digest = _write_ledger(frozen_repo, covered="a", other="b")
    _sign(frozen_repo, _per_file_payload(frozen_repo, digest))
    _commit(frozen_repo.repo, "per-file manifest")
    signing_lane._VALIDATION_WAIVER_SETS_BY_SHA256.clear()
    signing_lane._VALIDATION_WAIVER_LEDGER_BYTES_BY_SHA256.clear()
    _payload, _prefix, _digest, issues = (
        cli._load_verified_applied_encoding_manifest_payload(
            frozen_repo.repo,
            frozen_repo.manifest_relative,
            signing_broker=frozen_repo.broker,
            expected_waiver_set_sha256="f" * 64,
            local_corpus_release=frozen_repo.release,
        )
    )
    assert any("cannot be checked" in issue for issue in issues), issues


def test_writer_binds_from_the_checkout_root_ledger_of_a_content_root(frozen_repo):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    bindings = signing_lane._build_applied_manifest_file_waiver_bindings(
        frozen_repo.repo / "us",
        covered_paths={frozen_repo.rule_relative},
        validated_waiver_set_sha256=digest,
    )
    assert bindings["files"] == [
        cli._validation_waivers.file_waiver_binding(
            signing_lane._validation_waiver_set_for_sha256(frozen_repo.repo, digest),
            frozen_repo.rule_relative,
        )
    ]
    assert bindings["files"][0]["fingerprint"] == f"sha256:{'a' * 64}"


@pytest.mark.parametrize("validated", ["0" * 64, None])
def test_writer_refuses_to_sign_when_the_ledger_changed_after_validation(
    frozen_repo, validated
):
    _write_ledger(frozen_repo, covered="a", other="b")
    with pytest.raises(RuntimeError, match="ledger changed after validation"):
        signing_lane._build_applied_manifest_file_waiver_bindings(
            frozen_repo.repo,
            covered_paths={frozen_repo.rule_relative},
            validated_waiver_set_sha256=validated,
        )


def test_validated_waiver_digest_of_each_manifest_shape():
    digest = "a" * 64
    per_file = {
        signing_lane.VALIDATION_WAIVER_BINDINGS_FIELD: {},
        "validation_execution": {
            "policy_pre_apply": {"validation_waiver_set_sha256": digest}
        },
    }
    assert signing_lane._manifest_validated_waiver_set_sha256(per_file) == digest
    assert (
        signing_lane._manifest_validated_waiver_set_sha256(
            {signing_lane.VALIDATION_WAIVER_SET_SHA256_FIELD: digest}
        )
        == digest
    )
    both = {**per_file, signing_lane.VALIDATION_WAIVER_SET_SHA256_FIELD: digest}
    assert signing_lane._manifest_validated_waiver_set_sha256(both) is None
    malformed = copy.deepcopy(per_file)
    malformed["validation_execution"]["policy_pre_apply"][
        "validation_waiver_set_sha256"
    ] = "not-a-digest"
    assert signing_lane._manifest_validated_waiver_set_sha256(malformed) is None
    assert signing_lane._manifest_validated_waiver_set_sha256({}) is None


def test_nested_bindings_read_the_ledger_at_the_snapshot_commit(frozen_repo):
    """A nested manifest's ledger may exist only at the protected base."""

    digest = _write_ledger(frozen_repo, covered="a", other="b")
    payload = _per_file_payload(frozen_repo, digest)
    snapshot = _commit(frozen_repo.repo, "ledger at the protected base")
    _write_ledger(frozen_repo, covered="c", other="d")
    _commit(frozen_repo.repo, "the working ledger moved on")
    signing_lane._VALIDATION_WAIVER_SETS_BY_SHA256.clear()
    signing_lane._VALIDATION_WAIVER_LEDGER_BYTES_BY_SHA256.clear()
    assert (
        signing_lane._nested_file_waiver_binding_issues(
            payload,
            repo_path=frozen_repo.repo,
            manifest_label="nested",
            expected_waiver_set_sha256=digest,
            base_commit=snapshot,
        )
        == []
    )
    signing_lane._VALIDATION_WAIVER_SETS_BY_SHA256.clear()
    signing_lane._VALIDATION_WAIVER_LEDGER_BYTES_BY_SHA256.clear()
    # Without the snapshot commit, only the moved-on working ledger exists.
    assert signing_lane._nested_file_waiver_binding_issues(
        payload,
        repo_path=frozen_repo.repo,
        manifest_label="nested",
        expected_waiver_set_sha256=digest,
    )


def test_nested_bindings_reject_covered_drift(frozen_repo):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    payload = _per_file_payload(frozen_repo, digest)
    drifted = _write_ledger(frozen_repo, covered="c", other="b")
    issues = signing_lane._nested_file_waiver_binding_issues(
        payload,
        repo_path=frozen_repo.repo,
        manifest_label="nested",
        expected_waiver_set_sha256=drifted,
    )
    assert any("is not current" in issue for issue in issues), issues


def test_nested_set_digest_manifests_need_no_bindings_check(frozen_repo):
    digest = _write_ledger(frozen_repo, covered="a", other="b")
    assert (
        signing_lane._nested_file_waiver_binding_issues(
            _set_digest_payload(frozen_repo, digest),
            repo_path=frozen_repo.repo,
            manifest_label="nested",
            expected_waiver_set_sha256=digest,
        )
        == []
    )


# Writers choose the waiver shape from the target repository's protected
# base (#2092): a pinned verifier before #2092 rejects the per-file field.


def _write_workflow_toolchain(fixture, text: str | None) -> None:
    path = fixture.repo / signing_lane.RULESPEC_WORKFLOW_TOOLCHAIN_RELATIVE
    if text is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("text", "per_file"),
    [
        (None, False),
        ("# no table\n", False),
        ('[workflow_toolchain]\naxiom_encode_ref = "' + "a" * 40 + '"\n', False),
        ('[workflow_toolchain]\nencoder_verifier = "pinned"\n', False),
        ('[workflow_toolchain]\nencoder_verifier = "main"\n', True),
    ],
    ids=["absent-file", "absent-table", "absent-key", "pinned", "main"],
)
def test_writer_shape_follows_the_protected_base(frozen_repo, text, per_file):
    _write_workflow_toolchain(frozen_repo, text)
    if text is not None:
        _commit(frozen_repo.repo, "protected workflow toolchain")
    assert (
        signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo) is per_file
    )


@pytest.mark.parametrize(
    ("text", "admits"),
    [
        (None, False),
        ("# no table\n", False),
        ('[workflow_toolchain]\nencoder_verifier = "pinned"\n', False),
        ('[workflow_toolchain]\nencoder_verifier = "main"\n', True),
        (
            '[workflow_toolchain]\nencoder_verifier = "main"\n'
            'encoder_verifier_hold = "' + "a" * 40 + '"\n',
            False,
        ),
    ],
    ids=["absent-file", "absent-table", "pinned", "main", "main-held"],
)
def test_review_record_is_written_only_for_an_unheld_main_verifier(
    frozen_repo, text, admits
):
    """A held or pinned verifier may predate the record field (#2146)."""
    _write_workflow_toolchain(frozen_repo, text)
    if text is not None:
        _commit(frozen_repo.repo, "protected workflow toolchain")
    assert (
        signing_maintenance._target_admits_generalist_review_record(frozen_repo.repo)
        is admits
    )
    # The hold never changes the waiver shape.
    assert signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo) is (
        text is not None and 'encoder_verifier = "main"' in text
    )


@pytest.mark.parametrize(
    ("toolchain", "carries_record"),
    [
        ('[workflow_toolchain]\nencoder_verifier = "main"\n', True),
        ('[workflow_toolchain]\nencoder_verifier = "pinned"\n', False),
        (
            '[workflow_toolchain]\nencoder_verifier = "main"\n'
            'encoder_verifier_hold = "' + "a" * 40 + '"\n',
            False,
        ),
    ],
    ids=["main", "pinned", "main-held"],
)
def test_real_apply_staging_reads_the_record_gate_from_the_real_checkout(
    frozen_repo, tmp_path, toolchain, carries_record
):
    """`encode --apply` signs in a staged copy that has no Git objects.

    Nothing about the gate is mocked: the staged manifest carries the review
    record exactly when the real checkout's protected base opted in (#2146).
    """
    from types import SimpleNamespace

    from axiom_encode.generalist_review_record import (
        GENERALIST_REVIEW_FIELD,
        GeneralistReviewState,
        review_evidence_digests,
    )
    from tests.test_cli import TEST_APPLY_SIGNING_BROKER

    _write_workflow_toolchain(frozen_repo, toolchain)
    _commit(frozen_repo.repo, "protected workflow toolchain")
    repo = frozen_repo.repo
    relative_output = Path("statutes/26/1.yaml")
    rule_bytes = (repo / "us" / relative_output).read_bytes()
    test_bytes = b"- name: base_case\n"
    planned = {
        relative_output: rule_bytes,
        relative_output.with_name("1.test.yaml"): test_bytes,
    }
    result = SimpleNamespace(
        output_file=None,
        context_manifest_file=None,
        trace_file=None,
        generation_prompt_sha256=None,
        tool=signing_lane.APPLIED_ENCODING_MODEL_TOOL,
        citation="us/statute/26/1",
        runner="openai",
        backend="openai",
        model="staging-gate-test",
        source_attestation={},
    )
    setattr(
        result,
        signing_lane._APPLY_VALIDATION_SNAPSHOT_ATTR,
        {
            "manifest_validation_execution": {
                "axiom_encode": dict(TEST_PINNED_ENCODER_IDENTITY)
            }
        },
    )
    setattr(
        result,
        cli._GENERALIST_REVIEW_STATE_ATTR,
        GeneralistReviewState(
            metrics_pass=True,
            score=9.0,
            issue_count=0,
            prompt_sha256="4" * 64,
            evidence={
                **review_evidence_digests(rule_bytes, test_bytes),
                "rulespec_complete": True,
                "test_complete": True,
                "coverage": whole_review_coverage(rule_bytes, test_bytes),
                "explicit_passed": True,
            },
            required=True,
        ),
    )
    seen_roots = []
    real_gate = signing_lane._target_protected_workflow_toolchain_table

    def recording_gate(root):
        seen_roots.append(Path(root))
        return real_gate(root)

    with (
        patch_cli_and_lane(
            "_resolver_owned_manifest_source_attestation",
            return_value={"rulespec_root": "rulespec-us/us"},
        ),
        patch_cli_and_lane(
            "load_rulespec_local_corpus_release",
            return_value=object(),
        ),
        patch_cli_and_lane(
            "_target_protected_workflow_toolchain_table",
            side_effect=recording_gate,
        ),
    ):
        _manifest_relative, manifest_bytes = (
            signing_maintenance._stage_signed_apply_manifest(
                result,
                output_root=tmp_path / "out",
                content_root=repo / "us",
                corpus_path=tmp_path / "axiom-corpus",
                relative_output=relative_output,
                planned=planned,
                run_id="staging-gate-test",
                signing_broker=TEST_APPLY_SIGNING_BROKER,
                axiom_encode_git={"commit": "a" * 40},
            )
        )

    payload = json.loads(manifest_bytes)
    assert (GENERALIST_REVIEW_FIELD in payload) is carries_record
    # The record gate asked the real checkout, never the staged copy.
    assert repo / "us" in seen_roots
    if carries_record:
        record = payload[GENERALIST_REVIEW_FIELD]
        assert record["status"] == "passed"
        assert record["required"] is True
        assert [entry["sha256"] for entry in record["files"]] == sorted(
            item["sha256"] for item in payload["applied_files"]
        )
        assert (
            signing_lane._applied_encoding_manifest_signature_issue(
                payload, TEST_APPLY_SIGNING_BROKER
            )
            is None
        )
        assert not [
            issue
            for issue in signing_lane._applied_manifest_exact_schema_issues(
                payload, manifest_label="manifest"
            )
            if "exact" in issue or "generalist_review" in issue
        ]


_HOLD = "a" * 40


@pytest.mark.parametrize(
    ("first", "second", "admits"),
    [
        # The probe of review 5984585097: `main`, then `pinned`.
        ({"encoder_verifier": "main"}, {"encoder_verifier": "pinned"}, True),
        # Neither commit admits the record: the first holds, the second is
        # pinned. Two reads paired the mode of one with the hold of the other.
        (
            {"encoder_verifier": "main", "encoder_verifier_hold": _HOLD},
            {"encoder_verifier": "pinned"},
            False,
        ),
        (
            {"encoder_verifier": "main", "encoder_verifier_hold": _HOLD},
            {"encoder_verifier": "main"},
            False,
        ),
        (
            {"encoder_verifier": "main"},
            {"encoder_verifier": "main", "encoder_verifier_hold": _HOLD},
            True,
        ),
        ({"encoder_verifier": "pinned"}, {"encoder_verifier": "main"}, False),
        (None, {"encoder_verifier": "main"}, False),
    ],
)
def test_review_record_gate_reads_mode_and_hold_from_one_protected_commit(
    tmp_path, first, second, admits
):
    """A ref update between two reads must not mix two protected commits."""
    tables = [first, second]
    reads = []

    def moving_base(root):
        reads.append(root)
        return tables[min(len(reads), len(tables)) - 1]

    with patch_cli_and_lane(
        "_target_protected_workflow_toolchain_table",
        side_effect=moving_base,
    ):
        assert (
            signing_maintenance._target_admits_generalist_review_record(tmp_path)
            is admits
        )

    # One read: the answer is the answer of the first commit alone.
    assert len(reads) == 1
    with patch_cli_and_lane(
        "_target_protected_workflow_toolchain_table",
        return_value=first,
    ):
        assert (
            signing_maintenance._target_admits_generalist_review_record(tmp_path)
            is admits
        )


def test_review_record_gate_refuses_a_malformed_mode_before_it_reads_the_hold(
    tmp_path,
):
    with (
        patch_cli_and_lane(
            "_target_protected_workflow_toolchain_table",
            return_value={"encoder_verifier": "latest"},
        ),
        pytest.raises(RuntimeError, match="Cannot sign RuleSpec"),
    ):
        signing_maintenance._target_admits_generalist_review_record(tmp_path)


def test_review_record_gate_refuses_to_sign_on_a_malformed_protected_mode(
    frozen_repo,
):
    _write_workflow_toolchain(
        frozen_repo, '[workflow_toolchain]\nencoder_verifier = "latest"\n'
    )
    _commit(frozen_repo.repo, "malformed protected workflow toolchain")
    with pytest.raises(RuntimeError, match="Cannot sign RuleSpec"):
        signing_maintenance._target_admits_generalist_review_record(frozen_repo.repo)


@pytest.mark.parametrize(
    "text",
    [
        '[workflow_toolchain]\nencoder_verifier = "latest"\n',
        "[workflow_toolchain]\nencoder_verifier = 1\n",
        "workflow_toolchain = 3\n",
        "[workflow_toolchain\n",
    ],
    ids=["unknown-mode", "not-a-string", "not-a-table", "invalid-toml"],
)
def test_writer_refuses_to_sign_on_a_malformed_protected_mode(frozen_repo, text):
    _write_workflow_toolchain(frozen_repo, text)
    _commit(frozen_repo.repo, "malformed protected workflow toolchain")
    with pytest.raises(RuntimeError, match="Cannot sign RuleSpec"):
        signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo)


def test_writer_shape_ignores_the_working_tree_and_a_pull_request_head(
    frozen_repo,
):
    _write_workflow_toolchain(
        frozen_repo, '[workflow_toolchain]\nencoder_verifier = "pinned"\n'
    )
    _commit(frozen_repo.repo, "protected pinned mode")
    _write_workflow_toolchain(
        frozen_repo, '[workflow_toolchain]\nencoder_verifier = "main"\n'
    )
    # Uncommitted working-tree bytes do not opt in.
    assert signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo) is False
    # Nor does a feature branch head.
    from tests.test_retired_apply_paths import _git

    _git(frozen_repo.repo, "checkout", "-q", "-b", "feature")
    _commit(frozen_repo.repo, "pull request opts in")
    assert signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo) is False
    # origin/main, the protected base, takes precedence over a local main.
    head = _git(frozen_repo.repo, "rev-parse", "HEAD").strip()
    _git(frozen_repo.repo, "update-ref", "refs/remotes/origin/main", head)
    assert signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo) is True


def test_writer_shape_reads_the_protected_base_through_the_trusted_git_wrapper(
    frozen_repo, tmp_path, monkeypatch
):
    """Signing runs under the supervisor, whose PATH resolves the wrapper."""

    import shutil
    import sys
    from pathlib import Path

    from scripts.provision_verification_supervisor import (
        _install_trusted_git_wrapper,
    )

    tools = tmp_path / "trusted-tools"
    tools.mkdir()
    native = Path(shutil.which("git")).resolve()
    _install_trusted_git_wrapper(tools, Path(sys.executable).resolve(), native)
    _write_workflow_toolchain(
        frozen_repo, '[workflow_toolchain]\nencoder_verifier = "main"\n'
    )
    _commit(frozen_repo.repo, "protected main mode")
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    assert signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo) is True


def test_writer_refuses_when_the_protected_base_cannot_be_resolved(
    frozen_repo, monkeypatch
):
    real_run = cli.subprocess.run

    def refusing_run(command, *args, **kwargs):
        if command[:2] == ["git", "-C"] and "--verify" in command:
            return cli.subprocess.CompletedProcess(command, 126, b"", b"refused")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(cli.subprocess, "run", refusing_run)
    with pytest.raises(RuntimeError, match="cannot resolve the protected base"):
        signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo)


def test_writer_keeps_the_set_digest_shape_outside_a_git_checkout(
    frozen_repo, tmp_path, monkeypatch
):
    """Only a missing ref or a non-repository target means no protected base."""

    import shutil

    plain = tmp_path / "plain" / "rulespec-us"
    shutil.copytree(frozen_repo.repo, plain, ignore=shutil.ignore_patterns(".git"))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    assert signing_lane._target_uses_per_file_waiver_bindings(plain) is False

    real_run = cli.subprocess.run

    def unsafe_run(command, *args, **kwargs):
        if command[:2] == ["git", "-C"] and "--verify" in command:
            return cli.subprocess.CompletedProcess(
                command, 128, b"", b"fatal: detected dubious ownership in repository\n"
            )
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(cli.subprocess, "run", unsafe_run)
    with pytest.raises(RuntimeError, match="cannot resolve the protected base"):
        signing_lane._target_uses_per_file_waiver_bindings(frozen_repo.repo)
