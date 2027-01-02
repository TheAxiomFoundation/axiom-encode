"""Regressions from the public Utah earned income credit, local run e551d1f4."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from axiom_encode import source_verification_binding as binding
from axiom_encode.reviewed_pr_admission import AdmissionError, read_candidate_source_pin

FIXTURE = Path(__file__).parent / "fixtures" / "local-ut-earned-income-credit-e551d1f4"
UNIT = "us-ut/statute/59-10-1044"
SOURCE = (FIXTURE / "source.txt").read_text()
DIGEST = hashlib.sha256(SOURCE.encode()).hexdigest()
MODULE = (FIXTURE / "candidate.yaml").read_bytes()
ATTESTATION = {"requested_corpus_citation_path": UNIT, "source_sha256": DIGEST}


@pytest.mark.parametrize("tag", ["", "!!str "], ids=["bare", "string-tag"])
def test_attested_digest_with_binary_prefix_is_quoted_once(tag):
    assert DIGEST.startswith("0b95")
    original = MODULE.replace(DIGEST.encode(), f"{tag}{DIGEST}".encode())
    with pytest.raises(AdmissionError):
        read_candidate_source_pin(original)
    with pytest.raises(binding.SourceBindingError, match="not bound"):
        binding.check_source_verification(original, ATTESTATION)

    result = binding.bind_source_verification(original, ATTESTATION)
    assert result.edits == ("rewrite_source_sha256",)
    assert result.content == MODULE.replace(DIGEST.encode(), f"'{DIGEST}'".encode())
    assert yaml.safe_load(result.content) == yaml.safe_load(original)
    assert read_candidate_source_pin(result.content) == (UNIT, DIGEST)
    assert not binding.bind_source_verification(result.content, ATTESTATION).changed
    binding.check_source_verification(result.content, ATTESTATION)


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("source_sha256", "d" * 64),
        ("requested_corpus_citation_path", "us-ut/statute/59-10-1018"),
    ],
)
def test_quoting_cannot_repair_conflicting_evidence(field, wrong):
    with pytest.raises(binding.SourceBindingConflict):
        binding.bind_source_verification(MODULE, {**ATTESTATION, field: wrong})


@pytest.mark.parametrize("written", ["!!str " + "d" * 64, f"!!int {DIGEST}"])
def test_tag_cannot_override_the_attested_hash_or_its_type(written):
    tagged = MODULE.replace(DIGEST.encode(), written.encode())
    with pytest.raises(binding.SourceBindingConflict):
        binding.bind_source_verification(tagged, ATTESTATION)


@pytest.mark.parametrize("path", [None, "us-ut/statute/alias", UNIT])
def test_digest_quoting_composes_with_a_path_edit(path):
    prefix = "module:\r\n  source_verification:\r\n"
    path_line = "    corpus_citation_path: {}\r\n"
    content = (
        prefix
        + (path_line.format(path) if path else "")
        + f"    source_sha256: {DIGEST}  # retain"
    )
    attestation = {
        **ATTESTATION,
        "resolved_corpus_citation_path": "us-ut/statute/alias",
    }
    result = binding.bind_source_verification(content.encode(), attestation)
    assert (
        result.content.decode()
        == prefix + path_line.format(UNIT) + f"    source_sha256: '{DIGEST}'  # retain"
    )
    binding.check_source_verification(result.content, attestation)


@pytest.mark.parametrize("quote", ["'", '"'])
def test_already_quoted_digest_is_preserved(quote):
    module = MODULE.replace(DIGEST.encode(), f"{quote}{DIGEST}{quote}".encode())
    result = binding.bind_source_verification(module, ATTESTATION)
    assert not result.changed
    assert result.content == module
