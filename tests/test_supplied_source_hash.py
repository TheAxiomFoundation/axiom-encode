"""Regressions from the public Utah earned income credit, local run e551d1f4."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from axiom_encode import source_verification_binding as binding

FIXTURE = Path(__file__).parent / "fixtures" / "local-ut-earned-income-credit-e551d1f4"
UNIT = "us-ut/statute/59-10-1044"
SOURCE = (FIXTURE / "source.txt").read_text()
DIGEST = hashlib.sha256(SOURCE.encode()).hexdigest()
MODULE = (FIXTURE / "candidate.yaml").read_bytes()
ATTESTATION = {"requested_corpus_citation_path": UNIT, "source_sha256": DIGEST}


def test_attested_digest_with_binary_prefix_is_quoted_once():
    assert DIGEST.startswith("0b95")
    result = binding.bind_source_verification(MODULE, ATTESTATION)
    assert result.content == MODULE.replace(DIGEST.encode(), f"'{DIGEST}'".encode())
    assert yaml.safe_load(result.content) == yaml.safe_load(MODULE)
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


def test_explicit_yaml_tag_is_not_silently_rewritten():
    tagged = MODULE.replace(DIGEST.encode(), f"!!str {DIGEST}".encode())
    with pytest.raises(binding.SourceBindingError):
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
