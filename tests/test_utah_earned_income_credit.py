"""Regressions from the public Utah earned income credit, local run e551d1f4."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import pytest
import yaml

from axiom_encode import source_verification_binding as binding
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

FIXTURE = Path(__file__).parent / "fixtures" / "local-ut-earned-income-credit-e551d1f4"
UNIT = "us-ut/statute/59-10-1044"
SOURCE = (FIXTURE / "source.txt").read_text()
DIGEST = hashlib.sha256(SOURCE.encode()).hexdigest()
MODULE = (FIXTURE / "candidate.yaml").read_bytes()
ATTESTATION = {"requested_corpus_citation_path": UNIT, "source_sha256": DIGEST}
INVENTORY = functools.partial(
    vp.extract_typed_numeric_inventory_occurrences_from_text,
    profile=vp._numeric_profile_for_citation_path(UNIT),
)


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


def test_absolute_subsections_match_the_xml_paths_and_keep_source_offsets():
    branches = sc.recognize_source_structure(SOURCE, corpus_citation_path=UNIT)
    assert [b.path for b in branches] == [
        ("1",),
        ("1", "a"),
        ("1", "b"),
        ("1", "b", "i"),
        ("1", "b", "ii"),
        ("2",),
        ("2", "a"),
        ("2", "b"),
        ("3",),
    ]
    for branch in branches:
        assert SOURCE[branch.start : branch.end].strip() == branch.text
        assert branch.text.startswith("".join(f"({part})" for part in branch.path))


def test_relative_numeric_child_is_still_required():
    text = "(1) Scope.\n(a) Branch.\n(1) Child.\n(b) Next.\n(2) Second.\n(3) Third."
    paths = [
        b.path for b in sc.recognize_source_structure(text, corpus_citation_path=UNIT)
    ]
    assert ("1", "a", "1") in paths


@pytest.mark.parametrize(
    "text,expected",
    [
        (SOURCE, [0.2]),
        ("W-2 form plus $2 and 2%.", [0.02, 2]),
        ("W-2 forms each cost 2 dollars.", [2]),
        ("W-2", [2]),
        ("W-20 form", [20]),
        ("2 forms", [2]),
    ],
)
def test_form_suffix_masks_only_the_identifier(text, expected):
    occurrences = sc.complete_source_numeric_recall_occurrences(
        text, corpus_citation_path=UNIT, extract_numeric_occurrences=INVENTORY
    )
    assert sorted(o.value for o in occurrences) == sorted(expected)


REASON = yaml.safe_load(MODULE)["module"]["deferred_outputs"][0]["reason"]
BRANCH = SOURCE[SOURCE.index("(2) Subject") : SOURCE.index("(3) A")]


def _bound(reason=REASON, source=BRANCH, unit=UNIT):
    return sc._reason_dependency_is_source_bound(
        reason, source, corpus_citation_path=unit, path=("2",)
    )


def test_exact_dependency_binds_only_the_branch_subject_to_it():
    assert _bound()
    assert not _bound(source=BRANCH.replace("Subject to", "For background see"))
    assert not _bound(unit="us-ut/statute/59-10-1002.2")
    assert not _bound(unit="us-nd/statute/57/57-38-49")
    assert not _bound("Section 59-10-1002.2 is already encoded.")
    assert not _bound(source=BRANCH.replace("1002.2", "1002.20"))


@pytest.mark.parametrize(
    "other",
    [
        "59",
        "59-10-1002",
        "59-10-1002.22",
        "59-10-1002.2(1)",
        "59-10-1002.2.1",
        "59-10-1002.2-2",
        "59-10-1002.2a",
        "59-10-1002.3",
    ],
)
def test_shared_title_or_prefix_cannot_bind(other):
    assert not _bound(REASON.replace("59-10-1002.2", other))


def test_paired_tests_are_still_required_without_the_deferral():
    payload = yaml.safe_load(MODULE)
    cases = yaml.safe_load((FIXTURE / "candidate.test.yaml").read_text())

    def findings(content):
        return sc.analyze_complete_source_unit(
            content,
            SOURCE,
            corpus_citation_path=UNIT,
            test_cases=cases,
            extract_numeric_occurrences=INVENTORY,
            extract_numeric_grounding_occurrences=functools.partial(
                vp.extract_typed_numeric_occurrences_from_text,
                profile=vp._numeric_profile_for_citation_path(UNIT),
            ),
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues

    assert not findings(MODULE.decode())
    del payload["module"]["deferred_outputs"]
    assert any(
        "complete-source-unit:tests" in str(i)
        for i in findings(yaml.safe_dump(payload))
    )


def test_explicit_yaml_tag_is_not_silently_rewritten():
    tagged = MODULE.replace(DIGEST.encode(), f"!!str {DIGEST}".encode())
    with pytest.raises(binding.SourceBindingError):
        binding.bind_source_verification(tagged, ATTESTATION)
