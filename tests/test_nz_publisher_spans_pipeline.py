"""Publisher marks must come from the exact, release-verified row."""

from unittest.mock import patch

import pytest

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    resolve_local_corpus_source,
)
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.evals import evaluate_artifact
from axiom_encode.harness.publisher_spans import corpus_publisher_spans
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
)
from tests.test_evals_complete_source_occurrence_text import _module

NZ = "nz/statute/kites/section/8"
BODY = " \r\n🪁 Kōtare 73 needs 42 tokens.\r\n"
START = BODY.index("73")
MARKS = [[START, START + 2, "intref"]]
CONTENT = _module(NZ, (42,), sizes=())


def _release(tmp_path, path=NZ):
    return _write_test_corpus_release(
        tmp_path,
        [
            {
                "citation_path": path,
                "body": BODY,
                "metadata": {
                    "publisher_spans": MARKS,
                    "source_history": ["Old plan used 88 tokens."],
                },
            }
        ],
    )


@pytest.mark.parametrize("encode", [True, False], ids=["encode", "validate"])
def test_pipeline_and_eval_use_only_the_signed_marks(tmp_path, encode):
    release = _release(tmp_path)
    root = _canonical_rulespec_content_root(tmp_path, "nz")
    source = resolve_local_corpus_source(NZ, release)
    metadata = None
    if encode:
        # Caller-controlled copies of the metadata must not excuse the amount.
        forged = [[0, len(BODY), "label"]]
        metadata = {
            "source_attestation": source.to_attestation(),
            "publisher_spans": forged,
        }
        source.selected_record.metadata["publisher_spans"][:] = forged
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path,
        local_corpus_release=release,
        enable_oracles=False,
        require_complete_source_unit=True,
        source_metadata=metadata,
    )
    with vp._authoritative_corpus_scope(release):
        analysis = pipeline._complete_source_unit_analysis(
            CONTENT, validation_source_texts=None, test_cases=[]
        )
    assert analysis.source_numeric_occurrence_values == (42,)
    assert analysis.missing_source_numeric_occurrence_count == 0

    artifact = tmp_path / "policies" / "example.yaml"
    artifact.parent.mkdir()
    # A conflicting module citation cannot redirect attestation-only eval.
    artifact.write_text(CONTENT.replace(NZ, NZ + "9") if encode else CONTENT)
    with (
        patch.object(
            vp.ValidatorPipeline,
            "_run_compile_check",
            return_value=vp.ValidationResult("compile", True, issues=[]),
        ),
        patch.object(
            vp.ValidatorPipeline,
            "_run_ci",
            return_value=vp.ValidationResult("ci", True, issues=[]),
        ),
    ):
        metrics = evaluate_artifact(
            rulespec_file=artifact,
            policy_repo_root=root,
            axiom_rules_path=tmp_path,
            source_text=BODY,
            source_metadata=metadata,
            local_corpus_release=release,
            require_complete_source_unit=True,
            skip_reviewers=True,
        )
    assert metrics.source_numeric_occurrence_count == 1
    assert metrics.numeric_occurrence_issues == []


def test_changing_only_metadata_invalidates_the_provision(tmp_path):
    release = _release(tmp_path)
    source = resolve_local_corpus_source(NZ, release)
    provision = release.root / source.provision_file
    original = provision.read_bytes()
    # Keep both the stored body and the file's byte count unchanged.
    changed = original.replace(b'"intref"', b'"extref"')
    assert changed != original
    provision.write_bytes(changed)
    with pytest.raises(CorpusResolutionError, match="bytes do not match"):
        resolve_local_corpus_source(NZ, release.with_fresh_reads())


def _views(text, citation, marks=None):
    options = {
        "corpus_citation_path": citation,
        "extract_numeric_occurrences": vp.extract_typed_numeric_inventory_occurrences_from_text,
        "publisher_spans": marks,
    }
    return (
        sc.complete_source_numeric_recall_occurrences(text, **options),
        sc.analyze_complete_source_unit(
            CONTENT,
            text,
            test_cases=[],
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
            **options,
        ),
    )


def test_marks_require_exact_unstripped_body_and_citation(tmp_path, caplog):
    release = _release(tmp_path)
    marks = corpus_publisher_spans(NZ, release)
    assert marks is not None
    history = resolve_local_corpus_source(NZ, release).proof_evidence_text
    for text, citation, reason in (
        (BODY.lstrip(), NZ, "body mismatch"),
        (BODY.replace("42", "51"), NZ, "body mismatch"),
        (history, NZ, "history"),
        (BODY, NZ + "9", "citation mismatch"),
    ):
        caplog.clear()
        assert _views(text, citation, marks) == _views(text, citation)
        assert reason in caplog.text


def test_other_jurisdictions_ignore_publisher_spans(tmp_path):
    path = "uk/statute/kites/section/8"
    release = _release(tmp_path, path)
    assert corpus_publisher_spans(path, release) is None
    marks = corpus_publisher_spans(NZ, _release(tmp_path / "nz"))
    assert _views(BODY, path, marks) == _views(BODY, path)


@pytest.mark.parametrize("parent_marked", [True, False])
@pytest.mark.parametrize("reason", ["slice", "composed"])
def test_refuse_uncertain_origins(tmp_path, caplog, reason, parent_marked):
    # The refusal is logged even when the selected row itself has no list.
    child = "(a) Keep 73 tokens."
    start = len("Sample ") if reason == "slice" else 0
    metadata = {"publisher_spans": [[start, start + len(child), "citation"]]}
    parent = {"citation_path": NZ, "metadata": metadata if parent_marked else {}}
    if reason == "slice":
        # The resolver selects the second copy, while a text search finds the first.
        parent["body"] = f"Sample {child}\n{child}"
        rows = [parent]
        path = NZ + "/a"
    else:
        rows = [
            parent,
            {"citation_path": NZ + "/a", "body": child, "metadata": metadata},
            {"citation_path": NZ + "/b", "body": "Keep 84 tokens."},
        ]
        path = NZ
    release = _write_test_corpus_release(tmp_path, rows)
    source = resolve_local_corpus_source(path, release)
    if reason == "slice":
        assert source.body == child and parent["body"].count(source.body) == 2
    else:
        assert len(source.component_rows) == 2
    marks = corpus_publisher_spans(path, release)
    assert marks is None
    assert reason in caplog.text
    occurrences, analysis = _views(source.body, path, marks)
    assert 73 in (item.value for item in occurrences)
    assert 73 in analysis.source_numeric_occurrence_values
