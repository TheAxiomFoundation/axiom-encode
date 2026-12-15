"""A broken concept registry must stop prompt and suite preparation."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml

from axiom_encode.concepts.registry import (
    REGISTRY_FORMAT,
    ConceptRegistry,
    load_concept_registry,
)
from axiom_encode.corpus_resolver import LocalCorpusRelease
from axiom_encode.harness import evals
from tests.test_evals import _write_test_corpus_provision

_SOURCE = "Eligibility depends on snap_total_gross_income."
_VALID = f"""format: {REGISTRY_FORMAT}
concepts:
  - id: snap.household.gross_monthly_income
    canonical_name: snap_total_gross_income
"""
_ERROR = "Could not read concept registry"


@pytest.fixture
def registry_file(tmp_path, monkeypatch):
    root = tmp_path / "concepts"
    root.mkdir()
    monkeypatch.setattr(
        evals, "load_concept_registry", lambda: load_concept_registry(root)
    )
    return root / "snap.yaml"


@pytest.fixture
def workspace(tmp_path):
    workspace = evals.EvalWorkspace(
        root=tmp_path,
        source_text_file=tmp_path / "source.txt",
        manifest_file=tmp_path / "manifest.json",
    )
    workspace.source_text_file.write_text(_SOURCE)
    workspace.manifest_file.write_text("{}")
    return workspace


def _guidance(workspace, registry: ConceptRegistry | None = None) -> str:
    return evals._format_canonical_concept_registry_guidance(
        _SOURCE, workspace, [], registry=registry
    )


@pytest.mark.parametrize(
    ("contents", "cause"),
    [
        (b"format: wrong", ValueError),
        (b"\xff", UnicodeDecodeError),
        (b"concepts: [", yaml.YAMLError),
        (b"- a list", AttributeError),
    ],
)
def test_prompt_reports_loader_error(workspace, registry_file, contents, cause):
    registry_file.write_bytes(contents)
    with pytest.raises(ValueError, match=_ERROR) as error:
        _guidance(workspace)
    assert isinstance(error.value.__cause__, cause)
    assert str(error.value.__cause__) in str(error.value)


def test_explicit_registry_skips_loading(workspace, registry_file):
    registry_file.write_text(_VALID)
    registry = load_concept_registry(registry_file.parent)
    with patch.object(evals, "load_concept_registry") as load:
        assert _guidance(workspace, ConceptRegistry()) == ""
        assert "`snap_total_gross_income`" in _guidance(workspace, registry)
        load.assert_not_called()


def test_model_eval_stops_before_runner(tmp_path, workspace, registry_file):
    registry_file.mkdir()  # Reading a directory raises OSError even as root.
    citation = "us/statute/7/2017/a"
    release = _write_test_corpus_provision(tmp_path, citation, _SOURCE)
    with (
        patch.object(evals, "prepare_eval_workspace", return_value=workspace),
        patch.object(
            evals, "_run_prompt_eval", side_effect=AssertionError("runner called")
        ) as runner,
        pytest.raises(ValueError, match=_ERROR) as error,
    ):
        evals.run_model_eval(
            citations=[citation],
            runner_specs=["openai:fake"],
            output_root=tmp_path / "out",
            policy_path=tmp_path / "rulespec-us" / "us",
            runtime_axiom_rules_path=tmp_path / "engine",
            corpus_release=release,
            mode="cold",
        )
    runner.assert_not_called()
    assert isinstance(error.value.__cause__, OSError)
    assert str(error.value.__cause__) in str(error.value)


def _start_suite(tmp_path: Path):
    manifest = evals.EvalSuiteManifest(
        name="registry",
        path=tmp_path / "suite.yaml",
        runners=["openai:fake"],
        mode="cold",
        allow_context=[],
        gates=evals.EvalReadinessGates(),
        cases=[
            evals.EvalSuiteCase(
                kind="citation",
                name="income",
                mode="cold",
                citation="us/statute/7/2017/a",
            )
        ],
    )
    evals._run_eval_suite_with_signer(
        manifest=manifest,
        output_root=tmp_path / "out",
        axiom_rules_path=tmp_path / "engine",
        policy_repo_path=tmp_path / "rulespec-us",
        corpus_release=Mock(spec=LocalCorpusRelease),
        policyengine_runtime=None,
        suite_retry_attempts=0,
        resume_existing=False,
        evidence_signing_key=Mock(),
    )


def test_suite_reports_same_error_before_creating_output(
    tmp_path, workspace, registry_file
):
    registry_file.mkdir()
    with (
        patch.object(evals, "run_model_eval") as model,
        patch.object(evals, "run_source_eval") as source,
        patch.object(
            evals,
            "_require_fresh_eval_suite_output",
            side_effect=AssertionError("suite created output"),
        ),
        pytest.raises(ValueError, match=_ERROR) as suite_error,
    ):
        _start_suite(tmp_path)
    assert not (tmp_path / "out").exists()
    model.assert_not_called()
    source.assert_not_called()
    with pytest.raises(ValueError, match=_ERROR) as prompt_error:
        _guidance(workspace)
    assert str(suite_error.value) == str(prompt_error.value)
    assert isinstance(suite_error.value.__cause__, OSError)


@pytest.mark.parametrize("kind", ["valid", "empty", "no-yaml", "missing"])
def test_prompt_and_suite_accept_readable_or_absent_registry(
    tmp_path, workspace, registry_file, kind
):
    if kind == "valid":
        registry_file.write_text(_VALID)
    elif kind == "empty":
        registry_file.write_text(f"format: {REGISTRY_FORMAT}\nconcepts: []\n")
    elif kind == "missing":
        registry_file.parent.rmdir()

    guidance = _guidance(workspace)
    if kind == "valid":
        assert "`snap_total_gross_income`" in guidance
    else:
        assert guidance == ""

    with (
        patch.object(
            evals, "_require_fresh_eval_suite_output", side_effect=StopIteration
        ),
        pytest.raises(StopIteration),
    ):
        _start_suite(tmp_path)
    assert (tmp_path / "out").is_dir()
