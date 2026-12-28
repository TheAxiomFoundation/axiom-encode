"""
Pytest fixtures for axiom_encode tests.
"""

import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pytest
import yaml

# Add src to path for imports - make src accessible as 'axiom_encode'
src_path = str(Path(__file__).parent.parent / "src")
sys.path.insert(0, src_path)

from axiom_encode import (
    EncodingDB,
    EncodingRun,
    PipelineResult,
    ReviewResult,
    ReviewResults,
    ValidationResult,
    __version__,
)
from axiom_encode import signing_broker as _signing_broker
from tests import ci_shards, model_program_guard
from tests import real_engine as _real_engine_plugin
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.signing_broker_fixtures import SigningBrokerFixture


def pytest_configure(config):
    # tests/real_engine.py defines its own pytest_collection_modifyitems (and the
    # real_engine fixture). This conftest defines one for the CI shard split, and
    # a module can hold only one function per hook name, so register it as a plugin.
    if not config.pluginmanager.is_registered(_real_engine_plugin):
        config.pluginmanager.register(_real_engine_plugin, "axiom-encode-real-engine")


# This session's CI shard, once collection has chosen its tests; absent when unsharded.
# Kept on the session's own config so a pytest run started inside a test cannot touch it.
_SHARD_RUN = pytest.StashKey[dict]()
# Every test this session collected, as the split sees it, before a shard keeps its own.
COLLECTED_TESTS = pytest.StashKey[list]()


def pytest_collection_finish(session):
    """Use pytest's final markers, including those inferred from engine fixtures."""
    path = os.environ.pop(ci_shards.PLAN_ENV, None)
    if path is None:
        return
    options = session.config.option
    if (
        not options.collectonly
        or options.markexpr
        or options.keyword
        or options.deselect
        or _SHARD_RUN in session.config.stash
    ):
        raise pytest.UsageError("the CI plan requires an unfiltered --collect-only run")
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    plan = ci_shards.collection_plan(session.items, jobs)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"plan={json.dumps(plan)}\n")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Keep only this CI shard's tests when ``AXIOM_ENCODE_TEST_SHARD`` is set.

    See ``tests/ci_shards.py``. Without the variable the suite runs whole. It
    runs after pytest's own ``-k``, ``-m`` and ``--deselect`` filters, so what a
    shard keeps is what it will run.
    """
    # Taken out of the environment so a pytest that a test starts runs whole.
    spec = os.environ.pop(ci_shards.SHARD_ENV, None)
    report_path = os.environ.pop(ci_shards.REPORT_ENV, None)
    tests = [ci_shards.collected(item) for item in items]
    config.stash[COLLECTED_TESTS] = tests
    if spec is None:
        return
    try:
        shard, shards = ci_shards.parse_shard(spec)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    group = "real_engine" if config.option.markexpr == "real_engine" else "ordinary"
    seconds = ci_shards.load_seconds(group=group)
    keep, report = ci_shards.select(tests, shard, shards, seconds)
    deselected = [item for item, kept in zip(items, keep, strict=True) if not kept]
    items[:] = [item for item, kept in zip(items, keep, strict=True) if kept]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    config.stash[_SHARD_RUN] = {
        "shard": shard,
        "report": report,
        "report_path": report_path,
        "kept": Counter(item.nodeid for item in items),
        "ran": Counter(),
    }


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    # Record the id so a repeat can't make up for a missing test. A test that
    # stops the session (pytest.exit, KeyboardInterrupt) raises through here
    # uncounted, so its shard publishes nothing.
    result = yield
    run = item.config.stash.get(_SHARD_RUN, None)
    if run is not None:
        run["ran"][item.nodeid] += 1
    return result


def pytest_sessionfinish(session, exitstatus):
    """Write this shard's report when the session ran every kept test and passed.

    A failed, interrupted or collect-only run writes nothing. CI copies the
    report into the job's outputs only after pytest itself exits 0, so a failure
    after this hook (in another plugin's hooks) also publishes nothing, and the
    gate job fails on the missing report.
    """
    run = session.config.stash.get(_SHARD_RUN, None)
    if run is None or exitstatus != 0:
        return
    if run["ran"] != run["kept"]:
        print(
            f"shard {run['shard']} ran different tests than it kept; "
            "not publishing its report",
            file=sys.stderr,
        )
        return
    if run["report_path"]:
        with open(run["report_path"], "a", encoding="utf-8") as handle:
            ran = ci_shards.node_digest(run["ran"].elements())
            files = ci_shards.files_mask(run["ran"])
            handle.write(f"shard_{run['shard']}={run['report']}:{ran}:{files}\n")


@pytest.fixture(autouse=True)
def _no_real_model_program():
    """Fail a test that tried to start `codex` or `claude` without a stand-in."""

    model_program_guard.install()
    model_program_guard.take_refused()
    yield
    refused = model_program_guard.take_refused()
    if refused:
        pytest.fail(
            "this test tried to start a real model program: "
            f"{', '.join(sorted(set(refused)))}. Replace the call, or put a "
            "stand-in program in tmp_path (see tests/model_program_guard.py).",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _trusted_test_corpus_release_broker(monkeypatch):
    """Install the verification broker used by signed corpus fixtures."""

    broker = SigningBrokerFixture(
        corpus_release_public_key=TEST_RELEASE_PUBLIC_KEY,
    )
    monkeypatch.setattr(_signing_broker, "_active_broker", broker)
    monkeypatch.setattr(_signing_broker, "_active_broker_pid", None)


@pytest.fixture(autouse=True)
def _pinned_test_encoder_execution_identity(monkeypatch):
    """Keep signed-manifest fixtures independent of the dirty test checkout."""

    monkeypatch.setattr(
        "axiom_encode.cli._current_guard_encoder_execution_identity",
        lambda: {
            "repository": "github.com/TheAxiomFoundation/axiom-encode",
            "commit": "a" * 40,
            "version": __version__,
        },
    )


@pytest.fixture(autouse=True)
def _apply_tests_run_as_the_kept_signing_lane(monkeypatch):
    """Run `encode --apply` tests as the protected signing lane, which is kept.

    `encode --apply` outside that runtime is retired as a landing path
    (``encode_apply_checks.APPLY_LANDING_PATH_RETIRED``); the apply machinery
    these tests cover is the hosted lane's. The retirement's own tests set this
    back to False.
    """

    monkeypatch.setattr(
        "axiom_encode.cli._encode_apply_in_protected_signing_runtime",
        lambda: True,
    )


@pytest.fixture
def temp_db_path():
    """Create a temporary database path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "test_experiments.db"


@pytest.fixture
def experiment_db(temp_db_path):
    """Create a temporary experiment database."""
    return EncodingDB(temp_db_path)


@pytest.fixture
def sample_review_results():
    """Sample review results for testing."""
    return ReviewResults(
        reviews=[
            ReviewResult(
                reviewer="rulespec_reviewer",
                passed=True,
                items_checked=10,
                items_passed=8,
            ),
            ReviewResult(
                reviewer="formula_reviewer",
                passed=True,
                items_checked=10,
                items_passed=7,
            ),
            ReviewResult(
                reviewer="parameter_reviewer",
                passed=True,
                items_checked=10,
                items_passed=8,
            ),
            ReviewResult(
                reviewer="integration_reviewer",
                passed=True,
                items_checked=10,
                items_passed=8,
            ),
        ],
        policyengine_match=0.90,
    )


@pytest.fixture
def sample_encoding_run(sample_review_results):
    """Create a sample encoding run."""
    run = EncodingRun(
        file_path="/path/to/statute.yaml",
        citation="26 USC 32",
        agent_type="axiom_encode:encoder",
        agent_model="claude-opus-4-6",
        rulespec_content="# EITC\nEarnedIncome:\n  dtype: Money\n",
        source_text="Sample statute text for EITC",
        review_results=sample_review_results,
    )
    run.total_duration_ms = 4500
    return run


@pytest.fixture
def mock_validation_result():
    """Create a mock validation result that passes."""
    return PipelineResult(
        results={
            "ci": ValidationResult(
                validator_name="ci",
                passed=True,
                score=None,
                issues=[],
                duration_ms=100,
            ),
            "rulespec_reviewer": ValidationResult(
                validator_name="rulespec_reviewer",
                passed=True,
                score=8.0,
                issues=[],
                duration_ms=500,
            ),
            "formula_reviewer": ValidationResult(
                validator_name="formula_reviewer",
                passed=True,
                score=7.5,
                issues=[],
                duration_ms=500,
            ),
            "parameter_reviewer": ValidationResult(
                validator_name="parameter_reviewer",
                passed=True,
                score=8.5,
                issues=[],
                duration_ms=500,
            ),
            "integration_reviewer": ValidationResult(
                validator_name="integration_reviewer",
                passed=True,
                score=8.0,
                issues=[],
                duration_ms=500,
            ),
            "policyengine": ValidationResult(
                validator_name="policyengine",
                passed=True,
                score=0.95,
                issues=[],
                duration_ms=1000,
            ),
        },
        total_duration_ms=2000,
        all_passed=True,
    )


@pytest.fixture
def mock_failing_validation_result():
    """Create a mock validation result that fails."""
    return PipelineResult(
        results={
            "ci": ValidationResult(
                validator_name="ci",
                passed=False,
                score=None,
                issues=["Parse error: unexpected token"],
                duration_ms=100,
                error="Parse error: unexpected token",
            ),
            "rulespec_reviewer": ValidationResult(
                validator_name="rulespec_reviewer",
                passed=True,
                score=5.0,
                issues=["Missing citation reference"],
                duration_ms=500,
            ),
            "formula_reviewer": ValidationResult(
                validator_name="formula_reviewer",
                passed=True,
                score=4.5,
                issues=["Formula logic incorrect"],
                duration_ms=500,
            ),
            "parameter_reviewer": ValidationResult(
                validator_name="parameter_reviewer",
                passed=True,
                score=6.0,
                issues=[],
                duration_ms=500,
            ),
            "integration_reviewer": ValidationResult(
                validator_name="integration_reviewer",
                passed=True,
                score=5.5,
                issues=[],
                duration_ms=500,
            ),
        },
        total_duration_ms=1500,
        all_passed=False,
    )
