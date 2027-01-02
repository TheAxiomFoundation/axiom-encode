"""The length of the source and of the findings decides how long Codex may take."""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

from axiom_encode.encode_queue.kit import KitConfig
from axiom_encode.harness import evals

SHORT = (600, 300)
LONG = (1800, 900)
LIMIT = 2_500


@pytest.fixture(autouse=True)
def _no_limits_from_the_environment(monkeypatch):
    for name in ("TIMEOUT", "IDLE_TIMEOUT", "LONG_TIMEOUT", "LONG_IDLE_TIMEOUT"):
        monkeypatch.delenv(f"AXIOM_ENCODE_CODEX_{name}_SECONDS", raising=False)


def _workspace(root, source, *findings):
    """A workspace with its source and one findings file per text."""
    source_file = root / "source.txt"
    if source is not None:
        source_file.write_text(source)
    files = []
    for index, text in enumerate(findings, start=1):
        path = f"review-findings/{index:02d}-findings.md"
        (root / "review-findings").mkdir(exist_ok=True)
        if text is not None:
            (root / path).write_text(text)
        files.append(
            evals.EvalContextFile(
                source_path=f"elsewhere/{index}.md",
                workspace_path=path,
                import_path=None,
                kind="mandatory_review_findings",
            )
        )
    return evals.EvalWorkspace(
        root=root,
        source_text_file=source_file,
        manifest_file=root / "context-manifest.json",
        review_findings_files=files,
    )


@pytest.mark.parametrize(
    ("source", "findings", "limits"),
    [
        # Each side of the threshold, source alone.
        ("x" * (LIMIT - 1), (), SHORT),
        ("x" * LIMIT, (), LONG),
        ("", (), SHORT),
        ("x" * 13_770, (), LONG),
        # The findings count with the source.
        ("x" * 2_000, ("y" * 499,), SHORT),
        ("x" * 2_000, ("y" * 500,), LONG),
        ("x" * 100, ("y" * LIMIT,), LONG),
        # Every findings file counts.
        ("x" * 1_000, ("y" * 1_000, "z" * 499), SHORT),
        ("x" * 1_000, ("y" * 1_000, "z" * 500), LONG),
        # Characters, not bytes.
        ("\u00a7" * (LIMIT - 1), (), SHORT),
        # A file that is not there counts as empty; the others still count.
        (None, (), SHORT),
        (None, ("y" * LIMIT,), LONG),
        ("x" * LIMIT, (None,), LONG),
        ("x" * 2_000, (None, "y" * 500), LONG),
    ],
)
def test_source_and_findings_decide(tmp_path, source, findings, limits):
    workspace = _workspace(tmp_path, source, *findings)
    assert evals._codex_prompt_timeouts(workspace) == limits


def test_the_policy_names_the_threshold():
    policy = evals._codex_timeout_policy()
    assert policy["long_source_char_threshold"] == LIMIT


def test_limits_of_the_environment_still_win(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_ENCODE_CODEX_LONG_TIMEOUT_SECONDS", "700")
    monkeypatch.setenv("AXIOM_ENCODE_CODEX_LONG_IDLE_TIMEOUT_SECONDS", "650")
    workspace = _workspace(tmp_path, "x" * LIMIT)
    assert evals._codex_prompt_timeouts(workspace) == (700, 650)


def test_the_local_runner_leaves_room_for_two_silent_calls():
    """A runner that stops the attempt first takes the second call away."""
    path = Path(__file__).parents[1] / "scripts/local_encode_runner/runner.py"
    defaults = next(
        ast.literal_eval(value)
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "DEFAULTS"
        for key, value in zip(node.value.keys, node.value.values, strict=True)
        if key.value == "timeout_min"
    )
    kit = next(
        field.default
        for field in dataclasses.fields(KitConfig)
        if field.name == "timeout_min"
    )
    two_calls = evals._EMPTY_ARTIFACT_MAX_ATTEMPTS * LONG[1]
    assert defaults == kit
    assert kit * 60 >= two_calls + 600
