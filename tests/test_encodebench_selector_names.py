"""Check the suite name and runner that the EncodeBench selector writes."""

import importlib.util
import json
from pathlib import Path

import pytest

from axiom_encode.harness.evals import load_eval_suite_manifest

CITATION = "us/statute/99/1"


def _load_selector():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "select_encodebench_suite", root / "scripts" / "select_encodebench_suite.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def select(tmp_path, monkeypatch):
    """Run the selector on one synthetic citation and return the manifest path."""
    selector = _load_selector()
    monkeypatch.setattr(
        selector, "load_corpus_texts", lambda *_: {CITATION: "Synthetic source text."}
    )
    inputs = {
        "inventory": [{"citation": CITATION, "status": "untried"}],
        "risk-index": {CITATION: 0},
        "truth-candidates": [],
    }
    argv = ["--corpus-provisions", str(tmp_path), "--seed", "7"]
    argv += ["--sample-size", "1", "--truth-size", "0"]
    for option, value in inputs.items():
        path = tmp_path / f"{option}.json"
        path.write_text(json.dumps(value))
        argv += [f"--{option}", str(path)]
    manifest = tmp_path / "suite.yaml"
    argv += ["--manifest-out", str(manifest)]
    argv += ["--holdout-out", str(tmp_path / "holdout.txt")]

    def run(*extra):
        assert selector.main([*argv, *extra]) == 0
        return manifest

    return run


def _written(manifest: Path, key: str) -> str:
    """Return the manifest line at ``key``, or the runner line below it."""
    lines = manifest.read_text(encoding="utf-8").splitlines()
    (index,) = [i for i, line in enumerate(lines) if line.startswith(f"{key}:")]
    return lines[index + (key == "runners")]


@pytest.mark.parametrize(
    "name", ["EncodeBench US v0", "Parity (2026), wave 2", 'Synthetic "US" \\ A']
)
def test_a_readable_name_is_written_as_is(select, name):
    # A suite's identity includes its manifest's hash, so these bytes must not move.
    manifest = select("--suite-name", name)

    assert _written(manifest, "name") == f"name: {name}"
    assert load_eval_suite_manifest(manifest).name == name


def test_the_defaults_are_written_as_is(select):
    manifest = select()
    suite = load_eval_suite_manifest(manifest)

    assert _written(manifest, "name") == "name: EncodeBench US v0"
    assert _written(manifest, "runners") == "  - sol=codex:gpt-6.1-sol"
    assert suite.name == "EncodeBench US v0"
    assert suite.runners == ["sol=codex:gpt-6.1-sol"]


@pytest.mark.parametrize(
    "name",
    [
        "Synthetic # A",
        "Synthetic: US",
        "true",
        "123",
        "null",
        "2026-13-45",
        '"Synthetic"',
        # PyYAML fails on each of these, not always with a YAMLError.
        "!!bool maybe",
        "!!timestamp tomorrow",
        "!!int",
        "[!!bool maybe]",
        '"\\UFFFFFFFF"',
        pytest.param("[" * 1000, id="deeply nested"),
        "Synthetic: \U0001f30e caf\u00e9 \\",
    ],
)
def test_a_name_yaml_would_misread_is_quoted(select, name):
    manifest = select("--suite-name", name)
    suite = load_eval_suite_manifest(manifest)

    assert suite.name == name
    assert [case.corpus_citation_path for case in suite.cases] == [CITATION]
    heading = manifest.read_text(encoding="utf-8").splitlines()[0]
    assert heading.startswith(f"# {name} ")


def test_a_runner_yaml_would_misread_is_quoted(select):
    runner = "x=codex:gpt:"

    assert load_eval_suite_manifest(select("--runner", runner)).runners == [runner]


@pytest.mark.parametrize("option", ["--suite-name", "--runner"])
@pytest.mark.parametrize(
    "text",
    [
        "",
        " x=codex:a",
        "x=codex:a ",
        "a\nb",
        "a\r\nb",
        "a\u0085b",
        "a\u2028b",
        "a\x00b",
    ],
)
def test_unusable_text_is_refused_before_writing(
    select, capsys, tmp_path, option, text
):
    with pytest.raises(SystemExit) as stop:
        select(option, text)

    assert stop.value.code == 2
    assert f"argument {option}: {text!r} must be" in capsys.readouterr().err
    assert not (tmp_path / "suite.yaml").exists()
