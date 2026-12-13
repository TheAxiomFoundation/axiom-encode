import importlib.util
import json
from pathlib import Path

import pytest
import yaml


def _load_selector():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "select_encodebench_suite", root / "scripts" / "select_encodebench_suite.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "suite_name",
    [
        "Synthetic # A",
        "Synthetic: US",
        "true",
        "123",
        "Synthetic\ncontinued",
        "Synthetic\r\ncontinued",
        "Synthetic\u0085continued",
        "Synthetic\n" + "continued " * 12,
        "Ordinary suite",
        'Synthetic "US" \\ A',
        "Synthetic \U0001f30e",
    ],
)
def test_selector_preserves_suite_name(tmp_path, monkeypatch, suite_name):
    selector = _load_selector()
    citation = "us/statute/99/1"
    monkeypatch.setattr(
        selector, "load_corpus_texts", lambda *_: {citation: "Synthetic source text."}
    )
    inventory = tmp_path / "inventory.json"
    risk = tmp_path / "risk.json"
    truth = tmp_path / "truth.json"
    manifest = tmp_path / "suite.yaml"
    holdout = tmp_path / "holdout.txt"
    inventory.write_text(json.dumps([{"citation": citation, "status": "untried"}]))
    risk.write_text(json.dumps({citation: 0}))
    truth.write_text("[]")

    result = selector.main(
        [
            "--inventory",
            str(inventory),
            "--corpus-provisions",
            str(tmp_path),
            "--risk-index",
            str(risk),
            "--truth-candidates",
            str(truth),
            "--seed",
            "7",
            "--sample-size",
            "1",
            "--truth-size",
            "0",
            "--suite-name",
            suite_name,
            "--manifest-out",
            str(manifest),
            "--holdout-out",
            str(holdout),
        ]
    )

    assert result == 0
    suite = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    assert isinstance(suite["name"], str)
    assert suite["name"] == suite_name
    assert suite["cases"] == [
        {
            "kind": "source",
            "name": "us_statute_99_1",
            "corpus_citation_path": citation,
            "require_complete_source_unit": True,
        }
    ]
    assert holdout.read_text() == f"{citation}\n"
