"""The prompt differential: targets, rendering and the compare verdict."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prompt_differential.py"
_spec = importlib.util.spec_from_file_location("prompt_differential", _SCRIPT)
pd = importlib.util.module_from_spec(_spec)
sys.modules["prompt_differential"] = pd
_spec.loader.exec_module(pd)


def _entry(sha: str) -> dict[str, object]:
    return {"sha256": sha, "chars": 1}


def test_target_names_are_unique_and_cover_the_fixed_set():
    names = [target.name for target in pd.TARGETS]
    assert len(names) == len(set(names))
    prefixes = {target.citation.split("/")[0] for target in pd.TARGETS}
    assert {"uk", "us", "us-me", "de", "tw", "il", "ca"} <= prefixes


def test_sources_are_synthetic_and_short():
    # A source here is a few invented sentences; a long text would be a
    # copied provision.
    assert all(len(target.source) < 600 for target in pd.TARGETS)


@pytest.mark.parametrize("name", ["uk-statute", "us-cfr-snap", "tw-statute"])
def test_render_is_deterministic_and_has_the_source(name):
    target = next(t for t in pd.TARGETS if t.name == name)
    first = pd.render_target(target)
    assert first == pd.render_target(target)
    assert target.source.strip() in first
    assert target.citation in first


def test_complete_source_mode_is_a_separate_target():
    by_name = {t.name: t for t in pd.TARGETS}
    complete = pd.render_target(by_name["us-cfr-snap"])
    plain = pd.render_target(by_name["us-cfr-snap-not-complete"])
    assert complete != plain


def test_compare_passes_when_nothing_changed():
    base = {"a": _entry("1"), "b": _entry("2")}
    assert pd.compare(base, dict(base), set()) == ([], [])


def test_compare_refuses_an_unexpected_change():
    changed, problems = pd.compare(
        {"a": _entry("1"), "b": _entry("2")},
        {"a": _entry("1"), "b": _entry("3")},
        set(),
    )
    assert changed == ["b"]
    assert problems == ["b: prompt changed but is not in --expect-changed"]


def test_compare_accepts_exactly_the_expected_changes():
    base = {"a": _entry("1"), "b": _entry("2")}
    head = {"a": _entry("1"), "b": _entry("3")}
    assert pd.compare(base, head, {"b"}) == (["b"], [])


def test_compare_refuses_an_expected_change_that_did_not_happen():
    base = {"a": _entry("1")}
    _changed, problems = pd.compare(base, dict(base), {"a"})
    assert problems == ["a: expected to change but is byte-identical"]


def test_compare_reports_a_render_error_and_a_one_sided_target():
    _changed, problems = pd.compare(
        {"a": {"error": "boom"}, "b": _entry("1")},
        {"a": _entry("1"), "c": _entry("1")},
        set(),
    )
    assert "a: render error: boom" in problems
    assert "b: rendered on one side only" in problems
    assert "c: rendered on one side only" in problems


def test_compare_refuses_an_unknown_expected_target():
    base = {"a": _entry("1")}
    _changed, problems = pd.compare(base, dict(base), {"zz"})
    assert problems == ["unknown target in --expect-changed: ['zz']"]


def test_bad_base_ref_exits_2(capsys):
    assert pd.main(["compare", "--base-ref", "no-such-ref-for-this-test"]) == 2
    assert "cannot resolve" in capsys.readouterr().err
