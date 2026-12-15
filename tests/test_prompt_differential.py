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


# --- the base and the head must render with their own code -----------------


def _fake_tree(root: Path, value: int) -> Path:
    package = root / "axiom_encode"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .m import VALUE\n")
    (package / "m.py").write_text(f"VALUE = {value}\n")
    return root


_PRINT_VALUE = "import axiom_encode\nprint(axiom_encode.VALUE)\n"


def test_isolated_run_uses_the_tree_it_is_given(tmp_path):
    base = _fake_tree(tmp_path / "base", 1)
    head = _fake_tree(tmp_path / "head", 2)
    assert pd._run_isolated(base, _PRINT_VALUE).strip() == "1"
    assert pd._run_isolated(head, _PRINT_VALUE).strip() == "2"


def test_isolated_run_refuses_the_installed_package(tmp_path):
    # No package under the root. Where axiom_encode is installed (an editable
    # install), the import would fall back to it and both sides would render
    # the same code: the origin check refuses. Where it is not installed, the
    # import itself fails. Either way the run must fail.
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="wrong axiom_encode|ModuleNotFoundError"):
        pd._run_isolated(tmp_path / "empty", _PRINT_VALUE)


def test_isolated_run_refuses_also_under_optimization(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="wrong axiom_encode|ModuleNotFoundError"):
        pd._run_isolated(tmp_path / "empty", _PRINT_VALUE)


def test_isolated_run_ignores_pythonpath(tmp_path, monkeypatch):
    other = _fake_tree(tmp_path / "other", 7)
    tree = _fake_tree(tmp_path / "tree", 3)
    monkeypatch.setenv("PYTHONPATH", str(other))
    assert pd._run_isolated(tree, _PRINT_VALUE).strip() == "3"


def test_isolated_run_does_not_read_stale_bytecode(tmp_path):
    import os
    import py_compile

    tree = _fake_tree(tmp_path / "tree", 1)
    module = tree / "axiom_encode" / "m.py"
    stat = module.stat()
    py_compile.compile(str(module))  # bytecode for VALUE = 1 in __pycache__
    module.write_text("VALUE = 2\n")  # same size
    os.utime(module, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # same time
    assert pd._run_isolated(tree, _PRINT_VALUE).strip() == "2"
    assert not list(tree.rglob("*.pyc")) or all(
        path.parent.name == "__pycache__" and path.stem.startswith("m.")
        for path in tree.rglob("*.pyc")
    )


# --- targets reach the branch they were added for ---------------------------


def test_every_target_renders_and_has_its_expected_text():
    rendered = pd.render_all()
    assert {name: value.get("error") for name, value in rendered.items()} == {
        target.name: None for target in pd.TARGETS
    }
    assert [
        name for name, value in rendered.items() if value["missing_expected_text"]
    ] == []


def test_expected_text_is_specific_to_its_target():
    plain = pd.render_target(next(t for t in pd.TARGETS if t.name == "us-state-manual"))
    for target in pd.TARGETS:
        for marker in target.expects:
            assert marker not in plain, (target.name, marker)


def test_request_carries_the_canonical_reference_prefix():
    target = next(t for t in pd.TARGETS if t.name == "us-cfr-snap")
    assert "us:regulations/7-cfr/273/999" in pd.render_target(target)


def test_compare_reports_a_target_that_lost_its_expected_text():
    base = {"a": _entry("1")}
    head = {"a": {**_entry("1"), "missing_expected_text": ["marker"]}}
    _changed, problems = pd.compare(base, head, set())
    assert problems == [
        "a: the prompt no longer has the text this target was added for: ['marker']"
    ]


def test_a_failed_base_render_is_not_printed_as_identical(
    monkeypatch, capsys, tmp_path
):
    def fake_extract(ref, into):
        return into / "src"

    def fake_render(src_root, out_dir):
        if src_root.parent.name == "base":
            return {"a": {"error": "TypeError: old signature"}, "b": _entry("1")}
        return {"a": _entry("1"), "b": _entry("1")}

    monkeypatch.setattr(pd, "_extract_ref", fake_extract)
    monkeypatch.setattr(pd, "_render_tree", fake_render)
    assert pd.main(["compare", "--base-ref", "x"]) == 1
    captured = capsys.readouterr()
    assert "identical  b" in captured.out
    assert "identical  a" not in captured.out
    assert "a: render error" in captured.err


def test_isolated_run_refuses_another_copy_that_is_importable(tmp_path, monkeypatch):
    # A controlled fallback: the child puts the folder of this script on its
    # path before the import. Point that slot at a folder that holds another
    # axiom_encode, and give a root that has none: the import finds the other
    # copy and the origin check must refuse it.
    other = _fake_tree(tmp_path / "other", 9)
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(pd, "__file__", str(other / "prompt_differential.py"))
    with pytest.raises(RuntimeError, match="wrong axiom_encode"):
        pd._run_isolated(tmp_path / "empty", _PRINT_VALUE)


def test_rendered_prompts_are_read_with_their_line_endings(tmp_path):
    path = tmp_path / "p.txt"
    path.write_bytes(b"a\r\nb\n")
    assert pd._read_exact(path) == "a\r\nb\n"
    assert pd._line_delta(pd._read_exact(path), "a\nb\n") == (1, 1)


def test_a_failed_render_is_not_reported_as_byte_identical():
    _changed, problems = pd.compare({"a": {"error": "boom"}}, {"a": _entry("1")}, {"a"})
    assert problems == ["a: render error: boom"]


def test_line_delta_counts_content_that_looks_like_a_diff_header():
    assert pd._line_delta("---\n", "x\n") == (1, 1)
    assert pd._line_delta("a\nb\n", "a\nb\nc\n") == (1, 0)


def test_a_final_newline_change_is_visible():
    assert pd._line_delta("a\n", "a") == (1, 1)
    diff = pd._unified_diff("t", "a\n", "a")
    assert "-a\n" in diff and "+a\n\\ No newline at end of file\n" in diff
