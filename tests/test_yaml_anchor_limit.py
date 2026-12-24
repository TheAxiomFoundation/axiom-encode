"""A draft whose anchors multiply is refused before a step loads it.

The staging tests lower the limit. Without the check they then fail on a file
of 150 KB, and don't fill the memory of the test run.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import content_merge_guard
from axiom_encode import yaml_anchor_limit as limit
from axiom_encode.harness import evals
from axiom_encode.harness.evals import EvalPromptResponse, ValidationRetryCandidate
from axiom_encode.yaml_anchor_limit import OversizedDraftError, written_out_size

TOO_LARGE = limit.MAX_WRITTEN_OUT_BYTES + 1

MODULE = """format: rulespec/v1
module:
  summary: A made-up table.
rules:
  - name: standard_1
    kind: parameter
    versions:
      - effective_from: '2026-10-01'
        formula: 901
"""
CASE = "- name: first\n  period: 2026-10\n  input:\n    size: 1\n"
OUTPUT = "  output:\n    standard_1: 901\n"


def _levels(count: int, form: str = "[{}]", indent: str = "    ") -> str:
    """Lines whose anchors each hold ten aliases of the line before."""

    lines = [f"{indent}l0: &l0 [x, x, x, x, x, x, x, x, x, x]"]
    for level in range(1, count + 1):
        aliases = [f"*l{level - 1}"] * 10
        if form == "{{{}}}":
            aliases = [f"k{key}: {alias}" for key, alias in enumerate(aliases)]
        lines.append(f"{indent}l{level}: &l{level} {form.format(', '.join(aliases))}")
    return "\n".join(lines) + "\n"


SMALL_BOMB = _levels(3)
COMPANION = CASE + OUTPUT
COMPANION_BOMB = CASE + SMALL_BOMB + OUTPUT
MODULE_BOMB = MODULE.replace("rules:\n", f"  extra:\n{SMALL_BOMB}rules:\n", 1)
#: The comma step makes an alias of `*a1,234`. Before it, the file does not parse.
COMMA_BOMB = CASE + "    a: &a1234 1\n    b: *a1,234\n" + SMALL_BOMB + OUTPUT


@pytest.fixture
def low_limit(monkeypatch):
    monkeypatch.setattr(limit, "MAX_WRITTEN_OUT_BYTES", 20_000)


# --- the size -------------------------------------------------------------


def test_the_limit_is_the_largest_file_that_the_merge_guard_reads():
    assert limit.MAX_WRITTEN_OUT_BYTES == content_merge_guard.MAX_BLOB_BYTES


@pytest.mark.parametrize("form", ["[{}]", "{{{}}}", "{{<<: [{}]}}"])
@pytest.mark.parametrize("levels", [6, 9, 60])
def test_anchors_that_multiply_are_too_large(form, levels):
    text = _levels(levels, form, indent="")
    assert len(text) < 10_000
    assert written_out_size(text) == TOO_LARGE
    with pytest.raises(OversizedDraftError, match=r"^a\.yaml: .* more than 10 MiB "):
        limit.check_written_out_size(text, "a.yaml")


@pytest.mark.parametrize(
    "text",
    [
        "a: &a [*a]\n",
        "a: &a {b: {c: *a}}\n",
        f"a: &a {'y' * 200_000}\nb: [{', '.join(['*a'] * 60)}]\n",
        f"a: &a {'é' * 100_000}\nb: [{', '.join(['*a'] * 60)}]\n",
        _levels(9, indent="") + "b: " + "[" * 400 + "*l9" + "]" * 400 + "\n",
        _levels(9, indent="") + "b: c: d\n",
        _levels(9, indent="") + "l0: &l9 1\n",
    ],
    ids=["itself", "itself, deeper", "text", "bytes", "depth", "fault", "redefined"],
)
def test_other_ways_to_stand_for_too_much(text):
    assert written_out_size(text) == TOO_LARGE


def test_an_alias_counts_like_the_value_it_stands_for():
    text = "a: &a [one, {b: two}]\nc: *a\n"
    assert written_out_size(text) == written_out_size(
        text.replace("&a ", "").replace("*a", "[one, {b: two}]")
    )


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "a: 1\n",
        "text: 'R&D * 2'\n",
        "a: &a 1\nb: *other\n",
        "a: &a 1\nb: *a\n\x00",
        f"a: &a {'y' * 180_000}\nb: [*a, *a]\n",
        _levels(4, indent=""),
    ],
    ids=["none", "empty", "plain", "prose", "unknown", "NUL", "long text", "levels"],
)
def test_a_draft_within_the_limit_passes(text):
    limit.check_written_out_size(text, "a.yaml")


# --- staging --------------------------------------------------------------


def _bundle(module: str, companion: str) -> str:
    return (
        f"=== FILE: example.yaml ===\n{module}\n"
        f"=== FILE: example.test.yaml ===\n{companion}"
    )


def _stage(tmp_path, response: str, **options) -> bool:
    return evals._materialize_eval_artifact(
        response, tmp_path / "example.yaml", source_text="Example.", **options
    )


@pytest.mark.parametrize("one_amount", [False, True])
@pytest.mark.parametrize(
    "companion", [COMPANION_BOMB, COMMA_BOMB], ids=["as written", "comma step"]
)
def test_a_companion_test_in_the_answer_is_refused(
    tmp_path, monkeypatch, low_limit, one_amount, companion
):
    monkeypatch.setattr(evals, "_is_single_amount_table_slice", lambda _: one_amount)
    with pytest.raises(OversizedDraftError, match=r"^example\.test\.yaml: "):
        _stage(tmp_path, _bundle(MODULE, companion))


@pytest.mark.parametrize(
    "response",
    [
        _bundle(MODULE_BOMB, COMPANION),
        MODULE_BOMB,
        f"```yaml\n{MODULE_BOMB}```",
        # Another finding of the module must not hide the size.
        _bundle(MODULE_BOMB.replace("  extra:", "  interpretations: x\n  extra:"), ""),
    ],
    ids=["bundle", "only the module", "code fence", "interpretations"],
)
def test_a_module_in_the_answer_is_refused(tmp_path, low_limit, response):
    with pytest.raises(OversizedDraftError, match=r"^example\.yaml: "):
        _stage(tmp_path, response)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bomb", ["example.yaml", "example.test.yaml"])
def test_a_file_in_the_workspace_is_refused(tmp_path, low_limit, bomb):
    files = {"example.yaml": MODULE, "example.test.yaml": COMPANION}
    files[bomb] = MODULE_BOMB if bomb == "example.yaml" else COMPANION_BOMB
    with pytest.raises(OversizedDraftError, match=f"^{bomb}: "):
        _stage(tmp_path, "Done.", workspace_root=tmp_path, workspace_artifacts=files)


def test_a_tests_only_repair_is_refused(tmp_path, low_limit):
    with pytest.raises(OversizedDraftError, match=r"^example\.test\.yaml: "):
        _stage(
            tmp_path,
            f"=== FILE: example.test.yaml ===\n{COMPANION_BOMB}",
            repair_candidate=ValidationRetryCandidate(MODULE, COMPANION),
        )


def test_aliases_within_the_limit_are_staged_as_before(tmp_path):
    companion = (
        "- name: first\n  period: 2026-10\n  input: &facts\n    size: 1\n"
        "    names: [a, b]\n" + OUTPUT + "- name: second\n  period: 2026-10\n"
        "  input: *facts\n" + OUTPUT
    )
    module = MODULE.replace("A made-up table.", "&s A made-up table.\n  note: *s")
    assert _stage(tmp_path, _bundle(module, companion))
    staged = (tmp_path / "example.yaml").read_text()
    assert yaml.safe_load(staged) == yaml.safe_load(module)
    written = (tmp_path / "example.test.yaml").read_text()
    assert yaml.safe_load(written) == yaml.safe_load(companion)
    assert "*" not in written


# --- the end of the try ---------------------------------------------------


@pytest.mark.parametrize("empty_answers", [0, 1])
@pytest.mark.parametrize("earlier_error", [None, "exit code 1"])
def test_the_try_ends_with_the_reason_and_leaves_no_file(
    tmp_path, monkeypatch, low_limit, empty_answers, earlier_error
):
    answers = [EvalPromptResponse(text="No file.", duration_ms=1)] * empty_answers
    answers.append(
        EvalPromptResponse(
            text=_bundle(MODULE, COMPANION_BOMB), duration_ms=1, error=earlier_error
        )
    )
    calls = iter(answers)
    monkeypatch.setattr(evals, "_run_prompt_eval", lambda *_, **__: next(calls))
    out = tmp_path / "out"
    out.mkdir()

    response, wrote, retries, paths = evals._run_prompt_eval_with_empty_artifact_retry(
        evals.parse_runner_spec("codex:gpt-5.4"),
        SimpleNamespace(root=tmp_path),
        "prompt",
        out / "example.yaml",
        "Example.",
        "example.yaml",
        True,
        artifact_root=out,
    )

    assert (wrote, retries, paths) == (False, empty_answers, frozenset())
    assert next(calls, None) is None
    # The module is staged first. It goes too.
    assert not list(out.iterdir())
    assert response.error.startswith(
        "example.test.yaml: the YAML anchors of this draft stand for more than "
    )
    assert response.error.endswith(earlier_error or "inside another anchor.")
    # No reader of the text takes it for an account or time problem.
    assert "usage limit" not in response.error and "timed out" not in response.error


def test_a_module_that_a_repair_makes_readable_is_measured(
    tmp_path, monkeypatch, low_limit
):
    path = tmp_path / "example.yaml"
    proof = "    metadata:\n      proof:\n        atoms:\n          - source:\n"
    fault = "              excerpt: Example: x\n"
    path.write_text(MODULE + proof + fault + "extra:\n" + SMALL_BOMB)
    # The fault stands before the anchors, so staging lets the file through.
    limit.check_written_out_size(path.read_text(), path.name)
    issue = "example.yaml YAML parse failed: mapping values are not allowed here"
    rounds = iter([SimpleNamespace(ci_issues=[issue])])
    monkeypatch.setattr(evals, "evaluate_artifact", lambda **_: next(rounds))
    with pytest.raises(OversizedDraftError, match=r"^example\.yaml: "):
        evals._evaluate_generated_artifact_with_repairs(
            path, tmp_path, tmp_path, "Example.", object()
        )
