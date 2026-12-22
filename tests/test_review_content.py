import hashlib
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode import cli
from axiom_encode.generalist_review_record import (
    CHECK_REVIEW_CONTENT,
    review_content_issues,
    review_content_sha256,
)
from axiom_encode.harness import evals


@pytest.mark.parametrize(
    "raw,cause,column",
    [
        (b"a: &v [1]\nb: [*v, *v]", "YAML alias", 5),
        (b"a: &v {}\nb: *v", "YAML alias", 4),
        (b"a: 1\n<<: {}", "YAML merge key", 1),
        (b"a: 1\na: 2", "repeated YAML key", 1),
        (b"0x10: 1\n16: 2", "repeated YAML key", 1),
        (b"&k a: 1\n*k: 2", "repeated YAML key", 1),
        (b"a: 1\n? [x]\n: 2", "unreadable YAML key", 3),
        (b"a: 1\n!!int bad: 2", "unreadable YAML key", 1),
        (b"a: 1\nb: \xff", "invalid UTF-8", 4),
    ],
)
def test_generated_pair_refused(tmp_path, raw, cause, column):
    path = tmp_path / "demo.yaml"
    path.write_bytes(raw)
    path.with_suffix(".test.yaml").write_bytes(raw)
    metrics = evals._evaluate_generated_artifact_with_repairs(
        path, tmp_path, tmp_path, "example", object(), allow_artifact_repairs=False
    )
    assert not metrics.ci_pass
    issues = metrics.ci_issues
    assert len(issues) == 2
    assert cli._review_preflight_issues(issues) == tuple(issues)
    attempt = cli._FailedEncodeAttempt(
        result=SimpleNamespace(metrics=metrics),
        error=evals._eval_artifact_validation_error(metrics),
        validation_issues=cli._finite_validation_retry_issue_snapshot(issues),
    )
    assert cli._encode_validation_retry_feedback([attempt])[1:] == tuple(issues)
    for issue, name in zip(issues, ("demo.yaml", "demo.test.yaml")):
        assert issue.check == CHECK_REVIEW_CONTENT.id
        assert issue.subject.module == name
        assert issue.subject.line == 2
        assert f"{name} line 2, column {column}: {cause}" in issue
        assert "Spell the value out at each place" in issue


def test_parse_error_still_blocks_when_quoting_is_disabled(tmp_path, monkeypatch):
    path = tmp_path / "demo.yaml"
    path.write_bytes(b"excerpt: Example:\n")

    def evaluate(**kwargs):
        assert kwargs["skip_reviewers"]
        return SimpleNamespace(ci_pass=True, ci_issues=[])

    monkeypatch.setattr(evals, "evaluate_artifact", evaluate)
    metrics = evals._evaluate_generated_artifact_with_repairs(
        path, tmp_path, tmp_path, "example", object(), allow_artifact_repairs=False
    )
    assert not metrics.ci_pass
    assert metrics.ci_issues[0].check == CHECK_REVIEW_CONTENT.id


def test_harmless_twins():
    for raw in (
        b"a: &v [1]",
        b"a: [1]\nb: [1]",
        b"'<<': {}",
        b"a: 1 # *v",
        b"a: &v 1\nb: *v",
    ):
        assert not review_content_issues(Path("demo.yaml"), raw, raw)


def test_other_failures():
    syntax, depth = review_content_issues(
        Path("demo.yaml"), b"a: [", b"[" * 5000 + b"]" * 5000
    )
    assert syntax.found and syntax.subject.line == 1
    assert depth.found == "YAML nested too deeply"
    assert depth.subject.line == 1


def test_check_is_documented():
    docs = Path(__file__).parents[1] / "docs/validator-checks.md"
    assert f"`{CHECK_REVIEW_CONTENT.id}`" in docs.read_text(encoding="utf-8")


def test_random_documents_match_original_digests():
    rng = random.Random(207)
    results = []
    for _ in range(240):
        value = rng.choice(["1", "text", "[1, 2]", "{x: 3}", "null"])
        key = rng.choice(["a", "b", "<<", "'<<'", "0x10", "16"])
        tail = rng.choice(["*v", value, "{x: 4}"])
        raw = f"a: &v {value}\n{key}: {tail}\n16: 5\n".encode()
        for module in (True, False):
            digest = review_content_sha256(raw, rulespec=module)
            results.append(digest or "-")
            pair = (raw, None) if module else (None, raw)
            assert bool(review_content_issues(Path("demo.yaml"), *pair)) == (
                digest is None
            )
    # Ordered results from the unmodified function at 207f6e0, including None.
    assert hashlib.sha256("\n".join(results).encode()).hexdigest() == (
        "d91cebcbe92dd16a170d7ea4fe735e9d06ce1de73021bbcab6c6d17807ce16f6"
    )
