import contextlib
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
from axiom_encode.yaml_serialization import safe_dump_yaml
from tests import test_encode_review_finding_apply as apply_case

run_encode_apply = apply_case.run_encode_apply

MODULE = Path("us/statutes/1/1.yaml")
ALIAS = b"a: &v [1]\nb: *v\n"
SPELL_OUT = "Write the whole value out at each place instead of using an alias."
WRITE_KEYS_OUT = (
    "Write each key of the merged mapping out in the mapping itself and "
    "remove the `<<` line."
)
TELL_APART = (
    "Keep one of the two keys, or rename one so that every YAML reader tells "
    "them apart."
)


@pytest.fixture
def other_checks(monkeypatch):
    """One stand-in for every check but the digest check; it has one finding."""

    calls = []

    def evaluate(**kwargs):
        calls.append(kwargs)
        return evals.EvalArtifactMetrics(
            compile_pass=True,
            compile_issues=[],
            ci_pass=False,
            ci_issues=["other finding"],
            embedded_source_present=False,
            grounded_numeric_count=0,
            ungrounded_numeric_count=0,
            grounding=[],
        )

    monkeypatch.setattr(evals, "_evaluate_artifact_in_scope", evaluate)
    monkeypatch.setattr(
        evals, "_authoritative_corpus_scope", lambda _: contextlib.nullcontext()
    )
    return calls


def write_pair(tmp_path, rulespec, companion):
    path = tmp_path / "out" / "statutes/1/1.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(rulespec)
    path.with_suffix(".test.yaml").write_bytes(companion)
    return path


def evaluate_generated(path, jurisdiction="us"):
    return evals._evaluate_generated_artifact_with_repairs(
        path,
        Path("/checkout/rulespec-us", jurisdiction),
        Path("/engine"),
        "example",
        object(),
        allow_artifact_repairs=False,
    )


@pytest.mark.parametrize(
    "raw,cause,column,fix",
    [
        (b"a: &v {}\nb: *v", "YAML alias", 4, SPELL_OUT),
        (b"a: 1\n<<: {}", "YAML merge key", 1, WRITE_KEYS_OUT),
        (b"a: 1\na: 2", "repeated YAML key", 1, TELL_APART),
        (b"0x10: 1\n16: 2", "repeated YAML key", 1, TELL_APART),
        (b"&k a: 1\n*k: 2", "repeated YAML key", 1, TELL_APART),
        (b"a: 1\n? [x]\n: 2", "unreadable YAML key", 3, "Use a plain text key."),
        (b"a: 1\n!!int bad: 2", "unreadable YAML key", 1, "Use a plain text key."),
    ],
)
def test_generated_pair_refused(tmp_path, other_checks, raw, cause, column, fix):
    metrics = evaluate_generated(write_pair(tmp_path, raw, raw))

    assert metrics.compile_pass and not metrics.ci_pass
    assert other_checks[0]["skip_reviewers"] is True
    *issues, other = metrics.ci_issues
    assert other == "other finding"
    assert cli._review_preflight_issues(metrics.ci_issues) == tuple(issues)
    attempt = cli._FailedEncodeAttempt(
        result=SimpleNamespace(metrics=metrics),
        error=evals._eval_artifact_validation_error(metrics),
        validation_issues=cli._finite_validation_retry_issue_snapshot(
            metrics.ci_issues
        ),
    )
    assert cli._encode_validation_retry_feedback([attempt])[1:] == (*issues, other)
    names = ("us/statutes/1/1.yaml", "us/statutes/1/1.test.yaml")
    for issue, name in zip(issues, names, strict=True):
        assert issue.check == CHECK_REVIEW_CONTENT.id
        assert issue.subject.module == name
        assert issue.subject.line == 2
        assert issue.startswith(
            f"[review-content] {name} line 2, column {column}: {cause}"
        )
        assert issue.endswith(f". {fix}")
        assert ("the same key as line 1, column " in issue) == (fix == TELL_APART)


def test_syntax_errors_stay_with_the_other_checks(tmp_path, other_checks):
    for raw in (b"excerpt: Example: x\n", b"a: [1", b"a:\n\tb: 1", b"a: \xff"):
        metrics = evaluate_generated(write_pair(tmp_path, raw, raw))
        assert metrics.ci_issues == ["other finding"]
        assert other_checks.pop()["skip_reviewers"] is False


def test_each_cause_and_place_is_named(tmp_path, other_checks):
    module = b"a: &v [1]\nb: [*v, *v]\nc: &w {x: 1}\nd: {<<: *w, y: 2, y: 3}\n"
    companion = b"- &v [1]\n" + b"- *v\n" * 25
    metrics = evaluate_generated(write_pair(tmp_path, module, companion))

    alias, merge, repeated, in_test, other = metrics.ci_issues
    path = "[review-content] us/statutes/1/1.yaml"
    assert alias == (
        f"{path} line 2, column 5: YAML alias; also at line 2, column 9; "
        f"line 4, column 9. {SPELL_OUT}"
    )
    assert merge == f"{path} line 4, column 5: YAML merge key. {WRITE_KEYS_OUT}"
    assert repeated == (
        f"{path} line 4, column 19: repeated YAML key "
        f"(the same key as line 4, column 13). {TELL_APART}"
    )
    assert in_test.count("line ") == 20
    assert in_test.endswith(f"; line 21, column 3; and 5 more. {SPELL_OUT}")
    assert other == "other finding"
    assert len({issue.fingerprint for issue in metrics.ci_issues[:-1]}) == 4


def test_one_path_in_two_jurisdictions_has_two_identities(tmp_path, other_checks):
    path = write_pair(tmp_path, ALIAS, b"[]\n")
    first, second = (
        evaluate_generated(path, jurisdiction).ci_issues[0]
        for jurisdiction in ("us-co", "us-ky")
    )
    assert first.subject.module == "us-co/statutes/1/1.yaml"
    assert first.fingerprint != second.fingerprint


@pytest.mark.parametrize("raw", [ALIAS, b"a: [1", b"excerpt: Example: x\n"])
def test_a_refused_row_passes_its_recheck(tmp_path, monkeypatch, other_checks, raw):
    path = write_pair(tmp_path, raw, b"[]\n")
    metrics = evaluate_generated(path)
    row = SimpleNamespace(
        output_file=str(path),
        metrics=metrics,
        success=False,
        error=evals._eval_artifact_validation_error(metrics),
        runner="runner",
        context_manifest_file=str(tmp_path / "context.json"),
        context_manifest_sha256="",
    )
    case = evals.EvalSuiteCase(
        kind="source",
        name="case",
        mode="cold",
        corpus_citation_path="us/statute/1/1",
    )
    unit = SimpleNamespace(body="example", amendment_documents=())
    for name, value in (
        ("resolve_corpus_source_unit", unit),
        ("_source_metadata_with_attestation", {}),
        ("_source_metadata_citation_path", "us/statute/1/1"),
        ("_amendment_documents_visible_in_context_manifest", ()),
    ):
        monkeypatch.setattr(evals, name, lambda *_, value=value, **__: value)

    def recheck():
        evals._revalidate_persisted_eval_suite_case_results(
            case,
            [row],
            policy_repo_root=Path("/checkout/rulespec-us/us"),
            axiom_rules_path=Path("/engine"),
            corpus_release=object(),
            policyengine_runtime=None,
            rulespec_dependency_roots=(),
        )

    recheck()
    row.success = True
    with pytest.raises(ValueError, match="do not match fresh validation"):
        recheck()


def test_a_file_without_a_digest_never_outranks_a_compiled_try():
    def attempt(issues):
        return cli._FailedEncodeAttempt(
            result=SimpleNamespace(),
            error="Generated RuleSpec failed CI validation",
            validation_issues=tuple(issues),
            validation_issue_count=len(issues),
            full_validation_issues=tuple(issues),
        )

    compiled = attempt(["first finding", "second finding"])
    broken = attempt(review_content_issues(MODULE, ALIAS, None))
    assert len(broken.validation_issues) == 1
    assert cli._best_validation_retry_attempt([compiled, broken]) is compiled


def test_apply_refuses_an_alias_before_the_overlay(
    run_encode_apply, monkeypatch, other_checks
):
    def generated(**fields):
        metrics = evaluate_generated(Path(fields["output_file"]))
        error = evals._eval_artifact_validation_error(metrics)
        fields.update(metrics=metrics, success=False, error=error)
        return evals.EvalResult(**fields)

    monkeypatch.setattr(apply_case, "EvalResult", generated)
    overlays = []
    rulespec = apply_case.BASE_RULESPEC + ALIAS.decode()
    result = run_encode_apply(
        rulespec,
        apply_case.BASE_CASES,
        finding=False,
        retry=True,
        validate=lambda *_, **__: overlays.append(1) or (True, [], {}),
    )

    assert result.exit_code == 1
    assert overlays == []
    result.apply.assert_not_called()
    outcome = result.run.outcome
    assert outcome["status"] == "apply_blocked_validation"
    assert outcome["apply_error"].startswith(
        "[review-content] us/statutes/26/1/j/2.yaml line "
    )
    # The next try gets the other finding too, after the digest finding.
    (digest,) = review_content_issues(
        Path("us", apply_case.RELATIVE_OUTPUT), rulespec.encode(), None
    )
    feedback = result.generate.call_args_list[1].kwargs["validation_retry_feedback"]
    assert feedback[-2:] == (digest, "other finding")


def test_apply_checks_the_bytes_that_it_would_sign(run_encode_apply):
    def late_repair(result, **_):
        output = Path(result.output_file)
        output.write_text(output.read_text() + ALIAS.decode())
        return True, [], {}

    result = run_encode_apply(
        apply_case.BASE_RULESPEC,
        apply_case.BASE_CASES,
        finding=False,
        validate=late_repair,
    )

    assert result.exit_code == 1
    result.apply.assert_not_called()
    outcome = result.run.outcome
    assert outcome["status"] == "apply_blocked_validation"
    assert outcome["overlay_validation_success"] is False
    assert outcome["apply_error"].startswith(
        "[review-content] us/statutes/26/1/j/2.yaml line "
    )


@pytest.mark.parametrize("excerpt", ["multiply by 0.25", "no number"])
def test_extracted_parameter_does_not_share_its_source(excerpt):
    source = {"excerpt": excerpt, "table": {"header": "h", "row": "r"}}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    rule = {"name": "made_up", "metadata": {"proof": {"atoms": [atom]}}}

    copied = cli._source_atom_for_embedded_scalar_parameter(
        rule, literal="0.25", source_version_index=0
    )

    assert copied["source"] == source
    dumped = safe_dump_yaml({"rules": [rule, copied]}, sort_keys=False)
    assert not review_content_issues(MODULE, dumped.encode(), None)


def test_harmless_twins():
    for raw in (
        b"a: &v [1]",
        b"a: [1]\nb: [1]",
        b"'<<': {}",
        b"a: 1 # *v",
        b"a: &v 1\nb: *v",
    ):
        assert not review_content_issues(Path("demo.yaml"), raw, raw)


@pytest.mark.parametrize(
    "raw,place,cause,fix",
    [
        (b"a: [", (1, 5), "expected the node content", "Correct the YAML syntax"),
        (b"&v a: 1\n&v b: 2", (2, 1), "found duplicate anchor 'v'", "Correct the"),
        (b"a\n---\nb", (2, 1), "expected a single document", "Correct the"),
        (b"a: 1\nb: \xff", (2, 4), "invalid UTF-8", "Save the file as UTF-8."),
        (b"a: \x07", (1, 4), "special characters", "Remove the character."),
        (b"[" * 1000, None, "YAML nested too deeply", "Nest the values"),
    ],
    ids=["syntax", "anchor", "document", "encoding", "character", "depth"],
)
def test_files_that_do_not_parse(raw, place, cause, fix):
    path = Path("demo.yaml")
    (issue,) = review_content_issues(path, raw, None)
    assert cause in issue.found
    assert fix in issue
    if place is not None:
        assert f"demo.yaml line {place[0]}, column {place[1]}: " in issue
    assert issue.subject.line == (place[0] if place else 1)
    assert not review_content_issues(path, raw, raw, parsed_only=True)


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
