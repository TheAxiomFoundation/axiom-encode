"""Declared checks, typed validator issues, and the untyped-issue ratchet."""

from __future__ import annotations

import ast
import functools
import json
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings, strategies

from axiom_encode import checks
from axiom_encode.checks import (
    ISSUE_SCHEMA_VERSION,
    IssueSubject,
    ValidationIssue,
    check_definition_problems,
    declare_check,
    issue_record,
    issues_from_document,
    load_checks,
    map_issue_text,
    retype,
    typed_issue_document,
)
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.encoding_db import (
    Iteration,
    IterationError,
    iteration_payload,
)
from axiom_encode.harness.evals import (
    _format_validation_retry_feedback,
    summarize_validation_failures,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)
from axiom_encode.retry_feedback import bounded_validation_retry_feedback_item
from tests.environment_assertions import Names

REPO = Path(__file__).parents[1]
SRC = REPO / "src" / "axiom_encode"
WORKFLOW = REPO / ".github" / "workflows" / "targeted-signed-reencode.yml"

#: Untyped ``*issues.append(...)`` sites in ``src/axiom_encode``. Lower this
#: number when you convert sites to declared checks; never raise it. A new
#: validator issue is a ``ValidationIssue`` from a ``declare_check`` check.
#: (680 = 648 at this check's start plus 32 sites #1835, #1989 and #1969 added
#: to main before it merged; 675 after the three convention nonnegative-floor
#: findings became declared checks; 673 on main when six unwired checks with
#: six untyped sites were deleted, leaving 667.)
UNTYPED_ISSUE_APPEND_BASELINE = 666

#: ``echo ... >&2`` + ``exit 1`` refusals in the targeted re-encode workflow
#: that record no infra issue (the hardened steps after the signing supervisor
#: is provisioned, the protected encode step and the publish steps). A new
#: refusal adds ``python axiom-encode/scripts/infra_issue.py record
#: infra:<step> "<message>" || true`` between its ``echo`` and ``exit 1``.
BARE_WORKFLOW_REFUSAL_BASELINE = 42

#: Functions that build and return a ``ValidationIssue``.
TYPED_ISSUE_FACTORIES = frozenset(
    {
        "ValidationIssue",
        "_rules_engine_compile_failed_issue",
        "_rules_engine_compile_crashed_issue",
        "_out_of_scope_issue",
        "_proof_requirement_issue",
        "_source_binding_issue",
        "_nonnegative_floor_issue",
        # reviewed_replacement_pin_cascade: each wraps ValidationIssue with
        # one of the module's declared pin cascade checks.
        "_cascade_issue",
        "_pin_semantic_issue",
        "_refresh_issue",
        # reviewed_replacement_split: wraps ValidationIssue with the module's
        # declared split scope check.
        "_split_scope_issue",
        # reviewed_replacement_split_content: wraps ValidationIssue with one
        # of the module's declared split checks.
        "_split_content_issue",
        # harness/input_descriptions: wraps ValidationIssue with one of the
        # module's declared input checks.
        "_input_issue",
    }
)


def _issue_append_sites() -> tuple[int, int]:
    total = typed = 0
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append"
            ):
                continue
            target = node.func.value
            name = (
                target.id
                if isinstance(target, ast.Name)
                else target.attr
                if isinstance(target, ast.Attribute)
                else ""
            )
            if not name.endswith("issues"):
                continue
            total += 1
            argument = node.args[0] if node.args else None
            if (
                isinstance(argument, ast.Call)
                and isinstance(argument.func, ast.Name)
                and argument.func.id in TYPED_ISSUE_FACTORIES
            ):
                typed += 1
    return total, typed


#: ``issues.extend(<generator or list of bare strings>)`` and
#: ``<name>issues = [<bare string> for ...]`` sites: they add untyped messages
#: as ``append`` does, and a prefixing comprehension turns typed issues back
#: into plain strings (review round 1 of #2424, finding 10).
UNTYPED_ISSUE_COLLECTION_BASELINE = 15


def _untyped_issue_collections() -> int:
    def untyped(element: ast.expr) -> bool:
        return isinstance(element, (ast.JoinedStr, ast.Constant, ast.BinOp))

    count = 0
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "extend"
            ):
                target = node.func.value
                name = (
                    target.id
                    if isinstance(target, ast.Name)
                    else target.attr
                    if isinstance(target, ast.Attribute)
                    else ""
                )
                if (
                    name.endswith("issues")
                    and node.args
                    and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp))
                    and untyped(node.args[0].elt)
                ):
                    count += 1
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id.endswith("issues")
                    for target in node.targets
                )
                and isinstance(node.value, ast.ListComp)
                and untyped(node.value.elt)
            ):
                count += 1
    return count


#: ``return [<bare string>, ...]`` and ``return [<bare string> for ...]`` in a
#: function whose name ends in ``issues``: the issue loses its check id the
#: same way as an untyped ``append`` (review round 2 of #2424, finding 5).
UNTYPED_ISSUE_RETURN_BASELINE = 109
#: Modules where no untyped issue return may exist at all.
TYPED_ISSUE_RETURN_MODULES = (
    "reviewed_replacement_pin_cascade.py",
    "reviewed_replacement_receipt.py",
    "reviewed_replacement_universe.py",
    "reviewed_replacement_admission.py",
)


def _untyped_issue_return_sites() -> list[str]:
    def untyped(element: ast.expr) -> bool:
        return isinstance(element, (ast.JoinedStr, ast.Constant, ast.BinOp))

    sites = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not (
                isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
                and function.name.endswith("issues")
            ):
                continue
            for node in ast.walk(function):
                if not isinstance(node, ast.Return):
                    continue
                value = node.value
                elements = (
                    value.elts
                    if isinstance(value, ast.List)
                    else [value.elt]
                    if isinstance(value, ast.ListComp)
                    else []
                )
                if any(untyped(element) for element in elements):
                    sites.append(f"{path.name}:{function.name}:{node.lineno}")
    return sites


def test_untyped_issue_returns_do_not_grow():
    sites = _untyped_issue_return_sites()
    assert not [
        site for site in sites if site.split(":", 1)[0] in TYPED_ISSUE_RETURN_MODULES
    ], sites
    assert len(sites) <= UNTYPED_ISSUE_RETURN_BASELINE, (
        f"{len(sites)} untyped issue returns (baseline "
        f"{UNTYPED_ISSUE_RETURN_BASELINE}). Return "
        "`ValidationIssue(..., check=<declared check>)` instead of a bare string."
    )
    assert len(sites) == UNTYPED_ISSUE_RETURN_BASELINE, (
        f"Only {len(sites)} remain: lower UNTYPED_ISSUE_RETURN_BASELINE."
    )


def test_untyped_issue_collections_do_not_grow():
    count = _untyped_issue_collections()
    assert count <= UNTYPED_ISSUE_COLLECTION_BASELINE, (
        f"{count} untyped issue extend/comprehension sites (baseline "
        f"{UNTYPED_ISSUE_COLLECTION_BASELINE}). Wrap each message in "
        "`ValidationIssue(..., check=<declared check>)`, also when prefixing "
        "typed issues."
    )
    assert count == UNTYPED_ISSUE_COLLECTION_BASELINE, (
        f"Only {count} remain: lower UNTYPED_ISSUE_COLLECTION_BASELINE."
    )


def test_untyped_issue_append_sites_do_not_grow():
    total, typed = _issue_append_sites()
    untyped = total - typed
    assert untyped <= UNTYPED_ISSUE_APPEND_BASELINE, (
        f"{untyped} untyped `issues.append` sites (baseline "
        f"{UNTYPED_ISSUE_APPEND_BASELINE}). Emit new validator issues as "
        "`ValidationIssue(..., check=<declared check>)` instead of a bare string."
    )
    assert untyped == UNTYPED_ISSUE_APPEND_BASELINE, (
        f"Only {untyped} untyped sites remain: lower "
        "UNTYPED_ISSUE_APPEND_BASELINE to that number so the ratchet holds."
    )


def test_every_declared_check_explains_itself():
    registry = load_checks()
    assert len(registry) >= 29
    for check in registry.values():
        assert check_definition_problems(check) == [], check.id
        # The fix is shown to the model and to people: it must say what to do.
        assert len(check.fix) >= 40, check.id
        assert len(check.why) >= 40, check.id


def test_declaring_a_check_without_fix_or_why_fails():
    with pytest.raises(ValueError, match="`fix` is empty"):
        declare_check(
            "test:missing/fix",
            title="t",
            requires="r",
            why="w",
            fix="",
            cause="encoder_output",
            gate="ci",
            site="tests/test_checks.py:test",
        )
    with pytest.raises(ValueError, match="`why` is empty"):
        declare_check(
            "test:missing/why",
            title="t",
            requires="r",
            why=" ",
            fix="f",
            cause="encoder_output",
            gate="ci",
            site="tests/test_checks.py:test",
        )
    with pytest.raises(ValueError, match="cause"):
        declare_check(
            "test:bad/cause",
            title="t",
            requires="r",
            why="w",
            fix="f",
            cause="model",  # type: ignore[arg-type]
            gate="ci",
            site="tests/test_checks.py:test",
        )
    assert checks.get_check("test:missing/fix") is None


def test_check_sites_name_existing_code():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    for check in load_checks().values():
        path, _, function = check.site.partition(":")
        if path.startswith(".github/"):
            assert f"- name: {function}\n" in workflow, check.id
            continue
        source = (REPO / "src" / path).read_text(encoding="utf-8")
        assert re.search(rf"^\s*def {re.escape(function)}\(", source, re.M), check.id


def test_check_modules_list_every_declaring_module():
    declaring = set()
    for path in SRC.rglob("*.py"):
        if path.name == "checks.py":
            continue
        text = path.read_text(encoding="utf-8")
        if "declare_check(" in text or "def register_checks(" in text:
            relative = path.relative_to(SRC.parent).with_suffix("")
            declaring.add(".".join(relative.parts))
    assert declaring <= set(checks.CHECK_MODULES)


REGENERATE_REGISTRY = (
    "Regenerate src/axiom_encode/data/check_registry.json: "
    "uv run python -c 'from axiom_encode.checks import committed_registry_text;"
    ' print(committed_registry_text(), end="")\' '
    "> src/axiom_encode/data/check_registry.json"
)


def test_committed_registry_matches_the_code():
    committed = (SRC / checks.COMMITTED_REGISTRY_PATH).read_text(encoding="utf-8")
    assert committed == checks.committed_registry_text(), REGENERATE_REGISTRY
    document = json.loads(committed)
    # No digest line: every check PR would rewrite it, so any two would conflict.
    assert set(document) == {"schema", "checks"}
    # The digest is derived from the committed entries; it equals the code's.
    assert checks.registry_digest(document["checks"]) == checks.registry_digest()


TAMPERED_CHECK_ID = "compile:rules-engine/failed"


def test_a_tampered_committed_registry_entry_is_detected():
    committed = (SRC / checks.COMMITTED_REGISTRY_PATH).read_text(encoding="utf-8")
    document = json.loads(committed)
    entry = next(c for c in document["checks"] if c["id"] == TAMPERED_CHECK_ID)
    tampered_fix = entry["fix"] + " Or delete the rule."
    tampered = committed.replace(
        json.dumps(entry["fix"], ensure_ascii=False),
        json.dumps(tampered_fix, ensure_ascii=False),
        1,
    )
    assert tampered != committed
    assert json.loads(tampered)["checks"] != document["checks"]
    # The sync check refuses it, and so does the derived digest.
    assert tampered != checks.committed_registry_text()
    assert (
        checks.registry_digest(json.loads(tampered)["checks"])
        != checks.registry_digest()
    )
    # A dropped entry and a reordered pair are refused too.
    dropped = [c for c in document["checks"] if c["id"] != TAMPERED_CHECK_ID]
    assert checks.committed_registry_text(dropped) != checks.committed_registry_text()
    swapped = list(document["checks"])
    swapped[0], swapped[1] = swapped[1], swapped[0]
    reordered = json.dumps(
        {"checks": swapped, "schema": document["schema"]},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    assert reordered + "\n" != checks.committed_registry_text()


def _new_check_entry(check_id: str) -> dict:
    return checks.Check(
        id=check_id,
        title="Synthetic check for the merge test",
        requires="Nothing; the entry exists only in this test.",
        why="It shows that two PRs that each add a check merge cleanly.",
        fix="Nothing to fix.",
        cause="validator",
        gate="ci",
        site="tests/test_checks.py:_new_check_entry",
    ).to_dict()


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        env={
            # Keep inherited Git settings from redirecting commands away from cwd.
            "PATH": os.environ.get("PATH", os.defpath),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        },
    )


@pytest.mark.parametrize(
    "positions",
    [(0, -1), (3, 4), (10, 60)],
    ids=["start-and-end", "neighbour-gaps", "far-apart"],
)
def test_two_branches_that_each_add_a_check_merge_cleanly(tmp_path, positions):
    base = [check.to_dict() for check in load_checks().values()]
    ids = [check["id"] for check in base]
    # Ids that sort into the gaps after the chosen existing ids (the last
    # position sorts after every id).
    new_ids = [
        "zz-merge-test/added" if index == -1 else f"{ids[index]}-merge-test"
        for index in positions
    ]
    assert len(set(new_ids) | set(ids)) == len(ids) + 2
    path = tmp_path / "check_registry.json"
    assert _git(tmp_path, "init", "-q", "-b", "main").returncode == 0
    path.write_text(checks.committed_registry_text(base), encoding="utf-8")
    assert _git(tmp_path, "add", ".").returncode == 0
    assert _git(tmp_path, "commit", "-qm", "base").returncode == 0
    for branch, new_id in zip(("a", "b"), new_ids):
        assert _git(tmp_path, "checkout", "-qb", branch, "main").returncode == 0
        added = base + [_new_check_entry(new_id)]
        path.write_text(checks.committed_registry_text(added), encoding="utf-8")
        assert _git(tmp_path, "commit", "-qam", branch).returncode == 0
    assert _git(tmp_path, "checkout", "-q", "a").returncode == 0
    merged = _git(tmp_path, "merge", "-q", "--no-edit", "b")
    assert merged.returncode == 0, merged.stdout + merged.stderr
    # The merged file is exactly what the generator writes for both additions,
    # so the sync test passes on the merge without a regeneration push.
    both = base + [_new_check_entry(new_id) for new_id in new_ids]
    text = path.read_text(encoding="utf-8")
    assert text == checks.committed_registry_text(both)
    assert [c["id"] for c in json.loads(text)["checks"]] == sorted(ids + new_ids)
    assert checks.registry_digest(json.loads(text)["checks"]) == checks.registry_digest(
        sorted(both, key=lambda c: c["id"])
    )


def test_registry_document_is_versioned_and_digested():
    document = checks.registry_document(encoder_version="9.9.9")
    assert document["schema"] == "axiom-encode/check-registry/v1"
    assert document["encoder_version"] == "9.9.9"
    assert document["registry_sha256"] == checks.registry_digest()
    ids = [check["id"] for check in document["checks"]]
    assert ids == sorted(ids)
    tests_checks = [i for i in ids if i.startswith("complete-source-unit:tests/")]
    assert len(tests_checks) == 11
    for required in (
        "complete-source-unit:structure/branch-unencoded",
        "complete-source-unit:deferral/reason-imprecise",
        "complete-source-unit:numeric-recall/value-unnamed",
        "complete-source-unit:formula-output/branch-without-output",
        "complete-source-unit:source-explicit-conditions/gates-collapsed",
        "proof:source-evidence/not-found",
        "compile:rules-engine/failed",
        "infra:validate-atomic-source-inputs",
    ):
        assert required in ids


def test_checks_cli_prints_the_registry(tmp_path):
    out = tmp_path / "checks.json"
    subprocess.run(
        [sys.executable, "-m", "axiom_encode.cli", "checks", "--json", "--out", out],
        check=True,
        cwd=REPO,
    )
    document = json.loads(out.read_text(encoding="utf-8"))
    from axiom_encode import __version__

    assert document["encoder_version"] == __version__
    assert {check["id"] for check in document["checks"]} == set(load_checks())


def _issue() -> ValidationIssue:
    load_checks()
    return ValidationIssue(
        "[complete-source-unit:tests] Principal output `x` is never asserted by a "
        "companion test.",
        check="complete-source-unit:tests/output-unasserted",
        subject=IssueSubject(citation="us/statutes/7/2014/e", rule="x"),
        expected="at least one asserting companion case",
        found="no case asserts it",
    )


def test_typed_issue_is_its_message():
    issue = _issue()
    plain = str(issue)
    assert issue == plain
    assert hash(issue) == hash(plain)
    assert type(str(issue)) is str
    assert list(dict.fromkeys([issue, plain])) == [issue]
    assert json.dumps([issue]) == json.dumps([plain])
    assert issue.startswith("[complete-source-unit:tests]")


def test_typed_issue_fingerprint_is_stable_and_subject_bound():
    issue = _issue()
    same = _issue()
    assert issue.fingerprint == same.fingerprint
    assert len(issue.fingerprint) == 16
    other = ValidationIssue(
        str(issue),
        check=issue.check,
        subject=IssueSubject(citation="us/statutes/7/2014/e", rule="y"),
        expected=issue.expected,
    )
    assert other.fingerprint != issue.fingerprint
    # The found value varies between tries; the fingerprint does not.
    assert (
        ValidationIssue(
            str(issue),
            check=issue.check,
            subject=issue.subject,
            expected=issue.expected,
            found="something else",
        ).fingerprint
        == issue.fingerprint
    )


def test_typed_fields_survive_rewrites_and_pickling():
    issue = _issue()
    bounded = bounded_validation_retry_feedback_item("  " + issue + "  ")
    assert isinstance(bounded, str) and not isinstance(bounded, ValidationIssue)
    bounded = bounded_validation_retry_feedback_item(issue)
    assert isinstance(bounded, ValidationIssue)
    assert bounded.check == issue.check
    prefixed = retype(issue, f"policies/x.yaml: ci: {issue}")
    assert isinstance(prefixed, ValidationIssue)
    assert prefixed.fingerprint == issue.fingerprint
    mapped = map_issue_text(issue, lambda text: text.replace("asserts", "ASSERTS"))
    assert mapped.found == "no case ASSERTS it"
    restored = pickle.loads(pickle.dumps(issue))
    assert isinstance(restored, ValidationIssue)
    assert restored.subject == issue.subject
    assert map_issue_text("plain", str.upper) == "PLAIN"


def test_issue_record_is_a_superset_of_v1():
    record = issue_record(_issue(), gate="ci")
    v1_keys = {
        "gate",
        "kind",
        "message",
        "category",
        "locator",
        "line",
        "value",
        "clause",
    }
    assert v1_keys <= set(record)
    assert (
        record["kind"]
        == record["check"]
        == ("complete-source-unit:tests/output-unasserted")
    )
    assert record["category"] == "complete-source-unit:tests"
    assert record["locator"] == "rule:x"
    assert record["cause"] == "encoder_output"
    assert record["subject"] == {"citation": "us/statutes/7/2014/e", "rule": "x"}
    untyped = issue_record(
        "Ungrounded generated numeric literal: 7 does not appear", gate="ci"
    )
    assert untyped["check"] is None and untyped["kind"]


def test_typed_issue_document_is_bounded_and_self_describing():
    issues = [_issue()] + [f"untyped {index}" for index in range(5)]
    document = typed_issue_document([("ci", issues)], max_issues=3)
    assert document["schema"] == ISSUE_SCHEMA_VERSION
    assert document["total"] == 6 and document["typed"] == 1
    assert document["truncated"] == 3
    assert set(document["checks"]) == {"complete-source-unit:tests/output-unasserted"}
    assert document["check_registry_sha256"] == checks.registry_digest()
    assert typed_issue_document([("ci", ["only untyped"])]) is None


def test_stored_documents_retype_their_issues():
    issue = _issue()
    document = json.loads(json.dumps(typed_issue_document([(None, [issue])])))
    retyped = issues_from_document([str(issue), "other"], document)
    assert isinstance(retyped[0], ValidationIssue)
    assert retyped[0].fingerprint == issue.fingerprint
    assert not isinstance(retyped[1], ValidationIssue)
    assert issues_from_document(["x"], None) == ["x"]


def test_compile_issues_name_the_module_by_its_repo_relative_path(tmp_path):
    from axiom_encode.harness.validator_pipeline import (
        _compile_issue_module,
        _rules_engine_compile_crashed_issue,
        _rules_engine_compile_failed_issue,
    )

    def failed(root: Path, relative: str) -> ValidationIssue:
        module = _compile_issue_module(root / relative, (root, None))
        return _rules_engine_compile_failed_issue("invalid field at line 12", module)

    first = failed(tmp_path / "stage-a", "us/statutes/26/1/a.yaml")
    other = failed(tmp_path / "stage-a", "us/statutes/26/2/a.yaml")
    restaged = failed(tmp_path / "stage-b", "us/statutes/26/1/a.yaml")
    assert first.subject.module == "us/statutes/26/1/a.yaml"
    # Same basename, different modules: distinct identities.
    assert other.fingerprint != first.fingerprint
    # Same module in another staging directory: the same identity.
    assert restaged.fingerprint == first.fingerprint
    crashed = _rules_engine_compile_crashed_issue(
        RuntimeError("boom"),
        _compile_issue_module(
            tmp_path / "stage-c" / "us/statutes/26/1/a.yaml",
            (tmp_path / "elsewhere", tmp_path / "stage-c"),
        ),
    )
    assert crashed.subject.module == "us/statutes/26/1/a.yaml"


def test_compile_issue_finds_the_error_after_the_engine_warnings():
    from axiom_encode.harness.validator_pipeline import (
        _rules_engine_compile_failed_issue,
    )

    module = "us/statutes/26/1/a.yaml"
    warnings = (
        "warning[unknown_key]: RuleSpec file `a.yaml`: unknown key at line 3\n"
        "warning[relation_slot_entity_mismatch]: RuleSpec file `a.yaml`: slot 1"
    )
    error = "failed to load RuleSpec module `us:a`: invalid field at line 12"
    plain = _rules_engine_compile_failed_issue(f"{error}\nsecond line", module)
    warned = _rules_engine_compile_failed_issue(
        f"{warnings}\n{error}\nsecond line", module
    )
    assert plain.found == warned.found == error
    assert plain.subject.line == warned.subject.line == 12
    # A warning does not make another problem of the same error.
    assert warned.fingerprint == plain.fingerprint
    # The message keeps the engine's whole text.
    assert str(warned) == (
        f"Axiom rules engine compile failed: {warnings}\n{error}\nsecond line"
    )

    # With nothing but warnings, the first one is all there is to report.
    only = _rules_engine_compile_failed_issue(warnings, module)
    assert only.found == warnings.splitlines()[0]
    assert only.subject.line == 3
    assert str(only) == f"Axiom rules engine compile failed: {warnings}"
    empty = _rules_engine_compile_failed_issue("", module)
    assert empty.found == "engine returned a nonzero exit status"


def test_pipeline_compile_issues_keep_the_jurisdiction_of_a_content_root(
    tmp_path, monkeypatch
):
    """Production passes a jurisdiction content root as ``policy_repo_path``."""
    from types import SimpleNamespace

    from axiom_encode.harness import validator_pipeline as vp

    def compile_failure(self, rules_file, output_path):
        return SimpleNamespace(
            returncode=1, stdout="", stderr="invalid field at line 12"
        ), None

    monkeypatch.setattr(
        vp.ValidatorPipeline, "_compile_rulespec_to_artifact", compile_failure
    )

    def compile_issue(jurisdiction: str, staging: str) -> ValidationIssue:
        content_root = tmp_path / staging / "rulespec-us" / jurisdiction
        rules_file = content_root / "statutes/1/1.yaml"
        rules_file.parent.mkdir(parents=True)
        rules_file.write_text("format: rulespec/v1\nrules: []\n")
        pipeline = vp.ValidatorPipeline(
            policy_repo_path=content_root,
            axiom_rules_path=tmp_path / "nonexistent-engine",
            local_corpus_release=None,
            enable_oracles=False,
        )
        result = pipeline._run_rulespec_compile_check(rules_file)
        (issue,) = result.issues
        assert isinstance(issue, ValidationIssue)
        assert issue.check == "compile:rules-engine/failed"
        return issue

    federal = compile_issue("us", "run-a")
    kentucky = compile_issue("us-ky", "run-a")
    federal_again = compile_issue("us", "run-b")
    assert federal.subject.module == "us/statutes/1/1.yaml"
    assert kentucky.subject.module == "us-ky/statutes/1/1.yaml"
    assert federal.subject.line == kentucky.subject.line == 12
    # Same relative path in two jurisdictions: distinct identities.
    assert federal.fingerprint != kentucky.fingerprint
    # Same module of one jurisdiction in another run directory: one identity.
    assert federal_again.fingerprint == federal.fingerprint


def test_long_issue_keeps_its_check_through_a_bundle_round_trip(tmp_path):
    from types import SimpleNamespace

    from axiom_encode.cli import (
        _emit_final_rejected_candidate,
        _load_initial_validation_retry_feedback,
    )
    from axiom_encode.harness.validator_pipeline import (
        _rules_engine_compile_failed_issue,
    )

    issue = _rules_engine_compile_failed_issue(
        "compiler diagnosis " + "x" * 2100, "statutes/26/1.yaml"
    )
    assert len(issue) > checks.MAX_RECORDED_MESSAGE_CHARS
    output_root = tmp_path / "out"
    output_file = output_root / "codex-terra" / "statutes/26/1.yaml"
    output_file.parent.mkdir(parents=True)
    output_file.write_text("format: rulespec/v1\nrules: []\n")
    output_file.with_suffix(".test.yaml").write_text("[]\n")
    destination = tmp_path / "failed-encode"
    _emit_final_rejected_candidate(
        SimpleNamespace(runner="codex-terra", output_file=str(output_file)),
        output_root=output_root,
        destination=destination,
        citation="26 USC 1",
        validation_issues=(issue,),
        attempt_count=1,
    )
    metadata = json.loads((destination / "issues.json").read_text())
    record = metadata["typed_issues"]["issues"][0]
    assert record["message_truncated"] == len(issue) - checks.MAX_RECORDED_MESSAGE_CHARS
    assert record["message_sha256"] == checks.message_digest(str(issue))

    replayed = _load_initial_validation_retry_feedback(
        SimpleNamespace(
            repair_candidate_root=destination,
            repair_candidate_path=Path("statutes/26/1.yaml"),
            repair_candidate_rulespec_sha256=metadata["rulespec_sha256"],
            repair_candidate_tests_sha256=metadata["tests_sha256"],
            citation="26 USC 1",
        )
    )
    typed = [item for item in replayed if isinstance(item, ValidationIssue)]
    assert [item.check for item in typed] == ["compile:rules-engine/failed"]
    assert typed[0].fingerprint == issue.fingerprint
    # A different message with the same stored prefix does not match it.
    stranger = str(issue)[: checks.MAX_RECORDED_MESSAGE_CHARS] + "y" * 200
    assert not isinstance(
        issues_from_document([stranger], metadata["typed_issues"])[0],
        ValidationIssue,
    )


def test_typed_issue_document_bounds_its_whole_serialized_size():
    ci_checks = [check for check in load_checks().values() if check.gate == "ci"]
    issues = [
        ValidationIssue(
            f"[{check.category}] issue {index} " + "z" * 600,
            check=check.id,
            subject=IssueSubject(citation="us/statutes/26/1", rule=f"r{index}"),
            expected="e" * 300,
            found="f" * 300,
        )
        for index in range(200)
        for check in [ci_checks[index % len(ci_checks)]]
    ]
    document = typed_issue_document([("ci", issues)])
    size = len(json.dumps(document, ensure_ascii=False).encode("utf-8"))
    assert size <= checks.MAX_RECORDED_ISSUES_JSON_BYTES
    assert document["truncated"] == 200 - len(document["issues"]) > 0
    assert set(document["checks"]) == {r["check"] for r in document["issues"]}


def test_failure_counts_are_keyed_by_check_id():
    summary = summarize_validation_failures(
        [("ci", [_issue(), "Ungrounded generated numeric literal: 7 does not appear"])]
    )
    counts = summary["validation_failure_counts"]
    assert counts["ci:complete-source-unit:tests/output-unasserted"] == 1
    assert sum(counts.values()) == 2
    typed_failure = summary["validation_failures"][0]
    assert typed_failure["check"] == "complete-source-unit:tests/output-unasserted"
    assert summary["validation_issues"]["typed"] == 1
    assert "validation_issues" not in summarize_validation_failures(
        [("ci", ["plain issue"])]
    )


def test_retry_feedback_adds_each_failed_checks_fix():
    plain = _format_validation_retry_feedback(["plain issue"])
    assert "CHECK FIXES" not in plain
    typed = _format_validation_retry_feedback([_issue(), "plain issue"])
    assert "=== BEGIN CHECK FIXES (declared by each failed check) ===" in typed
    fix = checks.get_check("complete-source-unit:tests/output-unasserted").fix
    assert f"  Fix: {fix}" in typed
    assert (
        "  - rule:x; expected at least one asserting companion case; "
        "found no case asserts it"
    ) in typed
    # The validator messages themselves render exactly as before.
    assert json.dumps(str(_issue()), ensure_ascii=False) in typed


def test_iteration_payload_keeps_old_shape_without_typed_issues():
    bare = iteration_payload(
        Iteration(attempt=1, duration_ms=1, errors=[IterationError("validation", "m")])
    )
    assert set(bare["errors"][0]) == {
        "error_type",
        "message",
        "variable",
        "fix_applied",
    }
    document = typed_issue_document([(None, [_issue()])])
    typed = iteration_payload(
        Iteration(
            attempt=1,
            duration_ms=1,
            errors=[IterationError("validation", "m", issue_document=document)],
        )
    )
    assert typed["errors"][0]["issue_document"] == document


CITATION = "de/guidance/bzst-dakg-2025/a-19-2/document-1"


def test_complete_source_unit_emits_typed_issues():
    payload = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [{"name": "flag", "dtype": "Boolean"}],
        "rules": [
            {
                "name": "eligible",
                "kind": "derived",
                "dtype": "Judgment",
                "entity": "Child",
                "period": "Day",
                "source": CITATION + "(1)",
                "versions": [{"effective_from": "2025-01-01", "formula": "flag"}],
            }
        ],
    }
    result = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False),
        "(1) Das Kind ist berechtigt.",
        corpus_citation_path=CITATION,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="de-DE"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    typed = [issue for issue in result.issues if isinstance(issue, ValidationIssue)]
    assert typed, result.issues
    no_suite = [i for i in typed if i.check == "complete-source-unit:tests/no-suite"]
    assert no_suite
    assert str(no_suite[0]) == (
        "[complete-source-unit:tests] Complete source-unit controls require "
        "a companion test suite covering outputs, branches, boundaries, "
        "exceptions, and rounding rules."
    )
    for issue in typed:
        assert issue.definition() is not None
        assert issue.startswith(f"[{issue.definition().category}]")


def test_workflow_refusals_use_declared_infra_checks():
    text = WORKFLOW.read_text(encoding="utf-8")
    used = set(
        re.findall(
            r"(?:infra_issue\.py|axiom_encode\.infra_checks) record (infra:[a-z0-9-]+) ",
            text,
        )
    )
    assert used, "the workflow emits no infra issues"
    assert used <= set(load_checks())
    lines = text.splitlines()
    # A record call sits between the refusal's own echo and exit; the refusal
    # never depends on the helper.
    record_re = re.compile(
        r"^(\s*)(?:python axiom-encode/scripts/infra_issue\.py|/opt/axiom-verification/python/bin/python -I -m axiom_encode\.infra_checks) record infra:[a-z0-9-]+ "
        r'(".*") \|\| true$'
    )
    for index, line in enumerate(lines):
        match = record_re.match(line)
        if "axiom_encode.infra_checks record " in line:
            assert match is not None, (
                "protected reporter must use exact isolated runtime",
                index + 1,
            )
        if match is None:
            continue
        indent, message = match.groups()
        assert lines[index - 1] == f"{indent}echo {message} >&2", index + 1
        assert lines[index + 1] == f"{indent}exit 1", index + 1
    # Steps after the signing supervisor is provisioned run a trusted
    # interpreter with ``-I``; the PATH ``python`` helper stays out of them.
    supervisor = text.index("      - name: Provision protected signing supervisor\n")
    assert "infra_issue.py" not in text[supervisor:]
    # Each record names the check of the step it is in.
    step = None
    for line in lines:
        if line.startswith("      - name: "):
            step = line.removeprefix("      - name: ")
        for check_id in re.findall(
            r"(?:infra_issue\.py|axiom_encode\.infra_checks) record (infra:[a-z0-9-]+) ",
            line,
        ):
            assert load_checks()[check_id].site.endswith(f":{step}"), line
    bare = sum(
        1
        for previous, line in zip(lines, lines[1:])
        if line.strip() == "exit 1" and re.search(r"echo .* >&2$", previous)
    ) + sum(1 for line in lines if re.search(r"echo .* >&2; exit 1", line))
    assert bare <= BARE_WORKFLOW_REFUSAL_BASELINE, (
        f"{bare} bare `echo ... >&2; exit 1` refusals (baseline "
        f"{BARE_WORKFLOW_REFUSAL_BASELINE}); record each refusal with "
        "scripts/infra_issue.py record."
    )
    assert bare == BARE_WORKFLOW_REFUSAL_BASELINE, (
        "Lower BARE_WORKFLOW_REFUSAL_BASELINE to the new count."
    )


def test_infra_issue_script_emits_the_envelope(tmp_path):
    issues_file = tmp_path / "issues.jsonl"
    summary = tmp_path / "summary.md"
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GITHUB_")
    }
    env.update(
        AXIOM_INFRA_ISSUES_FILE=str(issues_file),
        GITHUB_STEP_SUMMARY=str(summary),
        GITHUB_RUN_ID="123",
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "infra_issue.py"),
            "record",
            "infra:validate-atomic-source-inputs",
            "source bundles require legacy replacements to merge first",
        ],
        capture_output=True,
        text=True,
        env=Names(env),
    )
    assert completed.returncode == 0
    assert completed.stderr == ""
    # The bracketed id leads the annotation text: a log reader takes the check
    # id from the message, as it does for validator issues.
    assert completed.stdout.startswith(
        "::error title=infra%3Avalidate-atomic-source-inputs::"
        "[infra:validate-atomic-source-inputs] "
    )
    assert "%0AFix: " in completed.stdout
    record = json.loads(issues_file.read_text(encoding="utf-8"))
    assert record["schema"] == ISSUE_SCHEMA_VERSION
    assert record["check"] == "infra:validate-atomic-source-inputs"
    assert record["cause"] == "infra"
    assert record["run"] == {"run_id": "123"}
    assert record["fix"] == checks.get_check("infra:validate-atomic-source-inputs").fix
    assert "Fix:" in summary.read_text(encoding="utf-8")


#: Steps of the ``attempt_budget`` and ``encode`` jobs with no step check. The
#: signature slots report typed encoder issues of their own; the others cannot
#: refuse a run or only run after it failed. The encode step now has a registered
#: producer-guidance routing check and is included in the coverage assertion.
#: The retired apply step only writes fixed pins. Installation and verification
#: can refuse the run in the checked provisioning step. The first two tries to
#: install uv may fail and the waits only sleep: "Install uv", the third try,
#: has the step check.
STEP_CHECK_EXEMPT_STEPS = frozenset(
    {
        "Pin retired apply trust for the planned signing key change",
        "Install uv, first try",
        "Wait for the uv download host",
        "Install uv, second try",
        "Wait longer for the uv download host",
        "Complete signed encode checkpoints",
        "Record model-free signing transaction",
        "Record completed model-capable generation",
        "Summarize model spend",
        "Package failed re-encode diagnostics",
        "Upload failed re-encode diagnostics",
    }
)
_SIGNATURE_SLOT_STEP = re.compile(r"(Prepare apply|Apply prepared) signature [0-9]+")


@settings(deadline=None)
@given(strategies.sampled_from(("commit", "sha256", "roots")))
def test_only_the_retired_apply_pin_writer_is_exempt(pin):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["encode"]["steps"]
    (writer,) = (s for s in steps if f"'retired_apply_{pin}=" in s.get("run", ""))
    (reader,) = (s for s in steps if f"RETIRED_APPLY_{pin.upper()}" in s.get("env", {}))
    assert writer["name"] in STEP_CHECK_EXEMPT_STEPS
    assert reader["name"] not in STEP_CHECK_EXEMPT_STEPS


def test_every_pre_model_and_publish_step_has_a_step_check():
    import yaml

    from axiom_encode import infra_checks

    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = [
        step["name"]
        for job in ("attempt_budget", "encode")
        for step in workflow["jobs"][job]["steps"]
    ]
    prefix = f"{infra_checks._WORKFLOW}:"
    definitions = (
        *infra_checks.INFRA_CHECK_DEFINITIONS,
        *infra_checks.STEP_CHECK_DEFINITIONS,
    )
    sites = [definition["site"].removeprefix(prefix) for definition in definitions]
    # One check per step: the step name alone selects the check.
    assert len(sites) == len(set(sites))
    assert all(definition["site"].startswith(prefix) for definition in definitions)
    in_scope = {
        step
        for step in steps
        if step not in STEP_CHECK_EXEMPT_STEPS
        and not _SIGNATURE_SLOT_STEP.fullmatch(step)
    }
    assert in_scope - set(sites) == set(), (
        "Declare a step check in axiom_encode.infra_checks._STEP_CHECKS for each "
        "new step, or add the step to STEP_CHECK_EXEMPT_STEPS with a reason."
    )
    assert set(sites) - in_scope == set(), "a step check names a step that is gone"
    assert STEP_CHECK_EXEMPT_STEPS <= set(steps)
    for definition in infra_checks.STEP_CHECK_DEFINITIONS:
        step = definition["site"].removeprefix(prefix)
        assert definition["id"] == infra_checks.step_check_id(step)
        assert load_checks()[definition["id"]].site == definition["site"]
    # The published registry carries the same map, so a reader needs no code.
    registry = json.loads(
        (SRC / checks.COMMITTED_REGISTRY_PATH).read_text(encoding="utf-8")
    )
    published = {
        check["site"].removeprefix(prefix): check["id"]
        for check in registry["checks"]
        if check["id"].startswith("infra:")
    }
    assert published == {
        definition["site"].removeprefix(prefix): definition["id"]
        for definition in definitions
    }


def test_infra_issue_script_rejects_unknown_usage():
    completed = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "infra_issue.py"), "record", "nope"],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2


def test_computations_under_one_owner_have_distinct_stable_fingerprints():
    from tests.test_source_completeness_bare_markers import CITATION, _source_rule

    first = "The payment is calculated as income divided by 2."
    second = "The bonus is calculated as wages divided by 4."
    source = "a\n" + first + " " + second + "\nb\nThe fee is charged.\n"
    principals = {
        "payment": _source_rule(
            "payment", "income / divisor", first, f"{CITATION}(a)", dtype="Money"
        ),
        "bonus": _source_rule(
            "bonus", "wages / wage_divisor", second, f"{CITATION}(a)", dtype="Money"
        ),
    }

    def formula_issues(*repaired: str) -> dict[str, ValidationIssue]:
        payload = {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": CITATION}},
            "inputs": [
                {"name": "income", "dtype": "Money"},
                {"name": "wages", "dtype": "Money"},
            ],
            "rules": [principals[name] for name in repaired],
        }
        for name, number, proof in (
            ("divisor", 2, "income divided by 2"),
            ("wage_divisor", 4, "wages divided by 4"),
        ):
            rule = _source_rule(
                name, str(number), proof, f"{CITATION}(a)", dtype="Money"
            )
            rule["kind"] = "parameter"
            payload["rules"].append(rule)
        result = sc.analyze_complete_source_unit(
            yaml.safe_dump(payload),
            source,
            corpus_citation_path=CITATION,
            test_cases=[],
            extract_numeric_occurrences=(
                extract_typed_numeric_inventory_occurrences_from_text
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
        )
        found: dict[str, ValidationIssue] = {}
        for issue in result.issues:
            if (
                isinstance(issue, ValidationIssue)
                and issue.check
                == "complete-source-unit:formula-output/branch-without-output"
            ):
                name = "payment" if "income" in issue.evidence else "bonus"
                assert name not in found
                found[name] = issue
        return found

    both = formula_issues()
    assert set(both) == {"payment", "bonus"}
    payment, bonus = both["payment"], both["bonus"]
    # One structural owner: the same branch and clause, distinct source spans.
    assert payment.subject.branch == bonus.subject.branch == "a"
    assert payment.subject.clause == bonus.subject.clause
    assert payment.subject.span != bonus.subject.span
    start, end = map(int, payment.subject.span.split(":"))
    assert first in source[start:end]
    start, end = map(int, bonus.subject.span.split(":"))
    assert second in source[start:end]
    assert payment.fingerprint != bonus.fingerprint
    # The retry feedback keeps one fix row per computation.
    rows = [
        line
        for line in checks.issue_fix_feedback([payment, bonus])
        if line.startswith("  - ")
    ]
    assert len(rows) == 2
    # Repairing either computation leaves the other's identity unchanged.
    assert set(formula_issues("payment")) == {"bonus"}
    assert formula_issues("payment")["bonus"].fingerprint == bonus.fingerprint
    assert set(formula_issues("bonus")) == {"payment"}
    assert formula_issues("bonus")["payment"].fingerprint == payment.fingerprint


def test_boundary_fingerprint_survives_repair_of_another_boundary(tmp_path):
    from axiom_encode.harness import validator_pipeline as vp
    from tests.test_source_completeness_bare_markers import CITATION, _source_rule

    first = "The payment is at most 50 dollars, calculated as income divided by 2."
    second = "The bonus is at most 70 dollars, calculated as wages divided by 4."
    source = "a\n" + first + "\nb\n" + second + "\n"
    payload = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            {"name": "income", "dtype": "Money"},
            {"name": "wages", "dtype": "Money"},
        ],
        "rules": [
            _source_rule(
                "payment",
                "if income <= income_limit: income / divisor else: 0",
                first,
                f"{CITATION}(a)",
                dtype="Money",
            ),
            _source_rule(
                "bonus",
                "if wages <= wage_limit: wages / wage_divisor else: 0",
                second,
                f"{CITATION}(b)",
                dtype="Money",
            ),
        ],
    }
    for name, number, proof, branch in (
        ("income_limit", 50, "at most 50 dollars", "a"),
        ("divisor", 2, "income divided by 2", "a"),
        ("wage_limit", 70, "at most 70 dollars", "b"),
        ("wage_divisor", 4, "wages divided by 4", "b"),
    ):
        rule = _source_rule(
            name, str(number), proof, f"{CITATION}({branch})", dtype="Money"
        )
        rule["kind"] = "parameter"
        payload["rules"].append(rule)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=tmp_path / "nonexistent-rulespec",
        axiom_rules_path=tmp_path / "nonexistent-engine",
        local_corpus_release=None,
        enable_oracles=False,
        require_complete_source_unit=True,
    )

    def boundary_issue(pairs):
        cases = [
            {
                "period": "2026-07-01",
                "input": {"income": income, "wages": wages},
                "output": {
                    "payment": income / 2 if income <= 50 else 0,
                    "bonus": wages / 4 if wages <= 70 else 0,
                },
            }
            for income, wages in pairs
        ]
        issues = pipeline._complete_source_unit_issues(
            yaml.safe_dump(payload),
            validation_source_texts={CITATION: source},
            proof_source_texts={CITATION: source},
            test_cases=cases,
        )
        (issue,) = [
            issue
            for issue in issues
            if isinstance(issue, ValidationIssue)
            and issue.check == "complete-source-unit:tests/boundary-unexercised"
        ]
        return issue

    both_missing = boundary_issue([(0, 0), (10, 0), (99, 0)])
    second_repaired = boundary_issue([(0, 69), (10, 70), (99, 71), (5, 0)])
    assert "=70" in both_missing.found and "=70" not in second_repaired.found
    # Branch (a)'s boundary is still unresolved: the same identity.
    assert second_repaired.subject == both_missing.subject
    assert second_repaired.fingerprint == both_missing.fingerprint


@pytest.mark.parametrize(
    "replacement",
    [
        "python -I -m axiom_encode.infra_checks",
        "/opt/axiom-verification/python/bin/python -m axiom_encode.infra_checks",
    ],
)
def test_protected_workflow_reporter_rejects_untrusted_invocation(
    tmp_path, monkeypatch, replacement
):
    original = (
        "/opt/axiom-verification/python/bin/python -I -m axiom_encode.infra_checks"
    )
    text = WORKFLOW.read_text()
    assert original in text
    mutant = tmp_path / "workflow.yml"
    mutant.write_text(text.replace(original, replacement, 1))
    monkeypatch.setattr(__import__(__name__, fromlist=["WORKFLOW"]), "WORKFLOW", mutant)
    with pytest.raises(
        AssertionError, match="protected reporter must use exact isolated runtime"
    ):
        test_workflow_refusals_use_declared_infra_checks()
