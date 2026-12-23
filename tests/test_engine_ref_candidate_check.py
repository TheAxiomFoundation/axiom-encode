"""A named engine commit gives the candidate checks the engine's own answers.

The module here is made up: it adds an amount that a second module computes and
an amount from the household. The second amount is only known when the engine
runs, so the check that a test case works the printed sum needs the engine's
record. With a named commit the module passes; without one it is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli, engine_binding
from axiom_encode.harness import same_case_execution as execution
from axiom_encode.harness import validator_pipeline as pipeline_module
from axiom_encode.harness.admission_cli import (
    register_admission_score_parser,
    run_admission_score,
)
from axiom_encode.toolchain import load_rulespec_local_corpus_release
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    write_test_release_object,
)

CITATION = "ca/policy/test/consumer"
MODULE = "policies/test/consumer.yaml"
BODY = "Add: reported + local_amount."
PROVIDER_BODY = "Reported amount is 5 CAD."
RELEASE = "engine-ref-test"
FORMULA_CHECK = "source-stated formula"
OTHER_COMMIT = "b" * 40


def git(root, *arguments):
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            *arguments,
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()


def module_text(citation, body, name, formula, **extra):
    """One made-up module with one yearly money rule."""
    atom = {
        "path": "versions[0].formula",
        "kind": "formula",
        "source": {"corpus_citation_path": citation, "excerpt": body},
    }
    payload = {
        "format": "rulespec/v1",
        "module": {
            "source_verification": {
                "corpus_citation_path": citation,
                "source_sha256": hashlib.sha256(body.encode()).hexdigest(),
            }
        },
        "units": [{"name": "CAD", "kind": "currency", "minor_units": 2}],
        **extra,
        "rules": [
            {
                "name": name,
                "kind": "derived",
                "entity": "Person",
                "period": "Year",
                "dtype": "Money",
                "unit": "CAD",
                "source": body,
                "versions": [
                    {
                        "effective_from": "2031-01-01",
                        "effective_to": "2031-12-31",
                        "formula": formula,
                    }
                ],
                "metadata": {"proof": {"atoms": [atom]}},
            }
        ],
    }
    return yaml.safe_dump(payload, sort_keys=False)


PROVIDER = module_text(
    "ca/policy/test/provider",
    PROVIDER_BODY,
    "reported",
    "5",
)


def consumer(formula="reported + local_amount"):
    return module_text(
        CITATION,
        BODY,
        "out",
        formula,
        imports=["ca:policies/test/provider#reported"],
        inputs=[
            {
                "name": "local_amount",
                "entity": "Person",
                "period": "Year",
                "dtype": "Money",
                "unit": "CAD",
            }
        ],
    )


def companion(expected=12):
    return yaml.safe_dump(
        [
            {
                "name": "imported_plus_local",
                "period": {
                    "period_kind": "tax_year",
                    "start": "2031-01-01",
                    "end": "2031-12-31",
                },
                "input": {"ca:policies/test/consumer#input.local_amount": 7},
                "output": {"ca:policies/test/consumer#out": expected},
            }
        ],
        sort_keys=False,
    )


@pytest.fixture
def world(tmp_path):
    """A signed test corpus, a law checkout and a candidate beside them."""
    tmp_path = tmp_path.resolve()
    corpus = tmp_path / "axiom-corpus"
    provisions = corpus / f"data/corpus/provisions/ca/policy/{RELEASE}.jsonl"
    provisions.parent.mkdir(parents=True)
    provisions.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"{RELEASE}:{citation}",
                    "citation_path": citation,
                    "body": body,
                    "jurisdiction": "ca",
                    "document_class": "policy",
                    "version": RELEASE,
                    "source_path": f"sources/ca/policy/{RELEASE}/fixture-source.txt",
                    "source_as_of": "2031-01-01",
                    "expression_date": "2031-01-01",
                }
            )
            + "\n"
            for citation, body in (
                (CITATION, BODY),
                ("ca/policy/test/provider", PROVIDER_BODY),
            )
        )
    )
    release_sha256 = write_test_release_object(
        corpus, RELEASE, [("ca", "policy", RELEASE)]
    )
    checkout = tmp_path / "rulespec-ca"
    provider = checkout / "ca/policies/test/provider.yaml"
    provider.parent.mkdir(parents=True)
    provider.write_text(PROVIDER)
    waivers = b"validate_failures: {}\n"
    (checkout / "known-validation-gaps.yaml").write_bytes(waivers)
    toolchain = checkout / ".axiom/toolchain.toml"
    toolchain.parent.mkdir()
    toolchain.write_text(
        "[toolchain]\n"
        f'axiom_corpus_release = "{RELEASE}"\n'
        f'axiom_corpus_release_content_sha256 = "{release_sha256}"\n'
        f'validation_waiver_set_sha256 = "{hashlib.sha256(waivers).hexdigest()}"\n'
    )
    git(checkout, "init", "-q")
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "law")
    candidate = tmp_path / "generated/consumer.yaml"
    candidate.parent.mkdir()
    candidate.write_text(consumer())
    candidate.with_name("consumer.test.yaml").write_text(companion())
    return SimpleNamespace(
        root=tmp_path, corpus=corpus, checkout=checkout, candidate=candidate
    )


def head(engine_root):
    return git(engine_root, "rev-parse", "HEAD")


def score(world, engine_root, ref, capsys):
    """Run ``admission-score``; return its status, its JSON and its last line."""
    parser = argparse.ArgumentParser()
    register_admission_score_parser(parser.add_subparsers())
    arguments = [
        "admission-score",
        str(world.candidate),
        "--citation",
        CITATION,
        "--backend",
        "codex",
        "--policy-repo",
        str(world.checkout / "ca"),
        "--corpus-path",
        str(world.corpus),
        "--corpus-release-public-key",
        TEST_RELEASE_PUBLIC_KEY,
        "--axiom-rules-engine-path",
        str(engine_root),
    ]
    if ref is not None:
        arguments += ["--axiom-rules-engine-ref", ref]
    status = run_admission_score(parser.parse_args(arguments))
    printed = capsys.readouterr()
    return status, json.loads(printed.out), printed.err.strip().splitlines()[-1:]


# --- The candidate check, with the real engine --------------------------------


def test_a_candidate_that_needs_the_record_passes_with_a_named_engine_only(
    world, real_engine, capsys
):
    ref = head(real_engine.root)
    status, result, said = score(world, real_engine.root, ref, capsys)
    assert status == 0, result["issues"]
    assert result["admitted"] is True and result["issues"] == []
    assert result["identity"]["engine"]["declared_ref"] == ref
    assert result["engine_record"] == {
        "engine_ref": ref,
        "cases_with_record": 1,
        "reason": None,
    }
    assert said == ["admission-score: test cases with an engine record: 1"]

    status, without, said = score(world, real_engine.root, None, capsys)
    assert status == 1
    # The finding that the record answers is the only one.
    assert len(without["issues"]) == 1, without["issues"]
    assert FORMULA_CHECK in without["issues"][0]
    # The payload without a named engine has no new key.
    assert set(result) - set(without) == {"engine_record"}
    assert set(without) <= set(result)
    assert said == [
        "admission-score: test cases with an engine record: 0 (no engine commit was "
        "named)"
    ]


@pytest.mark.parametrize(
    "formula, expected, recorded",
    [
        # Works out, but is not the printed sum.
        ("reported - local_amount", -2, 1),
        ("reported + local_amount + 1", 13, 1),
        ("local_amount + 5", 12, 0),
        # The test expects what the engine does not compute.
        ("reported + local_amount", 13, 0),
        # Does not compile.
        ("reported + missing_amount", 12, 0),
    ],
)
def test_a_wrong_candidate_is_refused_with_a_named_engine_too(
    world, real_engine, capsys, formula, expected, recorded
):
    world.candidate.write_text(consumer(formula))
    world.candidate.with_name("consumer.test.yaml").write_text(companion(expected))
    status, result, _said = score(
        world, real_engine.root, head(real_engine.root), capsys
    )
    assert status == 1 and result["admitted"] is False
    assert result["failure_kind"] == "candidate" and result["issues"]
    assert result["engine_record"]["cases_with_record"] == recorded
    assert (result["engine_record"]["reason"] is None) is (recorded == 1)


def test_a_case_without_a_record_beside_one_with_a_record_is_counted(
    world, real_engine, capsys
):
    # The second case asks for two rows; only the first has a record.
    test_file = world.candidate.with_name("consumer.test.yaml")
    cases = yaml.safe_load(test_file.read_text())
    amount = "ca:policies/test/consumer#input.local_amount"
    cases.append(
        {
            "name": "two_rows",
            "period": cases[0]["period"],
            "tables": {"Person": [{amount: 1}, {amount: 2}]},
            "input": {},
            "output": {"ca:policies/test/consumer#out": [6, 7]},
        }
    )
    test_file.write_text(yaml.safe_dump(cases, sort_keys=False))
    status, result, said = score(
        world, real_engine.root, head(real_engine.root), capsys
    )
    assert status == 0, result["issues"]
    assert result["engine_record"]["cases_with_record"] == 1
    assert result["engine_record"]["reason"].startswith("cases without one: 1; ")
    assert "engine record: 1 (cases without one: 1; " in said[0]


# --- An engine that is not the named one --------------------------------------


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """A small engine checkout; its binary is a stand-in that must never run."""
    checkout = tmp_path.resolve() / "engine"
    binary = checkout / "target/release/axiom-rules-engine"
    binary.parent.mkdir(parents=True)
    (checkout / ".gitignore").write_text("target/\n")
    git(checkout, "init", "-q")
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "engine")
    binary.write_bytes(b"stand-in")
    binary.chmod(0o755)

    def never(*_arguments, **_options):
        raise AssertionError("no engine may be built for a named commit")

    monkeypatch.setattr(engine_binding, "_build_pinned_release_binary", never)
    commit = head(checkout)
    return SimpleNamespace(root=checkout, binary=binary, commit=commit)


def receipt(engine, commit):
    engine_binding.write_engine_binding_receipt(engine.binary, commit, "release")


# (what is wrong, the refusal says)
WRONG_ENGINE = {
    "branch name": "full lowercase 40-hex commit",
    "short commit": "full lowercase 40-hex commit",
    "capital letters": "full lowercase 40-hex commit",
    "other checkout": "must match engine checkout HEAD",
    "receipt names another commit": "does not match the pin",
    "no receipt": "building is disabled",
    "changed binary": "do not match the receipt",
}


def wrong_engine(engine, wrong):
    """Arrange one wrong engine; return the ref that names it."""
    ref = {
        "branch name": "main",
        "short commit": engine.commit[:12],
        "capital letters": "A" * 40,
        "other checkout": OTHER_COMMIT,
    }.get(wrong, engine.commit)
    if wrong == "receipt names another commit":
        receipt(engine, OTHER_COMMIT)
    elif wrong == "other checkout":
        # The binary itself carries a receipt for the named commit.
        receipt(engine, ref)
    elif wrong != "no receipt":
        receipt(engine, engine.commit)
    if wrong == "changed binary":
        engine.binary.write_bytes(b"another stand-in")
    return ref


@pytest.mark.parametrize("wrong", WRONG_ENGINE)
def test_the_candidate_check_refuses_an_engine_that_is_not_the_named_one(
    world, engine, capsys, wrong
):
    ref = wrong_engine(engine, wrong)
    status, result, said = score(world, engine.root, ref, capsys)
    assert status == 2 and result["admitted"] is False
    assert result["prerequisite_categories"] == ["unresolvable-ref"]
    assert WRONG_ENGINE[wrong] in result["issues"][0]
    well_formed = WRONG_ENGINE[wrong] != "full lowercase 40-hex commit"
    assert (result["identity"]["engine"].get("declared_ref") == ref) is well_formed
    assert "engine_record" not in result and said == []


@pytest.mark.parametrize("wrong", WRONG_ENGINE)
def test_a_promotion_refuses_an_engine_that_is_not_the_named_one(
    world, engine, monkeypatch, wrong
):
    ref = wrong_engine(engine, wrong)
    monkeypatch.setattr(cli, "resolve_corpus_source_unit", None)
    with pytest.raises(engine_binding.EngineBindingError, match=WRONG_ENGINE[wrong]):
        promote(world, engine.root, ref)


# --- The check of a reviewed candidate before signing ---------------------------


def promote(world, engine_root, ref):
    """Validate the candidate as a unit of the law checkout, as a promotion does."""
    module = world.checkout / "ca" / MODULE
    test_file = module.with_name("consumer.test.yaml")
    module.write_bytes(world.candidate.read_bytes())
    test_file.write_bytes(world.candidate.with_name("consumer.test.yaml").read_bytes())
    git(world.checkout, "add", ".")
    git(world.checkout, "commit", "-qm", "candidate")
    named = {} if ref is None else {"axiom_rules_engine_ref": ref}
    return cli._validate_reviewed_candidate_unit(
        repo_path=world.checkout,
        citation=CITATION,
        rulespec_relative=module.relative_to(world.checkout),
        companion_relative=test_file.relative_to(world.checkout),
        before={
            path.relative_to(world.checkout): path.read_bytes()
            for path in (module, test_file)
        },
        local_corpus_release=load_rulespec_local_corpus_release(
            world.checkout, world.corpus
        ),
        axiom_rules_path=engine_root,
        axiom_compose_path=None,
        dependency_roots=(),
        **named,
    )


def test_a_promotion_passes_a_candidate_that_needs_the_record_with_a_named_engine_only(
    world, real_engine, monkeypatch, capsys
):
    from axiom_encode.toolchain import local_corpus_release_verification

    recorded = []

    def record(result, **options):
        # Signing provenance needs a clean official encoder checkout.
        recorded.append(options["axiom_rules_engine_ref"])
        setattr(
            result,
            cli._APPLY_VALIDATION_SNAPSHOT_ATTR,
            {"manifest_validation_execution": {"schema": "test"}},
        )

    monkeypatch.setattr(cli, "_record_successful_apply_validation", record)
    ref = head(real_engine.root)
    with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
        _attestation, executed, _source = promote(world, real_engine.root, ref)
        assert executed == {"schema": "test"} and recorded == [ref]
        assert capsys.readouterr().err.splitlines()[-1] == (
            f"ca/{MODULE}: test cases with an engine record: 1"
        )

        world.candidate.write_text(consumer() + "\n")
        with pytest.raises(RuntimeError, match=FORMULA_CHECK) as refused:
            promote(world, real_engine.root, None)
        # Without a named engine the refusal is today's; the line is printed.
        assert "engine record" not in str(refused.value)
        assert capsys.readouterr().err.splitlines()[-1] == (
            f"ca/{MODULE}: test cases with an engine record: 0 (no engine commit was "
            "named)"
        )

        # With one, the refusal says whether the cases had a record.
        world.candidate.write_text(consumer("reported - local_amount"))
        world.candidate.with_name("consumer.test.yaml").write_text(companion(-2))
        with pytest.raises(RuntimeError, match=FORMULA_CHECK) as refused:
            promote(world, real_engine.root, ref)
        assert str(refused.value).endswith("; test cases with an engine record: 1")
    assert recorded == [ref]


class _Seen(Exception):
    """Raised by a stand-in once it has seen what it was given."""


def _stop(seen):
    def stand_in(**options):
        seen.append(options["axiom_rules_engine_ref"])
        raise _Seen

    return stand_in


@pytest.mark.parametrize("ref", [None, "c" * 40])
def test_the_promotion_command_hands_the_named_engine_to_the_check(
    tmp_path, monkeypatch, ref
):
    from axiom_encode import reviewed_pr_admission
    from tests.test_multi_unit_promotion_cli import Run, candidate, single_admission

    monkeypatch.setattr(reviewed_pr_admission, "MULTI_UNIT_PROMOTION_ENABLED", True)
    repo, commit = candidate(tmp_path)
    git(repo, "rm", "-q", "us/statutes/7/2015/b.yaml", "us/statutes/7/2015/c.yaml")
    git(
        repo,
        "rm",
        "-q",
        "us/statutes/7/2015/b.test.yaml",
        "us/statutes/7/2015/c.test.yaml",
    )
    git(repo, "commit", "-qm", "one unit")
    commit = head(repo)
    run = Run(tmp_path, repo, commit, single_admission(repo, commit, "a"))
    if ref is not None:
        run.args.axiom_rules_engine_ref = ref
    seen = []
    monkeypatch.setattr(cli, "_validate_reviewed_candidate_unit", _stop(seen))
    with pytest.raises(_Seen):
        run(monkeypatch)
    assert seen == [ref]


def test_the_replacement_promotion_hands_the_named_engine_to_the_check(
    tmp_path, monkeypatch
):
    from tests.test_reviewed_replacement_promotion import Writer

    run = Writer(tmp_path, "v1-manual")
    run.args.axiom_rules_engine_ref = "c" * 40
    seen = []
    monkeypatch.setattr(cli, "_validate_reviewed_candidate_unit", _stop(seen))
    with pytest.raises(_Seen):
        run.run(monkeypatch)
    assert seen == ["c" * 40]


def test_both_commands_have_the_option(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "cmd_promote_reviewed_candidate", seen.append)
    arguments = [
        "axiom-encode",
        "promote-reviewed-candidate",
        "--repo",
        "r",
        "--rulespec-path",
        "p",
        "--citation",
        "c",
        "--reviewed-rulespec-ref",
        "x",
        "--axiom-rules-engine-path",
        "e",
        "--corpus-path",
        "k",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    cli.main()
    monkeypatch.setattr(sys, "argv", [*arguments, "--axiom-rules-engine-ref", "f"])
    cli.main()
    assert [args.axiom_rules_engine_ref for args in seen] == [None, "f"]


# --- Why there is no record -----------------------------------------------------


@pytest.fixture
def local(tmp_path):
    """A stand-in pipeline over one local module that no check reads a record for."""
    root = tmp_path.resolve() / "rulespec-ca"
    rules = root / "ca/policies/test/local.yaml"
    rules.parent.mkdir(parents=True)
    rules.write_text("format: rulespec/v1\nmodule: {}\nrules: []\n")
    test_file = rules.with_name("local.test.yaml")
    test_file.write_text("[]\n")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "law")
    binary = tmp_path / "engine"
    binary.write_bytes(b"stand-in")
    pipe = SimpleNamespace(
        require_complete_source_unit=True,
        _declared_engine_pin=lambda: SimpleNamespace(sha="a" * 40),
        policy_repo_path=root / "ca",
        rulespec_dependency_roots=(),
        _rulespec_compile_roots=lambda: [root],
        _rulespec_test_path=lambda _: test_file,
        _complete_source_unit_import_bindings=lambda _: (),
        _source_texts_for_rulespec_content=lambda _: {},
        _proof_source_texts_for_rulespec_content=lambda *_a, source_texts: {},
        _axiom_rules_binary=lambda: binary,
    )
    return SimpleNamespace(pipe=pipe, rules=rules, test_file=test_file)


def reader(monkeypatch, eligible=True):
    """Make one check claim the module, as the check of a printed floor does."""
    from axiom_encode.harness import actual_floor_evidence

    monkeypatch.setattr(
        actual_floor_evidence, "bind_same_page_floors", lambda *_a: eligible
    )


NO_READER = "no single check reads an engine record for this form of module"


@pytest.mark.parametrize(
    "case, reason",
    [
        ("checks off", "the complete-source checks are off"),
        ("no commit", "no engine commit was named"),
        ("dependency", "a dependency checkout is in use"),
        ("no tests", "the module has no test file"),
        ("no reader", NO_READER),
        ("two owners", NO_READER),
        ("owner and form", NO_READER),
        ("import without consumer", NO_READER),
        ("stale copy", "the staged copy could not be tied to its git checkout"),
        (
            "unreadable",
            "the module, its imports, its git checkout or the engine could not be "
            "read (source aliases are outside the execution snapshot contract)",
        ),
        ("not copied", "the module could not be copied for the engine run"),
        ("copied", None),
    ],
)
def test_the_reason_for_no_record_is_named(local, monkeypatch, case, reason):
    from axiom_encode.harness import (
        child_credit_execution,
        local_compile_custody,
        scoped_execution,
    )

    pipe = local.pipe
    if case == "checks off":
        pipe.require_complete_source_unit = False
    elif case == "no commit":
        pipe._declared_engine_pin = lambda: None
    elif case == "dependency":
        pipe.rulespec_dependency_roots = ("other",)
    elif case == "no tests":
        local.test_file.unlink()
    elif case in {"two owners", "owner and form"}:
        owners = [object()] * (2 if case == "two owners" else 1)
        monkeypatch.setattr(scoped_execution, "eligible_adapters", lambda *_a: owners)
        monkeypatch.setattr(
            child_credit_execution, "_capture_source_binding", lambda *_a: object()
        )
    elif case == "import without consumer":
        local.rules.write_text(
            "format: rulespec/v1\nmodule: {}\nimports: ['ca:policies/x#y']\nrules: []\n"
        )
    elif case == "unreadable":
        local.rules.write_text(
            "format: rulespec/v1\nmodule: &a {}\nimports: []\nrules: [*a]\n"
        )
    elif case != "no reader":
        reader(monkeypatch)
        if case == "stale copy":
            pipe.execution_overlay_origin = object()
        elif case == "not copied":
            monkeypatch.setattr(
                local_compile_custody, "_materialize_registered", lambda *_a: None
            )
    why = []
    with execution.compilation_snapshot(pipe, local.rules, why) as capture:
        assert (capture is None) is (reason is not None)
    assert why == ([] if reason is None else [reason])


def test_the_count_follows_what_the_checks_received(local, tmp_path):
    binary = tmp_path / "engine"
    capture = execution.ExecutionCapture(
        tmp_path,
        tmp_path,
        "ca/x.yaml",
        (),
        binary,
        execution.digest(binary.read_bytes()),
        "a" * 40,
        0.0,
        "b" * 40,
    )
    artifact = tmp_path / "compiled.json"
    artifact.write_text("{}")
    capture.compiled(artifact)
    capture.test_cases = 1
    period = {"start": "2031-01-01"}
    request = {
        "mode": "explain",
        "queries": [{"entity_id": "p", "period": period, "assessment_date": None}],
    }
    response = {
        "metadata": {
            "requested_mode": "explain",
            "actual_mode": "explain",
            "fallback_reason": None,
        },
        "results": [{**request["queries"][0], "trace": {}}],
    }
    status = execution.engine_record_status
    assert "did not compile" in status(capture, "")["reason"]
    capture.stage({"name": "one"}, request, response, binary, artifact, 1)
    assert status(capture, "") == {
        "cases_with_record": 0,
        "reason": "the recorded answers could not be tied to the module and the "
        "engine, so no check used them",
    }
    assert capture.evidence() is not None
    assert status(capture, "") == {"cases_with_record": 1, "reason": None}
    # A second case, whose answer is in another form.
    capture.test_cases = 2
    capture.stage({"name": "two"}, request, {"results": []}, binary, artifact, 2)
    assert capture.evidence() is not None
    partial = status(capture, "")
    assert partial["cases_with_record"] == 1
    assert partial["reason"].startswith("cases without one: 1; such a case asks only")
    assert execution.engine_record_sentence(partial) == (
        f"test cases with an engine record: 1 ({partial['reason']})"
    )
    # The checks get nothing once the engine has changed.
    binary.write_bytes(b"changed")
    assert capture.evidence() is None
    assert status(capture, "")["cases_with_record"] == 0


def test_the_pipeline_keeps_the_reason_without_its_temporary_path(
    tmp_path, monkeypatch
):
    pipe = object.__new__(pipeline_module.ValidatorPipeline)
    pipe.policy_repo_path = tmp_path / "rulespec-ca/ca"
    pipe._run_rulespec_ci_impl = lambda *_a, **_k: SimpleNamespace(details={})

    def no_capture(_pipe, _rules, why):
        why.append(f"cannot read {pipe.policy_repo_path}")
        return nullcontext()

    monkeypatch.setattr(pipeline_module, "compilation_snapshot", no_capture)
    details = pipe._run_rulespec_ci(tmp_path / "x.yaml").details
    assert details == {
        "engine_record": {
            "cases_with_record": 0,
            "reason": "cannot read <rulespec-validation-root>/rulespec-ca/ca",
        }
    }


def test_a_candidate_that_is_refused_before_its_tests_says_so():
    assert execution.engine_record_of({}) == {
        "cases_with_record": 0,
        "reason": "the candidate was refused before its test cases ran",
    }
