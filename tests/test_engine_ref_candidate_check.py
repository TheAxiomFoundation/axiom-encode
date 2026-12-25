"""A named engine commit binds the engine and changes no verdict.

The module here is made up. Its line 2 holds an amount that a second module
works out from an input, and its line 3 adds an amount from the household. What
line 2 holds is only known when the engine runs, so the check that a test case
works the printed sum would need the engine's record. The formula check cannot
tell the printed sum from one with something added, so the candidate check and
the promotion do not accept the record, whether the formula is right or wrong.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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
from tests.environment_assertions import hides_environment
from tests.real_engine import binding_receipt
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    write_test_release_object,
)

CITATION = "ca/policy/test/consumer"
MODULE = "policies/test/consumer.yaml"
LINE_2 = "Line 2: enter reported."
LINE_3 = "Line 3: Line 2 plus local_amount."
BODY = f"{LINE_2} {LINE_3}"
PROVIDER_CITATION = "ca/policy/test/provider"
PROVIDER_BODY = "Reported amount: enter the gross amount."
RELEASE = "engine-ref-test"
FORMULA_CHECK = "Companion tests do not demonstrate formula branch"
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


def money(name):
    return {
        "name": name,
        "entity": "Person",
        "period": "Year",
        "dtype": "Money",
        "unit": "CAD",
    }


def module_text(citation, body, rules, inputs, **extra):
    """A made-up module of yearly money rules: (name, formula, printed line)."""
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
        "inputs": [money(name) for name in inputs],
        "rules": [
            {
                **money(name),
                "kind": "derived",
                "source": line,
                "versions": [
                    {
                        "effective_from": "2031-01-01",
                        "effective_to": "2031-12-31",
                        "formula": formula,
                    }
                ],
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": citation,
                                    "excerpt": line,
                                },
                            }
                        ]
                    }
                },
            }
            for name, formula, line in rules
        ],
    }
    return yaml.safe_dump(payload, sort_keys=False)


PROVIDER = module_text(
    PROVIDER_CITATION, PROVIDER_BODY, [("reported", "gross", PROVIDER_BODY)], ["gross"]
)
SUM = "line_2 + local_amount"


def consumer(out=SUM, line_2="reported", *, imported=True):
    """The module; with ``imported`` false the household enters ``reported``."""
    rules = [("line_2", line_2, LINE_2), ("out", out, LINE_3)]
    if imported:
        return module_text(
            CITATION,
            BODY,
            rules,
            ["local_amount"],
            imports=["ca:policies/test/provider#reported"],
        )
    return module_text(CITATION, BODY, rules, ["reported", "local_amount"])


def companion(out=12, line_2=5, *, imported=True):
    amount = "provider#input.gross" if imported else "consumer#input.reported"
    return yaml.safe_dump(
        [
            {
                "name": "imported_plus_local",
                "period": {
                    "period_kind": "tax_year",
                    "start": "2031-01-01",
                    "end": "2031-12-31",
                },
                "input": {
                    f"ca:policies/test/{amount}": 5,
                    "ca:policies/test/consumer#input.local_amount": 7,
                },
                "output": {
                    "ca:policies/test/consumer#line_2": line_2,
                    "ca:policies/test/consumer#out": out,
                },
            }
        ],
        sort_keys=False,
    )


def make_world(tmp_path, bodies, name="consumer.yaml"):
    """A signed test corpus, a law checkout and a place for a candidate."""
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
            for citation, body in bodies.items()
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
    candidate = tmp_path / "generated" / name
    candidate.parent.mkdir()
    return SimpleNamespace(
        root=tmp_path, corpus=corpus, checkout=checkout, candidate=candidate
    )


@pytest.fixture
def world(tmp_path):
    """The made-up module and its test as a candidate beside the law checkout."""
    world = make_world(tmp_path, {CITATION: BODY, PROVIDER_CITATION: PROVIDER_BODY})
    world.candidate.write_text(consumer())
    world.candidate.with_name("consumer.test.yaml").write_text(companion())
    return world


def head(engine_root):
    return git(engine_root, "rev-parse", "HEAD")


def score(world, engine_root, ref, capsys, citation=CITATION):
    """Run ``admission-score``; return its status, its JSON and its last line."""
    parser = argparse.ArgumentParser()
    register_admission_score_parser(parser.add_subparsers())
    arguments = [
        "admission-score",
        str(world.candidate),
        "--citation",
        citation,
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


@pytest.fixture
def engine_commit(real_engine):
    """The commit that the real engine's receipt names."""
    return binding_receipt(real_engine)["engine_commit"]


UNUSED = "no engine record was used as evidence: "
READABLE = (
    "a check could read one for this module, but this command does not accept it "
    "yet, so a finding can stay for want of it"
)


def refused_alike(world, real_engine, engine_commit, capsys, citation=CITATION):
    """Score with and without the named engine; return the one list of issues."""
    status, named, said = score(
        world, real_engine.root, engine_commit, capsys, citation
    )
    assert named["identity"]["engine"]["declared_ref"] == engine_commit
    record = named.pop("engine_record")
    assert record["engine_ref"] == engine_commit
    assert record["used_as_evidence"] is False
    assert said == [f"admission-score: {UNUSED}{record['reason']}"]
    without_status, without, said = score(
        world, real_engine.root, None, capsys, citation
    )
    assert "engine_record" not in without and UNUSED not in "".join(said)
    for result in (named, without):
        result.pop("identity")
    assert (status, named) == (without_status, without)
    assert status == 1 and named["admitted"] is False
    return named["issues"], record["reason"]


# (the module's formulas, the outputs that the engine computes for them)
ONLY_THE_RECORD_COULD_PASS = {
    # The right module. It needs the record too, so it stays refused.
    "printed sum": ({}, {}),
    # The printed operation is there, with something that the source does not print.
    "constant added": ({"out": SUM + " + 1"}, {"out": 13}),
    "constant subtracted": ({"out": SUM + " - 1"}, {"out": 11}),
    "constant in front": ({"out": "1 + " + SUM}, {"out": 13}),
    "local operand twice": ({"out": SUM + " + local_amount"}, {"out": 19}),
    "imported operand twice": ({"out": SUM + " + line_2"}, {"out": 17}),
    "import read past line 2": ({"out": SUM + " + reported"}, {"out": 17}),
    "operand added and taken off": (
        {"out": SUM + " + line_2 - local_amount"},
        {"out": 10},
    ),
    "whole sum doubled": ({"out": f"({SUM}) * 2"}, {"out": 24}),
    "whole sum halved": ({"out": f"({SUM}) / 2"}, {"out": 6}),
    "one operand doubled": ({"out": "line_2 + local_amount * 2"}, {"out": 19}),
    "limit added": ({"out": f"max(0, {SUM})"}, {"out": 12}),
    "limit reached": ({"out": f"min(line_2, {SUM})"}, {"out": 5}),
    # The fault is one line up, in a line that prints no operation.
    "line 2 less an amount": (
        {"line_2": "reported - local_amount"},
        {"line_2": -2, "out": 5},
    ),
    "line 2 doubled": ({"line_2": "reported * 2"}, {"line_2": 10, "out": 17}),
    # Another operation than the printed one.
    "difference": ({"out": "line_2 - local_amount"}, {"out": -2}),
    "product": ({"out": "line_2 * local_amount"}, {"out": 35}),
}


@pytest.mark.parametrize("shape", ONLY_THE_RECORD_COULD_PASS)
def test_a_named_engine_passes_nothing_that_is_refused_without_one(
    world, real_engine, engine_commit, capsys, shape
):
    module, outputs = ONLY_THE_RECORD_COULD_PASS[shape]
    world.candidate.write_text(consumer(**module))
    world.candidate.with_name("consumer.test.yaml").write_text(companion(**outputs))
    issues, reason = refused_alike(world, real_engine, engine_commit, capsys)
    # The cases run and give the expected amounts; only this check refuses.
    assert issues and all(FORMULA_CHECK in issue for issue in issues), issues
    assert reason == READABLE


@pytest.mark.parametrize(
    "module, outputs",
    [
        # The test expects what the engine does not compute.
        ({}, {"out": 13}),
        ({}, {"line_2": 6}),
        # Does not run, does not compile.
        ({"out": "line_2 + missing_amount"}, {}),
        ({"out": SUM + " + unknown_function(line_2)"}, {}),
        # A zero branch that no case shows: the cases do not run.
        ({"line_2": "if reported > 0: reported else: 0"}, {}),
    ],
)
def test_a_module_that_fails_is_refused_alike_with_a_named_engine(
    world, real_engine, engine_commit, capsys, module, outputs
):
    world.candidate.write_text(consumer(**module))
    world.candidate.with_name("consumer.test.yaml").write_text(companion(**outputs))
    assert refused_alike(world, real_engine, engine_commit, capsys)[0]


@pytest.mark.parametrize("formula, amount", [(SUM, 12), (SUM + " + 0", 12)])
def test_a_module_without_an_import_is_judged_alike_with_a_named_engine(
    world, real_engine, engine_commit, capsys, formula, amount
):
    """A module that passes today passes with a named engine too."""
    world.candidate.write_text(consumer(formula, imported=False))
    world.candidate.with_name("consumer.test.yaml").write_text(
        companion(amount, imported=False)
    )
    named = score(world, real_engine.root, engine_commit, capsys)
    without = score(world, real_engine.root, None, capsys)
    assert named[0] == without[0] == 0, named[1]["issues"]
    assert named[1]["engine_record"]["reason"] == NO_READER


@pytest.mark.parametrize(
    "line_3, number, works, out",
    [
        ("Line 3: Line 2 plus 40.", 40, "line_2 + {}", 80),
        ("Line 3: Line 2 multiplied by 3.", 3, "line_2 * {}", 9),
        ("Line 3: Line 2 divided by 12.", 12, "line_2 / {}", 1),
        ("Line 3: twice line 2.", 2, "line_2 * {}", 4),
    ],
)
def test_an_imported_amount_does_not_stand_in_for_a_printed_number(
    tmp_path, real_engine, engine_commit, capsys, line_3, number, works, out
):
    """The one test case has the imported amount at the number that is printed."""
    body = f"{LINE_2} {line_3}"
    world = make_world(tmp_path, {CITATION: body, PROVIDER_CITATION: PROVIDER_BODY})
    rules = [("line_2", "reported", LINE_2), ("out", works.format("reported"), line_3)]
    imports = ["ca:policies/test/provider#reported"]
    world.candidate.write_text(module_text(CITATION, body, rules, [], imports=imports))
    cases = yaml.safe_load(companion(out, number))
    cases[0]["input"] = {"ca:policies/test/provider#input.gross": number}
    world.candidate.with_name("consumer.test.yaml").write_text(
        yaml.safe_dump(cases, sort_keys=False)
    )
    issues, reason = refused_alike(world, real_engine, engine_commit, capsys)
    assert any(FORMULA_CHECK in issue for issue in issues)
    assert reason == READABLE


def test_the_record_of_a_total_over_several_people_passes_nothing(
    tmp_path, real_engine, engine_commit, capsys
):
    """The check of such a page has a reader of its own."""
    lines = (
        "Line 1: Enter the claim for each child.",
        "Line 2: Enter the total of line 1 for all children.",
        "Line 3: Line 2 minus local amount.",
    )
    formulas = ("claim", "sum(children.line_1)", "line_2 - local_amount")
    rules = list(zip(("line_1", "line_2", "line_3"), formulas, lines, strict=True))
    body = " ".join(lines)
    module = yaml.safe_load(
        module_text(CITATION, body, rules, ["claim", "local_amount"], imports=[])
    )
    module["inputs"][0]["entity"] = module["rules"][0]["entity"] = "Child"
    source = {"corpus_citation_path": CITATION, "excerpt": lines[1]}
    module["rules"].insert(
        0,
        {
            "name": "children",
            "kind": "data_relation",
            "source": lines[1],
            "data_relation": {"arity": 2, "arguments": ["Child", "Person"]},
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "data_relation",
                            "kind": "definition",
                            "source": source,
                        }
                    ]
                }
            },
        },
    )
    here = "ca:policies/test/consumer#"
    period = yaml.safe_load(companion())[0]["period"]
    claims = [{f"{here}input.claim": 9}, {f"{here}input.claim": 10}]
    cases = [
        {
            "name": "one_child",
            "entity_id": "child-a",
            "period": period,
            "input": claims[0],
            "output": {f"{here}line_1": 9},
        },
        {
            "name": "two_children",
            "entity_id": "family",
            "period": period,
            "input": {
                f"{here}input.local_amount": 3,
                f"{here}relation.children": claims,
            },
            "output": {f"{here}line_2": 19, f"{here}line_3": 16},
        },
    ]
    world = make_world(tmp_path, {CITATION: body})
    world.candidate.write_text(yaml.safe_dump(module, sort_keys=False))
    world.candidate.with_name("consumer.test.yaml").write_text(
        yaml.safe_dump(cases, sort_keys=False)
    )
    issues, reason = refused_alike(world, real_engine, engine_commit, capsys)
    assert FORMULA_CHECK in issues[0] and reason == READABLE


def test_a_printed_form_that_needs_the_record_stays_refused(
    tmp_path, real_engine, engine_commit, capsys
):
    """The captured NL479 credits of tests/test_bound_form_real_engine.py."""
    from tests.test_bound_form_real_engine import CITATION, FIXTURE, ROOT

    form = json.loads(FIXTURE.read_text())
    world = make_world(tmp_path, {CITATION: form["source"]}, name=Path(ROOT).name)
    world.candidate.write_text(form["content"])
    world.candidate.with_suffix(".test.yaml").write_text(
        yaml.safe_dump(form["cases"], sort_keys=False)
    )
    issues, reason = refused_alike(world, real_engine, engine_commit, capsys, CITATION)
    assert sum(FORMULA_CHECK in issue for issue in issues) == 4
    assert reason == READABLE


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
    world, engine, monkeypatch, capsys, wrong
):
    ref = wrong_engine(engine, wrong)
    # The refusal comes before the validation, not from the look after it.
    monkeypatch.setattr(cli, OVERLAY_VALIDATION, None)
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


def builds_are_refused():
    """Whether some caller still holds that no engine may be built."""
    return engine_binding._build_refusals > 0


# What the candidate check and the promotion both run.
OVERLAY_VALIDATION = (
    "_validate_generated_encoding_candidate_in_policy_overlay_with_release"
)


@pytest.fixture
def losing_receipt(engine, real_engine, monkeypatch):
    """A working engine whose receipt is gone when the validation begins."""
    engine.binary.write_bytes(real_engine.binary.read_bytes())
    receipt(engine, engine.commit)
    engine.built = []

    def build(*_arguments, **_options):
        engine.built.append(engine.commit)
        raise engine_binding.EngineBindingError("a build was started")

    validate = getattr(cli, OVERLAY_VALIDATION)

    @hides_environment
    def lose_and_validate(*arguments, **options):
        engine_binding.engine_binding_receipt_path(engine.binary).unlink()
        return validate(*arguments, **options)

    monkeypatch.setattr(engine_binding, "_build_pinned_release_binary", build)
    monkeypatch.setattr(cli, OVERLAY_VALIDATION, lose_and_validate)
    monkeypatch.delenv(engine_binding._REFUSE_BUILD_ENV, raising=False)
    return engine


def test_a_receipt_lost_during_the_candidate_check_starts_no_build(
    world, losing_receipt, capsys
):
    engine = losing_receipt
    status, result, _said = score(world, engine.root, engine.commit, capsys)
    # The engine is at fault, not the candidate and not the scorer.
    assert status == 2 and result["admitted"] is False
    assert result["prerequisite_categories"] == ["unresolvable-ref"]
    assert "is not confirmed after the validation" in result["issues"][0]
    assert "building is disabled" in result["issues"][0]
    assert engine.built == []
    assert not builds_are_refused()


def test_a_receipt_lost_during_a_promotion_starts_no_build(world, losing_receipt):
    from axiom_encode.toolchain import local_corpus_release_verification

    engine = losing_receipt
    with (
        local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY),
        pytest.raises(engine_binding.EngineBindingError, match="is disabled"),
    ):
        promote(world, engine.root, engine.commit)
    assert engine.built == []


@pytest.fixture
def replaced_engine(world, engine, real_engine, monkeypatch):
    """A working engine that another process replaces once the cases have run."""
    # A module that passes, so that only the engine can be at fault.
    world.candidate.write_text(consumer(imported=False))
    world.candidate.with_name("consumer.test.yaml").write_text(
        companion(imported=False)
    )
    engine.binary.write_bytes(real_engine.binary.read_bytes())
    receipt(engine, engine.commit)
    engine.passed = []
    validate = cli._validate_overlay_files

    def validate_and_replace(*arguments, **options):
        validations = validate(*arguments, **options)
        engine.passed.append(all(item.all_passed for _path, item in validations))
        engine.binary.write_bytes(b"another engine")
        receipt(engine, engine.commit)
        return validations

    monkeypatch.setattr(cli, "_validate_overlay_files", validate_and_replace)
    return engine


def test_an_engine_replaced_during_the_candidate_check_gives_no_verdict(
    world, replaced_engine, capsys
):
    engine = replaced_engine
    status, result, _said = score(world, engine.root, engine.commit, capsys)
    assert engine.passed == [True]
    assert status == 2 and result["admitted"] is False
    assert result["prerequisite_categories"] == ["unresolvable-ref"]
    assert result["issues"] == [
        "The named engine is not confirmed after the validation: its binary is "
        "another one"
    ]


def test_an_engine_replaced_during_a_promotion_gives_no_pass(
    world, replaced_engine, monkeypatch
):
    from axiom_encode.toolchain import local_corpus_release_verification

    engine = replaced_engine
    # Signing provenance needs a clean official encoder checkout.
    monkeypatch.setattr(cli, "_apply_encoder_execution_identity", dict)
    with (
        local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY),
        pytest.raises(RuntimeError, match="Engine binding changed during overlay"),
    ):
        promote(world, engine.root, engine.commit)
    assert engine.passed == [True]


# --- The check of a reviewed candidate before signing ---------------------------


def promote(world, engine_root, ref, **options):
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
        **options,
    )


def test_a_promotion_with_a_named_engine_gives_the_verdict_without_one(
    world, real_engine, engine_commit, monkeypatch, capsys
):
    from axiom_encode.toolchain import local_corpus_release_verification

    recorded = []

    @hides_environment
    def record(result, **options):
        # Signing provenance needs a clean official encoder checkout.
        recorded.append(options["axiom_rules_engine_ref"])
        setattr(
            result,
            cli._APPLY_VALIDATION_SNAPSHOT_ATTR,
            {"manifest_validation_execution": {"schema": "test"}},
        )

    monkeypatch.setattr(cli, "_record_successful_apply_validation", record)
    test_file = world.candidate.with_name("consumer.test.yaml")

    def notes():
        said = capsys.readouterr().err.splitlines()
        return [line for line in said if UNUSED in line]

    with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
        # Right and wrong: both need the record, and neither gets it.
        for out, amount in ((SUM, 12), (SUM + " + 1", 13), (SUM + " * 2", 19)):
            world.candidate.write_text(consumer(out))
            test_file.write_text(companion(amount))
            refusals = []
            for number, ref in enumerate((engine_commit, None)):
                world.candidate.write_text(consumer(out) + "\n" * number)
                with pytest.raises(RuntimeError, match=FORMULA_CHECK) as refused:
                    promote(world, real_engine.root, ref)
                refusals.append(str(refused.value))
                line = f"ca/{MODULE}: {UNUSED}{READABLE}"
                assert notes() == ([] if ref is None else [line])
            assert refusals[0] == refusals[1]
        assert recorded == []

        # A module that passes today, as a unit of a batch: validated twice.
        world.candidate.write_text(consumer(imported=False))
        test_file.write_text(companion(imported=False))
        sibling = world.checkout / "ca/policies/test/sibling.yaml"
        sibling.write_text(PROVIDER)
        _attestation, executed, _source = promote(
            world,
            real_engine.root,
            engine_commit,
            isolate_from=(sibling.relative_to(world.checkout),),
        )
        assert executed == {"schema": "test"}
        assert set(recorded) == {engine_commit}
        assert notes() == [f"ca/{MODULE}: {UNUSED}{NO_READER}"] * 2


class _Seen(Exception):
    """Raised by a stand-in once it has seen what it was given."""


def _stop(seen):
    @hides_environment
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


@pytest.fixture
def replacement(tmp_path, engine, monkeypatch):
    """A replacement run, switched on, that stops at the check of its module."""
    from axiom_encode import reviewed_replacement_universe as universe
    from tests.test_reviewed_replacement_promotion import Writer

    receipt(engine, engine.commit)
    run = Writer(tmp_path, "v1-manual")
    run.args.axiom_rules_path = engine.root
    run.args.axiom_rules_engine_ref = engine.commit
    # The whole-tree stage comes first and has its own tests. Here only the
    # engine counts that it says it binds.
    bound = {
        "commit": engine.commit,
        "sha256": hashlib.sha256(engine.binary.read_bytes()).hexdigest(),
    }
    run.tools = SimpleNamespace(identities={"validation_engine": bound})
    run.stages = []

    def whole_tree(*_arguments, **_options):
        run.stages.append(("whole tree", builds_are_refused()))
        return {"passed": True}

    monkeypatch.delenv(engine_binding._REFUSE_BUILD_ENV, raising=False)
    monkeypatch.setattr(universe, "validate_replacement", whole_tree)
    monkeypatch.setattr(universe, "binding_field", lambda *_a, **_k: {})
    monkeypatch.setattr(cli, "_validate_reviewed_candidate_unit", _stop(run.stages))
    return run


def test_the_replacement_promotion_hands_the_named_engine_to_the_check(
    replacement, engine, monkeypatch
):
    with pytest.raises(_Seen):
        replacement.run(monkeypatch)
    assert replacement.stages == [("whole tree", True), engine.commit]
    assert not builds_are_refused()


@pytest.mark.parametrize("field, value", [("commit", OTHER_COMMIT), ("sha256", "0")])
def test_the_replacement_promotion_refuses_another_engine_for_the_whole_tree(
    replacement, monkeypatch, field, value
):
    replacement.tools.identities["validation_engine"][field] = value
    with pytest.raises(ValueError, match="another engine than the named one"):
        replacement.run(monkeypatch)
    assert replacement.stages == []


def test_the_replacement_promotion_checks_the_named_engine_first(
    replacement, engine, monkeypatch
):
    engine_binding.engine_binding_receipt_path(engine.binary).unlink()
    with pytest.raises(engine_binding.EngineBindingError, match="is disabled"):
        replacement.run(monkeypatch)
    assert replacement.stages == [] and replacement.tool_requests == []


def test_the_promotion_command_has_the_option(monkeypatch):
    """`score` above gives `admission-score` its option through its own parser."""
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


@pytest.mark.parametrize("first, second", [("a", "b"), ("a", "a"), ("", "a")])
@pytest.mark.parametrize("command", ["admission-score", "promote-reviewed-candidate"])
def test_the_engine_can_be_named_only_once(monkeypatch, capsys, command, first, second):
    named = ["--axiom-rules-engine-ref", first * 40, "--axiom-rules-engine-ref"]
    monkeypatch.setattr(sys, "argv", ["axiom-encode", command, *named, second * 40])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2
    said = capsys.readouterr().err
    assert "--axiom-rules-engine-ref can be given only once" in said


def test_two_callers_that_refuse_builds_do_not_release_each_other(engine, monkeypatch):
    """The first to end leaves the second's refusal; the last one leaves none."""
    pin = engine_binding.EnginePin(engine.commit, Path("<test>"))
    monkeypatch.setattr(
        engine_binding, "_build_pinned_release_binary", lambda *_a, **_k: "built"
    )

    def resolve():
        return engine_binding.resolve_pinned_engine_binary(engine.root, pin)

    first = engine_binding.engine_builds_refused(True)
    second = engine_binding.engine_builds_refused(True)
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    # Also in another thread, as the validators of a pipeline run.
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(engine_binding.EngineBindingError, match="is disabled"):
            pool.submit(resolve).result()
    second.__exit__(None, None, None)
    assert resolve() == "built"


# --- An engine that the law checkout does not pin -------------------------------


def pin(world, text):
    """Write the workflow pins of the law checkout; None leaves the file out."""
    if text is None:
        return
    path = world.checkout / ".axiom/workflow-toolchain.toml"
    path.write_text(text)
    git(world.checkout, "add", ".")
    git(world.checkout, "commit", "-qm", "pins")


def pins(commit):
    return f'[workflow_toolchain]\naxiom_rules_engine_ref = "{commit}"\n'


# The law checkout pins no engine for its workflows, or the named one.
NO_OTHER_PIN = {
    "no file": None,
    "empty file": "",
    "other pins only": '[workflow_toolchain]\naxiom_encode_version = "0.2.1"\n',
    "program engine only": (
        f'[workflow_toolchain]\naxiom_artifact_rules_engine_ref = "{OTHER_COMMIT}"\n'
    ),
    "the named one": "",
}

# (the pins file, the refusal says)
UNREADABLE_PIN = {
    "not TOML": ("[workflow_toolchain", "not valid UTF-8 TOML"),
    "no table": ('workflow_toolchain = "x"\n', "must be a TOML table"),
    "branch name": (pins("main"), "must be a full lowercase 40-hex"),
    "short commit": (pins("b" * 12), "must be a full lowercase 40-hex"),
}


def names_both(message, commit):
    return (
        f"names engine commit {commit}, but the RuleSpec checkout pins {OTHER_COMMIT}"
        in message
    )


def pin_none_or_the_named_one(world, engine, case):
    pin(world, pins(engine.commit) if case == "the named one" else NO_OTHER_PIN[case])


@pytest.fixture
def judged(monkeypatch):
    """The checks of the module, replaced by one that refuses with its own words."""
    seen = []

    @hides_environment
    def validate(*_arguments, **options):
        seen.append(options["axiom_rules_engine_ref"])
        return False, ["the module was judged"], {}

    monkeypatch.setattr(cli, OVERLAY_VALIDATION, validate)
    return seen


def test_the_candidate_check_refuses_an_engine_that_the_checkout_does_not_pin(
    world, engine, judged, capsys
):
    receipt(engine, engine.commit)
    pin(world, pins(OTHER_COMMIT))
    status, result, said = score(world, engine.root, engine.commit, capsys)
    assert status == 2 and result["admitted"] is False
    assert result["prerequisite_categories"] == ["unresolvable-ref"]
    (issue,) = result["issues"]
    assert names_both(issue, engine.commit)
    assert result["identity"]["engine"]["declared_ref"] == engine.commit
    assert judged == [] and said == []


@pytest.mark.parametrize("case", NO_OTHER_PIN)
def test_the_candidate_check_judges_with_the_pinned_engine_or_without_a_pin(
    world, engine, judged, capsys, case
):
    receipt(engine, engine.commit)
    pin_none_or_the_named_one(world, engine, case)
    status, result, _said = score(world, engine.root, engine.commit, capsys)
    assert (status, result["issues"]) == (1, ["the module was judged"])
    assert judged == [engine.commit]


def test_without_a_named_engine_the_candidate_check_reads_no_workflow_pin(
    world, engine, judged, capsys
):
    pin(world, pins(OTHER_COMMIT))
    status, result, _said = score(world, engine.root, None, capsys)
    assert (status, result["issues"]) == (1, ["the module was judged"])
    assert "declared_ref" not in result["identity"]["engine"]


@pytest.mark.parametrize("case", UNREADABLE_PIN)
def test_the_candidate_check_refuses_a_pin_that_it_cannot_read(
    world, engine, judged, capsys, case
):
    receipt(engine, engine.commit)
    text, says = UNREADABLE_PIN[case]
    pin(world, text)
    status, result, _said = score(world, engine.root, engine.commit, capsys)
    assert status == 2 and says in result["issues"][0]
    assert result["prerequisite_categories"] == ["unresolvable-ref"]
    assert judged == []


def test_the_pin_is_read_from_anywhere_in_the_checkout_and_through_a_link(world):
    pin(world, pins(OTHER_COMMIT))
    link = world.root / "link"
    link.symlink_to(world.checkout)
    for path in (world.checkout, world.checkout / "ca/policies", link, link / "ca"):
        assert engine_binding.load_workflow_engine_pin(path).sha == OTHER_COMMIT
        # The other pins file has a pin of its own; this one never stands in for it.
        assert engine_binding.load_declared_engine_pin(path.resolve()) is None


def test_a_promotion_refuses_an_engine_that_the_checkout_does_not_pin(
    world, engine, monkeypatch
):
    receipt(engine, engine.commit)
    pin(world, pins(OTHER_COMMIT))
    monkeypatch.setattr(cli, "resolve_corpus_source_unit", None)
    with pytest.raises(engine_binding.EngineBindingError) as refused:
        promote(world, engine.root, engine.commit)
    assert names_both(str(refused.value), engine.commit)


@pytest.mark.parametrize("case", [*NO_OTHER_PIN, "no named engine"])
def test_a_promotion_goes_on_with_the_pinned_engine_or_without_a_pin(
    world, engine, monkeypatch, case
):
    receipt(engine, engine.commit)
    ref = engine.commit
    if case == "no named engine":
        ref = None
        pin(world, pins(OTHER_COMMIT))
    else:
        pin_none_or_the_named_one(world, engine, case)
    monkeypatch.setattr(cli, "resolve_corpus_source_unit", _stand_in_raising(_Seen))
    with pytest.raises(_Seen):
        promote(world, engine.root, ref)


def test_the_replacement_promotion_compares_the_named_engine_with_the_pin(
    replacement, engine, monkeypatch
):
    pins_file = replacement.repo / ".axiom/workflow-toolchain.toml"
    pins_file.parent.mkdir(exist_ok=True)
    pins_file.write_text(pins(OTHER_COMMIT))
    with pytest.raises(engine_binding.EngineBindingError) as refused:
        replacement.run(monkeypatch)
    assert names_both(str(refused.value), engine.commit)
    assert replacement.stages == []
    pins_file.write_text(pins(engine.commit))
    # The next check: a file that the admitted commit doesn't have.
    with pytest.raises(ValueError, match="requires a clean checkout"):
        replacement.run(monkeypatch)


def _stand_in_raising(error):
    def stand_in(*_arguments, **_options):
        raise error

    return stand_in


def validate_until_the_corpus(world, engine, ref, monkeypatch, capsys):
    """Run ``validate`` until it would load the corpus; return what it said."""
    monkeypatch.setattr(
        cli, "load_rulespec_local_corpus_release", _stand_in_raising(_Seen)
    )
    named = [] if ref is None else ["--axiom-rules-engine-ref", ref]
    arguments = [
        "axiom-encode",
        "validate",
        str(world.checkout / "ca/policies/test/provider.yaml"),
        "--json",
        "--skip-reviewers",
        "--corpus-path",
        str(world.corpus),
        "--axiom-rules-engine-path",
        str(engine.root),
        *named,
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(_Seen):
        cli.main()
    printed = capsys.readouterr()
    # The JSON of the command stays alone on standard output.
    assert printed.out == ""
    return printed.err


def test_validate_goes_on_with_another_engine_and_says_so(
    world, engine, monkeypatch, capsys
):
    """A draft may be checked with a newer engine than the pin; nothing is signed."""
    pin(world, pins(OTHER_COMMIT))
    said = validate_until_the_corpus(world, engine, engine.commit, monkeypatch, capsys)
    assert said.startswith("validate: note: ") and names_both(said, engine.commit)
    assert said.endswith("this run goes on with the named engine\n")


@pytest.mark.parametrize("case", [*NO_OTHER_PIN, "no named engine"])
def test_validate_says_nothing_with_the_pinned_engine_or_without_a_pin(
    world, engine, monkeypatch, capsys, case
):
    ref = engine.commit
    if case == "no named engine":
        ref = None
        pin(world, pins(OTHER_COMMIT))
    else:
        pin_none_or_the_named_one(world, engine, case)
    assert validate_until_the_corpus(world, engine, ref, monkeypatch, capsys) == ""


def test_validate_goes_on_beside_a_pins_file_that_is_a_link(
    world, engine, monkeypatch, capsys
):
    elsewhere = world.root / "pins.toml"
    elsewhere.write_text(pins(engine.commit))
    (world.checkout / ".axiom/workflow-toolchain.toml").symlink_to(elsewhere)
    said = validate_until_the_corpus(world, engine, engine.commit, monkeypatch, capsys)
    assert "cannot tell which engine the RuleSpec checkout pins" in said
    assert "must not be a symlink" in said


def test_a_promotion_refuses_a_pins_file_that_is_a_link(world, engine, monkeypatch):
    receipt(engine, engine.commit)
    elsewhere = world.root / "pins.toml"
    elsewhere.write_text(pins(engine.commit))
    (world.checkout / ".axiom/workflow-toolchain.toml").symlink_to(elsewhere)
    monkeypatch.setattr(cli, "resolve_corpus_source_unit", None)
    with pytest.raises(engine_binding.EngineBindingError, match="not be a symlink"):
        promote(world, engine.root, engine.commit)


def encode_until_the_roots(world, ref, monkeypatch, capsys, *, apply):
    """Start an encode, stop it before any work; return what it said."""
    monkeypatch.setattr(
        cli, "_authoritative_rulespec_dependency_scope", _stand_in_raising(_Seen)
    )
    args = SimpleNamespace(
        axiom_rules_engine_ref=ref, policy_repo_path=world.checkout, apply=apply
    )
    with pytest.raises(_Seen):
        cli._cmd_encode_under_current_trust(args)
    printed = capsys.readouterr()
    assert printed.out == ""
    return printed.err


@pytest.mark.parametrize("apply", [False, True])
def test_an_encode_goes_on_with_another_engine_and_says_so(
    world, engine, monkeypatch, capsys, apply
):
    """A signing run may name an engine that is ahead of the pin, as drafts do."""
    pin(world, pins(OTHER_COMMIT))
    said = encode_until_the_roots(
        world, engine.commit, monkeypatch, capsys, apply=apply
    )
    assert said.startswith("encode: note: ") and names_both(said, engine.commit)
    assert said.endswith("this run goes on with the named engine\n")


@pytest.mark.parametrize("case", [*NO_OTHER_PIN, "no named engine"])
def test_an_encode_says_nothing_with_the_pinned_engine_or_without_a_pin(
    world, engine, monkeypatch, capsys, case
):
    ref = engine.commit
    if case == "no named engine":
        ref = None
        pin(world, pins(OTHER_COMMIT))
    else:
        pin_none_or_the_named_one(world, engine, case)
    assert encode_until_the_roots(world, ref, monkeypatch, capsys, apply=False) == ""


@pytest.mark.parametrize("case", UNREADABLE_PIN)
def test_an_encode_goes_on_beside_a_pin_that_it_cannot_read(
    world, engine, monkeypatch, capsys, case
):
    text, says = UNREADABLE_PIN[case]
    pin(world, text)
    said = encode_until_the_roots(world, engine.commit, monkeypatch, capsys, apply=True)
    assert "cannot tell which engine the RuleSpec checkout pins" in said
    assert says in said


def test_compile_does_not_compare_the_named_engine_with_the_pin(
    world, engine, monkeypatch
):
    """The checkout pins a second engine for programs, and ``compile`` serves both."""
    pin(world, pins(OTHER_COMMIT))
    seen = []

    @hides_environment
    def pipeline(**options):
        seen.append(options["axiom_rules_engine_ref"])
        raise _Seen

    monkeypatch.setattr(cli, "ValidatorPipeline", pipeline)
    arguments = [
        "axiom-encode",
        "compile",
        str(world.checkout / "ca/policies/test/provider.yaml"),
        "--axiom-rules-engine-path",
        str(engine.root),
        "--axiom-rules-engine-ref",
        engine.commit,
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    # The command turns every error into its exit status.
    with pytest.raises(SystemExit):
        cli.main()
    assert seen == [engine.commit]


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
        (
            "other jurisdiction",
            "the module or one of its imports reads a rule of another jurisdiction",
        ),
        ("stale copy", "the staged copy could not be tied to its git checkout"),
        (
            "unreadable",
            "the module, its imports, its git checkout or the engine is not readable",
        ),
        ("readable", READABLE),
    ],
)
def test_the_reason_for_no_record_is_named(local, monkeypatch, case, reason):
    from axiom_encode.harness import (
        child_credit_execution,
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
        if case == "owner and form":
            monkeypatch.setattr(
                child_credit_execution, "_capture_source_binding", lambda *_a: object()
            )
    elif case == "import without consumer":
        local.rules.write_text(
            "format: rulespec/v1\nmodule: {}\nimports: ['ca:policies/x#y']\nrules: []\n"
        )
    elif case == "other jurisdiction":
        provider = (
            "format: rulespec/v1\nmodule: {}\nrules: [{name: y, kind: derived}]\n"
        )
        other = pipe.policy_repo_path.with_name("ca-on") / "policies/x.yaml"
        other.parent.mkdir(parents=True)
        other.write_text(provider)
        local.rules.write_text(
            "format: rulespec/v1\nmodule: {}\nimports: ['ca-on:policies/x#y']\n"
            "rules: []\n"
        )
        export = SimpleNamespace(content=provider, export_name="y")
        pipe._complete_source_unit_import_bindings = lambda _: (export,)
        monkeypatch.setattr(execution, "_has_consumer", lambda *_a: True)
    elif case == "unreadable":
        local.rules.write_text(
            "format: rulespec/v1\nmodule: &a {}\nimports: []\nrules: [*a]\n"
        )
    elif case != "no reader":
        reader(monkeypatch)
        if case == "stale copy":
            pipe.execution_overlay_origin = object()
    assert execution.unused_engine_record(pipe, local.rules) == reason


def test_a_note_never_decides_a_verdict(local, monkeypatch):
    """An unforeseen error while the reason is looked up is no refusal."""

    def fail(*_arguments):
        raise KeyError("unforeseen")

    monkeypatch.setattr(execution, "_snapshot_plan", fail)
    assert "is not readable" in execution.unused_engine_record(local.pipe, local.rules)


def test_a_pipeline_that_accepts_no_record_makes_none(tmp_path, monkeypatch):
    """Every reader, that of an expected refusal too, gets its record from one place."""
    pipe = object.__new__(pipeline_module.ValidatorPipeline)
    pipe.engine_record_is_evidence = False
    given = []

    @hides_environment
    def run(rules_file, **options):
        given.append((rules_file, options))
        return SimpleNamespace(details={})

    pipe._run_rulespec_ci_impl = run
    monkeypatch.setattr(pipeline_module, "compilation_snapshot", None)
    monkeypatch.setattr(pipeline_module, "unused_engine_record", lambda *_a: "why")
    result = pipe._run_rulespec_ci(tmp_path / "x.yaml")
    assert given == [(tmp_path / "x.yaml", {})]
    assert result.details == {"engine_record_unused": "why"}


def test_a_candidate_that_is_refused_before_its_tests_says_so():
    assert execution.unused_record_reason(SimpleNamespace()) == (
        "the candidate was refused before its test cases ran"
    )
