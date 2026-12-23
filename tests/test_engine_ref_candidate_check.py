"""A named engine commit gives the candidate checks the engine's own answers.

The module here is made up. Its line 2 holds an amount that a second module
works out from an input, and its line 3 adds an amount from the household. What
line 2 holds is only known when the engine runs, so the check that a test case
works the printed sum needs the engine's record. With a named commit the module
passes; without one it is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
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
                    "expression_date": "2025-01-01",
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


def test_a_candidate_that_needs_the_record_passes_with_a_named_engine_only(
    world, real_engine, engine_commit, capsys
):
    status, result, said = score(world, real_engine.root, engine_commit, capsys)
    assert status == 0, result["issues"]
    assert result["admitted"] is True and result["issues"] == []
    assert result["identity"]["engine"]["declared_ref"] == engine_commit
    assert result["engine_record"] == {
        "engine_ref": engine_commit,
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


FAILED_CASE = "a test case failed"


@pytest.mark.parametrize(
    "module, outputs, reason",
    [
        # Works out, but is not the printed sum.
        ({"out": "line_2 - local_amount"}, {"out": -2}, None),
        ({"out": "line_2 * local_amount"}, {"out": 35}, None),
        # The test expects what the engine does not compute.
        ({}, {"out": 13}, FAILED_CASE),
        ({}, {"line_2": 6}, FAILED_CASE),
        # Does not run, does not compile.
        ({"out": "line_2 + missing_amount"}, {}, FAILED_CASE),
        (
            {"out": SUM + " + unknown_function(line_2)"},
            {},
            "the module did not compile",
        ),
        # A zero branch that no case shows: the cases do not run.
        (
            {"line_2": "if reported > 0: reported else: 0"},
            {},
            "the test file was refused before a case ran",
        ),
    ],
)
def test_a_wrong_candidate_is_refused_with_a_named_engine_too(
    world, real_engine, engine_commit, capsys, module, outputs, reason
):
    world.candidate.write_text(consumer(**module))
    world.candidate.with_name("consumer.test.yaml").write_text(companion(**outputs))
    status, result, _said = score(world, real_engine.root, engine_commit, capsys)
    assert status == 1 and result["admitted"] is False
    assert result["failure_kind"] == "candidate" and result["issues"]
    assert result["engine_record"] == {
        "engine_ref": engine_commit,
        "cases_with_record": 1 if reason is None else 0,
        "reason": reason,
    }
    # The JSON names no temporary folder, so two runs print the same.
    assert "axiom-execution-snapshot" not in json.dumps(result)


@pytest.mark.parametrize(
    "module, outputs, admitted",
    [
        ({}, {}, True),
        ({"out": "line_2 - local_amount"}, {"out": -2}, False),
        # The formula check asks for the printed operation. It does not see a
        # term that the source does not print, with or without an import.
        ({"out": SUM + " + 1"}, {"out": 13}, True),
        ({"out": SUM + " + local_amount"}, {"out": 19}, True),
        ({"line_2": "reported - local_amount"}, {"line_2": -2, "out": 5}, True),
    ],
)
def test_a_record_gives_the_verdict_of_a_module_whose_household_enters_the_amount(
    world, real_engine, engine_commit, capsys, module, outputs, admitted
):
    test_file = world.candidate.with_name("consumer.test.yaml")

    def scored(named, imported):
        world.candidate.write_text(consumer(**module, imported=imported))
        test_file.write_text(companion(**outputs, imported=imported))
        status, result, _said = score(world, real_engine.root, named, capsys)
        return status, result["issues"]

    recorded = scored(engine_commit, True)
    assert recorded == scored(None, False)
    assert recorded[0] == (0 if admitted else 1)
    # Without the record each of them is refused.
    assert scored(None, True)[0] == 1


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
    """One test case fits both modules: its amount equals the printed number.

    The right module works line 3 with the number that the law prints. The wrong
    one works it with the imported amount, so it is wrong for any other amount.
    """
    body = f"{LINE_2} {line_3}"
    world = make_world(tmp_path, {CITATION: body, PROVIDER_CITATION: PROVIDER_BODY})

    def scored(second, named, imported):
        rules = [("line_2", "reported", LINE_2), ("out", works.format(second), line_3)]
        module = yaml.safe_load(
            module_text(
                CITATION,
                body,
                rules,
                [] if imported else ["reported"],
                imports=["ca:policies/test/provider#reported"] if imported else [],
            )
        )
        printed = yaml.safe_load(
            module_text(CITATION, body, [("printed", number, line_3)], [])
        )["rules"][0]
        printed.update(kind="parameter")
        del printed["entity"], printed["period"]
        if works != "line_2 + {}":
            printed["dtype"] = "Decimal"
            del printed["unit"]
        module["rules"].insert(0, printed)
        world.candidate.write_text(yaml.safe_dump(module, sort_keys=False))
        cases = yaml.safe_load(companion(out, number, imported=imported))
        amount, _local = cases[0]["input"]
        cases[0]["input"] = {amount: number}
        world.candidate.with_name("consumer.test.yaml").write_text(
            yaml.safe_dump(cases, sort_keys=False)
        )
        status, result, _said = score(world, real_engine.root, named, capsys)
        return status, result["issues"]

    # With a record as with an amount that the household enters.
    assert scored("printed", engine_commit, True) == (0, [])
    assert scored("printed", None, False) == (0, [])
    status, issues = scored("reported", engine_commit, True)
    assert status == 1 and len(issues) == 1 and FORMULA_CHECK in issues[0]
    assert scored("reported", None, False) == (status, issues)


def test_a_case_with_an_unquoted_date_has_no_record(
    world, real_engine, engine_commit, capsys
):
    test_file = world.candidate.with_name("consumer.test.yaml")
    text = test_file.read_text()
    assert text.count("'2031-") == 2
    test_file.write_text(text.replace("'", ""))
    status, result, _said = score(world, real_engine.root, engine_commit, capsys)
    # The right module stays refused; the reason says what to look for.
    assert status == 1 and FORMULA_CHECK in result["issues"][0]
    assert result["engine_record"]["cases_with_record"] == 0
    assert result["engine_record"]["reason"].startswith("no case can be recorded; ")
    assert "a date without quotes" in result["engine_record"]["reason"]


def test_a_case_without_a_record_beside_one_with_a_record_is_counted(
    world, real_engine, engine_commit, capsys
):
    # The second case asks for two rows; only the first has a record.
    test_file = world.candidate.with_name("consumer.test.yaml")
    cases = yaml.safe_load(test_file.read_text())
    gross, amount = cases[0]["input"]
    cases.append(
        {
            "name": "two_rows",
            "period": cases[0]["period"],
            "tables": {"Person": [{gross: 5, amount: 1}, {gross: 6, amount: 2}]},
            "input": {},
            "output": dict(zip(cases[0]["output"], ([5, 6], [6, 8]), strict=True)),
        }
    )
    test_file.write_text(yaml.safe_dump(cases, sort_keys=False))
    status, result, said = score(world, real_engine.root, engine_commit, capsys)
    assert status == 0, result["issues"]
    assert result["engine_record"]["cases_with_record"] == 1
    assert result["engine_record"]["reason"].startswith("cases without one: 1; ")
    assert "engine record: 1 (cases without one: 1; " in said[0]


def test_the_records_of_a_total_over_several_people_are_counted(
    tmp_path, real_engine, engine_commit, capsys
):
    """The check of such a page reads its own set of records."""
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
    status, result, said = score(world, real_engine.root, engine_commit, capsys)
    assert status == 0, result["issues"]
    assert said == ["admission-score: test cases with an engine record: 2"]
    status, result, _said = score(world, real_engine.root, None, capsys)
    assert status == 1 and FORMULA_CHECK in result["issues"][0]


def test_a_printed_form_that_needs_the_record_passes_with_a_named_engine_only(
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
    status, result, _said = score(
        world, real_engine.root, engine_commit, capsys, CITATION
    )
    assert status == 0, result["issues"]
    assert result["engine_record"]["cases_with_record"] == len(form["cases"]) == 13
    status, result, _said = score(world, real_engine.root, None, capsys, CITATION)
    assert status == 1
    assert sum(FORMULA_CHECK in issue for issue in result["issues"]) == 4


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
    """Whether the flag that refuses an engine build is still set."""
    return engine_binding._REFUSE_BUILD_ENV in os.environ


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
def replaced_engine(engine, real_engine, monkeypatch):
    """A working engine that another process replaces once the cases have run."""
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


def test_a_promotion_passes_a_candidate_that_needs_the_record_with_a_named_engine_only(
    world, real_engine, engine_commit, monkeypatch, capsys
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
    with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
        _attestation, executed, _source = promote(
            world, real_engine.root, engine_commit
        )
        assert executed == {"schema": "test"} and recorded == [engine_commit]
        line = f"ca/{MODULE}: test cases with an engine record: 1"
        assert capsys.readouterr().err.splitlines()[-1] == line

        # A unit of a batch is validated twice, and each pass says its count.
        sibling = world.checkout / "ca/policies/test/sibling.yaml"
        sibling.write_text(PROVIDER)
        world.candidate.write_text(consumer() + "# in a batch\n")
        promote(
            world,
            real_engine.root,
            engine_commit,
            isolate_from=(sibling.relative_to(world.checkout),),
        )
        said = capsys.readouterr().err.splitlines()
        assert [text for text in said if "engine record" in text] == [line, line]
        recorded.clear()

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
        world.candidate.write_text(consumer("line_2 - local_amount"))
        world.candidate.with_name("consumer.test.yaml").write_text(companion(-2))
        with pytest.raises(RuntimeError, match=FORMULA_CHECK) as refused:
            promote(world, real_engine.root, engine_commit)
        assert str(refused.value).endswith("; test cases with an engine record: 1")
    assert recorded == []


def test_records_that_the_checks_cannot_use_are_not_counted(
    world, real_engine, engine_commit
):
    """A promotion keeps the module's bytes; the checks read it with LF ends."""
    from axiom_encode.toolchain import local_corpus_release_verification

    world.candidate.write_bytes(consumer().replace("\n", "\r\n").encode())
    with (
        local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY),
        pytest.raises(RuntimeError, match=FORMULA_CHECK) as refused,
    ):
        promote(world, real_engine.root, engine_commit)
    assert str(refused.value).endswith(
        "; test cases with an engine record: 0 (the recorded answers could not be "
        "tied to the module and the engine, so no check used them)"
    )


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
        builds_refused = os.environ.get(engine_binding._REFUSE_BUILD_ENV)
        run.stages.append(("whole tree", builds_refused))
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
    assert replacement.stages == [("whole tree", "1"), engine.commit]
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
    assert "before a case ran" in status(capture, "")["reason"]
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


@pytest.mark.parametrize(
    "form", ["_capital_gift", "_investment_adjustment", "child", "retirement"]
)
def test_a_form_that_reads_one_engine_commit_only_names_it(tmp_path, form):
    from axiom_encode.harness import scoped_execution
    from axiom_encode.harness.child_credit_execution import _PROFILE_PIN

    def status(commit):
        capture = execution.ExecutionCapture(
            tmp_path, tmp_path, "ca/x.yaml", (), tmp_path / "e", "", commit, 0.0, ""
        )
        if form.startswith("_"):
            setattr(capture, form + "_owned", True)
            assert scoped_execution.adapter(capture)[1] == form
        else:
            seed = {
                "child": "_child_credit_seed",
                "retirement": "_retirement_transfer_seed",
            }[form]
            setattr(capture, seed, object())
        return execution.engine_record_status(capture, "")["reason"]

    assert status(OTHER_COMMIT) == (
        "the check of this printed form reads only the answers of engine commit "
        f"{_PROFILE_PIN}"
    )
    assert "did not compile" in status(_PROFILE_PIN)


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
