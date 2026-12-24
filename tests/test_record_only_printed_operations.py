"""A record of the engine counts only for the printed operation, and nothing more.

Every line and module here is made up, and every amount is worked out by hand.
``reported`` is an imported amount: only the engine's record gives its value.
"""

import hashlib
import subprocess

import pytest
import yaml

from axiom_encode.harness import same_case_execution as execution
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.real_engine import binding_receipt
from tests.test_cli import _bind_test_corpus_release

LAW = "ca/policy/test/consumer"
LINE_2 = "Line 2: enter reported."
SUM = "Line 3: Line 2 plus local_amount."
FLOOR = 'Line 3: Line 2 minus local_amount (if negative, enter "0").'
RATE = "Line 3: 5 percent of line 2."
GATED = "The credit of a covered person is 5 percent of line 2."


def _rule(name, formula, words, citation=LAW, dtype="Money"):
    proof = {
        "path": "versions[0].formula",
        "kind": "formula",
        "source": {"corpus_citation_path": citation, "excerpt": words},
    }
    return {
        **{"name": name, "kind": "derived", "entity": "Person", "period": "Year"},
        **{"dtype": dtype, "source": words, "metadata": {"proof": {"atoms": [proof]}}},
        **({"unit": "CAD"} if dtype == "Money" else {}),
        "versions": [{"effective_from": "2031-01-01", "formula": formula}],
    }


def _shown(monkeypatch, line, rules, values, imported, of_the_law=()):
    """Whether the record of one case shows ``line`` for the rule ``out``."""
    body = f"{LINE_2} {line}"
    names = {name: _rule(name, *rule) for name, rule in rules.items()}
    case = {"period": 2031, "input": {"local_amount": 7}, "output": values}
    evidence = execution.SameCaseEvidence((), "", None, "", "", "", b"", ())
    monkeypatch.setattr(type(evidence), "values", lambda *_: (imported, values))
    monkeypatch.setattr(execution, "_numbers_of_the_law", lambda *_: set(of_the_law))
    start = len(LINE_2) + 1
    clause = sc.SourceStructureBranch((), "formula-clause", "", line, start, len(body))
    return bool(
        execution.formula_witnesses(
            evidence,
            clause,
            content="",
            source_text=body,
            corpus_citation_path=LAW,
            principal_rules=names,
            rule_names={"out"},
            asserted_by_rule={"out": [case]},
            formula_environment={},
            extract_numeric_occurrences=vp.extract_typed_numeric_occurrences_from_text,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        )
    )


@pytest.mark.parametrize(
    ("line", "right", "wrong"),
    [
        # Line 2 is 20 and local_amount 7. Each formula comes with its result.
        (
            SUM,
            {"line_2 + local_amount": 27, "local_amount + line_2": 27},
            {
                "line_2 + local_amount + 1": 28,
                "line_2 + local_amount + local_amount": 34,
                "line_2 + reported": 40,
                "line_2 + local_amount + line_2 - local_amount": 40,
                "(line_2 + local_amount) * 2": 54,
                "max(0, line_2 + local_amount)": 27,
                "min(line_2, line_2 + local_amount)": 20,
                "if local_amount: line_2 + local_amount else: 0": 27,
            },
        ),
        (
            FLOOR,
            {"max(0, line_2 - local_amount)": 13},
            {
                "line_2 - local_amount": 13,
                "max(1, line_2 - local_amount)": 13,
                "max(0, line_2 - local_amount - local_amount)": 6,
            },
        ),
        (
            RATE,
            {"line_2 * 0.05": 1},
            {
                "line_2 + 0.05": 20.05,
                "line_2 * 0.05 * 2": 2,
                "line_2 * 0.05 + local_amount": 8,
            },
        ),
        (
            "Line 3: Line 2 divided by 4.",
            {"line_2 / 4": 5},
            {"line_2 / 4 / 4": 1.25, "line_2 / 4 - line_2": -15},
        ),
        (
            "Line 3 is calculated as the lesser of line 2 and local_amount.",
            {"min(line_2, local_amount)": 7},
            {"max(line_2, local_amount)": 20, "line_2": 20, "line_2 - 13": 7},
        ),
        # Words that print an operation which can't be counted show no formula.
        (
            "Line 3: Line 2 plus the levy for each month.",
            {},
            {"line_2 + local_amount": 27},
        ),
    ],
)
def test_a_record_shows_the_printed_operation_and_no_more(
    monkeypatch, line, right, wrong
):
    for formula, result in (right | wrong).items():
        rules = {"line_2": ("reported", LINE_2), "out": (formula, line)}
        values = {"line_2": 20, "out": result}
        shown = _shown(monkeypatch, line, rules, values, {"reported": 20})
        assert shown == (formula in right), formula


@pytest.mark.parametrize(
    ("line_2", "result", "right"),
    [
        ("reported", 20, True),
        ("reported * 2", 40, False),
        ("max(0, reported)", 20, False),
    ],
)
def test_a_line_that_the_rule_reads_does_no_more_either(
    monkeypatch, line_2, result, right
):
    rules = {"line_2": (line_2, LINE_2), "out": ("line_2 + local_amount", SUM)}
    values = {"line_2": result, "out": result + 7}
    assert _shown(monkeypatch, SUM, rules, values, {"reported": 20}) == right


@pytest.mark.parametrize(
    ("formula", "fact", "right"),
    [
        ("if person_is_covered: line_2 * 0.05 else: 0", True, True),
        ("if person_is_covered: line_2 * 0.05 else: line_2", True, False),
        ("if person_is_foreign: line_2 * 0.05 else: 0", True, False),
        ("if not person_is_covered: line_2 * 0.05 else: 0", False, False),
        ("if person_is_covered: line_2 * 0.05 + 1 else: 0", True, False),
    ],
)
def test_a_condition_needs_its_printed_words(monkeypatch, formula, fact, right):
    rules = {"line_2": ("reported", LINE_2), "out": (formula, GATED)}
    values = {"line_2": 20, "out": 2 if "+ 1" in formula else 1}
    imported = {"reported": 20, formula.partition(":")[0].split()[-1]: fact}
    assert _shown(monkeypatch, GATED, rules, values, imported) == right


def test_an_imported_amount_stands_for_a_printed_number_only_if_the_law_sets_it(
    monkeypatch,
):
    line = "Line 3: 20 plus local_amount."
    rules = {"line_2": ("reported", LINE_2), "out": ("line_2 + local_amount", line)}
    world = (line, rules, {"line_2": 20, "out": 27}, {"reported": 20})
    assert not _shown(monkeypatch, *world)
    assert _shown(monkeypatch, *world, of_the_law={"reported"})


# The cases of the issue, run by the pipeline: gross is 5, so line 2 is 5, and
# local_amount is 7.
@pytest.mark.parametrize(
    ("line", "out", "line_2", "provider", "amounts", "right"),
    [
        (SUM, "line_2 + local_amount", "reported", "gross", (5, 12), True),
        (SUM, "line_2 + local_amount + 1", "reported", "gross", (5, 13), False),
        (
            SUM,
            "line_2 + local_amount",
            "reported - local_amount",
            "gross",
            (-2, 5),
            False,
        ),
        (
            "Line 3: 5 + local_amount.",
            "line_2 + local_amount",
            "reported",
            "gross",
            (5, 12),
            False,
        ),
        (
            "Line 3: 5 + local_amount.",
            "line_2 + local_amount",
            "reported",
            "5",
            (5, 12),
            True,
        ),
    ],
)
def test_the_real_engine_shows_only_the_printed_operation(
    tmp_path, real_engine, line, out, line_2, provider, amounts, right
):
    here, there = "ca:policies/test/consumer", "ca:policies/test/provider"
    body, words = f"{LINE_2} {line}", "Reported: enter the gross amount, or 5."
    checkout = tmp_path.resolve() / "rulespec-ca"
    folder = checkout / "ca/policies/test"
    folder.mkdir(parents=True)

    def write(name, citation, text, rules, inputs, imports):
        source = {
            "corpus_citation_path": citation,
            "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        amount = {"entity": "Person", "period": "Year", "dtype": "Money", "unit": "CAD"}
        module = {
            "format": "rulespec/v1",
            "module": {"source_verification": source},
            "units": [{"name": "CAD", "kind": "currency", "minor_units": 2}],
            "imports": imports,
            "inputs": [{"name": item, **amount} for item in inputs],
            "rules": rules,
        }
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(module, sort_keys=False))

    other = LAW.replace("consumer", "provider")
    reported = [_rule("reported", provider, words, other)]
    write("provider", other, words, reported, ["gross"], [])
    rules = [_rule("line_2", line_2, LINE_2), _rule("out", out, line)]
    write("consumer", LAW, body, rules, ["local_amount"], [f"{there}#reported"])
    gross = {f"{there}#input.gross": 5} if provider == "gross" else {}
    case = {
        "name": "case",
        "period": {
            **{"period_kind": "tax_year", "start": "2031-01-01", "end": "2031-12-31"}
        },
        "input": {f"{here}#input.local_amount": 7, **gross},
        "output": {f"{here}#line_2": amounts[0], f"{here}#out": amounts[1]},
    }
    (folder / "consumer.test.yaml").write_text(yaml.safe_dump([case]))
    release = _bind_test_corpus_release(
        checkout, tmp_path.resolve() / "corpus", citation_path=LAW, body=body
    )
    person = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for arguments in (["init", "-q"], ["add", "."], [*person, "commit", "-qm", "law"]):
        subprocess.run(["git", *arguments], cwd=checkout, check=True)
    pipeline = vp.ValidatorPipeline(
        checkout / "ca",
        real_engine.root,
        local_corpus_release=release,
        enable_oracles=False,
        max_workers=1,
        require_complete_source_unit=True,
        source_text=body,
        source_citation_path=LAW,
        axiom_rules_engine_ref=binding_receipt(real_engine)["engine_commit"],
    )
    with (
        vp._authoritative_corpus_scope(release),
        vp._authoritative_rulespec_dependency_scope(()),
    ):
        issues = pipeline._run_rulespec_ci(folder / "consumer.yaml").issues
    found = [issue for issue in issues if "do not demonstrate formula branch" in issue]
    assert len(found) == (not right)
    if right:
        assert not issues
    else:
        assert "The engine's record of a case is not enough here." in found[0]
