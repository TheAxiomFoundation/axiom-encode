"""A record of the engine counts only for the printed operation, and nothing more.

Every line and module here is made up, and every amount is worked out by hand.
``reported`` is an imported amount: only the engine's record gives its value.
"""

import subprocess

import pytest
import yaml

from axiom_encode.harness import same_case_execution as execution
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.real_engine import binding_receipt
from tests.test_cli import _bind_test_corpus_release

LAW = "ca/policy/test/consumer"
HERE, THERE = "ca:policies/test/consumer", "ca:policies/test/provider"
LINE_2 = "Line 2: enter reported."
SUM = "Line 3: Line 2 plus local_amount."
FLOOR = 'Line 3: Line 2 minus local_amount (if negative, enter "0").'
RATE = "Line 3: 5 percent of line 2."
GATED = "The credit of a covered person is 5 percent of line 2."
AMOUNT = {"entity": "Person", "period": "Year", "dtype": "Money", "unit": "CAD"}


def _rule(name, formula, words, citation=LAW):
    source = {"corpus_citation_path": citation, "excerpt": words}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    return {
        **{"name": name, "kind": "derived", **AMOUNT, "source": words},
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{"effective_from": "2031-01-01", "formula": formula}],
    }


def _shown(monkeypatch, line, out, result, line_2="reported", value=20, **more):
    """Whether the record of one case shows ``line`` for the rule ``out``.

    Line 2 has ``value``, and ``reported`` is 20. The household gives local_amount 7.
    """
    law, facts = more.pop("law", set()), {"reported": 20, **more}
    rules = {"line_2": _rule("line_2", line_2, LINE_2), "out": _rule("out", out, line)}
    values, start = {"line_2": value, "out": result}, len(LINE_2) + 1
    case = {"period": 2031, "input": {"local_amount": 7}, "output": values}
    evidence = execution.SameCaseEvidence((), "", None, "", "", "", b"", ())
    monkeypatch.setattr(type(evidence), "values", lambda *_: (facts, values))
    monkeypatch.setattr(execution, "_numbers_of_the_law", lambda *_: law)
    clause = sc.SourceStructureBranch(
        (), "formula-clause", "line", line, start, start + len(line)
    )
    shown = execution.formula_witnesses(
        evidence,
        clause,
        content="",
        source_text=f"{LINE_2} {line}",
        corpus_citation_path=LAW,
        principal_rules=rules,
        rule_names={"out"},
        asserted_by_rule={"out": [case]},
        formula_environment={},
        extract_numeric_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return bool(shown)


# Each formula comes with its result for line 2 = 20 and local_amount = 7.
@pytest.mark.parametrize(
    ("line", "right", "wrong"),
    [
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
        # The words print an operation that can't be counted, so no formula is shown.
        (
            "Line 3: Line 2 plus a levy for each month.",
            {},
            {"line_2 + local_amount": 27},
        ),
        # The words print a condition that the formula leaves out.
        ("Line 3: If you ask, line 2 plus 7.", {}, {"line_2 + 7": 27}),
    ],
)
def test_a_record_shows_the_printed_operation_and_no_more(
    monkeypatch, line, right, wrong
):
    for formula, result in {**right, **wrong}.items():
        assert _shown(monkeypatch, line, formula, result) == (formula in right), formula


@pytest.mark.parametrize(
    ("line_2", "value", "right"),
    [
        ("reported", 20, True),
        ("reported * 2", 40, False),
        ("max(0, reported)", 20, False),
    ],
)
def test_a_line_that_the_rule_reads_adds_nothing_either(
    monkeypatch, line_2, value, right
):
    out = "line_2 + local_amount"
    assert _shown(monkeypatch, SUM, out, value + 7, line_2, value) == right


@pytest.mark.parametrize(
    ("out", "result", "fact", "right"),
    [
        ("if person_is_covered: line_2 * 0.05 else: 0", 1, True, True),
        ("if person_is_covered: line_2 * 0.05 else: line_2", 1, True, False),
        ("if person_is_covered: line_2 * 0.05 + 1 else: 0", 2, True, False),
        ("if person_is_foreign: line_2 * 0.05 else: 0", 1, True, False),
        ("if not person_is_covered: line_2 * 0.05 else: 0", 1, False, False),
    ],
)
def test_a_condition_needs_its_printed_words(monkeypatch, out, result, fact, right):
    facts = {"person_is_covered": fact, "person_is_foreign": fact}
    assert _shown(monkeypatch, GATED, out, result, **facts) == right


def test_an_imported_amount_stands_for_a_printed_number_only_if_the_law_sets_it(
    monkeypatch,
):
    clause = ("Line 3: 20 plus local_amount.", "line_2 + local_amount", 27)
    assert not _shown(monkeypatch, *clause)
    assert _shown(monkeypatch, *clause, law={"reported"})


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
def test_the_cases_of_the_issue_on_the_real_engine(
    tmp_path, real_engine, line, out, line_2, provider, amounts, right
):
    """Gross is 5, so line 2 is 5, and local_amount is 7."""
    root, body = tmp_path.resolve(), f"{LINE_2} {line}"
    checkout = root / "rulespec-ca"
    module = checkout / "ca/policies/test/consumer.yaml"
    module.parent.mkdir(parents=True)

    def write(path, citation, rules, name, **imports):
        law = {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": citation}},
            "units": [{"name": "CAD", "kind": "currency", "minor_units": 2}],
            **{**imports, "inputs": [{"name": name, **AMOUNT}], "rules": rules},
        }
        path.write_text(yaml.safe_dump(law, sort_keys=False))

    other, words = "ca/policy/test/provider", "Reported: the gross amount, or 5."
    reported = [_rule("reported", provider, words, other)]
    write(module.with_name("provider.yaml"), other, reported, "gross")
    rules = [_rule("line_2", line_2, LINE_2), _rule("out", out, line)]
    write(module, LAW, rules, "local_amount", imports=[f"{THERE}#reported"])
    gross = {f"{THERE}#input.gross": 5} if provider == "gross" else {}
    period = {"period_kind": "tax_year", "start": "2031-01-01", "end": "2031-12-31"}
    case = {
        **{"name": "case", "period": period},
        "input": {f"{HERE}#input.local_amount": 7, **gross},
        "output": {f"{HERE}#line_2": amounts[0], f"{HERE}#out": amounts[1]},
    }
    module.with_suffix(".test.yaml").write_text(yaml.safe_dump([case]))
    release = _bind_test_corpus_release(
        checkout, root / "corpus", citation_path=LAW, body=body
    )
    author = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for command in (["init", "-q"], ["add", "."], [*author, "commit", "-qm", "law"]):
        subprocess.run(["git", *command], cwd=checkout, check=True)
    pipeline = vp.ValidatorPipeline(
        checkout / "ca",
        real_engine.root,
        local_corpus_release=release,
        enable_oracles=False,
        require_complete_source_unit=True,
        source_text=body,
        source_citation_path=LAW,
        axiom_rules_engine_ref=binding_receipt(real_engine)["engine_commit"],
    )
    with (
        vp._authoritative_corpus_scope(release),
        vp._authoritative_rulespec_dependency_scope(()),
    ):
        issues = pipeline._run_rulespec_ci(module).issues
    found = [issue for issue in issues if "do not demonstrate formula branch" in issue]
    assert len(found) == (not right)
    assert right or "The engine's record of a case is not enough here." in found[0]
    assert found or not issues
