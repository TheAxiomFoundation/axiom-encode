"""Nonnegative floors demanded by convention: the inserter is off, the checks report.

Owner decision of 2026-12-01: every part of a rule must be stated by the text
it encodes. ``repair_nonnegative_amount_reductions`` inserted ``max(0, ...)``
into the model's formula at apply time; it is off. The three checks that
demand the floor from a rule's name (PR #62) are typed and report only.
"""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import checks, cli
from axiom_encode.harness import validator_pipeline as V
from axiom_encode.harness.validator_pipeline import ValidatorPipeline

SRC = Path(V.__file__).parents[1]
FIND = V.find_nonnegative_amount_reduction_issues
TAXABLE = "convention:nonnegative-floor/taxable-income-demanded"
REDUCTION = "convention:nonnegative-floor/amount-reduction-demanded"
INCOME_BASE = "convention:nonnegative-floor/income-base-demanded"
ALL = (TAXABLE, REDUCTION, INCOME_BASE)
MODE_NAMES = {
    TAXABLE: "NONNEGATIVE_FLOOR_TAXABLE_INCOME_MODE",
    REDUCTION: "NONNEGATIVE_FLOOR_AMOUNT_REDUCTION_MODE",
    INCOME_BASE: "NONNEGATIVE_FLOOR_INCOME_BASE_MODE",
}
UNIT = "us/statute/7/2017/a"
STATING = "the value of the allotment, if any, shall be reduced"
SOURCE = (
    "The value of the allotment issued to any eligible household shall be "
    "equal to the cost of the thrifty food plan reduced by an amount equal to "
    "30 per centum of the household's income. In no event shall the value of "
    "the allotment, if any, shall be reduced below zero."
)


def _module(name, formula, *, excerpt=None):
    rule = {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "versions": [{"effective_from": "2025-10-01", "formula": formula}],
    }
    if excerpt is not None:
        rule["metadata"] = {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": UNIT, "excerpt": excerpt},
                    }
                ]
            }
        }
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": UNIT}},
            "rules": [rule],
        },
        sort_keys=False,
    )


TAXABLE_CONTENT = _module("taxable_income", "if c: agi - a else: agi - b")
REDUCTION_CONTENT = _module(
    "snap_allotment", "maximum_allotment - household_contribution"
)
INCOME_BASE_CONTENT = _module(
    "earned_income_credit", "credit_rate * min(earned_income, earned_income_cap)"
)
CASES = [
    (TAXABLE_CONTENT, TAXABLE),
    (REDUCTION_CONTENT, REDUCTION),
    (INCOME_BASE_CONTENT, INCOME_BASE),
]

# --------------------------------------------------------------------------
# The repair switch (D)
# --------------------------------------------------------------------------


def test_repair_switch_is_off_final_and_has_no_runtime_override(monkeypatch):
    assert V.NONNEGATIVE_FLOOR_REPAIR_ENABLED is False
    assert V.nonnegative_floor_repair_enabled() is False
    source = Path(V.__file__).read_text(encoding="utf-8")
    assert "\nNONNEGATIVE_FLOOR_REPAIR_ENABLED: Final[bool] = False\n" in source
    assert "Final" in str(
        inspect.get_annotations(V)["NONNEGATIVE_FLOOR_REPAIR_ENABLED"]
    )
    assert not re.search(
        r"(?:environ|getenv)[^\n]*NONNEGATIVE_FLOOR", source + cli_source()
    )
    monkeypatch.setenv("AXIOM_ENCODE_NONNEGATIVE_FLOOR_REPAIR", "1")
    assert V.nonnegative_floor_repair_enabled() is False


def cli_source() -> str:
    return Path(cli.__file__).read_text(encoding="utf-8")


@pytest.mark.parametrize("value", [1, "True", "true", object()])
def test_only_an_exact_true_turns_the_repair_on(monkeypatch, value):
    monkeypatch.setattr(V, "NONNEGATIVE_FLOOR_REPAIR_ENABLED", value)
    assert V.nonnegative_floor_repair_enabled() is False
    monkeypatch.setattr(V, "NONNEGATIVE_FLOOR_REPAIR_ENABLED", True)
    assert V.nonnegative_floor_repair_enabled() is True


def _apply_repair(tmp_path, content):
    out = tmp_path / "out"
    rules = out / "statutes" / "26" / "63.yaml"
    rules.parent.mkdir(parents=True)
    rules.write_text(content)
    tests = rules.with_name("63.test.yaml")
    tests.write_text("[]\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    result = SimpleNamespace(output_file=str(rules))
    repaired = cli._try_repair_generated_nonnegative_floors_for_apply(
        result,
        output_root=out,
        policy_repo_path=repo,
        issues=["ci: Nonnegative taxable income missing floor: `taxable_income`"],
    )
    return repaired, rules.read_text(), tests.read_text()


def test_switch_off_leaves_the_model_formula_as_written(tmp_path):
    repaired, rules, tests = _apply_repair(tmp_path, TAXABLE_CONTENT)
    assert repaired == []
    assert rules == TAXABLE_CONTENT
    assert tests == "[]\n"


def test_switch_on_still_inserts_the_floor(tmp_path, monkeypatch):
    # The behaviour the switch turns off, so that the switch is what decides.
    monkeypatch.setattr(V, "NONNEGATIVE_FLOOR_REPAIR_ENABLED", True)
    repaired, rules, _tests = _apply_repair(tmp_path, TAXABLE_CONTENT)
    assert repaired == ["taxable_income"]
    assert "max(0, agi - a)" in rules and "max(0, agi - b)" in rules


def test_every_floor_inserter_call_is_behind_the_switch():
    # The only calls of the inserter in the package are in the apply helper,
    # and that helper reads the switch before anything else.
    callers = []
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "repair_nonnegative_amount_reductions"
                ):
                    callers.append((path.name, function.name))
    assert callers == [("cli.py", "_try_repair_generated_nonnegative_floors_for_apply")]
    helper = inspect.getsource(cli._try_repair_generated_nonnegative_floors_for_apply)
    body = ast.parse(textwrap.dedent(helper)).body[0].body
    first = body[1]  # after the docstring
    assert isinstance(first, ast.If)
    assert ast.unparse(first.test) == "not nonnegative_floor_repair_enabled()"
    assert ast.unparse(first.body[0]) == "return []"


# --------------------------------------------------------------------------
# The three checks (A-C): typed, declared, shipped in "report"
# --------------------------------------------------------------------------


def test_each_check_is_declared_and_ships_in_report():
    registry = checks.load_checks()
    source = Path(V.__file__).read_text(encoding="utf-8")
    for check_id, name in MODE_NAMES.items():
        assert check_id in registry
        assert checks.check_definition_problems(registry[check_id]) == []
        assert getattr(V, name) == "report"
        assert f'\n{name}: Final[str] = "report"\n' in source
        assert V.nonnegative_floor_check_mode(check_id) == "report"


@pytest.mark.parametrize(("content", "check_id"), CASES)
def test_each_finding_is_typed_and_says_it_is_convention(content, check_id):
    (issue,) = V.find_nonnegative_amount_reduction_issues(content)
    assert isinstance(issue, checks.ValidationIssue)
    assert issue.check == check_id
    assert str(issue).startswith(f"[{check_id}] ")
    assert "demanded by convention" in issue and "not by the text" in issue
    assert "no excerpt of the rule states a floor" in issue
    assert issue.evidence == "no stating phrase"
    # The apply helper still recognises the legacy wording when switched on.
    assert cli._only_pending_nonnegative_amount_reduction_issues([issue])


def test_the_record_says_when_an_excerpt_states_the_floor():
    content = _module(
        "snap_allotment",
        "maximum_allotment - household_contribution",
        excerpt=STATING,
    )
    (issue,) = V.find_nonnegative_amount_reduction_issues(
        content, source_texts={UNIT: SOURCE}
    )
    assert "an excerpt of the rule states a floor ('if any')" in issue
    assert issue.evidence == "stating phrase: if any"
    # An excerpt that is not verbatim in the bound text states nothing.
    (issue,) = V.find_nonnegative_amount_reduction_issues(
        content, source_texts={UNIT: "Other text."}
    )
    assert "no excerpt of the rule states a floor" in issue


@pytest.mark.parametrize("value", ["Report", "warn", "", None])
def test_an_unknown_mode_raises(monkeypatch, value):
    monkeypatch.setattr(V, MODE_NAMES[TAXABLE], value)
    with pytest.raises(ValueError):
        V.nonnegative_floor_check_mode(TAXABLE)


def test_partition_refuses_a_foreign_issue():
    with pytest.raises(KeyError):
        V.partition_nonnegative_floor_issues(["plain string issue"])


@pytest.mark.parametrize(
    ("mode", "refused", "reported"),
    [("off", 0, 0), ("report", 0, 1), ("refuse", 1, 0)],
)
@pytest.mark.parametrize(("content", "check_id"), CASES)
def test_partition_follows_each_mode(
    monkeypatch, content, check_id, mode, refused, reported
):
    issues = V.find_nonnegative_amount_reduction_issues(content)
    monkeypatch.setattr(V, MODE_NAMES[check_id], mode)
    got = V.partition_nonnegative_floor_issues(issues)
    assert (len(got[0]), len(got[1])) == (refused, reported)


def test_modes_are_independent(monkeypatch):
    issues = [
        issue
        for content, _ in CASES
        for issue in V.find_nonnegative_amount_reduction_issues(content)
    ]
    monkeypatch.setattr(V, MODE_NAMES[TAXABLE], "refuse")
    monkeypatch.setattr(V, MODE_NAMES[INCOME_BASE], "off")
    refused, reported = V.partition_nonnegative_floor_issues(issues)
    assert [issue.check for issue in refused] == [TAXABLE]
    assert [issue.check for issue in reported] == [REDUCTION]


# --------------------------------------------------------------------------
# The real CI step
# --------------------------------------------------------------------------

CONTENT = textwrap.dedent(
    f"""\
    format: rulespec/v1
    module:
      status: deferred
      summary: A deferred unit.
      source_verification:
        corpus_citation_path: {UNIT}
    rules: []
    """
)


def _ci(tmp_path, monkeypatch, finder):
    policy_repo = tmp_path / "rulespec-us" / "us"
    policy_repo.mkdir(parents=True, exist_ok=True)
    pipeline = ValidatorPipeline(
        policy_repo_path=policy_repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        source_citation_path=UNIT,
        enable_oracles=False,
        enforce_repository_layout=False,
    )
    rules_file = policy_repo / "statutes/7/2017/a.yaml"
    rules_file.parent.mkdir(parents=True, exist_ok=True)
    rules_file.write_text(CONTENT)
    monkeypatch.setattr(V, "_fetch_corpus_source_text", lambda _c: SOURCE)
    monkeypatch.setattr(
        pipeline, "_source_texts_for_rulespec_content", lambda _c: {UNIT: SOURCE}
    )
    monkeypatch.setattr(
        pipeline,
        "_compile_rulespec_to_artifact",
        lambda _p, _o: (
            subprocess.CompletedProcess(["test-engine"], 0, "", ""),
            {"program": {"parameters": [], "derived": [], "relations": []}},
        ),
    )
    monkeypatch.setattr(pipeline, "_complete_source_unit_issues", lambda *a, **k: [])
    monkeypatch.setattr(V, "find_nonnegative_amount_reduction_issues", finder)
    return pipeline._normalize_validation_staging_result(
        pipeline._run_rulespec_ci(rules_file)
    )


def _real_finding(check_id):
    content = dict((check, text) for text, check in CASES)[check_id]
    (issue,) = FIND(content)
    return issue


def _finder(findings):
    return lambda content, source_texts=None: list(findings)


@pytest.mark.parametrize("check_id", ALL)
def test_report_mode_changes_no_verdict(tmp_path, monkeypatch, check_id):
    baseline = _ci(tmp_path / "a", monkeypatch, _finder([]))
    result = _ci(tmp_path / "b", monkeypatch, _finder([_real_finding(check_id)]))
    assert (result.passed, result.issues, result.error) == (
        baseline.passed,
        baseline.issues,
        baseline.error,
    )
    assert result.advisory_issues == baseline.advisory_issues
    records = [
        record
        for record in result.details["source_statement_report"]
        if record["check"] == check_id
    ]
    assert len(records) == 1
    assert "demanded by convention" in records[0]["message"]


@pytest.mark.parametrize("check_id", ALL)
def test_off_mode_records_nothing(tmp_path, monkeypatch, check_id):
    monkeypatch.setattr(V, MODE_NAMES[check_id], "off")
    baseline = _ci(tmp_path / "a", monkeypatch, _finder([]))
    result = _ci(tmp_path / "b", monkeypatch, _finder([_real_finding(check_id)]))
    assert result.details == baseline.details
    assert (result.passed, result.issues) == (baseline.passed, baseline.issues)


@pytest.mark.parametrize("check_id", ALL)
def test_refuse_mode_blocks(tmp_path, monkeypatch, check_id):
    monkeypatch.setattr(V, MODE_NAMES[check_id], "refuse")
    finding = _real_finding(check_id)
    result = _ci(tmp_path, monkeypatch, _finder([finding]))
    assert result.passed is False
    assert finding in result.issues
    assert all(
        record["check"] != check_id
        for record in result.details.get("source_statement_report", [])
    )


def test_the_real_finder_runs_in_the_ci_step_with_the_bound_texts(
    tmp_path, monkeypatch
):
    seen = []
    real = FIND

    def spy(content, source_texts=None):
        seen.append((content, dict(source_texts or {})))
        return real(content, source_texts=source_texts)

    _ci(tmp_path, monkeypatch, spy)
    assert seen == [(CONTENT, {UNIT: SOURCE})]
