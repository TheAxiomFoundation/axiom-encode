"""Formulas that a companion case must be able to run. Every module here is made up."""

import ast

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp


def _run(formula, values):
    """The value the checker's evaluator gives, or None."""
    plain, tracked = (
        sc._execute_formula_text_with_value(
            formula, environment=known, constant_environment={}
        )
        for known in (values, sc._FormulaReadEnvironment(dict(values), set()))
    )
    # A run that records which names it reads must agree.
    assert (plain is None) == (tracked is None)
    assert plain is None or plain[1] == tracked[1]
    return None if plain is None else plain[1]


ARMS = """
match band:
  1 => 0.10 * income
  2 => 1000 + 0.20 * (income - 10000)
  3 => {last}
""".strip()


@pytest.mark.parametrize(
    "last",
    [
        "3000 + 0.30 * (income - 20000)",
        "3000 + 0.30 * (\n    income - 20000\n  )",
        "3000 + 0.30 * (  # the excess, if any, isn't rounded\n    income - 20000\n  )",
        "max(\n    0,\n    3000 + 0.30 * (income - 20000)\n  )",
        "\n    3000 + 0.30 * (income - 20000)",
    ],
    ids=["one line", "open bracket", "comment", "call", "next line"],
)
def test_last_match_arm_may_open_a_bracket_on_its_line(last):
    formula = ARMS.format(last=last)
    assert _run(formula, {"band": 3, "income": 30000}) == 6000
    assert _run(formula, {"band": 2, "income": 15000}) == 2000


def test_match_inside_a_call_ends_at_the_comma():
    formula = "max(\n  match band:\n    1 => income\n    2 => 2 * income,\n  50\n)"
    assert _run(formula, {"band": 2, "income": 30}) == 60
    assert _run(formula, {"band": 1, "income": 30}) == 50


@pytest.mark.parametrize(
    "last",
    [
        "3 * (income + 1)",
        "3 * (\n    income + 1\n  )",
        "3 * (  # it isn't, yet\n    income + 1\n  )",
    ],
    ids=["one line", "open bracket", "comment"],
)
def test_else_may_open_a_bracket_on_its_line(last):
    formula = f"if exempt:\n  0\nelse: {last}"
    assert _run(formula, {"exempt": False, "income": 9}) == 30
    assert _run(formula, {"exempt": True, "income": 9}) == 0


@pytest.mark.parametrize(
    "note", ["", "  # the rest", "  # it isn't exempt", "  # (a, b"]
)
@pytest.mark.parametrize(
    "branch",
    [
        "if exempt:\n    0\n  else:{note}\n    2 * income",
        "match exempt:\n    true => 0\n    false =>{note}\n      2 * income",
    ],
    ids=["else", "match"],
)
def test_a_comment_on_the_last_header_does_not_hide_the_end(branch, note):
    formula = "max(\n  " + branch.format(note=note) + ",\n  50\n)"
    assert _run(formula, {"exempt": False, "income": 30}) == 60
    assert _run(formula, {"exempt": True, "income": 30}) == 50


@pytest.mark.parametrize(
    "note", ["", "  # section 1(a)", "  # it isn't exempt", "  # the floor, if any)"]
)
@pytest.mark.parametrize(
    "branch",
    [
        "if exempt:\n    0\n  else:\n    2 * income{note}",
        "if exempt:\n    0\n  else: 2 * income{note}",
        "if exempt: min(\n    0,\n    1\n  )\n  else: 2 * income{note}",
        "match exempt:\n    true => 0\n    false => 2 * income{note}",
    ],
    ids=["else", "else on one line", "call in the first body", "match"],
)
def test_a_comment_after_the_last_body_does_not_swallow_the_bracket(branch, note):
    formula = "max(50,\n  " + branch.format(note=note) + "\n)"
    assert _run(formula, {"exempt": False, "income": 30}) == 60
    assert _run(formula, {"exempt": True, "income": 30}) == 50


@pytest.mark.parametrize("note", ["  # the net amount", "  # the net amount, floored"])
def test_the_checks_that_split_a_formula_read_past_a_comment(note):
    formula = "max(0,\n  if exempt: 0 else: income{note}\n)"
    plain, noted = formula.format(note=""), formula.format(note=note)
    leaves = sc._formula_structural_leaves(noted)
    assert sorted(_run(leaf, {"income": 5}) for leaf in leaves) == [0, 5]
    assert ast.dump(sc._maximum_witness_expression(noted)) == ast.dump(
        sc._maximum_witness_expression(plain)
    )
    two = "max(\n  if exempt: 0 else: income{note}\n  , if capped: 5 else: base\n)"
    assert sc._formula_control_selector_name_groups(
        two.format(note=note)
    ) == sc._formula_control_selector_name_groups(two.format(note=""))


def test_an_else_bracket_may_hold_another_branch():
    formula = "if exempt: 0\nelse: 2 * (\n  if capped: 50\n  else:\n    income\n)"
    assert _run(formula, {"exempt": False, "capped": False, "income": 30}) == 60
    assert _run(formula, {"exempt": False, "capped": True, "income": 30}) == 100


def test_a_value_that_no_arm_covers_has_no_result():
    formula = ARMS.format(last="3000")
    assert _run(formula, {"band": 3, "income": 1}) == 3000
    assert _run(formula, {"band": 4, "income": 1}) is None
    assert _run(formula.replace("3 =>", "_ =>"), {"band": 4, "income": 1}) == 3000
    assert _run("match band: 1 => 5 2 => 6", {"band": 3}) is None
    assert _run("match band: _ => 5 2 => 6", {"band": 2}) is None


ROW = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
TEXT = (
    "The credit of a covered trust is 5 percent of the undistributed income of the "
    "trust."
)
GATED = "if covered: 0.05 * undistributed_income else: 0"


def _unwitnessed(
    formula, asserted, *, gate="not imported_fact", covered="holds", module=MODULE
):
    """Findings that no case runs the printed sentence, for a gate that reads an import."""
    target = "us:statutes/99/9998#imported_fact"
    link = {"target": target, "output": "imported_fact", "hash": "sha256:" + "0" * 64}

    def rule(name, dtype, formula, atom):
        return {
            "name": name,
            "kind": "derived",
            "entity": "TaxUnit",
            "period": "Year",
            "dtype": dtype,
            "source": ROW,
            "metadata": {"proof": {"atoms": [{"path": "versions[0].formula", **atom}]}},
            "versions": [{"effective_from": "2020-01-01", "formula": formula}],
        }

    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "imports": [target],
            "inputs": [{"name": "undistributed_income", "dtype": "Money"}],
            "rules": [
                rule("covered", "Judgment", gate, {"kind": "import", "import": link}),
                rule(
                    "credit",
                    "Money",
                    formula,
                    {
                        "kind": "formula",
                        "source": {"corpus_citation_path": ROW, "excerpt": TEXT},
                    },
                ),
            ],
        }
    )
    case = {
        "name": "covered trust",
        "period": "2025",
        "input": {f"{MODULE}#input.undistributed_income": 1000},
        "output": {f"{module}#covered": covered, f"{module}#credit": asserted},
    }
    issues = sc.analyze_complete_source_unit(
        content,
        TEXT,
        corpus_citation_path=ROW,
        test_cases=[case],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    return [
        str(issue)
        for issue in issues
        if getattr(issue, "check", None) == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    ]


def test_a_formula_behind_an_imported_gate_runs():
    assert not _unwitnessed(GATED, 50)


@pytest.mark.parametrize(
    ("formula", "asserted", "kwargs"),
    [
        (GATED.replace("0.05", "0.06"), 60, {}),
        (GATED, 0, {"covered": "not_holds"}),
        # The gate also reads an unknown fact, so its asserted value isn't explained.
        (GATED, 50, {"gate": "not imported_fact and other_fact"}),
        # The case asserts another module's outputs.
        (GATED, 50, {"module": "us:statutes/99/9997"}),
    ],
    ids=["rate", "other branch", "gate", "module"],
)
def test_a_wrong_or_unproven_formula_behind_a_gate_still_fails(
    formula, asserted, kwargs
):
    assert _unwitnessed(formula, asserted, **kwargs)


@pytest.mark.parametrize(
    ("formula", "asserted"),
    [
        (GATED, 50),
        (GATED, 60),
        (GATED.replace("0.05", "0.06"), 60),
        (GATED.replace("undistributed_income", "(undistributed_income + 100)"), 55),
        (GATED.replace("undistributed_income", "undistributed_income / 100"), 0.5),
        (GATED.replace("0.05 * undistributed_income", "50"), 50),
        ("0.05 * undistributed_income", 50),
    ],
)
def test_an_imported_gate_is_judged_like_a_plain_one(formula, asserted):
    plain = _unwitnessed(formula, asserted, gate="undistributed_income > 0")
    assert _unwitnessed(formula, asserted) == plain
