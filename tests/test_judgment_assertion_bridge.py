"""An asserted judgment bridges an imported output as a boolean.

A rule whose formula reads an output of another module has no value the checker
can compute, so it takes the value the case asserts. RuleSpec writes a judgment
as ``holds`` or ``not_holds``, and the formula operators evaluate neither string.
"""

import pytest

from axiom_encode.harness import source_completeness as c

IMPORTED = "imported_status"


def rule(name, formula, dtype="Judgment", imports=()):
    built = {
        "name": name,
        "kind": "derived",
        "dtype": dtype,
        "versions": [{"formula": formula}],
    }
    if imports:
        built["metadata"] = {
            "proof": {
                "atoms": [
                    {
                        "import": {
                            "target": f"us:statutes/1/1#{output}",
                            "output": output,
                            "hash": "sha256:" + "a" * 64,
                        }
                    }
                    for output in imports
                ]
            }
        }
    return built


def rules_for(formula, *, bridge_dtype="Judgment", dtype="Judgment"):
    return {
        "trigger": rule(
            "trigger", f"{IMPORTED} and local_fact", bridge_dtype, [IMPORTED]
        ),
        "duty": rule("duty", formula, dtype),
    }


def resolved(rules, outputs, **inputs):
    return c._case_asserted_dependency_environment(
        rules,
        {
            "name": "case",
            "period": "2027-01",
            "input": {"local_fact": True, "other": True, **inputs},
            "output": outputs,
        },
        formula_environment={},
    )


FORMULAS = {
    "trigger": lambda trigger, other: trigger,
    "not trigger": lambda trigger, other: not trigger,
    "trigger and other": lambda trigger, other: trigger and other,
    "trigger and not other": lambda trigger, other: trigger and not other,
    "trigger or other": lambda trigger, other: trigger or other,
    "not trigger and other": lambda trigger, other: not trigger and other,
    "not (trigger or other)": lambda trigger, other: not (trigger or other),
}


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("trigger", [True, False])
@pytest.mark.parametrize("other", [True, False])
@pytest.mark.parametrize("as_text", [True, False])
def test_an_asserted_judgment_reaches_every_operator(formula, trigger, other, as_text):
    def written(value):
        return ("holds" if value else "not_holds") if as_text else value

    rules = rules_for(formula)
    duty = FORMULAS[formula](trigger, other)
    found = resolved(
        rules, {"trigger": written(trigger), "duty": written(duty)}, other=other
    )
    assert found == {"trigger": trigger, "duty": duty}
    assert type(found["trigger"]) is type(found["duty"]) is bool
    # A duty asserted against its formula corroborates nothing.
    wrong = resolved(
        rules, {"trigger": written(trigger), "duty": written(not duty)}, other=other
    )
    assert wrong == {"trigger": trigger}


@pytest.mark.parametrize(("trigger", "amount"), [("holds", 5), ("not_holds", 7)])
def test_a_conditional_reads_the_bridged_judgment(trigger, amount):
    rules = rules_for("if trigger: 5 else: 7", dtype="Decimal")
    found = resolved(rules, {"trigger": trigger, "duty": amount})
    assert found["duty"] == amount
    assert "duty" not in resolved(rules, {"trigger": trigger, "duty": 12 - amount})


@pytest.mark.parametrize("trigger", ["holds", "not_holds"])
def test_an_unasserted_judgment_is_not_bridged(trigger):
    rules = rules_for("trigger and other")
    assert resolved(rules, {"duty": trigger}) == {}


@pytest.mark.parametrize("trigger", ["holds", "not_holds"])
def test_a_judgment_blocked_by_a_missing_fact_is_not_bridged(trigger):
    rules = rules_for("trigger and other")
    rules["trigger"] = rule(
        "trigger", f"missing_fact and {IMPORTED}", imports=[IMPORTED]
    )
    assert resolved(rules, {"trigger": trigger, "duty": trigger}) == {}


def test_a_formula_the_facts_settle_is_not_overridden():
    rules = rules_for("trigger and other")
    rules["trigger"] = rule("trigger", f"local_fact and {IMPORTED}", imports=[IMPORTED])
    wrong = {"trigger": "holds", "duty": "holds"}
    assert resolved(rules, wrong, local_fact=False) == {}
    right = {"trigger": "not_holds", "duty": "not_holds"}
    found = resolved(rules, right, local_fact=False)
    assert found == {"trigger": False, "duty": False}


@pytest.mark.parametrize("dtype", ["Text", "Enum", "Boolean", None])
def test_a_string_of_another_type_stays_a_string(dtype):
    rules = rules_for("trigger and other", bridge_dtype=dtype)
    found = resolved(rules, {"trigger": "holds", "duty": "holds"})
    assert found == {"trigger": "holds"}


@pytest.mark.parametrize("value", ["undetermined", "", 1, 0])
def test_a_value_that_is_not_a_judgment_value_is_bridged_unchanged(value):
    rules = rules_for("trigger and other")
    found = resolved(rules, {"trigger": value, "duty": "holds"})
    assert found == {"trigger": value}
    assert type(found["trigger"]) is type(value)


def test_an_amount_is_still_bridged_as_an_amount():
    rules = rules_for("trigger + 1", bridge_dtype="Decimal", dtype="Decimal")
    rules["trigger"] = rule("trigger", IMPORTED, "Decimal", [IMPORTED])
    assert resolved(rules, {"trigger": 5, "duty": 6}) == {"trigger": 5, "duty": 6}


@pytest.mark.parametrize("trigger", ["holds", True])
def test_a_pair_of_cases_shows_a_fact_under_an_imported_trigger(trigger):
    rules = rules_for("trigger and not showing")

    def case(showing, duty):
        return {
            "name": f"showing {showing}",
            "period": "2027-01",
            "input": {"local_fact": True, "showing": showing},
            "output": {"trigger": trigger, "duty": duty},
        }

    def witnesses(cases):
        return {
            found.active_value
            for found in c._toggled_formula_boolean_selectors(
                rules,
                asserted_by_rule={name: cases for name in rules},
                formula_environment={},
            )
            if found.rule_name == "duty" and found.selector_name == "showing"
        }

    blocked = case(True, "not_holds")
    assert witnesses([case(False, "holds"), blocked]) == {True, False}
    assert witnesses([case(False, "not_holds"), blocked]) == set()
