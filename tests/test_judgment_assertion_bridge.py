"""An asserted judgment bridges an imported output as a boolean.

A rule whose formula reads an output of another module has no value the checker
can compute, so it takes the value the case asserts. RuleSpec writes a judgment
as ``holds`` or ``not_holds``, and the formula operators evaluate neither string.
"""

import hashlib
import json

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


def provider_input_reads(rules, *, exports=None, mismatch=False):
    """Build resolver evidence for the toy provider named by the proof atoms."""

    imports = [
        atom["import"]
        for candidate in rules.values()
        for atom in candidate.get("metadata", {}).get("proof", {}).get("atoms", ())
    ]
    targets = {item["target"]: item["output"] for item in imports}
    if exports is None:
        exports = [rule(name, "provider_fact") for name in targets.values()]
    content = json.dumps(
        {
            "format": "rulespec/v1",
            "inputs": [{"name": name} for name in ("provider_fact", "days", "amount")],
            "rules": exports,
        }
    )
    digest = hashlib.sha256(content.encode()).hexdigest()
    for item in imports:
        item["hash"] = f"sha256:{digest}"
    return c._resolved_imported_input_reads(
        rules,
        [
            c.ResolvedImportedExport(
                import_uri=target,
                canonical_target=target,
                export_name=name,
                resolved_path="/provider.yaml",
                jurisdiction_root=None,
                content_sha256=digest,
                content=content.replace("days >= 10", "provider_fact")
                if mismatch
                else content,
                consumer_imports=tuple(targets),
            )
            for target, name in targets.items()
        ],
    )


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


# --- one module per case ----------------------------------------------------


@pytest.mark.parametrize(
    ("trigger_key", "duty_key", "bridged"),
    [
        ("trigger", "duty", True),
        ("us:statutes/2/2#trigger", "us:statutes/2/2#duty", True),
        ("us:statutes/9/9#trigger", "us:statutes/2/2#duty", False),
        ("us:statutes/9/9#trigger", "duty", False),
        ("trigger", "us:statutes/2/2#duty", False),
    ],
)
def test_a_judgment_is_bridged_only_if_the_case_asserts_one_module(
    trigger_key, duty_key, bridged
):
    # Assertions match a rule by the name after "#", so without this check
    # another module's "trigger" would stand in for this module's.
    rules = rules_for("trigger and other")
    found = resolved(rules, {trigger_key: "holds", duty_key: "holds"})
    expected = {"trigger": True, "duty": True} if bridged else {"trigger": "holds"}
    assert found == expected


def test_an_assertion_for_a_rule_of_no_interest_does_not_count():
    rules = rules_for("trigger and other")
    outputs = {
        "us:statutes/2/2#trigger": "holds",
        "us:statutes/2/2#duty": "holds",
        "us:statutes/9/9#unrelated": "holds",
    }
    assert resolved(rules, outputs) == {"trigger": True, "duty": True}


# --- replays with a changed input -------------------------------------------
#
# To see whether a boundary or a fractional amount matters, the checker changes
# one input and replays the case without its assertions. The replay keeps a
# bridged judgment while its reads stay fixed. An unresolved replay loses
# credit when it reads a judgment the replay had to drop.


def replayed(rules, outputs, inputs):
    case = {
        "name": "case",
        "period": "2027-01",
        "input": {"local_fact": True, **inputs},
        "output": outputs,
    }
    dependencies = c._case_asserted_dependency_environment(
        rules, case, formula_environment={}
    )
    execution = c._case_formula_execution(
        rules["duty"],
        case,
        formula_environment={},
        dependency_environment=dependencies,
    )
    return case, dependencies, execution


def boundary_matters(rules, outputs, *, controller=None, **inputs):
    imported_input_reads = provider_input_reads(rules)
    case, dependencies, execution = replayed(rules, outputs, inputs)
    root = {}
    if controller is not None:
        root = {"root_rule": rules["duty"], "root_execution": execution}
        execution = c._case_formula_execution(
            rules[controller],
            case,
            formula_environment={},
            dependency_environment=dependencies,
        )
    return c._boundary_case_changes_formula_effect(
        rules[controller or "duty"],
        case,
        input_key="days",
        selector_names={"days"},
        boundary_value=float(inputs["days"]),
        execution=execution,
        principal_rules=rules,
        dependency_names=set(dependencies),
        formula_environment={},
        imported_input_reads=imported_input_reads,
        source_interval=None,
        source_boolean_polarity=0,
        **root,
    )


def fraction_matters(rules, outputs, *, provider_exports=None, **inputs):
    imported_input_reads = provider_input_reads(rules, exports=provider_exports)
    case, dependencies, execution = replayed(rules, outputs, inputs)
    return c._fractional_input_materially_affects_operand(
        case,
        "unused_operand",
        evaluation_environment={},
        operand_value=0.0,
        rule=rules["duty"],
        execution=execution,
        principal_rules=rules,
        formula_environment={},
        dependency_names=set(dependencies),
        imported_input_reads=imported_input_reads,
    )


def written(value, as_text):
    return ("holds" if value else "not_holds") if as_text else value


@pytest.mark.parametrize("as_text", [True, False])
@pytest.mark.parametrize("trigger", [True, False])
@pytest.mark.parametrize("other", [True, False])
def test_a_boundary_counts_only_if_the_formula_turns_on_it(trigger, other, as_text):
    rules = rules_for("trigger and (days <= 30 or other)")
    duty = trigger
    outputs = {"trigger": written(trigger, as_text), "duty": written(duty, as_text)}
    matters = boundary_matters(rules, outputs, days=30, other=other)
    assert matters is (trigger and not other)


@pytest.mark.parametrize("as_text", [True, False])
@pytest.mark.parametrize("trigger", [True, False])
@pytest.mark.parametrize("other", [True, False])
def test_a_boundary_of_a_conditional_amount(trigger, other, as_text):
    rules = rules_for(
        "if trigger and (days <= 30 or other): 5 else: 7", dtype="Decimal"
    )
    outputs = {"trigger": written(trigger, as_text), "duty": 5 if trigger else 7}
    matters = boundary_matters(rules, outputs, days=30, other=other)
    assert matters is (trigger and not other)


@pytest.mark.parametrize("as_text", [True, False])
@pytest.mark.parametrize("trigger", [True, False])
@pytest.mark.parametrize("other", [True, False])
def test_a_boundary_behind_a_second_rule(trigger, other, as_text):
    rules = rules_for("middle or other")
    rules["middle"] = rule("middle", "trigger and days <= 30")
    outputs = {
        "trigger": written(trigger, as_text),
        "middle": written(trigger, as_text),
        "duty": written(trigger or other, as_text),
    }
    matters = boundary_matters(rules, outputs, days=30, other=other)
    assert matters is (trigger and not other)


@pytest.mark.parametrize("trigger", [True, False])
def test_a_judgment_that_reads_a_held_judgment_is_held(trigger):
    rules = rules_for("second and days <= 30")
    rules["second"] = rule(
        "second", "trigger and second_import", imports=["second_import"]
    )
    outputs = {
        "trigger": "holds",
        "second": written(trigger, True),
        "duty": written(trigger, True),
    }
    assert boundary_matters(rules, outputs, days=30) is trigger


@pytest.mark.parametrize("formula", ["trigger and days <= 30", "middle and days <= 30"])
def test_a_judgment_that_reads_the_changed_input_is_not_held(formula):
    # The import can answer differently for a different number of days, so the
    # replay has no value for "trigger" and the boundary is not shown.
    rules = rules_for(formula)
    rules["trigger"] = rule(
        "trigger", "imported_days >= days", imports=["imported_days"]
    )
    rules["middle"] = rule("middle", "trigger and local_fact")
    outputs = {"trigger": "holds", "middle": "holds", "duty": "holds"}
    assert boundary_matters(rules, outputs, days=30) is False


def test_a_replay_prefers_what_the_facts_settle_to_the_held_judgment():
    # At 10 days the import decides; at 9 the rule's own threshold does.
    rules = rules_for("trigger")
    rules["trigger"] = rule("trigger", f"days >= 10 and {IMPORTED}", imports=[IMPORTED])
    assert boundary_matters(rules, {"trigger": "holds", "duty": "holds"}, days=10)


@pytest.mark.parametrize("as_text", [True, False])
@pytest.mark.parametrize("trigger", [True, False])
@pytest.mark.parametrize("other", [True, False])
def test_a_fraction_counts_only_if_the_formula_turns_on_it(trigger, other, as_text):
    rules = rules_for("trigger and (amount >= 30.5 or other)")
    outputs = {
        "trigger": written(trigger, as_text),
        "duty": written(trigger, as_text),
    }
    matters = fraction_matters(rules, outputs, amount=30.5, other=other)
    assert matters is (trigger and not other)


def test_a_fraction_is_not_shown_by_a_judgment_that_reads_it():
    rules = rules_for("trigger and amount >= 0")
    rules["trigger"] = rule(
        "trigger", "imported_amount >= amount", imports=["imported_amount"]
    )
    outputs = {"trigger": "holds", "duty": "holds"}
    assert fraction_matters(rules, outputs, amount=30.5) is False


def test_a_replay_without_a_bridged_judgment_is_unchanged():
    # Two imported amounts, both bridged: the replay reaches the other one,
    # which it cannot value, and that difference still counts.
    rules = rules_for("if days <= 30: low else: high", dtype="Decimal")
    rules["low"] = rule("low", "imported_low", "Decimal", ["imported_low"])
    rules["high"] = rule("high", "imported_high", "Decimal", ["imported_high"])
    assert boundary_matters(rules, {"low": 5, "high": 7, "duty": 5}, days=30)


@pytest.mark.parametrize("trigger_reads_days", [True, False])
def test_the_rule_the_boundary_must_change_has_to_stay_resolved(trigger_reads_days):
    # The controlling rule turns on the 30 days by itself. The rule it has to
    # affect reads only "trigger", which the replay drops when it reads the days.
    rules = rules_for("trigger and local_fact")
    rules["middle"] = rule("middle", "days <= 30")
    if trigger_reads_days:
        rules["trigger"] = rule(
            "trigger", "imported_days >= days", imports=["imported_days"]
        )
    outputs = {"trigger": "holds", "middle": "holds", "duty": "holds"}
    assert not boundary_matters(rules, outputs, controller="middle", days=30)


def test_a_replay_the_facts_settle_counts_though_a_judgment_dropped_out():
    # At 31 days "days <= 30" is false, and the duty no longer needs "trigger".
    rules = rules_for("days <= 30 and trigger")
    rules["trigger"] = rule(
        "trigger", "imported_days >= days", imports=["imported_days"]
    )
    assert boundary_matters(rules, {"trigger": "holds", "duty": "holds"}, days=30)


def test_a_dropped_judgment_the_formula_does_not_read_is_no_reason():
    # The replay is unresolved because of a fact the case leaves out. Main
    # counts that difference, and "trigger" has no part in it.
    rules = rules_for("if days <= 30: 5 else: missing_amount", dtype="Decimal")
    rules["trigger"] = rule(
        "trigger", "imported_days >= days", imports=["imported_days"]
    )
    assert boundary_matters(rules, {"trigger": "holds", "duty": 5}, days=30)


def test_a_judgment_is_not_held_when_an_operand_it_never_reached_changes():
    # "days >= 10" sits after the import, so the evaluator never reaches it.
    # At 9 days the trigger is false whatever the import says, and the duty is
    # false at every number of days: the boundary decides nothing.
    rules = rules_for("trigger and days < 10")
    rules["trigger"] = rule("trigger", f"{IMPORTED} and days >= 10", imports=[IMPORTED])
    outputs = {"trigger": "holds", "duty": "not_holds"}
    assert boundary_matters(rules, outputs, days=10) is False


def test_a_judgment_that_reads_a_local_rule_without_a_value_is_not_held():
    # "missing" never gets a value, so it could turn on the days.
    rules = rules_for("trigger and days <= 30")
    rules["trigger"] = rule("trigger", f"{IMPORTED} and missing", imports=[IMPORTED])
    rules["missing"] = rule("missing", "absent_fact")
    outputs = {"trigger": "holds", "duty": "holds"}
    assert boundary_matters(rules, outputs, days=30) is False


def test_a_judgment_waits_for_a_local_rule_listed_after_it():
    # "trigger" comes before "middle" in the rules, so the first pass meets it
    # before "middle" has a value. It is bridged once "middle" has one, and the
    # replay can then hold it.
    rules = rules_for("trigger and days <= 30")
    rules["trigger"] = rule("trigger", f"{IMPORTED} and middle", imports=[IMPORTED])
    rules["middle"] = rule("middle", "local_fact")
    outputs = {"trigger": "holds", "middle": "holds", "duty": "holds"}
    assert boundary_matters(rules, outputs, days=30) is True


def test_an_unrelated_dropped_judgment_leaves_main_credit_in_place():
    # The trigger reads the days, so the replay drops it, but neither the duty
    # nor the amounts it reads depend on the trigger.
    rules = rules_for("if days <= 30: low else: high", dtype="Decimal")
    rules["low"] = rule("low", "imported_low", "Decimal", ["imported_low"])
    rules["high"] = rule("high", "imported_high", "Decimal", ["imported_high"])
    rules["trigger"] = rule(
        "trigger", "imported_days >= days", imports=["imported_days"]
    )
    outputs = {"low": 5, "high": 7, "duty": 5, "trigger": "holds"}
    assert boundary_matters(rules, outputs, days=30)


@pytest.mark.parametrize("as_row", [False, True], ids=["scalar", "singleton-row"])
def test_a_selector_pair_does_not_swap_in_the_other_case_judgment(as_row):
    # The two cases assert the trigger opposite ways, and the duty reads it
    # only through an amount. In the first case's world the amount is 100, so
    # turning "showing" off there changes nothing. In the second case's world
    # the amount is 0, so turning "showing" on does change the duty.
    rules = rules_for("amount > 50 or showing")
    rules["amount"] = rule("amount", "if trigger: 100 else: 0", "Decimal")

    def case(showing, trigger, amount, duty):
        inputs = {"local_fact": True, "showing": showing}
        outputs = {"trigger": trigger, "amount": amount, "duty": duty}
        return {
            "name": f"showing {showing}",
            "period": "2027-01",
            "input": inputs,
            "output": {key: [value] for key, value in outputs.items()}
            if as_row
            else outputs,
            **({"tables": {"Case": [inputs]}} if as_row else {}),
        }

    cases = [
        case(True, "holds", 100, "holds"),
        case(False, "not_holds", 0, "not_holds"),
    ]
    found = {
        witness.active_value
        for witness in c._toggled_formula_boolean_selectors(
            rules,
            asserted_by_rule={name: cases for name in rules},
            formula_environment={},
        )
        if witness.rule_name == "duty" and witness.selector_name == "showing"
    }
    assert found == {True}


def test_numeric_selector_does_not_inherit_a_change_from_the_judgment():
    # At both day counts the comparison is false. The opposite assertions
    # follow entirely from the bridged trigger, so neither direction proves
    # a threshold on days.
    rules = rules_for("days < 0 or trigger")

    def case(days, value):
        return {
            "name": f"{days} days",
            "period": "2027-01",
            "input": {"local_fact": True, "days": days},
            "output": {"trigger": value, "duty": value},
        }

    cases = [case(9, "not_holds"), case(10, "holds")]
    found = c._toggled_formula_numeric_selectors(
        rules,
        asserted_by_rule={name: cases for name in rules},
        formula_environment={},
    )
    assert {
        witness.numeric_transition
        for witness in found
        if witness.rule_name == "duty" and witness.selector_name == "days"
    } == set()


def test_numeric_selector_can_change_with_the_same_bridged_judgment():
    rules = rules_for("days < 10 or trigger")
    cases = [
        {
            "name": f"{days} days",
            "period": "2027-01",
            "input": {"local_fact": True, "days": days},
            "output": {"trigger": "not_holds", "duty": duty},
        }
        for days, duty in [(9, "holds"), (10, "not_holds")]
    ]
    found = c._toggled_formula_numeric_selectors(
        rules,
        asserted_by_rule={name: cases for name in rules},
        formula_environment={},
    )
    assert {
        witness.numeric_transition
        for witness in found
        if witness.rule_name == "duty" and witness.selector_name == "days"
    } == {(9.0, 10.0), (10.0, 9.0)}


@pytest.mark.parametrize("provider", ["resolved", "missing", "digest-mismatch"])
def test_a_judgment_cannot_hold_an_import_whose_provider_input_changes(
    provider,
):
    # A provider that computes imported_status = days >= 10 fits the assertion.
    # The duty would then be false at all three days, so the claim has no witness.
    key = "us:statutes/1/1#input.days"
    rules = rules_for("trigger and days < 10")
    rules["trigger"] = rule("trigger", IMPORTED, imports=[IMPORTED])
    imported_input_reads = (
        provider_input_reads(
            rules,
            exports=[rule(IMPORTED, "screen"), rule("screen", "days >= 10")],
            mismatch=provider == "digest-mismatch",
        )
        if provider != "missing"
        else {}
    )
    if provider == "resolved":
        assert list(imported_input_reads.values()) == [frozenset({"days"})]
    else:
        assert imported_input_reads == {}
    outputs = {"trigger": "holds", "duty": "not_holds"}
    case, dependencies, execution = replayed(rules, outputs, {key: 10})
    assert dependencies == {"trigger": True, "duty": False}
    assert not c._boundary_case_changes_formula_effect(
        rules["duty"],
        case,
        input_key=key,
        selector_names={"days"},
        boundary_value=10.0,
        execution=execution,
        principal_rules=rules,
        dependency_names=set(dependencies),
        formula_environment={},
        imported_input_reads=imported_input_reads,
        source_interval=None,
        source_boolean_polarity=0,
    )


def test_a_fraction_does_not_hold_a_judgment_affected_by_the_provider_input():
    rules = rules_for("trigger and amount < 30.5")
    rules["trigger"] = rule("trigger", IMPORTED, imports=[IMPORTED])
    assert not fraction_matters(
        rules,
        {"trigger": "holds", "duty": "not_holds"},
        provider_exports=[rule(IMPORTED, "amount >= 30.5")],
        **{"us:statutes/1/1#input.amount": 30.5},
    )


def test_a_judgment_cannot_be_held_after_selecting_a_different_match_arm():
    # As the input changes, the match uses the same import in a different arm.
    # The duty is false at 9, 10 and 11 if the import is true.
    rules = rules_for("trigger and days < 10")
    rules["trigger"] = rule(
        "trigger",
        f"match 10: days => {IMPORTED} _ => not {IMPORTED}",
        imports=[IMPORTED],
    )
    outputs = {"trigger": "holds", "duty": "not_holds"}
    _, dependencies, _ = replayed(rules, outputs, {"days": 10})
    assert dependencies == {"trigger": True, "duty": False}
    assert not boundary_matters(rules, outputs, days=10)


@pytest.mark.parametrize("local_fact", [True, False])
def test_only_the_replayed_branch_can_read_a_dropped_judgment(local_fact):
    rules = rules_for("if days <= 30: 5 else: middle", dtype="Decimal")
    rules["trigger"] = rule(
        "trigger", "imported_days >= days", imports=["imported_days"]
    )
    rules["middle"] = rule(
        "middle",
        "if local_fact: imported_high else: if trigger: 7 else: 8",
        "Decimal",
        ["imported_high"],
    )
    outputs = {"trigger": "holds", "middle": 7, "duty": 5}
    assert (
        boundary_matters(rules, outputs, days=30, local_fact=local_fact) is local_fact
    )


@pytest.mark.parametrize(
    "expression",
    [
        f"{IMPORTED} and true",
        f"{IMPORTED} or false",
        f"true and {IMPORTED}",
        f"false or {IMPORTED}",
    ],
)
def test_rulespec_boolean_literals_do_not_add_replay_reads(expression):
    rules = rules_for("trigger and days <= 30")
    rules["trigger"] = rule("trigger", expression, imports=[IMPORTED])
    outputs = {"trigger": "holds", "duty": "holds"}
    assert boundary_matters(rules, outputs, days=30)


def test_the_final_settlement_pass_bridges_the_original_assertion():
    # The import blocks the formula before it can reach the unvalued local rule.
    # The case can bridge its assertion on the last pass, but replay cannot hold it.
    rules = rules_for("trigger and days <= 30")
    rules["trigger"] = rule("trigger", f"{IMPORTED} and missing", imports=[IMPORTED])
    rules["missing"] = rule("missing", "absent_fact")
    outputs = {"trigger": "holds", "duty": "holds"}
    _, dependencies, execution = replayed(rules, outputs, {"days": 30})
    assert dependencies == {"trigger": True, "duty": True}
    assert c._formula_execution_boolean_value(execution) is True
    assert not boundary_matters(rules, outputs, days=30)
