"""An asserted judgment bridges an imported output as a boolean.

A rule whose formula reads an output of another module has no value the checker
can compute, so it takes the value the case asserts. RuleSpec writes a judgment
as ``holds`` or ``not_holds``, and the formula operators evaluate neither string.
"""

import hashlib
import json
from decimal import Decimal
from functools import partial
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness as c
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

IMPORTED = "imported_status"
EXTRACT_NUMERIC_OCCURRENCES = partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
)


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
            "inputs": [
                {"name": name}
                for name in ("provider_fact", "days", "amount", "disabled")
            ],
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


def resolved(rules, outputs, *, local_module=None, **inputs):
    return c._case_asserted_dependency_environment(
        rules,
        {
            "name": "case",
            "period": "2027-01",
            "input": {"local_fact": True, "other": True, **inputs},
            "output": outputs,
        },
        formula_environment={},
        bridged_judgments={},
        local_module=local_module,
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
@pytest.mark.parametrize("import_first", [False, True])
@given(missing_fact=st.sampled_from(["missing_fact", "unreported", "unset_fact"]))
def test_a_judgment_blocked_by_a_missing_fact_is_not_bridged(
    trigger, import_first, missing_fact
):
    rules = rules_for("trigger and other")
    operands = (IMPORTED, missing_fact) if import_first else (missing_fact, IMPORTED)
    formula = " and ".join(operands)
    rules["trigger"] = rule("trigger", formula, imports=[IMPORTED])
    expected = {"trigger": trigger} if import_first else {}
    assert resolved(rules, {"trigger": trigger, "duty": trigger}) == expected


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
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])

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
                imported_input_reads=imported_input_reads,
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
        ("us:statutes/9/9#trigger", "us:statutes/9/9#duty", False),
        ("us:statutes/9/9#trigger", "us:statutes/2/2#duty", False),
        ("us:statutes/9/9#trigger", "duty", False),
        ("trigger", "us:statutes/2/2#duty", False),
    ],
)
def test_a_judgment_is_bridged_only_with_assertions_for_its_module(
    trigger_key, duty_key, bridged
):
    # Assertions match a rule by the name after "#", so without this check
    # another module's "trigger" would stand in for this module's.
    rules = rules_for("trigger and other")
    found = resolved(
        rules, {trigger_key: "holds", duty_key: "holds"}, local_module="us:statutes/2/2"
    )
    expected = {"trigger": True, "duty": True} if bridged else {"trigger": "holds"}
    assert found == expected


def test_an_assertion_for_a_rule_of_no_interest_does_not_count():
    rules = rules_for("trigger and other")
    outputs = {
        "us:statutes/2/2#trigger": "holds",
        "us:statutes/2/2#duty": "holds",
        "us:statutes/9/9#unrelated": "holds",
    }
    assert resolved(rules, outputs, local_module="us:statutes/2/2") == {
        "trigger": True,
        "duty": True,
    }


@pytest.mark.parametrize("as_row", [False, True], ids=["scalar", "singleton-row"])
@given(foreign_section=st.integers(min_value=3, max_value=1000))
@settings(max_examples=10, deadline=None)
def test_foreign_assertions_do_not_prove_a_local_exception(as_row, foreign_section):
    citation = "us/statute/2/2"
    local_module = "us:statutes/2/2"
    source = "A household is eligible unless disabled."
    branches = c.recognize_source_structure(source, corpus_citation_path=citation)
    rules = rules_for("trigger and not disabled")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])

    def case(module, disabled):
        inputs = {"local_fact": True, "disabled": disabled}
        outputs = {
            f"{module}#trigger": "holds",
            f"{module}#duty": "not_holds" if disabled else "holds",
        }
        return {
            "period": "2027-01-01",
            "input": inputs,
            "output": {name: [value] for name, value in outputs.items()}
            if as_row
            else outputs,
            **({"tables": {"Case": [inputs]}} if as_row else {}),
        }

    def issues(pair_module):
        return c._companion_test_issues(
            rules,
            parameter_rules={},
            principal_rule_paths={"duty": {branch.path for branch in branches}},
            principal_formula_clause_rules={},
            formula_branches=(),
            branches=branches,
            source_text=source,
            corpus_citation_path=citation,
            deferred_paths=set(),
            test_cases=[
                case(local_module, False),
                case(pair_module, False),
                case(pair_module, True),
            ],
            extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
            numeric_value_is_grounded=numeric_value_is_grounded,
            formula_environment={},
            source_bound_constant_occurrences={},
            declared_input_names={"local_fact", "disabled"},
            imported_input_reads=imported_input_reads,
        )

    def missing_pair(module):
        return any(
            getattr(issue, "check", None) == c.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
            for issue in issues(module)
        )

    assert missing_pair(f"us:statutes/2/{foreign_section}")
    assert not missing_pair(local_module)


# --- replays with a changed input -------------------------------------------
#
# To see whether a boundary or a fractional amount matters, the checker changes
# one input and replays the case without its assertions. The replay keeps a
# bridged judgment while its reads stay fixed. An unresolved replay loses
# credit when it reads a judgment the replay had to drop.


def replayed(rules, outputs, inputs, *, bridged_judgments=None):
    case = {
        "name": "case",
        "period": "2027-01",
        "input": {"local_fact": True, **inputs},
        "output": outputs,
    }
    dependencies = c._case_asserted_dependency_environment(
        rules,
        case,
        formula_environment={},
        bridged_judgments={} if bridged_judgments is None else bridged_judgments,
    )
    execution = c._case_formula_execution(
        rules["duty"],
        case,
        formula_environment={},
        dependency_environment=dependencies,
    )
    return case, dependencies, execution


def boundary_matters(rules, outputs, *, controller=None, include_main=False, **inputs):
    imported_input_reads = provider_input_reads(rules)
    case, _, _ = replayed(rules, outputs, inputs)
    for dependencies, held_judgments in c._case_asserted_replay_environments(
        rules, case, formula_environment={}, allow_judgment_bridges=True
    ):
        if not held_judgments and not include_main:
            continue
        root_execution = c._case_formula_execution(
            rules["duty"],
            case,
            formula_environment={},
            dependency_environment=dependencies,
        )
        execution = c._case_formula_execution(
            rules[controller or "duty"],
            case,
            formula_environment={},
            dependency_environment=dependencies,
        )
        if execution is None or root_execution is None:
            continue
        if c._boundary_case_changes_formula_effect(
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
            held_judgments=held_judgments,
            source_interval=None,
            source_boolean_polarity=0,
            root_rule=rules["duty"],
            root_execution=root_execution,
        ):
            return True
    return False


def fraction_matters(rules, outputs, *, provider_exports=None, operand=None, **inputs):
    imported_input_reads = provider_input_reads(rules, exports=provider_exports)
    held_judgments = {}
    case, dependencies, execution = replayed(
        rules, outputs, inputs, bridged_judgments=held_judgments
    )
    return c._fractional_input_materially_affects_operand(
        case,
        operand or "unused_operand",
        evaluation_environment=dependencies,
        operand_value=dependencies[operand] if operand else 0.0,
        rule=rules["duty"],
        execution=execution,
        principal_rules=rules,
        formula_environment={},
        dependency_names=set(dependencies),
        imported_input_reads=imported_input_reads,
        held_judgments=held_judgments,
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
    # Main already credits the loss of a raw Boolean import assertion.
    assert boundary_matters(
        rules, outputs, days=30, other=other, include_main=True
    ) is (not as_text or (trigger and not other))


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
    # Main already credits the loss of a raw Boolean import assertion.
    assert boundary_matters(
        rules, outputs, days=30, other=other, include_main=True
    ) is (not as_text or (trigger and not other))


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
    rules = rules_for("floor(operand)", dtype="Integer")
    rules["operand"] = rule(
        "operand", "if trigger and (amount >= 30.5 or other): 5.5 else: 7.5", "Decimal"
    )
    operand = 5.5 if trigger else 7.5
    outputs = {
        "trigger": written(trigger, as_text),
        "operand": operand,
        "duty": int(operand),
    }
    matters = fraction_matters(
        rules, outputs, operand="operand", amount=30.5, other=other
    )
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
    assert boundary_matters(
        rules, {"low": 5, "high": 7, "duty": 5}, days=30, include_main=True
    )


def assert_literal_import_boundary(dtype, asserted, *, expected_dependencies, credit):
    """Check dependencies, replay, and the source witness for a fixed import."""

    imported_amount = "imported_amount"
    guard_fallback = {"Judgment": "false", "String": '"fallback"'}.get(dtype, "0")
    duty_fallback = "false" if dtype == "Judgment" else "amount"
    rules = {
        "amount": rule(
            "amount",
            f"if true: {imported_amount} else: {guard_fallback}",
            dtype,
            [imported_amount],
        ),
        "duty": rule("duty", f"if income <= 100: amount else: {duty_fallback}", dtype),
    }
    provider_formula = "true" if dtype == "Judgment" else json.dumps(asserted)
    imported_input_reads = provider_input_reads(
        rules, exports=[rule(imported_amount, provider_formula, dtype)]
    )
    case = {
        "name": "fixed import at the boundary",
        "period": "2027-01",
        "input": {"income": 100},
        "output": {"amount": asserted, "duty": asserted},
    }
    bridged = {}
    dependencies = c._case_asserted_dependency_environment(
        rules, case, formula_environment={}, bridged_judgments=bridged
    )
    assert dependencies == expected_dependencies
    execution = c._case_formula_execution(
        rules["duty"],
        case,
        formula_environment={},
        dependency_environment=dependencies,
    )
    effect = c._boundary_case_changes_formula_effect(
        rules["duty"],
        case,
        input_key="income",
        selector_names={"income"},
        boundary_value=100.0,
        execution=execution,
        principal_rules=rules,
        dependency_names=set(dependencies),
        formula_environment={},
        held_judgments=bridged,
        imported_input_reads=imported_input_reads,
        source_interval=None,
        source_boolean_polarity=0,
    )
    assert effect is credit
    assert bool(income_boundary_witnesses(rules, case, imported_input_reads)) is credit


def income_boundary_witnesses(rules, case, imported_input_reads):
    text = "B.(1) The credit applies when income is at most 100 dollars."
    branch = c.SourceStructureBranch(
        ("b", "1"), "paragraph", "B.(1)", text, 0, len(text)
    )
    boundary = next(
        item for item in EXTRACT_NUMERIC_OCCURRENCES(text) if item.value == 100
    )
    return c._branch_boundary_test_witnesses(
        branch,
        boundary,
        principal_rules=rules,
        principal_rule_paths={"duty": {branch.path}},
        asserted_by_rule={"duty": [case]},
        numeric_value_is_grounded=numeric_value_is_grounded,
        imported_input_reads=imported_input_reads,
        extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
    )


@pytest.mark.parametrize(
    ("dtype", "asserted"),
    [("Decimal", 5), ("Money", 5), ("Integer", 5), ("Rate", 5), ("String", "fixed")],
    ids=["decimal", "money", "integer", "rate", "string"],
)
def test_literal_guarded_import_stays_unresolved_for_non_judgments(dtype, asserted):
    assert_literal_import_boundary(
        dtype, asserted, expected_dependencies={}, credit=False
    )
    assert_literal_import_boundary(
        "Judgment",
        "holds",
        expected_dependencies={"amount": True, "duty": True},
        credit=True,
    )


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
    assert boundary_matters(
        rules, {"trigger": "holds", "duty": 5}, days=30, include_main=True
    )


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
    assert boundary_matters(rules, outputs, days=30, include_main=True)


@pytest.mark.parametrize("as_row", [False, True], ids=["scalar", "singleton-row"])
def test_a_selector_pair_does_not_swap_in_the_other_case_judgment(as_row):
    # The two cases assert the trigger opposite ways, and the duty reads it
    # only through an amount. In the first case's world the amount is 100, so
    # turning "showing" off there changes nothing. In the second case's world
    # the amount is 0, so turning "showing" on does change the duty.
    rules = rules_for("amount > 50 or showing")
    rules["amount"] = rule("amount", "if trigger: 100 else: 0", "Decimal")
    imported_input_reads = provider_input_reads(rules)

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
            imported_input_reads=imported_input_reads,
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
    held_judgments = {}
    case, dependencies, execution = replayed(
        rules, outputs, {key: 10}, bridged_judgments=held_judgments
    )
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
        held_judgments=held_judgments,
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
def test_unresolved_replayed_branches_keep_only_main_credit(local_fact):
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
    assert not boundary_matters(rules, outputs, days=30, local_fact=local_fact)
    assert boundary_matters(
        rules, outputs, days=30, local_fact=local_fact, include_main=True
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


def test_the_final_settlement_pass_keeps_the_original_assertion_out_of_replay():
    # The import blocks the formula before it can reach the unvalued local rule.
    # The original assertion remains available as text, with no judgment to hold.
    rules = rules_for("trigger and days <= 30")
    rules["trigger"] = rule("trigger", f"{IMPORTED} and missing", imports=[IMPORTED])
    rules["missing"] = rule("missing", "absent_fact")
    outputs = {"trigger": "holds", "duty": "holds"}
    case, dependencies, execution = replayed(rules, outputs, {"days": 30})
    assert list(
        c._case_asserted_replay_environments(
            rules, case, formula_environment={}, allow_judgment_bridges=True
        )
    ) == [({"trigger": "holds"}, {})]
    assert dependencies == {"trigger": "holds"}
    assert c._formula_execution_boolean_value(execution) is None
    assert not boundary_matters(rules, outputs, days=30)


@pytest.mark.parametrize("first", ["inner", "outer"])
@pytest.mark.parametrize(
    "local_read", ["asserted", "unasserted_rule", "unreported_fact"]
)
@pytest.mark.parametrize("inner_value", [True, False], ids=["holds", "not_holds"])
def test_a_chained_bridge_requires_a_resolved_local_read(
    first, local_read, inner_value
):
    rules = {
        name: rule(name, f"{IMPORTED} and {dependency}", imports=[IMPORTED])
        for name, dependency in [("inner", "local_rule"), ("outer", "inner")]
    }
    rules = {first: rules[first], **rules}
    if local_read != "unreported_fact":
        rules["local_rule"] = rule("local_rule", "local_fact")
    gate = "outer" if inner_value else "not outer"
    rules["duty"] = rule("duty", f"{gate} and not disabled")
    assertion = written(inner_value, as_text=True)
    cases = []
    for disabled, duty in [(False, "holds"), (True, "not_holds")]:
        outputs = {"inner": assertion, "outer": assertion, "duty": duty}
        if local_read == "asserted":
            outputs["local_rule"] = assertion
        case = {
            "period": "2027-01-01",
            "input": {"local_fact": inner_value, "disabled": disabled},
            "output": outputs,
        }
        cases.append(case)
        bridged = {}
        dependencies = c._case_asserted_dependency_environment(
            rules, case, formula_environment={}, bridged_judgments=bridged
        )
        if local_read == "asserted":
            assert set(bridged) == {"inner", "outer"}
        else:
            assert dependencies == {"inner": assertion, "outer": assertion}
            assert not bridged

    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    witnesses = c._toggled_formula_boolean_selectors(
        rules,
        asserted_by_rule={"duty": cases},
        formula_environment={},
        imported_input_reads=imported_input_reads,
    )
    assert {witness.active_value for witness in witnesses} == (
        {True, False} if local_read == "asserted" else set()
    )


@given(local_depth=st.integers(min_value=1, max_value=6))
@example(local_depth=1)
def test_a_judgment_with_unresolved_local_rules_cannot_prove_a_selector(local_depth):
    rules = rules_for("not trigger and not disabled")
    rules["trigger"] = rule("trigger", f"{IMPORTED} and local_rule", imports=[IMPORTED])
    local_names = ["local_rule", *(f"local_rule_{i}" for i in range(1, local_depth))]
    for name, dependency in zip(local_names, [*local_names[1:], "unreported"]):
        rules[name] = rule(name, dependency)
    cases = [
        {
            "period": "2027-01-01",
            "input": {"disabled": disabled},
            "output": {"trigger": "not_holds", "duty": duty},
        }
        for disabled, duty in [(False, "holds"), (True, "not_holds")]
    ]
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    assert not c._toggled_formula_boolean_selectors(
        rules,
        asserted_by_rule={"duty": cases},
        formula_environment={},
        imported_input_reads=imported_input_reads,
    )


def test_a_boundary_cannot_gain_credit_by_losing_an_imported_amount():
    rules = rules_for("if middle == 1: amount else: amount", dtype="Decimal")
    rules["middle"] = rule(
        "middle", "if income <= 100 and trigger: 1 else: 2", "Integer"
    )
    rules["amount"] = rule("amount", "imported_amount", "Decimal", ["imported_amount"])
    imported_input_reads = provider_input_reads(
        rules,
        exports=[rule(IMPORTED, "true"), rule("imported_amount", "5", "Decimal")],
    )
    case = {
        "name": "invariant imported amount at the income boundary",
        "period": "2027-01",
        "input": {"income": 100, "local_fact": True},
        "output": {"trigger": "holds", "middle": 1, "amount": 5, "duty": 5},
    }
    assert not income_boundary_witnesses(rules, case, imported_input_reads)


@pytest.mark.parametrize(
    "condition",
    ["false and income <= 100", "income <= 100 or true"],
    ids=["unreached-comparison", "masked-comparison"],
)
@given(scale=st.integers(min_value=1, max_value=10))
@settings(max_examples=10)
def test_bridged_boundary_ignores_output_changes_outside_the_comparison(
    condition, scale
):
    ordinary_branch, alternative_branch = (
        ("0", f"income * {scale}")
        if condition.startswith("false")
        else (f"income * {scale}", "0")
    )
    rules = rules_for(
        f"if trigger: (if {condition}: {ordinary_branch} "
        f"else: {alternative_branch}) else: 0",
        dtype="Decimal",
    )
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100, "local_fact": True},
        "output": {"trigger": "holds", "duty": 100 * scale},
    }
    assert not income_boundary_witnesses(rules, case, imported_input_reads)


@pytest.mark.parametrize("scale", [0, 1])
def test_bridged_boundary_comparison_must_change_the_root_through_its_controller(scale):
    rules = rules_for(f"if trigger: income + middle * {scale} else: 0", dtype="Decimal")
    rules["middle"] = rule("middle", "if income <= 100: 1 else: 2", "Decimal")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100, "local_fact": True},
        "output": {"trigger": "holds", "middle": 1, "duty": 100 + scale},
    }
    assert bool(income_boundary_witnesses(rules, case, imported_input_reads)) is bool(
        scale
    )


@given(scale=st.integers(min_value=1, max_value=10))
@settings(max_examples=10)
@example(scale=1)
def test_bridged_boundary_requires_the_comparison_to_be_reached_in_replay(scale):
    rules = rules_for(
        f"if trigger: (if income == 100: (if income <= 100: {scale} "
        f"else: {2 * scale}) else: {3 * scale}) else: 0",
        dtype="Decimal",
    )
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100, "local_fact": True},
        "output": {"trigger": "holds", "duty": scale},
    }
    assert not income_boundary_witnesses(rules, case, imported_input_reads)


def test_bridged_boundary_requires_the_comparison_to_matter_in_replay():
    rules = rules_for("trigger and (income <= 100 and income == 100)")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100, "local_fact": True},
        "output": {"trigger": "holds", "duty": "holds"},
    }
    assert not income_boundary_witnesses(rules, case, imported_input_reads)


def test_bridged_boundary_requires_the_comparison_to_affect_the_root_in_replay():
    rules = rules_for(
        "if trigger: (if income == 100: middle else: 3) else: 0", dtype="Decimal"
    )
    rules["middle"] = rule("middle", "if income <= 100: 1 else: 2", "Decimal")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100, "local_fact": True},
        "output": {"trigger": "holds", "middle": 1, "duty": 1},
    }
    assert not income_boundary_witnesses(rules, case, imported_input_reads)


def test_adjacent_boundary_can_restore_a_held_judgment():
    rules = rules_for("if middle: (if trigger: 1 else: 0) else: 2", dtype="Integer")
    rules["middle"] = rule("middle", "income <= 100")
    rules["trigger"] = rule("trigger", f"{IMPORTED} and middle", imports=[IMPORTED])
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100},
        "output": {"middle": "holds", "trigger": "holds", "duty": 1},
    }
    # At 101 the root needs no trigger, but forcing middle true restores the
    # trigger's original reads and lets it determine the root again.
    assert income_boundary_witnesses(rules, case, imported_input_reads) == {
        ("duty", f"case:{id(case)}")
    }


def test_bridge_replay_cannot_attribute_a_chained_comparison_to_one_bound():
    boundary = next(
        item
        for item in EXTRACT_NUMERIC_OCCURRENCES("at most 100 dollars")
        if item.value == 100
    )
    kwargs = dict(
        allow_complement_relation=False,
        input_names={"income"},
        boundary_names=set(),
        boundary=boundary,
        formula_environment={"income": 100},
        source_interval=None,
        extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    chain = "99 < income <= 100"
    assert c._formula_text_has_boundary_comparison(chain, **kwargs)
    assert not c._formula_text_has_boundary_comparison(
        chain, comparison_replay=lambda _: True, **kwargs
    )


def test_a_fraction_cannot_gain_credit_from_the_trace_of_an_invariant_operand():
    rules = rules_for(
        "if income >= 100.5 and trigger: floor(5.5) else: floor(5.5)", dtype="Decimal"
    )
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "name": "same fractional operand in each income arm",
        "period": "2027-01",
        "input": {"income": 100.5, "local_fact": True},
        "output": {"trigger": "holds", "duty": 5},
    }
    assert not c._fractional_rounding_case_witnesses(
        "duty",
        rules["duty"],
        principal_rules=rules,
        parameter_rules={},
        asserted_by_rule={"duty": [case]},
        direction="downward",
        formula_environment={},
        source_formula_branches=(),
        rounding_refers_to_result=True,
        require_clause_binding=False,
        extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
        numeric_value_is_grounded=numeric_value_is_grounded,
        imported_input_reads=imported_input_reads,
    )


def test_unrelated_judgment_does_not_remove_boolean_selector_credit():
    rules = rules_for("showing and amount > 0")
    rules["amount"] = rule("amount", "if showing: 5 else: 0", "Decimal")
    cases = [
        {
            "period": "2027-01-01",
            "input": {"local_fact": True, "showing": showing},
            "output": {"trigger": judgment, "amount": amount, "duty": judgment},
        }
        for showing, amount, judgment in [(False, 0, "not_holds"), (True, 5, "holds")]
    ]
    # The amount follows from showing, so the same-input intervention can use
    # it in either direction regardless of the unrelated trigger assertion.
    assert {
        witness.active_value
        for witness in c._toggled_formula_boolean_selectors(
            rules,
            asserted_by_rule={"duty": cases},
            formula_environment={},
        )
        if witness.rule_name == "duty" and witness.selector_name == "showing"
    } == {False, True}


def test_unrelated_judgment_does_not_remove_numeric_selector_credit():
    rules = rules_for("days < 10")
    cases = [
        {
            "period": "2027-01-01",
            "input": {"local_fact": True, "days": days},
            "output": {"trigger": judgment, "duty": judgment},
        }
        for days, judgment in [(9, "holds"), (10, "not_holds")]
    ]
    assert {
        witness.numeric_transition
        for witness in c._toggled_formula_numeric_selectors(
            rules,
            asserted_by_rule={"duty": cases},
            formula_environment={},
        )
        if witness.rule_name == "duty" and witness.selector_name == "days"
    } == {(9.0, 10.0), (10.0, 9.0)}


def test_numeric_selector_cannot_inherit_a_change_from_an_opaque_amount():
    rules = rules_for("(days < 0 or trigger) and amount > 50")
    rules["amount"] = rule("amount", "imported_amount", "Decimal", ["imported_amount"])
    cases = [
        {
            "period": "2027-01-01",
            "input": {"local_fact": True, "days": days},
            "output": {"trigger": "holds", "amount": amount, "duty": duty},
        }
        for days, amount, duty in [(9, 0, "not_holds"), (10, 100, "holds")]
    ]
    # The judgment is fixed and the comparison on days stays false. Only the
    # change in an assertion-backed amount explains the two asserted results.
    assert not c._toggled_formula_numeric_selectors(
        rules,
        asserted_by_rule={"duty": cases},
        formula_environment={},
    )


def test_a_bridged_boundary_requires_the_asserted_root_output():
    rules = rules_for("trigger and income <= 100")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100, "local_fact": True},
        "output": {"trigger": "holds", "duty": "not_holds"},
    }
    assert not income_boundary_witnesses(rules, case, imported_input_reads)


def test_boolean_selector_cannot_inherit_a_change_from_an_opaque_amount():
    rules = rules_for("trigger and (showing or not showing) and amount > 50")
    rules["amount"] = rule("amount", "imported_amount", "Decimal", ["imported_amount"])
    cases = [
        {
            "period": "2027-01-01",
            "input": {"local_fact": True, "showing": showing},
            "output": {"trigger": "holds", "amount": amount, "duty": duty},
        }
        for showing, amount, duty in [(False, 0, "not_holds"), (True, 100, "holds")]
    ]
    # Changing showing alone leaves the result fixed. Reusing the other case's
    # asserted amount would incorrectly make both interventions look effective.
    assert not c._toggled_formula_boolean_selectors(
        rules,
        asserted_by_rule={"duty": cases},
        formula_environment={},
    )


@pytest.mark.parametrize(
    "alternative",
    ["count == 1 and marker > 0", "match 0: marker => false _ => true"],
    ids=["mixed-numeric-equality", "match-pattern"],
)
@given(income=st.integers(min_value=1, max_value=1000))
@example(income=1)
@settings(max_examples=10, deadline=None, derandomize=True)
def test_boolean_selector_cannot_freeze_a_dependency_read_by_the_replay(
    alternative, income
):
    rules = rules_for(f"if trigger and not disabled: true else: {alternative}")
    rules["disabled"] = rule("disabled", "income < 0")
    rules["marker"] = rule("marker", "if disabled: income + 1 else: 0", "Integer")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    cases = [
        {
            "period": "2027-01-01",
            "input": {"local_fact": True, "income": amount, "count": Decimal("1.0")},
            "output": {
                "trigger": "holds",
                "disabled": disabled,
                "marker": 0,
                "duty": "not_holds" if disabled else "holds",
            },
        }
        for amount, disabled in [(income, False), (-1, True)]
    ]
    intervened = {**rules, "disabled": rule("disabled", "true")}
    actual = c._case_dependency_environment(
        intervened,
        cases[0],
        formula_environment={IMPORTED: True},
        require_asserted_value=False,
    )
    assert actual["marker"] == income + 1
    assert actual["duty"] is True
    assert {
        witness.active_value
        for witness in c._toggled_formula_boolean_selectors(
            rules,
            asserted_by_rule={"duty": cases},
            formula_environment={},
            imported_input_reads=imported_input_reads,
        )
        if witness.rule_name == "duty" and witness.selector_name == "disabled"
    } == {False}


@pytest.mark.parametrize(
    ("alternative", "ordinary"),
    [
        ("hardship and marker > 0", True),
        ("not hardship or max(marker + 1, marker) > 0 and hardship", False),
    ],
    ids=["and", "or"],
)
def test_boolean_selector_can_freeze_a_short_circuited_dependency(
    alternative, ordinary
):
    usual = "true" if ordinary else "false"
    rules = rules_for(f"if trigger and not disabled: {usual} else: {alternative}")
    rules["disabled"] = rule("disabled", "income < 0")
    rules["marker"] = rule("marker", "if disabled: income + 1 else: 0", "Integer")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    cases = [
        {
            "period": "2027-01-01",
            "input": {"local_fact": True, "income": income, "hardship": False},
            "output": {
                "trigger": "holds",
                "disabled": disabled,
                "marker": 0,
                "duty": "holds" if ordinary != disabled else "not_holds",
            },
        }
        for income, disabled in [(1, False), (-1, True)]
    ]
    assert {
        witness.active_value
        for witness in c._toggled_formula_boolean_selectors(
            rules,
            asserted_by_rule={"duty": cases},
            formula_environment={},
            imported_input_reads=imported_input_reads,
        )
        if witness.rule_name == "duty" and witness.selector_name == "disabled"
    } == {False, True}


@pytest.mark.parametrize(
    ("alternative", "ordinary"),
    [
        ("hardship and (if marker > 0: true else: false)", True),
        ("hardship and (match marker: 1 => true _ => false)", True),
        ("hardship and (match status: marker => true _ => false)", True),
        ("not hardship or (if marker > 0: false else: true)", False),
        (
            "hardship and (if (if marker > 0: true else: false): true else: false)",
            True,
        ),
        (
            "if hardship and (if marker > 0: true else: false): true else: false",
            True,
        ),
        ("hardship and (if true: marker > 0 else: false)", True),
        (
            "match hardship and (if marker > 0: true else: false): true => true _ => false",
            True,
        ),
    ],
    ids=[
        "embedded-if-and",
        "embedded-match-selector-and",
        "embedded-match-pattern-and",
        "embedded-if-or",
        "nested-embedded-if-and",
        "outer-if-condition-embedded-if",
        "embedded-if-chosen-arm-read",
        "outer-match-selector-embedded-if",
    ],
)
@pytest.mark.parametrize("hardship", [False, True], ids=["skipped", "reached"])
def test_boolean_selector_tracks_reads_for_embedded_branches(
    alternative, ordinary, hardship
):
    usual = "true" if ordinary else "false"
    rules = rules_for(f"if trigger and not disabled: {usual} else: {alternative}")
    rules["disabled"] = rule("disabled", "income < 0")
    rules["marker"] = rule("marker", "if disabled: income + 1 else: 0", "Integer")
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    cases = [
        {
            "period": "2027-01-01",
            "input": {
                "local_fact": True,
                "income": income,
                "hardship": hardship,
                "status": 1,
            },
            "output": {
                "trigger": "holds",
                "disabled": disabled,
                "marker": 0,
                "duty": "holds" if ordinary != disabled else "not_holds",
            },
        }
        for income, disabled in [(1, False), (-1, True)]
    ]
    assert {
        witness.active_value
        for witness in c._toggled_formula_boolean_selectors(
            rules,
            asserted_by_rule={"duty": cases},
            formula_environment={},
            imported_input_reads=imported_input_reads,
        )
        if witness.rule_name == "duty" and witness.selector_name == "disabled"
    } == ({False} if hardship else {False, True})


@pytest.mark.parametrize("hardship", [False, True], ids=["skipped", "reached"])
def test_deferred_callee_branch_records_reads_only_when_reached(hardship):
    duty = rule(
        "duty",
        "not disabled or (hardship and (if marker > 0: min else: max)(1, 0) == 0)",
    )
    marker = rule("marker", "if disabled: income + 1 else: 0", "Integer")
    case = {
        "period": "2027-01-01",
        "input": {"income": 1, "hardship": hardship},
        "output": {"disabled": False, "marker": 0, "duty": "holds"},
    }
    execution = c._case_formula_execution_with_boolean_selector(
        duty,
        case,
        selector_name="disabled",
        selector_value=True,
        formula_environment={},
        dependency_environment={"disabled": False, "marker": 0},
        frozen_dependency_rules={"marker": marker},
    )
    if hardship:
        assert execution is None
    else:
        assert execution is not None
        assert execution.evaluated_value == ("bool", "False")


@pytest.mark.parametrize("provider", ["constant", "reads-selector", "unknown"])
@settings(max_examples=10, deadline=None, derandomize=True)
@given(limit=st.integers(min_value=2, max_value=1000))
def test_boolean_selector_cannot_freeze_a_dependent_judgment(provider, limit):
    trigger_formula = f"{IMPORTED} and disabled" if provider == "constant" else IMPORTED
    rules = {
        "trigger": rule("trigger", trigger_formula, imports=[IMPORTED]),
        "supplement": rule("supplement", "if trigger: 1 else: 0", "Decimal"),
        "amount": rule(
            "amount", "if disabled: base_amount else: base_amount + 1", "Decimal"
        ),
        "duty": rule("duty", f"(not disabled or supplement > 0) and amount >= {limit}"),
    }
    cases = [
        {
            "period": "2027-01-01",
            "input": {"base_amount": limit - 1, "disabled": disabled},
            "output": {
                "trigger": "holds" if disabled else "not_holds",
                "supplement": int(disabled),
                "amount": limit - int(disabled),
                "duty": "not_holds" if disabled else "holds",
            },
        }
        for disabled in (False, True)
    ]
    imported_input_reads = None
    if provider != "unknown":
        provider_formula = "true" if provider == "constant" else "disabled"
        imported_input_reads = provider_input_reads(
            rules, exports=[rule(IMPORTED, provider_formula)]
        )

    # In either provider model, disabling the household enables the supplement.
    # With sufficient base amount the household is eligible while disabled.
    enough = {"period": "2027-01-01", "input": {"base_amount": limit, "disabled": True}}
    actual = c._case_dependency_environment(
        rules,
        enough,
        formula_environment={IMPORTED: True},
        require_asserted_value=False,
    )
    assert actual["duty"] is True
    citation = "us/statute/2/2"
    source = "A household is eligible unless disabled."
    branches = c.recognize_source_structure(source, corpus_citation_path=citation)
    selector_witnesses = c._toggled_formula_boolean_selectors
    found = set()

    def observe(*args, **kwargs):
        witnesses = selector_witnesses(*args, **kwargs)
        found.update(witnesses)
        return witnesses

    with patch.object(c, "_toggled_formula_boolean_selectors", observe):
        issues = c._companion_test_issues(
            rules,
            parameter_rules={},
            principal_rule_paths={"duty": {branch.path for branch in branches}},
            principal_formula_clause_rules={},
            formula_branches=(),
            branches=branches,
            source_text=source,
            corpus_citation_path=citation,
            deferred_paths=set(),
            test_cases=cases,
            extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
            numeric_value_is_grounded=numeric_value_is_grounded,
            formula_environment={},
            source_bound_constant_occurrences={},
            declared_input_names={"base_amount", "disabled"},
            imported_input_reads=imported_input_reads,
        )
    assert not any(
        witness.rule_name == "duty" and witness.selector_name == "disabled"
        for witness in found
    )
    assert any(
        getattr(issue, "check", None) == c.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        for issue in issues
    )


def test_nonapplicability_witnesses_keep_main_dependency_resolution():
    citation = "us/statute/1/1"
    text = "Paragraph (2) shall not apply."
    branch = c.SourceStructureBranch(("1",), "paragraph", "(1)", text, 0, len(text))
    rules = rules_for("not trigger")
    rules["duty"]["metadata"] = {
        "proof": {
            "atoms": [
                {
                    "path": "versions[0].formula",
                    "kind": "exception",
                    "source": {"corpus_citation_path": citation, "excerpt": text},
                }
            ]
        }
    }
    case = {
        "period": "2027-01-01",
        "input": {"local_fact": True},
        "output": {"trigger": "holds", "duty": "not_holds"},
    }
    assert not c._unconditional_nonapplicability_witnesses(
        branch,
        corpus_citation_path=citation,
        principal_rules=rules,
        principal_rule_paths={"duty": {branch.path}},
        asserted_by_rule={"duty": [case]},
        formula_environment={},
    )


@pytest.mark.parametrize(
    ("formula", "duty", "dtype", "require_clause_binding"),
    [
        (
            "if income >= 100.5 and trigger: floor(income) else: floor(100.5)",
            100,
            "Decimal",
            False,
        ),
        ("if trigger: floor(income) else: 0", 101, "Decimal", False),
        (
            "if trigger: (local_fact or floor(income) > 1) else: false",
            True,
            "Judgment",
            False,
        ),
        ("if trigger: floor(income) else: 0", 100, "Decimal", True),
    ],
    ids=[
        "inactive-operand",
        "wrong-root-assertion",
        "lazy-nested-operand",
        "shared-allocation",
    ],
)
def test_bridged_rounding_needs_an_unambiguous_reached_call(
    formula, duty, dtype, require_clause_binding
):
    rules = rules_for(formula, dtype=dtype)
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    case = {
        "period": "2027-01-01",
        "input": {"income": 100.5, "local_fact": True},
        "output": {"trigger": "holds", "duty": duty},
    }
    assert not c._fractional_rounding_case_witnesses(
        "duty",
        rules["duty"],
        principal_rules=rules,
        parameter_rules={},
        asserted_by_rule={"duty": [case]},
        direction="downward",
        formula_environment={},
        source_formula_branches=(),
        rounding_refers_to_result=False,
        require_clause_binding=require_clause_binding,
        extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
        numeric_value_is_grounded=numeric_value_is_grounded,
        imported_input_reads=imported_input_reads,
    )


@pytest.mark.parametrize("shared_check", ["paired-exceptions", "rounding"])
def test_judgment_bridge_does_not_enter_a_shared_witness_allocation(
    monkeypatch, shared_check
):
    if shared_check == "paired-exceptions":
        helper_name = "_toggled_formula_boolean_selectors"
        clauses = (
            "(a) A household is eligible unless disabled.",
            "(b) A household receives benefits unless disabled.",
        )
        rules = rules_for("trigger and not disabled")
        cases = [
            {
                "period": "2027-01-01",
                "input": {"local_fact": True, "disabled": disabled},
                "output": {"trigger": "holds", "duty": duty},
            }
            for disabled, duty in [(False, "holds"), (True, "not_holds")]
        ]
    else:
        helper_name = "_fractional_rounding_case_witnesses"
        clauses = (
            "(a) Round down the adjusted income.",
            "(b) Round down the total income.",
        )
        rules = rules_for("if trigger: floor(income) else: 0", dtype="Decimal")
        cases = [
            {
                "period": "2027-01-01",
                "input": {"local_fact": True, "income": 100.5},
                "output": {"trigger": "holds", "duty": 100},
            }
        ]
    imported_input_reads = provider_input_reads(rules, exports=[rule(IMPORTED, "true")])
    helper = getattr(c, helper_name)
    observed = []

    def observe(*args, **kwargs):
        witnesses = helper(*args, **kwargs)
        observed.append(bool(witnesses))
        return witnesses

    monkeypatch.setattr(c, helper_name, observe)
    citation = "us/regulation/42/435/558"
    probes = [(clauses[0], True), ("\n".join(clauses), False)]
    if shared_check == "paired-exceptions":
        bare_source = (
            "a\nA household is eligible unless disabled.\n"
            "b\nA household receives a benefit."
        )
        assert c.bare_outline(bare_source, corpus_citation_path=citation)
        probes.append((bare_source, False))
    for source, expected_credit in probes:
        branches = c.recognize_source_structure(source, corpus_citation_path=citation)
        observed.clear()
        c._companion_test_issues(
            rules,
            parameter_rules={},
            principal_rule_paths={"duty": {branch.path for branch in branches}},
            principal_formula_clause_rules={},
            formula_branches=(),
            branches=branches,
            source_text=source,
            corpus_citation_path=citation,
            deferred_paths=set(),
            test_cases=cases,
            extract_numeric_occurrences=EXTRACT_NUMERIC_OCCURRENCES,
            numeric_value_is_grounded=numeric_value_is_grounded,
            formula_environment={},
            source_bound_constant_occurrences={},
            declared_input_names=set(cases[0]["input"]),
            imported_input_reads=imported_input_reads,
        )
        assert observed and all(value == expected_credit for value in observed), source
