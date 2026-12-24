import pytest
import yaml

from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)


def _unasserted(formula, **helpers):
    citation = "us/statute/demo/1"
    source = "(a) The club records its members.\n(b) The club shall register guests under section 2."
    rules = [
        {
            "kind": "derived_relation",
            "name": name,
            "source": citation + "(a)",
            "derived_relation": {
                "arity": 2,
                "source_relation": "people",
                "entity": name.title(),
                "member_relation": "roster",
                "slot_entities": ["Person", "Club"],
            },
            "versions": [{"effective_from": "2020-01-01", "formula": f"is_{name}"}],
        }
        for name in ("members", "guests")
    ]
    for name, expression in {"result": formula, **helpers}.items():
        rules.append(
            {
                "kind": "derived",
                "name": name,
                "source": citation + ("(b)" if name == "later" else "(a)"),
                "entity": "Members",
                "description": "len(guests)",
                "versions": [{"effective_from": "2020-01-01", "formula": expression}],
            }
        )
    module = {
        "deferred_outputs": [
            {
                "output": "us:statutes/demo/1/b#later",
                "reason": "Cannot compute len(guests) until guest registration under section 2 is available.",
                "blocked_by": ["us:statutes/demo/2#guest_registration"],
            }
        ]
    }
    analysis = analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "module": module, "rules": rules}),
        source,
        corpus_citation_path=citation,
        test_cases=[{"name": "club", "output": {"result": 1}}],
        extract_numeric_occurrences=extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    missing = {
        issue.subject.rule
        for issue in analysis.issues
        if getattr(issue, "check", "") == "complete-source-unit:tests/output-unasserted"
    }
    assert missing == {
        name
        for obligation in analysis.companion_test_obligations
        if obligation.kind == "principal-output"
        for name in obligation.rule_names
    }
    return missing


@pytest.mark.parametrize(
    "formula",
    [
        "len(members)",
        "len(roster)",
        "count_where(members, active) > 0",
        "sum(members.points)",
        "sum_where(members, points, active)",
    ],
)
def test_only_the_aggregated_relation_is_covered(formula):
    assert _unasserted(formula) == {"guests"}


def test_asserted_rule_reads_local_rules_transitively():
    assert _unasserted("total > 0", total="size + bonus", size="len(members)") == {
        "guests",
        "total",
        "size",
    }


@pytest.mark.parametrize(
    "mention",
    [
        "0 # len(guests)",
        '"len(guests)" == label',
        "guests",
        "other(guests)",
        "len(guests_extra)",
        "0 # hidden",
        "other.len(guests)",
        "count_where(people, guests)",
        "sum(guests, points)",
    ],
)
def test_mentions_and_unasserted_rules_do_not_cover_a_relation(mention):
    assert _unasserted(f"len(members) + {mention}", hidden="len(guests)") == {
        "guests",
        "hidden",
    }


def test_deferred_branch_cannot_discharge_a_relation():
    assert _unasserted("len(members) + later", later="len(guests)") == {
        "guests",
        "later",
    }


def test_sum_reads_a_local_derived_field():
    assert _unasserted("sum(people.size)", size="len(members)") == {"guests", "size"}
