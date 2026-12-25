import pytest
import yaml

from axiom_encode.harness.source_completeness import (
    _relations_used_by_asserted_rules,
    analyze_complete_source_unit,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

PEOPLE = "us:statutes/demo/1#relation.people"
CASE = {"name": "club", "input": {PEOPLE: [{}]}, "output": {"result": 1}}


def _unasserted(formula, *, cases=(CASE,), order=("members", "guests"), **helpers):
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
        for name in order
    ]
    for name, versions in {"result": formula, **helpers}.items():
        if isinstance(versions, str):
            versions = {"2020-01-01": versions}
        rules.append(
            {
                "kind": "derived",
                "name": name,
                "source": citation + ("(b)" if name == "later" else "(a)"),
                "entity": "Members",
                "description": "len(guests)",
                "versions": [
                    {"effective_from": start, "formula": expression}
                    for start, expression in versions.items()
                ],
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
        test_cases=list(cases),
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


@pytest.mark.parametrize(
    ("given", "missing"),
    [
        ({"input": {PEOPLE: [{}]}}, {"guests"}),
        ({"input": {}, "tables": {"Club": [{PEOPLE: [{}]}]}}, {"guests"}),
        # Nobody is in the club, or only in another relation.
        ({"input": {PEOPLE: []}}, {"members", "guests"}),
        ({"input": {PEOPLE + "_met": [{}]}}, {"members", "guests"}),
        ({"input": {"us:statutes/demo/1#input.people": [{}]}}, {"members", "guests"}),
        ({}, {"members", "guests"}),
    ],
)
def test_a_case_must_put_somebody_into_the_relation(given, missing):
    case = {"name": "club", "output": {"result": 1}, **given}
    assert _unasserted("len(members)", cases=[case]) == missing


def test_the_case_with_the_row_must_be_the_one_that_counts():
    empty = {**CASE, "input": {}}
    asserts_nothing = {**CASE, "output": {}}
    assert "members" in _unasserted("len(members)", cases=[empty, asserts_nothing])


@pytest.mark.parametrize(
    ("day", "missing"), [("2015", {"guests"}), ("2025", {"members", "guests"})]
)
def test_only_the_version_in_force_covers_the_relation(day, missing):
    versions = {"2010-01-01": "len(members)", "2020-01-01": "stated_size"}
    case = {**CASE, "period": day}
    assert _unasserted(versions, cases=[case]) == missing


@pytest.mark.parametrize("order", [("members", "guests"), ("guests", "members")])
def test_two_relations_with_one_member_name_give_one_result(order):
    """The last one in the module takes the name, whatever the hash seed."""
    payload = {
        name: {
            "kind": "derived_relation",
            "derived_relation": {
                "source_relation": "people",
                "entity": "Members",
                "member_relation": "roster",
            },
        }
        for name in order
    }
    # A set of these names has no fixed order from one process to the next.
    rules = {**payload, "result": _counting("len(roster)")}
    assert _relations_used_by_asserted_rules(rules, [CASE], {}, set()) == {order[-1]}


def _counting(formula):
    return {
        "kind": "derived",
        "entity": "Members",
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }


def test_a_member_name_before_a_dot_is_no_scalar_read():
    """``size.points`` reads a field, not the rule ``size``."""
    assert _unasserted("size.points", size="len(members)") == {
        "members",
        "guests",
        "size",
    }


def test_an_asserted_or_named_relation_covers_no_other():
    """A relation's own formula says who belongs to it and counts nobody."""
    spec = {"source_relation": "people"}
    outer = {**_counting("len(inner)"), "kind": "derived_relation"}
    inner = {**_counting("is_active"), "kind": "derived_relation"}
    rules = {
        "outer": {**outer, "derived_relation": spec},
        "inner": {**inner, "derived_relation": spec},
        "result": _counting("outer"),
    }

    def used(output):
        case = {**CASE, "output": {output: 1}}
        return _relations_used_by_asserted_rules(rules, [case], {}, set())

    assert used("outer") == used("result") == set()


def test_the_filtered_relation_may_be_named_in_full():
    spec = {"source_relation": PEOPLE}
    relation = {**_counting("is_active"), "kind": "derived_relation"}
    rules = {
        "active": {**relation, "derived_relation": spec},
        "result": _counting("len(active)"),
    }
    assert _relations_used_by_asserted_rules(rules, [CASE], {}, set()) == {"active"}
