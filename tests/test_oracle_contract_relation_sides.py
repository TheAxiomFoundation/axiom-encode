"""Which entity a replacement must give to a result that counts over a relation.

The names of a relation give the entity of each slot, not the side that counts (#1763).
A file can list them as ``[Person, TaxUnit]`` or as ``[TaxUnit, Person]`` (#3264).
All files here are made up.
"""

from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness.validator_pipeline import (
    build_existing_target_oracle_contract,
    find_existing_target_oracle_contract_issues,
)

TARGET = "us:statutes/99/1"
UNIT_FIRST = ("TaxUnit", "Person")
PERSON_FIRST = ("Person", "TaxUnit")
ENTITIES = ("TaxUnit", "Person", "Household")
COUNT = "count_where(child_of_tax_unit, child_counts)"


def relation(name, *names):
    return dict(
        name=name,
        kind="data_relation",
        data_relation=dict(predicate=name, arity=2, arguments=list(names)),
    )


def rule(name, entity, formula, dtype="Integer"):
    version = dict(effective_from="2026-01-01", formula=formula)
    return dict(
        name=name,
        kind="derived",
        entity=entity,
        dtype=dtype,
        period="Year",
        versions=[version],
    )


def fact(name, entity):
    return dict(name=name, entity=entity, dtype="Judgment", period="Year")


def counted(kind, entity="Person"):
    """What the counts read: a rule, a fact, or a name that the file doesn't declare."""
    if kind == "rule":
        return [rule("child_counts", entity, "is_child", "Judgment")]
    return [fact("child_counts", entity)] if kind == "fact" else []


def file(names, entity, formula=COUNT, others=()):
    """An old file whose mapped result is about ``entity``."""
    items = [relation("child_of_tax_unit", *names), *others]
    items.append(rule("number_of_children", entity, formula))
    return dict(
        format="rulespec/v1",
        rules=[item for item in items if "kind" in item],
        inputs=[item for item in items if "kind" not in item],
    )


def accepted(old, name="number_of_children"):
    """The entities that a replacement may give to one result of the old file."""
    contract = build_existing_target_oracle_contract(
        yaml.safe_dump(old),
        target=TARGET,
        policyengine_registry=SimpleNamespace(
            mappings_by_legal_id={f"{TARGET}#{name}": object()}
        ),
    )
    found = []
    for entity in ENTITIES:
        rules = [
            dict(item, entity=entity) if item["name"] == name else item
            for item in old["rules"]
        ]
        replacement = yaml.safe_dump(dict(old, rules=rules))
        if not find_existing_target_oracle_contract_issues(replacement, contract):
            found.append(entity)
    return found


@pytest.mark.parametrize("kind", ["rule", "fact"])
@pytest.mark.parametrize(
    "names,entity",
    [(UNIT_FIRST, "TaxUnit"), (PERSON_FIRST, "TaxUnit"), (PERSON_FIRST, "Person")],
)
@pytest.mark.parametrize(
    "formula",
    [
        COUNT,
        "sum(child_of_tax_unit.child_counts)",
        "sum_where(child_of_tax_unit, an_unknown_amount, child_counts)",
        # The second count reads a name that the file doesn't declare.
        f"{COUNT} - count_where(child_of_tax_unit, an_unknown_fact)",
    ],
)
def test_the_other_side_of_the_counted_rows_counts(kind, names, entity, formula):
    old = file(names, entity, formula, counted(kind))
    assert accepted(old) == ["TaxUnit"]


def test_a_result_that_reads_the_count_is_about_the_same_entity():
    old = file(UNIT_FIRST, "TaxUnit", others=counted("rule"))
    old["rules"].append(rule("credit", "TaxUnit", "2000 * number_of_children"))
    assert accepted(old, "credit") == ["TaxUnit"]
    old["rules"][-1]["entity"] = "Person"
    assert accepted(old, "credit") == ["TaxUnit"]


@pytest.mark.parametrize("formula", [COUNT, "len(child_of_tax_unit)"])
@pytest.mark.parametrize(
    "names,entity",
    [
        (UNIT_FIRST, "TaxUnit"),
        (UNIT_FIRST, "Person"),
        (PERSON_FIRST, "TaxUnit"),
        (PERSON_FIRST, "Person"),
    ],
)
def test_an_unknown_count_keeps_the_entity_of_the_old_file(formula, names, entity):
    """The name is imported or not declared, or ``len`` names nothing."""
    assert accepted(file(names, entity, formula)) == [entity]


@pytest.mark.parametrize("formula", [COUNT, "len(child_of_tax_unit)"])
@pytest.mark.parametrize(
    "elsewhere,entity",
    [
        # The relation's other count has Person rows, so the second name counts.
        ("count_where(child_of_tax_unit, person_is_a_filer)", "TaxUnit"),
        ("sum(child_of_tax_unit.person_is_a_filer)", "TaxUnit"),
        # These say nothing about this relation.
        ("count_where(another_relation, person_is_a_filer)", "Person"),
        ("0 # count_where(child_of_tax_unit, person_is_a_filer)", "Person"),
        ("count_where(child_of_tax_unit, another_unknown_name)", "Person"),
        ("count_where(child_of_tax_unit, the_unit_files)", "Person"),
        # The two contradict each other.
        (
            "sum_where(child_of_tax_unit, the_unit_files, person_is_a_filer)",
            "Person",
        ),
    ],
)
def test_other_counts_of_the_relation_can_confirm_a_repair(formula, elsewhere, entity):
    """Arizona's categorical eligibility file has this form (#1733)."""
    others = [
        relation("another_relation", *PERSON_FIRST),
        fact("person_is_a_filer", "Person"),
        fact("the_unit_files", "TaxUnit"),
        rule("number_of_filers", "TaxUnit", elsewhere),
    ]
    old = file(PERSON_FIRST, "Person", formula, others)
    assert accepted(old) == [entity]


def test_other_counts_do_not_turn_a_right_result_round():
    others = [
        *counted("rule"),
        rule("counted", "TaxUnit", COUNT),
    ]
    old = file(UNIT_FIRST, "TaxUnit", "len(child_of_tax_unit)", others)
    assert accepted(old) == ["TaxUnit"]


@pytest.mark.parametrize(
    "names,entity,about,expected",
    [
        # The counted rule and the result are about the same entity, so one of them has
        # a wrong label. The second name counts, as before.
        (PERSON_FIRST, "TaxUnit", "TaxUnit", "TaxUnit"),
        (UNIT_FIRST, "Person", "Person", "Person"),
        # The result is about neither entity, but the rows are known.
        (UNIT_FIRST, "Household", "Person", "TaxUnit"),
        (PERSON_FIRST, "Household", "Person", "TaxUnit"),
    ],
)
def test_a_file_that_contradicts_itself(names, entity, about, expected):
    assert accepted(file(names, entity, others=counted("rule", about))) == [expected]


@pytest.mark.parametrize("names", [UNIT_FIRST, PERSON_FIRST])
def test_evidence_for_both_sides_leaves_the_second_name(names):
    others = [*counted("rule"), fact("unit_amount", "TaxUnit")]
    formula = "sum_where(child_of_tax_unit, unit_amount, child_counts)"
    assert accepted(file(names, names[0], formula, others)) == [names[1]]


@pytest.mark.parametrize("entity", ["Person", "TaxUnit"])
def test_a_relation_of_one_entity_to_itself(entity):
    old = file(("Person", "Person"), entity, others=counted("rule"))
    assert accepted(old) == ["Person"]


@pytest.mark.parametrize(
    "names,entity", [(UNIT_FIRST, "TaxUnit"), (PERSON_FIRST, "Person")]
)
def test_each_relation_of_a_file_is_read_by_itself(names, entity):
    others = [
        *counted("rule"),
        relation("job_of_person", "Job", "Person"),
        fact("job_is_paid", "Job"),
        rule("paid_jobs", "Person", "count_where(job_of_person, job_is_paid)"),
    ]
    old = file(names, entity, others=others)
    assert accepted(old) == ["TaxUnit"]
    assert accepted(old, "paid_jobs") == ["Person"]
    # A count of units and one of a person's jobs can't share a rule: it stays.
    both = f"{COUNT} + count_where(job_of_person, job_is_paid)"
    assert accepted(file(names, entity, both, others)) == [entity]


@pytest.mark.parametrize(
    "names,entity",
    [(UNIT_FIRST, "TaxUnit"), (PERSON_FIRST, "TaxUnit"), (PERSON_FIRST, "Person")],
)
def test_a_count_inside_the_condition_is_about_the_rows(names, entity):
    """The two relations share the person, so the children are the rows."""
    others = [relation("job_of_person", "Job", "Person"), fact("job_is_paid", "Job")]
    for condition in ("len(job_of_person)", "count_where(job_of_person, job_is_paid)"):
        formula = f"count_where(child_of_tax_unit, {condition} > 0)"
        assert accepted(file(names, entity, formula, others)) == ["TaxUnit"]


def test_what_an_inner_count_reads_is_not_about_the_rows():
    """The inner relation has the same two entities, so nothing tells the rows."""
    others = [relation("unit_of_person", *UNIT_FIRST), fact("unit_files", "TaxUnit")]
    condition = "count_where(unit_of_person, unit_files) > 0"
    formula = f"count_where(child_of_tax_unit, {condition})"
    assert accepted(file(UNIT_FIRST, "TaxUnit", formula, others)) == ["TaxUnit"]


def test_a_counted_rule_with_a_wrong_label_is_no_evidence():
    """It counts a person's jobs, so it is about a person, whatever it says."""
    others = [
        relation("job_of_person", "Job", "Person"),
        rule("child_counts", "Household", "len(job_of_person) > 0", "Judgment"),
    ]
    names = ("Person", "Household")
    assert accepted(file(names, "Household", others=others)) == ["Household"]
    assert accepted(file(names[::-1], "Household", others=others)) == ["Household"]
