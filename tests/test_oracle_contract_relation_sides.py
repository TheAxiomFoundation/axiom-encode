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
        data_relation=dict(predicate=name, arity=len(names), arguments=list(names)),
    )


def rule(name, entity, *formulas, dtype="Integer"):
    return dict(
        name=name,
        kind="derived",
        entity=entity,
        dtype=dtype,
        period="Year",
        versions=[
            dict(effective_from=f"{2020 + index}-01-01", formula=formula)
            for index, formula in enumerate(formulas)
        ],
    )


def fact(name, entity):
    return dict(name=name, entity=entity, dtype="Judgment", period="Year")


CHILD_RULE = rule("child_counts", "Person", "is_child", dtype="Judgment")
CHILD_FACT = fact("child_counts", "Person")


def accepted(names, entity, formula, *others, asked="result"):
    """The entities that a replacement may give to one result of an old file.

    ``result`` is about ``entity`` and has this formula.
    """
    items = [
        relation("child_of_tax_unit", *names),
        rule("result", entity, formula),
        *others,
    ]
    old = dict(
        format="rulespec/v1",
        rules=[item for item in items if "kind" in item],
        inputs=[item for item in items if "kind" not in item],
    )
    contract = build_existing_target_oracle_contract(
        yaml.safe_dump(old),
        target=TARGET,
        policyengine_registry=SimpleNamespace(
            mappings_by_legal_id={f"{TARGET}#{asked}": object()}
        ),
    )
    found = []
    for new_entity in ENTITIES:
        rules = [
            dict(item, entity=new_entity) if item["name"] == asked else item
            for item in old["rules"]
        ]
        replacement = yaml.safe_dump(dict(old, rules=rules))
        if not find_existing_target_oracle_contract_issues(replacement, contract):
            found.append(new_entity)
    return found


@pytest.mark.parametrize("counted", [CHILD_RULE, CHILD_FACT])
@pytest.mark.parametrize(
    "names,entity,expected",
    [
        # The count proves the entity of the old file.
        (UNIT_FIRST, "TaxUnit", "TaxUnit"),
        # The repair of #1733: the second name counts, and the old label is wrong.
        (PERSON_FIRST, "TaxUnit", "TaxUnit"),
        (PERSON_FIRST, "Person", "TaxUnit"),
        # The label and the count contradict each other: the second name stays.
        (UNIT_FIRST, "Person", "Person"),
        (UNIT_FIRST, "Household", "Person"),
    ],
)
def test_a_count_of_the_second_entity_proves_the_first(
    counted, names, entity, expected
):
    assert accepted(names, entity, COUNT, counted) == [expected]


@pytest.mark.parametrize(
    "formula",
    [
        "sum_where(child_of_tax_unit, child_amount, child_counts)",
        # 26 USC 24 has this form: the file doesn't declare what the second one counts.
        f"{COUNT} - count_where(child_of_tax_unit, an_unknown_name)",
        f"{COUNT} + a_fact_of_the_unit + count_where(job_of_unit, job_is_paid)",
    ],
)
def test_forms_that_prove_the_entity(formula):
    others = [
        CHILD_RULE,
        fact("child_amount", "Person"),
        fact("a_fact_of_the_unit", "TaxUnit"),
        fact("job_is_paid", "Job"),
        relation("job_of_unit", "TaxUnit", "Job"),
    ]
    assert accepted(UNIT_FIRST, "TaxUnit", formula, *others) == ["TaxUnit"]


NO_PROOF = {
    "a bare len": ("len(child_of_tax_unit)", []),
    "len beside a proof": (f"{COUNT} - len(child_of_tax_unit)", []),
    "a dotted name": ("sum(child_of_tax_unit.child_counts)", []),
    "a longer condition": (
        "count_where(child_of_tax_unit, child_counts and child_counts)",
        [],
    ),
    "a longer condition beside a proof": (
        f"{COUNT} + count_where(child_of_tax_unit, not child_counts)",
        [],
    ),
    "a count inside the condition": (
        "count_where(child_of_tax_unit, len(job_of_person) > 0)",
        [relation("job_of_person", "Job", "Person")],
    ),
    "a name of another file": ("count_where(child_of_tax_unit, imported_name)", []),
    "a name of another file, over another relation": (
        f"{COUNT} + count_where(another_relation, imported_name)",
        [relation("another_relation", *UNIT_FIRST)],
    ),
    "the proof stands only in a comment": (f"len(child_of_tax_unit) # {COUNT}", []),
    "one name is about the unit": (
        "sum_where(child_of_tax_unit, unit_amount, child_counts)",
        [fact("unit_amount", "TaxUnit")],
    ),
    "a name beside a proof is about the unit": (
        f"{COUNT} + count_where(child_of_tax_unit, unit_amount)",
        [fact("unit_amount", "TaxUnit")],
    ),
    "the counted rule reads a fact of the unit": (
        "count_where(child_of_tax_unit, mixed)",
        [
            fact("unit_amount", "TaxUnit"),
            rule("mixed", "Person", "unit_amount > 0", dtype="Judgment"),
        ],
    ),
    "the counted rule counts itself": (
        "count_where(child_of_tax_unit, has_a_job)",
        [
            relation("job_of_person", "Job", "Person"),
            rule("has_a_job", "Person", "len(job_of_person) > 0", dtype="Judgment"),
        ],
    ),
    "the counted name has no entity": (
        "count_where(child_of_tax_unit, a_parameter)",
        [dict(name="a_parameter", kind="parameter", dtype="Judgment")],
    ),
    "the counted name is declared twice": (
        "count_where(child_of_tax_unit, twice)",
        [
            fact("twice", "Person"),
            rule("twice", "Person", "is_child", dtype="Judgment"),
        ],
    ),
    "the rule reads a fact of a person": (
        f"{COUNT} + a_fact_of_a_person",
        [fact("a_fact_of_a_person", "Person")],
    ),
    "another relation says otherwise": (
        f"{COUNT} + count_where(job_of_person, job_is_paid)",
        [relation("job_of_person", "Job", "Person"), fact("job_is_paid", "Job")],
    ),
    "a relation of three": (
        f"{COUNT} + count_where(relation_of_three, child_counts)",
        [relation("relation_of_three", "TaxUnit", "Person", "Job")],
    ),
    # A replacement can't take its proof from other rules.
    "another rule holds the proof": (
        "len(child_of_tax_unit)",
        [rule("another_result", "TaxUnit", COUNT)],
    ),
    "a rule that it reads holds the proof": (
        "another_result - count_where(child_of_tax_unit, imported_name)",
        [rule("another_result", "TaxUnit", COUNT)],
    ),
}


@pytest.mark.parametrize("formula,others", NO_PROOF.values(), ids=NO_PROOF)
def test_without_a_proof_the_second_name_stays(formula, others):
    found = accepted(UNIT_FIRST, "TaxUnit", formula, CHILD_RULE, *others)
    assert found == ["Person"]


def test_a_result_that_reads_the_count_follows_it():
    credit = rule("credit", "TaxUnit", "2000 * result")
    counted = (UNIT_FIRST, "TaxUnit", COUNT, CHILD_RULE)
    assert accepted(*counted, credit, asked="credit") == ["TaxUnit"]
    unknown = (UNIT_FIRST, "TaxUnit", "len(child_of_tax_unit)", CHILD_RULE)
    assert accepted(*unknown, credit, asked="credit") == ["Person"]
    wrong_label = dict(credit, entity="Person")
    assert accepted(*counted, wrong_label, asked="credit") == ["Person"]


def test_every_version_is_read():
    proof, no_proof = COUNT, "len(child_of_tax_unit)"
    for formulas, expected in (
        ((proof, proof), "TaxUnit"),
        ((proof, no_proof), "Person"),
        ((no_proof, proof), "Person"),
    ):
        credit = rule("credit", "TaxUnit", *formulas)
        others = (CHILD_RULE, credit)
        found = accepted(UNIT_FIRST, "TaxUnit", "0", *others, asked="credit")
        assert found == [expected]


@pytest.mark.parametrize("entity", ["Person", "TaxUnit"])
def test_a_relation_of_an_entity_to_itself(entity):
    assert accepted(("Person", "Person"), entity, COUNT, CHILD_RULE) == ["Person"]


@pytest.mark.parametrize("unrelated", [False, True])
def test_a_count_elsewhere_can_not_make_an_impossible_entity_pass(unrelated):
    """Two relations of a household; an unrelated rule counts over one of them."""
    others = [
        relation("members", "Household", "Person"),
        relation("units", "Household", "TaxUnit"),
    ]
    if unrelated:
        others += [
            fact("open_household", "Household"),
            rule("unrelated", "Person", "count_where(members, open_household)"),
        ]
    formula = "len(members) + len(units)"
    assert accepted(UNIT_FIRST, "Household", formula, *others) == ["Household"]


def test_a_wrong_label_elsewhere_changes_nothing():
    """``has_a_job`` counts a person's jobs, so it isn't about a household."""
    others = [
        relation("job_of_person", "Job", "Person"),
        rule("has_a_job", "Household", "len(job_of_person) > 0", dtype="Judgment"),
        rule("other", "Person", "count_where(child_of_tax_unit, has_a_job)"),
    ]
    formula = "len(child_of_tax_unit)"
    assert accepted(PERSON_FIRST, "Person", formula, *others) == ["TaxUnit"]


def test_a_circle_of_rules_ends():
    others = [CHILD_RULE, rule("other", "TaxUnit", "result")]
    assert accepted(UNIT_FIRST, "TaxUnit", f"other + {COUNT}", *others) == ["TaxUnit"]
