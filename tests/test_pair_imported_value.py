"""An exception's pair counts beside an imported yes-or-no value (#2835).

Made-up law and rules, after 26 USC 652(b). The right rule was refused only
because it reads a value of another module.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from axiom_encode.harness import pair_imported_value
from tests import pair_cases
from tests.pair_cases import pair_finding

LAW = (
    "Income keeps its character for the beneficiary unless the terms of the trust "
    "specifically allocate classes of income to beneficiaries."
)
ALLOCATES = "trust_terms_allocate_classes_of_income_to_beneficiaries"
STATUS = "trust_is_subject_to_subpart_b"
TARGET = "us:statutes/7/9998#"
GIVEN = "us:statutes/7/9998#input.trust_distributes_all_income"


def _provider(formula="trust_distributes_all_income", **extra):
    return json.dumps(
        {
            "format": "rulespec/v1",
            "inputs": [{"name": "trust_distributes_all_income"}, {"name": ALLOCATES}],
            "rules": [
                {
                    "name": name,
                    "kind": "derived",
                    "entity": "Person",
                    "dtype": "Judgment",
                    "period": "Year",
                    "versions": [{"effective_from": "2020-01-01", "formula": formula}],
                }
                for name in (STATUS, "trust_is_domestic")
            ],
            **extra,
        }
    )


def _finding(formula, results=(True, False), *, provider=None, second_input=None):
    """Two cases: the terms don't allocate, then they do."""

    provider = provider or _provider()
    digest = "sha256:" + hashlib.sha256(provider.encode()).hexdigest()
    cases = [
        ("2021", {GIVEN: True, ALLOCATES: value}, {"character_kept": result})
        for value, result in zip((False, True), results, strict=True)
    ]
    if second_input is not None:
        cases[1][1][GIVEN] = second_input
    return pair_finding(
        LAW,
        {"character_kept": formula},
        cases,
        imports={
            "character_kept": [
                {"target": TARGET + name, "output": name, "hash": digest}
                for name in (STATUS, "trust_is_domestic")
                if name in formula
            ]
        },
        context={"us:statutes/7/9998": provider},
    )


RIGHT = f"{STATUS} and not {ALLOCATES}"


@pytest.mark.parametrize(
    "formula",
    [RIGHT, f"not {ALLOCATES} and {STATUS}", f"{RIGHT} and trust_is_domestic"],
)
def test_the_right_rule_passes_beside_an_import(formula):
    assert _finding(formula) is None


@pytest.mark.parametrize(
    ("formula", "results"),
    [
        (f"{STATUS} and {ALLOCATES}", (False, True)),
        (f"not {STATUS} or {ALLOCATES}", (False, True)),
        (STATUS, (True, True)),
        # Results that no value of the import gives.
        (RIGHT, (False, True)),
        # The result never depends on the exception.
        (f"{STATUS} or {ALLOCATES}", (True, True)),
        # Either import could be the one that holds.
        (f"({STATUS} or trust_is_domestic) and not {ALLOCATES}", (True, False)),
        # More than a yes or no is read from the import.
        (f"{STATUS} == true and not {ALLOCATES}", (True, False)),
    ],
)
def test_a_wrong_rule_or_an_open_value_stays_refused(formula, results):
    assert _finding(formula, results)


@pytest.mark.parametrize(
    "provider",
    [
        # The other module reads the input that differs, or can't be followed.
        _provider(ALLOCATES),
        _provider(f"trust_distributes_all_income and not {ALLOCATES}"),
        _provider(imports=["us:statutes/7/9997#other"]),
    ],
)
def test_an_import_that_may_differ_stays_refused(provider):
    assert _finding(RIGHT, provider=provider)


def test_cases_that_differ_in_two_inputs_stay_refused():
    assert _finding(RIGHT, second_input=False)


PERMIT = (
    "The permit is valid unless the permit review or the renewal fee is outstanding.",
    "This section is subject to clause 7 (Permit review) of Schedule 4.",
    "This section is subject to clause 9 (Renewal fee) of Schedule 5.",
)


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (0, 2, 1)])
def test_a_new_pair_never_displaces_an_old_one(monkeypatch, order):
    """Main accepts these; the two pointers to other provisions need no pair."""

    row = "nz/statute/act/public/2025/0101/section/17"
    monkeypatch.setattr(pair_cases, "CITATION", row)
    monkeypatch.setattr(
        pair_cases, "MODULE", "nz:" + row.replace("nz/statute", "statutes")
    )
    provider = _provider("was_issued", inputs=[{"name": "was_issued"}])
    digest = "sha256:" + hashlib.sha256(provider.encode()).hexdigest()
    imported = {"target": TARGET + STATUS, "output": STATUS, "hash": digest}
    given = {"us:statutes/7/9998#input.was_issued": True}

    def case(review, fee, **results):
        facts = {**given, "has_permit_review": review, "has_renewal_fee": fee}
        return ("2021", facts, results)

    cases = [
        case(False, False, permit_can_be_renewed=True, permit_is_valid=True),
        case(True, False, permit_can_be_renewed=True, permit_is_valid=False),
        case(False, True, permit_can_be_renewed=False),
    ]
    rules = {
        "permit_can_be_renewed": "not has_renewal_fee",
        "permit_is_valid": f"{STATUS} and permit_can_be_renewed and not has_permit_review",
    }
    finding = pair_finding(
        " ".join(PERMIT[index] for index in order),
        rules,
        cases,
        where=row,
        imports={"permit_is_valid": [imported]},
        context={"us:statutes/7/9998": provider},
    )
    assert finding is None


def _witness(formula, *, dtype="Judgment", imports=(STATUS,), reads=(), **case):
    """Call the check with cases whose results are "holds", then "not_holds"."""

    def atom(name):
        return {"import": {"target": "us:x#" + name, "output": name, "hash": "h"}}

    rule = {
        "name": "kept",
        "dtype": dtype,
        "metadata": {"proof": {"atoms": [atom(name) for name in imports]}},
        "versions": [{"formula": formula}],
    }
    pair = tuple(
        {"input": {"barred": barred}, "output": {"kept": result}, **case}
        for barred, result in ((False, "holds"), (True, "not_holds"))
    )
    return pair_imported_value.pair_beside_imported_value(
        lambda values: values,
        rule,
        pair,
        ({}, {}),
        formula_environment={},
        principal_rules={"kept": rule, **dict.fromkeys(reads, {})},
        imported_input_reads={
            ("us:x#" + n, n, "h"): frozenset() for n in (STATUS, "b", "c", "d")
        },
    )


def test_each_guard_refuses_on_its_own():
    right = f"{STATUS} and not barred"
    assert _witness(right) == {STATUS: True}
    assert _witness(right, dtype="Money") is None
    # The rows of a table could differ in a fact that the import reads.
    assert _witness(right, tables={"Person": [{}]}) is None
    assert _witness(f"{right} and ({STATUS} == true or not barred)") is None
    assert _witness(right, reads=(STATUS,)) is None
    three = (STATUS, "b", "c")
    assert _witness(" and ".join((right, "b", "c")), imports=three)
    assert _witness(" and ".join((right, "b", "c", "d")), imports=(*three, "d")) is None
    # An import inside a comparison needs the proof too.
    amount = f"{right} and (not barred or amount > 5)"
    assert _witness(amount, imports=(STATUS, "amount")) is None
