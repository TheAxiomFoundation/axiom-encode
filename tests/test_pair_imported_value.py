"""An exception's pair counts beside an imported yes-or-no value (#2835).

Made-up law and rules, after 26 USC 652(b). The right rule was refused only
because it reads a value of another module.
"""

from __future__ import annotations

import hashlib
import json

import pytest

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
