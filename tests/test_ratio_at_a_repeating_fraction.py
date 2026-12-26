"""A ratio such as 100 / 300 in a rule of its own, asserted as YAML can hold it."""

import functools
import operator
from decimal import Decimal
from fractions import Fraction

import pytest
import yaml

from axiom_encode.harness import source_completeness as s
from axiom_encode.harness import validator_pipeline as v

CITATION = "us/statute/26/101"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
WORDS = {"1/3": "one-third", "2/3": "two-thirds", "1/2": "one-half"}
RELATIONS = {">=": operator.ge, ">": operator.gt, "<": operator.lt, "<=": operator.le}


def refused(limit, relation, *, sign=None, factor=None, facts=None, written=float):
    """Does the boundary check refuse the rule ``income_ratio sign printed_factor``?

    ``facts`` are the cases (income, gross income); the default is one step below the
    limit, at it and one step above. Each case asserts what its own rule gives.
    """

    sign = sign or {"at least": ">=", "less than": "<"}[relation]
    factor = factor or limit
    if facts is None:
        at = int(300 * Fraction(limit))
        facts = [(at - 1, 300), (at, 300), (at + 1, 300)]
    source = (
        f"A person qualifies if the income is {relation} {WORDS[limit]} of the "
        "gross income."
    )

    def rule(name, kind, dtype, formula):
        per = dict(entity="Person", period="Year") if kind == "derived" else {}
        atom = dict(
            path="versions[0].formula",
            kind="formula" if kind == "derived" else "amount",
            source=dict(corpus_citation_path=CITATION, excerpt=source),
        )
        return dict(
            name=name,
            kind=kind,
            dtype=dtype,
            metadata=dict(proof=dict(atoms=[atom])),
            versions=[dict(effective_from="2026-01-01", formula=formula)],
            **per,
        )

    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=CITATION)),
            inputs=[
                dict(name=name, entity="Person", dtype="Money", period="Year")
                for name in ("income", "gross_income")
            ],
            rules=[
                rule("printed_factor", "parameter", "Rate", factor),
                rule("income_ratio", "derived", "Rate", "income / gross_income"),
                rule(
                    "person_qualifies",
                    "derived",
                    "Judgment",
                    f"income_ratio {sign} printed_factor",
                ),
            ],
        )
    )
    target = CITATION.replace("/", ":", 1)
    cases = [
        dict(
            name=f"case {income} of {gross}",
            period="2026",
            input={
                f"{target}#input.income": income,
                f"{target}#input.gross_income": gross,
            },
            output={
                f"{target}#income_ratio": written(income / gross),
                f"{target}#person_qualifies": "holds"
                if RELATIONS[sign](Fraction(income, gross), Fraction(factor))
                else "not_holds",
            },
        )
        for income, gross in facts
    ]
    bindings = s.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=v.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    issues = s.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=yaml.safe_load(yaml.safe_dump(cases)),
        extract_numeric_occurrences=functools.partial(
            v.extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            v.extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=v.extract_named_scalar_occurrences,
        numeric_value_is_grounded=v.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _, value in bindings),
        artifact_numeric_bindings=bindings,
    ).issues
    return BOUNDARY in {issue.check for issue in issues}


@pytest.mark.parametrize("relation", ["at least", "less than"])
@pytest.mark.parametrize("limit", WORDS)
def test_right_rule(limit, relation):
    assert not refused(limit, relation)


@pytest.mark.parametrize("limit,beside", [("1/3", "2/3"), ("2/3", "1/3")])
def test_wrong_rules_stay_refused(limit, beside):
    at, there = (int(300 * Fraction(value)) for value in (limit, beside))
    near = int(999_999_998 * Fraction(limit)) + 1
    cut, over = {"1/3": ("0.33", "0.334"), "2/3": ("0.66", "0.667")}[limit]
    for relation, options in (
        ("at least", dict(sign=">")),
        ("at least", dict(sign="<")),
        ("less than", dict(sign="<=")),
        ("less than", dict(sign=">=")),
        ("at least", dict(factor=cut)),
        ("at least", dict(factor=over)),
        ("at least", dict(factor=beside)),
        # No case at the limit, or only one at the other fraction or beside the limit.
        ("at least", dict(facts=[(at - 1, 300), (at + 1, 300)])),
        ("at least", dict(facts=[(there, 300), (at + 1, 300), (at - 1, 300)])),
        ("at least", dict(facts=[(at - 1, 300), (near, 999_999_998)])),
        # The case at the limit asserts a cut number.
        ("at least", dict(written=lambda ratio: round(ratio, 4))),
        ("at least", dict(written=lambda ratio: round(ratio, 15))),
    ):
        assert refused(limit, relation, **options), (relation, options)


THIRD = Decimal("0.3333333333333333333333333333")


@pytest.mark.parametrize(
    "dtype,replayed,asserted,same",
    [
        ("Rate", THIRD, 1 / 3, True),
        ("Decimal", Decimal("0.1428571428571428571428571429"), 1 / 7, True),
        # The replay's own rounding of 2/3 ends in 7, not in 6.
        ("Rate", Decimal("0.6666666666666666666666666667"), 2 / 3, True),
        ("Rate", Decimal("0.6666666666666666666666666666"), 2 / 3, False),
        ("Rate", THIRD, 0.333333333333333, False),
        ("Rate", THIRD, "holds", False),
        # Nothing that the replay could have divided.
        ("Judgment", "holds", 1 / 3, False),
        # A ratio beside one-third, with its own nearest number.
        (
            "Rate",
            Decimal("0.3333333336666666673333333347"),
            333_333_333 / 999_999_998,
            False,
        ),
        # Money is asserted in cents.
        ("Money", Decimal("33.333333333333333333333333333"), 100 / 3, False),
    ],
)
def test_asserted_repeating_fraction(dtype, replayed, asserted, same):
    rule = {"dtype": dtype}
    assert s._asserted_repeating_fraction(rule, replayed, asserted) is same
    # The comparison that everything else uses stays as strict as it was.
    assert not s._asserted_formula_runtime_values_equal(rule, replayed, asserted)
