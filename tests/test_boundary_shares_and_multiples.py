"""Companion cases for written shares and multiples."""

import functools
import operator

import pytest
import yaml

from axiom_encode.harness import source_completeness as s
from axiom_encode.harness import validator_pipeline as v

US = "us/statute/26/101"
NZ = "nz/statute/ita/mc-10"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
SHARES = {
    "one-third": 1 / 3,
    "one-half": 0.5,
    "two-thirds": 2 / 3,
    "three-quarters": 0.75,
}
RELATIONS = {">=": operator.ge, ">": operator.gt, "<": operator.lt, "<=": operator.le}
BASE = "days_in_the_tax_year"
LEVY = (
    "The base amount is $300. The same $300 is used to calculate the levy; "
    "one of the requirements is that the income is more than the base amount "
    "but less than 10 times that amount."
)


def findings(
    source,
    *,
    citation=US,
    multiple=False,
    base=None,
    rate=None,
    relation=None,
    product="*",
    omit=False,
    values=None,
    total=None,
    compound=False,
):
    amount = "income" if multiple else "care_days"
    base = base or ("base_amount" if multiple else BASE)
    total = total or (300 if multiple else 360)
    rate = rate if rate is not None else (10 if multiple else 1 / 3)
    relation = relation or ("<" if multiple else ">=")
    target = citation.replace("/", ":", 1)
    if values is None:
        limit = round(total * rate)
        values = (limit - 1, limit, limit + 1)
    formula = {
        "*": f"{base} * factor",
        "+": f"{base} + factor",
        "-": f"{base} - factor",
        "alone": "factor",
        "/": f"{base} / factor",
    }[product]
    threshold = {
        "*": total * rate,
        "+": total + rate,
        "-": total - rate,
        "alone": rate,
        "/": total / rate,
    }[product]
    predicate = f"{amount} {relation} {formula}"
    if compound:
        predicate = f"income > {base} and {predicate}"

    def rule(name, kind, dtype, expression):
        return dict(
            name=name,
            kind=kind,
            dtype=dtype,
            **(dict(entity="Person", period="Year") if kind == "derived" else {}),
            metadata=dict(
                proof=dict(
                    atoms=[
                        dict(
                            path="versions[0].formula",
                            kind="formula" if kind == "derived" else "amount",
                            source=dict(corpus_citation_path=citation, excerpt=source),
                        )
                    ]
                )
            ),
            versions=[dict(effective_from="2026-01-01", formula=expression)],
        )

    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=citation)),
            inputs=[
                dict(
                    name=name,
                    entity="Person",
                    dtype="Money" if multiple else "Count",
                    period="Year",
                )
                for name in ((amount,) if compound else (amount, base))
            ],
            rules=[
                *([rule(base, "parameter", "Money", str(total))] if compound else []),
                *(
                    [rule("window_months", "parameter", "Count", "4")]
                    if "4-month" in source
                    else []
                ),
                rule("factor", "parameter", "Rate", str(rate)),
                rule("person_qualifies", "derived", "Judgment", predicate),
            ],
        )
    )
    cases = []
    for value in values:
        if omit and value == round(total * rate):
            continue
        holds = RELATIONS[relation](value, threshold) and (
            not compound or value > total
        )
        cases.append(
            dict(
                name=f"case {value}",
                period="2026",
                input={
                    f"{target}#input.{amount}": value,
                    **({} if compound else {f"{target}#input.{base}": total}),
                },
                output={
                    f"{target}#person_qualifies": "holds" if holds else "not_holds"
                },
            )
        )
    bindings = s.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=v.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    result = s.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=cases,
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
    )
    return {issue.check for issue in result.issues}


def share_source(words):
    return f"A person qualifies if the care days of the person are at least {words} of the days in the tax year."


MULTIPLE = "A person qualifies if the income is less than 10 times the base amount."


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "strict",
        "reverse",
        "direction",
        "wrong_base",
        "extra_base",
        "higher",
        "lower",
        "sum",
        "difference",
        "divide",
        "alone",
    ],
)
def test_wrong_rule(multiple, fault):
    source = MULTIPLE if multiple else share_source("one-third")
    if fault == "reverse":
        source = source.replace("less than", "at most").replace("at least", "more than")
    options = {
        "missing": dict(omit=True),
        "strict": dict(relation="<=" if multiple else ">"),
        "reverse": dict(),
        "direction": dict(relation=">" if multiple else "<="),
        "wrong_base": dict(base="monthly_wages"),
        "extra_base": dict(
            base="other_tax_year_days" if not multiple else "other_base_amount"
        ),
        "higher": dict(rate=11 if multiple else 0.5),
        "lower": dict(rate=9 if multiple else 0.25),
        **{
            name: dict(product=op)
            for name, op in zip(
                ("sum", "difference", "divide", "alone"),
                ("+", "-", "/", "alone"),
                strict=True,
            )
        },
    }
    assert BOUNDARY in findings(source, multiple=multiple, **options[fault])


@pytest.mark.parametrize("citation", [US, NZ])
@pytest.mark.parametrize("words,rate", [*SHARES.items(), ("40 percent", 0.4)])
def test_share_table(citation, words, rate):
    source = share_source(words)
    assert not findings(source, citation=citation, rate=rate)
    assert BOUNDARY in findings(source, citation=citation, rate=rate, omit=True)
    assert BOUNDARY in findings(source, citation=citation, rate=rate, relation=">")


@pytest.mark.parametrize("requirement", ["one of the requirements", "a requirement"])
def test_levy(requirement):
    source = LEVY.replace("one of the requirements", requirement)
    options = dict(
        multiple=True, compound=True, values=(150, 200, 300, 600, 2999, 3000, 3001)
    )
    assert findings(source, **options) == {
        "complete-source-unit:tests/formula-branch-unwitnessed"
    }
    assert BOUNDARY in findings(source, **options, omit=True)
    assert BOUNDARY in findings(source, **options, relation="<=")


@pytest.mark.parametrize(
    "phrase,base,rate",
    [
        ("twice the applicable amount", "applicable_amount", 2),
        ("three times the monthly rate", "monthly_rate", 3),
    ],
)
def test_word_multiple(phrase, base, rate):
    source = MULTIPLE.replace("10 times the base amount", phrase)
    options = dict(base=base, rate=rate, multiple=True)
    assert not findings(source, **options)
    assert BOUNDARY in findings(source, **options, omit=True)


@pytest.mark.parametrize("dash", ["—", "-"])
def test_list_items(dash):
    source = share_source("one-third").replace(
        "of the days in the tax year",
        f"of{dash} (i) a 4-month period: (ii) the tax year",
    )
    assert not findings(source, citation=NZ, base="tax_year_total_days")
    assert not findings(
        source, citation=NZ, base="four_month_period_total_days", total=120
    )
    assert BOUNDARY in findings(
        source, citation=NZ, base="tax_year_total_days", values=(39, 40, 41)
    )
    for base in ("family_window_total_days", "four_month_tax_year"):
        assert BOUNDARY in findings(source, citation=NZ, base=base)


def test_slash_fraction():
    assert "complete-source-unit:numeric-recall/value-unnamed" in findings(
        share_source("1/3")
    )


@pytest.mark.parametrize(
    "text,number,base",
    [
        ("one-half the amount", "one-half", "amount"),
        ("a one-third share", "one-third", "share"),
        ("10 times.", "10", "amount"),
        ("one-half of the month", "one-half", "month"),
        ("three times a year", "three", "year"),
        ("10 times during the year", "10", "year"),
        ("at least two times", "two", "amount"),
        ("one of the requirements", "one", "requirements"),
        ("one-third of the wages for (i) the tax year", "one-third", "tax_year"),
        (
            "the base amount and the other amount but less than 10 times that amount",
            "10",
            "other_amount",
        ),
        ("The base amount. Less than 10 times that amount", "10", "base_amount"),
    ],
)
def test_no_scaled_base(text, number, base):
    start = text.index(number)
    factor = {
        "one-half": 0.5,
        "one-third": 1 / 3,
        "one": 1,
        "two": 2,
        "three": 3,
        "10": 10,
    }[number]
    boundary = s._NumericOccurrenceView(
        factor,
        start,
        start + len(number),
        number,
        False,
        False,
        False,
        None,
        False,
        False,
        (),
    )
    assert not s._source_percentage_base_matches(
        text, boundary=boundary, base_name=base
    )
    assert not s._case_scaled_percentage_boundary_evidence(
        {"input": {"income": factor * 300, base: 300}},
        s._FormulaExecution(
            (), f"income >= factor * {base}", None, False, {"factor": factor}
        ),
        boundary,
        selector_names={"income"},
        source_text=text,
        source_interval=s._NumericInterval(boundary, True, None, False),
        source_boolean_polarity=1,
        numeric_value_is_grounded=v.numeric_value_is_grounded,
    )
