"""When a clause that says "is zero" asks its cases for a result of zero.

The first two lists quote public law, forms and manuals. The rest is made up.
"""

import json

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CONDITIONS = [
    # 26 USC 642(b)(2)(C)(iii)(I), with its heading and without.
    "(iii) Years when personal exemption amount is zero (I) In general In the case of"
    " any taxable year in which the exemption amount under section 151(d) is zero,"
    " clause (i) shall be applied by substituting “$4,150” for “the exemption amount"
    " under section 151(d)”.",
    "In the case of any taxable year in which the exemption amount under section"
    " 151(d) is zero, clause (i) shall be applied by substituting “$4,150” for “the"
    " exemption amount under section 151(d)”.",
    # 26 USC 6334(d)(4)(A), as the act prints it.
    "(4) YEARS WHEN PERSONAL EXEMPTION AMOUNT IS ZERO.— (A) IN GENERAL.—In the case of"
    " any taxable year in which the exemption amount under section 151(d) is zero,"
    " paragraph (2) shall not apply.",
    # 26 USC 6012(a)(1)(C)(ii) and 223(c)(1)(B)(iii)(I)
    "or (ii) for whom the standard deduction is zero under section 63(c)(6).",
    "coverage shall be disregarded if— (I) the balance in such arrangement at the end"
    " of such plan year is zero, or (II) the individual is making a distribution.",
    # 26 USC 404(a)(1)(B)
    "if the full funding limitation determined under section 431(c)(6) for such year"
    " is zero, the maximum amount deductible in such year shall be an amount equal to"
    " the normal cost.",
    # 26 CFR 1.401(a)(4)-3 and 1.404(a)-14
    "If an employee's total compensation for the determination period, determined"
    " under paragraph (d)(3)(ii) of this section, is zero, the employee is"
    " disregarded.",
    "When the unamortized amount of a base is zero, the deductible limit is no longer"
    " adjusted to reflect the amortization of the base.",
    "the base must be separately maintained in order to determine when the unamortized"
    " amount of the base is zero.",
    # State law
    "the New York standard deduction of a resident individual whose federal exemption"
    " amount is zero shall be three thousand dollars;",
    "The department shall implement any adjustments to the payment distributions, so"
    " long as the aggregate net effect of the requested adjustments is zero.",
    "For any taxable year for which the amount of the credit under paragraph (1) is"
    " zero dollars ($0), the credit amounts in clause (i) apply.",
    "each employer whose benefit wage ratio with respect to that year is zero percent"
    " (0%) shall be increased by one-tenth of one percent.",
    "a resident individual whose exemption amount for federal tax purposes is zero by"
    " virtue of section 151(d)(2), shall be allowed a single West Virginia exemption"
    " in the amount of $500.",
    "If the total of the qualified investments for the earlier year of the two (2)"
    " year average is zero (0) and the taxpayer has not claimed the credit, the"
    " taxpayer shall subtract only one hundred five percent (105%) of the amount.",
    "If the amount determined by the calculation in Subsection A of this section is"
    " zero or a negative number for a county, no distribution shall be made to that"
    " county.",
    "If the Tax Commission determines through an analysis of the economic impact study"
    " that the total amount of incremental state sales tax revenues is zero, no payment"
    " shall be made to a host community.",
    "When the monthly allotment is zero, the household is denied or closed, unless it"
    " is a categorically eligible household.",
    "Households with three or more members whose calculated monthly benefit amount is"
    " zero are not eligible to participate.",
    "The SNAP allotment amount is $104 if the rent, mortgage, and/or lot rent expense"
    " is $0 per month.",
    "If the fraction is zero, then the deduction is not subject to being reduced.",
    "Subsection (6) does not apply if the amount assessed is zero.",
    # Made up
    "The award is $500, even if the tax is zero.",
    "The award is $500 if it is zero.",
    "The award is $500 if the tax would otherwise be zero.",
    "If A is zero, the award is $500.",
    "If the tax is not zero, the award is $500.",
    "If the tax is treated as zero, the award is $500.",
    "If the tax is deemed to be zero, the award is $500.",
    "The fee is $5 except that if the tax is zero, the award is $500.",
    "The credit shall be reduced (but not below zero).",
    "Where the tax is zero, the award is $500.",
    "If the tax for the year equals zero, the award is $500.",
    "(2) Tax is zero In the case of a small trust, the award is $500 if it elects.",
    "(2) TAX IS ZERO.—In the case of a small trust, the award is $500 if it elects.",
    "(iii) Tax is zero (I) In general The award is $500 if the trust elects.",
    "(2) Years when the tax is zero",
    "The credit is allowed unless the tax is zero.",
]

RESULTS = [
    # Federal regulations
    "If the ATI of a taxpayer would be less than zero, the ATI of the taxpayer is"
    " zero.",
    "If the total QBI amount is less than zero, the portion of the individual's"
    " section 199A deduction related to QBI is zero for the taxable year.",
    "If no elective contributions are taken into account under this section with"
    " respect to an eligible employee for the year, the ADR of the employee is zero.",
    "If, after adjustment, the employee's base benefit percentage is less than zero,"
    " such percentage is deemed to be zero for purposes of the maximum excess"
    " allowance.",
    "If a control employee and his spouse fly on the employer's aircraft for primarily"
    " personal reasons, the value of the flights is deemed to be zero.",
    # 26 USC 55(b)(2)(B), 151(d)(2), 223(b)(7), 118(d)(1) and 42(m)(1)(A)
    "In the case of any corporation which is not an applicable corporation, the"
    " tentative minimum tax for the taxable year shall be zero.",
    "In the case of an individual with respect to whom a deduction under this section"
    " is allowable to another taxpayer, the exemption amount applicable to such"
    " individual for such individual’s taxable year shall be zero.",
    "The limitation under this subsection for any month with respect to an individual"
    " shall be zero for the first month such individual is entitled to benefits under"
    " title XVIII of the Social Security Act.",
    "The adjusted basis of any property acquired with contributions in aid of"
    " construction to which this subsection applies shall be zero.",
    "Notwithstanding any other provision of this section, the housing credit dollar"
    " amount with respect to any building shall be zero unless",
    # State law, forms and manuals
    "If the federal adjusted gross income of the taxpayer is $145,000 or more for the"
    " tax year, the limit is zero and the taxpayer is not allowed a subtraction.",
    "If the amount determined in paragraph (3) is a negative number, the redirected"
    " amount shall be zero.",
    "The other per enrollee tax for the other taxing tier I shall be zero dollars"
    " ($0).",
    "If such household gross income is greater than thirty thousand dollars, the"
    " applicable percentage shall be zero.",
    "If the amount determined under this subdivision is equal to or greater than zero"
    " (0), the Indiana net operating loss under this subdivision is zero (0).",
    "If the percentage difference under Subsection (3)(a)(i) is zero or a negative"
    " percentage, the consumer price index increase for the year is zero.",
    "If the remainder is $0 or less, the community spouse monthly income allowance is"
    " $0.",
    "If the total nonbusiness income that is included in the RIE is zero or less than"
    " zero, the percentage is zero.",
    "A resident's income is equal to or less than the personal needs allowance, in"
    " which case the patient payment is zero;",
    "except that the multiplier is zero if the numerator is zero or the numerator is"
    " negative and the adjusted federal taxable income is positive",
    "unless either line 18a(2) or 19(2) is zero or less, in which case the net capital"
    " gain for purposes of section 199A is zero.",
    # Made up
    "The credit is zero if the taxpayer is a nonresident.",
    "The amount shall be zero if the taxpayer is a nonresident.",
    "The amount must be $0 for a nonresident.",
    "If line 3 is 0 for the year, line 4 is 0.",
    "If the tax is zero the credit is zero.",
    # A condition that no comma closes: the zero is the result.
    "If the taxpayer is a nonresident the credit is zero.",
    "If line 1 is blank line 5 is zero, subject to paragraph (2).",
    "If line 1 exceeds line 2 line 5 is zero, subject to paragraph (2).",
    "If line 1 meets paragraph (3) line 5 is zero, subject to paragraph (2).",
    "If paragraph (3) controls line 5 is zero, subject to paragraph (2).",
    "If line 1 tops line 2 the credit is zero, subject to paragraph (2).",
    "If under age 5 line 3 is zero, subject to paragraph (2).",
    "When claimed by a nonresident line 5 is zero, subject to paragraph (2).",
    # The words around the condition state the result.
    "The credit for a year in which the trust filed late is zero.",
    "The credit for a year in which the trust filed late is zero, subject to"
    " paragraph (2).",
    "The credit for a year in which the trust filed late is zero and the fee is $5.",
    "The fee is $5. The credit for a year in which the trust filed late is zero.",
    "It is so: benefits for which the trust filed late are zero.",
    "The credit is $500 for a resident and when timely claimed is zero for others.",
    "The credit is $500 if single and is zero for others.",
    "The credit is $500 if single and the deduction is zero for others.",
    "The credit is $500 if paragraph (3) applies, and line 5 is zero otherwise.",
    "The credit, if any, is zero for nonresidents.",
    "The award is void in which case the credit is zero.",
    "The credit is limited to the base, for which the rate is zero.",
    "2025 is a year in which the credit is zero.",
    "The credit is A less B, where B is zero for a nonresident.",
    "The tax is computed as if the deduction is zero.",
    # Nothing else in the sentence can be the result.
    "If the income of the trust is zero.",
    "If the income of the trust is zero, unless it is a small trust.",
    # A heading with an article reads like a sentence.
    "The credit is zero The taxpayer may elect otherwise.",
]


@pytest.mark.parametrize("text", CONDITIONS)
def test_a_condition_asks_for_no_zero(text):
    assert sc._clause_effect_requirement(text) != "zero"


@pytest.mark.parametrize("text", RESULTS)
def test_a_result_asks_for_a_zero(text):
    assert sc._clause_effect_requirement(text) == "zero"


def test_a_final_digit_zero_is_still_not_read():
    """As before, the reader takes the full stop for a decimal point."""
    assert sc._clause_effect_requirement("The monthly premium is $0.") != "zero"


def lacks_a_pair(text, formula, awards):
    """Whether two cases, with a base of 0 and of 10, leave the pair missing."""

    def rule(name, kind, formula, **more):
        source = dict(corpus_citation_path="us/statute/99/777/a", excerpt=text)
        atom = dict(path="versions[0].formula", kind="formula", source=source)
        return dict(
            name=name,
            kind=kind,
            source="99 USC 777(a)",
            dtype="Money",
            versions=[dict(formula=formula, effective_from="2020-01-01")],
            metadata=dict(proof=dict(atoms=[atom])),
            **more,
        )

    place = dict(entity="Person", period="Year")
    payload = {
        "format": "rulespec/v1",
        "inputs": [dict(name="base_amount", dtype="Money", **place)],
        "rules": [
            rule("ordinary_award", "parameter", "100"),
            rule("special_award", "parameter", "500"),
            rule("award", "derived", formula, **place),
        ],
    }
    found = sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path="us/statute/99/777/a",
        test_cases=[
            dict(period="2021", input=dict(base_amount=base), output=dict(award=award))
            for base, award in zip((0, 10), awards)
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return pair in [getattr(issue, "check", None) for issue in found]


CONDITION = "The award is $100. If the base amount is zero, the award is $500."
RESULT = "The award is $100. If the base amount is $0, the award shall be zero."


@pytest.mark.parametrize(
    "text,formula,awards,missing",
    [
        (
            CONDITION,
            "if base_amount == 0: special_award else: ordinary_award",
            (500, 100),
            False,
        ),
        # Wrong modules: the condition decides nothing.
        (CONDITION, "ordinary_award", (100, 100), True),
        (CONDITION, "special_award", (500, 500), True),
        (
            CONDITION,
            "if base_amount == 0: ordinary_award else: ordinary_award",
            (100, 100),
            True,
        ),
        (RESULT, "if base_amount == 0: 0 else: ordinary_award", (0, 100), False),
        # A wrong module: the result isn't zero.
        (
            RESULT,
            "if base_amount == 0: special_award else: ordinary_award",
            (500, 100),
            True,
        ),
    ],
)
def test_the_pair_shows_the_result_that_the_clause_states(
    text, formula, awards, missing
):
    assert lacks_a_pair(text, formula, awards) is missing
