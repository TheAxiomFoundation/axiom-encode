"""An amount "greater than zero" is compared with zero and isn't made zero."""

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

# Clauses of stored law and manuals, as the check cuts them.
COMPARED = {
    "Income Tax Act 2007 (NZ), MD 1(3)(c)(ii) and (d)(i)": (
        "if the entitlement period includes the day described in section "
        "MD 12B(3)(a)(i) or (ii):\nd\ncredit abatement is the total amount, for the "
        "entitlement period, of—\ni\na family credit abatement calculated using the "
        "formula in section MD 13(2) , and modified, if the item parental tax credit in "
        "paragraph (c) is greater than zero, by section MD 2(3) and (4) ;"
    ),
    "Income Tax Act 2007 (NZ), CX 56(1)(a)": (
        "This section applies when an investor in a multi-rate PIE derives income "
        "attributed under section CP 1 in an income year, and—\na\nthe prescribed "
        "investor rate for the investor in the relevant calculation period is more than "
        "zero;"
    ),
    "Income Tax Act 2007 (NZ), CD 8(2)(b)": (
        "and\nb\nresolving, when it makes the bonus issue, the amount to be treated as a "
        "dividend, which must be more than zero;"
    ),
    "New York, Form IT-215 instructions, line 12": (
        "If the amount on line 12 is more than zero and you are a full-year or part-year "
        "New York City resident, also calculate your New York City EIC."
    ),
    "Wis. Stat. 71.54(3)": (
        "If the amount of a qualified claimant’s claim is more than zero but less than "
        "$10 the amount of credit paid or credited shall be $10."
    ),
    "Ind. Code 6-1.1-21.2-12(a)": (
        "(a) This section applies if the tax increment replacement amount for an "
        "allocation area in a district is greater than zero (0)."
    ),
}
STATED = {
    "Income Tax Act 2007 (NZ), HZ 4B(6)": (
        "If the application of sections HG 11 and HG 12 , as modified by this section, "
        "calculates a partner's basis as less than zero, then the partner's basis is "
        "treated as being zero."
    ),
    "Income Tax Act 2007 (NZ), EX 21D(3)(f)": (
        "and\nf\nthe amount calculated using the formula is zero if the denominator is "
        "zero."
    ),
    "Goods and Services Tax Act 1985 (NZ), 19M(2)(c) and (d)": (
        "information indicating the items for which the amount of tax included is more "
        "than zero:\nd\ninformation indicating the items for which the amount of tax "
        "included is zero."
    ),
    "Ind. Code 6-3-2-2.5": (
        "If the amount determined under this subdivision is equal to or greater than "
        "zero (0), the Indiana net operating loss under this subdivision is zero (0)."
    ),
    # "Not zero" is no form of the comparison.
    "Income Tax Act 2007 (NZ), EX 52(6)(a)": (
        "The quick sale adjustment is required, and is not zero, only if the person, in "
        "the income year,—\na\nacquires or increases an FDR interest to which this "
        "section applies;"
    ),
    # A comparison, and a payment of nothing in other words.
    "106 CMR 706.400(D)": (
        "If the grant amount is greater than zero but less than the smallest monthly "
        "grant paid for the cash program, the grantee is considered to be receiving "
        "assistance, but will not receive a monthly payment."
    ),
}


_numbers = functools.partial(
    vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
)


def _asked(clause):
    """What the pair of cases has to show for this clause."""

    return sc._pair_effect_requirement(clause, extract_numeric_occurrences=_numbers)


@pytest.mark.parametrize("clause", COMPARED.values(), ids=COMPARED)
def test_a_comparison_with_zero_asks_for_no_zero(clause):
    assert sc._source_exception_effect_requirement(clause) == "zero"
    assert _asked(clause) == "change"


@pytest.mark.parametrize("clause", STATED.values(), ids=STATED)
def test_a_clause_that_can_state_zero_still_asks_for_it(clause):
    assert _asked(clause) == "zero"


def _reads_like_five(clause):
    five = clause.replace("zero (0)", "five").replace("zero", "five")
    expected = sc._source_exception_effect_requirement(five.replace("Zero", "five"))
    assert sc._source_exception_effect_requirement(clause) == "zero"
    assert _asked(clause) == expected != "zero"


@pytest.mark.parametrize(
    "clause",
    [
        "If the rent is {} zero, the award is $20.",
        "The award is $20 if the rent is {} zero.",
        "The award becomes $20 when the rent is {}\nZero.",
        "The award is $20 if the rent is {} zero (0).",
        "The award is $20 if the worker is blind and the wages are {} zero.",
    ],
)
@pytest.mark.parametrize("words", ["greater than", "more than"])
def test_it_reads_like_a_comparison_with_five(clause, words):
    _reads_like_five(clause.format(words))


@pytest.mark.parametrize(
    "clause",
    [
        "The award is allowed if the rent is more than zero and the worker is blind.",
        # Other forms of the verb in front of the zero.
        "If the wages become greater than zero, pay $10.",
        "If the wages equal more than zero, pay $10.",
        # "For" ends like "or".
        "The award is $20 if the claim is for more than zero.",
    ],
)
def test_other_words_around_it_read_like_a_comparison_with_five(clause):
    _reads_like_five(clause)


@pytest.mark.parametrize(
    "clause",
    [
        "The award is zero if the rent is more than $20.",
        "If the rent is more than zero, the award is zero.",
        "If the rent is more than zero, the award is reduced to 0 for June.",
        "The award is set to zero when the wages are greater than zero.",
        "If the rent is more than zero, the award is reduced to $0.",
        "If the rent is more than zero, the award is reduced to $0.00.",
        "If the rent is more than zero, the award is 0.",
        "The award shall be zero if the rent is greater than zero.",
        "If the rent is greater than zero, an award of zero is payable.",
        # No comparison, or one that holds at zero too.
        "The award is $20 if the supply is not zero-rated.",
        # The comparison is a whole word.
        "If the worker is blind, the agency cannot zero the award.",
        "If the rent is more than zero, the account is not zeroed.",
        "The award is $20 if the rent is equal to or greater than zero.",
        "The award is $20 if the rent is at least zero.",
        "The award is $20 if the rent is less than zero.",
        "The award is $20 if the rent is greater than 0 in June.",
        # Beside a word that can take the award away.
        "If the rent is more than zero, the award is nil.",
        "If the rent is more than zero, no award is payable.",
        "If the rent is more than zero, the award isn’t payable.",
        "The award is not to be more than zero if the worker is blind.",
        "If the rent is no greater than zero, the award is $20.",
        "If the rent is more than zero, the worker is ineligible.",
        "If the rent is more than zero, the worker is disqualified.",
        "Nothing is paid if the rent is more than zero.",
        "The award is $20 unless the rent is more than zero.",
    ],
)
def test_every_other_zero_is_read_as_before(clause):
    assert sc._source_exception_effect_requirement(clause) == "zero"
    assert _asked(clause) == "zero"


PRICE = "greater than zero"


@pytest.mark.parametrize(
    "clause",
    [
        # "Above" can point to a place, so "above zero" is no form of the comparison.
        "If the price is {}, charge the buyer named above zero per cent VAT.",
        "If the balance is {}, pay each claimant listed above zero dollars.",
        "If the price is {}, charge the buyer whose name is above zero.",
        # The zero behind these words can belong to what follows.
        "If the price is {}, charge on each limit that the price exceeds zero per cent.",
        "If the price is {}, charge on each limit that it is greater than zero per cent.",
        "If the price is {}, charge on each limit that it is more than zero dollars.",
        "If the price is {}, the car exceeds zero emission standards.",
        "If the price is {}, the buyer owes more than zero butter tax.",
        # "Zero" as a verb.
        "If the price is {}, the supplier must not zero out the balance.",
        # "Zero" as a part of a name. The first words are those of a manual.
        "If the benefit is {}, they are not zero income cases.",
        "If the price is {}, the supply is not zero emission.",
        "If the price is {}, the supply is not zero, but standard rated.",
        "If the price is {}, the supply is not zero, reduced or standard rated.",
        "If the price is {}, the supply is not zero, only reduced or standard rated.",
        "If the price is {}, charge goods that are taxable, and if they are not zero, $5.",
        # A word left out, "blind", and an award of zero.
        "If the price is {}, a parent who is blind gets $20, and one who is not zero.",
        "If the price is {}, pay a worker whose spouse is blind $20 and a worker whose "
        "spouse is not zero.",
        "If the price is {}, pay a worker whose spouse is blind $20 and a worker whose "
        "spouse is not zero, only if the rent is late.",
        "If it is {}, a parent who is ill gets $20, one who is not zero, only if late.",
    ],
)
def test_words_that_look_like_a_comparison_keep_the_zero(clause):
    assert _asked(clause.format(PRICE)) == "zero"
    # The price has nothing to do with it.
    five = clause.format("greater than five")
    assert sc._source_exception_effect_requirement(five) == "zero"


@pytest.mark.parametrize(
    "clause",
    [
        "If the rent is above zero, the award is $20.",
        "The award is $20 if the rent exceeds zero.",
        "Charge the buyer named above zero per cent VAT if the price is more than zero.",
        "Pay each claimant listed above zero dollars if the balance is more than zero.",
        "The supplier must not zero out the balance if the price is more than zero.",
        "If the rent is anymore than zero, the award is $20.",
        "If the rent is greater than zero—as line 3 shows—the award is $20.",
        "If the rent is greater than zero rather than negative, the award is $20.",
        "If the rent is greater than zero per cent of the wages, the award is $20.",
        "If the rent is more than zero in June, the award is $20.",
        "If the rent is more than zero (as line 3 shows), the award is $20.",
        "If the rent is more than zero $20 is the award.",
    ],
)
def test_a_clause_with_a_zero_in_another_form_is_read_as_before(clause):
    assert sc._source_exception_effect_requirement(clause) == "zero"
    assert _asked(clause) == "zero"


@pytest.mark.parametrize(
    "end",
    [
        "",
        ".",
        "; the award is $20.",
        ": the award is $20.",
        "? The award is $20.",
        ") the award is $20.",
        " (0), the award is $20.",
        ", the award is $20.",
        ", then the award is $20.",
        " and the worker is blind.",
        ", only if the worker is blind.",
    ],
)
def test_not_zero_is_no_form_of_the_comparison(end):
    clause = f"The award changes if the rent is not zero{end}"
    assert sc._source_exception_effect_requirement(clause) == "zero"
    assert _asked(clause) == "zero"


# A hyphen of any kind, a line end or an invisible sign beside it, or a blank alone.
JOINED = [
    *"-\u058a\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d\u00ad\u200b\u2060",
    *(
        "\n-",
        "-\n",
        " - ",
        "\u00ad-",
        " \u00ad-",
        "\u200b\n\uff0d",
        " (0)-",
        " ",
        "\n",
        "\u00a0",
    ),
]


@pytest.mark.parametrize("sign", JOINED, ids=ascii)
def test_zero_rated_is_no_comparison(sign):
    for clause in (
        "The award is $20 if the supply is not zero{}rated.",
        # Read as a comparison, it would hide its "not" beside the real one.
        "If the price is more than zero, the supply is not zero{}rated.",
        "The award is $20 if the supplies are more than zero{}rated.",
    ):
        clause = clause.format(sign)
        assert sc._source_exception_effect_requirement(clause) == "zero"
        assert _asked(clause) == "zero"


@pytest.mark.parametrize(
    "end",
    [
        "",
        ", the award is $20.",
        "; the award is $20.",
        ": the award is $20.",
        "? The award is $20.",
        ") the award is $20.",
        " (0), the award is $20.",
        " and the worker is blind.",
        " but the worker is blind.",
    ],
)
def test_a_comparison_ends_with_a_stop_or_goes_on_with_and_or_but(end):
    clause = f"The award changes if the rent is more than zero{end}"
    assert sc._source_exception_effect_requirement(clause) == "zero"
    assert _asked(clause) == "change"


@pytest.mark.parametrize(
    "words",
    [
        "the worker cannot be paid",
        "neither parent is paid",
        "the award is never paid",
        "the award is nil",
        "there is no award",
        "none of it is paid",
        "nor is the levy paid",
        "the award is not paid",
        "nothing is paid",
        "the case ends without an award",
        "the award isn't paid",
        "the award isn’t paid",
        "the entire award is forfeited",
        "the forfeiture of the award follows",
        "the award is denied",
        "the award is disallowed until the debt is repaid",
        "the disallowance of the award follows",
        "the worker loses the award",
        "the loss of the award follows",
        "the award is terminated",
        "the termination of the award follows",
        "the award ceases",
        "the award shall cease",
        "the cessation of the award follows",
        "the award ends",
        "the award shall end",
        "the award ended",
    ],
)
def test_a_negation_or_an_ending_beside_the_comparison_keeps_the_zero(words):
    clause = f"If the rent is more than zero, {words}."
    assert sc._source_exception_effect_requirement(clause) == "zero"
    assert _asked(clause) == "zero"


@pytest.mark.parametrize(
    "clause",
    [
        "The award is $20 if the worker is blind.",
        "The award does not apply if the worker is blind.",
        "The award is payable if the worker is blind.",
        "The award increases if the rent goes to more than zero.",
        # The greater of two amounts can change either way.
        "The award shall be allowed at $50 (or, if greater, the balance greater than zero (0)).",
    ],
)
def test_a_clause_without_a_zero_is_read_as_before(clause):
    before = sc._source_exception_effect_requirement(clause)
    assert _asked(clause) == before != "zero"


CITATION = "us/regulation/99/9999/1"
MODULE = "us:regulations/99-cfr/9999/1"


def _pair_findings(text, formula):
    """The findings on pairs for one rule and two cases, blind and not blind."""

    source = {"corpus_citation_path": CITATION, "excerpt": text}
    atoms = [{"path": "versions[0].formula", "kind": "formula", "source": source}]
    rule = {
        "name": "award",
        "kind": "derived",
        "entity": "Person",
        "dtype": "Money",
        "unit": "USD",
        "period": "Year",
        "source": "99 CFR 9999.1",
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            {
                "name": "worker_is_blind",
                "entity": "Person",
                "dtype": "Judgment",
                "period": "Year",
            },
            {
                "name": "rent",
                "entity": "Person",
                "dtype": "Money",
                "unit": "USD",
                "period": "Year",
            },
        ],
        "rules": [rule],
    }
    award = {
        "20 blind": (20, 0),
        "20 sighted": (0, 20),
        "20 always": (20, 20),
        "5 blind": (5, 20),
    }
    cases = [
        {
            "name": f"blind_{blind}",
            "period": {
                "period_kind": "tax_year",
                "start": "2026-01-01",
                "end": "2026-12-31",
            },
            "input": {
                f"{MODULE}#input.worker_is_blind": blind,
                f"{MODULE}#input.rent": 1000,
            },
            "output": {f"{MODULE}#award": amount},
        }
        for blind, amount in zip((True, False), award[FORMULAS[formula]], strict=True)
    ]
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        text,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=_numbers,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return [issue for issue in issues if getattr(issue, "check", None) == pair]


PAID = "if worker_is_blind and rent > 0: 20 else: 0"
TAKEN = "if worker_is_blind and rent > 0: 0 else: 20"
ALWAYS = "if rent > 0: 20 else: 0"
REDUCED = "if worker_is_blind and rent > 0: 5 else: 20"
FORMULAS = {
    PAID: "20 blind",
    TAKEN: "20 sighted",
    ALWAYS: "20 always",
    REDUCED: "5 blind",
}


def test_the_pair_shows_the_amount_that_the_clause_states():
    compared = (
        "If the worker is blind and the rent is greater than zero, the award is $20."
    )
    assert _pair_findings(compared, PAID) == []
    [missing] = _pair_findings(compared, ALWAYS)
    assert "[change]" in missing


@pytest.mark.parametrize(
    "effect",
    [
        "the award is zero",
        "the award is reduced to $0",
        "the award shall be zero",
        "the entire award is forfeited",
        "the award ceases",
    ],
)
def test_a_stated_zero_still_needs_a_pair_that_shows_it(effect):
    stated = (
        "The award is $20. If the worker is blind and the rent is greater than zero, "
        f"{effect}."
    )
    assert _pair_findings(stated, TAKEN) == []
    for formula in (PAID, REDUCED):
        [missing] = _pair_findings(stated, formula)
        assert "[zero]" in missing
