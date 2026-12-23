"""When a clause that says "is zero" asks its cases for a result of zero.

The quotes from 26 USC 642(b)(2)(C)(iii)(I) and from a Canadian form aside, the
clauses are made up.
"""

import json

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

YEARS = (
    "In the case of any taxable year in which the exemption amount under section"
    " 151(d) is zero, clause (i) shall be applied by substituting “$4,150” for “the"
    " exemption amount under section 151(d)”."
)

ONLY_IN_THE_CONDITION = [
    "(iii) Years when personal exemption amount is zero (I) In general " + YEARS,
    "(I) In general " + YEARS,
    YEARS,
    "In the case of any month in which the net income is zero, the award is $500.",
    "If the base amount is zero, the award is $500.",
    "If the tax is zero, then the award shall be $1,000.50;",
    "(2) if the taxpayer’s adjusted gross income is zero, the monthly award is $0.50",
]

CAN_BE_THE_RESULT = [
    # The clause states a zero as its result.
    "The credit is zero if the taxpayer is a nonresident.",
    "If the trust is a foreign trust, the award is zero.",
    "If the tax is zero, the award is zero.",
    "If the tax is zero the award is zero.",
    "If the tax is zero, the award is $0.00.",
    "If the tax is zero, the award shall be $0.",
    "If the tax is zero, clause (i) shall be applied by substituting “$0” for “$5”.",
    "If the tax is zero, clause (i) shall be applied by substituting “zero” for “$5”.",
    'If the amount is "0", do not complete lines 2 to 17, and enter "0" on line 20. 1',
    # It states one in other words, or may do so.
    "If the tax is zero, no award is allowed.",
    "If the tax is zero, the award is nil.",
    "If the tax is zero, the award is the tax.",
    "If the tax is zero, the award is reduced by 100 percent.",
    "If the tax is zero, the award is $500 less the full award.",
    "If the tax is zero, the award ends.",
    "If the tax is zero, leave line 4 blank.",
    "If the tax is zero, this section shall not apply.",
    "In the case of any year in which the tax is zero, subsection (b) shall not apply.",
    # Another part of the clause states the zero.
    "If the tax is zero, the award is $500, and the credit is zero.",
    "If the tax is zero, the award is $500. The credit is zero for a trust.",
    "If the tax is zero, the award is $500. A foreign trust gets no award.",
    "A foreign trust gets no award. If the tax is zero, the award is $500.",
    "If the tax is zero, and the trust is a foreign trust, the award is $500.",
    # No comma closes a condition, and its result can be the zero.
    "If the tax is zero the award is $500.",
    "If the trust files late the credit is zero, the award is $500.",
    "If the trust files late credit is zero, the award is $500.",
    "If the trusts file late credit is zero, the award is $500.",
    "If the trust filed late credit is zero, the award is $500.",
    "If claimed late credit is zero, the award is $500.",
    "If paragraph (3) governs line 5 is zero, line 6 is $500.",
    "If the trust files late the credit is zero, subject to paragraph (2).",
    "In the case of any year in which the trust files late the credit is zero, the"
    " award is $500.",
]


@pytest.mark.parametrize("text", ONLY_IN_THE_CONDITION)
def test_a_zero_in_the_condition_asks_for_a_changed_result(text):
    assert sc._clause_effect_requirement(text) == "change"


@pytest.mark.parametrize("text", CAN_BE_THE_RESULT)
def test_any_other_zero_asks_for_a_zero(text):
    assert sc._clause_effect_requirement(text) == "zero"


@pytest.mark.parametrize(
    "word",
    "the any such this that a an its his her their your is are was were be been has"
    " have had do does did shall must may might can could will would should and or but"
    " nor if when where unless except which who whom whose than as of for in under to"
    " by from with without on at".split(),
)
def test_a_phrase_with_a_verb_or_a_joining_word_is_not_one_amount(word):
    text = f"If the trust {word} late credit is zero, the award is $500."
    assert sc._clause_effect_requirement(text) == "zero"


def lacks_a_pair(text, formula, awards):
    """Whether two cases, with a base amount of zero and without, leave a pair missing."""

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

    fact = "base_amount_is_zero"
    place = dict(entity="Person", period="Year")
    payload = {
        "format": "rulespec/v1",
        "inputs": [dict(name=fact, dtype="Judgment", **place)],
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
            dict(period="2021", input={fact: is_zero}, output=dict(award=award))
            for is_zero, award in zip((True, False), awards)
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return pair in [getattr(issue, "check", None) for issue in found]


AMOUNT = "The award is $100. If the base amount is zero, the award is $500."
NO_AWARD = "The award is $100. If the base amount is zero, no award is allowed."
SPECIAL = "if base_amount_is_zero: special_award else: ordinary_award"


@pytest.mark.parametrize(
    "text,formula,awards,missing",
    [
        (AMOUNT, SPECIAL, (500, 100), False),
        # Wrong modules: the condition decides nothing.
        (AMOUNT, "ordinary_award", (100, 100), True),
        (AMOUNT, "special_award", (500, 500), True),
        (
            AMOUNT,
            "if base_amount_is_zero: ordinary_award else: ordinary_award",
            (100, 100),
            True,
        ),
        (NO_AWARD, "if base_amount_is_zero: 0 else: ordinary_award", (0, 100), False),
        # A wrong module: it pays an award where the law allows none.
        (NO_AWARD, SPECIAL, (500, 100), True),
    ],
)
def test_the_pair_shows_the_result_that_the_clause_states(
    text, formula, awards, missing
):
    assert lacks_a_pair(text, formula, awards) is missing
