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
    "If the tax is zero, then the award shall be $1,000.50.",
    "(2) If the taxpayer’s adjusted gross income is zero, the monthly award is $0.50.",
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
    "If the tax is zero, the only award is $500.",
    "If the tax is zero, the award denied is $500.",
    "If the tax is zero, the trust gets none until income is $500.",
    # Another part of the clause states the zero, or the clause goes on.
    "If the tax is zero, the award is $500, and the credit is zero.",
    "If the tax is zero, and the trust is a foreign trust, the award is $500.",
    "If the tax is zero, the award is $500;",
    "If the tax is zero, the award is $500,",
    "If the tax is zero, the award is $500",
    # The check cuts a sentence at a second "if". This is the last piece of one.
    "if the tax is zero, the award is $500.",
    # An item of a list that goes on from the words above it.
    "(2) if the tax is zero, the award is $500.",
    # A longer text. The check cuts most of them into sentences before it reads them.
    "If the tax is zero, the award is $500. The credit is zero for a trust.",
    "A foreign trust gets no award. If the tax is zero, the award is $500.",
    "Years when award is zero In the case of any year in which the tax is zero, the"
    " award is $500.",
    # No comma closes a condition, and its result can be the zero.
    "If the tax is zero the award is $500.",
    "If the trust files late the credit is zero, the award is $500.",
    "If the trust files credit is zero, the award is $500.",
    "If the trusts file credit is zero, the award is $500.",
    "If the trust filed credit is zero, the award is $500.",
    "If the trust paid the fee late credit is zero, the award is $500.",
    "If the trust paid too late credit is zero, the award is $500.",
    "If claimed late credit is zero, the award is $500.",
    "If paragraph (3) governs line 5 is zero, line 6 is $500.",
    "If the trust files late the credit is zero, subject to paragraph (2).",
    "In the case of any year in which the trust files late the credit is zero, the"
    " award is $500.",
]


def effect(clause, above=""):
    """The effect that the check asks for, with these words above the clause."""
    text = above + clause
    span = len(above), len(text)
    branch = sc.SourceStructureBranch((), "exception-clause", "unit", clause, *span)
    return sc._whole_clause_effect_requirement(branch, text)


@pytest.mark.parametrize("text", ONLY_IN_THE_CONDITION)
def test_a_zero_in_the_condition_asks_for_a_changed_result(text):
    assert effect(text) == "change"
    # A piece of a longer clause keeps its zero: the rest can hold another condition.
    assert sc._source_exception_effect_requirement(text) == "zero"


@pytest.mark.parametrize("text", CAN_BE_THE_RESULT)
def test_any_other_zero_asks_for_a_zero(text):
    assert effect(text) == "zero"


@pytest.mark.parametrize(
    "word",
    "the any such this that a an its his her their your is are was were be been has"
    " have had do does did shall must may might can could will would should and or but"
    " nor not no only if when where unless until except which who whom whose than as of"
    " for in under to by from with without on at".split(),
)
def test_a_phrase_with_a_verb_or_a_joining_word_is_not_one_amount(word):
    assert effect(f"If the trust {word} credit is zero, the award is $500.") == "zero"


IF_ZERO = "If the tax is zero, the award is $500."
# As in 26 USC 642(b)(2)(C): each list (I), (II) belongs to an item above.
INNER_LISTS = (
    "(i) In general The award is the amount determined— (I) by age, and (II) by income."
    " (ii) Trust The term “trust” means a trust if— (I) it is old, and (II) it is small. "
)


@pytest.mark.parametrize(
    "above,clause,asks",
    [
        ("The fee is $5. ", IF_ZERO, "change"),
        ("(a) The fee is $5.\n\n", f"(b) {IF_ZERO}", "change"),
        ("(b) Low taxes. ", IF_ZERO, "change"),
        ("(a) The so-called well-off trust pays $5. ", IF_ZERO, "change"),
        (INNER_LISTS, f"(iii) {IF_ZERO}", "change"),
        (INNER_LISTS, f"(3) {IF_ZERO}", "change"),
        (INNER_LISTS, f"(c) {IF_ZERO}", "change"),
        # The clause can be an item of the inner list, or of a list inside it.
        (INNER_LISTS, f"(III) {IF_ZERO}", "zero"),
        (INNER_LISTS, f"(B) {IF_ZERO}", "zero"),
        (INNER_LISTS, f"(aa) {IF_ZERO}", "zero"),
        (INNER_LISTS, IF_ZERO, "zero"),
        # A colon or a dash opens a list, or a row of sentences, for one case alone.
        ("(b) In the case of a foreign trust— (1) The fee is $5. ", IF_ZERO, "zero"),
        ("(b) For a foreign trust— (1) The fee is $5. ", f"(2) {IF_ZERO}", "zero"),
        (
            "(b) For a foreign trust—\n\n(1) The fee is $5.\n\n",
            f"(2) {IF_ZERO}",
            "zero",
        ),
        ("For a foreign trust:\n\nThe fee is $5.\n\n", IF_ZERO, "zero"),
        # The words right above the clause are not a sentence of their own.
        ("(b) For a foreign trust, (1) the fee is $5; and ", f"(2) {IF_ZERO}", "zero"),
        ("(b) For a foreign trust\n\n", f"(1) {IF_ZERO}", "zero"),
        ("The fee is $5. (2) ", IF_ZERO, "zero"),
    ],
)
def test_words_above_a_clause_can_add_a_condition(above, clause, asks):
    assert effect(clause, above) == asks


@pytest.mark.parametrize("mark", [*":：‐‑‒–—―−", " - ", "- ", " -", "--"])
def test_each_colon_and_dash_can_open_a_list(mark):
    above = f"(b) For a foreign trust{mark}the fee is $5. "
    assert effect(IF_ZERO, above) == "zero"


FACT = "base_amount_is_zero"
AMOUNTS = dict(ordinary_award=100, special_award=500, extra=50, income_limit=50000)
SPECIAL = f"if {FACT}: special_award else: ordinary_award"


def lacks_a_pair(
    text,
    formulas,
    cases,
    *,
    inputs=(FACT,),
    cite="us/statute/99/777/a",
    source=None,
    dtypes={},
):
    """Whether the cases, each its facts, results and year, leave a pair missing."""

    def rule(name, kind, formula, **more):
        source_text = dict(corpus_citation_path=cite, excerpt=text)
        atom = dict(path="versions[0].formula", kind="formula", source=source_text)
        return dict(
            name=name,
            kind=kind,
            source=source or "99 USC 777(a)",
            dtype=dtypes.get(name, "Money"),
            versions=[dict(formula=str(formula), effective_from="2020-01-01")],
            metadata=dict(proof=dict(atoms=[atom])),
            **more,
        )

    place = dict(entity="Person", period="Year")
    payload = {
        "format": "rulespec/v1",
        "inputs": [
            dict(name=n, dtype="Judgment" if "_is_" in n else "Money", **place)
            for n in inputs
        ],
        "rules": [rule(n, "parameter", amount) for n, amount in AMOUNTS.items()]
        + [rule(n, "derived", formula, **place) for n, formula in formulas.items()],
    }
    found = sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path=cite,
        test_cases=[
            dict(period=(*year, "2021")[0], input=dict(zip(inputs, facts)), output=out)
            for facts, out, *year in cases
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return pair in [getattr(issue, "check", None) for issue in found]


AMOUNT = "The award is $100. If the base amount is zero, the award is $500."
NO_AWARD = "The award is $100. If the base amount is zero, no award is allowed."


@pytest.mark.parametrize(
    "text,formula,awards,missing",
    [
        (AMOUNT, SPECIAL, (500, 100), False),
        # Wrong modules: the condition decides nothing.
        (AMOUNT, "ordinary_award", (100, 100), True),
        (AMOUNT, "special_award", (500, 500), True),
        (AMOUNT, f"if {FACT}: extra + extra else: ordinary_award", (100, 100), True),
        (NO_AWARD, f"if {FACT}: 0 else: ordinary_award", (0, 100), False),
        # A wrong module: it pays an award where the law allows none.
        (NO_AWARD, SPECIAL, (500, 100), True),
    ],
)
def test_the_pair_shows_the_result_that_the_clause_states(
    text, formula, awards, missing
):
    cases = [([fact], dict(award=x)) for fact, x in zip((True, False), awards)]
    assert lacks_a_pair(text, dict(award=formula), cases) is missing


@pytest.mark.parametrize(
    "dtype,formula,results",
    [
        ("Judgment", FACT, (True, False)),
        ("Integer", f"if {FACT}: 1 else: 0", (1, 0)),
    ],
)
def test_a_rule_that_repeats_the_condition_doesn_t_show_its_result(
    dtype, formula, results
):
    """The award ignores the base amount."""
    formulas = dict(award="ordinary_award", special_award_applies=formula)
    cases = [
        ([fact], dict(award=100, special_award_applies=result))
        for fact, result in zip((True, False), results)
    ]
    dtypes = dict(special_award_applies=dtype)
    assert lacks_a_pair(AMOUNT, formulas, cases, dtypes=dtypes)


@pytest.mark.parametrize(
    "lead,first,second,missing",
    [
        # Each award is for a foreign trust alone, and the module gives it to any trust.
        (
            "In the case of a foreign trust—",
            "the award is $100; and",
            "if the base amount is zero, the award is $500.",
            True,
        ),
        (
            "The following rules apply to a foreign trust:",
            "The award is $100.",
            "If the base amount is zero, the award is $500.",
            True,
        ),
        # The same module for a unit that has no such words.
        (
            "The awards are as follows.",
            "The award is $100.",
            "If the base amount is zero, the award is $500.",
            False,
        ),
    ],
)
def test_a_condition_above_the_list_isn_t_lost(lead, first, second, missing):
    text = f"{lead}\n\n(1) {first}\n\n(2) {second}"
    cases = [([True], dict(award=500)), ([False], dict(award=100))]
    place = "99 USC 777(a)(2)"
    assert lacks_a_pair(text, dict(award=SPECIAL), cases, source=place) is missing


@pytest.mark.parametrize("fact", ["income_is_zero", "is_zero", "amount_is_zero"])
def test_a_pair_on_another_fact_isn_t_the_condition_s(fact):
    """The names share the word "zero" with the condition, but not "base amount"."""
    formulas = dict(award=f"if {fact}: special_award else: ordinary_award")
    cases = [([True], dict(award=500)), ([False], dict(award=100))]
    assert lacks_a_pair(AMOUNT, formulas, cases, inputs=[fact])


def test_a_pair_of_another_clause_doesn_t_show_the_condition():
    """The fee has a pair in each year. The award ignores the base amount."""
    text = (
        "The award is $100 and the fee is $50. If the base amount is zero, the award is"
        " $500. If the net income is zero, the fee is $100."
    )
    fact = "net_income_is_zero"
    formulas = dict(
        award="ordinary_award", fee=f"if {fact}: ordinary_award else: extra"
    )
    cases = [
        ([on], dict(award=100, fee=100 if on else 50), period)
        for period in ("2021", "2022")
        for on in (True, False)
    ]
    assert lacks_a_pair(text, formulas, cases, inputs=[fact])


@pytest.mark.parametrize("supplement,missing", [(0, False), (50, True)])
def test_a_clause_that_goes_on_after_a_semicolon_keeps_its_zero(supplement, missing):
    text = (
        "The award is $100 and the supplement is $50. If the base amount is zero, the"
        " award is $500; and the supplement is zero."
    )
    formulas = dict(award=SPECIAL, supplement="extra")
    if not supplement:
        formulas["supplement"] = f"if {FACT}: 0 else: extra"
    cases = [
        ([True], dict(award=500, supplement=supplement)),
        ([False], dict(award=100, supplement=50)),
    ]
    assert lacks_a_pair(text, formulas, cases) is missing


@pytest.mark.parametrize("above,missing", [(0, False), (500, True)])
def test_a_condition_beside_the_form_keeps_its_zero(above, missing):
    """The words that "unless" governs have the form. The whole clause doesn't."""
    text = (
        "If the tax liability is zero, the refund is $500 unless the household income"
        " exceeds the income limit of $50,000."
    )
    low = "if tax_liability == 0: special_award else: 0"
    formula = f"if household_income > income_limit: {above} else: {low}"
    cases = [
        ([0, 50001], dict(refund=above)),
        ([0, 50000], dict(refund=500 if not above else 0)),
        ([9, 50000], dict(refund=0)),
    ]
    if above:
        formula = "if household_income > income_limit: special_award else: 0"
    inputs = "tax_liability", "household_income"
    assert lacks_a_pair(text, dict(refund=formula), cases, inputs=inputs) is missing


def test_an_eased_clause_takes_no_pair_from_another():
    """Two pairs serve three sentences. Only the second is excused without one."""
    text = (
        "The ordinary award is $100, but it is not payable if the income is nil. This"
        " section is subject to clause 7 (Income) of Schedule 4. If the income is zero,"
        " the award is $500."
    )
    fact = "income_is_zero"
    formulas = dict(
        ordinary=f"if {fact}: 0 else: ordinary_award",
        award=f"if {fact}: special_award else: ordinary",
    )
    cases = [
        ([True], dict(ordinary=0, award=500)),
        ([False], dict(ordinary=100, award=100)),
    ]
    assert not lacks_a_pair(
        text,
        formulas,
        cases,
        inputs=[fact],
        cite="nz/statute/act/public/2099/0999/section/17",
        source="Example Act 2099, section 17",
    )
