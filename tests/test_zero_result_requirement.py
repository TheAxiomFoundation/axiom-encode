"""Clauses that say "is zero" in their condition: which an entry can stand for.

Only `fixed_by_law` entries use the form. Without an entry each such clause keeps the
demand for a result of zero, since words elsewhere can limit it in ways that no pattern
sees. The quotes from 26 USC 642(b)(2)(C)(iii)(I) and from a Canadian form aside, the
clauses are made up.
"""

import json

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

YEARS = (
    "In the case of any taxable year in which the exemption amount under section"
    " 151(d) is zero, clause (i) shall be applied by substituting “$4,150” for “the"
    " exemption amount under section 151(d)”."
)

THE_FORM = [
    "(iii) Years when personal exemption amount is zero (I) In general " + YEARS,
    "(I) In general " + YEARS,
    YEARS,
    "In the case of any month in which the net income is zero, the award is $500.",
    "If the base amount is zero, the award is $500.",
    "If the tax is zero, then the award shall be $1,000.50.",
    "(2) If the adjusted gross income is zero, the award is $0.50.",
]

OTHER_CLAUSES = [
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
    "If the credit denied is zero, the award is $500.",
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


@pytest.mark.parametrize("text", THE_FORM)
def test_a_clause_of_the_form(text):
    named, printed = rr.zero_form(text)
    assert printed in text and all(word in text for word in named)
    # Without an entry the check asks for a result of zero.
    assert sc._source_exception_effect_requirement(text) == "zero"


@pytest.mark.parametrize("text", OTHER_CLAUSES)
def test_any_other_clause_is_not_of_the_form(text):
    assert rr.zero_form(text) is None


@pytest.mark.parametrize(
    "word",
    "the any such this that a an its his her their your is are was were be been has"
    " have had do does did shall must may might can could will would should and or but"
    " nor not no only if when where unless until except which who whom whose than as of"
    " for in under to by from with without on at never rarely seldom hardly"
    " paid left made held got gets took gave kept lost sold spent".split(),
)
def test_a_phrase_with_a_verb_or_a_joining_word_is_not_one_amount(word):
    assert not rr.zero_form(f"If the trust {word} credit is zero, the award is $500.")


IF_ZERO = "If the tax is zero, the award is $500."
# As in 26 USC 642(b)(2)(C): each list (I), (II) belongs to an item above.
INNER_LISTS = (
    "(i) In general The award is the amount determined— (I) by age, and (II) by income."
    " (ii) Trust The term “trust” means a trust if— (I) it is old, and (II) it is small. "
)


def stands_alone(clause, above):
    row = dict(text=clause, physical_start=len(above))
    return rr.stands_alone(row, above + clause)


@pytest.mark.parametrize(
    "above,clause,alone",
    [
        ("The fee is $5. ", IF_ZERO, True),
        ("(a) The fee is $5.\n\n", f"(b) {IF_ZERO}", True),
        ("(b) Low taxes. ", IF_ZERO, True),
        ("(a) The so-called well-off trust pays $5. ", IF_ZERO, True),
        (INNER_LISTS, f"(iii) {IF_ZERO}", True),
        (INNER_LISTS, f"(3) {IF_ZERO}", True),
        (INNER_LISTS, f"(c) {IF_ZERO}", True),
        # The clause can be an item of the inner list, or of a list inside it.
        (INNER_LISTS, f"(III) {IF_ZERO}", False),
        (INNER_LISTS, f"(B) {IF_ZERO}", False),
        (INNER_LISTS, f"(aa) {IF_ZERO}", False),
        (INNER_LISTS, IF_ZERO, False),
        # A colon or a dash opens a list, or a row of sentences, for one case alone.
        ("(b) In the case of a foreign trust— (1) The fee is $5. ", IF_ZERO, False),
        ("(b) For a foreign trust— (1) The fee is $5. ", f"(2) {IF_ZERO}", False),
        (
            "(b) For a foreign trust—\n\n(1) The fee is $5.\n\n",
            f"(2) {IF_ZERO}",
            False,
        ),
        ("For a foreign trust:\n\nThe fee is $5.\n\n", IF_ZERO, False),
        # The words right above the clause are not a sentence of their own.
        ("(b) For a foreign trust, (1) the fee is $5; and ", f"(2) {IF_ZERO}", False),
        ("(b) For a foreign trust\n\n", f"(1) {IF_ZERO}", False),
        ("The fee is $5. (2) ", IF_ZERO, False),
    ],
)
def test_words_above_a_clause_can_add_a_condition(above, clause, alone):
    assert stands_alone(clause, above) is alone


@pytest.mark.parametrize("mark", [*":：‐‑‒–—―−", " - ", "- ", " -", "--"])
def test_each_colon_and_dash_can_open_a_list(mark):
    above = f"(b) For a foreign trust{mark}the fee is $5. "
    assert not stands_alone(IF_ZERO, above)


FACT = "base_amount_is_zero"
AMOUNTS = dict(ordinary_award=100, special_award=500)
SPECIAL = f"if {FACT}: special_award else: ordinary_award"


def lacks_a_pair(
    text,
    formulas,
    cases,
    *,
    inputs=(FACT,),
    cite="us/statute/99/777/a",
    source=None,
):
    """Whether the cases, each its facts, results and year, leave a pair missing."""

    def rule(name, kind, formula, **more):
        source_text = dict(corpus_citation_path=cite, excerpt=text)
        atom = dict(path="versions[0].formula", kind="formula", source=source_text)
        return dict(
            name=name,
            kind=kind,
            source=source or "99 USC 777(a)",
            dtype="Money",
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


@pytest.mark.parametrize(
    "text,fact,when,otherwise",
    [
        # The pair is on another fact, or on the opposite one.
        ("The award is $100. If the taxable income is zero, the award is $500.",)
        + ("income_is_taxable", 500, 100),
        ("The award is $100. If the base amount is zero, the award is $500.",)
        + ("base_amount_is_not_zero", 500, 100),
        # The module turns the clause round.
        ("The award is $100. If the base amount is zero, the award is $500.",)
        + (FACT, 100, 500),
        # A sentence above or below the clause limits it. The module pays anyone.
        (
            "This subsection applies only to a foreign trust.\n\n(1) The award is $100."
            "\n\n(2) If the base amount is zero, the award is $500.",
            FACT,
            500,
            100,
        ),
        (
            "The award is $100. If the base amount is zero, the award is $500. The"
            " preceding sentence applies only to a foreign trust.",
            FACT,
            500,
            100,
        ),
        # The result is a zero in other words.
        ("The award is $100. If the base amount is zero, no award is allowed.",)
        + (FACT, 500, 100),
    ],
)
def test_without_an_entry_a_wrong_module_stays_refused(text, fact, when, otherwise):
    named = {500: "special_award", 100: "ordinary_award"}
    formula = f"if {fact}: {named[when]} else: {named[otherwise]}"
    cases = [([True], dict(award=when)), ([False], dict(award=otherwise))]
    place = "99 USC 777(a)(2)" if "(2)" in text else None
    assert lacks_a_pair(text, dict(award=formula), cases, inputs=[fact], source=place)
