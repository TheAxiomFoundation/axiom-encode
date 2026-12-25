"""A share that a sentence states in words (#2861).

The sentences, the modules and the cases are made up, and the amounts worked out by hand.
"""

import functools
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.worded_shares import (
    _results,
    _states_a_proportion,
    why_no_share,
)

ROW = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
IMPORT = "us:statutes/99/9998#imported_part"
# The credit of the member is 300. The class has 40 of the 120 that the fund earned, so
# its share of the credit is 300 × 40 ÷ 120 = 100.
PROPORTION = (
    "The credit of a member shall be treated as consisting of the same proportion of each "
    "class of items entering into the computation of the income of the fund as the total "
    "of each class bears to the income of the fund."
)
# Five percent of an income of 1,000 is 50.
PERCENTAGE = "The credit of a member is 5 percent of the income of the member."
IN_WORDS = PERCENTAGE.replace("5 percent", "five per cent")
AT_ONCE = "If the member asks, then 5 percent of the income is the credit."
FLAT = "The credit of a member is computed as the income and a flat rate of $20."
# The check reads two clauses here, and the condition is in the first.
IF_ASKED = (
    "If the fund asks, it files a return; the credit computed there is the amount which "
    "bears the same ratio to the tax as the income of a class bears to that of the fund."
)
FACTS = {"credit": 300, "class_income": 40, "fund_income": 120, "income": 1000}
FACTS |= {"given_share": 0.25, "classes_are_equal": "not_holds"}
RATES = {"credit_rate": 0.05, "fee_rate": 0.05, "third_rate": 0.03}
RATES |= {"flat_rate": 20, "no_rate": 0}


def _dtype(name):
    if name.startswith(("is_", "other_is_")) or name == "classes_are_equal":
        return "Judgment"
    return "Rate" if name.endswith("_rate") else "Money"


def _rule(name, formula, quote="", kind="derived"):
    about = {"entity": "TaxUnit", "period": "Year"} if kind == "derived" else {}
    source = {"source": {"corpus_citation_path": ROW, "excerpt": quote}}
    link = {"target": IMPORT, "output": "imported_part", "hash": "sha256:" + "0" * 64}
    atoms = [{"kind": "formula", **source}] if quote else []
    if formula == "imported_part":
        atoms.append({"kind": "import", "import": link})
    proof = {"atoms": [{"path": "versions[0].formula", **atom} for atom in atoms]}
    return {
        **{"name": name, "kind": kind, **about, "dtype": _dtype(name), "source": ROW},
        "metadata": {"proof": proof},
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }


def _asked(text, rules, quotes=None, *, declare=True):
    """The findings that no case shows a clause.

    Each rule is "name = formula -> the result that the case asserts, if it does".
    """
    parts = [rule.replace(" -> ", " = ").split(" = ") for rule in rules.split("; ")]
    module = {
        "format": "rulespec/v1",
        "imports": [IMPORT] if "imported" in rules else [],
        "inputs": [{"name": n, "dtype": _dtype(n)} for n in FACTS if declare],
        "rules": [
            *(
                _rule(n, str(v), text, "parameter")
                for n, v in RATES.items()
                if n in rules
            ),
            *(_rule(n, f, (quotes or {}).get(n, text)) for n, f, *_ in parts),
        ],
    }
    case = {
        "period": "2025",
        "input": {f"{MODULE}#input.{name}": value for name, value in FACTS.items()},
        "output": {f"{MODULE}#{n}": yaml.safe_load(v[0]) for n, _, *v in parts if v},
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        text,
        corpus_citation_path=ROW,
        test_cases=[case],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    check = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    return [issue for issue in issues if getattr(issue, "check", None) == check]


def _rows(table):
    """The lines "verdict  the rest" of a table, without its remarks."""
    lines = [line.strip() for line in table.splitlines()]
    return [line.split(None, 1) for line in lines if line and line[0] != "#"]


@pytest.mark.parametrize(
    ("verdict", "rules"),
    _rows("""
    right  share = credit * class_income / fund_income -> 100
    right  share = credit * given_share -> 75
    right  part = class_income / fund_income -> 0.3333333333333333; share = credit * part -> 100
    right  is_so = not classes_are_equal -> holds; share = if is_so: credit * given_share else: 0 -> 75
    # The import may be the share, and no case can show that it is.
    right  is_so = not classes_are_equal -> holds; share = imported_part -> 100
    # The whole credit, a sum, a difference, a limit, and yes or no.
    wrong  share = credit -> 300
    wrong  share = credit + class_income -> 340
    wrong  share = credit - class_income -> 260
    wrong  share = min(credit, class_income) -> 40
    wrong  is_so = not classes_are_equal -> holds
    wrong  is_so = class_income > 0 -> holds
    wrong  is_so = not classes_are_equal -> holds; share = (if is_so: credit else: 0) -> 300
    """),
)
def test_a_proportion_needs_a_product_or_a_quotient(verdict, rules):
    found = _asked(PROPORTION, rules)
    assert bool(found) == (verdict == "wrong")
    assert not found or "states a share of an amount" in found[0]
    assert {issue.found for issue in found} <= {"formulas that can't be the share"}


@pytest.mark.parametrize("text", [PERCENTAGE, IN_WORDS, AT_ONCE])
@pytest.mark.parametrize(
    ("verdict", "rules"),
    _rows("""
    right  paid = income * credit_rate -> 50
    wrong  paid = income + credit_rate -> 1000.05
    wrong  paid = income - credit_rate -> 999.95
    wrong  paid = max(income, credit_rate) -> 1000
    wrong  paid = credit_rate -> 0.05
    # The input is declared as money, so a later product doesn't make the sum right.
    wrong  paid = income + credit_rate -> 1000.05; later = paid * 2 -> 2000.1
    """),
)
def test_the_rate_of_a_percentage_is_no_amount(text, verdict, rules):
    found = _asked(text, rules)
    assert bool(found) == (verdict == "wrong")
    assert not found or "but `paid` uses the rate itself as an amount" in found[0]


@pytest.mark.parametrize("formula", ["income -> 1000", "income + credit_rate"])
def test_a_clause_that_no_case_shows_has_only_the_finding_it_had(formula):
    (found,) = _asked(PERCENTAGE, f"paid = {formula}")
    assert "states a percentage" not in found
    assert found.found == "no executed case reaches it"


def test_a_condition_before_the_clause_and_a_plain_number_state_no_share():
    assert not _asked(IF_ASKED, "is_so = not classes_are_equal -> holds")
    assert not _asked(FLAT, "paid = income + flat_rate -> 1020")


@pytest.mark.parametrize("quote", [PROPORTION, "", PERCENTAGE])
def test_a_module_that_works_the_share_out_passes_whatever_the_rule_quotes(quote):
    assert not _asked(
        f"{PROPORTION} {PERCENTAGE}",
        "is_so = not classes_are_equal -> holds; paid = income * credit_rate -> 50; "
        "share = credit * class_income / fund_income -> 100",
        {"is_so": PROPORTION, "paid": PERCENTAGE, "share": quote},
    )


def test_a_module_without_imports_or_a_list_of_inputs_only_reads_facts():
    # As in the example of the issue.
    asked = functools.partial(_asked, PROPORTION, declare=False)
    assert asked("is_so = not classes_are_equal -> holds")
    assert asked("share = credit -> 300")
    assert not asked("share = credit * class_income / fund_income -> 100")
    assert _why(PROPORTION, "share: undeclared", imports_nothing=True)
    assert not _why(PROPORTION, "share: 1030", imports_nothing=True)
    assert not _why(PROPORTION, "share: five_cents", imports_nothing=True)


def test_the_finding_does_not_name_a_rule_that_cannot_help():
    fee = "The fee of a member is computed as the credit less the class income."
    found = _asked(
        f"{PROPORTION} {fee}",
        "is_so = not classes_are_equal -> holds; fee = credit - class_income -> 260",
        {"is_so": PROPORTION, "fee": ""},
    )
    # The usual advice would be to quote the sentence on `fee`.
    (finding,) = [issue for issue in found if "states a share of an amount" in issue]
    assert "Asserted principal formula" not in finding


@pytest.mark.parametrize(
    ("verdict", "text"),
    _rows("""
    stated  It is the amount which bears the same ratio to X as A bears to B.
    stated  It equals the share that bears the same proportion to the part as A bears to B.
    stated  It is equal to the part that bears the same proportion to 2.5 as A bears to B.
    stated  It is an amount equal to the portion which bears the same ratio to X as A and B bear to C.
    stated  It is deemed to consist of the same ratio of 2.5 as A bears to B.
    stated  It is treated as consisting of the same proportion of X as A bears to B.
    # The sentence may begin in an earlier clause, before the "|".
    stated  It pays if asked. |It is the amount which bears the same ratio to X as A bears to B.
    silent  If X is 5. |It is the amount which bears the same ratio to X as A bears to B.
    stated  |(b) It is the amount which bears the same ratio to X as A bears to B.
    silent  A fund for which: 1. The fee is due; and 2. |The tax is the amount which bears the same ratio to X as A bears to B.
    stated  It pays “if asked.” |“It is the amount which bears the same ratio to X as A bears to B.
    silent  If asked—(a) |it is the amount which bears the same ratio to X as A bears to B.
    silent  If 26 U.S.C. 21 applies, |it is the amount which bears the same ratio to X as A bears to B.
    silent  If 26 U.S.C. Section 21 applies, |it is the amount which bears the same ratio to X as A bears to B.
    silent  If, under Treas. Reg. 1.99, |it is the amount which bears the same ratio to X as A bears to B.
    silent  If Pub. L. 99 applies, |it is the amount which bears the same ratio to X as A bears to B.
    silent  If par. B applies, |it is the amount which bears the same ratio to X as A bears to B.
    silent  If par. (2) or art. IV applies, |it is the amount which bears the same ratio to X as A bears to B.
    # A fact, a duty, a comparison, an amount that is worked out elsewhere, or no share.
    silent  Units are held in the same proportion as A bears to B.
    silent  It is less the costs allocated in the same proportion as A bears to B.
    silent  The return states the amount which bears the same ratio to X as A bears to B.
    silent  It is the amount, published yearly, which bears the same ratio to X as A bears to B.
    silent  The ratio that A bears to B is more than two.
    silent  It is the amount which bears the same ratio to X that A bears to B.
    silent  It is the amount which bears the same ratio to X. It grows as A bears to B.
    """),
)
def test_which_sentences_surely_state_a_proportion(verdict, text):
    before, _, clause = text.rpartition("|")
    assert _states_a_proportion(clause, before) == (verdict == "stated")


@pytest.mark.parametrize(
    ("verdict", "before"),
    _rows("""
    stated  (a) It pays if asked. (b)
    stated  The fund pays both: (1) The fee is due. (2)
    silent  A fund for which: (1) The fee is due. (2)
    silent  (a) It pays. A fund for which: (a) “The fee is due.” (c)
    silent  (a) It pays. A fund for which: (A) The fee is due. (B)
    silent  Under these conditions: (a) The fee is due. (b)
    # Its first item is "(i)" and not "(a)", and "paragraph (a) is" opens no list.
    silent  (a) It pays. A fund for which: (i) The fee is due. (ii)
    silent  (A) It pays. A fund for which: (I) The fee is due. (IV)
    silent  A fund for which: (a) The fee is due. The cost in paragraph (a) is paid. (b)
    # A list in the list, and a list whose opening isn't found.
    silent  A fund for which: (a) (1) The fee is due. (b) The cost covers: (1) The rent. (2)
    silent  (a) It pays. A fund for which: (a) (1) The fee is due. (b)
    silent  It pays if asked. (b)
    """),
)
def test_the_words_that_open_a_list_belong_to_its_items(verdict, before):
    clause = " The tax is the amount which bears the same ratio to X as A bears to B."
    assert _states_a_proportion(clause, before) == (verdict == "stated")


def test_a_very_long_list_says_nothing():
    clause = " The tax is the amount which bears the same ratio to X as A bears to B."
    assert not _states_a_proportion(clause, "(a) It pays. " * 3000 + "(b)")


def test_the_sentence_of_26_usc_661_b_is_read_in_its_section():
    path = Path(__file__).parent / "fixtures/usc-26-661-imported-gate/source.txt"
    text = path.read_text(encoding="utf-8")
    start = text.index("The amount determined under subsection (a) shall be treated")
    assert _states_a_proportion(text[start:], text[:start])


@pytest.mark.parametrize(
    "words",
    "If/Unless/Whether/When/Whenever/Where/Wherever/While/Until/Once/So long as/To the "
    "extent/In the event/On condition/Provided that/Should/In any case in which/A fund that/"
    "A fund who/A fund whose/A fund whom/No/Not/Nor/Neither/Never/Nothing in it says/In case/"
    "Provided/Insofar as/Before 2019/After 2019/Prior to 2019/As it must/"
    "Qualified means/As required".split("/"),
)
def test_a_proportion_after_such_words_can_be_a_condition(words):
    clause = " it is the amount which bears the same ratio to X as A bears to B."
    assert not _states_a_proportion(clause, words)
    # So can one so far into its sentence that its beginning is out of reach.
    assert not _states_a_proportion(clause, words + " a tax is due and" * 700)


@pytest.mark.parametrize(
    ("formula", "results"),
    [
        ("a + b - 5", ["5.0 a b"]),
        ("max(0, -a)", ["0.0 a"]),
        ("ceil(a) + floor(b) + round(c)", ["a b c"]),
        ("if a / b > c: d else: e", ["d", "e"]),
        ("(if a: b else: (if c: d else: e))", ["b", "d", "e"]),
        ("f + (if a: b else: (if c: d else: e))", ["0.0 b d e f"]),
        ("match a:\n  1 => b\n  2 => c * d", ["b", None]),
        *((formula, [""]) for formula in ("a > b", "a and not b", "not a")),
        *((formula, [None]) for formula in ("a * b", "a / b", "a[b]", "f(a)", "a.b")),
        *((formula, [None]) for formula in ("a + b * c", "min(a, b * c)", "-a * b")),
        *((formula, [None]) for formula in ("a + (if b: c else: d * e)", "", "a +")),
        ("9" * 400, [None]),
        ("a" + " + a" * 3000, [None]),
        (" + ".join(["(if a: b else: c)"] * 40), ["0.0 b c"]),
    ],
)
def test_what_a_formula_adds(formula, results):
    assert results == [
        parts if parts is None else " ".join(sorted(map(str, parts)))
        for parts in _results(formula)
    ]


def _why(text, formulas, *, imports_nothing=False, **about):
    """The reason, for the rules "name: formula" of a module."""
    rules = {
        name: _rule(name, formula) | about
        for name, formula in (rule.split(": ", 1) for rule in formulas.split("; "))
    }
    return why_no_share(
        sc.SourceStructureBranch((), "formula-clause", "", text, 0, len(text)),
        text,
        numbers=vp.extract_typed_numeric_occurrences_from_text,
        imports_nothing=imports_nothing,
        rules=rules,
        declared={
            **{n: _rule(n, str(v), "", "parameter") for n, v in RATES.items()},
            "third_part_rate": _rule(
                "third_part_rate", "0.33333333333", "", "parameter"
            ),
            "five_cents": _rule("five_cents", "0.05", "", "parameter"),
            "given_rate": {"dtype": "Rate", "versions": [{"value": 0.05}]},
            **{name: {"dtype": _dtype(name)} for name in ("a", "b", "c", "is_so")},
            **rules,
        },
    )


@pytest.mark.parametrize(
    ("verdict", "formulas"),
    _rows("""
    wrong  share: a
    wrong  share: max(0, a - b) + 1
    wrong  share: if is_so: a else: 0
    wrong  share: step; step: a
    wrong  paid: share; share: a
    wrong  is_it: a > b
    wrong  is_it: is_so; share: a
    # A product, a quotient, a table or a function anywhere may be it.
    maybe  share: a * b
    maybe  share: a; other: b / c
    maybe  share: if a / b > c: a else: b
    maybe  is_it: a * b > c
    maybe  share: shares[a]
    maybe  share: a.share
    maybe  share: share_of(a)
    # So may an import, a constant of the module, or a number, also in a comparison.
    maybe  is_it: imported
    maybe  is_it: a > imported
    maybe  share: if a > five_cents: b else: 0
    maybe  share: if is_so: a else: imported
    maybe  share: five_cents
    maybe  share: if is_so: a else: 1030
    maybe  share: a +
    # A rate may be for an amount in another module.
    maybe  part_rate: a; share: b
    """),
)
def test_which_modules_may_work_out_a_proportion(verdict, formulas):
    assert bool(_why(PROPORTION, formulas)) == (verdict == "wrong")
    assert not _why("The share is the credit.", formulas)


@pytest.mark.parametrize(
    "fact",
    "partner_share_of_tax/tax_shares/share/pro_rata_tax/prorated_tax/portion_of_tax/"
    "proportionate_tax/allocated_tax/allocable_tax/apportioned_tax/attributable_tax".split(
        "/"
    ),
)
def test_a_fact_that_is_named_as_a_share_may_be_it(fact):
    for name in (fact, f"the_{fact}_due"):
        assert not _why(PROPORTION, f"paid: {name}", imports_nothing=True)
    for name in ("shareholder_tax", "timeshare_tax"):
        assert _why(PROPORTION, f"paid: {name}", imports_nothing=True)


@pytest.mark.parametrize("dtype", ["Decimal", "Number", "Float"])
def test_a_rule_that_may_give_a_rate_says_nothing(dtype):
    assert not _why(PROPORTION, "share: a", dtype=dtype)


@pytest.mark.parametrize(
    ("verdict", "formulas"),
    _rows("""
    wrong  paid: a + credit_rate
    wrong  paid: a + given_rate
    wrong  paid: a + (if is_so: credit_rate else: 0)
    wrong  paid: if is_so: a + credit_rate else: a * third_rate
    # The sum of an amount and a rate is wrong, whatever happens to it later.
    wrong  paid: a + credit_rate; month: paid / b
    wrong  all_rate: credit_rate + third_rate; paid: a + all_rate
    maybe  all_rate: credit_rate + third_rate
    # A rate as an amount can only be right for a rule that multiplies it.
    wrong  paid: if is_so: credit_rate else: 0
    wrong  paid: imported + credit_rate
    wrong  paid: credit_rate; total: paid + 0.5; other: a * b
    wrong  paid: if is_so: credit_rate else: a * third_rate
    # Another rate of 5 percent, for another sentence.
    wrong  paid: credit_rate; fee: a * fee_rate
    maybe  paid: a * credit_rate; other: credit_rate
    maybe  all_rate: credit_rate; paid: a * all_rate; other: credit_rate
    maybe  paid: credit_rate; total: paid * b
    maybe  paid: credit_rate; total: amounts[paid]
    maybe  paid: credit_rate; total: amount_of(paid)
    maybe  paid: credit_rate; total: paid.amount
    maybe  paid: if is_so: a else: credit_rate; step: paid + b; total: step * c
    # The sentence prints neither 3 percent nor an amount of $0.05.
    maybe  paid: a + third_rate
    maybe  paid: a + five_cents
    maybe  paid: a * credit_rate
    maybe  paid: if credit_rate > a: b else: 0
    # The usual check asks for the number, so this one says nothing.
    maybe  paid: a
    """),
)
def test_which_rules_may_work_out_a_percentage(verdict, formulas):
    assert bool(_why(PERCENTAGE, formulas)) == (verdict == "wrong")


@pytest.mark.parametrize("dtype", ["Judgment", "Boolean", "Bool"])
def test_a_yes_or_no_uses_no_rate_as_an_amount(dtype):
    formula = "a <= (if is_so: b else: c) and a >= (if is_so: credit_rate else: 1)"
    assert not _why(PERCENTAGE, f"may_ask: {formula}", dtype=dtype)


def test_which_percentages_are_surely_no_amounts():
    assert _why(
        "The credit is 33 1/3 percent of the income.", "paid: a + third_part_rate"
    )
    assert not _why("The credit is 0 percent of it.", "paid: if is_so: a else: no_rate")
    # The same number is an amount in another sentence.
    also = f"{PERCENTAGE} The fee is computed at a rate of $0.05."
    assert not _why(also, "paid: a + credit_rate")


@pytest.mark.parametrize("versions", [None, "a", 5, [None], ["a"], [{}]])
def test_a_rule_without_a_formula_says_nothing(versions):
    assert not _why(PROPORTION, "share: a", versions=versions)


def test_every_version_counts():
    versions = [{"formula": "a"}, {"formula": "a * b"}]
    assert not _why(PROPORTION, "share: a", versions=versions)
    versions = [{"formula": "a * credit_rate"}, {"formula": "a + credit_rate"}]
    assert _why(PERCENTAGE, "share: a", versions=versions)
