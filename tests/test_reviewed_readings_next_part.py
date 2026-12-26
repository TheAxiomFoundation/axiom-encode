"""An entry for a fixed fact whose law goes on with a part that raises the amount.

The first tests use a made-up law. The others use the stored text of 26 USC 642(b),
where subclause (II) of (b)(2)(C)(iii) raises the $4,150 of subclause (I) from 2019 on.
The module there comes from a replay fixture, with the clause's one parameter and one
rule put in place of its test of section 151.
"""

import copy
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from tests import test_reviewed_readings as made_up

PART = (
    "(1) In the case of any year after 2022, the award shall be increased in the same"
    " manner as provided in section 5(a)."
)
TEXT = f"(a) The blue gain is paid.\n\n(b) {made_up.FIXED}\n\n{PART}"
LISTED = dict(citation_path=made_up.CITE + "/b/1", text=PART, raises_from="2023-01-01")
AMOUNT = ("award", "stated_award", "(b)", made_up.FIXED)
RAISED = ("raised_award", "award + net_cost", "(b)(1)", PART)
UNANSWERED = "No rule and no accepted deferral answers it."


def asks(monkeypatch, payload, cases, listed=(LISTED,), text=TEXT):
    """The finding that asks for a pair on the clause, or nothing."""
    row = made_up.entry(text, made_up.FIXED) | dict(must_also_answer=list(listed))
    found = made_up.findings(monkeypatch, text, payload, cases, row)
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return "".join(
        str(i) for i in found if getattr(i, "check", None) == pair and "4,150" in i
    )


def cases_of(*made):
    """One case for each year, net cost and set of results."""
    cases = [case for _year, _cost, out in made for case in made_up.one_case(**out)]
    for case, (year, cost, _out) in zip(cases, made):
        case["period"] = str(year)
        case["input"] = dict(case["input"], net_cost=cost)
    return cases


def test_a_module_that_leaves_the_part_out_is_refused(monkeypatch):
    payload = made_up.nested(AMOUNT)
    found = asks(monkeypatch, payload, made_up.one_case(award=4150))
    assert f"The law goes on in {made_up.CITE}/b/1, which raises this amount" in found
    assert UNANSWERED in found


@pytest.mark.parametrize(
    "made,passes",
    [
        ([(2021, 7, dict(award=4150)), (2023, 7, dict(raised_award=4157))], True),
        # The raised amount is asserted for no year that has it, or isn't raised there.
        ([(2021, 7, dict(award=4150, raised_award=4157))], False),
        ([(2023, 0, dict(award=4150, raised_award=4150))], False),
        ([(2023, 7, dict(award=4150))], False),
    ],
)
def test_a_rule_that_raises_the_amount(monkeypatch, made, passes):
    found = asks(monkeypatch, made_up.nested(AMOUNT, RAISED), cases_of(*made))
    assert (not found) is passes
    assert UNANSWERED not in found


@pytest.mark.parametrize(
    "place,quote,passes",
    [
        ("(b)(1)", None, True),
        ("", PART, True),
        ("", "shall be increased", True),
        # It speaks of the clause itself too, or of nothing in the part.
        ("(b)", PART, False),
        ("(b)(1)", TEXT, False),
        ("(b)(1)", "If the base amount is zero", False),
        ("", None, False),
        ("(a)", "The blue gain is paid.", False),
    ],
)
def test_the_raising_rule_speaks_of_the_part_alone(monkeypatch, place, quote, passes):
    payload = made_up.nested(AMOUNT, (*RAISED[:2], place, quote))
    cases = cases_of((2023, 7, dict(award=4150, raised_award=4157)))
    assert (not asks(monkeypatch, payload, cases)) is passes


@pytest.mark.parametrize(
    "formula,quote,passes",
    [
        ("raised_award", None, True),
        # It pays the amount as it was before the increase, whatever it quotes.
        ("award", None, False),
        ("award", PART, False),
        ("stated_award", PART, False),
    ],
)
def test_no_other_rule_reads_the_unraised_amount(monkeypatch, formula, quote, passes):
    payload = made_up.nested(AMOUNT, RAISED, ("paid", formula, "", quote))
    paid = 4157 if passes else 4150
    cases = cases_of((2023, 7, dict(award=4150, raised_award=4157, paid=paid)))
    assert (not asks(monkeypatch, payload, cases)) is passes


def defer(payload, place="/b/1", reason="99 U.S.C. 5(a)", last_day="2022-12-31"):
    payload["module"] = dict(
        deferred_outputs=[
            dict(
                output=f"us:statutes/99/777/a{place}#raised_award",
                reason=f"Cannot be computed until {reason} is encoded.",
            )
        ]
    )
    for rule in payload["rules"][:2]:
        rule["versions"][0]["effective_to"] = last_day
    return payload


@pytest.mark.parametrize(
    "change,passes",
    [
        ({}, True),
        (dict(reason="99 U.S.C. 6(a)"), False),
        # The amount goes on in a year in which it is no longer the law.
        (dict(last_day="2023-01-01"), False),
        (dict(last_day="2025-12-31"), False),
    ],
)
def test_a_deferred_part_ends_the_amount(monkeypatch, change, passes):
    payload = defer(made_up.nested(AMOUNT), **change)
    found = asks(monkeypatch, payload, cases_of((2021, 7, dict(award=4150))))
    assert (not found) is passes


@pytest.mark.parametrize(
    "year,paid,passes",
    [
        (2023, 7, True),
        (2022, 4150, True),
        # Another rule still gives the unraised amount, or the case has no day.
        (2023, 4150, False),
        ("2023-06-01", 4150, False),
        ("later", 4150, False),
        # A row can hold it too.
        (2023, [4150], False),
    ],
)
def test_a_deferred_part_leaves_no_later_case(monkeypatch, year, paid, passes):
    payload = defer(made_up.nested(AMOUNT, ("paid", "net_cost", "(a)")))
    cost = 7 if paid == 7 else 4150
    cases = cases_of((2021, 7, dict(award=4150)), (year, cost, dict(paid=paid)))
    assert (not asks(monkeypatch, payload, cases)) is passes


def test_a_deferred_part_has_no_rule(monkeypatch):
    """Here the module defers the part, and gives the amount before it all the same."""
    payload = defer(made_up.nested(AMOUNT, ("paid", "net_cost", "(b)(1)", PART)))
    cases = cases_of((2021, 7, dict(award=4150)), (2023, 4150, dict(paid=4150)))
    assert asks(monkeypatch, payload, cases)


@pytest.mark.parametrize(
    "listed",
    [
        # Other words than the text has, and words from another place.
        [dict(LISTED, text=PART.replace("any year", "a year"))],
        [dict(LISTED, text=PART), dict(LISTED, citation_path=made_up.CITE + "/b/2")],
    ],
)
def test_an_entry_with_other_words_than_the_text_is_not_read(monkeypatch, listed):
    listed[-1]["text"] = listed[-1]["text"].replace(
        "(1)", f"({listed[-1]['citation_path'][-1]})"
    )
    payload = made_up.nested(AMOUNT, RAISED)
    cases = cases_of((2023, 7, dict(award=4150, raised_award=4157)))
    found = asks(monkeypatch, payload, cases, listed)
    assert found
    assert "a law fixes the fact" not in found


@pytest.mark.parametrize(
    "listed",
    [
        None,
        "none",
        ["(1)"],
        [LISTED, LISTED],
        [{k: v for k, v in LISTED.items() if k != "raises_from"}],
        [LISTED | dict(note="x")],
        [LISTED | dict(citation_path=made_up.CITE)],
        [LISTED | dict(citation_path="us/statute/99/888/b/1")],
        [LISTED | dict(citation_path=made_up.CITE + "/b/2")],
        [LISTED | dict(text=PART[:-1])],
        [LISTED | dict(text=PART[4:])],
        # The day is a date after the first day of the fixing law, and not past its last.
        [LISTED | dict(raises_from=None)],
        [LISTED | dict(raises_from="2023")],
        [LISTED | dict(raises_from=made_up.LAW["from"])],
        [LISTED | dict(raises_from="2026-01-01")],
    ],
)
def test_the_list_has_one_form(listed):
    row = made_up.entry(TEXT, made_up.FIXED)
    assert rr.parse(json.dumps(row | dict(must_also_answer=[LISTED])))
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row | dict(must_also_answer=listed)))


@pytest.mark.parametrize(
    "inner,behind,reads",
    [
        ("(I)", "", True),
        ("(I)", " (II) Increase", False),
        # The next item of a list above: (iii) has ended.
        ("(I)", " (iv) Fees", True),
        ("(I)", "\n\n(D) Fees", True),
        ("(i)", " (ii) Increase", False),
        ("(i)", " (D) Fees", True),
        ("(A)", " (B) Increase", False),
        ("(A)", " (4) Fees", True),
        ("(1)", " (2) Increase", False),
        # One label: what follows is another clause.
        ("", " (iv) Increase", True),
    ],
)
def test_an_empty_list_needs_the_end_of_the_clause(monkeypatch, inner, behind, reads):
    heading = f"{inner} In general " if inner else ""
    clause = f"(iii) Years when base amount is zero {heading}{made_up.FIXED}"
    text = clause + behind + "."
    row = json.loads(made_up.fixed_row(clause))
    row |= dict(source_text_sha256=rr.text_sha256(text), must_also_answer=[])
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(row)))
    assert bool(rr.reviewed(made_up.CITE, text)) is reads


def test_only_an_entry_for_a_fixed_fact_has_the_list():
    row = made_up.entry(TEXT, made_up.FIXED)
    del row["must_also_answer"]
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))
    row = made_up.entry(made_up.CLASS)
    assert rr.parse(json.dumps(row))
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row | dict(must_also_answer=[])))


@pytest.mark.parametrize(
    "text,reads",
    [
        ("(II) The amount shall be increased in the same manner as provided in ", True),
        ("(II) The amount in subparagraph (A) is raised in the same manner as"
         " provided\nin ", True),
        ("The amount is raised in the same manner as provided in ", True),
        # The words stand in a smaller item, which a deferral can name.
        ("(iii) (I) In general The amount is $5. (II) Increase The amount is raised in"
         " the same manner as provided in ", False),
        ("(iii) The amount is— (I) raised in the same manner as provided in ", False),
        ("The amount is not raised in the same manner as provided in ", False),
        ("The amount is raised in the same manner as in ", False),
        ("The amount is raised as provided in ", False),
        ("In the same manner as provided in this section, see ", False),
    ],
)  # fmt: skip
def test_the_link_phrase_of_a_deferral(text, reads):
    for reference in ("section 6334(d)(4)(C)", "26 U.S.C. 6334(d)(4)(C)"):
        assert reads is sc._source_scope_cites_usc_dependency(
            f"{text}{reference}.",
            title="26",
            section="6334",
            fragments=("d", "4", "c"),
            allow_relative_reference=True,
        )


CITE = "us/statute/26/642/b"
MODULE = "us:statutes/26/642/b#"
FIXTURE = (
    Path(__file__).parent
    / "fixtures/us_replay_benchmark/local-usc-26-642-b-footnote-marks-20261222"
)
STATUTE = (FIXTURE / "source.txt").read_text("utf8").strip()
CLAUSE, SUBCLAUSE = (
    STATUTE[STATUTE.index(start) : STATUTE.index(end)].strip()
    for start, end in (
        ("(iii) Years when", "(II) Inflation adjustment"),
        ("(II) Inflation adjustment", "(3) Deductions in lieu"),
    )
)
ZERO = dict(
    citation_path="us/statute/26/151/d/5",
    excerpt=(
        "In the case of a taxable year beginning after December 31, 2017 —\n\n"
        "(A) Exemption amount The term “exemption amount” means zero."
    ),
)
ENTRY = dict(
    made_up.entry(made_up.FIXED, made_up.FIXED),
    citation_path=CITE,
    source_text_sha256=rr.text_sha256(STATUTE),
    physical_start=STATUTE.index(CLAUSE),
    text=CLAUSE,
    operand_words=[["exemption", "amount"]],
    fixed_by=ZERO | {"from": "2018-01-01", "to": None, "result": "$4,150"},
    must_also_answer=[
        dict(
            citation_path=CITE + "/2/C/iii/II",
            text=SUBCLAUSE,
            raises_from="2019-01-01",
        )
    ],
)
STATED = "disability_trust_substitution_base_amount"
AWARD = "disability_trust_exemption_base_before_adjustments"
PAID = "estate_or_trust_personal_exemption_deduction"
RAISED_AMOUNT = "disability_trust_exemption_amount_of_the_year"
INCREASE = "increase_under_section_6334_d_4_c"
DISABILITY = "is_qualified_disability_trust"
# These read section 151 or section 67(e). No other rule here needs an import.
DROPPED = (
    "disability_trust_zero_exemption_substitution_applies",
    "qualified_disability_trust_adjusted_gross_income",
)


def quoting(*quotes):
    return [
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=cite, excerpt=excerpt),
        )
        for cite, excerpt in quotes
    ]


def unit(paid=AWARD, year=2026, amount=4150):
    """Section 642(b), and a module that pays ``paid`` to a qualified disability trust."""
    payload = yaml.safe_load((FIXTURE / "candidate.yaml").read_text("utf8"))
    cases = yaml.safe_load((FIXTURE / "candidate.test.yaml").read_text("utf8"))
    del payload["imports"], payload["module"]["deferred_outputs"]
    payload["rules"] = [r for r in payload["rules"] if r["name"] not in DROPPED]
    named = {rule["name"]: rule for rule in payload["rules"]}
    for name, formula in ((STATED, "4150"), (AWARD, STATED)):
        named[name].update(
            source="26 USC 642(b)(2)(C)(iii)(I)",
            versions=[dict(effective_from="2018-01-01", formula=formula)],
        )
        named[name]["metadata"]["proof"]["atoms"] = quoting(
            (CITE, CLAUSE), tuple(ZERO.values())
        )
    gone = {MODULE + name for name in (*DROPPED, AWARD)}
    cases = [case for case in cases if not gone & case["output"].keys()]

    def case(year, inputs, **output):
        cases.append(
            dict(
                name=f"case {len(cases)}",
                period=dict(
                    period_kind="tax_year", start=f"{year}-01-01", end=f"{year}-12-31"
                ),
                input={f"{MODULE}input.{k}": v for k, v in inputs.items()},
                output={MODULE + k: v for k, v in output.items()},
            )
        )

    case(2018, {}, **{AWARD: 4150})
    if paid is not None:
        trust = "governing_instrument_requires_current_distribution_of_all_income"
        named[PAID]["versions"] = [
            dict(
                effective_from="2018-01-01",
                formula=(
                    "if is_estate_or_trust:\n    if is_estate:\n"
                    "        estate_deduction_amount\n    else:\n"
                    f"        if {DISABILITY}:\n            {paid}\n        else:\n"
                    f"            if {trust}:\n"
                    "                current_distribution_trust_deduction_amount\n"
                    "            else:\n                general_trust_deduction_amount\n"
                    "else:\n    0"
                ),
            )
        ]
        facts = {"is_estate_or_trust": True, "is_estate": False, trust: False}
        if paid == RAISED_AMOUNT:
            facts[INCREASE] = amount - 4150
        for disabled, result in ((True, amount), (False, 100)):
            case(year, facts | {DISABILITY: disabled}, **{PAID: result})
    return payload, cases, named, case


def raising(payload, named, case, quote=SUBCLAUSE, amount=5300):
    """Add the rule that raises the amount, with the increase as an input."""
    rule = copy.deepcopy(named[AWARD])
    rule.update(
        name=RAISED_AMOUNT,
        source="26 USC 642(b)(2)(C)(iii)(II)",
        versions=[dict(effective_from="2018-01-01", formula=f"{AWARD} + {INCREASE}")],
    )
    rule["metadata"]["proof"]["atoms"] = quoting((CITE, quote)) if quote else []
    payload["rules"].append(rule)
    payload["inputs"].append(
        dict(name=INCREASE, entity="TaxUnit", dtype="Money", period="Year")
    )
    case(2026, {INCREASE: amount - 4150}, **{RAISED_AMOUNT: amount})


def deferring(payload, part, reason="26 U.S.C. 6334(d)(4)(C)"):
    payload["module"]["deferred_outputs"] = [
        dict(
            output=f"us:statutes/26/642/b/2/C/{part}#{RAISED_AMOUNT}",
            reason=f"Cannot be computed until {reason} is encoded.",
        )
    ]


def ending(named):
    for name in (STATED, AWARD):
        named[name]["versions"][0]["effective_to"] = "2018-12-31"


def findings(monkeypatch, payload, cases, row=ENTRY):
    monkeypatch.setattr(made_up, "CITE", CITE)
    found = made_up.findings(monkeypatch, STATUTE, payload, cases, row)
    return {
        issue.check.removeprefix("complete-source-unit:"): str(issue)
        for issue in found
        if "gates-collapsed" not in getattr(issue, "check", None)
    }


PAIR = "tests/exception-pair-missing"
IMPRECISE = "deferral/reason-imprecise"


def test_the_flat_amount_for_2026_is_refused(monkeypatch):
    payload, cases, _named, _case = unit()
    found = findings(monkeypatch, payload, cases)
    assert set(found) == {PAIR}
    assert f"The law goes on in {CITE}/2/C/iii/II" in found[PAIR]
    assert UNANSWERED in found[PAIR]
    # As without the entry.
    assert set(findings(monkeypatch, payload, cases, None)) == {PAIR}


def test_a_quote_of_the_subclause_alone_is_no_answer(monkeypatch):
    """The paying rule quotes (II) and pays the amount of (I)."""
    payload, cases, named, _case = unit()
    named[PAID]["metadata"]["proof"]["atoms"] += quoting((CITE, SUBCLAUSE))
    assert set(findings(monkeypatch, payload, cases)) == {PAIR}
    assert set(findings(monkeypatch, payload, cases, None)) == {PAIR}


@pytest.mark.parametrize("quote", [SUBCLAUSE, "shall be increased", None])
def test_the_raised_amount_passes(monkeypatch, quote):
    payload, cases, named, case = unit(RAISED_AMOUNT, amount=5300)
    raising(payload, named, case, quote)
    assert not findings(monkeypatch, payload, cases)
    # An unread list, as for a text that goes on with other words, settles nothing.
    assert findings(monkeypatch, payload, cases, None)


def test_a_raised_amount_that_nobody_pays_is_refused(monkeypatch):
    payload, cases, named, case = unit()
    raising(payload, named, case)
    assert set(findings(monkeypatch, payload, cases)) == {PAIR}
    assert set(findings(monkeypatch, payload, cases, None)) == {PAIR}


def test_a_deferral_of_the_subclause_passes(monkeypatch):
    """The reader finds no branch (iii)(II). The entry's own words stand for it."""
    paths = [
        b.path
        for b in sc.recognize_source_structure(STATUTE, corpus_citation_path=CITE)
    ]
    assert ("2", "c", "iii") in paths
    assert ("2", "c", "iii", "ii") not in paths
    payload, cases, named, _case = unit(year=2018)
    deferring(payload, "iii/II")
    ending(named)
    assert not findings(monkeypatch, payload, cases)
    # The path is no place to defer without the entry.
    assert set(findings(monkeypatch, payload, cases, None)) == {IMPRECISE, PAIR}


@pytest.mark.parametrize(
    "part,reason",
    [
        # The whole clause, or more: subclause (I) can be encoded.
        ("iii", "26 U.S.C. 6334(d)(4)(C)"),
        ("iii/II", "26 U.S.C. 151(d)"),
        ("iii/II", "26 U.S.C. 6334(d)(4)(B)"),
    ],
)
@pytest.mark.parametrize("row", [ENTRY, None])
def test_another_deferral_is_refused(monkeypatch, part, reason, row):
    payload, cases, named, _case = unit(year=2018)
    deferring(payload, part, reason)
    ending(named)
    assert set(findings(monkeypatch, payload, cases, row)) == {IMPRECISE, PAIR}


@pytest.mark.parametrize("ends", [False, True])
def test_a_deferral_and_the_flat_amount_for_2026_are_refused(monkeypatch, ends):
    """Also if both versions end in 2018 and a case for 2026 still asserts the amount."""
    payload, cases, named, _case = unit()
    deferring(payload, "iii/II")
    if ends:
        ending(named)
    found = findings(monkeypatch, payload, cases)
    assert set(found) == {PAIR}
    assert "end both versions before 2019-01-01" in found[PAIR]
    assert set(findings(monkeypatch, payload, cases, None)) == {IMPRECISE, PAIR}


def test_an_entry_that_leaves_the_subclause_out_is_not_read(monkeypatch):
    """The clause is (iii), and its text goes on with (II) behind (I)."""
    payload, cases, named, case = unit(RAISED_AMOUNT, amount=5300)
    raising(payload, named, case)
    row = dict(ENTRY, must_also_answer=[])
    assert rr.parse(json.dumps(row))
    found = findings(monkeypatch, payload, cases, row)
    assert set(found) == {PAIR}
    assert "a law fixes the fact" not in found[PAIR]
