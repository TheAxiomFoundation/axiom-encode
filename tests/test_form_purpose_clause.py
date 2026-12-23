"""A clause that only names a form asks for no pair of cases.

"Protected B when completed" is a protection marking: "when" is about the paper.
Such a clause may hold the form's title or the foot of the page before, the
marking and "Use this form to calculate the ... credit.", all in listed words. Any
other word keeps the demand for a pair, also where the marking's "when" is the
clause's only condition word.
"""

import functools
import re
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

FIXTURES = Path(__file__).parent / "fixtures"
T2036 = (FIXTURES / "source_path_shadow" / "source.txt").read_text()
T2036_CLAUSE = T2036[: T2036.index("This form does not apply")].strip()
# Form T2209 has its marking on page 3, right below the foot of page 2.
FOOT = "T2209 E (25) Page 2 of 5\n\n"
T2209 = (FIXTURES / "worksheet_operations" / "secondary.txt").read_text()
T2209_CLAUSE = T2209[
    T2209.index(FOOT) : T2209.index("If this claim is for a year before 2025")
].strip()
CITATION = "ca/policy/cra/t1-2025/made-up-credit"
TITLE = "CRA Form T9999 2025 Federal Tax Credit\n\n"
MARKING = "Protected B when completed\n"
HEADING = TITLE + MARKING + "Federal Tax Credit\n"
PURPOSE = "Use this form to calculate the federal tax credit"
DEDUCT = "Use this form to calculate the amount you can deduct from your federal tax"
RULE_LINE = "The credit is the foreign tax you paid multiplied by 15%."
RATE_LINE = "The rate of the credit is 15%."
GATE_LINE = "You cannot claim the credit if you have to pay minimum tax."
NEVER = re.compile(r"(?!)")


def clauses(text):
    branches = sc.recognize_source_structure(text, corpus_citation_path=CITATION)
    return [
        clause.text
        for clause in sc._source_exception_branches(
            text,
            branches=branches,
            active_branches=branches,
            deferred_paths=set(),
            corpus_citation_path=CITATION,
        )
    ]


def without_the_reading(read, *arguments, **options):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sc, "_FORM_PURPOSE_CLAUSE", NEVER)
        return read(*arguments, **options)


def clauses_without_the_reading(text):
    return without_the_reading(clauses, text)


@pytest.mark.parametrize(
    ("form", "heading"),
    [(T2036, T2036_CLAUSE), (T2209, T2209_CLAUSE)],
    ids=["T2036", "T2209"],
)
def test_only_the_heading_of_a_real_form_loses_its_demand(form, heading):
    before = clauses_without_the_reading(form)
    assert before.count(heading) == 1
    assert clauses(form) == [clause for clause in before if clause != heading]
    assert len(clauses(form)) > 15


@pytest.mark.parametrize(
    "path",
    [
        "multipage_t936_source.txt",
        "detached_schedule2_source.txt",
        "child_credit/source.txt",
        "informational_referral/source.txt",
        "nb_schedule/source.txt",
        "td1_manifest_refresh/source.txt",
    ],
)
def test_every_other_real_form_with_a_marking_keeps_its_demands(path):
    form = (FIXTURES / path).read_text()
    assert "Protected B when completed" in form
    assert clauses(form) == clauses_without_the_reading(form) != []


NAMES_A_FORM = [
    T2036_CLAUSE,
    T2036_CLAUSE.replace("\n", "\r\n"),
    T2209_CLAUSE,
    HEADING + PURPOSE + ".",
    # What the words say counts, not where they stand: a later page, no title.
    "Enter the total on line 5.\nProtected A when completed\n" + PURPOSE + ".",
    "Protected C when completed\n" + PURPOSE + ".",
]


@pytest.mark.parametrize("text", NAMES_A_FORM)
def test_a_clause_that_only_names_a_form_asks_for_no_pair(text):
    assert len(clauses_without_the_reading(text)) == 1
    assert clauses(text) == []


@pytest.mark.parametrize("text", NAMES_A_FORM)
def test_the_marking_was_all_that_asked_for_a_pair(text):
    unmarked = re.sub(r"Protected [ABC] when completed\s+", "", text)
    assert unmarked != text
    assert clauses_without_the_reading(unmarked) == []


CONDITION_WORD = [
    # Printed on real forms.
    "This form does not apply to residents of Quebec.",
    "If you must pay minimum tax and you were a resident of Manitoba, you cannot "
    "claim a provincial foreign tax credit.",
    "Use this form if you had any investment income or investment expenses for 2025.",
    "Complete this schedule if you have eligible home renovation expenses.",
    "If the total of this credit is more than the amount of taxes you have to pay, "
    "you may get a refund for the difference.",
    "Fill out this form if you have income in Alberta and any of the following apply:",
    "You can claim this credit if you were resident in Canada at any time in the tax "
    "year and you had to include, on your Canadian return, income sourced from a "
    "country other than Canada for which you paid non-business or business taxes to "
    "that foreign country.",
    "If this claim is for a year before 2025, go to canada.ca/cra-forms to get a "
    "previous version of this form.",
    # Made up.
    "Complete this part only if you were married.",
    "Use this form only if your income is over $1,000.",
    "You can claim this credit if you were 65 or older.",
    "Do not use this form if you lived outside Canada.",
    PURPOSE + " if you were married.",
    PURPOSE + " unless you lived in Quebec.",
    PURPOSE + " when your income is over $1,000.",
    PURPOSE + ", except for a year before 2025.",
    PURPOSE + ", subject to the limit on line 5.",
]
NO_CONDITION_WORD = [
    "Only residents of Ontario can claim this credit.",
    "You must be a resident of Ontario to claim this credit.",
    "Residents of Quebec cannot use this form.",
    "Do not use this form to calculate the federal tax credit.",
    "Use this form only to calculate the federal tax credit.",
    PURPOSE + " for residents of Ontario.",
    PURPOSE + " that a married person can claim.",
    PURPOSE + " for each child under 18.",
    PURPOSE + " where your income is over $1,000.",
    PURPOSE + " for 2024.",
    PURPOSE + ":\n(a) you were a resident of Ontario;",
    PURPOSE + "\n(a) you were a resident of Ontario;",
    PURPOSE + ".(1) For residents of Ontario.",
    PURPOSE + ". for residents of Ontario.",
    "Use this form to calculate the tax credit for seniors.",
    "Use this form to calculate the amount over $1,000.",
    "Use this form to calculate the amount you can deduct from your spouse's tax.",
    "Use this form to calculate the amount you can deduct from the income tax payable "
    "to the province or territory you resided in for the whole tax year.",
]


@pytest.mark.parametrize("line", CONDITION_WORD)
def test_a_condition_keeps_its_demand_in_the_first_line_of_a_form(line):
    text = line + "\n" + MARKING + PURPOSE + "."
    assert clauses(text)
    assert line.rstrip(":") in " ".join(clauses(text)[0].split())


@pytest.mark.parametrize("line", CONDITION_WORD + NO_CONDITION_WORD)
def test_a_condition_keeps_its_demand_below_the_marking(line):
    for text in (HEADING + line, MARKING + line):
        assert clauses(text) == clauses_without_the_reading(text)
        assert clauses(text)


@pytest.mark.parametrize(
    "text",
    [
        TITLE.replace("Federal", "Ontario Residents") + MARKING,
        TITLE + MARKING + "Tax Credit for Seniors\n",
        TITLE + MARKING + "Foreign Residents\n",
        # Titles of real forms.
        TITLE.replace("Federal Tax Credit", "Nova Scotia Credits") + MARKING,
        MARKING + "New Brunswick Seniors' Home Renovation Tax Credit\n",
        MARKING + "Calculation of Cumulative Net Investment Loss (CNIL)\n",
        TITLE + MARKING + "Federal Tax Credit Only\n",
        HEADING.replace("when completed", "when completed and signed"),
        HEADING.replace("when completed", "when filed"),
        HEADING.replace("Protected B when completed", '"Protected B when completed"'),
        HEADING.replace("CRA Form T9999 2025", "CRA Form T9999 2025 2026"),
        HEADING.replace("Protected B", "Credit"),
        HEADING.replace("Protected B", "Protected D"),
        HEADING + "Married persons\n",
        # Words before or after the foot of the page before.
        "Only residents of Ontario\n" + FOOT + MARKING,
        FOOT.strip() + " Only for residents of Ontario\n" + MARKING,
        FOOT.replace("Page 2 of 5", "Only for residents of Ontario") + MARKING,
    ],
)
def test_another_heading_or_marking_keeps_the_demand(text):
    text += PURPOSE + "."
    assert clauses(text) == clauses_without_the_reading(text)
    assert clauses(text)


@pytest.mark.parametrize("top", [TITLE, FOOT])
@pytest.mark.parametrize("purpose", [PURPOSE, DEDUCT])
def test_only_the_year_that_the_top_names_may_follow(top, purpose):
    assert clauses(f"{top}{MARKING}{purpose} for 2025.") == []
    other_top = top.replace("2025", "2024").replace("(25)", "(24)")
    for text in (
        f"{top}{MARKING}{purpose} for 2024.",
        f"{other_top}{MARKING}{purpose} for 2025.",
        f"{MARKING}{purpose} for 2025.",
    ):
        assert clauses(text) == clauses_without_the_reading(text) != []


@pytest.mark.parametrize("text", [MARKING, HEADING, FOOT + MARKING])
def test_a_marking_with_no_stated_purpose_keeps_the_demand(text):
    assert clauses(text) == clauses_without_the_reading(text) != []


def module_findings(source, wanted, *, gate=False, pair=False, rate_only=False):
    """One kind of finding for a made-up module.

    The module multiplies the tax by the rate. With `gate` it gives no credit under
    minimum tax, and with `pair` two cases differ in that fact alone. With
    `rate_only` it holds nothing but the rate.
    """

    def atom(path, kind, excerpt):
        return {
            "path": path,
            "kind": kind,
            "source": {"corpus_citation_path": CITATION, "excerpt": excerpt},
        }

    def rule(name, kind, dtype, formula, proof, excerpt):
        return {
            "name": name,
            "kind": kind,
            "dtype": dtype,
            "source": CITATION,
            "versions": [{"effective_from": "2025-01-01", "formula": formula}],
            "metadata": {
                "proof": {"atoms": [atom("versions[0].formula", proof, excerpt)]}
            },
        }

    fact = "minimum_tax_is_payable"
    formula = "foreign_tax_paid * credit_rate"
    credit = rule(
        "federal_tax_credit",
        "derived",
        "Money",
        f"if {fact}: 0 else: {formula}" if gate else formula,
        "formula",
        RULE_LINE,
    )
    rate = rule("credit_rate", "parameter", "Rate", 0.15, "parameter", "15%")
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            {"name": "foreign_tax_paid", "dtype": "Money"},
            {"name": fact, "dtype": "Boolean"},
        ],
        "rules": [rate] if rate_only else [rate, credit],
    }
    cases = [(1000, False, 150), (0, False, 0)] + [(1000, True, 0)] * pair
    profile = vp._numeric_profile_for_citation_path(CITATION)
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        source,
        corpus_citation_path=CITATION,
        test_cases=[]
        if rate_only
        else [
            {
                "period": "2025",
                "input": {"foreign_tax_paid": paid, fact: minimum_tax},
                "output": {"federal_tax_credit": amount},
            }
            for paid, minimum_tax, amount in cases
        ],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            vp.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [str(issue) for issue in analysis.issues if wanted in str(issue)]


pair_findings = functools.partial(
    module_findings, wanted="require paired positive/blocking cases"
)
output_findings = functools.partial(
    module_findings, wanted="Source-stated control", rate_only=True
)


def test_a_module_for_a_form_with_no_condition_needs_no_pair():
    assert pair_findings(f"{HEADING}{PURPOSE}.\n{RULE_LINE}\n") == []


def test_the_heading_no_longer_takes_the_pair_of_a_real_condition():
    """The replay module of form T2036 has this for "unless you have to pay
    minimum tax": "payable" in the heading matched the fact of its only pair."""

    source = f"{T2036_CLAUSE}\n{RULE_LINE}\n{GATE_LINE}\n"
    before = without_the_reading(pair_findings, source, gate=True, pair=True)
    assert len(before) == 1
    assert GATE_LINE in before[0]
    assert "Protected B when completed" not in before[0]
    assert pair_findings(source, gate=True, pair=True) == []
    # The condition itself still needs its gate and its pair.
    for gate in (False, True):
        found = pair_findings(source, gate=gate)
        assert len(found) == 1
        assert GATE_LINE in found[0]


def test_a_form_that_only_states_a_rate_needs_no_output():
    source = f"{HEADING}{PURPOSE}.\n{RATE_LINE}\n"
    assert len(without_the_reading(output_findings, source)) == 1
    assert output_findings(source) == []


@pytest.mark.parametrize("line", CONDITION_WORD + NO_CONDITION_WORD)
def test_a_condition_below_the_marking_still_needs_an_output(line):
    assert len(output_findings(f"{HEADING}{line}\n{RATE_LINE}\n")) == 1


@pytest.mark.parametrize("line", CONDITION_WORD + NO_CONDITION_WORD)
def test_a_module_that_leaves_out_the_condition_is_still_refused(line):
    findings = pair_findings(f"{HEADING}{line}\n{RULE_LINE}\n")
    assert len(findings) == 1
    assert "Protected B when completed" in findings[0]


@pytest.mark.parametrize("line", CONDITION_WORD)
def test_a_module_that_leaves_out_a_later_condition_is_still_refused(line):
    findings = pair_findings(f"{HEADING}{PURPOSE}.\n{line}\n{RULE_LINE}\n")
    assert len(findings) == 1
    assert "Protected B when completed" not in findings[0]
