"""A clause that only names a form asks for no pair of cases.

"Protected B when completed" is a protection marking: "when" is about the paper.
Such a clause may hold the form's title, the marking and "Use this form to
calculate the ... credit.", all in listed words. Any other word keeps the demand
for a pair, also where the marking's "when" is the clause's only condition word.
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
CITATION = "ca/policy/cra/t1-2025/made-up-credit"
TITLE = "CRA Form T9999 2025 Federal Tax Credit\n\n"
MARKING = "Protected B when completed\n"
HEADING = TITLE + MARKING + "Federal Tax Credit\n"
PURPOSE = "Use this form to calculate the federal tax credit"
RULE_LINE = "The credit is the foreign tax you paid multiplied by 15%."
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


def clauses_without_the_reading(text):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sc, "_FORM_PURPOSE_CLAUSE", NEVER)
        return clauses(text)


def test_only_the_heading_of_the_real_form_loses_its_demand():
    before = clauses_without_the_reading(T2036)
    assert before[0] == T2036_CLAUSE
    assert clauses(T2036) == before[1:]
    assert clauses(T2036)[0] == "This form does not apply to residents of Quebec."


@pytest.mark.parametrize(
    "text",
    [
        T2036_CLAUSE,
        T2036_CLAUSE.replace("\n", "\r\n"),
        # The top of form T2209.
        "CRA Form T2209 2025 Federal Foreign Tax Credits\n\nProtected B when completed\n"
        "Federal Foreign Tax Credits\nUse this form to calculate the amount you can "
        "deduct from your federal tax for 2025.",
        HEADING + PURPOSE + ".",
        # What the words say counts, not where they stand: a later page, no title.
        "Enter the total on line 5.\nProtected A when completed\n" + PURPOSE + ".",
        "Protected C when completed\n" + PURPOSE + ".",
    ],
)
def test_a_clause_that_only_names_a_form_asks_for_no_pair(text):
    assert len(clauses_without_the_reading(text)) == 1
    assert clauses(text) == []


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
        TITLE + MARKING + "Federal Tax Credit Only\n",
        HEADING.replace("when completed", "when completed and signed"),
        HEADING.replace("when completed", "when filed"),
        HEADING.replace("Protected B when completed", '"Protected B when completed"'),
        HEADING.replace("CRA Form T9999 2025", "CRA Form T9999 2025 2026"),
        HEADING.replace("Protected B", "Credit"),
        HEADING + "Married persons\n",
    ],
)
def test_another_heading_or_marking_keeps_the_demand(text):
    text += PURPOSE + "."
    assert clauses(text) == clauses_without_the_reading(text)
    assert clauses(text)


@pytest.mark.parametrize("text", [MARKING, HEADING])
def test_a_marking_with_no_stated_purpose_keeps_the_demand(text):
    assert clauses(text) == clauses_without_the_reading(text) != []


def pair_findings(source):
    """Findings that ask for a pair, for a module with no gate at all."""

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

    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [{"name": "foreign_tax_paid", "dtype": "Money"}],
        "rules": [
            rule("credit_rate", "parameter", "Rate", 0.15, "parameter", "15%"),
            rule(
                "federal_tax_credit",
                "derived",
                "Money",
                "foreign_tax_paid * credit_rate",
                "formula",
                RULE_LINE,
            ),
        ],
    }
    profile = vp._numeric_profile_for_citation_path(CITATION)
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        source,
        corpus_citation_path=CITATION,
        test_cases=[
            {
                "period": "2025",
                "input": {"foreign_tax_paid": paid},
                "output": {"federal_tax_credit": credit},
            }
            for paid, credit in ((1000, 150), (0, 0))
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
    return [
        str(issue)
        for issue in analysis.issues
        if "require paired positive/blocking cases" in str(issue)
    ]


def test_a_module_for_a_form_with_no_condition_needs_no_pair():
    assert pair_findings(f"{HEADING}{PURPOSE}.\n{RULE_LINE}\n") == []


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
