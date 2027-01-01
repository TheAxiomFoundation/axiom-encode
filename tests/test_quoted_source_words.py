"""Digits of a compared text are no number of the rule when the source prints the text."""

import pytest
import yaml

from axiom_encode.harness.quoted_source_words import without_quoted_source_words
from axiom_encode.harness.validator_pipeline import (
    evaluate_numeric_grounding_values,
    find_ungrounded_numeric_issues,
    find_ungrounded_numeric_issues_scoped,
)

SOURCE = (
    "Acceptable verifications:\n"
    "• MDHHS-3688, Shelter Verification.\n"
    "• Form DS-1350 or a\nForm 470-2844(S).\n"
    "• A letter under Section 1619, see page 3690.\n"
    "• Section 1620.5, 5.1621 or Section 9, DS-1351-X, MDHHS-3691, under $12,500,\n"
    "  AFS-545A, ZZ-DS-1352, arrival Jul 18.\n"
    "• DFA-5 for a household of 15 or 52 persons.\n"
)


def findings(*formulas, source=SOURCE, atoms=(), other_texts=None):
    """The findings of both readers: an encode run and a check of a stored module."""

    versions = [
        {"effective_from": f"20{20 + n}-01-01", "formula": formula}
        for n, formula in enumerate(formulas)
    ]
    rule = {"name": "shelter_is_verified", "kind": "derived", "versions": versions}
    rule["metadata"] = {"proof": {"atoms": list(atoms)}}
    module = yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]})
    run = find_ungrounded_numeric_issues(
        module, source, source_citation_path="us-mi/manual/made-up/page-1"
    )
    stored = find_ungrounded_numeric_issues_scoped(
        module,
        module_source_text=source,
        module_citation_path="us-mi/manual/made-up/page-1",
        proof_source_texts=other_texts,
    )
    assert sorted(set(run)) == sorted(stored)
    return stored


@pytest.mark.parametrize(
    "formula",
    [
        'verification == "MDHHS-3688"',
        "verification == 'MDHHS-3688'",
        'verification != "MDHHS-3688"',
        '"MDHHS-3688" == verification',
        'verification =="MDHHS-3688"',
        'verification == "DS-1350"',
        'verification == "Form 470-2844(S)"',
        'verification == "a Form 470-2844(S)"',
        'verification == "Section 1619"',
        'verification == "DFA-5" and members != 15 and members != 52',
        'verification == "DFA-5" and dfa5_form_is_given',
        'lease_given or verification == "MDHHS-3688" or verification == "DS-1350"',
        'match kind:\n  "a" => verification == "MDHHS-3688"\n  "b" => false',
    ],
)
def test_the_source_prints_the_compared_text(formula):
    assert not findings(formula)


@pytest.mark.parametrize(
    "formula",
    [
        # A number, also in quotes, is a value.
        "form_number == 3688",
        'form_number == "3688"',
        'form_number == "3,688"',
        'section == "1619"',
        # The source prints another text.
        'verification == "MDHHS-3689"',
        'verification == "DHS-3688"' + ' or verification == "FORM-3688"',
        'verification == "mdhhs-3688"',
        'verification == "MDHHS 3688"',
        'verification == "MDHHS-36"',
        'verification == "HS-3688"',
        'verification == "Form 470-28"',
        'verification == "Form 3688"',
        # The source prints it only as a part of a longer number or name.
        'verification == "Section 1620"',
        'verification == "1621 or Section"',
        'verification == "DS-1351"',
        'verification == "HS-3691"',
        'verification == "DS-1352"',
        'verification == "under $12"',
        'verification == "FS-545"',
        # A day of a month and a text over two lines.
        'arrival == "Jul 18"',
        'verification == "Form\n470-2844(S)"',
        # The text is not compared.
        '"MDHHS-3688"',
        'name_of("MDHHS-3688") and kind == "lease"',
        'kind == "lease" and name_of("MDHHS-3688")',
        'income >= "MDHHS-3688"',
        # The same digits stand at another place too.
        'verification == "MDHHS-3688" and income <= rent/3688',
        'verification == "MDHHS-3688" and income <= 3_688',
        'verification == "MDHHS-3688" and income <= 3,688.0',
        'verification == "MDHHS-3688" and income <= 03688',
        'verification == "MDHHS-3688" and income <= 3688',
        'verification == "MDHHS-3688" and form_number == "3688"',
        'verification == "MDHHS-3688" or verification == "FORM-3688"',
    ],
)
def test_other_digits_still_need_a_printed_value(formula):
    assert findings(formula)


def test_each_formula_is_read_alone():
    assert not findings("lease_given", 'verification == "MDHHS-3688"')
    (issue,) = findings('verification == "MDHHS-3688"', "income <= 3688")
    assert "3688" in issue
    assert findings('verification == "MDHHS-3688"', 3688)


def test_the_page_must_print_the_text():
    assert findings('verification == "MDHHS-3688"', source="No form is named.")


def test_only_the_compared_text_is_blanked():
    formula = 'a == "MDHHS-3688" and b == "FORM-3688" and c <= 3688'
    assert without_quoted_source_words(formula, SOURCE) == (
        'a == "" and b == "FORM-3688" and c <= 3688'
    )
    assert without_quoted_source_words('a == ""', SOURCE) == 'a == ""'


@pytest.mark.parametrize(
    ("formula", "number"),
    [
        ("min(40,20/y)", "40"),
        ("min(40,20_000)", "40"),
        ("min(75,1_250)", "75"),
        ('if a == "lease": min(450,12/x) else: 0', "450"),
        ("tiers(450,900,1_350)", "450900"),
        ('if a == "DFA-450900": tiers(450,900,1_350) else: 0', "450900"),
        ('a == "MDHHS-3688" and i <= max(3688,500/x)', "3688"),
        ('a == "MDHHS-3688" and i <= max(x/3688,500)', "3688"),
        ('a == "MDHHS-3688" and i <= x/3,688', "3688"),
    ],
)
def test_a_comma_between_two_numbers_hides_none(formula, number):
    source = SOURCE + "• lease, DFA-450900.\n"
    assert any(
        f"literal: {number} " in issue for issue in findings(formula, source=source)
    )


@pytest.mark.parametrize(
    "printed",
    [
        *(
            f"MDHHS-3688{mark}A"
            for mark in "-/\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
        ),
        *(
            f"ZZ{mark}MDHHS-3688"
            for mark in "-/\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
        ),
        "xMDHHS-3688",
        "MDHHS-3688x",
        "MDHHS-3688.5",
        "MDHHS-3688,500",
        ".MDHHS-3688",
        ",MDHHS-3688",
    ],
)
def test_a_part_of_a_longer_name_is_not_printed(printed):
    formula = 'verification == "MDHHS-3688"'
    assert without_quoted_source_words(formula, f"Send {printed} now.") == formula
    both = f"Send {printed} or (MDHHS-3688)."
    assert without_quoted_source_words(formula, both) == 'verification == ""'


def test_a_number_without_its_point_is_not_printed():
    formula = 'share == "5 percent of income"'
    assert findings(formula, source="They pay .5 percent of income.")
    assert findings(formula, source="They pay $.05 percent of income.")


@pytest.mark.parametrize(
    "month", "Jan Feb March April May June July Aug. Sept. October NOV december".split()
)
def test_a_day_of_a_month_is_a_number(month):
    source = f"See {month} 18 and Form 18 A."
    assert findings(f'arrival == "{month} 18"', source=source)
    assert not findings('form == "Form 18 A"', source=source)


def test_a_proof_text_does_not_print_it_for_the_module():
    other = "us-mi/manual/made-up/page-2"
    text = "Acceptable verifications: MDHHS-3699."
    atom = {
        "path": "versions[0].formula",
        "kind": "condition",
        "source": {"corpus_citation_path": other, "excerpt": text},
    }
    assert findings(
        'verification == "MDHHS-3699"', atoms=[atom], other_texts={other: text}
    )


def test_only_the_authoritative_text_prints_it():
    """``source_text`` may also hold excerpts of proofs."""

    formula = 'verification == "MDHHS-3699"'
    version = {"effective_from": "2020-01-01", "formula": formula}
    module = yaml.safe_dump(
        {"format": "rulespec/v1", "rules": [{"name": "r", "versions": [version]}]}
    )
    both = SOURCE + "MDHHS-3699."
    for authoritative, grounded in ((None, True), (both, True), (SOURCE, False)):
        ((_line, raw, _value, decision),) = evaluate_numeric_grounding_values(
            module, both, authoritative_source_text=authoritative
        )
        assert (raw, decision) == ("3699", grounded)
