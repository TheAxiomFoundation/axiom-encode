"""Digits of a compared text are no number of the rule when the source prints the text."""

import pytest
import yaml

from axiom_encode.harness.quoted_source_words import without_quoted_source_words
from axiom_encode.harness.validator_pipeline import (
    find_ungrounded_numeric_issues_scoped,
)

SOURCE = (
    "Acceptable verifications:\n"
    "• MDHHS-3688, Shelter Verification.\n"
    "• Form DS-1350 or a\nForm 470-2844(S).\n"
    "• A letter under Section 1619, see page 3690.\n"
)


def findings(*formulas, source=SOURCE):
    versions = [
        {"effective_from": f"20{20 + n}-01-01", "formula": formula}
        for n, formula in enumerate(formulas)
    ]
    module = {
        "format": "rulespec/v1",
        "rules": [
            {"name": "shelter_is_verified", "kind": "derived", "versions": versions}
        ],
    }

    return find_ungrounded_numeric_issues_scoped(
        yaml.safe_dump(module),
        module_source_text=source,
        module_citation_path="us-mi/manual/made-up/page-1",
    )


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
        # The source prints another text.
        'verification == "MDHHS-3689"',
        'verification == "DHS-3688"' + ' or verification == "FORM-3688"',
        'verification == "mdhhs-3688"',
        'verification == "MDHHS 3688"',
        'verification == "MDHHS-36"',
        'verification == "HS-3688"',
        'verification == "Form 470-28"',
        'verification == "Form 3688"',
        # The text is not compared.
        '"MDHHS-3688"',
        'name_of("MDHHS-3688") and kind == "lease"',
        'kind == "lease" and name_of("MDHHS-3688")',
        'income >= "MDHHS-3688"',
        # The same number stands at another place too.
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
