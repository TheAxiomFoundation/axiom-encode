"""The former amount in "increased from $744 to $769" (#3182).

The sentences are short pieces of public State letters; the changed ones are made up.
"""

import pytest

from axiom_encode.harness.amount_changes import former_amount_spans
from tests.test_restated_amounts import (
    CHANGE,
    DATED,
    _analysis,
    _missing,
    _parameter,
    _reader,
    entry,
    module,
    pointer,
    write_rules,
)

INFANT = "for households with an infant"


@pytest.mark.parametrize(
    ("text", "former"),
    [
        ("The minimum allotment amount increased from $24 to $25.", ["$24"]),
        ("The SUA amount increased from $663 to $686 (Attachment I). A", ["$663"]),
        (CHANGE, ["$744"]),
        (
            "The deduction for households without a disabled member increased from "
            "$744 to $769. (Attachment I)",
            ["$744"],
        ),
        ("The deduction will increase from $744.00 to $769.00.\n\nThe", ["$744.00"]),
        (
            "The deduction has decreased from $1,769.50 to $1,744 a month.",
            ["$1,769.50"],
        ),
        ("The fee rose from $4 to $5\n- The next line", ["$4"]),
        ("The fee changed from $4 to $5. It was adjusted from $5 to $6.", ["$4", "$5"]),
        # The other order.
        ("The deduction increased to $769 from $744.", ["$744"]),
        # Two changes in one sentence or list: each verb stands for its own.
        (
            "The SUA increased from $663 to $686 and the LUA increased from $170 to $176.",
            ["$663", "$170"],
        ),
        (
            "The SUA increased from $663 to $686, and the LUA from $170 to $176.",
            [],
        ),
        (
            "The shelter deduction increased from $744 to $769;\n\n- the homeless "
            "deduction has increased from $199 to $206 and\n\n- the other",
            ["$744", "$199"],
        ),
        # No verb of change directly before the amounts: a range or a comparison.
        ("The benefit is from $24 to $30 a day.", []),
        ("from $24 to $30 a day", []),
        ("The rent ranges from $24 to $30, and the deduction increased.", []),
        ("The grant increased by amounts from $24 to $30.", []),
        ("An increase from $849.40 to $850.00 is not an increase.", []),
        # The former amount is still in force for somebody, or until a day.
        (f"The allowance increased from $24 to $30 {INFANT}.", []),
        (f"The allowance increased from $24 to $30\n{INFANT}.", []),
        ("The allowance increased from $24 to $30 (households with an infant).", []),
        ("The allowance increased from $24 to $30 and only for infants.", []),
        ("The allowance increased from $24 to $30 and, for infants, to $40.", []),
        (
            "The allowance increased from $24 to $30 and only for infants, and the "
            "fee increased from $4 to $5.",
            ["$4"],
        ),
        ("Report it when the\nSUA increased from $663 to $686.", []),
        ("Report it if the rent under No. B-5 increased from $24 to $30.", []),
        ("Report it if the rent under Sec. B increased from $24 to $30.", []),
        ("Report it if the rent under part. 5 increased from $24 to $30.", []),
        ("Report it if the U.S. Benefit increased from $24 to $30.", []),
        ("The allowance increased from $24 to $30\n12 months after the birth.", []),
        (
            "The SUA increased from $5 to $6\nThe LUA increased from $3 to $4",
            ["$5", "$3"],
        ),
        ("The allowance increased from $24 to $30 on October 1, 2027.", []),
        ("The allowance increased from $24 to $30 when a child is born.", []),
        ("In the case of a joint return, the limit increased from $5 to $10.", []),
        ("For a couple the limit increased from $5 to $10.", []),
        ("Except for students, the limit increased from $5 to $10.", []),
        ("Effective October 1, 2027, the limit increased from $5 to $10.", []),
        ("The limit is increased from $5 to $10.", []),
        ("The limit may have increased from $5 to $10.", []),
        ("If the rent changed from $500 to $700, report it.", []),
        ("If the rent changed from $5 to $7 and the wage changed from $8 to $9.", []),
        # No whole amount.
        ("The budget increased from $24 to $30 million.", []),
        ("The grant increased from $24 to $30K.", []),
        # Forms that aren't read.
        ("The LUA of $170 will increase to $176.00.", []),
        ("The deduction was raised from $744 to $769.", []),
    ],
)
def test_only_a_plain_change_has_a_former_amount(text, former):
    found = former_amount_spans(text, (), lambda place: True)
    assert [text[start:end] for start, end in found] == former
    assert former_amount_spans(text, ()) == ()
    # A confirmed place covers only the amount that stands there.
    assert former_amount_spans(text, ((0, 1),)) == ()


def _asked(text, *rules, read_rule=None):
    return _missing(_analysis(module(*rules), text, read_rule))


UTILITIES = (
    "The SUA increased from $663 to $686 and the LUA increased from $170 to $176."
)


@pytest.mark.parametrize(
    ("text", "amounts", "asked"),
    [
        (CHANGE, [769], set()),
        # The new amount has no rule, or a wrong one.
        (CHANGE, [25], {744.0, 769.0}),
        (CHANGE, [770], {744.0, 769.0}),
        # The former amount is no witness for the new one.
        (CHANGE, [744], {769.0}),
        # An equal number at another place keeps its demand.
        (f"{CHANGE} A county keeps $744 of it.", [769], {744.0}),
        # The new amount is covered only at another place.
        ("The fee increased from $4 to $7. It is $8.", [8], {4.0, 7.0}),
        ("The fee increased to $769 from $744.", [769], set()),
        ("The shelter deduction: from $744 to $769.", [769], {744.0}),
        ("The benefit is from $24 to $30 a day.", [30], {24.0}),
        (f"The allowance increased from $24 to $30 {INFANT}.", [30], {24.0}),
        (UTILITIES, [686], {170.0, 176.0}),
        (UTILITIES, [686, 176], set()),
    ],
)
def test_numeric_recall_asks_for_the_former_amount_unless_the_new_one_has_a_rule(
    text, amounts, asked
):
    rules = [_parameter(f"own_{index}", item) for index, item in enumerate(amounts)]
    assert _asked(text, *rules) == asked


@pytest.fixture(scope="module")
def reader(tmp_path_factory):
    return _reader(write_rules(tmp_path_factory.mktemp("changes") / "rulespec-us"))


def test_a_confirmed_record_covers_the_new_amount(reader):
    text = DATED + CHANGE
    record = pointer("maximum_shelter_deduction", entry(CHANGE, ["other", "this"]))
    assert _asked(text, record) >= {744.0, 769.0}
    assert not _asked(text, record, read_rule=reader) & {744.0, 769.0}
    analysis = _analysis(module(record), text, reader)
    owned = [text[start:end] for start, end in analysis.restated_amount_spans]
    assert owned == ["$769", "$744"]


def test_a_refused_record_covers_neither_amount(reader):
    changed = CHANGE.replace("$769", "$780")
    record = pointer("maximum_shelter_deduction", entry(changed, ["other", "this"]))
    analysis = _analysis(module(record), DATED + changed, reader)
    assert {744.0, 780.0} <= _missing(analysis)
    assert analysis.restated_amount_spans == ()


def test_the_new_amount_is_confirmed_in_either_order(reader):
    text = "The maximum shelter deduction increased to $769 from $744."
    record = pointer("maximum_shelter_deduction", entry(text, ["this", "other"]))
    assert not _asked(DATED + text, record, read_rule=reader) & {744.0, 769.0}
    swapped = pointer("maximum_shelter_deduction", entry(text, ["other", "this"]))
    analysis = _analysis(module(swapped), DATED + text, reader)
    assert any("a former amount isn't compared" in issue for issue in analysis.issues)
    assert {744.0, 769.0} <= _missing(analysis)
