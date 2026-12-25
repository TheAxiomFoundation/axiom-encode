"""A record of the engine doesn't count for a rule that surely does something else.

Every line and module here is made up, and every amount is worked out by hand.
``reported`` is an imported amount: only the engine's record gives its value.
"""

import subprocess

import pytest
import yaml

from axiom_encode.harness import same_case_execution as execution
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.printed_operations import contradicts_the_print
from tests.real_engine import binding_receipt
from tests.test_cli import _bind_test_corpus_release

LAW = "ca/policy/test/consumer"
HERE, THERE = "ca:policies/test/consumer", "ca:policies/test/provider"
CAD = {"name": "CAD", "kind": "currency", "minor_units": 2}
AMOUNT = {"entity": "Person", "period": "Year", "dtype": "Money", "unit": "CAD"}
LINE_2 = "Line 2: enter reported."
SUM, OUT = "Line 2 plus local_amount.", "line_2 + local_amount"
ONE_MORE = "Line 2: reported plus 1."
TAKEN = "Line 2 minus local_amount."

# The words of line 3, a formula, and its result for line 2 = 20 and local_amount = 7.
# "yes": the formula is right. "no": it surely does something else. "open": the words or
# the formula can't be compared for certain, so the record counts as on main.
TABLE = """
Line 2 plus local_amount. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount. | line_2 + local_amount + 1 | 28 | no
Line 2 plus local_amount. | line_2 + local_amount + local_amount | 34 | no
Line 2 plus local_amount. | line_2 + reported | 40 | no
Line 2 plus local_amount. | line_2 + local_amount + line_2 - local_amount | 40 | no
Line 2 plus local_amount. | (line_2 + local_amount) * 2 | 54 | no
Line 2 plus local_amount. | max(0, line_2 + local_amount) | 27 | no
Line 2 plus local_amount. | if local_amount: line_2 + local_amount else: 0 | 27 | no
Line 2 plus local_amount. | line_2 + 2 | 22 | no
Add: reported + local_amount. | reported + local_amount | 27 | yes
Line 2 minus local_amount (if negative, enter "0"). | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount (if negative, enter "0"). | line_2 - local_amount | 13 | no
Line 2 minus local_amount (if negative, enter "0"). | max(1, line_2 - local_amount) | 13 | no
local_amount minus line 2 (if negative, enter "0"). | min(0, local_amount - line_2) | -13 | no
Line 2 minus local_amount (if negative, show in brackets). | line_2 - local_amount | 13 | yes
Line 2 minus local_amount (if negative, enter "0"). | max(0, line_2 - local_amount - 1) | 12 | no
5 percent of line 2. | line_2 * 0.05 | 1 | yes
5 percent of line 2. | line_2 + 0.05 | 20.05 | no
5 percent of line 2. | line_2 * 0.05 * 2 | 2 | no
5 percent of line 2. | line_2 * 0.05 + local_amount | 8 | no
Line 2 divided by 4. | line_2 / 4 | 5 | yes
Line 2 divided by 4. | line_2 / 4 / 4 | 1.25 | no
The lesser of line 2 and local_amount. | min(line_2, local_amount) | 7 | yes
The lesser of line 2 and local_amount. | max(line_2, local_amount) | 20 | no
The lesser of line 2 and local_amount. | line_2 | 20 | no
The greater of line 2 and local_amount. | max(line_2, local_amount) | 20 | yes
Add line 2 and local_amount. | line_2 + local_amount | 27 | yes
The sum of line 2 and local_amount. | line_2 + local_amount | 27 | yes
Add line 2, a levy and local_amount. | line_2 + local_amount | 27 | open
Add line 2 and a levy and local_amount. | line_2 + local_amount | 27 | open
Add lines 2 to 5. | line_2 + local_amount | 27 | open
Subtract local_amount from line 2. | line_2 - local_amount | 13 | yes
If the result is negative, enter 0: line 2 − local_amount. | max(0, line_2 - local_amount) | 13 | yes
The difference between line 2 and local_amount. | line_2 - local_amount | 13 | yes
Multiply line 2 by local_amount. | line_2 * local_amount | 140 | yes
Line 2 × local_amount ÷ 4. | line_2 * local_amount / 4 | 35 | yes
Line 2 plus a levy for each month. | line_2 + local_amount | 27 | open
Reducing line 2 plus local_amount. | line_2 + local_amount | 27 | open
Line 2 plus local_amount, but not more. | line_2 + local_amount | 27 | no
If you ask, line 2 plus local_amount. | line_2 + local_amount | 27 | no
Line 2. | line_2 | 20 | yes
Line 2 plus 40 percent of line 2. | line_2 + line_2 * 0.4 | 28 | yes
Line 2 minus 40 percent of line 2. | line_2 - line_2 * 0.4 | 12 | yes
Line 2 plus 40 percent of line 2. | line_2 + line_2 * 0.4 + line_2 | 48 | no
Line 2 plus 40 percent of local_amount. | line_2 + line_2 * 0.4 | 28 | no
Line 2 plus line 20. | line_2 + line_2 | 40 | no
Line 2 plus reported. | line_2 + reported | 40 | yes
Line 2 plus reported. | line_2 + line_2 | 40 | no
Line 2 plus local_amount. Do not include a refund. | line_2 + local_amount | 27 | yes
Do not include a refund. Line 2 plus local_amount. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount. Do not enter more than 1,000. | line_2 + local_amount | 27 | no
Line 2 plus local_amount. Do not enter more than 1,000. | min(1000, line_2 + local_amount) | 27 | yes
Line 2 plus local_amount. Do not go above the maximum. | line_2 + local_amount | 27 | no
Line 2 plus local_amount. The result is not over 1,000. | line_2 + local_amount | 27 | no
Line 2 plus local_amount, not the levy. | line_2 + local_amount | 27 | yes
Line 2 minus local_amount (if negative, enter "0"). | max(line_2 - local_amount, 0) | 13 | yes
Line 2 minus local_amount (if negative, enter "0"). | max(line_2 - local_amount, 1) | 13 | no
Line 2 minus local_amount (if negative, enter "0"). | min(line_2 - local_amount, 0) | 0 | no
One-half of line 2. | line_2 * 0.5 | 10 | yes
One-half of line 2. | line_2 * 0.4 | 8 | no
Line 2 times a half. | line_2 * 0.5 | 10 | yes
The product of line 2 and local_amount. | line_2 * local_amount | 140 | yes
The product of line 2, a levy and local_amount. | line_2 * local_amount | 140 | open
Line 2 minus local_amount, but not less than zero. | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount, but not less than zero. | line_2 - local_amount | 13 | no
Line 2 minus local_amount. | local_amount - line_2 | -13 | no
Line 2 – local_amount. | local_amount - line_2 | -13 | no
Subtract local_amount from line 2. | local_amount - line_2 | -13 | no
local_amount divided by line 2. | local_amount / line_2 | 0.35 | yes
Line 2 divided by local_amount. | local_amount / line_2 | 0.35 | no
The greater of line 2 minus local_amount and local_amount minus line 2. | max(line_2 - local_amount, local_amount - line_2) | 13 | yes
Line 2 ÷ local_amount. | local_amount / line_2 | 0.35 | no
Divide line 2 by local_amount. | local_amount / line_2 | 0.35 | no
Line 2 plus local_amount. | line_2 + local_amount * 5 / 5 | 27 | no
Line 2 plus 40 percent of line 2. | line_2 * (1 + 0.4) | 28 | yes
5% of line 2 plus 5% of local_amount. | (line_2 + local_amount) * 0.05 | 1.35 | yes
Line 2 minus 40 percent of that amount. | line_2 - line_2 * 0.4 | 12 | yes
The greater of 0 and line 2 minus local_amount. | max(0, line_2 - local_amount) | 13 | yes
The lesser of line 2 and local_amount. | if line_2 < local_amount: line_2 else: local_amount | 7 | yes
If line 2 is more than local_amount, line 2 minus local_amount. | if line_2 > local_amount: line_2 - local_amount else: 0 | 13 | yes
Do not include a refund. Subtract local_amount from line 2. | line_2 - local_amount | 13 | yes
Do not include a refund. Subtract local_amount from line 2. | local_amount - line_2 | -13 | no
Do not include a refund. Multiply line 2 by local_amount. | line_2 * local_amount | 140 | yes
Line 2 plus local_amount. Do not subtract line 5. | line_2 + local_amount | 27 | yes
Do not add the levy. Line 2 plus local_amount. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount. No more information is needed. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount. Do not attach Form 1040. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount, but not more than 1,000. | min(1000, line_2 + local_amount) | 27 | yes
Line 2 plus local_amount, but not more than 1,000. | line_2 + local_amount | 27 | no
Line 2 minus local_amount. Do not enter a negative amount. | line_2 - local_amount | 13 | no
Line 2 minus local_amount. If zero or less, enter 0. | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount. If zero or less, enter 0. | line_2 - local_amount | 13 | no
Line 2 plus local_amount, up to 1,000. | min(line_2 + local_amount, 1000) | 27 | yes
Line 2 plus local_amount, rounded. | line_2 + local_amount | 27 | no
Line 2 plus local_amount only. | line_2 + local_amount | 27 | yes
Only line 2 plus local_amount. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount only if you ask. | line_2 + local_amount | 27 | no
Line 2 plus local_amount only when you ask. | line_2 + local_amount | 27 | no
Line 2 plus local_amount, only for residents. | line_2 + local_amount | 27 | no
Line 2 plus local_amount, only in the case of residents. | line_2 + local_amount | 27 | no
Line 2 plus local_amount, provided that you ask. | line_2 + local_amount | 27 | no
Line 2 plus the local_amount provided by the employer. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount, if any. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount, even if you are resident. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount. If you have more than one job, use another sheet. | line_2 + local_amount | 27 | yes
When you complete line 3, add line 2 and local_amount. | line_2 + local_amount | 27 | yes
Line 2 minus the local_amount. | line_2 - local_amount | 13 | yes
Line 2 minus the local_amount. | local_amount - line_2 | -13 | no
(Line 2) minus (your local_amount). | local_amount - line_2 | -13 | no
Subtract the local_amount from a line 2. | local_amount - line_2 | -13 | no
Line 2 divided by the local_amount. | local_amount / line_2 | 0.35 | no
Line 2 divided by (local_amount). | local_amount / line_2 | 0.35 | no
Divide the line 2 by your local_amount. | local_amount / line_2 | 0.35 | no
The greater of line 2 minus local_amount and local_amount minus line 2. | max(local_amount - line_2, local_amount - line_2) | -13 | no
The greater of line 2 minus local_amount and local_amount minus line 2. | max(line_2 - local_amount, line_2 - local_amount) | 13 | no
The greater of line 2 minus local_amount and local_amount minus line 2. | max(line_2 - local_amount, 0) | 13 | no
Line 2 and local_amount. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount and 5. | line_2 + local_amount + 5 | 32 | yes
The sum of line 2 and local_amount. | line_2 + local_amount + 1 | 28 | no
Line 2 times local_amount. | line_2 * local_amount | 140 | yes
Twice line 2. | line_2 + line_2 | 40 | yes
Line 2 less local_amount. | line_2 - local_amount | 13 | yes
Five percent of line 2. | line_2 * 0.05 | 1 | yes
Line 2 at 40 percent. | line_2 * 0.4 | 8 | yes
The annual amount of line 2. | line_2 * 12 | 240 | yes
Line 2 plus and/or local_amount. | line_2 + local_amount | 27 | yes
"""


def _rule(name, formula, words, citation=LAW, dtype="Money", version=0):
    source = {"corpus_citation_path": citation, "excerpt": words}
    path = f"versions[{version}].formula"
    atom = {"path": path, "kind": "formula", "source": source}
    return {
        **{"name": name, "kind": "derived", **AMOUNT, "dtype": dtype, "source": words},
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{"effective_from": "2031-01-01", "formula": formula}],
    }


def _shown(
    monkeypatch,
    line,
    out,
    result,
    *more,
    first=LINE_2,
    value=20,
    law=(),
    declined=None,
    entity="Person",
    **facts,
):
    """Whether the record of one case shows ``line`` for the rule ``out``.

    ``more`` are the rules that it reads, by default line 2, which has ``value``. The
    household gives local_amount 7, and ``reported`` is 20.
    """
    more = more or (_rule("line_2", "reported", first),)
    rules = {rule["name"]: rule for rule in (*more, _rule("out", out, line))}
    if entity != "Person":
        rules = {name: rule | {"entity": entity} for name, rule in rules.items()}
    values = {name: True if name == "is_met" else value for name in rules}
    values["out"], facts["reported"] = result, 20
    case = {"period": 2031, "input": {"local_amount": 7}, "output": values}
    evidence = execution.SameCaseEvidence((), "", None, "", "", "", b"", ())
    monkeypatch.setattr(type(evidence), "values", lambda *_: (facts, values))
    monkeypatch.setattr(execution, "_numbers_of_the_law", lambda *_: law)
    text, start = f"{first} {line}", len(first) + 1
    clause = sc.SourceStructureBranch((), "formula-clause", "", line, start, len(text))
    shown = execution.formula_witnesses(
        evidence,
        clause,
        content="",
        declined=declined,
        source_text=text,
        corpus_citation_path=LAW,
        principal_rules=rules,
        rule_names={"out"},
        asserted_by_rule={"out": [case]},
        formula_environment={},
        extract_numeric_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return bool(shown)


@pytest.mark.parametrize("row", TABLE.strip().splitlines())
def test_a_record_does_not_count_for_a_rule_that_surely_does_something_else(
    monkeypatch, row
):
    words, formula, result, mark = row.split(" | ")
    shown = _shown(monkeypatch, f"Line 3: {words}", formula, float(result))
    assert mark in ("yes", "open", "no") and shown == (mark != "no")


@pytest.mark.parametrize("row", TABLE.strip().splitlines())
def test_a_record_of_a_unit_counts_only_for_a_right_rule(monkeypatch, row):
    """Without the comparison none counts, so a doubt is enough here to refuse it."""
    words, formula, result, mark = row.split(" | ")
    clause = (f"Line 3: {words}", formula, float(result))
    shown = _shown(monkeypatch, *clause, entity="TaxUnit")
    assert mark == "yes" or not shown


GATED = "Line 2: for a covered resident person, reported plus 1."


@pytest.mark.parametrize(
    ("first", "formula", "version", "right"),
    [
        (LINE_2, "reported", 0, True),
        # A line that is only passed on needs no words that can be compared.
        ("Line 2: enter reported, not the levy.", "reported", 0, True),
        (LINE_2, "reported", 1, True),
        ("Line 2: enter reported, but not more than 1,000.", "reported", 0, False),
        (ONE_MORE, "reported + 1", 0, True),
        (ONE_MORE, "reported + 1", 1, False),
        (ONE_MORE, "if reported > 1: reported + 1 else: 0", 0, False),
        (
            GATED,
            "if person_is_covered and person_is_resident: reported + 1 else: 0",
            0,
            True,
        ),
        (
            GATED,
            "if person_is_covered or person_is_resident: reported + 1 else: 0",
            0,
            False,
        ),
        ("Line 2: reported plus 1 and tips.", "reported + 1", 0, False),
        ("Line 2: reported plus 1 for each month.", "reported + 1", 0, False),
        ("Line 2: reported plus 1, not the levy.", "reported + 1", 0, False),
    ],
)
def test_each_line_that_a_unit_reads_is_compared(first, formula, version, right):
    line_2 = _rule("line_2", formula, first, version=version)
    refused = _contradicts(f"Line 3: {SUM}", OUT, line_2, first=first, entity="TaxUnit")
    assert refused == (not right)


@pytest.mark.parametrize("entity", ["Person", "TaxUnit"])
@pytest.mark.parametrize(
    ("first", "line_2", "line", "out"),
    [
        # A number or a condition that only another line prints.
        ("Line 9: enter 5.", "reported + 5", SUM, OUT),
        (
            "Line 9: for a covered person, enter 5.",
            "if person_is_covered: reported + 1 else: 0",
            SUM,
            OUT,
        ),
        # An operand whose name the line doesn't print: twice, or for a limit.
        ("", None, "Line 2 plus line 5.", "net + net"),
        ("", None, "The lesser of line 2 and local_amount.", "net"),
        ("", None, "Line 2 plus local_amount.", "net - local_amount"),
        # The label "Line 2:" of the other quoted line is no second mention.
        ("", None, "Line 2 plus line 20.", "line_2 + line_2"),
    ],
)
def test_what_is_open_for_a_person_is_refused_for_a_unit(
    first, line_2, line, out, entity
):
    rules = [_rule("line_2", line_2, ONE_MORE)] if line_2 else []
    first = f"{ONE_MORE} {first}".strip()
    line = f"Line 3: {line}"
    about = {"first": first, "quoted": f"{first} {line}", "entity": entity}
    assert _contradicts(line, out, *rules, **about) == (entity == "TaxUnit")


# Whether the record of a tax unit counts. A person's counts for each of these.
UNIT_TABLE = """
Line 2 plus local_amount. | line_2 + local_amount | 27 | yes
40 percent of line 2. | line_2 * 0.4 | 8 | yes
40% of line 2. | 0.4 * line_2 | 8 | yes
Line 2 divided by 4. | line_2 / 4 | 5 | yes
Line 2 × local_amount ÷ 4. | line_2 * local_amount / 4 | 35 | yes
Line 2 plus 40 percent of local_amount. | line_2 + local_amount * 0.4 | 22.8 | yes
Line 2 plus 40 percent of local_amount. | (line_2 + local_amount) * 0.4 | 10.8 | no
Line 2 plus 40 percent of local_amount. | local_amount + line_2 * 0.4 | 15 | no
Line 2 plus 40 percent of line 2. | line_2 + line_2 * 0.4 | 28 | yes
Line 2 plus 40 percent of line 2. | (line_2 + line_2) * 0.4 | 16 | no
One-half of line 2 plus local_amount. | line_2 * 0.5 + local_amount | 17 | yes
One-half of line 2 plus local_amount. | (line_2 + local_amount) * 0.5 | 13.5 | no
One-half of line 2 plus local_amount. | line_2 + local_amount * 0.5 | 23.5 | no
local_amount ÷ line 2 plus 40 percent of line 2. | local_amount / line_2 + line_2 * 0.4 | 8.35 | yes
5 percent of line 2 plus 10 percent of local_amount. | line_2 * 0.05 + local_amount * 0.1 | 1.7 | yes
5 percent of line 2 plus 10 percent of local_amount. | line_2 * 0.1 + local_amount * 0.05 | 2.35 | no
40 percent of the lesser of line 2 and local_amount. | min(line_2 * 0.4, local_amount) | 7 | no
40 percent of the lesser of line 2 and local_amount. | min(line_2, local_amount) * 0.4 | 2.8 | no
The lesser of 40 percent of line 2 and local_amount. | min(line_2, local_amount * 0.4) | 2.8 | no
Line 2 plus local_amount ÷ 4. | (line_2 + local_amount) / 4 | 6.75 | no
Line 2 plus local_amount when you are resident. | line_2 + local_amount | 27 | no
Line 2 plus local_amount, up to 1,000. | line_2 + local_amount | 27 | no
Line 2 plus local_amount. Do not subtract line 5. | line_2 + local_amount | 27 | no
Line 2 minus local_amount (if negative, enter "0"). | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount (if negative, enter "0"). | max(line_2 - local_amount, 0) | 13 | yes
The greater of line 2 and local_amount. | max(0, line_2) | 20 | no
"""


@pytest.mark.parametrize("entity", ["Person", "TaxUnit", "Household"])
@pytest.mark.parametrize("row", UNIT_TABLE.strip().splitlines())
def test_a_unit_takes_the_printed_percentage_of_the_printed_amount(
    monkeypatch, row, entity
):
    words, formula, result, right = row.split(" | ")
    clause = (f"Line 3: {words}", formula, float(result))
    shown = _shown(monkeypatch, *clause, entity=entity)
    assert shown == (entity == "Person" or right == "yes")


# Line 3 is the printed sum each time. Only line 2 differs.
@pytest.mark.parametrize(
    ("words", "formula", "value", "version", "rounding", "right"),
    [
        (LINE_2, "reported", 20, 0, None, True),
        (LINE_2, "reported * 2", 40, 0, None, False),
        (LINE_2, "max(0, reported)", 20, 0, None, False),
        (LINE_2, "reported", 20, 0, "half_up", False),
        ("Line 2: reported, rounded.", "reported", 20, 0, "half_up", True),
        (ONE_MORE, "reported + 1", 21, 0, None, True),
        # The quotation belongs to another version, or holds a part of the line.
        (ONE_MORE, "reported + 1", 21, 1, None, True),
        (ONE_MORE, "reported * 2", 40, 1, None, False),
        ("Line 2: reported", "reported + 1", 21, 0, None, True),
        (f"{ONE_MORE} Do not include a levy.", "reported + 1", 21, 0, None, True),
        (f"{ONE_MORE} Do not go past 1,000.", "reported + 1", 21, 0, None, False),
        ("Line 2: reported plus reported.", "reported + reported", 40, 0, None, True),
        ("Line 2: reported plus a levy.", "reported + reported", 40, 0, None, False),
    ],
)
def test_a_line_that_the_rule_reads_adds_nothing_either(
    monkeypatch, words, formula, value, version, rounding, right
):
    line_2 = _rule("line_2", formula, words, version=version) | {"rounding": rounding}
    words = ONE_MORE if ONE_MORE.startswith(words) else words
    module = sc._bind_currency_rounding_rules({"units": [CAD], "rules": [line_2]})
    clause = (f"Line 3: {SUM}", OUT, value + 7, *module["rules"])
    assert _shown(monkeypatch, *clause, first=words, value=value) == right


@pytest.mark.parametrize(
    ("words", "formula", "value"),
    [(ONE_MORE, "reported + 1", 21), ("Line 2: 20.", "20", 20)],
)
def test_a_computed_line_and_its_amount_are_two_operands(
    monkeypatch, words, formula, value
):
    line_2 = _rule("line_2", formula, words)
    clause = ("Line 3: Line 2 plus reported.", "line_2 + reported", value + 20, line_2)
    assert _shown(monkeypatch, *clause, first=words, value=value)


@pytest.mark.parametrize(
    ("gate", "result", "covered", "right"),
    [
        ("if person_is_covered: {} else: 0", 1, True, True),
        ("if person_is_covered and person_is_resident: {} else: 0", 1, True, True),
        ("if person_is_covered or person_is_resident: {} else: 0", 1, True, True),
        ("if person_is_covered: {} else: line_2", 1, True, True),
        ("if person_is_covered: {} + 1 else: 0", 2, True, False),
        ("1 + (if person_is_covered: {} else: 0)", 2, True, False),
        ("if person_is_foreign: {} else: 0", 1, True, False),
        ("if not person_is_covered: {} else: 0", 1, False, False),
        ("match person_is_covered: false => {} true => 0", 1, False, True),
        ("if person_is_covered: {} * 2 else: line_2", 2, True, False),
    ],
)
def test_a_condition_needs_its_printed_words(monkeypatch, gate, result, covered, right):
    """An "or", a "match" and another amount aren't compared: they pass as on main."""
    words = "For a covered resident person, 5 percent of line 2."
    facts = {"person_is_covered": covered, "person_is_resident": True}
    clause = (words, gate.format("line_2 * 0.05"), result)
    assert _shown(monkeypatch, *clause, person_is_foreign=True, **facts) == right


@pytest.mark.parametrize("fact", ["person_is_covered", "person_is_foreign"])
def test_a_rule_that_holds_the_condition_is_read_too(monkeypatch, fact):
    words = "For a covered person, 5 percent of line 2."
    line_2 = _rule("line_2", "reported", LINE_2)
    is_met = _rule("is_met", fact, words, dtype="Judgment")
    clause = (words, "if is_met: line_2 * 0.05 else: 0", 1, line_2, is_met)
    assert _shown(monkeypatch, *clause, **{fact: True}) == ("covered" in fact)


@pytest.mark.parametrize(
    ("words", "gate", "value", "right"),
    [
        ("For an employed person", "person_is_employed", True, True),
        ("For an employed person", "person_is_employer", True, False),
        ("For an employed person", "taxpayer_is_employed", True, True),
        ("For persons with dependants", "has_dependant", True, True),
        ("For a person with a dependant", "has_dependants", True, True),
        ("For a person who is not covered", "not person_is_covered", False, True),
        ("For a person who is covered", "not person_is_covered", False, False),
        ("For a person", "not person_is_covered", False, True),
    ],
)
def test_the_words_of_a_condition_are_compared_whole(
    monkeypatch, words, gate, value, right
):
    clause = (f"{words}, 5 percent of line 2.", f"if {gate}: line_2 * 0.05 else: 0", 1)
    assert _shown(monkeypatch, *clause, **{gate.split()[-1]: value}) == right


def _contradicts(line, out, *rules, first=LINE_2, quoted=None, **about):
    """Whether ``out`` surely does something else than ``line`` or its own lines print."""
    text = f"{first} {line}"
    rules = (*rules, _rule("out", out, quoted or line))
    rules = {rule["name"]: rule | about for rule in rules}
    clause = sc.SourceStructureBranch(
        (), "formula-clause", "", line, len(first) + 1, len(text)
    )
    return contradicts_the_print(
        "out", {"period": 2031}, clause, source_text=text, rules=rules, rates={}
    )


BOTH = "The greater of line 2 minus local_amount and local_amount minus line 2."


@pytest.mark.parametrize(
    ("line", "out", "rules", "wrong"),
    [
        # Two rules hold one order each.
        (
            BOTH,
            "max(a, b)",
            {"a": "line_2 - local_amount", "b": "local_amount - line_2"},
            False,
        ),
        (
            BOTH,
            "max(a, b)",
            {"a": "line_2 - local_amount", "b": "line_2 - local_amount"},
            True,
        ),
        # The line prints no name of the operand, or the rule holds a printed part.
        (
            "Line 2 plus 40 percent of line 2.",
            "net + net * 0.4",
            {"net": "reported"},
            False,
        ),
        (
            "5 percent of line 2 plus local_amount.",
            "a + local_amount",
            {"a": "line_2 * 0.05"},
            False,
        ),
        (
            "5 percent of line 2 plus local_amount.",
            "a + a + local_amount",
            {"a": "line_2 * 0.05"},
            True,
        ),
        # An amount that isn't named here may hold what the formula leaves out.
        ("The lesser of line 2 and local_amount.", "net", {}, False),
        ("The lesser of line 2 and local_amount.", "line_2", {}, True),
    ],
)
def test_the_rules_of_a_line_are_compared_together(line, out, rules, wrong):
    rules = [_rule(name, formula, line) for name, formula in rules.items()]
    assert _contradicts(line, out, *rules) == wrong


@pytest.mark.parametrize(
    ("behind", "out", "wrong"),
    [
        ("If the result is negative, enter 0.", "max(0, line_2 - local_amount)", False),
        ("The result is not over 1,000.", "min(1000, line_2 - local_amount)", False),
        ("Round the result.", "line_2 - local_amount", False),
        ("Enter the result.", "max(0, line_2 - local_amount)", True),
    ],
)
def test_the_next_sentence_can_limit_the_result(behind, out, wrong):
    # The formula check takes one sentence for the clause, and so does the quotation.
    line = "Line 3: Line 2 minus local_amount."
    text = f"{LINE_2} {line} {behind}"
    start = len(LINE_2) + 1
    clause = sc.SourceStructureBranch(
        (), "formula-clause", "", line, start, start + len(line)
    )
    found = contradicts_the_print(
        "out",
        {"period": 2031},
        clause,
        source_text=text,
        rules={"out": _rule("out", out, line)},
        rates={},
    )
    assert found == wrong


def test_a_line_without_a_quotation_takes_no_limit_of_another_line():
    line = "Line 3: Line 2 plus local_amount."
    first = f"{LINE_2} Line 9: Do not enter more than 1,000."
    line_2 = _rule("line_2", "reported", LINE_2, version=1)
    assert not _contradicts(line, OUT, line_2, first=first)
    capped = _rule("line_2", "reported", "Do not enter more than 1,000.")
    assert _contradicts(line, OUT, capped, first=first)


def test_an_imported_amount_stands_for_a_printed_number_only_if_the_law_sets_it(
    monkeypatch,
):
    clause = ("Line 3: 20 plus local_amount.", OUT, 27)
    declined = set()
    assert not _shown(monkeypatch, *clause, declined=declined)
    # The finding says why.
    assert [branch.text for branch in declined] == [clause[0]]
    declined.clear()
    assert _shown(monkeypatch, *clause, law={"reported"}, declined=declined)
    assert not declined


@pytest.mark.parametrize("law", [{"reported"}, set()])
def test_a_unit_can_take_an_imported_percentage_of_the_law(monkeypatch, law):
    first = "Line 2: enter local_amount."
    line_2 = _rule("line_2", "local_amount", first)
    clause = ("Line 3: 2000 percent of line 2.", "line_2 * reported", 140, line_2)
    about = {"first": first, "value": 7, "entity": "TaxUnit"}
    assert _shown(monkeypatch, *clause, law=law, **about) == bool(law)


def engine_findings(root, engine, body, rules, imported, *cases):
    """The findings of the pipeline for a made-up module, with the engine named.

    ``imported`` is the rule of the other module that it reads. Each case has the
    facts of the two modules and the outputs that it asserts.
    """
    checkout = root.resolve() / "rulespec-ca"
    module = checkout / "ca/policies/test/consumer.yaml"
    module.parent.mkdir(parents=True)
    use = [f"{THERE}#{imported['name']}"]
    entity = {"entity": imported["entity"], "period": "Year"}
    for name, own, imports in (("provider", [imported], []), ("consumer", rules, use)):
        citation = f"ca/policy/test/{name}"
        inputs = [
            {"name": fact, **entity, "dtype": "Boolean"}
            if isinstance(value, bool)
            else {"name": fact, **AMOUNT, **entity}
            for fact, value in cases[0][name].items()
        ]
        law = {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": citation}},
            **{"units": [CAD], "imports": imports, "inputs": inputs, "rules": own},
        }
        module.with_name(f"{name}.yaml").write_text(yaml.safe_dump(law))
    span = {"start": "2031-01-01", "end": "2031-12-31"}
    suite = [
        {
            **{"name": f"{case}", "period": {"period_kind": "tax_year", **span}},
            "input": {
                f"ca:policies/test/{name}#input.{fact}": value
                for name in ("consumer", "provider")
                for fact, value in case[name].items()
            },
            "output": {f"{HERE}#{name}": v for name, v in case["output"].items()},
        }
        for case in cases
    ]
    module.with_suffix(".test.yaml").write_text(yaml.safe_dump(suite))
    release = _bind_test_corpus_release(
        checkout, root / "corpus", citation_path=LAW, body=body
    )
    author = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for command in (["init", "-q"], ["add", "."], [*author, "commit", "-qm", "law"]):
        subprocess.run(["git", *command], cwd=checkout, check=True)
    pipeline = vp.ValidatorPipeline(
        checkout / "ca",
        engine.root,
        local_corpus_release=release,
        enable_oracles=False,
        require_complete_source_unit=True,
        source_text=body,
        source_citation_path=LAW,
        axiom_rules_engine_ref=binding_receipt(engine)["engine_commit"],
    )
    corpus = vp._authoritative_corpus_scope(release)
    with corpus, vp._authoritative_rulespec_dependency_scope(()):
        return pipeline._run_rulespec_ci(module).issues


# Gross is 5, so line 2 is 5, and local_amount is 7.
@pytest.mark.parametrize(
    ("words", "out", "line_2", "provider", "amounts", "right"),
    [
        (SUM, OUT, "reported", "gross", (5, 12), True),
        (SUM, f"{OUT} + 1", "reported", "gross", (5, 13), False),
        (SUM, OUT, "reported - local_amount", "gross", (-2, 5), False),
        ("5 + local_amount.", OUT, "reported", "gross", (5, 12), False),
        ("5 + local_amount.", OUT, "reported", "5", (5, 12), True),
        (f"{SUM} Do not include a refund.", OUT, "reported", "gross", (5, 12), True),
        (TAKEN, "local_amount - line_2", "reported", "gross", (5, 2), False),
        (TAKEN, "line_2 - local_amount", "reported", "gross", (5, -2), True),
    ],
)
def test_the_cases_of_the_issue_on_the_real_engine(
    tmp_path, real_engine, words, out, line_2, provider, amounts, right
):
    line, other = f"Line 3: {words}", ("5, or the gross amount.", f"{LAW[:15]}provider")
    rules = [_rule("line_2", line_2, LINE_2), _rule("out", out, line)]
    case = {
        "consumer": {"local_amount": 7},
        "provider": {"gross": 5} if provider == "gross" else {},
        "output": dict(zip(("line_2", "out"), amounts, strict=True)),
    }
    world = (f"{LINE_2} {line}", rules, _rule("reported", provider, *other), case)
    issues = engine_findings(tmp_path, real_engine, *world)
    found = [issue for issue in issues if "do not demonstrate formula branch" in issue]
    assert len(found) == (not right) and (found or not issues)
    assert right or "The engine's record of a case is not enough here." in found[0]


COVERED = "The credit of a covered trust is 5 percent of the income of the trust."
UNIT = {"entity": "TaxUnit"}


# The other module says that a resident trust is covered. The income is 1,000.
@pytest.mark.parametrize(
    ("formula", "of_resident", "of_other", "right"),
    [
        ("if trust_is_covered: credit_rate * trust_income else: 0", 50, 0, True),
        ("if trust_is_covered: trust_income + credit_rate else: 0", 1000.05, 0, False),
        ("if trust_is_covered: trust_income else: 0", 1000, 0, False),
        ("if trust_is_covered: credit_rate * trust_income + 1 else: 0", 51, 0, False),
        ("if not trust_is_covered: credit_rate * trust_income else: 0", 0, 50, False),
    ],
)
def test_an_imported_gate_about_a_tax_unit_has_its_value(
    tmp_path, real_engine, formula, of_resident, of_other, right
):
    rate = _rule("credit_rate", "0.05", COVERED, dtype="Rate") | {"kind": "parameter"}
    rate = {key: rate[key] for key in rate if key not in ("entity", "period", "unit")}
    other = ("A resident trust is covered.", f"{LAW[:15]}provider", "Judgment")
    covered = _rule("trust_is_covered", "trust_is_resident", *other) | UNIT
    del covered["unit"]
    cases = [
        {
            "consumer": {"trust_income": 1000},
            "provider": {"trust_is_resident": resident},
            "output": {"credit": credit},
        }
        for resident, credit in ((True, of_resident), (False, of_other))
    ]
    rules = [rate, _rule("credit", formula, COVERED) | UNIT]
    issues = engine_findings(tmp_path, real_engine, COVERED, rules, covered, *cases)
    found = [issue for issue in issues if "do not demonstrate formula branch" in issue]
    assert len(found) == (not right) and (found or not issues), issues
    assert right or "The engine's record of a case is not enough here." in found[0]


def rate_findings(root, engine, words, out, result, entity="Person"):
    """The findings for a line 3 that uses a named rate. Line 2 is 50."""
    about = {"entity": entity}
    line, other = f"Line 3: {words}", ("The gross amount.", f"{LAW[:15]}provider")
    rate = _rule("rate", "0.4", line, dtype="Rate") | {"kind": "parameter"}
    rate = {key: rate[key] for key in rate if key not in ("entity", "period", "unit")}
    rules = [_rule("line_2", "reported", LINE_2), _rule("out", out, line)]
    rules = [*([rate] if "rate" in out else []), *(rule | about for rule in rules)]
    case = {
        "consumer": {"local_amount": 7} if "local_amount" in out else {},
        "provider": {"gross": 50},
        "output": {"line_2": 50, "out": result},
    }
    reported = _rule("reported", "gross", *other) | about
    world = (f"{LINE_2} {line}", rules, reported, case)
    issues = engine_findings(root, engine, *world)
    found = [issue for issue in issues if "do not demonstrate formula branch" in issue]
    assert found or not issues, issues
    return found


@pytest.mark.parametrize(
    ("words", "out", "result", "right"),
    [
        ("Line 2 plus 40 percent of line 2.", "line_2 + line_2 * rate", 70, True),
        ("Line 2 minus 40 percent of line 2.", "line_2 - line_2 * rate", 30, True),
        (
            "Line 2 plus 40 percent of local_amount.",
            "line_2 + line_2 * rate",
            70,
            False,
        ),
    ],
)
def test_a_line_that_prints_an_operand_twice_on_the_real_engine(
    tmp_path, real_engine, words, out, result, right
):
    found = rate_findings(tmp_path, real_engine, words, out, result)
    assert len(found) == (not right)


PART = "Line 2 plus 40 percent of local_amount."


@pytest.mark.parametrize("entity", ["TaxUnit", "Household"])
@pytest.mark.parametrize(
    ("words", "out", "result", "right"),
    [
        (SUM, OUT, 57, True),
        (SUM, f"{OUT} + 1", 58, False),
        ("40 percent of line 2.", "line_2 * rate", 20, True),
        ("Line 2 plus 40 percent of line 2.", "line_2 + line_2 * rate", 70, True),
        (PART, "line_2 + local_amount * rate", 52.8, True),
        (PART, "(line_2 + local_amount) * rate", 22.8, False),
        (TAKEN, "line_2 - local_amount", 43, True),
        (TAKEN, "local_amount - line_2", -43, False),
    ],
)
def test_a_tax_unit_and_a_household_on_the_real_engine(
    tmp_path, real_engine, words, out, result, right, entity
):
    found = rate_findings(tmp_path, real_engine, words, out, result, entity)
    assert len(found) == (not right)
