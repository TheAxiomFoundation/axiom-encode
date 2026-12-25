"""A record of the engine doesn't count for a rule that differs from its printed line.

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
# "yes": the formula is right. "no": it gives another amount than the words. "open": a
# word is left over, so the record counts as on main, whatever the formula does.
TABLE = """
Line 2 plus local_amount. | line_2 + local_amount | 27 | yes
Line 2 plus local_amount. | local_amount + line_2 | 27 | yes
Line 2 plus local_amount. | line_2 + local_amount + 1 | 28 | no
Line 2 plus local_amount. | line_2 + local_amount + local_amount | 34 | no
Line 2 plus local_amount. | line_2 + reported | 40 | no
Line 2 plus local_amount. | (line_2 + local_amount) * 2 | 54 | no
Line 2 plus local_amount. | max(0, line_2 + local_amount) | 27 | yes
Line 2 plus local_amount. | max(5, line_2 + local_amount) | 27 | no
Line 2 plus local_amount. | if local_amount > 0: line_2 + local_amount else: 0 | 27 | no
Line 2 plus local_amount. | line_2 + 2 | 22 | no
Line 2 plus local_amount. | line_2 + local_amount * 5 / 5 | 27 | yes
Add: reported + local_amount. | reported + local_amount | 27 | yes
Add line 2 and local_amount. | line_2 + local_amount | 27 | yes
The sum of line 2 and local_amount. | line_2 + local_amount | 27 | yes
The sum of line 2 and local_amount. | line_2 + local_amount + 1 | 28 | no
The total of line 2 and local_amount. | line_2 + local_amount + 1 | 28 | no
Line 2 plus line 20. | line_2 + line_2 | 40 | no
Line 2 plus line 5. | line_2 + local_amount | 27 | yes
Line 2 plus reported. | line_2 + reported | 40 | yes
Line 2 minus local_amount. | line_2 - local_amount | 13 | yes
Line 2 minus local_amount. | local_amount - line_2 | -13 | no
Line 2 – local_amount. | local_amount - line_2 | -13 | no
Line 2 minus the local_amount. | local_amount - line_2 | -13 | no
(Line 2) minus (your local_amount). | line_2 - local_amount | 13 | yes
(Line 2) minus (your local_amount). | local_amount - line_2 | -13 | no
Subtract local_amount from line 2. | line_2 - local_amount | 13 | yes
Subtract the local_amount from a line 2. | local_amount - line_2 | -13 | no
Line 2 minus local_amount plus reported. | line_2 - (local_amount + reported) | -7 | no
Line 2 times local_amount. | line_2 * local_amount | 140 | yes
Line 2 × local_amount ÷ 4. | line_2 * local_amount / 4 | 35 | yes
Multiply line 2 by local_amount. | line_2 * local_amount | 140 | yes
The product of line 2 and local_amount. | line_2 * local_amount | 140 | yes
The product of line 2 and local_amount. | line_2 * local_amount * 2 | 280 | no
Line 2 divided by 4. | line_2 / 4 | 5 | yes
Line 2 divided by 4. | line_2 / 4 / 4 | 1.25 | no
local_amount divided by line 2. | local_amount / line_2 | 0.35 | yes
Line 2 divided by (local_amount). | local_amount / line_2 | 0.35 | no
Line 2 ÷ local_amount. | local_amount / line_2 | 0.35 | no
Divide the line 2 by your local_amount. | local_amount / line_2 | 0.35 | no
5 percent of line 2. | line_2 * 0.05 | 1 | yes
5 percent of line 2. | line_2 + 0.05 | 20.05 | no
5 percent of line 2. | line_2 * 0.05 * 2 | 2 | no
5 percent of line 2. | line_2 * 0.05 + local_amount | 8 | no
Line 2 multiplied by 4.95%, encoded as 0.0495. | line_2 * 0.0495 | 0.99 | yes
Line 2 multiplied by 4.95%, encoded as 0.0495. | line_2 * 0.0495 * 2 | 1.98 | no
Line 2 plus 40 percent of line 2. | line_2 + line_2 * 0.4 | 28 | yes
Line 2 plus 40 percent of line 2. | line_2 * (1 + 0.4) | 28 | yes
Line 2 plus 40 percent of line 2. | line_2 + line_2 * 0.4 + line_2 | 48 | no
Line 2 plus 40 percent of local_amount. | line_2 + line_2 * 0.4 | 28 | no
5% of line 2 plus 5% of local_amount. | (line_2 + local_amount) * 0.05 | 1.35 | yes
5 percent of line 2 plus local_amount. | line_2 * 0.05 + local_amount | 8 | yes
5 percent of line 2 plus local_amount. | (line_2 + local_amount) * 0.05 | 1.35 | yes
5 percent of line 2 plus local_amount. | line_2 * 0.05 + local_amount + line_2 | 28 | no
The lesser of line 2 and local_amount. | min(line_2, local_amount) | 7 | yes
The lesser of line 2 and local_amount. | if line_2 < local_amount: line_2 else: local_amount | 7 | yes
The lesser of line 2 and local_amount. | max(line_2, local_amount) | 20 | no
The lesser of line 2 and local_amount. | line_2 | 20 | no
The greater of line 2 and local_amount. | max(line_2, local_amount) | 20 | yes
The greater of 0 and line 2 minus local_amount. | max(0, line_2 - local_amount) | 13 | yes
Subtract the lesser of line 2 and local_amount from line 2. | line_2 - min(line_2, local_amount) | 13 | yes
Subtract the lesser of line 2 and local_amount from line 2. | line_2 - max(line_2, local_amount) | 0 | no
Line 2 minus local_amount (if negative, enter "0"). | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount (if negative, enter "0"). | max(line_2 - local_amount, 0) | 13 | yes
Line 2 minus local_amount (if negative, enter "0"). | line_2 - local_amount | 13 | no
Line 2 minus local_amount (if negative, enter "0"). | max(1, line_2 - local_amount) | 13 | no
Line 2 minus local_amount (if negative, enter "0"). | max(0, line_2 - local_amount - 1) | 12 | no
Line 2 minus local_amount (if negative, enter "0"). | min(line_2 - local_amount, 0) | 0 | no
local_amount minus line 2 (if negative, enter "0"). | min(0, local_amount - line_2) | -13 | no
Line 2 minus local_amount (if negative, show in brackets). | line_2 - local_amount | 13 | yes
Line 2 minus local_amount (if negative, show in brackets). | line_2 - local_amount - 1 | 12 | no
Line 2 minus local_amount. If zero or less, enter 0. | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount. If the result is less than zero, enter 0. | line_2 - local_amount | 13 | no
Line 2 minus local_amount, floored at zero. | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount, floored at zero. | line_2 - local_amount | 13 | no
Line 2 minus local_amount, but not less than zero. | max(0, line_2 - local_amount) | 13 | yes
Line 2 minus local_amount, but not less than zero. | line_2 - local_amount | 13 | no
Line 2 plus local_amount, but not more than 1,000. | min(1000, line_2 + local_amount) | 27 | yes
Line 2 plus local_amount, but not more than 1,000. | min(line_2 + local_amount, 1000) | 27 | yes
Line 2 plus local_amount, but not more than 1,000. | line_2 + local_amount | 27 | no
Line 2 plus local_amount, but not more than 1,000. | max(1000, line_2 + local_amount) | 1000 | no
Line 2 plus local_amount, but not more than 1,000. | min(1, line_2 + local_amount) | 1 | no
Line 2 plus local_amount. Do not enter more than 1,000. | min(1000, line_2 + local_amount) | 27 | yes
Line 2 plus local_amount. Do not enter more than 1,000. | line_2 + local_amount | 27 | no
Line 2 minus local_amount, floored at zero, maximum $67,800. | min(67800, max(0, line_2 - local_amount)) | 13 | yes
Line 2 minus local_amount, floored at zero, maximum $67,800. | max(0, line_2 - local_amount) | 13 | no
The greater of line 2 minus local_amount and local_amount minus line 2. | max(line_2 - local_amount, local_amount - line_2) | 13 | yes
The greater of line 2 minus local_amount and local_amount minus line 2. | max(local_amount - line_2, local_amount - line_2) | -13 | no
The greater of line 2 minus local_amount and the local_amount minus line 2. | max(local_amount - line_2, local_amount - line_2) | -13 | no
The greater of line 2 minus local_amount and (local_amount) minus line 2. | max(local_amount - line_2, local_amount - line_2) | -13 | no
The greater of line 2 minus local_amount and local_amount minus line 2. | max(line_2 - local_amount, 0) | 13 | no
Line 2 plus local_amount times 2. | (line_2 + local_amount) * 2 | 54 | open
Line 2 plus local_amount times 2. | line_2 + local_amount * 2 | 34 | open
Add line 2, a levy and local_amount. | line_2 + local_amount | 27 | open
Add line 2 and a levy and local_amount. | line_2 + local_amount | 27 | open
Add lines 2 to 5. | line_2 + local_amount | 27 | open
Line 2 plus a levy for each month. | line_2 + local_amount | 27 | open
Reducing line 2 plus local_amount. | line_2 + local_amount | 27 | open
The difference between line 2 and local_amount. | line_2 - local_amount | 13 | open
The product of line 2, a levy and local_amount. | line_2 * local_amount | 140 | open
Twice line 2. | line_2 + line_2 | 40 | open
Line 2 less local_amount. | line_2 - local_amount | 13 | open
The annual amount of line 2. | line_2 * 12 | 240 | open
Line 2 plus local_amount. Do not include a refund. | line_2 + local_amount | 27 | open
Line 2 plus local_amount. Do not subtract 1. | line_2 + local_amount - 1 | 26 | open
Line 2 plus local_amount. Do not exceed the page limit. | line_2 + local_amount | 27 | open
Line 2 plus local_amount. Do not staple the form below. | line_2 + local_amount | 27 | open
Line 2 plus local_amount, not the levy. | line_2 + local_amount | 27 | open
Line 2 plus local_amount, but not more. | line_2 + local_amount | 27 | open
Line 2 plus local_amount, up to 1,000. | min(line_2 + local_amount, 1000) | 27 | open
Line 2 plus local_amount, rounded. | line_2 + local_amount | 27 | open
Line 2 plus local_amount, if any. | line_2 + local_amount | 27 | open
Line 2 plus local_amount only if you ask. | line_2 + local_amount | 27 | open
If you ask, line 2 plus local_amount. | line_2 + local_amount | 27 | open
For a person with children, 5 percent of line 2. | line_2 * 0.05 | 1 | open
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
def test_a_record_does_not_count_for_a_rule_that_gives_another_amount(monkeypatch, row):
    words, formula, result, mark = row.split(" | ")
    shown = _shown(monkeypatch, f"Line 3: {words}", formula, float(result))
    assert mark in ("yes", "open", "no") and shown == (mark != "no")


@pytest.mark.parametrize("row", TABLE.strip().splitlines())
def test_a_record_of_a_unit_counts_only_for_a_right_rule(monkeypatch, row):
    """Without the comparison none counts, so a doubt is enough here to refuse it."""
    words, formula, result, mark = row.split(" | ")
    clause = (f"Line 3: {words}", formula, float(result))
    shown = _shown(monkeypatch, *clause, entity="TaxUnit")
    two_readings = words.startswith(
        ("5 percent of line 2 plus", "5% of line 2 plus", "The greater of 0 and line")
    ) or words.startswith("The greater of line 2 minus")
    assert shown == (mark == "yes" and not two_readings and "line 5" not in words)


# Whether the record of a tax unit counts. A person's counts for each of these.
UNIT_TABLE = """
40% of line 2. | 0.4 * line_2 | 8 | yes
Line 2 plus 40 percent of local_amount. | line_2 + local_amount * 0.4 | 22.8 | yes
40 percent of the lesser of line 2 and local_amount. | min(line_2, local_amount) * 0.4 | 2.8 | yes
For a covered person, 5 percent of line 2. | if person_is_covered: line_2 * 0.05 else: 0 | 1 | yes
For a covered resident person, 5 percent of line 2. | if person_is_covered and person_is_resident: line_2 * 0.05 else: 0 | 1 | yes
For a covered resident person, 5 percent of line 2. | if person_is_covered: line_2 * 0.05 else: 0 | 1 | no
For a covered person, 5 percent of line 2. | if person_is_covered and person_is_resident: line_2 * 0.05 else: 0 | 1 | no
For a covered person, 5 percent of line 2. | if person_is_covered or person_is_resident: line_2 * 0.05 else: 0 | 1 | no
For a covered person, 5 percent of line 2. | if person_is_resident: line_2 * 0.05 else: 0 | 1 | no
For a covered person, 5 percent of line 2. | line_2 * 0.05 | 1 | no
For a covered person, 5 percent of line 2. | if person_is_covered: line_2 * 0.05 else: line_2 | 1 | no
The out of the covered person is 5 percent of line 2. | if person_is_covered: line_2 * 0.05 else: 0 | 1 | yes
The out of the covered person is 5 percent of line 2. | if person_is_resident: line_2 * 0.05 else: 0 | 1 | no
The levy of the covered person is 5 percent of line 2. | if person_is_covered: line_2 * 0.05 else: 0 | 1 | no
Line 2 plus the amount of the local. | line_2 + local_amount | 27 | yes
Line 2 plus the local of the amount. | line_2 + local_amount | 27 | no
Line 2 plus local_amount when you are resident. | line_2 + local_amount | 27 | no
"""


@pytest.mark.parametrize("entity", ["Person", "TaxUnit", "Household"])
@pytest.mark.parametrize("row", UNIT_TABLE.strip().splitlines())
def test_a_unit_needs_a_condition_that_can_be_read(monkeypatch, row, entity):
    words, formula, result, right = row.split(" | ")
    clause = (f"Line 3: {words}", formula, float(result))
    facts = {"person_is_covered": True, "person_is_resident": True}
    shown = _shown(monkeypatch, *clause, entity=entity, **facts)
    assert shown == (entity == "Person" or right == "yes")


@pytest.mark.parametrize(
    ("first", "formula", "right"),
    [
        (LINE_2, "reported", True),
        (ONE_MORE, "reported + 1", True),
        (ONE_MORE, "if reported > 1: reported + 1 else: 0", False),
        # Line 2 can't be read, so nothing says that its own rule is right.
        ("Line 2: enter reported, not the levy.", "reported", False),
        ("Line 2: reported plus 1 and tips.", "reported + 1", False),
        ("Line 2: enter reported, up to 1,000.", "reported", False),
        ("Line 2: enter reported, but not more than 1,000.", "reported", False),
        ("Line 2: for a covered person, reported.", "reported", False),
        (
            "Line 2: for a covered person, reported.",
            "if person_is_covered: reported else: 0",
            True,
        ),
    ],
)
def test_each_line_that_a_unit_reads_is_compared(first, formula, right):
    about = {"first": first, "line_2": formula, "entity": "TaxUnit"}
    assert _differs(LINE_3, OUT, **about) == (not right)


# Line 3 is the printed sum each time. Only line 2 differs.
@pytest.mark.parametrize(
    ("words", "formula", "value", "right"),
    [
        (LINE_2, "reported", 20, True),
        (LINE_2, "reported * 2", 40, False),
        (LINE_2, "max(0, reported)", 20, True),
        (LINE_2, "min(500, reported)", 20, False),
        (ONE_MORE, "reported + 1", 21, True),
        (ONE_MORE, "reported * 2", 40, False),
        ("Line 2: reported plus reported.", "reported + reported", 40, True),
        # A word is left over.
        ("Line 2: reported plus a levy.", "reported + reported", 40, True),
        (f"{ONE_MORE} Do not go past 1,000.", "reported + 1", 21, True),
    ],
)
def test_a_line_that_the_rule_reads_adds_nothing_either(
    monkeypatch, words, formula, value, right
):
    line_2 = _rule("line_2", formula, words)
    clause = (f"Line 3: {SUM}", OUT, value + 7, line_2)
    assert _shown(monkeypatch, *clause, first=words, value=value) == right


@pytest.mark.parametrize(
    ("gate", "facts"),
    [
        ("person_is_covered", (True, False)),
        ("person_is_covered or person_is_resident", (True, False)),
        ("person_is_resident", (False, True)),
        ("not person_is_covered", (False, False)),
    ],
)
def test_a_printed_condition_is_not_compared(monkeypatch, gate, facts):
    """Right or wrong, the record counts as it does without the comparison."""
    words = "Line 3: For a covered person, 5 percent of line 2."
    facts = dict(zip(("person_is_covered", "person_is_resident"), facts, strict=True))
    clause = (words, f"if {gate}: line_2 * 0.05 else: 0", 1)
    assert _shown(monkeypatch, *clause, **facts)


def _differs(
    line, out, first=LINE_2, numbers=None, quoted=None, entity="Person", **formulas
):
    """Whether ``out`` gives another amount than ``line``. Each rule quotes the line."""
    text = f"{first} {line}"
    formulas = {"line_2": "reported", "out": out, **formulas}
    rules = {name: _rule(name, f, quoted or line) for name, f in formulas.items()}
    rules["line_2"] = _rule("line_2", formulas["line_2"], LINE_2)
    rules = {name: rule | {"entity": entity} for name, rule in rules.items()}
    start = len(first) + 1
    clause = sc.SourceStructureBranch((), "formula-clause", "", line, start, len(text))
    case = {"period": 2031, "input": {f"{HERE}#input.local_amount": 7}}
    context = {"source_text": text, "rules": rules, "numbers": numbers or {}}
    return contradicts_the_print("out", case, clause, **context)


LINE_3 = f"Line 3: {SUM}"
CAPPED = "Line 3: Line 2 plus local_amount, but not more than 1,000."
ELSEWHERE = f"{LINE_2} Line 1: See the guide."


@pytest.mark.parametrize(
    ("line", "out", "alone", "elsewhere"),
    [
        (LINE_3, OUT, False, False),
        # The guide may print these.
        (LINE_3, f"min(5000, {OUT})", True, False),
        (LINE_3, f"if is_covered: {OUT} else: 0", True, False),
        (LINE_3, f"if is_covered and not is_exempt: {OUT} else: 0", True, False),
        (CAPPED, f"max(5, min(1000, {OUT}))", True, False),
        # It can't explain these.
        (LINE_3, f"{OUT} + 1", True, True),
        (LINE_3, f"{OUT} + local_amount", True, True),
        (LINE_3, f"if is_covered: {OUT} + 1 else: 0", True, True),
        (CAPPED, OUT, True, True),
        (CAPPED, f"max(0, {OUT})", True, True),
        (CAPPED, f"max(1000, {OUT})", True, True),
    ],
)
def test_other_words_on_the_page_may_print_a_limit_or_a_condition(
    line, out, alone, elsewhere
):
    assert _differs(line, out) == alone
    assert _differs(line, out, first=ELSEWHERE) == elsewhere
    assert _differs(line, out, first=f"See the guide. {LINE_2}") == elsewhere


LESS = "line_2 - local_amount"
BOTH = "Line 3: The greater of line 2 minus local_amount and local_amount minus line 2."


@pytest.mark.parametrize(
    ("line", "out", "rules", "wrong"),
    [
        # Each rule holds a part of the line.
        (BOTH, "max(a, b)", ("line_2 - local_amount", "local_amount - line_2"), False),
        (BOTH, "max(a, b)", ("line_2 - local_amount", "line_2 - local_amount"), True),
        (LINE_3, "a + b", ("line_2", "local_amount"), False),
        (LINE_3, "a + b", ("line_2 + 1", "local_amount"), True),
        (LINE_3, "if a: b else: 0", ("is_covered", OUT), True),
        (LINE_3, "if a: 0 else: b", ("if is_covered: false else: false", OUT), False),
        # The formula has a printed amount or number under another name.
        ("Line 3: Line 2 plus line 5.", "line_2 + wages + 1", ("0", "0"), False),
        ("Line 3: 5 percent of line 2.", "line_2 * rate", ("0", "0"), False),
        (LINE_3, "line_2 + local_amount + wages", ("0", "0"), True),
        # A form of formula that isn't read, in the rule itself or behind it.
        (LINE_3, "match is_covered: true => line_2 false => 0", ("0", "0"), False),
        (LINE_3, f"1 + (if is_covered: {OUT} else: 0)", ("0", "0"), False),
        (LINE_3, f"floor({OUT}) + 1", ("0", "0"), False),
        (LINE_3, f"({OUT}) ** 2", ("0", "0"), False),
        (LINE_3, f"{OUT} + a", ("floor(1)", "0"), False),
        (LINE_3, f"{OUT} + a", ("a", "0"), False),
        (LINE_3, f"{OUT} + a", ("max(1, min(2, 3 + (4 + b)))", "0 - (a + 1)"), False),
        (LINE_3, f"{OUT} + a", ("1", "0"), True),
        (LINE_3, f"if is_covered: {OUT} elif a: 1 else: 2", ("0", "0"), True),
        (LINE_3, f"if 0 < local_amount < 1: 0 else: {OUT}", ("0", "0"), False),
    ],
)
def test_the_rules_of_a_line_are_put_in(line, out, rules, wrong):
    a, b = rules
    assert _differs(line, out, a=a, b=b) == wrong


def test_a_rule_that_cannot_be_read_stays_an_amount_where_it_is_printed():
    unread = {"line_2": "floor(reported)", "first": "Line 2: See the guide."}
    assert not _differs(LINE_3, OUT, **unread)
    assert _differs(LINE_3, f"{OUT} + 1", **unread)
    # A rule with a condition is put in on both sides.
    gated = {"line_2": "if is_met: reported else: 0", "first": unread["first"]}
    assert not _differs(LINE_3, OUT, **gated)
    assert _differs(LINE_3, "local_amount", **gated)


def test_a_number_of_the_law_stands_for_the_printed_number():
    line = "Line 3: 5 percent of line 2."
    assert not _differs(line, "line_2 * rate", numbers={"rate": 0.05})
    assert _differs(line, "line_2 * rate", numbers={"rate": 0.06})
    assert not _differs(line, "line_2 * rate", numbers={"rate": "a table"})


@pytest.mark.parametrize(
    ("line", "out", "about"),
    [
        (LINE_3, OUT, {"quoted": LINE_2}),
        ("Line 3: Line 2 plus line 5.", "line_2 + wages", {}),
        (LINE_3, "match is_covered: true => line_2 false => 0", {}),
        (LINE_3, f"if 0 < local_amount < 1: 0 else: {OUT}", {}),
        (LINE_3, f"if a and b and c and d and e: {OUT} else: 0", {}),
        ("Line 3: Line 2 divided by 0.", "line_2 / 0", {}),
        ("Line 3: 40 percent of net.", "net * 0.4", {"net": "local_amount * 2"}),
    ],
)
def test_a_doubt_refuses_the_record_of_a_unit(line, out, about):
    assert not _differs(line, out, **about)
    assert _differs(line, out, entity="Household", **about)


def test_each_line_of_a_unit_has_a_condition_of_its_own():
    line = "Line 3: For a resident person, line 2 plus local_amount."
    gated = f"if person_is_resident: {OUT} else: 0"
    first = "Line 2: For a covered person, reported."
    about = {"first": first, "line_2": "if person_is_covered: reported else: 0"}
    assert not _differs(line, gated, entity="TaxUnit", **about)
    about["line_2"] = "if person_is_resident: reported else: 0"
    assert _differs(line, gated, entity="TaxUnit", **about)


def test_a_quotation_from_outside_the_line_ends_the_comparison(monkeypatch):
    first, wrong = LINE_2, f"{OUT} + 1"
    assert _differs(LINE_3, OUT, line_2="max(5, reported)")
    assert _differs(LINE_3, wrong, quoted="line 2  PLUS local_amount")
    assert not _differs(LINE_3, wrong, quoted=LINE_2)
    # Line 2 quotes another page as well, which may print the limit.
    monkeypatch.setitem(globals(), "LINE_2", f"{LINE_2} See page 9.")
    limit = {"line_2": "max(5, reported)", "first": first}
    assert not _differs(LINE_3, OUT, **limit)


@pytest.mark.parametrize(
    ("words", "right", "wrong"),
    [
        ("Line 2 minus local_amount, floored at zero.", f"max(0, {LESS})", LESS),
        ("Line 2. Do not enter more than 1,000.", "min(line_2, 1000)", "line_2"),
        ("Line 2, but not less than 1,000.", "max(line_2, 1000)", "line_2"),
        ("0.1% of line 2, maximum 9.", "min(line_2 * 0.001, 9)", "line_2 * 0.001"),
        ("Line 2, maximum $67,800.", "min(line_2, 67800)", "min(line_2, 6780)"),
        ("The larger of line 2 and 5.", "max(line_2, 5)", "min(line_2, 5)"),
        ("The higher of line 2 and 5.", "max(line_2, 5)", "min(line_2, 5)"),
        ("The lower of line 2 and 5.", "min(line_2, 5)", "max(line_2, 5)"),
        ("The smaller of line 2 and 5.", "min(line_2, 5)", "max(line_2, 5)"),
        # These don't end as they began.
        ("(Line 2 plus 5.", "line_2 + 5", None),
        ("Subtract local_amount and line 2.", LESS, None),
        ("Line 2 minus local_amount, floored at zero, plus 5.", LESS, None),
    ],
)
def test_the_words_of_a_line_are_read_whole_or_not_at_all(words, right, wrong):
    assert not _differs(f"Line 3: {words}", right)
    assert _differs(f"Line 3: {words}", wrong or f"{right} + 1") == bool(wrong)


@pytest.mark.parametrize(
    ("first", "out", "wrong"),
    [
        # Two lines have the same number, or a line names itself.
        (f"{LINE_2} Line 2: 5.", f"{OUT} + 1", True),
        ("Line 5: 7. Line 5: 8.", "line_2 + 1", False),
        ("Line 5: Line 5 plus 1.", "line_2 + 1", False),
        ("Line 5: Line 6 plus 1. Line 6: Line 5 plus 1.", "line_2 + 1", False),
        # Line 5 has two readings.
        ("Line 5: 5% of line 2 plus 7.", "line_2 + line_2 * 0.05 + 7", False),
        ("Line 5: 5% of line 2 plus 7.", "line_2 + (line_2 + 7) * 0.05", False),
        # Line 5 is a fact of the case here, whatever is printed.
        ("Line 5: enter reported.", "line_2 + line_5", False),
        # Line 5 is read, or it has other words, or it isn't on the page.
        ("Line 5: 7.", "line_2 + 7", False),
        ("Line 5 is 7.", "line_2 + 7", False),
        ("Line 5 is 7.", "line_2 + 8", True),
        ("Line 1: Skip this if line 5 is 3.", "line_2 + 3", True),
        ("Line 5: See the guide.", "line_2 + 7", False),
        ("Line 1: 7.", "line_2 + 7", True),
    ],
)
def test_a_line_is_read_where_it_is_printed(first, out, wrong):
    line = LINE_3 if "local_amount" in out else "Line 3: Line 2 plus line 5."
    first = first if first.startswith(LINE_2) else f"{LINE_2} {first}"
    assert _differs(line, out, first=first) == wrong


def test_an_amount_that_is_never_below_zero_may_be_guarded():
    # So do four rules of the 2025 Canadian return.
    line = "Line 3: Line 2 minus local_amount, floored at zero."
    guarded = "max(0, line_2 - max(0, local_amount))"
    assert not _differs(line, guarded)
    # Few of the amounts are between 1 and 2, or 90 and 91, and so they say nothing.
    rare = "max(1, min(reported, 2)) + max(90, min(reported, 91))"
    rare = {"line_2": rare, "first": "Line 2: See the guide."}
    for least in (10**n for n in range(3, 12)):
        gated = f"if local_amount > {least}: {OUT} else: 0"
        assert not _differs(LINE_3, gated, **rare)
    assert not _differs("Line 3: 5 times reported.", COUNTED)
    assert _differs("Line 3: 5 times reported.", COUNTED.replace("1:", "2:"))


COUNTED = "if reported >= 1: 5 * reported else: 0"


def test_a_share_among_nobody_may_be_guarded():
    line = "Line 3: Line 2 divided by local_amount."
    guarded = "if local_amount > 0: line_2 / local_amount else: 0"
    assert not _differs(line, guarded)
    assert _differs(line, guarded.replace("0: line", "1: line"))
    line = "Line 3: Line 2 divided by line 5."
    first = f"{LINE_2} Line 5: reported minus local_amount."
    guarded = "if line_5 > 0: line_2 / line_5 else: 0"
    assert not _differs(line, guarded, first, line_5="reported - local_amount")


def test_what_is_too_long_is_not_compared():
    share = "5 percent of line 2"
    assert _differs(f"Line 3: {' plus '.join([share] * 4)}.", "line_2")
    assert not _differs(f"Line 3: {' plus '.join([share] * 5)}.", "line_2")
    many = " plus ".join(["line 2"] * 40)
    assert not _differs(f"Line 3: {many}.", "line_2")
    facts = " and ".join(f"fact_{n}" for n in range(5))
    assert not _differs(LINE_3, f"if {facts}: {OUT} + 1 else: 0")
    # Each rule reads the one before it twice.
    chain = {f"a{n + 1}": f"a{n} + a{n}" for n in range(40)}
    assert not _differs(LINE_3, f"{OUT} + a40", a0="1", **chain)
    lines = " ".join(f"Line {n + 1}: Line {n} plus line {n}." for n in range(9, 40))
    first = f"{LINE_2} Line 9: 1. {lines}"
    assert not _differs("Line 3: Line 2 plus line 40.", "line_2", first=first)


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
        "consumer": {"local_amount": 7} if "local_amount" in words else {},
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
