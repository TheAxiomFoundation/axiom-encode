"""A rate table as the U.S. Code prints it. The law and the modules are made up."""

import time

import pytest

from axiom_encode.checks import partition_by_enforcement
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.bracket_schedule_rows import schedules
from tests.test_bracket_schedule_rows import X, module, parameter
from tests.test_source_completeness_bare_markers import _analyze, _source_rule

HEADS = "| If taxable income is: | The tax is: |\n| ---------- | ---------- |\n"
LINES = [
    "| Not over $1,000 | 10% of taxable income. |\n",
    "| Over $1,000 but not over $4,000 | $100, plus 20% of the excess over $1,000. |\n",
    "| Over $4,000 but not over $9,000 | $700, plus 30% of the excess over $4,000. |\n",
    "| Over $9,000 | $2,200, plus 40% of the excess over $9,000. |\n",
]
TABLE = HEADS + "".join(LINES)
LAW = "Each beekeeper pays this tax:\n" + TABLE
NUMBERS = {
    "end_0": 1000,
    "end_1": 4000,
    "end_2": 9000,
    "rate_0": 0.1,
    "rate_1": 0.2,
    "rate_2": 0.3,
    "rate_3": 0.4,
    "start_1": 1000,
    "start_2": 4000,
    "start_3": 9000,
    "base_1": 100,
    "base_2": 700,
    "base_3": 2200,
}
NAME = "tax_by_the_table"
INCOMES = [-300, 0, 1, *(e + d for e in (1000, 4000, 9000) for d in (-1, 0, 1)), 20000]


def findings(source, payload, cases):
    """The findings that refuse the module."""
    return [
        str(s)
        for s in partition_by_enforcement(_analyze(source, payload, cases).issues)[0]
    ]


def tax(n, x, zero=0, rows=4):
    """What a rule with these numbers gives."""
    if x <= 0:
        return zero
    row = sum(x > n[f"end_{i}"] for i in range(rows - 1))
    if not row:
        return round(n["rate_0"] * x, 2)
    return round(n[f"base_{row}"] + n[f"rate_{row}"] * (x - n[f"start_{row}"]), 2)


def example(
    zero=0, rows=4, name=NAME, x=X, quote=LINES[-1].strip(), keyed=0, **changed
):
    n = {**NUMBERS, **changed}

    def cell(kind, i):
        return f"{kind}s[{i}]" if keyed else f"{kind}_{i}"

    formula = ""
    for i in reversed(range(rows)):
        leaf = f"{cell('rate', i)} * {x}"
        if i:
            excess = f"({x} - {cell('start', i)})"
            leaf = f"{cell('base', i)} + {cell('rate', i)} * {excess}"
        if formula:
            leaf = f"if {x} <= {cell('end', i)}: {leaf} else: {formula}"
        formula = leaf
    formula = f"if {x} <= 0: {zero} else: {formula}"
    kinds = {
        k: "Rate" if k == "rate" else "Money" for k in ("end", "rate", "start", "base")
    }
    if keyed:
        numbers = [
            parameter(
                f"{kind}s",
                dtype,
                values={int(k[-1]): v for k, v in n.items() if k.startswith(kind)},
            )
            for kind, dtype in kinds.items()
        ]
    else:
        numbers = [parameter(k, kinds[k[:-2]], formula=str(v)) for k, v in n.items()]
    payload = module([_source_rule(name, formula, quote, dtype="Money"), *numbers])
    payload["inputs"][0]["name"] = x
    cases = [
        {"input": {x: i}, "output": {name: tax(n, i, zero, rows)}} for i in INCOMES
    ]
    return payload, cases


@pytest.mark.parametrize("keyed", [False, True])
@pytest.mark.parametrize(
    "quote",
    [LINES[-1].strip(), LINES[0].strip("| .\n"), "".join(LINES).strip(), TABLE.strip()],
    ids=["last line", "words of the first line", "all lines", "whole table"],
)
def test_a_rule_that_gives_the_table(keyed, quote):
    assert not findings(LAW, *example(keyed=keyed, quote=quote))


@pytest.mark.parametrize(
    "wrong",
    [
        {"rate_2": 0.31},
        {"end_1": 4001},
        {"start_2": 4001},
        {"base_2": 701},
        {"zero": 1},
        {"rows": 3},
        {"quote": "Each beekeeper pays this tax"},
        {"x": "adjusted_gross_income"},
        {"name": "tax_on_joint_returns"},
    ],
    ids=[
        "rate",
        "end of a row",
        "start of a row",
        "base amount",
        "tax at zero",
        "last row left out",
        "no row quoted",
        "another income",
        "taxpayers that no title names",
    ],
)
def test_refuse(wrong):
    """The cases agree with the wrong rule, as they do after a run."""
    assert any("(characters " in s for s in findings(LAW, *example(**wrong)))


def test_each_row_and_each_bound_needs_a_case():
    payload, cases = example()
    kept = [c for c in cases if not 4000 < c["input"][X] <= 9000]
    assert any("$700, plus 30%" in s for s in findings(LAW, payload, kept))
    kept = [c for c in cases if c["input"][X] != 4000]
    (issue,) = findings(LAW, payload, kept)
    assert "boundary input" in issue and "=4000" in issue


@pytest.mark.parametrize(
    "sentence",
    [
        "If the beekeeper is blind, no tax is due.",
        "The tax falls by 5 percent of wages.",
    ],
)
@pytest.mark.parametrize("before", [False, True])
def test_other_text_keeps_its_findings(sentence, before):
    text = f"{sentence}\n{LAW}" if before else f"{LAW}\n(b) {sentence}"
    assert len(schedules(text)) == 1
    assert findings(text, *example())


def test_the_clauses_of_a_page():
    text = f"(a) Beekeepers\n{TABLE}\n(b) Potters\n{TABLE}\n(c) Here."
    first, second = schedules(text)
    for table in (first, second):
        assert text[slice(*table.columns)].startswith("If taxable income is:")
        assert [text[slice(*r.span)] for r in table.rows] == [
            line.strip("| .\n") for line in LINES
        ]
    assert first.span < second.span
    spans = {(a, b) for a, b, _text in sc._source_clause_spans(text, branches=())}
    assert {r.span for t in (first, second) for r in t.rows} <= spans
    assert {first.columns, second.columns} <= spans


def lines(*edits):
    text = LAW
    for old, new in edits:
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


@pytest.mark.parametrize(
    "text",
    [
        # Other heads, or none.
        "".join(LINES),
        lines((HEADS, "\n")),
        lines(("taxable income is:", "net income is:")),
        lines(("The tax is:", "The credit is:")),
        lines(("The tax is: |", "The tax is: | Note |")),
        lines(("| ---------- | ---------- |\n", "")),
        lines(("| ---------- |\n", "| ---------- | --- |\n")),
        lines(("| If taxable", "x | If taxable")),
        # A line that is no whole row, wherever it stands.
        lines((LINES[0], "| Widows | none |\n" + LINES[0])),
        lines((LINES[2], "| Widows | none |\n" + LINES[2])),
        LAW + "| Widows | none |\n",
        lines((LINES[2], "\n" + LINES[2])),
        lines(("| Over $4,000", "> Over $4,000")),
        lines((LINES[3], "")),
        lines((LINES[0], "")),
        # Words that go on.
        lines(("over $9,000. |", "over $9,000, but not more than $5,000. |")),
        lines(("over $9,000. |", "over $9,000 |")),
        lines(("over $9,000. |", "over $9,000. | twice")),
        lines(("over $9,000. |", "over $9,000. | Widows |")),
        lines(("over $9,000. |", "over $9,000.50. |")),
        lines(("of taxable income.", "of taxable income of the spouse.")),
        LAW + "less the credit under section 27.",
        LAW + "\n(half of it for a spouse)",
        LAW + "(b)half of it for a spouse",
        LAW.rstrip("\n") + "*(b) Potters",
        LAW + "; half of it for a spouse",
        # No other check asks for the text of a lone `(ii)`.
        LAW + "(ii) half of it for a spouse",
        LAW + "a. less the credit under section 27",
        LAW + " | Widows | none |",
        LAW + "\n| Widows | none |",
        LAW + "\nThe tax is due in May.",
        LAW + ", but not more than $5,000",
        # Another print of a row.
        lines(("$700, plus", "$700 plus")),
        lines(("30% of", "30.5% of")),
        lines(("Over $4,000 but", "over $4,000 but")),
        # Numbers that don't add up.
        lines(("$700,", "$701,")),
        lines(("excess over $4,000", "excess over $4,001")),
        lines(("not over $4,000", "not over $4,001")),
        lines(("40%", "30%")),
    ],
)
def test_no_other_table_is_read(text):
    assert len(schedules(LAW)) == 1 and not schedules(text)


@pytest.mark.parametrize("after", ["", "\n(b) Potters", "\n(12) Potters"])
def test_what_may_follow(after):
    assert len(schedules(LAW + after)) == len(schedules(LAW.rstrip("\n") + after)) == 1


def test_the_two_printed_forms_on_one_page():
    paper = (
        "If Taxable Income Is: The Tax Is: Not over $100 10% of the taxable income "
        "Over $100 but not over $200 $10 plus 20% of the excess over $100 "
        "Over $200 $30 plus 30% of the excess over $200"
    )
    for text in (f"{LAW}\n(b) {paper}", f"{paper}\n{LAW}"):
        found = schedules(text)
        assert len(found) == 2 and found[0].span < found[1].span


@pytest.mark.parametrize(
    "unit", [HEADS, HEADS + LINES[0], TABLE + "(b) Potters\n", "| --- "]
)
def test_the_reader_takes_time_in_proportion_to_the_text(unit):
    text = unit * (200_000 // len(unit))
    start = time.process_time()
    found = schedules(text)
    assert time.process_time() - start < 5
    assert len(found) == text.count(TABLE)
