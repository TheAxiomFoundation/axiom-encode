"""Invented test modules only. The printed example is generated from bracket values."""

import time
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.bracket_schedule_rows import schedules
from tests.test_source_completeness_bare_markers import CITATION, _analyze, _source_rule

COMMON = [
    (12800, 0, 10),
    (52025, 1280, 12),
    (109125, 5987, 22),
    (208325, 18549, 24),
    (264550, 42357, 32),
]
# The first table starts on the page before: its first row isn't printed here.
TABLES = [
    [*COMMON, (661375, 60349, 35), (None, 199237.75, 37)],
    [*COMMON, (396825, 60349, 35), (None, 106645.25, 37)],
    [(3400, 0, 10), (12100, 340, 24), (16500, 2428, 35), (None, 3968, 37)],
]
HEADINGS = [
    "",
    "TABLE 4 - Section 1(j)(2)(D) – Married Individuals Filing Separate Returns",
    "TABLE 5 - Section 1(j)(2)(E) – Estates and Trusts",
]
NAMES = ["tax_table_3", "tax_married_filing_separately", "tax_estates_and_trusts"]
X = "taxable_income"


def bands(i):
    low = 0
    for high, base, rate in TABLES[i]:
        yield low, high, base, rate
        low = high


def row_text(low, high, base, rate, cents):
    if not low:
        return f"Not over ${high:,} {rate}% of the taxable income"
    limit = f"but not over ${high:,} " if high else ""
    money = f"{base:,.2f}" if cents else f"{base:,}"
    return f"Over ${low:,} {limit}${money} plus {rate}% of the excess over ${low:,}"


ROWS = [[row_text(*band, i < 2) for band in bands(i)] for i in range(3)]


def tax(i, value):
    for low, high, base, rate in bands(i):
        if high is None or value <= high:
            exact = Decimal(str(base)) + Decimal(rate) * (value - low) / 100
            return int(exact) if exact == int(exact) else float(exact)


def parameter(name, dtype="Money", **version):
    rule = _source_rule(name, None, "unused", dtype=dtype)
    del rule["metadata"]
    return {**rule, "kind": "parameter", "versions": [version]}


def chain(i, x=X):
    """Conditions from the top row down, with the numbers in the formula."""
    formula = ""
    for low, _high, base, rate in bands(i):
        leaf = f"{base} + {rate / 100} * ({x} - {low})" if low else f"0.1 * {x}"
        formula = f"if {x} - {low} > 0: {leaf} else: {formula}" if low else leaf
    return formula, []


def named(i, x=X):
    """Conditions from the bottom row up, over a named parameter per number."""
    extra, parts = [], []
    for n, (low, high, base, rate) in enumerate(bands(i)):
        extra.append(parameter(f"rate_{i}_{n}", "Rate", formula=str(rate / 100)))
        extra.append(parameter(f"base_{i}_{n}", formula=str(base)))
        if high:
            extra.append(parameter(f"upper_{i}_{n}", formula=str(high)))
        excess = f"({x} - upper_{i}_{n - 1})" if n else x
        parts.append(f"base_{i}_{n} + rate_{i}_{n} * {excess}")
    formula = parts.pop()
    while parts:
        n = len(parts) - 1
        formula = f"if {x} <= upper_{i}_{n}: {parts.pop()} else: {formula}"
    return formula, extra


def summed(i, x=X):
    """A sum over the brackets, over named parameters."""
    _formula, extra = named(i)
    parts = []
    for n, (low, high, _base, _rate) in enumerate(bands(i)):
        top = f"min({x}, upper_{i}_{n})" if high else x
        parts.append(
            f"rate_{i}_{n} * max(0, {top} - upper_{i}_{n - 1})"
            if n
            else f"rate_{i}_{n} * {top}"
        )
    return " + ".join(parts), [r for r in extra if not r["name"].startswith("base")]


def keyed(i, x=X):
    """A bracket number and tables keyed by it, as the encoder writes them."""
    rows = list(enumerate(bands(i)))
    formula = str(len(rows) - 1)
    for n, (_low, high, _base, _rate) in reversed(rows[:-1]):
        formula = f"if {x} <= upper_{i}[{n}]: {n} else: {formula}"
    return f"base_{i}[band_{i}] + rate_{i}[band_{i}] * ({x} - lower_{i}[band_{i}])", [
        parameter(f"lower_{i}", values={n: b[0] for n, b in rows}),
        parameter(f"upper_{i}", values={n: b[1] for n, b in rows if b[1]}),
        parameter(f"base_{i}", values={n: b[2] for n, b in rows}),
        parameter(f"rate_{i}", "Rate", values={n: b[3] / 100 for n, b in rows}),
        _source_rule(f"band_{i}", formula, HEADINGS[i] or ROWS[i][-1], dtype="Integer"),
    ]


def example(sep=" ", form=chain):
    lines, rules, cases = [], [], []
    for i, name in enumerate(NAMES):
        if i:
            lines.append(HEADINGS[i] + " If Taxable Income Is: The Tax Is:")
        lines += ROWS[i][not i :]
        formula, extra = form(i)
        rules.append(
            _source_rule(name, formula, HEADINGS[i] or ROWS[i][-1], dtype="Money")
        )
        rules += extra
        for n, (low, high, _base, _rate) in enumerate(bands(i)):
            for value in [high, low + 100] if high else [low + 100]:
                band = {f"band_{i}": n} if form is keyed else {}
                cases.append(
                    {"input": {X: value}, "output": {name: tax(i, value), **band}}
                )
    return sep.join(lines), module(rules), cases


def module(rules, **inputs):
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [{"name": n, "dtype": t} for n, t in {X: "Money", **inputs}.items()],
        "rules": rules,
    }


def rule_of(payload, i):
    return next(r for r in payload["rules"] if r["name"] == NAMES[i])


def findings(source, payload, cases):
    """Every finding but those that ask for a name for each number."""
    return [
        s
        for s in _analyze(source, payload, cases).issues
        if "[complete-source-unit:numeric-recall]" not in s
    ]


def tables_refused(source, payload, cases):
    """The tables with a row that no case shows."""
    starts = [0, *(source.index(h) for h in HEADINGS[1:])]
    refused = set()
    for issue in findings(source, payload, cases):
        if "(characters " in issue:
            start = int(issue.split("(characters ")[1].split(":")[0])
            refused.add(sum(start >= s for s in starts) - 1)
    return refused


@pytest.mark.parametrize("form", [chain, named, summed, keyed])
@pytest.mark.parametrize("sep", [" ", "\n"])
def test_page(sep, form):
    parts = example(sep, form)
    assert not findings(*parts)
    if form in (named, keyed):
        assert not _analyze(*parts).issues


def test_column_heads_without_a_title():
    source, payload, cases = example()
    assert not findings("If Taxable Income Is: The Tax Is: " + source, payload, cases)


@pytest.mark.parametrize("place", ["before", "in the title", "after"])
@pytest.mark.parametrize(
    "sentence",
    [
        "The tax is reduced by 5 percent of wages.",
        "If the taxpayer is blind, no tax is due.",
    ],
)
def test_other_text_keeps_its_findings(place, sentence):
    source, payload, cases = example()
    where = {
        "before": source.index(" TABLE 5"),
        "in the title": source.rindex(" If Taxable"),
        "after": len(source),
    }[place]
    text = f"{source[:where]} {sentence}{source[where:]}"
    if place == "in the title":
        atom = rule_of(payload, 2)["metadata"]["proof"]["atoms"][0]
        atom["source"]["excerpt"] += f" {sentence}"
    assert findings(text, payload, cases)


def test_dates_and_absolute_names():
    source, payload, cases = example(form=keyed)
    for rule in payload["rules"]:
        rule["versions"][0]["effective_from"] = "2027-01-01"
        rule["versions"][0]["effective_to"] = "2027-12-31"
    for case in cases:
        case["period"] = "2027-06-01"
        case["input"] = {
            f"us:policies/x#input.{k}": v for k, v in case["input"].items()
        }
        case["output"] = {f"us:policies/x#{k}": v for k, v in case["output"].items()}
    assert not findings(source, payload, cases)


def test_a_quote_that_starts_with_a_row_of_two_tables():
    source, payload, cases = example()
    atom = rule_of(payload, 0)["metadata"]["proof"]["atoms"][0]
    # The first of these rows is in table 4 too, the second isn't.
    atom["source"]["excerpt"] = " ".join(ROWS[0][4:6])
    assert not findings(source, payload, cases)


@pytest.mark.parametrize(
    "change",
    [
        "omit",
        "rate",
        "base",
        "coincidence",
        "bound",
        "absent",
        "shared",
        "range",
        "result",
        "version",
        "both",
        "fee",
        "second income",
        "another page",
        "point",
        "named point",
        "gap",
        "capped",
        "case",
        "extended",
        "zero below",
        "clamped below",
        "flat below",
        "negative below",
    ],
)
def test_refuse(change):
    source, payload, cases = example()
    rules = payload["rules"]
    first = rules[0]
    atom = first["metadata"]["proof"]["atoms"][0]
    version = first["versions"][0]
    formula = version["formula"]
    mine = [case for case in cases if NAMES[0] in case["output"]]
    edits = {
        "rate": ("0.12", "0.13"),
        "base": ("1280 +", "1281 +"),
        "bound": ("52025", "52026"),
        "extended": (f"else: 0.1 * {X}", "else: 0"),
        "zero below": (f"else: 0.1 * {X}", "else: 0"),
        # The first printed row runs on below its bound, and never below zero.
        "clamped below": (
            f"else: 0.1 * {X}",
            f"else: max(0, 1280 + 0.12 * ({X} - 12800))",
        ),
        "flat below": (f"else: 0.1 * {X}", "else: 1280"),
        "negative below": (f"else: 0.1 * {X}", f"else: 1280 + 0.11 * ({X} - 12800)"),
    }
    if change in edits:
        version["formula"] = formula.replace(*edits[change], 1)
    if change == "extended":
        # The first printed row runs on below its own lower bound.
        version["formula"] = version["formula"].replace(
            f"if {X} - 12800 > 0:", f"if {X} > 0:"
        )
    elif change == "coincidence":
        # The wrong rate and base cancel at the only interior case.
        version["formula"] = formula.replace("1280 + 0.12", "1279 + 0.13")
        cases[:] = [c for c in cases if c["input"][X] != 52025 or c not in mine]
    elif change == "omit":
        version["formula"] = formula.replace(f"1280 + 0.12 * ({X} - 12800)", "0")
    elif change == "absent":
        rules.pop(0)
    elif change == "shared":
        atom["source"]["excerpt"] = " ".join(ROWS[0][1:5])
    elif change == "version":
        atom["path"] = "versions[1].formula"
    elif change == "both":
        first["metadata"]["proof"]["atoms"].append(
            rules[1]["metadata"]["proof"]["atoms"][0]
        )
    elif change == "range":
        cases[:] = [
            c for c in cases if c not in mine or not 12800 < c["input"][X] <= 52025
        ]
    elif change == "result":
        for case in mine:
            case["output"][NAMES[0]] += 1
    elif change in ("fee", "second income"):
        # Every case leaves the other amount at zero.
        other = "fee" if change == "fee" else f"{X}_amount"
        payload["inputs"].append({"name": other, "dtype": "Money"})
        version["formula"] = f"{other} + ({formula})"
        for case in cases:
            case["input"][other] = 0
    elif change == "another page":
        atom["source"]["corpus_citation_path"] += "a"
    elif change == "point":
        # No case shows this one income.
        version["formula"] = f"if {X} == 70001: 0 else: {formula}"
    elif change == "named point":
        rules.append(parameter("odd", formula="70001"))
        version["formula"] = f"if {X} == odd: 0 else: {formula}"
    elif change == "gap":
        # No tax between two computed numbers, 20,000 and 40,000.
        gap = f"max(0, {X} - 5 * 4000) * max(0, 10 * 4000 - {X}) > 0"
        version["formula"] = f"if {gap}: 0 else: {formula}"
    elif change == "capped":
        version["formula"] = formula.replace(X, f"min({X}, 1000 * 1000)")
    elif change == "case":
        # The bound 2 * 35,000 is no number of the formula, but a case shows it.
        version["formula"] = f"if {X} == 2 * 35000: 0 else: {formula}"
        cases.append({"input": {X: 70000}, "output": {NAMES[0]: 0}})
    # A rule named for table 3 that also quotes table 4 contradicts that title.
    refused = {1} if change == "both" else {0}
    assert tables_refused(source, payload, cases) == refused
    if change == "shared":
        assert any("$661,375" in s for s in findings(source, payload, cases))


@pytest.mark.parametrize("change", ["rate", "missing cell"])
def test_refuse_keyed_table(change):
    source, payload, cases = example(form=keyed)
    table = next(r for r in payload["rules"] if r["name"] == "rate_1")
    values = table["versions"][0]["values"]
    if change == "rate":
        values[5] = 0.36
    else:
        del values[5]
    assert tables_refused(source, payload, cases) == {1}


@pytest.mark.parametrize("value", [12800, 52025, 661375])
def test_boundary_belongs_to_its_table(value):
    source, payload, cases = example()
    cases = [c for c in cases if c["input"][X] != value or NAMES[0] not in c["output"]]
    (issue,) = findings(source, payload, cases)
    assert "boundary input" in issue and f"={value}" in issue


def test_a_dollar_above_the_first_bound_is_not_the_bound():
    """Unless the rule has no result at the bound, as in the next test."""
    source, payload, cases = example()
    cases = [c for c in cases if c["input"][X] != 12800 or NAMES[0] not in c["output"]]
    cases.append({"input": {X: 12801}, "output": {NAMES[0]: 1280.12}})
    (issue,) = findings(source, payload, cases)
    assert "boundary input" in issue and "=12800" in issue


def test_continued_table_without_a_result_below_its_first_row():
    source, payload, cases = example()
    rule = rule_of(payload, 0)
    formula = rule["versions"][0]["formula"].replace(f"else: 0.1 * {X}", "else: 0")
    rule["versions"][0]["formula"] = (
        f"match (if {X} > 12800: true else: false):\n    true => {formula}"
    )
    cases = [c for c in cases if c["input"][X] > 12800 or NAMES[0] not in c["output"]]
    cases.append({"input": {X: 12800}, "output": {NAMES[0]: None}})
    # A case 100 above the bound doesn't show where the row starts.
    (issue,) = findings(source, payload, cases)
    assert "boundary input" in issue and "=12800" in issue
    cases.append({"input": {X: 12801}, "output": {NAMES[0]: 1280.12}})
    assert not findings(source, payload, cases)


@pytest.mark.parametrize(
    "name",
    [
        "prior_year_taxable_income",
        "gross_income",
        "wages",
        "count_of_dependents",
        "tax_on_taxable_income",
        "taxable_income_of_estate",
    ],
)
def test_refuse_another_amount(name):
    source, payload, cases = example()
    for rule in payload["rules"]:
        rule["versions"][0]["formula"] = rule["versions"][0]["formula"].replace(X, name)
    payload["inputs"][0]["name"] = name
    for case in cases:
        case["input"] = {name: case["input"][X]}
    assert tables_refused(source, payload, cases) == {0, 1, 2}


@pytest.mark.parametrize(
    ("i", "name", "refused"),
    [
        (2, "child_tax_credit", True),
        (2, "tax_withheld_on_wages", True),
        (2, "allowance", True),
        (2, "section_1_e_amount", True),
        (2, "tax_married_filing_separately_2", True),
        (2, "tax_single_filers", True),
        (2, "table_4_tax", True),
        (0, "tax_on_estates_and_trusts_2", True),
        (0, "tax_unmarried_individuals", True),
        (0, "table_4_tax", True),
        (2, "tax_mfs", True),
        (2, "income_tax_after_credits", True),
        (1, "tax_mfs", False),
        (2, "table_5_tax_on_taxable_income_before_credits", False),
        (0, "table_3_tax_on_taxable_income_over_12800", False),
    ],
)
def test_output_name(i, name, refused):
    source, payload, cases = example()
    rule_of(payload, i)["name"] = name
    for case in cases:
        case["output"] = {
            name if k == NAMES[i] else k: v for k, v in case["output"].items()
        }
    assert tables_refused(source, payload, cases) == ({i} if refused else set())


@pytest.mark.parametrize(
    ("name", "refused"),
    [("tax_unmarried_individuals", False), ("tax_heads_of_households", True)],
)
def test_a_title_that_leaves_taxpayers_out(monkeypatch, name, refused):
    """The taxpayers after `other than` have a table of their own."""
    title = (
        "TABLE 5 - Section 1(j)(2)(C) – Unmarried Individuals (other than Surviving "
        "Spouses and Heads of Households)"
    )
    monkeypatch.setattr(f"{__name__}.HEADINGS", [*HEADINGS[:2], title])
    monkeypatch.setattr(f"{__name__}.NAMES", [*NAMES[:2], name])
    parts = example()
    assert tables_refused(*parts) == ({2} if refused else set())
    assert refused or not findings(*parts)


def test_a_condition_that_quotes_the_title_is_no_tax():
    source, payload, cases = example()
    name = "tax_return_is_for_estate_or_trust"
    payload["rules"].append(_source_rule(name, "form == 1041", HEADINGS[2]))
    payload["inputs"].append({"name": "form", "dtype": "Integer"})
    cases.append({"input": {"form": 1041}, "output": {name: True}})
    assert tables_refused(source, payload, cases) == set()


@pytest.mark.parametrize("minor_units", [0, 2])
def test_the_table_states_no_rounding(minor_units):
    source, payload, cases = example()
    payload["units"] = [{"name": "USD", "kind": "currency", "minor_units": minor_units}]
    # Every case of this table has a whole number of dollars as its tax.
    rule_of(payload, 2).update(unit="USD", rounding="half_up")
    assert tables_refused(source, payload, cases) == {2}


def gate(payload, cases, i, condition, *inputs, formula="if {}: {} else: 0"):
    version = rule_of(payload, i)["versions"][0]
    version["formula"] = formula.format(condition, version["formula"])
    payload["inputs"] += [{"name": n, "dtype": "Bool"} for n in inputs]


@pytest.mark.parametrize(
    ("condition", "value", "formula", "refused"),
    [
        ("is_estate_or_trust", True, "match {}:\n    true => {}", False),
        ("is_estate_or_trust", True, "if {}: {} else: 0", False),
        ("is_estate_or_trust", True, "if {}: {} else: 0  # not an estate", False),
        ("is_married_filing_separately", True, "if {}: {} else: 0", True),
        ("is_estate", True, "if {}: {} else: 0", True),
        ("is_blind", False, "if {}: 0 else: {}", True),
        ("is_estate_or_trust", False, "if {}: 0 else: {}", True),
        # Everyone but another table's taxpayers isn't what this title says.
        ("is_married_filing_separately", False, "if {}: 0 else: {}", True),
        ("is_estate_or_trust", True, "if {0}: {1} else: 0.1 * " + X, True),
    ],
)
def test_condition(condition, value, formula, refused):
    """Only the taxpayers that the title names can decide that a table applies."""
    source, payload, cases = example()
    gate(payload, cases, 2, condition, condition, formula=formula)
    for case in cases:
        case["input"][condition] = value
    assert tables_refused(source, payload, cases) == ({2} if refused else set())
    if condition == "is_married_filing_separately":
        issues = findings(source, payload, cases)
        assert any("by a condition that its title names" in s for s in issues)


def test_a_condition_for_a_table_without_a_title():
    source, payload, cases = example()
    gate(payload, cases, 0, "is_filer", "is_filer")
    for case in cases:
        case["input"]["is_filer"] = True
    assert tables_refused(source, payload, cases) == {0}


def test_a_case_without_the_condition_shows_nothing():
    source, payload, cases = example()
    name = "is_estate_or_trust"
    gate(payload, cases, 2, name, name)
    for case in cases:
        inside = NAMES[2] in case["output"] and 3400 < case["input"][X] <= 12100
        # The engine would refuse these two cases: the rule gives 0 there.
        case["input"][name] = not inside
    assert tables_refused(source, payload, cases) == {2}


def test_a_version_that_reads_another_input():
    source, payload, cases = example()
    rule = rule_of(payload, 2)
    formula = rule["versions"][0]["formula"]
    rule["versions"] = [
        {
            "effective_from": "2026-01-01",
            "effective_to": "2026-12-31",
            "formula": formula,
        },
        {"effective_from": "2027-01-01", "formula": f"fee + ({formula})"},
    ]
    atoms = rule["metadata"]["proof"]["atoms"]
    atoms.append({**atoms[0], "path": "versions[1].formula"})
    payload["inputs"].append({"name": "fee", "dtype": "Money"})
    for case in cases:
        case["period"] = "2026-06-01"
    later = {"input": {X: 100, "fee": 0}, "output": {NAMES[2]: 10}}
    cases.append({**later, "period": "2027-06-01"})
    assert tables_refused(source, payload, cases) == {2}


@pytest.mark.parametrize(
    "change", [None, "proof", "branch", "together", "exchanged", "default", "number"]
)
def test_one_rule_for_two_tables(change):
    source, payload, cases = example()
    second, third = rule_of(payload, 1), rule_of(payload, 2)
    payload["rules"].remove(third)
    second["name"] = "income_tax"
    a, b = "is_married_filing_separately", "is_estate_or_trust"
    if change == "number":
        a, b = "filing_status == 2", "filing_status == 5"
    if change == "exchanged":
        a, b = b, a
    formulas = [r["versions"][0]["formula"] for r in (second, third)]
    second["versions"][0]["formula"] = (
        f"if {a}: {formulas[0]} else: {formulas[1]}"
        if change == "default"
        else f"if {a}: {formulas[0]} else: if {b}: {formulas[1]} else: 0"
    )
    if change != "proof":
        second["metadata"]["proof"]["atoms"] += third["metadata"]["proof"]["atoms"]
    kept = []
    for case in cases:
        for i in (1, 2):
            if NAMES[i] in case["output"]:
                case["output"] = {"income_tax": case["output"][NAMES[i]]}
                case["input"].update(
                    {a: i == 1, b: i == 2}
                    if change != "number"
                    else {"filing_status": 2 if i == 1 else 5}
                )
                if change == "together" and 3400 < case["input"][X] <= 12100:
                    # The rule gives the first table's tax here.
                    case["input"][a] = True
                if change == "branch" and i == 2:
                    break
        else:
            kept.append(case)
    refused = tables_refused(source, payload, kept)
    assert (
        refused
        == {
            None: set(),
            "proof": {2},
            "branch": {2},
            "together": {2},
            "exchanged": {1, 2},
            "default": {1, 2},
            "number": {1, 2},
        }[change]
    )


@pytest.mark.parametrize("split", ["rules", "versions"])
def test_half_right_twice_is_not_right(split):
    source, payload, cases = example()
    rule = rule_of(payload, 2)
    formula = rule["versions"][0]["formula"]
    halves = [formula.replace("0.24", "0.25"), formula.replace("0.35", "0.36")]
    cases = [c for c in cases if NAMES[2] not in c["output"]]
    values = [3400, 100, 12100, 3500, 16500, 12200, 16600]
    for n, wrong in enumerate([(3400, 12100), (12100, 16500)]):
        name = NAMES[2] + "_again" * (n if split == "rules" else 0)
        for value in values:
            off = Decimal(value - wrong[0]) / 100 if wrong[0] < value <= wrong[1] else 0
            case = {"input": {X: value}, "output": {name: float(tax(2, value) + off)}}
            if split == "versions":
                case["period"] = f"202{6 + n}-06-01"
            cases.append(case)
    if split == "rules":
        rule["versions"][0]["formula"] = halves[0]
        payload["rules"].append(
            _source_rule(NAMES[2] + "_again", halves[1], HEADINGS[2], dtype="Money")
        )
    else:
        rule["versions"] = [
            {
                "effective_from": f"202{6 + n}-01-01",
                "effective_to": f"202{6 + n}-12-31",
                "formula": f,
            }
            for n, f in enumerate(halves)
        ]
        atoms = rule["metadata"]["proof"]["atoms"]
        atoms.append({**atoms[0], "path": "versions[1].formula"})
    assert tables_refused(source, payload, cases) == {2}


@pytest.mark.parametrize("formula", [f"0.1 * {X}", "if is_estate_or_trust: 10 else: 0"])
def test_a_second_rule_gives_other_amounts(formula):
    source, payload, cases = example()
    wrong = _source_rule(
        "tax_estates_and_trusts_again", formula, HEADINGS[2], dtype="Money"
    )
    payload["rules"].append(wrong)
    payload["inputs"].append({"name": "is_estate_or_trust", "dtype": "Bool"})
    given = {X: 100, "is_estate_or_trust": True}
    cases.append({"input": given, "output": {wrong["name"]: 10}})
    assert tables_refused(source, payload, cases) == {2}


OTHER = "amount_taxed_under_section_1_h_1_A"


@pytest.mark.parametrize(
    ("name", "x", "table", "wrong"),
    [
        # The refused draft of page 6 has this second result.
        ("tax_on_amount_taxed_under_section_1_h_1_A", OTHER, 2, False),
        ("tax_on_amount_taxed_under_section_1_h_1_A", OTHER, 1, True),
        ("tax_on_amount_taxed_under_section_1_h_1_A", OTHER, None, True),
        ("tax_estates_and_trusts_final_year", X, 1, True),
        # Its row is chosen by the income, not by its own amount.
        ("tax_on_amount_taxed_under_section_1_h_1_A", OTHER, "mixed", True),
    ],
)
def test_a_second_result_follows_the_table_too(name, x, table, wrong):
    source, payload, cases = example()
    formula = chain(table if table in (1, 2) else 2, x)[0]
    if table is None:
        formula = formula.replace("0.24", "0.25")
    if table == "mixed":
        formula = formula.replace(f"if {OTHER}", f"if {X}")
    # On its own amount it has to quote and follow a table for its taxpayers.
    quote = HEADINGS[1 if x == X else 2]
    payload["rules"].append(_source_rule(name, formula, quote, dtype="Money"))
    payload["inputs"].append({"name": OTHER, "dtype": "Money"})
    cases.append({"input": {X: 100, x: 100}, "output": {name: 10}})
    refused = {1 if x == X else 2} if wrong else set()
    assert tables_refused(source, payload, cases) == refused


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (" <= upper_2_0:", " < upper_2_0 + 1:"),
        (" <= upper_2_0:", " <= upper_2_0 - 1:"),
        (X, f"floor({X})"),
    ],
)
def test_a_row_starts_a_cent_above_the_bound(old, new):
    source, payload, cases = example(form=named)
    version = rule_of(payload, 2)["versions"][0]
    version["formula"] = version["formula"].replace(old, new)
    assert tables_refused(source, payload, cases) == {2}


def test_a_condition_that_reads_the_income():
    source, payload, cases = example()
    name = "is_estate_or_trust"
    gate(payload, cases, 2, name)
    formula = f"files and {X} <= 14300 * 2"
    payload["rules"].append(_source_rule(name, formula, "unused", dtype="Judgment"))
    payload["inputs"].append({"name": "files", "dtype": "Bool"})
    for case in cases:
        if NAMES[2] in case["output"]:
            case["input"]["files"] = True
            case["output"][name] = True
    assert tables_refused(source, payload, cases) == {2}


def test_text_that_a_damaged_table_repeats_identifies_nothing():
    source, payload, cases = example()
    damaged = " ".join(ROWS[0][4:]).replace("$60,349.00", "$60,350.00")
    assert not schedules(damaged)
    assert not findings(source, payload, cases)
    refused = tables_refused(f"{source} {damaged}", payload, cases)
    assert 0 in refused and 1 not in refused


def test_part_of_a_row_proves_nothing():
    source, payload, cases = example()
    atom = payload["rules"][0]["metadata"]["proof"]["atoms"][0]
    atom["source"]["excerpt"] = "plus 37% of the excess over $661,375"
    assert tables_refused(source, payload, cases) == {0}


@pytest.mark.parametrize("wrong", [False, True])
def test_a_quote_that_starts_before_the_rows(wrong):
    source, payload, cases = example()
    name, quote = NAMES[2], source[source.rindex("If Taxable") :]
    if wrong:
        # A second rule beside the right one doesn't escape by a longer quote.
        name += "_again"
        payload["rules"].append(_source_rule(name, f"0.1 * {X}", quote, dtype="Money"))
        cases.append({"input": {X: 100}, "output": {name: 10}})
    else:
        atom = rule_of(payload, 2)["metadata"]["proof"]["atoms"][0]
        atom["source"]["excerpt"] = quote
    assert tables_refused(source, payload, cases) == ({2} if wrong else set())


@pytest.mark.parametrize(
    ("i", "formula"),
    [
        # It leaves out another table's taxpayers instead of choosing its own.
        (1, f"if is_estate_or_trust: 0 else: 0.1 * {X}"),
        # No case runs its wrong part.
        (2, f"if is_estate_or_trust: 0.1 * {X} else: 0"),
    ],
)
def test_a_second_rule_that_no_case_ties_to_the_table(i, formula):
    source, payload, cases = example()
    name = "income_tax_again"
    payload["rules"].append(_source_rule(name, formula, HEADINGS[i], dtype="Money"))
    payload["inputs"].append({"name": "is_estate_or_trust", "dtype": "Bool"})
    given = {X: 100, "is_estate_or_trust": False}
    cases.append({"input": given, "output": {name: 10 if i == 1 else 0}})
    assert tables_refused(source, payload, cases) == {i}


@pytest.mark.parametrize("later_case", [False, True])
def test_a_version_that_quotes_the_table_needs_a_case(later_case):
    source, payload, cases = example()
    rule = rule_of(payload, 2)
    formula = rule["versions"][0]["formula"]
    rule["versions"] = [
        {
            "effective_from": "2026-01-01",
            "effective_to": "2026-12-31",
            "formula": formula,
        },
        {"effective_from": "2027-01-01", "formula": formula},
    ]
    atoms = rule["metadata"]["proof"]["atoms"]
    atoms.append({**atoms[0], "path": "versions[1].formula"})
    for case in cases:
        case["period"] = "2026-06-01"
    if later_case:
        later = {"input": {X: 100}, "output": {NAMES[2]: 10}}
        cases.append({**later, "period": "2027-06-01"})
    assert tables_refused(source, payload, cases) == (set() if later_case else {2})


@pytest.mark.parametrize(
    ("below", "refused"),
    [("340", True), (f"0.1 * (0 - {X})", True), ("0", False), (f"0.1 * {X}", False)],
)
def test_no_tax_on_an_income_below_zero(below, refused):
    source, payload, cases = example()
    version = rule_of(payload, 2)["versions"][0]
    version["formula"] = f"if {X} < 0: {below} else: {version['formula']}"
    assert tables_refused(source, payload, cases) == ({2} if refused else set())


def test_a_quote_of_two_tables_names_both():
    source, payload, cases = example()
    quote = source[source.index(HEADINGS[1]) :]
    a, b = "is_married_filing_separately", "is_estate_or_trust"
    tables = [chain(2)[0], chain(1)[0]]
    formula = f"if {a}: {tables[0]} else: if {b}: {tables[1]} else: 0"
    payload["rules"].append(_source_rule("income_tax", formula, quote, dtype="Money"))
    payload["inputs"] += [{"name": n, "dtype": "Bool"} for n in (a, b)]
    for i in (1, 2):
        given = {X: 100_000, a: i == 1, b: i == 2}
        cases.append({"input": given, "output": {"income_tax": tax(3 - i, 100_000)}})
    assert tables_refused(source, payload, cases) == {1, 2}


@pytest.mark.parametrize("warning", [False, True])
@pytest.mark.parametrize("name", ["tax_estates_and_trusts", "section_1_e_amount"])
def test_what_the_ordinary_reading_accepts_stays_accepted(monkeypatch, name, warning):
    """On a page with one table, the largest of its rows' lines is the tax."""
    source, payload, cases = example()
    formula = f"rate_2_0 * {X}"
    for n in range(1, len(TABLES[2])):
        line = f"base_2_{n} + rate_2_{n} * ({X} - upper_2_{n - 1})"
        formula = f"max({formula}, {line})"
    payload["rules"] = [
        _source_rule(name, formula, "24% of the excess", dtype="Money"),
        *(r for r in named(2)[1] if r["name"] != "base_2_0"),
    ]
    cases = [
        {**c, "output": {name: c["output"][NAMES[2]]}}
        for c in cases
        if NAMES[2] in c["output"]
    ]
    if warning:
        read = sc._analyze_rulespec_payload
        found = ValidationIssue(
            "w", check=sc.CHECK_SOURCE_EXPLICIT_CONDITIONS_COLLAPSED
        )

        def with_warning(*args, **kwargs):
            analysis = read(*args, **kwargs)
            return replace(analysis, issues=(*analysis.issues, found))

        monkeypatch.setattr(sc, "_analyze_rulespec_payload", with_warning)
    issues = findings(source[source.index("TABLE 5") :], payload, cases)
    assert issues == (["w"] if warning else [])


def test_no_table_names_the_amount():
    """A continued table alone doesn't say what `over $12,800` measures."""
    source, payload, cases = example()
    source = source[: source.index(" TABLE 4")]
    payload["rules"] = payload["rules"][:1]
    cases = [c for c in cases if NAMES[0] in c["output"]]
    issues = findings(source, payload, cases)
    assert len(schedules(source)) == 1
    assert any("names its amount" in s for s in issues)


def test_the_finding_says_what_is_wrong():
    source, payload, cases = example()
    rule = rule_of(payload, 2)
    # Rules that quote the table for another purpose come first.
    for n in range(3):
        start = _source_rule(f"start_{n}", "3400", HEADINGS[2], dtype="Money")
        payload["rules"].insert(0, start)
        cases.append({"input": {X: 100}, "output": {f"start_{n}": 3400}})
    rule["versions"][0]["formula"] = rule["versions"][0]["formula"].replace(
        "0.24", "0.25"
    )
    issues = findings(source, payload, cases)
    assert any(
        "`tax_estates_and_trusts` gives 482 at `taxable_income` 3968, where the "
        "table gives 476.32" in s
        for s in issues
    )


@pytest.mark.parametrize(
    "junk",
    [
        "abc",
        None,
        True,
        [1],
        {"a": 1},
        float("nan"),
        float("inf"),
        -1,
        10**40,
        0.005,
        "",
    ],
)
def test_odd_cases_are_only_refused(junk):
    source, payload, cases = example()
    cases = [c for c in cases if NAMES[2] not in c["output"]]
    cases += [
        {"input": {X: junk}, "output": {NAMES[2]: 10}},
        {"input": {X: 100}, "output": {NAMES[2]: junk}},
        {"input": junk, "output": {NAMES[2]: 10}},
        {"input": {X: 100}, "output": {NAMES[2]: 10}, "period": "2027"},
    ]
    assert tables_refused(source, payload, cases) == {2}


def clauses(text):
    return list(sc._source_clause_spans(text, branches=()))


RUN = "Not over $100 10% of the taxable income Over $100 but not over $200 $10 plus 20% of the excess over $100 Over $200 $30 plus 30% of the excess over $200"


@pytest.mark.parametrize(
    "bad",
    [
        RUN.replace("$100", "$101", 1),
        RUN.replace("$100", "$99", 1),
        RUN.replace("$30", "$31"),
        RUN.replace("30%", "19%"),
        RUN.replace("over $200", "over $201", 1),
        RUN[RUN.index("Over") :],
        RUN[:-1] + "1",
        RUN + " " + RUN,
        RUN.replace("Over $200 $30", "Over $200 but not over $300 $30"),
        RUN.replace("not over $200", "not over $100")
        .replace("Over $200 $30", "Over $100 $10")
        .replace("over $200", "over $100"),
        "Allotments by household size 1 $20 2 $40 3 $60",
        "$500, $1,000 or $1,500, plus 5 percent of the excess over $2,000",
        "Income limits by household size 1 $100 2 $200 3 $300",
    ],
)
def test_no_split(bad):
    text = f"Consider {bad}\nHere."
    assert clauses(text) == [(0, len(text), text)]


def test_prose():
    text = f"Consider {RUN}\nHere."
    parts = clauses(text)
    assert len(parts) == 5
    assert parts[0][2] == "Consider" and parts[-1][2] == "Here."
    assert all(text[a:b] == s for a, b, s in parts)


@pytest.mark.parametrize(
    ("after", "read"),
    [
        (", but not more than $5,000", False),
        (" minus $500", False),
        (" less the credit allowed under section 27", False),
        (" (30% for nonresidents)", False),
        ("", True),
        (". Round the tax.", True),
        (" (b) Heads of households", True),
        ("\nii. Heads of households", True),
    ],
)
def test_words_that_run_on_belong_to_the_last_row(after, read):
    assert bool(schedules(RUN + after)) == read


@pytest.mark.parametrize("unit", ["Over $1 ", RUN + "\nOr ", "Over ", "$1 plus 1% "])
def test_reader_takes_time_in_proportion_to_the_text(unit):
    text = unit * (200_000 // len(unit))
    start = time.process_time()
    found = schedules(text)
    assert time.process_time() - start < 5
    assert len(found) == (text.count(RUN))


def test_texts_without_a_schedule_keep_their_clauses(monkeypatch):
    paths = Path("tests/fixtures/us_replay_benchmark").rglob("source.txt")
    # One benchmark case is a page of such tables.
    paths = [path for path in sorted(paths) if "tax-tables" not in path.parent.name]
    texts = [path.read_text() for path in paths]
    assert texts and not any(schedules(text) for text in texts)
    split = [clauses(text) for text in texts]
    monkeypatch.setattr(sc.brackets, "schedules", lambda _text: ())
    assert split == [clauses(text) for text in texts]
