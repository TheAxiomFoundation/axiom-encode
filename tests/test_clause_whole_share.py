"""Reviewed multiplications by a named rate of one."""

import json

import pytest
import yaml

from axiom_encode.harness import clause_readings as cr
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from tests.test_clause_readings import CITE, analyze, entry, install, part, rule

LIMIT = "The net income limit is 100% of the FPL."
ROUNDED = (
    "The maximum allotments must be based on 100% of the cost of the plan "
    "for the preceding June, rounded to the nearest lower dollar increment."
)
MONTHLY = "The limit is 100 percent of the yearly poverty level divided by 12."
CAP = "The net income limit is 100% of the FPL capped by the gross income limit."
BOTH = "The limit is 100% of the FPL and 131% of the other level."
ADD = "The benefit is 100% of the FPL (see the table and add the supplement)."
SUM = "The limit is one hundred percent of the FPL plus $2 and $6."
DIVISION = "The monthly amount is the yearly amount divided by 12."
QUESTION = (
    "Is the printed hundred percent the whole of the thing it stands before, "
    "with nothing added, taken away or capped that the entry leaves out?"
)
UNWITNESSED = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id


def reviewed(clause, *steps, printed="100%", source=None):
    operations = [
        (clause.index(word), word, kind)
        for word, kind in [(printed, "whole_share"), *steps]
    ]
    return entry(
        source or clause,
        part(operations=operations),
        clause=clause,
        extra=[f'Does the formula apply "{s}"?' for s, k in steps if k == "by_review"],
    )


def parameter(name, value, excerpt, *, dtype="Rate", cite=CITE):
    return dict(
        name=name,
        kind="parameter",
        dtype=dtype,
        versions=[dict(effective_from="2020-01-01", formula=str(value))],
        metadata=dict(
            proof=dict(
                atoms=[
                    dict(
                        path="versions[0].formula",
                        kind="amount",
                        source=dict(corpus_citation_path=cite, excerpt=excerpt),
                    )
                ]
            )
        ),
    )


def case(result, *, period="2026", helpers=None, **inputs):
    prefix = sc._rulespec_target_base(CITE) + "#"
    return dict(
        name="limit",
        period=period,
        input={prefix + "input." + k: v for k, v in inputs.items()},
        output={
            prefix + k: v for k, v in dict(amount=result, **(helpers or {})).items()
        },
    )


def issues(source, formula, *cases, share=None, extra=(), excerpts=None):
    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=CITE)),
            rules=[
                share or parameter("share", 1, source),
                *extra,
                rule("amount", formula, *(excerpts or [source])),
            ],
        )
    )
    return analyze(CITE, source, content, list(cases)).issues


@pytest.mark.parametrize("printed, value", [("100%", 1), ("130%", 1.3), ("99%", 0.99)])
def test_findings_without_entry(monkeypatch, printed, value):
    install(monkeypatch)
    text = LIMIT.replace("100%", printed)
    found = issues(
        text,
        "level * share",
        case(100 * value, level=100),
        share=parameter("share", value, text),
    )
    if printed == "100%":
        assert found == (
            "[complete-source-unit:tests] Companion tests do not demonstrate formula branch "
            "source unit formula clause 1 at us/statute/99/777 [source unit]. Exact source "
            "computation (characters 0:40): `The net income limit is 100% of the FPL.`. "
            "The asserted principal formula must execute this source computation in its "
            "legally applicable companion-case period. Observed asserted candidate-case "
            "periods: 2026-01-01. Each formula branch needs distinct executed test "
            "evidence; an internal formula-clause ordinal is not a legal paragraph number.",
        )
    else:
        assert not found


def missing(findings):
    return [issue for issue in findings if issue.check == UNWITNESSED]


@pytest.mark.parametrize(
    "printed",
    [
        "100%",
        "100 %",
        "100 percent",
        "100 PER cent",
        "One Hundred Percent",
        "one hundred per cent",
    ],
)
def test_print_and_review_question(monkeypatch, printed):
    text = LIMIT.replace("100%", printed)
    row = reviewed(text, printed=printed)
    assert cr.questions(row)[-1] == QUESTION
    install(monkeypatch, row)
    assert not issues(text, "level * share", case(120, level=120))
    row["reviewer_must_verify"].remove(QUESTION)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


@pytest.mark.parametrize(
    "text, printed",
    [
        ("100", "100"),
        ("100.5%", "100.5%"),
        ("100.5%", "100"),
        ("100.0%", "100.0%"),
        ("1100%", "100%"),
        ("1.100%", "100%"),
        ("1,100%", "100%"),
        ("100% of", "100% of"),
        ("100 percentage", "100 percent"),
        ("99%", "99%"),
        ("130%", "130%"),
        ("one hundred%", "one hundred%"),
        ("one thousand one hundred percent", "one hundred percent"),
    ],
)
def test_whole_print_required(text, printed):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(reviewed(LIMIT.replace("100%", text), printed=printed)))


@pytest.mark.parametrize("formula", ["level * share", "share * level"])
def test_either_factor(monkeypatch, formula):
    install(monkeypatch, reviewed(LIMIT))
    assert not issues(LIMIT, formula, case(120, level=120))
    assert missing(issues(LIMIT, formula, case(100, level=120)))


@pytest.mark.parametrize(
    "formula, result",
    [
        ("level", 120),
        ("level * 1", 120),
        ("level * 1.0", 120),
        ("share", 1),
    ],
)
def test_named_factor(monkeypatch, formula, result):
    install(monkeypatch, reviewed(LIMIT))
    assert missing(issues(LIMIT, formula, case(result, level=120)))


@pytest.mark.parametrize(
    "formula, result",
    [
        ("level * share + extra", 122),
        ("max(level * share, floor)", 120),
        ("floor(level * share)", 120),
        ("level * share - extra", 118),
        ("abs(level * share)", 120),
    ],
)
def test_no_unlisted_operation(monkeypatch, formula, result):
    install(monkeypatch, reviewed(LIMIT))
    assert missing(issues(LIMIT, formula, case(result, level=120, extra=2, floor=70)))


@pytest.mark.parametrize("base", ["120", "fixed", "share", "(60 + 60)"])
def test_nonconstant_base(monkeypatch, base):
    install(monkeypatch, reviewed(LIMIT))
    fixed = parameter("fixed", 120, LIMIT, dtype="Money")
    assert missing(
        issues(
            LIMIT, base + " * share", case(1 if base == "share" else 120), extra=[fixed]
        )
    )


@pytest.mark.parametrize(
    "value, dtype, quote, path",
    [
        (1.3, "Rate", LIMIT, CITE),
        (1, "Money", LIMIT, CITE),
        (1, "Count", LIMIT, CITE),
        (1, "Rate", "the FPL", CITE),
        (1, "Rate", LIMIT, CITE + "/other"),
    ],
)
def test_rate_value_and_proof(monkeypatch, value, dtype, quote, path):
    install(monkeypatch, reviewed(LIMIT))
    other = parameter("other", value, quote, dtype=dtype, cite=path)
    assert missing(
        issues(LIMIT, "level * other", case(100 * value, level=100), extra=[other])
    )


def test_exact_one(monkeypatch):
    install(monkeypatch, reviewed(LIMIT))
    share = parameter("share", "1.00000000000000001", LIMIT)
    assert missing(issues(LIMIT, "level * share", case(100, level=100), share=share))


def test_derived_one_is_not_a_parameter(monkeypatch):
    install(monkeypatch, reviewed(LIMIT))
    share = rule("share", "1", LIMIT) | {"dtype": "Rate"}
    assert missing(
        issues(
            LIMIT,
            "level * share",
            case(100, level=100, helpers={"share": 1}),
            share=share,
        )
    )


def test_product_in_a_rule_the_formula_reads(monkeypatch):
    install(monkeypatch, reviewed(LIMIT))
    product = rule("product_amount", "level * share", "the FPL")
    assert not issues(
        LIMIT,
        "product_amount",
        case(120, level=120, helpers={"product_amount": 120}),
        extra=[product],
    )


def test_rate_through_a_rule(monkeypatch):
    install(monkeypatch, reviewed(LIMIT))
    alias = rule("used_rate", "share", "the FPL") | {"dtype": "Rate"}
    example = case(120, level=120, helpers={"used_rate": 1})
    assert not issues(LIMIT, "level * used_rate", example, extra=[alias])


def test_constant_base_in_a_rule(monkeypatch):
    install(monkeypatch, reviewed(LIMIT))
    base = rule("fixed", "60 + 60", "the FPL")
    example = case(120, helpers={"fixed": 120})
    assert missing(issues(LIMIT, "fixed * share", example, extra=[base]))


def test_rounded_operand(monkeypatch):
    install(monkeypatch, reviewed(ROUNDED))
    assert not issues(ROUNDED, "floor(cost * share)", case(120, cost=120.25))
    assert any(
        "rounding" in issue.check
        for issue in issues(ROUNDED, "floor(cost * share)", case(120, cost=120))
    )
    for formula, result in [
        ("cost * share", 120.25),
        ("ceil(cost * share)", 121),
        ("round(cost * share)", 120),
    ]:
        found = issues(ROUNDED, formula, case(result, cost=120.25))
        assert any("rounding" in issue.check for issue in found)


def test_monthly_divisor(monkeypatch):
    months = parameter("months", 12, MONTHLY, dtype="Count")
    install(monkeypatch, reviewed(MONTHLY, printed="100 percent"))
    assert missing(
        issues(MONTHLY, "level * share / months", case(10, level=120), extra=[months])
    )
    install(
        monkeypatch, reviewed(MONTHLY, ("divided by", "divide"), printed="100 percent")
    )
    assert not issues(
        MONTHLY, "level * share / months", case(10, level=120), extra=[months]
    )
    for formula, result in [
        ("level * share", 120),
        ("level / months", 10),
        ("months / (level * share)", 0.1),
        ("level / months * share", 10),
    ]:
        assert missing(
            issues(MONTHLY, formula, case(result, level=120), extra=[months])
        )


def test_cap(monkeypatch):
    good = "min(level * share, gross)"
    example = case(100, level=120, gross=100)
    install(monkeypatch, reviewed(CAP))
    assert missing(issues(CAP, "level * share", case(120, level=120)))
    assert missing(issues(CAP, good, example))
    install(monkeypatch, reviewed(CAP, ("capped by", "by_review")))
    assert not issues(CAP, good, example)
    assert missing(issues(CAP, "level * share", case(120, level=120)))
    assert missing(
        issues(CAP, "max(level * share, gross)", case(120, level=120, gross=100))
    )


def test_two_additions(monkeypatch):
    extras = [
        parameter("small", 2, "$2", dtype="Money"),
        parameter("large", 6, "$6", dtype="Money"),
    ]
    install(
        monkeypatch,
        reviewed(SUM, ("plus", "add"), ("and", "add"), printed="one hundred percent"),
    )
    assert not issues(
        SUM, "level * share + small + large", case(128, level=120), extra=extras
    )
    assert missing(
        issues(SUM, "level * share + small", case(122, level=120), extra=extras)
    )


def test_selected_version_and_its_own_proof(monkeypatch):
    install(monkeypatch, reviewed(LIMIT))
    share = parameter("share", 1, LIMIT)
    share["versions"].append(dict(effective_from="2026-01-01", formula="0.8"))
    atoms = share["metadata"]["proof"]["atoms"]
    atoms.append(atoms[0] | {"path": "versions[1].formula"})
    formula = "level * share"
    assert not issues(LIMIT, formula, case(100, period="2025", level=100), share=share)
    assert missing(issues(LIMIT, formula, case(80, level=100), share=share))
    share["versions"][1]["formula"] = "1"
    atoms.pop()
    assert missing(issues(LIMIT, formula, case(100, level=100), share=share))


def test_proof_identifies_the_place(monkeypatch):
    first = "The posted rate is 100%."
    source = first + " " + LIMIT
    install(monkeypatch, reviewed(LIMIT, source=source))
    for excerpt in (first, "100%"):
        found = issues(
            source,
            "level * share",
            case(120, level=120),
            share=parameter("share", 1, excerpt),
            excerpts=[LIMIT],
        )
        assert any(LIMIT in issue for issue in missing(found))
    assert not missing(
        issues(
            source,
            "level * share",
            case(120, level=120),
            share=parameter("share", 1, LIMIT),
            excerpts=[LIMIT],
        )
    )


@pytest.mark.parametrize("first", [True, False])
def test_other_clause_needs_its_own_division(monkeypatch, first):
    source = " ".join([LIMIT, DIVISION] if first else [DIVISION, LIMIT])
    install(monkeypatch, reviewed(LIMIT, source=source))
    for formula in ("level * share", "level"):
        found = issues(
            source, formula, case(120, level=120), excerpts=[LIMIT, DIVISION]
        )
        assert any(DIVISION in issue for issue in missing(found))
        assert any(LIMIT in issue for issue in missing(found)) == (formula == "level")


def test_preceding_instruction(monkeypatch):
    instruction = "Double each amount below."
    source = instruction + " " + LIMIT

    def findings():
        return issues(
            source, "level * share", case(120, level=120), excerpts=[instruction, LIMIT]
        )

    install(monkeypatch)
    printed = [issue for issue in findings() if instruction in issue]
    install(monkeypatch, reviewed(LIMIT, source=source))
    assert [issue for issue in findings() if instruction in issue] == printed


def test_second_percentage(monkeypatch):
    extra = [parameter("other_share", 1.31, "131%")]
    formula = "level * share + other * other_share"
    both = case(251, level=120, other=100)
    install(monkeypatch, reviewed(BOTH))
    assert missing(issues(BOTH, "level * share", case(120, level=120), extra=extra))
    assert any(
        "numeric-recall" in i.check and "1.31" in i
        for i in issues(BOTH, "level * share", case(120, level=120))
    )
    install(monkeypatch, reviewed(BOTH, ("and", "add")))
    assert missing(
        issues(
            BOTH, "level * share + other_share", case(121.31, level=120), extra=extra
        )
    )
    install(monkeypatch, reviewed(BOTH, ("131%", "multiply"), ("and", "add")))
    assert not issues(BOTH, formula, both, extra=extra)
    assert missing(issues(BOTH, "level * share", case(120, level=120), extra=extra))


def test_each_product_needs_its_own_print(monkeypatch):
    text = "The benefit is 100% of the allowance plus 100% of the supplement."
    operations = [
        (text.index("100%"), "100%", "whole_share"),
        (text.rindex("100%"), "100%", "whole_share"),
        (text.index("plus"), "plus", "add"),
    ]
    install(monkeypatch, entry(text, part(operations=operations)))
    formula = "level * share + extra * supplement_share"
    example = case(125, level=120, extra=5)
    for quote in ("100% of the allowance", "100% of the supplement"):
        supplement = parameter("supplement_share", 1, quote)
        found = issues(text, formula, example, extra=[supplement])
        assert bool(missing(found)) == (quote == "100% of the allowance")


@pytest.mark.parametrize(
    "text, word, operation, formula, result",
    [
        (ADD, "add", "add", "level * share + extra", 125),
        (
            LIMIT[:-1] + " less the deduction.",
            "less",
            "subtract",
            "level * share - extra",
            115,
        ),
        (
            LIMIT[:-1] + " plus the supplement.",
            "plus",
            "add",
            "level * share + extra",
            125,
        ),
    ],
)
def test_listed_operation_required(monkeypatch, text, word, operation, formula, result):
    example = case(result, level=120, extra=5)
    install(monkeypatch, reviewed(text))
    assert missing(issues(text, "level * share", case(120, level=120)))
    assert missing(issues(text, formula, example))
    install(monkeypatch, reviewed(text, (word, operation)))
    assert not issues(text, formula, example)
    assert missing(issues(text, "level * share", case(120, level=120)))


def test_listed_step_changes_the_amount(monkeypatch):
    text = LIMIT[:-1] + " plus the supplement."
    install(monkeypatch, reviewed(text, ("plus", "add")))
    for value in (5, 0):
        supplement = parameter("supplement", value, "the supplement", dtype="Money")
        found = issues(
            text,
            "level * share + supplement",
            case(120 + value, level=120),
            extra=[supplement],
        )
        assert bool(missing(found)) == (value == 0)


def test_evidence_for_each_reached_branch(monkeypatch):
    source = LIMIT + " " + DIVISION
    install(monkeypatch, reviewed(LIMIT, source=source))
    formula = "if annual: level * share else: level / months"
    annual = case(120, annual="holds", level=120)
    monthly = case(10, annual="not_holds", level=120)

    def findings(*cases):
        return issues(
            source,
            formula,
            *cases,
            extra=[parameter("months", 12, DIVISION, dtype="Count")],
            excerpts=[LIMIT, DIVISION],
        )

    assert not missing(findings(annual, monthly))
    [absent] = missing(findings(annual))
    assert DIVISION in absent
    [absent] = missing(findings(monthly))
    assert LIMIT in absent
