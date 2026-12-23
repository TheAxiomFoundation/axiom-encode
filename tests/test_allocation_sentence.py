"""Synthetic test modules and companion cases for the statutory allocation sentences."""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

NOTE = " (including the deduction allowed under section 642(c))"
TEXT = (
    "In the application of the preceding sentence, the items of deduction entering "
    "into the computation of distributable net income"
    + NOTE
    + " shall be allocated among the items of distributable net income in accordance "
    "with regulations prescribed by the Secretary."
)
OWN = "deductions_allocated_to_dividends"
NET = f"if covered: max(0, dividend_income - {OWN}) else: 0"


def findings(
    formula=NET,
    value=8,
    *,
    amount=2,
    gross=10,
    name=OWN,
    second=None,
    second_dtype=None,
    text=TEXT,
    stale=False,
    wrong=False,
    dtype="Money",
    helper=False,
    quoted=True,
    declared=True,
    extra=(),
):
    section = 661 if NOTE in text else 652
    citation = f"us/statute/26/{section}"
    prefix = f"us:statutes/26/{section}#"
    rules = []
    case = dict(
        name="distribution",
        period="2025",
        output={},
        input={
            prefix + "input.covered": True,
            prefix + "input.dividend_income": gross,
            prefix + "input.interest_income": 20,
            prefix + "input.deductions_allocated_to_interest": 3,
            **{prefix + "input." + key: 5 for key in extra},
            prefix + "input." + name: amount,
        },
    )
    outputs = {"net": (formula, value)}
    if second:
        outputs["share"] = second
    if helper:
        outputs[OWN] = ("cost", amount)
    for key, (body, result) in outputs.items():
        versions = [dict(effective_from="2020-01-01", formula=body)]
        if stale:
            versions.append(dict(effective_from="2024-01-01", formula=body))
        atom = dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(
                corpus_citation_path=citation + "x" if wrong else citation, excerpt=text
            ),
        )
        atoms = [atom] if quoted and key != OWN else []
        rules.append(
            dict(
                name=key,
                kind="derived",
                source=f"26 USC {section}(b)",
                dtype=second_dtype or dtype if key == "share" else dtype,
                metadata=dict(proof=dict(atoms=atoms)),
                versions=versions,
            )
        )
        case["output"][prefix + key] = result
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"summary": "synthetic"},
            "inputs": [
                dict(name=n, dtype="Boolean" if n == "covered" else "Money")
                for n in (
                    "covered",
                    "dividend_income",
                    "interest_income",
                    "deductions_allocated_to_interest",
                    *extra,
                    *([name] if declared else []),
                )
            ],
            "rules": rules,
        }
    )
    issues = sc.analyze_complete_source_unit(
        content,
        "(b) " + text,
        corpus_citation_path=citation,
        test_cases=[case],
        extract_numeric_occurrences=extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return " ".join(
        str(i)
        for i in issues
        if i.check.endswith(("formula-branch-unwitnessed", "branch-without-output"))
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(formula="covered and not false", value=True, dtype="Boolean"),
        dict(dtype="Boolean"),
        dict(formula="dividend_income", value=10),
        dict(formula=f"dividend_income + {OWN}", value=12),
        dict(formula=f"dividend_income * {OWN}", value=20),
        dict(formula="dividend_income - 2"),
        dict(formula=f"dividend_income - ({OWN} + dividend_income)", value=-2),
        dict(formula=f"dividend_income - (dividend_income + {OWN})", value=-2),
        dict(
            formula="dividend_income - dividend_deductions",
            name="dividend_deductions",
        ),
        dict(
            formula="dividend_income - allocated_dividends",
            name="allocated_dividends",
        ),
        dict(amount=-1, value=11),
        dict(formula=f"dividend_income - {OWN} + {OWN}", value=10),
        dict(amount=0, value=10),
        dict(gross=0, value=0),
        dict(formula=f"max(0, dividend_income - {OWN})", gross=1, value=0),
        dict(stale=True),
        dict(wrong=True),
        dict(quoted=False),
        dict(formula=f"dividend_income - {OWN} - {OWN} * {OWN}", amount=-2),
        dict(declared=False),
        # Another class's deductions, or an amount that belongs to no one class.
        dict(formula="dividend_income - deductions_allocated_to_interest", value=7),
        dict(
            formula="dividend_income - deductions_allocated_to_interest",
            value=7,
            second=(f"interest_income - {OWN}", 18),
        ),
        dict(second=(f"interest_income - {OWN}", 18)),
        *(
            dict(formula=f"dividend_income - {name}", name=name)
            for name in (
                "allocated_deductions",
                "total_allocated_deductions",
                "deductions_not_allocated_to_dividends",
                "deductions_allocated_to_dividends_flag",
            )
        ),
        dict(
            formula="income - deductions_allocated_to_income",
            name="deductions_allocated_to_income",
            extra=("income",),
            value=3,
        ),
        # The right amount in the wrong place.
        dict(formula=f"dividend_income * (rate - {OWN})", value=30, extra=("rate",)),
        dict(formula=f"min(dividend_income, cap - {OWN})", value=3, extra=("cap",)),
        dict(formula=f"dividend_income / 2 - {OWN}", value=3),
        dict(formula=f"dividend_income - {OWN} - {OWN}", value=6),
        dict(
            formula=f"dividend_income - {OWN}",
            second=(f"net - {OWN}", 6),
        ),
        dict(formula=f"dividend_income - {OWN} + {OWN} / 2", value=9),
        dict(formula=f"100 - {OWN}", value=98),
        # A floor above zero, and results that move only through a condition.
        dict(formula=f"max(5, dividend_income - {OWN})"),
        dict(
            formula=f"if {OWN} > 0: (dividend_income - {OWN}) * 0 + 1 "
            "else: dividend_income",
            value=1,
        ),
        dict(second=("if net > 9: 100 else: 50", 50)),
        # A product of two classes' net amounts is a share of neither.
        dict(
            formula=f"(dividend_income - {OWN})"
            " * (interest_income - deductions_allocated_to_interest)",
            value=136,
        ),
        # A share that reads the deductions twice, or below the line.
        dict(formula=f"9 * (dividend_income - {OWN}) / (7 + {OWN})"),
        dict(formula=f"64 / (dividend_income - {OWN})"),
        dict(formula=f"min(8, dividend_income - {OWN})"),
        dict(formula=f"max(0, dividend_income - {OWN}, 1)"),
        # A result that falls when the deductions are taken away.
        dict(second=("20 - net", 12)),
    ],
)
def test_refused(kwargs):
    message = findings(**kwargs)
    assert "money rule" in message
    assert "To bind each named rule" not in message


def behind_import(
    first,
    net,
    asserted,
    *,
    dtype="Judgment",
    more=(),
    value=8,
    reads=False,
    gross=10,
    amount=2,
):
    """A net rule that reads `first`, a local rule over another module's output.

    With `reads`, the net rule reads the other module's output as well.
    """
    name, formula = first
    prefix = "us:statutes/26/661#"
    quote = dict(
        path="versions[0].formula",
        kind="formula",
        source=dict(corpus_citation_path="us/statute/26/661", excerpt=TEXT),
    )
    link = dict(
        target="us:statutes/26/651#imported_fact",
        output="imported_fact",
        hash="sha256:" + "0" * 64,
    )

    imported = {"path": "versions[0].formula", "kind": "import", "import": link}

    def rule(name, dtype, formula, *atoms):
        return dict(
            name=name,
            kind="derived",
            source="26 USC 661(b)",
            dtype=dtype,
            metadata=dict(proof=dict(atoms=list(atoms))),
            versions=[dict(effective_from="2020-01-01", formula=formula)],
        )

    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"summary": "synthetic"},
            "imports": [link["target"]],
            "inputs": [dict(name=n, dtype="Money") for n in ("dividend_income", OWN)],
            "rules": [
                rule(name, dtype, formula, imported),
                *(rule(n, "Judgment", f) for n, f in more),
                rule("net", "Money", net, quote, *([imported] if reads else [])),
            ],
        }
    )
    case = dict(
        name="distribution",
        period="2025",
        input={
            prefix + "input.dividend_income": gross,
            prefix + "input." + OWN: amount,
        },
        output={
            prefix + name: asserted,
            **{prefix + n: "holds" for n, _ in more},
            prefix + "net": value,
        },
    )
    issues = sc.analyze_complete_source_unit(
        content,
        "(b) " + TEXT,
        corpus_citation_path="us/statute/26/661",
        test_cases=[case],
        extract_numeric_occurrences=extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return [str(i) for i in issues if i.check.endswith("formula-branch-unwitnessed")]


GATED = f"if covered: max(0, dividend_income - {OWN}) else: 0"
GROSS = f"max(0, gross_dividend_income - {OWN})"


def test_rule_behind_an_import():
    """26 USC 661: the gate is `not trust_is_subject_to_subpart_b`, from 651."""
    assert not behind_import(("covered", "not imported_fact"), GATED, "holds")
    assert not behind_import(
        ("gross_dividend_income", "imported_fact"), GROSS, 10, dtype="Money"
    )


def test_rule_behind_an_import_that_reads_the_amount():
    """Its value may change with the amount, so the asserted one is not kept."""
    for gate in (
        f"not imported_fact and {OWN} > 1",
        f"imported_fact or {OWN} > 1",
    ):
        assert "money rule" in behind_import(("covered", gate), GATED, "holds")[0]
    through = ("covered", "not imported_fact and has_deductions")
    more = [("has_deductions", f"{OWN} > 1")]
    assert "money rule" in behind_import(through, GATED, "holds", more=more)[0]
    # Adding the deductions first and subtracting them again allocates nothing.
    added_back = ("gross_dividend_income", f"imported_fact + {OWN}")
    assert "money rule" in behind_import(added_back, GROSS, 10, dtype="Money")[0]


def test_share_of_an_imported_total():
    """The 26 USC 661 draft: the share divides by income from section 643."""
    share = f"50 * min(1, max(0, dividend_income - {OWN}) / imported_fact)"
    gated = f"if covered: {share} else: 0"
    gate = ("covered", "not imported_fact")

    def message(net=gated, value=4, amount=2):
        return behind_import(gate, net, "holds", value=value, reads=True, amount=amount)

    assert not message()
    # The cap holds the result, or nothing is left of the class.
    assert "money rule" in message(value=50)[0]
    assert "money rule" in message(value=0)[0]
    # No deductions, or a negative amount of them, show nothing.
    assert "money rule" in message(amount=0)[0]
    assert "money rule" in message(amount=-2)[0]
    for wrong in (
        share.replace("dividend_income", "interest_income"),
        f"50 * min(1, dividend_income / imported_fact) - {OWN}",
        f"50 * dividend_income / max(0, imported_fact - {OWN})",
        f"50 * max(3, dividend_income - {OWN}) / imported_fact",
        f"50 * (dividend_income - {OWN}) / (imported_fact - {OWN})",
        f"50 * (dividend_income + {OWN}) / imported_fact",
        f"imported_fact / (dividend_income - {OWN})",
        # A floor that always holds, and a cap whose value the case doesn't give.
        f"50 * max(dividend_income, dividend_income - {OWN}) / imported_fact",
        f"min(imported_fact, dividend_income - {OWN})",
    ):
        assert "money rule" in message(wrong)[0]
    # Another subtraction may multiply the share.
    assert not message(f"(dividend_income - {OWN}) * (dividend_income - imported_fact)")
    # Two negative factors: here a larger net amount lowers the share.
    negative = f"imported_fact * (dividend_income - {OWN})"
    refused = behind_import(gate, negative, "holds", value=4, reads=True, gross=1)
    assert "money rule" in refused[0]
    # A share that reads another rule for the net amount needs the total there too.
    net = ("net_dividends", f"dividend_income - {OWN}")
    share = "50 * net_dividends / imported_fact"
    assert behind_import(net, share, 8, dtype="Money", value=4, reads=True)


def test_share_of_an_imported_total_that_the_amount_switches_on():
    """Without deductions the gate closes, so the share doesn't rise."""
    share = f"50 * min(1, max(0, dividend_income - {OWN}) / imported_fact)"

    def message(net, gate="not imported_fact"):
        return behind_import(("covered", gate), net, "holds", value=4, reads=True)

    assert not message(f"if dividend_income > {OWN}: {share} else: 0")
    assert "money rule" in message(f"if {OWN} > 1: {share} else: 0")[0]
    gated = f"if covered: {share} else: 0"
    assert "money rule" in message(gated, f"not imported_fact and {OWN} > 1")[0]
    # The same for a rule that the share reads: without deductions it falls to 1.
    gross = ("gross_dividend_income", f"if {OWN} > 1: dividend_income else: 1")
    net = f"50 * (gross_dividend_income - {OWN}) / imported_fact"
    refused = behind_import(gross, net, 10, dtype="Money", value=4, reads=True)
    assert "money rule" in refused[0]
    # Without spaces around the slash too, where the two names look like a path.
    rate = ("gross_dividend_income", f"if {OWN} > 1: dividend_income else: 1")
    net = f"(dividend_income - {OWN})*gross_dividend_income/imported_fact"
    refused = behind_import(rate, net, 10, dtype="Money", value=4, reads=True)
    assert "money rule" in refused[0]


def test_share_of_an_imported_total_held_by_an_inexact_cap():
    """23.333333333333332 is one float step below 70 / 3, which the cap holds."""
    share = f"70 / 3 * min(1, (dividend_income - {OWN}) / imported_fact)"
    gate = ("covered", "not imported_fact")
    message = behind_import(gate, share, "holds", value=70 / 3, reads=True)
    assert "money rule" in message[0]


def test_each_class():
    assert "share" in findings(second=("dividend_income", 10))


def test_the_finding_names_the_item_of_the_sentence():
    text = TEXT.replace("items of deduction", "expenses")
    message = findings(text=text)
    assert "`interest_income - expenses_allocated_to_interest_income`" in message
    assert "deductions" not in message.split("Use a money rule")[1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        dict(helper=True, name="cost"),
        dict(
            formula="royalty_income - deductions_allocated_to_royalties",
            name="deductions_allocated_to_royalties",
            extra=("royalty_income",),
            value=3,
        ),
        dict(formula=f"max(dividend_income - {OWN}, 0)"),
        dict(text=TEXT.replace(NOTE, "")),
        dict(second=("interest_income - deductions_allocated_to_interest", 17)),
        dict(second=("net / 2", 4)),
        # A yes-or-no rule may quote the sentence beside a money rule.
        dict(second=("covered and not false", True), second_dtype="Boolean"),
        # A share that subtracts in place.
        dict(formula=f"max(0, dividend_income - {OWN}) / 2", value=4),
        dict(formula=f"3 * min(1, (dividend_income - {OWN}) / 16)", value=1.5),
        # Another subtraction multiplies or caps the share.
        dict(
            formula=f"(interest_income - rate) * (dividend_income - {OWN}) / 10",
            extra=("rate",),
            value=12,
        ),
        dict(
            formula=f"min(interest_income - rate, max(0, dividend_income - {OWN}))",
            extra=("rate",),
        ),
        dict(
            formula="dividend_income - expenses_allocable_to_dividends",
            name="expenses_allocable_to_dividends",
            text=TEXT.replace("items of deduction", "expenses"),
        ),
        dict(
            formula=f"if dividend_income - {OWN} < 0: 0 else: dividend_income - {OWN}"
        ),
    ],
)
def test_allocated(kwargs):
    assert not findings(**kwargs)


@pytest.mark.parametrize(
    "text",
    [
        TEXT.replace("among", change)
        for change in [
            "in proportion to",
            "equally among",
            "50 percent to",
            "among in equal fractions of",
            "among in the same ratio as",
            "among pro rata to",
            "among ratably to",
            "among two",
            "among the sum of",
            "among according to a percentage of",
            "evenly among",
            "among in like shares",
        ]
    ]
    + [
        TEXT.split(" among ")[0] + end
        for end in (
            " among the items evenly.",
            " among the items according to their relative amounts.",
            " among the items on the basis of the gross amount of each item.",
            " among the items in the manner provided in paragraph (B).",
            " to dividends first and then to interest.",
        )
    ]
    + [
        # Words after the closing phrase, or before the verb, may state a split.
        TEXT[:-1] + ", in proportion to the gross amount of each item.",
        TEXT.replace(" shall be", ", less those charged to corpus, shall be"),
    ]
    + [
        TEXT.replace("the items of deduction", subject)
        for subject in (
            "income",
            "income net of deductions",
            "the allocation of expenses",
        )
    ],
)
def test_unchanged(text, monkeypatch):
    assert not sc.allocation_subject(text)
    actual = findings(text=text)
    monkeypatch.setattr(sc, "allocation_subject", lambda _: None)
    assert actual == findings(text=text)


def test_stated_split_keeps_its_own_formula():
    """A clause that states the split passes with that split, as before."""
    assert not findings(
        text=TEXT.split(" among ")[0] + " among the items evenly.",
        formula="dividend_income - total_deductions / item_count",
        value=9.6,
        name="total_deductions",
        extra=("item_count",),
    )
