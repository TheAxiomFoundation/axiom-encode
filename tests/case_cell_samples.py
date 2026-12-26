"""A made-up law with income bands, its module and its companion cases."""

from __future__ import annotations

import functools
import re

import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.case_cell_reading import engine_passed_cases

CITATION = "us/statute/99/9998/b"
LOCAL = "us:statutes/99/9998/b"
PROVIDER = "us:statutes/99/9998/a"
INCOME = f"{PROVIDER}#farm_income"
CLAUSES = (
    "(b) Dues The amount of the yearly dues for a member with a farm income of— "
    "(1) not more than $5,000, is $40;",
    "(2) more than $5,000 and not more than $9,000, is 3 percent of such farm income;",
    "(3) more than $9,000 and not more than $15,000, is 5 percent of such farm income;",
    "(4) more than $15,000, is 7 percent of such farm income.",
)
SOURCE = " ".join((*CLAUSES[:3], "and", CLAUSES[3]))
INCOMES = (3000, 5000, 5001, 7000, 9000, 9001, 12000, 15000, 15001, 20000)
TOPS = {0: 5000, 1: 9000, 2: 15000}
RATES = {1: 0.03, 2: 0.05, 3: 0.07}
DUES = "if dues_band == 0: flat_dues\nelse: farm_income * dues_rate[dues_band]"
YEAR = {"period_kind": "tax_year", "start": "2026-01-01", "end": "2026-12-31"}
AMOUNT = {"entity": "Person", "dtype": "Money", "unit": "USD", "period": "Year"}


def proof(excerpts, path="versions[0].formula"):
    return {
        "proof": {
            "atoms": [
                {
                    "path": path,
                    "kind": "formula",
                    "source": {"corpus_citation_path": CITATION, "excerpt": excerpt},
                }
                for excerpt in excerpts
            ]
        }
    }


def derived(name, formula, dtype="Money", **fields):
    rule = {
        "name": name,
        "kind": "derived",
        **AMOUNT,
        "dtype": dtype,
        "source": CITATION,
        "metadata": proof(CLAUSES),
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
        **fields,
    }
    if dtype != "Money":
        rule.pop("unit")
    return rule


def table(name, values, dtype, **fields):
    return {
        "name": name,
        "kind": "parameter",
        "dtype": dtype,
        "indexed_by": "dues_band",
        "source": CITATION,
        "metadata": proof(CLAUSES[:1], "versions[0].values"),
        "versions": [{"effective_from": "2020-01-01", "values": dict(values)}],
        **fields,
    }


def module(
    *, dues=DUES, rates=RATES, below=(), skip=None, provider=False, imports=(INCOME,)
):
    """``below``: bands whose top is written ``<``; ``skip``: a band left out."""

    band = "".join(
        f"if farm_income {'<' if b in below else '<='} dues_top[{b}]: {b}\nelse: "
        for b in TOPS
        if b != skip
    )
    head = {"format": "rulespec/v1"}
    if provider:
        head["imports"] = list(imports)
    else:
        head["inputs"] = [{"name": "farm_income", **AMOUNT}]
    return {
        **head,
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "rules": [
            derived("yearly_dues", dues),
            derived("dues_band", f"{band}3", "Integer"),
            table("dues_top", TOPS, "Money"),
            table("dues_rate", rates, "Rate"),
            {
                "name": "flat_dues",
                "kind": "parameter",
                "dtype": "Money",
                "unit": "USD",
                "source": CITATION,
                "metadata": proof(CLAUSES[:1]),
                "versions": [{"effective_from": "2020-01-01", "formula": "40"}],
            },
        ],
    }


def cases(
    amount=lambda income, band, rate: income * rate,
    *,
    rates=RATES,
    below=(),
    skip=None,
    incomes=INCOMES,
    provider=False,
    asserted=INCOME,
):
    """Cases as the engine passes them: each expects what the module gives."""

    made = []
    for income in incomes:
        band = next(
            (
                b
                for b, top in TOPS.items()
                if b != skip and (income < top if b in below else income <= top)
            ),
            3,
        )
        dues = 40 if band == 0 else round(amount(income, band, rates.get(band, 0)), 6)
        given = {f"{LOCAL}#input.farm_income": income}
        output = {f"{LOCAL}#dues_band": band, f"{LOCAL}#yearly_dues": dues}
        if provider:
            given = {f"{PROVIDER}#input.crop_income": income}
            if asserted:
                output[asserted] = income
        made.append(
            {
                "name": f"income {income}",
                "period": dict(YEAR),
                "input": given,
                "output": output,
            }
        )
    return made


def findings(
    payload, tests, *, passed=None, exports=(), source=SOURCE, citation=CITATION
):
    """The formula clauses and the edges that the tests don't show."""

    content = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    profile = vp._numeric_profile_for_citation_path(citation)
    bindings = vp.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    with engine_passed_cases(tests if passed is None else passed):
        analysis = sc.analyze_complete_source_unit(
            content,
            source,
            corpus_citation_path=citation,
            test_cases=tests,
            extract_numeric_occurrences=functools.partial(
                vp.extract_typed_numeric_inventory_occurrences_from_text,
                profile=profile,
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                vp.extract_typed_numeric_occurrences_from_text, profile=profile
            ),
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
            artifact_numeric_values=tuple(value for _name, value in bindings),
            artifact_numeric_bindings=bindings,
            imported_export_bindings=tuple(exports),
        )
    clauses, edges = set(), set()
    for issue in analysis.issues:
        if issue.check == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id:
            clauses.add(int(re.search(r"formula clause (\d+)", issue)[1]))
        elif issue.check == sc.CHECK_TESTS_BOUNDARY_UNEXERCISED.id:
            shown = issue.split("missing: ", 1)[1].split(".", 1)[0]
            edges |= {int(value) for value in re.findall(r"=(\d+)", shown)}
    return clauses, edges
