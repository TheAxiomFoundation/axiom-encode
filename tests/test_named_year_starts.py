"""A start on the first day of a fiscal or income tax year that the text names.

The real sentences are from the corpus release of 26 December 2026.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.named_year_starts import named_year_start
from tests.test_start_date_basis import WITHOUT, _candidate, _row, found

CODE = "us/statute/42/1397dd/d/1"
CFR = "us/regulation/20/416/2010"
COLORADO = "us-co/statute/39/39-36-106"


def named(text, start, *, path=CODE, formula="x > 0", quotes=None):
    quotes = [text] if quotes is None else quotes
    return named_year_start(
        date.fromisoformat(start),
        citation_path=path,
        unit_text=text,
        formula=formula,
        quotes=quotes,
    )


# An amount.
SHORTFALL = "there is appropriated $283,000,000 for fiscal year 2006."
PERIOD = (
    "there are appropriated $140,000,000 for the period of fiscal years 2009 through "
    "2015, $40,000,000 for the period of fiscal years 2016 and 2017."
)


@pytest.mark.parametrize(
    ("text", "start", "formula"),
    [
        (SHORTFALL, "2005-10-01", "283000000"),
        (SHORTFALL, "2005-10-01", 283000000),
        (SHORTFALL, "2005-10-01", "283_000_000"),
        (PERIOD, "2008-10-01", "140000000"),
        (PERIOD, "2015-10-01", "40000000"),
        (
            "$1.5 billion for each of fiscal years 2019 through 2023",
            "2018-10-01",
            "1500000000",
        ),
        (
            "$30,000,000 for each of the fiscal years 1998 through 2002",
            "1997-10-01",
            "30000000",
        ),
    ],
)
def test_an_amount_dates_the_version_with_that_amount(text, start, formula):
    assert named(text, start, formula=formula)
    # The rule must quote the amount at that place; the year may stand behind the quote.
    amount = text[text.index("$") :].split(" for ")[0]
    if text is not PERIOD:
        assert named(text, start, formula=formula, quotes=[amount])
    assert named(text, start, formula=formula, quotes=[]) is None


def test_the_same_amount_elsewhere_dates_nothing():
    text = (
        "(1) $5,000,000 for fiscal year 1993 for grants. (2) The reserve is $5,000,000."
    )
    reserve = ["(2) The reserve is $5,000,000."]
    assert named(text, "1992-10-01", formula="5000000", quotes=["(1) $5,000,000 for"])
    assert named(text, "1992-10-01", formula="5000000", quotes=reserve) is None


def test_an_amount_for_each_later_year_dates_only_its_own_version():
    # 7 USC 2034(b)(2).
    text = (
        "(A) $1,000,000 for fiscal year 1996; (B) $5,000,000 for each of fiscal years "
        "2008 through 2014; (C) $9,000,000 for each of fiscal years 2015 through 2018; "
        "and (D) $5,000,000 for fiscal year 2019 and each fiscal year thereafter."
    )
    assert named(text, "2018-10-01", formula="5000000")
    for other in ("9000000", "1000000", "x > 0"):
        assert named(text, "2018-10-01", formula=other) is None
    assert named(text, "2007-10-01", formula="5000000")
    assert named(text, "2014-10-01", formula="9000000")


# 42 USC 1396u(j): each amount stands behind its year.
BEHIND = (
    "shall be for fiscal year 1991, $5,000,000, for fiscal year 1992, $10,000,000, for "
    "fiscal year 1993, $20,000,000, and for fiscal year 1994, $30,000,000."
)


@pytest.mark.parametrize("amount", ["5000000", "10000000", "20000000", "30000000"])
def test_an_amount_behind_its_year_is_not_the_amount_of_the_next_year(amount):
    for year in range(1989, 1996):
        assert named(BEHIND, f"{year}-10-01", formula=amount) is None


@pytest.mark.parametrize(
    ("text", "start", "formula"),
    [
        # Another amount, another year, a formula, a later year of the period.
        (SHORTFALL, "2005-10-01", "284000000"),
        (SHORTFALL, "2006-10-01", "283000000"),
        (SHORTFALL, "2006-01-01", "283000000"),
        (SHORTFALL, "2005-10-01", "283000000 * share"),
        (SHORTFALL, "2005-10-01", True),
        (PERIOD, "2009-10-01", "140000000"),
        (PERIOD, "2008-10-01", "40000000"),
        # The amount behind the year can belong to the next item.
        (
            "(i) for fiscal year 1994, $1.67; (ii) for fiscal year 1995, $3.33",
            "1994-10-01",
            "1.67",
        ),
        # A rate, a fiscal year of a State, a year before the change of the calendar.
        ("20 percent for fiscal year 1996", "1995-10-01", "20"),
        ("$5,000 for each of fiscal years 2006 or later", "2005-10-01", "5000"),
        ("$5,000 for State fiscal year 2006", "2005-10-01", "5000"),
        ("$5,000 for fiscal year 1976", "1975-10-01", "5000"),
        ("$5,000 for fiscal year 20061", "2005-10-01", "5000"),
        ("striking “$5,000 for fiscal year 2006” and inserting", "2005-10-01", "5000"),
    ],
)
def test_another_amount_or_wording_dates_nothing(text, start, formula):
    assert named(text, start, formula=formula) is None


@pytest.mark.parametrize(
    ("text", "start"),
    [
        (
            "Beginning in fiscal year 1992, the Secretary may allocate amounts.",
            "1991-10-01",
        ),
        (
            "payment for a fiscal year (beginning with fiscal year 2021) under",
            "2020-10-01",
        ),
        (
            "Subject to appropriation Acts, starting in fiscal year 1999, a renewal",
            "1998-10-01",
        ),
        ("(x) For fiscal year 2003 and each succeeding fiscal year—", "2002-10-01"),
        (
            "During fiscal year 2024 and each subsequent fiscal year, nothing",
            "2023-10-01",
        ),
        (
            "for fiscal year 2003, and for each following fiscal year, the rate",
            "2002-10-01",
        ),
        ("for fiscal year 1985 and thereafter, a State’s allotment", "1984-10-01"),
        (
            "(1) In general For fiscal year 2000 and each fiscal year thereafter, the",
            "1999-10-01",
        ),
        (
            "$8.50; and (x) for fiscal year 2003 and each succeeding fiscal year—",
            "2002-10-01",
        ),
        (
            "50 percent, and for fiscal year 2027 and each fiscal year thereafter, 25",
            "2026-10-01",
        ),
        ("in 1998, and beginning in fiscal year 1999, the rate", "1998-10-01"),
        ("in 1998 and beginning in fiscal year 1999, the rate", "1998-10-01"),
    ],
)
def test_the_open_forms_date_the_rule_that_quotes_them(text, start):
    assert named(text, start)
    # The words must stand in a proof of the rule itself.
    assert named(text, start, quotes=[]) is None
    assert named(text, start, quotes=["the Secretary may", text[:12]]) is None
    assert named(text, f"{int(start[:4]) + 1}-10-01") is None


@pytest.mark.parametrize(
    ("text", "start"),
    [
        # Real units that must stay refused: 7 CFR 273.9 and 273.24, 42 USC 1397dd(k).
        ("the standard deduction for FY 2009 for each household", "2008-10-01"),
        ("Starting in FY 2026, FNS will increase the estimated number", "2025-10-01"),
        ("under paragraph (1) to fiscal year 2009 shortfall States", "2008-10-01"),
        ("amounts redistributed for fiscal year 2009 shall only remain", "2008-10-01"),
        # A heading: the text of 7 USC 2025(c)(1)(C) names another year.
        (
            "(C) Establishment of liability amount for fiscal year 2003 and thereafter "
            "With respect to fiscal year 2004 and any fiscal year thereafter for which",
            "2002-10-01",
        ),
        ("(m) Allotments for fiscal years 2009 and thereafter (1) For", "2008-10-01"),
        (
            "Payments; for fiscal year 1996 and each succeeding fiscal year For",
            "1995-10-01",
        ),
        ("(C) For fiscal year 2003 and thereafter.— With respect to", "2002-10-01"),
        # The words do not open a clause.
        ("except for fiscal year 2003 and each succeeding fiscal year", "2002-10-01"),
        (
            "; other than for fiscal year 2003 and each fiscal year thereafter",
            "2002-10-01",
        ),
        (
            "This shall not apply for fiscal year 2003 and each fiscal year thereafter",
            "2002-10-01",
        ),
        (
            "under paragraphs (1), (2) for fiscal year 2003 and thereafter, the",
            "2002-10-01",
        ),
        (
            "paragraphs (1) and (2) for fiscal year 2003 and thereafter, the",
            "2002-10-01",
        ),
        (
            "as in effect for fiscal year 2003 and each succeeding fiscal year",
            "2002-10-01",
        ),
        (
            "striking “for fiscal year 2016 and each subsequent fiscal year” and",
            "2015-10-01",
        ),
        # The year is a reference, an end, a condition or a period.
        ("the program in effect during fiscal year 1994", "1993-10-01"),
        ("for each fiscal year through fiscal year 2034, the Secretary", "2033-10-01"),
        ("available for obligation after fiscal year 1981 shall be", "1980-10-01"),
        ("rates for fiscal year 1996 or a succeeding fiscal year", "1995-10-01"),
        ("for fiscal year 2004 and any fiscal year thereafter for which", "2003-10-01"),
        (
            "for fiscal year 2013 and each succeeding odd-numbered fiscal year",
            "2012-10-01",
        ),
        (
            "for the period beginning with fiscal year 1997 shall not exceed",
            "1996-10-01",
        ),
        ("plan years beginning in fiscal year 2010", "2009-10-01"),
    ],
)
def test_a_mention_of_a_fiscal_year_is_no_form(text, start):
    assert named(text, start) is None


def test_a_quote_cut_in_a_phrase_makes_no_form():
    text = "for the period beginning with fiscal year 1997 the total"
    assert named(text, "1996-10-01", quotes=["beginning with fiscal year 1997"]) is None


@pytest.mark.parametrize(
    "path",
    [
        "us/statute/public-law/119-21/page-38",
        "us/statute/bills/101/s-3209/block-5",
        "us/regulation/recovery/scope/block-155",
        "us/guidance/usda/fns/memo",
        "us/manual/ssa/poms/si/01415.058/block-1",
        "us-dc/statute/4/4-205.52",
        "us-me/regulation/10-144/331",
    ],
)
def test_the_federal_forms_hold_only_in_the_code_and_the_cfr(path):
    text = "for fiscal year 2019 and each fiscal year thereafter"
    assert named(text, "2018-10-01")
    assert named(text, "2018-10-01", path=path) is None


INCOME = (
    "(1) (a) For the 2023 income tax year and each income tax year thereafter "
    "through the 2035 income tax year, any taxpayer"
)


@pytest.mark.parametrize(
    "text",
    [
        INCOME,
        "For the 2023 income tax year and each subsequent income tax year, a credit",
    ],
)
def test_an_income_tax_year_starts_on_the_first_of_january(text):
    assert named(text, "2023-01-01", path=COLORADO)
    assert named(text, "2023-01-01", path=COLORADO, quotes=[]) is None
    assert named(text, "2024-01-01", path=COLORADO) is None
    assert named(text, "2022-10-01", path=COLORADO) is None
    assert named(text, "2023-01-01", path="us-co/statute/session-laws/2024/x") is None


@pytest.mark.parametrize(
    "text",
    [
        # The real property tax year of the District of Columbia begins on October 1.
        "(1) For tax year 2023 and each tax year thereafter, the following classes",
        "For the 2023 tax year, and for each subsequent tax year, there shall be",
        # One closed year, an example and a fiscal year of the State.
        "actual household income for the 2023 taxable year is $20,000",
        "for the 2023 income tax year, a credit of $50",
        "except for the 2023 income tax year and each income tax year thereafter",
        "Credits for the 2023 income tax year and each income tax year thereafter The",
        "For the 2023 fiscal year and each fiscal year thereafter",
        "For the 2023 income tax year and each quarter thereafter",
        "For the 2023 taxable year and each subsequent taxable year, the amount",
        "For income tax years commencing after 2023 and thereafter",
    ],
)
def test_other_years_do_not_start_in_january(text):
    assert named(text, "2023-01-01", path=COLORADO) is None
    assert named(INCOME, "2023-01-01", path="us-co/manual/39/39-36-106") is None


def unit(tmp_path, path, text):
    release, attestation, body, ev = _candidate(tmp_path, [_row(path, body=text)], path)
    return release, attestation, body, ev


def payload(path, start, formula, excerpt):
    atom = {
        "path": "versions[0].formula",
        "kind": "condition",
        "source": {"corpus_citation_path": path, "excerpt": excerpt},
    }
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": path}},
        "rules": [
            {
                "name": "named_rule",
                "kind": "parameter",
                "dtype": "Money",
                "metadata": {"proof": {"atoms": [atom]}},
                "versions": [{"effective_from": start, "formula": formula}],
            }
        ],
    }


@pytest.mark.parametrize(
    ("path", "text", "start", "formula", "excerpt"),
    [
        (CODE, SHORTFALL, "2005-10-01", "283000000", "$283,000,000"),
        (COLORADO, INCOME, "2023-01-01", "50", INCOME),
    ],
)
def test_the_check_and_the_manifest_name_the_basis(
    tmp_path, path, text, start, formula, excerpt
):
    release, attestation, body, ev = unit(tmp_path, path, text)
    good = payload(path, start, formula, excerpt)
    assert found(good, ev, citation=path, text=body) == []
    entries = sbm.promotion_start_basis(
        corpus_citation_path=path,
        rulespec_content=yaml_text(good),
        source_text=body,
        source_attestation=attestation,
        local_corpus_release=release,
    )
    assert [(e["basis"], e["kind"]) for e in entries] == [("named_year", "effective")]
    assert sbm.shape_problems(entries) == []


def yaml_text(value):
    import yaml

    return yaml.safe_dump(value, sort_keys=False)


@pytest.mark.parametrize(
    ("start", "formula", "cite"),
    [
        ("2006-10-01", "283000000", CODE),
        ("2005-10-01", "7", CODE),
    ],
)
def test_the_check_still_refuses_another_start(tmp_path, start, formula, cite):
    _release, _attestation, body, ev = unit(tmp_path, CODE, SHORTFALL)
    bad = payload(cite, start, formula, SHORTFALL)
    assert found(bad, ev, citation=CODE, text=body)[0][0] == WITHOUT


def test_the_finding_offers_the_named_years(tmp_path):
    _release, _attestation, body, ev = unit(tmp_path, CODE, f"{SHORTFALL} {PERIOD}")
    offered = sde.available_start_bases_text(ev, body)
    assert "`2005-10-01` (`$283,000,000 for fiscal year 2006`)" in offered
    assert "`2015-10-01`" in offered and "`2009-10-01`" not in offered
    assert "named_year" not in sde.available_start_bases_text(ev, "for FY 2009")


def test_a_printed_day_keeps_its_basis(tmp_path):
    text = "Effective October 1, 2005, there is appropriated $283,000,000 for fiscal year 2006."
    _release, _attestation, body, ev = unit(tmp_path, CODE, text)
    good = payload(CODE, "2005-10-01", "283000000", text)
    [record] = sde.module_start_bases(good, body, evidence=ev)
    assert record.basis == "printed"


def test_an_amount_for_each_later_year_needs_no_end(tmp_path):
    # 42 USC 1397ii(b)(4). The check reads the start only, with or without an end.
    text = "are appropriated $20,000,000 for fiscal year 2009 and each fiscal year thereafter."
    _release, _attestation, body, ev = unit(tmp_path, CODE, text)
    good = payload(CODE, "2008-10-01", "20000000", text)
    assert found(good, ev, citation=CODE, text=body) == []
    # Neither the second year nor the day behind the first one is a start.
    for start in ("2009-10-01", "2009-09-30"):
        bad = payload(CODE, start, "20000000", text)
        assert found(bad, ev, citation=CODE, text=body)[0][0] == WITHOUT


def test_a_printed_day_beside_a_tax_year_is_a_printed_start(tmp_path):
    text = (
        "For income tax years commencing on or after January 1, 2023, a credit of $50."
    )
    _release, _attestation, body, ev = unit(tmp_path, COLORADO, text)
    assert named(text, "2023-01-01", path=COLORADO) is None
    [record] = sde.module_start_bases(
        payload(COLORADO, "2023-01-01", "50", text), body, evidence=ev
    )
    assert record.basis == "printed"
    bad = payload(COLORADO, "2024-01-01", "50", text)
    assert found(bad, ev, citation=COLORADO, text=body)[0][0] == WITHOUT


def test_a_proof_of_the_stored_parent_does_not_date_a_slice(tmp_path):
    text = "For fiscal year 2003 and each succeeding fiscal year, the rate rises."
    _release, _attestation, body, ev = unit(tmp_path, CFR, text)
    ev = replace(ev, unit_citation_paths=(f"{CFR}/a", CFR))
    of_slice = payload(f"{CFR}/a", "2002-10-01", "x + 1", text)
    of_parent = payload(CFR, "2002-10-01", "x + 1", text)
    [good] = sde.module_start_bases(of_slice, body, evidence=ev)
    [bad] = sde.module_start_bases(of_parent, body, evidence=ev)
    assert (good.basis, bad.basis) == ("named_year", None)


def test_a_quote_of_another_unit_dates_nothing(tmp_path):
    text = "For fiscal year 2003 and each succeeding fiscal year, the rate rises."
    _release, _attestation, body, ev = unit(tmp_path, CFR, text)
    own = payload(CFR, "2002-10-01", "x + 1", text)
    other = payload("us/statute/42/1382e", "2002-10-01", "x + 1", text)
    assert found(own, ev, citation=CFR, text=body) == []
    assert found(other, ev, citation=CFR, text=body)[0][0] == WITHOUT
