"""One product that a sentence with a slash date and a share of the poverty level asks for.

A page of Arizona's SNAP manual opens with "200% of the current Federal Poverty Level
(FPL) is used for all of the following: Effective 03/01/2026, the maximum gross
monthly income of ...". The formula check took the slashes of the date for a division
that a draft has to do. It refused a right draft in every try, and the same draft with
a wrong "/ 12" passed.

Most tests use made-up pages and drafts. The Arizona regression tests also read
the original draft from the replay fixture
`local-us-az-snap-200-percent-fpl-slash-date-20261225`.
"""

from __future__ import annotations

import copy
import functools
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.dated_poverty_share import (
    ADVICE,
    dated_poverty_share,
    is_monthly_share,
    quotes_own_words,
    without_slash_dates,
)
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"
CITATION = "us-az/manual/des/faa6/synthetic-income-share/block-1"
PREFIX = "us-az:policies/des/faa6/synthetic-income-share/block-1#"
OPENING = "150% of the current Federal Poverty Level (FPL) is used for all of these:"
FIRST = "Effective 03/01/2026, the maximum gross monthly income of sample units."
SECOND = "Effective 03/01/2026, the maximum gross monthly income for sample reports."
SOURCE = f"Previous Years\n\n{OPENING}\n\n● {FIRST}\n\n● {SECOND}"


def _atom(path: str, kind: str, excerpt: str) -> dict:
    return {
        "path": path,
        "kind": kind,
        "source": {"corpus_citation_path": CITATION, "excerpt": excerpt},
    }


def _rule(name: str, kind: str, use: str, formula: str, **fields) -> dict:
    proof = "amount" if kind == "parameter" else "formula"
    return {
        "name": name,
        "kind": kind,
        **fields,
        "source": "Synthetic income share page",
        "metadata": {
            "proof": {
                "atoms": [
                    _atom("versions[0].formula", proof, OPENING),
                    _atom("versions[0].formula", proof, use),
                    _atom("versions[0].effective_from", "effective_period", use),
                ]
            }
        },
        "versions": [{"effective_from": "2026-03-01", "formula": formula}],
    }


def _draft(
    unit_formula: str = "unit_fpl_rate * monthly_poverty_level",
    report_formula: str = "report_fpl_rate * monthly_poverty_level",
    unit_rate: str = "1.50",
) -> dict:
    money = {"entity": "Household", "dtype": "Money", "period": "Month", "unit": "USD"}
    return {
        "format": "rulespec/v1",
        "module": {
            "source_verification": {"corpus_citation_path": CITATION},
            "summary": "A share of the poverty level.",
        },
        "rules": [
            _rule("unit_fpl_rate", "parameter", FIRST, unit_rate, dtype="Rate"),
            _rule("report_fpl_rate", "parameter", SECOND, "1.50", dtype="Rate"),
            _rule("unit_income_limit", "derived", FIRST, unit_formula, **money),
            _rule("report_income_limit", "derived", SECOND, report_formula, **money),
        ],
        "inputs": [
            {"name": name, **money}
            for name in (
                "monthly_poverty_level",
                "yearly_poverty_level",
                "federal_poverty_level",
                "gross_income",
            )
        ],
    }


def _case(unit: float, report: float | None = 1500, period: str = "2026-03", **inputs):
    values = {
        "monthly_poverty_level": 1000,
        "yearly_poverty_level": 12000,
        "federal_poverty_level": 1000,
        "gross_income": 700,
        **inputs,
    }
    asserted = {"unit_income_limit": unit, "report_income_limit": report}
    return {
        "name": f"{period} {unit} {report}",
        "period": period,
        "input": {f"{PREFIX}input.{name}": value for name, value in values.items()},
        "output": {
            f"{PREFIX}{name}": value
            for name, value in asserted.items()
            if value is not None
        },
    }


def _cases(unit: float, report: float | None = 1500) -> list[dict]:
    return [_case(unit, report), _case(unit, report, "2026-10")]


def _issues(draft: dict, cases: list[dict], source: str = SOURCE):
    citation = draft["module"]["source_verification"]["corpus_citation_path"]
    content = yaml.safe_dump(draft, sort_keys=False, allow_unicode=True)
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        content, extract_named_scalars=extract_named_scalar_occurrences
    )
    return sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    ).issues


def _requoted(draft: dict, old: str, new: str) -> dict:
    """The draft for a page that prints ``new`` where the made-up one has ``old``."""

    text = yaml.safe_dump(draft, sort_keys=False, allow_unicode=True, width=10**6)
    return yaml.safe_load(text.replace(old, new))


def _verdict(draft: dict, cases: list[dict], source: str = SOURCE) -> str:
    checks = [issue.check for issue in _issues(draft, cases, source)]
    return "refused" if UNWITNESSED in checks else "passes"


# --- The right draft ----------------------------------------------------------


@pytest.mark.parametrize(
    "printed",
    (
        "03/01/2026",
        "3/1/2026",
        # Without a leading zero the date also reads as a printed `a / b / c`.
        "10/1/2025",
        "12/31/2025",
        "1/1/14",
        "31/03/2025",
    ),
)
def test_a_right_draft_passes_whatever_date_the_sentence_prints(printed: str):
    source = SOURCE.replace("03/01/2026", printed)
    draft = _requoted(_draft(), "03/01/2026", printed)
    assert _issues(draft, _cases(1500), source) == ()


# --- Each formula beside a right rule for the other use -----------------------

NEW = (
    ("unit_fpl_rate * monthly_poverty_level", 1500),
    ("monthly_poverty_level * 1.50", 1500),
    ("((unit_fpl_rate) * (monthly_poverty_level))", 1500),
)
# Right formulas, and wrong ones that this check has always let through: it only
# compares kinds of operation and numbers.
AS_BEFORE_PASSES = (
    ("unit_fpl_rate * yearly_poverty_level / 12", 1500),
    ("unit_fpl_rate * (yearly_poverty_level / 12)", 1500),
    ("unit_fpl_rate * yearly_poverty_level * (1 / 12)", 1500),
    ("1 / 12 * unit_fpl_rate * yearly_poverty_level", 1500),
    ("unit_fpl_rate / 12 * yearly_poverty_level", 1500),
    ("ceil(unit_fpl_rate * yearly_poverty_level / 12)", 1500),
    ("min(unit_fpl_rate * yearly_poverty_level / 12, 5000)", 1500),
    ("unit_fpl_rate * monthly_poverty_level * 12 / 12", 1500),
    ("unit_fpl_rate * gross_income / 12", 87.5),
)
REFUSED = (
    # No rate, a wrong rate, the rate on another amount.
    ("monthly_poverty_level", 1000),
    ("1.85 * monthly_poverty_level", 1850),
    ("150 * monthly_poverty_level", 150000),
    ("monthly_poverty_level / unit_fpl_rate", 1000 / 1.5),
    ("unit_fpl_rate * gross_income", 1050),
    # More than one amount, or more than the product.
    ("unit_fpl_rate * (monthly_poverty_level + monthly_poverty_level)", 3000),
    ("unit_fpl_rate * min(monthly_poverty_level, gross_income)", 1050),
    ("unit_fpl_rate * max(monthly_poverty_level, gross_income)", 1500),
    ("unit_fpl_rate * (yearly_poverty_level - monthly_poverty_level)", 16500),
    ("unit_fpl_rate * ceil(monthly_poverty_level + gross_income)", 2550),
    ("unit_fpl_rate * monthly_poverty_level * gross_income", 1050000),
    ("unit_fpl_rate * monthly_poverty_level * 2", 3000),
    ("unit_fpl_rate * monthly_poverty_level + 1", 1501),
    ("min(unit_fpl_rate * monthly_poverty_level, gross_income)", 700),
    # Twelve times too much, and a level that doesn't say its period.
    ("unit_fpl_rate * yearly_poverty_level", 18000),
    ("unit_fpl_rate * federal_poverty_level", 1500),
    # The only change to what passed: a twelfth of the monthly amount.
    ("unit_fpl_rate * monthly_poverty_level / 12", 125),
    ("unit_fpl_rate * (1 / 12) * monthly_poverty_level", 125),
)


@pytest.mark.parametrize(("formula", "value"), (*NEW, *AS_BEFORE_PASSES))
def test_a_formula_that_passes(formula: str, value: float):
    assert _verdict(_draft(formula), _cases(value)) == "passes"


@pytest.mark.parametrize(("formula", "value"), REFUSED)
def test_a_formula_that_is_refused(formula: str, value: float):
    # The rule for the second use is right and quotes the same opening.
    (issue,) = [
        issue
        for issue in _issues(_draft(formula), _cases(value))
        if issue.check == UNWITNESSED
    ]
    assert "150% of the current Federal Poverty Level" in issue
    assert ADVICE in issue
    in_both = _draft(formula, formula.replace("unit_fpl_rate", "report_fpl_rate"))
    assert _verdict(in_both, _cases(value, value)) == "refused"


# --- Which rule shows the product ---------------------------------------------


def _quoting(draft: dict, name: str, *quotes: str) -> dict:
    """A copy of the draft whose rule quotes these words for its formula."""

    draft = copy.deepcopy(draft)
    (rule,) = [r for r in draft["rules"] if r["name"] == name]
    rule["metadata"]["proof"]["atoms"][:-1] = [
        _atom("versions[0].formula", "formula", quote) for quote in quotes
    ]
    return draft


@pytest.mark.parametrize(
    ("draft", "value"),
    (
        (_draft(unit_rate="1.85"), 1850),
        (_draft("unit_fpl_rate * gross_income"), 1050),
        (_draft("unit_fpl_rate * monthly_poverty_level + 1"), 1501),
    ),
)
@pytest.mark.parametrize(
    "quotes", ((OPENING, SECOND), (OPENING, "Effective 03/01/2026"), (OPENING,))
)
def test_a_rule_for_another_use_does_not_stand_in(draft, value, quotes):
    # Its two cases would be enough for both uses.
    draft = _quoting(draft, "report_income_limit", *quotes)
    assert _verdict(draft, _cases(value)) == "refused"


@pytest.mark.parametrize(
    ("quote", "verdict"),
    (
        (FIRST, "passes"),
        ("gross monthly income of sample units", "passes"),
        (f"{OPENING}\n\n● {FIRST}\n\n● {SECOND}", "refused"),
        # Both uses print these words, or the opening does.
        ("Effective 03/01/2026, the maximum gross monthly income", "refused"),
        (OPENING, "refused"),
        (SECOND, "refused"),
    ),
)
def test_the_rule_quotes_words_that_only_its_own_use_prints(quote, verdict):
    draft = _quoting(_draft(), "unit_income_limit", OPENING, quote)
    assert _verdict(draft, _cases(1500)) == verdict


def test_a_sentence_without_a_colon():
    sentence = (
        "Effective 03/01/2026, the maximum gross monthly income of sample units "
        "is 150% of the federal poverty level."
    )
    for formula, value, verdict in (
        ("{}_fpl_rate * monthly_poverty_level", 1500, "passes"),
        ("{}_fpl_rate * (monthly_poverty_level + gross_income)", 2550, "refused"),
    ):
        draft = _draft(formula.format("unit"), formula.format("report"))
        draft = _requoted(_requoted(draft, OPENING, sentence), FIRST, sentence)
        assert _verdict(draft, _cases(value, value), sentence) == verdict


def test_a_quotation_of_another_page_does_not_count():
    draft = _quoting(_draft(), "unit_income_limit", OPENING, FIRST)
    (rule,) = [r for r in draft["rules"] if r["name"] == "unit_income_limit"]
    source = rule["metadata"]["proof"]["atoms"][1]["source"]
    source["corpus_citation_path"] = CITATION.replace("block-1", "block-2")
    assert _verdict(draft, _cases(1500)) == "refused"


def test_a_draft_whose_cases_never_reach_the_product_is_refused():
    assert _verdict(_draft(), [_case(1500, 1500, "2025-01")]) == "refused"
    only_the_other_use = _cases(1500)
    for case in only_the_other_use:
        del case["output"][f"{PREFIX}unit_income_limit"]
    assert _verdict(_draft(), only_the_other_use) == "refused"


# --- Sentences that are read as before ----------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "divided"),
    (
        # A percentage of another amount.
        (OPENING, OPENING.replace("the current", "income below the"), "passes"),
        # A yearly amount.
        ("gross monthly income of", "gross annual income of", "passes"),
        # Another percentage beside it, which this formula lacks.
        ("sample units.", "sample units, or 20% of their income.", "refused"),
    ),
)
def test_another_dated_sentence_still_asks_for_a_division(old, new, divided):
    source = SOURCE.replace(old, new)
    draft = _requoted(_draft(), old, new)
    issues = _issues(draft, _cases(1500), source)
    refused = [issue for issue in issues if issue.check == UNWITNESSED]
    assert refused and not any(ADVICE in issue for issue in refused)
    twelfth = "{}_fpl_rate * gross_income / 12"
    draft = _draft(twelfth.format("unit"), twelfth.format("report"))
    draft = _requoted(draft, old, new)
    assert _verdict(draft, _cases(87.5, 87.5), source) == divided


def test_the_caption_of_a_table_asks_for_no_product():
    # There the printed amounts are the rule.
    caption = "Sample Income Standard (150% of the Federal Poverty Level)"
    source = (
        f"{caption}\n\nEffective 03/01/2026\n\nUnit Size Maximum Monthly Income "
        "1 $1100 2 $1500 Each Additional Participant, add $400"
    )
    draft = _requoted(_requoted(_draft(), FIRST, caption), SECOND, caption)
    issues = _issues(draft, _cases(1500), source)
    (issue,) = [i for i in issues if i.check == UNWITNESSED]
    assert ADVICE not in issue


def test_a_sentence_without_a_date_is_judged_as_before():
    # There the check doesn't ask what the percentage is taken of.
    source = SOURCE.replace("Effective 03/01/2026, t", "T")
    draft = _requoted(_draft(), "Effective 03/01/2026, t", "T")
    assert _verdict(draft, _cases(1500), source) == "passes"
    for formula, value in (
        ("unit_fpl_rate * gross_income", 1050),
        ("unit_fpl_rate * monthly_poverty_level / 12", 125),
    ):
        draft["rules"][2]["versions"][0]["formula"] = formula
        assert _verdict(draft, _cases(value), source) == "passes"


# --- The parts ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "share"),
    (
        ("Effective 1/1/2026, 133% of FPL", 1.33),
        ("120.5 per cent of the federal income poverty guidelines (1/1/2026)", 1.205),
        ("From 1/1/2026 133 percent of the current federal poverty line", 1.33),
        ("130% of FPG, that is 130% of FPG, from 1/1/2026", None),
        ("133% of FPL from January 1, 2026", None),
        ("Effective 1/1/2026, the Federal Poverty Level", None),
        ("Effective 1/1/2026, 20% of earned income", None),
        ("Effective 1/1/2026, 20% of income below the federal poverty level", None),
        ("Effective 1/1/2026, 20% of the poverty reduction fund", None),
        ("Effective 1/1/2026, from 130% to 200% of FPL", None),
        ("Effective 1/1/2026, 200% of FPL or 20% of income", None),
        ("Effective 1/1/2026, 1,150% of FPL", None),
        ("Effective 1/1/2026, 138% of FPL for the annual income", None),
        ("Effective 1/1/2026, 138% of FPL for the income of a year", None),
    ),
)
def test_the_one_share_of_the_poverty_level_beside_a_date(text, share):
    assert dated_poverty_share(text) == (share and pytest.approx(share))


@pytest.mark.parametrize(
    ("text", "blanked"),
    (
        ("From 10/1/2026 on, 1/2 of it", "From _________ on, 1/2 of it"),
        ("10/01/2025-09/30/2026", "__________-__________"),
        ("(1/1/14)", "(______)"),
        # None of these is a whole date.
        ("07/2026", "07/2026"),
        ("10/40/2026", "10/40/2026"),
        ("5/10/12/2026", "5/10/12/2026"),
        ("0.5/12/2026", "0.5/12/2026"),
        ("$5/10/25", "$5/10/25"),
        ("40/10/50", "40/10/50"),
        ("1/1/3026", "1/1/3026"),
    ),
)
def test_only_whole_dates_are_blanked(text: str, blanked: str):
    assert without_slash_dates(text) == blanked.replace("_", "\0")


@pytest.mark.parametrize(
    ("leaf", "expected"),
    (
        ("rate * az_current_monthly_federal_poverty_level", True),
        ("rate * federal_poverty_level_monthly_for_family_size", True),
        ("rate * monthly_fpl_by_size[size]", True),
        ("rate * monthly_federal_income_poverty_guideline", True),
        ("monthly_poverty_guideline_amount * 300 / 200", True),
        ("monthly_poverty_guideline_amount / (2 / 3)", True),
        ("rate * monthly_fpg / 12", False),
        ("monthly_fpg * (rate / 12)", False),
        # Unread, so the check goes on as before.
        ("rate * monthly_fpg / 2", None),
        ("rate / monthly_fpg", None),
        ("rate * monthly_fpg / size", None),
        ("rate * monthly_fpg / 0", None),
        ("rate * -monthly_fpg", None),
        ("rate * federal_poverty_level", None),
        ("rate * monthly_antipoverty_credit", None),
        ("rate * monthly_fpl_ratio", None),
        ("rate * monthly_income_over_poverty_level", None),
        ("rate * poverty_level_for_the_monthly_test", None),
        ("rate * monthly_income_by_band[monthly_fpl]", None),
        ("income <= rate * monthly_fpl", None),
        ("ceil(rate * monthly_fpl)", None),
        ("rate * (monthly_fpl + size * monthly_fpl)", None),
        ("rate", None),
        ("rate *", None),
    ),
)
def test_the_product_that_is_read(leaf: str, expected: bool | None):
    assert is_monthly_share(leaf, 1.5, {"rate": 1.5}) is expected


def test_the_words_after_the_colon_are_the_sentence_s_own():
    text = f"{OPENING}\n\n● {FIRST}"
    page = f"{text}\n\n● {SECOND}"
    assert quotes_own_words([OPENING, FIRST], text, page)
    assert quotes_own_words([FIRST], text, page.replace(" gross", "\n gross"))
    assert not quotes_own_words([text], text, page)
    assert quotes_own_words([FIRST.replace(" gross", "\n gross")], text, page)
    assert not quotes_own_words([OPENING], text, page)
    assert not quotes_own_words([SECOND], text, page)
    assert not quotes_own_words(["Effective  03/01/2026"], text, page)
    assert not quotes_own_words(["", "●"], text, page)
    assert not quotes_own_words([], text, page)
    # Without a colon the whole sentence is its own.
    sentence = "From 1/1/2026 the limit is 133% of FPL."
    assert quotes_own_words(["133% of FPL"], sentence, f"{page} {sentence}")
    # A colon with nothing after it ends no opening.
    assert quotes_own_words(["133% of FPL"], f"{sentence}: ", f"{page} {sentence}")
    assert not quotes_own_words([SECOND], f"{sentence}: ", f"{page} {sentence}")


@pytest.mark.parametrize(
    "end",
    (
        ":",
        "",
        "—",
        ":\n● ",
        "\n● ",
        "\n\n",
        "\n",
        ": ",
        " ● ",
        " • ",
        "— ",
        "– ",
        "–\n",
    ),
)
def test_no_rule_that_quotes_the_opening_covers_a_wrong_first_rule(end: str):
    # The opening and the first entry are one clause, however the list is printed.
    opening = OPENING.rstrip(":") + end
    gap = "" if end[-1:] in ("\n", " ") else "\n\n● "
    source = f"{opening}{gap}{FIRST}\n\n● {SECOND}"
    quoted = opening.strip(" \n●•")
    assert _issues(_requoted(_draft(), OPENING, quoted), _cases(1500), source) == ()
    wrong = _requoted(_draft(unit_rate="1.85"), OPENING, quoted)
    assert _verdict(wrong, _cases(1850), source) == "refused"


def test_a_sentence_on_two_lines_is_quoted_to_its_end():
    first_line = "Effective 03/01/2026, sample units have a maximum"
    first = f"{first_line} gross monthly income."
    source = SOURCE.replace(FIRST, f"{first_line}\ngross monthly income.")
    whole = _requoted(_draft(), FIRST, first)
    assert _issues(whole, _cases(1500), source) == ()
    for quote, verdict in (
        ("a maximum gross monthly income", "passes"),
        (first_line, "refused"),
    ):
        draft = _quoting(whole, "unit_income_limit", OPENING, quote)
        assert _verdict(draft, _cases(1500), source) == verdict
    # A dash before a number is a range, not the end of an opening.
    ranged = FIRST.replace("03/01/2026", "03/01/2026–09/30/2026")
    draft = _requoted(_draft(), FIRST, ranged)
    assert _issues(draft, _cases(1500), SOURCE.replace(FIRST, ranged)) == ()


def _future_quote(rule, quote):
    rule["versions"].append({**rule["versions"][0], "effective_from": "2027-01-01"})
    atom = copy.deepcopy(rule["metadata"]["proof"]["atoms"][1])
    atom["path"] = "versions[1].formula"
    atom["source"]["excerpt"] = quote
    rule["metadata"]["proof"]["atoms"].append(atom)


def test_future_formula_cannot_witness_this_year():
    draft = _draft(unit_rate="1.85")
    _future_quote(draft["rules"][-1], FIRST)
    assert _verdict(draft, _cases(1850)) == "refused"
    right = _draft()
    _future_quote(right["rules"][-1], FIRST)
    assert not _issues(right, _cases(1500))


@pytest.mark.parametrize("proof", ["original", "spanning", "future"])
def test_arizona_reporting_cannot_witness_double_the_standard(proof):
    folder = (
        Path(__file__).parent
        / "fixtures/us_replay_benchmark/local-us-az-snap-200-percent-fpl-slash-date-20261225"
    )
    draft = yaml.safe_load((folder / "candidate.yaml").read_text())
    cases = yaml.safe_load((folder / "candidate.test.yaml").read_text())
    page = (folder / "source.txt").read_text()
    if proof == "original":
        assert not _issues(draft, cases, page)
        return

    standard, comparison, reporting = draft["rules"][:3]
    standard["versions"][0]["formula"] += " * 2"
    for case in cases:
        for key in case["output"]:
            if key.endswith("#" + standard["name"]):
                case["output"][key] *= 2
            if key.endswith("#" + comparison["name"]):
                case["output"][key] = "holds"
    if proof == "spanning":
        atoms = reporting["metadata"]["proof"]["atoms"]
        atoms[1]["source"]["excerpt"] = "\n\n".join(page.split("\n\n")[1:4])
    else:
        _future_quote(reporting, page.split("●")[1].split(" (See")[0].strip())
    assert _verdict(draft, cases, page) == "refused"


@pytest.mark.parametrize("end", ("", "—"))
def test_arizona_without_the_colon(end: str):
    folder = Path(__file__).parent / (
        "fixtures/us_replay_benchmark/"
        "local-us-az-snap-200-percent-fpl-slash-date-20261225"
    )
    page = (folder / "source.txt").read_text()
    assert page.count("the following:") == 1
    page = page.replace("the following:", f"the following{end}")
    draft = _requoted(
        yaml.safe_load((folder / "candidate.yaml").read_text()),
        "following:",
        f"following{end}",
    )
    cases = yaml.safe_load((folder / "candidate.test.yaml").read_text())
    assert _issues(draft, cases, page) == ()

    prefix = next(iter(cases[0]["input"])).partition("#")[0] + "#"
    income = f"{prefix}input.az_gross_monthly_income"
    standard, comparison = (f"{prefix}{rule['name']}" for rule in draft["rules"][:2])
    formula = draft["rules"][0]["versions"][0]["formula"]
    rate = formula.partition(" * ")[0]
    for wrong, value in (
        (f"{formula} * 2", lambda right, _income: 2 * right),
        (f"{formula} + 1", lambda right, _income: right + 1),
        (f"{rate} * az_gross_monthly_income", lambda _right, income: 2 * income),
    ):
        draft["rules"][0]["versions"][0]["formula"] = wrong
        changed = copy.deepcopy(cases)
        for case in changed:
            output = case["output"]
            if standard not in output:
                continue
            gross = case["input"].setdefault(income, 900)
            output[standard] = value(output[standard], gross)
            if comparison in output:
                output[comparison] = (
                    "holds" if gross <= output[standard] else "not_holds"
                )
        assert _verdict(draft, changed, page) == "refused", wrong


def test_printed_division_still_counts():
    sentence = (
        "Effective 03/01/2026, the maximum monthly grant is 150% of the federal "
        "poverty level (monthly amount) divided by 12."
    )
    formula = "{}_fpl_rate * monthly_poverty_level / installment_count"
    draft = _draft(formula.format("unit"), formula.format("report"))
    draft["rules"].append(_rule("installment_count", "parameter", FIRST, "12"))
    draft = _requoted(_requoted(draft, OPENING, sentence), FIRST, sentence)
    assert not _issues(draft, _cases(125, 125), sentence)


@pytest.mark.parametrize(
    "division",
    [
        "one-twelfth",
        "two-thirds",
        "1/12",
        "÷ 12",
        "½",
        "divide by 12",
        "in equal twelfths",
        "times a fraction set by the agency",
        "in 12 installments",
        "in twelve installments",
    ],
)
def test_another_division_leaves_the_sentence_unread(division):
    assert dated_poverty_share(f"1/1/26 150% of FPL {division}") is None


def test_words_that_ask_for_no_division():
    # "Over" and "division" stood in the list, and no page divides with them.
    for use in ("sample units over the limit", "clients of the Division"):
        first = f"Effective 03/01/2026, the maximum gross monthly income of {use}."
        source = SOURCE.replace(FIRST, first)
        right = _requoted(_draft(), FIRST, first)
        assert _issues(right, _cases(1500), source) == ()
        wrong = _requoted(_draft("unit_fpl_rate * gross_income"), FIRST, first)
        assert _verdict(wrong, _cases(1050), source) == "refused"


@pytest.mark.parametrize(
    "words",
    (
        "paid in 12 equal installments",
        "paid in twelve equal monthly installments",
        "spread equally across 12 months",
        "split into 12 equal parts",
    ),
)
def test_a_division_by_twelve_in_other_words(words):
    sentence = (
        "Effective 03/01/2026, the grant is 150% of the federal poverty level "
        f"(monthly amount), {words}."
    )
    for step, value, verdict in (
        (" / installment_count", 125, "passes"),
        ("", 1500, "refused"),
        (" / 52", 1500 / 52, "refused"),
        (" * installment_count", 18000, "refused"),
    ):
        formula = "{}_fpl_rate * monthly_poverty_level" + step
        draft = _draft(formula.format("unit"), formula.format("report"))
        if "installment_count" in step:
            draft["rules"].append(_rule("installment_count", "parameter", FIRST, "12"))
        draft = _requoted(_requoted(draft, OPENING, sentence), FIRST, sentence)
        assert _verdict(draft, _cases(value, value), sentence) == verdict, step


@pytest.mark.parametrize(
    "period",
    [
        "per calendar year",
        "per annum",
        "each taxable year",
        "per fiscal year",
        "in two years",
        "annually",
        "yearly",
        "annual",
    ],
)
@pytest.mark.parametrize(
    "suffix, value, verdict", [("", 1500, "refused"), (" / 12", 125, "passes")]
)
def test_yearly_language_leaves_both_products_alone(period, suffix, value, verdict):
    sentence = f"Effective 03/01/2026, the maximum grant for sample units {period}."
    draft = _requoted(
        _draft("unit_fpl_rate * monthly_poverty_level" + suffix), FIRST, sentence
    )
    issues = _issues(draft, _cases(value), SOURCE.replace(FIRST, sentence))
    assert not any(ADVICE in issue for issue in issues)
    # Main also requires evidence for the number in "two years".
    refused = period == "in two years" or verdict == "refused"
    assert any(issue.check == UNWITNESSED for issue in issues) == refused


@pytest.mark.parametrize(
    "prefix", ["half", "twice", "excess_over", "non", "other", "az_half"]
)
def test_transformed_level_is_unread(prefix):
    assert is_monthly_share(f"rate * {prefix}_monthly_fpl", 1.5, {"rate": 1.5}) is None


@pytest.mark.parametrize("prefix", ["arizona", "the_current", "new_york", "us_az"])
def test_jurisdiction_or_plain_prefix(prefix):
    assert is_monthly_share(f"rate * {prefix}_monthly_fpl", 1.5, {"rate": 1.5})


@pytest.mark.parametrize(
    "extra", ["1,000%", "1,000 percent", "ten per cent", "100%", "%"]
)
def test_count_even_unparsed_percentages(extra):
    assert dated_poverty_share(f"1/1/26 100% of FPL plus {extra} of FPL") is None


def test_the_version_that_the_case_ran_quotes_its_words():
    draft = _draft()
    rule = draft["rules"][2]
    _future_quote(rule, OPENING)
    assert _issues(draft, _cases(1500)) == ()
    later = [_case(1500, period=period) for period in ("2027-03", "2027-10")]
    assert _verdict(draft, later) == "refused"
    rule["metadata"]["proof"]["atoms"][-1]["source"]["excerpt"] = FIRST
    assert _verdict(draft, later) == "passes"
    # Without a period nobody knows which version ran, so no quotation counts.
    assert not sc._quotes_dated_entry(rule, {}, FIRST, SOURCE, CITATION)
    for case in (cases := _cases(1500)):
        del case["period"]
    assert _verdict(draft, cases) == "refused"
    assert _verdict(_draft(), cases) == "passes"


@pytest.mark.parametrize(
    ("step", "without_rule", "with_rule", "with_known_operations"),
    (("", False, True, False), (" / 12", True, False, True)),
)
def test_the_date_is_read_only_for_a_known_rule_and_its_own_text(
    step, without_rule, with_rule, with_known_operations
):
    # Three other callers name no rule. A form can say which operations it asks for.
    profile = _numeric_profile_for_citation_path(CITATION)
    text = SOURCE.partition(
        "\n\n● Effective 03/01/2026, the maximum gross monthly income for"
    )[0]
    matches = functools.partial(
        sc._formula_execution_matches_source_branch,
        sc._FormulaExecution((), "1.5 * monthly_poverty_level" + step, None, False, {}),
        sc.SourceStructureBranch((), "formula-clause", "clause", text, 0, len(text)),
        interval=None,
        formula_environment={},
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        numeric_value_is_grounded=numeric_value_is_grounded,
        source_text=SOURCE,
        corpus_citation_path=CITATION,
        case=_case(1500),
    )
    rule = _draft()["rules"][2]
    assert matches() is without_rule
    assert matches(source_rule=rule) is with_rule
    kinds = frozenset({"multiply", "divide"})
    known = matches(source_rule=rule, source_operation_kinds=kinds)
    assert known is with_known_operations


def test_only_formula_atoms_and_entry_words_count():
    draft = _quoting(_draft(), "unit_income_limit", OPENING)
    assert _verdict(draft, _cases(1500)) == "refused"
    assert not quotes_own_words(["Opening:Entry"], "Opening:Entry", "Opening:Entry")
    assert not quotes_own_words(["aba"], "ababa", "ababa")
    assert not quotes_own_words([FIRST], FIRST, SECOND)
    assert not quotes_own_words(["monthly income"], FIRST, SOURCE.replace(" ", "  "))
    assert "nothing of the opening of a list" in ADVICE
    assert "another entry" in ADVICE


@pytest.mark.parametrize(
    "word", ["years", "annual", "annually", "yearly", "annum", "year"]
)
def test_year_words_alone_suffice(word):
    assert dated_poverty_share(f"1/1/26 100% of FPL ({word})") is None
