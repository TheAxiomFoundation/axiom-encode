"""A printed "100 percent" with a named share of 1 is read like 130 percent.

The checks for a witnessed computation and a witnessed rounding simplified
``level * share`` with a share of 1 to ``level`` before they compared it with the clause.
So "The net income limit is 100% of the FPL" refused the product that the same sentence
with 130 percent accepts. The yardstick here is that sentence: whatever a page with 130
percent and a rate of 1.3 gets, the page with 100 percent and a rate of 1 gets too.

The drafts are made up. The sentences are made up or come from State manuals.
"""

from __future__ import annotations

import functools
import math
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.hundred_percent_share import at_another_percentage
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"
CITATION = "us-ga/manual/sample/net-income/block-1"
PREFIX = "us-ga:policies/sample/net-income/block-1#"
SENTENCE = "The net income limit is {} of the FPL."
HUNDRED = SENTENCE.format("100%")
ROUNDING = "complete-source-unit:tests/rounding-unwitnessed"
MONEY = {"entity": "Household", "dtype": "Money", "period": "Month", "unit": "USD"}
SPELLINGS = ("100%", "100 %", "100 percent", "100 per cent", "one hundred percent")


def _rule(name: str, kind: str, formula: str, quote: str, **fields) -> dict:
    atoms = [
        {
            "path": f"versions[0].{field}",
            "kind": proof,
            "source": {"corpus_citation_path": CITATION, "excerpt": quote},
        }
        for field, proof in (
            ("formula", "amount" if kind == "parameter" else "formula"),
            ("effective_from", "effective_period"),
        )
    ]
    return {
        "name": name,
        "kind": kind,
        **fields,
        "source": "Sample page",
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": "2025-10-01", "formula": formula}],
    }


def _share(value: str = "1.00", quote: str = HUNDRED, name="share", dtype="Rate"):
    return _rule(name, "parameter", value, quote, dtype=dtype)


def _limit(formula: str, quote: str = HUNDRED, name: str = "net_income_limit"):
    return _rule(name, "derived", formula, quote, **MONEY)


def _issues(rules: list[dict], cases: list[tuple[dict, dict]], source: str):
    """The findings for a draft; a case is its inputs and its asserted outputs."""

    names = {name for inputs, _outputs in cases for name in inputs}
    draft = {
        "format": "rulespec/v1",
        "module": {
            "source_verification": {"corpus_citation_path": CITATION},
            "summary": "A share of the poverty level.",
        },
        "rules": rules,
        "inputs": [{"name": name, **MONEY} for name in sorted(names)],
    }
    tests = [
        {
            "name": f"case {number}",
            "period": "2026-01",
            "input": {f"{PREFIX}input.{name}": value for name, value in given.items()},
            "output": {f"{PREFIX}{name}": value for name, value in asserted.items()},
        }
        for number, (given, asserted) in enumerate(cases)
    ]
    content = yaml.safe_dump(draft, sort_keys=False, allow_unicode=True)
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content, extract_named_scalars=extract_named_scalar_occurrences
    )
    return sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=tests,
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


def _cases(value, **inputs) -> list[tuple[dict, dict]]:
    """Three levels, with the limit that ``value`` gives for each."""

    given = [
        {"level": level, "other_level": level + 300, "extra": 50, **inputs}
        for level in (1200.5, 1800.7, 2220.3)
    ]
    return [(row, {"net_income_limit": value(row)}) for row in given]


def _level(row: dict) -> float:
    return row["level"]


def _value(formula: str, rate: float):
    names = {"min": min, "max": max, "floor": math.floor, "ceil": math.ceil}
    return lambda row: eval(formula, names, {**row, "share": rate, "months": 12})  # noqa: S307


def _checks(rules: list[dict], cases, source: str = HUNDRED) -> list[str]:
    """The two checks that this is about, among all findings."""

    found = [issue.check for issue in _issues(rules, cases, source)]
    return sorted(check for check in found if check in (UNWITNESSED, ROUNDING))


def _refused(rules: list[dict], cases, source: str = HUNDRED) -> bool:
    return UNWITNESSED in _checks(rules, cases, source)


def _as_on_main(monkeypatch) -> None:
    monkeypatch.setattr(sc, "prints_hundred_percent", lambda *_args: False)


# --- Parity with 130 percent ----------------------------------------------------

STATE_MANUALS = (
    # Georgia, Oklahoma, Delaware, Mississippi, Louisiana, Rhode Island, New York
    "The net income limit is {} of the FPL.",
    "Net monthly income is set at {} of the FPL.",
    "The net income eligibility will be {} of the Federal income poverty level.",
    "The net income eligibility standard is {} of the annual Federal income poverty "
    "level.",
    "The net income eligibility standard is {} of the non-farm Federal income poverty "
    "level (see Chart in J-300-SNAP).",
    "The net income eligibility standards for the Supplemental Nutrition Assistance "
    "Program for the contiguous forty-eight (48) States, the District of Columbia, the "
    "Virgin Islands and Guam is {} of the Federal income poverty level.",
    "The monthly net income eligibility standard is {} of the annual federal income "
    "poverty level divided by 12.",
    # Washington, Indiana, Illinois, Massachusetts, Pennsylvania, Florida, Hawaii
    "The net income standard is based on {} of the federal poverty level.",
    "The countable net income standard is {} of the Federal Poverty Level.",
    "The QMB income standard is {} of the Federal Poverty Level (FPL).",
    "A client who is eligible for SNAP benefits will receive {} of the SNAP benefit "
    "allotment listed in the Program Issuance Tables.",
    "Households must pass the net income test of {} of the FPIG.",
    "If the SFU does not meet the 200% income limit, the SFU must meet the net income "
    "limit of {} of the federal poverty level for the AG size and the asset limit of "
    "$4,500.",
    "For persons in independent living arrangements, the monthly standard of need shall "
    "be {} of the federal poverty level established by the federal government in 2006.",
    # 7 CFR 273.10(e)(4)
    "The maximum SNAP allotments must be based on {} of the cost of the TFP as defined "
    "in \u00a7 271.2 of this chapter for the preceding June, rounded to the nearest lower "
    "dollar increment.",
)
OUTSIDE_REVIEW = (
    "The net income limit is {} of the FPL capped by the gross income limit.",
    "The net income limit is {} of the FPL subject to a ceiling.",
    "Double each amount below.\nThe net income limit is {} of the FPL.",
    "The benefit is {} of the FPL (see the table and add the supplement).",
    "The net income limit mustn't be {} of the FPL.",
)
ENDS = (
    # A bound, a condition, a doubt.
    "is not less than {} of the FPL.",
    "is at least {} of the FPL.",
    "is a minimum of {} of the FPL.",
    "is up to {} of the FPL.",
    "is not {} of the FPL.",
    "is less than or equal to {} of the FPL.",
    "must be at or below {} of the FPL.",
    "cannot exceed {} of the FPL.",
    "may be {} of the FPL.",
    "is approximately {} of the FPL.",
    "is the lesser of {} of the FPL and the need standard.",
    "applies if income is {} of the FPL.",
    # Another number, amount or step.
    "is {} of the FPL plus $1.",
    "is {} of the FPL plus $20.",
    "is {} of the FPL plus the disregard.",
    "is {} of the FPL and the disregard.",
    "is {} of the FPL less the disregard.",
    "is {} of the FPL reduced by the disregard.",
    "is {} of the FPL for each member.",
    "is {} of half the FPL.",
    "is twice {} of the FPL.",
    "is {} of the FPL for a household of 1.",
    "is {} of the FPL for one person.",
    "is {} of the FPL for the first person.",
    "is {} of the FPL for six months.",
    "is {} of the FPL for two or six months.",
    "is {} of the FPL. It is then doubled.",
    "is {} of the FPL, rounded to the nearest dollar.",
    "is {} of the FPL, rounded up to the next whole dollar.",
    "is {} or 150% of the FPL.",
    "is 150% of the FPL. The other limit is {} of the FPL.",
    "is {} of the yearly level divided by 4.",
    "is {} of the yearly level divided by twelve.",
    "is {} of the yearly level divided by 12, rounded up.",
    "is one-twelfth of {} of the yearly level.",
    # Dates and tables.
    "is {} of the federal poverty level effective 03/01/2026.",
    "is {}.",
    "(({}) of Federal Poverty Level)",
    "{} of Poverty 1 $1,305 2 $1,763",
)
SENTENCES = (
    *STATE_MANUALS,
    *OUTSIDE_REVIEW,
    *(f"The net income limit {end}" for end in ENDS),
    "Effective October 1, 2025, the net income limit is {} of the FPL.",
    "Section 12: Standards A. Income 1. The gross standard is 200% of the yearly level "
    "divided by 12. 2. The net standard is {} of the yearly level divided by 12.",
    "Double each amount:\n(a) The asset limit is the amount in the table.\n(b) The net "
    "income limit is {} of the FPL.",
    "The resource test counts {} of cash on hand.\n\nThe net income limit is {} of the "
    "FPL.",
)
SPELLED = (
    ("100%", "130%"),
    ("100 percent", "130 percent"),
    ("one hundred percent", "one hundred thirty percent"),
    ("one hundred percent (100%)", "one hundred thirty percent (130%)"),
)


def _outcome(sentence: str, printed: str, rate: float, formula: str) -> list[str]:
    source = sentence.replace("{}", printed)
    rules = [
        _share(str(rate), source),
        _share("12", source, "months", "Count"),
        _limit(formula, source),
    ]
    return _checks(rules, _cases(_value(formula, rate)), source)


@pytest.mark.parametrize("sentence", SENTENCES)
def test_a_sentence_gets_what_it_gets_with_130_percent(sentence: str):
    for formula in ("level * share", "level * share / months", "ceil(level * share)"):
        with_130 = _outcome(sentence, "130%", 1.3, formula)
        assert _outcome(sentence, "100%", 1.0, formula) == with_130, formula
    for hundred, other in SPELLED[1:]:
        with_130 = _outcome(sentence, other, 1.3, "level * share")
        assert _outcome(sentence, hundred, 1.0, "level * share") == with_130, hundred


@pytest.mark.parametrize(
    "sentence",
    (
        SENTENCE,
        "The net income limit is {} of the yearly FPL divided by 12.",
        "The net income limit is {} of the FPL, rounded down to the next lower dollar.",
    ),
)
@pytest.mark.parametrize(
    "formula",
    (
        "level",
        "share",
        "share * level",
        "level / share",
        "level * share + extra",
        "level * share - extra",
        "(level + extra) * share",
        "level * share * 2",
        "level * share * share",
        "level * (share - share)",
        "level * share / 12",
        "level * share / 6",
        "level / months * share",
        "level / months",
        "floor(level * share)",
        "floor(level) * share",
        "floor(level * share / months)",
        "floor(level)",
        "min(level * share, 5000)",
        "max(level, extra) * share",
        "-level * share",
    ),
)
def test_a_formula_gets_what_it_gets_with_130_percent(sentence: str, formula: str):
    with_130 = _outcome(sentence, "130%", 1.3, formula)
    assert _outcome(sentence, "100%", 1.0, formula) == with_130


@pytest.mark.parametrize("sentence", STATE_MANUALS)
def test_the_right_product_passes_for_state_manuals(sentence: str):
    """In the spelling and with the formula that pass with 130 percent."""

    right = "level * share"
    if "divided" in sentence:
        right = "level * share / months"
    elif "rounded" in sentence:
        right = "floor(level * share)"
    spelled = "100%" if "(48)" not in sentence else "one hundred percent (100%)"
    if any(number in sentence for number in ("$4,500", "J-300", "2006")):
        # The second number is asked of this formula too, as with 130 percent.
        assert _outcome(sentence, spelled, 1.0, right) == [UNWITNESSED]
        return
    assert _outcome(sentence, spelled, 1.0, right) == []


def test_a_wrong_divisor():
    sentence = "The net income limit is 100% of the yearly FPL divided by 12."
    for divisor, refused in ((12, False), (6, True)):
        rules = [
            _share(quote=sentence),
            _share(str(divisor), sentence, "months", "Count"),
            _limit("level * share / months", sentence),
        ]
        cases = _cases(lambda row: row["level"] / divisor)
        assert _refused(rules, cases, sentence) is refused, divisor
        written = [rules[0], _limit(f"level * share / {divisor}", sentence)]
        assert _refused(written, cases, sentence) is refused, divisor


@pytest.mark.parametrize("printed", ("100%", "100 %", "100 per cent", "100.0%"))
def test_other_spellings(printed: str):
    sentence = SENTENCE.format(printed)
    for formula in ("level * share", "share * level"):
        rules = [_share(quote=sentence), _limit(formula, sentence)]
        assert _issues(rules, _cases(_level), sentence) == ()


# --- Two shares ------------------------------------------------------------------


@pytest.mark.parametrize("second", ("131", "150"))
@pytest.mark.parametrize("mixed_up", (False, True))
def test_two_shares_in_one_sentence(second: str, mixed_up: bool):
    """131 is the first percentage that stands in for 100: here it must be another."""

    def checks(first: str) -> list[str]:
        sentence = (
            f"The limit is {first}% of the FPL for households without an elderly "
            f"member, {second}% of the FPL for households with an elderly member."
        )
        rates = int(first) / 100, int(second) / 100
        names = ("share", "elderly_share") if mixed_up else ("elderly_share", "share")
        worth = dict(zip(("share", "elderly_share"), rates))
        rules = [
            _share(str(rates[0]), sentence),
            _share(str(rates[1]), sentence, "elderly_share"),
            _limit(
                f"if elderly > 0: level * {names[0]} else: level * {names[1]}", sentence
            ),
        ]
        cases = [
            case
            for elderly in (0, 1)
            for case in _cases(
                lambda row: row["level"] * worth[names[0 if elderly else 1]],
                elderly=elderly,
            )
        ]
        return _checks(rules, cases, sentence)

    assert checks("100") == checks("130")


@pytest.mark.parametrize(
    ("sentence", "formula"),
    (
        ("The net income limit is sixfold {} of the FPL.", "level * share"),
        ("The net limit is twice {} of the FPL for six months.", "level * share * 6"),
    ),
)
def test_a_worded_stand_in_is_no_worded_multiple(sentence: str, formula: str):
    """Six or two hundred percent stands in for "one hundred percent"."""

    for printed, rate in (
        ("one hundred thirty percent", 1.3),
        ("one hundred percent", 1.0),
    ):
        assert _outcome(sentence, printed, rate, formula) == [UNWITNESSED]


def test_only_one_of_two_shares_in_the_formula():
    for second in ("131", "150"):
        sentence = f"The limit is 100% of the FPL and {second}% of the other level."
        rules = [_share(quote=sentence), _limit("level * share", sentence)]
        assert _refused(rules, _cases(_level), sentence)


@pytest.mark.parametrize("percent", ("130", "100"))
def test_two_clauses_with_a_share_each_in_one_rule(percent: str):
    """Simplified, both branches of the rule are the level, one witness for two."""

    old = f"The limit for elderly households is {percent}% of the FPL."
    new = f"The limit for other households is {percent}% of the FPL."
    rate = int(percent) / 100
    rules = [
        _share(str(rate), old, "elderly_share"),
        _share(str(rate), new, "other_share"),
        _limit(
            "if elderly > 0: level * elderly_share else: level * other_share",
            f"{old} {new}",
        ),
    ]
    cases = [
        case
        for elderly in (0, 1)
        for case in _cases(lambda row: row["level"] * rate, elderly=elderly)
    ]
    assert not _refused(rules, cases, f"{old} {new}")


def test_two_sentences_with_their_shares_mixed_up():
    gross = SENTENCE.replace("net", "gross").format("130%")
    source = f"{gross}\n\n{HUNDRED}"

    def checks(gross_share: str, net_share: str) -> list[str]:
        worth = {"share": 1.0, "gross_share": 1.3}
        rules = [
            _share("1.30", gross, "gross_share"),
            _share(),
            _limit(f"level * {gross_share}", gross, "gross_income_limit"),
            _limit(f"level * {net_share}"),
        ]
        cases = [
            (
                row,
                {
                    "gross_income_limit": row["level"] * worth[gross_share],
                    "net_income_limit": row["level"] * worth[net_share],
                },
            )
            for row, _out in _cases(_level)
        ]
        return _checks(rules, cases, source)

    assert checks("gross_share", "share") == []
    assert checks("share", "gross_share").count(UNWITNESSED) == 2
    assert checks("gross_share", "gross_share").count(UNWITNESSED) == 1
    assert checks("share", "share").count(UNWITNESSED) == 1


# --- Findings that main has --------------------------------------------------------

BY_TWELVE = (
    "The net income limit is 100% of the yearly poverty level divided by 12.",
    "The monthly income limit is the yearly poverty level divided by 12.",
)


@pytest.mark.parametrize("clauses", (BY_TWELVE, BY_TWELVE[::-1]))
def test_a_finding_does_not_move_to_another_clause(monkeypatch, clauses):
    """One case can show one clause. It stays with the clause that main gives it to."""

    source = " ".join(clauses)
    rules = [
        _share(quote=BY_TWELVE[0]),
        _share("12", source, "months", "Count"),
        _limit("level * share / months", source),
    ]
    cases = _cases(lambda row: row["level"] / 12)
    here = [str(issue) for issue in _issues(rules, cases[:1], source)]
    assert not _refused(rules, cases[:2], source)
    _as_on_main(monkeypatch)
    assert here == [str(issue) for issue in _issues(rules, cases[:1], source)]
    assert sum(BY_TWELVE[0] in text for text in here if "formula branch" in text) == 1


def test_findings_that_stay_keep_their_order(monkeypatch):
    other = "The other income limit is 75% of the yearly poverty level."
    source = " ".join((*BY_TWELVE, other))
    rules = [
        _share(quote=BY_TWELVE[0]),
        _share("12", source, "months", "Count"),
        _limit("level * share / months", source),
    ]
    cases = _cases(lambda row: row["level"] / 12)[:1]
    here = [str(issue) for issue in _issues(rules, cases, source)]
    assert _checks(rules, cases, source) == [UNWITNESSED] * 2
    _as_on_main(monkeypatch)
    assert here == [str(issue) for issue in _issues(rules, cases, source)]


DOWN = "rounded down to the next lower dollar."


def test_a_rounding_that_shows_one_clause_does_not_show_two(monkeypatch):
    source = f"The net limit is 100% of the level, {DOWN} The other limit is {DOWN}"
    rules = [_share(quote=source), _limit("floor(level * share)", source)]
    cases = _cases(lambda row: math.floor(row["level"]))
    here = [str(i) for i in _issues(rules, cases, source) if i.check == ROUNDING]
    _as_on_main(monkeypatch)
    assert here == [
        str(i) for i in _issues(rules, cases, source) if i.check == ROUNDING
    ]
    assert len(here) == 1


@pytest.mark.parametrize("percent", ("130", "100"))
def test_two_roundings_with_a_share_each_in_one_formula(percent: str):
    net = f"The net part is {percent}% of the level, {DOWN}"
    other = f"The other part is {percent}% of the level, {DOWN}"
    rate = int(percent) / 100
    rules = [
        _share(str(rate), net, "net_share"),
        _share(str(rate), other, "other_share"),
        _limit(
            "floor(level * net_share) + floor(level * other_share)", f"{net} {other}"
        ),
    ]
    cases = _cases(lambda row: 2 * math.floor(row["level"] * rate))
    assert ROUNDING not in _checks(rules, cases, f"{net} {other}")


@pytest.mark.parametrize("reverse", (False, True))
def test_a_rounding_finding_does_not_move_to_another_clause(monkeypatch, reverse):
    clauses = [
        "The net limit is 100% of the level, rounded down to the next lower dollar.",
        "The gross limit is the level times 1.5, rounded down to the next lower dollar.",
    ]
    source = " ".join(clauses[::-1] if reverse else clauses)
    rules = [
        _share(quote=clauses[0]),
        _limit("floor(level * share)", clauses[0]),
        _limit("floor(level * 1.5)", clauses[1], "gross_income_limit"),
    ]
    cases = [
        (
            row,
            {
                "net_income_limit": math.floor(row["level"]),
                "gross_income_limit": math.floor(row["level"] * 1.5),
            },
        )
        for row, _out in _cases(_level)
    ]
    assert _checks(rules, cases, source) == []
    left_open = [issue.check for issue in _issues(rules, cases, source)]
    _as_on_main(monkeypatch)
    assert ROUNDING in [issue.check for issue in _issues(rules, cases, source)]
    assert ROUNDING not in left_open


def test_what_passed_on_main_still_passes():
    """These never lost their number, so the finding never hit them."""

    for formula in (
        "level * (share + share) - level * share",
        "level * share + level * extra - level * extra",
    ):
        rules = [_share(), _limit(formula)]
        assert not _refused(rules, _cases(_level))


# --- Which 1 is the printed 100 percent ----------------------------------------------


def test_a_share_with_another_value():
    for printed, value in (
        ("100%", "1.30"),
        ("100%", "0.99"),
        ("100%", "100"),
        ("130%", "1.00"),
        ("99%", "1.00"),
        ("1,100%", "1.00"),
        ("0.100%", "1.00"),
    ):
        sentence = SENTENCE.format(printed)
        rules = [_share(value, sentence), _limit("level * share", sentence)]
        cases = _cases(lambda row: row["level"] * float(value))
        assert _refused(rules, cases, sentence), (printed, value)


def test_a_one_that_nothing_names():
    for formula in ("level", "level * 1", "level * 1.00", "level + 0"):
        assert _refused([_share(), _limit(formula)], _cases(_level)), formula


def test_a_clause_without_the_percentage_is_read_as_on_main(monkeypatch):
    """The one place where 130 percent gets more: a 1.3 also shows this multiplication."""

    above = "Each amount below is multiplied by the number of members:"
    for percent, rate, refused in (("130%", 1.3, False), ("100%", 1.0, True)):
        source = f"{above}\n(a) {SENTENCE.format(percent)}"
        rules = [_share(str(rate), source), _limit("level * share", source)]
        cases = _cases(lambda row: row["level"] * rate)
        texts = [
            str(i) for i in _issues(rules, cases, source) if i.check == UNWITNESSED
        ]
        assert bool(texts) is refused
    assert len(texts) == 1 and above in texts[0]
    _as_on_main(monkeypatch)
    assert texts[0] in [str(issue) for issue in _issues(rules, cases, source)]


@pytest.mark.parametrize("dtype", ("Count", "Integer", "Boolean", "Money", "Decimal"))
def test_a_one_that_is_no_rate(dtype: str):
    rules = [_share("1", name="smallest_household", dtype=dtype)]
    rules.append(_limit("level * smallest_household"))
    assert _refused(rules, _cases(_level))


def test_a_one_that_is_an_input_or_a_rule():
    derived = _rule("share", "derived", "1", HUNDRED, **MONEY | {"dtype": "Rate"})
    cases = [(row, {**out, "share": 1}) for row, out in _cases(_level)]
    assert _refused([derived, _limit("level * share")], cases)
    assert _refused([_limit("level * share")], _cases(_level, share=1))


@pytest.mark.parametrize(
    "quote",
    (
        "The resource test counts 100% of cash on hand.",
        "The gross income limit is 130% of the FPL.",
        "The net income limit",
    ),
)
def test_a_one_that_quotes_other_words(quote: str):
    gross = SENTENCE.replace("net", "gross").format("130%")
    source = f"The resource test counts 100% of cash on hand.\n\n{gross} {HUNDRED}"
    rules = [_share(), _limit("level * share")]

    def net_issue(rules):
        return any(
            issue.check == UNWITNESSED and HUNDRED in issue
            for issue in _issues(rules, _cases(_level), source)
        )

    assert not net_issue(rules)
    assert net_issue([_share(quote=quote), rules[1]])


def test_a_one_that_quotes_another_page():
    share = _share()
    share["metadata"]["proof"]["atoms"][0]["source"]["corpus_citation_path"] += "0"
    assert _refused([share, _limit("level * share")], _cases(_level))


def test_a_one_whose_version_in_force_quotes_nothing():
    share = _share()
    share["versions"].append({"effective_from": "2025-12-01", "formula": "1.00"})
    assert _refused([share, _limit("level * share")], _cases(_level))


def test_a_share_beside_the_level_in_a_table():
    levels = _rule(
        "level_by_size", "parameter", "0", HUNDRED, dtype="Money", indexed_by="size"
    )
    del levels["versions"][0]["formula"]
    levels["versions"][0]["values"] = {1: 1200, 2: 1800, 3: 2220}
    rules = [_share(), levels, _limit("level_by_size[size] * share")]
    cases = [
        ({"size": size}, {"net_income_limit": value})
        for size, value in levels["versions"][0]["values"].items()
    ]
    assert not _refused(rules, cases)


# --- The parts of a clause ------------------------------------------------------------


@pytest.mark.parametrize("percent", ("150", "100"))
def test_a_sentence_with_a_slash_date(percent: str):
    """The rule's own quotation is compared with the page, so it changes along."""

    sentence = (
        f"Effective 03/01/2026, the net income limit is {percent}% of the federal "
        "poverty level."
    )
    rate = int(percent) / 100
    formula = "share * monthly_poverty_level"
    rules = [_share(str(rate), sentence), _limit(formula, sentence)]
    cases = [
        ({"monthly_poverty_level": level}, {"net_income_limit": level * rate})
        for level in (1200, 1800)
    ]
    assert not _refused(rules, cases, sentence)
    rules[1] = _limit(f"{formula} / 12", sentence)
    cases = [
        (row, {"net_income_limit": out["net_income_limit"] / 12}) for row, out in cases
    ]
    assert _refused(rules, cases, sentence)


def _match(percent: int, rate: float, shares: dict, printed_operations=None) -> bool:
    cue = f"{percent}% of the following amount:"
    child = "(a) the level."
    execution = sc._FormulaExecution(
        (), "level * share", ("float", "9"), False, {"share": rate}
    )
    branch = sc.SourceStructureBranch(
        ("a",), "clause", "(a)", child, 40, 54, computation_chapeaux=((0, 40, cue),)
    )
    extract = extract_typed_numeric_inventory_occurrences_from_text
    context = {
        "interval": None,
        "formula_environment": {},
        "extract_numeric_occurrences": extract,
        "numeric_value_is_grounded": numeric_value_is_grounded,
        "source_text": f"{cue}\n{child}",
    }
    if printed_operations is not None:
        context["printed_operations"] = printed_operations
        return at_another_percentage(execution, branch, shares, context) is not None
    return sc._formula_execution_matches_source_branch(
        execution, branch, whole_shares=shares, **context
    )


def test_a_percentage_in_the_words_above_a_clause():
    assert _match(130, 1.3, {})
    assert not _match(100, 1.0, {})
    assert _match(100, 1.0, {"share": ("100% of the following amount",)})
    # A quotation of the clause alone, and one of other words.
    assert not _match(100, 1.0, {"share": ("the level",)})
    assert not _match(100, 1.0, {"share": ("100% of the assets",)})


def test_the_rows_of_a_recognized_form_are_read_as_before():
    shares = {"share": ("100% of the following amount",)}

    def printed(bound_form, projection):
        return SimpleNamespace(
            bound_form=bound_form,
            operation_projection=lambda *_args, **_kwargs: projection,
        )

    assert _match(100, 1.0, shares, printed(None, None))
    assert not _match(100, 1.0, shares, printed(object(), None))
    assert not _match(100, 1.0, shares, printed(None, object()))
