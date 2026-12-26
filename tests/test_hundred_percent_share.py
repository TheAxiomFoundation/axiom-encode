"""A printed "100 percent of" one amount, computed with a named share of 1.

The formula check simplified ``level * share`` with a share of 1 to ``level`` before it
looked for the multiplication. So "The net income limit is 100% of the FPL" refused
every formula, while the same sentence with 99 or 130 percent accepted the right one.

All pages and drafts here are made up. Several sentences have the form of a State's
SNAP manual.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.hundred_percent_share import whole_share_divisor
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
        for level in (1200, 1800, 2220)
    ]
    return [(row, {"net_income_limit": value(row)}) for row in given]


def _refused(rules: list[dict], cases, source: str = HUNDRED) -> bool:
    return UNWITNESSED in [issue.check for issue in _issues(rules, cases, source)]


def _level(row: dict) -> float:
    return row["level"]


# --- What passes now -----------------------------------------------------------


@pytest.mark.parametrize("formula", ("level * share", "share * level"))
@pytest.mark.parametrize("printed", SPELLINGS)
def test_a_named_share_of_one_is_the_printed_100_percent(printed: str, formula: str):
    sentence = SENTENCE.format(printed)
    rules = [_share(quote=sentence), _limit(formula, sentence)]
    assert _issues(rules, _cases(_level), sentence) == ()


@pytest.mark.parametrize(
    "sentence",
    (
        "Eligibility is based on the net monthly income limit which is 100% of the FPL.",
        "Net monthly income is set at 100 percent of the FPL.",
        "The net income eligibility will be 100 percent of the Federal poverty level.",
        "The net income standard is based on 100% of the federal poverty level.",
        "Households must pass the net income test of 100% of the FPIG.",
        "A client who is eligible will receive 100% of the benefit allotment listed "
        "in the Program Issuance Tables.",
        "Effective October 1, 2025, the net income limit is 100% of the FPL.",
        "The fee for a full day of care shall be equal to 100 percent of the base rate.",
    ),
)
def test_the_forms_in_which_manuals_print_it(sentence: str):
    rules = [_share(quote=sentence), _limit("level * share", sentence)]
    assert not _refused(rules, _cases(_level), sentence)


def test_a_share_that_quotes_only_the_percentage():
    rules = [_share(quote="100% of the FPL"), _limit("level * share")]
    assert _issues(rules, _cases(_level), HUNDRED) == ()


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


@pytest.mark.parametrize("percent", ("100%", "130%"))
@pytest.mark.parametrize(
    "formula",
    ("level * share / months", "level / months * share", "share * (level / months)"),
)
def test_a_printed_division_by_twelve_is_part_of_it(percent: str, formula: str):
    sentence = (
        f"The monthly net income limit is {percent} of the yearly FPL divided by 12."
    )
    rate = 1.3 if percent == "130%" else 1.0
    rules = [
        _share(str(rate), sentence),
        _share("12", sentence, "months", "Count"),
        _limit(formula, sentence),
    ]
    assert not _refused(rules, _cases(lambda r: r["level"] * rate / 12), sentence)
    # The same product without the division, and a division by another number.
    without = [*rules[:2], _limit("level * share", sentence)]
    assert _refused(without, _cases(lambda r: r["level"] * rate), sentence)


# --- What stays refused ---------------------------------------------------------


def test_other_percentages_are_judged_as_before():
    for printed, share, formula, refused in (
        ("130%", 1.3, "level * share", False),
        ("99%", 0.99, "level * share", False),
        ("130%", 1.3, "level", True),
        ("130%", 1.0, "level * share", True),
        ("99%", 1.0, "level * share", True),
        ("1000%", 1.0, "level * share", True),
        ("1.00%", 1.0, "level * share", True),
    ):
        sentence = SENTENCE.format(printed)
        rules = [_share(str(share), sentence), _limit(formula, sentence)]
        cases = _cases(lambda r: r["level"] * (share if "share" in formula else 1.0))
        assert _refused(rules, cases, sentence) is refused, (printed, share, formula)


@pytest.mark.parametrize(
    ("formula", "value"),
    (
        ("level", _level),
        ("level * 1", _level),
        ("level * 1.00", _level),
        ("level / share", _level),
        ("level + 0", _level),
        ("share", lambda r: 1),
        # A step or an amount that the sentence doesn't state.
        ("level * share + extra", lambda r: r["level"] + 50),
        ("level * share - extra", lambda r: r["level"] - 50),
        ("(level + extra) * share", lambda r: r["level"] + 50),
        ("level * share + other_level", lambda r: 2 * r["level"] + 300),
        ("level * share * extra", lambda r: r["level"] * 50),
        ("level * share * 2", lambda r: r["level"] * 2),
        ("level * share * share", _level),
        ("level * share / 12", lambda r: r["level"] / 12),
        ("min(level * share, 5000)", _level),
        ("max(level, extra) * share", _level),
        ("if extra > 100: level * share else: level", _level),
        ("-level * share", lambda r: -r["level"]),
    ),
)
def test_a_formula_that_does_not_compute_the_sentence(formula: str, value):
    assert _refused([_share(), _limit(formula)], _cases(value))


def test_a_share_with_another_value():
    for value in ("1.30", "0.99", "100"):
        rules = [_share(value), _limit("level * share")]
        cases = _cases(lambda r: r["level"] * float(value))
        assert _refused(rules, cases), value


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
        # The right words with a second percentage, and without the percentage.
        f"The gross income limit is 130% of the FPL. {HUNDRED}",
        "The net income limit",
    ),
)
def test_a_one_that_quotes_other_words(quote: str):
    source = (
        "The resource test counts 100% of cash on hand.\n\n"
        f"The gross income limit is 130% of the FPL. {HUNDRED}"
    )
    gross = SENTENCE.replace("net", "gross").format("130%")
    rules = [
        _share("1.30", gross, "gross_share"),
        _limit("level * gross_share", gross, "gross_income_limit"),
        _share(),
        _limit("level * share"),
    ]
    cases = [
        (row, {**out, "gross_income_limit": row["level"] * 1.3})
        for row, out in _cases(_level)
    ]

    def net_issue(rules):
        return any(
            issue.check == UNWITNESSED and HUNDRED in issue
            for issue in _issues(rules, cases, source)
        )

    assert not net_issue(rules)
    rules[2] = _share(quote=quote)
    assert net_issue(rules)


def test_a_one_that_quotes_another_page():
    share = _share()
    share["metadata"]["proof"]["atoms"][0]["source"]["corpus_citation_path"] += "0"
    assert _refused([share, _limit("level * share")], _cases(_level))


def test_a_one_whose_share_has_another_version():
    share = _share()
    later = {"effective_from": "2025-12-01", "formula": "1.00"}
    share["versions"].append(later)
    # The case reads the later version, which has no quotation of its own.
    assert _refused([share, _limit("level * share")], _cases(_level))


@pytest.mark.parametrize("mixed_up", (False, True))
def test_two_shares_in_one_sentence_are_read_as_before(mixed_up: bool):
    sentence = (
        "The limit is 100 percent of the FPL for households without an elderly member, "
        "130 percent of the FPL for households with an elderly member."
    )
    rules = [_share(quote=sentence), _share("1.30", sentence, "elderly_share")]
    names = ("share", "elderly_share") if mixed_up else ("elderly_share", "share")
    rules.append(
        _limit(
            f"if elderly_members > 0: level * {names[0]} else: level * {names[1]}",
            sentence,
        )
    )
    cases = [
        case
        for elderly in (0, 1)
        for case in _cases(
            lambda r: r["level"] * (1.3 if bool(elderly) != mixed_up else 1.0),
            elderly_members=elderly,
        )
    ]
    assert _refused(rules, cases, sentence)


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
        return [issue.check for issue in _issues(rules, cases, source)]

    assert checks("gross_share", "share") == []
    assert checks("share", "gross_share").count(UNWITNESSED) == 2
    assert checks("gross_share", "gross_share").count(UNWITNESSED) == 1
    assert checks("share", "share").count(UNWITNESSED) == 1


# --- Sentences that say more, or less -------------------------------------------


@pytest.mark.parametrize(
    ("sentence", "divisor"),
    (
        *((SENTENCE.format(printed), 1) for printed in SPELLINGS),
        ("The net standard is 100% of the FPL (see Chart in J-300-SNAP).", 1),
        ("The limit is 100% of the yearly level divided by 12.", 12),
        ("The limit is 100% of the yearly level divided by twelve.", 12),
        # Another division, or more after it.
        ("The limit is 100% of the yearly level divided by 4.", None),
        ("The limit is 100% of the yearly level divided by the months.", None),
        ("The limit is 100% of the yearly level divided by 12, rounded up.", None),
        ("The limit is 100% of the level over 12.", None),
        ("The limit is one-twelfth of 100% of the yearly level.", None),
        # A bound, a condition, a doubt.
        ("The limit is not less than 100 percent of the FPL.", None),
        ("The limit is at least 100% of the FPL.", None),
        ("The limit is a minimum of 100% of the FPL.", None),
        ("The minimum standard is 100% of the FPL.", None),
        ("The limit is up to 100% of the FPL.", None),
        ("The limit is up to a standard of 100% of the FPL.", None),
        ("The limit is not 100% of the FPL.", None),
        ("The limit is less than or equal to 100% of the FPL.", None),
        ("Net income must be at or below 100% of the FPL.", None),
        ("Net income cannot exceed 100% of the FPL.", None),
        ("The limit may be 100% of the FPL.", None),
        ("The limit is approximately 100% of the FPL.", None),
        ("The limit is the lesser of 100% of the FPL.", None),
        ("The limit applies if income is 100% of the FPL.", None),
        ("Households whose income is 100% of the FPL come first.", None),
        # Another number, amount or step.
        ("The limit is 100% of the FPL plus $20.", None),
        ("The limit is 100% of the FPL plus the disregard.", None),
        ("The limit is 100% of the FPL and the disregard.", None),
        ("The limit is 100% of the FPL or the need standard.", None),
        ("The limit is 100% of the FPL, the need standard.", None),
        ("The limit is 100% of the FPL less the disregard.", None),
        ("The limit is 100% of the FPL reduced by the disregard.", None),
        ("The limit is 100% of the FPL for each member.", None),
        ("The limit is 100% of half the FPL.", None),
        ("The limit is 100% of the FPL for a household of 1.", None),
        ("The limit is 100% of the FPL for one person.", None),
        ("The limit for the first person is 100% of the FPL.", None),
        ("The limit is 100% of the FPL. It is then doubled.", None),
        ("The limit is 100% of the FPL, rounded to the nearest dollar.", None),
        ("Twice the limit is 100% of the FPL.", None),
        ("The limit is 100% or 130% of the FPL.", None),
        ("The limit is 130% of the FPL. The other is 100% of the FPL.", None),
        # No share of an amount.
        ("The limit is 100%.", None),
        ("The account is 100% available.", None),
        ("The limit is 130% of the FPL.", None),
        ("The limit is 1100% of the FPL.", None),
        ("The limit is 1,100% of the FPL.", None),
        ("The limit is 0.100% of the FPL.", None),
        ("The limit is 130-100% of the FPL.", None),
        ("The limit is two hundred percent of the FPL.", None),
        ("The limit is one hundred one percent of the FPL.", None),
        ("Net Monthly Income Limit (100% of Federal Poverty Level)", None),
        ("Net Monthly Income Limit 100% of Poverty 1 $1,305 2 $1,763", None),
    ),
)
def test_which_sentences_are_read(sentence: str, divisor: int | None):
    assert whole_share_divisor(sentence) == divisor


@pytest.mark.parametrize(
    "sentence",
    (
        "The net income limit is not less than 100 percent of the FPL.",
        "The net income limit is up to 100% of the FPL.",
        "The net income limit is 100% of the FPL plus the disregard.",
        "The net income limit is 100% of the FPL less the disregard.",
        "The net income limit is the lesser of 100% of the FPL and the need standard.",
        "The net income limit is 100% of the FPL for a household of 1.",
    ),
)
def test_a_sentence_that_says_more_stays_refused(sentence: str):
    rules = [_share(quote=sentence), _limit("level * share", sentence)]
    assert _refused(rules, _cases(_level), sentence)


def test_a_share_in_a_table_is_judged_as_before(monkeypatch):
    table = (
        "Net Monthly Income Limit (100% of Federal Poverty Level)\n\n"
        "Household Size Limit\n1 $1,200\n2 $1,800\n3 $2,220"
    )
    rules = [
        _share(quote="100% of Federal Poverty Level"),
        _limit("level * share", "Net Monthly Income Limit"),
    ]
    here = _issues(rules, _cases(_level), table)
    monkeypatch.setattr(sc, "whole_share_formula", lambda *_args, **_kwargs: None)
    assert here == _issues(rules, _cases(_level), table)


def test_a_sentence_without_a_percentage_is_judged_as_before(monkeypatch):
    sentence = "The net income limit is the FPL multiplied by the share."
    rules = [_share(quote=sentence), _limit("level * share", sentence)]
    assert _refused(rules, _cases(_level), sentence)
    monkeypatch.setattr(sc, "whole_share_formula", lambda *_args, **_kwargs: None)
    assert _refused(rules, _cases(_level), sentence)


def _net_limit_refused(rules: list[dict], cases, source: str) -> bool:
    return any(
        issue.check == UNWITNESSED and "The net" in issue
        for issue in _issues(rules, cases, source)
    )


@pytest.mark.parametrize("label", ("", "(a) ", "• "))
@pytest.mark.parametrize(
    ("above", "refused"),
    (
        ("Each amount below is multiplied by the number of members:\n", True),
        ("Add the disregard to each amount below:\n", True),
        ("These limits apply:\n", False),
    ),
)
def test_a_step_above_the_sentence_leaves_it_unread(above, refused, label):
    rules = [_share(), _limit("level * share")]
    source = f"{above}{label}{HUNDRED}"
    assert _net_limit_refused(rules, _cases(_level), source) is refused


def test_a_step_above_an_earlier_item_of_the_list():
    first = "(a) The asset limit is the amount in the table.\n"
    rules = [_share(), _limit("level * share")]
    for above, refused in (("Double each amount:\n", True), ("Limits:\n", False)):
        source = f"{above}{first}(b) {HUNDRED}"
        assert _net_limit_refused(rules, _cases(_level), source) is refused


def test_a_step_for_something_else_further_up():
    source = (
        "Subtract all deductions from these:\n\n"
        f"Gross income is counted in full.\n\n{HUNDRED}"
    )
    rules = [_share(), _limit("level * share")]
    assert not _net_limit_refused(rules, _cases(_level), source)


@pytest.mark.parametrize("net_percent", (130, 100))
def test_a_page_with_one_standard_after_the_other(net_percent: int):
    """The form of New York's page: numbered sentences, each divided by 12."""

    sentence = (
        "The {} income standard is {}% of the yearly poverty level divided by 12."
    )
    gross, net = sentence.format("gross", 200), sentence.format("net", net_percent)
    source = f"Section 12: Standards A. Income 1. {gross} 2. {net}"
    rate = net_percent / 100
    rules = [
        _share("2.00", gross, "gross_share"),
        _share(str(rate), net),
        _share("12", net, "months", "Count"),
        _limit("level * gross_share / months", gross, "gross_income_limit"),
        _limit("level * share / months", net),
    ]
    cases = [
        (
            row,
            {
                "gross_income_limit": row["level"] * 2 / 12,
                "net_income_limit": row["level"] * rate / 12,
            },
        )
        for row, _out in _cases(_level)
    ]
    assert not _net_limit_refused(rules, cases, source)
