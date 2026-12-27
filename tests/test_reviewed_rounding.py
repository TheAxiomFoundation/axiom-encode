"""A reviewed rounding is asked for as the check asks for a sentence it reads itself."""

import json
from math import ceil, floor

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.reviewed_entry_fixtures import places

CITE = "us/statute/99/777/a"
UP, DOWN = "up", "down"
SHARE = "Multiply the monthly wages by 40 percent.\n"
ALL_CENTS = "one cent through ninety-nine cents"
# Made-up law: the page, its instruction to round, the words that ask, the direction.
PAGES = {
    "between two steps": (
        "Multiply the monthly wages by 40 percent, round pennies up to the next "
        "dollar, and send the outcome to the office.",
        "round pennies up to the next dollar",
        "round pennies up to the next dollar",
        UP,
    ),
    "next highest": (
        f"{SHARE}Round the wage share up to the next highest dollar.",
        "Round the wage share up to the next highest dollar",
        "Round the wage share up to the next highest dollar",
        UP,
    ),
    "cents after": (
        f"{SHARE}Round the wage share up to the next full dollar if it has {ALL_CENTS}.",
        f"Round the wage share up to the next full dollar if it has {ALL_CENTS}",
        "Round the wage share up to the next full dollar",
        UP,
    ),
    "cents before": (
        f"{SHARE}When the share calculated above has {ALL_CENTS}, round it down to the "
        "next lower dollar.",
        f"When the share calculated above has {ALL_CENTS}, round it down to the next "
        "lower dollar",
        "round it down to the next lower dollar",
        DOWN,
    ),
    "office rounds": (
        "After multiplying the monthly wages by 40 percent, the office is to round "
        f"the share up to the next whole dollar when it has {ALL_CENTS}.",
        f"round the share up to the next whole dollar when it has {ALL_CENTS}",
        "round the share up to the next whole dollar",
        UP,
    ),
    "is rounded": (
        "After multiplying the monthly wages by 40 percent, a share with 1 to 99 "
        "cents is rounded up to the next higher dollar.",
        "a share with 1 to 99 cents is rounded up to the next higher dollar",
        "is rounded up to the next higher dollar",
        UP,
    ),
    "cents alone": (
        f"{SHARE}Round down 1 cent through 99 cents.",
        "Round down 1 cent through 99 cents",
        "Round down",
        DOWN,
    ),
}
# The formula of the rounded share, and its value for a share and its wages.
FILES = {
    "up": ("ceil(share)", lambda share, wages: ceil(share)),
    "down": ("floor(share)", lambda share, wages: floor(share)),
    "hundreds": (
        "ceil(share / hundred) * hundred",
        lambda share, wages: ceil(share / 100) * 100,
    ),
    "not rounded": ("share", lambda share, wages: share),
}
# The same for a file that rounds the wages in place of their share.
WAGES = {
    UP: ("ceil(wages)", lambda share, wages: ceil(wages)),
    DOWN: ("floor(wages)", lambda share, wages: floor(wages)),
}


def entry(page, passage, words, way, **changes):
    return {
        "citation_path": CITE,
        "source_text_sha256": rr.text_sha256(page),
        "physical_start": page.index(passage),
        "text": passage,
        "reading": "rounding",
        "rounding": {
            "words": words,
            "direction": way,
            "unit": "whole dollar",
            "amount": "the wage share",
        },
        "reason": "Example",
        "not_examined": ["Other words"],
        "reviewer_must_verify": list(rr.ROUNDING_QUESTIONS),
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
        **changes,
    }


def parse_rows(*rows):
    return rr.parse("\n".join(map(json.dumps, rows)))


def install(monkeypatch, *rows):
    parsed = parse_rows(*rows)
    monkeypatch.setattr(rr, "load", lambda: parsed)


def findings(page, file, quoted="passage"):
    """The check's findings for one of the files: each check and what it expected.

    The rule for the rounded share quotes the passage's sentence or the calculation's.
    """
    formula, value = FILES.get(file, file)
    sentences = page.split("\n")
    at = min(1, len(sentences) - 1) if quoted == "passage" else 0

    def rule(name, kind, formula, excerpt):
        proof = {"corpus_citation_path": CITE, "excerpt": excerpt}
        atom = {"path": "versions[0].formula", "kind": "formula", "source": proof}
        return {
            "name": name,
            "kind": kind,
            "dtype": "Rate" if name == "rate" else "Money",
            "entity": "Household",
            "period": "Month",
            "source": CITE,
            "versions": [{"effective_from": "2025-10-01", "formula": formula}],
            "metadata": {"proof": {"atoms": [atom]}},
        }

    rules = [
        rule("rate", "parameter", "0.4", sentences[0]),
        rule("hundred", "parameter", "100", sentences[0]),
        rule("share", "derived", "wages * rate", sentences[0]),
        rule("rounded_share", "derived", formula, sentences[at]),
    ]
    wages = {"name": "wages", "dtype": "Money", "entity": "Household"}
    cases = []
    for amount in (100, 101, 103.4, 250.5):
        share = round(amount * 0.4, 6)
        output = {"share": share, "rounded_share": value(share, amount)}
        cases.append(
            {"period": "2026-01", "input": {"wages": amount}, "output": output}
        )
    result = sc.analyze_complete_source_unit(
        json.dumps(
            {
                "format": "rulespec/v1",
                "inputs": [{**wages, "period": "Month"}],
                "rules": [r for r in rules if r["name"] != "hundred" or "h" in formula],
            }
        ),
        page,
        corpus_citation_path=CITE,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return sorted((issue.check, issue.expected) for issue in result.issues)


def replaced(page, passage, way):
    """The page with a sentence that the check reads itself in place of the passage."""
    return page.replace(passage, f"rounded {way} to the nearest dollar")


@pytest.mark.parametrize("file", FILES)
@pytest.mark.parametrize("form", PAGES)
def test_a_passage_is_asked_for_as_a_sentence_the_check_reads(monkeypatch, form, file):
    page, passage, words, way = PAGES[form]
    expected = findings(replaced(page, passage, way), file)
    install(monkeypatch, entry(page, passage, words, way))
    assert findings(page, file) == expected
    absent = (
        sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id,
        f"{way}ward rounding in the principal formula",
    )
    if file == way:
        assert expected == []
    if file in {UP, DOWN, "not rounded"} - {way}:
        assert expected == [absent]


@pytest.mark.parametrize("form", PAGES)
def test_a_rule_may_quote_the_calculation_alone(monkeypatch, form):
    page, passage, words, way = PAGES[form]
    install(monkeypatch, entry(page, passage, words, way))
    assert findings(page, way, "calculation") == []
    assert findings(page, DOWN if way == UP else UP, "calculation") != []
    assert findings(page, "not rounded", "calculation") != []


@pytest.mark.parametrize("form", [form for form in PAGES if "\n" in PAGES[form][0]])
def test_a_rounding_of_another_amount_is_refused(monkeypatch, form):
    page, passage, words, way = PAGES[form]
    expected = findings(replaced(page, passage, way), WAGES[way])
    install(monkeypatch, entry(page, passage, words, way))
    found = findings(page, WAGES[way])
    assert found == expected
    assert sc.CHECK_TESTS_ROUNDING_UNWITNESSED.id in {check for check, _ in found}


@pytest.mark.parametrize("file", FILES)
@pytest.mark.parametrize("form", PAGES)
def test_an_entry_for_another_text_or_path_changes_nothing(monkeypatch, form, file):
    page, passage, words, way = PAGES[form]
    before = findings(page, file)
    own = entry(page, passage, words, way)
    install(
        monkeypatch,
        {**own, "citation_path": f"{CITE}/1"},
        {**own, "source_text_sha256": rr.text_sha256(page + " ")},
        {**own, "physical_start": own["physical_start"] + 1},
    )
    assert rr.roundings(CITE, page) == ()
    assert findings(page, file) == before
    assert before != findings(replaced(page, passage, way), file)


@pytest.mark.parametrize("file", FILES)
def test_another_rounding_on_the_page_is_asked_for_as_before(monkeypatch, file):
    page, passage, words, way = PAGES["cents after"]
    page += "\nThe yearly wages are rounded down to the nearest dollar."
    install(monkeypatch, entry(page, passage, words, way))
    found = findings(page, file)
    assert found == findings(replaced(page, passage, way), file)
    absent = [e for c, e in found if c == sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id]
    assert ("downward rounding in the principal formula" in absent) == (file != DOWN)


def test_two_roundings_in_a_sentence_are_two_entries(monkeypatch):
    page = "Round the wages up to the next dollar and round the rent down as well."
    one = entry(page, "Round the wages up to the next dollar", "Round the wages up", UP)
    two = entry(page, "round the rent down as well", "round the rent down", DOWN)
    install(monkeypatch, one, two)
    assert [way for _place, way in rr.roundings(CITE, page)] == [UP, DOWN]
    clause = sc.SourceStructureBranch((), "clause", "", page, 0, len(page))
    assert rr.as_rounding(clause, CITE, page) == (
        "rounded up to the nearest dollar and rounded down to the nearest dollar."
    )
    # A clause that holds only a part of the passage stays as it is.
    part = sc.SourceStructureBranch((), "clause", "", page[:9], 0, 9)
    assert rr.as_rounding(part, CITE, page) == page[:9]
    with pytest.raises(ValueError):
        parse_rows(entry(page, page[:-1], "Round the wages up", UP))


def test_the_reviewer_reads_what_the_entry_says(monkeypatch):
    page, passage, words, way = PAGES["cents after"]
    row = entry(page, passage, words, way)
    install(monkeypatch, row)
    (shown,) = places(rr.for_the_reviewer(CITE, page))
    assert shown["rounding"] == row["rounding"]
    assert shown["reviewer_must_verify"] == list(rr.ROUNDING_QUESTIONS)
    assert len(rr.ROUNDING_QUESTIONS) == 6


def asked(**changes):
    _page, _passage, words, way = PAGES["cents after"]
    unit = {"unit": "whole dollar", "amount": "the wage share"}
    return {"rounding": {"words": words, "direction": way, **unit, **changes}}


@pytest.mark.parametrize(
    "changes",
    [
        asked(direction="none"),
        asked(direction="nearest"),
        asked(unit="ten dollars"),
        asked(unit="whole cent"),
        asked(amount=" "),
        asked(amount=None),
        # The words stand once in the passage and hold its rounding verb.
        asked(words="Round the wages"),
        asked(words="the next full dollar"),
        asked(words="n"),
        asked(more="anything"),
        {"rounding": ["up"]},
        {"rounding": {"words": "Round", "direction": "up", "unit": "whole dollar"}},
        {"operand_words": [["wage", "share"]]},
        *(
            {"reviewer_must_verify": [q for q in rr.ROUNDING_QUESTIONS if q != left]}
            for left in rr.ROUNDING_QUESTIONS
        ),
    ],
)
def test_an_entry_that_says_something_else_is_refused(changes):
    page, passage, words, way = PAGES["cents after"]
    row = entry(page, passage, words, way)
    assert parse_rows(row) == (row,)
    with pytest.raises(ValueError):
        parse_rows({**row, **changes})


@pytest.mark.parametrize(
    "passage,words",
    [
        (
            "Round the wage share down if it has one cent through 49 cents",
            "Round the wage share down",
        ),
        ("Round the wage share up to the next multiple of $10", "Round the wage share"),
        ("Round the wage share up to the next dollar if it is over $5", "Round"),
        ("Round the wage share up to the next hundred dollars", "Round"),
        ("What does it take to round the wage share up?", "round the wage share up"),
        # No rounding verb, two of them, and one outside the words.
        ("The wage share goes up to the next dollar", "goes up"),
        ("Round the wage share up. Round the rent up", "Round the wage share up"),
        ("Round the wages up and round the rent up", "wages up and round the rent"),
        ("Any share with 1 to 99 cents is rounded up", "Any share"),
        ("Round the wage share up to the next dollar", "to the next dollar"),
        # The words stand twice.
        ("Round the wage share up under the Rounder Act", "Round"),
    ],
)
def test_a_passage_that_is_no_single_instruction_is_refused(passage, words):
    way = DOWN if "down" in passage else UP
    plain = "Round the wage share up"
    assert parse_rows(entry(plain, plain, plain, UP))
    with pytest.raises(ValueError):
        parse_rows(entry(f"{passage}.", passage, words, way))


def test_a_passage_shares_no_word_with_another_entry():
    page, passage, words, way = PAGES["cents after"]
    row = entry(page, passage, words, way)
    class_row = {k: v for k, v in row.items() if k != "rounding"} | {
        "reading": "names_a_class",
        "operand_words": [["wage", "share"]],
    }

    def other(base, text):
        return {**base, "text": text, "physical_start": page.index(text)}

    part = other(row, words)
    for second in (
        {**part, "physical_start": part["physical_start"] + 1, "text": words[1:]},
        other(class_row, ALL_CENTS),
        other(class_row, f"40 percent.\n{words}"),
    ):
        for rows in ((row, second), (second, row)):
            with pytest.raises(ValueError):
                parse_rows(*rows)
    before = other(class_row, SHARE[:-1])
    for second in (
        before,
        {**row, "citation_path": f"{CITE}/1"},
        {**row, "source_text_sha256": "0" * 64},
    ):
        assert parse_rows(row, second) == (row, second)
    number = {"at": 0, "print": "99", "kind": "label", "names": "Example"}
    page = "Round up all of 1 to 99 cents"
    row = entry(page, page, "Round up", UP)
    named = {k: v for k, v in row.items() if k != "rounding"} | {
        "reading": "no_amount",
        "text": "99",
        "physical_start": page.index("99"),
        "numbers": [number],
    }
    assert parse_rows(row, named) == (row, named)
