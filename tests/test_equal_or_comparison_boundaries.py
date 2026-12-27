"""A comparison worded "equal to or less than X" holds at X itself.

The boundary check used to read some of these wordings by their second half
alone ("less than X"), so it refused the right rule and passed one that leaves
out the exact amount.
"""

from __future__ import annotations

import functools
import operator

import pytest

from axiom_encode.harness import source_completeness as completeness_module
from axiom_encode.harness.source_completeness import (
    analyze_complete_source_unit,
    collect_artifact_numeric_bindings,
    recognize_source_structure,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
AT_MOST = (
    "equal to or less than",
    "equal to, or less than,",
    "equal to or lower than",
    "equal to or fewer than",
    "equal to or below",
    "equal to or under",
    "equal or less than",
    "equals or is less than",
    "at or below",
    "at or under",
    "at or less than",
    "at/below",
    "the same as or less than",
    "less than or equal to",
    "less than, or equal to,",
    "less than or equal",
    "less than/equal to",
    "less or equal to",
    "fewer than or equal to",
    "lower than or equal to",
    "below or equal to",
)
AT_LEAST = (
    "equal to or greater than",
    "equal to, or greater than,",
    "equal to or more than",
    "equal to or higher than",
    "equal to or above",
    "equal to or over",
    "equal to or in excess of",
    "equal to or exceeding",
    "equal to or exceeds",
    "equal or greater than",
    "equals or exceeds",
    "equals or is greater than",
    "meets or exceeds",
    "equivalent to or greater than",
    "at or above",
    "at or over",
    "at or more than",
    "at/above",
    "the same as, or more than,",
    "greater than or equal to",
    "more than or equal to",
    "higher than or equal to",
    "greater or equal to",
    "exceeds or equals",
)
WORDINGS = tuple(
    [(wording, "<=", "<") for wording in AT_MOST]
    + [(wording, ">=", ">") for wording in AT_LEAST]
)


def _issues(
    source: str,
    limits: tuple[tuple[str, str], ...],
    formula: str,
    outcome,
    values: tuple[float, ...],
    *,
    citation: str = "us/statute/7/9999",
    dtype: str = "Money",
) -> list[str]:
    """Boundary findings for one rule that compares `amount` with `limits`."""

    target = citation.replace("us/statute", "us:statutes").replace(
        "us-mn/manual", "us-mn:manual"
    )

    def proof(excerpt: str, kind: str) -> str:
        return (
            "    metadata:\n      proof:\n        atoms:\n"
            "          - path: versions[0].formula\n"
            f"            kind: {kind}\n            source:\n"
            f"              corpus_citation_path: {citation}\n"
            f'              excerpt: "{excerpt}"\n'
        )

    content = (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {citation}\ninputs:\n"
        f"  - name: amount\n    entity: Person\n    dtype: {dtype}\n"
        "    period: Month\nrules:\n"
    )
    for index, (excerpt, value) in enumerate(limits):
        content += (
            f"  - name: limit_{index}\n    kind: parameter\n    dtype: {dtype}\n"
            + proof(excerpt, "amount")
            + "    versions:\n      - effective_from: '2026-01-01'\n"
            f"        formula: '{value}'\n"
        )
    content += (
        "  - name: person_eligible\n    kind: derived\n    entity: Person\n"
        "    dtype: Judgment\n    period: Month\n"
        + proof(source, "formula")
        + "    versions:\n      - effective_from: '2026-01-01'\n"
        f"        formula: {formula}\n"
    )
    cases = [
        {
            "name": f"at {value}",
            "period": "2026-01",
            "input": {f"{target}#input.amount": value},
            "output": {
                f"{target}#person_eligible": "holds" if outcome(value) else "not_holds"
            },
        }
        for value in values
    ]
    bindings = collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    result = analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    )
    return [issue for issue in result.issues if "boundary input" in issue]


def _missing(issues: list[str]) -> list[float]:
    [issue] = issues
    named = issue.split("missing: ", 1)[1].split(". Boundary details", 1)[0]
    return [float(item.rsplit("=", 1)[1]) for item in named.split(", ")]


MINNESOTA = (
    "People whose PAI is equal to or greater than 100% FPG, but equal to or less "
    "than 133% FPG using the MinnesotaCare income methodology and household "
    "composition rules are eligible for MinnesotaCare."
)


@pytest.mark.parametrize(
    ("lower", "upper", "missing"),
    (
        (">=", "<=", []),
        (">=", "<", [1.33]),
        (">", "<=", [1.0]),
        (">", "<", [1.0, 1.33]),
    ),
)
def test_a_manual_page_that_words_both_limits_equal_to_or(lower, upper, missing):
    """Each case agrees with its own rule, so only the source can expose it."""

    issues = _issues(
        MINNESOTA,
        (
            ("equal to or greater than 100% FPG", "1.00"),
            ("equal to or less than 133% FPG", "1.33"),
        ),
        f"amount {lower} limit_0 and amount {upper} limit_1",
        lambda value: OPERATORS[lower](value, 1.0) and OPERATORS[upper](value, 1.33),
        (0.5, 0.99, 1.0, 1.01, 1.2, 1.32, 1.33, 1.34, 2.0),
        citation="us-mn/manual/dhs/chip/epm-2-2-3-3/block-6",
        dtype="Rate",
    )

    assert (_missing(issues) if issues else []) == missing


@pytest.mark.parametrize(("wording", "inclusive", "strict"), WORDINGS)
def test_the_first_limit_of_a_sentence_includes_its_amount(wording, inclusive, strict):
    source = f"A person whose monthly income is {wording} $133 is eligible."

    def issues(relation: str) -> list[str]:
        return _issues(
            source,
            ((f"{wording} $133", "133"),),
            f"amount {relation} limit_0",
            lambda value: OPERATORS[relation](value, 133),
            (50, 132, 133, 134, 200),
        )

    assert issues(inclusive) == []
    assert _missing(issues(strict)) == [133]


@pytest.mark.parametrize(("wording", "inclusive", "strict"), WORDINGS)
def test_the_second_limit_of_a_sentence_includes_its_amount(wording, inclusive, strict):
    first, first_limit = ("more than", 50) if inclusive == "<=" else ("less than", 900)
    first_relation = ">" if first == "more than" else "<"
    source = (
        f"A person whose income is {first} ${first_limit} a month, but {wording} "
        "$133 a month, is eligible."
    )

    def issues(relation: str) -> list[str]:
        return _issues(
            source,
            ((f"{first} ${first_limit}", str(first_limit)), (f"{wording} $133", "133")),
            f"amount {first_relation} limit_0 and amount {relation} limit_1",
            lambda value: (
                OPERATORS[first_relation](value, first_limit)
                and OPERATORS[relation](value, 133)
            ),
            (20, 49, 50, 51, 132, 133, 134, 899, 900, 901),
        )

    assert issues(inclusive) == []
    assert _missing(issues(strict)) == [133]


EXTRACT = functools.partial(
    extract_typed_numeric_occurrences_from_text, profile="legacy"
)


def _bounds(interval) -> list[tuple[str, float]]:
    if interval is None:
        return []
    return [
        (relation + ("=" if inclusive else ""), float(occurrence.value))
        for relation, occurrence, inclusive in (
            (">", interval.lower, interval.lower_inclusive),
            ("<", interval.upper, interval.upper_inclusive),
        )
        if occurrence is not None
    ]


def _first(text: str) -> list[tuple[str, float]]:
    return _bounds(
        completeness_module._formula_interval_from_text(
            text, extract_numeric_occurrences=EXTRACT
        )
    )


def _second(text: str) -> list[tuple[str, float]]:
    structure = recognize_source_structure(
        text, corpus_citation_path="us/statute/7/9999"
    )
    branches = completeness_module._active_or_root_source_branches(
        text, branches=structure, active_branches=structure, deferred_paths=set()
    )
    existing = completeness_module._source_boundary_obligations(
        branches, extract_numeric_occurrences=EXTRACT
    )
    return [
        bound
        for _branch, _occurrence, interval, _polarity in (
            completeness_module._source_conjoined_threshold_obligations(
                branches,
                branches=branches,
                existing=existing,
                extract_numeric_occurrences=EXTRACT,
            )
        )
        for bound in _bounds(interval)
    ]


@pytest.mark.parametrize(
    ("wording", "expected"),
    (
        ("less than", "<"),
        ("below", "<"),
        ("more than", ">"),
        ("above", ">"),
        ("at most", "<="),
        ("at least", ">="),
    ),
)
def test_a_comparison_without_an_equal_half_keeps_its_reading(wording, expected):
    assert _first(f"A person whose income is {wording} $133 is eligible.") == [
        (expected, 133)
    ]
    assert _second(
        f"A person whose income is less than $900 and whose assets are {wording} "
        "$133 is eligible."
    ) == [(expected, 133)]


@pytest.mark.parametrize(
    ("wording", "expected"),
    (
        ("not equal to or greater than", "<"),
        ("not equal or exceed", "<"),
        ("not at or above", "<"),
        ("not equal to or less than", ">"),
        ("not at or below", ">"),
    ),
)
def test_a_negated_two_half_comparison_leaves_its_amount_out(wording, expected):
    assert _first(f"A person whose income does {wording} $133 is eligible.") == [
        (expected, 133)
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    (
        # Nothing but a comma, or no word at all, stands before the second limit.
        ("Greater than 100%, equal to or less than 120% of FPL", [("<=", 1.2)]),
        (
            "A person whose income is more than 50 dollars a month equal to or less "
            "than 133 dollars a month is eligible.",
            [("<=", 133)],
        ),
        # A negation before it could turn it round, so it isn't read alone.
        ("Income greater than 100% is not one equal to or less than 120%", []),
        ("Income greater than 100% cannot be one equal to or less than 120%", []),
        # But a clause of its own is read, whatever the clause before it says.
        (
            "People who are not disabled, whose income is more than 100% of FPL but "
            "equal to or less than 120% of FPL",
            [("<=", 1.2)],
        ),
    ),
)
def test_the_second_limit_needs_no_conjunction_before_it(text, expected):
    assert _second(text) == expected


def _asked(text: str) -> set[float]:
    """The amounts asked for before the split into clauses."""

    branches = recognize_source_structure(
        text, corpus_citation_path="us/statute/7/9999"
    )
    roots = completeness_module._active_or_root_source_branches(
        text, branches=branches, active_branches=branches, deferred_paths=set()
    )
    return {
        float(occurrence.value)
        for _branch, occurrence in completeness_module._source_boundary_obligations(
            roots, extract_numeric_occurrences=EXTRACT
        )
    }


@pytest.mark.parametrize(
    "text",
    (
        "Standards that meet or exceed the interim standards under 7 AAC 70.",
        "Income is less than $900, and standards meet or exceed those under 7 AAC 70.",
    ),
)
def test_a_wording_with_no_amount_behind_it_adds_no_demand(text):
    assert 7 not in _asked(text)
    assert _second(text) == []


def test_a_slash_fraction_behind_a_wording_asks_for_no_whole_number():
    # New Hampshire, FSM 211.09. The numbers reader takes "2/3" for 2.
    text = (
        "Boarders receiving 1 or 2 meals each day must pay an amount equal to or "
        "exceeding 2/3 of the maximum monthly coupon allotment for the size of the "
        "boarder household."
    )

    assert _asked(text) == set()
    assert _second(text) == []


@pytest.mark.parametrize(
    "wording",
    (
        "equal to or exceeding",
        "equal to, or exceeding,",
        "less than or equal to",
        "less than, or equal to,",
    ),
)
def test_only_a_slash_fraction_keeps_a_wording_as_it_is(wording):
    joined = completeness_module._with_inclusive_comparisons_joined

    assert joined(f"an amount {wording} 2/3 of") == f"an amount {wording} 2/3 of"
    assert wording not in joined(f"an amount {wording} 1 1/2 percent of")


def test_an_equality_with_its_own_number_is_a_separate_clause():
    text = "A person whose score is equal to 50 or less than 10 is eligible."

    assert _first(text) == [("<", 10)]
    assert completeness_module._with_inclusive_comparisons_joined(text) == text
    assert [
        piece
        for _start, piece in completeness_module._source_conjoined_threshold_pieces(
            text
        )
    ] == ["A person whose score is equal to 50", "less than 10 is eligible."]


def test_no_more_than_or_equal_to_is_not_turned_into_at_least():
    assert _first("A person who works no more than or equal to 20 hours.") == []
    assert (
        _second(
            "A person whose income is less than $900 and whose assets are no more than "
            "or equal to $133 is eligible."
        )
        == []
    )


def test_the_joined_text_keeps_every_offset():
    text = (
        "income equal to, or less than, $133 or meets or\nexceeds $20, and assets "
        "greater than or equal to $7"
    )
    # Shorter than "at least", so it can't be replaced without moving the text.
    too_short = "age at/over 65"
    assert (
        completeness_module._with_inclusive_comparisons_joined(too_short) == too_short
    )
    joined = completeness_module._with_inclusive_comparisons_joined(text)

    assert len(joined) == len(text)
    assert " ".join(joined.split()) == (
        "income at most $133 or at least $20, and assets at least $7"
    )
    assert all(joined[text.index(f"${n}") :].startswith(f"${n}") for n in (133, 20, 7))
