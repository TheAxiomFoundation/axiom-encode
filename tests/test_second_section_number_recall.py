"""CMR lists in both positional and named-value recall."""

from functools import partial
from timeit import repeat

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

MA = "us-ma/regulation/106-cmr/365/180"


def _answers(source, path):
    extract = partial(
        vp.extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )
    occurrences = sc.complete_source_numeric_recall_occurrences(
        source, corpus_citation_path=path, extract_numeric_occurrences=extract
    )
    analysis = sc.analyze_complete_source_unit(
        "format: rulespec/v1\nmodule: {}\nrules: []",
        source,
        corpus_citation_path=path,
        test_cases=[],
        extract_numeric_occurrences=extract,
        extract_numeric_grounding_occurrences=partial(
            vp.extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    prefix = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
    named = [
        float(issue.removeprefix(prefix).split()[0])
        for issue in analysis.issues
        if issue.startswith(prefix)
    ]
    return [float(item.value) for item in occurrences], named


def _check(monkeypatch, source, before, after, path=MA):
    assert _answers(source, path) == after
    monkeypatch.setattr(sc, "_cmr_later_digit_spans", lambda text: (), raising=False)
    assert _answers(source, path) == before


@pytest.mark.parametrize(
    "source, counted, named",
    [
        ("standards in 106 CMR 364.950 and 364.970;", [364.97], [364.97]),
        ("in accordance with 106 CMR 362.400 through 362.410;", [362.41], [362.41]),
        (
            "standards in 106 CMR 364.950, 364.970 and 364.976;",
            [364.97, 364.976],
            [364.97, 364.976],
        ),
        ("standards in 106 CMR 364.950 or 364.970;", [364.97], [364.97]),
        (
            "130 CMR 520.007, 520.018, and 520.019. The applicant",
            [520.018, 520.019],
            [520.018, 520.019],
        ),
        (
            "eligibility standards in 106 CMR 364.950 and 364.970 (TAFDC, EAEDC and SSI only);",
            [364.97],
            [364.97],
        ),
        ("106 CMR 364.950 and 364.970", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970.", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970.\nNext", [364.97], [364.97]),
        ("(106 CMR 364.950 and 364.970);", [364.97], [364.97]),
        ("106 CMR 364.950 and\n364.970;", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970; pay $364.970", [364.97, 364.97], [364.97]),
        ("106 CMR 364.950, or 364.970;", [364.97], [364.97]),
        ("106 CMR 364.950, 364.970;", [364.97], [364.97]),
    ],
)
def test_later_sections(monkeypatch, source, counted, named):
    remaining = [364.97] if "$364.970" in source else []
    _check(monkeypatch, source, (counted, named), (remaining, remaining))


@pytest.mark.parametrize(
    "source, counted, named",
    [
        ("106 CMR 364.950 and 364.970 (NET and GROSS only);", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970; in dollars", [364.97], [364.97]),
    ],
)
def test_known_open_cases(monkeypatch, source, counted, named):
    _check(monkeypatch, source, (counted, named), ([], []))


@pytest.mark.parametrize(
    "source, counted, named",
    [
        ("106 CMR 364.950 and $364.970", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 dollars", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970\ndollars", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 percent", [3.6497], [3.6497]),
        ("106 CMR 364.950 and 364.970% of", [3.6497], [3.6497]),
        ("106 CMR 364.950 and 364.970 HKD", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970HKD", [364], [364]),
        ("106 CMR 364.950 and 364.970 (dollars)", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 (dollars only)", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 for each adult", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 apply", [364.97], [364.97]),
        ("106 CMR 364.950 and USD 364.970;", [364.97], [364.97]),
        ("106 CMR 364.950 and -364.970;", [-364.97], [-364.97]),
        ("106 CMR 364.950 and 364.970/2;", [364.97, 2], [2, 364.97]),
        ("106 CMR 364.950 and 364.970-2;", [364.97, 2], [2, 364.97]),
        ("106 CMR 364.950 and 364.970,500;", [364.97, 500], [364.97, 500]),
        ("106 CMR 364.950 and 364.9705;", [364.9705], [364.971]),
        ("106 CMR 364.950 and 364.97;", [364.97], [364.97]),
        ("106 CMR 364.950 and 370 dollars", [370], [370]),
        ("106 CMR 364.950 and 370.500;", [370.5], [370.5]),
        ("106 CMR 364.950 and 30 days", [30], [30]),
        ("106 CMR 364.950 and 1.5 times the grant", [1.5], [1.5]),
        ("106 CMR 364.950 and 364.970, in dollars.", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970, HKD.", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970, per person.", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970, a month.", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970, unless", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970: in dollars", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970; dollars", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 (USD only).", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 (DOLLAR only);", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 (USD and HKD only);", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970 (TAFDC only);", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970; plus, and €5", [364.97, 5], [5, 364.97]),
        ("106 CMR 364.950 and 364.970; or -5", [364.97, -5], [-5, 364.97]),
        ("106 CMR 364.950 and 364.970; .5", [364.97, 0.5], [0.5, 364.97]),
        (
            "106 CMR 364.950 and 364.970; 370.500 dollars.",
            [364.97, 370.5],
            [364.97, 370.5],
        ),
        (
            "106 CMR 364.950 and 364.970; and 370.500 dollars.",
            [364.97, 370.5],
            [364.97, 370.5],
        ),
        (
            "106 CMR 364.950 and 364.970, or 370.500 dollars.",
            [364.97, 370.5],
            [364.97, 370.5],
        ),
        (
            "106 CMR 364.950 and 364.970, 370.500 and 380.250 dollars",
            [364.97, 370.5, 380.25],
            [364.97, 370.5, 380.25],
        ),
        ("(106 CMR 364.950 and 364.970) in dollars", [364.97], [364.97]),
        ("(106 CMR 364.950 and 364.970) percent", [364.97], [364.97]),
        (
            "106 CMR 364.950, 364.970, and 370.500 dollars.",
            [364.97, 370.5],
            [364.97, 370.5],
        ),
        (
            "106 CMR 364.950, 364.970 and 364.976 dollars",
            [364.97, 364.976],
            [364.97, 364.976],
        ),
        ("106 CMR 364.950, 364.970, 370.5 dollars", [364.97, 370.5], [364.97, 370.5]),
        ("106 CMR 364.950(A) and 364.970;", [364.97], [364.97]),
        ("106 CMR 364.950-364.970;", [106, 364.97], [106, 364.97]),
        ("106 CMR 364.950 and\n\n364.970;", [364.97], [364.97]),
        ("see 106 CMR 364.950. 364.970 dollars", [364.97], [364.97]),
        ("$106 CMR 364.950 and 364.970;", [106, 364.97], [106, 364.97]),
        ("Form 364.950 and 364.970;", [364.97], [364.97]),
        ("29 CFR 5.5 or 5.15, whichever is higher.", [5.15], [5.15]),
        ("7 CFR 273.9 and 273.10;", [273.1], [273.1]),
        ("Hourly wage\n29 CFR 5.5, 5.15;", [5.15], [5.15]),
        ("45 CFR 364.950 and 1.5 times the grant", [1.5], [1.5]),
        ("106 CFR 364.950 and 364.970;", [364.97], [364.97]),
        ("- 106 CMR 364.950 and 364.970;", [106, 364.97], [106, 364.97]),
        ("106 CMR 364.950 and" + " " * 151 + "364.970;", [364.97], [364.97]),
        ("106 CMR 505.002 and 506.007;", [506.007], [506.007]),
        # A title of two digits, two line breaks, and a letter behind the stop.
        ("10 CMR 364.950 and 364.970;", [10, 364.97], [10, 364.97]),
        ("106 CMR 364.950\nand\n364.970;", [364.97], [364.97]),
        ("106 CMR 364.950 and 364.970.A", [364.97], [364.97]),
    ],
)
def test_control(monkeypatch, source, counted, named):
    _check(monkeypatch, source, (counted, named), (counted, named))


@pytest.mark.parametrize(
    "rest, expected",
    [
        (" a month", [364.97]),
        (" HKD", [364.97]),
        (", in dollars.", [364.97]),
        (" for each adult", [364.97]),
        (" and 370.500 dollars.", [364.97, 370.5]),
        ("; 370.500 dollars.", [364.97, 370.5]),
    ],
)
def test_the_names_end_no_list_by_themselves(monkeypatch, rest, expected):
    """Behind the bracket the same ends count as behind a bare number."""

    source = f"106 CMR 364.950 and 364.970 (TAFDC, EAEDC and SSI only){rest}"
    _check(monkeypatch, source, (expected, expected), (expected, expected))


def test_control_outside_us(monkeypatch):
    expected = ([106, 364.97], [106, 364.97])
    _check(monkeypatch, "106 CMR 364.950 and 364.970;", expected, expected, "ca/manual")


def test_recall_text(monkeypatch):
    page = "standards in 106 CMR 364.950 and 364.970; pay $5."
    assert sc.authoritative_numeric_recall_text(page, corpus_citation_path=MA) == page
    _check(monkeypatch, page, ([364.97, 5], [5, 364.97]), ([5], [5]))
    assert sc.authoritative_numeric_recall_text(page, corpus_citation_path=MA) == page


def test_linear_rejected_chain():
    def elapsed(size):
        source = "106 CMR 364.950" + ", 364.970" * size + " dollars"

        def scan():
            assert list(sc._cmr_later_digit_spans(source)) == []

        return min(repeat(scan, number=2, repeat=5))

    assert elapsed(8000) < 16 * elapsed(1000)
