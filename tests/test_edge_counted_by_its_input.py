"""A case at a printed edge counts, also if a second amount is zero there (#3223).

Rev. Proc. 2026-35, section 3.27, adds an amount "for each percentage point" above 25
percent. The points are an input of their own, so a right case at exactly 25 percent has
0 points and its result is the same just above the edge. The module is test-made.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
CITATION = "us/guidance/irs/rev-proc-2026-35/section-3.27"
PREFIX = "us:policies/irs/rev-proc-2026-35/section-3/27#"
SOURCE = (
    "For taxable years beginning in 2027, the applicable dollar value used to determine "
    "the maximum allowance of the deduction under § 179D(b)(2) is $0.61 increased (but "
    "not above $1.23) by $0.02 for each percentage point by which the total annual energy "
    "and power costs for the buildings are certified to be reduced by a percentage greater "
    "than 25 percent."
)
RIGHT = "if cost_reduction > reduction_threshold: points_above_threshold else: 0"


def _rule(name, formula, excerpt=SOURCE, **fields):
    parameter = fields.get("kind") == "parameter"
    return {
        "name": name,
        "kind": "derived",
        **({} if parameter else {"entity": "Building", "period": "Year"}),
        "dtype": "Money",
        "source": "Rev. Proc. 2026-35, section 3.27",
        **fields,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "amount" if parameter else "formula",
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": excerpt,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2027-01-01", "formula": formula}],
    }


def _module(points=RIGHT, *extra_inputs):
    amount = {"kind": "parameter", "unit": "USD"}
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "test-made",
                "source_verification": {"corpus_citation_path": CITATION},
                "proof_validation": {"required": True},
            },
            "inputs": [
                {"name": name, "entity": "Building", "dtype": dtype, "period": "Year"}
                for name, dtype in (
                    ("cost_reduction", "Rate"),
                    ("points_above_threshold", "Decimal"),
                    *extra_inputs,
                )
            ],
            "rules": [
                _rule("base", "0.61", "(b)(2) is $0.61", **amount),
                _rule("maximum", "1.23", "(but not above $1.23)", **amount),
                _rule("per_point", "0.02", "$0.02 for each percentage point", **amount),
                _rule(
                    "reduction_threshold",
                    "0.25",
                    "a percentage greater than 25 percent",
                    kind="parameter",
                    dtype="Rate",
                ),
                _rule("counted_points", points, dtype="Decimal"),
                _rule("dollar_value", "base + per_point * counted_points", unit="USD"),
                _rule("capped_value", "min(dollar_value, maximum)", unit="USD"),
            ],
        },
        sort_keys=False,
    )


def _case(reduction, points, counted=None, **more):
    counted = points if counted is None else counted
    value = round(0.61 + 0.02 * counted, 2)
    return {
        "name": f"reduction {reduction}, {points} points",
        "period": "2027",
        "input": {
            f"{PREFIX}input.cost_reduction": reduction,
            f"{PREFIX}input.points_above_threshold": points,
            **{f"{PREFIX}input.{name}": given for name, given in more.items()},
        },
        "output": {
            f"{PREFIX}counted_points": counted,
            f"{PREFIX}dollar_value": value,
            f"{PREFIX}capped_value": min(value, 1.23),
        },
    }


BELOW, AT, ABOVE = _case(0.24, 0), _case(0.25, 0), _case(0.26, 1)
AT_THE_CAP = _case(0.56, 31)


def _issues(content, cases, source=SOURCE):
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    return sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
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
        imported_symbol_contents=(),
        imported_export_bindings=(),
    ).issues


def _edge_finding(content, cases):
    found = [issue for issue in _issues(content, cases) if issue.check == BOUNDARY]
    return next((str(issue) for issue in found if "=0.25" in issue.found), None)


def test_the_section_with_its_three_cases_passes():
    assert not _issues(_module(), [BELOW, AT, ABOVE, AT_THE_CAP])


@pytest.mark.parametrize(
    "cases",
    [
        [BELOW, ABOVE, AT_THE_CAP],
        [BELOW, AT, _case(0.24, 1, 0)],
        # Only the second input has the printed value.
        [BELOW, ABOVE, AT_THE_CAP, _case(0.24, 0.25, 0), _case(0.3, 0.25)],
        # The case at the edge asserts nothing that the edge decides.
        [BELOW, ABOVE, AT_THE_CAP, {**AT, "output": {f"{PREFIX}base": 0.61}}],
    ],
    ids=["none at the edge", "none across it", "the other input", "nothing asserted"],
)
def test_without_a_case_at_the_edge_and_one_across_it_stays_refused(cases):
    assert _edge_finding(_module(), cases)


@pytest.mark.parametrize(
    "points",
    [
        "if cost_reduction >= reduction_threshold: points_above_threshold else: 0",
        "if cost_reduction < reduction_threshold: 0 else: points_above_threshold",
        "if not (cost_reduction < reduction_threshold): points_above_threshold else: 0",
        "if cost_reduction < reduction_threshold: points_above_threshold else: 0",
        "if cost_reduction > reduction_threshold: 0 else: 0",
        "if cost_reduction > 0.24: points_above_threshold else: 0",
        "if cost_reduction > 0.2 + 0.05: points_above_threshold else: 0",
        "points_above_threshold",
    ],
)
def test_a_wrong_rule_stays_refused_with_the_same_cases(points):
    """At 0 points these rules give the right amounts, so the cases alone can't tell."""

    assert _edge_finding(_module(points), [BELOW, AT, ABOVE, AT_THE_CAP])


@pytest.mark.parametrize(
    "points",
    [
        "if reduction_threshold < cost_reduction: points_above_threshold else: 0",
        "if cost_reduction <= reduction_threshold: 0 else: points_above_threshold",
        "if not (cost_reduction > reduction_threshold): 0 else: points_above_threshold",
    ],
)
def test_the_same_rule_written_the_other_way_round_passes(points):
    assert not _issues(_module(points), [BELOW, AT, ABOVE, AT_THE_CAP])


GATED = (
    "if building_is_certified and cost_reduction > reduction_threshold: "
    "points_above_threshold else: 0"
)
COUNTED_GATE = GATED.replace("building_is_certified", "stories > 3")


@pytest.mark.parametrize(
    ("points", "extra", "blocked", "open_"),
    [
        (GATED, ("building_is_certified", "Boolean"), False, True),
        (COUNTED_GATE, ("stories", "Count"), 2, 9),
    ],
    ids=["by a fact", "by a number"],
)
def test_a_case_that_something_else_blocks_does_not_count(
    points, extra, blocked, open_
):
    name = extra[0]
    across = [
        _case(r, p, **{name: open_}) for r, p in ((0.24, 0), (0.26, 1), (0.56, 31))
    ]
    content = _module(points, extra)
    assert _edge_finding(content, [*across, _case(0.25, 0, **{name: blocked})])
    assert _edge_finding(content, [*across, _case(0.25, 0, **{name: open_})]) is None


@pytest.mark.parametrize(
    "across",
    [
        {**ABOVE, "period": "2028"},
        {**ABOVE, "input": {**ABOVE["input"], f"{PREFIX}input.note": "x"}},
        # It has other amounts, but not those that matter across the edge.
        _case(0.26, 0),
    ],
    ids=["another year", "other facts", "zero there too"],
)
def test_the_case_across_the_edge_must_be_the_same_household(across):
    assert _edge_finding(_module(), [BELOW, AT, across])


EDGE = "(if cost_reduction > reduction_threshold: {} else: {})"
OPEN = EDGE.format("points_above_threshold", "0")
NOTHING = EDGE.format("0", "0")


@pytest.mark.parametrize(
    ("points", "extra", "at", "across", "same"),
    [
        # A building without a certificate gets nothing on either side.
        (
            EDGE.format("(if certified: points_above_threshold else: 0)", "0"),
            ("certified", "Boolean"),
            _case(0.25, 0, certified=False),
            _case(0.26, 1, certified=True),
            _case(0.25, 0, certified=True),
        ),
        # For a low building the edge changes nothing.
        (
            f"if stories > 3: {OPEN} else: {NOTHING}",
            ("stories", "Count"),
            _case(0.25, 0, stories=2),
            _case(0.26, 1, stories=9),
            _case(0.25, 0, stories=9),
        ),
        # The other case would get 3 at the edge, this one gets 2.
        (
            EDGE.format("points_above_threshold", "lower_points"),
            ("lower_points", "Decimal"),
            _case(0.25, 2, lower_points=2),
            _case(0.26, 1, lower_points=3),
            _case(0.25, 3, lower_points=3),
        ),
    ],
    ids=["another fact", "another branch", "another result"],
)
def test_the_amounts_come_from_a_case_that_is_the_same_at_the_edge(
    points, extra, at, across, same
):
    content = _module(points, extra)
    assert _edge_finding(content, [at, across])
    assert _edge_finding(content, [same, across]) is None


def test_the_finding_names_the_case_at_the_edge_and_what_is_missing():
    finding = _edge_finding(_module(), [BELOW, AT, _case(0.26, 0)])
    assert (
        "case(s) `reduction 0.25, 0 points` have 0.25 there and don't count" in finding
    )
    assert "add a case across it" in finding
    assert "don't count" not in _edge_finding(_module(), [BELOW, ABOVE])
