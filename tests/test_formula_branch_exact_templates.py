"""The two exact templates of the formula-branch witness.

`_formula_execution_matches_source_branch` refuses a branch whose source
numbers it cannot ground in the reached leaf. Two exact templates witness a
branch that it refuses (see the comment above `_EXACT_TEMPLATE_PERCENT_SUFFIX`):
a rate and divisor leaf `(A * r) / d`, and a negated condition clause gated
as `if J: C else: 0` with `J` exactly `x OP t`.

The fixture holds every candidate of three earlier adversarial rounds against
a value-based rule (rounds 2, 3 and 4), and mutations made against these
templates (`own`). Each candidate states its source, rules and companion
cases; the cases agree with the candidate's own formula, so only the source
binding can refuse it. Every known-bad candidate must be refused and every
correct control in a template must be witnessed. Known-bad candidates that
the value check on main already accepts, and correct controls outside the
templates that main also refuses, are strict expected failures: this change
does not touch them, and a later change that fixes one must drop its mark.

The source sentences and candidates are synthetic and test-made. They are not
policy text and not encoder outputs.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"
FIXTURE = (
    Path(__file__).parent / "fixtures" / "formula_branch_exact_template_probes.json"
)
DATA = json.loads(FIXTURE.read_text())
SOURCES = DATA["sources"]
PROBES = DATA["probes"]

NOTES = {
    "main-accepts": (
        "Pre-existing: the value check on main accepts this wrong candidate; "
        "the templates only add witnesses to branches that it refuses."
    ),
    "unit-by-name": (
        "Known limit: the compared input's name carries its unit (monthly "
        "hours for a weekly threshold); no structure tells it apart. Main "
        "accepts the same error for the clause without the negation."
    ),
    "outside-templates": (
        "Correct, but outside the two exact templates; main refuses it too."
    ),
}


def _quoted(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _content(probe: dict) -> str:
    source = SOURCES[probe["source"]]
    citation = probe["citation"]
    text = (
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n"
        f"  source_verification:\n    corpus_citation_path: {citation}\ninputs:\n"
    )
    for name, dtype, entity, period in probe["inputs"]:
        text += (
            f"  - name: {name}\n    entity: {entity}\n    dtype: {dtype}\n"
            f"    period: {period}\n" + ("    unit: USD\n" if dtype == "Money" else "")
        )
    text += "rules:\n"
    for name, kind, dtype, entity, period, versions in probe["rules"]:
        text += f"  - name: {name}\n    kind: {kind}\n"
        if entity:
            text += f"    entity: {entity}\n"
        text += f"    dtype: {dtype}\n"
        if period:
            text += f"    period: {period}\n"
        if kind != "parameter" and dtype == "Money":
            text += "    unit: USD\n"
        atom = "parameter" if kind == "parameter" else "formula"
        text += (
            "    source: synthetic\n    metadata:\n      proof:\n        atoms:\n"
            "          - path: versions[0].formula\n"
            f"            kind: {atom}\n            source:\n"
            f"              corpus_citation_path: {citation}\n"
            f"              excerpt: {_quoted(source)}\n    versions:\n"
        )
        for start, end, formula in versions:
            text += f"      - effective_from: '{start}'\n"
            if end:
                text += f"        effective_to: '{end}'\n"
            text += "        formula: |-\n" + "".join(
                f"          {line}\n" for line in formula.splitlines()
            )
    return text


def _cases(probe: dict) -> list[dict]:
    prefix = probe["prefix"]
    return [
        {
            "name": name,
            "period": period or "2026-07",
            "input": {f"{prefix}#input.{key}": value for key, value in given.items()},
            "output": {f"{prefix}#{key}": value for key, value in expected.items()},
        }
        for name, period, given, expected in probe["cases"]
    ]


def _checks(probe: dict) -> set[str]:
    content = _content(probe)
    profile = _numeric_profile_for_citation_path(probe["citation"])
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        SOURCES[probe["source"]],
        corpus_citation_path=probe["citation"],
        test_cases=_cases(probe),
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
    )
    return {issue.check for issue in analysis.issues}


def _params(kind: str) -> list:
    return [
        pytest.param(
            probe,
            id=f"{probe['round']}-{probe['id']}",
            marks=(
                [pytest.mark.xfail(strict=True, reason=NOTES[probe["note"]])]
                if probe["note"]
                else []
            ),
        )
        for probe in PROBES
        if probe["kind"] == kind
    ]


def test_fixture_holds_every_round():
    rounds = {probe["round"] for probe in PROBES}
    assert rounds == {"r2", "r3", "r4", "own"}
    assert len({(probe["round"], probe["id"]) for probe in PROBES}) == len(PROBES)
    assert {probe["note"] for probe in PROBES} <= {None, *NOTES}


@pytest.mark.parametrize("probe", _params("bad"))
def test_known_bad_candidate_is_refused(probe):
    assert UNWITNESSED in _checks(probe)


@pytest.mark.parametrize("probe", _params("control"))
def test_correct_control_is_witnessed(probe):
    assert UNWITNESSED not in _checks(probe)


def test_rounding_direction_is_read_only_from_one_plain_statement():
    call = sc._exact_template_rounding_call
    assert call("divided by 12 to set the limit.") == ""
    assert call("rounding the results upwards as necessary.") == "ceil"
    assert call("and the results rounded upward if necessary.") == "ceil"
    assert call("and the result rounded down.") == "floor"
    assert call("rounded up or down as needed.") is None
    assert call("rounded up to the nearest dollar.") is None
    assert call("rounded to the nearest dollar.") is None
    assert call("rounded up, and later rounded down.") is None


def test_negated_clause_grammar():
    clause = sc._EXACT_TEMPLATE_NEGATED_CLAUSE
    read = [
        "from a lot in which a member of the unit is not actively working "
        "at least 20 hours a week.",
        "of each member who is not working more than 20 hours a week.",
        "from a lot in which a member does not work less than 20 hours.",
    ]
    for text in read:
        assert clause.search(text), text
    not_read = [
        "from a lot in which a member is actively working at least 20 hours.",
        "from a lot in which no member is not working at least 20 hours.",
        "from a lot in which a member is not unable to work at least 20 hours.",
        "from a lot in which a member is not working at least 20 hours, unless "
        "the lot is vacant.",
        "from a lot in which a member is not working at least 20 hours a week "
        "or 80 hours a month.",
    ]
    for text in not_read:
        assert not clause.search(text), text
