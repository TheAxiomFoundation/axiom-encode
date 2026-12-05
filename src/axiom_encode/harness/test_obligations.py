"""The test obligations of a source unit, listed before generation.

The complete-source check demands companion cases for two kinds of source
text: a condition that needs a pair of cases
(`complete-source-unit:tests/exception-pair-missing`) and a computation that
needs a case that reaches it
(`complete-source-unit:tests/formula-branch-unwitnessed`). The check finds
both from the source text. This module calls the same readers, with no
candidate, and renders their result as a checklist for the first prompt, so
the encoder writes its tests against the list that grades them.

The list is generation guidance. It is not a validation result, and it
changes no check, no scope and no verdict. The check can ask for less than
the list: it drops an obligation that a candidate defers or covers in
another accepted way. It asks for more in one known case: a printed form
with its own bound evidence reader (the child credit form, the retirement
income transfer schedule, the student loan schedule) gets its obligations
from the form structure, and the list does not hold those.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import source_completeness as sc

# Rows of one kind that the checklist prints. A source with more keeps the
# count of the rest; the full source remains authoritative.
_MAX_ROWS = 40
_EXCERPT_CHARS = 220

_EFFECTS = {
    "exclude": "the condition blocks the output",
    "zero": "the condition makes the output zero",
    "enable": "the condition turns the output on",
    "change": "the condition changes the output",
}


@dataclass(frozen=True)
class TestObligations:
    """What the tests check will look for in one source unit."""

    __test__ = False  # not a pytest class

    pair_conditions: tuple[sc.SourceStructureBranch, ...]
    formula_branches: tuple[sc.SourceStructureBranch, ...]


def source_test_obligations(source_text: str, citation: str) -> TestObligations:
    """Read the pair conditions and formula branches of a source unit.

    The text is stripped and read in the scopes of the citation path, as
    `analyze_complete_source_unit` reads it. No candidate exists yet, so
    every branch is active and nothing is deferred.
    """

    with sc._us_manual_prose_scope(citation), sc._condition_cue_scope(citation):
        text = source_text.strip()
        if not text:
            return TestObligations((), ())
        branches = sc.recognize_source_structure(text, corpus_citation_path=citation)
        formulas = sc._source_formula_branches(
            text,
            corpus_citation_path=citation,
            branches=branches,
            active_branches=branches,
            deferred_paths=set(),
        )
        conditions = sc._source_exception_branches(
            text,
            raw_source_text=source_text,
            branches=branches,
            active_branches=branches,
            deferred_paths=set(),
            formula_branches=formulas,
            numeric_limits_only=sc._is_us_manual_citation_path(citation),
            corpus_citation_path=citation,
        )
        pairs = tuple(
            branch
            for branch in conditions
            if sc._source_exception_requires_paired_witness(
                branch.text, branch_path=branch.path
            )
        )
        return TestObligations(pairs, tuple(formulas))


def _excerpt(branch: sc.SourceStructureBranch) -> str:
    return sc._bounded_source_feedback_excerpt(branch.text, limit=_EXCERPT_CHARS)


def _rows(rows: list[str]) -> str:
    shown = rows[:_MAX_ROWS]
    if len(rows) > _MAX_ROWS:
        shown.append(
            f"  - ({len(rows) - _MAX_ROWS} more are not listed here; the full "
            "source remains authoritative.)"
        )
    return "\n".join(shown)


def format_test_obligation_checklist(
    source_text: str,
    corpus_citation_path: str | None,
    *,
    complete_source_unit: bool,
) -> str:
    """The checklist for the first prompt, or ``""`` when there is no row.

    It renders only in complete-source mode, because the two checks run only
    there, and only for a United States citation path (`us/...`,
    `us-xx/...`). A unit with no pair condition and no formula branch gets
    the empty string, so its prompt does not change.
    """

    if not complete_source_unit or not corpus_citation_path:
        return ""
    # United States targets only. The two checks run for every jurisdiction,
    # but the effect of the list is measured on United States units; another
    # jurisdiction keeps its prompt until it is measured too.
    if sc._US_CORPUS_CITATION_PATH.match(corpus_citation_path) is None:
        return ""
    obligations = source_test_obligations(source_text, corpus_citation_path)
    if not obligations.pair_conditions and not obligations.formula_branches:
        return ""
    sections: list[str] = []
    if obligations.pair_conditions:
        rows = []
        for number, branch in enumerate(obligations.pair_conditions, start=1):
            effect = sc._source_exception_effect_requirement(branch.text)
            output = (
                f" [output {branch.required_principal_output}]"
                if branch.required_principal_output
                else ""
            )
            rows.append(
                f"  - P{number} {sc._branch_citation(corpus_citation_path, branch)}"
                f"{output} [{effect}: {_EFFECTS.get(effect, _EFFECTS['change'])}]: "
                f"`{_excerpt(branch)}`"
            )
        sections.append(
            f"Conditions that need a pair of cases ({len(rows)}):\n"
            f"{_rows(rows)}\n"
            "For each condition above, write two cases of its own:\n"
            "  - the same period in both cases;\n"
            "  - the same `input:` keys in both cases, with exactly one value\n"
            "    different: the input that controls this condition;\n"
            "  - in one case the condition holds, in the other it does not;\n"
            "  - both cases assert the principal output that the condition\n"
            "    affects, and the two asserted values show the effect in the\n"
            "    brackets.\n"
            "One pair serves one condition. Two conditions need two pairs, also\n"
            "when one rule holds both. A source exception and a source\n"
            "applicability condition (`if`, `only if`, `unless`, `except`) both\n"
            "need a pair."
        )
    if obligations.formula_branches:
        rows = [
            f"  - F{number} {sc._branch_citation(corpus_citation_path, branch)} "
            f"(characters {branch.start}:{branch.end}): `{_excerpt(branch)}`"
            for number, branch in enumerate(obligations.formula_branches, start=1)
        ]
        sections.append(
            f"Source computations that need a case ({len(rows)}):\n"
            f"{_rows(rows)}\n"
            "For each computation above, write at least one case of its own:\n"
            "  - its inputs select this computation, not another branch;\n"
            "  - it asserts the principal output whose formula holds this\n"
            "    computation, and the asserted value depends on the computation;\n"
            "  - its period is one that the formula version covers.\n"
            "One case serves one computation."
        )
    body = "\n\n".join(sections)
    return f"""
=== BEGIN TEST OBLIGATION CHECKLIST ===
The validator reads the source text above and requires companion cases in
`.test.yaml` for the items below. This is the list that it uses; the
character positions are offsets into the source text above.

{body}

An item in a branch that you list under `module.deferred_outputs` on an
accepted ground needs no case. Assert only outputs that this module
defines, and only values that follow from the source and the formula. This
checklist adds cases; it does not remove any other test rule.
=== END TEST OBLIGATION CHECKLIST ===
"""
