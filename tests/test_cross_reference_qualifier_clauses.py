"""An "if applicable" inside a citation asks for no paired cases.

42 CFR 435.558 cites the exceptions "under Sec. 435.553 or, if applicable, Sec.
435.555" in four clauses. No output of 435.558 turns on those words, so no pair of
its cases can toggle them.
"""

import functools
import hashlib
import re
from pathlib import Path

import pytest

from axiom_encode.harness import source_completeness as s
from axiom_encode.harness import validator_pipeline as v

CITATION = "us/regulation/42/435/558"
BODY = (
    Path(__file__).parent / "fixtures/source_completeness/ecfr_42_435_558_body.txt"
).read_bytes()
TEXT = BODY.decode("ascii")

QUALIFIED = {
    ("a",): "Sec. 435.552 and 435.556, or is deemed compliant",
    ("a", "2", "i"): "(i) Of compliance with such requirement",
    ("c", "1", "i", "c"): "(C) How to show the individual should be deemed",
    ("d", "2", "iii", "a"): "(A) Make a satisfactory showing of compliance",
}
PAIRED = [
    (("a",), "If a State is unable to verify that an applicable individual"),
    (("a", "2", "ii"), "(ii) That such requirement does not apply"),
    (("b", "1"), "(1) At application"),
    (("b", "2"), "(2) As part of a renewal"),
    (("b", "3"), "(3) If applicable, as part of the more frequent verification"),
    (("b", "3", "ii"), "(ii) Accessing reliable information"),
    (("c", "1", "ii"), "(ii) How to make a satisfactory showing"),
    (("c", "1", "vi"), "(vi) How such individual may reapply"),
    (("c", "1", "vii"), "(vii) For States that have elected"),
    (("c", "3"), "(3) Must, if provided in electronic format"),
    (("c", "4"), "(4) Is considered to be received 5 days"),
    (("d",), "If no satisfactory showing is made"),
    (("d", "2", "iii", "b"), "(B) Make a satisfactory showing that"),
    (("e",), "An agency must not impose any restriction"),
    (("f",), "A State must reconsider eligibility"),
]


def collapse(text):
    return " ".join(text.split())


def clauses(body=TEXT):
    """Return every condition clause the checker reads from the section."""
    text = body.strip()
    branches = s.recognize_source_structure(text, corpus_citation_path=CITATION)
    formula_branches = s._source_formula_branches(
        text,
        corpus_citation_path=CITATION,
        branches=branches,
        active_branches=branches,
        deferred_paths=set(),
    )
    return s._source_exception_branches(
        text,
        raw_source_text=body,
        branches=branches,
        active_branches=branches,
        deferred_paths=set(),
        formula_branches=formula_branches,
        corpus_citation_path=CITATION,
    )


def paired(found):
    paths = {clause.path for clause in found}
    return [
        clause
        for clause in found
        if s._source_exception_requires_paired_witness(
            clause.text, branch_path=clause.path, independently_covered_paths=paths
        )
    ]


def qualified_texts():
    return [
        next(
            collapse(clause.text)
            for clause in clauses()
            if clause.path == path and collapse(clause.text).startswith(start)
        )
        for path, start in QUALIFIED.items()
    ]


def test_the_fixture_is_the_published_section():
    assert len(BODY) == 9123
    assert hashlib.sha256(BODY).hexdigest() == (
        "8f601e39a992d609f46bf5800bc303c9c5eec5ea914f3d404bddab5a951f00a3"
    )


def test_the_list_holds_the_four_clauses_and_nothing_else():
    assert type(s._CROSS_REFERENCE_QUALIFIER_CLAUSES) is frozenset
    assert s._CROSS_REFERENCE_QUALIFIER_CLAUSES == set(qualified_texts())


def test_the_section_still_reads_every_condition_clause():
    found = [(clause.path, collapse(clause.text)) for clause in clauses()]
    expected = [*QUALIFIED.items(), *PAIRED]
    assert len(found) == len(expected) == 19
    for path, start in expected:
        assert sum(p == path and t.startswith(start) for p, t in found) == 1


def test_only_the_four_clauses_lose_the_paired_witness(monkeypatch):
    found = clauses()
    kept = [(clause.path, collapse(clause.text)) for clause in paired(found)]
    assert len(kept) == len(PAIRED)
    for (path, text), (expected_path, start) in zip(kept, PAIRED, strict=True):
        assert path == expected_path and text.startswith(start)
    monkeypatch.setattr(s, "_CROSS_REFERENCE_QUALIFIER_CLAUSES", frozenset())
    assert len(paired(found)) == 19


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("separator", [" ", "  ", "\n    "])
def test_spacing_does_not_change_the_reading(index, separator):
    text = separator.join(qualified_texts()[index].split())
    assert not s._source_exception_requires_paired_witness(text)


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize(
    "change",
    [
        lambda text: text.replace("Sec. 435.555", "Sec. 435.554"),
        lambda text: text.replace("Sec. 435.553", "Sec. 435.554"),
        lambda text: text.replace(", if applicable,", " if applicable"),
        lambda text: text.replace("if applicable", "if the State so elects"),
        lambda text: text.replace("or, if applicable", "and, if applicable"),
        lambda text: text[:-1] + ", if the State requires it;",
        lambda text: text[:-1],
        lambda text: text[1:],
        lambda text: "If the State so elects, " + text,
        lambda text: (
            text + " If the State so elects, it must also notify the Exchange."
        ),
        lambda text: text.upper(),
    ],
)
def test_a_changed_clause_keeps_the_paired_witness(index, change):
    text = qualified_texts()[index]
    changed = change(text)
    assert changed != text
    assert s._source_exception_requires_paired_witness(changed)


@pytest.mark.parametrize(
    "text",
    [
        "Sec. 435.553 or, if applicable, Sec. 435.555",
        "The State must deem the individual compliant under Sec. 435.553 or, if "
        "applicable, Sec. 435.555.",
        "(3) If applicable, as part of the more frequent verification of compliance "
        "under Sec. 435.557(d), the agency must notify the individual.",
        "The benefit is $50 or, if applicable, $75.",
    ],
)
def test_the_same_words_in_another_clause_keep_the_paired_witness(text):
    assert s._source_exception_requires_paired_witness(text)


def test_a_condition_added_to_a_listed_clause_of_the_section_is_read():
    clause = "Sec.  435.555, as specified in paragraph (b) of this section, the State"
    assert TEXT.count(clause) == 1
    found = clauses(
        TEXT.replace(clause, clause.replace("the State", "if it elects to, the State"))
    )
    assert len(paired(found)) == len(PAIRED) + 1


MODULE = """\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/regulation/42/435/558
rules:
  - name: state_must_continue_medicaid
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    source: 42 CFR 435.558(a)(3)
    versions:
      - effective_from: '2026-07-31'
        formula: enrolled_beneficiary
"""
CASES = [
    {
        "name": "enrolled",
        "period": "2027-01",
        "input": {"us:regulations/42-cfr/435/558#input.enrolled_beneficiary": True},
        "output": {
            "us:regulations/42-cfr/435/558#state_must_continue_medicaid": "holds"
        },
    }
]


def issues():
    profile = v._numeric_profile_for_citation_path(CITATION)
    bindings = s.collect_artifact_numeric_bindings(
        MODULE, extract_named_scalars=v.extract_named_scalar_occurrences
    )
    result = s.analyze_complete_source_unit(
        MODULE,
        TEXT,
        corpus_citation_path=CITATION,
        test_cases=CASES,
        extract_numeric_occurrences=functools.partial(
            v.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            v.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=v.extract_named_scalar_occurrences,
        numeric_value_is_grounded=v.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _, value in bindings),
        artifact_numeric_bindings=bindings,
    )
    return [str(issue) for issue in result.issues]


def test_the_section_keeps_every_other_demand(monkeypatch):
    def split(found):
        listed = [issue for issue in found if "require paired positive" in issue]
        assert len(listed) == 1
        entries = listed[0].split("missing: ", 1)[1].split("`; ")
        return [issue for issue in found if issue not in listed], entries

    others, entries = split(issues())
    monkeypatch.setattr(s, "_CROSS_REFERENCE_QUALIFIER_CLAUSES", frozenset())
    all_others, all_entries = split(issues())
    # The branches still need an output of their own, or a precise deferral.
    assert others == all_others
    for path in ("(a)", "(a)(2)(i)", "(c)(1)(i)(C)", "(d)(2)(iii)(A)"):
        assert any(
            "has no principal derived/relation output" in issue
            and f"in paragraph {path} of {CITATION} " in issue
            for issue in others
        )
    assert len(all_entries) == 19
    dropped = [entry for entry in all_entries if entry not in entries]
    assert [entry for entry in all_entries if entry in entries] == entries
    assert [re.match(r"paragraph (\S+) of", entry)[1] for entry in dropped] == [
        "(a)",
        "(a)(2)(i)",
        "(c)(1)(i)(C)",
        "(d)(2)(iii)(A)",
    ]
    for entry, (_, start) in zip(dropped, QUALIFIED.items(), strict=True):
        assert start in entry
