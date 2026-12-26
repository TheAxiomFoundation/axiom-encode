"""A proof atom on a unit above the module's own must quote the number (#2812).

The text of an ancestor also holds the paragraphs beside the unit. The section
is made up: item (8) states 40 dollars, item (9) states 25 dollars, and the
module is for item (9).
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.harness.validator_pipeline import (
    _unquoted_ancestor_literal_hint,
    evaluate_numeric_grounding_values_scoped,
    find_ungrounded_numeric_issues_scoped,
)

PARENT = "us/regulation/7/999/9/c"
UNIT = f"{PARENT}/9"
SIBLING = f"{PARENT}/8"
OWN = "(9) A household that includes a student receives an allowance of 25 dollars."
BESIDE = "(8) A household with a boarder receives an allowance of 40 dollars."
LEAD = "(c) Allowances. Each allowance below ends after 12 months:"
TEXTS = {UNIT: OWN, SIBLING: BESIDE, PARENT: f"{LEAD}\n{BESIDE}\n{OWN}"}

OWN_QUOTE = {"corpus_citation_path": UNIT, "excerpt": "an allowance of 25 dollars"}
LEAD_QUOTE = {
    "corpus_citation_path": PARENT,
    "excerpt": "Each allowance below ends after 12 months:",
}
PARENT_ONLY = {"corpus_citation_path": PARENT}
HINT = f"A proof atom cites `{PARENT}`, a unit above this module's own unit"


def _module(value, *sources, unit=UNIT, name="student_allowance", **verification):
    verification = {"corpus_citation_path": unit, **verification}
    rule = {
        "name": name,
        "kind": "parameter",
        "metadata": {
            "proof": {
                "atoms": [
                    {"path": "versions[0].formula", "kind": "parameter", "source": item}
                    for item in sources
                ]
            }
        },
        "versions": [{"effective_from": "2020-01-01", "formula": str(value)}],
    }
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": verification},
            "rules": [rule],
        }
    )


def _issues(content, *, texts=TEXTS, unit=UNIT, own=OWN):
    """What `validate` reports; the encode eval must judge the number alike."""

    arguments = {
        "module_source_text": own,
        "module_citation_path": unit,
        "proof_source_texts": texts,
    }
    issues = find_ungrounded_numeric_issues_scoped(content, **arguments)
    decisions = evaluate_numeric_grounding_values_scoped(content, **arguments)
    assert [grounded for *_literal, grounded in decisions] == [not issues]
    return issues


@pytest.mark.parametrize(
    ("sources", "hinted"),
    [
        # The three modules of the issue. Before, the last one was accepted.
        ([OWN_QUOTE], False),
        ([OWN_QUOTE, LEAD_QUOTE], False),
        ([PARENT_ONLY], True),
    ],
)
def test_a_sibling_amount_is_refused(sources, hinted):
    (issue,) = _issues(_module(40, *sources))
    assert issue.startswith("Ungrounded generated numeric literal: 40 does not appear")
    assert (HINT in issue) is hinted


def test_the_amount_of_the_unit_itself_needs_no_quote():
    assert _issues(_module(25, PARENT_ONLY)) == []
    assert _issues(_module(25, OWN_QUOTE)) == []


def test_a_number_of_the_words_above_the_unit_needs_its_quote():
    assert _issues(_module(12, LEAD_QUOTE)) == []
    (issue,) = _issues(_module(12, PARENT_ONLY))
    assert HINT in issue and "quote them verbatim in `source.excerpt`" in issue


def test_the_hint_speaks_only_of_a_number_that_the_text_above_states():
    (issue,) = _issues(_module(77, PARENT_ONLY))
    assert "A proof atom cites" not in issue


def test_the_hint_speaks_only_of_the_rule_that_states_the_number():
    content = yaml.safe_load(_module(40, OWN_QUOTE))
    content["rules"] += yaml.safe_load(_module(25, PARENT_ONLY, name="b"))["rules"]
    (issue,) = find_ungrounded_numeric_issues_scoped(
        yaml.safe_dump(content),
        module_source_text=OWN,
        module_citation_path=UNIT,
        proof_source_texts=TEXTS,
    )
    assert "literal: 40" in issue and HINT not in issue


def _two_rules(first, second):
    content = yaml.safe_load(first)
    content["rules"] += yaml.safe_load(second)["rules"]
    return find_ungrounded_numeric_issues_scoped(
        yaml.safe_dump(content),
        module_source_text=OWN,
        module_citation_path=UNIT,
        proof_source_texts=TEXTS,
    )


def test_an_equal_number_of_another_rule_attracts_no_hint():
    # The atom on the sibling grounds the 40 of `b`; the first rule's 40 is refused.
    grounded = _module(40, {"corpus_citation_path": SIBLING}, PARENT_ONLY, name="b")
    (issue,) = _two_rules(_module(40, OWN_QUOTE), grounded)
    assert "literal: 40" in issue and HINT not in issue


def test_equal_numbers_of_two_refused_rules_get_the_hint_once_where_it_belongs():
    # The second rule's own atom names the unit above; the first rule's doesn't.
    first, second = _two_rules(
        _module(40, OWN_QUOTE), _module(40, PARENT_ONLY, name="b")
    )
    assert HINT not in first and HINT in second


def test_a_number_that_no_rule_owns_gets_no_hint():
    # The reader falls back to one list for the module when it can't tell.
    paths = frozenset({UNIT})
    (rule,) = yaml.safe_load(_module(40, PARENT_ONLY))["rules"]
    owned = (rule, "versions[0].formula")
    assert HINT in _unquoted_ancestor_literal_hint(40.0, owned, TEXTS, paths)
    assert _unquoted_ancestor_literal_hint(40.0, None, TEXTS, paths) == ""


def test_the_hint_speaks_only_of_an_atom_at_the_path_of_the_number():
    content = yaml.safe_load(_module(40, OWN_QUOTE))
    (rule,) = content["rules"]
    rule["versions"].append({"effective_from": "2021-01-01", "formula": "25"})
    rule["metadata"]["proof"]["atoms"].append(
        {"path": "versions[1].formula", "kind": "parameter", "source": PARENT_ONLY}
    )
    (issue,) = find_ungrounded_numeric_issues_scoped(
        yaml.safe_dump(content),
        module_source_text=OWN,
        module_citation_path=UNIT,
        proof_source_texts=TEXTS,
    )
    assert "literal: 40" in issue and HINT not in issue


@pytest.mark.parametrize(
    "source",
    [
        # A table names its own place, and a provision beside the unit is not above it.
        {**PARENT_ONLY, "table": {"title": "Allowances"}},
        {"corpus_citation_path": SIBLING},
    ],
)
def test_the_hint_speaks_only_of_an_unquoted_unit_above(source):
    # Control: passes on main too.
    content = yaml.safe_load(_module(40, OWN_QUOTE))
    atoms = content["rules"][0]["metadata"]["proof"]["atoms"]
    path = "versions[0].formula"
    atoms.append({"path": path, "kind": "parameter", "source": source})
    (issue,) = _issues(yaml.safe_dump(content))
    assert "A proof atom cites" not in issue


@pytest.mark.parametrize(
    ("ancestor", "unit"),
    [
        (PARENT + "/", UNIT),
        ("us/regulation/7/999/9", UNIT),
        ("us/guidance/agency/memo", "us/guidance/agency/memo/page-2"),
    ],
)
def test_every_unit_above_is_an_ancestor(ancestor, unit):
    texts = {ancestor: TEXTS[PARENT], unit: OWN}
    content = _module(40, {"corpus_citation_path": ancestor}, unit=unit)
    assert _issues(content, texts=texts, unit=unit)


def test_the_path_that_the_module_records_is_enough():
    content = _module(40, PARENT_ONLY)
    assert _issues(content, unit=None)


def test_the_path_that_the_caller_validates_is_enough():
    # Control: passes on main too.
    assert _issues(_module(40, PARENT_ONLY, unit=None))
    assert _issues(_module(40, PARENT_ONLY, unit=None), unit=f" /{UNIT}/ ")


def test_a_shorter_number_is_no_unit_above():
    # Control: passes on main too.
    # `.../c/9` is not above `.../c/90`.
    texts = {f"{PARENT}/90": OWN, UNIT: BESIDE}
    content = _module(40, {"corpus_citation_path": UNIT}, unit=f"{PARENT}/90")
    assert _issues(content, texts=texts, unit=f"{PARENT}/90") == []


@pytest.mark.parametrize(
    "cited",
    [
        # The atom names the provision that states the amount.
        SIBLING,
        # A longer number, not a unit above `.../c/9`.
        "us/regulation/7/999/9/c/90",
        "us/statute/7/2014",
    ],
)
def test_another_provision_still_grounds_its_own_amount(cited):
    content = _module(40, {"corpus_citation_path": cited})
    assert _issues(content, texts={UNIT: OWN, cited: BESIDE}) == []


def test_a_unit_above_that_the_module_lists_as_its_own_still_counts():
    record = {"status": "plural_citation_history", "checked_paths": [UNIT, PARENT]}
    content = _module(40, PARENT_ONLY, upstream_source_check=record)
    assert _issues(content) == []


def test_a_rounding_instruction_of_a_sibling_is_no_proof():
    rounding = (
        "Increase the second digit after the decimal point by one if the third "
        "digit is five or more."
    )
    texts = {UNIT: OWN, SIBLING: rounding, PARENT: f"{LEAD}\n{rounding}\n{OWN}"}
    content = _module(0.5, PARENT_ONLY, name="rounding_half_unit")
    assert _issues(content, texts=texts)
    named = _module(0.5, {"corpus_citation_path": SIBLING}, name="rounding_half_unit")
    assert _issues(named, texts=texts) == []
