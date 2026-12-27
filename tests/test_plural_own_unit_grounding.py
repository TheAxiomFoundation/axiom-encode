"""A number of a migrated plural module is checked against its own unit.

Owner decision of 2026-12-17. A module that listed several units (two pages
of one table document, for example) is migrated in place to one primary
citation; the other units stay listed in
``upstream_source_check.checked_paths`` under ``plural_citation_history``.
For such a module only, the numeric grounding check gives the proof atom at a
number's own path the text of the unit that the atom cites, when the module
lists that unit. Nothing else changes: these tests pin both sides.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode import retired_source_metadata as migration_rules
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.validator_pipeline import (
    PLURAL_CITATION_HISTORY_STATUS,
    evaluate_numeric_grounding_values_scoped,
    find_ungrounded_numeric_issues_scoped,
    plural_history_unit_paths,
)
from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA_V3,
    RETIRED_LAYOUT_FINDINGS,
    RetiredSourceMetadataError,
    build_migration,
    load_plan_bytes,
    own_unit_grounded_numbers,
    require_no_new_finding,
    require_no_new_numeric_finding,
)

PAGE_1 = "us/guidance/usda/fns/example-standards/page-1"
PAGE_2 = "us/guidance/usda/fns/example-standards/page-2"
OUTSIDE = "us/guidance/usda/fns/another-memo/page-1"
MODULE = "us/policies/usda/snap/example/standards.yaml"
TEXTS = {
    PAGE_1: "Net Monthly Income Limit: 1 person $1,305; 2 persons $1,763.",
    PAGE_2: "Gross Monthly Income Limit: 1 person $2,152; 2 persons $2,909.",
    OUTSIDE: "The older memo states $2,152 and $2,909 and $1,305 and $1,763.",
}


def finding(number: int) -> str:
    return (
        f"Ungrounded generated numeric literal: {number} does not appear as a "
        "substantive numeric value in the source text."
    )


def table_rule(name: str, cited: str | None, first: int, second: int) -> str:
    atom = (
        ""
        if cited is None
        else (
            "    metadata:\n      proof:\n        atoms:\n"
            "          - path: versions[0].values\n"
            "            kind: parameter_table\n"
            "            source:\n"
            f"              corpus_citation_path: {cited}\n"
            f"              value_key: {name}\n"
            "              table:\n"
            "                header: Monthly Income Limit\n"
            "                row_key: household_size\n"
            "                column_key: all_states\n"
        )
    )
    return (
        f"  - name: {name}\n    kind: parameter\n    dtype: Money\n"
        "    indexed_by: household_size\n" + atom + "    versions:\n"
        "      - effective_from: '2025-10-01'\n        values:\n"
        f"          1: {first}\n          2: {second}\n"
    )


# A rule with no number whose atom cites the first page: the migration takes
# the first listed path as the primary only when a rule cites it.
ANCHOR = (
    "  - name: household_is_large\n    kind: derived\n    entity: Household\n"
    "    dtype: Boolean\n    period: Month\n"
    "    metadata:\n      proof:\n        atoms:\n"
    "          - path: versions[0].formula\n            source:\n"
    f"              corpus_citation_path: {PAGE_1}\n"
    "    versions:\n      - effective_from: '2025-10-01'\n"
    "        formula: household_size > household_size_limit\n"
)


def rules(second_cites: str | None = PAGE_2, first_cites: str | None = PAGE_1) -> str:
    return (
        "rules:\n"
        + table_rule("net_table", first_cites, 1305, 1763)
        + table_rule("gross_table", second_cites, 2152, 2909)
        + ANCHOR
    )


def history(*paths: str, status: str = PLURAL_CITATION_HISTORY_STATUS) -> str:
    return (
        f"    corpus_citation_path: {PAGE_1}\n"
        "    upstream_source_check:\n"
        f"      status: {status}\n"
        "      checked_paths:\n"
        + "".join(f"      - {path}\n" for path in paths)
        + "      rationale: The removed plural list named these paths.\n"
    )


def module(block: str, body: str | None = None) -> str:
    return (
        "format: rulespec/v1\nmodule:\n  summary: Example standards.\n"
        "  source_verification:\n" + block + (rules() if body is None else body)
    )


MIGRATED = module(history(PAGE_1, PAGE_2))
PLURAL = module(f"    corpus_citation_paths:\n      - {PAGE_1}\n      - {PAGE_2}\n")


def issues(content: str, texts=TEXTS) -> list[str]:
    """What ``validate`` reports: the primary is the module source."""

    return find_ungrounded_numeric_issues_scoped(
        content,
        module_source_text=texts.get(PAGE_1),
        module_citation_path=PAGE_1,
        proof_source_texts=dict(texts),
    )


# ---- the rule ----


def test_the_status_is_the_one_that_the_migration_writes():
    assert PLURAL_CITATION_HISTORY_STATUS == migration_rules.PLURAL_HISTORY_STATUS


def test_a_table_on_the_second_listed_unit_is_grounded_by_that_unit():
    """The shape of the FY 2026 income eligibility standards module."""

    assert plural_history_unit_paths(validator_pipeline.yaml.safe_load(MIGRATED)) == {
        PAGE_1,
        PAGE_2,
    }
    assert issues(MIGRATED) == []
    # Without the listed unit the same module has the two findings.
    assert issues(module(history(PAGE_1))) == [finding(2152), finding(2909)]


def test_a_number_that_the_cited_unit_does_not_state_is_not_grounded():
    """The rule cites page 1; only page 2 states the number."""

    assert issues(module(history(PAGE_1, PAGE_2), rules(second_cites=PAGE_1))) == [
        finding(2152),
        finding(2909),
    ]
    # And a number that no unit states, in a rule that cites page 2.
    texts = {**TEXTS, PAGE_2: "Gross Monthly Income Limit: 1 person $2,152."}
    assert issues(MIGRATED, texts) == [finding(2909)]


def test_a_rule_with_no_atom_is_not_grounded_by_a_listed_unit():
    assert issues(module(history(PAGE_1, PAGE_2), rules(second_cites=None))) == [
        finding(2152),
        finding(2909),
    ]


def test_an_atom_that_cites_a_unit_outside_the_list_is_not_grounded():
    """The outside unit states both numbers; the module does not list it."""

    content = module(history(PAGE_1, PAGE_2), rules(second_cites=OUTSIDE))
    assert issues(content) == [finding(2152), finding(2909)]
    # Listed, it grounds them: the list is what admits the unit.
    assert issues(module(history(PAGE_1, OUTSIDE), rules(second_cites=OUTSIDE))) == []


@pytest.mark.parametrize("text", [None, ""], ids=["no-row", "empty"])
def test_a_listed_unit_with_no_text_in_the_corpus_input_grounds_nothing(text):
    assert issues(MIGRATED, {**TEXTS, PAGE_2: text}) == [
        finding(2152),
        finding(2909),
    ]
    without = {path: body for path, body in TEXTS.items() if path != PAGE_2}
    assert issues(MIGRATED, without) == [finding(2152), finding(2909)]


def test_a_listed_unit_is_numeric_evidence_when_the_primary_has_no_text():
    """The module has evidence, so each number is judged, not the module."""

    # No table cell of the fixture is in this text: the unit text is the
    # only numeric evidence of the module.
    texts = {PAGE_1: None, PAGE_2: "1 person $2,152; 2 persons $2,909."}
    assert issues(MIGRATED, texts) == [finding(1305), finding(1763)]
    # Without the listed unit nothing is evidence at all. A listed unit with
    # an empty text is no evidence either.
    for content, unit_texts in (
        (module(history(PAGE_1)), texts),
        (MIGRATED, {PAGE_1: None, PAGE_2: ""}),
    ):
        (only,) = issues(content, unit_texts)
        assert only.startswith("Numeric source required: ")


def test_one_listed_unit_does_not_ground_the_rule_of_another():
    """No fallback to "any listed unit": each atom reads its own unit only."""

    swapped = module(
        history(PAGE_1, PAGE_2), rules(second_cites=PAGE_1, first_cites=PAGE_2)
    )
    # The net table cites page 2 and is on page 1: the module source (the
    # primary) still grounds it, as for every module. The gross table cites
    # page 1 and is on page 2: nothing grounds it.
    assert issues(swapped) == [finding(2152), finding(2909)]
    decisions = evaluate_numeric_grounding_values_scoped(
        swapped, module_source_text=None, proof_source_texts=dict(TEXTS)
    )
    assert [grounded for *_, grounded in decisions] == [False] * 4


# ---- nothing changes for a module that the migration did not write ----

NOT_MIGRATED = {
    "no-record": module(f"    corpus_citation_path: {PAGE_1}\n"),
    "another-status": module(
        history(PAGE_1, PAGE_2, status="checked_higher_authority")
    ),
    "status-in-other-case": module(
        history(PAGE_1, PAGE_2, status="Plural_Citation_History")
    ),
    "plural-list-still-there": module(
        history(PAGE_1, PAGE_2)
        + f"    corpus_citation_paths:\n      - {PAGE_1}\n      - {PAGE_2}\n"
    ),
    "no-singular-citation": module(
        history(PAGE_1, PAGE_2).replace(f"    corpus_citation_path: {PAGE_1}\n", "")
    ),
    "paths-not-a-list": module(
        history(PAGE_1).replace(f"      - {PAGE_1}\n", f"        a: {PAGE_2}\n")
    ),
    "a-path-that-is-no-string": module(
        history(PAGE_1, PAGE_2).replace(f"      - {PAGE_2}\n", "      - 2\n")
    ),
    "record-is-a-list": module(
        f"    corpus_citation_path: {PAGE_1}\n"
        "    upstream_source_check:\n"
        f"      - status: {PLURAL_CITATION_HISTORY_STATUS}\n"
        f"      - {PAGE_2}\n"
    ),
    "record-on-the-module-not-the-verification": (
        "format: rulespec/v1\nmodule:\n  summary: Example standards.\n"
        "  upstream_source_check:\n"
        f"    status: {PLURAL_CITATION_HISTORY_STATUS}\n"
        f"    checked_paths:\n    - {PAGE_2}\n"
        f"  source_verification:\n    corpus_citation_path: {PAGE_1}\n" + rules()
    ),
    "plural-base": PLURAL,
}


@pytest.mark.parametrize("name", sorted(NOT_MIGRATED))
def test_a_module_that_is_not_a_migrated_plural_module_keeps_its_issues(
    name, monkeypatch
):
    content = NOT_MIGRATED[name]
    payload = validator_pipeline.yaml.safe_load(content)
    assert plural_history_unit_paths(payload) == frozenset()
    with_rule = issues(content)
    decisions = evaluate_numeric_grounding_values_scoped(
        content,
        module_source_text=TEXTS[PAGE_1],
        module_citation_path=PAGE_1,
        proof_source_texts=dict(TEXTS),
    )
    # The same module under a validator with the rule taken out.
    monkeypatch.setattr(
        validator_pipeline, "plural_history_unit_paths", lambda _: frozenset()
    )
    assert issues(content) == with_rule
    assert (
        evaluate_numeric_grounding_values_scoped(
            content,
            module_source_text=TEXTS[PAGE_1],
            module_citation_path=PAGE_1,
            proof_source_texts=dict(TEXTS),
        )
        == decisions
    )
    # Each one still has the finding that the rule would remove.
    assert finding(2152) in with_rule and finding(2909) in with_rule


def test_the_rule_is_the_only_difference_for_a_migrated_module(monkeypatch):
    """With the rule taken out, the migrated module is the single-source one."""

    monkeypatch.setattr(
        validator_pipeline, "plural_history_unit_paths", lambda _: frozenset()
    )
    assert issues(MIGRATED) == issues(NOT_MIGRATED["no-record"])
    assert issues(MIGRATED) == [finding(2152), finding(2909)]


def test_a_citation_only_atom_reads_its_unit_as_before():
    """The fallback of an atom with no cells does not depend on the list."""

    body = rules().replace(
        "              value_key: gross_table\n"
        "              table:\n"
        "                header: Monthly Income Limit\n"
        "                row_key: household_size\n"
        "                column_key: all_states\n",
        "",
    )
    assert body != rules()
    assert issues(module(f"    corpus_citation_path: {PAGE_1}\n", body)) == []
    assert issues(module(history(PAGE_1, PAGE_2), body)) == []


# ---- the migration command ----

BASE = "a" * 40
TREE = "b" * 40


def migration_of(content: str):
    plan = load_plan_bytes(
        json.dumps(
            {"schema_version": PLAN_SCHEMA_V3, "base_commit": BASE, "modules": [MODULE]}
        ).encode()
    )
    return build_migration(plan, base_tree=TREE, base_files={MODULE: content.encode()})


def plural(body: str | None = None) -> str:
    return module(
        f"    corpus_citation_paths:\n      - {PAGE_1}\n      - {PAGE_2}\n", body
    )


def numeric_gate(content: str, texts=TEXTS) -> None:
    require_no_new_numeric_finding(
        migration_of(content),
        base_files={MODULE: content.encode()},
        source_text=texts.get,
    )


def untyped(message: str) -> dict:
    return {
        "message": message,
        "check": None,
        "subject": None,
        "expected": None,
        "mode": "blocking",
        "suppressed": False,
    }


def static_findings(content: str, texts=TEXTS):
    """What the engine-free CI stage reports for the numeric check.

    On the base bytes the validator reads no text for a plural list; on the
    migrated bytes it reads the primary. The two layout findings go too.
    """

    migration = migration_of(content)
    (item,) = migration.files

    def findings(path: str, side: str):
        assert path == MODULE
        if side == "before":
            found = find_ungrounded_numeric_issues_scoped(
                content, module_source_text=None, proof_source_texts=dict(texts)
            )
            return [untyped(RETIRED_LAYOUT_FINDINGS[0]), *map(untyped, found)]
        return list(map(untyped, issues(item.after.decode(), texts)))

    return migration, findings


def test_the_migrated_bytes_carry_the_record_that_the_validator_reads():
    (item,) = migration_of(plural()).files
    payload = validator_pipeline.yaml.safe_load(item.after)
    assert payload["module"]["source_verification"] == {
        "corpus_citation_path": PAGE_1,
        "upstream_source_check": {
            "status": PLURAL_CITATION_HISTORY_STATUS,
            "checked_paths": [PAGE_1, PAGE_2],
            "rationale": migration_rules.PLURAL_HISTORY_RATIONALE,
        },
    }
    assert plural_history_unit_paths(payload) == {PAGE_1, PAGE_2}


def test_a_two_page_module_passes_both_gates_of_the_migration():
    numeric_gate(plural())
    migration, findings = static_findings(plural())
    # The base has the four numbers as findings; the migrated module has none.
    assert [f["message"] for f in findings(MODULE, "before")][1:] == [
        finding(1305),
        finding(1763),
        finding(2152),
        finding(2909),
    ]
    assert findings(MODULE, "after") == []
    (report,) = require_no_new_finding(
        migration, findings=findings, source_text=TEXTS.get
    )
    assert [
        (gone["message"], gone["reason"]) for gone in report["removed_findings"]
    ] == [
        (RETIRED_LAYOUT_FINDINGS[0], "retired-layout"),
        (finding(1305), "own-unit-grounding"),
        (finding(1763), "own-unit-grounding"),
        (finding(2152), "own-unit-grounding"),
        (finding(2909), "own-unit-grounding"),
    ]


def test_without_the_release_text_no_numeric_finding_is_explained():
    migration, findings = static_findings(plural())
    with pytest.raises(RetiredSourceMetadataError) as refusal:
        require_no_new_finding(migration, findings=findings)
    assert "0 gained, 4 gone that the retired layout does not explain" in str(
        refusal.value
    )


def test_a_rule_that_cites_page_1_for_a_number_of_page_2_is_refused():
    with pytest.raises(RetiredSourceMetadataError) as refusal:
        numeric_gate(plural(rules(second_cites=PAGE_1)))
    message = str(refusal.value)
    assert "2 numeric finding(s) appear" in message and "2152" in message
    assert "needs a reviewed decision" in message


def test_a_rule_with_no_atom_is_refused_on_either_page():
    # A number of the second page: the numeric gate.
    with pytest.raises(RetiredSourceMetadataError, match="2 numeric finding"):
        numeric_gate(plural(rules(second_cites=None)))
    # A number of the first page: the primary grounds it after the migration,
    # so the finding goes; no atom cites a unit for it, so nothing explains it.
    content = plural(rules(first_cites=None))
    numeric_gate(content)
    migration, findings = static_findings(content)
    assert findings(MODULE, "after") == []
    with pytest.raises(RetiredSourceMetadataError) as refusal:
        require_no_new_finding(migration, findings=findings, source_text=TEXTS.get)
    assert (
        f"{MODULE}: the migration changes the module's validator findings: "
        "0 gained, 2 gone that the retired layout does not explain "
        f"(checks: untyped; first: {finding(1305)})" in str(refusal.value)
    )


def test_a_rule_that_cites_a_unit_outside_the_list_is_not_explained():
    """A citation-only atom on an outside unit: the validator reads that unit
    for every module, before and after. The migration does not accept it as
    the reason for a finding that goes."""

    body = rules(first_cites=OUTSIDE).replace(
        "              value_key: net_table\n"
        "              table:\n"
        "                header: Monthly Income Limit\n"
        "                row_key: household_size\n"
        "                column_key: all_states\n",
        "",
    )
    assert body != rules(first_cites=OUTSIDE)
    content = plural(body)
    (item,) = migration_of(content).files
    assert own_unit_grounded_numbers(
        item.after, listed_paths=[PAGE_1, PAGE_2], source_text=TEXTS.get
    ) == {"2152", "2909"}
    # With table cells the outside unit grounds nothing, before or after: the
    # finding stays, and the gross table is still explained by its own page.
    content = plural(rules(first_cites=OUTSIDE))
    (item,) = migration_of(content).files
    assert own_unit_grounded_numbers(
        item.after, listed_paths=[PAGE_1, PAGE_2], source_text=TEXTS.get
    ) == {"2152", "2909"}
    migration, findings = static_findings(content)
    with pytest.raises(RetiredSourceMetadataError) as refusal:
        require_no_new_finding(migration, findings=findings, source_text=TEXTS.get)
    assert "0 gained, 2 gone" in str(refusal.value)
    assert finding(1305) in str(refusal.value)


@pytest.mark.parametrize("text", [None, ""], ids=["no-row", "empty"])
def test_a_listed_unit_that_the_release_does_not_hold_explains_nothing(text):
    texts = {**TEXTS, PAGE_2: text}
    (item,) = migration_of(plural()).files
    assert own_unit_grounded_numbers(
        item.after, listed_paths=[PAGE_1, PAGE_2], source_text=texts.get
    ) == {"1305", "1763"}
    # The numbers of the missing page are findings before and after: nothing
    # is gained and nothing goes, and the module keeps its two findings.
    numeric_gate(plural(), texts)
    migration, findings = static_findings(plural(), texts)
    assert [f["message"] for f in findings(MODULE, "after")] == [
        finding(2152),
        finding(2909),
    ]
    (report,) = require_no_new_finding(
        migration, findings=findings, source_text=texts.get
    )
    assert [gone["reason"] for gone in report["removed_findings"]] == [
        "retired-layout",
        "own-unit-grounding",
        "own-unit-grounding",
    ]


def test_a_number_written_twice_is_explained_only_when_both_places_are_grounded():
    """Mutation: one grounded place must not explain the finding of the other."""

    body = rules() + table_rule("copy_of_gross", None, 2152, 2909)
    (item,) = migration_of(plural(body)).files
    assert own_unit_grounded_numbers(
        item.after, listed_paths=[PAGE_1, PAGE_2], source_text=TEXTS.get
    ) == {"1305", "1763"}


def test_only_the_listed_units_are_read_for_the_explanation():
    read = []

    def text(path):
        read.append(path)
        return TEXTS.get(path)

    (item,) = migration_of(plural(rules(second_cites=OUTSIDE))).files
    assert own_unit_grounded_numbers(
        item.after, listed_paths=[PAGE_1, PAGE_2], source_text=text
    ) == {"1305", "1763"}
    assert read == [PAGE_1, PAGE_2]


def test_the_explanation_names_a_number_as_the_validator_does():
    """``0.20`` is ``0.20 (0.2)`` in the finding; the explanation must match."""

    body = (
        "rules:\n  - name: example_rate\n    kind: parameter\n    dtype: Rate\n"
        "    metadata:\n      proof:\n        atoms:\n"
        "          - path: versions[0].formula\n            source:\n"
        f"              corpus_citation_path: {PAGE_1}\n"
        "              table:\n                header: Rate\n"
        "    versions:\n      - effective_from: '2025-01-01'\n"
        "        formula: '0.20'\n"
    )
    texts = {PAGE_1: "The rate is 0.20 of the amount.", PAGE_2: "Nothing."}
    content = plural(body)
    migration, findings = static_findings(content, texts)
    (gone,) = [f["message"] for f in findings(MODULE, "before")][1:]
    assert gone.startswith("Ungrounded generated numeric literal: 0.20 (0.2) does")
    (report,) = require_no_new_finding(
        migration, findings=findings, source_text=texts.get
    )
    assert [r["reason"] for r in report["removed_findings"]] == [
        "retired-layout",
        "own-unit-grounding",
    ]


def test_a_finding_of_another_check_with_a_number_is_not_explained():
    migration, findings = static_findings(plural())

    def with_other(path, side):
        found = findings(path, side)
        if side == "before":
            found.append(untyped("Numeric source required: 2152 has no source."))
            found.append({**untyped(finding(2152)), "check": "proof:other/check"})
        return found

    with pytest.raises(RetiredSourceMetadataError) as refusal:
        require_no_new_finding(migration, findings=with_other, source_text=TEXTS.get)
    assert "0 gained, 2 gone" in str(refusal.value)


def test_a_module_whose_list_is_not_removed_gets_no_numeric_explanation():
    """A values-only migration removes no plural list."""

    content = module(
        f"    corpus_citation_path: {PAGE_1}\n    values:\n      net_table:\n"
        "        1: 1305\n        2: 1763\n"
    )
    migration = migration_of(content)
    (record,) = migration.receipt["primaries"]
    assert record.get("removed_corpus_citation_paths") is None

    def findings(path, side):
        return [untyped(finding(1305))] if side == "before" else []

    with pytest.raises(RetiredSourceMetadataError, match="0 gained, 1 gone"):
        require_no_new_finding(migration, findings=findings, source_text=TEXTS.get)


# ---- review round 1 of the rule ----


def two_atom_body() -> str:
    """One rule, two atoms at two paths, each citing another listed unit.

    The atom at ``versions[0].values`` cites page 1 for the gross numbers,
    which only page 2 states. The atom at ``versions[1].values`` cites page 2
    for the net numbers, which only page 1 states.
    """

    body = rules(second_cites=PAGE_1)
    start = body.index("  - name: gross_table")
    versions = body.index("    versions:", start)
    body = (
        body[:versions] + "          - path: versions[1].values\n"
        "            source:\n"
        f"              corpus_citation_path: {PAGE_2}\n" + body[versions:]
    )
    anchor = body.index("  - name: household_is_large")
    return (
        body[:anchor] + "      - effective_from: '2026-10-01'\n        values:\n"
        "          1: 1305\n          2: 1763\n" + body[anchor:]
    )


def test_the_text_of_a_listed_unit_stays_at_the_path_of_the_atom_that_cites_it():
    """Mutation: a unit's text must not reach the other atom paths of a rule."""

    content = module(history(PAGE_1, PAGE_2), two_atom_body())
    assert issues(content) == [finding(2152), finding(2909)]
    values = evaluate_numeric_grounding_values_scoped(
        content, module_source_text=None, proof_source_texts=dict(TEXTS)
    )
    assert [(raw, grounded) for _line, raw, _value, grounded in values] == [
        ("1305", True),
        ("1763", True),
        ("2152", False),
        ("2909", False),
        ("1305", False),
        ("1763", False),
    ]
    assert (
        own_unit_grounded_numbers(
            content.encode(), listed_paths=[PAGE_1, PAGE_2], source_text=TEXTS.get
        )
        == frozenset()
    )


EVIDENCE = {
    "excerpt": "              excerpt: The limit is $9,999.\n",
    "quote": "              quote: The limit is $9,999.\n",
    "table": "              table:\n                cell: 9999\n",
}
NO_CITATION = {
    "absent": "",
    "blank": "              corpus_citation_path: '   '\n",
    "empty": "              corpus_citation_path: ''\n",
    "number": "              corpus_citation_path: 7\n",
    "list": f"              corpus_citation_path: [{PAGE_1}]\n",
}


def uncited_rule(field: str, citation: str, *, top_level_proof: bool = False) -> str:
    atoms = (
        "atoms:\n          - path: versions[0].formula\n            source:\n"
        + NO_CITATION[citation]
        + EVIDENCE[field]
    )
    if top_level_proof:
        atoms = atoms.replace("\n    ", "\n")
        proof = "    proof:\n      " + atoms
    else:
        proof = "    metadata:\n      proof:\n        " + atoms
    return (
        "  - name: other_limit\n    kind: parameter\n    dtype: Money\n"
        + proof
        + "    versions:\n      - effective_from: '2025-10-01'\n"
        "        formula: '9999'\n"
    )


@pytest.mark.parametrize("top_level_proof", [False, True], ids=["metadata", "rule"])
@pytest.mark.parametrize("citation", sorted(NO_CITATION))
@pytest.mark.parametrize("field", sorted(EVIDENCE))
def test_a_module_with_evidence_that_cites_no_unit_has_no_own_unit_number(
    field, citation, top_level_proof
):
    """The validator accepts such evidence as written: no unit states it.

    A citation that is blank or is no text cites no unit. The validator reads
    the proof of a rule from ``metadata.proof`` and from ``proof``.
    """

    content = module(
        history(PAGE_1, PAGE_2),
        rules() + uncited_rule(field, citation, top_level_proof=top_level_proof),
    )
    assert yaml.safe_load(content)["rules"][-1]["name"] == "other_limit"
    values = evaluate_numeric_grounding_values_scoped(
        content, module_source_text=None, proof_source_texts=dict(TEXTS)
    )
    assert ("9999", True) in [(raw, grounded) for _l, raw, _v, grounded in values]
    assert migration_rules._has_evidence_atom_without_citation(content.encode())
    assert (
        own_unit_grounded_numbers(
            content.encode(), listed_paths=[PAGE_1, PAGE_2], source_text=TEXTS.get
        )
        == frozenset()
    )
    # The same module without that atom keeps its own-unit numbers.
    assert not migration_rules._has_evidence_atom_without_citation(MIGRATED.encode())
    assert own_unit_grounded_numbers(
        MIGRATED.encode(), listed_paths=[PAGE_1, PAGE_2], source_text=TEXTS.get
    ) == {"1305", "1763", "2152", "2909"}


def test_a_module_that_is_not_yaml_has_no_own_unit_number():
    assert migration_rules._has_evidence_atom_without_citation(b"rules: [") is True
    assert migration_rules._has_evidence_atom_without_citation(b"\xff") is True


# ---- the encode path does not accept the record ----

ATTESTATION = {
    "requested_corpus_citation_path": PAGE_1,
    "resolved_corpus_citation_path": PAGE_1,
    "source_sha256": "a" * 64,
}
MIGRATED_SHA256 = hashlib.sha256(MIGRATED.encode()).hexdigest()


def stub_attestation(monkeypatch) -> None:
    monkeypatch.setattr(
        cli, "_generated_result_source_attestation", lambda result: ATTESTATION
    )
    monkeypatch.setattr(
        cli, "_source_attestation_structure_issues", lambda attestation: []
    )
    monkeypatch.setattr(
        cli, "_source_attestation_binding_issues", lambda attestation, found: []
    )


def stamp(tmp_path, monkeypatch, content: str, **attributes):
    stub_attestation(monkeypatch)
    generated = tmp_path / "standards.yaml"
    generated.write_text(content, encoding="utf-8")
    result = SimpleNamespace(**attributes)
    cli._stamp_generated_source_attestation_for_apply(result, generated)
    return generated.read_text(encoding="utf-8")


REFUSAL = (
    "upstream_source_check with the status plural_citation_history is "
    "written by the retired source metadata migration only"
)
NO_BACKEND = object()


@pytest.mark.parametrize(
    "backend",
    [
        "claude",
        "codex",
        "openai",
        "",
        "claude-api",
        "manual",
        "CODEX",
        None,
        NO_BACKEND,
    ],
    ids=lambda value: "absent" if value is NO_BACKEND else repr(value),
)
def test_the_encode_path_refuses_a_candidate_of_any_backend_with_the_record(
    tmp_path, monkeypatch, backend
):
    """Known bad: a candidate writes the record to get its listed units read.

    The refusal comes before the stamp reads the backend, so a result with an
    empty, missing or unknown backend is refused too.
    """

    attributes = {} if backend is NO_BACKEND else {"backend": backend}
    with pytest.raises(RuntimeError, match=REFUSAL):
        stamp(tmp_path, monkeypatch, MIGRATED, **attributes)
    assert (tmp_path / "standards.yaml").read_text() == MIGRATED


def test_a_real_promotion_of_a_candidate_with_the_record_is_refused(
    tmp_path, monkeypatch
):
    """The result that the promotion code builds, given to the real stamp.

    A promotion holds the candidate to the digest of its own bytes
    (``_IMMUTABLE_RULESPEC_SHA256_ATTR``), so that digest is no proof that the
    bytes are landed.
    """

    relative = Path("us/policies/usda/snap/example/standards.yaml")
    companion = Path("us/policies/usda/snap/example/standards.test.yaml")
    repo = tmp_path / "repo"
    (repo / relative).parent.mkdir(parents=True)
    (repo / relative).write_text(MIGRATED, encoding="utf-8")
    (repo / companion).write_text("[]\n", encoding="utf-8")
    monkeypatch.setattr(cli, "zero_rule_admission_refusal", lambda content: None)
    monkeypatch.setattr(
        cli, "_manifest_primary_source_verifications", lambda **_: ({}, "us")
    )
    monkeypatch.setattr(
        cli,
        "resolve_corpus_source_unit",
        lambda citation, release: SimpleNamespace(
            body="text",
            source_attestation=dict(ATTESTATION),
            amendment_documents=(),
        ),
    )
    seen = {}

    def validation(result, **_):
        stub_attestation(monkeypatch)
        seen["attributes"] = dict(vars(result))
        cli._stamp_generated_source_attestation_for_apply(
            result, Path(result.output_file)
        )
        raise AssertionError("the stamp accepted the promoted candidate")

    monkeypatch.setattr(cli, "_run_generated_encoding_overlay_validation", validation)
    with pytest.raises(RuntimeError, match=REFUSAL):
        cli._validate_reviewed_candidate_unit(
            repo_path=repo,
            citation="us/x",
            rulespec_relative=relative,
            companion_relative=companion,
            before={relative: MIGRATED.encode(), companion: b"[]\n"},
            local_corpus_release=None,
            axiom_rules_path=tmp_path,
            axiom_compose_path=None,
            dependency_roots=(),
        )
    # The shape that production builds: the promotion mark and the digest.
    assert seen["attributes"][cli._REVIEWED_CANDIDATE_PROMOTION_ATTR] is True
    assert seen["attributes"][cli._IMMUTABLE_RULESPEC_SHA256_ATTR] == MIGRATED_SHA256
    assert seen["attributes"]["backend"] == "openai"


@pytest.mark.parametrize(
    "digest", [MIGRATED_SHA256, "0" * 64], ids=["own-digest", "forged-digest"]
)
@pytest.mark.parametrize("backend", ["claude", "codex", "openai"])
def test_a_tests_only_repair_of_a_candidate_with_the_record_is_refused(
    tmp_path, monkeypatch, backend, digest
):
    """Its digest is the digest of a rejected model candidate, landed or not."""

    with pytest.raises(RuntimeError, match=REFUSAL):
        stamp(
            tmp_path,
            monkeypatch,
            MIGRATED,
            backend=backend,
            **{cli._IMMUTABLE_RULESPEC_SHA256_ATTR: digest},
        )


def test_the_encode_path_refuses_the_record_with_any_list(tmp_path, monkeypatch):
    """The refusal reads the status alone, not the shape that grants the rule."""

    content = module(history(PAGE_1, PAGE_2).replace(f"      - {PAGE_2}\n", ""))
    with pytest.raises(RuntimeError, match=REFUSAL):
        stamp(tmp_path, monkeypatch, content, backend="claude")


def test_the_encode_path_takes_a_candidate_with_another_record(tmp_path, monkeypatch):
    content = module(history(PAGE_1, PAGE_2, status="source_text_checked"))
    stamped = stamp(tmp_path, monkeypatch, content, backend="claude")
    assert "source_sha256: " + "a" * 64 in stamped
    assert plural_history_unit_paths(yaml.safe_load(stamped)) == set()


def refresh(**changes) -> dict:
    """The marks of a manifest refresh, which revalidates landed bytes."""

    return {
        "backend": "claude",
        cli._MANIFEST_ONLY_REFRESH_ATTR: True,
        cli._IMMUTABLE_RULESPEC_SHA256_ATTR: MIGRATED_SHA256,
        **changes,
    }


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {cli._MANIFEST_ONLY_REFRESH_ATTR: False},
        {cli._IMMUTABLE_RULESPEC_SHA256_ATTR: "0" * 64},
        {
            cli._REVIEWED_CANDIDATE_PROMOTION_ATTR: True,
            cli._MANIFEST_ONLY_REFRESH_ATTR: None,
        },
    ],
    ids=["refresh", "refresh-false", "another-digest", "promotion-mark"],
)
def test_no_mark_exempts_a_result_with_the_record(tmp_path, monkeypatch, changes):
    """Not even a manifest refresh with the digest of the bytes it holds.

    A module that the migration wrote is covered by a migration manifest, and
    a refresh takes only a model apply manifest (the test below), so no real
    refresh brings the record. The stamp has no exemption for one.
    """

    with pytest.raises(RuntimeError, match=REFUSAL):
        stamp(tmp_path, monkeypatch, MIGRATED, **refresh(**changes))
    assert (tmp_path / "standards.yaml").read_text() == MIGRATED


def test_a_manifest_refresh_takes_only_a_model_apply_manifest():
    """Pin the reason that a refresh never meets a migrated module."""

    source = inspect.getsource(cli._historical_manifest_refresh_inputs)
    assert 'payload.get("tool") != APPLIED_ENCODING_MODEL_TOOL' in source
    assert "historical apply manifest is not a model apply manifest" in source
    assert cli.RETIRED_SOURCE_METADATA_TOOL != cli.APPLIED_ENCODING_MODEL_TOOL


def test_a_reviewed_repair_whose_registered_postimage_has_the_record_is_taken(
    tmp_path, monkeypatch
):
    """The one result that may carry the record: a reviewed, registered patch.

    A registered patch may declare a ``module`` change, so a reviewed repair
    can add the record. It is held to its registered postimage, and the patch
    registry is code reviewed; the stamp does not refuse it. Known residual:
    nothing but that review stops a registered patch from adding the record.
    """

    from axiom_encode import reviewed_repair_patch

    stub_attestation(monkeypatch)
    generated = tmp_path / "standards.yaml"
    generated.write_text(MIGRATED, encoding="utf-8")
    package = SimpleNamespace(manifest={"citation": "us/x"})
    monkeypatch.setattr(
        reviewed_repair_patch,
        "verify_repair_binding",
        lambda binding: (package, (MIGRATED.encode("utf-8"), b"")),
    )
    result = reviewed_repair_patch.ReviewedRepairResult(
        output_file=str(generated),
        citation="us/x",
        source_attestation=dict(ATTESTATION),
        context_manifest_file=str(tmp_path / "context.json"),
        review_binding={},
    )
    cli._stamp_generated_source_attestation_for_apply(result, generated)
    assert generated.read_text(encoding="utf-8") == MIGRATED
    # The same bytes as a model candidate are refused.
    with pytest.raises(RuntimeError, match=REFUSAL):
        stamp(tmp_path, monkeypatch, MIGRATED, backend="claude")


def test_the_refusal_is_the_first_step_of_the_stamp_after_a_reviewed_repair():
    """Pin: the check runs before the stamp reads the backend."""

    source = inspect.getsource(cli._stamp_generated_source_attestation_for_apply)
    refusal = source.index(
        "_refuse_plural_history_record_for_apply(result, output_file)"
    )
    assert source.index("isinstance(result, ReviewedRepairResult)") < refusal
    assert refusal < source.index("backend = ")
    refusal_source = inspect.getsource(cli._refuse_plural_history_record_for_apply)
    # Two returns: bytes that do not parse, and a module without the record.
    assert refusal_source.count("return\n") == 2
    assert "_REVIEWED_CANDIDATE_PROMOTION_ATTR" not in refusal_source
    assert "_MANIFEST_ONLY_REFRESH_ATTR" not in refusal_source
