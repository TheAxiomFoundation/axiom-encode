"""Start date of a date-silent source unit (#2212).

The cases mirror the local encode of
``us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-16`` on
2026-11-12: the unit prints no date, the corpus snapshot is 2026-07-17,
attempt 1 copied ``2025-10-01`` from a neighbouring module and attempt 2 used
the evidence floor ``2026-08-01``. The module text here is synthetic; the
attempt-1 candidate itself is not public.
"""

from __future__ import annotations

import dataclasses
import functools
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.eval_prompt_surface import (
    render_date_silent_scaffold_guidance,
)
from axiom_encode.harness.start_date_evidence import (
    CHECK_START_UNSUPPORTED,
    StartDateEvidence,
    date_silent_start_issues,
    evidence_floor,
    start_date_evidence_from_metadata,
    text_prints_any_date,
    text_prints_date,
)

CITATION = "us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-16"
CHECK_ID = "complete-source-unit:effective-date/start-unsupported"
SOURCE = (
    "A budgetary unit that pays a telephone expense and no other utility "
    "expense is allowed the telephone allowance. The allowance is not "
    "prorated when the expense is shared."
)
SNAPSHOT = date(2026, 7, 17)
EVIDENCE = StartDateEvidence(source_as_of=SNAPSHOT, expression_date=SNAPSHOT)


def metadata(
    source_as_of: object = "2026-07-17",
    expression_date: object = "2026-07-17",
    *,
    row: dict | None = None,
) -> dict:
    attestation: dict = {
        "requested_corpus_citation_path": CITATION,
        "row": {"citation_path": CITATION, "document_class": "manual"},
    }
    for name, value in (
        ("source_as_of", source_as_of),
        ("expression_date", expression_date),
    ):
        if value is not None:
            attestation[name] = value
            attestation["row"][name] = value
    if row is not None:
        attestation["row"].update(row)
    return {"source_attestation": attestation}


def module(*starts: object, excerpt: str | None = None, **top: object) -> dict:
    """A one-rule module per start date, in the block-16 shape."""

    rules = []
    for index, start in enumerate(starts or ("2025-10-01",)):
        rule: dict = {
            "name": f"telephone_allowance_applies_{index}",
            "kind": "derived",
            "dtype": "Boolean",
            "entity": "Household",
            "period": "Month",
            "source": CITATION,
            "versions": [{"effective_from": start, "formula": "pays_telephone"}],
        }
        if excerpt is not None:
            rule["metadata"] = {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "effective_period",
                            "source": {
                                "corpus_citation_path": CITATION,
                                "excerpt": excerpt,
                            },
                        }
                    ]
                }
            }
        rules.append(rule)
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            {
                "name": "pays_telephone",
                "dtype": "Boolean",
                "entity": "Household",
                "period": "Month",
            }
        ],
        "rules": rules,
        **top,
    }


def issues(
    payload: dict,
    *,
    evidence: StartDateEvidence = EVIDENCE,
    source: str = SOURCE,
    citation: str = CITATION,
) -> list[ValidationIssue]:
    return date_silent_start_issues(
        payload, source, corpus_citation_path=citation, evidence=evidence
    )


# --------------------------------------------------------------------------
# Evidence floor
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source_as_of", "floor"),
    [
        (date(2026, 7, 17), date(2026, 8, 1)),  # block 16
        (date(2026, 7, 1), date(2026, 7, 1)),  # the 1st covers its own month
        (date(2026, 7, 2), date(2026, 8, 1)),
        (date(2026, 7, 31), date(2026, 8, 1)),
        (date(2026, 12, 17), date(2027, 1, 1)),  # December rolls the year
        (date(2026, 12, 1), date(2026, 12, 1)),
        (date(2026, 12, 31), date(2027, 1, 1)),
        (date(2026, 1, 31), date(2026, 2, 1)),
        (date(2026, 1, 30), date(2026, 2, 1)),
        (date(2024, 2, 29), date(2024, 3, 1)),
        (date(2026, 11, 30), date(2026, 12, 1)),
    ],
)
def test_evidence_floor_is_the_first_full_month_on_or_after_the_snapshot(
    source_as_of, floor
):
    assert evidence_floor(source_as_of) == floor
    assert StartDateEvidence(source_as_of, None).evidence_floor == floor


def test_evidence_floor_needs_a_snapshot():
    assert StartDateEvidence(None, SNAPSHOT).evidence_floor is None


# --------------------------------------------------------------------------
# Block 16
# --------------------------------------------------------------------------


def test_block_16_attempt_1_copied_precedent_date_is_refused():
    found = issues(module("2025-10-01"))
    assert len(found) == 1
    issue = found[0]
    assert issue.check == CHECK_ID
    assert issue.startswith("[complete-source-unit:effective-date] ")
    assert issue.found == "2025-10-01"
    assert issue.subject.citation == CITATION
    assert issue.subject.rule == "telephone_allowance_applies_0"
    assert issue.subject.field == "versions[0].effective_from"
    # The message names the field and every permitted source of a date, so a
    # retry can fix it.
    for needle in (
        "`rules[].versions[].effective_from` is `2025-10-01`",
        "it is not the evidence floor `2026-08-01`, the corpus `source_as_of` "
        "`2026-07-17` or the corpus `expression_date`",
        "no `effective_period` proof atom of the same rule prints it",
        "A date copied from a neighbouring module is not support",
        "a date printed in the unit text; a date printed in the evidence text "
        "of a proof atom of the same rule with `kind: effective_period` (a "
        "date quoted by any other proof atom is not support)",
        "the corpus `expression_date` `2026-07-17`",
        "the corpus `source_as_of` `2026-07-17`",
        "the evidence floor `2026-08-01`",
        "not a claimed legal commencement date",
        "the `0001-01-01` scaffold",
    ):
        assert needle in issue, needle
    # The retry text names no way out of the check's scope.
    assert "import" not in issue.lower()


def test_block_16_attempt_2_evidence_floor_passes():
    assert issues(module("2026-08-01")) == []


@pytest.mark.parametrize(
    ("start", "refused"),
    [
        ("2026-07-16", True),  # one day before the snapshot
        ("2026-07-17", False),  # the snapshot day itself
        ("2026-07-18", True),  # after the snapshot, but not the floor
        ("2026-07-01", True),  # the month of the snapshot is not covered
        ("2026-07-31", True),
        ("2026-08-01", False),  # the evidence floor
        ("2026-08-02", True),
        ("2026-09-01", True),  # a later month start is not the floor
        ("2027-01-01", True),
        ("2099-01-01", True),  # an arbitrary later date is not support
        ("0001-01-02", True),  # only the exact scaffold date is the scaffold
    ],
)
def test_start_must_equal_a_supported_date(start, refused):
    # An expression_date apart from the snapshot, so it supports none of these.
    evidence = StartDateEvidence(SNAPSHOT, date(2020, 1, 1))
    assert bool(issues(module(start), evidence=evidence)) is refused


def test_floor_of_a_snapshot_on_the_first_is_that_day_only():
    evidence = StartDateEvidence(date(2026, 12, 1), None)
    assert issues(module("2026-12-01"), evidence=evidence) == []
    assert len(issues(module("2027-01-01"), evidence=evidence)) == 1
    december = StartDateEvidence(date(2026, 12, 17), None)
    assert issues(module("2027-01-01"), evidence=december) == []
    assert len(issues(module("2026-12-01"), evidence=december)) == 1


@pytest.mark.parametrize("scaffold", ["0001-01-01", date(1, 1, 1)])
def test_scaffold_start_passes(scaffold):
    assert issues(module(scaffold)) == []
    # Also without any corpus date: the scaffold claims no start.
    assert issues(module(scaffold), evidence=StartDateEvidence(None, None)) == []


def test_expression_date_passes():
    evidence = StartDateEvidence(SNAPSHOT, date(2025, 10, 1))
    assert issues(module("2025-10-01"), evidence=evidence) == []
    assert len(issues(module("2025-10-02"), evidence=evidence)) == 1
    assert len(issues(module("2025-09-30"), evidence=evidence)) == 1


@pytest.mark.parametrize(
    "excerpt",
    [
        "Effective 10/01/2025, the allowance is not prorated.",
        "Effective October 1, 2025, the allowance is not prorated.",
        "For the benefit month of 10/2025 and ongoing",
        "This policy applies from 2025-10-01.",
        "Beginning 1 Oct 2025 the allowance applies.",
        "Beginning October 2025 the allowance applies.",
    ],
)
def test_date_printed_in_a_proof_excerpt_passes(excerpt):
    assert issues(module("2025-10-01", excerpt=excerpt)) == []


@pytest.mark.parametrize(
    "excerpt",
    [
        "The allowance is not prorated.",
        "Effective 10/02/2025, the allowance is not prorated.",
        "Effective 10/01/2024, the allowance is not prorated.",
        "Effective 15 October 2025, the allowance is not prorated.",
        "Effective 11/10/2025, the allowance is not prorated.",
        "Effective 2025-10-011.",
    ],
)
def test_another_date_in_a_proof_excerpt_is_not_support(excerpt):
    assert len(issues(module("2025-10-01", excerpt=excerpt))) == 1


def test_date_printed_in_the_unit_text_takes_the_unit_out_of_the_rule():
    source = SOURCE + " This policy is effective 10/01/2025."
    assert issues(module("2025-10-01"), source=source) == []
    # Any printed date does: the unit is then not date-silent.
    assert issues(module("2025-10-01"), source=SOURCE + " Revised 03/2024.") == []


@pytest.mark.parametrize("stamp", [" SFY26.", " Rev. 10-24.", " Effective 1/26."])
def test_the_earlier_check_keeps_its_earlier_date_reader(stamp):
    # The unit-text reader of the start-basis rule reads these forms; the
    # earlier manual-only check of `validate` does not, so it checks the same
    # existing modules as before.
    from axiom_encode.harness import start_date_evidence as sde

    assert sde.text_prints_any_date(SOURCE + stamp)
    assert [
        issue.found for issue in issues(module("2025-10-01"), source=SOURCE + stamp)
    ] == ["2025-10-01"]


# --------------------------------------------------------------------------
# The narrow scope
# --------------------------------------------------------------------------


IMPORT = "us-az:policies/des/faa6/utility-allowance-current-amount#amount"


def provider(*starts: str, name: str = "amount") -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": name,
                    "kind": "parameter",
                    "versions": [
                        {"effective_from": start, "formula": "1"} for start in starts
                    ],
                },
                {
                    "name": "other",
                    "kind": "parameter",
                    "versions": [{"effective_from": "2023-01-01", "formula": "2"}],
                },
            ],
        }
    )


def import_issues(start: str, contents, imports=(IMPORT,)) -> list[ValidationIssue]:
    return date_silent_start_issues(
        module(start, imports=list(imports)),
        SOURCE,
        corpus_citation_path=CITATION,
        evidence=EVIDENCE,
        imported_symbol_contents=contents,
    )


def test_start_of_an_imported_export_is_not_examined():
    contents = [("amount", provider("2024-10-01", "2025-10-01"))]
    assert import_issues("2025-10-01", contents) == []
    assert import_issues("2024-10-01", contents) == []
    assert import_issues("2026-08-01", contents) == []


def test_an_import_does_not_take_other_dates_out_of_the_check():
    contents = [("amount", provider("2024-10-01"))]
    # Not a start of the imported export: not of the module, and not of
    # another rule of the provider.
    assert len(import_issues("2025-10-01", contents)) == 1
    assert len(import_issues("2023-01-01", contents)) == 1
    found = import_issues("2025-10-01", contents)[0]
    assert "import" not in found.lower()


GHOST_IMPORT = (
    "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-13#pays_telephone"
)
FILE_IMPORT = "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-13"


@pytest.mark.parametrize(
    ("contents", "imports"),
    [
        ([], (IMPORT,)),  # provider not supplied
        ([("another", provider("2025-10-01"))], (IMPORT,)),
        ([("amount", "rules: [")], (IMPORT,)),  # unreadable provider
        ([("amount", "- not a mapping")], (IMPORT,)),
        # A "ghost" symbol: the provider is supplied but has no such rule.
        ([("pays_telephone", provider("2025-10-01"))], (GHOST_IMPORT,)),
        ([("amount", provider("2025-10-01", name="renamed"))], (IMPORT,)),
        # Several rules of the imported name in one provider.
        ([("other", provider("2025-10-01", name="other"))], (IMPORT + "x#other",)),
        ([], (FILE_IMPORT,)),  # file-level import, no `#symbol`
        ([("amount", provider("2025-10-01"))], (FILE_IMPORT,)),
        ([("amount", provider("2025-10-01"))], ("no-symbol", 7, None, ["x#amount"])),
        ([("", provider("2025-10-01", name=""))], ("#",)),
    ],
)
def test_unverifiable_import_adds_nothing_and_the_module_is_examined(contents, imports):
    # Refused at the copied date, passes at the floor: the module is examined
    # exactly as a module without imports.
    assert len(import_issues("2025-10-01", contents, imports)) == 1
    assert import_issues("2026-08-01", contents, imports) == []
    payload = module("2025-10-01", imports=list(imports))
    assert sde.imported_export_starts(payload, contents) == frozenset()


@pytest.mark.parametrize("imports", ["x#amount", {"a": IMPORT}, 7, True])
def test_imports_that_are_not_a_list_add_nothing(imports):
    contents = [("amount", provider("2025-10-01"))]
    found = date_silent_start_issues(
        module("2025-10-01", imports=imports),
        SOURCE,
        corpus_citation_path=CITATION,
        evidence=EVIDENCE,
        imported_symbol_contents=contents,
    )
    assert len(found) == 1


def test_verifiable_import_beside_unverifiable_ones_still_adds_its_starts():
    contents = [("amount", provider("2024-10-01"))]
    mixed = (FILE_IMPORT, GHOST_IMPORT, 7, IMPORT)
    assert import_issues("2024-10-01", contents, mixed) == []
    assert len(import_issues("2025-10-01", contents, mixed)) == 1
    # Two supplied providers of one symbol name: the readable one counts.
    two = [("amount", "rules: ["), ("amount", provider("2025-10-01"))]
    assert import_issues("2025-10-01", two) == []


def test_self_import_does_not_support_the_modules_own_start():
    # The module names itself as the provider of its own rule.
    payload = module("2025-10-01")
    own = payload["rules"][0]["name"]
    payload["imports"] = [f"us-az:policies/des/faa5/x/block-16#{own}"]
    contents = [(own, yaml.safe_dump(payload))]
    assert sde.imported_export_starts(payload, contents) == frozenset()
    found = date_silent_start_issues(
        payload,
        SOURCE,
        corpus_citation_path=CITATION,
        evidence=EVIDENCE,
        imported_symbol_contents=contents,
    )
    assert len(found) == 1
    # Also when another file is supplied as the provider of that own name.
    other = [(own, provider("2025-10-01", name=own))]
    assert sde.imported_export_starts(payload, other) == frozenset()


def test_circular_pair_does_not_support_either_start():
    # This module imports `amount` from a provider that imports this module's
    # own rule back.
    payload = module("2025-10-01", imports=[IMPORT])
    own = payload["rules"][0]["name"]
    back = yaml.safe_load(provider("2025-10-01"))
    back["imports"] = [f"us-az:policies/des/faa5/x/block-16#{own}"]
    contents = [("amount", yaml.safe_dump(back))]
    assert sde.imported_export_starts(payload, contents) == frozenset()
    assert len(import_issues("2025-10-01", contents)) == 1
    # A provider that imports something else still counts.
    back["imports"] = ["us:statutes/7/2014#unrelated", "file-level", 7]
    contents = [("amount", yaml.safe_dump(back))]
    assert import_issues("2025-10-01", contents) == []
    back["imports"] = "x#" + own  # not a list: no import
    assert import_issues("2025-10-01", [("amount", yaml.safe_dump(back))]) == []


def test_import_item_symbol_is_the_text_after_the_last_hash():
    contents = [("amount", provider("2025-10-01"))]
    for item in (
        "us-az:policies/a#b#amount",
        IMPORT + " ",
        IMPORT.replace("#amount", "# amount"),
    ):
        assert import_issues("2025-10-01", contents, (item,)) == [], item
    # `amount#b` names `b`, not `amount`.
    assert len(import_issues("2025-10-01", contents, ("x#amount#b",))) == 1
    # A mapping is not an import list, also with a `#` key or value.
    for imports in ({"x#amount": 1}, {"a": "x#amount"}, {IMPORT: IMPORT}):
        payload = module("2025-10-01", imports=imports)
        assert sde.imported_export_starts(payload, contents) == frozenset()


def test_import_shapes():
    assert sde.imported_export_starts(module("2025-10-01"), ()) == frozenset()
    assert sde.imported_export_starts(module(imports=[]), ()) == frozenset()
    assert sde.imported_export_starts(
        module(imports=[IMPORT]), [("amount", provider("2024-10-01", "bad-date"))]
    ) == frozenset({date(2024, 10, 1)})
    # An `import` proof atom alone is no import.
    with_import_atom = module("2025-10-01")
    with_import_atom["rules"][0]["metadata"] = {
        "proof": {"atoms": [{"kind": "import", "import": IMPORT}]}
    }
    assert len(issues(with_import_atom)) == 1


def test_only_proof_atom_excerpts_count():
    for metadata_block in (
        {"note": {"excerpt": "Effective 10/01/2025"}},
        {"proof": {"excerpt": "Effective 10/01/2025"}},
        {"proof": {"atoms": [{"excerpt": "Effective 10/01/2025"}]}},
        {"proof": {"atoms": [{"source": "Effective 10/01/2025"}]}},
        {"proof": {"atoms": [{"source": {"note": "Effective 10/01/2025"}}]}},
    ):
        payload = module("2025-10-01")
        payload["rules"][0]["metadata"] = metadata_block
        assert len(issues(payload)) == 1, metadata_block
    payload = module("2025-10-01")
    payload["excerpt"] = "Effective 10/01/2025"
    payload["rules"][0]["summary"] = {"excerpt": "Effective 10/01/2025"}
    assert len(issues(payload)) == 1
    [rule] = module("2025-10-01", excerpt="Effective 10/01/2025")["rules"]
    assert sde.start_date_proof_texts(rule) == ("Effective 10/01/2025",)


@pytest.mark.parametrize(
    "citation",
    [
        "us/statute/7/2014/e",
        "us/regulation/7/273/9",
        "us-md/guidance/dhs/fia/snap-manual-214/page-5",
        "ca/policy/cra/t1-2025/provincial-territorial-foreign-tax-credit",
        "manual",
        "",
    ],
)
def test_only_manual_documents_are_in_scope(citation):
    assert issues(module("2025-10-01"), citation=citation) == []


@pytest.mark.parametrize(
    "citation",
    [CITATION, "us-wv/manual/bfa/income-maintenance-manual/page-3", "uk/manual/x/1"],
)
def test_manual_documents_of_any_jurisdiction_are_in_scope(citation):
    assert len(issues(module("2025-10-01"), citation=citation)) == 1


def test_amendment_context_is_out_of_scope():
    evidence = dataclasses.replace(EVIDENCE, amendment_context=True)
    assert issues(module("2025-10-01"), evidence=evidence) == []


def test_one_issue_per_refused_date_with_distinct_fingerprints():
    found = issues(module("2025-10-01", "2023-01-01", "2025-10-01", "2026-08-01"))
    assert [issue.found for issue in found] == ["2023-01-01", "2025-10-01"]
    assert "in 2 version(s)" in found[1]
    assert (
        "`telephone_allowance_applies_0`, `telephone_allowance_applies_2`" in (found[1])
    )
    assert found[0].fingerprint != found[1].fingerprint
    assert found[1].fingerprint == issues(module("2025-10-01"))[0].fingerprint


@pytest.mark.parametrize(
    "start",
    [
        "2025-10-1",  # the engine compiles a start without zero padding
        "2025-10-01 ",
        datetime(2025, 10, 1),
        datetime(2025, 10, 1, 12, 30),
        date(2025, 10, 1),
    ],
)
def test_lenient_start_forms_are_read_as_their_calendar_day(start):
    found = issues(module(start))
    assert len(found) == 1
    assert found[0].found == "2025-10-01"
    assert found[0].fingerprint == issues(module("2025-10-01"))[0].fingerprint


@pytest.mark.parametrize(
    "start", ["2026-8-1", "2026-08-1", datetime(2026, 8, 1), "0001-1-1", "2026-7-17"]
)
def test_lenient_forms_of_a_supported_start_pass(start):
    assert issues(module(start)) == []


@pytest.mark.parametrize(
    ("start", "found"),
    [
        ("October 2025", "October 2025"),
        ("2025-10-01T00:00:00", "2025-10-01T00:00:00"),
        ("2025-13-01", "2025-13-01"),
        ("20251001", "20251001"),
        (20251001, "20251001"),
        ("", ""),
        (True, "True"),
    ],
)
def test_unreadable_start_in_scope_is_refused_not_skipped(start, found):
    result = issues(module(start))
    assert len(result) == 1
    assert f"`rules[].versions[].effective_from` is `{found}`" in result[0]
    # Out of scope it stays with the other validators.
    assert issues(module(start), citation="us/statute/7/2014/e") == []


def test_version_without_a_start_is_left_to_other_checks():
    assert issues(module(None)) == []
    payload = module("2026-08-01")
    del payload["rules"][0]["versions"][0]["effective_from"]
    assert issues(payload) == []


# --------------------------------------------------------------------------
# Missing or unreadable corpus metadata never counts as support
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source_metadata", "problem"),
    [
        (None, "source_attestation is missing"),
        ({}, "source_attestation is missing"),
        ({"source_attestation": "x"}, "source_attestation is missing"),
        (metadata(source_as_of=None), "source_attestation.source_as_of is missing"),
        (
            metadata(source_as_of="2026-07-17T00:00:00Z"),
            "source_attestation.source_as_of is not a YYYY-MM-DD date",
        ),
        (
            metadata(source_as_of="2026-02-30"),
            "source_attestation.source_as_of is not a YYYY-MM-DD date",
        ),
        (
            metadata(source_as_of=20260717),
            "source_attestation.source_as_of is not a YYYY-MM-DD date",
        ),
        # date.fromisoformat reads the basic format on Python 3.11+; only the
        # strict pattern keeps it out.
        (
            metadata(source_as_of="20260717"),
            "source_attestation.source_as_of is not a YYYY-MM-DD date",
        ),
        (
            metadata(row={"source_as_of": "2026-07-18"}),
            "source_attestation.source_as_of and "
            "source_attestation.row.source_as_of differ",
        ),
    ],
)
def test_missing_or_unreadable_snapshot_refuses_an_unsupported_start(
    source_metadata, problem
):
    evidence = start_date_evidence_from_metadata(source_metadata)
    assert evidence.source_as_of is None
    assert problem in evidence.problems
    # Even a start after the real snapshot: without a readable snapshot it
    # cannot be shown to be on or after it.
    for start in ("2025-10-01", "2026-08-01"):
        found = issues(module(start), evidence=evidence)
        assert len(found) == 1, start
        assert "the corpus `source_as_of` is unavailable" in found[0]
        assert problem in found[0]
        assert "the evidence floor `" not in found[0]
        assert "no evidence floor to equal" in found[0]
    assert issues(module("0001-01-01"), evidence=evidence) == []
    assert (
        issues(module("2025-10-01", excerpt="Effective 10/01/2025."), evidence=evidence)
        == []
    )


def test_unreadable_expression_date_supports_nothing():
    evidence = start_date_evidence_from_metadata(
        metadata(expression_date="October 1, 2025")
    )
    assert evidence.source_as_of == SNAPSHOT
    assert evidence.expression_date is None
    assert evidence.problems == (
        "source_attestation.expression_date is not a YYYY-MM-DD date",
    )
    assert len(issues(module("2025-10-01"), evidence=evidence)) == 1
    assert issues(module("2026-08-01"), evidence=evidence) == []


def test_readable_metadata_has_no_problem_and_reads_both_copies():
    evidence = start_date_evidence_from_metadata(
        metadata(expression_date="2025-10-01"), amendment_context=True
    )
    assert evidence == StartDateEvidence(SNAPSHOT, date(2025, 10, 1), (), True)
    only_row = {"source_attestation": {"row": {"source_as_of": "2026-07-17"}}}
    assert start_date_evidence_from_metadata(only_row).source_as_of == SNAPSHOT


# --------------------------------------------------------------------------
# Dates in text
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Effective 2025-10-01.",
        "Revised 10/01/2025.",
        "Revised 10-01-25.",
        "For the benefit month of 03/2026 and ongoing",
        "Effective October 1, 2025.",
        "each year on October 1",
        "Rev. 11 Aug 25",
        "as of 1st July 2026",
        "in September 2025",
        "Sept. 2025 update",
        "due May 15 of each year",
        "May 2026 change notice",
        "FY26 standards",
        "FY 2026 standards",
        "the fiscal year 2026 table",
        "enacted in 1996.",
    ],
)
def test_text_that_prints_a_date_is_not_date_silent(text):
    assert text_prints_any_date(text)


@pytest.mark.parametrize(
    "text",
    [
        SOURCE,
        "Any 2 may be excluded and the unit may 1) apply or 2) withdraw.",
        "The unit may receive $2000 or $2,000 or 2000.50 dollars.",
        "The limit is 200% of the FPL; 130 percent applies to 3 or more people.",
        "See form FAA-1249A and section 12000, item 20145.",
        "Count 1/2 of the amount for 30 days, or 12 months.",
        "A march of 10 steps; the second of the month.",
    ],
)
def test_text_without_a_date_is_date_silent(text):
    assert not text_prints_any_date(text)


@pytest.mark.parametrize(
    ("text", "value", "printed"),
    [
        ("Effective 3/1/2026.", date(2026, 3, 1), True),
        ("Effective 03/01/26.", date(2026, 3, 1), True),
        ("Effective 13/1/2026.", date(2026, 3, 1), False),
        ("Effective 3/11/2026.", date(2026, 3, 1), False),
        ("Effective 3/1/2025.", date(2026, 3, 1), False),
        ("Effective March 1st, 2026.", date(2026, 3, 1), True),
        ("Effective Mar. 1, 2026.", date(2026, 3, 1), True),
        ("Effective March 11, 2026.", date(2026, 3, 1), False),
        ("benefit month of 03/2026", date(2026, 3, 1), True),
        ("benefit month of 03/2026", date(2026, 3, 2), False),
        ("revised 10/03/2026", date(2026, 3, 1), False),
        # A month-level date needs a text in front that dates a start.
        ("in March 2026", date(2026, 3, 1), False),
        ("effective in March 2026", date(2026, 3, 1), True),
        ("on 15 March 2026", date(2026, 3, 1), False),
        ("on 15 March 2026", date(2026, 3, 15), True),
        ("Rev. 11 Aug 25", date(2025, 8, 11), True),
        ("Rev. 11 Aug 25", date(2025, 8, 1), False),
        ("Sept. 1, 2025", date(2025, 9, 1), True),
        # A month name is read with its capital: "may" is the verb.
        ("may 1, 2026", date(2026, 5, 1), False),
        ("May 1, 2026", date(2026, 5, 1), True),
        ("MARCH 1, 2026", date(2026, 3, 1), True),
        ("2026-03-01", date(2026, 3, 1), True),
        ("12026-03-01", date(2026, 3, 1), False),
        ("2026-03-015", date(2026, 3, 1), False),
    ],
)
def test_text_prints_exactly_the_date(text, value, printed):
    assert text_prints_date(text, value) is printed


# --------------------------------------------------------------------------
# Registration and wiring
# --------------------------------------------------------------------------


def test_check_is_declared_and_registered():
    registered = checks.load_checks()[CHECK_ID]
    assert registered is CHECK_START_UNSUPPORTED
    assert registered.category == "complete-source-unit:effective-date"
    assert registered.gate == "ci" and registered.cause == "encoder_output"
    assert "axiom_encode.harness.start_date_evidence" in checks.CHECK_MODULES
    found = issues(module("2025-10-01"))
    feedback = "\n".join(checks.issue_fix_feedback(found))
    assert f"[{CHECK_ID}]" in feedback
    assert "Do not copy the start date of a neighbouring module" in feedback
    # The floor is a calendar convention; neither the fix nor the message may
    # describe it as corpus coverage.
    convention = "a proposed calendar convention, not a claimed legal commencement"
    assert convention in feedback and convention in str(found[0])
    assert "evidence-coverage" not in feedback + str(found[0])
    assert "corpus holds" not in feedback + str(found[0])
    assert "import" not in feedback.lower()
    assert "found 2025-10-01" in feedback


def _analyze(payload: dict, evidence: StartDateEvidence | None):
    return sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False),
        SOURCE,
        corpus_citation_path=CITATION,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        start_date_evidence=evidence,
    )


START_CHECK_IDS = {
    CHECK_ID,
    "complete-source-unit:effective-date/start-without-basis",
    "complete-source-unit:effective-date/snapshot-start-with-stated-date",
}


def _start_issues(found) -> list[str]:
    return [
        str(issue)
        for issue in found
        if getattr(issue, "check", None) in START_CHECK_IDS
    ]


def test_analyzer_runs_the_check_only_with_start_date_evidence():
    attempt_1 = module("2025-10-01")
    without = _analyze(attempt_1, None)
    with_evidence = _analyze(attempt_1, EVIDENCE)
    assert _start_issues(without.issues) == []
    assert len(_start_issues(with_evidence.issues)) == 1
    # The check adds its issue and changes nothing else.
    assert with_evidence.issues[:-1] == without.issues
    assert dataclasses.replace(with_evidence, issues=without.issues) == without
    attempt_2 = _analyze(module("2026-08-01"), EVIDENCE)
    assert attempt_2 == _analyze(module("2026-08-01"), None)


def _pipeline(**kwargs) -> vp.ValidatorPipeline:
    return vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-az"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=None,
        **kwargs,
    )


def _pipeline_start_issues(pipeline: vp.ValidatorPipeline, payload: dict) -> list[str]:
    return _start_issues(
        pipeline._complete_source_unit_issues(
            yaml.safe_dump(payload, sort_keys=False),
            validation_source_texts={CITATION: SOURCE},
            test_cases=[],
        )
    )


def _candidate_pipeline(tmp_path: Path, **row) -> vp.ValidatorPipeline:
    """The pipeline of a new candidate: the bound release and its attestation."""
    from axiom_encode.corpus_resolver import resolve_local_corpus_source
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(
        tmp_path,
        [
            {
                "citation_path": CITATION,
                "body": SOURCE,
                "source_as_of": "2026-07-17",
                "expression_date": "2026-07-17",
                **row,
            }
        ],
    )
    attestation = resolve_local_corpus_source(CITATION, release).to_attestation()
    return vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-az"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=release,
        require_complete_source_unit=True,
        source_metadata={"source_attestation": attestation},
    )


def test_pipeline_refuses_attempt_1_and_passes_attempt_2(tmp_path):
    pipeline = _candidate_pipeline(tmp_path)
    evidence = pipeline._complete_source_start_date_evidence(CITATION)
    assert evidence.basis_rule
    assert evidence.stated_metadata == sde.MetadataStartDates()
    assert len(_pipeline_start_issues(pipeline, module("2025-10-01"))) == 1
    assert _pipeline_start_issues(pipeline, module("2026-08-01")) == []
    # A new candidate never rests on the scaffold.
    assert len(_pipeline_start_issues(pipeline, module("0001-01-01"))) == 1


def test_pipeline_reads_a_stated_metadata_date_and_bars_the_floor(tmp_path):
    pipeline = _candidate_pipeline(
        tmp_path, metadata={"effective_date_printed": "2024-12-16"}
    )
    evidence = pipeline._complete_source_start_date_evidence(CITATION)
    assert evidence.stated_metadata.dates == (
        ("effective_date_printed", date(2024, 12, 16)),
    )
    assert _pipeline_start_issues(pipeline, module("2024-12-16")) == []
    found = _pipeline_start_issues(pipeline, module("2026-08-01"))
    assert len(found) == 1
    assert "the unit's corpus row metadata states a date" in found[0]


def test_pipeline_without_a_release_reads_no_metadata_and_bars_the_floor():
    pipeline = _pipeline(require_complete_source_unit=True, source_metadata=metadata())
    evidence = pipeline._complete_source_start_date_evidence(CITATION)
    assert evidence.basis_rule and evidence.stated_metadata is None
    found = _pipeline_start_issues(pipeline, module("2026-08-01"))
    assert len(found) == 1
    assert "the unit's corpus row metadata was not read" in found[0]


def test_pipeline_with_metadata_that_has_no_attestation_refuses():
    pipeline = _pipeline(require_complete_source_unit=True, source_metadata={})
    found = _pipeline_start_issues(pipeline, module("2025-10-01"))
    assert len(found) == 1
    assert "source_attestation is missing" in found[0]
    # Without a readable snapshot even the real floor has no support.
    assert len(_pipeline_start_issues(pipeline, module("2026-08-01"))) == 1
    assert len(_pipeline_start_issues(pipeline, module("0001-01-01"))) == 1


def test_pipeline_without_any_corpus_date_channel_does_not_run_the_check():
    # No metadata object and no bound corpus release: the caller gave nothing
    # to read dates from, as distinct from metadata without readable dates.
    pipeline = _pipeline(require_complete_source_unit=True)
    assert pipeline._complete_source_start_date_evidence(CITATION) is None
    assert _pipeline_start_issues(pipeline, module("2025-10-01")) == []


def _validate_pipeline(tmp_path: Path, **row) -> vp.ValidatorPipeline:
    """The pipeline `validate --require-complete-source-unit` builds.

    `cmd_validate` passes the bound corpus release and no `source_metadata`.
    """
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(
        tmp_path,
        [
            {
                "citation_path": CITATION,
                "body": SOURCE,
                "source_as_of": "2026-07-17",
                "expression_date": "2026-07-17",
                **row,
            }
        ],
    )
    return vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-az"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=release,
        require_complete_source_unit=True,
    )


def test_validate_reads_the_row_dates_from_the_bound_corpus_release(tmp_path):
    pipeline = _validate_pipeline(tmp_path)
    assert pipeline.source_metadata is None
    assert pipeline._complete_source_start_date_evidence(CITATION) == EVIDENCE
    assert _pipeline_start_issues(pipeline, module("2026-08-01")) == []
    found = _pipeline_start_issues(pipeline, module("2025-10-01"))
    assert len(found) == 1
    assert "the evidence floor `2026-08-01`" in found[0]
    assert "is unavailable" not in found[0]


def test_validate_with_an_unreadable_row_date_refuses(tmp_path):
    pipeline = _validate_pipeline(tmp_path, source_as_of="17 July 2026")
    found = _pipeline_start_issues(pipeline, module("2026-08-01"))
    assert len(found) == 1
    assert "source_attestation.source_as_of is not a YYYY-MM-DD date" in found[0]
    assert _pipeline_start_issues(pipeline, module("2026-07-17")) == []  # expression


def test_validate_with_a_citation_the_release_does_not_resolve_refuses(tmp_path):
    pipeline = _validate_pipeline(tmp_path)
    other = CITATION.replace("block-16", "block-99")
    evidence = pipeline._complete_source_start_date_evidence(other)
    assert evidence == StartDateEvidence(
        None, None, ("the bound corpus release does not resolve the citation",)
    )


def test_pipeline_runs_no_start_date_check_outside_complete_source_mode():
    # Existing modules: `validate` without --require-complete-source-unit.
    pipeline = _pipeline(source_metadata=metadata())
    assert (
        pipeline._complete_source_unit_issues(
            yaml.safe_dump(module("2025-10-01")),
            validation_source_texts={CITATION: SOURCE},
            test_cases=[],
        )
        == []
    )


def test_pipeline_passes_amendment_context(monkeypatch):
    from types import SimpleNamespace

    seen = []

    def capture(content, source, **kwargs):
        seen.append(kwargs["start_date_evidence"])
        return SimpleNamespace(issues=())

    monkeypatch.setattr(vp, "analyze_complete_source_unit", capture)
    content = yaml.safe_dump(module("2025-10-01"))
    for kwargs in (
        {},
        {"amendment_source_texts": {"us/statute/1/1": "Amended."}},
        # Bound amendment documents alone, without their texts, are context.
        {"amendment_documents": (SimpleNamespace(citation_path="us/statute/1/1"),)},
    ):
        _pipeline(
            require_complete_source_unit=True, source_metadata=metadata(), **kwargs
        )._complete_source_unit_issues(
            content, validation_source_texts={CITATION: SOURCE}, test_cases=[]
        )
    candidate = dataclasses.replace(
        EVIDENCE, basis_rule=True, unit_citation_paths=(CITATION,)
    )
    in_context = dataclasses.replace(candidate, amendment_context=True)
    assert seen == [candidate, in_context, in_context]


def test_replay_passes_the_fixture_snapshot_dates():
    from scripts.replay_us_failure_bundles import (
        DEFAULT_FIXTURE_ROOT,
        load_fixture,
        replay_case,
    )

    # West Virginia manual page: date-silent, no imports, source_as_of
    # 2026-07-21, expression_date 2026-07-01, candidate starts on 2026-07-01.
    case = load_fixture(DEFAULT_FIXTURE_ROOT / "36596173514")
    assert _start_issues(replay_case(case)["issues"]) == []
    copied = dataclasses.replace(
        case, candidate=case.candidate.replace("'2026-07-01'", "'2025-10-01'")
    )
    assert copied.candidate != case.candidate
    found = _start_issues(replay_case(copied)["issues"])
    assert len(found) == 1
    assert "the evidence floor `2026-08-01`" in found[0]
    assert "the corpus `expression_date` `2026-07-01`" in found[0]


def test_replay_block_9_start_rests_on_imported_starts():
    from scripts.replay_us_failure_bundles import (
        DEFAULT_FIXTURE_ROOT,
        load_fixture,
        replay_case,
    )

    # Arizona FAA5 block 9 (run 37150620832): date-silent, `source_as_of` and
    # `expression_date` 2026-07-17. Eight rules start on 2025-10-01, a date that
    # only the imported utility-allowance exports declare. The start passes
    # with the fixture's providers and is refused without them, so the result
    # depends on #2212's open decision on imported starts. Aggregate replay
    # totals do not show that dependence.
    case = load_fixture(DEFAULT_FIXTURE_ROOT / "37150620832")
    with_imports = replay_case(case, use_context=True)
    without_imports = replay_case(case, use_context=False)
    assert with_imports["error"] is None and without_imports["error"] is None
    assert with_imports["imports_unresolved"] == []
    assert _start_issues(with_imports["issues"]) == []
    found = _start_issues(without_imports["issues"])
    assert len(found) == 1
    assert "is `2025-10-01` in 8 version(s)" in found[0]
    assert "the evidence floor `2026-08-01`" in found[0]


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------


def test_scaffold_fallback_names_no_precedent_date():
    text = render_date_silent_scaffold_guidance()
    assert "precedent" not in text
    assert (
        "is silent on effective dates, and no supplied corpus metadata or "
        "amendment/commencement context supplies a date, you may use "
        "`effective_from: '0001-01-01'`"
    ) in text


def test_citation_document_class_is_the_second_path_segment():
    assert sde.SCAFFOLD_START == date(1, 1, 1)
    assert sde.citation_document_class(CITATION) == "manual"
    assert sde.citation_document_class("us-az/manual") is None
    assert sde.citation_document_class(None) is None
    assert sde.is_manual_citation(CITATION)
    assert not sde.is_manual_citation("us/statute/7/2014/a")
    assert not sde.is_manual_citation("26 USC 24(a)")
    assert not sde.is_manual_citation(None)


STATUTE = "us/statute/7/2014/a"
START_RULE = "Start date (`effective_from`) of every rule"
MAIN_PRECEDENT_LINE = "Prefer the earliest scaffold date"
MANUAL_PRECEDENT_LINE = (
    "A date copied from a precedent or a sibling module is not evidence of "
    "this source unit's own start date"
)


def _attestation(citation: str, source_as_of: str, expression_date: str) -> dict:
    return {
        "source_attestation": {
            "requested_corpus_citation_path": citation,
            "source_as_of": source_as_of,
            "expression_date": expression_date,
            "row": {"source_as_of": source_as_of, "expression_date": expression_date},
        }
    }


def _eval_prompt(
    tmp_path: Path,
    citation: str,
    source_metadata: dict | None,
    *,
    precedent: bool = False,
    amendment: bool = False,
    policyengine_rule_hint: str | None = None,
    provision_metadata: dict | None = None,
    source_text: str = SOURCE,
) -> str:
    from axiom_encode.harness import evals
    from axiom_encode.repo_routing import monorepo_checkout_name

    jurisdiction = citation.split("/")[0]
    content_root = tmp_path / monorepo_checkout_name(jurisdiction) / jurisdiction
    content_root.mkdir(parents=True)
    workspace = evals.prepare_eval_workspace(
        citation=citation,
        runner=evals.parse_runner_spec("codex:gpt-5.4"),
        output_root=tmp_path / "out",
        source_text=source_text,
        axiom_rules_path=content_root,
        mode="cold",
        source_metadata_payload=source_metadata,
        # A corpus unit always has its (curated) row metadata, maybe empty.
        provision_metadata=(
            provision_metadata
            if provision_metadata is not None
            else ({} if source_metadata is not None else None)
        ),
        extra_context_paths=[],
    )
    context_files = []
    if precedent:
        copied = workspace.root / "precedent.yaml"
        copied.write_text("versions:\n  - effective_from: '2025-10-01'\n")
        context_files.append(
            evals.EvalContextFile(
                source_path=str(copied),
                workspace_path=copied.name,
                import_path=f"{jurisdiction}:policies/precedent",
                kind="implementation_precedent",
            )
        )
    if amendment:
        workspace = dataclasses.replace(
            workspace,
            amendment_documents=(
                evals.CorpusAmendmentDocument(
                    citation_path=f"{jurisdiction}/statute/amending-act",
                    title="Amending act",
                    expression_date="2026-03-01",
                    metadata={},
                    body="The allowance is amended.",
                ),
            ),
        )
    return evals._build_eval_prompt(
        citation,
        "cold",
        workspace,
        context_files,
        target_file_name="target.yaml",
        include_tests=True,
        runner_backend="codex",
        policyengine_rule_hint=policyengine_rule_hint,
    )


ORACLE_PERIODS = "period like `2022-01` or `2024-01`"
ORACLE_PERIOD_START_NOTE = (
    "When the start-date rule for this unit applies, it comes first: "
    "keep every such period on or after the start date you choose"
)


def test_eval_prompt_with_an_oracle_hint_puts_periods_after_the_start(tmp_path):
    # The oracle guidance offers 2022-01 and 2024-01 as example periods; the
    # block 16 floor is 2026-08-01. The start-date rule decides, in every
    # document class.
    metadata = _attestation(CITATION, "2026-07-17", "2026-07-17")
    manual = _eval_prompt(
        tmp_path / "manual",
        CITATION,
        metadata,
        policyengine_rule_hint="snap_telephone_utility_allowance",
    )
    assert ORACLE_PERIODS in manual
    assert ORACLE_PERIOD_START_NOTE in manual
    assert "Put every companion test period on or after the start date" in manual
    statute = _eval_prompt(
        tmp_path / "statute",
        STATUTE,
        _attestation(STATUTE, "2026-06-26", "2026-06-26"),
        policyengine_rule_hint="snap_gross_income",
    )
    assert ORACLE_PERIODS in statute
    assert ORACLE_PERIOD_START_NOTE in statute
    amended = _eval_prompt(
        tmp_path / "amended",
        CITATION,
        metadata,
        amendment=True,
        policyengine_rule_hint="snap_telephone_utility_allowance",
    )
    assert ORACLE_PERIODS in amended
    assert ORACLE_PERIOD_START_NOTE not in amended


def test_eval_prompt_for_a_manual_names_the_block_16_floor(tmp_path):
    prompt = _eval_prompt(
        tmp_path, CITATION, _attestation(CITATION, "2026-07-17", "2026-07-17")
    )
    assert START_RULE in prompt
    assert (
        "A start must be printed, headed, metadata-stated, or the snapshot "
        "floor when nothing else states a date."
    ) in prompt
    assert "`snapshot`: the evidence floor `2026-08-01`" in prompt
    assert "`source_as_of` `2026-07-17`" in prompt
    assert "Without a printed or heading date, use `2026-08-01`." in prompt
    assert "not a claimed legal commencement date" in prompt
    assert "Never write the `0001-01-01` scaffold." in prompt
    assert "harness-only fallback" not in prompt
    assert "`metadata`:" not in prompt
    assert "a printed date is a start only behind" not in prompt


def test_eval_prompt_prefers_a_stated_metadata_date_over_the_floor(tmp_path):
    # SSA POMS: the page header states 2024-12-16, the corpus expression date.
    prompt = _eval_prompt(
        tmp_path,
        CITATION,
        _attestation(CITATION, "2026-09-10", "2024-12-16"),
        provision_metadata={"effective_date_printed": "2024-12-16"},
    )
    assert (
        "`metadata`: a date the corpus metadata states for this unit: "
        "`2024-12-16` (`effective_date_printed`, `expression_date`)"
    ) in prompt
    assert "`snapshot`: the evidence floor" not in prompt
    assert "the unit's corpus row metadata states a date" in prompt
    assert "Without a printed or heading date, use `2024-12-16`." in prompt


def test_eval_prompt_for_an_expression_date_apart_from_the_snapshot(tmp_path):
    prompt = _eval_prompt(
        tmp_path, CITATION, _attestation(CITATION, "2025-08-14", "2025-10-01")
    )
    # No field says what that date is, so the prompt offers no start on it.
    assert "`2025-10-01` (`expression_date`)" not in prompt
    assert "the corpus `expression_date` differs from `source_as_of`" in prompt
    assert "Without a printed or heading date, use" not in prompt
    assert "stop with an explicit unresolved-context blocker" in prompt
    assert "`snapshot`: the evidence floor" not in prompt


def test_eval_prompt_for_a_dated_body_offers_no_snapshot_and_no_fallback(tmp_path):
    prompt = _eval_prompt(
        tmp_path,
        STATUTE,
        _attestation(STATUTE, "2026-06-26", "2026-06-26"),
        source_text="Income received before January 1, 1979 is excluded.",
    )
    assert START_RULE in prompt
    assert "because the unit text prints a date" in prompt
    assert "a printed date is a start only behind" in prompt
    assert "`snapshot`: the evidence floor" not in prompt
    assert "stop with an explicit unresolved-context blocker" in prompt
    assert "Without a printed or heading date, use" not in prompt


def test_eval_prompt_for_a_manual_with_a_precedent_does_not_offer_its_date(tmp_path):
    prompt = _eval_prompt(
        tmp_path,
        CITATION,
        _attestation(CITATION, "2026-07-17", "2026-07-17"),
        precedent=True,
    )
    assert "`2025-10-01`" in prompt  # the copied date is still listed
    assert MANUAL_PRECEDENT_LINE in prompt
    assert "Follow the start-date rule for this unit." in prompt
    assert MAIN_PRECEDENT_LINE not in prompt
    assert START_RULE in prompt
    assert "harness-only fallback" not in prompt
    assert "no copied precedent file provides a scaffold date" not in prompt


def test_eval_prompt_without_an_attestation_keeps_the_scaffold_fallback(tmp_path):
    # Outside the corpus there is no check and no basis; no precedent date is
    # offered either.
    prompt = _eval_prompt(tmp_path, CITATION, None, precedent=True)
    assert START_RULE not in prompt
    assert "harness-only fallback" in prompt
    assert MAIN_PRECEDENT_LINE not in prompt
    assert MANUAL_PRECEDENT_LINE in prompt
    assert "Follow the start-date rule for this unit." not in prompt


@pytest.mark.parametrize("precedent", [False, True])
def test_eval_prompt_for_a_statute_has_the_start_basis_rule(tmp_path, precedent):
    # us/statute/7/2014/a: date-silent, snapshot 2026-06-26 (#2212: every
    # document class).
    prompt = _eval_prompt(
        tmp_path,
        STATUTE,
        _attestation(STATUTE, "2026-06-26", "2026-06-26"),
        precedent=precedent,
    )
    assert START_RULE in prompt
    assert "`snapshot`: the evidence floor `2026-07-01`" in prompt
    assert (MANUAL_PRECEDENT_LINE in prompt) is precedent
    assert MAIN_PRECEDENT_LINE not in prompt
    assert "harness-only fallback" not in prompt
    assert "no copied precedent file provides a scaffold date" not in prompt


def test_eval_prompt_with_amendment_documents_has_no_start_date_block(tmp_path):
    metadata = _attestation(CITATION, "2026-07-17", "2026-07-17")
    with_amendment = _eval_prompt(
        tmp_path / "a", CITATION, metadata, amendment=True, precedent=True
    )
    assert START_RULE not in with_amendment
    assert "evidence floor" not in with_amendment
    assert "harness-only fallback" not in with_amendment
    assert MAIN_PRECEDENT_LINE not in with_amendment
    assert MANUAL_PRECEDENT_LINE in with_amendment
    assert "Never write the `0001-01-01` scaffold as a start date" in with_amendment
    without = _eval_prompt(tmp_path / "b", CITATION, metadata)
    assert START_RULE in without
