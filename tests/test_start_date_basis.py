"""The start basis of a new candidate (#2212, strict option A).

A start is supported only when code computes one of four bases for it from
the unit's own evidence: ``printed``, ``heading``, ``metadata`` or
``snapshot``. Every citation, text and date here is synthetic.
"""

from __future__ import annotations

import copy
import dataclasses
from datetime import date

import pytest
import yaml

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.start_date_evidence import (
    CHECK_SNAPSHOT_START_WITH_STATED_DATE,
    CHECK_START_WITHOUT_BASIS,
    MetadataStartDates,
    StartDateEvidence,
    date_silent_start_issues,
    metadata_start_dates,
    module_start_bases,
    start_basis,
)
from tests.test_encoder_manifest_ancestry import (  # noqa: F401 (fixtures)
    graph,
    manifest_fixture,
)

MANUAL = "us-zz/manual/agency/snap/block-3"
STATUTE = "us/statute/7/2014/d"
REGULATION = "us/regulation/7/273/9/d"
POLICY = "us-zz/policy/agency/tea/page-9"
SILENT = "The household receives the allowance when it pays the expense."
SNAPSHOT = date(2026, 7, 17)
FLOOR = date(2026, 8, 1)
WITHOUT = CHECK_START_WITHOUT_BASIS.id
SNAPSHOT_CHECK = CHECK_SNAPSHOT_START_WITH_STATED_DATE.id


def evidence(**kwargs) -> StartDateEvidence:
    values = {
        "source_as_of": SNAPSHOT,
        "expression_date": SNAPSHOT,
        "basis_rule": True,
        "stated_metadata": MetadataStartDates(),
    }
    values.update(kwargs)
    return StartDateEvidence(**values)


def module(*starts: str, excerpt: str | None = None) -> dict:
    rules = []
    for index, start in enumerate(starts):
        rule: dict = {
            "name": f"allowance_applies_{index}",
            "kind": "derived",
            "dtype": "Boolean",
            "entity": "Household",
            "period": "Month",
            "versions": [{"effective_from": start, "formula": "pays_expense"}],
        }
        if excerpt is not None:
            rule["metadata"] = {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "effective_period",
                            "source": {"excerpt": excerpt},
                        }
                    ]
                }
            }
        rules.append(rule)
    return {"format": "rulespec/v1", "rules": rules}


def found(
    payload: dict,
    ev: StartDateEvidence,
    *,
    citation: str = MANUAL,
    text: str = SILENT,
    imported: tuple[tuple[str, str], ...] = (),
) -> list[tuple[str, str]]:
    return [
        (issue.check, issue.found)
        for issue in date_silent_start_issues(
            payload,
            text,
            corpus_citation_path=citation,
            evidence=ev,
            imported_symbol_contents=imported,
            raw_content=yaml.safe_dump(payload, sort_keys=False),
        )
    ]


# --------------------------------------------------------------------------
# Known bad: each refusal
# --------------------------------------------------------------------------


@pytest.mark.parametrize("citation", [STATUTE, REGULATION, MANUAL, POLICY])
def test_scaffold_is_refused_in_every_document_class(citation):
    assert found(module("0001-01-01"), evidence(), citation=citation) == [
        (WITHOUT, "0001-01-01")
    ]


def test_scaffold_has_no_basis_even_when_printed_or_stated():
    # A text or a metadata field that spells the scaffold out does not make
    # it a start.
    stated = evidence(
        stated_metadata=metadata_start_dates({"effective_date": "0001-01-01"})
    )
    text = "Placeholder date 0001-01-01 in the source."
    assert _basis(date(1, 1, 1), stated, text) is None
    assert found(module("0001-01-01"), stated, citation=STATUTE, text=text) == [
        (WITHOUT, "0001-01-01")
    ]


def test_scaffold_message_names_the_scaffold_and_the_bases():
    issue = date_silent_start_issues(
        module("0001-01-01"),
        SILENT,
        corpus_citation_path=STATUTE,
        evidence=evidence(),
    )[0]
    assert "the `0001-01-01` scaffold with no basis" in str(issue)
    assert "`snapshot`: the evidence floor `2026-08-01`" in issue.expected


def test_copied_context_module_date_on_a_statute_is_refused():
    # 7 USC 2014(d)-style: the body prints no date; 2008-10-01 is the start of
    # a context module. The match gives no support.
    assert found(module("2008-10-01"), evidence(), citation=STATUTE) == [
        (WITHOUT, "2008-10-01")
    ]


def test_an_imported_start_is_no_support_for_a_new_candidate():
    provider = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "standard_allowance",
                    "versions": [{"effective_from": "2025-10-01", "formula": 1}],
                }
            ],
        }
    )
    payload = module("2025-10-01")
    payload["imports"] = ["us-zz:policies/other#standard_allowance"]
    imported = (("standard_allowance", provider),)
    assert found(payload, evidence(), imported=imported) == [(WITHOUT, "2025-10-01")]
    # The earlier rule of `validate` still counts it.
    legacy = dataclasses.replace(evidence(), basis_rule=False)
    assert found(payload, legacy, imported=imported) == []


def test_floor_is_refused_while_metadata_states_a_date():
    stated = evidence(
        expression_date=date(2024, 12, 16),
        stated_metadata=metadata_start_dates({"effective_date_printed": "2024-12-16"}),
    )
    assert found(module("2026-08-01"), stated) == [(SNAPSHOT_CHECK, "2026-08-01")]
    assert found(module("2026-07-17"), stated) == [(SNAPSHOT_CHECK, "2026-07-17")]
    assert found(module("2024-12-16"), stated) == []


def test_floor_is_refused_while_the_expression_date_differs():
    apart = evidence(expression_date=date(2026, 4, 2))
    assert found(module("2026-08-01"), apart) == [(SNAPSHOT_CHECK, "2026-08-01")]
    assert found(module("2026-04-02"), apart) == []


def test_floor_is_refused_while_the_body_prints_a_date():
    text = "Income received before January 1, 1979 is excluded."
    assert found(module("2026-08-01"), evidence(), citation=STATUTE, text=text) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]
    # A bare year also states a date (strict).
    assert found(
        module("2026-08-01"), evidence(), citation=STATUTE, text="The 1986 Code."
    ) == [(SNAPSHOT_CHECK, "2026-08-01")]


def test_floor_is_refused_while_the_heading_looks_dated():
    headed = evidence(publisher_heading="Standards (Rev. 10-24)")
    assert found(module("2026-08-01"), headed) == [(SNAPSHOT_CHECK, "2026-08-01")]


def test_floor_is_refused_while_the_heading_states_another_start():
    # A year-first start with one-digit parts is a stated start, not a dated
    # run (#2763): it still dates the text, so the snapshot is no basis.
    headed = evidence(publisher_heading="Effective: 2024-1-1")
    assert sde.heading_effective_date("Effective: 2024-1-1") == date(2024, 1, 1)
    assert not sde.heading_looks_dated("Effective: 2024-1-1")
    assert found(module("2026-08-01"), headed) == [(SNAPSHOT_CHECK, "2026-08-01")]
    assert found(module("2024-01-01"), headed) == []


@pytest.mark.parametrize(
    "problem",
    [
        {"stated_metadata": None},  # the row metadata was not read
        {"problems": ("source_attestation.expression_date is missing",)},
        {"stated_metadata": MetadataStartDates((), ("effective_date_note",))},
    ],
)
def test_snapshot_start_without_a_recorded_snapshot_basis_is_refused(problem):
    ev = evidence(**problem)
    assert found(module("2026-08-01"), ev) == [(SNAPSHOT_CHECK, "2026-08-01")]
    records = module_start_bases(module("2026-08-01"), SILENT, evidence=ev)
    assert [record.basis for record in records] == [None]
    with pytest.raises(ValueError, match="has no start basis"):
        sde.start_basis_manifest_entries(records)


def test_a_date_derived_from_a_printed_date_is_not_printed():
    text = "For months beginning after September 30, 2008, the amount is $10."
    assert found(module("2008-10-01"), evidence(), citation=STATUTE, text=text) == [
        (WITHOUT, "2008-10-01")
    ]
    assert found(module("2008-09-30"), evidence(), citation=STATUTE, text=text) == []


def test_unreadable_start_is_refused():
    payload = module("2026-08-01")
    payload["rules"][0]["versions"][0]["effective_from"] = "soon"
    assert found(payload, evidence()) == [(WITHOUT, "soon")]


# --------------------------------------------------------------------------
# Known good: each basis
# --------------------------------------------------------------------------


def _basis(start: date, ev: StartDateEvidence, text: str = SILENT, proofs=()):
    return start_basis(ev, start, source_text=text, proof_texts=proofs)


def test_printed_basis_in_the_body_and_in_a_proof_atom():
    text = "Effective October 1, 2008, the household receives the allowance."
    assert _basis(date(2008, 10, 1), evidence(), text) == "printed"
    assert found(module("2008-10-01"), evidence(), citation=STATUTE, text=text) == []
    quote = "current amounts effective 10/01/2025"
    assert _basis(date(2025, 10, 1), evidence(), proofs=(quote,)) == "printed"
    assert found(module("2025-10-01", excerpt=quote), evidence()) == []
    # A proof atom of another kind is not start-date evidence.
    other = module("2025-10-01", excerpt=quote)
    other["rules"][0]["metadata"]["proof"]["atoms"][0]["kind"] = "amount"
    assert found(other, evidence()) == [(WITHOUT, "2025-10-01")]


def test_heading_basis():
    headed = evidence(publisher_heading="Effective: October 1, 2024")
    assert _basis(date(2024, 10, 1), headed) == "heading"
    assert found(module("2024-10-01"), headed) == []


def test_metadata_basis_for_a_stated_field_and_an_expression_date():
    stated = evidence(
        stated_metadata=metadata_start_dates(
            {"regulation_effective_date": "2026-04-05"}
        )
    )
    assert _basis(date(2026, 4, 5), stated) == "metadata"
    assert found(module("2026-04-05"), stated, citation=REGULATION) == []
    apart = evidence(expression_date=date(2023, 7, 1))
    assert _basis(date(2023, 7, 1), apart) == "metadata"


def test_snapshot_basis_when_nothing_states_a_date():
    for start in (FLOOR, SNAPSHOT):
        assert _basis(start, evidence()) == "snapshot"
    for citation in (STATUTE, REGULATION, MANUAL, POLICY):
        assert (
            found(module("2026-08-01", "2026-07-17"), evidence(), citation=citation)
            == []
        )


def test_basis_order_prefers_printed_over_metadata_and_snapshot():
    text = "Rates effective August 1, 2026."
    stated = evidence(
        stated_metadata=metadata_start_dates({"effective_date": "2026-08-01"})
    )
    assert _basis(FLOOR, stated, text) == "printed"
    assert _basis(FLOOR, stated) == "metadata"
    assert _basis(FLOOR, evidence()) == "snapshot"


def test_amendment_context_refuses_only_the_scaffold():
    in_context = evidence(amendment_context=True)
    # A commencement date of the amendment can date the text...
    assert found(module("2019-07-01"), in_context, citation=STATUTE) == []
    assert found(module("2026-08-01"), in_context, citation=MANUAL) == []
    # ...but the scaffold never has a basis.
    assert found(module("0001-01-01"), in_context, citation=STATUTE) == [
        (WITHOUT, "0001-01-01")
    ]
    assert found(module("0001-01-01", "2019-07-01"), in_context, citation=MANUAL) == [
        (WITHOUT, "0001-01-01")
    ]


def test_scope_leaves_non_corpus_citations_alone():
    assert found(module("0001-01-01"), evidence(), citation="26 USC 24(a)") == []


def test_validate_of_an_existing_module_keeps_the_earlier_rule():
    legacy = dataclasses.replace(evidence(), basis_rule=False)
    # Manual scaffold: still accepted; statute: out of scope.
    assert found(module("0001-01-01"), legacy) == []
    assert found(module("0001-01-01"), legacy, citation=STATUTE) == []
    assert sde.SCAFFOLD_START in legacy.supported_corpus_dates
    assert sde.SCAFFOLD_START not in evidence().supported_corpus_dates


# --------------------------------------------------------------------------
# Metadata reading and preference
# --------------------------------------------------------------------------


def test_metadata_start_dates_reads_only_stated_fields():
    read = metadata_start_dates(
        {
            "effective_date_printed": "2024-12-16",
            "source_document_effective_date": "2025-10-01T00:00:00Z",
            "effective_date_note": "Page says last revised 11/09/2026",
            "source_note": "Current consolidated rules.",
            "created_date": "2026-04-17",
            "source_last_modified": "2026-01-28",
            "memo_date": "2025-08-29",
        }
    )
    assert read.dates == (("effective_date_printed", date(2024, 12, 16)),)
    assert read.unreadable_fields == (
        "source_document_effective_date",
        "effective_date_note",
    )
    assert metadata_start_dates({"created_date": "2026-04-17"}) == MetadataStartDates()
    assert metadata_start_dates(None) == MetadataStartDates()


def test_preferred_start_takes_the_stated_metadata_date_over_the_floor():
    assert evidence().preferred_start == FLOOR
    ssa = evidence(
        expression_date=date(2024, 12, 16),
        stated_metadata=metadata_start_dates({"effective_date_printed": "2024-12-16"}),
    )
    assert ssa.preferred_start == date(2024, 12, 16)
    two = evidence(
        stated_metadata=metadata_start_dates(
            {"effective_date": "2020-07-04", "manual_revision_date": "2026-07-01"}
        )
    )
    assert two.preferred_metadata_start == date(2026, 7, 1)
    # An expression date apart from the snapshot (AR, MD, OR, VT pages).
    assert evidence(expression_date=date(2023, 7, 1)).preferred_start == date(
        2023, 7, 1
    )


# --------------------------------------------------------------------------
# The signed start basis
# --------------------------------------------------------------------------


def test_manifest_entries_carry_rule_field_date_and_basis():
    payload = module("2026-08-01", "2026-07-17")
    records = module_start_bases(payload, SILENT, evidence=evidence())
    assert sde.start_basis_manifest_entries(records) == [
        {
            "rule": "allowance_applies_0",
            "field": "versions[0].effective_from",
            "effective_from": "2026-08-01",
            "basis": "snapshot",
        },
        {
            "rule": "allowance_applies_1",
            "field": "versions[0].effective_from",
            "effective_from": "2026-07-17",
            "basis": "snapshot",
        },
    ]


GOOD_ENTRY = {
    "rule": "allowance_applies_0",
    "field": "versions[0].effective_from",
    "effective_from": "2026-08-01",
    "basis": "snapshot",
}


@pytest.mark.parametrize(
    "value",
    [
        [],
        {},
        [dict(GOOD_ENTRY, basis="scaffold")],
        [dict(GOOD_ENTRY, basis=None)],
        [dict(GOOD_ENTRY, effective_from="2026-8-1")],
        [dict(GOOD_ENTRY, rule="")],
        [{**GOOD_ENTRY, "source": "model"}],
        [{k: v for k, v in GOOD_ENTRY.items() if k != "field"}],
    ],
)
def test_manifest_shape_refuses_a_malformed_start_basis(value):
    assert sbm.shape_problems(value)


def test_manifest_shape_admits_each_basis():
    for basis in sde.START_BASES:
        assert sbm.shape_problems([dict(GOOD_ENTRY, basis=basis)]) == []


def test_writer_is_off_by_default():
    assert sbm.START_BASIS_WRITER_ENABLED is False
    assert sbm.writer_enabled() is False


def test_writer_off_leaves_the_promotion_payload_unchanged():
    from axiom_encode import cli

    payload = {"schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA}
    before = copy.deepcopy(payload)
    cli._add_promotion_start_basis(
        payload,
        citation=MANUAL,
        rulespec_bytes=b"format: rulespec/v1\n",
        normalized_source=SILENT,
        source_attestation={},
        local_corpus_release=None,
    )
    assert payload == before


# --------------------------------------------------------------------------
# The live verifier admits a signed start basis on a promotion only
# --------------------------------------------------------------------------


@pytest.fixture
def signed_promotion(manifest_fixture, graph):  # noqa: F811
    from tests.test_encoder_manifest_ancestry import (
        _expected,
        _reviewed_promotion,
        _set_producer,
    )

    _fixtures, repo, _rule, payload = manifest_fixture
    _set_producer(payload, graph.commits[1])
    return repo, payload, _reviewed_promotion(copy.deepcopy(payload)), _expected(graph)


def _verify(repo, payload, expected):
    from axiom_encode import cli
    from tests.test_cli import TEST_APPLY_SIGNING_BROKER
    from tests.test_encoder_manifest_ancestry import _load

    payload = copy.deepcopy(payload)
    payload.pop("signature", None)
    cli._sign_applied_encoding_manifest(payload, TEST_APPLY_SIGNING_BROKER)
    return _load(repo, payload, expected)


def test_verifier_admits_a_promotion_with_a_sound_start_basis(signed_promotion):
    repo, _model, promotion, expected = signed_promotion
    promotion[sbm.FIELD] = [GOOD_ENTRY]
    verified, _root, _digest, issues = _verify(repo, promotion, expected)
    assert issues == []
    assert verified[sbm.FIELD] == [GOOD_ENTRY]
    # Without the field the same promotion is still admitted.
    del promotion[sbm.FIELD]
    assert _verify(repo, promotion, expected)[3] == []


def test_verifier_refuses_a_malformed_start_basis(signed_promotion):
    repo, _model, promotion, expected = signed_promotion
    promotion[sbm.FIELD] = [dict(GOOD_ENTRY, basis="scaffold")]
    verified, _root, _digest, issues = _verify(repo, promotion, expected)
    assert verified is None
    assert any("start_basis[0].basis" in str(issue) for issue in issues)


def test_verifier_refuses_a_start_basis_on_a_model_manifest(signed_promotion):
    repo, model, _promotion, expected = signed_promotion
    model[sbm.FIELD] = [GOOD_ENTRY]
    verified, _root, _digest, issues = _verify(repo, model, expected)
    assert verified is None
    assert issues


# --------------------------------------------------------------------------
# The row metadata is read only for the attested row
# --------------------------------------------------------------------------


def _bound_release(tmp_path):
    from axiom_encode.corpus_resolver import resolve_local_corpus_source
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(
        tmp_path,
        [
            {
                "citation_path": MANUAL,
                "body": SILENT,
                "source_as_of": "2026-07-17",
                "expression_date": "2026-07-17",
                "metadata": {"effective_date_printed": "2024-12-16"},
            }
        ],
    )
    return release, resolve_local_corpus_source(MANUAL, release).to_attestation()


def test_corpus_unit_metadata_reads_the_attested_row(tmp_path):
    release, attestation = _bound_release(tmp_path)
    read = sde.corpus_unit_metadata(MANUAL, release, attestation=attestation)
    assert read["effective_date_printed"] == "2024-12-16"
    ev = sde.candidate_start_date_evidence(
        MANUAL, {"source_attestation": attestation}, release
    )
    assert ev.basis_rule
    assert ev.stated_metadata.dates == (("effective_date_printed", date(2024, 12, 16)),)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda a: a["row"].update(record_id="another-row"),
        lambda a: a["row"].update(provision_file_sha256="0" * 64),
        lambda a: a.update(corpus_release="another-release"),
        lambda a: a.update(corpus_release_content_sha256="0" * 64),
        lambda a: a.update(corpus_release_selector_sha256="0" * 64),
        lambda a: a.update(resolved_corpus_citation_path=STATUTE),
        lambda a: a["row"].update(citation_path=STATUTE),
        lambda a: a.pop("row"),
    ],
)
def test_corpus_unit_metadata_refuses_another_row_or_release(tmp_path, tamper):
    release, attestation = _bound_release(tmp_path)
    tampered = copy.deepcopy(attestation)
    tamper(tampered)
    assert sde.corpus_unit_metadata(MANUAL, release, attestation=tampered) is None
    ev = sde.candidate_start_date_evidence(
        MANUAL, {"source_attestation": tampered}, release
    )
    # Unread metadata never shows that nothing states a date.
    assert ev.stated_metadata is None
    assert "the unit's corpus row metadata was not read" in ev.snapshot_barriers(SILENT)
