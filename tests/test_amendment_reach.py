"""A replacement keeps its start when the bound acts amend other provisions.

The case is title 7 of the U.S. Code: one act amends some provisions, and the
release holds one row for each of its sections. Discovery binds these rows to
every unit of the title. The texts are shortened.
"""

from __future__ import annotations

import dataclasses
from datetime import date

import pytest
import yaml

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import evals
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.amendment_reach import amend_other_provisions_only
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.test_evals import _write_test_corpus_release
from tests.test_start_date_basis import _write

TITLE = "us/statute/7"
UNIT = f"{TITLE}/2017/a"
OTHER = f"{TITLE}/2015/f"
ACT = "us/statute/public-law/119-21-section-10108"
APPROVAL = "us/statute/public-law/119-21-approval"
SILENT = "The value of the allotment is reduced by 30 percent of the income."
MODULE = """format: rulespec/v1
rules:
  - name: allotment_reduction_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: 2008-10-01
        formula: 0.3
"""
MODULE_PATH = "us/statutes/7/2017/a.yaml"
CARRY_BARRIER = "the unit has amendment or commencement documents"


def _row(path: str, body: str = SILENT, source: str = "title-7", **metadata) -> dict:
    return {
        "citation_path": path,
        "source_path": f"sources/us/statute/{source}.xml",
        "body": body,
        "source_as_of": "2026-07-22",
        "expression_date": "2026-07-22",
        "metadata": metadata,
    }


def _act(path: str = ACT, **metadata) -> dict:
    """One section of the act, with the fields of the real corpus row."""
    fields = {
        "document_type": "amendment_act",
        "commencement_date": "2025-07-04",
        "commencement_citation_path": APPROVAL,
        "title": "Public Law 119-21",
        **metadata,
    }
    return _row(path, "Section 6(f) is amended to read as follows.", "act", **fields)


def _targets(*paths: str) -> dict:
    return {"amendment_targets": list(paths), "amends": list(paths)}


def _release(tmp_path, *acts: dict):
    approval = _row(APPROVAL, "Approved July 4, 2025.", "act", title="Public Law")
    return _write_test_corpus_release(
        tmp_path,
        [
            _row(f"{TITLE}/2017", "Value of allotment."),
            _row(UNIT),
            _row(f"{TITLE}/2017/b", "Allotments are no income."),
            _row(OTHER, "An alien is not eligible."),
            _row("us/statute/20/1087e/q", "A plan.", "title-20"),
            *acts,
            approval,
        ],
    )


def _elsewhere(source, release) -> bool:
    return amend_other_provisions_only(
        source.amendment_documents, (source.requested,), release
    )


def _pipeline(tmp_path, source, release, **fields) -> ValidatorPipeline:
    documents = source.amendment_documents
    return ValidatorPipeline(
        **{
            "policy_repo_path": tmp_path,
            "axiom_rules_path": tmp_path,
            "enable_oracles": False,
            "local_corpus_release": release,
            "source_metadata": {"source_attestation": source.source_attestation},
            "replaced_module": sde.ReplacedModule(MODULE_PATH, MODULE),
            "amendment_documents": documents,
            "amendment_source_texts": {
                item.citation_path: item.body for item in documents
            },
            **fields,
        }
    )


def _issues(pipeline: ValidatorPipeline, source) -> list[str]:
    return [
        str(issue)
        for issue in sde.date_silent_start_issues(
            yaml.safe_load(MODULE),
            source.body,
            corpus_citation_path=source.requested,
            evidence=pipeline._complete_source_start_date_evidence(source.requested),
            raw_content=MODULE,
        )
    ]


def _signed(monkeypatch, source, release):
    return _write(
        monkeypatch,
        release,
        source.source_attestation,
        source.requested,
        yaml.safe_load(MODULE),
        source.body,
        sde.ReplacedModule(MODULE_PATH, MODULE),
    ).get(sbm.FIELD)


def test_acts_that_amend_other_provisions_do_not_bar_the_carry(tmp_path, monkeypatch):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    # Discovery binds the act row and its approval row to the unit.
    assert {item.citation_path for item in source.amendment_documents} == {
        ACT,
        APPROVAL,
    }
    assert not any(item.required_for_target for item in source.amendment_documents)

    assert _issues(_pipeline(tmp_path, source, release), source) == []
    [entry] = _signed(monkeypatch, source, release)
    assert (entry["effective_from"], entry["basis"]) == ("2008-10-01", "carried")


REACHING = [
    pytest.param(_targets(UNIT), id="the-unit"),
    pytest.param(_targets(OTHER, f"{TITLE}/2017"), id="above"),
    pytest.param(_targets(OTHER, f"{UNIT}/2/B"), id="below"),
    pytest.param(
        {"amendment_target": OTHER, "amends": [f"{TITLE}/2017"]}, id="amends-above"
    ),
    pytest.param({"amendment_target": OTHER, "amends": TITLE}, id="amends-the-title"),
    pytest.param(
        {"amendment_target": OTHER, "amends": "Food and Nutrition Act of 2008"},
        id="amends-in-words",
    ),
    pytest.param(
        {"amendment_target": OTHER, "amended_act": "Public Law 88-525"}, id="act-name"
    ),
    pytest.param(
        {"amendment_target": OTHER, "amendment": {"amends": [UNIT]}}, id="nested"
    ),
    pytest.param({"amends": [OTHER]}, id="no-provision-target"),
    pytest.param(_targets(OTHER, f"{TITLE}/2107/a"), id="misspelled-section"),
    pytest.param(_targets(OTHER, "us/statute/20"), id="another-title"),
    pytest.param(_targets(OTHER, f"{TITLE.upper()}/2017/A"), id="capitals"),
]


@pytest.mark.parametrize("targets", REACHING)
def test_an_act_that_can_reach_the_unit_still_bars_the_carry(
    tmp_path, monkeypatch, targets
):
    release = _release(tmp_path, _act(**targets))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert source.amendment_documents

    [message] = _issues(_pipeline(tmp_path, source, release), source)
    assert CARRY_BARRIER in message
    # The writer labels no start of such a unit, so none is signed as carried.
    assert _signed(monkeypatch, source, release) is None


def test_one_reaching_act_among_others_bars_the_carry(tmp_path):
    other = f"{ACT}-b"
    release = _release(tmp_path, _act(**_targets(OTHER)), _act(other, **_targets(UNIT)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert {ACT, other} <= {item.citation_path for item in source.amendment_documents}
    assert not _elsewhere(source, release)


def test_a_target_in_another_title_is_another_provision(tmp_path):
    targets = _targets(OTHER, "us/statute/20/1087e/q")
    release = _release(tmp_path, _act(**targets))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert _elsewhere(source, release)


def test_a_new_provision_below_a_known_one_is_another_provision(tmp_path):
    """The act adds subsection (g); the release has only its section."""
    release = _release(tmp_path, _act(**_targets(f"{TITLE}/2017/g")))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert _elsewhere(source, release)


@pytest.mark.parametrize(
    "change",
    [
        {"match_tier": "name"},
        {"required_for_target": True},
        {"metadata": {"title": "Public Law", "commencement_date": "2025-07-04"}},
        {"metadata": {"document_type": "amendment act"}},
        {"metadata": {"amends": [OTHER]}},
        {"citation_path": "us/statute/public-law/119-21-section-1"},
    ],
)
@pytest.mark.parametrize("path", [ACT, APPROVAL])
def test_each_document_must_show_that_it_amends_elsewhere(tmp_path, path, change):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert _elsewhere(source, release)
    documents = [
        dataclasses.replace(item, **change) if item.citation_path == path else item
        for item in source.amendment_documents
    ]
    assert documents != list(source.amendment_documents)
    if path == ACT and "citation_path" in change:
        return  # The path of the act itself says nothing about its targets.
    assert not amend_other_provisions_only(documents, (UNIT,), release)


def test_nothing_is_shown_without_documents_paths_or_a_release(tmp_path):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    documents = evals.resolve_corpus_source_unit(UNIT, release).amendment_documents
    assert amend_other_provisions_only(documents, (UNIT,), release)
    assert not amend_other_provisions_only((), (UNIT,), release)
    assert not amend_other_provisions_only(documents, (), release)
    assert not amend_other_provisions_only(documents, ("",), release)
    assert not amend_other_provisions_only(documents, (UNIT,), None)
    assert not amend_other_provisions_only((*documents, object()), (UNIT,), release)


def test_a_bound_text_without_its_document_bars_the_carry(tmp_path):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    for documents in ((), source.amendment_documents):
        pipeline = _pipeline(
            tmp_path,
            source,
            release,
            amendment_documents=documents,
            amendment_source_texts={"us/statute/public-law/1-1": "Section 8 changes."},
        )
        [message] = _issues(pipeline, source)
        assert CARRY_BARRIER in message


def test_only_a_replacement_reads_it(tmp_path):
    """A new module of the unit keeps its amendment context and its refusal."""
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    pipeline = _pipeline(tmp_path, source, release, replaced_module=None)
    evidence = pipeline._complete_source_start_date_evidence(UNIT)
    assert evidence.amendment_context
    assert evidence.amendment_starts is not None
    assert not evidence.amendments_elsewhere
    assert len(_issues(pipeline, source)) == 1


def test_the_other_barriers_of_the_carry_stay(tmp_path):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    pipeline = _pipeline(tmp_path, source, release)
    evidence = pipeline._complete_source_start_date_evidence(UNIT)

    def refusal(**fields):
        given = {
            "source_text": source.body,
            "raw_content": MODULE,
            "rule_name": "allotment_reduction_rate",
            "field": "versions[0].effective_from",
            "start": date(2008, 10, 1),
            **fields,
        }
        return sde.replacement_carry_refusal(evidence, **given)

    assert refusal() is None
    assert refusal(source_text=SILENT + " Effective October 1, 2020.")
    assert refusal(start=date(2009, 10, 1))
    assert refusal(rule_name="another_rate")


def test_the_writer_names_every_start_or_stops(tmp_path, monkeypatch):
    """A carried start is signed only with its label. A second start that only
    a bound document could support has none, so the module is not signed."""
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    monkeypatch.setattr(sbm, "unsupported_replacement_starts", lambda *_: [])
    module = yaml.safe_load(MODULE)
    module["rules"].append(
        {
            **module["rules"][0],
            "name": "new_rate",
            "versions": [{"effective_from": "2025-07-04", "formula": "0.4"}],
        }
    )
    with pytest.raises(ValueError, match="`new_rate`.*has no start basis"):
        _write(
            monkeypatch,
            release,
            source.source_attestation,
            UNIT,
            module,
            source.body,
            sde.ReplacedModule(MODULE_PATH, MODULE),
        )
