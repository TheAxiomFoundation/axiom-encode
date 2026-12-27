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
ACT_BODY = "Section 6(f) of the Act (7 U.S.C. 2015(f)) is amended to read as follows."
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
    # The corpus gives each act a scope of its own.
    return {
        "version": f"2026-07-22-{source}",
        "citation_path": path,
        "source_path": f"sources/us/statute/{source}.xml",
        "body": body,
        "source_as_of": "2026-07-22",
        "expression_date": "2026-07-22",
        "metadata": metadata,
    }


def _act(path: str = ACT, body: str = ACT_BODY, **metadata) -> dict:
    """One section of the act, with the fields of the real corpus row."""
    fields = {
        "document_type": "amendment_act",
        "commencement_date": "2025-07-04",
        "commencement_citation_path": APPROVAL,
        "title": "Public Law 119-21",
        **metadata,
    }
    return _row(path, body, "act", **fields)


def _targets(*paths: str) -> dict:
    return {"amendment_targets": list(paths), "amends": list(paths)}


def _release(tmp_path, *acts: dict):
    approval = _row(APPROVAL, "Approved July 4, 2025.", "act", title="Public Law")
    return _write_test_corpus_release(
        tmp_path,
        [
            _row(TITLE, "Title 7."),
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
        source.amendment_documents, source.requested, release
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
    pytest.param(
        {"amendment_target": OTHER, "amendment": [{"amends": UNIT}]}, id="in-a-list"
    ),
    pytest.param(
        {"amendment_target": OTHER, "amends": [f"{UNIT}/2"]}, id="amends-below"
    ),
    pytest.param({"amendment_targets": [OTHER, None]}, id="empty-target"),
    pytest.param({"amendment_target": OTHER, "repeals": UNIT}, id="another-field"),
    pytest.param({"amendment_target": OTHER, "repeals": TITLE}, id="field-title"),
    pytest.param({"amendment_target": OTHER, "section": 2017}, id="field-number"),
    pytest.param(
        {"amendment_target": OTHER, "amended_section": f"{TITLE}/2017"},
        id="another-field-above",
    ),
    pytest.param({"amends": [OTHER]}, id="no-provision-target"),
    pytest.param(_targets(OTHER, f"{TITLE}/2017/b"), id="same-section"),
    pytest.param(_targets(OTHER, f"{TITLE}/2017/a-f"), id="range-of-subsections"),
    pytest.param(_targets(OTHER, f"{TITLE}/2017/a.1"), id="misspelled-subsection"),
    pytest.param(_targets(OTHER, f"{TITLE}/2017/g"), id="new-subsection"),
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


def test_a_new_provision_of_another_section_is_another_provision(tmp_path):
    """The act adds 2015(z); the release has only a row above it."""
    release = _release(
        tmp_path, _act(**_targets(f"{TITLE}/2015/z")), _row(f"{TITLE}/2015", "Rules.")
    )
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert _elsewhere(source, release)


REACHING_TEXTS = [
    "Section 8(a) (7 U.S.C. 2017(a)) is amended.",
    "7 U.S.C.2017(a) is amended.",
    "7 U.S.C. 2015(f) and 2017 (A)(2) are amended.",
    "Section 8 (7 U.S.C. 2017) is amended- (1) in subsection (a), by striking 30.",
    "Subsections (a) and (b) of section 2017 of title 7, United States Code, end.",
    "Sections 6 to 9 (7 U.S.C. 2015 through 2018) are amended.",
    "Sections 2015 through 2018 of title 7, United States Code, are amended.",
    "7 U.S.C. 2013, 2015(f) to 2018 are amended.",
    "7 U.S.C. 2015(f)\u20132018(b) are amended.",
    "The Act (7 U.S.C. 2011 et seq.) is amended.",
    "The Act (7 U.S.C. 2011, et. seq.) is amended.",
    "7 U.S.C. 2011 and following are amended.",
    "Chapter 51 of title 7, United States Code, is amended.",
    "The Act (7 U.S.C. ch. 51) is amended.",
    "Subpart A of part IV of subchapter A of chapter 1 is amended.",
    "The place /us/usc/t7/s2017/a is amended.",
    "The place us/statute/7/2017/a is amended.",
    "7 U.S.C. 2017-18 are amended.",
    "7 U.S.C. 2015-18 are amended.",
    "7 U.S.C. 2011\u201336 are amended.",
    "7 U.S.C. 2015--2018 are amended.",
    "7 U.S.C. 2015 through and including 2018 are amended.",
    "Chapters 50 and 51 of title 7, United States Code, are amended.",
    "Chapter 51 of such title is amended.",
    "Subtitle A of the Internal Revenue Code of 1986 ends.",
    "Title 7, United States Code, is amended by striking x each place it appears.",
    "The Food and Nutrition Act of 2008 is amended by striking x.",
    "Section 8(a) of the Food and Nutrition Act of 2008 is amended.",
    "Section 8 of such Act is further amended.",
    "https://example.test/view.xhtml?req=USC-prelim-title7-section2017",
    "It ends on December 31, 2017(a).",
    "It applies in 2017.",
    "It applies in fiscal years 2016 and 2017.",
]
OTHER_TEXTS = [
    ACT_BODY,
    "It ends on December 31, 2017, and in fiscal year 2017.",
    "It was retrieved on 2016-12-27 and 2017-01-01.",
    "Section 9 (42 U.S.C. 12017(a)) applies.",
    "Paragraphs (1) to (3) of section 6(f) (7 U.S.C. 2015(f)) end.",
    "7 U.S.C. 2011 through 2016 are amended.",
    "Section 8a (7 U.S.C. 2017a) is amended.",
    "Paragraph (7) of section 6(o) is redesignated as paragraph (8).",
]


@pytest.mark.parametrize(
    ("text", "elsewhere"),
    [(text, False) for text in REACHING_TEXTS] + [(text, True) for text in OTHER_TEXTS],
)
def test_the_text_and_the_metadata_can_reach_the_unit(tmp_path, text, elsewhere):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert _elsewhere(source, release)
    for path in (ACT, APPROVAL):
        for change in (
            lambda item: {"body": text},
            lambda item: {"title": text},
            lambda item: {"metadata": {**item.metadata, "commencement_note": text}},
            lambda item: {"metadata": {**item.metadata, "changes": {text: "x"}}},
        ):
            documents = [
                dataclasses.replace(item, **change(item))
                if item.citation_path == path
                else item
                for item in source.amendment_documents
            ]
            assert amend_other_provisions_only(documents, UNIT, release) is elsewhere


@pytest.mark.parametrize("dash", ["-", "\u2011", "\u2013"])
def test_a_section_number_with_a_dash_is_read(tmp_path, dash):
    unit = "us/statute/42/1396r-8/a"
    target = "us/statute/42/1396b/a"
    title = [_row(path, source="title-42") for path in ("us/statute/42", unit, target)]
    release = _release(tmp_path, _act(**_targets(target)), *title)
    source = evals.resolve_corpus_source_unit(unit, release)
    assert _elsewhere(source, release)
    documents = [
        dataclasses.replace(item, body=f"42 U.S.C. 1396b(a), 1396r{dash}8(a) end.")
        for item in source.amendment_documents
    ]
    assert not amend_other_provisions_only(documents, unit, release)


@pytest.mark.parametrize("version", ["2026-07-22-title-7", "2026-07-22-named"])
def test_an_unbound_act_counts_in_the_scope_of_the_unit_only(tmp_path, version):
    """Discovery matches a name in the scope of the unit only. An act of another
    scope that names its target in words never barred a carry."""
    named = _act("us/statute/public-law/110-1/section-4", amends="Nutrition Act")
    named.update(version=version, source_path="sources/us/statute/named.xml")
    release = _release(tmp_path, _act(**_targets(OTHER)), named)
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert _elsewhere(source, release) is (version == "2026-07-22-named")


def test_the_commencement_section_can_name_the_unit(tmp_path):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    source = evals.resolve_corpus_source_unit(UNIT, release)
    body = "The amendments to 7 U.S.C. 2015(f) and 2017(a) take effect on October 1."
    documents = [
        dataclasses.replace(item, body=body) if item.citation_path == APPROVAL else item
        for item in source.amendment_documents
    ]
    assert not amend_other_provisions_only(documents, UNIT, release)


@pytest.mark.parametrize("acts", [1, 2])
@pytest.mark.parametrize("same_file", [False, True])
def test_an_act_that_discovery_leaves_out_bars_the_carry(tmp_path, acts, same_file):
    """An act that names the Act in words is dropped beside two other acts."""
    named = "us/statute/public-law/110-1/section-4"
    rows = [_act(f"{ACT}-{n}", **_targets(OTHER)) for n in range(acts)]
    for n, row in enumerate(rows):
        row["source_path"] = f"sources/us/statute/act-{n}.xml"
        row["metadata"].pop("commencement_citation_path")
    hidden = _act(named, body="Section 8 is amended.", amends="Nutrition Act of 2008")
    hidden["version"] = "2026-07-22-title-7"
    hidden["source_path"] = (
        rows[0]["source_path"] if same_file else "sources/us/statute/named.xml"
    )
    hidden["metadata"].pop("commencement_citation_path")
    release = _release(tmp_path, *rows, hidden)
    source = evals.resolve_corpus_source_unit(UNIT, release)
    assert named not in {item.citation_path for item in source.amendment_documents}
    assert not _elsewhere(source, release)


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
    assert not amend_other_provisions_only(documents, UNIT, release)


def test_nothing_is_shown_without_documents_paths_or_a_release(tmp_path):
    release = _release(tmp_path, _act(**_targets(OTHER)))
    documents = evals.resolve_corpus_source_unit(UNIT, release).amendment_documents
    assert amend_other_provisions_only(documents, UNIT, release)
    assert not amend_other_provisions_only((), UNIT, release)
    assert not amend_other_provisions_only(documents, "", release)
    assert not amend_other_provisions_only(documents, "us/regulation/7/273/9", release)
    assert not amend_other_provisions_only(documents, UNIT, None)
    assert not amend_other_provisions_only((*documents, object()), UNIT, release)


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
