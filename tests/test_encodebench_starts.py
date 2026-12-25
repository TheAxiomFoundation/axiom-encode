"""Reference schema v2 and the start audit (encodebench_starts)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode.corpus_resolver import resolve_local_corpus_source
from axiom_encode.harness import encodebench_cli
from axiom_encode.harness import encodebench_reference as reference_module
from axiom_encode.harness import encodebench_starts as starts_module
from axiom_encode.harness import evals as evals_module
from axiom_encode.harness.encodebench_reference import (
    PANELS_V2,
    REFERENCE_SCHEMA_V2,
    ReferenceError,
    UnitOutcome,
    compare_rows,
    fold_row,
    load_reference,
    site_run_record,
    start_check,
)
from axiom_encode.harness.encodebench_starts import (
    NO_RELEASE,
    SCAFFOLD,
    StartAudit,
    StartExpectation,
    StartsError,
    _workspace,
    audit_starts,
    bind_release,
    parse_starts,
)
from axiom_encode.harness.evals import (
    _render_amendment_document,
    resolve_corpus_source_unit,
)

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "benchmarks" / "encodebench_reference_v1.expect.yaml"
STARTS = REPO / "benchmarks" / "encodebench_reference_v1.starts.yaml"
STATUTE = "us-xx/statute/1-100"
ACT = "us-xx/statute/act-7"
SILENT = "A household of two may keep $500."
PRINTED = "Effective July 1, 2024, a household of two may keep $500."
REQUIRED = StartExpectation(basis_required=True)


@pytest.fixture(scope="module")
def core():
    return load_reference(REFERENCE, STARTS)


# -- the starts file of the core -----------------------------------------------------


def test_v1_loads_with_and_without_its_starts(core):
    plain = load_reference(REFERENCE)
    assert plain.starts is None and plain.starts_sha256 is None
    assert plain.panel == core.panel == "core"
    assert (plain.sha256, plain.units) == (core.sha256, core.units)
    assert set(core.starts) == set(core.citations)
    assert all(e.basis_required for e in core.starts.values())
    assert all(SCAFFOLD in e.forbidden for e in core.starts.values())
    # `only` stands exactly where v1 names each effective date, with its dates.
    assert {c: list(e.only) for c, e in core.starts.items() if e.only} == {
        u["citation"]: u["expect"]["effective_from"]
        for u in core.units
        if u["expect"].get("effective_from")
    }


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update(schema="x"), "schema"),
        (lambda d: d.update(reference_sha256="0" * 64), "another reference file"),
        (lambda d: d["units"].pop(), "units differ"),
        (lambda d: d["units"].reverse(), "units differ"),
        (lambda d: d["units"][0].update(note="x"), "citation and starts"),
        (lambda d: d["units"][0].update(starts={}), "basis"),
        (lambda d: d.pop("units"), "needs schema"),
    ],
)
def test_a_wrong_starts_file_is_refused(tmp_path, mutate, message):
    data = yaml.safe_load(STARTS.read_text())
    mutate(data)
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    with pytest.raises(ReferenceError, match=message):
        load_reference(REFERENCE, path)


@pytest.mark.parametrize(
    "value, present, message",
    [
        ({"basis": "none"}, (), "must be 'required'"),
        ({"only": ["2024-07-01"]}, (), "must be 'required'"),
        ({"basis": "required", "any": 1}, (), "unknown keys"),
        ({"basis": "required", "only": []}, (), "non-empty"),
        ({"basis": "required", "only": ["2024-02-30"]}, (), "not a YYYY-MM-DD"),
        ({"basis": "required", "only": ["20240701"]}, (), "not a YYYY-MM-DD"),
        ({"basis": "required", "only": [False]}, (), "not a YYYY-MM-DD"),
        ({"basis": "required", "forbidden": [0]}, (), "not a YYYY-MM-DD"),
        ({"basis": "required", "forbidden": [20240701]}, (), "not a YYYY-MM-DD"),
        ({"basis": "required", "only": ["2024-07-01"] * 2}, (), "repeats"),
        ({"basis": "required", "only": [SCAFFOLD]}, (), "expected and forbidden"),
        (
            {"basis": "required", "forbidden": ["2024-07-01"]},
            ("2024-07-01",),
            "expected and forbidden",
        ),
        (
            {"basis": "required", "only": ["2024-07-01"]},
            ("2025-07-01",),
            "leaves out",
        ),
        (["required"], (), "expected a mapping"),
    ],
)
def test_start_expectations_refuse(value, present, message):
    with pytest.raises(StartsError, match=message):
        parse_starts(value, "u", present=present)


# -- schema v2 ----------------------------------------------------------------------


def _v2(core, panel="known_bad", **unit) -> dict:
    data = copy.deepcopy(yaml.safe_load(REFERENCE.read_text()))
    chosen = {"how": "chosen", "reason": "a start copied from another module"}
    return {
        **data,
        "schema": REFERENCE_SCHEMA_V2,
        "suite": "encodebench-example",
        "panel": panel,
        "units": [
            {
                "citation": STATUTE,
                "program": "ui",
                "source_group": "state_statute",
                "kind": "computed_rule",
                "selection": chosen,
                "expect": {"computed": True},
                **unit,
            }
        ],
    }


LABELS = {"protocol_sha256": "a" * 64, "readers": 2, "read_on": "2026-12-24"}
RANDOM = {"how": "random", "seed": 7, "stratum": "ui state_statute"}


def _dated(**starts) -> dict:
    """An expectation whose only date stands on a value."""
    value = {"id": "limit", "any_of": [500], "effective_from": "2024-07-01"}
    return {
        "computed": True,
        "values": [value],
        "starts": {"basis": "required", **starts},
    }


def _load(tmp_path, data):
    path = tmp_path / "v2.expect.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return load_reference(path)


def test_v2_states_its_starts_itself(core, tmp_path):
    expect = {
        "computed": True,
        "starts": {"basis": "required", "forbidden": ["2008-10-01"]},
    }
    reference = _load(tmp_path, _v2(core, expect=expect))
    assert reference.panel == "known_bad"
    assert reference.starts_sha256 == reference.sha256
    assert reference.starts[STATUTE].forbidden == (SCAFFOLD, "2008-10-01")
    with pytest.raises(ReferenceError, match="states its starts itself"):
        load_reference(Path(reference.path), STARTS)


def test_v2_defaults_ask_a_basis_of_a_computed_unit_only(core, tmp_path):
    assert _load(tmp_path, _v2(core)).starts[STATUTE] == REQUIRED
    control = _v2(core, kind="duty_control", expect={"computed": False})
    assert _load(tmp_path, control).starts[STATUTE] == StartExpectation(False)


@pytest.mark.parametrize("panel", PANELS_V2)
def test_each_panel_has_its_way_to_select(core, tmp_path, panel):
    chosen = {"how": "chosen", "reason": "an example in the text"}
    good, bad = (RANDOM, chosen) if panel == "cells" else (chosen, RANDOM)
    assert _load(tmp_path, _v2(core, panel, selection=good, labels=LABELS))
    with pytest.raises(ReferenceError, match="are random"):
        _load(tmp_path, _v2(core, panel, selection=bad, labels=LABELS))
    if panel != "known_bad":
        with pytest.raises(ReferenceError, match="labels"):
            _load(tmp_path, _v2(core, panel, selection=good))


@pytest.mark.parametrize(
    "unit, message",
    [
        ({"program": "wic"}, "program"),
        ({"source_group": "county_manual"}, "source_group"),
        ({"selection": {"how": "drawn"}}, "random or chosen"),
        ({"selection": "random"}, "random or chosen"),
        ({"selection": {"how": "chosen", "reason": " "}}, "in words"),
        ({"selection": {**RANDOM, "seed": "7"}}, "whole number"),
        ({"labels": {**LABELS, "readers": 1}}, "two readers"),
        ({"labels": {**LABELS, "read_on": "today"}}, "read_on"),
        ({"labels": {**LABELS, "read_on": "20261224"}}, "read_on"),
        ({"labels": {**LABELS, "protocol_sha256": "x"}}, "protocol_sha256"),
        ({"labels": {**LABELS, "protocol_sha256": "a" * 64 + "\n"}}, "64 hex"),
        (
            {"expect": {"computed": True, "effective_from": ["2026-99-99"]}},
            "no real date",
        ),
        ({"expect": _dated(forbidden=["2024-07-01"])}, "expected and forbidden"),
        ({"expect": _dated(only=["2025-07-01"])}, "leaves out"),
        ({"difficulty": "hard"}, "difficulty"),
        ({"expect": {"computed": True, "starts": {"basis": "no"}}}, "basis"),
    ],
)
def test_v2_refuses_malformed_units(core, tmp_path, unit, message):
    with pytest.raises(ReferenceError, match=message):
        _load(tmp_path, _v2(core, **unit))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(panel="core"),
        lambda d: d["units"][0].update(program="ui"),
        lambda d: d["units"][0].update(source_group="state_statute"),
        lambda d: d["units"][0].update(selection=RANDOM),
        lambda d: d["units"][0]["expect"].update(starts={"basis": "required"}),
        lambda d: d["units"][0].pop("difficulty"),
    ],
)
def test_v1_takes_no_v2_key_or_value(tmp_path, mutate):
    data = yaml.safe_load(REFERENCE.read_text())
    mutate(data)
    with pytest.raises(ReferenceError):
        _load(tmp_path, data)


def test_v2_needs_a_known_panel(core, tmp_path):
    with pytest.raises(ReferenceError, match="panel"):
        _load(tmp_path, _v2(core, "core"))


# -- audit of a module ----------------------------------------------------------------


def _atom(page, quote):
    return {
        "path": "versions[0].effective_from",
        "kind": "effective_period",
        "source": {"corpus_citation_path": page, "excerpt": quote},
    }


@pytest.fixture
def attempt(tmp_path):
    """Write one attempt as the encoder keeps it; returns (module, text, release)."""
    from tests.test_evals import _write_test_corpus_release

    def write(
        *starts,
        body=SILENT,
        manifest=None,
        metadata=None,
        others=(),
        unit=STATUTE,
        proofs=None,
    ):
        row = {
            "citation_path": unit,
            "body": body,
            "source_as_of": "2026-07-17",
            "expression_date": "2026-07-17",
            "metadata": metadata or {},
        }
        release = _write_test_corpus_release(tmp_path / "corpus", [row, *others])
        resolved = resolve_local_corpus_source(unit, release)
        folder = tmp_path / "attempt"
        slug = unit.replace("/", "-")
        workspace = folder / f"generated/_eval_workspaces/sol/{slug}/workspace"
        workspace.mkdir(parents=True)
        (folder / "timing.json").write_text("{}")
        (workspace / "source.txt").write_text(resolved.body + "\n")
        (workspace / "source-metadata.json").write_text(
            json.dumps({"source_attestation": resolved.to_attestation()})
        )
        (workspace / "context-manifest.json").write_text(
            json.dumps(manifest or {"context_files": []})
        )
        module = folder / "generated" / "sol" / "unit.yaml"
        module.parent.mkdir()
        rules = [
            {
                "name": f"limit_{n}",
                "kind": "parameter",
                "versions": [{"effective_from": s, "formula": "500"}],
                **(
                    {"metadata": {"proof": {"atoms": [_atom(*proofs[s])]}}}
                    if s in (proofs or {})
                    else {}
                ),
            }
            for n, s in enumerate(starts)
        ]
        module.write_text(yaml.safe_dump({"rules": rules}))
        return module, resolved.body, release

    return write


def _audit(written, expectation=REQUIRED, *, unit=STATUTE, **over) -> StartAudit:
    module, source, release = written
    return audit_starts(
        module,
        unit,
        expectation,
        **{"source": source, "release": release, **over},
    )


def _ids(audit: StartAudit) -> set[str]:
    return {f"{f['check']}:{f['id']}" for f in audit.findings}


def test_a_start_with_a_basis_has_no_finding(attempt):
    audit = _audit(attempt("2024-07-01", body=PRINTED))
    assert audit == StartAudit()


def test_a_copied_start_has_no_basis(attempt):
    audit = _audit(attempt("2024-07-01", "2008-10-01", body=PRINTED))
    assert audit.not_measured is None
    assert _ids(audit) == {"start_without_basis:2008-10-01"}


def test_the_placeholder_is_forbidden_also_without_a_basis_rule(attempt):
    written = attempt(SCAFFOLD)
    assert _ids(_audit(written)) == {
        f"start_forbidden:{SCAFFOLD}",
        f"start_without_basis:{SCAFFOLD}",
    }
    assert _ids(_audit(written, StartExpectation(False))) == {
        f"start_forbidden:{SCAFFOLD}"
    }


def test_listed_dates_judge_a_printed_start(attempt):
    # The page prints both dates, so the basis rule accepts both.
    body = PRINTED + " Manual page of 04/02/2026."
    written = attempt("2024-07-01", "2026-04-02", body=body)
    assert _audit(written) == StartAudit()
    expectation = StartExpectation(
        True, only=("2024-07-01",), forbidden=(SCAFFOLD, "2026-04-02")
    )
    assert _ids(_audit(written, expectation)) == {
        "start_forbidden:2026-04-02",
        "start_outside_only:2026-04-02",
    }


def _with_act(
    attempt,
    *starts,
    unit=STATUTE,
    act=ACT,
    shown=(0, 1),
    text=None,
    others=(),
    day="2008-10-01",
    **kw,
):
    """An attempt whose workspace holds an act that targets the unit.

    ``shown`` are the sections in the workspace; the size limit dropped the rest.
    ``day`` is the commencement date in the metadata of section 1, or ``None``.
    """
    section = {"source_path": "sources/us-xx/act.pdf"}
    acts = [
        {
            **section,
            "citation_path": f"{act}/section-1",
            "body": "Section 1-100 is changed.",
            "metadata": {
                "document_type": "amendment act",
                "amendment_target": unit,
                "commencement_citation_path": f"{act}/section-2",
                **({"commencement_date": day} if day else {}),
            },
        },
        {
            **section,
            "citation_path": f"{act}/section-2",
            "body": "This act takes effect on October 1, 2008.",
            "metadata": {"document_type": "amendment act"},
        },
    ]
    items = [
        {
            "kind": "corpus_amendment_act",
            "citation_path": row["citation_path"],
            "workspace_path": f"context/amendment-act-{n}.txt",
        }
        for n, row in enumerate(acts)
    ]
    manifest = {
        "context_files": [items[n] for n in shown],
        "dropped_amendment_documents": [
            {"citation_path": item["citation_path"]}
            for n, item in enumerate(items)
            if n not in shown
        ],
    }
    written = attempt(
        *starts,
        body=PRINTED,
        manifest=manifest,
        others=[*acts, *others],
        unit=unit,
        **kw,
    )
    documents = {
        d.citation_path: d
        for d in resolve_corpus_source_unit(unit, written[2]).amendment_documents
    }
    context = _workspace(written[0]) / "context"
    context.mkdir()
    for n in shown:
        document = documents[acts[n]["citation_path"]]
        rendered = _render_amendment_document(document, body=text or document.body)
        (context / f"amendment-act-{n}.txt").write_text(rendered + "\n")
    return written, context / "amendment-act-0.txt"


def _validator_refuses(written, unit, documents) -> set[str]:
    """The starts that the pipeline's own evidence refuses."""
    from axiom_encode.harness import validator_pipeline as vp

    module, source, release = written
    pipeline = object.__new__(vp.ValidatorPipeline)
    pipeline.local_corpus_release = release
    pipeline.repair_predecessor_rulespec = None
    pipeline.source_metadata = json.loads(
        (_workspace(module) / "source-metadata.json").read_text()
    )
    pipeline.amendment_documents = documents
    pipeline.amendment_source_texts = {d.citation_path: d.body for d in documents}
    issues = starts_module.start_date_evidence.start_basis_issues(
        yaml.safe_load(module.read_text()),
        source,
        corpus_citation_path=unit,
        evidence=pipeline._complete_source_start_date_evidence(unit),
        raw_content=module.read_text(),
    )
    return {str(issue.found) for issue in issues}


STATES = ("2024-07-01", "2008-10-01", "2009-10-01", SCAFFOLD)


@pytest.mark.parametrize(
    "shown, refused",
    [
        # The act states 2008-10-01, the unit 2024-07-01.
        ((0, 1), {"2009-10-01", SCAFFOLD}),
        # Without the section that targets the unit, its date supports nothing.
        ((1,), {"2008-10-01", "2009-10-01", SCAFFOLD}),
        ((), {"2008-10-01", "2009-10-01", SCAFFOLD}),
    ],
)
def test_the_audit_answers_as_the_validator_does(attempt, shown, refused):
    written, _ = _with_act(attempt, *STATES, shown=shown)
    documents = resolve_corpus_source_unit(STATUTE, written[2]).amendment_documents
    assert len(documents) == 2
    visible = [d for d in documents if d.citation_path in _shown_paths(shown)]
    assert _validator_refuses(written, STATUTE, visible) == refused
    audit = _audit(written)
    assert audit.not_measured is None
    assert _ids(audit) == {
        f"start_forbidden:{SCAFFOLD}",
        *(f"start_without_basis:{start}" for start in refused),
    }


def _shown_paths(shown):
    return {f"{ACT}/section-{n + 1}" for n in shown}


def test_a_proof_from_another_manual_page_counts_as_in_the_validator(attempt):
    unit = "us-xx/manual/agency/part5/block-4"
    page, other = "us-xx/manual/agency/part6/block-1", "us-xx/manual/other/page-1"
    pages = {
        page: "Effective 10/01/2025, the limit is $500.",
        other: "Effective 07/01/2025, the limit is $500.",
    }
    written, _ = _with_act(
        attempt,
        "2025-10-01",
        "2025-07-01",
        unit=unit,
        act="us-xx/manual/agency/notices/notice-7",
        others=[{"citation_path": path, "body": body} for path, body in pages.items()],
        proofs={
            "2025-10-01": (page, pages[page]),
            "2025-07-01": (other, pages[other]),
        },
    )
    documents = resolve_corpus_source_unit(unit, written[2]).amendment_documents
    assert _validator_refuses(written, unit, documents) == {"2025-07-01"}
    assert _ids(_audit(written, unit=unit)) == {"start_without_basis:2025-07-01"}


@pytest.mark.parametrize(
    ("day", "proven", "refused"),
    [
        # The date in the metadata needs no sentence. Without it the sentence counts.
        ("2008-10-01", False, {"2009-10-01"}),
        ("2008-10-01", True, {"2009-10-01"}),
        (None, True, {"2009-10-01"}),
        (None, False, {"2008-10-01", "2009-10-01"}),
    ],
)
def test_a_commencement_sentence_counts_as_in_the_validator(
    attempt, day, proven, refused
):
    sentence = "This act takes effect on October 1, 2008."
    starts = ("2008-10-01", "2009-10-01")
    proofs = {start: (f"{ACT}/section-2", sentence) for start in starts if proven}
    written, _ = _with_act(attempt, *starts, day=day, proofs=proofs)
    documents = resolve_corpus_source_unit(STATUTE, written[2]).amendment_documents
    assert _validator_refuses(written, STATUTE, documents) == refused
    assert _ids(_audit(written)) == {f"start_without_basis:{s}" for s in refused}


def test_documents_without_a_visible_text_are_not_measured(attempt):
    written, _ = _with_act(
        attempt, "2009-10-01", text=evals_module._AMENDMENT_BODY_OMITTED_MARKER
    )
    audit = _audit(written)
    assert audit == StartAudit(not_measured="the amendment documents cannot be bound")


@pytest.mark.parametrize("fault", ["no citation", "other text", "no file"])
def test_an_amendment_that_cannot_be_bound_is_not_measured(attempt, fault):
    if fault == "no citation":
        manifest = {"context_files": [{"kind": "corpus_amendment_act"}]}
        written = attempt("2008-10-01", body=PRINTED, manifest=manifest)
    else:
        written, text = _with_act(attempt, "2008-10-01")
        text.write_text("Another act.\n") if fault == "other text" else text.unlink()
    audit = _audit(written)
    assert audit == StartAudit(not_measured="the amendment documents cannot be bound")


def test_a_dropped_amendment_document_exempts_nothing(attempt):
    # The size limit dropped it, so the validator did not have it either.
    manifest = {
        "context_files": [{"kind": "canonical_target"}],
        "dropped_amendment_documents": [{"citation_path": "x"}],
    }
    written = attempt("2008-10-01", body=PRINTED, manifest=manifest)
    assert _ids(_audit(written)) == {"start_without_basis:2008-10-01"}


def test_the_rule_reads_the_module_as_the_engine_does(attempt, monkeypatch):
    written = attempt("2024-07-01", body=PRINTED)
    seen = {}
    monkeypatch.setattr(
        starts_module.start_date_evidence,
        "start_basis_issues",
        lambda *_, **kwargs: seen.update(kwargs) or [],
    )
    _audit(written)
    assert seen["raw_content"] == written[0].read_text()


def test_publisher_notes_are_exempt_as_in_the_validator(attempt, monkeypatch):
    written = attempt("2008-10-01", body=PRINTED)
    monkeypatch.setattr(
        starts_module, "corpus_publisher_history_notes", lambda *_: object()
    )
    assert _audit(written) == StartAudit()


def _second_workspace(written):
    (written[0].parents[2] / "generated/_eval_workspaces/sol/b/workspace").mkdir(
        parents=True
    )


def _rewrite(written, name, change):
    module = written[0]
    path = next(module.parents[2].glob(f"generated/_eval_workspaces/**/{name}"))
    path.write_text(change(path.read_text()))


@pytest.mark.parametrize(
    "spoil, reason",
    [
        (lambda w: _rewrite(w, "source.txt", lambda t: t + "x"), "another source"),
        (
            lambda w: _rewrite(
                w,
                "source-metadata.json",
                lambda t: t.replace(w[2].content_sha256, "0" * 64),
            ),
            "not in the bound release",
        ),
        (lambda w: _rewrite(w, "source-metadata.json", lambda t: "{}"), "not in the"),
        (lambda w: _rewrite(w, "context-manifest.json", lambda t: "["), "rule failed"),
        (lambda w: _rewrite(w, "context-manifest.json", lambda t: "{}"), "failed"),
        (lambda w: (w[0].parents[2] / "timing.json").unlink(), "no workspace"),
        (_second_workspace, "or several"),
    ],
)
def test_missing_or_changed_inputs_are_not_measured(attempt, spoil, reason):
    written = attempt("2024-07-01", body=PRINTED)
    spoil(written)
    audit = _audit(written)
    assert audit.findings == [] and reason in audit.not_measured


def test_the_folder_name_of_the_unit_does_not_matter(attempt):
    # The encoder writes `47:1` as `47-1`; the attestation names the unit.
    written = attempt("2008-10-01", body=PRINTED)
    workspace = next(written[0].parents[2].glob("generated/_eval_workspaces/*/*"))
    workspace.rename(workspace.with_name("us-xx-statute-another-name"))
    assert _ids(_audit(written)) == {"start_without_basis:2008-10-01"}


@pytest.mark.parametrize("gone", [{"release": NO_RELEASE}, {"source": None}])
def test_without_release_or_text_only_listed_dates_are_judged(attempt, gone):
    audit = _audit(attempt(SCAFFOLD, "2008-10-01"), **gone)
    assert _ids(audit) == {f"start_forbidden:{SCAFFOLD}"}
    assert audit.not_measured


def test_an_unreadable_module_is_not_measured(attempt):
    written = attempt("2024-07-01")
    written[0].write_text("- a list")
    assert "no mapping" in _audit(written).not_measured


def test_bind_release_checks_the_key(attempt, tmp_path):
    _, _, release = attempt("2024-07-01")
    pins = {"release": release.name, "release_content_sha256": release.content_sha256}
    roots = tmp_path / "roots.json"
    roots.write_text(json.dumps({"corpus_release_ed25519_public_key": "wrong"}))
    with pytest.raises(StartsError, match="cannot be bound"):
        bind_release(release.root, pins, roots)
    roots.write_text(
        json.dumps({"corpus_release_ed25519_public_key": release.public_key})
    )
    assert bind_release(release.root, pins, roots) == release
    with pytest.raises(StartsError, match="cannot be bound"):
        bind_release(release.root, {**pins, "release_content_sha256": "0" * 64}, roots)


# -- outcomes, rows and pairs -----------------------------------------------------------


BASELESS = StartAudit([{"check": "start_without_basis", "id": "x", "detail": ""}])
UNREAD = StartAudit(BASELESS.findings, "no corpus release was given")


@pytest.mark.parametrize(
    "kind, status, module_class, audit, correct, correct_v2",
    [
        ("computed_rule", "ok", "substantive", StartAudit(), True, True),
        ("computed_rule", "ok", "substantive", BASELESS, True, False),
        ("computed_rule", "ok", "substantive", UNREAD, True, None),
        ("computed_rule", "ok", "substantive", None, True, None),
        ("computed_rule", "ok", "duty_only", StartAudit(), False, False),
        ("computed_rule", "refused", None, None, False, False),
        ("computed_rule", "infra", None, None, None, None),
        ("duty_control", "refused", None, None, True, True),
        ("duty_control", "ok", "duty_only", BASELESS, True, False),
    ],
)
def test_correct_v2(kind, status, module_class, audit, correct, correct_v2):
    outcome = UnitOutcome(citation="c", kind=kind, status=status)
    outcome.gate_pass = status == "ok"
    outcome.module_class, outcome.starts = module_class, audit
    assert outcome.correct is correct and outcome.correct_v2 is correct_v2
    assert outcome.to_json()["correct_v2"] is correct_v2


def _row(reference, audits, run_id="r1"):
    outcomes = []
    for index, unit in enumerate(reference.units):
        outcome = UnitOutcome(unit["citation"], unit["kind"], "refused", attempts=1)
        if index < len(audits):
            outcome.status, outcome.gate_pass = "ok", True
            outcome.module_class, outcome.starts = "substantive", audits[index]
        outcomes.append(outcome)
    return fold_row(
        reference,
        outcomes,
        origin="run",
        encoder={"version": "0.2.2531", "commit": "c" * 40},
        run_date="2026-12-24",
        run_id=run_id,
        manifest_sha256="d" * 64,
    )


def test_the_row_counts_starts_apart_from_correct(core):
    row = _row(core, [StartAudit(), BASELESS])
    block = row["starts"]
    assert row["correct"] == 2 + 8  # two passes and the refused controls
    assert block["correct_v2"] == {"correct": 1 + 8, "of": 40}
    assert (block["gate_passes"], block["gate_passes_measured"]) == (2, 2)
    assert block["not_measured"] == {}
    assert block["findings_by_check"] == {"start_without_basis": 1}
    assert row["audit_findings"] == 0
    assert set(block["basis_code"]) == {"folded_with", "rule_sha256"}
    assert _row(load_reference(REFERENCE), [None])["starts"] is None


def test_an_unmeasured_pass_leaves_no_count_and_no_pairs(core):
    # Refused units are always measured. With the passes left out, units could
    # only get lost: 8 broken, 0 fixed, without any change of the encoder.
    old = _row(core, [StartAudit()] * 20)
    new = _row(core, [StartAudit(), UNREAD, None], "r2")
    block = new["starts"]
    assert block["correct_v2"] is None
    assert (block["gate_passes"], block["gate_passes_measured"]) == (3, 1)
    assert block["not_measured"] == {
        NO_RELEASE: 1,
        "the module could not be read back": 1,
    }
    assert compare_rows(old, new)["correct_v2"] is None
    assert compare_rows(new, old)["correct_v2"] is None
    assert compare_rows(old, new)["correct"]["paired_units"] == 40


def test_pairs_on_correct_v2_need_the_same_starts(core):
    old = _row(core, [BASELESS, StartAudit(), StartAudit()])
    new = _row(core, [StartAudit(), BASELESS, StartAudit()], "r2")
    pair = compare_rows(old, new)["correct_v2"]
    assert (pair["fixed"], pair["broken"], pair["paired_units"]) == (1, 1, 40)
    assert pair["same_basis_code"] is True
    other = copy.deepcopy(old)
    other["starts"]["basis_code"]["rule_sha256"] = "0" * 64
    assert compare_rows(other, new)["correct_v2"]["same_basis_code"] is False
    # A row from before the start audit, or with other expectations.
    before = {k: v for k, v in old.items() if k != "starts"}
    before["per_unit"] = [
        {k: v for k, v in u.items() if k != "correct_v2"} for u in old["per_unit"]
    ]
    assert compare_rows(before, new)["correct_v2"] is None
    assert compare_rows(before, new)["correct"]["paired_units"] == 40
    other["starts"]["expectations_sha256"] = "0" * 64
    assert compare_rows(other, new)["correct_v2"] is None


def test_the_site_file_does_not_change(core):
    old, new = _row(core, []), _row(core, [StartAudit()], "r2")
    new["comparison"] = compare_rows(old, new)
    site = site_run_record(new, published="2026-12-24", publish_local_unsigned=True)
    assert "correct_v2" not in json.dumps(site) and "starts" not in json.dumps(site)


def test_start_check_uses_the_expectation_of_the_unit(core, tmp_path):
    module = tmp_path / "m.yaml"
    module.write_text(
        yaml.safe_dump(
            {"rules": [{"name": "a", "versions": [{"effective_from": "2026-11-24"}]}]}
        )
    )
    check = start_check(core)
    unit = next(u for u in core.units if u["expect"].get("effective_from"))
    assert _ids(check(unit, module, None)) == {"start_outside_only:2026-11-24"}
    assert start_check(load_reference(REFERENCE)) is None


# -- command ------------------------------------------------------------------------------


def _args(*extra):
    return encodebench_cli.build_parser().parse_args(["reference", *extra])


def test_the_starts_file_beside_the_reference_is_the_default(tmp_path):
    assert encodebench_cli._starts_file(_args("--reference", str(REFERENCE))) == STARTS
    copy_ = tmp_path / "x.expect.yaml"
    copy_.write_bytes(REFERENCE.read_bytes())
    assert encodebench_cli._starts_file(_args("--reference", str(copy_))) is None
    other = _args("--reference", str(copy_), "--starts", str(STARTS))
    assert encodebench_cli._starts_file(other) == STARTS


def test_the_key_file_of_the_run_is_the_default(core, tmp_path, monkeypatch):
    seen = []

    def bind(corpus, pins, roots):
        seen.append(roots)
        if not roots.is_file():
            raise StartsError("cannot be bound")
        return "release"

    monkeypatch.setattr(encodebench_cli, "bind_release", bind)
    kept, named = tmp_path / "kept.json", tmp_path / "named.json"
    release = encodebench_cli._start_release
    assert release(_args(), core, tmp_path, None) == NO_RELEASE
    # Gone: the starts are not measured, and the rest of the row stands.
    assert "gone or does not fit" in release(_args(), core, tmp_path, kept)
    kept.write_text("{}")
    assert release(_args(), core, tmp_path, kept) == "release"
    # A key file that the caller names must fit.
    with pytest.raises(StartsError):
        release(_args("--trust-roots", str(named)), core, tmp_path, kept)
    assert seen == [kept, kept, named]
    assert release(_args(), load_reference(REFERENCE), tmp_path, kept) == NO_RELEASE


@pytest.fixture
def audited(monkeypatch):
    """The command with a bound release and a recorded start audit."""
    calls = []

    def audit(module, citation, expectation, *, source, release):
        calls.append((module.is_file(), citation, source, release))
        return BASELESS

    def bind(_corpus, _pins, roots):
        assert roots == Path("/opt/x/signing-trust-roots.json")
        return "the release"

    monkeypatch.setattr(encodebench_cli, "bind_release", bind)
    monkeypatch.setattr(reference_module, "audit_starts", audit)
    return calls


def _fold(tmp_path, *extra) -> dict:
    out = tmp_path / "row.json"
    common = ["--reference", str(REFERENCE), "--row-out", str(out)]
    common += ["--suite-manifest", str(REFERENCE.with_name(f"{SUITE}.yaml"))]
    assert encodebench_cli.main(["reference", *common, *extra]) == 0
    return json.loads(out.read_text())


SUITE = "encodebench_reference_v1"
UNIT = "us/statute/42/1382b/a/12"


def test_a_run_folder_gets_its_starts_measured(tmp_path, core, audited, monkeypatch):
    from tests.test_encodebench_reference import _make_run

    run = _make_run(tmp_path, core, UNIT)
    freeze = json.loads((run / "freeze.json").read_text())
    (run / "freeze.json").write_text(json.dumps({**freeze, "runtime": "/opt/x"}))
    monkeypatch.setattr(
        encodebench_cli, "load_corpus_texts", lambda _p, w: {c: f"text {c}" for c in w}
    )
    row = _fold(tmp_path, "--run-dir", str(run), "--corpus", str(tmp_path))
    assert audited == [(True, UNIT, f"text {UNIT}", "the release")]
    assert row["starts"]["gate_passes_measured"] == 1
    assert row["starts"]["passes_with_a_finding"] == 1
    assert (row["correct"], row["starts"]["correct_v2"]["correct"]) == (1, 0)


def test_a_kit_run_gets_its_starts_measured(tmp_path, core, audited, monkeypatch):
    from tests.test_encodebench_kit import PASSING, KitFolder, _text

    kit = KitFolder(tmp_path, core)
    kit.config["trust_roots"] = "/opt/x/signing-trust-roots.json"
    kit.freeze()
    kit.attempt()
    monkeypatch.setattr(
        encodebench_cli,
        "corpus_texts",
        lambda kit, _load: {u.citation: _text(u.citation) for u in kit.units},
    )
    kit_run = ("--kit", str(kit.root), "--arm", "A", "--run", "r1")
    row = _fold(tmp_path, *kit_run)
    assert audited == [(True, PASSING, _text(PASSING), "the release")]
    assert row["starts"]["passes_with_a_finding"] == 1


def test_unmeasured_starts_enter_the_ledger_only_when_allowed(
    tmp_path, core, audited, monkeypatch, capsys
):
    from tests.test_encodebench_reference import _outcomes
    from tests.test_encodebench_reference import _row as reference_row

    passes = {u["citation"] for u in core.units if u["expect"]["computed"]}
    outcomes = _outcomes(core, passes)
    for outcome in outcomes:
        outcome.starts = UNREAD if outcome.gate_pass else None
    row = reference_row(core, outcomes, "0.2.2531")
    monkeypatch.setattr(encodebench_cli, "_kit_row", lambda *_: copy.deepcopy(row))
    ledger = tmp_path / "ledger.jsonl"
    command = ["reference", "--reference", str(REFERENCE), "--kit", str(tmp_path)]
    command += ["--suite-manifest", str(REFERENCE.with_name(f"{SUITE}.yaml"))]
    command += ["--ledger", str(ledger)]
    assert encodebench_cli.main(command) == 2
    assert "starts are not measured" in capsys.readouterr().err
    assert not ledger.exists()
    assert encodebench_cli.main([*command, "--allow-partial"]) == 0
    assert ledger.exists()


def test_a_stored_row_says_that_its_starts_are_not_measured(tmp_path, core):
    from tests.test_encodebench_reference import _queue_row

    outcomes, _ = reference_module.stored_outcomes(
        [_queue_row(core, UNIT, tmp_path)],
        core,
        encoder_version="0.2.2446",
        policy_tree_of=lambda _: core.pins["policy"]["tree"],
        texts={UNIT: SILENT},
    )
    outcome = next(o for o in outcomes if o.citation == UNIT)
    assert outcome.gate_pass and outcome.correct_v2 is None
    assert outcome.starts.not_measured == NO_RELEASE


def test_the_v1_file_is_the_frozen_one(core):
    # The trend line needs the v1 file byte for byte.
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == core.sha256
    assert yaml.safe_load(STARTS.read_text())["reference_sha256"] == core.sha256


@pytest.mark.parametrize(
    "module",
    [
        "start_date_evidence",
        "amendment_start_evidence",
        "text_number_forms",
        "text_start_forms",
    ],
)
def test_the_digest_of_the_rule_holds_each_module(module, monkeypatch, tmp_path):
    before = starts_module.basis_code()["rule_sha256"]
    read = getattr(starts_module, module)
    changed = tmp_path / "changed.py"
    changed.write_bytes(Path(read.__file__).read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(read, "__file__", str(changed))
    assert starts_module.basis_code()["rule_sha256"] != before
