"""First-prompt rules for two refusals seen only after a failed attempt.

A unit in which the source reader finds no branch (for example a Taiwan
article written without paragraph labels) and a proof atom written as a YAML
flow mapping with an unquoted bracket path.
"""

from __future__ import annotations

import hashlib

import yaml

from axiom_encode.harness import evals
from axiom_encode.harness.evals import _format_branchless_unit_deferral_guidance
from axiom_encode.harness.source_completeness import recognize_source_structure


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _guidance(text, path, *, complete_source_unit, attested="same"):
    """The guidance for a workspace text that is byte-equal to the attested body."""
    return _format_branchless_unit_deferral_guidance(
        text,
        path,
        complete_source_unit=complete_source_unit,
        resolved_text_sha256=_sha(text) if attested == "same" else attested,
    )


UNLABELLED = (
    "納稅義務人之所得達一定金額者，應依本條規定計算基本稅額。\n"
    "前項規定之施行細則，由主管機關定之。\n"
)
LABELLED = "(a) A household is eligible.\n(b) The agency shall issue rules.\n"


def test_unit_without_branch_labels_gets_the_guidance():
    assert (
        recognize_source_structure(
            UNLABELLED, corpus_citation_path="tw/statute/j0040051/10-1"
        )
        == ()
    )
    text = _guidance(UNLABELLED, "tw/statute/j0040051/10-1", complete_source_unit=True)
    assert "finds no branch labels in this source unit" in text
    assert "needs no `module.deferred_outputs` entry" in text
    assert "unit-root entry defers every paragraph" in text


def test_unit_with_branch_labels_gets_nothing():
    path = "us/regulation/7/273/2"
    assert recognize_source_structure(LABELLED, corpus_citation_path=path)
    assert _guidance(LABELLED, path, complete_source_unit=True) == ""


def test_no_guidance_outside_complete_source_mode_or_without_a_path():
    assert (
        _guidance(UNLABELLED, "tw/statute/j0040051/10-1", complete_source_unit=False)
        == ""
    )
    assert _guidance(UNLABELLED, None, complete_source_unit=True) == ""
    assert (
        _guidance("  \n", "tw/statute/j0040051/10-1", complete_source_unit=True) == ""
    )


def test_no_guidance_when_the_subparagraph_checklist_lists_items(monkeypatch):
    from axiom_encode.harness import validator_pipeline

    monkeypatch.setattr(
        validator_pipeline,
        "_high_signal_top_level_subparagraphs",
        lambda text: [("1", "text")],
    )
    assert (
        _guidance(UNLABELLED, "tw/statute/j0040051/10-1", complete_source_unit=True)
        == ""
    )


def test_guidance_wording_matches_the_refusal_note():
    """The first prompt and the refusal say the same thing about such a unit."""
    from axiom_encode.harness.source_completeness import _unread_deferral_branch_note

    note = _unread_deferral_branch_note(("9",), ())
    text = _guidance(UNLABELLED, "tw/statute/j0040051/10-1", complete_source_unit=True)
    for phrase in (
        "needs no `module.deferred_outputs` entry",
        "a unit-root entry defers every paragraph",
        "only directs an authority to issue",
    ):
        assert phrase in note.replace("\n", " ") and phrase in text


def test_rendered_prompt_requires_block_style_proof_atoms(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("The annual allowance is 100.\n")
    workspace = evals.EvalWorkspace(tmp_path, source, tmp_path / "manifest.json")
    prompt = evals._build_eval_prompt(
        "uk/statute/2020/1/section/1",
        "cold",
        workspace,
        [],
        "statutes/2020/1/1.yaml",
        include_tests=True,
        runner_backend="openai",
    )
    assert "Write every `metadata.proof.atoms` entry in YAML block style" in prompt
    assert "(`- {path: ..., kind: ...}`)" in prompt
    assert "inside `{...}` is a YAML" in prompt
    assert "Ellipsis" not in prompt


def test_the_flow_form_the_rule_names_is_a_yaml_error_and_block_form_parses():
    flow = "atoms:\n  - {path: versions[0].formula, kind: amount}\n"
    try:
        yaml.safe_load(flow)
    except yaml.YAMLError as error:
        assert "expected ',' or '}', but got '['" in str(error)
    else:  # pragma: no cover
        raise AssertionError("the flow form parsed")
    block = "atoms:\n  - path: versions[0].formula\n    kind: amount\n"
    assert yaml.safe_load(block) == {
        "atoms": [{"path": "versions[0].formula", "kind": "amount"}]
    }


def _complete_source_prompt(tmp_path, citation, text, *, complete=True, attest=True):
    source = tmp_path / "source.txt"
    source.write_text(text)
    workspace = evals.EvalWorkspace(
        tmp_path,
        source,
        tmp_path / "manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": citation,
                "source_sha256": "f" * 64,  # the stored parent body; not the unit text
                "resolved_text_sha256": _sha(text) if attest else "0" * 64,
            }
        },
    )
    return evals._build_eval_prompt(
        citation,
        "cold",
        workspace,
        [],
        "statutes/x/1.yaml",
        include_tests=True,
        runner_backend="openai",
        require_complete_source_unit=complete,
    )


MARK = "finds no branch labels in this source unit"


def test_built_prompt_carries_the_guidance_for_an_unlabelled_statute(tmp_path):
    prompt = _complete_source_prompt(tmp_path, "tw/statute/j0040051/10-1", UNLABELLED)
    assert prompt.count(MARK) == 1


def test_built_prompt_omits_it_outside_complete_source_mode(tmp_path):
    prompt = _complete_source_prompt(
        tmp_path, "tw/statute/j0040051/10-1", UNLABELLED, complete=False
    )
    assert MARK not in prompt


def test_built_prompt_omits_it_for_a_labelled_unit(tmp_path):
    prompt = _complete_source_prompt(tmp_path, "us/regulation/7/273/2", LABELLED)
    assert MARK not in prompt


def test_manual_form_and_guidance_units_get_no_guidance(tmp_path):
    """A `policies/` target keeps its partial-output deferrals (review round 1)."""
    text = "Count public transport fares. The mileage amount is set elsewhere.\n"
    for citation in (
        "us-az/manual/des/faa5/na-medical-expenses-and-deduction/block-10",
        "us/guidance/usda/fns/snap-fy2026-cola/page-1",
        "us/form/irs/1040/line-1",
    ):
        assert _guidance(text, citation, complete_source_unit=True) == ""
    prompt = _complete_source_prompt(
        tmp_path,
        "us-az/manual/des/faa5/na-medical-expenses-and-deduction/block-10",
        text,
    )
    assert MARK not in prompt


def test_leading_whitespace_does_not_hide_a_branch_label():
    """The check strips the body first; so does the guidance (review round 2)."""
    for lead in ("\u00a0", "\f", "  \n"):
        text = lead + "(a) Repealed."
        assert recognize_source_structure(
            text.strip(), corpus_citation_path="us/statute/26/1"
        )
        assert _guidance(text, "us/statute/26/1", complete_source_unit=True) == ""


def test_regulation_units_get_the_guidance_and_the_reader_gets_the_citation(
    monkeypatch,
):
    text = _guidance(UNLABELLED, "tw/regulation/j0040062/9", complete_source_unit=True)
    assert "an entry whose `output` path adds a paragraph" in text
    assert "only when the whole unit waits on an external dependency" in text
    seen = {}

    def reader(source_text, *, corpus_citation_path=""):
        seen["path"] = corpus_citation_path
        return ()

    monkeypatch.setattr(evals, "recognize_source_structure", reader)
    _guidance(UNLABELLED, "tw/regulation/j0040062/9", complete_source_unit=True)
    assert seen == {"path": "tw/regulation/j0040062/9"}


def test_no_guidance_when_the_text_is_not_the_attested_body(tmp_path):
    """Review round 3: a body with bare carriage returns is normalised for the
    prompt, and the two readers can then disagree. Say nothing in that case."""
    raw = "(a) omitted\r(b) omitted"
    shown = raw.replace("\r", "\n")
    assert (
        _guidance(
            shown, "us/statute/26/1", complete_source_unit=True, attested=_sha(raw)
        )
        == ""
    )
    for attested in (None, "", "0" * 64):
        assert (
            _guidance(
                UNLABELLED,
                "tw/statute/j0040051/10-1",
                complete_source_unit=True,
                attested=attested,
            )
            == ""
        )
    prompt = _complete_source_prompt(
        tmp_path, "tw/statute/j0040051/10-1", UNLABELLED, attest=False
    )
    assert MARK not in prompt


def test_guidance_does_not_depend_on_the_backend_or_the_jurisdiction(tmp_path):
    for index, citation in enumerate(("tw/statute/j0040051/10-1", "us/statute/26/1")):
        root = tmp_path / str(index)
        root.mkdir()
        assert MARK in _complete_source_prompt(root, citation, UNLABELLED)
    source = tmp_path / "source.txt"
    source.write_text(UNLABELLED)
    workspace = evals.EvalWorkspace(
        tmp_path,
        source,
        tmp_path / "manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": "tw/statute/j0040051/10-1",
                "source_sha256": "f" * 64,
                "resolved_text_sha256": _sha(UNLABELLED),
            }
        },
    )
    for backend in ("openai", "codex", "claude"):
        prompt = evals._build_eval_prompt(
            "tw/statute/j0040051/10-1",
            "cold",
            workspace,
            [],
            "statutes/x/1.yaml",
            include_tests=True,
            runner_backend=backend,
            require_complete_source_unit=True,
        )
        assert MARK in prompt, backend
        assert STATIC_RULE in prompt, backend
    repair = evals._build_eval_prompt(
        "tw/statute/j0040051/10-1",
        "cold",
        workspace,
        [],
        "statutes/x/1.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=True,
        validation_retry_feedback=("yaml parse error at line 67",),
        validation_retry_candidate=evals.ValidationRetryCandidate(
            "rules: []", "cases: []"
        ),
    )
    assert STATIC_RULE in repair


STATIC_RULE = "Write every `metadata.proof.atoms` entry in YAML block style"


def test_a_resolved_slice_of_a_larger_stored_body_still_gets_the_guidance(tmp_path):
    """Review round 4: the guard compares the unit text, not the parent body."""
    prompt = _complete_source_prompt(tmp_path, "tw/statute/j0040051/10-1", UNLABELLED)
    assert MARK in prompt


def test_a_label_after_the_first_line_suppresses_the_guidance(monkeypatch):
    """The reader gets the whole stripped body, not its first line."""
    text = "Title\n(a) Repealed."
    assert _guidance(text, "us/statute/26/1", complete_source_unit=True) == ""
    seen = {}

    def reader(source_text, *, corpus_citation_path=""):
        seen["text"] = source_text
        return ()

    monkeypatch.setattr(evals, "recognize_source_structure", reader)
    _guidance("  " + text + "\n", "us/statute/26/1", complete_source_unit=True)
    assert seen == {"text": text}


def test_the_unit_root_sentence_keeps_its_two_restrictions():
    text = _guidance(UNLABELLED, "tw/statute/j0040051/10-1", complete_source_unit=True)
    assert (
        "only when the whole unit waits on an external dependency that the "
        "source text cites" in text
    )
