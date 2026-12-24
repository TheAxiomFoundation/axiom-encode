"""Pages of the pinned release that an encode is given by citation.

These tests pin five things: the text of a page comes from the release and
from nothing else, every refusal is before a model call, the encoder and each
review of the candidate read the same text, the recorded digest is compared
with the release, and a run without the option is what it was before.
"""

import hashlib
import json
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.harness import context_citations as cc
from axiom_encode.harness import evals
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.start_date_evidence import start_basis_issues
from axiom_encode.harness.validator_pipeline import (
    ValidatorPipeline,
    _authoritative_corpus_scope,
)
from tests.eval_evidence_fixtures import install_test_eval_evidence_keys
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_cli import _write_active_corpus_row
from tests.test_corpus_attestation_carry import _write_rows
from tests.test_encode_review_finding_apply import (
    BASE_CASES,
    BASE_RULESPEC,
    CITATION_PATH,
    _rulespec_with_summary,
    run_encode_apply,  # noqa: F401 - a pytest fixture
)
from tests.test_evals import _canonical_rulespec_content_root
from tests.test_generalist_review_promotion import _Promotion
from tests.test_review_record_calls import reply, run_create, source_for
from tests.test_start_date_basis import evidence
from tests.test_start_date_basis import module as dated_module
from tests.test_surrounding_context import _reviewer, _workspace_files

SCOPE = ("us-az", "manual", "2026-01-01-faa")
UNIT_PAGE = "us-az/manual/des/faa5/categorical"
UNIT = f"{UNIT_PAGE}/block-2"
UNIT_TEXT = "Gross income does not exceed 200% of the poverty level."
OLD = "us-az/manual/des/faa6/old-standard/block-1"
OLD_TEXT = "Effective 10/01/2025 the limit is 185% of the poverty level."
TENTH = f"{OLD}0"
TENTH_TEXT = "The limit of the tenth block is 165% of the poverty level."
NEW = "us-az/manual/des/faa6/new-standard/block-1"
NEW_TEXT = "Effective 03/01/2026 the limit is 200% of the poverty level."
EMPTY = "us-az/manual/des/faa6/empty/block-1"
LONG = "us-az/manual/des/faa6/long/block-1"
STATUTE = ("us-az", "statute", "2026-01-01-ars")
SECTION = "us-az/statute/46-299"
SECTION_TEXT = "(a) The first case is 10 dollars.\n\n(b) The second case is 20 dollars."


def _release(root: Path, old_text: str = OLD_TEXT):
    corpus = root / "axiom-corpus"
    rows = [
        {"citation_path": UNIT_PAGE, "body": "", "heading": "Categorical"},
        {"citation_path": f"{UNIT_PAGE}/block-1", "body": "For all units."},
        {"citation_path": UNIT, "body": UNIT_TEXT},
        {"citation_path": OLD, "body": old_text, "heading": "Old standard"},
        {"citation_path": TENTH, "body": TENTH_TEXT},
        {"citation_path": NEW, "body": NEW_TEXT},
        {"citation_path": EMPTY, "body": "", "heading": "No text"},
        {"citation_path": LONG, "body": "a" * sc.PAGE_BLOCK_TEXT_LIMIT},
    ]
    _write_rows(corpus, SCOPE, rows)
    _write_rows(corpus, STATUTE, [{"citation_path": SECTION, "body": SECTION_TEXT}])
    return bind_test_corpus_release(corpus, "context-pages-test", [SCOPE, STATUTE])


def _given(release, *citations, unit=UNIT, documents=()):
    source_unit = evals.resolve_corpus_source_unit(unit, release)
    source_unit = evals.replace(source_unit, amendment_documents=tuple(documents))
    context = sc.surrounding_context(unit, release)
    return cc.given_pages(citations, source_unit, context, release)


def _module(*atoms: tuple[str, str]) -> str:
    lines = [
        "format: rulespec/v1",
        "module:",
        "  source_verification:",
        f"    corpus_citation_path: {UNIT}",
        "rules:",
        "  - name: limit_rate",
        "    kind: parameter",
        "    dtype: Rate",
        "    metadata:",
        "      proof:",
        "        atoms:",
    ]
    for path, excerpt in atoms:
        lines += [
            "          - path: versions[0].formula",
            "            kind: amount",
            "            source:",
            f"              corpus_citation_path: {path}",
            f"              excerpt: '{excerpt}'",
        ]
    lines += [
        "    versions:",
        "      - effective_from: '2026-03-01'",
        "        formula: '2.00'",
    ]
    return "\n".join(lines) + "\n"


def _run(tmp_path, release, monkeypatch, **options):
    """One encode without a model: its prompt call and its evaluation call."""

    install_test_eval_evidence_keys(monkeypatch)
    response = evals.EvalPromptResponse(
        text=f"=== FILE: block-2.yaml ===\n{_module((UNIT, UNIT_TEXT))}"
        "=== FILE: block-2.test.yaml ===\n[]\n",
        duration_ms=1,
        trace={},
    )
    prompt_eval = Mock(return_value=response)
    evaluate = Mock(return_value=None)
    monkeypatch.setattr(evals, "_run_prompt_eval", prompt_eval)
    monkeypatch.setattr(evals, "evaluate_artifact", evaluate)
    try:
        [result] = evals.run_model_eval(
            citations=[UNIT],
            runner_specs=["codex:gpt-5.4"],
            output_root=tmp_path / "out",
            policy_path=_canonical_rulespec_content_root(tmp_path, "us-az"),
            runtime_axiom_rules_path=tmp_path / "axiom-rules-engine",
            corpus_release=release,
            mode="cold",
            include_tests=True,
            **options,
        )
    except cc.ContextCitationError:
        prompt_eval.assert_not_called()
        raise
    workspace, prompt = prompt_eval.call_args.args[1:]
    return types.SimpleNamespace(
        files=_workspace_files(workspace.root),
        root=workspace.root,
        prompt=str(prompt),
        result=result,
        evaluated=evaluate.call_args.kwargs,
        evaluations=evaluate.call_args_list,
    )


# -- refusals -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("citation", "reason"),
    [
        ("us-az/manual/des/faa6/unknown/block-1", "not in the pinned corpus release"),
        # An operator file path is no citation path, also when the file exists.
        ("{file}", "not in the pinned corpus release"),
        ("pages/limit.txt", "not in the pinned corpus release"),
        ("us-az/manual/../../limit.txt", "not in the pinned corpus release"),
        ("us-az/manual/des/limit.txt", "not in the pinned corpus release"),
        (f" {OLD}", "not in the pinned corpus release"),
        (f"/{OLD}", "not in the pinned corpus release"),
        ("", "not in the pinned corpus release"),
        (UNIT, "is this unit, contains it, or is a part of it"),
        (UNIT_PAGE, "is this unit, contains it, or is a part of it"),
        (f"{UNIT_PAGE}/block-1", "is text around the unit"),
        (EMPTY, "not in the pinned corpus release"),
        (LONG, "characters (limit 40000)"),
    ],
)
def test_a_page_that_cannot_be_given_is_refused_before_a_model_call(
    tmp_path, monkeypatch, citation, reason
):
    release = _release(tmp_path)
    file = tmp_path / "limit.txt"
    file.write_text(OLD_TEXT)
    citation = citation.replace("{file}", str(file))
    with pytest.raises(cc.ContextCitationError) as refusal:
        _run(tmp_path, release, monkeypatch, context_citations=(citation,))
    assert reason in str(refusal.value)


def test_a_page_with_whitespace_only_is_refused(tmp_path):
    release = _release(tmp_path, old_text=" \n")
    with pytest.raises(cc.ContextCitationError):
        _given(release, OLD)
    blank = types.SimpleNamespace(body=" \n", requested=OLD)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cc, "resolve_local_corpus_source", lambda *_: blank)
        with pytest.raises(cc.ContextCitationError, match="has no text"):
            _given(release, OLD)


def test_a_repeated_or_overlapping_page_is_refused(tmp_path):
    release = _release(tmp_path)
    for pages in ((OLD, OLD), (OLD, NEW, OLD), (SECTION, f"{SECTION}/a")):
        with pytest.raises(cc.ContextCitationError, match="given twice, or overlaps"):
            _given(release, *pages)
    assert [page.citation_path for page in _given(release, NEW, OLD)] == [NEW, OLD]


def test_a_part_of_the_unit_and_its_stored_parent_are_refused(tmp_path):
    release = _release(tmp_path)
    for unit, page in (
        (SECTION, f"{SECTION}/a"),
        (f"{SECTION}/a", SECTION),
        (f"{SECTION}/a", f"{SECTION}/a"),
    ):
        with pytest.raises(cc.ContextCitationError, match="is this unit"):
            _given(release, page, unit=unit)
    # A sibling paragraph is another page, with its own text and path only.
    [page] = _given(release, f"{SECTION}/b", unit=f"{SECTION}/a")
    assert page.citation_path == f"{SECTION}/b"
    assert "20 dollars" in page.body and "10 dollars" not in page.body


def test_overlap_is_decided_by_whole_path_segments():
    assert cc.overlaps("us/statute/7/2014", "us/statute/7/2014/e")
    assert cc.overlaps("us/statute/7/2014/e", "us/statute/7/2014")
    assert not cc.overlaps("us/statute/7/2014", "us/statute/7/20145")
    assert not cc.overlaps("us/statute/7/2014/e", "us/statute/7/2014/d")


def test_an_amendment_document_that_the_encode_gets_is_refused(tmp_path):
    release = _release(tmp_path)
    document = evals.CorpusAmendmentDocument(
        citation_path=OLD, title="", expression_date=None, metadata={}, body=OLD_TEXT
    )
    with pytest.raises(cc.ContextCitationError, match="amendment document"):
        _given(release, OLD, documents=[document])
    # A part of the document, and a page that contains it.
    for path, page in ((SECTION, f"{SECTION}/a"), (f"{SECTION}/a", SECTION)):
        document = evals.replace(document, citation_path=path)
        with pytest.raises(cc.ContextCitationError, match="amendment document"):
            _given(release, page, documents=[document])


def test_the_limit_counts_all_pages_and_the_text_around_the_unit(tmp_path):
    room = sc.PAGE_BLOCK_TEXT_LIMIT
    [old] = _given(_release(tmp_path), OLD)

    def page(size):
        return types.SimpleNamespace(citation_path=OLD, body="a" * size)

    around = sc.SurroundingContext(ancestors=(sc.AncestorText("us/x", ("b" * 100,)),))
    cc._require_room([page(room)], sc.SurroundingContext())
    cc._require_room([page(room - len(around.text))], around)
    for pages, context in (
        ([page(room + 1)], sc.SurroundingContext()),
        ([page(room), old], sc.SurroundingContext()),
        ([page(room - len(around.text) + 1)], around),
    ):
        with pytest.raises(cc.ContextCitationError, match="limit"):
            cc._require_room(pages, context)


# -- the encoder and the encode's own review ----------------------------------


def test_the_encoder_gets_the_page_text_of_the_release(tmp_path, monkeypatch):
    release = _release(tmp_path)
    run = _run(tmp_path, release, monkeypatch, context_citations=(OLD, NEW))

    assert run.files["source.txt"].decode() == UNIT_TEXT
    assert OLD_TEXT in run.prompt and NEW_TEXT in run.prompt
    assert f"--- {OLD} ---\n[heading: Old standard]\n{OLD_TEXT}" in run.prompt
    assert run.prompt.index("=== END SOURCE.TXT ===") < run.prompt.index(OLD_TEXT)
    assert "`corpus_citation_path` set to that" in run.prompt
    assert (
        "Do not defer a rule, and do not require an import, only because its value"
        in (run.prompt)
    )

    manifest = json.loads(run.files["context-manifest.json"])
    record = manifest[cc.MANIFEST_KEY]
    file = run.files[cc.CONTEXT_PAGES_FILE_NAME]
    assert record["file"] == cc.CONTEXT_PAGES_FILE_NAME
    assert record["sha256"] == hashlib.sha256(file).hexdigest()
    assert record["corpus_release"] == {
        "name": release.name,
        "content_sha256": release.content_sha256,
        "selector_sha256": release.selector_sha256,
    }
    assert [
        (page["corpus_citation_path"], page["row"]["citation_path"])
        for page in record["pages"]
    ] == [(OLD, OLD), (NEW, NEW)]
    assert (
        record["pages"][0]["text_sha256"]
        == hashlib.sha256(OLD_TEXT.encode()).hexdigest()
    )
    # The pages are no part of the text around the unit, nor of its identity.
    assert manifest["surrounding_context"].keys() == {"file", "sha256", "page_blocks"}
    assert (
        run.result.source_attestation["resolved_text_sha256"]
        == hashlib.sha256(UNIT_TEXT.encode()).hexdigest()
    )
    # The evaluation, and so its reviewer, gets the pages that the encoder got.
    assert [page.body for page in run.evaluated["context_pages"]] == [
        OLD_TEXT,
        NEW_TEXT,
    ]


def test_without_the_option_the_encode_is_byte_identical(tmp_path, monkeypatch):
    release = _release(tmp_path)
    plain = _run(tmp_path, release, monkeypatch)
    with_page = _run(tmp_path, release, monkeypatch, context_citations=(OLD,))

    assert "context_pages" not in plain.evaluated
    assert cc.CONTEXT_PAGES_FILE_NAME not in plain.files
    assert cc.MANIFEST_KEY not in json.loads(plain.files["context-manifest.json"])
    assert "ontext page" not in plain.prompt
    # Taking the two added parts out of the other prompt gives the plain prompt.
    section = cc.encoder_guidance(
        cc.with_pages(sc.SurroundingContext(), _given(release, OLD))
    )
    line = (
        "\n- The context pages below are also legal evidence, under the conditions"
        "\n  that their section states."
    )
    assert with_page.prompt.count(section) == with_page.prompt.count(line) == 1
    assert with_page.prompt.replace(section, "").replace(line, "") == plain.prompt
    added = with_page.files.keys() - plain.files.keys()
    assert added == {cc.CONTEXT_PAGES_FILE_NAME}


def test_the_pages_count_in_the_context_budget(tmp_path, monkeypatch):
    release = _release(tmp_path)
    budget = Mock(side_effect=evals._enforce_eval_context_budget)
    monkeypatch.setattr(evals, "_enforce_eval_context_budget", budget)
    _run(tmp_path, release, monkeypatch)
    run = _run(tmp_path, release, monkeypatch, context_citations=(OLD,))
    plain, with_page = (call.kwargs for call in budget.call_args_list)
    text = run.files[cc.CONTEXT_PAGES_FILE_NAME].decode()
    for key, more in (("required_input_files", 1), ("required_input_chars", len(text))):
        assert with_page[key] - plain[key] == more


def test_a_unit_with_nothing_around_it_keeps_its_manifest_without_that_key(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sc, "surrounding_context", lambda *_: sc.SurroundingContext())
    run = _run(tmp_path, _release(tmp_path), monkeypatch, context_citations=(OLD,))
    manifest = json.loads(run.files["context-manifest.json"])
    assert "surrounding_context" not in manifest
    assert cc.MANIFEST_KEY in manifest


@pytest.mark.parametrize("given", [True, False])
def test_the_eval_review_reads_the_given_pages(tmp_path, monkeypatch, given):
    release = _release(tmp_path)
    seen = _reviewer(monkeypatch, tmp_path)
    ok = types.SimpleNamespace(passed=True, issues=[], error=None, details={})
    monkeypatch.setattr(ValidatorPipeline, "_run_compile_check", lambda *_a, **_k: ok)
    monkeypatch.setattr(ValidatorPipeline, "_run_ci", lambda *_a, **_k: ok)
    root = _canonical_rulespec_content_root(tmp_path / "policy", "us-az")
    rulespec = root / "policies" / "des" / "block-2.yaml"
    rulespec.parent.mkdir(parents=True)
    rulespec.write_text("format: rulespec/v1\nrules: []\n")
    evals._evaluate_generated_artifact_with_repairs(
        rulespec_file=rulespec,
        policy_repo_root=root,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        source_text=UNIT_TEXT,
        local_corpus_release=release,
        source_citation_path=UNIT,
        **({"context_pages": _given(release, OLD)} if given else {}),
    )
    [source] = seen
    assert source.text == UNIT_TEXT
    assert (OLD_TEXT in source.context_after) is given
    assert ("Context pages:" in source.context_after) is given


def _artifact(tmp_path, value, *atoms):
    root = _canonical_rulespec_content_root(tmp_path / "policy", "us-az")
    rulespec = root / "policies" / "des" / "faa5" / "categorical" / "block-2.yaml"
    rulespec.parent.mkdir(parents=True)
    rulespec.write_text(_module(*atoms).replace("'2.00'", f"'{value}'"))
    return root, rulespec


def _ungrounded(issues):
    return [issue for issue in issues if "Ungrounded generated numeric" in issue]


@pytest.mark.parametrize(
    ("value", "quotes", "given", "grounded"),
    [
        ("1.85", [(OLD, OLD_TEXT)], [OLD], True),
        ("1.85", [(OLD, OLD_TEXT)], [NEW, OLD], True),
        ("2.00", [], [OLD], True),
        # No atom quotes the page that states the number.
        ("1.85", [], [OLD], False),
        # The atom quotes another given page than the one with the number.
        ("1.85", [(NEW, NEW_TEXT)], [OLD, NEW], False),
        # The atom gives the text of the page under the path of another page.
        ("1.85", [(NEW, OLD_TEXT)], [OLD, NEW], False),
        # The page states the number and is quoted, but the encode did not get it.
        ("1.85", [(OLD, OLD_TEXT)], [NEW], False),
        ("1.85", [(OLD, OLD_TEXT)], [], False),
        # block-10 is no part of block-1.
        ("1.65", [(TENTH, TENTH_TEXT)], [TENTH], True),
        ("1.65", [(TENTH, TENTH_TEXT)], [OLD], False),
        # A number that no text states.
        ("1.95", [(OLD, OLD_TEXT)], [OLD], False),
    ],
)
def test_a_number_of_a_page_counts_only_with_a_quote_of_that_given_page(
    tmp_path, value, quotes, given, grounded
):
    release = _release(tmp_path)
    root, rulespec = _artifact(tmp_path, value, (UNIT, UNIT_TEXT), *quotes)
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        local_corpus_release=release,
        source_text=UNIT_TEXT,
        source_citation_path=UNIT,
        context_page_paths=given,
    )
    with _authoritative_corpus_scope(release):
        issues = pipeline._run_ci(rulespec).issues
    assert (not _ungrounded(issues)) is grounded


@pytest.mark.parametrize("given", [True, False])
def test_the_evaluation_grounds_a_number_of_a_given_page(tmp_path, monkeypatch, given):
    release = _release(tmp_path)
    _reviewer(monkeypatch, tmp_path)
    ok = types.SimpleNamespace(passed=True, issues=[], error=None, details={})
    monkeypatch.setattr(ValidatorPipeline, "_run_compile_check", lambda *_a, **_k: ok)
    root, rulespec = _artifact(tmp_path, "1.85", (UNIT, UNIT_TEXT), (OLD, OLD_TEXT))
    metrics = evals._evaluate_generated_artifact_with_repairs(
        rulespec_file=rulespec,
        policy_repo_root=root,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        source_text=UNIT_TEXT,
        local_corpus_release=release,
        source_citation_path=UNIT,
        **({"context_pages": _given(release, OLD)} if given else {}),
    )
    assert (not _ungrounded(metrics.ci_issues)) is given


def test_the_check_of_a_retained_candidate_gets_the_given_pages(tmp_path, monkeypatch):
    """Else a retry whose candidate uses a page is refused and encoded again."""

    monkeypatch.setattr(
        evals,
        "_rebind_retained_candidate_proof_import_hashes",
        lambda **_kwargs: ["a rebound hash"],
    )
    candidate = evals.ValidationRetryCandidate(
        rulespec=_module((UNIT, UNIT_TEXT), (OLD, OLD_TEXT)), tests="[]\n"
    )
    run = _run(
        tmp_path,
        _release(tmp_path),
        monkeypatch,
        context_citations=(OLD,),
        validation_retry_candidate=candidate,
        accept_valid_retry_candidate=True,
    )
    assert [
        [page.citation_path for page in call.kwargs["context_pages"]]
        for call in run.evaluations
    ] == [[OLD]] * 3


# -- reviews that hold the candidate only -------------------------------------


def _review_context(release, *atoms, given=()):
    attestation = {"requested_corpus_citation_path": UNIT}
    return cli._review_surrounding_context(
        attestation, release, rulespec=_module(*atoms).encode(), given=given
    )


def test_a_later_review_gets_each_page_that_the_candidate_quotes(tmp_path):
    release = _release(tmp_path)
    context = _review_context(release, (UNIT, UNIT_TEXT), (OLD, OLD_TEXT))
    review = evals.generalist_review_source(UNIT_TEXT, surrounding_context=context)
    assert OLD_TEXT in review.context_after
    assert NEW_TEXT not in review.context_after

    # A given page is shown also when the candidate does not quote it, and once.
    pages = _given(release, OLD, NEW)
    context = _review_context(release, (UNIT, UNIT_TEXT), (OLD, OLD_TEXT), given=pages)
    assert context.cited_pages == pages


def test_a_candidate_that_quotes_its_own_page_only_is_reviewed_as_before(tmp_path):
    release = _release(tmp_path)
    context = _review_context(
        release, (UNIT, UNIT_TEXT), (f"{UNIT_PAGE}/block-1", "For all units.")
    )
    assert context == sc.surrounding_context(UNIT, release)
    assert cc.reviewer_guidance(context) == ""


@pytest.mark.parametrize("path", [LONG, "us-az/manual/des/faa6/unknown/block-1"])
def test_a_later_review_that_cannot_show_a_quoted_page_is_refused(tmp_path, path):
    with pytest.raises(cc.ContextCitationError):
        _review_context(_release(tmp_path), (UNIT, UNIT_TEXT), (path, "a"))


def test_a_quoted_amendment_document_is_not_added(tmp_path, monkeypatch):
    release = _release(tmp_path)
    unit = types.SimpleNamespace(
        body=UNIT_TEXT, amendment_documents=[types.SimpleNamespace(citation_path=OLD)]
    )
    monkeypatch.setattr(evals, "resolve_corpus_source_unit", lambda *_: unit)
    context = _review_context(release, (OLD, OLD_TEXT), (NEW, NEW_TEXT))
    assert [page.citation_path for page in context.cited_pages] == [NEW]


def test_a_page_that_contains_an_amendment_document_is_shown(tmp_path, monkeypatch):
    release = _release(tmp_path)
    unit = evals.resolve_corpus_source_unit(UNIT, release)
    document = types.SimpleNamespace(citation_path=f"{SECTION}/a")
    unit = evals.replace(unit, amendment_documents=(document,))
    monkeypatch.setattr(evals, "resolve_corpus_source_unit", lambda *_: unit)
    quotes = (SECTION, "The second case is 20 dollars."), (f"{SECTION}/a/1", "x")
    context = _review_context(release, quotes[0])
    assert [page.citation_path for page in context.cited_pages] == [SECTION]
    # A part of the document is the document.
    assert _review_context(release, quotes[1]).cited_pages == ()


@pytest.mark.parametrize(
    ("excerpt", "given", "shown"),
    [
        ("The first case is 10 dollars.", (), True),
        ("The second case is 20 dollars.", (), False),
        ("The second case is 20 dollars.", (f"{SECTION}/b",), True),
        # A citation without a quote.
        ("", (), False),
    ],
)
def test_a_quote_of_the_text_that_contains_the_unit_must_be_shown(
    tmp_path, excerpt, given, shown
):
    release, unit = _release(tmp_path), f"{SECTION}/a"
    pages = _given(release, *given, unit=unit)

    def review():
        return cli._review_surrounding_context(
            {"requested_corpus_citation_path": unit},
            release,
            rulespec=_module((SECTION, excerpt)).encode(),
            given=pages,
        )

    if shown:
        assert review().cited_pages == pages
        return
    with pytest.raises(cc.ContextCitationError, match="does not get the text"):
        review()


SECTION_AROUND = sc.SurroundingContext(
    ancestors=(sc.AncestorText(SECTION, ("Lead text.", "Closing text.")),)
)


@pytest.mark.parametrize(
    ("unit", "container", "quote", "shown"),
    [
        # The own text of an ancestor, and another block of the page.
        (f"{SECTION}/a", SECTION, "Closing text.", True),
        (UNIT, UNIT_PAGE, "For all units.", True),
        (f"{SECTION}/a", SECTION, "The second case is 20 dollars.", False),
        (UNIT, UNIT_PAGE, OLD_TEXT, False),
        # A known limit: each text is searched alone.
        (f"{SECTION}/a", SECTION, "Lead text. (a) The first case", False),
    ],
)
def test_the_text_around_the_unit_counts_as_shown(
    tmp_path, unit, container, quote, shown
):
    release = _release(tmp_path)
    context = SECTION_AROUND
    if unit == UNIT:
        context = sc.surrounding_context(UNIT, release)
    rulespec = _module((container, quote))
    if shown:
        assert cc.quoted_pages(rulespec, unit, context, release) == ()
        return
    with pytest.raises(cc.ContextCitationError, match="does not get the text"):
        cc.quoted_pages(rulespec, unit, context, release)


HIDDEN = "The second case is 20 dollars."


@pytest.mark.parametrize("place", ["interpretation", "table cell", "number cell"])
def test_each_evidence_text_of_a_container_is_read(tmp_path, place):
    release = _release(tmp_path)
    visible = "The first case is 10 dollars."

    def review(text, number):
        module = yaml.safe_load(_module((SECTION, visible)))
        source = module["rules"][0]["metadata"]["proof"]["atoms"][0]["source"]
        if place == "interpretation":
            entry = {"corpus_citation_path": SECTION, "excerpt": text}
            module["module"]["interpretations"] = [{"texts": [entry]}]
        else:
            source["table"] = {"row": text if place == "table cell" else number}
        return cc.quoted_pages(
            yaml.safe_dump(module), f"{SECTION}/a", sc.SurroundingContext(), release
        )

    assert review(visible, 10) == ()
    with pytest.raises(cc.ContextCitationError, match="does not get the text"):
        review(HIDDEN, 20)


def test_the_limit_of_a_later_review_counts_the_given_pages_too(tmp_path):
    release = _release(tmp_path)
    context = sc.SurroundingContext()
    rulespec = _module((LONG, "a"))
    assert cc.quoted_pages(rulespec, UNIT, context, release)
    with pytest.raises(cc.ContextCitationError, match="limit"):
        cc.quoted_pages(rulespec, UNIT, context, release, given=_given(release, OLD))


class _QuotedPages:
    """A stand-in for the release behind a promotion test: one quoted page."""

    TEXT = "Text of a page that the candidate quotes."

    def __init__(self, monkeypatch, refuse=False):
        self.rulespecs: list[bytes] = []
        self.refuse = refuse
        monkeypatch.setattr(cc, "quoted_pages", self)

    def __call__(self, rulespec, requested, context, release, *, given=()):
        self.rulespecs.append(rulespec)
        if self.refuse:
            raise cc.ContextCitationError("a quoted page cannot be shown")
        return (types.SimpleNamespace(citation_path=OLD, labelled=self.TEXT),)


def test_the_promotion_review_gets_the_pages_of_the_exact_candidate(
    tmp_path, monkeypatch
):
    shown = _QuotedPages(monkeypatch)
    promotion = _Promotion(tmp_path / "shown")
    promotion.args.require_review = True
    promotion.run()
    [prompt] = promotion.prompts
    assert shown.TEXT in prompt
    assert shown.rulespecs == [promotion.rule.read_bytes()]

    _QuotedPages(monkeypatch, refuse=True)
    promotion = _Promotion(tmp_path / "refused")
    promotion.args.require_review = True
    with pytest.raises((ValueError, RuntimeError), match="cannot be shown"):
        promotion.run()
    assert promotion.prompts == [] and promotion.signed == []


def test_review_record_create_refuses_what_it_cannot_show(tmp_path, monkeypatch):
    promotion = _Promotion(tmp_path / "p")
    prompts = []
    real = run_create.__globals__["scripted"]

    def capturing(output):
        answer = real(output)
        return lambda prompt, **kwargs: (
            prompts.append(prompt) or answer(prompt, **kwargs)
        )

    monkeypatch.setitem(run_create.__globals__, "scripted", capturing)
    for refuse, status in ((False, "passed"), (True, "error")):
        shown = _QuotedPages(monkeypatch, refuse=refuse)
        prompts.clear()
        out = tmp_path / f"{status}.json"
        run_create(
            tmp_path,
            promotion.repo,
            out,
            output=reply(score=8.5),
            source_text=source_for(1),
        )
        assert json.loads(out.read_text())["status"] == status
        assert shown.rulespecs == [promotion.rule.read_bytes()]
        assert bool(prompts) is not refuse
        assert all(shown.TEXT in prompt for prompt in prompts)


# -- the record ---------------------------------------------------------------


def _result(tmp_path, record):
    manifest = tmp_path / "context-manifest.json"
    manifest.write_text(json.dumps({} if record is None else {cc.MANIFEST_KEY: record}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return types.SimpleNamespace(
        context_manifest_file=str(manifest),
        context_manifest_sha256=digest,
        output_file="block-2.yaml",
    )


def _changed(record, change):
    record = json.loads(json.dumps(record))
    page = record["pages"][0]
    if change == "text":
        page["text_sha256"] = hashlib.sha256(b"another text").hexdigest()
    elif change == "row":
        page["row"]["record_id"] = "another-row"
    elif change == "release":
        record["corpus_release"]["content_sha256"] = "0" * 64
    elif change == "file":
        record["sha256"] = "0" * 64
    elif change == "page-dropped":
        record["pages"].pop()
    elif change == "no-pages":
        record["pages"] = []
    elif change == "no-record":
        return None
    return record


@pytest.mark.parametrize(
    "change",
    ["text", "row", "release", "file", "page-dropped", "no-pages", "no-record"],
)
def test_the_encode_refuses_a_record_that_is_not_the_release_text(tmp_path, change):
    pages = _given(_release(tmp_path), OLD, NEW)
    record = cc.manifest_payload(pages)
    cli._require_recorded_context_pages(_result(tmp_path, record), pages)
    with pytest.raises(cc.ContextCitationError, match="does not record"):
        cli._require_recorded_context_pages(
            _result(tmp_path, _changed(record, change)), pages
        )


def test_the_encode_refuses_a_manifest_with_another_digest(tmp_path):
    pages = _given(_release(tmp_path), OLD)
    result = _result(tmp_path, cc.manifest_payload(pages))
    result.context_manifest_sha256 = "0" * 64
    with pytest.raises(RuntimeError, match="digest does not match"):
        cli._require_recorded_context_pages(result, pages)


# -- the command --------------------------------------------------------------


def _attempt(run_encode_apply, **options):  # noqa: F811
    options = {
        "replaced_rulespec": _rulespec_with_summary("One.\n\nTwo."),
        "replaced_tests": BASE_CASES,
        "canonical_baseline": True,
        **options,
    }
    return run_encode_apply(
        _rulespec_with_summary("One. Two.", changed=True), BASE_CASES, **options
    )


PAGE = "us/statute/26/9"
PAGE_TEXT = "The amended amount is 14."


def test_the_command_refuses_a_page_before_generation(
    run_encode_apply,  # noqa: F811
):
    with pytest.raises(cc.ContextCitationError, match="not in the pinned corpus"):
        _attempt(run_encode_apply, context_citations=[PAGE])
    cli.run_model_eval.assert_not_called()


def _page_record(tmp_path):
    corpus = tmp_path / "axiom-corpus"
    _write_active_corpus_row(corpus, PAGE, PAGE_TEXT)
    # The same bytes as the release that the encode itself will bind.
    copy = tmp_path / "record"
    _write_active_corpus_row(copy / "axiom-corpus", PAGE, PAGE_TEXT)
    release = _write_active_corpus_row(
        copy / "axiom-corpus", CITATION_PATH, "authoritative test source"
    )
    return cc.manifest_payload(_given(release, PAGE, unit=CITATION_PATH))


def test_the_command_refuses_an_encode_that_did_not_record_the_page(
    run_encode_apply,  # noqa: F811
    tmp_path,
):
    _page_record(tmp_path)
    with pytest.raises(cc.ContextCitationError, match="does not record"):
        _attempt(run_encode_apply, context_citations=[PAGE])
    [call] = cli.run_model_eval.call_args_list
    assert call.kwargs["context_citations"] == (PAGE,)


@pytest.mark.parametrize("given", [True, False])
def test_the_apply_review_reads_the_given_page(
    run_encode_apply,  # noqa: F811
    tmp_path,
    monkeypatch,
    given,
):
    from axiom_encode.harness import validator_pipeline

    record = _page_record(tmp_path)
    shown = []

    def review(path, *, review_source, cwd):
        shown.append(review_source.single_call_context())
        return validator_pipeline.ValidationResult(
            validator_name="generalist-reviewer", passed=False, score=3.0
        )

    monkeypatch.setattr(validator_pipeline, "run_generalist_review", review)
    attempt = _attempt(
        run_encode_apply,
        signed=True,
        require_review=True,
        **({"context_citations": [PAGE], "context_record": record} if given else {}),
    )
    assert attempt.run.outcome["summary_whitespace_restored"] is True
    [context] = shown
    assert (PAGE_TEXT in context) is given
    assert ("context_citations" in attempt.generate.call_args.kwargs) is given


def test_a_quoted_page_that_the_apply_review_cannot_show_blocks_apply(
    run_encode_apply,  # noqa: F811
    monkeypatch,
):
    refuse = Mock(side_effect=cc.ContextCitationError("too long"))
    monkeypatch.setattr(cc, "quoted_pages", refuse)
    attempt = _attempt(run_encode_apply, signed=True, require_review=True)
    refuse.assert_called_once()
    assert attempt.exit_code == 1
    assert attempt.run.outcome["status"] == "apply_blocked_review"
    attempt.apply.assert_not_called()


def test_a_replacement_trial_takes_the_option(tmp_path):
    from axiom_encode import replacement_trial

    refused = Path(replacement_trial.__file__).read_text(encoding="utf-8")
    assert "context_citation" not in refused


# -- a limit that this option does not change ---------------------------------


def test_a_start_that_only_a_page_prints_has_no_basis_without_an_amendment():
    from tests.test_start_date_basis import MANUAL

    payload = dated_module("2025-10-01", excerpt=OLD_TEXT, cite=OLD)
    for amended, refused in ((False, True), (True, False)):
        issues = start_basis_issues(
            payload,
            UNIT_TEXT,
            corpus_citation_path=MANUAL,
            evidence=evidence(amendment_context=amended),
        )
        assert bool(issues) is refused


def test_base_rulespec_quotes_no_other_page():
    """The fixture of the apply tests must stay free of quoted pages."""

    assert cc.proof_source_citation_paths(BASE_RULESPEC) == ()
