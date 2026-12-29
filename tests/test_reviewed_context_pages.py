"""Reviewed context pages: a page of the release that an entry names for a unit.

A reader found a limit on a page of another part of the manual, which no rule of
``limiting_text`` selects. These tests pin that an entry gives exactly that page to
the encoder and to every review, that a unit without an entry keeps its input byte
for byte, and that a changed text stops the run before any model call.
"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from axiom_encode import cli
from axiom_encode.harness import evals, reviewed_readings
from axiom_encode.harness import reviewed_context_pages as pages
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.pre_encode_gate import (
    GateSource,
    evaluate_pre_encode_gate,
)
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_corpus_attestation_carry import _write_rows
from tests.test_evals import _canonical_rulespec_content_root
from tests.test_surrounding_context import (
    CHILD_PATH,
    _module,
    _run,
    _workspace_files,
)

MANUAL = ("us-az", "manual", "2026-01-01-faa")
RULES = ("us-az", "regulation", "2026-01-01-aac")
UNIT = "us-az/manual/des/faa5/categorical-eligibility/block-2"
PAGE = "us-az/manual/des/faa6/resource-limit/block-1"
RULE = "us-az/regulation/6/12/401"
UNIT_TEXT = "A budgetary unit is eligible when all participants receive SSI."
NOTE = "A budgetary unit that is denied because of winnings is not eligible."
PAGE_TEXT = f"The resource limit is 3000 dollars.\n\nNOTE {NOTE}"
RULE_TEXT = "A person on strike is not a participant."


def _rows(page_text=PAGE_TEXT, unit_text=UNIT_TEXT, status="current") -> list[dict]:
    unit_page, limit_page = UNIT.rpartition("/")[0], PAGE.rpartition("/")[0]
    return [
        {"citation_path": unit_page, "heading": "Categorical eligibility", "body": ""},
        {"citation_path": f"{unit_page}/block-1", "body": "This page has two parts."},
        {"citation_path": UNIT, "body": unit_text},
        {"citation_path": limit_page, "heading": "Resource limit", "body": ""},
        {
            "citation_path": PAGE,
            "heading": "Maximum limit",
            "body": page_text,
            "metadata": {"status": status},
        },
        {"citation_path": f"{limit_page}/block-2", "body": "Another block."},
    ]


def _release(root: Path, rows=None):
    corpus = root / "axiom-corpus"
    _write_rows(corpus, MANUAL, rows or _rows())
    _write_rows(corpus, RULES, [{"citation_path": RULE, "body": RULE_TEXT}])
    return bind_test_corpus_release(corpus, "context-pages-test", [MANUAL, RULES])


def _entry(**changes) -> dict:
    return {
        "citation_path": UNIT,
        "source_text_sha256": pages.registry.text_sha256(UNIT_TEXT),
        "page_citation_path": PAGE,
        "page_text_sha256": pages.registry.text_sha256(PAGE_TEXT),
        "physical_start": PAGE_TEXT.index(NOTE),
        "length": len(NOTE),
        "reason": "The note takes a denied unit out of the result of this unit.",
        "author": "An author",
        "reviewer": "A reader",
        "reviewed_at": "2026-12-01",
        "review_evidence": "docs/reviewed-readings.md",
        **changes,
    }


def _rule_entry(**changes) -> dict:
    return _entry(
        page_citation_path=RULE,
        page_text_sha256=pages.registry.text_sha256(RULE_TEXT),
        physical_start=0,
        length=len(RULE_TEXT),
        **changes,
    )


def _list(monkeypatch, *entries):
    parsed = pages.parse("\n".join(map(json.dumps, entries)))
    monkeypatch.setattr(pages, "load", lambda: parsed)


def _names(context) -> list[str]:
    return [page.citation_path for page in context.reviewed_pages]


# -- a unit without an entry ----------------------------------------------------


def test_a_unit_without_an_entry_keeps_its_input(tmp_path, monkeypatch):
    release = _release(tmp_path)
    monkeypatch.setattr(sc, "surrounding_context", sc._text_by_position)
    before, prompt_before, _result = _run(
        tmp_path / "a", release, UNIT, monkeypatch, "us-az"
    )
    files = _workspace_files(before.root)
    review = evals.generalist_review_source(
        UNIT_TEXT, surrounding_context=sc._text_by_position(UNIT, release)
    )
    monkeypatch.undo()

    # An entry of another unit changes nothing for this one.
    _list(monkeypatch, _entry(citation_path=f"{UNIT}0"))
    after, prompt, _result = _run(tmp_path / "a", release, UNIT, monkeypatch, "us-az")
    assert str(prompt) == str(prompt_before)
    assert _workspace_files(after.root) == files
    assert review == evals.generalist_review_source(
        UNIT_TEXT, surrounding_context=sc.surrounding_context(UNIT, release)
    )
    # Known bad: the limit is nowhere in the input.
    assert NOTE not in str(prompt)


# -- a unit with an entry -------------------------------------------------------


def test_the_encoder_gets_the_page_and_the_record_names_it(tmp_path, monkeypatch):
    release = _release(tmp_path)
    plain = sc.surrounding_context(UNIT, release)
    _list(monkeypatch, _entry())
    workspace, prompt, _result = _run(tmp_path, release, UNIT, monkeypatch, "us-az")

    shown = f"--- {PAGE} ---\n[heading: Maximum limit]\n{PAGE_TEXT}\n"
    assert shown in str(prompt)
    files = _workspace_files(workspace.root)
    assert shown in files[sc.SURROUNDING_CONTEXT_FILE_NAME].decode()
    # The page is no part of the unit, and no other row of it is given.
    assert NOTE not in files["source.txt"].decode()
    assert "Another block." not in str(prompt)
    record = json.loads(files["context-manifest.json"])["surrounding_context"]
    assert record["reviewed_context_pages"] == [
        {
            "corpus_citation_path": PAGE,
            "body_sha256": pages.registry.text_sha256(PAGE_TEXT),
        }
    ]
    [row] = [r for r in record["limiting_text"] if r["corpus_citation_path"] == PAGE]
    assert row["body_sha256"] == pages.registry.text_sha256(PAGE_TEXT)
    # The instructions are those of the other limiting text.
    assert "Refer to a limit. Do not restate it." in str(prompt)
    # The text that position selects stays, before the page.
    context = sc.surrounding_context(UNIT, release)
    assert context.page_blocks == plain.page_blocks
    assert context.limiting[: len(plain.limiting)] == plain.limiting
    assert [item.citation_path for item in context.limiting][-1] == PAGE


def test_every_review_gets_the_same_page(tmp_path, monkeypatch):
    release = _release(tmp_path)
    _list(monkeypatch, _entry())
    unit = evals.resolve_corpus_source_unit(UNIT, release)
    context = cli._review_surrounding_context(unit.source_attestation, release)

    assert context.text == sc.surrounding_context(UNIT, release).text
    source = evals.generalist_review_source(UNIT_TEXT, surrounding_context=context)
    assert source.text == UNIT_TEXT
    assert PAGE_TEXT in source.context_after


def test_two_pages_and_a_page_of_a_regulation(tmp_path, monkeypatch):
    release = _release(tmp_path)
    _list(monkeypatch, _entry(), _rule_entry())
    context = sc.surrounding_context(UNIT, release)

    assert _names(context) == [PAGE, RULE]
    assert RULE_TEXT in context.text and NOTE in context.text


def test_a_page_that_is_already_given_stands_once(tmp_path, monkeypatch):
    block = f"{UNIT.rpartition('/')[0]}/block-1"
    text = "This page has two parts."
    release = _release(tmp_path)
    before = sc.surrounding_context(UNIT, release).text
    assert text in before
    _list(
        monkeypatch,
        _entry(
            page_citation_path=block,
            page_text_sha256=pages.registry.text_sha256(text),
            physical_start=0,
            length=4,
        ),
    )
    context = sc.surrounding_context(UNIT, release)
    assert context.text == before
    assert _names(context) == [block]


def test_a_whole_page_replaces_a_part_of_it_and_its_name(tmp_path, monkeypatch):
    release = _release(tmp_path)
    plain = sc.SurroundingContext(
        limiting=(sc.LimitingText(PAGE, "", ("A part.",), partial=True),),
        left_out=(
            sc.LeftOutText("pages-on-the-subject", (PAGE, RULE), headings=("One", "")),
        ),
    )
    monkeypatch.setattr(sc, "_text_by_position", lambda *_: plain)
    _list(monkeypatch, _entry())
    context = sc.surrounding_context(UNIT, release)

    assert [item.pieces for item in context.limiting] == [(PAGE_TEXT,)]
    assert [(item.citation_paths, item.headings) for item in context.left_out] == [
        ((RULE,), ("",))
    ]


@pytest.mark.parametrize("above", ["Resource limit. 01 Maximum", PAGE_TEXT])
def test_a_row_above_the_page_replaces_it_only_with_its_text(
    tmp_path, monkeypatch, above
):
    """A manual's chapter row can be a list of its pages, without their text."""

    chapter = PAGE.rpartition("/")[0]
    plain = sc.SurroundingContext(
        limiting=(sc.LimitingText(chapter, "", (above,), body_sha256="0" * 64),)
    )
    monkeypatch.setattr(sc, "_text_by_position", lambda *_: plain)
    _list(monkeypatch, _entry())
    context = sc.surrounding_context(UNIT, _release(tmp_path))

    paths = [item.citation_path for item in context.limiting]
    assert paths == ([chapter] if above == PAGE_TEXT else [chapter, PAGE])
    assert context.text.count(NOTE) == 1
    assert "other text of the corpus that can limit this unit" in (
        sc.encoder_guidance(context)
    )


def test_a_row_under_the_page_stays_when_the_page_does_not_hold_its_text(
    tmp_path, monkeypatch
):
    plain = sc.SurroundingContext(
        limiting=(
            sc.LimitingText(f"{PAGE}/a", "", ("Text that only this row has.",)),
            sc.LimitingText(f"{PAGE}/b", "", (NOTE,)),
        )
    )
    monkeypatch.setattr(sc, "_text_by_position", lambda *_: plain)
    _list(monkeypatch, _entry())
    context = sc.surrounding_context(UNIT, _release(tmp_path))
    assert [item.citation_path for item in context.limiting] == [f"{PAGE}/a", PAGE]


def test_only_a_text_that_no_page_holds_stays_named_as_not_shown(tmp_path, monkeypatch):
    chapter, other = PAGE.rpartition("/")[0], f"{PAGE.rpartition('/')[0]}/block-2"
    rows = [
        *_rows(),
        {"citation_path": f"{PAGE}/a", "body": NOTE},
        {"citation_path": f"{PAGE}/b", "body": "Text that the page does not hold."},
    ]
    names = (f"{PAGE}/a", f"{PAGE}/b", other, chapter)
    plain = sc.SurroundingContext(
        left_out=(sc.LeftOutText("pages-on-the-subject", names, headings=names),)
    )
    monkeypatch.setattr(sc, "_text_by_position", lambda *_: plain)
    _list(monkeypatch, _entry())
    [item] = sc.surrounding_context(UNIT, _release(tmp_path / "a", rows)).left_out
    # The chapter still has a block that is not given.
    assert item.citation_paths == item.headings == (f"{PAGE}/b", other, chapter)

    # A chapter whose only text is the page is given. A path without a row stays.
    rows = [row for row in _rows() if row["citation_path"] != other]
    release = _release(tmp_path / "b", rows)
    [item] = sc.surrounding_context(UNIT, release).left_out
    assert item.citation_paths == (f"{PAGE}/a", f"{PAGE}/b", other)
    plain = sc.SurroundingContext(
        left_out=(sc.LeftOutText("pages-on-the-subject", (chapter,)),)
    )
    context = sc.surrounding_context(UNIT, release)
    assert context.left_out == ()
    assert "NOT SHOWN" not in sc.encoder_guidance(context)


def test_the_same_words_in_an_unrelated_row_do_not_drop_its_name(tmp_path, monkeypatch):
    strike = "us-az/manual/des/faa4/strikers/block-1"
    rows = [
        *_rows(),
        {
            "citation_path": strike,
            "heading": "Participants on strike",
            "body": "is not eligible.",
        },
    ]
    assert "is not eligible." in PAGE_TEXT
    plain = sc.SurroundingContext(
        left_out=(sc.LeftOutText("pages-on-the-subject", (strike,)),)
    )
    monkeypatch.setattr(sc, "_text_by_position", lambda *_: plain)
    _list(monkeypatch, _entry())
    [item] = sc.surrounding_context(UNIT, _release(tmp_path, rows)).left_out
    assert item.citation_paths == (strike,)


@pytest.mark.parametrize(("path", "accepted"), [(PAGE, True), (UNIT, False)])
def test_the_limit_is_quoted_under_the_path_of_its_page(tmp_path, path, accepted):
    release = _release(tmp_path)
    atoms = ((UNIT, UNIT_TEXT), (path, NOTE))
    texts = {
        cited: evals.resolve_corpus_source_unit(cited, release).body
        for cited, _excerpt in atoms
    }
    module = _module(*atoms).replace(CHILD_PATH, UNIT)
    issues = validate_rulespec_proofs(module, source_texts=texts).issues
    assert [issue.partition(":")[0] for issue in issues] == (
        [] if accepted else ["Proof source evidence not found"]
    )


# -- what stops the run ---------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "changes", "words"),
    [
        (_rows(page_text=f"{PAGE_TEXT} New."), {}, "text of the page is not"),
        (_rows(unit_text=f"{UNIT_TEXT} New."), {}, "text of the unit is not"),
        (
            [r for r in _rows() if r["citation_path"] != PAGE],
            {},
            "no text for the page",
        ),
        (_rows(), {"length": len(PAGE_TEXT)}, "do not stand on the page"),
        (_rows(status="repealed"), {}, "no text for the page"),
    ],
)
def test_a_changed_text_stops_the_encode_and_the_review(
    tmp_path, monkeypatch, rows, changes, words
):
    release = _release(tmp_path, rows)
    _list(monkeypatch, _entry(**changes))
    with pytest.raises(pages.ReviewedContextPageError, match=words):
        sc.surrounding_context(UNIT, release)
    with pytest.raises(pages.ReviewedContextPageError, match=PAGE):
        evals.review_surrounding_context(UNIT, release)
    # Another unit of the same release is not touched.
    assert sc.surrounding_context(f"{UNIT.rpartition('/')[0]}/block-1", release)


def test_a_changed_text_makes_no_model_call(tmp_path, monkeypatch):
    release = _release(tmp_path, _rows(page_text="Another text."))
    _list(monkeypatch, _entry())
    model = Mock(side_effect=AssertionError("a model call"))
    monkeypatch.setattr(evals, "_run_prompt_eval", model)
    with pytest.raises(pages.ReviewedContextPageError):
        evals.run_model_eval(
            citations=[UNIT],
            runner_specs=["codex:gpt-5.4"],
            output_root=tmp_path / "out",
            policy_path=_canonical_rulespec_content_root(tmp_path, "us-az"),
            runtime_axiom_rules_path=tmp_path / "axiom-rules-engine",
            corpus_release=release,
            mode="cold",
            include_tests=True,
            skip_reviewers=True,
        )
    model.assert_not_called()


def test_a_unit_whose_own_page_is_too_long_stops_too(tmp_path, monkeypatch):
    """Only an enforcing gate stops such a unit. A review has no gate."""

    rows = _rows()
    rows[1]["body"] = "a" * (sc.PAGE_BLOCK_TEXT_LIMIT + 1)
    release = _release(tmp_path, rows)
    assert sc.surrounding_context(UNIT, release).incomplete
    _list(monkeypatch, _entry())
    with pytest.raises(pages.ReviewedContextPageError, match="limit 40000") as stop:
        evals.review_surrounding_context(UNIT, release)
    assert stop.value.page == PAGE
    # A new review of the entry would not help here.
    assert "renew" not in str(stop.value)


@pytest.mark.parametrize("mode", ["enforce", "report"])
def test_the_gate_blocks_in_each_mode(tmp_path, mode):
    unit = evals.resolve_corpus_source_unit(UNIT, _release(tmp_path))
    gate = evaluate_pre_encode_gate(
        GateSource.from_source_unit(unit),
        mode=mode,
        incomplete_context=pages.ReviewedContextPageError(UNIT, PAGE, "it changed"),
    )
    assert gate.blocked
    [finding] = gate.findings
    assert (finding.check, finding.evidence) == ("context_incomplete", (PAGE,))


def test_a_changed_text_stops_a_promotion_review(tmp_path, monkeypatch):
    release = _release(tmp_path, _rows(page_text="Another text."))
    unit = evals.resolve_corpus_source_unit(UNIT, release)
    _list(monkeypatch, _entry())
    with pytest.raises(pages.ReviewedContextPageError):
        cli._review_surrounding_context(unit.source_attestation, release)


def test_pages_that_are_too_long_stop_the_run(tmp_path, monkeypatch):
    release = _release(tmp_path)
    _list(monkeypatch, _entry(), _rule_entry())
    size = len(PAGE_TEXT) + len(RULE_TEXT)
    monkeypatch.setattr(pages, "PAGE_TEXT_LIMIT", size)
    assert _names(sc.surrounding_context(UNIT, release)) == [PAGE, RULE]
    monkeypatch.setattr(pages, "PAGE_TEXT_LIMIT", size - 1)
    with pytest.raises(pages.ReviewedContextPageError, match="more than"):
        sc.surrounding_context(UNIT, release)


def test_a_list_that_cannot_be_read_stops_the_run(tmp_path, monkeypatch):
    release = _release(tmp_path)
    monkeypatch.setattr(pages, "load", lambda: pages.parse("{"))
    # No entry is named, so this is not the stop of one unit.
    with pytest.raises(pages.ReviewedContextPageListError, match="cannot be read"):
        sc.surrounding_context(UNIT, release)
    assert not issubclass(
        pages.ReviewedContextPageListError, pages.ReviewedContextPageError
    )


def test_line_ends_and_outer_space_change_no_digest(tmp_path, monkeypatch):
    text = "\n" + PAGE_TEXT.replace("\n", "\r\n") + "\r\n"
    release = _release(tmp_path, _rows(page_text=text))
    _list(monkeypatch, _entry())
    assert _names(sc.surrounding_context(UNIT, release)) == [PAGE]


# -- the list -------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"citation_path": ""},
        {"citation_path": f"{UNIT} "},
        {"citation_path": "us-az/manual"},
        {"page_citation_path": UNIT},
        {"page_citation_path": UNIT.rpartition("/")[0]},
        {"page_citation_path": f"{UNIT}/a"},
        {"page_citation_path": "us/regulation/7/273/11/r"},
        {"page_citation_path": "/tmp/page.txt"},
        {"page_citation_path": f"{PAGE}/"},
        {"page_citation_path": "us-az/manual/des/*"},
        # Other spellings of a path would never match a unit.
        {"citation_path": UNIT.replace("us-az", "US-AZ")},
        {"citation_path": UNIT.replace("manual", "manuals")},
        {"citation_path": UNIT.replace("des/", " des/")},
        {"citation_path": UNIT.replace("des/", "../")},
        {"citation_path": UNIT.replace("us-az/", "us-az:")},
        {"source_text_sha256": "0"},
        {"page_text_sha256": None},
        {"physical_start": -1},
        {"physical_start": True},
        {"length": 0},
        {"reason": " "},
        {"reason": "Two\nlines."},
        {"reviewer": "an  Author"},
        {"reviewed_at": None},
        {"reviewed_at": "2999-01-01"},
        {"review_evidence": "docs/no-such-file.md"},
        {"review_evidence": "../evidence.md"},
        {"text": "A field that no entry has."},
    ],
)
def test_an_entry_of_another_form_is_refused(changes):
    assert pages.parse(json.dumps(_entry()))
    with pytest.raises((ValueError, TypeError)):
        pages.parse(json.dumps(_entry(**changes)))


@pytest.mark.parametrize("field", sorted(pages.FIELDS))
def test_every_field_is_required(field):
    row = _entry()
    del row[field]
    with pytest.raises(ValueError):
        pages.parse(json.dumps(row))


def test_a_page_stands_once_for_a_unit_and_a_unit_has_one_text():
    assert len(pages.parse("\n".join(map(json.dumps, (_entry(), _rule_entry()))))) == 2
    for second in (_entry(length=3), _rule_entry(source_text_sha256="0" * 64)):
        with pytest.raises(ValueError):
            pages.parse(f"{json.dumps(_entry())}\n{json.dumps(second)}")


def test_a_pending_entry_shows_nothing_and_fails_a_ready_run(tmp_path, monkeypatch):
    pending = _entry(reviewer=pages.registry.PENDING_REVIEWER, reviewed_at=None)
    monkeypatch.setattr(
        reviewed_readings.registry, "owner_review_is_required", lambda: False
    )
    _list(monkeypatch, pending)
    release = _release(tmp_path)
    assert sc.surrounding_context(UNIT, release) == sc._text_by_position(UNIT, release)
    monkeypatch.setattr(
        reviewed_readings.registry, "owner_review_is_required", lambda: True
    )
    with pytest.raises(ValueError):
        pages.parse(json.dumps(pending))


def test_the_packaged_list_is_valid_and_ships_with_the_package():
    pages.load.cache_clear()
    assert isinstance(pages.load(), tuple)
    name = "src/axiom_encode/harness/data/reviewed_context_pages.jsonl"
    root = Path(pages.__file__).resolve().parents[3]
    assert f'"{name}"' in (root / "pyproject.toml").read_text()
    owners = (root / ".github/CODEOWNERS").read_text()
    assert f"/{name} @" in owners
