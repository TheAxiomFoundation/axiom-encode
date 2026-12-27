"""The page beside a page of a manual, given only for a break that was read.

Three things are pinned: an entry gives the page while both stored texts are the
ones that were read, every other page is encoded as if the feature did not exist,
and an amount of the neighbour page proves no number. Bodies are invented.
"""

import hashlib
import json

import pytest
import yaml

from axiom_encode.harness import admission, evals
from axiom_encode.harness import reviewed_page_breaks as registry
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from axiom_encode.harness.validator_pipeline import (
    evaluate_numeric_grounding_values_scoped,
    find_ungrounded_numeric_issues_scoped,
)
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_corpus_attestation_carry import _write_rows
from tests.test_surrounding_context import (
    CHILD_PATH,
    _context,
    _module,
    _release,
    _run,
    _workspace_files,
)

MANUAL = ("us-wv", "manual", "2026-01-01-manual")
DOCUMENT = "us-wv/manual/dhhr/income-manual"
BEFORE, UNIT, AFTER = (f"{DOCUMENT}/page-{number}" for number in (2, 3, 4))
LEAD = "Income Manual 2. A cost counts if all the following are true:"
OWN = "Income Manual 3. • The home is owned. • The student pays a fee of 20 dollars if"
ROUND = "If the third digit is five or more, increase the second digit by one."
REST = f"Income Manual 4. the income is above $875 a month. {ROUND}"
BODIES = {BEFORE: LEAD, UNIT: OWN, AFTER: REST}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _entry(side="after", **changes) -> dict[str, str]:
    neighbour = {"before": BEFORE, "after": AFTER}[side]
    return {
        "page": UNIT,
        "page_sha256": _sha256(OWN),
        "neighbour": neighbour,
        "neighbour_sha256": _sha256(BODIES[neighbour]),
        "side": side,
        "words_before": "a fee of 20 dollars if",
        "words_after": "the income is above",
        "reason": "The condition of the fee stands on page 4.",
        "author": "one agent",
        "reviewer": "another agent",
        "reviewed_at": "2026-12-27",
    } | changes


def _use(monkeypatch, *entries) -> None:
    text = "\n".join(json.dumps(entry) for entry in entries)
    found = registry.read_page_breaks(text)
    monkeypatch.setattr(sc, "reviewed_page_breaks", lambda: found)


def _rows() -> list[dict]:
    return [
        {"citation_path": DOCUMENT, "body": "", "heading": "Income Manual"},
        *({"citation_path": path, "body": body} for path, body in BODIES.items()),
    ]


# -- the entries --------------------------------------------------------------


def test_every_entry_of_the_registry_can_be_read():
    text = registry.REGISTRY.read_text(encoding="utf-8")
    entries = [
        entry
        for of_page in registry.reviewed_page_breaks().values()
        for entry in of_page
    ]
    assert len(entries) == text.count("\n")
    assert text == "" or text.endswith("\n")


@pytest.mark.parametrize(
    "changes",
    [
        {"neighbour": f"{DOCUMENT}/page-5"},
        {"neighbour": f"{DOCUMENT}-2/page-4"},
        {"neighbour": UNIT},
        {"side": "before"},
        {"side": "below"},
        {
            "page": "us/guidance/irs/a/page-3",
            "neighbour": "us/guidance/irs/a/page-4",
        },
        {"page_sha256": "0" * 63},
        {"neighbour_sha256": "X" * 64},
        {"words_before": ""},
        {"reason": " padded"},
        {"reviewer": ""},
        {"reviewer": "One Agent"},
        {"reviewed_at": "yesterday"},
        {"note": "a field that no entry has"},
    ],
)
def test_an_entry_that_is_not_complete_is_refused(changes):
    good = json.dumps(_entry())
    assert list(registry.read_page_breaks(good + "\n")) == [UNIT]
    bad = json.dumps(_entry() | changes)
    with pytest.raises(ValueError, match="reviewed page break, line 2: "):
        registry.read_page_breaks(f"{json.dumps(_entry('before'))}\n{bad}\n")


def test_an_entry_needs_every_field_and_a_side_has_one_entry():
    for name in _entry():
        row = _entry()
        del row[name]
        with pytest.raises(ValueError, match="line 1"):
            registry.read_page_breaks(json.dumps(row))
    with pytest.raises(ValueError, match="line 2: this side"):
        registry.read_page_breaks("\n".join([json.dumps(_entry())] * 2))


# -- the page beside ----------------------------------------------------------


def test_each_side_with_an_entry_gives_its_page(tmp_path, monkeypatch):
    here = "[the unit to encode stands here]"
    for name, sides in (
        ("a", ["after"]),
        ("b", ["before"]),
        ("c", ["before", "after"]),
    ):
        _use(monkeypatch, *map(_entry, sides))
        context = _context(tmp_path / name, _rows(), path=UNIT, scope=MANUAL)
        given = {"before": BEFORE, "after": AFTER}
        assert [page.citation_path for page in context.neighbour_pages] == [
            given[side] for side in sides
        ]
        text = context.text
        assert OWN not in text and context.unproven == ()
        assert ("before" in sides) == (LEAD in text.partition(here)[0])
        assert ("after" in sides) == (REST in text.partition(here)[2])
        assert context.manifest_payload()["neighbour_pages"] == [
            {
                "corpus_citation_path": given[side],
                "body_sha256": _sha256(BODIES[given[side]]),
            }
            for side in sides
        ]


def test_the_encoder_and_the_reviewer_get_the_same_page(tmp_path, monkeypatch):
    _use(monkeypatch, _entry())
    release = _release(tmp_path, _rows(), MANUAL)
    workspace, prompt, result = _run(
        tmp_path, release, UNIT, monkeypatch, jurisdiction="us-wv"
    )
    files = _workspace_files(workspace.root)
    context = sc.surrounding_context(UNIT, release)
    assert context.text.rstrip() in prompt
    assert "Encode no rule, amount or" in prompt
    assert files["source.txt"].decode().strip() == OWN
    assert files[sc.SURROUNDING_CONTEXT_FILE_NAME].decode() == context.text
    record = json.loads(files["context-manifest.json"])["surrounding_context"]
    assert record == context.manifest_payload()
    assert result.source_attestation["requested_corpus_citation_path"] == UNIT

    review = evals.generalist_review_source(OWN, surrounding_context=context)
    assert context.text.rstrip() in review.context_after
    assert "an amount that only the neighbour page prints" in review.context_after
    assert "contain this source slice" not in review.context_after
    # An item of the cut list that the rule needs is asked for, no other one.
    for text in (sc.encoder_guidance(context), sc.reviewer_guidance(context)):
        text = " ".join(text.split())
        assert '"all of the following", "any of", "unless"' in text
        assert "item of the cut list that is a rule of its own" in text


def test_a_page_that_a_release_holds_twice_is_not_given(tmp_path, monkeypatch):
    old = (*MANUAL[:2], "2025-01-01-manual")
    corpus = tmp_path / "axiom-corpus"
    _write_rows(corpus, MANUAL, _rows())
    _write_rows(corpus, old, _rows()[3:])
    release = bind_test_corpus_release(corpus, "two-versions", [MANUAL, old])
    _use(monkeypatch, _entry(), _entry("before"))
    # Known bad: page 4 stopped the encode of page 3, and of page 2.
    context = sc.surrounding_context(UNIT, release)
    assert [page.citation_path for page in context.neighbour_pages] == [BEFORE]


@pytest.mark.parametrize(
    ("entries", "changes"),
    [
        # No entry, or one for another page or for the page beside.
        ([], {}),
        ([_entry(page=BEFORE, neighbour=UNIT)], {}),
        ([_entry("before", page=AFTER, neighbour=UNIT)], {}),
        # One of the two texts is not the one that was read.
        ([_entry(page_sha256="0" * 64)], {}),
        ([_entry(neighbour_sha256="0" * 64)], {}),
        ([_entry()], {AFTER: {"body": f"{REST} New."}}),
        ([_entry()], {AFTER: {"body": " "}}),
        # The resolver does not give the page on its own.
        ([_entry()], {AFTER: {"citation_path": f"{DOCUMENT}/page-9"}}),
        ([_entry()], {AFTER: {"metadata": {"status": "repealed"}}}),
    ],
)
def test_every_other_page_is_encoded_as_before(tmp_path, monkeypatch, entries, changes):
    """Byte for byte: the prompt, the files, the manifest and the number check."""

    rows = [row | changes.get(row["citation_path"], {}) for row in _rows()]
    release = _release(tmp_path, rows, MANUAL)
    _use(monkeypatch, *entries)
    assert sc.surrounding_context(UNIT, release) == sc.SurroundingContext()
    assert sc.neighbour_page_texts(UNIT, release) == {}
    workspace, prompt, _ = _run(tmp_path, release, UNIT, monkeypatch, "us-wv")
    files = _workspace_files(workspace.root)
    assert sc.SURROUNDING_CONTEXT_FILE_NAME not in files
    assert "surrounding_context" not in json.loads(files["context-manifest.json"])
    # The same encode with the whole feature taken out.
    monkeypatch.setattr(sc, "surrounding_context", lambda *_: sc.SurroundingContext())
    before, prompt_before, _ = _run(tmp_path, release, UNIT, monkeypatch, "us-wv")
    assert str(prompt) == str(prompt_before)
    assert files == _workspace_files(before.root)


def test_a_page_without_an_entry_does_not_read_the_release(monkeypatch):
    _use(monkeypatch, _entry())
    for path in (None, AFTER, f"{DOCUMENT}/page-30", "us/guidance/irs/a/page-3"):
        assert sc.surrounding_context(path, None) == sc.SurroundingContext()
        assert sc.neighbour_page_texts(path, None) == {}


# -- what the page beside can prove --------------------------------------------


@pytest.mark.parametrize(("page", "accepted"), [(AFTER, True), (UNIT, False)])
def test_the_neighbour_page_is_quoted_under_its_own_path_only(page, accepted):
    module = _module((UNIT, OWN), (page, REST)).replace(CHILD_PATH, UNIT)
    issues = validate_rulespec_proofs(module, source_texts=BODIES).issues
    assert [issue.partition(":")[0] for issue in issues] == (
        [] if accepted else ["Proof source evidence not found"]
    )


OTHER = f"{DOCUMENT}/page-17"
TEXTS = BODIES | {OTHER: "The limit is $925.", DOCUMENT: "\n\n".join(BODIES.values())}
GIVEN = {"neighbour_pages": {AFTER: REST}}


def _numbers(value, *atoms, name="student_fee", **given):
    """The findings on one parameter, as the encoder's gate reports them, or as the
    check of a stored module does (without ``neighbour_pages``)."""

    source = [
        {
            "path": "versions[0].formula",
            "kind": "parameter",
            "source": {"corpus_citation_path": path}
            | ({"excerpt": excerpt} if excerpt else {}),
        }
        for path, excerpt in atoms
    ]
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": UNIT}},
            "rules": [
                {
                    "name": name,
                    "kind": "parameter",
                    "metadata": {"proof": {"atoms": source}},
                    "versions": [
                        {"effective_from": "2026-01-01", "formula": str(value)}
                    ],
                }
            ],
        }
    )
    arguments = {
        "module_source_text": OWN,
        "module_citation_path": UNIT,
        "proof_source_texts": TEXTS,
        **given,
    }
    issues = find_ungrounded_numeric_issues_scoped(content, **arguments)
    decisions = evaluate_numeric_grounding_values_scoped(content, **arguments)
    assert [grounded for *_literal, grounded in decisions] == [not issues]
    return issues


ABOVE = "the income is above $875 a month."


@pytest.mark.parametrize(
    "atoms",
    [
        [(AFTER, ABOVE)],
        [(UNIT, OWN), (AFTER, ABOVE)],
        [(AFTER, "")],
        # The same words under the path of the document that holds the page.
        [(DOCUMENT, ABOVE)],
    ],
)
def test_an_amount_of_the_neighbour_page_proves_no_number(atoms):
    # Known bad: "$875" stands only on the page that was given to read "if".
    [issue] = _numbers(875, *atoms, **GIVEN)
    assert "literal: 875 does not appear" in issue
    assert "A proof atom rests on the page beside this unit." in issue
    assert _numbers(20, *atoms, **GIVEN) == []
    # The check of a stored module keeps the evidence that it had.
    assert _numbers(875, *atoms) == []


def test_a_quote_of_the_neighbour_page_opens_no_other_way():
    """It is a proof that failed, not a missing one: no whole text stands in."""

    atoms = [(AFTER, ABOVE), (OTHER, "")]
    assert _numbers(925, *atoms) != []
    assert _numbers(925, *atoms, **GIVEN) != []
    # Evidence of its own still counts, beside the neighbour's.
    assert _numbers(925, (AFTER, ABOVE), (OTHER, "The limit is $925."), **GIVEN) == []
    assert _numbers(925, (AFTER, ""), (OTHER, ""), **GIVEN) == []


@pytest.mark.parametrize("excerpt", ["", ROUND])
def test_a_rounding_rule_of_the_neighbour_page_proves_no_number(excerpt):
    name = "rounding_half_up_offset"
    assert _numbers(0.5, (AFTER, excerpt), name=name) == []
    assert _numbers(0.5, (AFTER, excerpt), name=name, **GIVEN) != []


def test_the_encoders_gate_gets_the_text_of_the_given_pages(tmp_path, monkeypatch):
    _use(monkeypatch, _entry())
    release = _release(tmp_path, _rows(), MANUAL)
    assert sc.neighbour_page_texts(UNIT, release) == {AFTER: REST}


def test_admission_refuses_a_page_record_without_its_file(tmp_path):
    record = {"neighbour_pages": [{"corpus_citation_path": "x", "body_sha256": "y"}]}
    with pytest.raises(admission._FrozenContextError):
        admission._surrounding_context_artifact(tmp_path, record)
