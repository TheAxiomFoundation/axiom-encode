"""Rule 7 of the corpus attestation carry: a text names a section that changes.

The shape is that of 20 U.S.C. 1087e(q)(4), which takes its income from section
62 of title 26: the file cites its own section only. Synthetic text only.
"""

from __future__ import annotations

import dataclasses
import functools

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import (
    CarryStatus,
    classify_attestation_carry,
    corpus_view,
)
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.test_corpus_attestation_carry import (
    _real_attestation,
    _signed,
    _write_rows,
)

LOANS = ("us", "statute", "2026-01-01-title-20")
TAX = ("us", "statute", "2026-01-02-title-26")
TAX_NEXT = ("us", "statute", "2026-02-02-title-26-next")
RULES = ("us", "regulation", "2026-01-03-title-7")
RULES_NEXT = ("us", "regulation", "2026-02-03-title-7-next")
MANUAL = ("us-co", "manual", "2026-01-04-manual")
MORE = ("us", "statute", "2026-01-05-more")
SECTION = "us/statute/20/1087e"
UNIT = SECTION + "/q/4"
INCOME = "us/statute/26/62"
RULE = "us/regulation/7/273/2"
PAGE = "us-co/manual/loans/page-1/block-2"
OLD = "(a) Income is pay. (b) Pay is wages. (c) Other terms."
NEW = "(a) Income is pay. (b) Pay is wages and tips. (c) Other terms."


def _write(root, scope, texts):
    _write_rows(
        root,
        scope,
        [
            {"citation_path": path, **(row if isinstance(row, dict) else {"body": row})}
            for path, row in texts.items()
        ],
    )


def _verdict(
    root,
    text,
    before,
    after,
    *,
    unit=UNIT,
    scope=LOANS,
    sets=(TAX, TAX_NEXT),
    beside=None,
    both=(),
    change=None,
    **options,
):
    """The unit has ``text``; the set with ``before`` gives way to one with ``after``."""

    _write(root, scope, {unit: text, **(beside or {})})
    _write(root, sets[0], before)
    _write(root, sets[1], after)
    old, new = [scope, sets[0], *both], [scope, sets[1], *both]
    attestation = _real_attestation(root, old, unit)
    a, b = _signed(root, "rel-a", old), _signed(root, "rel-b", new)
    keys = [TEST_RELEASE_PUBLIC_KEY]
    views = {"view_a": corpus_view(root, a, keys), "view_b": corpus_view(root, b, keys)}
    return classify_attestation_carry(
        attestation,
        target=b,
        attested_releases=[a],
        cited_paths=options.get("cited", (unit,)),
        dependency_paths=options.get("dependencies", ()),
        **(change(views) if change else views),
    )


def _carries(verdict):
    assert verdict.status in {CarryStatus.CARRIED, CarryStatus.CONTEXT_CHANGED}, verdict
    if verdict.status is CarryStatus.CONTEXT_CHANGED:
        assert all("names a section" in reason for reason in verdict.reasons), verdict
    return verdict.status is CarryStatus.CARRIED


@pytest.mark.parametrize(
    "text, carries",
    [
        ("Income has the meaning in section 62 of title 26.", False),
        ("Income has the meaning in section 62.", False),
        ("Income as in 26 U.S.C. 62(b).", False),
        ("Income as in 26 U.S.C. 62(a).", True),
        ("Income as in 26 U.S.C. 62(a), and section 62 for pay.", False),
        ("Income as in 26 U.S.C. 62(a) or (b).", False),
        ("Income as in 26 U.S.C. 62(z).", False),
        ("Income as in sections 60 through 65 of title 26.", False),
        ("Income as in sections 63 through 65 of title 26.", True),
        ("Income as in section 62 of title 42.", True),
        ("Income as in 42 U.S.C. 62.", True),
        ("Income as in section 62 of title 4 of the Example Act.", False),
        ("Income as in section 61.", True),
        ("A person has 62 years.", True),
        ("Income (as defined in section 62(b)) counts.", False),
        ("Income as in section\u00a062.", False),
        ("Income as in sec\u00adtion 62.", False),
        ("Income as in section\u200b62.", False),
    ],
)
def test_a_named_section_has_the_same_words(tmp_path, text, carries):
    paragraphs = {
        f"{INCOME}/a": "(a) Income is pay.",
        f"{INCOME}/c": "(c) Other terms.",
    }
    verdict = _verdict(
        tmp_path,
        text,
        {INCOME: OLD, **paragraphs, f"{INCOME}/b": "(b) Pay is wages."},
        {INCOME: NEW, **paragraphs, f"{INCOME}/b": "(b) Pay is wages and tips."},
    )
    assert _carries(verdict) is carries, verdict
    if not carries:
        assert "us/statute/26/62" in verdict.reasons[0]


def test_white_space_a_heading_and_a_note_do_not_count(tmp_path):
    before = {INCOME: {"body": OLD, "heading": "Income"}}
    after = {
        INCOME: {
            "body": OLD.replace(" ", "\n  "),
            "heading": "Income defined",
            "metadata": {"note": "1"},
        }
    }
    assert _carries(_verdict(tmp_path, "See section 62.", before, after))


@pytest.mark.parametrize(
    "text, carries",
    [
        ("Apply 7 CFR 273.2(b).", False),
        ("Apply 7 C.F.R. § 273.2(a).", True),
        ("Apply § 273.2.", False),
        ("Apply 45 CFR 273.2.", True),
        ("Apply 7 CFR 273.1 through 273.9.", False),
        ("Apply 7 CFR 272.1 through 272.9.", True),
        ("Apply 7 CFR 273.3 through 273.9.", True),
        ("Apply section 273.", True),
        ("Apply sections 270 through 280.", True),
    ],
)
@pytest.mark.parametrize("unit, scope", [(UNIT, LOANS), (PAGE, MANUAL)])
def test_a_named_federal_rule_has_the_same_words(tmp_path, text, carries, unit, scope):
    rows = {f"{RULE}/a": "(a) Income is pay."}
    verdict = _verdict(
        tmp_path,
        text,
        {RULE: OLD, **rows, f"{RULE}/b": "(b) Pay is wages."},
        {RULE: NEW, **rows, f"{RULE}/b": "(b) Pay is wages and tips."},
        unit=unit,
        scope=scope,
        sets=(RULES, RULES_NEXT),
    )
    assert _carries(verdict) is carries, verdict


def test_the_texts_of_what_the_module_reads_count(tmp_path):
    other = "us/statute/20/1099"
    beside = {other: "Income has the meaning in section 62 of title 26."}
    for kind in ("cited", "dependencies"):
        options = {"beside": beside, kind: (UNIT, other)}
        verdict = _verdict(
            tmp_path, "No name.", {INCOME: OLD}, {INCOME: NEW}, **options
        )
        assert not _carries(verdict), kind
    verdict = _verdict(
        tmp_path, "No name.", {INCOME: OLD}, {INCOME: NEW}, beside=beside
    )
    assert _carries(verdict)


@pytest.mark.parametrize(
    "act, section, carries",
    [
        ("It adds (4): income as in section 62.", "Income as in section 62.", True),
        ("It adds (4): income as in section 62.", "Income.", False),
        ("It adds (4) to section 1087e, and no more.", "Income.", True),
        ("It adds (4): sections 60 through 65.", "See sections 60 through 65.", True),
        ("It adds (4): sections 60 through 65.", "See section 60.", False),
    ],
)
def test_a_name_in_a_signed_act_counts_when_the_section_does_not_print_it(
    tmp_path, act, section, carries
):
    """The unit's own paragraph has no name; its act prints all of (q)."""

    row = {
        "body": act,
        "metadata": {"document_type": "amendment_act", "amendment_target": UNIT},
    }
    _write(tmp_path, MORE, {"us/statute/public-law/119-99-section-1": row})
    verdict = _verdict(
        tmp_path,
        "(4) A plain rule.",
        {INCOME: OLD},
        {INCOME: NEW},
        beside={SECTION: section},
        both=(MORE,),
    )
    assert _carries(verdict) is carries, verdict


def test_a_section_that_only_the_new_release_has_is_no_change(tmp_path):
    other = {"us/statute/26/1": "Another section."}
    verdict = _verdict(tmp_path, "See section 62.", other, {**other, INCOME: NEW})
    assert _carries(verdict)


@pytest.mark.parametrize("name", ["62", "62(b)", "62(z)"])
def test_other_rows_for_the_same_words_are_no_change(tmp_path, name):
    """The new set cuts the section into paragraphs, and has rows without text."""

    act = {"us/statute/public-law/119-99-section-7": "An act."}
    bare = {"us/statute/26": {"heading": "Tax", "body": None}}
    bare[f"{INCOME}/e"] = {"heading": "Other", "body": None}
    verdict = _verdict(
        tmp_path,
        f"See section {name}.",
        {INCOME: OLD, **act, **bare},
        {INCOME: OLD, **act, **bare, f"{INCOME}/b": "(b) Pay is wages."},
    )
    assert _carries(verdict), verdict


@pytest.mark.parametrize("words, carries", [("(b) Pay.", True), ("(b) Tips.", False)])
def test_a_section_that_neither_release_gives_as_one_text_keeps_its_rows(
    tmp_path, words, carries
):
    part = f"{INCOME}/b"
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        {part: "(b) Pay."},
        {part: words},
        change=lambda views: _no_section_text(views, "view_a", "view_b"),
    )
    assert _carries(verdict) is carries, verdict


def test_a_name_in_an_act_on_a_state_law_counts(tmp_path):
    unit = "us-co/statute/26/1/a"
    state = ("us-co", "statute", "2026-01-06-state")
    row = {
        "body": "It adds (a): income as in section 62 of title 26.",
        "metadata": {"document_type": "amendment_act", "amendment_target": unit},
        "source_path": "sources/us-co/statute/2026-01-06-state/act.xml",
    }
    beside = {"us-co/statute/session-law/26-7": row}
    options = {"unit": unit, "scope": state, "beside": beside}
    verdict = _verdict(tmp_path, "(a) A.", {INCOME: OLD}, {INCOME: NEW}, **options)
    assert not _carries(verdict)


def test_a_section_that_leaves_is_a_change(tmp_path):
    other = {"us/statute/26/1": "Another section."}
    verdict = _verdict(tmp_path, "See section 62.", {**other, INCOME: OLD}, other)
    assert not _carries(verdict)


@pytest.mark.parametrize(
    "words, carries", [("(b) Pay is wages.", True), ("(b)", False)]
)
@pytest.mark.parametrize("kept", [False, True])
def test_a_part_of_a_section_that_the_attested_release_has_keeps_its_words(
    tmp_path, words, carries, kept
):
    """The old release has paragraph (b) alone, in the replaced set or beside it."""

    part = {f"{INCOME}/b": "(b) Pay is wages.", f"{INCOME}/e": {"body": None}}
    part["us/statute/public-law/119-99-section-7"] = "An act."
    other = {"us/statute/26/1": "Another section."}
    after = {**other, INCOME: f"(a) Income is pay. {words} (c) Other terms."}
    if not kept:
        before, both = {**other, **part}, ()
    else:
        _write(tmp_path, MORE, part)
        before, both = other, (MORE,)
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        before,
        after,
        both=both,
        change=_no_section_text if kept else None,
    )
    assert _carries(verdict) is carries, verdict


def _no_section_text(views, *sides):
    """These releases do not give section 62 as one text."""

    def without(text, path):
        if path == INCOME:
            raise ValueError("not one text")
        return text(path)

    for side in sides or ("view_a",):
        text = functools.partial(without, views[side].text)
        views[side] = dataclasses.replace(views[side], text=text)
    return views


@pytest.mark.parametrize("body, carries", [("A term.", True), ("New term.", False)])
def test_a_row_with_words_that_the_section_does_not_show_counts(
    tmp_path, body, carries
):
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        {INCOME: OLD, f"{INCOME}/d": "A term."},
        {INCOME: OLD, f"{INCOME}/d": body},
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize("missing", ["text", "row_records"])
@pytest.mark.parametrize("side", ["view_a", "view_b"])
def test_without_the_texts_nothing_carries(tmp_path, side, missing):
    def without(views):
        return {**views, side: dataclasses.replace(views[side], **{missing: None})}

    options = {"change": without, "sets": (TAX, TAX)}
    verdict = _verdict(tmp_path, "A rule.", {INCOME: OLD}, {INCOME: OLD}, **options)
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert "cannot be compared" in verdict.reasons[0]


@pytest.mark.parametrize(
    "text, names",
    [
        ("sections 1078, 1087e(q), or 1098e", "1078 1087e/q 1098e"),
        ("sections 1071(a), (b), or (c), 1070", "1071 1070"),
        ("section 1071 (relating to loans) and 1070", "1071 1070"),
        ("section 1071 (or 1070)", "1071 1070"),
        ("section 1071; (2) other pay", "1071"),
        ("(as defined in section 62(a) (of title 26))", "62"),
        ("(as defined in section 62(a))", "62/a"),
        ("section 62(a)(2)(D) of title 26", "62/a/2/D@26"),
        ("20 U.S.C. 1070 to 1087", "1070@20 1087"),
        ("20 U.S.C. 1060-80", "1060-80@20"),
        ("42 usc § 1396r-8(k)", "1396r-8/k@42"),
        ("7 CFR § 273.2(i)(4)(iii)(B)", "273.2/i/4/iii/B@7"),
        ("§§ 273.2(i) and 273.10(e)", "273.2/i 273.10/e"),
        ("section 1071 of this title or 1070 of this title", "1071 1070"),
        ("section 1087² of title 20", "1087@20"),
        ("sections 1071 and/or 1072", "1071 1072"),
        ("$62 for 62 persons on the 62nd day", ""),
        ("1098e is the plan", "1098e"),
    ],
)
def test_the_sections_that_a_text_names(text, names):
    found = {
        number + paragraph + (f"@{title}" if title else "")
        for number, paragraph, title in carry._sections_named(text)[0]
    }
    assert found == set(names.split())


@pytest.mark.parametrize(
    "text, ranges",
    [
        ("sections 1071 through 1078", {((1071,), (1078,))}),
        ("sections 1071 and 1078", set()),
        ("sections 1060-80", {((1060,), (1080,))}),
        ("7 CFR 273.1 to 273.9", {((273, 1), (273, 9))}),
        ("sections 1071a\u2013 1078b", {((1071,), (1078,))}),
    ],
)
def test_the_ranges_that_a_text_names(text, ranges):
    assert carry._sections_named(text)[1] == ranges
