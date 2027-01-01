"""Rule 7 of the corpus attestation carry: a text names a section that changes.

The shape is that of 20 U.S.C. 1087e(q)(4), which takes its income from section
62 of title 26: the file cites its own section only. Synthetic text only.
"""

from __future__ import annotations

import dataclasses
import functools
import re

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode import reviewed_section_changes as reviewed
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
        ("Income as in section 62 of title 4, Example Act.", False),
        ("Income as in sections 60-65 of title 26.", False),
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
        ("[273.2(b)] Pay is wages.", False),
        ("[273.2(a)] Income is pay.", True),
        ("Apply 7 CFR 273.1-273.9.", False),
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
        ("It adds (4): as in section 62 of title 26.", "See 26 U.S.C. 62(a).", True),
        ("It adds (4): as in section 62 of title 26.", "See 42 U.S.C. 62.", False),
        ("It adds (4): sections 60 through 65.", "See sections 60 through 65.", True),
        ("It adds (4): sections 60 through 65.", "See section 60.", False),
    ],
)
@pytest.mark.parametrize("cited", [False, True])
def test_a_name_in_a_signed_act_counts_when_the_section_does_not_print_it(
    tmp_path, act, section, carries, cited
):
    """The unit's own paragraph has no name; its act prints all of (q)."""

    row = {
        "body": act,
        "metadata": {"document_type": "amendment_act", "amendment_target": UNIT},
    }
    path = "us/statute/public-law/119-99-section-1"
    _write(tmp_path, MORE, {path: row})
    verdict = _verdict(
        tmp_path,
        "(4) A plain rule.",
        {INCOME: OLD},
        {INCOME: NEW},
        beside={SECTION: section},
        both=(MORE,),
        cited=(UNIT, path) if cited else (UNIT,),
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize(
    "name, carries",
    [("section 1087e", True), ("20 U.S.C. 1087e", True), ("26 U.S.C. 1087e", False)],
)
def test_an_act_that_names_the_section_of_the_unit(tmp_path, name, carries):
    """The same number in title 26 is another section."""

    row = {
        "body": f"It adds (4) to {name}.",
        "metadata": {"document_type": "amendment_act", "amendment_target": UNIT},
    }
    _write(tmp_path, MORE, {"us/statute/public-law/119-99-section-1": row})
    other = "us/statute/26/1087e"
    verdict = _verdict(
        tmp_path,
        "(4) A plain rule.",
        {other: OLD},
        {other: NEW},
        beside={SECTION: "Income."},
        both=(MORE,),
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize(
    "name, carries",
    [("section 1087e", True), ("20 U.S.C. 1087e", True), ("section 1087f", False)],
)
def test_an_act_that_names_the_own_section_while_a_part_of_it_changes(
    tmp_path, name, carries
):
    """The unit is (q)(4); another set has (z) of the section."""

    row = {
        "body": f"It adds (4) to {name}.",
        "metadata": {"document_type": "amendment_act", "amendment_target": UNIT},
    }
    _write(tmp_path, MORE, {"us/statute/public-law/119-99-section-1": row})
    parts = [f"{SECTION}/z", "us/statute/20/1087f"]
    verdict = _verdict(
        tmp_path,
        "(4) A plain rule.",
        dict.fromkeys(parts, OLD),
        dict.fromkeys(parts, NEW),
        beside={SECTION: "Income."},
        both=(MORE,),
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize("error", [ValueError, carry.CitationNotFound])
def test_an_act_on_a_unit_whose_section_is_not_one_text(tmp_path, error):
    row = {
        "body": "It adds (4): income as in section 62.",
        "metadata": {"document_type": "amendment_act", "amendment_target": UNIT},
    }
    _write(tmp_path, MORE, {"us/statute/public-law/119-99-section-1": row})
    verdict = _verdict(
        tmp_path,
        "(4) A.",
        {INCOME: OLD},
        {INCOME: NEW},
        beside={SECTION: "Income as in section 62."},
        both=(MORE,),
        change=lambda views: _without(views, ("view_a", "view_b"), SECTION, error),
    )
    assert not _carries(verdict)


@pytest.mark.parametrize("after, carries", [(OLD, True), (NEW, False)])
def test_an_act_on_a_unit_whose_section_has_no_row(tmp_path, after, carries):
    row = {
        "body": "It adds (4): income as in section 62.",
        "metadata": {"document_type": "amendment_act", "amendment_target": UNIT},
    }
    _write(tmp_path, MORE, {"us/statute/public-law/119-99-section-1": row})
    options = {"both": (MORE,), "change": lambda views: _absent(views, SECTION)}
    verdict = _verdict(tmp_path, "(4) A.", {INCOME: OLD}, {INCOME: after}, **options)
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize(
    "before, after",
    [
        ("The rate is 7\u00bd percent.", "The rate is 7 percent."),
        ("The rate is 33\u2153 percent.", "The rate is 33\u2154 percent."),
        ("Pay is wages\u00b2.", "Pay is wages."),
    ],
)
def test_a_fraction_and_a_raised_number_count(tmp_path, before, after):
    verdict = _verdict(tmp_path, "See section 62.", {INCOME: before}, {INCOME: after})
    assert not _carries(verdict)


@pytest.mark.parametrize("name", ["1396u\u20131", "1396u-1"])
def test_a_section_with_a_long_dash_in_its_path(tmp_path, name):
    path = "us/statute/42/1396u\u20131"
    verdict = _verdict(
        tmp_path, f"See section {name} of title 42.", {path: OLD}, {path: NEW}
    )
    assert not _carries(verdict)


@pytest.mark.parametrize(
    "lead, carries",
    [("Income includes:", True), ("Income does not include:", False)],
)
@pytest.mark.parametrize("level", ["section", "paragraph"])
def test_the_words_that_lead_to_a_named_paragraph_count(tmp_path, lead, carries, level):
    """A change behind the first paragraph of a level does not count."""

    def rows(words, end):
        top, own = (
            (words, "(a) Pay:") if level == "section" else ("Terms.", f"(a) {words}")
        )
        first = "(1) wages;"
        return {
            INCOME: f"{top} {own} {first} (2) tips. (b) {end}",
            f"{INCOME}/a": f"{own} {first} (2) tips.",
            f"{INCOME}/a/1": first,
        }

    verdict = _verdict(
        tmp_path,
        "See section 62(a)(1) of title 26.",
        rows("Income includes:", "Old."),
        rows(lead, "New."),
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize(
    "lead",
    [
        "Subject to section 7(a), income {}:",
        "Except in paragraph (i)(4), income {}:",
        "Under clause (1) of this section, income {}:",
        "Except in paragraph (1), income {}:",
        "Except in paragraphs (1), income {}:",
        "Except in paragraphs (1) and (2), income {}:",
        "Except in (1) through (4), income {}:",
        "Except in (b)(1), income {}:",
        "Except in section (a), income {}:",
        "Except in sections (a), income {}:",
        "Except in clause (i), income {}:",
        "Except in clauses (i), (ii), income {}:",
        "Except in item (1), income {}:",
        "Subject to section 7 (a), income {}:",
        "Except in paragraphs (b) or (1), income {}:",
        "Except in paragraphs (b) and (i), income {}:",
        "Under (1) of this section, income {}:",
    ],
)
def test_a_paragraph_that_the_lead_names_does_not_end_it(tmp_path, lead):
    def rows(word):
        own = f"(a) {lead.format(word)} (1) wages;"
        return {INCOME: own, f"{INCOME}/a": own, f"{INCOME}/a/1": "(1) wages;"}

    text = "See section 62(a)(1) of title 26."
    verdict = _verdict(tmp_path, text, rows("includes"), rows("does not include"))
    assert not _carries(verdict)


@pytest.mark.parametrize("marks", ["a1", "1a", "iA", "Ai"])
def test_each_first_mark_of_a_level_ends_the_lead(tmp_path, marks):
    top, step = marks

    def rows(end):
        own = f"({top}) Income ({step}) wages; {end}"
        path = f"{INCOME}/{top}"
        return {INCOME: f"Terms. {own}", path: own, f"{path}/{step}": "wages;"}

    text = f"See section 62({top})({step}) of title 26."
    assert _carries(_verdict(tmp_path, text, rows("tips."), rows("gifts.")))


@pytest.mark.parametrize("own_row", [True, False])
@pytest.mark.parametrize(
    "extra, carries",
    [({}, True), ({f"{INCOME}/z": "(z) A new term."}, False)],
)
def test_a_new_row_of_a_section_that_is_not_one_text_counts(
    tmp_path, extra, carries, own_row
):
    """Without a row of the section itself the old release has parts of it only."""

    part = {f"{INCOME}/b": "(b) Pay."}
    if own_row:
        part[INCOME] = {"heading": "Income", "body": None}
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        part,
        {**part, **extra, f"{INCOME}/b/1": "Pay."},
        change=lambda views: _no_section_text(views, "view_a", "view_b"),
    )
    assert _carries(verdict) is (carries or not own_row), verdict


@pytest.mark.parametrize(
    "after, carries",
    [("(b) Pay. (c) Tips.", False), ("(a) New words. (b) Pay.", True)],
)
def test_a_change_before_or_behind_a_named_paragraph(tmp_path, after, carries):
    """Only the words before the first paragraph lead to (b)."""

    old = "(a) Old words. (b) Pay." if carries else "(b) Pay."
    own = "(b) Pay." if carries else "(b) Pay. (c) Tips."
    verdict = _verdict(
        tmp_path,
        "See section 62(b) of title 26.",
        {INCOME: old, f"{INCOME}/b": "(b) Pay."},
        {INCOME: after, f"{INCOME}/b": own},
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize("lead, carries", [("Terms.", True), ("No terms.", False)])
@pytest.mark.parametrize("left", [True, False])
def test_a_paragraph_in_a_text_without_marks(tmp_path, lead, carries, left):
    """The new release can have its words in the section alone."""

    part = {f"{INCOME}/e": "Pay is wages."}
    verdict = _verdict(
        tmp_path,
        "See section 62(e) of title 26.",
        {INCOME: "Terms. Pay is wages.", **part},
        {INCOME: f"{lead} Pay is wages.", **(part if left else {})},
    )
    assert _carries(verdict) is carries, verdict


def test_a_row_that_leaves_a_section_that_is_not_one_text_counts(tmp_path):
    part = {INCOME: {"heading": "Income", "body": None}, f"{INCOME}/b": "(b) Pay."}
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        {**part, f"{INCOME}/c": "(c) Tips."},
        part,
        change=lambda views: _no_section_text(views, "view_a", "view_b"),
    )
    assert not _carries(verdict)


def test_a_part_keeps_its_words_in_a_row_that_the_text_does_not_show(tmp_path):
    part = {f"{INCOME}/d": "A term."}
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        part,
        {**part, INCOME: OLD},
        change=lambda views: _absent(views, INCOME),
    )
    assert _carries(verdict), verdict


def test_a_cited_text_that_cannot_be_read_stops_the_file(tmp_path):
    def unread(views):
        def text(path):
            raise ValueError("not one text")

        views["view_a"] = dataclasses.replace(views["view_a"], text=text)
        return views

    verdict = _verdict(tmp_path, "A.", {INCOME: OLD}, {INCOME: NEW}, change=unread)
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert "cannot be read" in verdict.reasons[0]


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
        change=(lambda views: _absent(views, INCOME)) if kept else None,
    )
    assert _carries(verdict) is carries, verdict


def _without(views, sides, missing, error):
    def without(text, path):
        if path == missing:
            raise error(path)
        return text(path)

    for side in sides:
        text = functools.partial(without, views[side].text)
        views[side] = dataclasses.replace(views[side], text=text)
    return views


def _no_section_text(views, *sides):
    """These releases have section 62 and do not give it as one text."""

    return _without(views, sides, INCOME, ValueError)


def _absent(views, path):
    """The attested release does not have this section."""

    return _without(views, ("view_a",), path, carry.CitationNotFound)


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
        ("sections 1071(a), (b), or (c), 1070", "1071/a,/b,/c 1070"),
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
        ("[273.2(i)] The following households", "273.2/i"),
        ("It is $273.20 or 1.5 times", "1.5"),
        ("7CFR273.2 and 7 CFR273.2", "273.2"),
        ("IRC 62 and I.R.C. section 63", "62 63"),
        ("7 CFR 273.2 and 42 U.S.C. 1396a", "273.2@7 1396a@42"),
        ("United States Code 62", "62"),
        ("26 U.S.C.A. \u00a7 62", "62"),
        ("Sec. 62, sect. 63", "62 63"),
        ("section 36B(c) of title 26", "36b/c@26"),
        ("section 62 of title 4, Example Act", "62"),
        ("section 62 of title 42, United States Code", "62@42"),
        ("section 62 of title 42, U.S.C.", "62@42"),
        ("sections 61, as amended, 62", "61 62"),
        ("sections 61 et seq., 62", "61 62"),
        ("section 61 as well as 62", "61 62"),
        ("sections 61 plus 62", "61 62"),
        ("sections 61 nor 62", "61 62"),
        ("sections 61 note and 62", "61 62"),
        ("sections 61 but not 62", "61 62"),
        ("sections 61 including 62", "61 62"),
        ("sections 61 & 62; 63", "61 62 63"),
        ("\u00a7 61, \u00a7\u00a7 62 and section 63", "61 62 63"),
        ("section 61 of title 26, and 62", "61@26 62"),
        ("section 61 of title 26 to 62", "61@26 62"),
        ("section 62(a) and subsection (c)", "62"),
        ("section 62(a) of this title and (b)", "62"),
        ("section 62(a) through (c)", "62/a-/c"),
        ("section 1396u\u20131 of title 42", "1396u-1@42"),
        ("sections 62\u200band 63", "62 63"),
        *(
            (f"section 1396u{dash}1", "1396u-1")
            for dash in "\u2010\u2011\u2012\u2014\u2212"
        ),
        ("section 62 notes and 63", "62 63"),
        ("section 62 note and 63", "62 63"),
        ("section 62 of such title or 63", "62 63"),
        ("section 62 of that title or 63", "62 63"),
        ("section 62 of the Code or 63", "62 63"),
        ("section 62 of the Act or 63", "62 63"),
        ("section 62 of this title and/or 63", "62 63"),
        ("sections 62 of this title, 63 of this title", "62 63"),
        ("section 62 and \u00a7 63", "62 63"),
        ("section 62 and section 63", "62 63"),
        ("26 U.S. Code 62", "62"),
        ("26 U.S.C.A. 62", "62"),
        ("26 U.S.C. \u00a7 62", "62@26"),
        ("26 U.S.C. section 62", "62"),
        ("Pub. L. 99-272, division A, \u00a7 62", "62@law"),
        ("Pub. L. 99-272, sec. 62", "62@law"),
        ("section 62(a) thru (c)", "62/a-/c"),
        ("section 62(a) to (c)", "62/a-/c"),
        ("section 62(a) and paragraph (b)", "62"),
        ("section 62(a) and clause (b)", "62"),
        ("section 1396 o of this title", "1396 1396o"),
        ("See section 62\no Income counts.", "62 62o"),
        (
            "sections 1395 l(b) and 1397\u00a0ll of title 42",
            "1395 1395l/b 1397ll@42",
        ),
        ("42 U.S.C. 1396 o-1", "1396@42 1396o-1@42"),
        ("sections 61 and 62 U.S. citizens", "61 62"),
        ("section 61 and 42 U.S. Code 62", "61 62"),
        ("section 61 and 42 USC 62", "61 62@42"),
        ("$1396 o of pay", ""),
        ("section 62 or other terms", "62"),
        ("7 CFR 273.12(c)", "273.12/c@7"),
        ("42 U.S.C. 301 et seq., 401 et seq., 1201 et seq.", "301@42 401 1201"),
        ("Pub. L. 103-286 \u00a7 1(a), 108 Stat. 1450", "1/a@law"),
        ("Public Law 99\u2013272, title XIX, \u00a7 9505(a)", "9505/a@law"),
        ("Pub. L. No. 99-272, div. A, title II, section 62", "62@law"),
        ("section 62(a) of Public Law 99-272", "62/a@law"),
        ("section 62 of title 26, Pub. L. 99-272", "62"),
        ("Pub. L. 117-2, section 62 of the Internal Revenue Code of 1986", "62"),
        ("Public Law 119-21, section 62(a)(1) of such Code", "62/a/1"),
        ("Public Law 119-21, section 62 of this title", "62"),
        ("Public Law 119-21, section 62 of title 26", "62@26"),
        ("Public Law 119-21, section 62, title 26", "62"),
        ("Public Law 119-21, section 62 (as in effect) of title 26", "62"),
        ("Public Law 119-21, section 62 of the IRC", "62"),
        ("Public Law 119-21, section 62 of the I.R.C.", "62"),
        ("as amended by Public Law 117-2, section 62 gives income", "62"),
        ("Public Law 119-21, section 62 of the Act. The Code", "62@law"),
        ("Public Law 119-21, section 273.2", "273.2"),
        ("Pub. L. 119-21, \u00a7 273.2(b)", "273.2/b"),
        ("Public Law 119-21, section 1396a(a)", "1396a/a"),
        ("26 U.S.C. 62 of Public Law 119-21", "62@26"),
        ("Pub. L. 99-272 and section 62", "62"),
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
        ("sections 1071 thru 1078", {((1071,), (1078,))}),
        ("section 1071 of title 20 to 1078", {((1071,), (1078,))}),
        ("7 CFR 273.1-273.9", {((273, 1), (273, 9))}),
        ("7 CFR 273.1-9", {((273, 1), (273, 9))}),
        ("42 U.S.C. 1396a-1396v", {((1396,), (1396,))}),
        ("7 U.S.C. 2011-2036d", {((2011,), (2036,))}),
        ("7 U.S.C. 2011-36d", {((2011,), (2036,))}),
        ("section 60 through section 65", {((60,), (65,))}),
        ("\u00a7 60 to \u00a7 65", {((60,), (65,))}),
        ("42 U.S.C. 1396r-8", set()),
    ],
)
def test_the_ranges_that_a_text_names(text, ranges):
    assert carry._sections_named(text)[1] == ranges


SAME_FILE = "sources/us/{}/{}/fixture-source.txt"


def _from_file(scope, texts, file=None):
    """Rows that rest on the publisher's file of their set, the same in each set."""

    source_path = file or SAME_FILE.format(scope[1], scope[2])
    return {
        path: {"body": body, "source_path": source_path} for path, body in texts.items()
    }


@pytest.mark.parametrize(
    "text", ["See section 62 of title 26.", "See section 62(b) of title 26."]
)
@pytest.mark.parametrize(
    "after", [{INCOME: NEW}, {INCOME: NEW, f"{INCOME}/b": "(b) Other."}]
)
def test_a_repaired_copy_of_the_same_publisher_file_is_the_same_law(
    tmp_path, text, after
):
    verdict = _verdict(
        tmp_path, text, _from_file(TAX, {INCOME: OLD}), _from_file(TAX_NEXT, after)
    )
    assert _carries(verdict), verdict


@pytest.mark.parametrize("side", ["before", "after", "both"])
def test_a_row_without_a_signed_publisher_file_is_compared(tmp_path, side):
    """Its file is no artifact of the release."""

    known = side == "after", side == "before"
    before, after = (
        _from_file(scope, {INCOME: body}, None if good else "sources/us/other.txt")
        for scope, body, good in zip((TAX, TAX_NEXT), (OLD, NEW), known, strict=True)
    )
    assert not _carries(_verdict(tmp_path, "See section 62.", before, after))


def _hashed(views, hashes):
    """Each release signs the publisher's file ``name`` with ``hashes[name]``."""

    return {
        side: dataclasses.replace(view, source_sha256=hashes.get)
        for side, view in views.items()
    }


@pytest.mark.parametrize(
    "before, after, carries",
    [
        ({"": "x"}, {"": "x"}, True),
        ({"": "x"}, {"": "y"}, False),
        ({"": "x", "/b": "x"}, {"": "x"}, True),
        ({"": "x"}, {"": "x", "/b": "y"}, False),
        ({"": "x", "/b": "y"}, {"": "x"}, False),
        ({"": "x", "/b": "y"}, {"": "x", "/b": "y"}, True),
        # A new row comes from the file of the row above it, or of another row.
        ({"": "x", "/b": "y"}, {"": "x", "/b": "y", "/b/1": "y"}, True),
        ({"": "x", "/b": "y"}, {"": "x", "/b": "y", "/c": "y"}, False),
        # A row that is gone: its words can come from the file of the row above it.
        ({"": "x", "/b": "y", "/c": "y"}, {"": "x", "/b": "y"}, False),
        ({"": "x", "/b": "y", "/b/1": "y"}, {"": "x", "/b": "y"}, True),
        # Without a row above it the words are compared: all of (b) is there.
        ({"/b": "y"}, {"/b": "y", "/c": "y"}, True),
        # Each row has the file of the other one.
        ({"": "x", "/b": "y"}, {"": "y", "/b": "x"}, False),
        ({"": "x", "/b": "none"}, {"": "x", "/b": "none"}, False),
    ],
)
def test_every_row_rests_on_the_same_publisher_file(tmp_path, before, after, carries):
    def rows(files, body):
        return {
            INCOME + step: {
                "body": "(b) Pay is wages." if step else body,
                "source_path": name,
            }
            for step, name in files.items()
        }

    verdict = _verdict(
        tmp_path,
        "See section 62.",
        rows(before, OLD),
        rows(after, OLD.replace("pay", "gain")),
        change=lambda views: _hashed(views, {"x": "1", "y": "2"}),
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize("file", ["x", "y"])
def test_a_new_row_below_a_row_that_stays_rests_on_its_file(tmp_path, file):
    """Of section 62 only (b), which is from an act, is in the replaced set."""

    _write(tmp_path, MORE, {INCOME: {"body": OLD, "source_path": "x"}})
    act = {f"{INCOME}/b": {"body": "(b) Pay.", "source_path": "y"}}
    more = {f"{INCOME}/b/1": {"body": "(1) Tips.", "source_path": "y"}}
    new = {f"{INCOME}/c": {"body": "(c) New terms.", "source_path": file}}
    for extra, expected in ((more, True), (new, False)):
        for rows in ((act, {**act, **extra}), ({**act, **extra}, act)):
            verdict = _verdict(
                tmp_path,
                "See section 62.",
                *rows,
                both=(MORE,),
                change=lambda views: _hashed(views, {"x": "1", "y": "2"}),
            )
            assert _carries(verdict) is expected, verdict


def test_a_new_row_rests_on_the_nearest_row_above_it_that_stays(tmp_path):
    """(b) stays and is from another file than the section and the new (b)(1)."""

    _write(tmp_path, MORE, {f"{INCOME}/b": {"body": "(b) Pay.", "source_path": "x"}})
    old = {INCOME: {"body": OLD, "source_path": "y"}}
    new = {f"{INCOME}/b/1": {"body": "(1) Tips.", "source_path": "y"}}
    for rows in ((old, {**old, **new}), ({**old, **new}, old)):
        verdict = _verdict(
            tmp_path,
            "See section 62.",
            *rows,
            both=(MORE,),
            change=lambda views: _hashed(views, {"x": "1", "y": "2"}),
        )
        assert not _carries(verdict)


def test_only_a_publisher_file_is_a_source(tmp_path):
    """A row file is signed too, but no publisher gave it."""

    path = "provisions/us/statute/2026-01-02-title-26.jsonl"
    _write(tmp_path, TAX, {INCOME: OLD})
    release = _signed(tmp_path, "rel", [TAX])
    view = corpus_view(tmp_path, release, [TEST_RELEASE_PUBLIC_KEY])
    signed = [row.path.removeprefix("data/corpus/") for row in release.artifacts]
    assert path in signed
    known = {name for name in signed if view.source_sha256(name)}
    assert known and all(name.startswith("sources/") for name in known)


def test_a_view_that_does_not_know_the_publisher_files_compares_the_words(tmp_path):
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        _from_file(TAX, {INCOME: OLD}),
        _from_file(TAX_NEXT, {INCOME: NEW}),
        change=lambda views: {
            side: dataclasses.replace(view, source_sha256=None)
            for side, view in views.items()
        },
    )
    assert not _carries(verdict)


def test_a_section_of_a_public_law_is_no_section_of_the_code(tmp_path):
    verdict = _verdict(
        tmp_path, "Pub. L. 99-272, \u00a7 62(a).", {INCOME: OLD}, {INCOME: NEW}
    )
    assert _carries(verdict), verdict


@pytest.mark.parametrize(
    "text, carries",
    [
        ("Income as in 26 U.S.C. 62(a) and (c).", True),
        ("Income as in 26 U.S.C. 62(a), (c).", True),
        ("Income as in 26 U.S.C. 62(a) & (b).", False),
        ("Income as in 26 U.S.C. 62(b) and (c).", False),
        ("Income as in 26 U.S.C. 62(a)-(c).", False),
        ("Income as in 26 U.S.C. 62(a)(1)-(2).", True),
        ("Income as in 26 U.S.C. 62(b)(1)-(2).", False),
        ("Income as in 26 U.S.C. 62(a) and paragraph (c).", False),
        ("Income as in 26 U.S.C. 62(a) and all of (c).", False),
        ("Income as in 26 U.S.C. 62(a), (c), and the table in (b).", False),
        ("Income as in sections 62(a) and (c) of title 42.", True),
        ("Income as in sections 62(a) and (b) of title 42.", True),
    ],
)
def test_each_paragraph_of_a_list_has_the_same_words(tmp_path, text, carries):
    same = {f"{INCOME}/a": "(a) Income is pay.", f"{INCOME}/c": "(c) Other terms."}
    verdict = _verdict(
        tmp_path,
        text,
        {INCOME: OLD, **same, f"{INCOME}/b": "(b) Pay is wages."},
        {INCOME: NEW, **same, f"{INCOME}/b": "(b) Pay is wages and tips."},
    )
    assert _carries(verdict) is carries, verdict


def _section_with(new, old=None):
    """The step for one section, with only the texts that are given."""

    def view(texts):
        def text(path):
            if path not in texts:
                raise ValueError(path)
            return texts[path]

        return dataclasses.make_dataclass("View", ["text"])(text)

    step = object.__new__(carry._ReplacedSections)
    step._views = (view(old or {}), view(new))
    step._all_rows = lambda section: (old or {}, new)
    return step


@pytest.mark.parametrize(
    "paragraphs, given, listed",
    [
        ("/j/2/v,/4/iii/A", "", "/j/2/v /j/4/iii/A"),
        ("/j/2/v,/4/iii/A-/B", "", "/j/2/v /j/4/iii"),
        ("/f/8/i-/iv", "", "/f/8"),
        ("/i/1-/2", "", "/i"),
        ("/a-/c", "", ""),
        ("/a,/c", "", "/a /c"),
        ("/g/3,/h/2/i/A", "", "/g/3 /h/2/i/A"),
        ("/a/1,/c/1,/n/4/iii", "", "/a/1 /c/1 /n/4/iii"),
        ("/j/1/iv,/k", "", "/j/1/iv /k"),
        ("/h/1,/3", "", "/h/1 /h/3"),
        ("/h/1,/3-/4", "", "/h/1 /h"),
        ("/a/10/A/i,/ii", "", "/a/10/A/i /a/10/A/ii"),
        ("/a/10/A/i,/B", "", "/a/10/A/i /a/10/B"),
        ("/hh,/kk", "", "/hh /kk"),
        # Not clear: the whole section.
        ("/hh,/ii", "", ""),
        ("/a,/2", "", ""),
        ("/i/3,/iii", "", ""),
        ("/ab,/cd", "", ""),
        ("/h/1-/3/i", "", ""),
        # A letter or a Roman number: each place must be there, and the next
        # paragraph has no clear place.
        ("/f/1/vii,/i/3", "", ""),
        ("/f/1/vii,/i/3", "/i/3", ""),
        ("/f/1/vii,/i/3", "/i/3 /f/1/i/3", "/f/1/vii /i/3 /f/1/i/3"),
        ("/f/1/vii,/i/3,/4", "/i/3 /f/1/i/3", ""),
        ("/f/1/vii-/i", "/i /f/1/i", ""),
        # A number can stand on two levels.
        ("/h/1/i/A/2,/3", "/h/3 /h/1/i/A/3", "/h/1/i/A/2 /h/3 /h/1/i/A/3"),
        ("/h/1/i/A/2,/3", "/h/1/i/A/3", ""),
    ],
)
def test_the_paragraphs_of_a_list(paragraphs, given, listed):
    step = _section_with({RULE + path: "Words." for path in given.split()})
    assert step._listed(RULE, paragraphs) == {*(listed.split() or [""])}


LEAD = "General rule for each household that applies in the State for the month:"
ONE = "(1) Residency must be shown by a paper that the household can have at home."
TWO = "(2) Identity must be shown by a card or by the word of another person."
WHOLE = f"(a) {LEAD} {ONE} {TWO} (b) Other terms of the office that reads the papers."
PARTS = {
    RULE: WHOLE,
    f"{RULE}/a": f"(a) {LEAD} {ONE} {TWO}",
    f"{RULE}/a/1": ONE,
    f"{RULE}/a/2": TWO,
    f"{RULE}/b": "(b) Other terms of the office that reads the papers.",
}


@pytest.mark.parametrize(
    "paragraph, old, stands",
    [
        ("/a/1", WHOLE, True),
        ("/a/2", WHOLE, True),
        ("/b", WHOLE, True),
        ("/a", WHOLE, True),
        ("/a/1", WHOLE.replace(" ", "\n "), True),
        # Words behind it or in it that are gone, or that are new.
        ("/a/1", WHOLE.replace("home. (2)", "home. Or a bill. (2)"), False),
        ("/a/1", WHOLE.replace("a paper", "two papers"), False),
        ("/b", WHOLE + " A last word.", False),
        ("/a/1", WHOLE.replace("papers.", "papers. Or not."), True),
        # The words next to it or to its lead are other ones: its place is not sure.
        ("/a/2", WHOLE.replace("at home", "at hand"), False),
        ("/a/2", WHOLE.replace("Residency", "Residence"), False),
        # The words that lead to it.
        ("/a/1", WHOLE.replace("each household", "no household"), False),
        ("/a/1", WHOLE.replace("(a) General", "(a) No general"), False),
        ("/a/1", "Not in force. " + WHOLE, False),
        ("/b", "Not in force. " + WHOLE, False),
        ("/a/1", WHOLE.replace(LEAD, ""), False),
        # Another place, or two places.
        ("/a/1", WHOLE.replace(f"{ONE} {TWO}", f"{TWO} {ONE}"), False),
        ("/a/1", f"{ONE} {TWO} " + WHOLE.replace(f"{ONE} ", ""), False),
        ("/b", f"{WHOLE} {WHOLE}", False),
        ("/c", WHOLE, False),
    ],
)
def test_a_paragraph_in_the_older_text_of_the_whole_section(paragraph, old, stands):
    step = _section_with(PARTS, {RULE: old})
    assert step._stands_in_the_older_text(RULE, paragraph) is stands


def test_words_that_lead_to_a_paragraph_can_stand_in_another_one_too():
    other = f"(b) The other rule is: (a) {LEAD}"
    parts = {**PARTS, RULE: f"(a) {LEAD} {ONE} {TWO} {other}", f"{RULE}/b": other}
    step = _section_with(parts, {RULE: parts[RULE]})
    assert step._stands_in_the_older_text(RULE, "/a/1")


def test_a_paragraph_stands_behind_the_words_that_lead_to_it():
    first = (
        "Terms of this part, which hold for each office and for each month in a year."
    )
    lead = "(a) The office reads each paper that a household sends, under this rule:"
    one = "(1) A paper on pay counts only when a person at the office has signed it."
    two = "(2) A paper on rent counts only when the owner of the house has signed it."
    new = {
        RULE: f"{first} {lead} {one} {two}",
        f"{RULE}/a": f"{lead} {one} {two}",
        f"{RULE}/a/1": one,
    }
    # In the older text the paragraph follows the end of these words, which are
    # those of another paragraph, and the words themselves come later.
    old = (
        f"{first} {lead[:55]} no form, {lead[12:]} {one} {two} (b) {first} "
        f"{lead} {one[:60]}"
    )
    for text, stands in ((new[RULE], True), (old, False)):
        step = _section_with(new, {RULE: text})
        assert step._stands_in_the_older_text(RULE, "/a/1") is stands


TEST = "must meet these tests: (1) The income of the household is below the limit; and"


@pytest.mark.parametrize("old_amount, stands", [("$3,000", True), ("$2,000", False)])
def test_a_paragraph_of_another_parent_is_not_the_same_one(old_amount, stands):
    def section(first, second=None):
        parts = {f"{RULE}/a": f"(a) Households with no elderly member {TEST}"}
        parts[f"{RULE}/a/2"] = (
            f"(2) the resources of the household are at or below {first}."
        )
        parts[f"{RULE}/a"] += " " + parts[f"{RULE}/a/2"]
        other = f"(b) Households with an elderly member {TEST} "
        other += f"(2) the resources of the household are at or below {second}."
        return {RULE: " ".join([parts[f"{RULE}/a"], *([other] if second else [])])} | (
            parts
        )

    old = {
        RULE: section(old_amount, "$3,000" if old_amount != "$3,000" else None)[RULE]
    }
    step = _section_with(section("$3,000"), old)
    assert step._stands_in_the_older_text(RULE, "/a/2") is stands


def test_a_text_without_its_mark_has_no_sure_place():
    new = {
        path: text.replace("(a)", "").replace("(1)", "") for path, text in PARTS.items()
    }
    step = _section_with(new, {RULE: new[RULE]})
    assert not step._stands_in_the_older_text(RULE, "/a")
    assert not step._stands_in_the_older_text(RULE, "/a/1")
    assert step._stands_in_the_older_text(RULE, "/b")


def test_an_older_release_with_rows_below_the_section_is_not_one_text():
    old = {RULE: WHOLE, f"{RULE}/b": PARTS[f"{RULE}/b"]}
    assert not _section_with(PARTS, old)._stands_in_the_older_text(RULE, "/a/1")
    assert not _section_with(PARTS, {})._stands_in_the_older_text(RULE, "/a/1")


@pytest.mark.parametrize(
    "new",
    [
        # Twice in the new text, or not in it.
        {**PARTS, RULE: WHOLE + " " + ONE, f"{RULE}/a": f"(a) {LEAD} {ONE} {ONE}"},
        {**PARTS, f"{RULE}/a/1": "(1) Other words."},
    ],
)
def test_a_paragraph_has_one_place_in_the_new_text(new):
    step = _section_with(new, {RULE: new[RULE]})
    assert not step._stands_in_the_older_text(RULE, "/a/1")


def _no_cuts(views):
    """The older release gives the section only, no paragraph of it."""

    def text(path, real=views["view_a"].text):
        if path.startswith(RULE + "/"):
            raise ValueError(path)
        return real(path)

    return {**views, "view_a": dataclasses.replace(views["view_a"], text=text)}


@pytest.mark.parametrize(
    "name, carries",
    [
        ("7 CFR 273.2(a)(1)", True),
        ("7 CFR 273.2(a)(1) and (2)", False),
        # The new words stand directly in front of it.
        ("7 CFR 273.2(b)", False),
        ("7 CFR 273.2(a)", False),
        ("7 CFR 273.2", False),
    ],
)
def test_a_paragraph_is_found_in_the_older_whole_section(tmp_path, name, carries):
    more = TWO + " The office can ask for more."
    after = {path: text.replace(TWO, more) for path, text in PARTS.items()}
    verdict = _verdict(
        tmp_path,
        f"Papers as in {name}.",
        {RULE: WHOLE},
        after,
        sets=(RULES, RULES_NEXT),
        change=_no_cuts,
    )
    assert _carries(verdict) is carries, verdict


def test_a_row_below_the_paragraph_with_other_words_counts(tmp_path):
    after = {**PARTS, f"{RULE}/a/1/i": "(i) Words that the paragraph does not show."}
    verdict = _verdict(
        tmp_path,
        "Papers as in 7 CFR 273.2(a)(1).",
        {RULE: WHOLE},
        after,
        sets=(RULES, RULES_NEXT),
        change=_no_cuts,
    )
    assert not _carries(verdict)


def _review(monkeypatch, section, old, new):
    entry = reviewed.ReviewedSectionChange(
        section,
        reviewed.section_words_sha256(old),
        reviewed.section_words_sha256(new),
        "The older copy lacks a word.",
        ("one", "two"),
    )
    monkeypatch.setattr(reviewed, "REVIEWED_SECTION_CHANGES", (entry,))


@pytest.mark.parametrize(
    "section, old, new, carries",
    [
        (INCOME, OLD, NEW, True),
        (INCOME, OLD.replace(" ", "\n"), NEW, True),
        (INCOME, NEW, OLD, False),
        (INCOME, OLD, NEW + " More.", False),
        (INCOME, OLD + " More.", NEW, False),
        ("us/statute/42/62", OLD, NEW, False),
    ],
)
@pytest.mark.parametrize("name", ["62", "62(b)", "62(a) and (b)"])
def test_a_reviewed_pair_of_texts_is_the_same_law(
    tmp_path, monkeypatch, name, section, old, new, carries
):
    _review(monkeypatch, section, old, new)
    verdict = _verdict(
        tmp_path,
        f"Income as in 26 U.S.C. {name}.",
        {INCOME: OLD, f"{INCOME}/b": "(b) Pay is wages."},
        {INCOME: NEW, f"{INCOME}/b": "(b) Pay is wages and tips."},
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize("side", [0, 1])
def test_a_reviewed_pair_covers_no_row_with_other_words(tmp_path, monkeypatch, side):
    _review(monkeypatch, INCOME, OLD, NEW)
    texts = [{INCOME: OLD}, {INCOME: NEW}]
    texts[side][f"{INCOME}/d"] = "(d) Words that the section does not show."
    verdict = _verdict(tmp_path, "Income as in 26 U.S.C. 62.", *texts)
    assert not _carries(verdict)


def test_a_section_that_is_not_one_text_has_no_reviewed_pair(tmp_path, monkeypatch):
    _review(monkeypatch, INCOME, OLD, NEW)
    verdict = _verdict(
        tmp_path,
        "Income as in 26 U.S.C. 62.",
        {f"{INCOME}/b": "(b) Pay is wages."},
        {f"{INCOME}/b": "(b) Pay is wages and tips."},
    )
    assert not _carries(verdict)


def test_each_reviewed_pair_is_complete():
    pairs = [change[:3] for change in reviewed.REVIEWED_SECTION_CHANGES]
    assert len({*pairs}) == len(pairs)
    for section, old, new, reason, checked_by in reviewed.REVIEWED_SECTION_CHANGES:
        assert carry._section_and_number(section)[0] == section
        assert old != new
        assert all(re.fullmatch("[0-9a-f]{64}", sha256) for sha256 in (old, new))
        assert reason.strip()
        assert len({*checked_by}) >= 2
