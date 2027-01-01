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
PART = ("us", "regulation", "2026-01-07-part")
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
        ("Income as in 26 U.S.C. 62(a).", False),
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
        ("Apply 7 C.F.R. § 273.2(a).", False),
        ("Apply § 273.2.", False),
        ("Apply 45 CFR 273.2.", True),
        ("Apply 7 CFR 273.1 through 273.9.", False),
        ("Apply 7 CFR 272.1 through 272.9.", True),
        ("Apply 7 CFR 273.3 through 273.9.", True),
        ("Apply section 273.", True),
        ("[273.2(b)] Pay is wages.", False),
        ("[273.2(a)] Income is pay.", False),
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
    "name", ["section 62", "section 62(a) of title 26", "sections 60 through 65"]
)
@pytest.mark.parametrize("section", ["Income.", "Income as in section 62."])
@pytest.mark.parametrize("cited", [False, True])
def test_a_name_in_a_signed_act_counts(tmp_path, name, section, cited):
    """Also when another paragraph of the unit's section has the same name."""

    row = {
        "body": f"It adds (4): income as in {name}.",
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
    assert not _carries(verdict)


@pytest.mark.parametrize(
    "name, carries",
    [("section 1087e", False), ("20 U.S.C. 1087e", True), ("26 U.S.C. 1087e", False)],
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


@pytest.mark.parametrize("own_row", [True, False])
@pytest.mark.parametrize(
    "extra, carries",
    [({}, True), ({f"{INCOME}/z": "(z) A new term."}, False)],
)
def test_a_new_row_of_a_section_that_is_not_one_text_counts(
    tmp_path, extra, carries, own_row
):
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


def test_a_section_of_which_the_attested_release_has_a_part_only_gains_words(tmp_path):
    part = {f"{INCOME}/d": "A term."}
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        part,
        {**part, INCOME: OLD},
        change=lambda views: _absent(views, INCOME),
    )
    assert not _carries(verdict)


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


@pytest.mark.parametrize(
    "before, after, carries",
    [
        ({"b": "(b) Pay."}, {"b": "(b) Pay."}, True),
        ({"b": "(b) Pay."}, {"b": "(b) Tips."}, False),
        # The words of each row are compared at its own path.
        ({"a": "130 percent", "b": "30 percent"}, {"a": "130 percent"}, False),
        ({"a": "$2,000", "b": "$3,000"}, {"a": "$3,000", "b": "$2,000"}, False),
        (
            {"a": "130 percent", "b": "30 percent"},
            {"a": "130 percent", "b": "130 percent"},
            False,
        ),
        ({"a": "Pay."}, {"a": "Pay.", "b": "Pay."}, False),
        # A cut of a row that stays.
        ({"a": "Pay. (1) Tips."}, {"a": "Pay. (1) Tips.", "a/1": "(1) Tips."}, True),
        ({"a": "Pay. (1) Tips.", "a/1": "(1) Tips."}, {"a": "Pay. (1) Tips."}, True),
        ({"a": "Pay."}, {"a": "Pay.", "b": {"heading": "New", "body": None}}, True),
    ],
)
def test_a_section_that_neither_release_gives_as_one_text_keeps_its_rows(
    tmp_path, before, after, carries
):
    before, after = (
        {f"{INCOME}/{step}": words for step, words in rows.items()}
        for rows in (before, after)
    )
    verdict = _verdict(
        tmp_path,
        "See section 62.",
        before,
        after,
        change=lambda views: _no_section_text(views, "view_a", "view_b"),
    )
    assert _carries(verdict) is carries, verdict


NAME = "Income under section 62 of title 26"


@pytest.mark.parametrize("where", ["unit", "above", "section", "cited", "above cited"])
def test_a_name_in_a_heading_counts(tmp_path, where):
    other = "us/statute/20/1099"
    rows = {
        "unit": {UNIT: {"body": "A rule.", "heading": NAME}},
        "above": {f"{SECTION}/q": {"body": None, "heading": NAME}},
        "section": {SECTION: {"body": None, "heading": NAME}},
        "cited": {f"{other}/a": {"body": "A rule.", "heading": NAME}},
        "above cited": {other: {"body": None, "heading": NAME}},
    }[where]
    for after, carries in ((OLD, True), (NEW, False)):
        verdict = _verdict(
            tmp_path,
            "A rule.",
            {INCOME: OLD},
            {INCOME: after},
            beside={f"{other}/a": "A rule.", **rows},
            cited=(UNIT, f"{other}/a"),
        )
        assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize(
    "heading, carries",
    [
        ("\u00a7 1087e. Terms of loans", True),
        ("Sec. 1087e Terms of loans", True),
        ("Terms of loans, \u00a7 1087e", False),
        ("\u00a7 1087e-1. Terms of loans", True),
    ],
)
def test_the_number_of_a_section_in_its_own_heading_is_no_name(
    tmp_path, heading, carries
):
    """Another set has (z) of the section."""

    part = f"{SECTION}/z"
    verdict = _verdict(
        tmp_path,
        "A rule.",
        {part: OLD},
        {part: NEW},
        beside={SECTION: {"body": None, "heading": heading}},
    )
    assert _carries(verdict) is carries, verdict


@pytest.mark.parametrize(
    "unit, heading, changed",
    [
        # The number of another section, and that of the same one in another title.
        (UNIT, "\u00a7 1087e-1. Terms of loans", "us/statute/20/1087e-1"),
        ("us/statute/42/403/b", "Section 403 of title 26 plans", "us/statute/26/403"),
        ("us/statute/42/403/b", "Section 403, title 26, plans", "us/statute/26/403"),
        ("us/statute/42/403/b", "Section 403 (b) of title 26", "us/statute/26/403"),
        ("us/statute/42/403/b", "\u00a7\u00a7 403 and 408 Plans", "us/statute/26/403"),
        ("us/statute/42/403/b", "Section 403(b) plans", "us/statute/26/403"),
    ],
)
def test_a_heading_that_begins_with_the_name_of_another_section(
    tmp_path, unit, heading, changed
):
    beside = {unit.rpartition("/")[0]: {"body": None, "heading": heading}}
    for after, carries in ((OLD, True), (NEW, False)):
        verdict = _verdict(
            tmp_path,
            "A rule.",
            {changed: OLD},
            {changed: after},
            unit=unit,
            beside=beside,
        )
        assert _carries(verdict) is carries, verdict


def test_the_heading_of_a_row_above_in_a_flat_list_counts(tmp_path):
    """9068 stands above 9068.3 by its number."""

    chapter = "us-de/regulation/title-16/9000"
    above = {"body": "Terms.", "heading": "As 7 CFR 273.2(f)"}
    above["metadata"] = {"section_label": "9068"}
    verdict = _verdict(
        tmp_path,
        {"body": "A rule.", "metadata": {"section_label": "9068.3"}},
        {RULE: OLD},
        {RULE: NEW},
        unit=f"{chapter}/9068.3",
        scope=("us-de", "regulation", "2026-01-08-state"),
        sets=(RULES, RULES_NEXT),
        beside={f"{chapter}/9068": above},
    )
    assert not _carries(verdict)


@pytest.mark.parametrize("title, carries", [("7-cfr", False), ("8-cfr", True)])
def test_a_title_with_a_word_in_its_path(tmp_path, title, carries):
    rule = f"us/regulation/{title}/273/2"
    verdict = _verdict(
        tmp_path,
        "See 7 CFR 273.2.",
        {rule: OLD},
        {rule: NEW},
        sets=(RULES, RULES_NEXT),
    )
    assert _carries(verdict) is carries, verdict


def test_the_text_of_a_unit_that_the_file_does_not_cite_counts(tmp_path):
    verdict = _verdict(
        tmp_path, "See section 62.", {INCOME: OLD}, {INCOME: NEW}, cited=()
    )
    assert not _carries(verdict)


def test_this_section_in_the_words_above_the_unit(tmp_path):
    part = f"{SECTION}/z"
    verdict = _verdict(
        tmp_path,
        "(A) wages;",
        {part: OLD},
        {part: NEW},
        unit=f"{UNIT}/A",
        beside={UNIT: "(4) Income, as in (z) of this section, is: (A) wages;"},
    )
    assert not _carries(verdict)


def test_an_act_that_names_the_same_number_in_another_title(tmp_path):
    unit, other = "us/statute/42/403/b", "us/statute/26/403"
    row = {
        "body": "It adds (b): a plan as in section 403(b) of the Internal Revenue Code.",
        "metadata": {"document_type": "amendment_act", "amendment_target": unit},
    }
    _write(tmp_path, MORE, {"us/statute/public-law/119-99-section-1": row})
    options = {"unit": unit, "both": (MORE,)}
    for after, carries in ((OLD, True), (NEW, False)):
        verdict = _verdict(tmp_path, "(b) A.", {other: OLD}, {other: after}, **options)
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


@pytest.mark.parametrize("words", ["(b) Pay is wages.", "(b)"])
@pytest.mark.parametrize("kept", [False, True])
def test_a_whole_section_in_place_of_a_part_of_it_counts(tmp_path, words, kept):
    """The old release has paragraph (b) alone, in the replaced set or beside it."""

    part = {f"{INCOME}/b": "(b) Pay is wages.", f"{INCOME}/e": {"body": None}}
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
    assert not _carries(verdict)


@pytest.mark.parametrize(
    "before, after, carries",
    [
        (None, "repealed", False),
        ("repealed", None, False),
        ("repealed", "reserved", False),
        ("repealed", "repealed", True),
    ],
)
@pytest.mark.parametrize(
    "path, whole", [(INCOME, True), (f"{INCOME}/b", True), (f"{INCOME}/b", False)]
)
@pytest.mark.parametrize("same_file", [True, False])
def test_a_section_that_is_repealed_in_one_release_only(
    tmp_path, before, after, carries, path, whole, same_file
):
    """Its words are the same in both, and its publisher's file can be too."""

    def rows(scope, status):
        texts = {f"{INCOME}/b": "(b) Pay is wages."} | ({INCOME: OLD} if whole else {})
        found = _from_file(scope, texts, None if same_file else "sources/us/no.txt")
        found[path]["metadata"] = {"status": status}
        return found

    verdict = _verdict(
        tmp_path, "See section 62.", rows(TAX, before), rows(TAX_NEXT, after)
    )
    assert _carries(verdict) is carries, verdict
    if not carries:
        assert "repealed" in verdict.reasons[0]


@pytest.mark.parametrize("after, carries", [(OLD, True), (NEW, False)])
def test_a_set_that_keeps_its_name_with_other_bytes_is_compared(
    tmp_path, after, carries
):
    roots = tmp_path / "a", tmp_path / "b"
    for root, body in zip(roots, (OLD, after), strict=True):
        _write(root, LOANS, {UNIT: "See section 62."})
        _write(root, TAX, {INCOME: body, "us/statute/26/1": f"Is {body == OLD}."})
    attestation = _real_attestation(roots[0], [LOANS, TAX], UNIT)
    releases = [
        _signed(root, name, [LOANS, TAX])
        for root, name in zip(roots, ("rel-a", "rel-b"), strict=True)
    ]
    views = [
        corpus_view(root, release, [TEST_RELEASE_PUBLIC_KEY])
        for root, release in zip(roots, releases, strict=True)
    ]
    verdict = classify_attestation_carry(
        attestation,
        target=releases[1],
        attested_releases=releases[:1],
        cited_paths=(UNIT,),
        dependency_paths=(),
        view_a=views[0],
        view_b=views[1],
    )
    assert _carries(verdict) is carries, verdict


ABOVE = "(4) Income, {}, is: (A) wages; (B) tips.{}"


@pytest.mark.parametrize(
    "above, carries",
    [
        (ABOVE.format("as in section 62 of title 26", ""), False),
        (ABOVE.format("as paid", " These words are those of section 62."), False),
        (ABOVE.format("as paid", ""), True),
        # Another paragraph has the name.
        ("(4) Income is: (A) wages; (B) tips, as in section 62.", True),
    ],
)
def test_the_words_above_the_unit_count(tmp_path, above, carries):
    unit = f"{UNIT}/A"
    tips = above[above.index("(B)") :].removesuffix(
        " These words are those of section 62."
    )
    verdict = _verdict(
        tmp_path,
        "(A) wages;",
        {INCOME: OLD},
        {INCOME: NEW},
        unit=unit,
        beside={UNIT: above, f"{UNIT}/B": tips},
    )
    assert _carries(verdict) is carries, verdict


def test_the_whole_text_above_counts_when_its_own_words_are_not_apart(tmp_path):
    """The row above does not print the unit."""

    verdict = _verdict(
        tmp_path,
        "(A) wages;",
        {INCOME: OLD},
        {INCOME: NEW},
        unit=f"{UNIT}/A",
        beside={UNIT: "(4) Income is pay as in section 62."},
    )
    assert not _carries(verdict)


@pytest.mark.parametrize("heading", [False, True])
@pytest.mark.parametrize("page, carries", [("page-1", False), ("page-2", True)])
def test_the_other_blocks_of_the_page_count(tmp_path, page, carries, heading):
    name = "As in 7 CFR 273.2(b)."
    block = {"body": "Pay.", "heading": name} if heading else name
    verdict = _verdict(
        tmp_path,
        "Count the pay.",
        {RULE: OLD},
        {RULE: NEW},
        unit=PAGE,
        scope=MANUAL,
        sets=(RULES, RULES_NEXT),
        beside={f"us-co/manual/loans/{page}/block-3": block},
    )
    assert _carries(verdict) is carries, verdict


def test_the_heading_of_the_page_of_a_manual_counts(tmp_path):
    page = {"body": None, "heading": "Pay under 7 CFR 273.2"}
    verdict = _verdict(
        tmp_path,
        "Count the pay.",
        {RULE: OLD},
        {RULE: NEW},
        unit=PAGE,
        scope=MANUAL,
        sets=(RULES, RULES_NEXT),
        beside={PAGE.rpartition("/")[0]: page},
    )
    assert not _carries(verdict)


@pytest.mark.parametrize(
    "text, carries",
    [
        ("(1) Count pay as in paragraph (b) of this section.", False),
        ("(1) Count pay under This\n section.", False),
        ("(1) Count pay as in this part.", True),
    ],
)
@pytest.mark.parametrize("cited", [False, True])
def test_this_section_is_the_section_of_the_text(tmp_path, text, carries, cited):
    """(b) of the section has other words; the file rests on (c)(1)."""

    paragraph = f"{RULE}/c/1"
    unit, scope = (UNIT, LOANS) if cited else (paragraph, PART)
    if cited:
        _write(tmp_path, PART, {paragraph: text})
    verdict = _verdict(
        tmp_path,
        "A rule." if cited else text,
        {f"{RULE}/b": "(b) Pay is wages."},
        {f"{RULE}/b": "(b) Pay is wages and tips."},
        unit=unit,
        scope=scope,
        sets=(RULES, RULES_NEXT),
        both=(PART,) if cited else (),
        cited=(unit, paragraph),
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


@pytest.mark.parametrize(
    "side, missing",
    [
        ("view_a", "text"),
        ("view_a", "row_records"),
        ("view_a", "surrounding"),
        ("view_a", "headings"),
        ("view_b", "text"),
        ("view_b", "row_records"),
    ],
)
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
        ("sections 1078, 1087e(q), or 1098e", "1078 1087e 1098e"),
        ("sections 1071(a), (b), or (c), 1070", "1071 1070"),
        ("section 1071 (relating to loans) and 1070", "1071 1070"),
        ("section 1071 (or 1070)", "1071 1070"),
        ("section 1071; (2) other pay", "1071"),
        ("(as defined in section 62(a) (of title 26))", "62"),
        ("(as defined in section 62(a))", "62"),
        ("section 62(a)(2)(D) of title 26", "62@26"),
        ("20 U.S.C. 1070 to 1087", "1070@20 1087"),
        ("20 U.S.C. 1060-80", "1060-80@20"),
        ("42 usc § 1396r-8(k)", "1396r-8@42"),
        ("7 CFR § 273.2(i)(4)(iii)(B)", "273.2@7"),
        ("§§ 273.2(i) and 273.10(e)", "273.2 273.10"),
        ("section 1071 of this title or 1070 of this title", "1071 1070"),
        ("section 1087² of title 20", "1087@20"),
        ("sections 1071 and/or 1072", "1071 1072"),
        ("$62 for 62 persons on the 62nd day", ""),
        ("1098e is the plan", "1098e"),
        ("[273.2(i)] The following households", "273.2"),
        ("It is $273.20 or 1.5 times", "1.5"),
        ("7CFR273.2 and 7 CFR273.2", "273.2"),
        ("IRC 62 and I.R.C. section 63", "62 63"),
        ("7 CFR 273.2 and 42 U.S.C. 1396a", "273.2@7 1396a@42"),
        ("United States Code 62", "62"),
        ("26 U.S.C.A. \u00a7 62", "62"),
        ("Sec. 62, sect. 63", "62 63"),
        ("section 36B(c) of title 26", "36b@26"),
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
        ("section 62(a) through (c)", "62"),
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
        ("Pub. L. 99-272, division A, \u00a7 62", ""),
        ("Pub. L. 99-272, sec. 62", ""),
        ("section 62(a) thru (c)", "62"),
        ("section 62(a) to (c)", "62"),
        ("section 62(a) and paragraph (b)", "62"),
        ("section 62(a) and clause (b)", "62"),
        ("section 1396 o of this title", "1396 1396o"),
        ("See section 62\no Income counts.", "62 62o"),
        (
            "sections 1395 l(b) and 1397\u00a0ll of title 42",
            "1395 1395l 1397ll@42",
        ),
        ("42 U.S.C. 1396 o-1", "1396@42 1396o-1@42"),
        ("sections 61 and 62 U.S. citizens", "61 62"),
        ("section 61 and 42 U.S. Code 62", "61 62"),
        ("section 61 and 42 USC 62", "61 62@42"),
        ("$1396 o of pay", ""),
        ("section 62 or other terms", "62"),
        ("7 CFR 273.12(c)", "273.12@7"),
        ("42 U.S.C. 301 et seq., 401 et seq., 1201 et seq.", "301@42 401 1201"),
        ("Pub. L. 103-286 \u00a7 1(a), 108 Stat. 1450", ""),
        ("Public Law 99\u2013272, title XIX, \u00a7 9505(a)", ""),
        ("Pub. L. No. 99-272, div. A, title II, section 62", ""),
        ("section 62(a) of Public Law 99-272", "62@law"),
        ("section 62 of title 26, Pub. L. 99-272", "62"),
        ("Pub. L. 117-2, section 62 of the Internal Revenue Code of 1986", "62"),
        ("Public Law 119-21, section 62(a)(1) of such Code", "62"),
        ("Public Law 119-21, section 62 of this title", "62"),
        ("Public Law 119-21, section 62 of title 26", "62@26"),
        ("Public Law 119-21, section 62, title 26", "62"),
        ("Public Law 119-21, section 62 (as in effect) of title 26", "62"),
        ("Public Law 119-21, section 62 of the IRC", "62"),
        ("Public Law 119-21, section 62 of the I.R.C.", "62"),
        ("as amended by Public Law 117-2, section 62 gives income", "62"),
        ("Public Law 119-21, section 62 of the Act. The Code", ""),
        ("Public Law 119-21, section 273.2", "273.2"),
        ("Pub. L. 119-21, \u00a7 273.2(b)", "273.2"),
        ("Public Law 119-21, section 1396a(a)", "1396a"),
        ("26 U.S.C. 62 of Public Law 119-21", "62@26"),
        ("Pub. L. 99-272 and section 62", "62"),
        ("P.L. 105-33, Sections 5301, 5302, 5303, 5304", ""),
        ("P.L. 105-33, Sections 5301 and 5302(a), (b); section 62", "62"),
        ("PL 105-33, sections 5301 through 5304, and 42 U.S.C. 1396a", "1396a@42"),
        ("P.L. 105-33, sections 61 and 62 of title 26", "61 62@26"),
        ("section 62 of P.L. 105-33", "62@law"),
        ("Public Law 105-33\nSection 62 applies to pay", "62"),
        ("Public Law 105-33,\nsection 62", ""),
        ("P.L. 117-2, section 62 of the Int. Rev. Code", "62"),
        ("Section 1 of the CAA 66 (P.L. 89-732) as amended", "1@law"),
        ("section 62(a) of the Example Act (Pub. L. 99-272)", "62@law"),
        ("section 62 of the Internal Revenue Code (Pub. L. 99-514)", "62"),
        ("section 62 of the same title (Pub. L. 99-514)", "62"),
        ("section 62 of the IRC of 1986 (Pub. L. 99-514)", "62"),
        ("section 62 of the IRC, and the Example Act (P.L. 96-212)", "62"),
        ("section 62 of the plan, and the Example Act (P.L. 96-212)", "62"),
        ("section 62 of the loan rules (Pub. L. 88-525)", "62"),
        ("section 62 of the loan regulations (Pub. L. 88-525)", "62"),
        ("section 62 of the USC (Pub. L. 99-514)", "62"),
        ("section 273.2 of the Example Act (Pub. L. 88-525)", "273.2"),
        ("section 1396a of the Example Act (Pub. L. 88-525)", "1396a"),
        (f"section 62 of the {'long ' * 17}Act (Pub. L. 88-525)", "62"),
        ("section 62 of the plan. See the act (Pub. L. 99-514)", "62"),
        ("subsection (b) of such section and section 62", "62"),
        ("section 62 without regard to subsection (b) thereof", "62"),
        ("section 62(a) of title 26 and (b)", "62@26"),
        ("section 62 (a) for a person; and (b) for a household", "62"),
    ],
)
def test_the_sections_that_a_text_names(text, names):
    found = {
        number + (f"@{title}" if title else "")
        for number, title in carry._sections_named(text)[0]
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
        # Without a row above it the words are compared: (c) is new.
        ({"/b": "y"}, {"/b": "y", "/c": "y"}, False),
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
