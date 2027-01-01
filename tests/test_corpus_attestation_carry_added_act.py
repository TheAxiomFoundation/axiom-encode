"""Rule 7 of the corpus attestation carry: a release adds an act on another section.

The shape is that of six landed files on 20 U.S.C. 1087e(q): a later release
added the act that amends 20 U.S.C. 1070a, and amendment discovery gives it to
every unit of title 20. Synthetic text only.
"""

from __future__ import annotations

import dataclasses
import json
import time
import types

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import (
    CarryStatus,
    classify_attestation_carry,
    corpus_view,
)
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.test_corpus_attestation_carry import (
    _bind,
    _manifest_repo,
    _real_attestation,
    _release_file,
    _signed,
    _write_rows,
)

LOANS = ("us", "statute", "2026-01-01-title-20")
LOANS_NEXT = ("us", "statute", "2026-02-01-title-20-next")
SIGNED_ACT = ("us", "statute", "2026-01-02-act-section-1")
SIGNED_ACT_NEXT = ("us", "statute", "2026-02-02-act-section-1-next")
ADDED = ("us", "statute", "2026-02-03-act-section-2")
MORE = ("us", "statute", "2026-02-04-more")
MORE_HELD = ("us", "statute", "2026-01-06-more-held")
STATE = ("us-co", "manual", "2026-02-05-loans")
SECTION = "us/statute/20/1087"
UNIT = SECTION + "/q/3"
MORE_PATH = "us/statute/public-law/119-99-section-7"
GRANTS = "us/statute/20/1070"
NEXT_DOOR = "us/statute/20/1099"
ACT_1 = "us/statute/public-law/119-99-section-1"
ACT_2 = "us/statute/public-law/119-99-section-2"
AMENDS = (
    "Section 401(b)(1) of the Example Act of 1965 (20 U.S.C. 1070(b)(1)) is amended "
    "by adding at the end the following: “(F) A student is not eligible.”"
)
TARGETS = {"document_type": "amendment_act", "amendment_target": GRANTS + "/b/1"}


def _write(root, scope, texts):
    folder = "sources/{}/{}/{}/".format(*scope)
    _write_rows(
        root,
        scope,
        [
            # One source document per citation of an act, as the corpus has it.
            {"citation_path": path, "source_path": f"{folder}{n}.xml", **row}
            for n, (path, row) in enumerate(texts.items())
        ],
    )


def _code(root, scope=LOANS, hidden=None, **changes):
    texts = {
        SECTION: "Terms of loans.",
        UNIT: "(3) A borrower shall give other papers.",
        GRANTS: "Grants.",
        NEXT_DOOR: "Another section.",
        **changes,
    }
    folder = "sources/{}/{}/{}/".format(*scope)
    _write_rows(
        root,
        scope,
        [
            {
                "citation_path": path,
                "source_path": folder + "fixture-source.txt",
                "body": body,
                "metadata": hidden if hidden and path == NEXT_DOOR else {},
            }
            for path, body in texts.items()
        ],
    )


def _first_act(body="A plan is added to section 1087."):
    metadata = {"document_type": "amendment_act", "amendment_target": SECTION + "/q"}
    return {ACT_1: {"body": body, "metadata": metadata}}


def _second_act(body=AMENDS, path=ACT_2, **metadata):
    return {path: {"body": body, "metadata": {**TARGETS, **metadata}}}


def _verdict(
    root, added, *, old=(LOANS, SIGNED_ACT), new=None, cited=(UNIT,), **options
):
    """The unit is signed in ``old``; the new release adds ``added``."""

    _code(root, hidden=options.pop("hidden", None), **options.pop("texts", {}))
    _write(root, SIGNED_ACT, options.pop("first", None) or _first_act())
    if added is not None:
        _write(root, ADDED, added)
    attestation = _real_attestation(root, list(old), UNIT)
    a = _signed(root, "rel-a", list(old))
    b = _signed(root, "rel-b", list(new or (*old, ADDED)))
    keys = [TEST_RELEASE_PUBLIC_KEY]
    views = {"view_a": corpus_view(root, a, keys), "view_b": corpus_view(root, b, keys)}
    if "change" in options:
        views = options["change"](views)
    return classify_attestation_carry(
        attestation,
        target=b,
        attested_releases=[a],
        cited_paths=cited,
        dependency_paths=options.get("dependencies", ()),
        **views,
    )


def _refused(verdict):
    assert verdict.status in {CarryStatus.UNIT_CHANGED, CarryStatus.CONTEXT_CHANGED}
    assert verdict.resolution_checked is True
    assert verdict.added_amendment_documents == ()


def test_an_added_act_on_another_section_carries_and_is_named(tmp_path):
    verdict = _verdict(tmp_path, _second_act())
    assert verdict.status is CarryStatus.CARRIED, verdict
    assert verdict.resolution_checked is True
    assert verdict.added_amendment_documents == (ACT_2,)


@pytest.mark.parametrize("missing", ["unit_with", "amend_others_only"])
def test_without_the_rule_the_whole_unit_differs(tmp_path, missing):
    """The encoder does get the act, so a view without the rule refuses."""

    def no_rule(views):
        plain = dataclasses.replace(views["view_b"], **{missing: None})
        return {**views, "view_b": plain}

    verdict = _verdict(tmp_path, _second_act(), change=no_rule)
    _refused(verdict)
    assert verdict.reasons == ("re-resolved unit object differs",)


def test_a_unit_signed_without_any_act_carries_beside_an_added_one(tmp_path):
    verdict = _verdict(tmp_path, _second_act(), old=(LOANS,))
    assert verdict.status is CarryStatus.CARRIED, verdict
    assert verdict.added_amendment_documents == (ACT_2,)


def _with_row(root, row, *, path=MORE_PATH, scope=MORE, held=None, **options):
    """The new release adds ``row`` too; the old one held ``held`` at its path."""

    _write(root, scope, {path: row})
    old = (LOANS, SIGNED_ACT)
    if held is not None:
        _write(root, MORE_HELD, {path: held})
        old = (*old, MORE_HELD)
    new = (LOANS, SIGNED_ACT, ADDED, scope)
    return _verdict(root, _second_act(), old=old, new=new, **options)


@pytest.mark.parametrize(
    "row",
    [
        {"body": "A plan under section 1087 ends."},
        {"body": "20 U.S.C. 1087(q)(3) is repealed."},
        {"body": "20 U.S.C. 10\u00ad87(q) is repealed."},
        {"body": "20 U.S.C. \uff11\uff10\uff18\uff17 is repealed."},
        {"body": "20 U.S.C. 1071\u20131087 are repealed."},
        {"body": "Other words.", "heading": "Changes of section 1087"},
        {"body": "Other words.", "metadata": {"changes_other_sections": [UNIT]}},
        {"body": "Other words.", "metadata": {"notes": [{"about": {UNIT: 1}}]}},
        {"body": "Other words.", "source_url": "https://e.test/title20-section1087"},
        {"body": "Other words.", "metadata": {"section": 1087}},
    ],
)
@pytest.mark.parametrize(
    "scope, path",
    [(MORE, MORE_PATH), (STATE, "us-co/manual/loans/block-1")],
    ids=["an act", "a State manual"],
)
def test_a_new_row_that_discovery_gives_to_no_unit_counts(tmp_path, scope, path, row):
    """It has the number of the unit's section in a field."""

    _refused(_with_row(tmp_path, row, scope=scope, path=path))


def test_new_rows_on_other_sections_do_not_count(tmp_path):
    body = "Sections 1070, 1087a, 10870, 21087 and 1087aa-1 apply."
    verdict = _with_row(tmp_path, {"body": body})
    assert verdict.status is CarryStatus.CARRIED, verdict


@pytest.mark.parametrize("cited", [True, False])
def test_a_new_row_on_a_section_that_the_module_cites_counts(tmp_path, cited):
    row = {"body": "20 U.S.C. 1099 is repealed."}
    references = (UNIT, NEXT_DOOR) if cited else (UNIT,)
    verdict = _with_row(tmp_path, row, cited=references)
    if cited:
        _refused(verdict)
    else:
        assert verdict.status is CarryStatus.CARRIED, verdict


@pytest.mark.parametrize(
    "path, words",
    [
        ("us/regulation/34/685/209/a", "34 CFR 685.209 is withdrawn."),
        ("us/regulation/34-cfr/685/209", "34 CFR 685.209(b) is withdrawn."),
        ("us/regulation/34/685/209/a", "See us/regulation/34/685/209/a/1."),
        ("us/guidance/loans/rules", "See us/guidance/loans/rules."),
        ("us/regulation/26/1/1401-1", "26 CFR 1.1401-1 is withdrawn."),
        ("us/regulation/26/1/402-a-1/b", "26 CFR 1.402(a)-1(b) is withdrawn."),
        ("us/regulation/26/1/36B-2", "26 CFR 1.36B-2 is withdrawn."),
    ],
)
def test_a_cited_text_outside_the_code_counts_too(tmp_path, path, words):
    scope = ("us", path.split("/")[1], "2026-01-05-rules")
    _write(tmp_path, scope, {path: {"body": "A rule."}})
    _write(tmp_path, MORE, {MORE_PATH: {"body": words}})
    old = (LOANS, SIGNED_ACT, scope)
    for new, carries in (((*old, ADDED), True), ((*old, ADDED, MORE), False)):
        verdict = _verdict(
            tmp_path, _second_act(), old=old, new=new, cited=(UNIT, path)
        )
        assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


@pytest.mark.parametrize(
    "cited, whole, counts",
    [
        ("us/regulation/34/685/209/a", "us/regulation/34/685/209", True),
        ("us/regulation/34/685/209/a", "us/regulation/34/685", True),
        ("us/regulation/34/685/209/a", "us/regulation/34", False),
        ("us/regulation/34/685/209/a", "us/regulation/34/685/2", False),
        ("us/guidance/ed/loans/rules/page-3", "us/guidance/ed/loans/rules/", True),
        (
            "us/guidance/ed/loans/rules/page-3",
            "us/guidance/ed/loans/rules/page-4",
            False,
        ),
    ],
)
def test_a_row_that_names_as_a_whole_what_holds_a_cited_text_counts(
    tmp_path, cited, whole, counts
):
    scope = ("us", cited.split("/")[1], "2026-01-05-rules")
    _write(tmp_path, scope, {cited: {"body": "A rule."}})
    row = {"body": "Other words.", "metadata": {"changes_other_sections": [whole]}}
    _write(tmp_path, MORE, {MORE_PATH: row})
    old = (LOANS, SIGNED_ACT, scope)
    options = {"old": old, "new": (*old, ADDED, MORE), "cited": (UNIT, cited)}
    verdict = _verdict(tmp_path, _second_act(), **options)
    assert (verdict.status is CarryStatus.CARRIED) is not counts, verdict


@pytest.mark.parametrize("field, carries", [("document", True), ("repeals", False)])
def test_a_row_in_the_document_of_a_cited_text_counts_as_an_act_only(
    tmp_path, field, carries
):
    """Each page names its own document, and an act on it changes it."""

    book = "us/guidance/ed/loans/rules"
    scope = ("us", "guidance", "2026-01-05-rules")
    _write(tmp_path, scope, {f"{book}/page-3": {"body": "A rule."}})
    page = {"body": "Other words.", "metadata": {field: book}}
    more = ("us", "guidance", "2026-02-04-more")
    _write(tmp_path, more, {f"{book}/appendix/page-1": page})
    old = (LOANS, SIGNED_ACT, scope)
    options = {
        "old": old,
        "new": (*old, ADDED, more),
        "cited": (UNIT, f"{book}/page-3"),
    }
    verdict = _verdict(tmp_path, _second_act(), **options)
    assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


def test_a_row_on_an_act_that_the_unit_was_signed_with_counts(tmp_path):
    row = {"body": "Other words.", "metadata": {"changes_other_sections": [ACT_1]}}
    _refused(_with_row(tmp_path, row))


@pytest.mark.parametrize(
    "words, counts",
    [
        ("Sections 1071 through 1090 of title 20 are repealed.", True),
        ("Sections 1098 through 1098j are repealed.", True),
        ("Sections 1088 through 1090 of title 20 are repealed.", False),
        ("The Act (20 U.S.C. 1001 et seq.) applies.", False),
    ],
)
@pytest.mark.parametrize("act", [True, False])
def test_a_range_in_a_new_act_counts(tmp_path, words, counts, act):
    """ "et seq." has no end, so it is no range here. A manual is no act."""

    place = {} if act else {"scope": STATE, "path": "us-co/manual/loans/block-1"}
    texts = {UNIT: NAMES_ANOTHER}
    verdict = _with_row(tmp_path, {"body": words}, texts=texts, **place)
    carries = not (counts and act)
    assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


NAMED = "us/statute/26/62"
NAMED_RULE = "us/regulation/34/685/209"


@pytest.mark.parametrize("named", [NAMED, NAMED_RULE])
@pytest.mark.parametrize(
    "before, after, carries",
    [
        ("(a) Income. (d) Teachers.", "(a)  Income.\n(d) Teachers.", True),
        ("(a) Income. (d) Teachers.", "(a) Income. (d) Teachers and others.", False),
        ("no row", "(a) Income.", False),
        (None, "(a) Income.", False),
        ("(a) Income.", None, False),
        (None, None, False),
    ],
)
def test_a_section_that_a_text_names_counts_when_its_words_change(
    tmp_path, named, before, after, carries
):
    """Section 62 of title 26 gives (q)(4)(A) its income."""

    number = "62 of title 26" if named == NAMED else "685.209 of title 34"
    texts = {UNIT: f"(3) Income has the meaning in section {number}."}
    kind = named.split("/")[1]
    held, more = ("us", kind, "2026-01-06-held"), ("us", kind, "2026-02-04-more")
    title = {"body": None, "heading": "Income"}
    old = (LOANS, SIGNED_ACT)
    if before != "no row":
        _write(tmp_path, held, {named: {"body": before} if before else title})
        old = (*old, held)
    _write(tmp_path, more, {named: {"body": after} if after else title})
    new = (LOANS, SIGNED_ACT, ADDED, more)
    for named_here, expected in ((texts, carries), ({}, True)):
        verdict = _verdict(tmp_path, _second_act(), old=old, new=new, texts=named_here)
        assert (verdict.status is CarryStatus.CARRIED) is expected, verdict


@pytest.mark.parametrize(
    "words, path, counts",
    [
        ("section 62(a) of title 26", "us/statute/26/62", True),
        ("(as defined in section 62(a) of title 26)", "us/statute/26/62", True),
        ("sections 60 through 65 of title 26", "us/statute/26/62", True),
        ("sections 60 through 65 of title 26", "us/statute/26/66", False),
        ("section 1396u-1 of title 42", "us/statute/42/1396u\u20131", True),
        ("sections 600 through 700", "us/regulation/34/685/209", False),
    ],
)
def test_how_a_text_names_a_section_with_other_words(tmp_path, words, path, counts):
    kind = path.split("/")[1]
    held, more = ("us", kind, "2026-01-06-held"), ("us", kind, "2026-02-04-more")
    _write(tmp_path, held, {path: {"body": "(a) Income."}})
    _write(tmp_path, more, {path: {"body": "(a) Other income."}})
    old, new = (LOANS, SIGNED_ACT, held), (LOANS, SIGNED_ACT, ADDED, more)
    texts = {UNIT: f"(3) Income {words}."}
    verdict = _verdict(tmp_path, _second_act(), old=old, new=new, texts=texts)
    assert (verdict.status is CarryStatus.CARRIED) is not counts, verdict


@pytest.mark.parametrize(
    "cited, words, carries",
    [
        ((UNIT, ACT_1), {}, True),
        ((UNIT, ACT_1), {UNIT: "(3) Income as in section 62 of title 26."}, False),
        ((UNIT, SECTION + "/q"), {SECTION + "/q": "As in section 62."}, False),
    ],
    ids=["the-act-only", "the-unit-too", "another-cited-text"],
)
def test_a_signed_act_names_more_than_the_module_reads(tmp_path, cited, words, carries):
    """An act quotes the whole subsection that it adds, a module one paragraph."""

    act = _first_act()
    act[ACT_1]["body"] += " (4) Income has the meaning in section 62 of title 26."
    held, more = ("us", "statute", "2026-01-06-held"), MORE
    _write(tmp_path, held, {NAMED: {"body": "(a) Income."}})
    _write(tmp_path, more, {NAMED: {"body": "(a) Other income."}})
    old, new = (LOANS, SIGNED_ACT, held), (LOANS, SIGNED_ACT, ADDED, more)
    verdict = _verdict(
        tmp_path, _second_act(), old=old, new=new, cited=cited, first=act, texts=words
    )
    assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


@pytest.mark.parametrize(
    "path, carries",
    [
        ("us/statute/recovery/release-scope-of-2026/block-1", True),
        ("us/statute/public-law/119-22-section-1", False),
    ],
)
def test_a_copy_of_the_code_under_another_path_is_no_act(tmp_path, path, carries):
    _write(tmp_path, MORE, {path: {"body": "Loans under section 1060 of title 20."}})
    new = (LOANS, SIGNED_ACT, ADDED, MORE)
    texts = {UNIT: "(3) Loans as in section 1060 of this title."}
    verdict = _verdict(tmp_path, _second_act(), new=new, texts=texts)
    assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


def test_a_new_paragraph_of_a_named_section_counts_with_new_words_only(tmp_path):
    texts = {UNIT: "(3) Income has the meaning in section 62 of title 26."}
    whole = {"body": "(a) Income. (d) Teachers."}
    _write(tmp_path, MORE_HELD, {NAMED: whole})
    old = (LOANS, SIGNED_ACT, MORE_HELD)
    cases = (("(d)  Teachers.", True), (None, True), ("(d) Nurses.", False))
    for body, carries in cases:
        _write(
            tmp_path,
            MORE,
            {NAMED: whole, f"{NAMED}/d": {"body": body, "heading": "Rules"}},
        )
        new = (LOANS, SIGNED_ACT, ADDED, MORE)
        verdict = _verdict(tmp_path, _second_act(), old=old, new=new, texts=texts)
        assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


def test_a_row_that_stays_in_one_set_and_comes_in_another_counts(tmp_path):
    """The set that stays is not read: the new one adds the row."""

    row = {"body": "A plan under section 1087 ends."}
    _write(tmp_path, STATE, {"us-co/manual/loans/block-1": row})
    more = ("us-co", "manual", "2026-02-06-loans-too")
    _write(tmp_path, more, {"us-co/manual/loans/block-1": row})
    old = (LOANS, SIGNED_ACT, STATE)
    verdict = _verdict(tmp_path, _second_act(), old=old, new=(*old, ADDED))
    assert verdict.status is CarryStatus.CARRIED, verdict
    new = (*old, ADDED, more)
    _refused(_verdict(tmp_path, _second_act(), old=old, new=new))


def test_a_name_that_moves_to_another_field_counts(tmp_path):
    held = {"body": "Other words.", "metadata": {"references_to": [UNIT]}}
    same = _with_row(tmp_path, held, held=held)
    assert same.status is CarryStatus.CARRIED, same
    for name in ("repeals", "changes_other_sections"):
        row = {**held, "metadata": {name: [UNIT]}}
        _refused(_with_row(tmp_path, row, held=held))


def test_a_row_that_the_old_release_held_counts_for_its_new_names_only(tmp_path):
    held = {"body": "Section 1087 applies.", "heading": "Loans"}
    same = _with_row(tmp_path, held, held=held)
    assert same.status is CarryStatus.CARRIED, same
    other_words = {**held, "heading": "Loans of parents"}
    verdict = _with_row(tmp_path, other_words, held=held)
    assert verdict.status is CarryStatus.CARRIED, verdict
    for row in (
        {**held, "body": "Section 1087 no longer applies."},
        {**held, "metadata": {"amends": [SECTION]}},
    ):
        _refused(_with_row(tmp_path, row, held=held))


NAMES_ANOTHER = "(3) A borrower under section 1098h gives other papers."


@pytest.mark.parametrize("by", ["unit", "cited text", "import"])
def test_a_section_that_a_text_names_counts(tmp_path, by):
    """The module does not cite it. An act on it refuses, also a silent one."""

    where = {"unit": UNIT, "cited text": NEXT_DOOR, "import": NEXT_DOOR}[by]
    options = {
        "cited": (UNIT, NEXT_DOOR) if by == "cited text" else (UNIT,),
        "dependencies": (NEXT_DOOR,) if by == "import" else (),
    }
    texts = {"texts": {where: NAMES_ANOTHER}, **options}
    for act in (
        {"body": "Other words.", "metadata": {"changes_other_sections": ["1098h"]}},
        {"body": "20 U.S.C. 1098h ends."},
    ):
        _refused(_with_row(tmp_path, act, **texts))
        verdict = _with_row(tmp_path, act, **options)
        assert verdict.status is CarryStatus.CARRIED, verdict
    other = {"texts": {where: NAMES_ANOTHER.replace("1098h", "1070(b)")}, **options}
    _refused(_verdict(tmp_path, _second_act(), **other))


@pytest.mark.parametrize(
    "row, counts",
    [
        ({"metadata": {"document_type": "Amendment act"}}, True),
        ({"metadata": {"amends": ["the loan rules"]}}, True),
        ({"metadata": {"amendment": {"repeals": "the loan rules"}}}, True),
        ({"metadata": {"acts": [{"repeals": "the loan rules"}]}}, True),
        ({"metadata": {"changes-other-sections": []}}, True),
        ({"metadata": {"target_act": "the loan rules"}}, True),
        ({"metadata": {"later_amendment_note": "An act ends it."}}, False),
        ({"metadata": None}, False),
    ],
)
def test_a_named_section_counts_in_new_acts_only(tmp_path, row, counts):
    """A new manual or a new section of the Code may name it, an act may not."""

    row = {"body": "Section 1098h applies.", **row}
    verdict = _with_row(
        tmp_path,
        row,
        scope=STATE,
        path="us-co/manual/loans/block-1",
        texts={UNIT: NAMES_ANOTHER},
    )
    if counts:
        _refused(verdict)
    else:
        assert verdict.status is CarryStatus.CARRIED, verdict


@pytest.mark.parametrize(
    "words, carries",
    [
        ("sections 1060 through 1080 apply", False),
        ("sections 1060(a) to 1080(b) apply", False),
        ("sections 1060\u201380 apply", False),
        ("sections 1071 through 1086 apply", True),
        ("sections 1071, 1072, and 1086 apply", True),
        ("sections 1060, 1070(a) and 1085 apply", False),
        ("\u00a7\u00a7 1060 and 1070 apply", False),
        ("section 1060 applies", True),
        ("sections 1060 through 1065 apply", True),
        ("20 U.S.C. 1060 et seq. applies", False),
        ("20 U.S.C. 1071 et seq. applies", True),
        ("20 U.S.C. 1069, 1070 applies", False),
        ("sect. 1070 applies", False),
        ("sections 1071 (relating to loans (new)) and 1070 apply", False),
        ("section 1071 (as in section 1070) applies", False),
        ("section 1071(a), (b), or (c), 1070 applies", False),
        ("sections 1071 and/or 1070 apply", False),
        ("sections 1071/1070 apply", False),
        ("section 1071 of this title or 1070 of this title applies", False),
        ("section 1071 of title 20, and section 1070 apply", False),
        ("sections 1060 (relating to grants) through 1080 apply", False),
        ("section 1070\u00b2 applies", False),
        ("section\u200b1070 applies", False),
        ("the plan (as defined in section 1070(b)) applies", False),
        ("the plan (20 U.S.C. 1070(b)(1)) applies", False),
        ("the plan (relating to (new) sections 1060 through 1080(b)) applies", False),
        ("section 1071 of this title, 1072 of this title, and 1070 applies", False),
        ("section 1071 of this title, 1070 of this title, applies", False),
        ("section 1071 (or 1070) applies", False),
        ("sections 1071 & 1070 apply", False),
        ("neither section 1071 nor 1070 applies", False),
        ("section 1071, but not 1070, applies", False),
        ("section 1071 note and 1070 apply", False),
        ("sections 1060 to, and including, 1080 apply", False),
        ("20 U.S. Code 1070 applies", False),
        ("section 1071 of title 20, 1070 days later, applies", True),
        ("section 1071 of title 1070 applies", True),
        ("section 1071 of this title for 1070 days applies", True),
        ("it has 1070 pages", True),
    ],
)
def test_the_sections_that_a_text_names(tmp_path, words, carries):
    texts = {UNIT: f"(3) Here {words}."}
    verdict = _verdict(tmp_path, _second_act(), texts=texts)
    assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


@pytest.mark.parametrize(
    "text, numbers",
    [
        ("under section 1098e or 1098h(b)(1) of this title", {"1098e", "1098h"}),
        ("as section 1078-3(b) and 1087e-1 say", {"1078-3", "1087e-1"}),
        ("on the 1st, 2nd, 3rd and 21st day, $500a, 9.5a", set()),
        ("section 152 of title 26, 30 days", {"152"}),
        ("34 C.F.R. \u00a7 685.209", {"685.209"}),
        ("section 1071; (2) pay, and (b) 20 U.S.C. 1072; (C) rent", {"1071", "1072"}),
        ("section 1071 (or 1070), and (3) other pay", {"1071", "1070"}),
        ("section 10\u00ad98E", {"1098e"}),
        ("sections 1071; section 1072, or sections 1073", {"1071", "1072", "1073"}),
    ],
)
def test_the_numbers_that_a_text_names(text, numbers):
    assert carry._sections_named(text)[0] == numbers


@pytest.mark.parametrize(
    "body, target",
    [
        ("The plan is struck.", GRANTS + "/b/1"),
        ("20 U.S.C. 1070 is repealed.", [GRANTS, NEXT_DOOR]),
        ("20 U.S.C. 1070a is repealed.", GRANTS),
        ("20 U.S.C. 1070-1 is repealed.", GRANTS),
        ("120 U.S.C. 1070 is repealed.", GRANTS),
    ],
)
def test_an_act_that_does_not_print_each_target_refuses(tmp_path, body, target):
    _refused(_verdict(tmp_path, _second_act(body=body, amendment_target=target)))


def test_an_act_on_two_other_sections_that_prints_both_carries(tmp_path):
    body = "Section 5 (20 U.S.C. 1070) and section 6 (20 U.S.C. 1099) are repealed."
    act = _second_act(body=body, amendment_target=[GRANTS, NEXT_DOOR])
    verdict = _verdict(tmp_path, act)
    assert verdict.status is CarryStatus.CARRIED, verdict


@pytest.mark.parametrize(
    "heading, carries",
    [
        ("Student Ineligibility Due to a High Index", True),
        ("Section 2. Student Ineligibility", True),
        (None, True),
        ("Changes of section 455", False),
        ("Amendments of title IV", False),
        ("Repeal of 20 U.S.C. 1087", False),
        ("Repeal of 10\u00ad87", False),
    ],
)
def test_the_heading_counts_beside_a_title(tmp_path, heading, carries):
    """The encoder gets the title only, so the heading is read from the row."""

    act = _second_act(title="Public Law 119-99, \u00a7 2")
    act[ACT_2]["heading"] = heading
    verdict = _verdict(tmp_path, act)
    assert (verdict.status is CarryStatus.CARRIED) is carries, verdict


@pytest.mark.parametrize(
    "side, name",
    [("view_a", "text"), ("view_a", "row_records"), ("view_b", "row_records")],
)
@pytest.mark.parametrize("known", [False, True])
def test_rows_or_texts_that_cannot_be_read_refuse(tmp_path, side, name, known):
    def unreadable(path):
        raise ValueError("not readable")

    def broken(views):
        other = {name: unreadable if known else None}
        return {**views, side: dataclasses.replace(views[side], **other)}

    held = {"body": "Section 1087 applies."}
    control = _with_row(tmp_path, held, held=held)
    assert control.status is CarryStatus.CARRIED, control
    _refused(_with_row(tmp_path, held, held=held, change=broken))


@pytest.mark.parametrize(
    "target",
    [
        UNIT,
        UNIT + "/a",
        SECTION,
        SECTION + "/r",
        "us/statute/20",
        "us/statute/20/1070x",  # the release has no such section
        [GRANTS, "20 U.S.C. 1087"],  # a name, not a citation path
        [GRANTS, SECTION + "/a"],
    ],
)
def test_a_target_that_is_not_surely_another_section_refuses(tmp_path, target):
    _refused(_verdict(tmp_path, _second_act(amendment_target=target)))


@pytest.mark.parametrize(
    "words",
    [
        "Section 1087 applies.",
        "Section 1087(a) applies.",
        "Sections 1085 through 1090 apply.",
        "20 U.S.C. 1071 et seq. applies.",
        "Part D of title IV of the Act applies.",
        "The Example Act of 1965 is amended.",
        # The section by its number in the amended act, which the Code prints beside
        # its own in the real texts: 20 U.S.C. 1087e is section 455.
        "The plan under section 455(q) ends.",
        "Section 455(q)(3) is amended by striking “other”.",
        "Section 455(q) of the Example Act of 1965 is repealed.",
        "Sections 451 through 460 of such Act are repealed.",
        "Sections 401 and 455 of the Example Act of 1965 (20 U.S.C. 1070) are repealed.",
        "§ 455(q) is repealed.",
        "Each section after section 1080 is repealed.",
        "Section ten hundred eighty-seven is repealed.",
        "In title 20, United States Code, a borrower is a parent.",
        "Title IV is amended by striking “borrower”.",
        "Part D is amended by adding a new plan.",
        "For purposes of this title, a borrower is a parent.",
        "Section 2(b) is amended.",  # the number of the act's own section
        "Secs. 451-460 are repealed.",
        "SECS. 455(q) ends.",
        "The HIGHER EDUCATION ACT OF 1965 is repealed.",
        "The Example act of 1965 is repealed.",
        "455(q)(3) is repealed.",
        "Section 401 of the Example Act of 1965 (20 U.S.C. 1070) and 455(q) end.",
        "Section 455(q) of the Example Act of 1965 (20 U.S.C. 1087) ends.",
        "Section 455(q) of the Example Act of 1965 (20 U.S.C. 1071) ends.",
        "Section 401 of the plans of section 455 of the Act (20 U.S.C. 1070) ends.",
        "Section 401 of the whole title and the Example Act (20 U.S.C. 1070) ends.",
        "Pt. D is repealed.",
        "Tit. IV is repealed.",
        "Ch. 28 is repealed.",
        "Article IV is repealed.",
        "Ti- tle IV is repealed.",
        "Title- IV is repealed.",
        "Pub. L. 89-329 is repealed.",
        "20 U.S.C. is amended.",
        "HEA (455)(q) ends.",
        "The plan (Act) ends.",
        "Ti\u00adtle IV is repealed.",
        "Ti\u200btle IV is repealed.",
        "\uff34\uff49\uff54\uff4c\uff45 IV is repealed.",
        "HEA \u2074\u2075\u2075(q) ends.",
        "Title\u200bIV is repealed.",
        "The Act\u2122 ends.",
        "The plan \uff0845\uff09 ends.",
    ],
)
def test_a_text_that_can_speak_about_the_section_refuses(tmp_path, words):
    _refused(_verdict(tmp_path, _second_act(body=f"{AMENDS} {words}")))


@pytest.mark.parametrize(
    "metadata",
    [
        {"references_to": [UNIT]},
        {"commencement_note": "It applies to loans under section 1087."},
        {"amends": [GRANTS, SECTION]},
        {"title": "Amendments of sections 1080 to 1090"},
        {"title": "Amendments of title IV"},
        {"scope_note": "title 20, United States Code"},
        {"notes": [{"beside": "b", "text": ["Section 455(q) applies."]}]},
        {"act_section": "455(q)"},
        {"act_section": "455"},
        {"act_section": 455},
        {"scope_note": "Title"},
        {"references_to": ["us/statute/20/10\u200b87/q"]},
        {"references_to": ["us/statute/20/10\uff18\uff17/q"]},
        {"statutes_at_large": "Section 455(q) is struck."},
        {"statutes_at_large": {"pages": [350], "volume": "139, section 455(q)"}},
        {"statutes_at_large": {"pages": [350], "volume": 139, "note": "Title IV"}},
        {"pages_of_the_act": {"pages": [350], "volume": 139}},
        {"repeals": "us/statute/public-law/89-329-section-455"},
        {"repeals": "us/statute/public-law/89-329/section-455/q"},
        {"repeals": "us/statute/public-law/119-99-section-455"},
    ],
)
def test_metadata_that_names_the_section_refuses(tmp_path, metadata):
    _refused(_verdict(tmp_path, _second_act(**metadata)))


def test_an_act_on_a_section_that_the_module_cites_refuses(tmp_path):
    cited = (UNIT, NEXT_DOOR)
    act = _second_act()
    assert _verdict(tmp_path, act, cited=cited).status is CarryStatus.CARRIED
    _refused(_verdict(tmp_path, act, cited=(UNIT, GRANTS)))
    _refused(_verdict(tmp_path, act, cited=(UNIT, GRANTS + "/b")))
    _refused(_verdict(tmp_path, act, dependencies=(GRANTS,)))


def test_the_section_of_the_unit_counts_when_the_module_does_not_cite_it(tmp_path):
    assert _verdict(tmp_path, _second_act(), cited=()).status is CarryStatus.CARRIED
    body = "Section 455(q)(3) of the Example Act of 1965 (20 U.S.C. 1087(q)(3)) ends."
    act = _second_act(body=body, amendment_target=UNIT)
    _refused(_verdict(tmp_path, act, cited=()))


def test_a_target_outside_the_code_refuses(tmp_path):
    guide = ("us", "guidance", "2026-01-05-guide")
    rules = "us/guidance/loans/rules"
    _write(tmp_path, guide, {rules: {"body": "A rule."}})
    old = (LOANS, SIGNED_ACT, guide)
    for key in ("amendment_target", "amends"):
        for other in (ACT_1, rules):
            act = _second_act(**{key: [GRANTS, other]})
            _refused(_verdict(tmp_path, act, old=old))


def test_the_act_can_name_its_own_section(tmp_path):
    """In its metadata, as the real rows do; in its text the number is unclear."""

    act = _second_act(
        title="Public Law 119-99, § 2(a)",
        note="Section 2(b) says that it starts on July 1, 2026.",
        body=f"(b)(2) {AMENDS} (A) (ii) It starts on July 1, 2026.",
        public_law="119\u201399",
        section="2",
        commencement_date="2026-07-01",
        commencement_citation_path=ACT_2 + "/a",
        statutes_at_large={"pages": [350], "volume": 139},
        margin_notes=[{"beside": "b/2", "notes": ["20 USC 1070 note."]}],
        source_url="https://www.govinfo.gov/content/pkg/PLAW-119publ99.xml",
    )
    verdict = _verdict(tmp_path, act)
    assert verdict.status is CarryStatus.CARRIED, verdict


def test_an_act_with_another_form_of_path_carries_without_its_number(tmp_path):
    """The rule knows the own number of "…/119-99-section-2" only."""

    path = "us/statute/public-law/119-99/section-2"
    verdict = _verdict(tmp_path, _second_act(path=path))
    assert verdict.added_amendment_documents == (path,), verdict
    _refused(_verdict(tmp_path, _second_act(path=path, note="Section 2 applies.")))


def test_a_heading_of_another_row_does_not_count(tmp_path):
    act = _second_act()
    other = {"body": "Other words.", "heading": "Changes of title IV"}
    verdict = _verdict(tmp_path, {**act, MORE_PATH: other})
    assert verdict.added_amendment_documents == (ACT_2,), verdict


def test_an_act_on_no_section_names_more_than_its_targets():
    document = types.SimpleNamespace(metadata={}, body="It ends.", citation_path=ACT_2)
    assert carry._names_more_than_its_targets(document, None)


@pytest.mark.parametrize("number", ["455", "1087"])
def test_an_act_whose_own_number_is_that_of_a_section_refuses(tmp_path, number):
    path = f"us/statute/public-law/119-99-section-{number}"
    body = f"{AMENDS} Section {number}(q) is repealed."
    _refused(_verdict(tmp_path, _second_act(body=body, path=path)))


def test_a_long_text_is_read_in_a_short_time(tmp_path):
    for filler in (" section 1 of the " * 10_000, " " * 160_000 + "1"):
        started = time.monotonic()
        _refused(_verdict(tmp_path, _second_act(body=AMENDS + filler)))
        assert time.monotonic() - started < 10


def test_an_act_in_the_scope_of_the_unit_that_names_its_target_in_words_refuses(
    tmp_path,
):
    """Discovery drops such an act, so the release is not clear."""

    hidden = {"document_type": "amendment_act", "amends": "the loan rules"}
    _refused(_verdict(tmp_path, _second_act(), hidden=hidden))


@pytest.mark.parametrize(
    "change", [{"required_for_target": True}, {"match_tier": "title"}]
)
def test_an_added_act_that_discovery_binds_more_closely_refuses(tmp_path, change):
    def closer(views):
        unit = views["view_b"].unit

        def other(requested):
            found = unit(requested)
            *signed, act = found.amendment_documents
            return dataclasses.replace(
                found,
                amendment_documents=(*signed, dataclasses.replace(act, **change)),
            )

        return {**views, "view_b": dataclasses.replace(views["view_b"], unit=other)}

    _refused(_verdict(tmp_path, _second_act(), change=closer))


def test_an_unreadable_citation_in_the_attested_release_refuses(tmp_path):
    def unreadable(views):
        citation = views["view_a"].citation

        def read(path):
            if path == ACT_2:
                raise ValueError("two rows hold it")
            return citation(path)

        plain = dataclasses.replace(views["view_a"], citation=read)
        return {**views, "view_a": plain}

    _refused(_verdict(tmp_path, _second_act(), change=unreadable))


def test_one_added_act_on_the_unit_beside_a_harmless_one_refuses(tmp_path):
    other = _second_act(path=ACT_2 + "/b", amendment_target=UNIT)
    _refused(_verdict(tmp_path, {**_second_act(), **other}))


def test_an_added_document_without_a_target_refuses(tmp_path):
    """Also the commencement section of the added act."""

    when = "us/statute/public-law/119-99-section-9"

    def with_commencement(views):
        unit = views["view_b"].unit

        def more(requested):
            found = unit(requested)
            act = found.amendment_documents[-1]
            assert act.citation_path == ACT_2
            start = dataclasses.replace(
                act, citation_path=when, title="Start", metadata={}, body="At once."
            )
            return dataclasses.replace(
                found, amendment_documents=(*found.amendment_documents, start)
            )

        return {**views, "view_b": dataclasses.replace(views["view_b"], unit=more)}

    act = _second_act()
    assert _verdict(tmp_path, act).status is CarryStatus.CARRIED
    _refused(_verdict(tmp_path, act, change=with_commencement))


def test_an_act_that_the_attested_release_held_is_not_added(tmp_path):
    """Its metadata changed, so that discovery finds it in the new release only."""

    silent = {ACT_2: {"body": AMENDS, "metadata": {"title": "An act"}}}
    held = ("us", "statute", "2026-01-04-act-section-2")
    _write(tmp_path, held, silent)
    verdict = _verdict(
        tmp_path,
        _second_act(),
        old=(LOANS, SIGNED_ACT, held),
        new=(LOANS, SIGNED_ACT, ADDED),
    )
    _refused(verdict)


@pytest.mark.parametrize("body", ["The plan is struck.", None])
def test_a_signed_act_that_changed_or_left_refuses(tmp_path, body):
    new = [LOANS, ADDED]
    if body:
        _write(tmp_path, SIGNED_ACT_NEXT, _first_act(body))
        new.append(SIGNED_ACT_NEXT)
    verdict = _verdict(tmp_path, _second_act(), new=new)
    _refused(verdict)
    assert verdict.reasons == ("re-resolved unit object differs",)


def test_a_heading_that_names_the_section_refuses(tmp_path):
    act = _second_act()
    act[ACT_2]["heading"] = "Changes of section 455"
    _refused(_verdict(tmp_path, act))


def test_a_changed_own_text_refuses(tmp_path):
    _code(tmp_path, LOANS_NEXT, **{UNIT: "(3) A borrower may give other papers."})
    verdict = _verdict(tmp_path, _second_act(), new=(LOANS_NEXT, SIGNED_ACT, ADDED))
    _refused(verdict)
    assert any("successor-text-differs" in reason for reason in verdict.reasons)


def test_a_unit_whose_file_was_replaced_gets_no_exception(tmp_path):
    """The same words in a new file: carried without the act, refused with it."""

    _code(tmp_path, LOANS_NEXT)
    new = (LOANS_NEXT, SIGNED_ACT)
    assert _verdict(tmp_path, None, new=new).status is CarryStatus.CARRIED
    _refused(_verdict(tmp_path, _second_act(), new=(*new, ADDED)))


@pytest.mark.parametrize(
    "change", [{"unit_digest": "0" * 64}, {"amendment_context": "another request"}]
)
def test_any_other_change_of_the_unit_refuses(tmp_path, change):
    def other(views):
        unit_with = views["view_b"].unit_with
        plain = dataclasses.replace(
            views["view_b"],
            unit_with=lambda *args: dataclasses.replace(unit_with(*args), **change),
        )
        return {**views, "view_b": plain}

    _refused(_verdict(tmp_path, _second_act(), change=other))


def test_the_command_names_the_added_act(tmp_path, capsys):
    _code(tmp_path)
    _write(tmp_path, SIGNED_ACT, _first_act())
    _write(tmp_path, ADDED, _second_act())
    old, new = [LOANS, SIGNED_ACT], [LOANS, SIGNED_ACT, ADDED]
    attestation = _real_attestation(tmp_path, old, UNIT)
    repo = _manifest_repo(tmp_path, {})
    module = (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {UNIT}\nrules: []\n"
    ).encode()
    applied = _bind(repo, "us/statutes/20/1087/q/3.yaml", module)
    path = repo / ".axiom/encoding-manifests/us/statutes/20/1087/q/3.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"applied_files": [applied], "source_attestation": attestation})
    )
    command = [
        f"--rulespec-repo={repo}",
        f"--corpus-path={tmp_path}",
        f"--from-release={_release_file(tmp_path, _signed(tmp_path, 'rel-a', old))}",
        f"--to-release={_release_file(tmp_path, _signed(tmp_path, 'rel-b', new))}",
        f"--public-key={TEST_RELEASE_PUBLIC_KEY}",
    ]
    assert carry.run_corpus_attestation_carry(command) == 0
    assert f"\tadded_amendment_document: {ACT_2}" in capsys.readouterr().out
    assert carry.run_corpus_attestation_carry([*command, "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)["manifests"]
    assert row["added_amendment_documents"] == [ACT_2]
