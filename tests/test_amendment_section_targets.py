"""An amending act attaches to the units of the U.S. Code sections that it declares.

Title 7 is one stored document. The rows are shortened from Public Law 119-21.
"""

from __future__ import annotations

import pytest

from axiom_encode.corpus_attestation_carry import unit_object_digest
from axiom_encode.harness import evals
from tests.test_evals import _write_test_corpus_release

TITLE = "us/statute/7"
ACT = "us/statute/public-law/119-21-section-10108"
RENUMBER = "us/statute/public-law/119-21-section-10102/c"
APPROVAL = "us/statute/public-law/119-21-approval"
ACT_TEXT = (
    "Section 6(f) of the Act (7 U.S.C. 2015(f)) is amended to read as follows: ..."
)
RENUMBER_TEXT = (
    "Section 6(o) of the Act (7 U.S.C. 2015(o)) is amended by redesignating paragraph "
    "(7) as paragraph (8)."
)
UNITS = {
    f"{TITLE}/2012/a": "Access device means a card.",
    f"{TITLE}/2015": "Eligibility disqualifications.",
    f"{TITLE}/2015/f": "An alien is not eligible.",
    f"{TITLE}/2015/f/1": "A national is eligible.",
    f"{TITLE}/2015/o/7": "Exemption for noncontiguous states.",
    f"{TITLE}/2015/o/8": "Other program rules.",
    f"{TITLE}/2017/a": "The value of the allotment is reduced by 30 percent.",
    f"{TITLE}/2036a/c/5": "The allocation is fixed.",
    "us/statute/20/1087e/q": "A repayment plan.",
}


def _row(path, body, source, **metadata):
    return {
        "version": f"2026-07-22-{source}",
        "citation_path": path,
        "source_path": f"sources/us/statute/{source}.xml",
        "body": body,
        "source_as_of": "2026-07-22",
        "expression_date": "2026-07-22",
        "metadata": metadata,
    }


def _act(
    path=ACT, body=ACT_TEXT, targets=(f"{TITLE}/2015/f",), heading=None, **metadata
):
    fields = {
        "document_type": "amendment_act",
        "commencement_date": "2025-07-04",
        "commencement_citation_path": APPROVAL,
        "title": "Public Law 119-21",
    }
    if targets:
        fields |= {"amendment_targets": list(targets), "amends": list(targets)}
    row = _row(path, body, "act", **{**fields, **metadata})
    return row if heading is None else {**row, "heading": heading}


def _release(tmp_path, *acts):
    rows = [
        _row(TITLE, "Title 7.", "title-7"),
        *(_row(p, b, f"title-{p.split('/')[2]}") for p, b in UNITS.items()),
    ]
    if acts:
        rows += [*acts, _row(APPROVAL, "Approved July 4, 2025.", "act")]
    return _write_test_corpus_release(tmp_path, rows)


def _documents(release, unit):
    source = evals.resolve_corpus_source_unit(unit, release)
    return {d.citation_path: d.required_for_target for d in source.amendment_documents}


def test_an_act_attaches_only_to_the_sections_that_it_declares(tmp_path):
    renumber = _act(RENUMBER, RENUMBER_TEXT, (f"{TITLE}/2015/o/7",))
    release = _release(tmp_path, _act(), renumber)

    # The target, its section and a paragraph below it need the act.
    for unit in (f"{TITLE}/2015/f", f"{TITLE}/2015", f"{TITLE}/2015/f/1"):
        found = _documents(release, unit)
        assert found[ACT] and found[APPROVAL], unit
    # A renumbered paragraph that the act does not declare still sees it.
    assert _documents(release, f"{TITLE}/2015/o/8") == {
        ACT: False,
        RENUMBER: False,
        APPROVAL: False,
    }
    for unit in (
        f"{TITLE}/2012/a",
        f"{TITLE}/2017/a",
        f"{TITLE}/2036a/c/5",
        "us/statute/20/1087e/q",
    ):
        assert _documents(release, unit) == {}, unit


def test_the_unit_object_of_another_section_does_not_change(tmp_path):
    before = _release(tmp_path / "before")
    after = _release(tmp_path / "after", _act())

    def same(unit):
        return unit_object_digest(
            evals.resolve_corpus_source_unit(unit, before)
        ) == unit_object_digest(evals.resolve_corpus_source_unit(unit, after))

    assert same(f"{TITLE}/2017/a")
    assert not same(f"{TITLE}/2015/f")


@pytest.mark.parametrize(
    "fields",
    [
        {"targets": ()},
        {"targets": (), "amends": f"{TITLE}/2015/f"},
        {"targets": (TITLE,)},
        {"targets": (f"{TITLE}/2015/f", TITLE)},
        {"amends": [f"{TITLE}/2015/f", "Food and Nutrition Act of 2008"]},
        {"amended_act": "Food and Nutrition Act of 2008"},
        {"targets": (f"{TITLE}/2051/f",)},
        {"targets": (f"{TITLE}/2012-2036",)},
        {"targets": (f"{TITLE}/chapter-51",)},
        {"body": "Section 8 (7 U.S.C. 2015(f) and 2017(a)) is amended."},
        {"body": "Section 2017(a) of title 7, United States Code, is amended."},
        {
            "body": "Section 643(a) is amended. Section 2017(a) is amended by striking 30."
        },
        {"body": "7 U.S.C. sec. 2017(a) is amended."},
        {"body": "7 U.S.C.A. § 2017(a) is amended."},
        {"body": "Food stamp is struck in 7 U.S.C. 2011-2036d."},
        {"body": "7 U.S.C. 2011 through 2036d are amended."},
        {"body": "See 7 U.S.C. 2014(e)(6). See also 2017(a)."},
        {"body": f"(7 U.S.C. {'2012(a), ' * 30}2017(a)) is amended."},
        {"body": "The Act (7 U.S.C. 2011 et seq.) applies."},
        {
            "body": "The Food and Nutrition Act of 2008 is amended by striking food stamp."
        },
        {"body": "Chapter 51 of title 7, United States Code, is amended."},
        {"heading": "Amendment of section 2017"},
        {"title": "An act to amend section 2017"},
    ],
)
def test_an_unclear_declaration_keeps_the_document_match(tmp_path, monkeypatch, fields):
    release = _release(tmp_path, _act(**fields))
    unit = f"{TITLE}/2017/a"
    found = _documents(release, unit)
    monkeypatch.setattr(
        evals, "_amendment_names_other_us_code_sections", lambda *_a, **_k: False
    )
    assert found == _documents(release, unit)
    if fields != {"targets": ()}:
        assert found


@pytest.mark.parametrize("body", ["", None])
def test_an_act_without_a_text_keeps_the_document_match(tmp_path, body):
    release = _release(tmp_path, _act(body=body))
    with pytest.raises(ValueError, match="amendment"):
        _documents(release, f"{TITLE}/2017/a")


def test_a_date_is_no_section_number(tmp_path):
    body = "Section 6(f) is amended on December 31, 2017, for fiscal year 2017."
    assert _documents(_release(tmp_path, _act(body=body)), f"{TITLE}/2017/a") == {}


def test_the_declared_section_counts_without_a_citation_in_the_text(tmp_path):
    release = _release(tmp_path, _act(body="Section 6(f) is amended to read: ..."))
    assert _documents(release, f"{TITLE}/2015/f")[ACT]
    # A sibling paragraph of the section, which the act does not declare.
    assert _documents(release, f"{TITLE}/2015/o/8") == {ACT: False, APPROVAL: False}
    assert _documents(release, f"{TITLE}/2017/a") == {}


@pytest.mark.parametrize(
    ("target", "unit", "attached"),
    [
        ("us/statute/42/1396r-8/a", "us/statute/42/1396r-8/k", True),
        ("us/statute/42/1396r-8/a", "us/statute/42/1396r/a", False),
        ("us/statute/42/1396r/a", "us/statute/42/1396r-8/a", False),
        ("us/statute/26/45r/a", "us/statute/26/45R/b", True),
        ("us/statute/26/45R/a", "us/statute/26/45S/a", False),
        ("us/statute/7/2036a/c", "us/statute/7/2036/a", False),
    ],
)
def test_a_section_is_its_whole_number(tmp_path, target, unit, attached):
    rows = [_row(f"us/statute/{t}", f"Title {t}.", f"title-{t}") for t in (7, 26, 42)]
    for path in (
        "us/statute/42/1396r-8/a",
        "us/statute/42/1396r-8/k",
        "us/statute/42/1396r/a",
        "us/statute/26/45R/a",
        "us/statute/26/45R/b",
        "us/statute/26/45S/a",
        "us/statute/7/2036/a",
        "us/statute/7/2036a/c",
    ):
        rows.append(_row(path, "A rule.", f"title-{path.split('/')[2]}"))
    act = _act(body="The provision is amended to read: ...", targets=(target,))
    rows += [act, _row(APPROVAL, "Approved July 4, 2025.", "act")]
    release = _write_test_corpus_release(tmp_path, rows)
    assert (ACT in _documents(release, unit)) is attached


def test_a_title_of_the_code_and_another_country_keep_the_document_match(tmp_path):
    release = _release(tmp_path, _act())
    assert ACT in _documents(release, TITLE)
    danish = _write_test_corpus_release(
        tmp_path / "dk",
        [
            _row("dk/statute/benefit/section-1", "The divisor is 12.", "benefit"),
            _row("dk/statute/benefit/section-2", "The divisor is 13.", "benefit"),
            _row(
                "dk/statute/amendment-2027",
                "Change 12 to 24.",
                "amendment",
                amendment_target="dk/statute/benefit/section-1",
                amends="dk/statute/benefit/section-1",
            ),
        ],
    )
    assert _documents(danish, "dk/statute/benefit/section-2") == {
        "dk/statute/amendment-2027": False
    }
