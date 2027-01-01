"""An amending act attaches to the units of the U.S. Code sections that it declares.

Title 7 is one stored document. The rows are shortened from Public Law 119-21.
"""

from __future__ import annotations

import pytest

from axiom_encode.corpus_attestation_carry import unit_object_digest
from axiom_encode.harness import evals
from axiom_encode.harness.us_code_sections import text_names_section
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
    f"{TITLE}/chapter-51": "Supplemental nutrition assistance program.",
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


NAMED = [
    ("Section 661\u2014Deductions for trusts", "661"),
    ("SEC. 661\u2014DEDUCTIONS", "661"),
    ("in section 661\u2014by striking 'x'", "661"),
    ("42 U.S.C. 1396\u20131396w\u20135", "1396a"),
    ("42 U.S.C. 1396a-1396w-5", "1396p"),
    ("42 U.S.C. 1396 through 1396w-5", "1396p"),
    ("42 U.S.C. 1395c-1396w-5", "1395w-4"),
    ("7 U.S.C. 2011-2036d-1", "2017"),
    ("7 U.S.C. 2011 to 2036, inclusive", "2017"),
    ("sections 2011(a)(1) through 2036", "2017"),
    ("section 2011 of title 7 through section 2036 of such title", "2017"),
    ("between sections 2011 and 2036", "2017"),
    ("sections 2017-18", "2018"),
    ("7 U.S.C. 2011 ff.", "2017"),
    ("The Act of 2008, as amended by section 4001, is amended by striking x", "2017"),
    ("The Act of 2008 (as amended by section 4001) is amended", "2017"),
    ("The Act of 2008 (7 U.S.C. 2011 note) is amended", "2017"),
    ("The Act, as in effect before this Act, is amended", "2017"),
    ("The Internal Revenue Code of 1986 shall be amended", "661"),
    ("Title XIX of the Social Security Act is repealed", "1396a"),
    ("Chapter 51 is amended", "2017"),
    ("Subchapter A of chapter 1 is amended", "661"),
    ("The table of sections for part I of subchapter J", "661"),
    ("Section 643(a) is amended. The Act of 2008 is amended", "2017"),
    ("Section 643(a) is amended, and the Act of 2008 is amended", "2017"),
    (
        "Except as provided in section 4407 of this Act, the Act of 2008 is amended",
        "2017",
    ),
    ("Notwithstanding section 3 of such Act, the Act of 1977 is amended", "2017"),
    ("Except as provided in section 4 of this Act, chapter 51 is amended", "2017"),
    ("Consistent with section 5 of title I, title IV is amended", "2017"),
    ("Section 4 of the Lunch Act and the Act of 2008 are amended", "2017"),
    ("Section 6 of such Act is amended, and the Act of 2008 is amended", "2017"),
    ("sections 1395w-101 through 1395w-154", "1395w-112"),
    ("42 U.S.C. 1320a-7a-1320a-7c", "1320a-7b"),
    ("\u00a7 2011 through \u00a7 2036", "2017"),
    ("\u00a7\u00a7 2011\u2013\u00a72036", "2017"),
    ("sec. 2011 through sec. 2036", "2017"),
    ("section 2011 of this title through section 2036 of this title", "2017"),
    ("section 2011 of title 7 through 2036", "2017"),
    ("42 U.S.C. 300aa-300jj-5", "300gg"),
    ("Conforming amendments--661(a) is changed", "661"),
    ("7USC2017", "2017"),
    ("sections2017 and 2018", "2017"),
    ("section 2017\u00b9", "2017"),
    ("section 2017\u200b(a)", "2017"),
    ("/us/usc/t7/s2017/a", "2017"),
    ("section 1396r\u20138(k)", "1396r-8"),
    ("in 2017(a), on January 1, 2017(b)", "2017"),
]
OTHERS = [
    ("section 1396r\u20138(k)", "1396r"),
    ("section 1396r-8(k)", "1396a"),
    ("section 1396r-8(k)", "1397aa"),
    ("7 U.S.C. 2036a(c)", "2036"),
    ("42 U.S.C. 12017(a)", "2017"),
    ("sections 2011 to 2016", "2017"),
    ("between sections 2011 and 2016", "2017"),
    ("December 31, 2028", "2028"),
    ("in fiscal year 2028", "2028"),
    ("on 2028-12-31", "2028"),
    ("Public Law 96-422", "422"),
    ("Pub. L. No. 119-21", "21"),
    ("paragraph (1) of section 643(a)", "1"),
    ("Section 643(a) of the Internal Revenue Code of 1986 is amended", "661"),
    ("Section 6(f) of the Act of 2008 (as amended by section 4) is amended", "2017"),
    ("Section 1902 of title XIX of the Social Security Act is amended", "1397aa"),
]


@pytest.mark.parametrize(
    ("text", "section", "named"),
    [(*case, True) for case in NAMED] + [(*case, False) for case in OTHERS],
)
def test_the_sections_that_a_text_names(text, section, named):
    assert text_names_section(text, section) is named
