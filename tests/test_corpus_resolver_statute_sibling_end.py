"""US Code slices end at the next unit even where the text runs on.

The rows are public statute text, shortened. Each expected span is the unit as
the Office of the Law Revision Counsel publishes it.
"""

from pathlib import Path

import pytest

from axiom_encode import corpus_resolver
from axiom_encode.corpus_resolver import (
    CorpusSourceSliceError,
    resolve_local_corpus_source,
)
from tests.test_corpus_resolver import _release, _scope, _write_rows, _write_selector


def _cut(root: Path, row: str, body: str, path: str) -> str:
    version = "2026-01-01-statute-sibling-end"
    _write_selector(root, [_scope(version)])
    _write_rows(root, version, [{"citation_path": f"us/statute/{row}", "body": body}])
    return resolve_local_corpus_source(f"us/statute/{path}", _release(root)).body


C_I = (
    "(i) In general In computing the excess shelter expense deduction, a State "
    "agency may use a standard utility allowance, subject to clause (iv), except "
    "that a State agency may use an allowance that does not fluctuate within a "
    "year to reflect seasonal variations."
)
C_II = (
    "(ii) Restrictions on heating and cooling expenses An allowance for a heating "
    "or cooling expense may not be used in the case of a household that— (I) does "
    "not incur a heating or cooling expense, as the case may be; or (II) shares the "
    "expense with another individual."
)
ROW_2014_E_6 = (
    "(A) In general A household shall be entitled to an excess shelter expense "
    "deduction.\n\n"
    "(B) Maximum amount of deduction In the case of a household that does not "
    "contain an elderly or disabled individual, the deduction shall not exceed— "
    "(i) for fiscal year 1999, $275 per month; and (ii) for fiscal year 2000, "
    "$280 per month.\n\n"
    f"(C) Standard utility allowance {C_I} {C_II} (iii) Mandatory allowance (I) In "
    "general A State agency may make the use of a standard utility allowance "
    "mandatory. (II) Household election A household may switch.\n\n"
    "(D) Homeless households A State agency may elect."
)
K_4_A = (
    "(A) Energy assistance payments .— For purposes of subsection (d)(1), a payment "
    "made under a State law (other than a law referred to in paragraph (2)(G) to "
    "provide energy assistance to a household shall be considered money payable "
    "directly to the household."
)
K_4_B = (
    "(B) Energy assistance expenses .— For purposes of subsection (e)(6), an expense "
    "paid on behalf of a household shall be considered an out-of-pocket expense."
)
ROW_2012_O_1 = (
    "an establishment that sells food for home preparation and consumption and—\n\n"
    "(A) offers for sale a variety of at least 7 foods in each of the 4 categories "
    "of staple foods specified in subsection (q)(1); or\n\n"
    "(B) has over 50 percent of the total sales of the establishment or route in "
    "staple foods,\n\n"
    "as determined by visual inspection, sales records, or purchase records;"
)
ROW_2026_D_3 = (
    "A household shall be eligible if an adult member of the household—\n\n"
    "(B) has earned not less than $350 per month;\n\n"
    "(C) (i) is receiving benefits under a State program; or (ii) was receiving "
    "benefits under a State program at the time the member first received cash "
    "benefits;\n\n"
    "(D) is continuing to earn not less than $350 per month."
)


@pytest.mark.parametrize(
    "row, body, path, expected",
    [
        ("7/2014/e/6", ROW_2014_E_6, "7/2014/e/6/C/i", C_I),
        ("7/2014/k/4", f"{K_4_A}\n\n{K_4_B}", "7/2014/k/4/A", K_4_A),
        (
            "7/2026/d/3",
            ROW_2026_D_3,
            "7/2026/d/3/C/i",
            "(i) is receiving benefits under a State program; or",
        ),
        (
            "7/2020/e/2",
            "(B) Applications .— A form.\n\n(C) Electronic applications.— (i) In "
            "general .— Subject to subparagraph (B), and clause (ii), a State agency "
            "may use one. (ii) State option .— A State agency may choose.",
            "7/2020/e/2/C/i",
            "(i) In general .— Subject to subparagraph (B), and clause (ii), a State "
            "agency may use one.",
        ),
        (
            "7/9999/a/1",
            "(U) Rule A person meets subclauses (II) and (III), and (IV) of this "
            "section. (V) Next rule.\n\n(W) End.",
            "7/9999/a/1/U",
            "(U) Rule A person meets subclauses (II) and (III), and (IV) of this section.",
        ),
    ],
    ids=[
        "after-a-sentence",
        "unclosed-parenthesis",
        "after-or",
        "sibling-named-before",
        "after-citations-of-another-kind",
    ],
)
def test_statute_unit_ends_at_its_next_sibling(tmp_path, row, body, path, expected):
    assert _cut(tmp_path, row, body, path) == expected


@pytest.mark.parametrize(
    "row, body, path, reason",
    [
        ("7/2012/o/1", ROW_2012_O_1, "7/2012/o/1/B", "may belong to its parent"),
        (
            "42/402/e/1",
            "The widow of an individual who died a fully insured individual, if such "
            "widow—\n\n(A) is not married,\n\n(B) (i) has attained age 60, or (ii) has "
            "attained age 50 but has not attained age 60 and is under a disability,",
            "42/402/e/1/B/i",
            "level the text does not settle",
        ),
        (
            "7/9999/a/1",
            "(C) Terms.— (i) In general .— Each of (hh) one; (ii) two; or (jj) three. "
            "(ii) Exception .— None.",
            "7/9999/a/1/C/i",
            "level the text does not settle",
        ),
        (
            "7/9999/a/1",
            "(C) Terms.— (i) In general .— Strike “; (ii) the old words; and” there. "
            "(ii) Exception .— None.",
            "7/9999/a/1/C/i",
            "level the text does not settle",
        ),
        (
            "42/405/r",
            "(2) Agreements Each agreement is subject to subparagraph 8 8 So in "
            "original. Probably should be “paragraph”. (3)(A).\n\n(4) Next.",
            "42/405/r/2",
            "level the text does not settle",
        ),
        (
            "19/1401a/h/2",
            "Such items are—\n\n(I) supplied free of charge; and\n\n(II) not an assist.",
            "19/1401a/h/2/I",
            "first item of a Roman list",
        ),
        (
            "7/9999/a/1",
            "(A) In general The term “plan” means a plan that (1) is in writing; (2) "
            "is approved; and (3) is public.\n\n(B) Next.",
            "7/9999/a/1/A",
            "level the text does not settle",
        ),
        (
            "7/9999/a/1",
            "(A) Rule\n\n(i) one.\n\n(ii) a person who (A) is aged; (B) is blind; or "
            "(C) is disabled.\n\n(B) Next.",
            "7/9999/a/1/A/ii",
            "level the text does not settle",
        ),
        (
            "7/9999/a/1",
            "(A) Rule A person described in paragraph (2)(A); (B) of paragraph (3) "
            "applies.\n\n(B) Next.",
            "7/9999/a/1/A",
            "level the text does not settle",
        ),
        (
            "7/9999",
            "(b) X\n\n(1) Y\n\n(A) if a person—\n\n(i) is aged; or\n\n(ii) is—\n\n"
            "(I) blind; or\n\n(II) disabled,\n\nthe Secretary shall pay $100.\n\n"
            "(c) Next.",
            "7/9999/b/1/A/ii",
            "may belong to its parent",
        ),
        (
            "7/9999/a",
            "(1) Rule applies.\n\n(2), (3) Repealed. Pub. L. 100–1.\n\n(4) End.",
            "7/9999/a/1",
            "range of the next paragraphs",
        ),
        (
            "7/9999/a/1",
            "(C) meets the requirements of subparagraphs (A) and (B), and (D) files "
            "an application.",
            "7/9999/a/1/C",
            "level the text does not settle",
        ),
        (
            "7/9999/a",
            "(1) Rule Compare the prior subparagraphs (A) and (B), and (C) of this "
            "title. (2) shall also apply.\n\n(2) Next.",
            "7/9999/a/1",
            "level the text does not settle",
        ),
        (
            "7/9999/a",
            "(1) Rule applies if—\n\n(A) one; or\n\n(B) two.\n\n(2), (3) Repealed. "
            "Pub. L. 100–1.\n\n(4) End.",
            "7/9999/a/1/B",
            "range of the next paragraphs",
        ),
        (
            "7/9999/a",
            "(1) Rule A household files Form No. (2) with the agency.\n\n(2) Next.",
            "7/9999/a/1",
            "level the text does not settle",
        ),
    ],
    ids=[
        "closing-words",
        "comma-or",
        "double-letter-items",
        "quoted-marker",
        "footnote-before-marker",
        "roman-item-asked-as-letter",
        "inner-list-with-paragraph-numbers",
        "inner-list-with-parent-letters",
        "citation-after-semicolon",
        "closing-words-before-letter-c",
        "repealed-range",
        "sibling-after-citation-list",
        "citation-cue-before-citation-list",
        "repealed-range-after-last-child",
        "abbreviation-before-marker",
    ],
)
def test_statute_unit_with_an_open_end_is_refused(tmp_path, row, body, path, reason):
    with pytest.raises(CorpusSourceSliceError, match=reason):
        _cut(tmp_path, row, body, path)


SUB_B = (
    "(B) Rule A household meets subparagraph (A), (B), or (C) of paragraph (2), or "
    "clauses (i) and (ii) of subparagraph (C). See subpar. (C) as well, and section "
    "1715 l (C) of this title."
)


@pytest.mark.parametrize(
    "row, body, path, expected",
    [
        ("7/2014/e/6", ROW_2014_E_6, "7/2014/e/6/A", ROW_2014_E_6.split("\n\n")[0]),
        ("7/2014/e/6", ROW_2014_E_6, "7/2014/e/6/B", ROW_2014_E_6.split("\n\n")[1]),
        ("7/2014/e/6", ROW_2014_E_6, "7/2014/e/6/C", ROW_2014_E_6.split("\n\n")[2]),
        ("7/9999/a/1", f"(A) First.\n\n{SUB_B}\n\n(C) Last.", "7/9999/a/1/B", SUB_B),
        (
            "7/9999/a/1",
            "(G) Prior.\n\n(H) Terms The sum of— (i) one; and (ii) (I) two; or (II) "
            "three.\n\n(J) Next.",
            "7/9999/a/1/H",
            "(H) Terms The sum of— (i) one; and (ii) (I) two; or (II) three.",
        ),
        (
            "7/9999",
            "(a) A.\n\n(1) One—\n\n(A) x; or\n\n(B) y,\n\nas determined by z.\n\n"
            "(2) Two.",
            "7/9999/a/1",
            "(1) One—\n\n(A) x; or\n\n(B) y,\n\nas determined by z.",
        ),
    ],
    ids=[
        "before-a-sibling",
        "inline-children",
        "parent-of-the-clauses",
        "references-to-the-next-label",
        "roman-after-letter-h",
        "own-closing-words",
    ],
)
def test_statute_unit_that_was_right_is_unchanged(tmp_path, row, body, path, expected):
    assert _cut(tmp_path, row, body, path) == expected


@pytest.mark.parametrize(
    "row, body, path, extra",
    [
        ("7/2014/e/6", ROW_2014_E_6, "7/2014/e/6/C/i", C_II),
        ("7/2014/k/4", f"{K_4_A}\n\n{K_4_B}", "7/2014/k/4/A", K_4_B),
        ("7/2012/o/1", ROW_2012_O_1, "7/2012/o/1/B", "as determined by"),
        ("7/2026/d/3", ROW_2026_D_3, "7/2026/d/3/C/i", "(ii) was receiving benefits"),
    ],
)
def test_the_walk_alone_returns_the_next_unit(
    tmp_path, monkeypatch, row, body, path, extra
):
    """Known-bad proof: without the end check each cut holds another unit."""

    monkeypatch.setattr(
        corpus_resolver,
        "_end_statute_slice_at_sibling",
        lambda text, span, fragments: text[slice(*span)],
    )
    assert extra in _cut(tmp_path, row, body, path)
