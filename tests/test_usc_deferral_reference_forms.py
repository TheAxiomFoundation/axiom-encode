"""A unit whose whole text is one U.S. Code reference binds a deferral to it."""

from __future__ import annotations

import time

import pytest

from axiom_encode.harness.source_completeness import (
    _reason_dependency_is_source_bound,
    _unit_is_one_usc_reference,
)

SNAP = "Cannot be computed until 7 U.S.C. 2022(c)(3)(A) is encoded."
LEGAL = "Cannot be computed until 42 U.S.C. 662(e) is encoded."
DRUG = "Cannot be computed until 21 U.S.C. 802 is encoded."

ACT = (
    "section 13(c)(3)(A) of the Food and Nutrition Act of 2008 "
    "[ 7 U.S.C. 2022(c)(3)(A) ]"
)
ROUND = ACT.replace("[", "(").replace("]", ")")
WHOLE = "section 13 of such Act [ 7 U.S.C. 2022(c)(3)(A) ]"
SUCH = "section 13(c)(3)(A) of such Act [ 7 U.S.C. 2022(c)(3)(A) ]"
AGREED = (
    "the amount (if any) determined pursuant to an agreement submitted to the "
    "State agency under "
)
LEVIED = (
    "any amount otherwise required to be so deducted and withheld from such "
    "unemployment compensation through legal process "
)
W = "(as defined in section 662(e) of this title)"
T = (
    "the term “controlled substance” has the meaning given such term in "
    "section 802 of title 21"
)
HEALTH = "Cannot be computed until 42 USC 300gg–91 is encoded."
INDIAN = "Cannot be computed until 25 U.S.C. 1603 is encoded."
PLANS = (
    "The terms “group health plan”, “group health insurance coverage”, and “health "
    "insurance coverage” have the meanings given such terms in section 300gg–91 of "
    "this title ."
)
TRIBES = (
    "The terms “Indian”, “Indian tribe”, “tribal organization”, and “urban Indian "
    "organization” have the meanings given such terms in section 4 of the Indian "
    "Health Care Improvement Act ( 25 U.S.C. 1603 )."
)
SECTION = (
    "In this section, the terms “allotment”, “benefit”, “household”, “retail food "
    "store”, and “State agency” have the meaning given those terms in section 662(e) "
    "of this title ."
)


def _bound(source: str, reason: str, unit: str = "us/statute/42/503/d/2") -> bool:
    return _reason_dependency_is_source_bound(reason, source, corpus_citation_path=unit)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (f"{AGREED}{ACT}, or", SNAP),
        (f"(II) {AGREED}{ACT}; and\n", SNAP),
        (f"any amount required to be deducted pursuant to {SUCH}, and", SNAP),
        (f"{LEVIED}{W}, and", LEGAL),
        (f"{LEVIED}(as defined in section 662(e) 4 of this title), and", LEGAL),
        (f"{LEVIED}(as defined in section 662(e) 12 of this title).", LEGAL),
        (f"the amount required to be withheld through legal process {W}", LEGAL),
        (f"any amount determined under {SUCH}", SNAP),
        (
            f"{AGREED}{ACT}, or".replace(
                "Food and Nutrition Act of 2008", "Food Stamp Act of 1977"
            ),
            SNAP,
        ),
        (
            "the amount (if any) determined pursuant to an agreement submitted to "
            "the State supplemental nutrition assistance program benefits agency "
            f"under {ACT}, or",
            SNAP,
        ),
        (
            "any amount otherwise required to be deducted and withheld from the "
            f"unemployment compensation pursuant to {SUCH}, and",
            SNAP,
        ),
        (f"{T} .", DRUG),
        (f"(B) {T}; and", DRUG),
        (f"The{T[3:]}", DRUG),
        (T.replace("the meaning", "the same meaning"), DRUG),
        (T.replace("802 of title 21", "662(e) of this title"), LEGAL),
        # The en dash of a section number.
        (T.replace("802 of title 21", "300gg–91 of this title"), HEALTH),
        # Two or more terms that one provision defines.
        (PLANS, HEALTH),
        (f"(3) {PLANS}", HEALTH),
        (PLANS.replace("the meanings", "the same meanings"), HEALTH),
        (PLANS.replace("given such", "given to the"), HEALTH),
        (PLANS.replace(", and", " and"), HEALTH),
        (PLANS.replace("“group health plan”, ", "").replace("”, and", "” and"), HEALTH),
        (PLANS.replace("300gg–91 of this title", "802 of title 21"), DRUG),
        (TRIBES, INDIAN),
        (TRIBES.replace("the Indian Health Care Improvement", "such"), INDIAN),
        (SECTION, LEGAL),
        (SECTION.replace("this section", "this subsection"), LEGAL),
        (SECTION.replace("In this section, the", "The"), LEGAL),
    ],
)
def test_a_unit_that_is_one_reference_binds(source, reason):
    assert _bound(source, reason)


@pytest.mark.parametrize(
    ("label", "source", "reason"),
    [
        # Another provision.
        (
            "bracket of another paragraph",
            f"{AGREED}{ACT}, or".replace("A) ]", "B) ]"),
            SNAP,
        ),
        (
            "Act citation of another paragraph",
            f"{AGREED}{SUCH}, or".replace("13(c)(3)(A)", "13(c)(3)(B)"),
            SNAP,
        ),
        (
            "Act citation of a shallower paragraph",
            f"{AGREED}{SUCH}, or".replace("13(c)(3)(A)", "13(3)(A)"),
            SNAP,
        ),
        (
            "Act citation without a paragraph",
            f"{AGREED}{SUCH}, or".replace("13(c)(3)(A)", "13"),
            SNAP,
        ),
        ("other section", T.replace("802", "803"), DRUG),
        ("other title", T.replace("title 21", "title 20"), DRUG),
        ("another title", f"{LEVIED}{W}".replace("this title", "title 21"), LEGAL),
        ("another Act", f"{LEVIED}{W}".replace("this title", "this Act"), LEGAL),
        ("this chapter", f"{LEVIED}{W}".replace("this title", "this chapter"), LEGAL),
        ("no footnote", f"{LEVIED}{W}".replace("662(e)", "662(e) 104"), LEGAL),
        ("joined footnote", f"{LEVIED}{W}".replace("662(e)", "662(e)4"), LEGAL),
        # More text after the reference.
        ("exception, same line", f"{T}, except that alcohol is included.", DRUG),
        ("exception after a semicolon", f"{T}; except that alcohol is included.", DRUG),
        ("exception on the next line", f"{T},\nexcept that alcohol is included.", DRUG),
        ("exception in a sentence", f"{T}. Such term does not include alcohol.", DRUG),
        ("addition", f"{T}, and alcohol.", DRUG),
        ("next branch", f"(A) {T}, and\n(B) the benefit is $50.", DRUG),
        (
            "exception to the amount",
            f"{LEVIED}{W}, except that alimony is included",
            LEGAL,
        ),
        (
            "note in the bracket",
            f"{AGREED}{ACT}, or".replace("(A) ]", "(A) note ]"),
            SNAP,
        ),
        # More text in front of the reference.
        ("condition in front", f"Except as provided in paragraph (3),\n{T}.", DRUG),
        ("rule in front", f"The State shall reduce the benefit.\n(2) {T}.", DRUG),
        ("negated meaning", T.replace("has the", "does not have the"), DRUG),
        (
            "pointer with a rule",
            f"For the recovery of overissuances, see {ACT}, and the State agency "
            "shall not reduce the weekly benefit of a minor.",
            SNAP,
        ),
        ("no link", f"the amount in a report on {ACT}.", SNAP),
        ("no amount", f"a report submitted under {ACT}.", SNAP),
        (
            "bracket without an Act",
            "any amount under a plan [ 7 U.S.C. 2022(c)(3)(A) ].",
            SNAP,
        ),
        # A computation or a rule of the unit's own.
        (
            "duty",
            f"The State agency shall deduct the amount determined under {ACT}.",
            SNAP,
        ),
        (
            "percent",
            f"the amount equal to 50 percent of support obligations {W}.",
            LEGAL,
        ),
        ("percent in words", f"the amount of fifty percent of the support {W}.", LEGAL),
        (
            "lesser of",
            f"any amount that is the lesser of the debt and the levy {W}.",
            LEGAL,
        ),
        ("negation", f"any amount not withheld under {ACT}.", SNAP),
        ("other than", f"any amount other than support {W}.", LEGAL),
        (
            "condition",
            f"any amount withheld, if the individual agrees, under {ACT}.",
            SNAP,
        ),
        *[
            (
                f"free text: {words}",
                f"the amount {words} support obligations {W}.",
                LEGAL,
            )
            for words in (
                "of the benefit reduced by",
                "of the benefit remaining after deduction of",
                "of two-thirds of the",
                "of the difference between the benefit and",
                "that cannot be collected as",
                "in lieu of",
                "owed under subchapter IV or as",
            )
        ],
        *[
            (f"added text: {words}", f"{LEVIED[:-1]}{words} {W}, and", LEGAL)
            for words in (
                " in equal parts",
                ", with the exception of alimony,",
                " only to the extent agreed",
            )
        ],
        (
            "offset",
            f"{LEVIED}{W}, and".replace("amount", "amount, net of fees,"),
            LEGAL,
        ),
        ("other base", f"{LEVIED}{W}, and".replace("any amount", "any fee"), LEGAL),
        (
            "both name another paragraph",
            f"any amount determined under {SUCH}".replace("(A)", "(B)"),
            SNAP,
        ),
        (
            "both name a parent",
            f"any amount determined under {SUCH}".replace("(3)(A)", "(3)"),
            SNAP,
        ),
        (
            "other paragraph of the section",
            f"{LEVIED}{W}, and".replace("(e)", "(d)"),
            LEGAL,
        ),
        (
            "a Code beside the Act",
            f"any amount determined under {ACT}".replace(
                "the Food", "the Internal Revenue Code and the Food"
            ),
            SNAP,
        ),
        (
            "text in place of an Act name",
            f"any amount determined under {ACT}".replace(
                "the Food", "the agreement for the Food"
            ),
            SNAP,
        ),
        *[
            (
                f"joined names: {names}",
                f"any amount determined under {ACT}".replace(
                    "Food and Nutrition Act", names
                ),
                SNAP,
            )
            for names in (
                "Social Security Act and Food Stamp Act",
                "Social Security Acts and Food Stamp Act",
                "Internal Revenue Code and Food Stamp Act",
                "Social Security Amendments and Food Stamp Act",
                "Social Security Program and the Food Stamp Act",
            )
        ],
        *[
            (f"closed wording: {words}", f"any amount {words} under {SUCH}", SNAP)
            for words in (
                "not required to be deducted",
                "required to be never deducted",
                "exempted",
                "required to be deducted from two thirds of the benefit",
                "determined, less any fee,",
                "determined otherwise than",
            )
        ],
        (
            "other than as defined",
            f"{LEVIED}{W}, and".replace("(as", "(other than as"),
            LEGAL,
        ),
        ("two terms", f"the term “test” means any drug test, and {T}", DRUG),
        # Terms with a text of their own, or with two provisions.
        *[
            (f"terms: {words}", PLANS.replace(old, words), HEALTH)
            for old, words in (
                (
                    "“group health plan”",
                    "“group health plan” (other than a State plan)",
                ),
                ("“group health plan”", "group health plan"),
                (", and “health", ", or “health"),
                ("have the", "do not have the"),
                ("have the", "include a plan of the State and have the"),
                ("The terms", "Except for a State plan, the terms"),
                ("The terms", "In this chapter, the terms"),
                ("the meanings given such", "the broad meanings given such"),
                ("this title .", "this title, except that a State plan is included."),
                ("this title .", "this title . Such terms include a State plan."),
                ("this title", "this title and section 1167(1) of title 29"),
                ("this title", "this chapter"),
                ("300gg–91", "300gg–92"),
                ("300gg–91", "300gg/91"),
                ("300gg–91", "300gg"),
                ("section 300gg–91", "sections 300gg–91 and 300gg–92"),
                ("section 300gg–91", "section 300gg–91(b)"),
            )
        ],
        # The form of an amount keeps its square brackets and its paragraph.
        ("amount: round brackets", f"{AGREED}{ROUND}", SNAP),
        ("amount: no paragraph", f"{AGREED}{WHOLE}", SNAP),
        ("terms: other Act citation", TRIBES.replace("1603", "1604"), INDIAN),
        ("terms: a paragraph of the Act", TRIBES.replace("4 of", "4(a) of"), INDIAN),
        ("terms: more", TRIBES.replace("1603 ).", "1603 ), or a member."), INDIAN),
        ("terms: note", TRIBES.replace("1603 )", "1603 note )"), INDIAN),
        (
            "no term",
            "The terms have the meanings given such terms in " + PLANS[-34:],
            HEALTH,
        ),
        # A second citation.
        ("second U.S.C.", f"{AGREED}{ACT} or 26 U.S.C. 6402(f).", SNAP),
        (
            "U.S.C. in front",
            f"any amount under 26 U.S.C. 6305(a) and support {W}, and",
            LEGAL,
        ),
        ("taxes too", f"{LEVIED}{W} and taxes described in 26 U.S.C. 6402(f).", LEGAL),
        ("public law", f"{AGREED}{ACT} and Pub. L. 104-193, or", SNAP),
        ("paragraph", f"any amount under paragraph (b) and support {W}.", LEGAL),
        ("chapter", f"any amount under chapter VII and support {W}.", LEGAL),
        (
            "second Act",
            f"any amount under section 9(a) of such Act, or under {ACT}.",
            SNAP,
        ),
        (
            "bracket of the second Act",
            "the amount determined under section 13(c)(3)(A) of the Social Security "
            "Act and the Food and Nutrition Act of 2008 [ 7 U.S.C. 2022(c)(3)(A) ].",
            SNAP,
        ),
        (
            "second defined service",
            "case management services (as defined in section 662(e) of this title) "
            "and services described in section 1396a(z)(2)(F) of this title;",
            LEGAL,
        ),
    ],
)
def test_known_bad_texts_stay_refused(label, source, reason):
    assert not _bound(source, reason), label


def test_of_this_title_needs_the_title_of_the_unit():
    source = f"{LEVIED}{W}, and"
    assert _bound(source, LEGAL)
    assert not _bound(source, LEGAL, unit="us/statute/26/24/c")


def test_the_forms_need_a_unit_of_the_us_code():
    assert _bound(f"{T}.", DRUG)
    assert not _bound(f"{T}.", DRUG, unit="us-vt/statute/18/4201")


@pytest.mark.parametrize(
    "source",
    [
        "the amount determined " + "under section 1(a) of the " * 2000,
        "the amount" + " " * 40000,
        "any amount determined through legal process " + "(as defined in " * 3000,
        T + " " * 40000 + "x",
        "The terms " + "“a”, " * 8000 + "and “b” have the meaning",
        "The terms " + "“" * 40000,
        "the amount determined under section 1(a) of the " + "Food " * 8000,
    ],
)
def test_long_texts_are_read_fast(source):
    start = time.perf_counter()
    assert not _unit_is_one_usc_reference(
        source, title="7", section="2022", fragments=("c",), unit_title=False
    )
    assert time.perf_counter() - start < 5
