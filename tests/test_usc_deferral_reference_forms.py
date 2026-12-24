"""U.S. Code wordings that bind a deferral to the provision that they cite."""

from __future__ import annotations

import pytest

from axiom_encode.harness.source_completeness import (
    _reason_dependency_is_source_bound,
)

SNAP = "Cannot be computed until 7 U.S.C. 2022(c)(3)(A) is encoded."
LEGAL = "Cannot be computed until 42 U.S.C. 662(e) is encoded."
DRUG = "Cannot be computed until 21 U.S.C. 802 is encoded."

ACT = "section 13(c)(3)(A) of the Food and Nutrition Act of 2008"
AGREEMENT = "the amount determined pursuant to an agreement submitted under "
TERM = "the term “controlled substance” has the meaning given such term in "
PROCESS = "any amount required to be withheld through legal process "


def _bound(source: str, reason: str) -> bool:
    return _reason_dependency_is_source_bound(
        reason, source, corpus_citation_path="us/statute/42/503/d/2"
    )


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (f"{AGREEMENT}{ACT} [ 7 U.S.C. 2022(c)(3)(A) ], or", SNAP),
        (f"{AGREEMENT}section 13(c)(3)(A) of such Act [7 U.S.C. 2022(c)(3)(A)];", SNAP),
        (f"{PROCESS}(as defined in section 662(e) of this title), and", LEGAL),
        (f"{PROCESS}(as defined in section 662(e) 4 of this title), and", LEGAL),
        (f"{PROCESS}as defined in section 662(e) of this title.", LEGAL),
        (f"{TERM}section 802 of title 21 .", DRUG),
        (f"(B) {TERM}section 802 of title 21; and", DRUG),
        (f"{TERM}section 662(e) of this title.", LEGAL),
    ],
)
def test_the_reference_binds(source, reason):
    assert _bound(source, reason)


@pytest.mark.parametrize(
    ("label", "source", "reason"),
    [
        ("other paragraph", f"{AGREEMENT}{ACT} [ 7 U.S.C. 2022(c)(3)(B) ], or", SNAP),
        (
            "bracket names another paragraph than the Act citation",
            f"{AGREEMENT}section 13(c)(3)(B) of such Act [ 7 U.S.C. 2022(c)(3)(A) ], or",
            SNAP,
        ),
        (
            "bracket names a deeper paragraph than the Act citation",
            f"{AGREEMENT}section 13(3)(A) of such Act [ 7 U.S.C. 2022(c)(3)(A) ], or",
            SNAP,
        ),
        (
            "bracket holds more than the citation",
            f"{AGREEMENT}{ACT} [ 7 U.S.C. 2022(c)(3)(A) note ], or",
            SNAP,
        ),
        (
            "no link in front of the Act",
            f"a report on {ACT} [7 U.S.C. 2022(c)(3)(A)].",
            SNAP,
        ),
        (
            "negated link in front of the Act",
            f"an amount not set in accordance with {ACT} [ 7 U.S.C. 2022(c)(3)(A) ].",
            SNAP,
        ),
        (
            "second citation beside the bracket",
            f"withheld under section 9(a) of such Act, or under {ACT} "
            "[ 7 U.S.C. 2022(c)(3)(A) ], or",
            SNAP,
        ),
        (
            "bracket without an Act",
            "amounts under a plan [ 7 U.S.C. 2022(c)(3)(A) ].",
            SNAP,
        ),
        (
            "second citation in the clause",
            "case management services (as defined in section 662(e) of this title) "
            "and services described in section 1396a(z)(2)(F) of this title;",
            LEGAL,
        ),
        (
            "a CFR citation in the clause",
            f"{PROCESS}(as defined in section 662(e) of this title) under 45 CFR 303.100;",
            LEGAL,
        ),
        (
            "another title",
            f"{PROCESS}(as defined in section 662(e) of title 21), and",
            LEGAL,
        ),
        (
            "another Act",
            f"{PROCESS}(as defined in section 662(e) of this Act), and",
            LEGAL,
        ),
        (
            "a number that is no footnote",
            f"{PROCESS}(as defined in section 662(e) 104 of this title), and",
            LEGAL,
        ),
        (
            "the phrase does not close",
            f"{PROCESS}(as defined in section 662(e) of this title and by the State), and",
            LEGAL,
        ),
        (
            "negated definition",
            f"{PROCESS}(other than as defined in section 662(e) of this title), and",
            LEGAL,
        ),
        (
            "the definition adds to the term",
            f"{TERM}section 802 of title 21, and marihuana.",
            DRUG,
        ),
        (
            "the definition has an exception",
            f"{TERM}section 802 of title 21, except that alcohol is included.",
            DRUG,
        ),
        (
            "a rule in front of the term",
            f"A State may test, and {TERM}section 802 of title 21.",
            DRUG,
        ),
        ("other section", f"{TERM}section 803 of title 21.", DRUG),
        ("other title", f"{TERM}section 802 of title 20.", DRUG),
        (
            "negated meaning",
            "the term “controlled substance” does not have the meaning given such "
            "term in section 802 of title 21.",
            DRUG,
        ),
    ],
)
def test_known_bad_wordings_stay_refused(label, source, reason):
    assert not _bound(source, reason), label
