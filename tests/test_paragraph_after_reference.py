"""Paragraphs after a finished sentence on the same line (#3216)."""

import pytest

from axiom_encode.harness import source_completeness as completeness
from axiom_encode.harness.source_completeness import recognize_source_structure
from tests.test_source_completeness_us_structure import (
    _analyze,
    _module,
    _structure_issues,
)

PATH = "us/regulation/7/273/4"
ROWS = ["AB", "12", "ab"]


def _paths(text):
    return [
        branch.path
        for branch in recognize_source_structure(text, corpus_citation_path=PATH)
    ]


def _labels(text):
    return ["/".join(path) for path in _paths(text)]


def _missing(source, *cited):
    """The paragraphs that the check asks for when a module cites only these."""
    candidate = _module(PATH, *(f"7 CFR 273.4{label}" for label in cited))
    return [
        issue
        for issue in _structure_issues(_analyze(candidate, source, PATH))
        if "neither encoded nor precisely deferred" in issue
    ]


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("tail", ["", " under the act"])
def test_omitted_duty(row, tail):
    first, second = row
    source = (
        f"({first}) One rule applies{tail}. ({second}) The agency must verify wages."
    )
    issues = _missing(source, f"({first})")
    assert any(f"({second})".lower() in issue.lower() for issue in issues), issues


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize(
    "tail",
    [
        "",
        " in accordance with 7 CFR 273.7",
        " in accordance with the act",
        " under this section",
        " as provided in this paragraph",
        " under (c) of this section",
    ],
)
def test_next_paragraph(row, tail):
    first, second = row
    text = f"({first}) One rule applies{tail}. ({second}) A term means hours."
    assert _paths(text) == [(first.lower(),), (second.lower(),)]


@pytest.mark.parametrize(
    "citation",
    [
        "See 106 CMR 362.310(C)(8)",
        "7 CFR 273.7 (b) applies",
        "under section 12. (b) of the act",
        "Pub. L. No. 104-193, Sec. 115. (a)",
    ],
)
def test_citation(citation):
    assert _paths(f"(a) One rule applies {citation}.") == [("a",)]


@pytest.mark.parametrize(
    "word",
    "Sec. Secs. ss. s. Subsec. Subsecs. par. pars. para. sub. subs. subd. subch. "
    "ch. art. cl. col. cols. eq. fig. tbl. reg. regs. app. pt. p. pp. no. nos. "
    "Stat. Stats. Ann. U.S.C. C.F.R. U.S. Mass. Wis. Okla. cf. e.g.".split(),
)
def test_shortened_word(word):
    # A capital follows, so only the word tells that the sentence goes on.
    assert _labels(f"(a) Pay the amount under {word} (b) Wisconsin law.") == ["a"]
    assert _labels(f"(1) Pay the amount under {word} (2) Wisconsin law.") == ["1"]


@pytest.mark.parametrize("reference", ["under par. (b) 1.", "in pars. (b) and (c)"])
def test_reference_with_a_shortened_word(reference):
    source = (
        "(a) To federal income add:\n"
        f"(1) The amount of any interest, except as provided {reference}, less "
        "expenses.\n"
        "(2) Losses not allocable to this state.\n"
        "(b) From federal income subtract exempt interest.\n"
        "(c) A resident files one return."
    )
    assert _labels(source) == ["a", "a/1", "a/2", "b", "c"]
    assert _missing(source, "(a)", "(a)(1)", "(a)(2)", "(b)", "(c)") == []


@pytest.mark.parametrize(
    "sentence",
    [
        "The person must live in the U.S.",
        "The office must stay open until 5 p.m.",
        "The rule ends when the household answers no.",
        "This act amends section 12.",
        "See Pub. L. No. 104-193, Sec. 115.",
    ],
)
@pytest.mark.parametrize(
    "duty", ["The agency must verify wages.", "Of the wages, half."]
)
def test_earlier_paragraph_stays(sentence, duty):
    text = f"(A) {sentence} (B) {duty}"
    assert _labels(text) == ["a", "b"]
    assert _missing(text, "(A)")


def test_child_row_never_becomes_the_top_row():
    # 106 CMR 365.120: (b) stands below (A)(3).
    source = (
        "(A) Households may apply for both programs. (1) Joint Form. The worker "
        "must use one form. (2) Interview. The worker must hold one interview. "
        "(3) Verification. (a) The worker must verify income. (b) A household may "
        "be denied both programs on the same day. (4) Timeliness. The worker must "
        "decide within 30 days. (B) Asset Standards. The worker must count assets. "
        "(C) Income Standards. The worker must count income."
    )
    labels = ["(A)", "(A)(1)", "(A)(2)", "(A)(3)", "(A)(4)", "(B)", "(C)"]
    assert _labels(source) == ["a", "a/1", "a/2", "a/3", "a/4", "b", "c"]
    assert _missing(source, *labels) == []


def test_top_row_goes_on_after_a_child_row():
    # 106 CMR 362.320: (E) follows (D)(2)(a) and (b).
    text = (
        "(A) Requirements apply to all. (B) Exemptions follow 106 CMR 362.310. "
        "(C) Good cause is found at 106 CMR 362.330. (D) Community service. "
        "(1) Clients may volunteer. (2) Requirements. (a) Each site has a sponsor. "
        "(b) Each client has a placement. (E) Ineligibility. A client is ineligible "
        "until the client: (1) works 80 hours; (2) serves at a site."
    )
    assert _labels(text) == ["a", "b", "c", "d", "d/1", "d/2", "e", "e/1", "e/2"]


def test_page_of_the_issue():
    # 106 CMR 362.340, one line as stored, cut to the sentences beside the marks.
    # (C)(6), (C)(7) and (I)(3) follow a semicolon and are still not found.
    text = (
        "(A) If a member quits, the household is disqualified. Good cause criteria "
        "are found in 106 CMR 362.340(C). (1) Applicant Households. The household "
        "shall be ineligible in accordance with 106 CMR 367.800: Disqualification "
        "Penalties. (2) Ongoing Households. Persons carry their sanction with them "
        "if they join a new household. (B) Definition of Unemployed. This differs "
        "from the 30-hour requirement as provided in 106 CMR 362.310(C)(8). "
        "(C) Voluntary Quit Good Cause Criteria. Good cause includes the following "
        "reasons: (1) Work demands that are unreasonable; (2) Acceptance of "
        "employment by the household member; (3) Acceptance of employment that "
        "requires the household to move; (4) Resignations recognized as retirement; "
        "(5) Employment becomes unsuitable in accordance with 106 CMR 362.330(A)(3) "
        "through (8); (6) Acceptance of an offer of more than 20 hours per week; "
        "and (7) The leaving of employment in seasonal work. (D) Changes in "
        "Employment. A quit is no such change. (E) Exemption. Persons exempt at "
        "106 CMR 362.310(C) are exempt. (F) Verification. The Department shall "
        "offer assistance. (1) Sources. Collateral contacts count. (2) Inability. "
        "The employer cannot be located. (G) Voluntary Quit at Application. The "
        "Department shall certify the household in accordance with 106 CMR "
        "364.110(A). (H) Voluntary Quit for Participating Household. The period "
        "shall comply with 106 CMR 367.800: Disqualification Penalties. (I) Ending "
        "a Disqualification. The member who caused it: (1) gets a new job; "
        "(2) leaves the household; or (3) becomes exempt."
    )
    assert _labels(text) == [
        *("a", "a/1", "a/2", "b", "c", "c/1", "c/2", "c/3", "c/4", "c/5"),
        *("d", "e", "f", "f/1", "f/2", "g", "h", "i", "i/1", "i/2"),
    ]


def test_roman_items_keep_their_row():
    text = (
        "(a) First. (1) One applies. (i) Item one follows the act. (ii) Item two is "
        "found under the act. (iii) Item three. (2) Two follows under the act. "
        "(3) Three. (b) Second."
    )
    assert _labels(text) == [
        *("a", "a/1", "a/1/i", "a/1/ii", "a/1/iii", "a/2", "a/3", "b")
    ]


def test_letter_i_after_h():
    text = "".join(f"({label}) Pay under the act. " for label in "abcdefghij")
    assert _labels(text) == list("abcdefghij")


@pytest.mark.parametrize("header", ["63-300 (Cont.)", "REGULATIONS (Continued)"])
def test_label_after_a_page_header(header):
    # MPP 63-300.5: the header stands between (a)(1) and (a)(2).
    text = (
        "(a) Verification supports a statement. (1) The county verifies income under "
        f"63-300.5(e). FOOD STAMP {header} (2) During the period, the county acts: "
        "(A) The county sends a request. (B) The household has ten days. (b) If it "
        "cannot be completed, the household receives a full month."
    )
    assert _labels(text) == ["a", "a/1", "a/2", "a/2/a", "a/2/b", "b"]


def test_no_earlier_paragraph_is_lost():
    # With (C) read, the (ii) after it would have no (i) and drop out.
    text = (
        "(a) General rule. (A) One rule applies. (B) Stop date. It is the earlier "
        "of— (i) one day, or (ii) the day under paragraph (3). (C) Effective date. "
        "The date is October 15. (ii) Exception. The date is June 1.\n(b) Last."
    )
    assert _labels(text) == ["a", "a/a", "a/b", "a/b/i", "a/b/ii", "b"]


def test_row_goes_on_after_a_semicolon():
    text = "(a) First. (1) One; (2) Two under the act. (3) Three. (b) Second."
    assert _labels(text) == ["a", "a/1", "a/2", "a/3", "b"]


@pytest.mark.parametrize(
    "text",
    [
        "(A) Apply under the act. (D) Other terms.",
        "Heading. (1) Apply under the act. (2) Other terms.",
        "(A) First. (D) Apply under the act. (E) Other terms.",
    ],
)
def test_unproven_marker_stays_filtered(text):
    # Later root checks can hide a spurious marker in a two-paragraph sample.
    accepted, *_ = completeness._filter_inline_outline_markers(
        text,
        tuple(completeness._PARENTHESIZED_OUTLINE_MARKER.finditer(text)),
        tuple(completeness._INLINE_PARENTHESIZED_OUTLINE_MARKER.finditer(text)),
    )
    assert all(match.start("marker") != text.rindex("(") for match in accepted)


def test_unproven_inline_root():
    assert _paths("Heading. (1) Apply under the act. (2) File.") == []


def test_gap_cannot_start_a_row():
    text = "(A) First. (D) Apply under the act. (E) Last."
    assert _paths(text) == [("a",)]


def test_child_and_parent_rows():
    text = (
        "(a)(1) Apply under the act. (2) Report hours under the act. (b) File notices."
    )
    assert _paths(text) == [("a",), ("a", "1"), ("a", "2"), ("b",)]


def test_previous_child_row_is_closed():
    text = "(a)(1) First. (b) Apply under the act. (2) Imported condition."
    assert _paths(text) == [("a",), ("a", "1"), ("b",)]


def test_flat_page():
    text = (
        "(A) Apply the rule under the act. (B) Count hours. (C) File reports. "
        "(D) Give notice in accordance with 7 CFR 273.7. (E) Send copies. "
        "(F) Record dates. (G) Pay according to the schedule. (H) Keep receipts."
    )
    assert _paths(text) == [(letter,) for letter in "abcdefgh"]


@pytest.mark.parametrize(
    "text",
    [
        "(A) One rule applies in accordance with 7 CFR 273.7. (D) Other terms.",
        "(A) See the act: (B) for details.",
        "(A) See paragraph. (B) for details.",
        "(a) See section 25. (b) of the reporting act for details.",
    ],
)
def test_reference_goes_on(text):
    assert _paths(text) == [("a",)]
