"""A cut out of a CFR paragraph row ends at the block that starts the next one.

The rows are public regulation text, shortened. Each expected span is the
paragraph as the eCFR publishes it.
"""

import time

import pytest

from axiom_encode import corpus_resolver
from axiom_encode.cfr_block_outline import CfrNoBlockReading, cfr_block_outline
from axiom_encode.corpus_resolver import CorpusSourceSliceError, _slice_parent_body


def _cut(row: str, body: str, path: str) -> str:
    return _slice_parent_body(
        body,
        requested_path=f"us/regulation/{path}",
        resolved_path=f"us/regulation/{row}",
    )


D = (
    "(D) Emergency or special payments (as defined in paragraph (c)(1)(i)(F) of "
    "this section; or"
)
E = (
    "(E) Assistance provided under a program in a State in which no GA payments may "
    "be made directly to the household in the form of cash."
)
GA_PAYMENTS = (
    "(ii) General assistance (GA) vendor payments. A housing vendor payment is "
    "counted as income unless the payment is for:\n\n(A) Energy or utility-cost "
    "assistance;\n\n(B) Housing assistance from a State or local housing "
    f"authority;\n\n(C) Emergency assistance for migrants;\n\n{D}\n\n{E}"
)
WORK_PROGRAM = "(3) Work Program means:\n\n(v) A workforce partnership under § 273.7(n)"
FEES = (
    "(4) Fees. A State shall not require the payment of a fee for services provided "
    "under the Social Security Act (42 U.S.C. 651, et seq.)"
)
CHANGES = (
    "(vi) State agency action on changes. The State agency must act in accordance "
    "with one of the following two methods:\n\n"
    "(A) The State agency must act on any change; or\n\n"
    "(B) The State agency must act if:\n\n"
    "(1) The household has voluntarily requested that its case be closed."
)
EXPERIENCE = (
    "(iv) A work experience program designed to improve employability.\n\n"
    "(A) It may be in the private sector.\n\n"
    "(B) A work experience program must:\n\n"
    "(1) Not provide any work that has the effect of replacing an individual; and\n\n"
    "(2) Provide the same benefits."
)
TOO_LONG = [
    ("7/273/9/c/1/ii", GA_PAYMENTS, "7/273/9/c/1/ii/D", D),
    (
        "7/273/9/c/1",
        "(1) Any gain or benefit which is not in the form of money.\n\n"
        "(i) Public assistance (PA) vendor payments. They are excluded.\n\n"
        f"{GA_PAYMENTS}\n\n"
        "(iii) Department of Housing and Urban Development (HUD) vendor payments.",
        "7/273/9/c/1/ii",
        GA_PAYMENTS,
    ),
    (
        "7/273/24/a",
        "(a) Definitions. The terms below have the following meanings:\n\n"
        "(1) Fulfilling the work requirement means:\n\n(i) Working 20 hours.\n\n"
        "(2) Good cause means a reason beyond the individual's control.\n\n"
        "(3) Work Program means:\n\n(i) A program under WIOA;\n\n"
        "(ii) A program under the Trade Act;\n\n(iii) A State program;\n\n"
        "(iv) A program for veterans; or\n\n"
        "(v) A workforce partnership under § 273.7(n)\n\n"
        "(4) Workfare program means:\n\n(i) A program under § 273.7(m).",
        "7/273/24/a/3/v",
        "(v) A workforce partnership under § 273.7(n)",
    ),
    (
        "7/273/11/p",
        "(p) Non-custodial parent's cooperation. It applies as follows.\n\n"
        "(1) Option.\n\n(2) Determining cooperation.\n\n(3) Notice.\n\n"
        f"{FEES[:-1]}\n\n"
        "(5) Privacy. The State agency shall provide safeguards.",
        "7/273/11/p/4",
        FEES[:-1],
    ),
    (
        "7/273/12/a/5",
        "(5) The State agency may establish a simplified reporting system.\n\n"
        "(i) Included households.\n\n(ii) Notification.\n\n(iii) Periodic report.\n\n"
        f"(iv) Processing.\n\n(v) Reporting.\n\n{CHANGES}\n\n"
        "(vii) State plan requirement. A State agency must state it.",
        "7/273/12/a/5/vi",
        CHANGES,
    ),
    (
        "7/273/7/e/2",
        "(2) Components. A program must include one of the following:\n\n"
        "(i) A job search program.\n\n(ii) A job search training program.\n\n"
        f"(iii) A workfare program.\n\n{EXPERIENCE}\n\n"
        "(v) A project, program or experiment.",
        "7/273/7/e/2/iv",
        EXPERIENCE,
    ),
]
IDS = ["9c1iiD", "9c1ii", "24a3v", "11p4", "12a5vi", "7e2iv"]


@pytest.mark.parametrize("row, body, path, expected", TOO_LONG, ids=IDS)
def test_cut_ends_at_the_next_paragraph(row, body, path, expected):
    assert _cut(row, body, path) == expected


@pytest.mark.parametrize("row, body, path, expected", TOO_LONG, ids=IDS)
def test_the_walk_alone_returns_the_next_paragraph(
    monkeypatch, row, body, path, expected
):
    """Known-bad proof: without the block reading the cut holds other text."""

    monkeypatch.setattr(
        corpus_resolver,
        "bound_paragraph_row_slice",
        lambda text, row, fragments, span: text[slice(*span)].strip(),
    )
    cut = _cut(row, body, path)
    assert cut.startswith(expected)
    assert len(cut) > len(expected)


def test_a_parenthesis_that_closes_never_hid_the_next_paragraph():
    body = GA_PAYMENTS.replace("(c)(1)(i)(F) of", "(c)(1)(i)(F)) of")

    assert _cut("7/273/9/c/1/ii", body, "7/273/9/c/1/ii/E") == E


@pytest.mark.parametrize(
    "row, body, path, reason",
    [
        (
            "7/999/1/a",
            "(a) Rules.\n\n(1) Pay the amount (see paragraph\n\n(2) of this section.\n\n"
            "(2) Report.",
            "7/999/1/a/1",
            "block readings place it|may be quoted, cross-reference",
        ),
        (
            "7/273/2/h",
            "(h) Delays in processing. (1) Determining cause. The State agency shall "
            "use the following criteria:\n\n(i) A delay is the fault of the household "
            "if it failed to complete the form.\n\n(ii) A delay is the fault of the "
            "State agency if it failed to act.\n\n(2) Delays caused by the household.",
            "7/273/2/h/3",
            "missing structural marker path|Could not isolate",
        ),
        (
            "7/999/1/a/1",
            "(1) Rule.\n\n(ii) Second.\n\n(iv) Fourth.\n\n(C) Third.",
            "7/999/1/a/1/ii",
            "no complete block reading",
        ),
        (
            "7/999/1/c",
            "(c) Rule. The amount is set in paragraph\n\n(1) of this section applies "
            "to all.",
            "7/999/1/c/1",
            "may be quoted, cross-reference",
        ),
        (
            "7/999/1/h",
            "(h) Rule.\n\n(1) Income counts.\n\n(2)-(4) [Reserved]",
            "7/999/1/h/1",
            r"opens with \(2\), which may end it",
        ),
        (
            "7/999/1/b",
            "(b) Rule.\n\n(1) One.\n\n(2)Two.",
            "7/999/1/b/1",
            r"opens with \(2\), which may end it",
        ),
    ],
    ids=[
        "wrapped-reference",
        "absent-target",
        "no-reading",
        "reference-read-as-the-target",
        "reserved-range",
        "no-space-after-the-label",
    ],
)
def test_an_unproven_end_is_refused(row, body, path, reason):
    with pytest.raises(CorpusSourceSliceError, match=reason):
        _cut(row, body, path)


def test_a_proven_span_longer_than_the_walk_is_refused(monkeypatch):
    body = "(a) Rules.\n\n(1) First.\n\n(i) Item.\n\n(2) Second."
    span = (body.index("(1)"), body.index("(i)"))
    monkeypatch.setattr(
        corpus_resolver, "_us_legal_hierarchy_span", lambda *_, **__: span
    )

    with pytest.raises(CorpusSourceSliceError, match="another span"):
        _cut("7/999/1/a", body, "7/999/1/a/1")


@pytest.mark.parametrize(
    "row, body, path, expected",
    [
        (
            "7/999/1/h",
            "(h) Rule.\n\n(1) One.\n\n(i) Deep.\n\n(ii) Deeper.\n\n(2) Two.",
            "7/999/1/h/1",
            "(1) One.\n\n(i) Deep.\n\n(ii) Deeper.",
        ),
        ("7/999/1/i", "(i) Rule.\n\n(1) One.\n\n(2) Two.", "7/999/1/i/1", "(1) One."),
        ("7/999/1/a", "(1) One.\n\n(2) Two.", "7/999/1/a/1", "(1) One."),
        (
            "7/999/1/a/1/i",
            "(a)(1)(i)(A) Deep.\n\n(B) Next.",
            "7/999/1/a/1/i/A",
            "(A) Deep.",
        ),
        (
            "7/999/1/a/2",
            "(2) Two.\n\n(i) Item as in paragraph (a)(3) of this section.\n\n(ii) Last.",
            "7/999/1/a/2/ii",
            "(ii) Last.",
        ),
    ],
    ids=["children", "letter-i", "own-label-left-out", "full-chain", "last-child"],
)
def test_a_cut_that_was_right_is_unchanged(row, body, path, expected):
    assert _cut(row, body, path) == expected


def test_the_first_block_must_open_the_row():
    with pytest.raises(CfrNoBlockReading, match="no complete block reading"):
        cfr_block_outline("(5) Five.\n\n(C) Third.", ("a", "5"))


def test_a_repeated_path_is_refused_without_a_walk_per_repeat():
    body = "(1) R.\n\n(i) a\n\n" + "(A) t\n\n(1) u\n\n(i) v\n\n" * 150 + "(ii) z."

    started = time.process_time()
    with pytest.raises(CorpusSourceSliceError):
        _cut("7/999/1/c/1", body, "7/999/1/c/1/i")
    # One walk per repeat took over a minute; one walk takes about a second.
    assert time.process_time() - started < 20
