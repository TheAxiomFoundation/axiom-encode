"""US Code letter boundaries after nested Roman clauses."""

from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from axiom_encode.corpus_resolver import (
    CorpusSourceSliceError,
    _slice_parent_body,
    resolve_local_corpus_source,
)
from tests.test_corpus_resolver import _release, _scope, _write_rows, _write_selector

SECTION = "us/statute/7/9999"
ROMANS = "i ii iii iv v vi vii viii ix x xi xii".split()


def _statute(root: Path, body: str):
    version = "2026-01-01-statute-successor"
    _write_selector(root, [_scope(version)])
    _write_rows(root, version, [{"citation_path": SECTION, "body": body}])
    release = _release(root)

    def paragraph(path: str) -> str:
        return resolve_local_corpus_source(f"{SECTION}/{path}", release).body

    return paragraph


@pytest.mark.parametrize("target", ["b", "c"])
def test_statute_boundary_after_ii(tmp_path, target):
    spans = {
        "b": "(b) Previous.\n\n(1) Child.\n\n(A) Subparagraph.\n\n(i) First.\n\n(ii) Second.",
        "c": "(c) Target.\n\n(1) Target child.",
        "d": "(d) Following.",
    }
    paragraph = _statute(tmp_path, "\n\n".join(spans.values()))
    assert paragraph(target) == spans[target]


@pytest.mark.parametrize("previous, target", ["bc", "cd", "hi", "uv", "wx", "kl", "lm"])
def test_statute_roman_ambiguous_successor(tmp_path, previous, target):
    expected = f"({target}) Target paragraph.\n\n(1) Target child."
    body = (
        f"({previous}) Previous paragraph.\n\n(1) Nested paragraph.\n\n"
        "(A) Subparagraph.\n\n(i) First clause.\n\n(ii) Second clause.\n\n"
        f"{expected}\n\n({chr(ord(target) + 1)}) Following paragraph."
    )
    assert _statute(tmp_path, body)(target) == expected


@pytest.mark.parametrize(
    "prefix, previous, target, child, following",
    [
        ("", "c", "d", "1", "e"),
        ("(a) Subsection.\n\n(1) Paragraph.\n\n", "C", "D", "i", "E"),
    ],
    ids=["statute-to-d", "upper-D"],
)
def test_statute_successor_after_one_roman(
    tmp_path, prefix, previous, target, child, following
):
    path = "a/1/" if prefix else ""
    nested = (
        "(i) Clause.\n\n(I) Subclause."
        if prefix
        else "(1) Child.\n\n(A) A.\n\n(i) Clause."
    )
    before = f"({previous}) Previous.\n\n{nested}"
    expected = f"({target}) Target paragraph.\n\n({child}) Target child."
    paragraph = _statute(
        tmp_path, f"{prefix}{before}\n\n{expected}\n\n({following}) Following."
    )
    assert paragraph(path + target) == expected
    assert paragraph(path + previous) == before


@pytest.mark.parametrize(
    "previous, clauses, token, expected, following",
    [
        (
            "b",
            "(xcix) Ninety-nine.",
            "c",
            "(c) One hundred.",
            "(ci) One hundred one.\n\n(d) Next.",
        ),
        (
            "u",
            "(i) First.\n\n(ii) Second.",
            "v",
            "(v) Fifth.",
            "(vi) Sixth.\n\n(w) Next.",
        ),
        ("w", "(ix) Ninth.", "x", "(x) Tenth.", "(y) Next."),
        ("a", "(ii) Second.", "c", "(c) One hundred.", "(b) Next."),
    ],
    ids=["contiguous-c", "skipped-v", "contiguous-x", "non-successor-c"],
)
def test_statute_keeps_genuine_roman_list(
    tmp_path, previous, clauses, token, expected, following
):
    body = f"({previous}) Parent.\n\n(1) Child.\n\n(A) A.\n\n{clauses}\n\n{expected}\n\n{following}"
    paragraph = _statute(tmp_path, body)
    assert paragraph(f"{previous}/1/A/{token}") == expected
    assert expected in paragraph(previous)
    with pytest.raises(CorpusSourceSliceError, match="missing structural marker"):
        paragraph(token)


@pytest.mark.parametrize(
    "text",
    [
        "Fifth. (1) A reference, not a child.",
        "Roman (closed)",
        "See paragraph\n(1) for details.\n",
    ],
    ids=["inline-reference", "closed-parenthesis", "wrapped-number"],
)
def test_statute_keeps_v_with_later_vi(tmp_path, text):
    expected = (
        "(u) U.\n(1) N.\n(A) A.\n(i) First.\n(ii) Second.\n"
        f"(v) {text}\n(vi) Continuation."
    )
    paragraph = _statute(tmp_path, f"{expected}\n(w) W.")
    assert paragraph("u") == expected
    with pytest.raises(CorpusSourceSliceError):
        paragraph("v")


def test_statute_inline_child_needs_sibling_before_successor(tmp_path):
    body = (
        "(b) Deductions from income (1) Numeric child.\n\n(A) A.\n\n(ii) Roman.\n\n"
        "(c) New subsection.\n\n(2) Child of c."
    )
    paragraph = _statute(tmp_path, body)
    with pytest.raises(CorpusSourceSliceError):
        paragraph("b/1")


BEFORE_C = "(b) Previous.\n(1) Child.\n(A) Subparagraph.\n(ii) Roman.\n"


def test_statute_keeps_wrapped_reference_in_successor(tmp_path):
    expected = "(c) See paragraph\n(d) for details."
    paragraph = _statute(tmp_path, f"{BEFORE_C}{expected}\n\n(e) Following.")
    assert paragraph("c") == expected


@pytest.mark.parametrize(
    "target, tail",
    [
        ("c", "(c) Target (unclosed prose.\n(d) Following."),
        ("e", "(c) C.\n(1) N.\n(e) E (open\n(f) F."),
        ("c", "(c) Target (closed)\n(d) Plausible ending."),
        (
            "c",
            "(c) Target (closed)\n(d) Plausible ending.\n(e) Later accepted boundary.",
        ),
        ("c/1", "(c) Recovered.\n(1) Target child (unclosed prose.\n(d) Following."),
        ("c", "(c) Target.\n(i) First clause.\n(ii) Second clause.\n(d) Following."),
    ],
    ids=[
        "unclosed",
        "later-target",
        "vetoed-end",
        "vetoed-before-e",
        "descendant",
        "roman-child-read-as-i",
    ],
)
def test_statute_rejects_uncertain_end_after_successor(tmp_path, target, tail):
    paragraph = _statute(tmp_path, BEFORE_C + tail)
    with pytest.raises(CorpusSourceSliceError):
        paragraph(target)


@pytest.mark.parametrize(
    "later", ["", " (unclosed later prose"], ids=["balanced", "unclosed-later"]
)
def test_statute_recovers_bounded_successor(tmp_path, later):
    expected = "(c) Target (closed prose)."
    paragraph = _statute(tmp_path, f"{BEFORE_C}{expected}\n(d) Following{later}.")
    assert paragraph("c") == expected


ROMAN_LIST = (
    "(i) In general .— Except as provided in clause (ii), one acts. "
    "(ii) Exception .— Another acts."
)


_ROMAN_RECOVERIES = pytest.mark.parametrize(
    "target, prefix, expected, following",
    [
        (
            "h/1/C",
            "(h) Reports.\n\n(1) Requirements.\n\n",
            "(C) Filing dates.— (i) In general .— Except as provided in clause "
            "(ii) of this subparagraph, file in May. (ii) Exception .— File in June.",
            "(D) Records.\n\n(i) Other reports.",
        ),
        (
            "f",
            "(e) Earlier.\n\n",
            "(f) Reports (1) Rules. (A) Filing dates.— (i) In general .— "
            "Subject to clauses (ii) and (iii), file in May. "
            "(ii) Extension .— File in June. (iii) Waiver .— No filing is due.",
            "(g) Later.",
        ),
        (
            "a/1/H",
            "(a) Reports.\n\n(1) Requirements.\n\n",
            "(H) Dates.— (iv) Extensions.— (I) In general .— "
            "Subject to subclause (II) of this clause, file in June. "
            "(II) Exception .— File in July.",
            "(I) Records.",
        ),
        (
            "h/1/B",
            "(h) Reports.\n\n(1) A member who—\n\n(A) paid dues,\n\n",
            "(B) (i) submitted a form, and (ii) received a receipt,",
            "(C) may vote.\n\n(i) Other reports.",
        ),
        (
            "f",
            "(e) E.\n\n",
            "(f) F (1) (A) First rule. (B) Second rule. "
            f"(C) Frequency of reporting.— {ROMAN_LIST}",
            "(g) G.",
        ),
        (
            "h/1/B",
            "(h) H.\n\n(1) One who—\n\n(A) meets a test,\n\n",
            "(B) (i) meets a second test, and (ii) meets a third,",
            "(C) is paid.\n\n(i) I.",
        ),
        (
            "f",
            "(e) Earlier.\n\n",
            "(f) Reports (1) Rules. (A) Details.— (i) In general .— Submit— "
            "(I) a form listing— (aa) names, and (bb) dates; and (II) a fee. "
            "(ii) Exception .— A member may apply for a waiver.",
            "(g) Later.",
        ),
        (
            "d",
            "(c) Earlier.\n\n",
            "(d) Records.\n\n(3) Each member shall file—\n\n"
            "(i) A notice.\n\n(ii)(I) A receipt.\n\n(4) Timing.",
            "(e) Later.",
        ),
        (
            "b",
            "(a) Earlier.\n\n",
            "(b) Membership.\n\n(5) An applicant must—\n\n"
            "(A) (i) pay dues, and (ii) qualify; and (B) show that—\n    "
            "(i) a form was filed; and (ii) a receipt was issued.",
            "(c) Later.",
        ),
    ],
    ids=[
        "reference",
        "flattened",
        "upper-roman",
        "adjacent",
        "skipped-letters-nested",
        "adjacent-in-h",
        "nested-subclauses",
        "list-after-paragraph",
        "list-after-dash",
    ],
)


@_ROMAN_RECOVERIES
def test_statute_keeps_inline_roman_list(tmp_path, target, prefix, expected, following):
    paragraph = _statute(tmp_path, f"{prefix}{expected}\n\n{following}")
    assert paragraph(target) == expected


def _assert_roman_refusal(target, body):
    with pytest.raises(CorpusSourceSliceError, match="may start a Roman list"):
        _slice_parent_body(
            body, requested_path=f"{SECTION}/{target}", resolved_path=SECTION
        )


@_ROMAN_RECOVERIES
def test_statute_roman_recovery_needs_clear_markers(
    target, prefix, expected, following
):
    second = "(ii)" if "(ii)" in expected else "(II)"
    successor = following.split(" ", 1)[0]
    body = f"{prefix}{expected}\n\n{following}"
    # Exercise the same slicer as the public tests without rebuilding a
    # signed release for each individual mutation.
    for marker, start in (
        (second, len(prefix) + expected.rindex(second)),
        (successor, len(prefix) + len(expected) + 2),
    ):
        end = start + len(marker)
        if body.startswith("(I)", end):
            end += len("(I)")
        assert body[end] == " "
        for gap in ("", "\u200b ", "\t", "\u00a0"):
            _assert_roman_refusal(target, body[:end] + gap + body[end + 1 :])
    _assert_roman_refusal(
        target, f"{prefix}{expected}\n\n{successor} More.\n\n{following}"
    )
    open_intro = expected.rstrip(".,") + " supplies these documents"
    _assert_roman_refusal(target, f"{prefix}{open_intro}\n\n{following}")


@_ROMAN_RECOVERIES
@settings(deadline=None, database=None, derandomize=True)
@given(
    cue=st.sampled_from(
        "through to and or section subsection paragraph subparagraph clause title "
        "chapter of above below this that".split()
    )
)
def test_statute_roman_recovery_needs_clear_context(
    target, prefix, expected, following, cue
):
    second = "(ii)" if "(ii)" in expected else "(II)"
    left, _, right = expected.rpartition(second)
    successor, rest = following.split(" ", 1)
    join = next(s for s in (", and ", "; and ", ".\n\n", ". ") if left.endswith(s))
    first, tail = expected.split(" ", 1)
    if tail.startswith("(i) "):
        first += " (i)"
        tail = tail[4:]
    # Inserting a word into a heading can make the original walk succeed
    # without recovery. Pin those returns as well as the refusals.
    modified = f"{first} {cue} {tail}"
    body = f"{prefix}{modified}\n\n{following}"
    if (
        target in {"h/1/C", "a/1/H"}
        and cue
        in {
            "section",
            "subsection",
            "paragraph",
            "subparagraph",
            "clause",
            "title",
            "chapter",
        }
    ) or (target == "f" and cue in {"above", "below"}):
        assert (
            _slice_parent_body(
                body, requested_path=f"{SECTION}/{target}", resolved_path=SECTION
            )
            == modified
        )
    else:
        _assert_roman_refusal(target, body)
    for before, after in (
        (cue, cue),
        (f"{cue.upper()}\nall local forms", f"all local forms\n{cue.upper()}"),
    ):
        before_second = left.removesuffix(join) + f" {before}" + join
        if right.startswith("(I) "):
            _assert_roman_refusal(
                target, f"{prefix}{left}{second}(I) {after}{right[3:]}\n\n{following}"
            )
        for body in (
            f"{prefix.rstrip()} {before}.\n\n{expected}\n\n{following}",
            f"{prefix}{before_second}{second}{right}\n\n{following}",
            f"{prefix}{left}{second} {after}{right}\n\n{following}",
            f"{prefix}{expected.rstrip('.,')} {before}.\n\n{following}",
            f"{prefix}{expected}\n\n{successor} {after} {rest}",
        ):
            _assert_roman_refusal(target, body)


@pytest.mark.parametrize(
    "target, body",
    [
        ("f", f"(e) E.\n\n(f) Frequency of reporting.— {ROMAN_LIST}\n\n(g) G."),
        (
            "f",
            "(e) E.\n\n(f) F (1) (A) First rule. (B) Second rule. "
            "(C) Frequency of reporting.— (i) In general .— "
            "See clause (ii) for details.\n\n(g) G.",
        ),
        ("h", f"(g) G.\n\n(h) Frequency of reporting.— {ROMAN_LIST}\n\n(i) I."),
        (
            "h/1/B",
            "(h) H.\n\n(1) One who—\n\n(A) meets a test,\n\n"
            "(B) (i) meets a second test under clause (ii) of this section,\n\n"
            "(C) is paid.\n\n(i) I.",
        ),
    ],
    ids=["skipped-letters", "skipped-letters-nested", "mid-line-in-h", "adjacent-in-h"],
)
def test_statute_refuses_to_end_at_a_possible_roman_list(tmp_path, target, body):
    with pytest.raises(CorpusSourceSliceError, match="may start a Roman list"):
        _statute(tmp_path, body)(target)


@pytest.mark.parametrize(
    "target, body",
    [
        (
            "h/1/B",
            "(h) Reports.\n\n(1) Requirements.\n\n(B) Forms. (C) Dates.— "
            "(i) In general .— Subject to clause (ii) below, file in May. "
            "(ii) Exception .— File in June.\n\n(D) Records.",
        ),
        (
            "h/1/B",
            "(h) Reports.\n\n(1) Requirements.\n\n"
            "(B) (i) meets a test, and (ii) files a form. "
            "(C) Other requirements.\n\n(D) Records.",
        ),
        (
            "h/1/H",
            "(h) Reports.\n\n(1) Requirements.\n\n(H) (i) provides—\n\n"
            "(I) a form, and (II) a receipt. (ii) Files a report.\n\n(I) Records.",
        ),
        (
            "h/1/H",
            "(h) Reports.\n\n(1) Requirements.\n\n"
            "(H) (i) applies, and (ii) provides—\n\n"
            "(I) a form.\n\n(II) a receipt.\n\n(I) Records.",
        ),
        (
            "f",
            f"(f) Reports (1) Rules. (A) Filing dates.— {ROMAN_LIST}\n\n"
            "(iv) Fourth.\n\n(v) Fifth.\n\n(g) Records.",
        ),
    ],
    ids=["sibling-before", "sibling-after", "line-start-I", "second-clause", "later-v"],
)
def test_statute_refuses_uncertain_end_around_inline_list(tmp_path, target, body):
    paragraph = _statute(tmp_path, body)
    with pytest.raises(CorpusSourceSliceError):
        paragraph(target)


@settings(deadline=None, database=None, derandomize=True)
@example(separator="; and ")
@given(
    separator=st.builds(
        "{}{} ".format,
        st.sampled_from((",", ";", ":", "")),
        st.sampled_from((" and", " or", " AND", " OR")),
    )
)
def test_statute_refuses_inline_successor_after_list(tmp_path_factory, separator):
    body = (
        "(h) Reports.\n\n(1) An applicant must—\n\n(A) register;\n\n"
        f"(B) (i) file a form, and (ii) pay a fee{separator}(C) provide proof.\n\n"
        "(2) Records."
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path_factory.mktemp("inline"), body)("h/1/B")


@pytest.mark.parametrize("gap", ["\u200b ", ""], ids=["zero-width", "missing"])
@pytest.mark.parametrize("side", ["before", "after"])
def test_statute_refuses_hidden_sibling(tmp_path, gap, side):
    if side == "before":
        target = "h/1"
        body = (
            f"(h) Reports.\n\n(1) First rule. (2){gap}Other rules. "
            "(A) Dates.— (i) In general .— Except as provided in clause "
            "(ii) of this subparagraph, file in May. (ii) Exception .— File in June."
            "\n\n(i) Other reports."
        )
    else:
        target = "h/1/B"
        body = (
            "(h) Reports.\n\n(1) Requirements.\n\n"
            f"(B) (i) file a form, and (ii) pay a fee; and (C){gap}provide proof."
            "\n\n(2) Records."
        )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)(target)


def test_statute_keeps_existing_slice_without_roman_recovery(tmp_path):
    expected = f"(1) First rule. (2)\u200b Other rules. (A) Dates.— {ROMAN_LIST}"
    body = f"(h) Reports.\n\n{expected}\n\n(i) Other reports."
    assert _statute(tmp_path, body)("h/1") == expected


@pytest.mark.parametrize(
    "gap", ["\u200b", "\u2060", "\u00ad", "\u00a0", "\u202f", "\u034f"]
)
def test_statute_refuses_invisible_character_in_list(tmp_path, gap):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        f"(B) (i) file a{gap}form, and (ii) pay a fee.\n\n(C) Records."
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/B")


@settings(deadline=None, database=None, derandomize=True)
@example(intro=":", second=True)
@example(intro="--", second=True)
@example(intro=" the following", second=True)
@given(
    intro=st.sampled_from((":", "--", "—", "–", " the following", " THE FOLLOWING")),
    second=st.booleans(),
)
def test_statute_refuses_nested_I_after_list(tmp_path_factory, intro, second):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        f"(H) (i) qualifies, and (ii) provides{intro}\n\n(I) a form."
    )
    if second:
        body += "\n\n(II) a receipt."
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path_factory.mktemp("nested"), body + "\n\n(I) Records.")("h/1/H")


@pytest.mark.parametrize(
    "ending",
    [
        "files the following documents\n\n(I) a form.\n\n(I) Records.",
        "files the following documents\n\n(I) a form.\n\n(II)\u200b a receipt."
        "\n\n(I) Records.",
        "files all required papers\n\n(I) a form.",
        "files a form.\n\n(I) a receipt.\n\n(I) Records.",
        "files a form.\n\n(I) a receipt.\n\n(II)\u200b Records.",
    ],
)
def test_statute_refuses_ambiguous_nested_successor(tmp_path, ending):
    body = f"(h) Reports.\n\n(1) Requirements.\n\n(H) (i) qualifies, and (ii) {ending}"
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/H")


@pytest.mark.parametrize(
    "middle",
    [
        "\n\n(I) An applicant must furnish—\n\n(i) details.",
        " See subparagraph (I) for more filing details.",
        "\n\n(I) “Items needed for adult members.\n\n  (2) A receipt.”",
    ],
)
def test_statute_refuses_hidden_duplicate_successor(tmp_path, middle):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        f"(H) (i) files a form, and (ii) pays a fee.{middle}\n\n(I) Records."
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/H")


def test_statute_refuses_roman_pair_without_introducer(tmp_path):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        "(H) (i) qualifies, and (ii) provides\n\n"
        "(I) a form.\n\n(II) a receipt.\n\n(I) Records."
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/H")


@settings(deadline=None, database=None, derandomize=True)
@example(label="subparagraph", wrap="\n")
@given(
    label=st.sampled_from(("paragraph", "subparagraph", "clause", "SUBCLAUSES")),
    wrap=st.sampled_from(("\n", "\n    ", "\n\n")),
)
def test_statute_refuses_wrapped_reference_after_list(tmp_path_factory, label, wrap):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        f"(B) (i) qualifies, and (ii) complies with {label}{wrap}"
        "(C) of this paragraph.\n\n(C) Other rules."
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path_factory.mktemp("wrapped"), body)("h/1/B")


@pytest.mark.parametrize(
    "reference",
    [
        "subparagraphs (A) through\n(C) of this paragraph.\n\n(C) Other rules.",
        "subparagraphs (A) to\n(C) of this paragraph.\n\n(C) Other rules.",
        "section 123\n(i) of this title.\n\n(C) Other rules.",
        "SECTION 123\nrequires filing.\n(C) Other rules.",
        "a local rule.\n(C) Records kept here\nBELOW.",
    ],
)
def test_statute_refuses_wrapped_boundary_context(tmp_path, reference):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        f"(B) (i) qualifies, and (ii) complies with {reference}"
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/B")


@settings(deadline=None, database=None, derandomize=True)
@example(target="h/1", separator=". ")
@example(target="h", separator=". ")
@given(
    target=st.sampled_from(("h", "h/1")),
    separator=st.sampled_from((". ", "; ", "; and ", ", or ")),
)
def test_statute_refuses_list_beyond_skipped_sibling(
    tmp_path_factory, target, separator
):
    if target == "h/1":
        prefix = f"(h) Reports.\n\n(1) First rule{separator}(2) Other rules. "
    else:
        prefix = f"(h) First rule{separator}(i) Other reports. (1) Other rules. "
    body = (
        prefix + "(A) Dates.— (i) In general .— Except as provided in clause "
        "(ii) of this subparagraph, file in May. (ii) Exception .— File in June."
    )
    if target == "h/1":
        body += "\n\n(i) Other reports."
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path_factory.mktemp("skipped"), body)(target)


@settings(deadline=None, database=None, derandomize=True)
@example(references="(i), (iii),\nand")
@example(references="(i), (iii); and")
@example(references="(iii) of this section,\nand")
@given(
    references=st.builds(
        "(i), {}{}{}".format,
        st.sampled_from(("(iii)", "(iv), " * 12 + "(v)")),
        st.sampled_from((", ", ",\n", "; ", ";\n")),
        st.sampled_from(("and", "or")),
    )
)
def test_statute_refuses_reference_list_as_second_item(tmp_path_factory, references):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        f"(B) (i) meets the requirements in clauses {references} "
        "(ii) of subparagraph (A).\n\n(C) Other rules."
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path_factory.mktemp("references"), body)("h/1/B")


@pytest.mark.parametrize(
    "items",
    [
        "meets the requirements of (iii) above, and (ii) of subparagraph (A).",
        "meets the requirements of (iii) above. (ii) of that subparagraph does not apply.",
        "meets (iii) under SECTION 123\nfor details. (ii) A member files a form.",
        "meets (iii) here. (ii) A member applies\nBELOW for a new form.",
    ],
)
def test_statute_refuses_citation_as_only_second_item(tmp_path, items):
    body = f"(h) Reports.\n\n(1) Requirements.\n\n(B) (i) {items}\n\n(C) Records."
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/B")


@pytest.mark.parametrize(
    "ending",
    [
        ". (C) Other rules.",
        " (unclosed prose.\n(C) Other rules.",
        " (closed)\n(C) Other rules.",
    ],
    ids=["inline-at-eof", "unclosed-prose", "vetoed-line-start"],
)
def test_statute_refuses_uncertain_list_ending(tmp_path, ending):
    body = (
        "(h) Reports.\n\n(1) Requirements.\n\n"
        f"(B) (i) qualifies, and (ii) files a form{ending}"
    )
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/B")


@pytest.mark.parametrize(
    "text",
    [
        "qualifies, and (ii) complies with subparagraphs (A), (B), and\n"
        "(C) of this paragraph.\n\n(C) Other rules.",
        "meets the requirements in (i), (iii),\nand (ii) of subparagraph (A)."
        "\n\n(C) Other rules.",
        "Subject to clause (ii) of this subparagraph, file in May.\n\n(ii) File—"
        "\n\n(I) a form; and (II) a receipt; and (C) provide proof.\n\n(2) Records.",
        "qualifies, and (ii) files a form. See paragraph (1) for details."
        "\n(C) Other rules.\n\n(2) Records.",
    ],
    ids=["wrapped-labels", "bare-references", "roman-or-letter", "earlier-cue"],
)
def test_statute_refuses_competing_list_readings(tmp_path, text):
    body = f"(h) Reports.\n\n(1) Requirements.\n\n(B) (i) {text}"
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/B")


def test_statute_keeps_explicit_inline_citations_around_list(tmp_path):
    expected = (
        "(B) Dates.— (i) In general .— Except as provided in clause (ii) "
        "of section 1234a(i)(2) of this title, file in May. "
        "(ii) Exception .— The form under clause (i) may be filed in June."
    )
    paragraph = _statute(
        tmp_path, f"(h) Reports.\n\n(1) Requirements.\n\n{expected}\n\n(C) Fees."
    )
    assert paragraph("h/1/B") == expected


def test_statute_still_ends_h_at_line_start_i(tmp_path):
    expected = "(h) H.\n\n(1) One.\n\n(2) Two."
    paragraph = _statute(tmp_path, f"{expected}\n\n(i) I.\n\n(1) One.\n\n(j) J.")
    assert paragraph("h") == expected
    assert paragraph("i") == "(i) I.\n\n(1) One."


def test_statute_accepts_unambiguous_skip_after_successor(tmp_path):
    paragraph = _statute(tmp_path, f"{BEFORE_C}(c) Target.\n(e) Paragraph d is gone.")
    assert paragraph("c") == "(c) Target."


@st.composite
def _statute_outlines(draw):
    letters = draw(st.sampled_from(("abcd", "klmn", "uvw", "wxy", "ghij")))
    letters = letters[: draw(st.integers(1, len(letters)))]
    levels = ("12", "ABC", ROMANS[:4], ("I", "II"))
    spans = {}

    def render(path):
        parts = [f"({path[-1]}) Paragraph {'/'.join(path)}."]
        if len(path) <= len(levels):
            children = levels[len(path) - 1]
            count = draw(st.integers(0, len(children)))
            # Exclude ambiguous lone (i) under (h) and contiguous (iv)/(v).
            if path[0] == "h" and children == ROMANS[:4] and count:
                count = max(count, 2)
            if path[0] == "h" and path[-1] == "i":
                count = 0
            if path[0] == "u" and "v" in letters and children == ROMANS[:4]:
                count = min(count, 3)
            parts.extend(render((*path, child)) for child in children[:count])
        spans["/".join(path)] = "\n\n".join(parts)
        return spans["/".join(path)]

    return "\n\n".join(render((letter,)) for letter in letters), spans


@settings(max_examples=50, deadline=None, database=None, derandomize=True)
@example(
    outline=(
        "(k) K.\n\n(1) N.\n\n(A) A.\n\n(i) I.\n\n(l) L.",
        {"k/1/A": "(A) A.\n\n(i) I."},
    )
)
@given(outline=_statute_outlines())
def test_statute_generated_slices_match_rendered_spans(tmp_path_factory, outline):
    body, spans = outline
    paragraph = _statute(tmp_path_factory.mktemp("outline"), body)
    for path, span in spans.items():
        try:
            actual = paragraph(path)
        except CorpusSourceSliceError:
            continue
        assert actual == span, path


@settings(max_examples=50, deadline=None, database=None, derandomize=True)
@example(target="c", numbers=1, romans=2, separator="\n")
@given(
    target=st.sampled_from(tuple("cdlmvx")),
    numbers=st.integers(1, 3),
    romans=st.integers(1, 3),
    separator=st.sampled_from(("\n", "\n\n", "\n \n")),
)
def test_statute_successors_partition_section(
    tmp_path_factory, target, numbers, romans, separator
):
    spans = {}
    for letter in (chr(ord(target) - 1), target, chr(ord(target) + 1)):
        parts = [f"({letter}) Paragraph {letter}."]
        for number in range(1, numbers + 1):
            parts.extend([f"({number}) Child.", "(A) Subparagraph."])
            parts.extend(f"({token}) Clause." for token in ROMANS[:romans])
        spans[letter] = separator.join(parts)
    paragraph = _statute(
        tmp_path_factory.mktemp("partition"), separator.join(spans.values())
    )
    for letter, span in spans.items():
        assert paragraph(letter) == span


@pytest.mark.parametrize("length", range(1, 13))
def test_statute_contiguous_roman_list_stays_nested(tmp_path, length):
    for letter in "bkuw":
        clauses = [f"({token}) Clause {token}." for token in ROMANS[:length]]
        expected = "\n\n".join(
            [f"({letter}) Parent.", "(1) Child.", "(A) A.", *clauses]
        )
        following = "e" if letter == "b" else "y"
        paragraph = _statute(
            tmp_path / letter, f"{expected}\n\n({following}) Following."
        )
        assert paragraph(letter) == expected
        for token, clause in zip(ROMANS[:length], clauses, strict=True):
            assert paragraph(f"{letter}/1/A/{token}") == clause
