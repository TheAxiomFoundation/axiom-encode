"""Statute outlines whose upper-case roman items have only one reading (#2874).

All statute text here is made up, except the signed 42 U.S.C. 1396a(xx) body and
the 19 U.S.C. 1401a(h)(4) row, which tests/test_parenthesized_outline_us_code_levels.py
already holds.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode import cli
from axiom_encode.harness import coverage_index, source_completeness
from axiom_encode.harness import strict_statute_outline as strict_reader
from axiom_encode.harness.source_completeness import recognize_source_structure
from axiom_encode.harness.strict_statute_outline import strict_statute_outline

from . import test_parenthesized_outline_us_code_levels as us_code_levels

USC = "us/statute/26/36B/g"
COLORADO = "us-co/statute/39/39-22-104"

ISSUE_USC = "(1) One.\n(A) Up a.\n(i) clause one.\n(I) sub one.\n(II) sub two.\n(ii) clause two."
ISSUE_USC_PATHS = ["1", "1/a", "1/a/i", "1/a/i/i", "1/a/i/ii", "1/a/ii"]


@contextlib.contextmanager
def _listing(text: str, citation: str):
    """List ``text`` for the strict reader. Production lists no record yet."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            source_completeness,
            "_STRICT_STATUTE_OUTLINE_RECORDS",
            (us_code_levels._record(text, citation),),
        )
        yield


def _paths(text: str, citation: str = USC) -> list[str]:
    with _listing(text, citation):
        return _general_paths(text, citation)


def _general_paths(text: str, citation: str) -> list[str]:
    """The paths of a text that is not listed, as in production."""
    return [
        "/".join(branch.path)
        for branch in recognize_source_structure(text, corpus_citation_path=citation)
    ]


def _strict_paths(text: str, citation: str = USC) -> list[str]:
    return ["/".join(label.path) for label in strict_statute_outline(text, citation)]


def test_us_code_subclauses_nest_under_their_clause():
    assert _paths(ISSUE_USC) == ISSUE_USC_PATHS


def test_a_leading_subsection_line_keeps_every_level():
    assert _paths("(a) Lead.\n" + ISSUE_USC) == [
        "a",
        *(f"a/{path}" for path in ISSUE_USC_PATHS),
    ]


def test_colorado_roman_items_after_letters_stay_beside_the_first_ones():
    text = (
        "(1) One.\n(a) Let a.\n(I) First.\n(II) Second.\n(A) Up a.\n(B) Up b.\n"
        "(III) Third.\n(IV) Fourth.\n(b) Let b.\n(2) Two."
    )
    assert _paths(text, COLORADO) == [
        "1",
        "1/a",
        "1/a/i",
        "1/a/ii",
        "1/a/ii/a",
        "1/a/ii/b",
        "1/a/iii",
        "1/a/iv",
        "1/b",
        "2",
    ]


def test_branch_spans_hold_their_children():
    with _listing(ISSUE_USC, USC):
        branches = {
            "/".join(branch.path): branch
            for branch in recognize_source_structure(
                ISSUE_USC, corpus_citation_path=USC
            )
        }
    assert branches["1/a/i"].text.endswith("(II) sub two.")
    assert branches["1/a/i/ii"].text == "(II) sub two."
    assert branches["1/a/ii"].text == "(ii) clause two."


def test_the_signed_1396a_xx_body_reads_as_its_official_paths():
    assert (
        _strict_paths(us_code_levels._signed_body(), "us/statute/42/1396a/xx")
        == us_code_levels._olrc_paths()
    )


@pytest.mark.parametrize(
    "name",
    [
        "round 4 bare-letter list under (aa)",
        "round 4 wrapped citation after a colon",
        "19 USC 1401a(h)(4)",
        "12 USC 1463(e)(3)(B)",
        "(aa) after (z)",
        "Colorado (ee)(I)",
    ],
)
def test_the_regression_inputs_of_2366_keep_their_reading(name):
    text, citation = us_code_levels._READ_DIFFERENTLY_IF_LISTED[name]
    assert _strict_paths(text, citation) == []
    assert _paths(text, citation) == _general_paths(text, citation)


@pytest.mark.parametrize(
    "name",
    [
        "attached chains",
        "items after subclause (II), then clause (ii)",
        "item (ii) after (hh), then clause (ii)",
    ],
)
def test_the_other_inputs_of_2366_read_as_if_listed(name):
    text, citation = us_code_levels._READ_DIFFERENTLY_IF_LISTED[name]
    assert _paths(text, citation) != _general_paths(text, citation)
    with us_code_levels._listing(us_code_levels._record(text, citation)):
        listed = us_code_levels._reading(text, citation)
    with _listing(text, citation):
        assert us_code_levels._reading(text, citation) == listed


@pytest.mark.parametrize("name", sorted(us_code_levels._READ_THE_SAME_IF_LISTED))
def test_the_ambiguous_inputs_of_2366_keep_their_reading(name):
    text, citation = us_code_levels._READ_THE_SAME_IF_LISTED[name]
    assert _strict_paths(text, citation) == []


def _clause(*lines: str) -> str:
    # A lone (i) is refused for itself, so each case gets a clause (ii).
    if not any(line.startswith("(ii)") for line in lines):
        lines = (*lines, "(ii) clause two.")
    return "(1) One.\n(A) Up a.\n" + "\n".join(lines) + "\n(B) Up b.\n(2) Two."


SUBCLAUSES = ("(I) sub one;", "(II) sub two.")

REFUSED = {
    "unlabelled line before the list": _clause(
        "(i) clause one.", "(ii) clause two.", "Such term excludes—", *SUBCLAUSES
    ),
    "clause (ii) inside a line": _clause(
        "(i) one;", "(ii) two; and (iii) three that includes—", *SUBCLAUSES
    ),
    "subclause (III) after a number": _clause(
        "(i) clause one—", "(I) sub one;", "(II) at most 30 (III) sub three."
    ),
    "bare letter list": _clause("(i) clause one—", *SUBCLAUSES, "a) other list."),
    "decimal label": _clause("(i) clause one—", *SUBCLAUSES, "(1.5) inserted."),
    "marker glued to a word": _clause(
        "(i) clause one—", *SUBCLAUSES, "(ii) two.", "(iii)clause three."
    ),
    "wrapped reference": _clause(
        "(i) clause one applies under subclause", "(I) sub one;", "(II) sub two."
    ),
    "reference after a colon": _clause(
        "(i) see the following:", "(I) of section 5.", "(II) of section 6."
    ),
    "double quotes": _clause(
        "(i) the notice states “the “terms” are:",
        "(I) sub one;",
        "(II) sub two” in print.",
    ),
    "straight quotes": _clause('(i) the notice states "the terms are:', *SUBCLAUSES),
    "skipped level": "(1) One.\n(A) Up a—\n(I) sub one;\n(II) sub two.\n(2) Two.",
    "skipped label": _clause("(i) clause one—", *SUBCLAUSES, "(IV) sub four."),
    "list that starts late": _clause("(i) clause one—", "(II) two;", "(III) three."),
    "inline items that skip a level": ISSUE_USC
    + "\n(2) Exceptions.—(I) Not x. (II) Not y.\n(3) End.",
    "two provisions with one label": "(a) Rule.\n(1) One.\n(A) Up.\n(i) c—\n"
    "(I) sub one; or\n(II) sub two.\n(ii) d.\n"
    + "".join(f"({letter}) Rule.\n" for letter in "bcdefgh")
    + "(1) One.\n(2) Two shall—\n(A) x; and\n(B) y.\n"
    "(i) Reports.\n(i) Study.\n(j) End.",
    "doubled letters after (z)": "".join(
        f"({letter}) Rule.\n" for letter in "abcdefghijklmnopqrstuvwxyz"
    )
    + "(1) One.\n(A) Up a.\n(i) one.\n(ii) two—\n(I) x; or\n(II) y.\n"
    "(aa) Guam.\n(bb) Year.",
    "wrapped reference after a comma": _clause(
        "(i) clause one—", "(I) one;", "(II) meets clause (i)(I), or", "(III) if so."
    ),
    "wrapped section number": _clause(
        "(i) clause one—", "(I) one;", "(II) meets 42 U.S.C. 1396a, or", "(III) if so."
    ),
    "repealed range": _clause("(i) one—", "(I) one.", "(II) to (IV) Repealed."),
    "spaced label": _clause(
        "(i) clause one—", *SUBCLAUSES, "(ii) two.", "( iii ) three."
    ),
    "stop far before an inline item": ISSUE_USC
    + "\n(2) Exceptions.—"
    + " " * 40
    + "(B) Exempt.",
    "inline item after a closing quote": ISSUE_USC
    + "\n(2) The term is “fee.” (B) Exempt.",
    "inline item after a blank": ISSUE_USC + "\n(2)\u00a0(B) Exempt.",
    "interrupted reference": _clause(
        "(i) clause one—",
        "(I) one;",
        "(II) For a widow, see subclause (I) or, in the alternative,",
        "(III) if elected.",
    ),
    "interrupted reference over two lines": _clause(
        "(i) clause one—",
        "(I) one;",
        "(II) For a widow, see subclause (I) or,",
        "in the alternative,",
        "(III) if elected.",
    ),
    "reference that ends in above": _clause(
        "(i) clause one—", "(I) one;", "(II) two;", "(III) above."
    ),
    "abbreviation before a number": _clause(
        "(i) clause one—",
        "(I) one;",
        "(II) For a widow, subclause No.",
        "(III) applies instead.",
    ),
    "hyphen at the end of a line": _clause(
        "(i) clause one—", "(I) one;", "(II) two or sub-", "(III) three."
    ),
    "root that starts late": "(b) Two.\n(1) One.\n(A) Up a.\n(i) one—\n(I) x;\n"
    "(II) y.\n(ii) two.",
    "lone subclause": _clause("(i) one—", "(I) x.", "(ii) two—", "(I) x;", "(II) y."),
    "lone item": _clause("(i) one—", "(I) x—", "(aa) z;", "(II) y."),
    "lone subitem": _clause(
        "(i) one—", "(I) x—", "(aa) z—", "(AA) q;", "(bb) w;", "(II) y."
    ),
    "bare carriage returns": ISSUE_USC.replace("\n", "\r"),
    "line separators": ISSUE_USC.replace("\n", "\u2028"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_text_with_a_doubtful_marker_is_not_read(name):
    text = REFUSED[name]
    assert _strict_paths(text) == []
    assert _paths(text) == _general_paths(text, USC)


def test_two_possible_readings_are_not_read():
    # The last (I) could be the letter after (H) or a subclause of (H)(ii).
    letters = "".join(f"({letter}) Duty.\n" for letter in "ABCDEFG")
    text = (
        "(1) One.\n(A) Up a.\n(i) x.\n(I) s.\n(II) t.\n(ii) y.\n(2) Two.\n"
        + letters
        + "(H) Duty.\n(i) Clause.\n(ii) Clause.\n(I) Which?"
    )
    assert _strict_paths(text) == []
    assert _strict_paths(text.replace("(I) Which?", "(I) Sub.\n(II) Sub.")) != []


@pytest.mark.parametrize(
    "citation",
    ["", "us/regulation/42/435/558", "us-wy/statute/39/39-15-101", "nz/statute/x"],
)
def test_other_citation_paths_are_not_read(citation):
    assert _strict_paths(ISSUE_USC, citation) == []


def test_a_body_that_starts_below_a_paragraph_is_not_read():
    text = "(A) Up a.\n(i) one—\n(I) x;\n(II) y.\n(ii) two.\n(B) Up b."
    assert _strict_paths(text) == []


def test_a_lone_clause_is_not_read():
    text = "(1) One.\n(A) Up a.\n(i) one—\n(I) x;\n(II) y.\n(B) Up b.\n(2) Two."
    assert _strict_paths(text) == []


def test_an_outline_without_subclauses_is_not_read():
    text = _clause("(i) as in section 36(b)(1)(A)(i)(II).")
    assert _strict_paths(text) == []


def test_a_reference_inside_a_line_does_not_stop_the_reading():
    text = _clause(
        "(i) as section 36(b)(1)(A)(i)(I) and clause (ii) require—", *SUBCLAUSES
    )
    assert "1/a/i/ii" in _strict_paths(text)


USC_LEVELS = (
    "abc",
    "123",
    "ABC",
    ("i", "ii", "iii"),
    ("I", "II", "III"),
    ("aa", "bb", "cc"),
    ("AA", "BB", "CC"),
)


@st.composite
def _outlines(draw):
    first = draw(st.sampled_from((0, 1)))
    lines: list[str] = []
    paths: list[str] = []

    def render(level: int, parent: tuple[str, ...]) -> None:
        for index in range(draw(st.integers(2, 3))):
            label = USC_LEVELS[level][index]
            path = (*parent, label.lower())
            paths.append("/".join(path))
            lines.append(f"({label}) Duty.")
            if level + 1 < len(USC_LEVELS) and len(lines) < 60 and draw(st.booleans()):
                render(level + 1, path)

    render(first, ())
    return "\n".join(lines), paths


@settings(max_examples=300, deadline=None, derandomize=True)
@given(_outlines())
def test_generated_outlines_read_back_or_are_not_read(outline):
    text, paths = outline
    read = _strict_paths(text)
    assert read in ([], paths)
    if "(II)" in text:
        assert read == paths


# --- the list of records ----------------------------------------------------


def test_no_record_is_listed_so_every_text_reads_as_before():
    assert source_completeness._STRICT_STATUTE_OUTLINE_RECORDS == ()
    assert _strict_paths(ISSUE_USC) == ISSUE_USC_PATHS
    assert _general_paths(ISSUE_USC, USC) == ["1", "a", "i", "i"]


def test_a_listed_record_needs_its_own_text_and_citation():
    with _listing(ISSUE_USC, USC):
        for text, citation in (
            (ISSUE_USC.replace("sub two", "sub too"), USC),
            (ISSUE_USC, USC + "/1"),
        ):
            assert _general_paths(text, citation) == ["1", "a", "i", "i"]


def test_a_listed_text_that_the_reader_declines_reads_as_before():
    text = REFUSED["interrupted reference"]
    assert _paths(text) == _general_paths(text, USC)


@pytest.mark.parametrize("newline", ["\r\n", "\r"])
def test_every_spelling_of_a_listed_record_reads_alike(newline):
    stored = "\n" + ISSUE_USC.replace("\n", newline) + newline
    with _listing(ISSUE_USC, USC):
        branches = recognize_source_structure(stored, corpus_citation_path=USC)
    assert ["/".join(branch.path) for branch in branches] == ISSUE_USC_PATHS
    for branch in branches:
        assert branch.text == stored[branch.start : branch.end].strip()


def test_the_coverage_index_reads_a_listed_record():
    # The signed 1396a(xx) body, under a path that no other list names.
    citation = "us/statute/42/1396a/example"
    body = us_code_levels._signed_body()
    doubtful = body + "\nas subclause (I) or, in the alternative,\n(12) above."
    for text, changes in ((body, True), (doubtful, False)):
        before = coverage_index.format_coverage_index(text, citation)
        with _listing(text, citation):
            after = coverage_index.format_coverage_index(text, citation)
        assert (after != before) is changes


@pytest.mark.parametrize("doubtful", [False, True])
def test_the_validator_asks_for_the_branches_of_a_listed_record(doubtful, monkeypatch):
    text = REFUSED["interrupted reference"] if doubtful else ISSUE_USC
    readings = []
    recognize = source_completeness.recognize_source_structure

    def recording(source_text, *, corpus_citation_path=""):
        branches = recognize(source_text, corpus_citation_path=corpus_citation_path)
        readings.append(["/".join(branch.path) for branch in branches])
        return branches

    monkeypatch.setattr(source_completeness, "recognize_source_structure", recording)
    with _listing(text, USC):
        source_completeness.analyze_complete_source_unit(
            "format: rulespec/v1\nmodule:\n  source_verification:\n"
            f"    corpus_citation_path: {USC}\nrules: []\n",
            text,
            corpus_citation_path=USC,
            test_cases=None,
            extract_numeric_occurrences=lambda *_a, **_k: (),
            extract_numeric_grounding_occurrences=lambda *_a, **_k: (),
            extract_named_scalars=lambda *_a, **_k: (),
            numeric_value_is_grounded=lambda *_a, **_k: True,
            artifact_numeric_values=(),
            artifact_numeric_bindings=(),
        )
    expected = _general_paths(text, USC) if doubtful else ISSUE_USC_PATHS
    assert readings and readings[0] == expected


@pytest.mark.parametrize("doubtful", [False, True])
def test_the_deferral_repair_reads_a_listed_record(doubtful, tmp_path, monkeypatch):
    text = REFUSED["interrupted reference"] if doubtful else ISSUE_USC
    (tmp_path / "source.txt").write_text(text)
    manifest = tmp_path / "context.json"
    manifest.write_text('{"source_text_file": "source.txt"}')
    output = tmp_path / "output"
    output.touch()
    payload = {
        "rules": [object()],
        "module": {"source_verification": {"corpus_citation_path": USC}},
    }
    monkeypatch.setattr(cli.yaml, "safe_load", lambda _: payload)

    class OutlineRead(Exception):
        """Stop the repair before it writes a deferral."""

    def reading(source_text, *, corpus_citation_path=""):
        branches = recognize_source_structure(
            source_text, corpus_citation_path=corpus_citation_path
        )
        raise OutlineRead(["/".join(branch.path) for branch in branches])

    monkeypatch.setattr(cli, "recognize_source_structure", reading)
    with _listing(text, USC), pytest.raises(OutlineRead) as read:
        cli._try_repair_generated_mixed_missing_deferred_outputs_for_apply(
            SimpleNamespace(output_file=output, context_manifest_file=manifest),
            output_root=tmp_path,
            policy_repo_path=tmp_path,
            issues=[
                "Source sub-paragraph coverage missing: 26 USC 36B(g)(1) ('One') "
                "has no rule citing it and no entry in module.deferred_outputs."
            ],
        )
    assert read.value.args[0] == (
        _general_paths(text, USC) if doubtful else ISSUE_USC_PATHS
    )


# --- the outside review's examples ------------------------------------------


def test_an_inline_item_after_a_long_blank_is_not_lost():
    text = (
        "(1) One.\n(a) Rule.\n(I) First.\n(II) Second.\n(b) Other.\n(2) Exceptions.—"
        + " " * 32
        + "(A) Exempt."
    )
    assert _strict_paths(text, COLORADO) == []
    assert _paths(text, COLORADO) == ["1", "1/a", "1/a/i", "1/a/ii", "1/b", "2", "2/a"]
    # The same outline without the inline item is read.
    assert _strict_paths(text.rsplit("—", 1)[0], COLORADO) != []


@pytest.mark.parametrize(
    "line",
    [
        "(II) For a widow, see subclause (I) or, in the alternative,\n(III) above.",
        "(II) For a widow, subclause No.\n(III) applies instead.",
    ],
)
def test_a_wrapped_reference_is_no_subclause(line):
    text = ISSUE_USC.replace("(II) sub two.", line)
    assert _strict_paths(text) == []
    assert "1/a/i/iii" not in _paths(text)
    # The same labels in whole sentences are subclauses.
    whole = ISSUE_USC.replace("(II) sub two.", "(II) sub two.\n(III) sub three.")
    assert "1/a/i/iii" in _strict_paths(whole)


def test_a_colorado_text_that_starts_at_a_letter_is_not_read():
    text = "(a) Lead.\n(1) One.\n(a) Let a.\n(I) First.\n(II) Second."
    assert _strict_paths(text, COLORADO) == []


def test_two_open_readings_can_still_become_one(monkeypatch):
    # The (I) after (H)(ii) is a letter or a subclause until (J) decides.
    text = (
        "(1) One.\n(A) Up a.\n(i) x.\n(I) s.\n(II) t.\n(ii) y.\n(2) Two.\n"
        + "".join(f"({letter}) Duty.\n" for letter in "ABCDEFGH")
        + "(i) Clause.\n(ii) Clause.\n(I) Letter.\n(J) Letter."
    )
    assert _strict_paths(text)[-2:] == ["2/i", "2/j"]
    monkeypatch.setattr(strict_reader, "_MAX_READINGS", 1)
    assert _strict_paths(text) == []


def test_a_text_with_too_many_labels_is_not_read(monkeypatch):
    monkeypatch.setattr(strict_reader, "_MAX_LABELS", 6)
    assert _strict_paths(ISSUE_USC) == ISSUE_USC_PATHS
    assert _strict_paths(ISSUE_USC + "\n(B) Up b.") == []
