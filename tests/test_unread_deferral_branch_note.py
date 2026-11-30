"""A refused deferral that names a branch the source reader did not find.

The note is feedback text only. Every verdict below is the verdict on main:
the deferral stays refused, whatever its reason says.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness import source_completeness as sc

CITATION = "xx/statute/act/5"
UNLABELLED_SOURCE = "The credit is ten percent of cost.\n\nAn office issues rules."
LABELLED_SOURCE = "(a) The credit is ten percent of cost.\n(b) An office issues rules."
NOTE_OPENING = "The source reader finds no branch"
BRANCH_CITATION_HINT = "the literal canonical citation required in `reason`"
RECOGNIZED_CITATION_HINT = "citation in `reason` is already recognized"
US_CITATION_HINT = "the literal citation required in `reason` is"
NO_ENTRY_ADVICE = "needs no `module.deferred_outputs` entry"


def _deferral(
    source: str,
    output: str,
    reason: str,
    citation: str = CITATION,
    **extra: object,
):
    payload = {
        "format": "rulespec/v1",
        "module": {"deferred_outputs": [{"output": output, "reason": reason, **extra}]},
    }
    branches = sc.recognize_source_structure(source, corpus_citation_path=citation)
    return sc._deferred_coverage(
        payload,
        corpus_citation_path=citation,
        source_text=source,
        branches=branches,
    )


def test_fixture_sources_read_as_expected():
    def paths(source: str) -> list[tuple[str, ...]]:
        return [
            branch.path
            for branch in sc.recognize_source_structure(
                source, corpus_citation_path=CITATION
            )
        ]

    assert paths(UNLABELLED_SOURCE) == []
    assert paths(LABELLED_SOURCE) == [("a",), ("b",)]


def test_unread_branch_in_an_unlabelled_unit_gets_the_note_not_the_citation_hint():
    covered, issues = _deferral(
        UNLABELLED_SOURCE,
        "xx:statutes/act/5/2#office_rules",
        "xx/statute/act/5(2) requires an office to issue rules.",
    )

    assert covered == set()
    assert len(issues) == 1
    issue = issues[0]
    assert issue.check == sc.CHECK_DEFERRAL_REASON_IMPRECISE.id
    assert issue.subject.branch == "2"
    assert issue.expected == "reason naming an exact missing dependency"
    message = str(issue)
    assert message.startswith(
        "[complete-source-unit:deferral] `module.deferred_outputs[0]` identifies "
        "source branch (2) (`2`) but its deferral does not name an exact missing "
        "dependency, input, or runtime capability.\nRequired shape"
    )
    assert f"{NOTE_OPENING} `2` in this source unit" in message
    assert "(the reader recognizes no branch labels in this unit)" in message
    assert "root the entry at the source unit only when the whole unit" in message
    assert "a unit-root entry defers every paragraph" in message
    # The reason cites the branch: the hint that keeps that citation stays.
    assert RECOGNIZED_CITATION_HINT in message
    assert "name a branch that the reader finds" not in message
    assert NO_ENTRY_ADVICE in message
    assert BRANCH_CITATION_HINT not in message
    assert "xx/statute/act/5(2)` when" not in message


@pytest.mark.parametrize(
    ("reason", "extra"),
    [
        ("Requires regulations.", {}),
        ("xx/statute/act/5(2) requires implementing regulations.", {}),
        ("Cannot be computed until xx/regulation/rules/9 is encoded.", {}),
        ("Cannot be computed until section 9 is encoded.", {}),
        ("xx/statute/act/5(2) is repealed.", {}),
        (
            "xx/statute/act/5(2) requires an administrative procedure input "
            "that the office rules prescribe.",
            {},
        ),
        (
            "Cannot be computed until credit_rate in section 9 is encoded.",
            {"blocked_by": ["xx:regulations/rules/9#credit_rate"]},
        ),
        (
            "xx/statute/act/5(2) delegates its rules to xx/regulation/rules.",
            {"blocked_by_provisions": ["xx/regulation/rules"]},
        ),
    ],
)
def test_no_reason_wording_passes_for_an_unread_branch(reason, extra):
    covered, issues = _deferral(
        UNLABELLED_SOURCE, "xx:statutes/act/5/2#office_rules", reason, **extra
    )

    assert covered == set()
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    message = str(issues[0])
    assert NOTE_OPENING in message
    assert BRANCH_CITATION_HINT not in message


def test_unread_branch_without_a_branch_citation_gets_no_citation_hint():
    covered, issues = _deferral(
        UNLABELLED_SOURCE, "xx:statutes/act/5/2#office_rules", "Requires regulations."
    )

    assert covered == set()
    message = str(issues[0])
    assert NOTE_OPENING in message
    assert BRANCH_CITATION_HINT not in message
    assert RECOGNIZED_CITATION_HINT not in message
    assert message.count("\n" + NOTE_OPENING) == 1
    shape = sc._imprecise_deferral_retry_shape(corpus_citation_path=CITATION, path=())
    assert f"runtime capability.\n{shape}\n{NOTE_OPENING}" in message


def test_unread_branch_of_a_us_statute_drops_its_citation_hint():
    citation = "us/statute/26/9999"
    source = "(a) The credit is ten percent of cost.\n(b) An office issues rules."
    reason = "Requires regulations."

    covered, found = _deferral(
        source, "us:statutes/26/9999/b#office_rules", reason, citation=citation
    )
    assert covered == set()
    assert US_CITATION_HINT in str(found[0])
    assert NOTE_OPENING not in str(found[0])

    covered, unread = _deferral(
        source, "us:statutes/26/9999/c#office_rules", reason, citation=citation
    )
    assert covered == set()
    assert [issue.check for issue in unread] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    assert US_CITATION_HINT not in str(unread[0])
    assert f"{NOTE_OPENING} `c` in this source unit" in str(unread[0])


def test_a_unit_root_deferral_can_still_be_precise_in_an_unlabelled_unit():
    # The note points an unlabelled unit at the unit root. That route is the
    # check's own: the reason must still cite a dependency the source links.
    source = "The credit is the amount determined under section 9 of this Act."
    covered, issues = _deferral(
        source,
        "xx:statutes/act/5#credit",
        "Cannot be computed until section 9 is encoded.",
    )
    vague_covered, vague_issues = _deferral(
        source, "xx:statutes/act/5#credit", "Requires regulations."
    )

    assert (covered, issues) == ({()}, [])
    assert vague_covered == set()
    assert len(vague_issues) == 1


def test_unread_branch_in_a_labelled_unit_lists_the_branches_found():
    covered, issues = _deferral(
        LABELLED_SOURCE,
        "xx:statutes/act/5/c#office_rules",
        "Requires regulations.",
    )

    assert covered == set()
    assert len(issues) == 1
    message = str(issues[0])
    assert f"{NOTE_OPENING} `c` in this source unit" in message
    assert "(in document order, the branches it finds are `a`, `b`)" in message
    assert "name a branch that the reader finds." in message
    # In a labelled unit a paragraph can be a branch that needs coverage.
    assert NO_ENTRY_ADVICE not in message
    assert "root the entry at the source unit only" not in message
    assert BRANCH_CITATION_HINT not in message


def test_a_branch_the_reader_finds_keeps_the_message_without_the_note():
    covered, issues = _deferral(
        LABELLED_SOURCE,
        "xx:statutes/act/5/b#office_rules",
        "Requires regulations.",
    )

    assert covered == set()
    assert len(issues) == 1
    message = str(issues[0])
    assert NOTE_OPENING not in message
    assert BRANCH_CITATION_HINT in message
    assert "`xx/statute/act/5(b)` when the reason cites this branch itself" in message
    assert message == (
        "[complete-source-unit:deferral] `module.deferred_outputs[0]` identifies "
        "source branch (b) (`b`) but its deferral does not name an exact missing "
        "dependency, input, or runtime capability.\n"
        + sc._imprecise_deferral_retry_shape(
            corpus_citation_path=CITATION,
            path=("b",),
            reason="Requires regulations.",
        )
    )


def test_a_unit_root_deferral_gets_no_note():
    covered, issues = _deferral(
        UNLABELLED_SOURCE,
        "xx:statutes/act/5#office_rules",
        "Requires regulations.",
    )

    assert covered == set()
    assert len(issues) == 1
    assert NOTE_OPENING not in str(issues[0])


def test_the_note_is_empty_for_the_root_and_for_a_branch_the_reader_finds():
    branches = sc.recognize_source_structure(
        LABELLED_SOURCE, corpus_citation_path=CITATION
    )

    assert sc._unread_deferral_branch_note((), branches) == ""
    assert sc._unread_deferral_branch_note(("a",), branches) == ""
    assert sc._unread_deferral_branch_note(("a", "1"), branches) != ""


def test_the_list_of_branches_found_is_bounded_and_in_document_order():
    source = "\n".join(f"({number}) Rule text {number}." for number in range(1, 17))
    branches = sc.recognize_source_structure(source, corpus_citation_path=CITATION)
    found = list(dict.fromkeys("/".join(b.path) for b in branches if b.path))
    assert found[:3] == ["1", "2", "3"]
    assert len(found) > sc._UNREAD_DEFERRAL_BRANCH_LIST_LIMIT

    note = sc._unread_deferral_branch_note(("zz",), branches)

    shown = found[: sc._UNREAD_DEFERRAL_BRANCH_LIST_LIMIT]
    assert ", ".join(f"`{item}`" for item in shown) in note
    assert f"({len(found) - len(shown)} more omitted)" in note
    assert f"`{found[-1]}`" not in note
