"""Four habits of New Zealand's labels that the outline reads (#2986).

Gaps that repeals leave, 1AA before 1A, paragraph (i) after (h), and capitals below a
small roman numeral. All rows are made up. `test_nz_marked_subsections.py` holds what
the outline read before.
"""

import random

import pytest

from axiom_encode.harness.publisher_spans import marked_outline
from tests.test_nz_marked_subsections import (
    LABEL_LINE,
    NZ,
    analyze,
    asked,
    marks_of,
    paths,
    refusal,
    rule,
)

TO_H = "a b c d e f g h"


def row(labels):
    return "".join(f"{label}\nThe kite flies.\n" for label in labels.split())


@pytest.mark.parametrize(
    "labels, expected",
    [
        # Labels that a repeal took out of the text.
        ("1 3 3A 4", "1 3 3A 4"),
        ("1 2 2C 2D 4A 5", "1 2 2C 2D 4A 5"),
        ("1 a c 2 a ac d", "1 1/a 1/c 2 2/a 2/ac 2/d"),
        ("1 a i iii iv vi 2", "1 1/a 1/a/i 1/a/iii 1/a/iv 1/a/vi 2"),
        ("1 a i ii c 2", "1 1/a 1/a/i 1/a/ii 1/c 2"),
        # A label inserted ahead of the first one.
        ("1 1AA 1AB 1A 1AC 1B 2", "1 1AA 1AB 1A 1AC 1B 2"),
        ("1 aa ab a b 2 aa a", "1 1/aa 1/ab 1/a 1/b 2 2/aa 2/a"),
        # Inserted after a label that was repealed.
        ("1 1AA 1B 2", "1 1AA 1B 2"),
        # Capitals below a small roman numeral.
        ("1 a i A B ii A b 2", "1 1/a 1/a/i A B 1/a/ii A 1/b 2"),
    ],
)
def test_the_habits(labels, expected):
    found = paths(row(labels))
    # A capital stands for its path below the numeral before it.
    parent, wanted = "", []
    for part in expected.split():
        parent = parent if part.isalpha() else part
        wanted.append(f"{parent}/{part}" if part.isalpha() else part)
    assert found == wanted


@pytest.mark.parametrize(
    "after, expected",
    [
        ("j 2", "i j 2"),
        ("2 3", "i 2 3"),
        ("ii iii 2", "h/i h/ii h/iii 2"),
        ("ii i j 2", "h/i h/ii i j 2"),
    ],
)
def test_the_next_label_says_what_i_is_after_h(after, expected):
    found = paths(row(f"1 {TO_H} i {after}"))
    wanted = [part if part.isdigit() else f"1/{part}" for part in expected.split()]
    assert found[9:] == wanted


@pytest.mark.parametrize(
    "labels, label, why",
    [
        # The same label can be read in two ways.
        (f"1 2 {TO_H} i", "i", "can be read at two levels"),
        (f"1 {TO_H} i k 2", "i", "can be read at two levels"),
        (f"1 {TO_H} i ia 2", "i", "can be read at two levels"),
        (f"1 {TO_H} i A 2", "i", "can be read at two levels"),
        ("1 a i ii iii v vi 2", "v", "can be read at two levels"),
        ("1 a b c i j 2", "j", "skips `i`, which a line of the row holds"),
        # A second list, or a label that comes twice.
        ("1 a b a b 2", "a", "repeated or out of order"),
        ("1 a i ii i ii 2", "i", "repeated or out of order"),
        ("1 1AA 1A 1AA 2", "1AA", "repeated or out of order"),
        ("1 aa a aa 2", "aa", "repeated or out of order"),
        # The start of a list and its capitals have to be complete.
        ("3 4", "3", "repeated or out of order"),
        ("1 b c 2", "b", "repeated or out of order"),
        ("1 aa b 2", "aa", "repeated or out of order"),
        ("1 a ii 2", "ii", "repeated or out of order"),
        ("1 a i B 2", "B", "repeated or out of order"),
        ("1 a i A C 2", "C", "repeated or out of order"),
        ("1 a i A A 2", "A", "repeated or out of order"),
        # A gap and an insertion ahead of the first label at one place.
        ("1 1AB 1A 2", "1A", "repeated or out of order"),
        ("1 2 1A", "1A", "repeated or out of order"),
    ],
)
def test_a_doubtful_label_refuses_the_whole_row(labels, label, why):
    reason = refusal(row(labels))
    assert reason.startswith(f"label `{label}` at character ") and reason.endswith(why)


@pytest.mark.parametrize(
    "line", ["2", "2.", "(2)", "(2) Fly.", "2 Fly.", "2A", "1A", "1AA"]
)
@pytest.mark.parametrize("place", ["3\n", "1\n", "4\n"])
def test_an_unmarked_label_of_the_gap_refuses_the_row(line, place):
    body = row("1 3 4")
    assert paths(body) == ["1", "3", "4"]
    body = body.replace(place, f"{line}\n{place}")
    marks = marks_of(body)
    # Only the lines 1, 3 and 4 carry a mark.
    kept = [at for at in marks.labels if marks.body.strip()[slice(*at)] in "134"]
    reason = marked_outline(type(marks)(NZ, body, (), tuple(kept))).refusal
    assert reason.startswith("label `3` at ") and reason.endswith("the row holds")


def test_a_line_that_is_no_label_of_the_gap_refuses_nothing():
    for line in ("5", "52", "3A", "Two", "2 kites", "b", "and"):
        body = row("1 3 4") + f"{line}\n"
        labels = [match[1] for match in LABEL_LINE.finditer(body)]
        assert paths(body, skip=range(3, len(labels))) == ["1", "3", "4"]
    # A paragraph and a numeral have gaps of their own.
    body = "1\nPay\u2014\na\nit; or\nc\nnow.\n2\nb\nStop.\n"
    assert refusal(body, skip=(4,)).endswith("skips `b`, which a line of the row holds")
    body = "1\nPay\u2014\na\nif\u2014\ni\nit is; or\niii\nit was.\n2\nii\nStop.\n"
    assert refusal(body, skip=(5,)).endswith(
        "skips `ii`, which a line of the row holds"
    )


@pytest.mark.parametrize(
    "words",
    [
        "After section 9(4), insert:",
        "Replace section 12 with:\nLevies",
        "Section 9 is amended by adding the following subsection\u2014",
    ],
)
def test_a_label_of_quoted_law_is_no_gap(words):
    body = f"1\nPay.\n2\n{words}\n5\nA pilot must stop.\n"
    assert refusal(body).endswith("skips a label and can belong to quoted law")
    # Without a gap it reads as before, and so does a gap above the quoted law.
    assert paths(body.replace("\n5\n", "\n3\n")) == ["1", "2", "3"]
    assert paths(body.replace("2\n", "3\n", 1).replace("\n5\n", "\n4\n"))[1:] == [
        "3",
        "4",
    ]


def test_an_inserted_capital_needs_its_mark():
    body = row("1 a i A AA B ii b 2")
    assert refusal(body) == "`AA` below label `A` has no mark"
    at = body.index("AA")
    assert "1/a/i/AA" in paths(body, extra=[[at, at + 2, "label"]])


GAP = "1\nPay $5.\n3\nCarry a receipt.\n3A\nLand by night.\n"
AHEAD = "1\nPay $5.\n1AA\nCarry a receipt.\n1A\nLand by night.\n2\nStop.\n"
DEEP = (
    "1\nPay if the kite\u2014\na\nhas a tail that\u2014\ni\nis long and\u2014\nA\nis red; or\nB\n"
    "is blue; or\nii\nis new.\n2\nStop.\n"
)


@pytest.mark.parametrize(
    "body, right, part, cited",
    [
        (GAP, ["Pay $5.", "Carry a receipt.", "Land by night."], "3", "(3)"),
        (
            AHEAD,
            ["Pay $5.", "Carry a receipt.", "Land by night.", "Stop."],
            "1aa",
            "(1AA)",
        ),
        (
            DEEP,
            [
                "Pay if the kite",
                "a tail",
                "is long",
                "is red",
                "is blue",
                "is new",
                "Stop.",
            ],
            "1/a/i/b",
            "(1)(a)(i)(B)",
        ),
    ],
)
def test_each_part_is_asked_for(body, right, part, cited):
    marks = marks_of(body)
    assert asked(analyze(body, [rule(*right)], marks)) == []
    # A module that leaves the part out, or cites the part beside it, is refused.
    rest = [quote for quote in right if quote not in ("Carry a receipt.", "is blue")]
    assert asked(analyze(body, [rule(*rest)], marks)) == [part]
    beside = f"{NZ}{cited.replace('3', '3A').replace('1AA', '1A').replace('B', 'A')}"
    assert asked(analyze(body, [rule(*rest, source=beside)], marks)) == [part]
    assert asked(analyze(body, [rule(*rest, source=f"{NZ}{cited}")], marks)) == []
    # Without the marks nothing shows that these are labels, as before.
    assert asked(analyze(body, [rule(*rest)])) == []


def test_the_subsections_are_the_marked_numbers():
    pick = random.Random(2986)
    lists = [
        labels.split()
        for labels in (
            "1 1AA 1AB 1A 1B 2 2A 2B 3 4 5",
            "aa ab a b c d e f g h i j k v",
            "i ia ii iii iv v vi",
            "A AA B C",
        )
    ]
    read = 0
    for _ in range(4000):
        labels, at = ["1"], [1, 0, 0, 0]
        level = 0
        for _ in range(pick.randint(1, 9)):
            level = min(3, max(0, level + pick.choice((-1, 0, 0, 1))))
            at[level + 1 :] = [0] * (3 - level)
            if at[level] < len(lists[level]):
                labels.append(lists[level][at[level]])
            at[level] += pick.choice((1, 1, 1, 2, 0))
        parts = [
            part.path for part in marked_outline(marks_of(row(" ".join(labels)))).parts
        ]
        if parts:
            read += 1
            assert [path[-1] for path in parts] == labels
            assert len({*parts}) == len(parts)
            numbers = [label for label in labels if label[0].isdigit()]
            assert [path[0] for path in parts if len(path) == 1] == numbers
    assert read > 500
