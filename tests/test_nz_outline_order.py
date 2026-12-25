"""Four habits of New Zealand's labels that the outline reads (#2986).

Gaps that repeals leave, 1AA before 1A, paragraph (i) after (h), and capitals below a
small roman numeral. All rows are made up. `test_nz_marked_subsections.py` holds what
the outline read before.
"""

import random
import time

import pytest

from axiom_encode.harness.publisher_spans import marked_outline, parse_publisher_spans
from tests.test_nz_marked_subsections import (
    NZ,
    analyze,
    asked,
    marks_of,
    paths,
    refusal,
    rule,
)

TO_H, K_TO_U = "a b c d e f g h", "k l m n o p q r s t u"


def row(labels):
    return "".join(f"{label}\nThe kite flies.\n" for label in labels.split())


def outline(lines):
    """The outline of a row in which a star marks the lines that are labels."""

    body, spans = "", []
    for line in lines.splitlines():
        if line.startswith("*"):
            spans.append([len(body), len(body) + len(line) - 1, "label"])
        body += line.removeprefix("*") + "\n"
    return marked_outline(parse_publisher_spans(spans, body=body, citation_path=NZ))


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
        ("1 aa ab a b 2 a aa b", "1 1/aa 1/ab 1/a 1/b 2 2/a 2/aa 2/b"),
        # Inserted after a label that was repealed.
        ("1 1AA 1B 2", "1 1AA 1B 2"),
        # Capitals below a small roman numeral.
        ("1 a i A B ii b 2", "1 1/a 1/a/i 1/a/i/A 1/a/i/B 1/a/ii 1/b 2"),
    ],
)
def test_the_habits(labels, expected):
    assert paths(row(labels)) == expected.split()


@pytest.mark.parametrize(
    "after, expected",
    [
        ("j 2", "i j 2"),
        ("2 3", "i 2 3"),
        ("ii iii 2", "h/i h/ii h/iii 2"),
        ("ii i j 2", "h/i h/ii i j 2"),
        (f"j {K_TO_U} v i ii 2", f"i j {K_TO_U} v v/i v/ii 2"),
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
        (f"1 {TO_H} i j {K_TO_U} i ii iii iv v 2", "v", "can be read at two levels"),
        ("1 a b c i j 2", "j", "skips `i`, which a line of the row holds"),
        # A second list, or a label that comes twice.
        ("1 a b a b 2", "a", "repeated or out of order"),
        ("1 a i ii i ii 2", "i", "repeated or out of order"),
        ("1 1AA 1A 1AA 2", "1AA", "repeated or out of order"),
        ("1 aa a aa 2", "aa", "repeated or out of order"),
        # The start of a list and its capitals have to be complete.
        ("3 4", "3", "repeated or out of order"),
        ("1 b c 2", "b", "repeated or out of order"),
        ("1 aa b 2 a", "aa", "repeated or out of order"),
        ("1 a ii 2", "ii", "repeated or out of order"),
        ("1 a i B 2", "B", "repeated or out of order"),
        ("1 a i A C 2", "C", "repeated or out of order"),
        ("1 a i A A 2", "A", "repeated or out of order"),
        # A gap and an insertion ahead of the first label at one place.
        ("1 1AB 1A 2", "1A", "repeated or out of order"),
        ("1 1AA 1B 1A 2", "1A", "repeated or out of order"),
        ("1 2 2BB 2B 3", "2B", "repeated or out of order"),
        ("1 2 1A", "1A", "repeated or out of order"),
    ],
)
def test_a_doubtful_label_refuses_the_whole_row(labels, label, why):
    reason = refusal(row(labels))
    assert reason.startswith(f"label `{label}` at character ") and reason.endswith(why)


@pytest.mark.parametrize(
    "line", ["2", "2.", "(2)", "(2) Fly.", "2 Fly.", "2A", "1A", "1AA"]
)
def test_an_unmarked_label_of_the_gap_refuses_the_row(line):
    held = line.strip("().").split(" ")[0].strip("()")
    for lines in (
        f"{line}\n*1\nPay.\n*3\nStop.",
        f"*1\nPay.\n{line}\n*3\nStop.",
        f"*1\nPay.\n*3\nStop.\n{line}",
    ):
        reason = outline(lines).refusal
        assert reason.endswith(f"skips `{held}`, which a line of the row holds")


def test_an_unmarked_numeral_leaves_open_what_i_is_after_h():
    lines = f"*1 *{TO_H.replace(' ', ' *')} *i {{}} *2".replace(" ", "\n")
    assert len(outline(lines.format("Fly.")).parts) == 11
    for line in ("ii", "(ii)", "ii now", "ia"):
        reason = outline(lines.format(line)).refusal
        assert reason.endswith("can be read at two levels")


def test_every_level_minds_its_own_labels():
    for line in ("5", "3A", "2 kites", "2.5", "b", "and"):
        assert len(outline(f"*1\nPay.\n{line}\n*3\nStop.").parts) == 2
    letters = "*1\n*a\nit\n{}\n*c\nflies\n*2\nStop."
    numerals = "*1\n*a\n*i\nit\n{}\n*iii\nflies\n*2\nStop."
    for lines, held, free in ((letters, "b now", "be"), (numerals, "ii", "is")):
        assert outline(lines.format(held)).refusal.endswith("the row holds")
        assert outline(lines.format(free)).parts
    assert outline(letters.format("ba")).refusal.endswith("the row holds")


@pytest.mark.parametrize(
    "words",
    [
        "After section 9(4), insert:",
        "Replace section 12 with:\nLevies",
        "It adds\u2014",
    ],
)
def test_a_label_of_quoted_law_skips_nothing(words):
    quoted = f"*1\nPay.\n*{{}}\n{words}\n*{{}}\nStop."
    reason = outline(quoted.format(2, 5)).refusal
    assert reason.endswith("skips a label and can belong to quoted law")
    # In order it reads as before, and a label above the quoted law may skip some.
    for numbers in ((2, 3), (3, 4)):
        assert len(outline(quoted.format(*numbers)).parts) == 3
    for words in ("The following additional amounts:", "The levy is added."):
        assert outline(f"*1\n{words}\n*3\nStop.").parts


def test_an_inserted_capital_needs_its_mark():
    body = row("1 a i A AA B ii b 2")
    assert refusal(body) == "`AA` below label `A` has no mark"
    at = body.index("AA")
    assert "1/a/i/AA" in paths(body, extra=[[at, at + 2, "label"]])


LEAVE_OUT = "Carry a receipt."


@pytest.mark.parametrize(
    "body, cited, beside",
    [
        (f"1\nPay $5.\n3\n{LEAVE_OUT}\n3A\nLand by night.\n", "(3)", "(3A)"),
        (f"1\nPay $5.\n1AA\n{LEAVE_OUT}\n1A\nFly.\n2\nStop.\n", "(1AA)", "(1A)"),
        (
            "1\nDo this:\na\nif it is dark,\u2014\ni\neach pilot must:\nA\nPay $5.\n"
            f"B\n{LEAVE_OUT}\nii\nland first.\n2\nStop.\n",
            "(1)(a)(i)(B)",
            "(1)(a)(i)(A)",
        ),
    ],
)
def test_each_part_is_asked_for(body, cited, beside):
    marks = marks_of(body)
    quotes = [line for line in body.splitlines() if len(line) > 3]
    assert asked(analyze(body, [rule(*quotes)], marks)) == []
    # Refused: a module that leaves the part out, or cites the part beside it.
    quotes.remove(LEAVE_OUT)
    part = cited.strip("()").replace(")(", "/").lower()
    for source, missing in (("", [part]), (NZ + beside, [part]), (NZ + cited, [])):
        assert asked(analyze(body, [rule(*quotes, source=source)], marks)) == missing
    # Without the marks nothing shows that these are labels, as before.
    assert asked(analyze(body, [rule(*quotes)])) == []


def test_the_subsections_are_the_marked_numbers():
    pick = random.Random(2986)
    lists = [
        "1 1AA 1AB 1A 1B 2 2A 2B 3 4 5".split(),
        "aa ab a b c d e f g h i j k v".split(),
        "i ia ii iii iv v vi".split(),
        "A B C".split(),
    ]
    read = 0
    for _ in range(4000):
        labels, at, level = ["1"], [1, 0, 0, 0], 0
        for _ in range(pick.randint(1, 9)):
            level = min(3, max(0, level + pick.choice((-1, 0, 0, 1))))
            at[level + 1 :] = [0] * (3 - level)
            labels += lists[level][at[level] : at[level] + 1]
            at[level] += pick.choice((1, 1, 1, 2, 0))
        if parts := [
            part.path for part in outline(row(" *" + " *".join(labels))).parts
        ]:
            read += 1
            assert [path[-1] for path in parts] == labels
            assert len({*parts}) == len(parts)
            numbers = [path[0] for path in parts if len(path) == 1]
            assert numbers == [label for label in labels if label[0].isdigit()]
    assert read > 500


def test_many_gaps_and_unmarked_numbers_are_fast():
    lines = [f"*{n}\nFly." for n in range(1, 8000, 2)] + [*map(str, range(8000, 9999))]
    start = time.perf_counter()
    assert len(outline("\n".join(lines)).parts) == 4000
    assert time.perf_counter() - start < 1
