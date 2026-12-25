"""Four habits of New Zealand's labels that the outline reads (#2986).

Gaps that repeals leave, 1AA before 1A, paragraph (i) after (h), and capitals below a
small roman numeral. All rows are made up. `test_nz_marked_subsections.py` holds what
the outline read before.
"""

import random
import time

import pytest

from axiom_encode.harness.publisher_spans import (
    _roman,
    marked_outline,
    parse_publisher_spans,
)
from tests.test_nz_marked_subsections import NZ, analyze, asked, marks_of, rule

TO_G, K_TO_U = "a b c d e f g", "k l m n o p q r s t u"
TO_H, TWO = TO_G + " h", "can be read at two levels"
REPEATED = "is repeated or out of order"
ENDS = {"-": "—", ";": "; or", ",;": ", or", "": "."}


def read(row):
    """The outline of a row such as "1 a- i; ii 2".

    Below each label stand words that end with a full stop, or with what stands behind
    it. A word after ~ is a line without a mark, where _ is a space.
    """

    body, spans = "", []
    for word in row.split():
        if word[0] == "~":
            body += word[1:].replace("_", " ") + "\n"
            continue
        label = word.rstrip("-–:;,")
        end = word[len(label) :]
        spans.append([len(body), len(body) + len(label), "label"])
        body += f"{label}\nThe kite flies{ENDS.get(end, end)}\n"
    outline = marked_outline(parse_publisher_spans(spans, body=body, citation_path=NZ))
    return outline.refusal or " ".join("/".join(part.path) for part in outline.parts)


@pytest.mark.parametrize(
    "row, parts",
    [
        # Labels that a repeal took out of the text.
        ("1 2 4", "1 2 4"),
        ("1 3 3A 4", "1 3 3A 4"),
        ("1 2 2C 2D 4A 5", "1 2 2C 2D 4A 5"),
        ("1 2 2A 2AB 2BC 3", "1 2 2A 2AB 2BC 3"),
        ("1 a c 2 a ac b", "1 1/a 1/c 2 2/a 2/ac 2/b"),
        ("1 a- i iii iv vi b 2", "1 1/a 1/a/i 1/a/iii 1/a/iv 1/a/vi 1/b 2"),
        ("1 a- i ii iid c 2", "1 1/a 1/a/i 1/a/ii 1/a/iid 1/c 2"),
        ("1 a- i ii b j 2", "1 1/a 1/a/i 1/a/ii 1/b 1/j 2"),
        # A label inserted ahead of the first one, also of one that is repealed.
        ("1 1AA 1AB 1A 1AC 1B 2", "1 1AA 1AB 1A 1AC 1B 2"),
        ("1 aa ab a b 2 a aa b", "1 1/aa 1/ab 1/a 1/b 2 2/a 2/aa 2/b"),
        ("1 1AA 1B 2", "1 1AA 1B 2"),
        # Capitals below a small roman numeral.
        ("1 a- i- A B ii b 2", "1 1/a 1/a/i 1/a/i/A 1/a/i/B 1/a/ii 1/b 2"),
    ],
)
def test_the_habits(row, parts):
    assert read(row) == parts


@pytest.mark.parametrize(
    "row, parts",
    [
        (f"{TO_H} i j 2", "h i j 2"),
        (f"{TO_H}; i; j 2", "h i j 2"),
        (f"{TO_H}: i: j 2", "h i j 2"),
        (f"{TO_H} i 2 3", "h i 2 3"),
        # Each item ends with a colon, so the one above i opens no list.
        (f"{TO_G}: h: i 2", "h i 2"),
        (f"{TO_H}- i; ii 2", "h h/i h/ii 2"),
        (f"{TO_H}, i ii 2", "h h/i h/ii 2"),
        (f"{TO_H}: i: ii 2", "h h/i h/ii 2"),
        (f"{TO_H}- i ii i j 2", "h h/i h/ii i j 2"),
        (f"{TO_H} i j {K_TO_U} v- i ii 2", f"h i j {K_TO_U} v v/i v/ii 2"),
        (f"{TO_H} i j: i 2", "h i j j/i 2"),
        (f"{TO_H} i j- i ii l 2", "h i j j/i j/ii l 2"),
        # The words above i and the label below it don't agree, or one says nothing.
        (f"{TO_H}- i j 2", None),
        (f"{TO_H}– i j 2", None),
        (f"{TO_H}- i 2", None),
        (f"{TO_H}: i 2", None),
        (f"{TO_H}; i ii 2", None),
        (f"{TO_H},; i ii 2", None),
        (f"{TO_G}: h: i: ii 2", None),
        (f"{TO_H} i k 2", None),
        (f"{TO_H} i ia 2", None),
        (f"{TO_H}- i- A ii 2", None),
        (f"{TO_H} i", None),
        # A line without a mark can be the label that is missing.
        (f"{TO_H} i ~ii_red_ones. 2", None),
        (f"{TO_H} i ~ia j 2", None),
        (f"{TO_H} i j ~iv 2", None),
        (f"{TO_H} i j ~v 2", "h i j 2"),
        (f"{TO_H} ~ha i ii 2", None),
        (f"{TO_H}, i ii 2 ~i", None),
    ],
)
def test_i_after_h_needs_the_words_above_and_the_label_below(row, parts):
    found = read(f"1 {row}" if "2" in row else f"1 2 {row}")
    if parts is None:
        assert found.startswith("label `i` at character ") and found.endswith(TWO)
    else:
        wanted = [part if part.isdigit() else f"1/{part}" for part in parts.split()]
        assert found.split()[8:] == wanted


@pytest.mark.parametrize(
    "row, label, why",
    [
        # A label with two readings.
        ("1 a- i ii iii v vi 2", "v", TWO),
        ("1 a v b 2", "v", TWO),
        (f"1 {TO_H} i j {K_TO_U}- i ii iii iv- v 2", "v", TWO),
        (f"1 {TO_H} i j {K_TO_U}- i ii iii v 2", "v", TWO),
        ("1 a- i A B 2", "A", TWO),
        ("1 a b c- i ii j 2", "j", "skips `i`, which another line of the row holds"),
        # A second list, or a label that comes twice.
        ("1 a b a b 2", "a", REPEATED),
        ("1 a- i ii i ii 2", "i", TWO),
        ("1 1AA 1A 1AA 2", "1AA", REPEATED),
        ("1 aa a aa 2", "aa", REPEATED),
        ("1 aa aa a 2", "aa", REPEATED),
        ("1 a- i- A A 2", "A", REPEATED),
        # The start of a list and its capitals have to be complete.
        ("3 4", "3", REPEATED),
        ("1 b c 2", "b", REPEATED),
        ("1 a- ii 2", "ii", REPEATED),
        ("1 a- i- B 2", "B", REPEATED),
        ("1 a- i- A C 2", "C", REPEATED),
        ("aa a 1 2", "aa", REPEATED),
        # A gap and an insertion ahead of the first label at one place.
        ("1 aa b 2 a", "aa", REPEATED),
        ("1 1AB 1A 2", "1A", REPEATED),
        ("1 1AA 1B 1A 2", "1A", REPEATED),
        ("1 2 2BB 2B 3", "2B", REPEATED),
        ("1 2 1A", "1A", REPEATED),
    ],
)
def test_a_doubtful_label_refuses_the_whole_row(row, label, why):
    found = read(row)
    assert found.startswith(f"label `{label}` at character ") and found.endswith(why)


@pytest.mark.parametrize(
    "row",
    [
        f"1 {TO_G}; i 2",
        f"1 {TO_G}: i 2",
        "1 a b c d e f: g: i ii 2",
        "1 a; i ii 2",
        f"1 {TO_G}, ~h i ii 2",
    ],
)
def test_a_second_reading_counts_only_beside_a_habit(row):
    # It is paragraph (i) with (h) repealed, or the first subparagraph as before.
    assert "/i" in read(row)
    found = read(f"{row} 4")
    assert found.startswith("label `i` at character ") and found.endswith(TWO)
    for clear in (f"1 {TO_G}- i 2 4", f"1 {TO_G}, i ii 2 4", "1: a: i ii 2 4"):
        assert "/i" in read(clear) and read(clear).endswith("2 4")


@pytest.mark.parametrize(
    "gap, held, free",
    [
        (
            "1{} 3",
            "2 2. (2) (2)_Fly. 2_Fly. 2_(a)_Fly. 2_Ōtautahi_flies. 2_“kite”_flies. 2A 1A",
            "2_kites 2_ūkaipō 2.5 2,000 2_3 3A 5 b and",
        ),
        ("1 a{} c 2", "b (b) b. b_now (b)_now ba (ba)_now", "be b_×_c bees d a"),
        ("1 a-{} i{} iii 2 4", "ii (ii)_now iia", "is i_× iii iv"),
    ],
)
def test_an_unmarked_label_of_the_gap_refuses_the_row(gap, held, free):
    fill = gap.count("{}") - 1
    for lines, refused in ((held, True), (free, False)):
        for line in lines.split():
            found = read(gap.format(*[""] * fill, f" ~{line}"))
            name = line.strip("(.").split("_")[0].rstrip(").")
            assert (
                found.endswith(f"skips `{name}`, which another line of the row holds")
                == refused
            ), line
            assert refused or found.startswith("1 "), line
    # Anywhere in the row, but not a marked label of another list.
    assert "skips `2`" in read("~2 1 3") and "skips `2`" in read("1 3 ~2")
    assert read("1 a c 2 a b").endswith("2 2/a 2/b")


@pytest.mark.parametrize(
    "words, quotes",
    [
        ("After section 9(4), insert:", True),
        ("Replace section 12 with:\nLevies", True),
        ("After subsection (4), insert\nthe following subsection:", True),
        ("by substituting the following subsections:", True),
        ("by adding, after section 9, the following section\u2014", True),
        ("Section 9 is amended as follows:", True),
        ("Section 9 is modified to read as follows:", True),
        ("Section 9 applies as if it read\u2014", True),
        ("The levy is found by adding these amounts:", False),
        ("In addition to the duties of section 9,\u2014", False),
        ("The board may amend an assessment if\u2014", False),
        ("The board may insert a date.\nIt must do this:", False),
        ("The board may insert a date.", False),
    ],
)
def test_no_label_below_quoted_law_belongs_to_a_row_with_a_habit(words, quotes):
    line = "~" + words.replace(" ", "_").replace("\n", " ~")
    for row in ("1 2 {} 5", "1 1AA 1A 2 {} 3", "1 a- i- {} A B 2"):
        found = read(row.format(line))
        assert found.endswith("can quote the labels below it") == quotes
    # A row without a habit reads as before, and quoted law can end the row.
    assert read(f"1 2 {line} 3") == "1 2 3"
    assert read(f"1 3 {line}") == "1 3"
    # The words of (a) and (b) are no sentence.
    assert read("1 3- a, ~insert_a_date, b- i ii 4").endswith(
        "3 3/a 3/b 3/b/i 3/b/ii 4"
    )


def test_an_inserted_capital_needs_its_mark():
    assert read("1 a- i- A ~AA B 2") == "`AA` below label `A` has no mark"
    assert read("1 a- i- A AA B 2") == "1 1/a 1/a/i 1/a/i/A 1/a/i/AA 1/a/i/B 2"


LEAVE_OUT = "Carry a receipt."
PARAGRAPHS = "".join(f"{letter}\nCarry kite {letter}; or\n" for letter in TO_H.split())


@pytest.mark.parametrize(
    "body, cited, beside",
    [
        (f"1\nPay $5.\n3\n{LEAVE_OUT}\n3A\nLand by night.\n", "(3)", "(3A)"),
        (f"1\nPay $5.\n1AA\n{LEAVE_OUT}\n1A\nFly.\n2\nStop.\n", "(1AA)", "(1A)"),
        (f"1\nDo one:\n{PARAGRAPHS}i\n{LEAVE_OUT}\n2\nStop.\n", "(1)(i)", "(1)(h)"),
        (
            "1\nDo this:\na\nif it is dark,\u2014\ni\neach pilot must:\nA\nPay $5; and\n"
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


def test_every_part_read_is_a_part_of_the_law():
    """Laws with repeals and insertions, printed and read back: no path is wrong."""

    pick, read_back = random.Random(2986), 0
    # Without (2), so that each law needs the rule for gaps.
    lists = "1 3 4 5 6", "a b c d e f g h i j k", "i ii iii iv v vi", "A B C"

    def write(path, level):
        labels = lists[level].split()[: pick.randint(2, 11)]
        # A lone (i) below (h) can't be told from paragraph (i): keep the first two.
        labels = [x for n, x in enumerate(labels) if n < 2 or pick.random() < 0.93]
        inserted = [x + ("a" if x.islower() else "A") for x in labels]
        for label, extra in zip(labels, inserted, strict=True):
            opens = level < 3 and pick.random() < (0.5, 0.2, 0.1)[level]
            yield (*path, label), "-" if opens else ";" if level else ""
            if opens:
                yield from write((*path, label), level + 1)
            if pick.random() < 0.05:
                yield (*path, extra), ";"

    for _ in range(3000):
        law = [*write((), 0)]
        found = read(" ".join(path[-1] + end for path, end in law))
        if found.startswith("1 "):
            read_back += 1
            assert found == " ".join("/".join(path) for path, _end in law)
    assert read_back > 1000


def test_long_lists_are_fast_and_do_not_fail():
    gaps = " ".join(map(str, range(1, 8000, 2)))
    lines = " ".join(f"~{number}" for number in range(8000, 9999))
    start = time.perf_counter()
    assert len(read(f"{gaps} {lines}").split()) == 4000
    assert time.perf_counter() - start < 1
    numerals = " ".join(_roman(value) for value in range(1, 42))
    assert read(f"1 a- {numerals} 2 4").endswith(" 1/a/xl 1/a/xli 2 4")
    letters = " ".join(f"a{chr(97 + n)}" for n in range(26))
    assert read(f"1 a {letters}- i ii 2 4").endswith("1/az/i 1/az/ii 2 4")
