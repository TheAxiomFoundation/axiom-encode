"""Four habits of New Zealand's labels that the outline reads (#2986).

Gaps that repeals leave, 1AA before 1A, paragraph (i) after (h), and capitals below a
small roman numeral. A row that needs one of them is read only if nothing in it is
doubtful. All rows are made up. `test_nz_marked_subsections.py` holds what
the outline read before.
"""

import random
import re
import time

import pytest

from axiom_encode import checks
from axiom_encode.harness.publisher_spans import (
    _roman,
    marked_outline,
    parse_publisher_spans,
)
from tests.test_nz_marked_subsections import (
    LABEL_LINE,
    NZ,
    UNREAD,
    analyze,
    asked,
    found,
    marks_of,
    rule,
)

TO_G, K_TO_U = "a b c d e f g", "k l m n o p q r s t u"
TO_H, TWO = TO_G + " h", "can be read at two levels"
REPEATED = "is repeated or out of order"
OPENS = "stands below words that open another list or a quotation"
ENDS = {"-": "—", ";": "; or", ";;": "; and", ",;": ", but", "": "."}


def read(row, newline="\n"):
    """The outline of a row such as "1 a- i; ii 2".

    Below each label stand words that end with a full stop, or with what stands behind
    it (none after !). A word after ~ is a line without a mark, where _ is a space.
    """

    body, spans = "", []
    for word in row.split():
        if word[0] == "~":
            body += word[1:].replace("_", " ") + newline
            continue
        label = word.rstrip("-–:;,!")
        end = word[len(label) :]
        spans.append([len(body), len(body) + len(label), "label"])
        body += label + newline
        if end != "!":
            body += f"The kite flies{ENDS.get(end, end)}{newline}"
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
        ("1 a c 2 a ah b", "1 1/a 1/c 2 2/a 2/ah 2/b"),
        ("1 a- i iii iv vi b 2", "1 1/a 1/a/i 1/a/iii 1/a/iv 1/a/vi 1/b 2"),
        ("1 a- i ii iih c 2", "1 1/a 1/a/i 1/a/ii 1/a/iih 1/c 2"),
        ("1 a- i ii b j 2", "1 1/a 1/a/i 1/a/ii 1/b 1/j 2"),
        # A label inserted ahead of the first one, also of one that is repealed.
        ("1 1AA 1AB 1A 1AC 1B 2", "1 1AA 1AB 1A 1AC 1B 2"),
        ("1 aa ab a b 2 a aa b", "1 1/aa 1/ab 1/a 1/b 2 2/a 2/aa 2/b"),
        ("1 1AA 1B 2", "1 1AA 1B 2"),
        # Capitals below a small roman numeral.
        ("1 a- i- A AA B ii 2", "1 1/a 1/a/i 1/a/i/A 1/a/i/AA 1/a/i/B 1/a/ii 2"),
    ],
)
def test_the_habits(row, parts):
    assert read(row) == read(row, " \r\n") == parts


@pytest.mark.parametrize(
    "row, parts",
    [
        (f"{TO_H} i j 2", "h i j 2"),
        (f"{TO_H}; i; j 2", "h i j 2"),
        (f"{TO_H}: i: j 2", "h i j 2"),
        (f"{TO_H} i 1A 2", "h i 1A 2"),
        (f"{TO_H} ha i j 2", "h ha i j 2"),
        (f"{TO_H} ha- i; ii 2", "h ha ha/i ha/ii 2"),
        # Each item ends with a colon, so the one above i opens no list.
        (f"{TO_G}: h: i 2", "h i 2"),
        (f"{TO_H}- i; ii 2", "h h/i h/ii 2"),
        (f"{TO_H}, i ii 2", "h h/i h/ii 2"),
        (f"{TO_H}: i: ii 2", "h h/i h/ii 2"),
        (f"{TO_H}! i; ii 2", "h h/i h/ii 2"),
        (f"{TO_H}- i ii i j 2", "h h/i h/ii i j 2"),
        (
            f"{TO_H} i j {K_TO_U} v- i ii iii iv v 2",
            f"h i j {K_TO_U} v v/i v/ii v/iii v/iv v/v 2",
        ),
        (f"{TO_H} i j: i 2", "h i j j/i 2"),
        (f"{TO_H}- i: ii: i: i: ii: j 2", "h h/i h/ii i i/i i/ii j 2"),
        (f"{TO_H} i j- i ii l 2", "h i j j/i j/ii l 2"),
        (f"{TO_H}; ~and_is_liable— i; j 2", "h i j 2"),
        # The words above i and the label below it don't agree, or one says nothing.
        (f"{TO_H}- i j 2", None),
        (f"{TO_H}– i j 2", None),
        (f"{TO_H}! i j 2", None),
        (f"{TO_H} ha- i 2", None),
        (f"{TO_H}- i 2", None),
        (f"{TO_H}: i 2", None),
        (f"{TO_H}; i ii 2", None),
        (f"{TO_H};; i ii 2", None),
        (f"{TO_H},; i ii 2", None),
        (f"{TO_G}: h: i: ii 2", None),
        (f"{TO_H} i k 2", None),
        (f"{TO_H} i ia 2", None),
        (f"{TO_H}- i- A ii 2", None),
        (f"{TO_H} i", None),
        # Closing words open the list, or (i) itself opens it.
        (f"{TO_H} i j; ~and_is_liable— i; ii 2", None),
        (f"{TO_H}; ~and_is_liable— i; ii 2", None),
        (f"{TO_H}, ~and_is_liable— i; ii 2", None),
        (f"{TO_H}, i- ii 2", None),
        # A line without a mark can be the label that is missing.
        (f"{TO_H} i ~ii_red_ones. 2", None),
        (f"{TO_H} i ~ia j 2", None),
        (f"{TO_H} i j ~iv 2", None),
        (f"{TO_H} i j ~v_kites. 2", "h i j 2"),
        (f"{TO_H} ~ha i ii 2", None),
        (f"{TO_H}, i ii 2 ~i", None),
    ],
)
def test_i_after_h_needs_the_words_above_and_the_label_below(row, parts):
    row = f"1 {row}" if "2" in row else f"1 2 {row}"
    found = read(row)
    if parts is None:
        assert found.startswith("label `i` at character ") and found.endswith(TWO)
        assert read(row, " \r\n").endswith(TWO)
    else:
        wanted = [part if part[0].isdigit() else f"1/{part}" for part in parts.split()]
        assert found.split()[8:] == wanted


@pytest.mark.parametrize(
    "row, label, why",
    [
        # A label with two readings.
        ("1 a- i ii iii v vi 2", "v", TWO),
        ("1 a v b 2", "v", TWO),
        ("1 a- ia ii 2", "ia", TWO),
        (f"1 {TO_H} i j {K_TO_U}- i ii iii iv- v 2", "v", TWO),
        (f"1 {TO_H} i j {K_TO_U}- i ii iii v 2", "v", TWO),
        (f"1 {TO_H} i j {K_TO_U[:-2]}- i ii iii iv v 2", "v", TWO),
        ("1 a u v- i ii iii iv v vi vii viii ix x 2", "x", TWO),
        ("1 a u v w- i ii iii iv v vi vii viii ix x 2", "x", TWO),
        ("1 a u v- i ii x 2", "x", TWO),
        ("1 a- i A B 2", "A", "nothing opens its list"),
        ("1 a- i; ii; ~and_is_liable— A; B 2", "A", "nothing opens its list"),
        ("1 a b c- i ii j 2", "j", "skips `i`, which another line of the row holds"),
        (
            f"1 {TO_H} i j {K_TO_U[:-2]}- i ii iii iv v w 2",
            "w",
            "skips `v`, which another line of the row holds",
        ),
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
        ("1 a- i iiii 2", "iiii", REPEATED),
        # A gap in the numerals ends at xxxix.
        ("1 a- i ii xl 2", "xl", REPEATED),
        ("1 a- i ii xlii 2", "xlii", REPEATED),
        ("1 a aa ab ac ad ae af ag ah ai c 2", "c", REPEATED),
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
        f"1 {TO_G}- i ii 2 ~(h)_or_this.",
        f"1 {TO_G}; ~and_is_liable— i; ii 2",
    ],
)
def test_a_second_reading_counts_only_beside_a_habit(row):
    # It is paragraph (i) with (h) repealed, or the first subparagraph as before.
    assert "/i" in read(row)
    found = read(f"{row} 4")
    assert found.startswith("label `i` at character ") and found.endswith(TWO)
    for clear in ("- i", ", i ii", ": i ii"):
        assert "/g/i" in read(f"1 {TO_G}{clear} 2 4")
    assert "/f/i" in read("1 a b c d e: f: i ii 2 4")


@pytest.mark.parametrize(
    "gap, held, free",
    [
        (
            "1{} 3",
            "2 2. (2) (2)_Fly. 2_Fly. 2:_Fly. 2_kites 2_ 2A 1A_Fly. 2AA",
            "2.5_kites. 2,000_kites. 2%_of_it. 20_kites. 4_kites. b_flat.",
        ),
        (
            "1 a{} c 2",
            "b (b) b. b) (b)_now b_now b_$10 ba (ba)_now ba_now bd (bh)",
            "be_so. bad_ones. (bad_ones). a_kite. d_flat. 2_kites.",
        ),
        (
            "1 a-{} i{} iv 2 4",
            "ii (ii)_now ii_now iia iid (iii)_now",
            "is_so. i_fly. iv_is_so. v_is_so.",
        ),
    ],
)
def test_an_unmarked_label_of_the_gap_refuses_the_row(gap, held, free):
    fill = gap.count("{}") - 1
    for lines, refused in ((held, True), (free, False)):
        for line in lines.split():
            found = read(gap.format(*[""] * fill, f" ~{line}"))
            name = line.strip("(").split("_")[0].rstrip(").:")
            why = f"skips `{name}`, which another line of the row holds"
            assert found.endswith(why) if refused else found.startswith("1 "), line
    # Anywhere in the row, but not a marked label of another list.
    assert "skips `2`" in read("~2 1 3") and "skips `2`" in read("1 3 ~2")
    assert read("1 a c 2 a b").endswith("2 2/a 2/b")


# What stands between < and > is the sign. Without it the same row is read.
SIGNS = """It is a <">kite<">.
It is a <`>kite<`>.
It is a <'>kite<'>.
It is a <\u2018>kite<\u2019>.
It is a <\u201c>kite<\u201d>.
It is a <\u201e>kite<\u201f>.
It is a <\u00ab>kite<\u00bb>.
It is a <\u2039>kite<\u203a>.
It is a <\uff02>kite.
It is a kite.<\u2019>
It is a kite <[or a glider]>.
The board may <insert or >keep an entry.
The board may keep an entry<, also by insertion>.
The board may <replace or >keep an entry.
The <replacement >kite is red.
The board may <substitute or >keep an entry.
It pays <in substitution for >the levy.
The board may <omit or >keep an entry.
An act <or omission >counts.
The levy <is amended and >stops.
The levies <are modified and >stop.
The board <adds or >takes one.
The fee <is added and >is due.
A pilot flies<, adding one kite>.
It applies <as if it were a kite>.
It applies<, as follows>.
A glider is <an example of >a kite.
<EXAMPLES >Kites and gliders.
This <illustrates and >explains it.
The <illustration of a >kite is red.
The <formula for the >levy is due.
A pilot flies<, where it is safe>.
A day <in which a pilot flies >counts.
The <table of the >levies is long.
The <tables of the >levies are long.
The levies <set out below >are due.
It <reads and >applies.
The <text of the >notice is long.
The <wording of the >notice is long.
It has <the following instead of >a kite."""
NO_SIGNS = """The pilot\u2019s kite and the pilots\u2019 kites aren't red.
A suitable kite is ready, whereas the omen is bad.
The board may amend the levies."""


@pytest.mark.parametrize("line", SIGNS.splitlines())
def test_a_row_with_a_habit_and_one_of_the_signs_gives_no_parts(line):
    signed = line.replace("<", "").replace(">", "")
    plain = re.sub("<[^>]*>", "", line)
    # Anywhere in the row, also far from each label.
    for row in ("1 3 ~{} 4", "1 3 4 ~{}", "~{} 1 3 4", "1 ~{} 3 4"):
        for words, read_it in ((signed, False), (plain, True)):
            for far in ("", "It flies so far. " * 60):
                text = f"{far}{words}".replace(" ", "_")
                found = read(row.format(text))
                if read_it:
                    assert found == "1 3 4", words
                else:
                    assert found.endswith("an example, a formula or a table"), words
    # A row without a habit reads as before.
    assert read(f"1 2 ~{signed.replace(' ', '_')} 3") == "1 2 3"


@pytest.mark.parametrize("line", NO_SIGNS.splitlines())
def test_other_words_are_no_signs(line):
    assert read(f"1 3 ~{line.replace(' ', '_')} 4") == "1 3 4"


@pytest.mark.parametrize("line", "Penalty Late_kites Fee_($) It_flies)".split())
def test_a_line_without_a_stop_above_a_label_gives_no_parts(line):
    name = line.replace("_", " ")
    for row, label in (
        ("1 3 ~{} a; b 4", "a"),
        ("1 3- a; ~{} b 4", "b"),
        ("1 3 ~{} 4", "4"),
        ("~{} 1 3", "1"),
        ("1 3 ~It_flies. ~{} 4", "4"),
    ):
        found = read(row.format(line))
        assert found == f"the line `{name}` above label `{label}` has no stop"
    # Words that go on, and the end of the row.
    for ends in (".", ",", ";", ":", ";_or", ";_and", ",_but"):
        assert read(f"1 3 ~{line}{ends} a; b 4") == "1 3 3/a 3/b 4"
    assert read(f"1 3 ~{line} ~It_flies. 4") == read(f"1 3 4 ~{line}") == "1 3 4"
    assert read(f"1 2 ~{line} 3") == "1 2 3"


@pytest.mark.parametrize("label", "7 5A 12AB b bh baa iia xiv A AB".split())
def test_a_bare_label_without_its_mark_gives_no_parts(label):
    for row in ("1 3 ~{} ~It_flies. 4", "~{} ~It_flies. 1 3", "1 3 4 ~It_flies. ~{}"):
        assert read(row.format(label)) == f"the line `{label}` has no mark"
    assert read(f"1 3 4 ~{label}_kites_fly.") == "1 3 4"


# The inputs of the last review. Main gives none of them parts.
@pytest.mark.parametrize(
    "words, labels",
    [
        (
            "After section 8, insert: \u2018The term \u201cpilot\u201d includes,\na\n"
            "a driver; and\nb\nan operator.\u2019",
            4,
        ),
        ("Offence\nPenalty [NZD]\na\nLate filing 50\nb\nNo filing 80", 4),
        (
            f"In the table {'this line ' * 35}the amounts are:\na\nAnnual 50\nb\n"
            "Other 20",
            4,
        ),
        (
            "The board must insert an entry if\u2014\na\nit is late; or\nb\nit is short.",
            4,
        ),
        ("Do this\u2014\na\nPay.\nbh\nFile.\nc\nStop.", 4),
    ],
)
def test_the_rows_of_the_last_review_are_unread(words, labels):
    body = f"1\nPay.\n3\n{words}\n"
    unmarked = [n for n, x in enumerate(LABEL_LINE.findall(body)) if x == "bh"]
    marks = marks_of(body, skip=unmarked)
    assert len(marks.labels) == labels
    assert marked_outline(marks).refusal and not marked_outline(marks).parts
    analysis = analyze(body, [rule(source=f"{NZ}(1), {NZ}(3)")], marks)
    assert asked(analysis) == [] and found(analysis, UNREAD)


def test_only_the_next_level_stands_below_words_that_open_a_list():
    for row in ("1 2: 4", "1 2 ~It_says— ~Levies 4", "1 a- c 2", "1 1AA- 1A 2"):
        assert read(row).endswith(OPENS)
    for row in ("1 a; ~It_says— ~Levies c 2", "1 a- i; ~It_says— ~Levies iii 2"):
        assert read(row).endswith(OPENS)
    for row in ("1 3- 4", "1 3 ~It_says— 4", "1 a- i- A- B 2"):
        assert read(row).endswith(OPENS)
    # Items can end with a colon, and a row without a habit reads as before.
    assert read("1 a: c 2") == "1 1/a 1/c 2"
    assert read("1 2- 3") == "1 2 3"
    # The letters go on below closing words.
    assert read("1 a; b; ~and_is_liable— c; d 2 4") == "1 1/a 1/b 1/c 1/d 2 4"
    # A label without words says nothing about the next one.
    assert read("1 a- i! ii b 3! 4") == "1 1/a 1/a/i 1/a/ii 1/b 3 4"


def test_each_inserted_label_needs_its_mark_beside_a_habit():
    for row, label in (
        ("1 3 ~3A_This_is_new. 4", "3A"),
        ("1 a b ~bc_or_this. c 2 4", "bc"),
        ("1 a b ~(bh)_or_this. c 2 4", "bh"),
        ("1 a- i; ~ia_or_this. ii 2 4", "ia"),
        ("1 a- i- A; ~AA_or_this. B 2", "AA"),
        ("1 a- i- A; ~AH_or_this. B 2", "AH"),
    ):
        assert read(row).endswith(f"comes before `{label}`, which has no mark")
    assert read("1 a- i- A; ~A_kite_or ~AM_radio. B 2").endswith("i/A 1/a/i/B 2")
    assert read("1 2 ~2A_This_is_new. 3") == "1 2 3"


LEAVE_OUT = "Carry a receipt."
FEE = {**rule("Pay $5", name="fee"), "kind": "parameter"}
FEE["versions"] = [{"effective_from": "2020-01-01", "formula": "5"}]
PARAGRAPHS = "".join(f"{letter}\nCarry kite {letter}; or\n" for letter in TO_H.split())


@pytest.mark.parametrize(
    "body, cited, beside",
    [
        (f"1\nPay $5.\n3\n{LEAVE_OUT}\n3A\nLand by night.\n", "(3)", "(3A)"),
        (f"1\nPay $5.\n1AA\n{LEAVE_OUT}\n1A\nFly.\n2\nStop.\n", "(1AA)", "(1A)"),
        (f"1\nDo one:\n{PARAGRAPHS}i\n{LEAVE_OUT}\n2\nStop.\n", "(1)(i)", "(1)(h)"),
        (
            "1\nStop.\n2\nDo this:\na\nat night,\u2014\ni\neach pilot must:\nA\n"
            f"Pay $5; and\nB\n{LEAVE_OUT}\n",
            "(2)(a)(i)(B)",
            "(2)(a)(i)(A)",
        ),
    ],
)
def test_each_part_is_asked_for(body, cited, beside):
    marks = marks_of(body)
    quotes = [line for line in body.splitlines() if len(line) > 3]
    # The module that quotes each part and names the amount has no blocking finding.
    amount = [] if "$5" not in body else [FEE]
    analysis = analyze(body, [rule(*quotes), *amount], marks)
    blocking, _ = checks.partition_by_enforcement(analysis.issues)
    assert blocking == [] and found(analysis, UNREAD) == []
    # Refused: a module that leaves the part out, or cites the part beside it.
    quotes.remove(LEAVE_OUT)
    part = cited.strip("()").replace(")(", "/").lower()
    for source, missing in (("", [part]), (NZ + beside, [part]), (NZ + cited, [])):
        assert asked(analyze(body, [rule(*quotes, source=source)], marks)) == missing
    # Without the marks nothing shows that these are labels, as before.
    assert asked(analyze(body, [rule(*quotes)])) == []


def test_a_line_that_looks_like_a_part_stands_in_for_none():
    body = "1\nPay for one of these:\n(1) a red kite.\n(2) a blue kite.\n"
    rules = [rule(*body.splitlines()[1:], "Stop.")]
    body += "2\nThe board must refund a late fee.\n4\nStop.\n"
    assert asked(analyze(body, rules, marks_of(body))) == ["2"]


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


def test_long_lists_do_not_fail():
    gaps = " ".join(map(str, range(1, 8000, 2)))
    lines = " ".join(f"~{number}_kites_fly." for number in range(8000, 9999))
    assert len(read(f"{gaps} {lines}").split()) == 4000
    numerals = " ".join(_roman(value) for value in range(1, 42) if value != 38)
    assert read(f"1 a- {numerals} 2").endswith(" 1/a/xxxix 1/a/xl 1/a/xli 2")
    letters = " ".join(f"a{chr(97 + n)}" for n in range(26))
    assert read(f"1 a {letters}- i ii 2 4").endswith("1/az/i 1/az/ii 2 4")


@pytest.mark.parametrize(
    "piece",
    ["X. For example, ", "x" + " " * 15, "as  ", "is  ", "the following ", "; ", "ivx"],
)
def test_the_time_grows_with_the_length_and_not_with_its_square(piece):
    def seconds(length):
        text = (piece * (length // len(piece))).rstrip()
        body = f"1\n{text}.\n3\nStop."
        end = len(body) - len("3\nStop.")
        marks = parse_publisher_spans(
            [[0, 1, "label"], [end, end + 1, "label"]], body=body, citation_path=NZ
        )
        times = []
        for _ in range(5):
            start = time.process_time()
            marked_outline(marks)
            times.append(time.process_time() - start)
        return min(times)

    # Eight times the text: about 8 times as long, or 64 times if it grew by the square.
    assert seconds(800_000) < 32 * seconds(100_000) + 0.01


CREDIT = "1\nThe board must allow the credit.\n3\nThe credit is refundable. {}\n"


@pytest.mark.parametrize(
    "words, quotes",
    [
        ("Section 80KW overrides this subsection.", ()),
        ("A claim must be made within the period in section 80KW.", ()),
        ("A claimant must give notice under section 80KW.", ()),
        ("The board pays it under section 80KW.", ("The board pays it under",)),
        ("A claim is made under section 80KW. The claimant must file a return.", ()),
        (
            "A claim is made under section 80KW. The claimant must file a return.",
            ("A claim is made under section 80KW.",),
        ),
        ("\nCompare: 1994 No 166 s 80KW", ()),
        # The inputs of the last review: a stop inside a sentence, and signs left out.
        (
            "A pilot must not land except under para. (b) of section 80KW.",
            ("(b) of section 80KW.",),
        ),
        (
            "A levy is due under section 80KW. The rate is 15%.",
            ("A levy is due under section 80KW. The rate is 15",),
        ),
        ("The grant is X \u2212 Y under section 80KW.", ("Y under section 80KW.",)),
        # A quote over both sentences. The text alone doesn't take it either.
        (
            "The board pays it under section 80KW.",
            ("The credit is refundable. The board pays it under section 80KW.",),
        ),
    ],
)
def test_a_newly_read_row_keeps_each_demand_of_the_text(words, quotes):
    body = CREDIT.format(words)
    marks = marks_of(body)
    allowed = "The board must allow the credit.", "The credit is refundable."
    assert marked_outline(marks).has_a_habit
    for source in ("", f"{NZ}(1), {NZ}(3)"):
        rules = [rule(*allowed, *quotes, source=source)]
        demands = asked(analyze(body, rules))
        assert "satz-80" in demands
        assert set(demands) <= set(asked(analyze(body, rules, marks)))


def test_what_answers_the_text_answers_a_newly_read_row():
    body = CREDIT.format("The board pays it under section 80KW.")
    quotes = "The board must allow the credit.", "The credit is refundable.", "80KW."
    rules = [rule(*quotes)]
    assert asked(analyze(body, rules)) == asked(analyze(body, rules, marks_of(body)))
    assert "satz-80" not in asked(analyze(body, rules))


def test_an_override_in_a_row_without_a_habit_reads_as_before():
    body = CREDIT.format("Section 80KW overrides this subsection.")
    body = body.replace("\n3\n", "\n2\n")
    quotes = "The board must allow the credit.", "The credit is refundable."
    assert asked(analyze(body, [rule(*quotes)], marks_of(body))) == []


@pytest.mark.parametrize(
    "row, label",
    [("1 1AA 1A 1AA 2", "1AA"), ("1 aa a aa 2", "aa"), ("1 aa aa a 2", "aa")],
)
def test_the_second_of_two_equal_labels_is_the_refused_one(row, label):
    body = "".join(f"{word}\nThe kite flies.\n" for word in row.split())
    second = body.index(f"\n{label}\n", body.index(f"\n{label}\n") + 1) + 1
    assert read(row) == f"label `{label}` at character {second} {REPEATED}"
