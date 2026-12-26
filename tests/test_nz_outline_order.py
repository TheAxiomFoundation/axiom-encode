"""Four habits of New Zealand's labels that the outline reads (#2986).

Gaps that repeals leave, 1AA before 1A, paragraph (i) after (h), and capitals below a
small roman numeral. All rows are made up. `test_nz_marked_subsections.py` holds what
the outline read before.
"""

import random
import time

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.publisher_spans import (
    _roman,
    marked_outline,
    parse_publisher_spans,
)
from axiom_encode.reviewed_unit_rows import UnitDutyRows, text_sha256
from tests.test_nz_marked_subsections import (
    NZ,
    UNREAD,
    analyze,
    asked,
    deferral,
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
        (f"{TO_H}! ~[Repealed] i ii 2", None),
        (f"{TO_H}, i- ii 2", None),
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
        f"1 {TO_G}- i ii 2 ~(h)_or_this",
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
            "2.5 2,000 2% 20 4 b",
        ),
        (
            "1 a{} c 2",
            "b (b) b. b) (b)_now b_now b_$10 ba (ba)_now ba_now bd (bh)",
            "be bad (bad a d 2",
        ),
        ("1 a-{} i{} iv 2 4", "ii (ii)_now ii_now iia iid (iii)_now", "is i iv v"),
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


# A slash stands for a new line.
OTHER_TEXT = """After section 9(4), insert:
After section 9(4), insert\u2013
After section 9(4), add:
After section 9(4), add the following:
After subsection (4), insert/the text of the Schedule\u2014
In section 9, the following is added:
Replace section 12 with:/Levies
by replacing paragraph (a) with this:
Subsection (4) is replaced by the following:
by substituting for that amount:
Section 9 applies as if it contained the following new subsection:
In section 9, the following new paragraphs are added\u2014
Section 9 has the following schedule:
Section 9 is amended as follows:
Section 9 is amended to say:
Section 9 is modified to read as follows:
Section 9 applies as if it read:
Section 9 reads\u2014
Section 9 is treated as reading:
by inserting, after section 9 of the Fees Act 1990 and above section 10, the words:
Example
Worked example
Examples: two kites
Example 1\u2014Kites
Example of a late claim
Example of a late claim:
Examples of late claims
Example 2 of a late claim
Example. A kite is late if it lands by night.
EXAMPLE
The following is an example of a late claim:
The following is an example of a late claim.
This example shows a late claim.
The following example shows a late claim.
For example, a claim may be late because\u2014
The board may take it. For example, a claim may be late because\u2014
By way of illustration, a claim may be late because\u2014
Illustration
Section 9 is replaced by the following: \u201c
Section 9 is replaced by the following: \u201cThe notice must be
Section 9 is replaced by the following:\u201cThe notice must be\u2014
Subsection (2) of section 9 is replaced with this wording.
The following subsections are inserted after section 9(3).
In section 9(2): \u2018kite\u2019 is replaced by the following:
Section 9(2) is replaced by the following: a notice is valid if it is
Section 9 applies as if it were worded as follows.
A new section is substituted.
In section 9(2): \u2018kite\u2019 is to be worded:
The board knows these examples of late claims:
After section 9(4), insert: \u201cThe notice must be
After section 9(4), insert: \u2018The notice must be
After section 9(4), insert: "The notice must be
After section 9(4), insert: 'The notice must be
Subsection (2) is replaced with these words.
An example is a claim made by a pilot who was ill.
A new section is added.
Articles 4 and 5 of the treaty are set out below.
Articles 4 and 5 of the treaty are set out below:
Section 9 applies as if subsection (2) provided that\u2014
Section 9 applies as if subsection (2) said\u2014
Section 9 applies as if subsection (2) stated:
Section 9 applies as if subsection (2) required that\u2014
Section 9 applies as if the following were its subsection (2):
Section 9 applies with the following in place of subsection (2):
Section 9 applies with the following instead of subsection (2):
Section 9 applies as if subsection (2) were worded as follows:
Section 9 applies as if subsection (2) were worded\u2014
Section 9 applies as if it were written\u2014
Section 9 applies as if it provided:
Section 9 applies as if it contained these words:
Section 9 has effect as follows:
Subsection (2) has effect as follows:
Paragraph (a) has effect as follows:
Clause 7 has effect as follows:
Part A has effect as follows:
Regulation 5 has effect as follows:
Rule 5 has effect as follows:
Article 5 has effect as follows:
Schedule 4 has effect as follows:
Section 9 has effect with this new wording, the following wording:
Section 9 has effect with the following words:
Section 9 has effect with the following text:"""
OWN_TEXT = """The levy is found by adding these amounts:
In addition to the duties of section 9,\u2014
The following sections do not apply to a kite school:
In this section, the following definitions apply:
A levy may be paid in substitution for another levy if\u2014
A levy may be amended by the board if\u2014
The levy on a replacement kite is found by this:
The board may insert a date./It must do this:
The board may insert a date;/or do this:
The levy is added to this:/the rate of section 9:
The levy is added to this\u2014/the rate of section 9:
The board may insert a date.
Gliders are examples of kites.
A kite is, for example, one of these:
In this section, the rates are as follows:
In this Part the rates are as follows:
Section 9 applies as if\u2014
The levy is \u201cadded\u201d to these amounts:
The board may insert a notice: \u201cStop\u201d with the date.
Section 9 applies as if the person were required to\u2014
The levy is added to the fee.
The late fee is added to the levy under section 9.
The interest worked out under section 9 is added to the levy.
The fee in part 2 of the form is replaced each year.
The kinds of kite are set out below:
The board may refund a fee. For example, it may refund a late fee.
The board must keep an example of each kite."""


@pytest.mark.parametrize(
    "words",
    [
        *OTHER_TEXT.splitlines(),
        *(
            f"by adding the new {word}:"
            for word in "section subsections paragraph clause part Schedule definition".split()
        ),
    ],
)
def test_no_label_below_other_text_belongs_to_a_row_with_a_habit(words):
    line = "~" + words.replace(" ", "_").replace("/", " ~")
    for row in (f"1 1AA 1A 2 {line} 3", f"1 1AA 1A 2 {line}_ 3", f"{line} 1 3"):
        assert read(row).endswith("can be of other text")
    # A row without a habit reads as before, and other text can end the row.
    assert read(f"1 2 {line} 3") == "1 2 3"
    assert read(f"1 3 {line}") == "1 3"


@pytest.mark.parametrize("words", OWN_TEXT.splitlines())
def test_a_line_of_the_section_itself_opens_no_other_text(words):
    line = "~" + words.replace(" ", "_").replace("/", " ~")
    assert read(f"1 1AA 1A 2, {line} a; b 3") == "1 1AA 1A 2 2/a 2/b 3"


def test_capitals_and_words_of_two_parts_beside_other_text():
    assert read("1 a- i! ~by_inserting: A; B 2").endswith("can be of other text")
    assert read("1 a- i! ~in_any_case: A; B 2") == "1 1/a 1/a/i 1/a/i/A 1/a/i/B 2"
    # The words of (a) and (b) are no sentence.
    assert "3 3/a 3/b 3/b/i" in read("1 3- a, ~insert_a_date, b- i; ii 4")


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
        ("1 a b ~bc c 2 4", "bc"),
        ("1 a b ~(bh)_or_this c 2 4", "bh"),
        ("1 a- i; ~ia_or_this ii 2 4", "ia"),
        ("1 a- i- A; ~AA B 2", "AA"),
        ("1 a- i- A; ~AH_or_this B 2", "AH"),
    ):
        assert read(row).endswith(f"comes before `{label}`, which has no mark")
    assert read("1 a- i- A; ~A_kite_or ~AM_radio B 2").endswith("i/A 1/a/i/B 2")
    assert read("1 2 ~2A_This_is_new. 3") == "1 2 3"


LEAVE_OUT = "Carry a receipt."
PARAGRAPHS = "".join(f"{letter}\nCarry kite {letter}; or\n" for letter in TO_H.split())


@pytest.mark.parametrize(
    "body, cited, beside",
    [
        (f"1\nPay $5.\n3\n{LEAVE_OUT}\n3A\nLand by night.\n", "(3)", "(3A)"),
        (f"1\nPay $5.\n1AA\n{LEAVE_OUT}\n1A\nFly.\n2\nStop.\n", "(1AA)", "(1A)"),
        (f"1\nDo one:\n{PARAGRAPHS}i\n{LEAVE_OUT}\n2\nStop.\n", "(1)(i)", "(1)(h)"),
        (
            "1\nStop.\n2\nDo this:\na\nif it is dark,\u2014\ni\neach pilot must:\nA\n"
            f"Pay $5; and\nB\n{LEAVE_OUT}\n",
            "(2)(a)(i)(B)",
            "(2)(a)(i)(A)",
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


def deferred(body, path, rules):
    """What is asked for if a reviewed row proves the deferral of a part of the text."""

    labels = tuple(path.split("/"))
    parts = sc.recognize_source_structure(body.strip(), corpus_citation_path=NZ)
    (text,) = [part.text for part in parts if part.path == labels]
    rows = UnitDutyRows(NZ, {labels: frozenset({text_sha256(text)})})
    later = [deferral("The board keeps this list. It states no rule.", path)]
    return asked(analyze(body, rules, marks_of(body), later, reviewed_duty_rows=rows))


def test_a_deferral_that_the_text_alone_proves_counts_for_that_part():
    capitals = "A\na red receipt; or\nB\na blue card; and\n"
    body = (
        "1\nA pilot must do this:\na\nat night,\u2014\ni\ncarry one of these:\n"
        f"{capitals}ii\nland first.\n2\nThe board must keep a list of kites.\n"
    )
    quotes = [x for x in body.splitlines() if len(x) > 3 and "board" not in x]
    # The marks ask for each other part. The text alone takes (i) and (A) for one.
    for left_out, missing in (
        ("", []),
        ("a blue card; and", ["1/a/i/b"]),
        ("carry one of these:", ["1/a/i"]),
    ):
        rules = [rule(*(quote for quote in quotes if quote != left_out))]
        assert deferred(body, "2", rules) == missing
    # The deferral of (i) covers the capitals below it.
    rest = [x for x in quotes if x not in capitals and x != "carry one of these:"]
    rules = [rule(*rest, "The board must keep a list of kites.")]
    assert deferred(body, "1/a/i", rules) == []
    # A row without a habit reads as before.
    plain = body.replace(capitals, "")
    rules = [rule(*(quote for quote in quotes if quote not in capitals))]
    assert deferred(plain, "2", rules) == ["2"]


def test_a_line_that_looks_like_a_part_stands_in_for_none():
    body = "1\nPay for one of these:\n(1) a red kite.\n(2) a blue kite.\n"
    rules = [rule(*body.splitlines()[1:], "Stop.")]
    body += "2\nThe board must refund a late fee.\n4\nStop.\n"
    assert asked(analyze(body, rules, marks_of(body))) == ["2"]
    assert deferred(body, "2", rules) == ["2"]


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
    assert read("1 ~" + "The_new_section_is_added_to_it,_" * 9000 + " 3") == "1 3"
    assert time.perf_counter() - start < 1
    numerals = " ".join(_roman(value) for value in range(1, 42) if value != 38)
    assert read(f"1 a- {numerals} 2").endswith(" 1/a/xxxix 1/a/xl 1/a/xli 2")
    letters = " ".join(f"a{chr(97 + n)}" for n in range(26))
    assert read(f"1 a {letters}- i ii 2 4").endswith("1/az/i 1/az/ii 2 4")


def test_lines_with_many_blanks_are_fast():
    start = time.perf_counter()
    assert read("1 " + f"~x{'_' * 298}. " * 60 + "3") == "1 3"
    assert time.perf_counter() - start < 1


CREDIT = "1\nThe board must allow the credit.\n3\nThe credit is refundable. {}\n"


@pytest.mark.parametrize(
    "override",
    [
        "Section 80KW overrides this subsection.",
        "This subsection is overridden by section 80KW.",
        "Section 80KW applies despite this subsection.",
        "Despite section 80KW, the board pays it.",
        "Section 80KW applies instead of this subsection.",
        "Section 80KW applies in place of this subsection.",
        "If they differ, section 80KW prevails.",
        "This subsection is subject to section 80KW.",
        "This subsection does not apply if section 80KW applies.",
        "Subsections (1) and (3) do not apply to a credit of section 80KW.",
        "Section 80KW shall not apply to it.",
        "Section 80KW is not to apply to it.",
        "Section 80KW takes precedence over this subsection.",
        "Section 80KW has priority over this subsection.",
        "The rule of section 80KW is an overriding one.",
        "No credit is refundable for an amount of section 80KW.",
        "A person of section 80KW is not entitled to it.",
        "It isn't paid under section 80KW.",
        "It cannot be paid under section 80KW.",
        "It is paid only under section 80KW.",
        "It is nil under section 80KW.",
        "Section 80KW modifies this subsection.",
        "Section 80KW limits this subsection.",
        "Section 80KW supersedes this subsection.",
        "Section 80KW applies to the exclusion of this subsection.",
        "It applies in any case other than one of section 80KW.",
        "It is reduced by an amount of section 80KW.",
        "It ceases to apply under section 80KW.",
        "Notwithstanding section 80KW, the board pays it.",
        # The words stand behind a stop that ends no sentence, or in a lead-in.
        "This subsection is subject to r. 4 and section 80KW.",
        "The following override this subsection:\na\nthe rules; and\nb\nsection 80KW.",
    ],
)
def test_an_override_by_another_section_keeps_its_demand(override):
    body = CREDIT.format(override)
    marks = marks_of(body)
    assert marked_outline(marks).has_a_habit
    allowed = "The board must allow the credit.", "The credit is refundable."
    lines = [line for line in override.splitlines() if len(line) > 1]
    # The module that leaves the override out, and two that quote only a part of it.
    for quotes in ((), ("section 80KW",), ("Section 80KW",)):
        assert "satz-80" in asked(analyze(body, [rule(*allowed, *quotes)], marks))
    # The module that states it, sentence by sentence and in one quote.
    assert asked(analyze(body, [rule(*allowed, *lines)], marks)) == []
    if len(lines) == 1:
        whole = f"The credit is refundable. {override}"
        assert asked(analyze(body, [rule(allowed[0], whole)], marks)) == []


@pytest.mark.parametrize(
    "sentence",
    [
        "A claim must be made within the period specified in section 80KW.",
        "A claimant must give notice under section 80KW.",
        "The Commissioner must recover any overpayment under section 80KW.",
        "Section 80KW excludes this credit.",
    ],
)
def test_a_marked_reference_keeps_the_demand_until_quoted(sentence):
    first = "The Commissioner must allow the credit."
    second = "The credit is refundable."
    body = f"1\n{first}\n3\n{second} {sentence}\n"
    at = body.index("80KW")
    marks = marks_of(body, extra=[[at, at + 4, "intref"]])
    assert asked(analyze(body, [rule(first, second)], marks)) == ["satz-80"]
    assert asked(analyze(body, [rule(first, second, sentence)], marks)) == []


REFERENCE = "A claim is made under section 80KW."


@pytest.mark.parametrize(
    "following",
    [
        "The claimant must file a return.",
        "The claimant must file it within 20 working days.",
        "A person who lives overseas must not claim it.",
        "The claimant must pay $50.",
        "No credit is paid to a person who lives overseas.",
        "The claimant must file a return, or loses the credit",
    ],
)
def test_words_behind_a_reference_keep_its_demand_until_quoted(following):
    body = CREDIT.format(f"{REFERENCE} {following}")
    allowed = "The board must allow the credit."
    whole = f"The credit is refundable. {REFERENCE} {following}"
    most = whole.rsplit(" ", 1)[0]
    # Left out, and quoted but for the last word.
    for quotes in (("The credit is refundable.", REFERENCE), (most,)):
        analysis = analyze(body, [rule(allowed, *quotes)], marks_of(body))
        assert asked(analysis) == ["satz-80"]
    for quotes in (("The credit is refundable.", REFERENCE, following), (whole,)):
        assert asked(analyze(body, [rule(allowed, *quotes)], marks_of(body))) == []


def test_words_behind_a_reference_end_with_its_subsection():
    duty = "The claimant must file a return."
    body = CREDIT.format(f"{REFERENCE} {duty}") + "4\nThe claimant must pay the levy.\n"
    for quotes, source, missing in (
        # The marks ask for (4) by itself, and a citation answers them.
        ((REFERENCE, duty), "", ["4"]),
        ((f"{REFERENCE} {duty}",), f"{NZ}(4)", []),
        ((REFERENCE,), f"{NZ}(4)", ["satz-80"]),
    ):
        rules = [rule("The board must allow the credit.", *quotes, source=source)]
        assert asked(analyze(body, rules, marks_of(body))) == missing
    # Citations of the paragraphs don't answer for the words above them.
    body = CREDIT.format(f"{REFERENCE} A pilot must\u2014\na\nfile it; and\nb\npay.")
    rules = [rule("The board must allow the credit.", REFERENCE, source=f"{NZ}(3)(a)")]
    assert asked(analyze(body, rules, marks_of(body))) == ["satz-80", "3/b"]
    # Words behind a second section number count too. The other quote answers for (90).
    second = "Notice is given under section 90AB. The claimant must pay the levy."
    body = CREDIT.format(f"{REFERENCE} {second}")
    for quotes, missing in (
        ((f"{REFERENCE} Notice is given under section", "90AB. The claimant"), True),
        ((f"{REFERENCE} {second}",), False),
    ):
        rules = [rule("The board must allow the credit.", *quotes)]
        assert asked(analyze(body, rules, marks_of(body))) == ["satz-80"] * missing
    # The sentence counts to its end, also if another section number stands in it.
    body = CREDIT.format("Section 80KW and section 90AB do not apply to it.")
    rules = [rule("The board must allow the credit.", "Section 80KW and section")]
    assert asked(analyze(body, rules, marks_of(body))) == ["satz-80", "satz-90"]


def test_each_word_of_an_override_has_to_be_quoted():
    body = CREDIT.format(
        "For a kite that is late, section 80KW overrides this subsection."
    )
    for quote, missing in (
        ("section 80KW overrides this subsection.", ["satz-80"]),
        ("late, section 80KW overrides this subsection.", ["satz-80"]),
        ("For a kite that is late, section 80KW", ["satz-80"]),
        ("For a kite that is late, section 80KW overrides", ["satz-80"]),
        ("For a kite that is late, section 80KW overrides this subsection.", []),
    ):
        rules = [rule("The board must allow the credit.", quote)]
        assert asked(analyze(body, rules, marks_of(body))) == missing
    # The words that limit don't answer for the section, and a quote that the row
    # prints twice names no place.
    first = "This subsection is subject to section 80KW."
    body = CREDIT.format(f"{first} The board pays it under section 80KW.")
    for quotes, missing in (
        (("This subsection is subject to",), ["satz-80"]),
        (("This subsection is subject to", "section 80KW"), ["satz-80"]),
        ((first,), ["satz-80"]),
    ):
        rules = [rule("The board must allow the credit.", *quotes)]
        assert asked(analyze(body, rules, marks_of(body))) == missing


@pytest.mark.parametrize(
    "words",
    [
        "The board pays it under section 80KW.",
        # The override is of another sentence.
        "The board pays it under section 80KW. It overrides no rule.",
        "It overrides no rule. The board pays it under section 80KW.",
        # A note of the publisher.
        "\nCompare: 1994 No 166 s 80KW",
    ],
)
def test_an_unquoted_reference_keeps_its_demand_even_without_an_override(words):
    body = CREDIT.format(words)
    quotes = "The board must allow the credit.", "The credit is refundable."
    assert asked(analyze(body, [rule(*quotes)], marks_of(body))) == ["satz-80"]


def test_each_section_of_an_override_has_to_be_quoted():
    body = CREDIT.format("Section 80KW and section 90AB do not apply to it.")
    for quote, missing in (
        ("90AB do not apply to it.", ["satz-80"]),
        ("Section 80KW and section 90AB do not apply to it.", []),
    ):
        rules = [rule("The board must allow the credit.", quote)]
        assert asked(analyze(body, rules, marks_of(body))) == missing


def test_subsection_citations_leave_references_in_text_and_headings_unquoted():
    for body in (
        "1\nThis section does not apply to kites\n3\nThe board pays it under section "
        "80KW.\n",
        "Relationship with section 80KW\n1\nThis section does not apply to kites.\n3\n"
        "Stop.\n",
    ):
        rules = [rule(source=f"{NZ}(1), {NZ}(3)")]
        assert asked(analyze(body, rules, marks_of(body))) == ["satz-80"]


def test_an_override_in_a_row_without_a_habit_reads_as_before():
    body = CREDIT.format("Section 80KW overrides this subsection.")
    body = body.replace("\n3\n", "\n2\n")
    quotes = "The board must allow the credit.", "The credit is refundable."
    assert asked(analyze(body, [rule(*quotes)], marks_of(body))) == []


@pytest.mark.parametrize(
    "body, quotes",
    [
        (
            "1\nThe credit is refundable.\n3\nThe Commissioner may extend the time "
            "for payment.\nThe following is an illustration of the discretion:\n"
            "a\na flood delays payment; or\nb\nthe bank is closed.\n",
            (),
        ),
        (
            "1\nA claim must be filed electronically.\n3\nThe Commissioner may accept a "
            "late claim.\nExample of a late claim\nA claim may be late because—\na\nthe "
            "applicant was ill; or\nb\nthe applicant was overseas.\n",
            (
                "A claim must be filed electronically.",
                "The Commissioner may accept a late claim.",
            ),
        ),
        (
            "1\nA notice must be signed.\n3\nSection 9 applies as if subsection (2) were "
            "worded as follows:\na\nthe notice must be in writing; and\nb\nthe notice "
            "must be dated.\n",
            ("A notice must be signed.",),
        ),
    ],
)
def test_examples_and_quoted_wording_are_no_paragraphs(body, quotes):
    rules = [rule(*quotes, source=f"{NZ}(1), {NZ}(3)")]
    analysis = analyze(body, rules, marks_of(body))
    assert asked(analysis) == []
    (unread,) = found(analysis, UNREAD)
    assert "can be of other text" in str(unread)


@pytest.mark.parametrize(
    "intro",
    [
        "The amount is calculated using the formula—\na + b\nwhere—",
        "where—",
        "The total is defined below, in which—",
        "where,—",
        "in which, —",
        "The amount is found by the formula—",
        "a + b",
        "The total is a + b, as follows:",
    ],
)
def test_formula_operands_are_no_paragraphs(intro):
    body = (
        f"1\nA notice must be given.\n3\n{intro}\na\nis the annual charge\n"
        "b\nis the late payment fee.\n"
    )
    analysis = analyze(body, [rule(source=f"{NZ}(1), {NZ}(3)")], marks_of(body))
    assert asked(analysis) == []
    assert found(analysis, UNREAD)


YEARLY = "\nEach fee is for one year."


@pytest.mark.parametrize(
    "heading",
    [
        "The following table sets out the fees:\nLicence type    Fee",
        "The following table sets out the penalties:\nOffence\nPenalty",
        "The fees are in this table:",
        # The line right above the first row has no stop.
        "Offence\nPenalty",
        "Column 1\nColumn 2",
        "Licence\nLevy ($)",
        # Two columns on one line, a column of fees, and a title of both.
        f"Licence    Levy{YEARLY}",
        f"Licence\tLevy{YEARLY}",
        f"Licence | Levy{YEARLY}",
        f"Kite\nFee ($){YEARLY}",
        "Licence type and yearly fee:",
    ],
)
def test_table_rows_are_no_paragraphs(heading):
    body = (
        f"1\nA notice must be given.\n3\n{heading}\na\nAnnual $50\nb\nTemporary $20\n"
    )
    analysis = analyze(body, [rule(source=f"{NZ}(1), {NZ}(3)")], marks_of(body))
    assert asked(analysis) == []
    assert found(analysis, UNREAD)


def test_each_known_word_of_a_table_heading_counts():
    lines = [f"{word}_and_rate:" for word in "Item Description Class Type".split()]
    lines += [f"{word}_and_rate:" for word in ("Licence", "Category")]
    for word in ("fee", "amount", "rate"):
        lines += [f"Class_and_{word}:", f"{word.title()} ~Each_is_yearly."]
    for line in lines:
        assert read(f"1 3 ~{line} a; b 4").endswith("can be of other text"), line


def test_words_that_open_a_list_are_no_table_heading():
    for line in ("In_the_formula,—", "A_kite_is_suitable_if—", "A_pilot,_if_asked,"):
        assert read(f"1 3 ~{line} a; b 4") == "1 3 3/a 3/b 4"
    for row in ("1 3: a; b 4", "1 3 a; b 4", "1 ~Levies 3! a; b 4"):
        assert read(row) == "1 3 3/a 3/b 4"
    for row in ("1 aa; a; b 3", "1 aa! ~[Repealed] a; b 3"):
        assert read(row) == "1 1/aa 1/a 1/b 3"
    # Only a and A can be the first row below a heading of columns.
    assert read("1 a; ~Levies b 3") == "1 1/a 1/b 3"
    names = " ".join(f"{letter}! ~Kites" for letter in f"{TO_H} i j".split())
    assert read(f"1! ~These: {names} 3").endswith("1/i 1/j 3")
    for row in ("1 3 ~Levies a; b 4", "1 a- i! ~Levies A; B 3"):
        assert read(row).endswith("below `Levies` can be of other text")
    # A row without a habit reads as before.
    assert read("1 2 ~Levies a; b 3") == "1 2 2/a 2/b 3"
    # These open real lists too, and nothing tells them from a formula or a table.
    for line in ("A_tax_year_in_which—", "Licence_holders_must_pay_the_fee_if—"):
        assert read(f"1 3 ~{line} a; b 4").endswith("can be of other text")


def test_a_repealed_item_with_words_behind_it_gives_no_parts():
    row = (
        "1\nA person who—\na\nknowingly makes a false statement; or\nb\n{}\n3\n"
        "The offence is punishable by a fine.\n"
    )
    rules = [rule(source=f"{NZ}(1), {NZ}(1)(a), {NZ}(3)")]
    for words, refused in (
        ("[Repealed]\ncommits an offence.", True),
        ("[Revoked]\ncommits an offence.", True),
        # Without a stop these words look like a heading.
        ("[Repealed]\ncommits an offence", True),
        ("[Repealed] commits an offence.", True),
        ("[Expired]\ncommits an offence.", True),
        ("(repealed)\ncommits an offence.", True),
        ("[Repealed on 1 May 2020]\ncommits an offence.", True),
        ("[Repealed]", False),
        ("[Repealed]\nSection 8(1)(b): repealed, on 1 May 2020, by section 4.", False),
    ):
        body = row.format(words)
        analysis = analyze(body, rules, marks_of(body))
        assert asked(analysis) == []
        issues = found(analysis, UNREAD)
        assert len(issues) == refused, words
        if refused:
            at = body.index(f"b\n{words[0]}")
            assert f"label `b` at character {at} is repealed, but" in str(issues[0])
    # The last item of the row, and a whole subsection.
    for body, label in (
        ("1\nStop.\n3\nA pilot who—\na\nflies; or\nb\n[Repealed]\npays.\n", "b"),
        ("1\nStop.\n3\n[Repealed]\nA pilot must pay.\n4\nLand.\n", "3"),
    ):
        analysis = analyze(body, [rule(source=NZ + "(1)")], marks_of(body))
        assert f"label `{label}`" in str(*found(analysis, UNREAD))
    # A heading of the next subsection can follow a repealed one.
    body = "1\nStop.\n3\n[Repealed]\nLate kites\n4\nLand.\n"
    analysis = analyze(body, [rule("Stop.", "Land.")], marks_of(body))
    assert asked(analysis) == found(analysis, UNREAD) == []
    # A row without a habit reads as before.
    body = row.format("[Repealed]\ncommits an offence.").replace("\n3\n", "\n2\n")
    assert asked(analyze(body, [rule(source=NZ + "(2)")], marks_of(body)))[-1] == "1/b"


@pytest.mark.parametrize(
    "row, label",
    [("1 1AA 1A 1AA 2", "1AA"), ("1 aa a aa 2", "aa"), ("1 aa aa a 2", "aa")],
)
def test_the_second_of_two_equal_labels_is_the_refused_one(row, label):
    body = "".join(f"{word}\nThe kite flies.\n" for word in row.split())
    second = body.index(f"\n{label}\n", body.index(f"\n{label}\n") + 1) + 1
    assert read(row) == f"label `{label}` at character {second} {REPEATED}"


def test_a_deferral_in_the_text_counts_with_blanks_ahead_of_its_label():
    body = (
        "1\nA pilot must do this:\na\nat night,\u2014\ni\ncarry one of these:\n"
        "A\na red receipt; or\nB\na blue card; and\nii\nland first.\n"
        "  2\nThe board must keep a list of kites.\n"
    )
    quotes = [x for x in body.splitlines() if len(x) > 3 and "board" not in x]
    assert deferred(body, "2", [rule(*quotes)]) == []
