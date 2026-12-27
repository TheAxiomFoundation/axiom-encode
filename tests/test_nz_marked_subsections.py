"""New Zealand's numbered subsections, read from the publisher's label marks.

All laws and modules here are made up, but for two sentences of section ME 1 of
the Income Tax Act 2007 that issue #2879 quotes.
"""

import random
import re
from collections import Counter

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.harness import publisher_spans
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import marked_outline, parse_publisher_spans
from tests.scaling import assert_linear_growth, lowest_work

NZ = "nz/statute/kites/section/8"
TARGET = "nz:statutes/kites/section/8"
STRUCTURE = "complete-source-unit:structure/branch-unencoded"
UNREAD = "complete-source-unit:structure/marked-labels-unread"
IMPRECISE = "complete-source-unit:deferral/reason-imprecise"

LAW = """1
The kite levy is calculated using the formula—
full levy × weeks flown ÷ 52.
2
A pilot must carry the receipt for the kite levy on board.
"""
FIRST = "The kite levy is calculated using the formula"
SECOND = "A pilot must carry the receipt for the kite levy on board."
FILING = """1
The kite levy is calculated using the formula.
2
The pilot must file a federal return copy.
"""
PRECISE = (
    f"{NZ}(2) cannot be encoded until the runtime has a document-filing "
    "capability for the required federal return copy."
)
LABEL_LINE = re.compile(
    r"^[^\S\r\n]*([0-9]+[A-Z]*|[a-z]{1,5}|[A-Z])[^\S\r\n]*\r?$", re.MULTILINE
)


def marks_of(body, *, skip=(), extra=()):
    """Mark every line that holds only a label, but for the ``skip``-th ones."""

    spans = [
        [match.start(1), match.end(1), "label"]
        for index, match in enumerate(LABEL_LINE.finditer(body))
        if index not in skip
    ]
    return parse_publisher_spans(sorted([*spans, *extra]), body=body, citation_path=NZ)


def rule(*excerpts, source="", name="kite_levy"):
    return {
        "name": name,
        "kind": "derived",
        "entity": "Pilot",
        "dtype": "Money",
        "period": "Year",
        "source": source,
        "versions": [{"effective_from": "2020-01-01", "formula": "full_levy"}],
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": NZ, "excerpt": excerpt},
                    }
                    for excerpt in excerpts
                ]
            }
        },
    }


def deferral(reason, path="2"):
    return {"output": f"{TARGET}/{path}#receipt", "reason": reason}


# With a case, the checks of the companion tests run too.
CASES = (
    {
        "name": "A kite flies",
        "period": "2021",
        "input": {"full_levy": 40},
        "output": {"kite_levy": 40, "rule_0": 40},
    },
)


def analyze(body, rules=(), marks=None, deferred=(), citation=NZ, cases=CASES):
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"deferred_outputs": list(deferred)} if deferred else {},
            "rules": list(rules),
        },
        allow_unicode=True,
    )
    return sc.analyze_complete_source_unit(
        content,
        body,
        corpus_citation_path=citation,
        publisher_spans=marks,
        test_cases=list(cases),
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )


def found(analysis, check):
    return [issue for issue in analysis.issues if getattr(issue, "check", "") == check]


def asked(analysis):
    """The parts that the structure check asks for, as `2/a`."""

    return [issue.subject.branch for issue in found(analysis, STRUCTURE)]


def paths(body, **options):
    outline = marked_outline(marks_of(body, **options))
    assert not outline.parts or not outline.refusal
    return ["/".join(part.path) for part in outline.parts]


def refusal(body, **options):
    """Why the row has no parts, after checking what the whole check makes of it."""

    marks = marks_of(body, **options)
    outline = marked_outline(marks)
    assert outline.parts == ()
    before, after = _before_and_after(body, [rule("kite")], marks)
    extra = found(after, UNREAD)
    assert [i for i in after.issues if i not in extra] == list(before.issues)
    assert len(extra) == 1 and outline.refusal in extra[0]
    return outline.refusal


def _before_and_after(body, rules, marks, deferred=()):
    """The findings on main and those of this version, from the same marks."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sc, "_marked_structure", lambda *a, **k: sc._StructureReading())
        before = analyze(body, rules, marks, deferred)
    return before, analyze(body, rules, marks, deferred)


# --- what the check asks for -------------------------------------------------


def test_a_skipped_subsection_is_refused_like_a_bracketed_one():
    bracketed = LAW.replace("1\n", "(1) ", 1).replace("\n2\n", "\n(2) ")
    (expected,) = found(analyze(bracketed, [rule(FIRST)]), STRUCTURE)
    (issue,) = found(analyze(LAW, [rule(FIRST)], marks_of(LAW)), STRUCTURE)
    assert str(issue) == str(expected)
    assert "Source branch (2) at nz/statute/kites/section/8(2)" in issue
    assert (issue.subject.branch, issue.subject.clause) == (
        expected.subject.branch,
        expected.subject.clause,
    )
    assert (issue.expected, issue.found) == (expected.expected, expected.found)
    # The finding that main doesn't have.
    assert asked(analyze(LAW, [rule(FIRST)])) == []


def test_nested_parts_read_like_bracketed_ones():
    text = "1\nA levy is due if the kite—\na\nis red; or\nb\nhas a tail that—\ni\nis long; or\nii\nis blue.\n2\nPay it.\n"
    bracketed = re.sub(r"(?m)^(1|2|a|b|i|ii)\n", r"(\1) ", text)
    for rules in ([rule("Pay it.")], [rule("is long", "is blue", "is red")]):
        expected = found(analyze(bracketed, rules), STRUCTURE)
        issues = found(analyze(text, rules, marks_of(text)), STRUCTURE)
        assert [i.subject.branch for i in issues] == [
            i.subject.branch for i in expected
        ]
        assert [i.subject.clause for i in issues] == [
            i.subject.clause for i in expected
        ]
        # Offsets and quoted labels differ, since the texts do.
        assert [i.split("Exact parent")[0] for i in issues] == [
            i.split("Exact parent")[0] for i in expected
        ]


@pytest.mark.parametrize(
    "rules, missing",
    [
        ([rule(FIRST, SECOND)], []),
        ([rule(FIRST), rule(source=f"{NZ}(2)", name="receipt")], []),
        ([rule(SECOND)], ["1"]),
        ([rule(FIRST, "the kite levy on board")], []),
        # One excerpt over both, with and without the first label.
        ([rule(LAW.strip())], []),
        ([rule("weeks flown ÷ 52.\n2\nA pilot must")], []),
        # An excerpt that reaches the label of (2) and no word of it.
        ([rule("weeks flown ÷ 52.\n2")], ["2"]),
        ([rule("1\nThe kite levy is calculated")], ["2"]),
        # A label is no excerpt, and a quote with a label left out isn't verbatim.
        ([rule(FIRST, "2")], ["2"]),
        ([rule("÷ 52. A pilot must carry")], ["1", "2"]),
        ([rule("Nothing like this.")], ["1", "2"]),
        ([rule(source=NZ)], ["1", "2"]),
    ],
)
def test_what_covers_a_part(rules, missing):
    assert asked(analyze(LAW, rules, marks_of(LAW))) == missing


def test_a_share_needs_a_whole_word():
    body = "1\nPay.\n2\nCarry a receipt.\n"
    marks = marks_of(body)
    for quote in ("Pay.\n2\nC", "Pay.\n2\nCarr"):
        assert asked(analyze(body, [rule(quote)], marks)) == ["2"]
    assert asked(analyze(body, [rule("Pay.\n2\nCarry")], marks)) == []
    assert asked(analyze(body, [rule("ay.\n2\nCarry a")], marks)) == ["1"]
    # Nor does a fragment count as an excerpt of its own. A short word does.
    for quote in ("C", "eceip", "y a"):
        missing = [] if quote == "y a" else ["2"]
        assert asked(analyze(body, [rule("Pay.", quote)], marks)) == missing
    assert asked(analyze(body, [rule("Pay.", "a")], marks)) == []
    # Whole words count beside a fragment.
    assert asked(analyze(body, [rule("Pay.", "Carry a rec")], marks)) == []
    # A macron that is a character of its own ends no word.
    body = "1\nPay.\n2\nMa\u0304ori pilots must file.\n"
    marks = marks_of(body)
    for quote in ("Ma", "Ma\u0304", "ori", "\u0304ori"):
        assert asked(analyze(body, [rule("Pay.", quote)], marks)) == ["2"]
    assert asked(analyze(body, [rule("Pay.\n2\nMa")], marks)) == ["2"]
    assert asked(analyze(body, [rule("Pay.", "Ma\u0304ori")], marks)) == []


@pytest.mark.parametrize(
    "suffix, missing",
    [
        ("(2)", []),
        ("/2", []),
        ("(2), as amended", []),
        ("(2).", []),
        ("/2#receipt", []),
        ("(2)xyz", ["2"]),
        ("(2)_x", ["2"]),
        ("(2)(a)xyz", ["2"]),
        ("/2_x", ["2"]),
        ("(2)\u0101", ["2"]),
        ("(2)(a_b)", ["2"]),
        ("(2)/a", ["2"]),
        ("(2)\u2013(3)", ["2"]),
        ("(1);" + NZ + "(2)", []),
        # "§ 8(2)" can be of any law.
        ("(1), \u00a7 8(2)", ["2"]),
        ("(1); \u00a7 9 Absatz 2 EStG", ["2"]),
        ("; \u00a7 9 Absatz 2 EStG", ["2"]),
        (" Absatz 2 EStG", ["2"]),
        (" Absatz 2", []),
        (" [Absatz 2]; \u00a7 9 EStG", []),
        ("(2) [Absatz 2]", []),
        ("(1), \u00a7 (other)8(2)", ["2"]),
        ("(1), \u00a7 (o_r) 8(2)", ["2"]),
        ("0(2)", ["2"]),
    ],
)
def test_a_citation_counts_whole_or_not_at_all(suffix, missing):
    rules = [rule(FIRST, source=NZ + suffix)]
    assert asked(analyze(LAW, rules, marks_of(LAW))) == missing


@pytest.mark.parametrize(
    "source, missing",
    [
        (f"({NZ}(2))", []),
        (f"See ({NZ}(2)).", []),
        (f"({NZ}(2)", []),
        (f"(see {NZ}(2))", []),
        (f"'{NZ}(2)'", []),
        (f"{TARGET}/2", []),
        (f"x/{NZ}(2)", ["2"]),
        (f"x/{NZ}/2", ["2"]),
        ("nz/statute/kites/section/(other)8(2)", ["2"]),
        (f"(a){NZ}(2)", ["2"]),
    ],
)
def test_nothing_stands_before_a_citation(source, missing):
    assert asked(analyze(LAW, [rule(FIRST, source=source)], marks_of(LAW))) == missing


def test_a_german_qualifier_names_all_its_levels():
    body = "1\nPay if—\na\nit flies; or\nb\nit falls.\n2\nStop.\n"
    cited = rule("Pay if", "it falls.", "Stop.", source=f"{NZ} Absatz 1, Nummer a")
    assert asked(analyze(body, [cited], marks_of(body))) == []


def test_an_excerpt_of_another_unit_covers_nothing():
    other = rule(LAW.strip(), SECOND)
    for atom in other["metadata"]["proof"]["atoms"]:
        atom["source"]["corpus_citation_path"] = NZ + "9"
    assert asked(analyze(LAW, [other], marks_of(LAW))) == ["1", "2"]


def test_the_finding_on_a_parent_quotes_its_own_words():
    body = "1\nPay if—\na\nit flies.\n2\nStop.\n"
    marks = marks_of(body)
    (issue,) = found(analyze(body, [rule("it flies.", "Stop.")], marks), STRUCTURE)
    assert "Exact parent chapeau (characters 0:10): `1 Pay if—`" in issue
    assert issue.found == "only descendants covered"
    (issue, _) = found(analyze(body, [rule("Stop.")], marks), STRUCTURE)
    assert "Exact parent" not in issue
    # Each parent is told of its own paragraphs only.
    two = body.replace("Stop.", "Stop if—\na\nit rains.")
    issues = found(analyze(two, [rule("it flies.")], marks_of(two)), STRUCTURE)
    assert [i.subject.branch for i in issues] == ["1", "2", "2/a"]
    assert ["Exact parent" in i for i in issues] == [True, False, False]


def test_an_excerpt_over_two_subsections_counts_for_the_deepest_holders():
    body = "1\nPay if—\na\nit is red; or\nb\nit is blue.\n2\nStop if—\na\nit rains.\n"
    marks = marks_of(body)
    assert asked(analyze(body, [rule("it is blue.\n2\nStop if—")], marks)) == [
        "1",
        "1/a",
        "2/a",
    ]
    # A quote that the row prints twice names no place.
    twice = "".join(f"{n}\nPay if—\na\nit flies; or\nb\nit falls.\n" for n in "12")
    quote = "a\nit flies; or\nb\nit falls."
    every = ["1", "1/a", "1/b", "2", "2/a", "2/b"]
    assert asked(analyze(twice, [rule(quote)], marks_of(twice))) == every
    once = twice.replace("falls", "drops", 1)
    assert asked(analyze(once, [rule(quote)], marks_of(once))) == [
        path for path in every if path != "2"
    ]


def test_the_heading_of_the_next_subsection_covers_nothing_with_it():
    body = f"1\nThe levy is due.\n2\n{SECOND}\nPenalties\n3\nThe fine is due.\n"
    marks = marks_of(body)
    wide = rule("The levy is due.", "Penalties\n3\nThe fine is due.")
    assert asked(analyze(body, [wide], marks)) == ["2"]
    # Nor does one that reads like law, one of two lines or one below a note.
    for heading in (
        "When this section applies",
        "Exclusion: fines",
        "Fine for late payment, etc.",
        "Who can be fined?",
        "Fines\nLate ones",
        "Compare: 1969 No 20 s 4\nFines",
        "Section 8(2): amended, on 1 April 2020, by section 3 of the Kites Act 2020.",
    ):
        other = body.replace("Penalties", heading)
        wide = rule("The levy is due.", f"{heading}\n3\nThe fine is due.")
        assert asked(analyze(other, [wide], marks_of(other))) == ["2"]
    words = rule("The levy is due.", "on board.\nPenalties\n3\nThe fine")
    assert asked(analyze(body, [words], marks)) == []
    # A last line that is all its label has isn't a heading.
    short = "1\na\nred kites\nb\nblue kites\n2\nStop it now\n3\nGo.\n"
    wide = rule("red kites", "b\nblue kites\n2\nStop it now\n3\nGo.")
    assert asked(analyze(short, [wide], marks_of(short))) == []


def test_a_quote_without_the_label_between_its_words_is_not_verbatim():
    body = "1\nPay if—\na\nit flies; or\nb\nit falls.\n2\nStop.\n"
    quotes = rule("it flies; or it falls.")
    assert asked(analyze(body, [quotes], marks_of(body))) == ["1", "1/a", "1/b", "2"]


DEPENDENT = FILING.replace("The pilot", "Subject to section 9 of this Act, the pilot")
DEPENDENCY = f"{NZ}(2) cannot be encoded until section 9 of this Act is encoded."


def test_marked_deferral_uses_its_own_reason_and_keeps_condition_checks():
    marks = marks_of(DEPENDENT)
    entry = deferral(DEPENDENCY)
    result = analyze(DEPENDENT, [rule(FIRST)], marks, [entry])
    assert not found(result, IMPRECISE)
    assert not asked(result)
    assert found(result, "complete-source-unit:tests/exception-pair-missing")
    mixed = analyze(DEPENDENT, [rule(FIRST)], marks, [entry, deferral("Later.")])
    (issue,) = found(mixed, IMPRECISE)
    assert issue.subject.field == "module.deferred_outputs[1].reason"
    for unread in (None, marks_of(DEPENDENT, skip=(0,))):
        assert found(analyze(DEPENDENT, [rule(FIRST)], unread, [entry]), IMPRECISE)
    absent = deferral(DEPENDENCY.replace("(2)", "(3)"), "3")
    assert found(analyze(DEPENDENT, [rule(FIRST)], marks, [absent]), IMPRECISE)
    bracketed = DEPENDENT.replace("1\n", "(1) ").replace("2\n", "(2) ")
    assert not analyze(bracketed, [rule(FIRST)], None, [entry]).issues


@pytest.mark.parametrize("citation", [f"{NZ}(2)/a", f"{NZ}(2)–(3)", f"other/{NZ}(2)"])
def test_marked_deferral_needs_the_whole_designation(citation):
    entry = deferral(DEPENDENCY.replace(f"{NZ}(2)", citation))
    result = analyze(DEPENDENT, [rule(FIRST)], marks_of(DEPENDENT), [entry])
    (issue,) = found(result, IMPRECISE)
    # The reader of the text holds no such branch, so it gives no list of its own.
    assert f"as `{NZ}(2)`, and name a missing provision" in issue
    assert "a new wording of `reason` alone" not in issue


def test_marked_precision_gives_no_text_coverage():
    paths, issues = sc._deferred_coverage(
        {"module": {"deferred_outputs": [deferral(DEPENDENCY)]}},
        corpus_citation_path=NZ,
        source_text=DEPENDENT,
        branches=(),
        marked_words={("2",): "(2) Subject to section 9 of this Act, file."},
    )
    assert not issues
    assert not paths


def test_next_heading_cannot_supply_a_deferred_dependency():
    heading = "Subject to section 9 of this Act"
    body = f"{FILING}{heading}\n3\nStop.\n"
    at = body.index(heading)
    marks = marks_of(body, extra=[[at, at + len(heading), "heading"]])
    result = analyze(body, [rule(FIRST)], marks, [deferral(DEPENDENCY)])
    assert "neither encoded" in found(result, IMPRECISE)[0]
    # Nor can a marked one below the label of the part itself.
    inner = FILING.replace("2\n", f"2\n{heading}\n")
    at = inner.index(heading)
    marks = marks_of(inner, extra=[[at, at + len(heading), "heading"]])
    result = analyze(inner, [rule(FIRST)], marks, [deferral(DEPENDENCY)])
    assert found(result, IMPRECISE)
    # Nor can a heading of the next subsection without a mark.
    assert found(
        analyze(body, [rule(FIRST)], marks_of(body), [deferral(DEPENDENCY)]), IMPRECISE
    )
    own = body.replace(FILING, DEPENDENT)
    result = analyze(own, [rule(FIRST)], marks_of(own), [deferral(DEPENDENCY)])
    assert not found(result, IMPRECISE)


KNOWN = """1
A pilot must—
a
pay the fee under section 9; and
b
land by noon.
2
The owner must pay the fee under section 19.
"""


@pytest.mark.parametrize("own", ["", "Section 8(2) ", f"{NZ}(2) "])
def test_a_deferral_that_the_text_alone_proves_stays_accepted(own):
    # The reader of the text knows this outline, so the marks add no demand.
    branches = sc.recognize_source_structure(KNOWN.strip(), corpus_citation_path=NZ)
    assert ["/".join(branch.path) for branch in branches] == ["1", "1/a", "1/b", "2"]
    waits = [
        deferral("Cannot be encoded until section 9 is encoded.", "1"),
        deferral(f"{own}cannot be encoded until section 19 is encoded."),
    ]
    for analysis in _before_and_after(KNOWN, [], marks_of(KNOWN), waits):
        assert not analysis.issues


def test_deferrals():
    marks = marks_of(FILING)
    precise = analyze(FILING, [rule(FIRST)], marks, [deferral(PRECISE)])
    assert asked(precise) == []
    vague = analyze(FILING, [rule(FIRST)], marks, [deferral("Later.")])
    (issue,) = found(vague, IMPRECISE)
    assert "1 source branch that it would cover is neither encoded" in issue
    assert issue.split("\n")[0].endswith("dependency: `2`.")
    # The deferral of a part covers what is below it and nothing beside it.
    body = FILING + "a\nand sign it.\n3\nStop.\n"
    analysis = analyze(body, [rule(FIRST)], marks_of(body), [deferral(PRECISE)])
    assert asked(analysis) == ["3"]
    elsewhere = analyze(
        FILING, [rule(FIRST)], marks, [deferral(PRECISE.replace("(2)", "(1)"), "1")]
    )
    assert asked(elsewhere) == ["2"]
    # The heading of the next subsection is no evidence for this one.
    heading = "How to file a federal return copy"
    body = f"1\nPay.\n2\nA pilot must carry it.\n{heading}\n3\nFile.\n"
    at = body.index(heading)
    marks = marks_of(body, extra=[[at, at + len(heading), "heading"]])
    analysis = analyze(body, [rule("Pay.", "File.")], marks, [deferral(PRECISE)])
    assert "neither encoded nor precisely deferred" in found(analysis, IMPRECISE)[0]


@pytest.mark.parametrize("path", ["2", "1", "3", "2/a", "2a"])
@pytest.mark.parametrize("reason", ["Later.", None])
def test_the_findings_of_main_on_a_deferral_stay(path, reason):
    reason = reason or PRECISE.replace("(2)", f"({path})")
    before, after = _before_and_after(
        FILING, [rule(FIRST)], marks_of(FILING), [deferral(reason, path)]
    )
    assert len(found(before, IMPRECISE)) == 1
    assert [*map(finding_key, found(after, IMPRECISE))] == [
        *map(finding_key, found(before, IMPRECISE))
    ]


def test_a_wrapper_or_a_repealed_part_has_no_words_to_ask_for():
    body = "1\na\nPay.\nb\nFly.\n2\n[Repealed]\n3\n[Revoked]\n4\nStop.\n"
    assert paths(body) == ["1", "1/a", "1/b", "2", "3", "4"]
    marks = marks_of(body)
    assert asked(analyze(body, [], marks)) == ["1/a", "1/b", "4"]
    for more in (" Pay again.", "\nPay again.", "\nA pilot must pay\nReceipts"):
        live = body.replace("[Repealed]", "[Repealed]" + more)
        assert "2" in asked(analyze(live, [], marks_of(live)))
    # The next heading and the publisher's notes add nothing to ask for.
    for more in (
        "\nReceipts",
        "\nCompare: 1969 No 20 s 4",
        "\nSection 8(2): repealed, on 1 April 2020, by section 3 of the Kites Act 2020.",
        "\nCompare: 1969 No 20 s 4\nReceipts",
    ):
        gone = body.replace("[Repealed]", "[Repealed]" + more)
        assert asked(analyze(gone, [], marks_of(gone))) == ["1/a", "1/b", "4"]


@pytest.mark.parametrize("heading", ["Who must file?", "Penalties\nLate filing"])
def test_a_marked_heading_is_no_law(heading):
    body = f"1\nPay.\n2\n[Repealed]\n{heading}\n3\nFile.\n"
    at = body.index(heading)
    marks = marks_of(body, extra=[[at, at + len(heading), "heading"]])
    assert asked(analyze(body, [rule("Pay.", "File.")], marks)) == []
    assert asked(analyze(body, [rule("Pay.", "File.")], marks_of(body))) == ["2"]
    # Law beside the heading is asked for.
    law = body.replace("[Repealed]", "[Repealed]\nFly.")
    at = law.index(heading)
    marks = marks_of(law, extra=[[at, at + len(heading), "heading"]])
    assert asked(analyze(law, [rule("Pay.", "File.")], marks)) == ["2"]
    # A parent with nothing but a heading of its own says nothing either.
    parent = f"1\n{heading}\na\nPay.\nb\nFile.\n2\nStop.\n"
    marks = marks_of(parent, extra=[[2, 2 + len(heading), "heading"]])
    quotes = [rule("Pay.", "File.", "Stop.")]
    assert asked(analyze(parent, quotes, marks)) == []
    assert asked(analyze(parent, quotes, marks_of(parent))) == ["1"]
    # Nor does the heading cover the part above it.
    note = body.replace("[Repealed]", "Fly.").replace(heading, "Note: fines.")
    at = note.index("Note")
    marks = marks_of(note, extra=[[at, at + 12, "heading"]])
    wide = rule("Pay.", "Note: fines.\n3\nFile.")
    assert asked(analyze(note, [wide], marks)) == ["2"]


NOTE = "Section 8(2): repealed, on 2 May 2024, by section 2\nof the Kites Act"


@pytest.mark.parametrize(
    "below, missing",
    [
        (f"{NOTE}.", []),
        (f"{NOTE}.\nPenalties", []),
        (f"{NOTE}\n2024 (2024 No 5).", []),
        ("Compare: 1969 No 20 s 4\n1980 No 5 s 2", []),
        ("Compare: 1969 No 20 s 4\n1980 No 5 s 2\nPenalties", []),
        # The note never ends, so nothing shows that this is law.
        (f"{NOTE}\nA pilot must pay", []),
        (f"{NOTE}.\nA pilot must pay.", ["2"]),
        ("Compare: 1969 No 20 s 4\nA pilot must pay.", ["2"]),
    ],
)
def test_a_note_of_a_repeal_can_wrap(below, missing):
    body = f"1\nPay.\n2\n[Repealed]\n{below}\n3\nFile.\n"
    assert asked(analyze(body, [rule("Pay.", "File.")], marks_of(body))) == missing


def test_a_repealed_parent_is_read_without_its_paragraphs():
    body = "1\nPay.\n2\n[Repealed]\na\n[Repealed]\nb\n[Repealed]\n3\nFile.\n"
    rules = [rule("Pay.", "File.")]
    assert asked(analyze(body, rules, marks_of(body))) == []
    live = body.replace("b\n[Repealed]", "b\nFly.")
    assert asked(analyze(live, rules, marks_of(live))) == ["2/b"]


def test_a_wrapped_note_is_no_share_of_an_excerpt():
    body = f"1\nPay.\n2\nFly.\n{NOTE.replace('repealed', 'amended')}.\n3\nFile.\n"
    wide = rule("Pay.", "of the Kites Act.\n3\nFile.")
    assert asked(analyze(body, [wide], marks_of(body))) == ["2"]


# --- the outline -------------------------------------------------------------


@pytest.mark.parametrize(
    "labels, expected",
    [
        ("1 a i ii iii iv b 2 a", "1 1/a 1/a/i 1/a/ii 1/a/iii 1/a/iv 1/b 2 2/a"),
        ("1 2 2A 2AA 2B 2BA 3", "1 2 2A 2AA 2B 2BA 3"),
        ("1 2 3 3B 3C 3CB 3CC 4", "1 2 3 3B 3C 3CB 3CC 4"),
        ("1 a ab b ba bb c 2", "1 1/a 1/ab 1/b 1/ba 1/bb 1/c 2"),
        (
            "1 a i ia ii iia iib iii 2",
            "1 1/a 1/a/i 1/a/ia 1/a/ii 1/a/iia 1/a/iib 1/a/iii 2",
        ),
    ],
)
def test_levels_and_inserted_labels(labels, expected):
    body = "".join(f"{label}\nThe kite flies.\n" for label in labels.split())
    assert paths(body) == expected.split()


def test_long_lists_reach_z_and_nine():
    numbers = "".join(f"{n}\nFly.\n" for n in range(1, 121))
    assert len(paths(numbers)) == 120
    letters = "1\n" + "".join(f"{chr(c)}\nFly.\n" for c in range(97, 105)) + "2\nGo.\n"
    assert paths(letters)[-2:] == ["1/h", "2"]


def test_headings_formula_items_tables_definitions_and_history():
    body = """Kite levy
1
The levy is—
a × b ÷ c
where—
a
is the full levy:
b
is the weeks flown:
c
is 52.
Receipts
2
In this section,—
kite means a thing that flies
52
pilot means a person.
Compare: 1969 No 20 s 4
Section 8(2): amended, on 1 April 2020, by section 3 of the Kites Act 2020.
"""
    # The formula's items and the 52 stand alone on their lines without a mark.
    marks = marks_of(body, skip=(1, 2, 3, 5))
    outline = marked_outline(marks)
    assert [part.path for part in outline.parts] == [("1",), ("2",)]
    first, second = outline.parts
    assert body[first.start : first.marker_end] == "1"
    assert body[first.end :].startswith("2\nIn this section")
    assert second.end == len(body.strip())
    # The heading above the first label is no part.
    assert asked(analyze(body, [rule("Kite levy")], marks)) == ["1", "2"]
    assert asked(analyze(body, [rule("The levy is—")], marks)) == ["2"]


@pytest.mark.parametrize(
    "change",
    [
        lambda text: text.replace("\n", "\r\n"),
        lambda text: text.replace("\n2\n", "\n2\u00a0\n"),
        lambda text: text.replace("\n2\n", "\n\u00a0 2 \r\n"),
        lambda text: "\r\n \u2003" + text + "\n\n",
        lambda text: text.replace("pilot", "kaiārahi mānu tukutuku"),
    ],
)
def test_line_ends_spaces_and_macrons(change):
    body = change(LAW)
    marks = marks_of(body)
    assert [part.path for part in marked_outline(marks).parts] == [("1",), ("2",)]
    (issue,) = found(analyze(body, [rule(FIRST)], marks), STRUCTURE)
    start, end = map(int, issue.subject.span.split(":"))
    assert body.strip()[start:end].startswith("2")
    second = change(SECOND).strip()
    assert asked(analyze(body, [rule(FIRST, second)], marks)) == []


def test_an_outline_needs_two_numbers():
    body = "1\nThe kite flies.\na\nhigh; or\nb\nlow.\n"
    assert marked_outline(marks_of(body)).refusal == "fewer than two numbered labels"
    before, after = _before_and_after(body, [], marks_of(body))
    assert before == after


# --- the refusals ------------------------------------------------------------


@pytest.mark.parametrize(
    "labels, label, why",
    [
        ("1 2 2 3", "2", "repeated or out of order"),
        ("1 a a 2", "a", "repeated or out of order"),
        ("1 a i i 2", "i", "repeated or out of order"),
        ("1 2 4", "4", "repeated or out of order"),
        ("2 3", "2", "repeated or out of order"),
        ("1 a c 2", "c", "repeated or out of order"),
        ("1 a i iii 2", "iii", "repeated or out of order"),
        ("1 b 2", "b", "repeated or out of order"),
        ("1 3 2", "3", "repeated or out of order"),
        ("1 2 2C 3", "2C", "repeated or out of order"),
        ("1 2 2BA 3", "2BA", "repeated or out of order"),
        ("1 2 3B 4", "3B", "repeated or out of order"),
        ("1 2B 2 3", "2B", "repeated or out of order"),
        ("1 2 2B 2A 3", "2A", "repeated or out of order"),
        ("1 2 2A 2A 3", "2A", "repeated or out of order"),
        ("1AA 1 2", "1AA", "repeated or out of order"),
        ("1 a ac b 2", "ac", "repeated or out of order"),
        ("1 a i iic 2", "iic", "repeated or out of order"),
        ("1 a i ii xia 2", "xia", "repeated or out of order"),
        ("1 2 2A 2AB 2BC 3", "2BC", "repeated or out of order"),
        ("a 1 2", "a", "repeated or out of order"),
        ("1 i ii 2", "i", "repeated or out of order"),
        ("1 a b c d e f g h i 2", "i", "can be read at two levels"),
        ("1 a A B 2", "A", "is no number, small letter or small roman numeral"),
        ("1 02 2", "02", "is no number, small letter or small roman numeral"),
    ],
)
def test_one_wrong_label_refuses_the_whole_row(labels, label, why):
    body = "".join(f"{name}\nThe kite flies.\n" for name in labels.split())
    reason = refusal(body)
    assert reason.startswith(f"label `{label}` at character ")
    assert reason.endswith(why)


def test_a_label_on_a_shared_line_refuses_the_whole_row():
    body = LAW + "3 The levy is due.\n"
    at = body.index("3 The")
    options = {"extra": [[at, at + 1, "label"]]}
    assert refusal(body, **options).endswith("isn't alone on its line")
    before = "1\nPay.\nSee 2\nStop.\n3\nGo.\n"
    at = before.index("2")
    assert refusal(before, extra=[[at, at + 1, "label"]]).endswith("on its line")
    inline = "1 Pay.\n2 Stop.\n"
    options = {"extra": [[0, 1, "label"], [7, 8, "label"]]}
    assert refusal(inline, **options) == "no label stands alone on its line"


@pytest.mark.parametrize(
    "body, at", [("1\nPay.\n2\nFly.   ", -1), ("  1\nPay.\n2\nFly.", 0)]
)
def test_a_label_outside_the_text_refuses_the_whole_row(body, at):
    at %= len(body)
    extra = [[at, at + 1, "label"]]
    assert refusal(body, extra=extra) == "a label lies outside the text"


def test_an_unmarked_inserted_label_refuses_the_whole_row():
    body = "1\nPay.\n2\nStop.\na\nnow.\n2A\nGo.\n2B\nFly.\n"
    assert refusal(body, skip=(3,)) == "`2A` below label `2` has no mark"
    for labels, unmarked in (
        ("1 2 2A 3", "2A"),
        ("1 2 2A 2B 3", "2B"),
        ("1 2 2A", "2A"),
        ("1 a ab b 2", "ab"),
        ("1 a ab ac b 2", "ac"),
        ("1 a i ia ii 2", "ia"),
        ("1 a i ia ib ii 2", "ib"),
        ("1 2 2B 2BA 2C 3", "2C"),
        ("1 a ab aba ac b 2", "ac"),
        ("1 2 2B 2D 3", "2D"),
        ("1 a i ia iaa ib ii 2", "ib"),
    ):
        row = "".join(f"{name}\nThe kite flies.\n" for name in labels.split())
        at = labels.split().index(unmarked)
        assert refusal(row, skip=(at,)).startswith(f"`{unmarked}` below label")
    assert paths(body.replace("2A\n", ""))[-1] == "2B"
    # In any order, and a second time.
    for labels, at in (("1 2 2B 2A 3", 3), ("1 2 2A 2A 3", 3), ("1 2 2A 2C 2B 3", 3)):
        row = "".join(f"{name}\nThe kite flies.\n" for name in labels.split())
        assert refusal(row, skip=(at,)).endswith("has no mark")
    # A plain number of its own is a table's.
    assert paths("1\nPay.\n1\n2\nGo.\n2\n", skip=(1, 3)) == ["1", "2"]
    # The inserted label of another number is none of this one's.
    assert paths("1\nPay.\n5A\n2\nGo.\n1A\n12A\n", skip=(1, 3, 4)) == ["1", "2"]
    # The same line elsewhere is no such label.
    assert paths("2A\n" + body.replace("2A\n", ""), skip=(0,))[-1] == "2B"


def test_an_unmarked_plain_label_does_not_refuse_the_row():
    # A table and the items of a formula have such lines too.
    body = "1\nPay—\na\nin kites:\ni\nred ones.\nii\nb\n2\nStop.\n3\n4\nGo.\n"
    body = body.replace("4\nGo.", "Go.")
    assert paths(body, skip=(3, 4, 6)) == ["1", "1/a", "1/a/i", "2"]


def test_the_advisory_finding_does_not_block():
    body = "1\nPay.\n2\nStop.\n4\nGo.\n"
    analysis = analyze(body, [rule("Pay.")], marks_of(body))
    blocking, advisory = checks.partition_by_enforcement(analysis.issues)
    assert [issue.check for issue in advisory] == [UNREAD]
    assert UNREAD not in {getattr(issue, "check", None) for issue in blocking}


# --- rows that this change leaves alone --------------------------------------


def test_rows_without_fitting_marks_and_other_countries():
    marks = marks_of(LAW)
    plain = analyze(LAW, [rule(FIRST)])
    empty = parse_publisher_spans([], body=LAW, citation_path=NZ)
    assert analyze(LAW, [rule(FIRST)], empty) == plain
    changed = LAW.replace("board", "deck")
    assert analyze(changed, [rule(FIRST)], marks) == analyze(changed, [rule(FIRST)])
    for citation in ("uk/statute/kites/section/8", "de/statute/kites/8", NZ + "9"):
        assert analyze(LAW, [rule(FIRST)], marks, citation=citation) == analyze(
            LAW, [rule(FIRST)], citation=citation
        )


# --- the false German sentences ----------------------------------------------

HEADING = "Relationship with section 80KW of the Tax Administration Act 1994"
OVERRIDE = (
    "This section is overridden by section 80KW of the Tax Administration Act 1994."
)


def sentences(analysis):
    return [branch for branch in asked(analysis) if branch and "satz-" in branch]


@pytest.mark.parametrize("above", ["", HEADING + "\n"])
def test_both_false_sentences_of_section_me_1_go(above):
    body = f"{above}1\nThe levy is due.\n{HEADING}\n2\n{OVERRIDE}\n"
    marks = marks_of(body)
    rules = [rule("The levy is due.")] if not above else []
    before, after = _before_and_after(body, rules, marks)
    assert sentences(before)
    assert sentences(after) == []
    # What the false sentence asked for by accident (#2892), (2) now asks for.
    assert "2" in asked(after)
    encoded = [rule("The levy is due.", OVERRIDE)]
    assert asked(analyze(body, encoded, marks)) == []


def test_a_false_sentence_stays_where_nothing_else_asks_for_subsection_2():
    body = f"1\nThe levy is due.\nSee section 80KI of the Kites Act.\n2\n{SECOND}\n"
    rules = [rule("The levy is due.")]
    # Without marks, and with marks that give no outline, it is the only demand.
    assert asked(analyze(body, rules)) == ["satz-80"]
    broken = body + "2\nStop.\n"
    assert asked(analyze(broken, rules, marks_of(broken))) == ["satz-80"]
    assert asked(analyze(body, rules, marks_of(body))) == ["2"]


@pytest.mark.parametrize(
    "first, second",
    [
        ("1Pay.", "2Carry a receipt."),
        ("1Die Hauptregel gilt.", "2Die Sonderregel gilt."),
        ("1Pay.", "2EU pilots carry a receipt."),
    ],
)
def test_glued_sentences_stay(first, second):
    body = f"1\n{first}{second}\n2\nFile under section 80KW.\n"
    rules = [rule(first, source=f"{NZ}(2)")]
    before, after = _before_and_after(body, rules, marks_of(body))
    assert "satz-2" in asked(before)
    assert "satz-2" in asked(after) and "satz-80" not in asked(after)


@pytest.mark.parametrize(
    "words, stays",
    [
        ("See sections 80KA to 80KW.", False),
        ("See section 5, 6B, and 80KW.", False),
        ("See s 80KW.", False),
        ("See Form 80KW.", True),
        ("Nothing. 80KW pays.", True),
    ],
)
def test_only_the_number_of_a_section_is_a_false_sentence(words, stays):
    body = f"1\nGo.\n2\n{words}\n"
    before, after = _before_and_after(body, [], marks_of(body))
    assert "satz-80" in asked(before)
    assert ("satz-80" in asked(after)) == stays
    at = body.index("80KW")
    marked = marks_of(body, extra=[[at, at + 4, "intref"]])
    if words.count("80K") == 1:
        assert sentences(analyze(body, [], marked)) == []


def test_a_sentence_by_name_stays():
    body = "1\nSatz 1: Pay.\nSatz 2: Carry a receipt.\n2\nFile under section 80KW.\n"
    rules = [rule("Pay.", source=f"{NZ}(2)")]
    before, after = _before_and_after(body, rules, marks_of(body))
    assert sentences(before) == ["satz-2", "satz-80"]
    assert sentences(after) == ["satz-2"]


@pytest.mark.parametrize(
    "above",
    [
        "A pilot under section 80KW must pay the levy",
        "The levy under section 80KW of the Kites Act.",
        "For each pilot under section 80KW of the Kites Act—",
        "Levy under section 80KW of the Kites Act\nNo person flies at night.",
        "Section 80KW applies to a pilot",
        "Levy under section 80KW of the Kites Act,\nbut only by day",
        "Every pilot under section 80KW pays the levy",
        "The levy under section 80KW equals $5 per kite",
        "Relationship with section 80KW of the Kites Act\nEvery pilot pays",
        "Relationship with section 80KW of the Kites Act that must be paid",
    ],
)
def test_a_false_sentence_in_a_lead_in_stays(above):
    body = f"{above}\n1\nThe levy is due.\n2\nStop.\n"
    before, after = _before_and_after(body, [], marks_of(body))
    assert sentences(before) == sentences(after) == ["satz-80"]


def test_a_sentence_above_the_heading_stays():
    body = f"Every pilot under section 70KI pays\n{HEADING}\n1\nGo.\n2\nStop.\n"
    before, after = _before_and_after(body, [], marks_of(body))
    assert sentences(before) == ["satz-70", "satz-80"]
    assert sentences(after) == ["satz-70"]


def test_a_sentence_in_a_repealed_part_stays_unless_it_is_a_heading():
    law = "Every pilot under section 80KW pays the levy"
    for line, end, missing in (
        (law, "", ["2", "3"]),
        (law, "4\nFly.\n", ["2", "4", "satz-80"]),
        (HEADING, "4\nFly.\n", ["2", "4"]),
    ):
        body = f"1\nGo.\n2\nStop.\n3\n[Repealed]\n{line}\n{end}"
        analysis = analyze(body, [rule("Go.")], marks_of(body))
        assert sorted(asked(analysis)) == missing
    # A sentence in a live part goes, whatever is repealed elsewhere.
    body = f"1\nGo.\n2\n{law}\n3\n[Repealed]\n4\nFly.\n"
    assert asked(analyze(body, [rule("Go.")], marks_of(body))) == ["2", "4"]


def test_a_boundary_under_a_false_sentence_is_asked_for_by_itself():
    # Main folds this demand into the finding on the false sentence.
    body = (
        "1\nThe levy is due.\nSee section 80KI of the Kites Act.\n"
        "2\nA pilot pays the levy if the pilot is at least 18 years old.\n"
    )
    before, after = _before_and_after(body, [rule("The levy is due.")], marks_of(body))
    gone = set(map(str, before.issues)) - set(map(str, after.issues))
    assert all("Satz 80 " in message for message in gone)


def test_the_reading_of_the_text_keeps_its_own_demands():
    # Brackets in the text have the numbers of marked subsections.
    body = (
        "1\nPay.\n2\nStop.\n3\nThe list is:\n(1) red kites:\n"
        "(2) A pilot pays the levy if the pilot is at least 18 years old.\n"
    )
    marks = marks_of(body)
    before, after = _before_and_after(body, [rule("Pay.")], marks)
    assert {"1", "2"} <= set(asked(before))
    assert set(map(str, before.issues)) <= set(map(str, after.issues))
    # A parameter covers the (2) of the text. Its demand of a case at 18 stays,
    # although the marked subsection (2) is missing.
    age = {
        **rule("the pilot is at least 18 years old", name="age"),
        "kind": "parameter",
    }
    before, after = _before_and_after(body, [rule("Pay."), age], marks)
    assert "2" not in asked(before) and "2" in asked(after)
    boundary = "complete-source-unit:tests/boundary-unexercised"
    assert found(before, boundary) == found(after, boundary) != []


# --- before and after on made-up rows ----------------------------------------

LINES = (
    "The kite levy is $40.",
    "A pilot must pay the levy if the kite is red.",
    "This section is overridden by section 80KW of the Kites Act 1994.",
    "The levy is a × b ÷ 52.",
    "A pilot aged 18 or over may fly for more than 28 days.",
    "Unless section 12B applies, the levy is rounded up to the nearest dollar.",
    "[Repealed]",
    *["The pilot must file a federal return copy."] * 3,
    "kite means a thing that flies.",
    "7",
)
HEADINGS = ("Kite levy", HEADING, "When this section applies", "For a pilot,—")
LADDERS = (
    "1 2 3",
    "1 a b 2 a i ii b 3",
    "1 2 2B 2BA 3",
    "1 a ab b 2",
    "1 2 2 3",
    "1 3",
    "1 a b c d e f g h i 2",
    "1",
    "a b",
    "",
)


def made_up_case(seed):
    pick = random.Random(seed)
    lines = [pick.choice(HEADINGS)] if pick.random() < 0.5 else []
    for label in pick.choice(LADDERS).split():
        if pick.random() < 0.2:
            lines.append(pick.choice(HEADINGS))
        lines.append(label)
        lines += pick.choices(LINES, k=pick.choice((0, 1, 1, 2)))
    end = pick.choice(("\n", "\r\n"))
    body = end.join(lines or ["Fly."]) + end
    labels = len(LABEL_LINE.findall(body))
    skip = {i for i in range(labels) if pick.random() < 0.05}
    texts = [line for line in lines if len(line) > 5]
    rules = [
        rule(
            *pick.sample(texts, min(len(texts), pick.randint(0, 3))),
            source=pick.choice(("", NZ, f"{NZ}(1)", f"{NZ}(2)(a)")),
            name=f"rule_{index}",
        )
        for index in range(pick.randint(0, 2))
    ]
    deferred = [
        deferral(
            pick.choice((PRECISE, "Later.")), pick.choice(("1", "2", "2", "2", "2/a"))
        )
        for _ in range(pick.choice((0, 1)))
    ]
    return body, rules, marks_of(body, skip=skip), deferred


def finding_key(issue):
    """A finding, whether or not it also names parts that wait behind it."""

    if getattr(issue, "check", None) == IMPRECISE:
        # The outline can change what the message advises.
        return issue.check, issue.subject.field, issue.subject.branch, issue.found
    text = re.sub(r" Until it is precise, .*?: `[^\n]*`\.(?=\n|$)", "", str(issue))
    return getattr(issue, "check", None), text


def test_only_false_sentences_go():
    seen = Counter()
    for seed in range(400):
        body, rules, marks, deferred = made_up_case(seed)
        before, after = _before_and_after(body, rules, marks, deferred)
        kept = {finding_key(issue) for issue in after.issues}
        outline = marked_outline(marks)
        for issue in before.issues:
            seen["before"] += 1
            if finding_key(issue) in kept:
                continue
            seen["gone"] += 1
            assert outline.parts
            assert issue.check == STRUCTURE and "satz-" in issue.subject.branch
        new = {finding_key(i) for i in after.issues} - {
            finding_key(i) for i in before.issues
        }
        seen["new"] += len(new)
        seen["outlines"] += bool(outline.parts)
        if not outline.parts:
            assert {key[0] for key in new} <= {UNREAD}
    assert seen["before"] > 1500 and seen["outlines"] > 60
    assert seen["gone"] > 20 and seen["new"] > 100


# --- time --------------------------------------------------------------------


LONG_BODIES = pytest.mark.parametrize(
    "long_body",
    [
        lambda size: "1\n" + "The kite flies high. " * size + "\n2\nStop.\n",
        lambda size: "".join(f"{n}\nFly.\n" for n in range(1, size + 1)),
        lambda size: "1\n" + " " * 20 * size + "\n2\nStop.\n",
    ],
    ids=["long text", "many labels", "long blank"],
)


def assert_outline_is_linear(long_body):
    """Ten times the text may take ten times the work, not a hundred times."""

    def work(size):
        marks = marks_of(long_body(size))

        def check(outline):
            assert outline.parts

        return lowest_work(lambda: publisher_spans.marked_outline(marks), check)

    assert_linear_growth(work(200), work(2000), input_ratio=10)


@LONG_BODIES
def test_the_outline_is_linear(long_body):
    # Not a limit in seconds: this took 0.01 s alone and 1.2 s on a busy runner.
    assert_outline_is_linear(long_body)


@LONG_BODIES
def test_a_quadratic_outline_is_caught(monkeypatch, long_body):
    """The guard fails if every 100 characters the whole text is read again."""

    real = publisher_spans.marked_outline

    def slow(marks):
        for _ in range(0, len(marks.body), 100):
            sum(map(ord, marks.body))
        return real(marks)

    monkeypatch.setattr(publisher_spans, "marked_outline", slow)
    with pytest.raises(AssertionError):
        assert_outline_is_linear(long_body)
