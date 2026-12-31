"""Places after a finished sentence where a paragraph may begin (#3216)."""

import itertools
import random

import pytest

from axiom_encode import checks
from axiom_encode.harness import paragraph_after_reference as step
from axiom_encode.harness import source_completeness as completeness
from tests.test_source_completeness_us_structure import (
    _analyze,
    _module,
    _structure_issues,
)

UNIT = "us/regulation/7/273/4"
STATUTE = "us/statute/7/2020"
CHECK = "complete-source-unit:structure/paragraph-after-reference"


def _deferral(output, reason):
    return (
        "  deferred_outputs:\n"
        f"  - output: us:statutes/7/2020{output}\n"
        f"    reason: >-\n      {reason}\n"
    )


def _content(unit, cited, deferral="", excerpts=()):
    prefix = "7 U.S.C. 2020" if unit == STATUTE else "7 CFR 273.4"
    # A label alone is one of this unit; anything else is a whole `source:`.
    content = _module(
        unit, *(prefix + cite if cite.startswith("(") else cite for cite in cited)
    )
    content = content.replace("rules:\n", deferral + "rules:\n")
    for index, excerpt in enumerate(excerpts):
        content += (
            f"  - name: quoting_{index}\n    kind: derived\n    dtype: Judgment\n"
            "    metadata:\n      proof:\n        atoms:\n"
            "        - path: versions[0].formula\n          kind: condition\n"
            "          source:\n"
            f"            corpus_citation_path: {unit}\n"
            f"            excerpt: '{excerpt}'\n"
            "    versions:\n      - effective_from: '2025-01-01'\n"
            f"        formula: quoted_input_{index}\n"
        )
    return content


def _records(issues):
    return [checks.issue_record(issue, gate="ci") for issue in issues]


def _analyzed(content, source, unit):
    """The analysis, and a proof that it called the step: "no finding" needs one."""

    calls = []
    real = step.paragraph_after_reference_issues

    def spy(*args, **kwargs):
        calls.append(real(*args, **kwargs))
        return calls[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(step, "paragraph_after_reference_issues", spy)
        result = _analyze(content, source, unit)
    assert len(calls) == 1
    return result


def _findings(source, cited=(), unit=UNIT, deferral="", excerpts=()):
    """Main's structure findings and the lines of the new one.

    The outline and every finding of the analysis without this step stay the
    same, with their fields; the step adds at most one finding, and nothing that
    refuses.
    """

    content = _content(unit, cited, deferral, excerpts)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(step, "paragraph_after_reference_issues", lambda *a, **k: ())
        before = _analyze(content, source, unit)
    after = _analyzed(content, source, unit)
    new = [issue for issue in after.issues if getattr(issue, "check", None) == CHECK]
    assert _records(issue for issue in after.issues if issue not in new) == _records(
        before.issues
    )
    assert after.branches == before.branches
    assert after.companion_test_obligations == before.companion_test_obligations
    refusing, _recorded = checks.partition_by_enforcement(after.issues)
    assert _records(refusing) == _records(
        checks.partition_by_enforcement(before.issues)[0]
    )
    assert len(new) <= 1
    lines = new[0].splitlines()[1:] if new else []
    return _structure_issues(before), lines


def _listed(source, unit=UNIT):
    branches = completeness.recognize_source_structure(
        source, corpus_citation_path=unit
    )
    return [
        "/".join(item.labels) for item in step.paragraph_beginnings(source, branches)
    ]


NESTED = (
    "(1) Count wages.\n(2) Deduct the expenses determined under section 2014(e) of "
    "this title.\n  (A) Deduct these two costs:\n    (1) Rent under this section. "
    "(2) Fees.\n(3) Verify citizenship."
)
REASON = "Cannot be computed until 7 U.S.C. 2014(e) is encoded."


def test_a_step_that_fails_changes_nothing(monkeypatch):
    source = "(a) Pay under this section. (b) File.\n(c) Sign."
    content = _content(UNIT, ["(a)"])
    monkeypatch.setattr(step, "paragraph_after_reference_issues", lambda *a, **k: ())
    without = _analyze(content, source, UNIT)
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise ValueError(
            "Exceeds the limit (4300 digits) for integer string conversion"
        )

    monkeypatch.setattr(step, "paragraph_after_reference_issues", fail)
    result = _analyze(content, source, UNIT)
    assert calls
    assert _records(result.issues) == _records(without.issues)
    assert result.branches == without.branches
    assert "Source branch (c)" in _structure_issues(result)[0]


def test_the_finding_refuses_nothing():
    source = "(a) Pay under this section. (b) File."
    result = _analyzed(_content(UNIT, ["(a)"]), source, UNIT)
    (issue,) = [i for i in result.issues if getattr(i, "check", None) == CHECK]
    assert checks.issue_is_advisory(issue)
    assert issue == (
        "[complete-source-unit:structure] The check couldn't tell whether a rule covers "
        "these places in us/regulation/7/273/4. Please look:\n"
        "- characters 28:37, perhaps paragraph (b) of us/regulation/7/273/4: "
        "`(b) File.`"
    )


# What the analysis said before this step was added: the outline, and each finding's
# check, fingerprint and message. The step may add its own finding, nothing else.
UNENCODED = "complete-source-unit:structure/branch-unencoded"
NO_SUITE = (
    "[complete-source-unit:tests] Complete source-unit controls require a companion "
    "test suite covering outputs, branches, boundaries, exceptions, and rounding rules."
)
SAME_ROW = "(1) Rent under this section. (2) Fees.\n(3) File."
SAME_OUTLINE = [(("1",), 0, 39), (("3",), 39, 48)]


def _missing(label, place, cite="", path=""):
    note = cite and (
        f" To cite this branch in `reason` or `source:`, write `{cite}`; "
        f"`corpus_citation_path` stays `{path or place.split(' of ')[1]}`."
    )
    return (
        f"[complete-source-unit:structure] Source branch ({label}) at {place} is "
        f"neither encoded nor precisely deferred.{note}"
    )


@pytest.mark.parametrize(
    ("unit", "source", "cited", "deferral", "outline", "missing", "suite", "added"),
    [
        (
            STATUTE,
            NESTED,
            "(1)",
            _deferral("/2#expenses", REASON),
            [
                (("1",), 0, 17),
                (("2",), 17, 162),
                (("2", "a"), 91, 162),
                (("2", "a", "1"), 123, 162),
                (("3",), 162, 185),
            ],
            (
                "e456c97cdc626fa8",
                _missing("3", "provision (3) of us/statute/7/2020", "7 U.S.C. 2020(3)"),
            ),
            "3953d908ecc1c9c9",
            True,
        ),
        (
            UNIT,
            "(A) Rates (Cont.) (D) gross income. (B) The agency must verify wages.",
            "(A)",
            "",
            [(("a",), 0, 36), (("b",), 36, 69)],
            (
                "d00b9c98c659568a",
                _missing("B", f"paragraph (B) of {UNIT}", f"{UNIT}(b)"),
            ),
            "5a23e3d7d9563b58",
            False,
        ),
        (
            UNIT,
            "(a) Rent under this section. (b) Fees.\n(c) File.",
            "(a)",
            "",
            [(("a",), 0, 39), (("c",), 39, 48)],
            (
                "d79d06f2377297ef",
                _missing("c", f"paragraph (c) of {UNIT}", f"{UNIT}(c)"),
            ),
            "5a23e3d7d9563b58",
            True,
        ),
        *(
            (
                unit,
                SAME_ROW,
                f"{unit}(1)",
                "",
                SAME_OUTLINE,
                (structure, _missing("3", f"{unit}(3) [Absatz 3]", cite, unit)),
                suite,
                False,
            )
            for unit, cite, structure, suite in (
                (
                    "uk/statute/ukpga/2007/3/4",
                    "",
                    "4f79ffa5e2d6cbcb",
                    "895ade68bab19392",
                ),
                (
                    "nz/statute/public/2018/32/68",
                    "nz/statute/public/2018/32/68(3)",
                    "c804ff55df18ef4e",
                    "f2a7a579ae4254a7",
                ),
                ("ca/statute/i-3.3/118", "", "3c29db9e2a7f5dfd", "6fe564b2c4e7e495"),
            )
        ),
    ],
)
def test_the_outline_and_its_findings_are_pinned(
    unit, source, cited, deferral, outline, missing, suite, added
):
    result = _analyzed(_content(unit, [cited], deferral), source, unit)
    assert [(b.path, b.start, b.end) for b in result.branches] == outline
    found = [(i.check, i.fingerprint, str(i)) for i in result.issues]
    assert found[:2] == [
        (UNENCODED, *missing),
        ("complete-source-unit:tests/no-suite", suite, NO_SUITE),
    ]
    assert [check for check, _fingerprint, _message in found[2:]] == [CHECK] * added


KNOWN = ["(1)", "(2)", "(2)(A)", "(2)(A)(1)", "(3)"]


def test_a_deferral_that_does_not_name_the_paragraph_stands_beside_it():
    main, new = _findings(NESTED, ["(1)"], STATUTE, _deferral("/2#expenses", REASON))
    assert len(main) == 1 and "Source branch (3)" in main[0]
    assert len(new) == 1 and "provision (2)(A)(2) of" in new[0]
    assert new[0].endswith(
        "`(2) Fees.` Nearest citation: `us:statutes/7/2020/2#expenses`."
    )


def test_a_deferral_of_the_whole_unit_stands_beside_it():
    source = "(a) Pay as directed under section 2014(e) of this title. (b) File."
    main, new = _findings(source, ["(a)"], STATUTE, _deferral("#expenses", REASON))
    assert main == []
    assert len(new) == 1
    assert new[0].endswith("Nearest citation: `us:statutes/7/2020#expenses`.")
    for words, count in (
        (" See 7 U.S.C. 2020(b).", 0),
        (" See 7 U.S.C. 2020(b)(1).", 1),
    ):
        deferral = _deferral("#expenses", REASON + words)
        assert len(_findings(source, ["(a)"], STATUTE, deferral)[1]) == count


def test_the_nearest_deferral_stands_beside_the_paragraph():
    whole, part = (_deferral(output, REASON) for output in ("#all", "/2#expenses"))
    both = whole + part.removeprefix("  deferred_outputs:\n")
    _main, new = _findings(NESTED, ["(1)", "(3)"], STATUTE, both)
    assert len(new) == 1
    assert new[0].endswith("Nearest citation: `us:statutes/7/2020/2#expenses`.")


@pytest.mark.parametrize(
    ("words", "counts"),
    [
        (" It also holds 7 U.S.C. 2020(2)(A)(2).", True),
        (" It also holds 7 U.S.C. § 2020(2)(A)(2).", True),
        (" It also holds 7 U.S.C. 2020(2)(a)(2).", True),
        # Another branch, or another title.
        (" It also holds 7 U.S.C. 2020(2)(A).", False),
        (" It also holds 7 U.S.C. 2020(2)(A)(2)(B).", False),
        (" It also holds 7 U.S.C. 2020(2)(A)(2) (B).", False),
        (" It also holds 8 U.S.C. § 2020(2)(A)(2).", False),
        # A quotation names no address, so the reader compares it.
        (" It also holds “(2) Fees.”", False),
        (" It also holds ‘(2) Fees.’", False),
    ],
)
def test_a_deferral_counts_if_its_reason_cites_the_address(words, counts):
    deferral = _deferral("/2#expenses", REASON + words)
    main, new = _findings(NESTED, ["(1)", "(3)"], STATUTE, deferral)
    # Main accepts the deferral with these words too.
    assert main == []
    assert (new == []) is counts


def test_the_reason_of_another_part_does_not_count():
    deferral = _deferral("/3#citizens", REASON + " See 7 U.S.C. 2020(2)(A)(2).")
    _main, new = _findings(NESTED, KNOWN[:4], STATUTE, deferral)
    assert len(new) == 1
    assert "us:statutes/7/2020/3#citizens" not in new[0]


@pytest.mark.parametrize(
    ("cited", "counts"),
    [
        ("(2)(A)(2)", True),
        ("(2)(A)(1), (2)", True),
        ("7 U.S.C. § 2020(2)(A)(2)", True),
        ("7 U.S.C. § 2020(2)(A)(1), (2)", True),
        ("7 U.S.C. § 2020(2)(A)(1), (2); 7 U.S.C. § 2014(e)", True),
        ("7 U.S.C. § 2020(3); 7 U.S.C. § 2020(2)(A)(2)", True),
        ("(2)(A)(2)(B)", False),
        ("(2)(A)(2) (B)", False),
        ("(2)(A)(1), (2) (B)", False),
        ("8 U.S.C. § 2020(2)(A)(2)", False),
        ("7 U.S.C. § 2020(3); 8 U.S.C. § 2020(2)(A)(2)", False),
    ],
)
def test_a_rule_counts_if_its_source_names_the_address(cited, counts):
    main, new = _findings(NESTED, [*KNOWN, cited], STATUTE)
    assert main == []
    assert (new == []) is counts


def test_a_section_sign_in_a_state_unit():
    source = "(a) Pay under this section. (b) File."
    unit = "us-al/statute/40-18-19"
    known = f"{unit}(a)"
    assert _findings(source, [known, "Ala. Code § 40-18-19(b)"], unit) == ([], [])
    assert len(_findings(source, [known, "7 U.S.C. § 40-18-19(b)"], unit)[1]) == 1


@pytest.mark.parametrize(
    "cited",
    ["7 CFR § 273.4(b)", "7 U.S.C. § 2020(b)", "7 CFR 273.4(b) (1)"],
)
def test_the_nearest_citation_stands_beside_the_place(cited):
    # The step doesn't read these as a citation of (b), so the reader sees them.
    source = "(a) Pay under this section. (b) File."
    _main, new = _findings(source, ["(a)", cited])
    assert len(new) == 1
    assert new[0].endswith(f"`(b) File.` Nearest citation: `{cited}`.")


def test_a_citation_of_a_descendant_does_not_count():
    source = (
        "(a) File under this section. (b) Exclude the following: (1) Cash, "
        "including: (A) Banknotes. (B) Coins."
    )
    for below in ("(b)(1)(A)", "(b)(1)(B)"):
        _main, new = _findings(source, ["(a)", below])
        assert len(new) == 1 and "perhaps paragraph (b) of" in new[0]


@pytest.mark.parametrize(
    ("quote", "counts"),
    [
        ("(b) Notify the State.", True),
        ("Notify   the", True),
        # No word, a part of one, words of a neighbour, and words not printed.
        ("(b)", False),
        ("otif", False),
        ("the State. (c) Sign", False),
        ("this section. (b) Notify", False),
        ("Notify nobody", False),
    ],
)
def test_a_rule_counts_if_it_quotes_the_paragraph(quote, counts):
    source = "(a) Pay under this section. (b) Notify the State. (c) Sign."
    main, new = _findings(source, ["(a)", "(c)"], excerpts=[quote])
    assert main == []
    assert (new == []) is counts


def test_a_quote_that_is_printed_twice_names_no_place():
    source = "(a) File under this section. (b) Pay $5. (c) Pay $5 again."
    assert len(_findings(source, ["(a)", "(c)"], excerpts=["Pay $5"])[1]) == 1


@pytest.mark.parametrize("words", ["Omitted.", "Reserved."])
def test_a_paragraph_that_states_nothing_is_left_out(words):
    source = f"(a) Pay under this section. (b) {words}"
    assert _listed(source) == ["b"]
    assert _findings(source, ["(a)"]) == ([], [])


@pytest.mark.parametrize(
    "words",
    [
        "Repealed.",
        "Repealed by Acts 2020, No. 12, § 1.",
        # The reader of repeal histories can't convert this number.
        f"Repealed by Acts 2020, {'1' * 4301}th Ex. Sess., No. 12, § 1.",
    ],
)
def test_a_repealed_paragraph_is_listed(words):
    source = f"(a) Pay under this section. (b) {words}"
    branches = completeness.recognize_source_structure(
        source, corpus_citation_path=UNIT
    )
    (issue,) = step.paragraph_after_reference_issues(
        {}, source, corpus_citation_path=UNIT, branches=branches
    )
    assert "`(b) Repealed" in issue


def test_a_quoted_sample_holds_no_paragraph():
    sample = "(a) Apply under this section. (b) Submit proof."
    source = f"(a) Print the following sample: “{sample}”"
    assert _findings(source, ["(a)"]) == ([], [])
    assert _listed(source.replace("“", "").replace("”", "")) != []
    # Single marks can be apostrophes, so this sample is listed as a perhaps.
    _main, new = _findings(source.replace("“", "‘").replace("”", "’"), ["(a)"])
    assert len(new) == 1 and "perhaps paragraph (b) of" in new[0]
    # A quotation that never ends doesn't show what it holds.
    assert _listed(f"(a) Print “this. {sample[4:]}") == []


def test_a_header_hides_no_paragraph():
    source = "(A) Rates (Cont.) (D) gross income. (B) The agency must verify wages."
    main, new = _findings(source, ["(A)"])
    assert len(main) == 1 and "Source branch (B)" in main[0]
    assert new == []


def test_a_cited_column_is_no_paragraph():
    source = "(a) Count items in col. (2) of the table. (b) File."
    assert _findings(source, ["(a)", "(b)"]) == ([], [])
    assert _listed(source) == ["b"]


@pytest.mark.parametrize(
    "source",
    [
        "(a) See PT. (b) “Eligibility” for exceptions.",
        "(a) See PT. (b) Eligibility for exceptions.",
        "(a) See S. (b) [Wisconsin law]",
        "(a) See S. (b) Wisconsin law.",
        "(a) See CL. (b) Exceptions.",
        "(a) See PO. (b) Eligibility.",
        "(a) See Pt. (b) Exceptions.",
        "(a) See U.S. (b) Exceptions.",
        "(a) File by 5 p.m. (b) Notify.",
        "(a) See schd. (b) Exceptions.",
        "(a) See Fig. (b) Exceptions.",
        "(a) See the art. (b) Exceptions.",
        "(a) See item a. (b) Exceptions.",
    ],
)
def test_a_shortened_word_ends_no_sentence(source):
    assert _findings(source, ["(a)"]) == ([], [])


@pytest.mark.parametrize("end", ["the Act", "SNAP", "1996", "(c)", "section 1396a"])
def test_these_words_end_a_sentence(end):
    assert _listed(f"(a) File under {end}. (b) Notify.") == ["b"]


@pytest.mark.parametrize(
    "source",
    [
        "(a) First.\n(١) Regulations.",
        "(a) First.\n(İ) Regulations.",
        "(a) File under the Act. (١) Regulations. (İ) Rules.",
    ],
)
def test_labels_that_are_not_ascii_are_skipped(source):
    assert _listed(source) == []
    _findings(source, ["(a)"])


def test_a_cited_roman_numeral_hides_no_letter():
    source = (
        "(a) First.\n(b) Second.\n(h) File under the Act. (i) Apply clause (ii) of "
        "paragraph (4). (j) Give notice."
    )
    assert _listed(source) == ["i", "j"]
    main, new = _findings(source, ["(a)", "(b)", "(h)", "(i)"])
    assert main == []
    assert len(new) == 1 and "paragraph (j) of" in new[0]


def test_a_first_roman_numeral_is_no_next_letter():
    source = "(h) File under the Act. (i) Apply. (ii) Sign. (iii) Pay."
    assert _listed(source) == []


def test_a_time_of_day_is_left_as_it_is():
    source = (
        "(a) Pay under the Act. (b) File by 5 p.m. (c) A receipt is required. "
        "(d) Notify."
    )
    assert _listed(source) == ["b"]


@pytest.mark.parametrize(
    "source",
    [
        "(a) File under the Act.  (b) Notify.",
        "(a) File under the Act; (b) Notify.",
        "(a) File under the Act. (b) notify.",
        "(a) File under the Act. (b)(1) Notify.",
        "(a) File under the Act. (c) Notify.",
        "(a) File under the Act. (B) Notify.",
        "(1) File under the Act. (02) Notify.",
        "(a) File under the Act. (b) “Notice” is a letter.",
        "File under the Act. (b) Notify.",
    ],
)
def test_what_is_not_clear_is_not_listed(source):
    assert _listed(source) == []


def _branch(source, *path):
    """A paragraph of an outline that goes on to the end of the text."""
    start = source.index(f"({path[-1]})")
    return completeness.SourceStructureBranch(
        path=tuple(label.lower() for label in path),
        kind="paragraph",
        label=path[-1],
        text=source[start:],
        start=start,
        end=len(source),
    )


def test_two_open_series_with_the_same_next_label_are_not_clear():
    source = "(h) One. (i) File under the Act. (ii) Pay. (j) Sign."
    outline = [_branch(source, "h"), _branch(source, "h", "i")]
    listed = step.paragraph_beginnings(source, outline)
    assert ["/".join(item.labels) for item in listed] == ["h/ii"]
    source = "(1) One. (a) Two; (1) File under the Act. (2) Notify."
    first, second = _branch(source, "1"), _branch(source, "1", "a")
    third = completeness.SourceStructureBranch(
        path=("1", "a", "1"),
        kind="paragraph",
        label="1",
        text=source[18:],
        start=18,
        end=len(source),
    )
    assert step.paragraph_beginnings(source, [first, second, third]) == ()
    assert len(step.paragraph_beginnings(source, [third])) == 1


def test_a_series_ends_with_the_paragraph_above_it():
    source = "(a) File under the Act. (b) Notify."
    whole = _branch(source, "a")
    assert len(step.paragraph_beginnings(source, [whole])) == 1
    ended = completeness.SourceStructureBranch(
        path=("a",), kind="paragraph", label="a", text="(a) File", start=0, end=8
    )
    assert step.paragraph_beginnings(source, [ended]) == ()


def test_a_label_that_the_outline_has_elsewhere_is_not_listed():
    source = "(a) File under the Act. (b) Notify.\n(b) Pay.\n(c) Sign."
    assert _listed(source) == []


def test_a_paragraph_below_a_listed_one_keeps_its_place():
    source = "(a) Pay under this section. (b) File these: (1) a report. (2) A receipt."
    # The outline has (1) below (a), since it doesn't have (b).
    outline = [_branch(source, "a"), _branch(source, "a", "1")]
    listed = step.paragraph_beginnings(source, outline)
    assert ["/".join(item.labels) for item in listed] == ["b", "b/2"]
    assert [source[item.start : item.end] for item in listed] == [
        "(b) File these: ",
        "(2) A receipt.",
    ]


def test_a_paragraph_that_the_outline_has_there_is_not_listed():
    # Also if the outline has it below (a), with another address.
    source = "(a) File under the Act. (b) Notify."
    below = _branch(source, "a", "b")
    assert step.paragraph_beginnings(source, [_branch(source, "a"), below]) == ()


def test_a_label_that_is_not_printed_there_opens_no_series():
    source = "(a) File under the Act. (b) Notify."
    outline = [
        completeness.SourceStructureBranch(
            path=path, kind="paragraph", label="", text=source, start=0, end=len(source)
        )
        for path in (("a",), ("a", "1"))
    ]
    listed = step.paragraph_beginnings(source, outline)
    assert ["/".join(item.labels) for item in listed] == ["b"]


def test_blanks_before_a_label_change_nothing():
    source = (
        "(a) Pay under this section. (b) File these forms:\n  (1) The report under "
        "this section. (2) The receipt.\n(c) Sign."
    )
    assert _listed(source) == ["b", "2"]
    # The outline has (1) as a top paragraph, so the law's (b)(2) is a plain (2)
    # here. Only its words show that a rule has it.
    cited = ["(a)", "(1)", "(b)", "(b)(2)", "(c)"]
    assert len(_findings(source, cited)[1]) == 1
    assert _findings(source, cited, excerpts=["The receipt."]) == ([], [])


def test_other_countries_keep_their_findings():
    source = "(1) One applies under this section. (2) File."
    assert completeness.recognize_source_structure(source) != ()
    content = _content("uk/statute/ukpga/2007/3/4", ["(1)"])
    result = _analyzed(content, source, "uk/statute/ukpga/2007/3/4")
    assert CHECK not in {getattr(issue, "check", None) for issue in result.issues}


def test_an_excerpt_of_another_unit_does_not_count():
    source = "(a) Pay under this section. (b) File."
    content = _content(UNIT, ["(a)"], excerpts=["(b) File."])
    assert CHECK not in {
        getattr(issue, "check", None)
        for issue in _analyzed(content, source, UNIT).issues
    }
    other = content.replace(
        f"            corpus_citation_path: {UNIT}\n",
        "            corpus_citation_path: us/regulation/7/273/5\n",
    )
    assert other != content
    assert CHECK in {
        getattr(issue, "check", None) for issue in _analyze(other, source, UNIT).issues
    }


def test_a_record_of_who_may_set_a_value_does_not_count():
    source = "(a) Pay under this section. (b) File."
    record = (
        "  - name: authority\n    kind: source_relation\n    source: 7 CFR 273.4(b)\n"
        "    source_relation:\n      type: delegates\n"
    )
    result = _analyzed(_content(UNIT, ["(a)"]) + record, source, UNIT)
    assert CHECK in {getattr(issue, "check", None) for issue in result.issues}


def test_a_unit_that_is_proven_to_compute_nothing_has_no_finding(monkeypatch):
    source = "(a) Pay under this section. (b) File."
    content = _content(UNIT, []).replace("rules:\n", "rules: []\n")
    before = _analyze(content, source, UNIT)
    assert CHECK in {getattr(issue, "check", None) for issue in before.issues}
    monkeypatch.setattr(
        completeness, "non_computational_unit_issues", lambda *a, **k: ((), object())
    )
    after = _analyze(content, source, UNIT)
    assert CHECK not in {getattr(issue, "check", None) for issue in after.issues}


def test_the_finding_is_bounded_and_counts_the_rest():
    count = step.MAX_LISTED_PARAGRAPHS + 3
    source = "(1) Pay under this section. " + " ".join(
        f"({number}) File form {number} under this section."
        for number in range(2, count + 2)
    )
    _main, new = _findings(source, ["(1)"])
    assert len(new) == step.MAX_LISTED_PARAGRAPHS + 1
    assert new[-1] == "- and 3 more."


# 106 CMR 362.340, one line as stored, cut to the sentences beside the marks.
QUIT = (
    "(A) If a member quits, the household is disqualified. Good cause criteria "
    "are found in 106 CMR 362.340(C). (1) Applicant Households. The household "
    "shall be ineligible in accordance with 106 CMR 367.800: Disqualification "
    "Penalties. (2) Ongoing Households. Persons carry their sanction with them "
    "if they join a new household. (B) Definition of Unemployed. This differs "
    "from the 30-hour requirement as provided in 106 CMR 362.310(C)(8). "
    "(C) Voluntary Quit Good Cause Criteria. Good cause includes the following "
    "reasons: (1) Work demands that are unreasonable; (2) Acceptance of "
    "employment by the household member; (3) Acceptance of employment that "
    "requires the household to move. (D) Changes in Employment. A quit is no such "
    "change. (G) Voluntary Quit at Application. The Department shall certify the "
    "household in accordance with 106 CMR 364.110(A). (H) Voluntary Quit for "
    "Participating Household. The period shall comply with 106 CMR 367.800: "
    "Disqualification Penalties. (I) Ending a Disqualification. The member acts."
)


def test_the_page_of_the_issue():
    unit = "us-ma/regulation/106-cmr/362/340"
    main, new = _findings(QUIT, ["(A)"], unit)
    assert [line.split("perhaps ")[1].split(" of ")[0] for line in new] == [
        "provision (A)(2)",
        "provision (C)",
        "provision (H)",
    ]
    assert len(main) > 5


# 7 CFR 273.18(f) and (g)(1) as one stored row has them, in other words.
CLAIMS = (
    "( f ) Ways to pay.\n\nYou may collect a claim by: (1) Cutting the monthly amount. "
    "Follow the limits in paragraphs (g)(1) and (g)(3) of this section. (2) Cutting "
    "the amount on a card. Follow the limits in paragraph (g)(2) of this section. "
    "(3) Taking cash or a check. You need not take credit cards. (4) Holding back "
    "other State payments. Follow the limits in paragraph (g) of this section. "
    "(5) Asking for public service in lieu of payment. (6) Using the Treasury "
    "programs in paragraph (n) of this section.\n\n( g ) Ways to collect.\n\n"
    "( 1 ) Monthly cuts. As a State agency, you must: (i) Collect from the monthly "
    "amount, unless another household pays the same claim (see paragraph "
    "(g)(1)(vi) of this section). (ii) For a fraud claim, cut no more than $20. "
    "(iii) For any other claim, cut no more than $10."
)


def test_a_row_with_spaces_inside_its_labels():
    main, new = _findings(CLAIMS, ["(1)", "(2)"])
    # (3) to (6) stay top paragraphs, each with its own finding.
    for label in ("(3)", "(4)", "(5)", "(6)", "(i)"):
        assert sum(f"Source branch {label} at" in issue for issue in main) == 1
    assert len(new) == 2
    assert "`(ii) For a fraud claim, cut no more than $20.`" in new[0]
    assert "`(iii) For any other claim, cut no more than $10.`" in new[1]
    # The outline has (i) below (6), so only the words name (g)(1)(ii).
    assert len(_findings(CLAIMS, ["(1)", "(g)(1)(ii)"])[1]) == 2
    assert _findings(CLAIMS, ["(1)"], excerpts=["For a fraud claim"])[1] == new[1:]


def test_what_the_step_lists_for_any_row():
    """No row stops the step, and each beginning has the closed form."""

    pieces = ["(a)", "(b)", "(1)", "(2)", "(i)", "(ii)", "(A)", "(B)", "(١)", "(İ)"]
    pieces += [" ", ". ", "\n", " the Act. ", " File", " PT. ", "“", "—", "; ", "."]
    draw = random.Random(3216)
    for _ in range(400):
        source = "(a) " + "".join(draw.choices(pieces, k=draw.randint(1, 25)))
        branches = completeness.recognize_source_structure(
            source, corpus_citation_path=UNIT
        )
        starts = {branch.start for branch in branches}
        listed = step.paragraph_beginnings(source, branches)
        for item, after in itertools.zip_longest(listed, listed[1:]):
            assert item.start not in starts
            assert source[item.start - 2 : item.start] == ". "
            assert source[item.words_start].isupper()
            assert item.start < item.words_start < item.end <= len(source)
            assert after is None or item.end <= after.start
            assert not any(item.start < start < item.end for start in starts)
        assert len({item.path for item in listed}) == len(listed)
        assert not {item.path for item in listed} & {b.path for b in branches}
