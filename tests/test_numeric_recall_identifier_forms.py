"""Numbers that only name something leave numeric recall; a value beside them stays.

Section numbers, the numbers of an act or a form, and the year of a date are no
rule. ``PAGES`` holds pieces of public State pages; every other text is synthetic.
Both numeric gates read every case, and every look-alike puts a real value beside
the form, in the same shape.
"""

from __future__ import annotations

import functools
import time
import timeit

import pytest
import yaml

from axiom_encode.harness import numeric_recall_closed_forms as closed_forms
from axiom_encode.harness import numeric_recall_identifier_forms as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

RULE = "us-zz/regulation/agency/chapter-9/block-4"
PLAN = "us-zz/policy/cms/state-plan/approval-document/page-14"
CT = "us-ct/guidance/dss/parents/block-1"
IL = "us-il/statute/305/5/1"
OH = "us-oh/regulation/admin-code/5101-4/5101-4-2-02"
OK = "us-ok/regulation/title-340/50-7-1"
NC = "us-nc/manual/dhhs/fns/fns-360-benefit-levels--edition-2026-10/page-1"
OWN = "us-zz/manual/agency/snap/106-time-limits--edition-2026-08/page-1"
RUN = "us-zz/manual/agency/snap/600-standards--edition-2026-10/page-1"
WHOLE = "us-zz/manual/agency/fam/707-05-card-penalties/block-1"
CHECK = "complete-source-unit:numeric-recall/value-unnamed"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _module(*values: float) -> str:
    rules = [
        {
            "name": f"value_{index}",
            "kind": "parameter",
            "versions": [{"effective_from": "2026-10-01", "formula": value}],
        }
        for index, value in enumerate(values)
    ]
    return yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": rules})


def _typed(source: str, citation: str, *named: float) -> set[float]:
    """The values that the complete-source check asks of a module."""

    analysis = sc.analyze_complete_source_unit(
        _module(*named),
        source,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=INVENTORY,
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None) == CHECK
    }


def _counted(source: str, citation: str) -> set[float]:
    """The values of the occurrences that the encode eval counts."""

    return {
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=INVENTORY,
        )
    }


def _demanded(source: str, citation: str) -> set[float]:
    """The values that at least one of the two numeric gates demands."""

    return _typed(source, citation) | _counted(source, citation)


@pytest.fixture
def without_forms(monkeypatch):
    """Both gates with the forms of this module switched off."""

    def read(source: str, citation: str) -> tuple[set[float], set[float]]:
        with monkeypatch.context() as patch:
            patch.setattr(
                closed_forms, "identifier_form_spans", lambda *_args, **_kw: ()
            )
            return _typed(source, citation), _counted(source, citation)

    return read


def _assert_kept(without_forms, source: str, citation: str, kept: set[float]) -> None:
    """Each gate that demands `kept` with the forms off demands it with them on."""

    typed, counted = without_forms(source, citation)
    assert kept <= counted
    assert kept <= _counted(source, citation)
    assert kept & typed <= _typed(source, citation)


def _rules(source: str, citation: str) -> set[str]:
    return {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    } & set(forms.IDENTIFIER_FORM_RULES)


def test_every_rule_is_registered():
    assert set(forms.IDENTIFIER_FORM_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


# -- an OMB control number -------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "CMS-10434 OMB 0938-1188",
        "OMB No. 0938-1188 Expires soon.",
        "OMB Control Number: 0938‐1188",
        "OMB #: 0938-1188",
        "The OMB control number for this project is 0938-1188 (no fee).",
        "(Approved by the Office of Management and Budget under control number "
        "0584-0064)",
    ],
)
def test_an_omb_control_number_is_no_value(source):
    assert _demanded(source, PLAN) == set()
    assert _rules(source, PLAN) == {forms.RULE_OMB_NUMBER}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # The same digits in the same sentence, as an amount.
        ("OMB 0938-1188 allows $1,188 each month.", {1188.0}),
        ("OMB No. 0938-1188 within 30 days", {30.0}),
        # Behind one number, a range in the same shape.
        ("OMB No. 0938-1188 and 1500-2000 a month", {1500.0, 2000.0}),
        ("OMB No. 0938-1188 or 1500-2000 a month", {1500.0, 2000.0}),
        # The range itself behind the name of the office.
        # (`OMB 1500` alone is a reference on main, `2000` is not.)
        ("OMB 1500-2000 dollars", {2000.0}),
        ("OMB 1500-2000 in fees", {2000.0}),
        ("The limit of OMB is 1500-2000.", {1500.0, 2000.0}),
        ("OMB counts 1500-2000 forms", {1500.0, 2000.0}),
        ("OMB form fee $1500-2000", {1500.0, 2000.0}),
        # Without the label the digits prove nothing.
        ("The fee is 1500-2000.", {1500.0, 2000.0}),
        ("OMB No. 0938-118", {938.0, 118.0}),
        ("The code is 0938-1188.", {938.0, 1188.0}),
        ("OMB form 7 costs 215 dollars", {215.0}),
        # Only the first number of a list goes: what follows can be a range.
        ("OMB control numbers 0584-0064 and 0584-0083 apply.", {584.0, 83.0}),
    ],
)
def test_a_value_beside_an_omb_number_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, PLAN, kept)


# -- a Public Act ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("citation", "source"),
    [
        (CT, "A new state law (Public Act 24-81) raises the limit."),
        (CT, "Section 2 of public act 17-2 of the June special session"),
        (CT, "Public Act No. 05-280 applies."),
        (CT, "Under P.A. 24-81, the limit falls."),
        (IL, "the effective date of Public Act 99-170."),
        (IL, "amended by Public Act 103-592;"),
    ],
)
def test_the_number_of_a_public_act_is_no_value(citation, source):
    assert _demanded(source, citation) == set()
    assert _rules(source, citation) == {forms.RULE_PUBLIC_ACT}


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        (CT, "Public Act 24-81 pays $24 at age 81.", {24.0, 81.0}),
        (CT, "Public Act 24-81 and 18-64 as the ages", {18.0, 64.0}),
        (CT, "Under the public act 18-64 year olds pay.", {18.0, 64.0}),
        (CT, "Under the Public Act 18-64 adults pay.", {18.0, 64.0}),
        (CT, "Under the act 18-64 pay.", {18.0, 64.0}),
        (CT, "P.A. 18-64 members pay.", {18.0, 64.0}),
        # Only the first number of a list goes.
        (CT, "Public Acts 23-204 and 24-81 apply.", {24.0, 81.0}),
        # Another State does not number its acts so.
        (RULE, "Public Act 24-81 applies.", {24.0, 81.0}),
    ],
)
def test_a_value_beside_a_public_act_stays(without_forms, citation, source, kept):
    _assert_kept(without_forms, source, citation, kept)


# -- a rule number with a colon ----------------------------------------------------

CODE = "of the Administrative Code"


@pytest.mark.parametrize(
    ("citation", "source"),
    [
        (OH, f"in accordance with rule 5101:4-5-07 {CODE}."),
        (OH, f"See rules 5101:4-6-13 and 5101:4-6-15 {CODE}."),
        (OH, f"rules 5101:4-3-11.1 , 5101:4-3-19 and\n5101:4-3-09 {CODE}"),
        (OH, f"rules 5101:4-3-11,5101:4-3-19 {CODE}"),
        (OH, f"See rules 5101:4-6-13,\n5101:4-6-15 {CODE}."),
        (OH, f"Under rule 5101:4-2-07(B)(2) {CODE}."),
        (OH, f"provided in rules 5101:9-9-21 to 5101:9-9-21.1 {CODE}"),
        (OH, f"as described in rule 5101:1-3-12.12 {CODE}"),
        (OH, "with division 5101:6 of the\n Administrative Code;"),
        (OH, f"in Chapters 5101:4-2, 5101:4-5, and 5101:6-20 {CODE}"),
        (OK, "Refer to OAC 340:50-5-85 through 340:50-5-89."),
        (OK, "Refer to OAC 340:50-5-85 through OAC 340:50-5-89."),
        (OK, "as shown in OAC 340:50-9-5(j) and 340:50-7-6; and"),
        (OK, "as shown in (OAC) 340:50‑5‑7.1"),
        (OK, "as shown in OAC 340:50–5–85, the worker decides"),
        (OK, "per OAC 340-50-7-1."),
        (OK, "per OAC 340:50-5-7.\nThe worker decides."),
        (OK, "Oklahoma Administrative Code 340:10-4-1."),
        (OK, "(per OAC 340:65-5) or OAC 340:2."),
        (OK, "per OAC 340:50-9-4 to determine the date"),
        (OK, "Refer to OAC 340:50-7-6 for resource information."),
        (OK, "OAC 340:50-11-20, in which all receive it"),
        (OK, "OAC 340:50-11-111(d), categorically eligible households"),
        (OK, "OAC 340:50-11-111(f) for non-categorically eligible ones"),
        (OK, "OAC 340:50-11-111(b) and (2) of this subsection"),
        (OK, "OAC 340:50-9-1 (b)(1). The table follows."),
    ],
)
def test_the_number_of_a_state_rule_is_no_value(citation, source):
    spans = list(forms.identifier_form_spans(source, corpus_citation_path=citation))
    assert {rule for rule, _number, _match in spans} == {forms.RULE_STATE_RULE}
    left = list(source)
    for _rule, (start, end), _match in spans:
        left[start:end] = "x" * (end - start)
    # No part of a number stays behind: only the paragraphs in brackets do.
    assert ":" not in "".join(left) and "-1" not in "".join(left)
    asked = _demanded(source, citation)
    assert not asked & {5101.0, 340.0, 50.0, 85.0, 89.0, 111.0, 11.1, 7.1}


# What may stand behind a number that is a quantity after all, or behind a list.
QUANTITY_ENDS = [
    *(
        f"{dash}{unit}"
        for dash in "-‐‑–—−"
        for unit in ("day period", "minute break", "year‑old children", "bed home")
    ),
    *(f" {unit}" for unit in ("percent", "days", "hrs", "points", "USD", "€", "%")),
    *("/day", "€", "¢", "%", "½", " 1/2", " (days)", "(days)", " (percent)", " - 6"),
    *(" consecutive months", " a month", " monthly", " times the grant", " adults"),
    *(", in days", ", 6 days", " to 6 days", " or 6 days", " to ten days", " or more"),
    *(" and a half", " for each child", " x 3", ":1", " : 1", ":2-1", "\n1", "-\n1"),
    *(".\n1", ". 1", " .01", ".111", ".1.2", "-1", "1111", ", 100:1"),
]


@pytest.mark.parametrize("ending", QUANTITY_ENDS)
@pytest.mark.parametrize(
    ("citation", "number"),
    [
        (OH, "rule 5101:4-3-11"),
        (OH, "rules 5101:4-5-07 and 5101:4-3-11"),
        (OK, "OAC 340:50-9-5"),
        (OK, "OAC 340-50-9-5"),
        (OK, "OAC 340:50-5-85 through 340:50-9-5"),
    ],
)
def test_a_list_with_another_end_is_left_alone(citation, number, ending):
    # The end that the State prints stands there too, but not behind the number.
    source = (
        f"Under {number}{ending} {CODE}." if citation == OH else f"{number}{ending}."
    )
    spans = forms.identifier_form_spans(source, corpus_citation_path=citation)
    assert forms.RULE_STATE_RULE not in {rule for rule, _number, _match in spans}


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        (OH, "a ratio of 5101:4 applies; 4 members", {5101.0, 4.0}),
        (OH, f"rule 5101:4-5-07 {CODE} pays $5 for 7 days", {5.0, 7.0}),
        (OH, f"Under rule 5101:4-5-07 {CODE}, 35 per cent of earnings", {0.35}),
        (OH, f"Rule 5101:4-5-07 {CODE}: 100:1 is the ratio.", {100.0}),
        (OH, "Under rule 5101:4-5-07, 100:1 is the maximum ratio.", {100.0}),
        (OH, "rule 5101:4-3-11‑year‑old children", {3.0, 11.0}),
        (OK, "Under OAC 340:50-5-89, 120:1 is the staffing ratio.", {120.0}),
        (OK, "a ratio of 340:50 and 11 members", {340.0, 11.0}),
        (OK, "Refer to OAC 340:50-5-89 and 120:1.", {120.0}),
        (OK, "Refer to OAC 340:50, 120:1; and wait", {120.0}),
        (OK, "per OAC 340:50-5-89. The limit is $340.", {340.0}),
        (OK, "$9,730 OAC 317:35-5-42(g)(3).", {9730.0}),
        (OK, "Under OAC 340:50-5-89 and 100 hours of work", {100.0}),
        (OK, "within OAC 340:50-5-89, within 100 hours of work", {100.0}),
        (OK, "OAC 340:50-9-5 percent of income", {0.05, 9.0}),
        (OK, "OAC 340:50-9-5 days", {9.0}),
        (OK, "OAC 340-50-9-5 dollars", {50.0, 9.0, 5.0}),
        (OK, "OAC 340-50-9-5‑day period", {50.0, 9.0, 5.0}),
        (OK, "OAC 340:50-5-7.\n1 member", {7.0, 1.0}),
        # Another State's page.
        (RULE, "per OAC 340:50-5-85.", {5.0, 85.0}),
        (OK, f"in accordance with rule 5101:4-5-07 {CODE}.", {5.0, 7.0}),
    ],
)
def test_a_value_beside_a_state_rule_stays(without_forms, citation, source, kept):
    _assert_kept(without_forms, source, citation, kept)


def test_each_number_of_a_long_list_is_its_own_evidence():
    source = f"rules {', '.join(['5101:4-5-07'] * 1000)} {CODE}"
    found = [
        source[slice(*match)]
        for rule, _number, match in forms.identifier_form_spans(
            source, corpus_citation_path=OH
        )
        if rule == forms.RULE_STATE_RULE
    ]
    assert found == ["rules 5101:4-5-07"] + [", 5101:4-5-07"] * 999


TITLE = "Title 7 of the Code of Federal Regulations (7 § C.F.R. 273.2(j)(2))"


def test_a_title_that_the_text_names_twice_is_no_value(without_forms):
    source = f"They sign the form, per section 273.2(j)(2) of {TITLE}, and wait."
    assert _rules(source, OK) == {forms.RULE_CFR_TITLE}
    assert all(7.0 in gate for gate in without_forms(source, OK))
    assert 7.0 not in _demanded(source, OK)
    # Oklahoma prints it so. No other State's page has shown a need.
    _assert_kept(without_forms, source, RULE, {7.0})


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # Without the words before the bracket, or with another title in them.
        ("Applicants sign the form. (7 § C.F.R. 273.2(j)(2))", {7.0}),
        ("They sign the form, per 7 § C.F.R. 273.2(j)(2).", {7.0}),
        (TITLE.replace("Title 7", "Title 45"), {7.0}),
        (TITLE.replace("(7 §", "($7 §"), {7.0}),
        (TITLE.replace("(7 §", "(5 to 7 §"), {7.0}),
        (TITLE.replace("(7 §", "(7\n§"), {7.0}),
        (TITLE.replace("273.2(j)(2)", "273"), {7.0}),
        ("Children qualify until they turn 7 § C.F.R. 273.2", {7.0}),
        ("The fee is USD\n7 § C.F.R. 273.2", {7.0}),
        ("The ratio must be 5 : 7 § C.F.R. 273.2", {7.0}),
        ("Age (years)\tAuthority\n7\t§ C.F.R. 273.2", {7.0}),
        ("The fee is $ 7 § C.F.R. 273.2(j)(2).", {7.0}),
        ("Children aged 5 to 7 § C.F.R. 273.2(j)(2).", {5.0, 7.0}),
        ("USD 75 § C.F.R. 273.2(j)(2)", {75.0}),
    ],
)
def test_another_number_before_a_section_sign_stays(without_forms, source, kept):
    for citation in (OK, "us-ca/regulation/agency/chapter-9/block-4"):
        assert forms.RULE_CFR_TITLE not in _rules(source, citation)
        _assert_kept(without_forms, source, citation, kept)


@pytest.mark.parametrize("citation", [OH, OK])
@pytest.mark.parametrize(
    "piece",
    [
        "9",
        " ",
        "(1)",
        ".\n",
        "rules ",
        "OAC ",
        "7 § ",
        "Title 7 of the ",
        ", OAC 340:50-5-7",
        ", rule 5101:4-5-07",
    ],
)
def test_the_work_grows_with_the_length_of_the_text(citation, piece):
    cue = "rule 5101:4-5-07" if citation == OH else "OAC 340:50-5-89"

    def elapsed(size: int) -> float:
        # The end closes no list, so each start would read the rest again.
        source = f"{cue}{piece * size} 5 days"
        return min(
            timeit.repeat(
                lambda: list(
                    forms._state_rule_spans(source, corpus_citation_path=citation)
                ),
                timer=time.process_time,
                number=1,
                repeat=5,
            )
        )

    # Eight times the text takes about eight times as long, not 64 times.
    assert elapsed(4_000) < 32 * max(elapsed(500), 1e-3)


# -- the year of a date before an amount ------------------------------------------


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Effective October 1, 2026 $616", {616.0}),
        ("Effective October 1, 2026 $217 $229", {217.0, 229.0}),
        ("Effective Oct. 1, 2026\n$ 616", {616.0}),
        ("Effective Date: January 1st, 2026 $50.25 per month", {50.25}),
        # The same number as an amount, directly behind the date.
        ("Effective October 1, 2026 $2,026", {2026.0}),
        ("Effective October 1, 2026 $616 a month, 2026 meals", {616.0, 2026.0}),
        # The next sentence is about something else, and so is the one before.
        ("Effective October 1, 2026 $616 a month. Claims follow.", {616.0}),
        ("It counts after all.\nStandard\nEffective October 1, 2026 $616", {616.0}),
        ("HCUA\nEffective October 1, 2026 $616\nB. Allowance", {616.0}),
        (
            "Household Size 1-3 4 5 6+\nEffective October 1, 2026 $217 $229 $268 $308",
            {1.0, 3.0, 4.0, 5.0, 6.0, 217.0, 229.0, 268.0, 308.0},
        ),
    ],
)
def test_the_year_of_a_full_date_is_no_amount(source, kept):
    assert _demanded(source, RULE) == kept
    assert _rules(source, RULE) == {forms.RULE_DATE_YEAR}


@pytest.mark.parametrize(
    "source",
    [
        "Standard 2026 $616",
        "October 2026 $616",
        # Size 1, a limit of 2026 and an allotment: a row of a table.
        "October 1 2026 $616",
        "size 1, 2026 $616",
        "By October 1, 2,026 dollars $616",
        # Without `Effective` the date can be three columns of a table.
        "October 1, 2026 $616",
        "October 1, 2025 – September 30, 2026 $616",
    ],
)
def test_a_number_without_the_whole_date_stays(without_forms, source):
    _assert_kept(without_forms, source, RULE, {2026.0})
    assert _rules(source, RULE) == set()


@pytest.mark.parametrize(
    ("source", "year"),
    [
        # A birth date and a contract date that decide who gets the amount.
        ("Married, one spouse born before January 2, 1960 $16,525", 1960.0),
        ("For contracts signed on or after January 1, 1983 $50 is excluded.", 1983.0),
        ("Contracts signed between May 1, 1982 and January 1, 1983 $50", 1983.0),
        # The same with `effective` beside the condition.
        ("Contracts effective January 1, 1983 $50", 1983.0),
        ("If born before the date: Effective January 2, 1960 $16,525", 1960.0),
        ("Contracts signed on or after, Effective Date: January 1, 1983 $50", 1983.0),
        ("Issued before or after Effective January 1, 1983 $50", 1983.0),
        ("Issued between dates, Effective January 1, 1983 $50", 1983.0),
        # The sentence before the date, and a heading of two sentences.
        ("It is for claims. Effective October 1, 2026 $616", 2026.0),
        ("Rates for claims. All States\nEffective October 1, 2026 $616", 2026.0),
        # Words behind the amount that go on with the date.
        ("Effective October 1, 2026 $616 or 40 meals", 2026.0),
        # Other words for a limit in time, and a range in a row of a table.
        ("Contracts signed prior to January 1, 1983 $50", 1983.0),
        ("Effective October 1, 2025 through September 30, 2026 $616", 2026.0),
        ("Rates as of January 1, 2026 $616", 2026.0),
        ("Date Irrevocable July 16, 1977 - Aug. 14, 1991 $1,500", 1991.0),
    ],
)
def test_the_year_of_a_date_that_decides_stays(without_forms, source, year):
    _assert_kept(without_forms, source, RULE, {year})
    assert _rules(source, RULE) == set()


@pytest.mark.parametrize(
    "word",
    [
        *("claim", "claims", "filed", "date of service", "dates of service"),
        *("contract", "contracts", "coverage", "balance", "born", "prior to", "before"),
        *("after", "through", "until", "since", "as of", "between", "on or after"),
        "on or before",
    ],
)
def test_each_word_of_a_claim_or_a_comparison_keeps_the_year(without_forms, word):
    # In the heading above, in the same line, and in a line that goes on.
    for source in (
        f"The amount {word} this date\nEffective Date: January 1, 2026 $625",
        f"The amount {word} this date.\n\nEffective Date: January 1, 2026 $625",
        f"The amount {word} this date: Effective January 1, 2026 $625",
        f"Effective January 1, 2026 $625 a month,\nthe amount {word} this date.",
    ):
        _assert_kept(without_forms, source, RULE, {2026.0})
        assert _rules(source, RULE) == set()
    plain = "The amount on this date\nEffective Date: January 1, 2026 $625"
    assert _demanded(plain, RULE) == {625.0}


@pytest.mark.parametrize("word", ["for", "if", "when", "and", "or", "to"])
def test_words_that_go_on_from_the_date_keep_the_year(without_forms, word):
    for gap in (" ", "\n"):
        source = f"Effective January 1, 2026 $625{gap}{word} each new member"
        _assert_kept(without_forms, source, RULE, {2026.0})


# Colorado's rule 4.407.31, whose first sentence names an older date.
OLDER = (
    "Effective October 1, 2008, a four-tiered mandatory standard utility allowance "
    "deduction was implemented\nin determining a household's excess shelter deduction."
)
HCUA = "\nThe standard is as follows:\nHCUA Standard\nEffective October 1, 2025 $594"


def test_an_older_date_in_running_text_leaves_the_year_of_the_amount_free():
    # Main asks for the 2025 before the dollar sign, and never for the 2008.
    assert _demanded(OLDER + HCUA, RULE) == {4.0, 594.0}


@pytest.mark.parametrize(
    "other",
    [
        # The older sentence with an amount or a percentage of its own.
        OLDER.replace("deduction was", "deduction of $500 was"),
        OLDER.replace("deduction was", "deduction of 5% was"),
        OLDER.replace("deduction was", "deduction of 5 percent was"),
        # A second date alone on its line, in a row, in a column, and in figures.
        "Effective October 1, 2008",
        "HCUA Standard\nEffective October 1, 2024 $560",
        "HCUA Standard\nOctober 1, 2024 $560",
        "Effective October 1, 2024   Effective October 1, 2023",
        "Effective Date: 10/1/2024",
        "Effective October 2024",
    ],
)
def test_a_second_date_beside_amounts_keeps_the_years(without_forms, other):
    source = other + HCUA
    _assert_kept(without_forms, source, RULE, {2025.0})
    assert _rules(source, RULE) == set()


def test_the_same_date_twice_is_one_date():
    source = "Effective Date: 10/01/2025\nHCUA\nEffective October 1, 2025 $594"
    assert 2025.0 not in _demanded(source, RULE)


# -- a section number that the path proves -----------------------------------------


@pytest.mark.parametrize(
    ("citation", "source"),
    [
        (
            NC,
            "CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS AND MAXIMUM "
            "ALLOWABLE RESOURCES",
        ),
        (
            OWN,
            "Change #3 - 2026 May 1, 2026\n106.14 WORK REGISTRATION RULES\nThe office "
            "reads 106.15 COUNTING MONTHS WORKED",
        ),
    ],
)
def test_the_own_section_number_before_its_title_is_no_value(citation, source):
    assert not {360.01, 106.14} & _demanded(source, citation)
    assert _rules(source, citation) == {forms.RULE_OWN_SECTION_HEADING}


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        # The number of the section, as an amount in the same sentence.
        (OWN, "Section 106 Page 1 106.1 Purpose Pay $106.10 each.", 106.1),
        (OWN, "Section 106 Page 1 106.1 Purpose Work 106.1 hours.", 106.1),
        # An amount in the place of the number.
        (OWN, "Section 106 Page 1 $106.10 Purpose", 106.1),
        (OWN, "Section 106 Page 1 106.1 Dollars for one", 106.1),
        (OWN, "Section 106 Page 1 106.1 Conversion Factor", 106.1),
        # On a line of its own the path proves the section, not the subsection.
        (OWN, "The rule ends here. 106.50 Basic Grant", 106.5),
        (OWN, "The rule ends here.\n106.41 Work Registration\nPay it.", 106.41),
        (OWN, "The grant is 106.50 Work Registration", 106.5),
        (NC, "Maximum allowance 360.01 Household Size 1", 360.01),
        (NC, "The rule ends here. 360.01 Household Size 1", 360.01),
        (NC, "The rule ends here. 360.01 Shelter 1 $43", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 per month", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 dollars", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 hours", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 percent", 3.6001),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01% of", 3.6001),
        # Another section's number, and the header of another page.
        (OWN, "Section 106 Page 1 107.1 Standards and Limits", 107.1),
        (OWN, "Section 106 Page 2 106.1 Standards and Limits", 106.1),
        (NC, "Total 360.01 DEDUCTIONS AND MAXIMUM RESOURCES", 360.01),
        (
            NC,
            "CHANGE #04-2026 OCTOBER 01, 2026 $360.01 DEDUCTIONS AND MAXIMUM",
            360.01,
        ),
        (WHOLE, "707.06 Penalties for the Card", 707.06),
        (WHOLE, "The office pays 707.05 Penalties for the Card", 707.05),
        # Capitals that are no title: an acronym, or running text behind one word.
        (OWN, "Count it. 106.50 FPL applies.", 106.5),
        (OWN, "Count it.\n106.50 TANF", 106.5),
        (OWN, "Count it. 106.50 SNAP TANF cases count.", 106.5),
        (WHOLE, "707.05 SSI", 707.05),
        # A row of a quantity table, also for a title that is a heading elsewhere.
        (OWN, "Benefit amounts, in dollars:\n106.4 Work Registration", 106.4),
        (WHOLE, "Pay one of these:\n707.05 Penalties for the Card", 707.05),
        (
            WHOLE,
            "Benefit amounts, in dollars:\n700.01 Other Fees\n707.05 Penalties",
            707.05,
        ),
        (WHOLE, "Applicable rates, in percent:\n707.05 Penalties", 707.05),
        # The number in the title of this document is an amount.
        (
            "us-zz/manual/agency/faa/na-200-percent-standard/block-1",
            "The rule ends here. 200.5 Work Registration",
            200.5,
        ),
        # The header of a page and the whole number in the path don't prove it: a row
        # of a table can stand there.
        (OWN, "Section 106 Page 1 106.14 Standards and Limits", 106.14),
        (WHOLE, "707.05 Penalties for the Card\n\nThe office", 707.05),
        # Behind the change notice, rows of two sections, and a title in small letters.
        (
            NC,
            "CHANGE #04-2026 OCTOBER 01, 2026 360.01 BASIC GRANT AMOUNT\n420.01 "
            "SUPPLEMENTAL GRANT AMOUNT",
            360.01,
        ),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 Basic Grant", 360.01),
        # A title in capitals that names the value of a row.
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 MAXIMUM BENEFIT RATE", 360.01),
        # A regulation: only a manual has such pages.
        (RULE, "9.1 Purpose and Scope", 9.1),
    ],
)
def test_a_value_in_the_place_of_a_section_number_stays(
    without_forms, citation, source, kept
):
    _assert_kept(without_forms, source, citation, {kept})


# -- a run of numbered headings -----------------------------------------------------


@pytest.mark.parametrize(
    ("citation", "source"),
    [
        (OWN, "The time limit applies (see 106.14 below)."),
        (OWN, "For the exceptions refer to 106.14C for more."),
        (NC, "The conditions referenced in 360.04 Loss of eligibility apply."),
        (NC, "Use the allowance provided at 360.04 (G) instead."),
    ],
)
def test_the_own_section_number_in_a_reference_is_no_value(citation, source):
    assert _demanded(source, citation) == set()
    assert _rules(source, citation) == {forms.RULE_OWN_SECTION_REFERENCE}


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        (OWN, "See 106.14 and pay 106.14 to each.", 106.14),
        (OWN, "See 106.14 dollars for one.", 106.14),
        (OWN, "See 106.14 3 persons.", 106.14),
        (OWN, "The formula results in 106.14 for one.", 106.14),
        (OWN, "The unit pays in 106.14 parts.", 106.14),
        (OWN, "The sum described in $106.14 is paid.", 106.14),
        (OWN, "The conditions described in 107.14 apply.", 107.14),
        # `provided at` stands before amounts too; a range and a rate go on.
        (NC, "Benefits are provided at 360.04.", 360.04),
        (NC, "The grant is found at 360.04 Dollar Hall.", 360.04),
        (NC, "The sums described in 360.04 to 425.25 count.", 360.04),
        (NC, "The sum described in 360.04 a month counts.", 360.04),
        # One digit behind the point: a decimal is printed so, a section isn't.
        (OWN, "Count it; see 106.5; then stop.", 106.5),
        (OWN, "The conditions described in 106.4 apply.", 106.4),
    ],
)
def test_a_value_behind_other_words_stays(without_forms, citation, source, kept):
    _assert_kept(without_forms, source, citation, {kept})


PAGE = (
    "MANUAL Section 600\n\nPage 1 1.1 Standards for Eligibility A. The table is on "
    "page 3 of this part. 1.2 Formula Calculation A. Round the product up. The "
    "office pays at least $25 1.3 Deduction Standards Household of 4 $229 Shelter "
    "$205.66"
)


def test_a_run_of_headings_is_released_and_its_amounts_stay():
    demanded = _demanded(PAGE, RUN)
    assert not {1.1, 1.2, 1.3} & demanded
    assert {25.0, 229.0, 205.66} <= demanded
    assert _rules(PAGE, RUN) == {forms.RULE_SECTION_RUN}
    # A module that names every amount passes, and one that forgets one doesn't.
    assert _typed(PAGE, RUN, *demanded) == set()
    assert _typed(PAGE, RUN, *(demanded - {205.66})) == {205.66}


@pytest.mark.parametrize(
    ("old", "new", "kept"),
    [
        # The next number of the run as a factor or an amount.
        ("1.3 Deduction Standards", "1.3 percent of it", 1.3 / 100),
        ("1.3 Deduction Standards", "1.3 Conversion Factor", 1.3),
        ("$25 1.3 Deduction Standards", "$1.3 Deduction Standards", 1.3),
        ("$205.66", "$205.66 times 1.3", 1.3),
        ("$205.66", "1.65 Shelter Share", 1.65),
        # The next number of the run at the end of a sentence about a factor.
        ("$25 1.3 Deduction", "$25. Multiply by 1.3 Deduction", 1.3),
        ("$25 1.3 Deduction", "$25 for 4 1.3 Deduction", 1.3),
        # A gap, one member, no header, no sentence between, one title word.
        ("1.2 Formula", "1.4 Formula", 1.4),
        ("1.2 Formula", "Formula", 1.3),
        ("Page 1 1.1", "Pay 1.1", 1.1),
        ("Page 1 1.1", "Page 2 1.1", 1.1),
        ("A. Round the product up. The office pays at least $25", "of $25", 1.3),
        ("1.2 Formula Calculation", "1.2 Standards of Count", 1.2),
    ],
)
def test_a_broken_run_keeps_its_numbers(without_forms, old, new, kept):
    source = PAGE.replace(old, new)
    assert source != PAGE
    _assert_kept(without_forms, source, RUN, {kept})


@pytest.mark.parametrize(
    "source",
    [
        "Section 600\n\nPage 1 1.1 1.2 1.3 are the factors.",
        "Section 600\n\nPage 1 Factor 1.1 Household Size 1.2 Household Size",
        "Section 600\n\nPage 1 1.1 Adult One. 1.2 Adult Two. 1.3 Adult Three.",
        "Section 600\n\nPage 1 1.1 Rural homes pay the whole rent. 1.2 Urban homes pay a "
        "small part.",
    ],
)
def test_a_row_of_rates_is_no_run(without_forms, source):
    _assert_kept(without_forms, source, RUN, {1.1, 1.2})


def test_a_run_under_a_quantity_caption_is_a_table(without_forms):
    rows = "1.1 Shelter\n1.2 Phone\n1.3 Water"
    _assert_kept(
        without_forms, f"Benefit amounts, in dollars:\n{rows}", RUN, {1.1, 1.2, 1.3}
    )


def test_two_headings_behind_the_header_are_a_run():
    source = (
        "Section 600 Page 1 1.1 Standards for All The office reads them aloud each day. "
        "1.2 Formula Calculation The office adds $25."
    )
    assert _demanded(source, RUN) == {25.0}
    # Without the header two of them prove nothing.
    assert {1.1, 1.2} <= _demanded(source.replace(" Page 1", "\n"), RUN)


def test_a_run_of_three_on_its_own_lines_stays(without_forms):
    text = "The office reads them aloud on the first day of the month."
    rows = f"1.1 Shelter {text}\n1.2 Phone {text}\n1.3 Water {text}"
    _assert_kept(without_forms, rows, RUN, {1.1, 1.2, 1.3})


# -- a footnote ---------------------------------------------------------------------

MEMO = "us/guidance/usda/fns/energy-memo/page-1"


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            "It contains an elderly1 or disabled member. The payment was $20. "
            "1 For SNAP purposes, an elderly member is 60 years of age or older.",
            {20.0, 60.0},
        ),
        (
            "It counts every vehicle.1 It pays $50 to a driver.2\n1 See the rule on cars "
            "that the office wrote\nthis spring.\n2 A driver is a member who has a "
            "license and drives the car.",
            {50.0},
        ),
        # The same number as an amount or a count, also inside the note.
        (
            "An elderly1 member lives there. 1 The limit is 1 car for each of the "
            "members.",
            {1.0},
        ),
    ],
)
def test_the_mark_of_a_footnote_is_no_value(source, kept):
    assert _demanded(source, MEMO) == kept
    assert _rules(source, MEMO) == {forms.RULE_MARKED_NOTE}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # No mark, another mark, or a mark that comes later.
        ("An elderly member lives there. 1 For SNAP purposes, ask.", {1.0}),
        ("An elderly2 member lives there. 1 For SNAP purposes, ask.", {1.0}),
        ("It ends here. 1 For SNAP purposes, ask an elderly1 member.", {1.0}),
        # The number counts what follows, or stands inside a sentence.
        ("An elderly1 member lives there. 1 Vehicle is excluded.", {1.0}),
        ("An elderly1 member lives there. 1 Member pays $5.", {1.0, 5.0}),
        (
            "An elderly1 member lives there.\n1 For each child in school the unit gets a "
            "meal on every day.",
            {1.0},
        ),
        # Two notes of one number: the page doesn't say which one the mark means.
        ("An elderly1 member lives there.\n1 For SNAP, ask.\n1 For TANF, ask.", {1.0}),
        ("An elderly1 member lives there.\n1 In 5 units pays.", {1.0, 5.0}),
        ("An elderly1 member lives there. The limit is 1 For all.", {1.0}),
        ("An elderly1 member lives there. It pays $1 For all.", {1.0}),
        # Two such numbers: the page doesn't say which one the mark means.
        ("An elderly1 member. 1 For all it holds. 1 For none it holds.", {1.0}),
        (
            "An elderly1 member lives there.\n1 For SNAP the office asks for a card of the "
            "member.\n1 For TANF the office asks for a letter of the member.",
            {1.0},
        ),
        # A mark whose lower numbers are missing.
        (
            "A member18 lives there.\n18 If the member works the unit counts every "
            "dollar of it.",
            {18.0},
        ),
        # Rows of a table: the name of the table is no mark, a short row, and a number
        # without its mark.
        (
            "See Table1 for ages.\n1 If the member is employed and lives in the unit all "
            "year.",
            {1.0},
        ),
        ("See table1 for ages.\n1 If employed.", {1.0}),
        # In a text with lines, a note opens its line.
        (
            "The payment is low.\nAn elderly1 member lives there. 1 For SNAP purposes, a "
            "member is a person who lives in the unit.",
            {1.0},
        ),
        # Two lines with the number, and rows that go on over a line.
        (
            "An elderly1 member lives there.\n1 car\nIt is old.\n1 For SNAP purposes, a "
            "member is a person who lives in the unit.",
            {1.0},
        ),
        (
            "Number of vehicles excluded1\n1 If the vehicle is used to get to work\nand "
            "back on every day of the week.\n2 Otherwise.",
            {1.0, 2.0},
        ),
        # A row whose number has no mark, somewhere else on the page.
        (
            "An elderly1 member lives there.\n1 For SNAP purposes, a member is a person "
            "who lives in the unit.\nIt is so.\n4 If the member is away.",
            {1.0, 4.0},
        ),
        # The same rows in a text without lines.
        (
            "Number of vehicles excluded1. 1 If the vehicle is used to get to work and "
            "back on every day. 2 Otherwise.",
            {1.0, 2.0},
        ),
        (
            "See table1 for ages.\n1 If the member is employed and lives in the unit all "
            "year.\n2 If the member is unemployed.",
            {1.0, 2.0},
        ),
    ],
)
def test_a_count_in_the_place_of_a_footnote_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, MEMO, kept)
    assert _rules(source, MEMO) == set()


def test_the_first_of_two_neighbouring_rows_stays(without_forms):
    source = (
        "It counts every vehicle.1 It pays $50 to a driver.2\n1 See the rule on cars "
        "that the office wrote this spring.\n2 A driver is a member who has a license "
        "and drives the car."
    )
    _assert_kept(without_forms, source, MEMO, {1.0})
    assert 2.0 not in _demanded(source, MEMO)


# -- the count of a list ---------------------------------------------------------------

ITEMS = (
    " 1. The unit is not barred; and 2. The unit has income; and 3. The unit is here; "
    "and 4. The unit has a notice."
)
ALL = " to be eligible. The member must meet all of the following criteria:"


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Members must meet four (4) criteria" + ALL + ITEMS, set()),
        (
            "Members must meet four (4) criteria" + ALL + ITEMS + " It has 4 cars.",
            {4.0},
        ),
        # North Carolina calls the SNAP household an FNS unit.
        (
            "FNS units must meet four (4) criteria. The FNS unit must meet all of the "
            "following criteria:" + ITEMS,
            set(),
        ),
        ("Meet four (4) eligibility criteria" + ALL + ITEMS, set()),
        *(
            (
                f"Members must meet four (4) {noun}. The member must meet all of the "
                f"following {noun}:" + ITEMS,
                set(),
            )
            for noun in ("requirements", "conditions", "tests")
        ),
    ],
)
def test_the_count_of_the_list_behind_it_is_no_value(source, kept):
    assert _demanded(source, NC) == kept
    assert forms.RULE_LIST_COUNT in _rules(source, NC)


@pytest.mark.parametrize(
    "word",
    [
        *("visit", "visits", "service", "services", "treatment", "item", "items"),
        *("unit", "units", "day", "week", "month", "12-month", "quarter", "year"),
        *("period", "pregnancy", "pregnancies", "admission", "person", "persons"),
        *("amount", "daily", "weekly", "monthly", "quarterly", "annual", "yearly"),
    ],
)
def test_each_word_of_an_allowance_keeps_the_count(without_forms, word):
    for source in (
        f"Members must meet four (4) criteria, {word} by {word}" + ALL + ITEMS,
        f"By {word}, members must meet four (4) criteria" + ALL + ITEMS,
    ):
        _assert_kept(without_forms, source, NC, {4.0})
        assert forms.RULE_LIST_COUNT not in _rules(source, NC)


@pytest.mark.parametrize(
    "source",
    [
        # The name of the household leaves the search; the sentence is still searched.
        "The FNS unit must meet four (4) criteria for units of care. The FNS unit must "
        "meet all of the following criteria:" + ITEMS,
        "Each fns unit must meet four (4) criteria" + ALL + ITEMS,
        "The Unit must meet four (4) criteria" + ALL + ITEMS,
        "Allow four (4) units of care. It gets all of the following units:" + ITEMS,
        "Allow four (4) units per month. It gets all of the following units:" + ITEMS,
        "The FNS unit may receive four (4) units of care. The FNS unit gets all of the "
        "following units:" + ITEMS,
    ],
)
def test_a_count_of_units_stays(without_forms, source):
    _assert_kept(without_forms, source, NC, {4.0})
    assert forms.RULE_LIST_COUNT not in _rules(source, NC)


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # A period, a number of people, a limit.
        ("The member must wait four (4) months" + ALL + ITEMS, 4.0),
        ("The member must wait ten (10) days.", 10.0),
        ("The home has four (4) members" + ALL + ITEMS, 4.0),
        ("The member has four (4) or more criteria" + ALL + ITEMS, 4.0),
        ("The member must meet at least four (4) criteria" + ALL + ITEMS, 4.0),
        ("The member must meet any four (4) criteria" + ALL + ITEMS, 4.0),
        ("The member must meet four (4) of the following criteria:" + ITEMS, 4.0),
        # The list isn't said to be all of them, or is a list of something else.
        ("The member must meet four (4) criteria:" + ITEMS, 4.0),
        (
            "Members must meet four (4) criteria. Choose from the following criteria:"
            + ITEMS,
            4.0,
        ),
        ("The member must meet four (4) conditions" + ALL + ITEMS, 4.0),
        ("The member must meet four (4) criteria. All of these apply:" + ITEMS, 4.0),
        # A count of something that is no requirement.
        (
            "The member makes four (4) contacts. The member makes all of the following "
            "contacts:" + ITEMS,
            4.0,
        ),
        # No list, or a list with another number of items.
        ("The member must meet four (4) criteria.", 4.0),
        ("Members must meet five (5) criteria" + ALL + ITEMS, 5.0),
        ("Members must meet four (4) criteria" + ALL + ITEMS + " 5. It pays.", 4.0),
        ("Members must meet four (4) criteria" + ALL + ITEMS.replace("3. ", ""), 4.0),
        # Word and number differ.
        ("Members must meet four (5) criteria" + ALL + ITEMS, 4.0),
        ("Members must meet five (4) criteria" + ALL + ITEMS, 5.0),
    ],
)
def test_a_count_that_is_a_rule_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, NC, {kept})
    assert forms.RULE_LIST_COUNT not in _rules(source, NC)


# -- the time of a digital signature ---------------------------------------------------


@pytest.mark.parametrize(
    "zone", ["-04'00'", "+05'30'", "-04" + chr(0x2019) + "00" + chr(0x2019)]
)
def test_the_time_zone_of_a_signature_is_no_value(zone):
    source = f"Signed by A. Date: 2026.08.21 PERSON 10:39:52 {zone} It pays $217."
    assert _demanded(source.replace("Signed by A.", "It is"), MEMO) > {217.0}
    assert _demanded(source, MEMO) == {217.0}
    assert _rules(source, MEMO) == {forms.RULE_SIGNATURE_ZONE}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            "Signed by A. Date: 2026.08.21 10:39:52 -04'00' It pays $4 for 4 days.",
            {4.0},
        ),
        # The signature without its date, and the date without the signature.
        ("Signed by A. PERSON 10:39:52 -04'00' It pays $217.", {4.0}),
        ("Dated by A. Date: 2026.08.21 PERSON 10:39:52 -04'00' It pays $217.", {4.0}),
        # No clock time, or no whole offset behind it.
        ("The board is 14'06' long.", {14.0}),
        ("At 10:39:52 -04 pay 14 dollars.", {14.0}),
        ("At 10:39 the board is 14'06' long.", {14.0}),
    ],
)
def test_a_value_beside_a_time_zone_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, MEMO, kept)


# -- the title of a U.S. Code citation -----------------------------------------------------


CA = (
    "the federal Low-Income Home Energy Assistance Program (LIHEAP) (42 U.S.C. Sec. 8621 "
    "et seq.). A household that received the benefit in the previous 12 months is entitled "
    "to use the full standard utility allowance."
)


def test_the_california_page_loses_the_title_of_its_citation():
    assert _demanded(CA, "us-ca/statute/wic/18901.2") == {12.0}


def test_the_title_before_sec_is_no_value():
    source = "the program (42 U.S.C. Sec. 8621 et seq.) pays for 42 days"
    assert closed_forms.RULE_US_CODE_TITLE in {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=RULE
        )
    }
    assert [
        source[item.start - 10 : item.start]
        for item in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=RULE, extract_numeric_occurrences=INVENTORY
        )
    ] == [" pays for "]
    assert 42.0 in _demanded("It pays $42 U.S.C. Sec. 8621", RULE)


@pytest.mark.parametrize(
    "before", ["under ", "pursuant to\n", "the Act, ", "[", "Title "]
)
def test_a_word_or_a_mark_before_the_title_proves_the_citation(before):
    assert _demanded(f"It is paid {before}42 U.S.C. sec. 8621.", RULE) == set()


@pytest.mark.parametrize("gap", ["\n", " "])
def test_a_value_beside_a_column_of_laws_stays(gap):
    source = f"Delay in days Authority{gap}42 U.S.C. Sec. 8621"
    assert _demanded(source, RULE) == {42.0}


@pytest.mark.parametrize("word", ["Age", "ages", "Limit", "limits", "RATE", "rates"])
def test_a_title_under_a_column_of_ages_limits_or_rates_stays(word):
    law = "Under 18 U.S.C. Sec. 921"
    assert _demanded(f"{word} Authority\n{law}", RULE) == {18.0}
    assert _demanded(f"{word}\nAuthority\n\n{law}", RULE) == {18.0}
    assert _demanded(f"{word}\nAuthority\nLaw\n{law}", RULE) == set()


# -- made-up texts of two outside reviews, in which each number is a value ------------------

FNS_360 = "us-nc/manual/dhhs/fns/fns-360-benefit-levels/page-1"


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        (
            FNS_360,
            "Section 360 Page 1\n360.01 Basic Grant\n420.01 Supplemental Grant",
            [360.01, 420.01],
        ),
        (FNS_360, "Benefits are provided at 360.01 a month.", [360.01]),
        (FNS_360, "The grant is provided at 360.01 to 425.25.", [360.01, 425.25]),
        (
            RUN,
            "Multiply the grant by the number shown.\n1.1 Rural.\n1.2 Urban.\n1.3 Remote.",
            [1.1, 1.2, 1.3],
        ),
        (
            CT,
            "Under Public Acts 24-81 and 24-82, 30-60 minutes of care are covered.",
            [30.0, 60.0],
        ),
        (
            MEMO,
            "OMB control numbers 0938-1188 and 0584-0064; 1500-2000 applications weekly.",
            [1500.0, 2000.0],
        ),
        (
            MEMO,
            "See Table18.\nMinimum age\n18 If employed.\n21 If unemployed.",
            [18.0, 21.0],
        ),
        (
            MEMO,
            "Allow four (4) visits per year. Choose from the following visits: "
            "1. Dental. 2. Vision. 3. Medical. 4. Therapy.",
            [4.0],
        ),
        (
            MEMO,
            "Month and size, income cap, benefit\nOctober 1, 2026 $616",
            [616.0, 2026.0],
        ),
        (MEMO, "Apply a correction of 10:39:52 -04'30' minutes.", [4.0, 30.0]),
        (MEMO, "Delay in days Authority\n42 U.S.C. Sec. 8621", [42.0]),
    ],
)
def test_the_values_of_the_outside_review_stay(without_forms, citation, source, kept):
    typed, counted = without_forms(source, citation)
    assert set(kept) <= counted
    assert _counted(source, citation) >= set(kept)
    assert _typed(source, citation) >= set(kept) & typed
    if "Public Acts" not in source and "OMB" not in source:
        assert _typed(source, citation) == typed


FOUR = " 1. Dental. 2. Vision. 3. Medical. 4. Therapy."
APPLIES = " This limit applies to all of the following visits:" + FOUR


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            "Maximum benefit by date of service\nEffective July 1, 2024 $625\n"
            "Effective July 1, 2025 $680",
            {2024.0, 2025.0},
        ),
        ("Effective July 1, 2024   Effective July 1, 2025\n$625   $680", {2025.0}),
        ("Contracts Effective January 1, 2021 $1,500", {2021.0}),
        *(
            (f"{heading}\nEffective Date: January 1, 2026 $625", {2026.0})
            for heading in (
                "Claims filed on or after",
                "Claims Filed Prior to",
                "Coverage Through",
                "Balance as of",
            )
        ),
        (
            "Effective January 1, 2026 $625 for claims filed on or after that date.",
            {2026.0},
        ),
        ("Allow four (4) visits in a 12-month period." + APPLIES, {4.0}),
        ("Allow four (4) visits per pregnancy." + APPLIES, {4.0}),
        ("Allow four (4) visits per admission." + APPLIES, {4.0}),
        ("Allow four (4) visits per benefit period." + APPLIES, {4.0}),
        (
            "Number of vehicles excluded1\n1 If the vehicle is used to get to work.\n"
            "2 Otherwise.",
            {1.0, 2.0},
        ),
    ],
)
def test_the_second_review_gets_the_answer_of_main(without_forms, source, kept):
    typed, counted = without_forms(source, MEMO)
    assert kept <= counted
    assert _counted(source, MEMO) == counted
    assert _typed(source, MEMO) == typed


def test_a_released_heading_does_not_take_an_equal_amount_with_it():
    source = (
        "CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS AND MAXIMUM ALLOWABLE "
        "RESOURCES\nBenefits are provided at 360.01 a month."
    )
    view = sc.complete_source_numeric_recall_occurrences(
        source, corpus_citation_path=FNS_360, extract_numeric_occurrences=INVENTORY
    )
    assert [item.start for item in view if item.value == 360.01] == [
        source.rindex("360.01")
    ]
    assert 360.01 in _typed(source, FNS_360)


# -- pieces of public State pages ---------------------------------------------------------

T1 = (
    "FOOD AND NUTRITION SERVICES CERTIFICATION INCOME AND RESOURCES FNS 360 "
    "DETERMINING BENEFIT LEVELS\n\n1 Section 360 Change #04-2026 October 01, 2026 FNS "
    "360 Determining Benefit Levels CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS "
    "AND MAXIMUM ALLOWABLE RESOURCES A. Standard Allowance for Utilities 1. Heating and "
    "Cooling Standard Utility Allowance (SUA) 2. Non-Heating/Non-Cooling Basic Utility "
    "Allowance (BUA) 3. Telephone Utility Allowance (TUA)\n\nThe amount is automatically "
    "calculated by NC FAST. Effective October 1, 2026: Household Size Standard Deduction "
    "1 $217 2 $217 3 $217 4 $229 5 $268 6+ $308 Current SUA, BUA, and TUA Amounts Food and "
    "Nutrition Services Unit Size SUA BUA TUA 1 $659 $406 $43 5 or more $944 $584 $43"
)
T2 = (
    "FNS 220 CATEGORICAL ELIGIBILITY\n\n2 Section 220 Change #02-2024 October 01, 2024 "
    "Once determined expanded (200%) categorically eligible at application disposition, "
    "the FNS unit retains the determination unless one of the conditions referenced in "
    "220.04 Loss of Categorical eligibility. Non-citizens are not automatically "
    "categorically eligible. 220.03\n\nINELIGIBLE FOR CATEGORICAL ELIGIBILITY STATUS"
)
T3 = (
    "DEPARTMENT OF HUMAN SERVICES FAMILY INVESTMENT ADMINISTRATION Supplemental Nutrition "
    "Assistance Program (SNAP) Manual STANDARDS FOR INCOME AND DEDUCTIONS Section 600\n\n"
    "Page 1 1.1 Standards for Eligibility and Maximum Allotments A. The standards for the "
    "following appear in Section 600, page 3. 1. Column A - Maximum Gross Monthly Income "
    "Standards (130% of poverty). 2. Column B - Maximum Net Monthly Income Standards (100% "
    "of poverty). B. Standards 1, 2, and 3 are used to determine household eligibility and "
    "not for computing allotments. 1.2 Formula Calculation A. Multiply the household's net "
    "monthly income by 30%. B. Round the product up to the next whole dollar if any cents "
    "result. NOTE: In an initial month, if the allotment is less than $10, no benefit is "
    "issued. Except in an initial month, all eligible one- and two-person households must "
    "be issued the minimum allotment of $25 1.3 Deduction Standards Standard Deductions "
    "Household size up to and including 3 people $217 Household of 4 $229 Maximum Excess "
    "Shelter Deduction $769* Homeless Household Shelter Allowance $205.66 Standard Utility "
    "Allowance (SUA) $592 Telephone Standard $42 REVISED AUGUST 2026 1"
)
T2_LIST = (
    "E. Expanded (200%) Categorical Eligibility: FNS units must meet four (4) criteria "
    "to be considered expanded categorically eligible. The FNS unit must meet all of the "
    "following criteria: 1. The FNS unit does not meet the criteria for A, B, C or D "
    "above; and 2. The income of the household is at or below the 200% maximum allowable "
    "gross income limit; and 3. The FNS unit is not ineligible per FNS 220.03; and 4. The "
    "FNS unit has been notified of TANF funded services. The notification for TANF funded "
    "services is included on all state approved applications."
)
USDA = (
    "Section 10103 of the OBBB amends how State agencies treat receipt of a payment, "
    "depending on whether the household contains an elderly1 or disabled member. Prior to "
    "the OBBB, State agencies were required to make the HCSUA available to any household "
    "that received a payment in the current month or in the immediately preceding 12 "
    "months, that was greater than $20 annually under LIHEAA. This provision made no other "
    "changes related to how they are treated. 1 For SNAP purposes, an elderly member means "
    "a member of a household who is 60 years of age or older. Guidance documents lack the "
    "force and effect of law, unless expressly authorized by statute."
)
COLA = (
    "The standard deduction for household sizes 1 through 3 is $217. The homeless shelter "
    "deduction is $205.66. The resource limit is $3,000 and it is $4,750 for households "
    "where at least one person is age 60 or older. Sincerely, SAMPLE NAME Digitally signed "
    "by SAMPLE Date: 2026.08.21 NAME 10:39:52 -04'00' for the Associate Administrator"
)
T4 = (
    "Women who are pregnant or post-partum, with household income at or below a standard "
    "established by the state. CMS-10434 OMB 0938-1188 Package Header Package ID "
    "IA2025MS0002O The state uses the following income standard for this group: FPL 215.00%"
)
T5 = (
    "A new state law (Public Act 24-81) has lowered the income limit for parents and "
    "caretaker relatives to qualify for HUSKY A health coverage from 160% to 138% of the "
    "federal poverty level (FPL). This change starts October 1, 2024."
)
NC_220 = "us-nc/manual/dhhs/fns/fns-220-categorical-eligibility/page-2"
MD_600 = "us-md/manual/dhs/snap/600-standards--edition-2026-10/page-1"
IA = "us-ia/policy/cms/medicaid-state-plan/spa/ia-25-0019/approval-document/page-14"
CO = "us-co/regulation/10-ccr-2506-1/4.407.31"

# Two passages of the Ohio page on categorical eligibility.
T_OH = (
    "(1) SNAP one hundred\n thirty per cent gross income limit;\n"
    "(b) Any member of the assistance group is ineligible because of a\n failure to "
    "comply with requirement of rules 5101:4-3-11.1 , 5101:4-3-19 and\n 5101:4-3-09 "
    "of the Administrative Code;\nThe county agency is to issue restored benefits "
    "within ten days, if necessary,\n and begin regular issuances. A certification "
    "period is to be established as\n described in rule 5101:4-5-03 of the "
    "Administrative Code."
)
T_OK = (
    "The household is included in determining eligibility for the Supplemental "
    "Nutrition Assistance Program (SNAP) for categorically eligible households, per "
    "Section 273.2(j)(2) of Title 7 of the Code of Federal Regulations (7 § C.F.R. "
    "273.2(j)(2)) and Oklahoma Administrative Code (OAC) 340:50-11-111 through "
    "340:50-11-115."
)
PAGES = [
    pytest.param(
        "us-oh/regulation/agency-5101-4/chapter-5101-4-2/rule-5101-4-2-02",
        T_OH,
        {3.0, 5.0, 9.0, 11.1, 19.0, 5101.0},
        {1.3, 10.0},
        id="oh-categorical",
    ),
    pytest.param(
        "us-ok/regulation/oac/340/50/340-50-7-1",
        T_OK,
        {7.0, 11.0, 111.0, 115.0, 340.0},
        set(),
        id="ok-categorical",
    ),
    pytest.param(NC, T1, {360.01}, {217.0, 308.0, 659.0, 584.0}, id="nc-360"),
    pytest.param(NC_220, T2, {220.04}, {2.0}, id="nc-220"),
    pytest.param(NC_220, T2_LIST, {4.0}, {2.0}, id="nc-220-list"),
    pytest.param(MEMO, USDA, {1.0}, {12.0, 20.0, 60.0}, id="usda-energy-aid"),
    pytest.param(
        "us/guidance/usda/fns/snap-fy2027-cola/page-2",
        COLA,
        {4.0},
        {1.0, 3.0, 60.0, 205.66, 217.0, 3000.0, 4750.0},
        id="usda-amounts",
    ),
    pytest.param(
        "us-ma/regulation/106-cmr/364/400",
        "Shelter costs in excess of 50 percent count. The household may claim the "
        "deduction provided at 364.400 (G) or the Standard Utility Allowance provided at "
        "364.400 (G)(2), and expenses above $35 a month for a household size of six.",
        {364.4},
        {0.5, 6.0, 35.0},
        id="ma-364",
    ),
    # The PDF prints the fi of `Definition` as one letter.
    pytest.param(
        "us-md/manual/dhs/snap/115-categorical-eligibility--edition-2026-12/page-1",
        "CATEGORICAL ELIGIBILITY Section 115 Page 1 1.1 De" + chr(0xFB01) + "nition "
        "Categorical eligibility means that the household has income below 200 percent of "
        "the level. 1.2 Categorically Eligible Individuals and Households It pays less "
        "than $10.",
        {1.1, 1.2},
        {2.0, 10.0},
        id="md-115",
    ),
    # The 1.3 of `130% of poverty` stays, so 1.3 is no released value here.
    pytest.param(
        MD_600, T3, {1.1, 1.2}, {0.3, 1.3, 10.0, 25.0, 205.66, 592.0}, id="md-600"
    ),
    pytest.param(IA, T4, {1188.0}, {2.15}, id="ia-pregnant"),
    pytest.param(CT, T5, {24.0, 81.0}, {1.6, 1.38}, id="ct-parents"),
    pytest.param(
        CO,
        "HCUA Standard\nEffective October 1, 2026 $616\nB. Basic Utility Allowance (BUA)",
        {2026.0},
        {616.0},
        id="co-utility",
    ),
]


@pytest.mark.parametrize(("citation", "source", "released", "kept"), PAGES)
def test_a_public_page_loses_the_names_and_nothing_else(
    without_forms, citation, source, released, kept
):
    typed, counted = without_forms(source, citation)
    assert released <= counted
    assert _counted(source, citation) == counted - released
    assert _typed(source, citation) == typed - released
    assert kept <= typed - released


def test_the_section_number_goes_and_the_equal_rate_stays():
    """In the Maryland page 1.3 is a section number and `130%`."""

    kept = [
        T3[item.start : item.end]
        for item in sc.complete_source_numeric_recall_occurrences(
            T3, corpus_citation_path=MD_600, extract_numeric_occurrences=INVENTORY
        )
        if item.value == 1.3
    ]
    assert kept == ["130"]
    assert 1.3 in _typed(T3, MD_600)


# -- the scope and the records ---------------------------------------------------------


def test_no_form_is_read_outside_the_us():
    source = "OMB 0938-1188. Public Act 24-81. October 1, 2026 $616"
    assert _rules(source, "ca/policy/agency/page-1") == set()


def test_each_release_is_recorded_with_its_rule_and_place():
    records: list[dict] = []
    source = "OMB 0938-1188 Effective October 1, 2026 $616"
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=PLAN,
        extract_numeric_occurrences=INVENTORY,
        discharge_records=records,
    )
    found = {
        item["rule"]: source[slice(*item["span"])]
        for item in records
        if item["rule"] in forms.IDENTIFIER_FORM_RULES
    }
    assert found == {
        forms.RULE_OMB_NUMBER: "0938-1188",
        forms.RULE_DATE_YEAR: "2026",
    }
