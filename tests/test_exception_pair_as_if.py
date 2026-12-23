"""An "as if" says how a rate is worked out, not when it applies.

"For a lone flyer, at the rate in Part 1 as if Wind Test 3 applied" sets a rate for lone
flyers. A pair of cases on the lone flyer counts when the module gives the Wind Test 3
rate to lone flyers and to nobody else. Every other clause is read as before.

One clause is real: clause 2(b)(ia) of Schedule 18 of New Zealand's Social Security Act
1964. The next one gives it the opening words of regulation 18(1)(b) of the Social
Security Regulations 2018; the clause numbers in it are made up. So are all other
provisions, modules and cases, except where a test names the law.
"""

import re
import time

import pytest
import yaml

from axiom_encode.harness import as_if_witness as aw
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

LONE = (
    "For a lone flyer, at the rate in Part 1 as if Wind Test 3 applied to that rate "
    "instead of Wind Test 1."
)
# In a plain condition the check accepts each pair below, so what refuses one is the
# "as if".
PLAIN = "If the person is a lone flyer, the kite fee is another rate."
SCHEDULE_18 = (
    "in the case of a sole parent, at the appropriate maximum rate in item 1(ba) or "
    "(c) of Schedule 9 as if Income Test 3 applied to that rate instead of Income "
    "Test 1; or"
)
REGULATION_18 = (
    "(b) for a sole parent, at the appropriate maximum rate in clause 1(e) or (f) of "
    "Part 1 of Schedule 4 of the Act as if Income Test 3 applied to that rate instead "
    "of Income Test 1:"
)
RATES = {"wind_test_3_rate": 70, "wind_test_1_rate": 40, "usual_rate": 40}
FEE = "if lone_flyer: wind_test_3_rate\nelse: wind_test_1_rate"


def check(
    source,
    rules,
    cases,
    citation="nz/regulation/kites/section/4",
    quotes=None,
    dtypes=None,
    rows=False,
):
    """The finding about conditions of the source that lack a pair of cases.

    ``rules`` maps a name to its formula, or to the formulas of several start dates. A
    case is its inputs and its outputs. ``quotes`` maps a rule to what it quotes, with
    the citation if that is another one; the other rules quote the whole source. With
    ``rows`` the cases are written as table rows.
    """

    def dtype(value):
        kinds = {bool: "Judgment", str: "Text"}
        return kinds.get(type(value), "Money")

    module = citation.replace("/", ":", 1).replace("regulation", "regulations") + "#"
    inputs = {name: value for given, _ in cases for name, value in given.items()}
    outputs = {name: value for _, given in cases for name, value in given.items()}

    def case(number, given, results):
        given = {f"{module}input.{key}": value for key, value in given.items()}
        results = {f"{module}{key}": value for key, value in results.items()}
        stated = dict(input=given, output=results)
        if rows:
            results = {key: [value] for key, value in results.items()}
            stated = dict(input={}, tables=dict(Person=[given]), output=results)
        return dict(name=f"case {number}", period="2026", **stated)

    def proof(name):
        atoms = []
        for quote in (quotes or {}).get(name, [source]):
            place, text = quote if isinstance(quote, tuple) else (citation, quote)
            origin = dict(corpus_citation_path=place, excerpt=text)
            atoms.append(
                dict(path="versions[0].formula", kind="formula", source=origin)
            )
        return dict(proof=dict(atoms=atoms))

    payload = dict(
        format="rulespec/v1",
        inputs=[
            dict(name=name, entity="Person", dtype=dtype(value), period="Year")
            for name, value in inputs.items()
        ],
        rules=[
            dict(
                name=name,
                kind="derived",
                entity="Person",
                dtype=(dtypes or {}).get(name, dtype(outputs.get(name, 0))),
                period="Year",
                source="Kites Regulations, regulation 4",
                metadata=proof(name),
                versions=[
                    dict(effective_from=start, formula=formula)
                    for start, formula in (
                        formulas.items()
                        if isinstance(formulas, dict)
                        else [("2020-01-01", formulas)]
                    )
                ],
            )
            for name, formulas in rules.items()
        ],
    )
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload),
        source,
        corpus_citation_path=citation,
        test_cases=[case(number, *found) for number, found in enumerate(cases)],
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    return next(
        (
            issue
            for issue in issues
            if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        ),
        None,
    )


def unpaired(*arguments, **more):
    """How many conditions of the source lack a pair of cases."""
    issue = check(*arguments, **more)
    return int(issue.found.split()[0]) if issue else 0


def clause(text):
    return sc.SourceStructureBranch((), "exception-clause", "", text, 0, len(text))


def pair(fact, fees=(70, 40), given=RATES, helpers=({}, {}), **more):
    """A case with the fact and one without: the kite fee and the helper results."""
    return [
        ({fact: value, **given, **more}, {"kite_fee": fee, **results})
        for value, fee, results in zip((True, False), fees, helpers)
    ]


def both(**results):
    """The same helper results in both cases."""
    return results, results


# The form in the law.


@pytest.mark.parametrize(
    "citation",
    [
        "nz/regulation/kites/section/4",
        "us/regulation/99/9999/4",
        "ca/regulation/kites/section/4",
    ],
)
def test_a_pair_on_whom_the_rate_is_for_counts(citation):
    rules = {"kite_fee": FEE}
    assert unpaired(LONE, rules, pair("lone_flyer"), citation) == 0
    assert unpaired(LONE, rules, pair("lone_flyer")[:1], citation) == 1


# The whole provision, in the ways in which a row may print it. The opening words are
# those of the 1964 Act.
OPENING = (
    "The supplement shall be reduced by 25 cents for every $1 of income in excess of the "
    "amount of income that would prevent payment of jobseeker support—"
)
SINGLE = (
    "for a single person without a child, at the maximum rate in clause 1(c) of Part 1"
)
SOLE = REGULATION_18.removeprefix("(b) ").removesuffix(":")
OTHER = "for any other person, at the appropriate maximum rate in Part 1"
PROVISIONS = [
    f"1\n{OPENING}\na\n{SINGLE}:\nb\n{SOLE}:\nc\n{OTHER}.",
    f"1\n{OPENING}\na\n{SINGLE}; or\nb\n{SOLE}; or\nc\n{OTHER}.",
    f"1\n{OPENING}\ni\n{SINGLE}: and\nia\n{SOLE}: and\nii\n{OTHER}.",
    f"1\n{OPENING}\nii\n{SINGLE}: or\niii\n{SOLE}: or\niv\n{OTHER}.",
    f"(1) {OPENING}\n(a) {SINGLE}:\n(b) {SOLE}:\n(c) {OTHER}.",
    f"(1) {OPENING} (a) {SINGLE}; or (b) {SOLE}; or (c) {OTHER}.",
    f"(1) {OPENING} (a) {SINGLE}: (b) {SOLE}: (c) {OTHER}.",
    f"(1) {OPENING} (a) {SINGLE}: or (b) {SOLE}: or (c) {OTHER}.",
]


@pytest.mark.parametrize("source", [SCHEDULE_18, REGULATION_18, *PROVISIONS])
@pytest.mark.parametrize("turned_round", [False, True])
def test_the_law_that_the_form_comes_from(source, turned_round):
    results = [
        "income_test_threshold + sole_parent_weekly_rate / income_test_3_abatement_rate",
        "income_test_threshold + single_weekly_rate / income_test_1_abatement_rate",
    ]
    fees = [160 + 500 / 0.4, 160 + 350 / 0.7]
    if turned_round:
        results.reverse()
        fees.reverse()
    given = {
        "income_test_threshold": 160,
        "sole_parent_weekly_rate": 500,
        "single_weekly_rate": 350,
        "income_test_3_abatement_rate": 0.4,
        "income_test_1_abatement_rate": 0.7,
    }
    formula = "if sole_parent: {}\nelse: {}".format(*results)
    cases = pair("sole_parent", fees, given)
    quotes = {"kite_fee": [SOLE]} if SOLE in source else {}
    assert unpaired(source, {"kite_fee": formula}, cases, quotes=quotes) == turned_round


@pytest.mark.parametrize(
    ("source", "missing"),
    [
        ("A fee is payable—\n(a) {}.", 0),
        ("1\nFor a pair, 40.\n2\n{}.", 0),
        ("The fees are paid to\n{}.", 1),
        # Only paragraphs like it may follow in the sentence.
        (
            "The fee is—\n(a) {}; or\n(b) for a pair, 40.5; or\n(c) in any other case, 9.",
            0,
        ),
        ("The fee is—\n(a) {}; or\n(b) For a pair, 40.", 0),
        ("(a) {}: (i) in winter; and (ii) at night.", 1),
        ("(a) {}; but only in winter.", 1),
        ("(a) {}; for the first 6 weeks.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a pair, 40,—\nand is halved.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a pair, 40. It is halved.", 1),
        # What follows the last paragraph is about all of them.
        ("The fee is—\n(a) {}; or\n(b) for a pair, 40,\nless 10 for a child.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a pair, 40, less 10 for a child.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a pair, 40\nand is halved at sea.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a pair, 1,040.5.", 0),
        # Another paragraph is about some of the same people, or about no people.
        ("The fee is—\n(a) {}; or\n(b) for a lone flyer under 20, 9.", 1),
        ("The fee is—\n(a) for a lone flyer under 20, 9; or\n(b) {}.", 1),
        ("The fee is—\n(a) {}; or\n(b) for the first 6 weeks, half.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a further 6 weeks, half.", 1),
        ("The fee is—\n(a) {}; or\n(b) for any period at sea, half.", 1),
        ("The fee is—\n(a) for the first 6 weeks, 9; or\n(b) {}.", 1),
        ("The fee is—\n(a) in the case of any crew, 9; or\n(b) {}.", 0),
        ("The fee is—\n(a) for a pair, 40; and\nin winter\n(b) {}.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a quick flyer, 9.", 1),
        ("The fee is—\n(a) for a quick flyer, 9; or\n(b) {}.", 1),
        ("The fee is—\n(a) {}; or\n(b) for any person, 9.", 1),
        ("The fee is—\n(a) {}; or\n(b) for any other person, $9 or", 0),
        ("The fee is—\n(a) in any other case, 9; or\n(b) {}.", 0),
        ("The fee is—\n(a) in any other case of hardship, 9; or\n(b) {}.", 1),
        ("The fee is—\n(a) {}; or\n(b) in any other case of hardship, 9.", 1),
        # A paragraph before it has another form.
        ("The fee is—\n(a) in winter, 10; or\n(b) {}.", 1),
        ("The fee is—\n(a) in winter, 10; or\n(b) for a pair, 9; or\n(c) {}.", 1),
        ("The fee is: in winter, 10: {}.", 1),
        ("The fee is the total of—\n(a) {}; and\n(b) for a guest, 10.", 1),
        ("The fee is the sum of—\n(a) {}; and\n(b) for a guest, 10.", 1),
        ("The fee is the aggregate of—\n(a) {}; and\n(b) for a guest, 10.", 1),
        ("The juvenile fee is—\n(a) {}.", 0),
        ("No fee is payable at sea. \nA fee is payable—\n(a) {}.", 0),
        ("The fee is—\nb \n{}.", 0),
        ("The fee is—\n(a) for a pair, 40; or\n\n(b) {}.", 0),
        ("The fee is—\n(a) for a pair, 40;\n\n(b) {}.", 0),
        ("The fee is—\n(a) {} ; or\n", 0),
        ("The fee is—\n(viii) {}.", 0),
        ("The fee is—\n12a\n{}.", 0),
        ("The fee is—\n(a) {} ; or\n(b) for a pair, 40.", 0),
        ("The fee is—\n(a) {};\n\n(b) for a pair, 40.", 0),
        ("The fee is—\n\n(a) {}.", 0),
        ("Foreign flyers pay—\n(a) {}.", 0),
        # The opening words are about the same people, or name the test.
        ("A lone flyer under 20 pays 9:\n(a) {}.", 1),
        ("Pairs pay the Wind Test 3 rate:\n(a) {}.", 1),
        # The sentence may say that the rate is not given.
        ("Flyers who pay nothing—\n(a) {}.", 1),
        ("Former pupils pay no fee, and others—\n(a) {}.", 1),
        ("The fee, for no flyer due, is—\n(a) {}.", 1),
        ("No fee, however set, is payable—\n(a) {}.", 1),
        ("The fee of a flyer who  is  not a pupil is—\n(a) {}.", 0),
        ("No fee is payable—\n(a) {}.", 1),
        ("No fee is payable—\na\n{}.", 1),
        ("No fee of $1.50 is payable—\n(a) {}.", 1),
        ("No fee is payable to Mr. Smith—\n(a) {}.", 1),
        ("Nothing is payable—\n(a) {}.", 1),
        ("The fee is nil—\n(a) {}.", 1),
        ("A flyer is exempt from the fee—\n(a) {}.", 1),
        ("The fee is waived—\n(a) {}.", 1),
        ("The fee ceases—\n(a) {}.", 1),
        (
            "The fee is not payable: (a) for a pair, at the rate in Part 2; or (b) {}.",
            1,
        ),
        ("Nobody gets a fee—\n(a) {}.", 1),
        ("None of the fees is due—\n(a) {}.", 1),
        ("The fee is zero—\n(a) {}.", 1),
        ("The fee stops—\n(a) {}.", 1),
        ("The fee is withdrawn—\n(a) {}.", 1),
        ("The fee is cancelled—\n(a) {}.", 1),
        ("The fee is abolished—\n(a) {}.", 1),
        ("The fees are—\nno\n{}.", 1),
        ("For kites at sea, no fee is payable: (a) {}.", 1),
        ("(1) For kites at sea, no fee is payable: (a) {}.", 1),
        ("For kites at sea: no fee, however set, is payable—\n(a) {}.", 1),
        (
            "A fee set—\n(a) for a pair, at the rate in Part 2; or\n(b) {};\nis not due.",
            1,
        ),
        (
            "A fee set—\n(a) {}; or\n(b) for a pair, at the rate in Part 2,\nis not due.",
            1,
        ),
        # That a pair gets nothing would be fine, but the words are the same.
        ("The fee is—\n(a) for a pair, no fee; or\n(b) {}.", 1),
        ("No flyer who is not a pupil pays—\n(a) {}.", 1),
        # What stands before the sentence, and whom it is about, say nothing.
        ("The fee of a flyer who is not a pupil is—\n(a) {}.", 0),
        ("No fee is payable at sea.\nA fee is payable—\n(a) {}.", 0),
        ("No fee is payable at sea.\n\nfee\n1\nA fee is payable—\na\n{}.", 0),
        ("A fee is payable—\n(a) for a pair without kites, 40; or\n(b) {}.", 0),
        (
            "The fee is—\n(a) for a crew, 9; or\n(b) for one not lone, 40; or\n(c) {}.",
            1,
        ),
        ("The fee is—\n(a) {}; or\n(b) for a pair without kites, 40.", 0),
        # Another paragraph gives the rate to somebody else too.
        ("The fee is—\n(a) for a pair, the Wind Test 3 rate; or\n(b) {}.", 1),
        ("The fee is—\n(a) {}; or\n(b) for a pair, the Wind Test 3 rate.", 1),
        ("(a) Pairs pay the Wind Test 3 rate.\n(b) {}.", 0),
        ("(a) {}.\n(b) Pairs pay the Wind Test 3 rate.", 0),
    ],
)
def test_the_words_around_the_paragraph(source, missing):
    words_around_the_paragraph(source, missing)


@pytest.mark.parametrize(
    ("beside", "missing"),
    [
        ("for a pair, 40", 0),
        ("in the case of one crew, 40", 0),
        ("for a pair, at the usual rate set out in Part 2", 0),
        ("for a pair without kites, at the rate", 0),
        ("for a referee, 40", 0),
        ("for a pair, at the official rate", 0),
        ("in any other case, 40", 0),
        ("in  any  other  case,  40 ", 0),
        ("for  a  pair  without  kites,  at the rate", 0),
        ("for a pair, $", 1),
        ("for a pair, at that rate", 1),
        ("for a pair, at the same rate", 1),
        ("for a pair, at the half of that rate", 1),
        ("for a pair, half", 1),
        ("for a child, 10 more", 1),
        ("for a pair, at the rate in Part 2 reduced in each case by 10", 1),
        ("for a pair, at the rate in Part 2 (reduced in each case by 10)", 1),
        ("for a pair, at the rate in paragraph (a)", 1),
        ("for pairs, 40", 1),
        *(
            (f"for a {who}, 40", 1)
            for who in (
                "person who flies",
                "person with a child",
                "person aged twenty",
                "person under twenty",
                "person over twenty",
                "holder of kites",
                "stay in hospital",
                "pupil in hospital",
                "pupil during class",
                "flight from home",
                "pupil at school",
                "pupil on leave",
                "visitor to town",
                "pupil or guest",
                "pupil and guest",
                "second or later period",
                "further period",
                "day",
                "week",
                "fortnight",
                "month",
                "year",
                "wet week",
                "night",
                "quarter",
                "term",
                "winter",
                "summer",
                "pupil whose kite flies",
                "pupil that flies",
                "pupil which flies",
                "pupil during winter",
                "pupil while flying",
                "pupil receiving help",
                "pupil living alone",
                "flight abroad",
                "hospital stay",
                "long absence",
                "case",
                "purpose",
                "pair under",
                "person referred to in paragraph (a)",
                "pupil 20 long",
            )
        ),
        ("for any such person, 40", 1),
        ("for any days, 40", 1),
    ],
)
def test_a_paragraph_beside_it_only_says_whom_it_is_for(beside, missing):
    for source in (
        f"The fee is—\n(a) {beside}; or\n(b) {{}}.",
        f"The fee is—\n(a) {{}}; or\n(b) {beside}.",
    ):
        words_around_the_paragraph(source, missing)


def words_around_the_paragraph(source, missing):
    paragraph = "for a lone flyer, at the rate as if Wind Test 3 applied"
    source = source.format(paragraph)
    cases = pair("lone_flyer")
    quotes = {"kite_fee": [paragraph]}
    assert unpaired(source, {"kite_fee": FEE}, cases, quotes=quotes) == missing


@pytest.mark.parametrize(
    "source",
    [
        "(b) for a lone flyer, at the rate as if Wind Test 3 applied; or",
        "For a lone flyer, at the rate as if Wind Test 3 applied, and",
        "For a lone flyer, at the rate as if Wind Test 3 applied, or",
        "For a lone flyer, at the rate as if Wind Test 3 applied:",
        "For a lone flyer, at the rate, as if the Wind Test 3 applies.",
        "For a lone flyer, at the rate as if Wind Test 3 applied to that rate.",
        "For a lone flyer, at the rate as if Wind Test 3 applied instead of Wind Test 1.",
        "In the case of a lone flyer, at the usual weekly rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate set out in item 1 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate specified in clause 1 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in item 1 or (c) as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in item 12(ab) as if Wind Test 12 applied.",
        "For a lone flyer, at the rate in items 1 and 2 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in item 1 or (ba) as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 or Part 2 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 of Schedule 4 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 of the Act, as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Schedule 4 to the Act as if Wind Test 3 applied.",
        "FOR AN IDLE FLYER, AT THE RATE AS IF WIND TEST 3 APPLIED.",
    ],
)
def test_clauses_of_the_form(source):
    fact = "idle_flyer" if "IDLE" in source else "lone_flyer"
    rate = "wind_test_12_rate" if "12 applied" in source else "wind_test_3_rate"
    given = {rate: 70, "usual_rate": 40}
    rules = {"kite_fee": f"if {fact}: {rate} else: usual_rate"}
    assert unpaired(source, rules, pair(fact, given=given)) == 0
    rules = {"kite_fee": f"if {fact}: usual_rate else: {rate}"}
    assert unpaired(source, rules, pair(fact, (40, 70), given)) == 1
    # A print may break the line or widen a space anywhere.
    wide = re.sub(r"(?<!\.) ", " \n", source)
    assert aw._form(clause(wide), wide, "nz/kites").who == fact


@pytest.mark.parametrize(
    "source",
    [
        # Somebody else, or only some lone flyers.
        "For a flyer other than a lone flyer, at the rate as if Wind Test 3 applied.",
        "For a lone flyer with a child, at the rate as if Wind Test 3 applied.",
        "For any lone flyer, at the rate as if Wind Test 3 applied.",
        "For a person, at the rate as if Wind Test 3 applied.",
        "At sea, for a lone flyer, at the rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate at sea as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in week 3 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 at sea as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 (at sea) as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 (at sea) of the Act as if Wind Test 3 "
        "applied.",
        "For a lone flyer, at sea, at the rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate as if Wind Test 3 applied during a storm.",
        "For a lone flyer, at the rate as if Wind Test 3 applied, at sea.",
        "For a lone flyer, at the rate as if Wind Test 3 applied: but not at sea.",
        "It is cold: so for a lone flyer, at the rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part below as if Wind Test 3 applied.",
        # The opposite, or a second result.
        "For a lone flyer, at the usual rate instead of the rate as if Wind Test 3 applied.",
        "For a lone flyer, the levy excluding the part set as if Wind Test 3 applied.",
        "For a lone flyer, at the rate or 40 as if Wind Test 3 applied.",
        "For a lone flyer, 40 and for a pair at the rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate as if Wind Test 3 did not apply.",
        "For a lone flyer, at the rate as if Wind Test 3 never applied.",
        "For a lone flyer, at the rate as if Wind Test 3 were new.",
        "For a lone flyer, at the rate as if Wind Test 3 lapsed.",
        # A second condition word.
        "For a lone flyer, at the rate (if any) as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 (if any) of the Act as if Wind Test 3 "
        "applied.",
        "For a lone flyer, at the rate as if new as if Wind Test 3 applied.",
        "(a) for a lone flyer, at the rate as if Wind Test 3 applied: (b) for a pair, at "
        "the rate as if Wind Test 1 applied.",
        # The test has no number, so its name could be another one's too.
        "For a lone flyer, at the rate as if the test applied.",
    ],
)
def test_a_clause_that_says_more_is_read_as_before(source):
    fact = "is_person" if "a person" in source else "lone_flyer"
    rules = {"kite_fee": f"if {fact}: wind_test_3_rate else: usual_rate"}
    assert unpaired(source, rules, pair(fact)) == 1


@pytest.mark.parametrize(
    ("fact", "missing"),
    [
        ("lone_flyer", 0),
        ("is_lone_flyer", 0),
        ("person_is_a_lone_flyer", 0),
        ("applicant_is_lone_flyer", 0),
        ("lone", 1),
        ("flyer", 1),
        ("lone_flyer_with_child", 1),
        ("not_lone_flyer", 1),
        ("former_lone_flyer", 1),
        ("blue_tail", 1),
    ],
)
def test_the_fact_is_named_after_whom_the_rate_is_for(fact, missing):
    rules = {"kite_fee": FEE.replace("lone_flyer", fact)}
    assert unpaired(LONE, rules, pair(fact)) == missing


@pytest.mark.parametrize(
    ("who", "fact"),
    [
        ("whānau carer", "whanau_carer"),
        ("person in business", "in_business"),
        ("16 year old", "is_16_year_old"),
        ("flyer’s child", "flyer_child"),
    ],
)
def test_the_finding_names_a_fact_that_counts(who, fact):
    source = LONE.replace("lone flyer", who)
    (said,) = aw.feedback([clause(source)], source, "nz/kites").values()
    named = re.search(r"`if (\w+):`", said)[1]
    assert named.isidentifier() and named.removeprefix("is_") == fact.removeprefix(
        "is_"
    )
    for name in (named, fact):
        rules = {"kite_fee": FEE.replace("lone_flyer", name)}
        assert unpaired(source, rules, pair(name)) == 0


# What the module does with the rate.


@pytest.mark.parametrize(
    ("rules", "helpers"),
    [
        (
            {
                "kite_fee": "if is_pair: usual_rate\n"
                "elif lone_flyer: wind_test_3_rate\nelse: usual_rate"
            },
            {},
        ),
        (
            {
                "kite_fee": "if lone_flyer:\n"
                "  if blue_tail: 2 * wind_test_3_rate\n  else: wind_test_3_rate\n"
                "else: usual_rate"
            },
            {},
        ),
        (
            {
                "kite_fee": "if lone_flyer: fee_1 else: fee_2",
                "fee_1": "if blue_tail: 2 * wind_test_3_rate else: wind_test_3_rate",
                "fee_2": "usual_rate",
            },
            {"fee_1": 70, "fee_2": 40},
        ),
        (
            {
                "kite_fee": "if pair: usual_rate\nelse:\n"
                "  if lone_flyer: wind_test_3_rate\n  else: usual_rate"
            },
            {},
        ),
        (
            {
                "kite_fee": "if lone_flyer: wind_test_3_rate - "
                "(if blue_tail: 1 else: 0) else: usual_rate"
            },
            {},
        ),
        ({"kite_fee": "(if lone_flyer: wind_test_3_rate else: usual_rate)"}, {}),
        ({"kite_fee": f"# Not blue_tail but lone_flyer.\n{FEE}"}, {}),
    ],
    ids=[
        "after another paragraph's people",
        "two results",
        "through a rule",
        "in another branch",
        "in every result",
        "in parentheses",
        "with a comment",
    ],
)
def test_formulas_that_give_the_rate_to_the_fact_alone(rules, helpers):
    more = dict.fromkeys(("blue_tail", "is_pair", "pair"), False)
    cases = pair("lone_flyer", helpers=both(**helpers), **more)
    before = f"The fee is—\n(a) for a pair, 40; or\n(b) {LONE}"
    after = f"The fee is—\n(a) {LONE[:-1]}; or\n(b) for a pair, 40."
    for source in (LONE, before, after):
        # The rule may ask first only for the people of an earlier paragraph.
        missing = source != before and "pair" in rules["kite_fee"]
        quotes = {"kite_fee": [LONE[:-1]]}
        assert unpaired(source, rules, cases, quotes=quotes) == missing


TURNED_ROUND = "if lone_flyer: usual_rate else: wind_test_3_rate"
WRONG = {
    "turned round": ({"kite_fee": TURNED_ROUND}, (40, 70)),
    "turned round with match": (
        {
            "kite_fee": "match lone_flyer:\n  false => wind_test_3_rate\n"
            "  _ => usual_rate"
        },
        (40, 70),
    ),
    # Everybody else gets a result of the test too.
    "for the others, less 30": (
        {"kite_fee": "if lone_flyer: wind_test_3_rate else: wind_test_3_rate - 30"},
        (70, 40),
    ),
    "for the others, through a rule": (
        {
            "kite_fee": "if lone_flyer: wind_test_3_rate else: fee_2",
            "fee_2": "wind_test_3_rate - 30",
        },
        (70, 40),
        both(fee_2=40),
    ),
    "for blue tails too": (
        {
            "kite_fee": "if blue_tail: wind_test_3_rate\n"
            "elif lone_flyer: wind_test_3_rate\nelse: usual_rate"
        },
        (70, 40),
    ),
    "for everybody, less 30 for the others": (
        {"kite_fee": "wind_test_3_rate - (if lone_flyer: 0 else: 30)"},
        (70, 40),
    ),
    # Some lone flyers get another result.
    "blue tails first": (
        {
            "kite_fee": "if blue_tail: usual_rate\n"
            "elif lone_flyer: wind_test_3_rate\nelse: usual_rate"
        },
        (70, 40),
    ),
    "blue tails first, in another branch": (
        {
            "kite_fee": "if blue_tail: usual_rate\nelse:\n"
            "  if lone_flyer: wind_test_3_rate\n  else: usual_rate"
        },
        (70, 40),
    ),
    "not for blue tails": (
        {
            "kite_fee": "if lone_flyer:\n  if blue_tail: usual_rate\n"
            "  else: wind_test_3_rate\nelse: usual_rate"
        },
        (70, 40),
    ),
    "not for blue tails, through a rule": (
        {
            "kite_fee": "if lone_flyer: fee_1 else: usual_rate",
            "fee_1": "if blue_tail: usual_rate else: wind_test_3_rate",
        },
        (70, 40),
        both(fee_1=70),
    ),
    "two facts asked for": (
        {
            "kite_fee": "if lone_flyer and not blue_tail: wind_test_3_rate\n"
            "else: usual_rate"
        },
        (70, 40),
    ),
    "asked for twice": (
        {
            "kite_fee": "if blue_tail and lone_flyer: usual_rate\n"
            "elif lone_flyer: wind_test_3_rate\nelse: usual_rate"
        },
        (70, 40),
    ),
    "asked for again in a rule that the rate reads": (
        {
            "kite_fee": "if lone_flyer: wind_test_3_rate * share else: usual_rate",
            "share": "if lone_flyer: 0 else: 1",
        },
        (0, 40),
        ({"share": 0}, {"share": 1}),
    ),
    # Nothing says that the result is worked out under Wind Test 3.
    "a bare number": ({"kite_fee": "if lone_flyer: 70 else: 40"}, (70, 40)),
    "the other test": (
        {"kite_fee": "if lone_flyer: wind_test_1_rate + 30 else: 40"},
        (70, 40),
    ),
    "a rule with a bare number": (
        {"kite_fee": "if lone_flyer: fee_1 else: usual_rate", "fee_1": "70"},
        (70, 40),
        both(fee_1=70),
    ),
    "a name with other words between": (
        {"kite_fee": "if lone_flyer: test_3_wind_rate else: usual_rate"},
        (70, 40),
    ),
    "a name that says the opposite": (
        {"kite_fee": "if lone_flyer: rate_without_wind_test_3 else: usual_rate"},
        (70, 40),
    ),
    "a name that says before": (
        {"kite_fee": "if lone_flyer: rate_before_wind_test_3 else: usual_rate"},
        (70, 40),
    ),
    # Both tests at once, where the law says "instead of".
    "the greater of both": (
        {
            "kite_fee": "if lone_flyer: max(wind_test_1_rate, wind_test_3_rate)\n"
            "else: usual_rate"
        },
        (70, 40),
    ),
    "both, through a rule": (
        {
            "kite_fee": "if lone_flyer: wind_test_3_rate + fee_1 else: usual_rate",
            "fee_1": "wind_test_1_rate - 40",
        },
        (70, 40),
        both(fee_1=0),
    ),
    # Something is added to the rate, or the rate is taken off.
    "both, added up": (
        {"kite_fee": "usual_rate + (if lone_flyer: wind_test_3_rate else: 0)"},
        (110, 40),
    ),
    "taken off": (
        {"kite_fee": f"both_rates - ({FEE.replace(chr(10), ' ')})"},
        (40, 70),
    ),
}


@pytest.mark.parametrize(
    ("rules", "fees", "helpers"),
    [(*module, ({}, {}))[:3] for module in WRONG.values()],
    ids=WRONG,
)
def test_formulas_that_do_not_give_the_rate_to_the_fact_alone(rules, fees, helpers):
    given = {
        **RATES,
        "test_3_wind_rate": 70,
        "rate_without_wind_test_3": 70,
        "rate_before_wind_test_3": 70,
        "both_rates": 110,
    }
    cases = pair("lone_flyer", fees, given, helpers, blue_tail=False)
    assert unpaired(PLAIN, rules, cases) == 0
    assert unpaired(LONE, rules, cases) == 1


PAIR = "for a pair, at the rate in Part 2"
RATE = (
    "for a lone flyer, at the rate in Part 1 as if Wind Test 3 applied instead of Wind "
    "Test 1"
)
PART = (
    "Pairs pay at the rate in Part 2 at sea.\n\n"
    f"The kite fee is—\n(a) {PAIR}: or\n(b) {RATE}.\n\nA levy of 9 is due too."
)


@pytest.mark.parametrize(
    ("fee", "results", "more", "missing"),
    [
        ("2 * fee_part", (140, 80), {}, 0),
        ("if blue_tail: usual_rate else: fee_part", (70, 40), {}, 0),
        # It reads one of the tests past the rule, or asks for the fact again.
        ("wind_test_3_rate + usual_rate - fee_part", (40, 70), {}, 1),
        ("fee_part + wind_test_1_rate", (110, 80), {}, 1),
        ("if lone_flyer: 30 else: fee_part", (30, 40), {}, 1),
        ("fee_part * share", (0, 40), {"share": "if lone_flyer: 0 else: 1"}, 1),
        # One of its versions doesn't read the rule.
        ({"2020-01-01": "usual_rate", "2025-01-01": "2 * fee_part"}, (140, 80), {}, 1),
        ({"2020-01-01": "fee_part", "2025-01-01": "2 * fee_part"}, (140, 80), {}, 0),
        # The pair doesn't change it, or it doesn't read the rule.
        ("if blue_tail: fee_part else: usual_rate", (40, 40), {}, 1),
        ("usual_rate", (40, 40), {}, 1),
        ("usual_rate", (40, 40), {"same": "kite_fee == fee_part"}, 1),
    ],
)
def test_the_fee_takes_the_rate_from_its_rule(fee, results, more, missing):
    helpers = [
        {"fee_part": 70, **dict.fromkeys(more, 0 if "share" in more else False)},
        {"fee_part": 40, **dict.fromkeys(more, 1 if "share" in more else True)},
    ]
    rules = {"fee_part": FEE, "kite_fee": fee, **more}
    cases = pair("lone_flyer", results, helpers=helpers, blue_tail=False)
    quotes = {"fee_part": [RATE], "share": [RATE]}
    assert unpaired(PART, rules, cases, quotes=quotes) == missing


@pytest.mark.parametrize("dtype", ["Money", "Integer"])
@pytest.mark.parametrize(
    "levy",
    [
        "0 * kite_fee + 40",
        "usual_rate",
        "wind_test_1_rate",
        "wind_test_3_rate - 30",
    ],
)
def test_no_other_amount_leaves_the_rate_out(dtype, levy):
    rules = {"kite_fee": FEE, "levy": levy}
    cases = pair("lone_flyer", helpers=both(levy=40))
    quotes = {"kite_fee": [RATE], "levy": ["A levy of 9 is due too."]}
    more = dict(quotes=quotes, dtypes={"levy": dtype})
    assert unpaired(PART, rules, cases, **more) == 1


def test_a_whole_number_may_not_turn_the_rate_round():
    rules = {
        "level": FEE,
        "kite_fee": "if lone_flyer: wind_test_1_rate else: wind_test_3_rate",
    }
    cases = pair("lone_flyer", (40, 70), helpers=({"level": 70}, {"level": 40}))
    for dtype in ("Integer", "Count", "Money"):
        assert unpaired(LONE, rules, cases, dtypes={"kite_fee": dtype}) == 1
    rules = {"kite_fee": FEE}
    for dtype, missing in (("Integer", 1), (None, 1), ("Money", 0)):
        more = dict(dtypes={"kite_fee": dtype})
        assert unpaired(LONE, rules, pair("lone_flyer"), **more) == missing


@pytest.mark.parametrize("rows", [False, True])
def test_the_pair_states_the_fee_too(rows):
    rules = {"fee_part": FEE, "kite_fee": "2 * fee_part"}
    helpers = ({"fee_part": 70}, {"fee_part": 40})
    cases = pair("lone_flyer", (140, 80), helpers=helpers, blue_tail=False)
    # Only the cases of the pair have to differ.
    another = pair("lone_flyer", (140, 80), helpers=helpers, blue_tail=True)[1:]
    assert unpaired(LONE, rules, [*another, *cases[::-1]], rows=rows) == 0
    for case in cases:
        del case[1]["kite_fee"]
    assert unpaired(LONE, rules, cases, rows=rows) == 1


@pytest.mark.parametrize("same_facts", [False, True])
def test_a_row_about_other_facts_states_no_fee(same_facts):
    rule = dict(entity="Person", dtype="Money", versions=[dict(formula="usual_rate")])
    row = {"lone_flyer": True, "usual_rate": 70 if same_facts else 40}
    pair_of_cases = [
        dict(
            input={"lone_flyer": True, "usual_rate": 70},
            tables={"Person": [row]},
            output={"kite_fee": [70]},
        ),
        dict(input={"lone_flyer": False, "usual_rate": 40}, output={"kite_fee": 40}),
    ]
    assert aw._changes("kite_fee", pair_of_cases, {"kite_fee": rule}) == same_facts


@pytest.mark.parametrize(
    ("rules", "helpers"),
    [
        # The rate reads it.
        (
            {
                "kite_fee": FEE.replace("wind_test_3_rate", "part_1"),
                "part_1": "wind_test_3_rate",
            },
            both(part_1=70),
        ),
        # Both enter one result.
        (
            {"kite_fee": FEE, "fee_part": "9", "fee_due": "kite_fee + fee_part"},
            ({"fee_part": 9, "fee_due": 79}, {"fee_part": 9, "fee_due": 49}),
        ),
        # It is no amount.
        (
            {"kite_fee": FEE, "fee_due": "lone_flyer"},
            ({"fee_due": True}, {"fee_due": False}),
        ),
        (
            {"kite_fee": FEE, "test_used": 'if lone_flyer: "3" else: "1"'},
            ({"test_used": "3"}, {"test_used": "1"}),
        ),
        (
            {"kite_fee": FEE, "gets_a_note": "lone_flyer and kite_fee > 99"},
            both(gets_a_note=False),
        ),
    ],
)
def test_other_rules_from_the_sentence(rules, helpers):
    assert unpaired(LONE, rules, pair("lone_flyer", helpers=helpers)) == 0


@pytest.mark.parametrize(
    ("dtype", "missing"),
    [("Money", 1), ("Rate", 1), ("Integer", 1), ("Count", 0), (None, 1)],
)
def test_what_is_no_amount_may_stand_beside_the_rate(dtype, missing):
    rules = {"kite_fee": FEE, "kites": "2"}
    cases = pair("lone_flyer", helpers=both(kites=2))
    assert unpaired(LONE, rules, cases, dtypes={"kites": dtype}) == missing


@pytest.mark.parametrize(
    ("rules", "helpers"),
    [
        ({"kite_fee": "if not lone_flyer: usual_rate else: wind_test_3_rate"}, {}),
        (
            {
                "kite_fee": "match lone_flyer:\n  true => wind_test_3_rate\n"
                "  _ => usual_rate"
            },
            {},
        ),
        ({"kite_fee": "5 + (if lone_flyer: wind_test_3_rate - 5 else: 35)"}, {}),
        (
            {
                "base": "if lone_flyer: 140 else: 40",
                "share": "if lone_flyer: wind_test_3_share else: 1",
                "kite_fee": "base * share",
            },
            ({"base": 140, "share": 0.5}, {"base": 40, "share": 1}),
        ),
    ],
)
def test_right_modules_that_stay_refused(rules, helpers):
    """The docs name them: the rule can't tell them from wrong ones."""
    given = {**RATES, "wind_test_3_share": 0.5}
    cases = pair("lone_flyer", (70, 40), given, helpers or ({}, {}))
    assert unpaired(PLAIN, rules, cases) == 0
    assert unpaired(LONE, rules, cases) == 1


def test_every_version_gives_the_rate_to_the_fact():
    for old, new, fees in (
        (TURNED_ROUND, FEE, (70, 40)),
        (FEE, TURNED_ROUND, (40, 70)),
    ):
        rules = {"kite_fee": {"2020-01-01": old, "2025-01-01": new}}
        assert unpaired(PLAIN, rules, pair("lone_flyer", fees)) == 0
        assert unpaired(LONE, rules, pair("lone_flyer", fees)) == 1
    rules = {"kite_fee": {"2020-01-01": FEE + " + 1", "2025-01-01": FEE}}
    assert unpaired(LONE, rules, pair("lone_flyer")) == 0


def test_only_a_bare_fact_may_be_asked_for_first():
    for first, given in (("is_pair", "2"), ("is_pair != person", None)):
        formula = f"if {first}: 1\nelif lone_flyer: 2\nelse: 3"
        assert aw._given_for("lone_flyer", formula, (["pair"],)) == given


def test_rules_that_read_each_other_are_read_once():
    assert aw._read(["a"], {"a": {"b"}, "b": {"a"}}) == {"a", "b"}


def test_the_test_may_have_a_letter_and_the_clause_no_other_condition():
    source = "For a lone flyer, at the rate as if Wind Test 3a applied."
    assert aw._form(clause(source), source, "nz/kites").test == "wind_test_3a"
    source = source.replace("flyer,", "flyer, if new,")
    assert aw._form(clause(source), source, "nz/kites") is None


def test_a_rule_reads_the_test_in_every_version_and_every_result():
    rules = {
        "fee": {"versions": [{"formula": "wind_test_3_rate"}, {"formula": "40"}]},
        "good": {"versions": [{"formula": "wind_test_3_rate"}]},
        "round": {"versions": [{"formula": "about"}]},
        "about": {"versions": [{"formula": "round"}]},
        "empty": {"versions": []},
    }
    test = "wind_test_3"
    names = [name for name in rules if aw._always_reads(test, name, rules, {})]
    assert names == ["good"]
    formula = "(if blue_tail: 1 else: 2) * wind_test_3_rate"
    assert aw._always_reads(test, formula, rules, {})


@pytest.mark.parametrize(
    ("rules", "results"),
    [
        ({"kite_fee": "if lone_flyer: wind_test_3_met else: false"}, (True, False)),
        ({"kite_fee": 'if lone_flyer: wind_test_3_name else: "1"'}, ("3", "1")),
    ],
)
def test_a_result_that_is_no_amount_does_not_show_a_rate(rules, results):
    given = {"wind_test_3_met": True, "wind_test_3_name": "3"}
    cases = pair("lone_flyer", results, given)
    assert unpaired(PLAIN, rules, cases) == 0
    assert unpaired(LONE, rules, cases) == 1


def test_a_pair_without_its_cases_shows_no_fee():
    rules = {
        "fee_part": {"dtype": "Money", "versions": [{"formula": FEE}]},
        "kite_fee": {"dtype": "Money", "versions": [{"formula": "2 * fee_part"}]},
    }
    found = sc._ExceptionWitness(
        "fee_part", "lone_flyer", True, *[False] * 3, None, case_pair_identity=(1, 2)
    )
    more = dict(source_text=LONE, citation="nz/kites", asserted={})
    assert not aw.witnesses(clause(LONE), {found}, rules=rules, **more)
    del rules["kite_fee"]
    assert aw.witnesses(clause(LONE), {found}, rules=rules, **more) == {found}


def test_a_version_without_a_formula_reads_nothing():
    versions = [None, {}, {"formula": None}, {"formula": "wind_test_3_rate"}]
    assert aw._formulas({"versions": versions}) == ["", "", "wind_test_3_rate"]


def test_one_pair_shows_one_clause():
    rate = "at the rate as if Wind Test 3 applied"
    source = f"(a) For a lone flyer, {rate}.\n(b) For a lone flyer, {rate}."
    case = {"kite_fee": FEE}, pair("lone_flyer")
    quotes = {"kite_fee": source.splitlines()}
    assert unpaired(source, *case, quotes=quotes) == 1
    # A rule that quotes only another paragraph shows nothing about this one.
    first, second = "(a) For a pair, 40.", source.splitlines()[1]
    source = f"{first}\n{second}"
    assert unpaired(source, *case, quotes={"kite_fee": [second]}) == 0
    assert unpaired(source, *case, quotes={"kite_fee": [first]}) == 1


# All that counted before still counts, and nothing else changes.


@pytest.mark.parametrize(
    ("first", "second", "left_over"),
    [
        ("For a lone flyer, at the rate as if Wind Test 3 applied.", PLAIN, 0),
        (PLAIN, "For a lone flyer, at the rate as if Wind Test 3 applied.", 1),
        # The name shares "test" with the words after "as if", so the pair counted here.
        (
            "For a test flyer, at the rate as if Wind Test 3 applied.",
            PLAIN.replace("lone", "test"),
            1,
        ),
    ],
)
@pytest.mark.parametrize("rows", [False, True])
def test_the_pair_is_not_taken_from_another_condition(first, second, left_over, rows):
    source = f"(a) {first}\n(b) {second}"
    fact = "test_flyer" if "test flyer" in source else "lone_flyer"
    rules = {"kite_fee": FEE.replace("lone_flyer", fact)}
    more = dict(quotes={"kite_fee": source.splitlines()}, rows=rows)
    twice = {name: 2 * rate for name, rate in RATES.items()}
    pairs = pair(fact), pair(fact, (140, 80), twice)
    said = str(check(source, rules, pairs[0], **more))
    assert [text[:-1] in said for text in (first, second)] == [not left_over, left_over]
    assert unpaired(source, rules, [*pairs[0], *pairs[1]], **more) == 0


def test_a_pair_that_counted_leaves_room_for_the_new_one():
    source = (
        "(a) For a lone flyer, at the rate as if Wind Test 3 applied.\n"
        "(b) If Wind Test 3 applied at the gate, the flyer is exempt."
    )
    rules = {"kite_fee": FEE, "is_exempt": "wind_test_3_applied_at_gate"}
    lines = source.splitlines()
    cases = [
        ({"lone_flyer": lone, "wind_test_3_applied_at_gate": gate, **RATES}, results)
        for lone, gate, results in (
            (True, False, {"kite_fee": 70, "is_exempt": False}),
            (False, False, {"kite_fee": 40, "is_exempt": False}),
            (False, True, {"kite_fee": 40, "is_exempt": True}),
        )
    ]
    quotes = {"kite_fee": lines[:1], "is_exempt": lines}
    assert unpaired(source, rules, cases, quotes=quotes) == 0
    # The pair on the gate counts for either condition, but for one of them only.
    assert unpaired(source, rules, cases[1:], quotes=quotes) == 1


def test_the_condition_that_was_left_over_stays_so():
    open_ones = sc._unmatched_exception_branches
    assert open_ones({"a": {1}, "b": {1}}) == ("b",)
    assert open_ones({"a": {1}, "b": {1}}, previously_missing=("a",)) == ("a",)


def test_a_rule_named_after_the_test_counts_as_before():
    rules = {
        "wind_test_3_applies": "lone_flyer",
        "kite_fee": "if wind_test_3_applies: wind_test_3_rate else: usual_rate",
    }
    helpers = ({"wind_test_3_applies": True}, {"wind_test_3_applies": False})
    assert unpaired(LONE, rules, pair("lone_flyer", helpers=helpers)) == 0


@pytest.mark.parametrize(
    ("source", "fact", "fees"),
    [
        # 26 USC 904(f)(3)(D)(i).
        (
            "This paragraph shall apply to an applicable disposition in the same manner "
            "as if it were a disposition of property described in subparagraph (A), "
            "except that the exception contained in subparagraph (C)(i) shall not apply.",
            "is_applicable_disposition",
            (70, 0),
        ),
        # Section 257P(3) of the United Kingdom's Income Tax Act 2007.
        (
            "If section 257JA(1) and (2) apply as if part of the amount invested had been "
            "invested in a previous tax year, subsection (1) has effect as if that part "
            "and the remainder had been invested by separate investments (and that part "
            "had been invested by an investment made on a day in the previous tax year).",
            "part_invested_in_previous_tax_year",
            (70, 40),
        ),
        (
            "The fee of a married flyer is worked out as if the flyer were not married, "
            "notwithstanding rule 5.",
            "is_married",
            (70, 40),
        ),
        (
            "If the flyer is unmarried, the fee is set as if the flyer were married.",
            "is_married",
            (40, 70),
        ),
        (
            "If the flyer is a pupil, the fee is set as if the kite were tethered.",
            "flyer_is_pupil",
            (70, 40),
        ),
    ],
)
def test_other_clauses_with_an_as_if_are_read_as_before(source, fact, fees):
    given = {"high_rate": max(fees), "low_rate": min(fees)}
    names = (
        ["high_rate", "low_rate"] if fees[0] > fees[1] else ["low_rate", "high_rate"]
    )
    rules = {"kite_fee": f"if {fact}: {names[0]}\nelse: {names[1]}"}
    assert unpaired(source, rules, pair(fact, fees, given)) == 0
    assert aw.feedback([clause(source)], source, "nz/kites") == {}


@pytest.mark.parametrize("word", sorted(aw._TURNS_AWAY))
def test_a_name_that_turns_away_from_the_test_is_not_its_rate(word):
    rules = {"kite_fee": f"if lone_flyer: {word}_wind_test_3_rate else: usual_rate"}
    given = {f"{word}_wind_test_3_rate": 70, "usual_rate": 40}
    assert unpaired(LONE, rules, pair("lone_flyer", given=given)) == 1


def test_a_condition_about_residence_keeps_its_own_check():
    source = "For a resident of Ontario, at the rate in Part 1 as if Table 3 applies."
    fact = "resident_of_ontario"
    rules = {"kite_fee": f"if {fact}: table_3_rate else: usual_rate"}
    cases = pair(fact, given={"table_3_rate": 70, "usual_rate": 40})
    assert unpaired(source, rules, cases) == 0
    said = check(source, rules, cases, "ca/regulation/kites/section/4")
    assert said.found.startswith("1 ") and "worked out" not in str(said)


# The finding, and the time that it takes.


def test_the_finding_says_what_the_form_asks_for():
    (said,) = aw.feedback([clause(REGULATION_18)], REGULATION_18, "nz/18").values()
    assert "`if is_sole_parent:`" in said
    assert "holds `income_test_3`" in said and "one that holds `income_test_1`" in said
    source = LONE.replace(" instead of Wind Test 1", "")
    (said,) = aw.feedback([clause(source)], source, "nz/kites").values()
    assert "holds `wind_test_3`" in said and "none of these" not in said
    cases = pair("lone_flyer", (40, 70))
    said = str(check(LONE, {"kite_fee": TURNED_ROUND}, cases))
    assert "`if is_lone_flyer:`" in said
    assert "as if" not in str(check(PLAIN, {"kite_fee": FEE}, cases[:1]))


@pytest.mark.parametrize(
    "text",
    [
        LONE.replace("applied", "applied" + " " * 20_000),
        ";" + " " * 20_000,
        "For a" + " " * 20_000,
        "— for a pair, at the rate, " * 4_000,
        LONE[:-1] + "; for a pair, 40" * 4_000 + " " * 20_000 + "—",
    ],
    ids=["before the end", "before a paragraph", "before whom", "paragraphs", "after"],
)
def test_a_long_text_takes_no_time(text):
    started = time.perf_counter()
    aw._form(clause(text), text, "nz/kites")
    assert time.perf_counter() - started < 1


def test_many_layers_of_rules_take_no_time():
    rules = {
        f"fee_{layer}": {
            "versions": [{"formula": f"fee_{layer - 1}_a + fee_{layer - 1}_b"}]
        }
        for layer in range(1, 40)
    }
    for layer in range(40):
        for side in "ab":
            rules[f"fee_{layer}_{side}"] = {
                "versions": [{"formula": f"fee_{layer}" if layer else "usual_rate"}]
            }
    started = time.perf_counter()
    assert not aw._always_reads("wind_test_3", "fee_39", rules, {})
    assert time.perf_counter() - started < 1
