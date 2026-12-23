"""An "as if" says how a result is worked out, not when it applies.

"For a lone flyer, at the rate in Part 1 as if Wind Test 3 applied" sets a rate for lone
flyers. A pair of cases on the lone flyer counts when the formula gives the Wind Test 3
rate to lone flyers and to nobody else. Beside a stated condition, a pair on a fact that
only the "as if" names doesn't count.

One clause is real: clause 2(b)(ia) of Schedule 18 of New Zealand's Social Security Act
1964. The next one gives it the opening words of regulation 18(1)(b) of the Social
Security Regulations 2018; the clause numbers in it are made up. So are all other
provisions, modules and cases.
"""

import time

import pytest
import yaml

from axiom_encode.harness import as_if_witness as aw
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests import test_exception_pair_clause_comparison as comparison

LONE = (
    "For a lone flyer, at the rate in Part 1 as if Wind Test 3 applied to that rate "
    "instead of Wind Test 1."
)
SCHEDULE_18 = (
    "in the case of a sole parent, at the appropriate maximum rate in item 1(ba) or "
    "(c) of Schedule 9 as if Income Test 3 applied to that rate instead of Income "
    "Test 1; or"
)
REGULATION_18 = (
    "(b) for a sole parent, at the appropriate maximum rate in clause 1(e) or (f) of "
    "Part 1 of Schedule 4 as if Income Test 3 applied to that rate instead of Income "
    "Test 1:"
)
RATES = {"wind_test_3_rate": 70, "wind_test_1_rate": 40, "usual_rate": 40}
FEE = "if lone_flyer: wind_test_3_rate\nelse: wind_test_1_rate"


def check(source, rules, cases, citation="nz/regulation/kites/section/4", quotes=()):
    """The finding about conditions of the source that lack a pair of cases.

    ``rules`` maps a name to its formula, and a case is its inputs and its outputs.
    """

    def dtype(value):
        kinds = {bool: "Judgment", str: "String"}
        return kinds.get(type(value), "Money")

    module = citation.replace("/", ":", 1).replace("regulation", "regulations") + "#"
    inputs = {name: value for given, _ in cases for name, value in given.items()}
    outputs = {name: value for _, given in cases for name, value in given.items()}
    atoms = [
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=citation, excerpt=quote),
        )
        for quote in quotes or [source]
    ]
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
                dtype=dtype(outputs.get(name, 0)),
                period="Year",
                source="Kites Regulations, regulation 4",
                metadata=dict(proof=dict(atoms=atoms)),
                versions=[dict(effective_from="2020-01-01", formula=formula)],
            )
            for name, formula in rules.items()
        ],
    )
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload),
        source,
        corpus_citation_path=citation,
        test_cases=[
            dict(
                name=f"case {number}",
                period="2026",
                input={f"{module}input.{key}": value for key, value in given.items()},
                output={f"{module}{key}": value for key, value in results.items()},
            )
            for number, (given, results) in enumerate(cases)
        ],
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


def finding(*arguments):
    return str(check(*arguments))


def unpaired(*arguments, **more):
    """How many conditions of the source lack a pair of cases."""
    issue = check(*arguments, **more)
    return int(issue.found.split()[0]) if issue else 0


def clause(text):
    return sc.SourceStructureBranch((), "exception-clause", "", text, 0, len(text))


def pair(fact, fees=(70, 40), given=RATES, helpers=None, **more):
    """A case with the fact and one without, the kite fee of each and helper results."""
    return [
        ({fact: value, **given, **more}, {"kite_fee": fee, **(helpers or {})})
        for value, fee in zip((True, False), fees)
    ]


# Where the "as if" phrase starts and ends.


@pytest.mark.parametrize(
    ("text", "phrase"),
    [
        ("The fee is set as if the kite were new", "as if the kite were new"),
        ("The fee is set AS\nIF the kite were new.", "AS\nIF the kite were new"),
        ("It is as if the kite were new, or old", "as if the kite were new"),
        ("It is as if the kite were new; or old", "as if the kite were new"),
        ("It is as if the kite were new: or old", "as if the kite were new"),
        ("It is as if the kite were new except at sea", "as if the kite were new "),
        ("It is as if the kite were new if it flies", "as if the kite were new "),
        ("It is as if the kite were new UNLESS it is lost", "as if the kite were new "),
        ("It is as if the kite were new when it flies", "as if the kite were new "),
        ("It is as if the kite were new provided it flies", "as if the kite were new "),
        ("It is as if one if any kite flies", "as if one "),
        ("Paid as if 1.5 kites flew. It is due", "as if 1.5 kites flew"),
        ("Paid as if a kite (if any) flew", "as if a kite (if any) flew"),
        ("Paid as if section 5 does not apply", "as if section 5 does not apply"),
        ("Paid as if the kite was new and light", "as if the kite was new and light"),
        ("The fee is the same as if the kite were new", "as if the kite were new"),
        ("Paid as if whenever, or not", "as if whenever"),
        ("Paid as if a motif flew", "as if a motif flew"),
        ("The gas if lit is due", None),
        ("The fee is due as iffy kites fly", None),
        ("The fee is due in a case such as if the kite is lost", None),
        ("The fee is due for a kite as well as if the kite is lost", None),
        ("The fee is due as, if the kite is lost, it can't be returned", None),
        ("The fee is due if the kite is lost", None),
    ],
)
def test_where_the_as_if_starts_and_ends(text, phrase):
    spans = aw._as_if_spans(text)
    assert [text[start:end] for start, end in spans] == [phrase] * bool(phrase)


def test_every_as_if_of_a_text_is_found():
    text = "It is as if new, and as if lent"
    assert [text[a:b] for a, b in aw._as_if_spans(text)] == ["as if new", "as if lent"]


# The one form in which the clause says whom the "as if" result is for.


@pytest.mark.parametrize(
    "citation", ["nz/regulation/kites/section/4", "us/regulation/99/9999/4"]
)
def test_a_pair_on_whom_the_result_is_for_counts(citation):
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
    f"1\n{OPENING}\nii\n{SINGLE}: and\niii\n{SOLE}: and\niv\n{OTHER}.",
    f"(1) {OPENING}\n(a) {SINGLE}:\n(b) {SOLE}:\n(c) {OTHER}.",
    f"(1) {OPENING} (a) {SINGLE}; or (b) {SOLE}; or (c) {OTHER}.",
    f"(1) {OPENING} (a) {SINGLE}: (b) {SOLE}: (c) {OTHER}.",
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
    quotes = [SOLE] if SOLE in source else []
    assert unpaired(source, {"kite_fee": formula}, cases, quotes=quotes) == turned_round


@pytest.mark.parametrize(
    ("source", "missing"),
    [
        ("A fee is payable—\n(a) {}", 0),
        ("No fee is payable—\n(a) {}", 1),
        ("No fee is payable—\na\n{}", 1),
        ("The fee is not payable: (a) for a pair, at the rate in Part 2; or (b) {}", 1),
        # What stands before the sentence, or beside the paragraph, doesn't matter.
        ("No fee is payable at sea. A fee is payable—\n(a) {}", 0),
        ("A fee is payable—\n(a) for a pair without kites, 40; or\n(b) {}", 0),
        ("The fees are—\nno\n{}", 1),
        ("The fees are paid to\n{}", 1),
    ],
)
def test_the_opening_words_may_turn_the_result_away(source, missing):
    paragraph = "for a lone flyer, at the rate as if Wind Test 3 applied."
    cases = pair("lone_flyer")
    source = source.format(paragraph)
    assert unpaired(source, {"kite_fee": FEE}, cases, quotes=[paragraph]) == missing


def test_a_long_run_of_spaces_takes_no_time():
    for text in (LONE.replace("applied", "applied" + " " * 20_000), ";" + " " * 20_000):
        started = time.perf_counter()
        aw._result_for(clause(text), text)
        assert time.perf_counter() - started < 1


# In a plain condition the check accepts each of the pairs below, so what refuses them
# is the "as if".
PLAIN = "If the person is a lone flyer, the kite fee is another rate."


@pytest.mark.parametrize(
    ("rules", "helpers"),
    [
        ({"kite_fee": "5 + (if lone_flyer: wind_test_3_rate - 5 else: 35)"}, {}),
        (
            {
                "kite_fee": "if blue_tail: usual_rate\n"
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
                "kite_fee": "if blue_tail: usual_rate\nelse:\n"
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
        (
            {
                "kite_fee": "(if blue_tail: 1 else: 0) + "
                "(if lone_flyer: wind_test_3_rate else: usual_rate)"
            },
            {},
        ),
    ],
    ids=[
        "inside a sum",
        "after another case",
        "two results",
        "through a rule",
        "in another branch",
        "in every result",
        "beside another branch",
    ],
)
def test_formulas_that_give_the_result_to_the_fact_alone(rules, helpers):
    cases = pair("lone_flyer", helpers=helpers, blue_tail=False)
    assert unpaired(LONE, rules, cases) == 0


@pytest.mark.parametrize(
    ("rules", "helpers"),
    [
        # Everybody else gets a result of the test too.
        (
            {"kite_fee": "if lone_flyer: wind_test_3_rate else: wind_test_3_rate - 30"},
            {},
        ),
        (
            {
                "kite_fee": "if lone_flyer: wind_test_3_rate else: fee_2",
                "fee_2": "wind_test_3_rate - 30",
            },
            {"fee_2": 40},
        ),
        (
            {
                "kite_fee": "if blue_tail: wind_test_3_rate\n"
                "elif lone_flyer: wind_test_3_rate\nelse: usual_rate"
            },
            {},
        ),
        ({"kite_fee": "wind_test_3_rate - (if lone_flyer: 0 else: 30)"}, {}),
        # Some lone flyers get another result.
        (
            {
                "kite_fee": "if lone_flyer:\n  if blue_tail: usual_rate\n"
                "  else: wind_test_3_rate\nelse: usual_rate"
            },
            {},
        ),
        (
            {
                "kite_fee": "if lone_flyer: fee_1 else: usual_rate",
                "fee_1": "if blue_tail: usual_rate else: wind_test_3_rate",
            },
            {"fee_1": 70},
        ),
        (
            {
                "kite_fee": "if lone_flyer and not blue_tail: wind_test_3_rate\n"
                "else: usual_rate"
            },
            {},
        ),
        (
            {
                "kite_fee": "if blue_tail and lone_flyer: usual_rate\n"
                "elif lone_flyer: wind_test_3_rate\nelse: usual_rate"
            },
            {},
        ),
        # Nothing says that the result is worked out under Wind Test 3.
        ({"kite_fee": "if lone_flyer: 70 else: wind_test_1_rate"}, {}),
        ({"kite_fee": "if lone_flyer: wind_test_1_rate + 30 else: 40"}, {}),
        (
            {"kite_fee": "if lone_flyer: fee_1 else: usual_rate", "fee_1": "70"},
            {"fee_1": 70},
        ),
        ({"kite_fee": "if lone_flyer: test_3_wind_rate else: usual_rate"}, {}),
    ],
)
def test_formulas_that_do_not_give_the_result_to_the_fact_alone(rules, helpers):
    given = {**RATES, "test_3_wind_rate": 70}
    cases = pair("lone_flyer", (70, 40), given, helpers, blue_tail=False)
    assert unpaired(PLAIN, rules, cases) == 0
    assert unpaired(LONE, rules, cases) == 1


def test_a_rule_named_after_the_test_counts_as_before():
    rules = {
        "wind_test_3_applies": "lone_flyer",
        "kite_fee": "if wind_test_3_applies: wind_test_3_rate else: usual_rate",
    }
    cases = pair("lone_flyer")
    for given, results in cases:
        results["wind_test_3_applies"] = given["lone_flyer"]
    assert unpaired(LONE, rules, cases) == 0


@pytest.mark.parametrize(
    "formula",
    [
        "if lone_flyer: usual_rate else: wind_test_3_rate",
        "match lone_flyer:\n  false => wind_test_3_rate\n  _ => usual_rate",
    ],
)
def test_the_result_turned_round(formula):
    cases = pair("lone_flyer", (40, 70))
    assert unpaired(PLAIN, {"kite_fee": formula}, cases) == 0
    assert unpaired(LONE, {"kite_fee": formula}, cases) == 1


def test_the_result_for_everybody_or_for_nobody():
    for formula, fee in (
        ("wind_test_3_rate", 70),
        ("if lone_flyer: wind_test_3_rate else: wind_test_3_rate", 70),
        ("usual_rate", 40),
    ):
        cases = pair("lone_flyer", (fee, fee))
        assert unpaired(LONE, {"kite_fee": formula}, cases) == 1


def test_a_rule_reads_the_test_in_every_version_and_every_result():
    rules = {
        "fee": {"versions": [{"formula": "wind_test_3_rate"}, {"formula": "40"}]},
        "good": {"versions": [{"formula": "wind_test_3_rate"}]},
        "round": {"versions": [{"formula": "about"}]},
        "about": {"versions": [{"formula": "round"}]},
        "empty": {"versions": []},
    }
    test = ["wind", "test", "3"]
    names = [name for name in rules if aw._always_reads(test, name, rules)]
    assert names == ["good"]


def test_one_pair_shows_one_clause():
    rate = "at the rate as if Wind Test 3 applied"
    source = f"(a) For a lone flyer, {rate}.\n(b) For a lone flyer, {rate}."
    case = {"kite_fee": FEE}, pair("lone_flyer")
    first, second = source.splitlines()
    assert unpaired(source, *case, quotes=[first, second]) == 1
    # A rule that quotes only another paragraph shows nothing about this one.
    source = f"(a) For a pair, 40.\n{second}"
    assert unpaired(source, *case, quotes=[second]) == 0
    assert unpaired(source, *case, quotes=["(a) For a pair, 40."]) == 1


def test_a_yes_or_no_output_does_not_show_a_rate():
    rules = {"kite_fee": "if lone_flyer: wind_test_3_met else: false"}
    cases = pair("lone_flyer", (True, False), {"wind_test_3_met": True})
    assert unpaired(PLAIN, rules, cases) == 0
    assert unpaired(LONE, rules, cases) == 1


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
def test_the_fact_is_named_after_whom_the_result_is_for(fact, missing):
    rules = {"kite_fee": FEE.replace("lone_flyer", fact)}
    assert unpaired(LONE, rules, pair(fact)) == missing


@pytest.mark.parametrize(
    "source",
    [
        "(b) for a lone flyer, at the rate as if Wind Test 3 applied; or",
        "For a lone flyer, at the rate as if Wind Test 3 applied, and",
        "For a lone flyer, at the rate as if Wind Test 3 applied:",
        "For a lone flyer, at the rate as if the Wind Test 3 applies.",
        "For a lone flyer, at the rate as if Wind Test 3 applied to that rate.",
        "For a lone flyer, at the rate as if Wind Test 3 applied instead of Wind Test 1.",
        "In the case of a lone flyer, at the usual weekly rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate set out in item 1 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate specified in clause 1 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in item 1 or (c) as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in items 1 and 2 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 or Part 2 as if Wind Test 3 applied.",
        "For a lone flyer, at the rate in Part 1 of Schedule 4 as if Wind Test 3 applied.",
        "FOR AN IDLE FLYER, AT THE RATE AS IF WIND TEST 3 APPLIED.",
    ],
)
def test_clauses_of_the_form(source):
    fact = "idle_flyer" if "IDLE" in source else "lone_flyer"
    rules = {"kite_fee": f"if {fact}: wind_test_3_rate else: usual_rate"}
    assert unpaired(source, rules, pair(fact)) == 0
    rules = {"kite_fee": f"if {fact}: usual_rate else: wind_test_3_rate"}
    assert unpaired(source, rules, pair(fact, (40, 70))) == 1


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
        "For a lone flyer, at sea, at the rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate as if Wind Test 3 applied during a storm.",
        "For a lone flyer, at the rate as if Wind Test 3 applied, at sea.",
        "For a lone flyer, at the rate as if Wind Test 3 applied: but not at sea.",
        "It is cold: so for a lone flyer, at the rate as if Wind Test 3 applied.",
        # The opposite, or a second result.
        "For a lone flyer, at the usual rate instead of the rate as if Wind Test 3 applied.",
        "For a lone flyer, the levy excluding the part set as if Wind Test 3 applied.",
        "For a lone flyer, at the rate or 40 as if Wind Test 3 applied.",
        "For a lone flyer, 40 and for a pair at the rate as if Wind Test 3 applied.",
        "For a lone flyer, at the rate as if Wind Test 3 did not apply.",
        "For a lone flyer, at the rate as if Wind Test 3 never applied.",
        "For a lone flyer, at the rate as if Wind Test 3 were new.",
        # A second condition word.
        "For a lone flyer, at the rate (if any) as if Wind Test 3 applied.",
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


def test_the_finding_says_what_the_form_asks_for():
    (said,) = aw.feedback([clause(REGULATION_18)], REGULATION_18).values()
    assert "`if sole_parent:`" in said and "`income_test_3`" in said
    assert aw.feedback([clause(PLAIN)], PLAIN) == {}
    rules = {"kite_fee": "if lone_flyer: usual_rate else: wind_test_3_rate"}
    cases = pair("lone_flyer", (40, 70))
    assert "`if lone_flyer:`" in finding(LONE, rules, cases)
    assert "as if" not in finding(PLAIN, rules, cases[:1])


# A condition beside an "as if".

STATED = "If the flyer is a pupil, the kite fee is set as if the kite {} tethered."
TETHERED = {"tethered_rate": 70, "usual_rate": 40}


def tethered(fact, fees=(70, 40), **more):
    results = ["tethered_rate", "usual_rate"][:: 1 if fees[0] > fees[1] else -1]
    formula = "if {}: {}\nelse: {}".format(fact, *results)
    return {"kite_fee": formula}, pair(fact, fees, TETHERED, **more)


@pytest.mark.parametrize(
    ("source", "fees"),
    [
        *(
            (STATED.format(verb), (70, 40))
            for verb in ("were", "was", "is", "has been")
        ),
        (STATED.format("were").upper(), (70, 40)),
        (
            "If rule 5 makes the flyer a pupil, the fee is as if it were tethered.",
            (70, 40),
        ),
        ("The fee is set as if it were tethered if the flyer is a pupil.", (70, 40)),
        ("The fee is set as if rule 5 tethered it if the flyer is a pupil.", (70, 40)),
        ("The fee is set as if it were tethered when the flyer is a pupil.", (70, 40)),
        ("The fee is set as if it were tethered, unless it is a pupil's.", (40, 70)),
        ("The fee is set as if it were tethered except for a pupil.", (40, 70)),
    ],
)
def test_beside_a_condition_the_as_if_names_no_fact(source, fees):
    assert unpaired(source, *tethered("flyer_is_pupil", fees)) == 0
    # The same result for everybody.
    everybody = pair("flyer_is_pupil", (70, 70), TETHERED)
    assert unpaired(source, {"kite_fee": "tethered_rate"}, everybody) == 1
    # A fact that only the "as if" names says nothing about pupils.
    assert unpaired(source, *tethered("is_tethered", flyer_is_pupil=True)) == 1


def test_words_before_the_condition_name_no_fact():
    source = "The kite fee is set as if the kite were tethered if the flyer is a pupil."
    assert unpaired(source, *tethered("flyer_is_pupil")) == 0
    assert unpaired(source, *tethered("kite_is_tethered")) == 1


@pytest.mark.parametrize("name", ["flyer_is_pupil", "treated_as_tethered"])
def test_a_rule_of_the_module_may_have_either_name_and_read_any_input(name):
    rules = {name: 'school == "primary"', **tethered(name)[0]}
    cases = [
        ({"school": school, **TETHERED}, {"kite_fee": fee, name: fee == 70})
        for school, fee in (("primary", 70), ("none", 40))
    ]
    assert unpaired(STATED.format("were"), rules, cases) == 0


@pytest.mark.parametrize(
    "source",
    [
        "The fee is set as if it were tethered.",
        "The fee is the rate (if any) as if it were tethered.",
        "If so, the kite fee is set as if it were tethered.",
        "If it is, the kite fee is set as if it were tethered.",
        "The fee is set as if it were tethered. 40 dollars cover the levy.",
        "The amount that would apply if it were lent is set as if it were tethered.",
        # The check reads no more than the "as if" here, so a pair on a pupil never
        # counted. If the "as if" didn't count either, no pair could.
        "Subject to the pupil discount, the fee is set as if it were tethered.",
        "Except for a pupil, the fee is set as if it were tethered.",
        "Notwithstanding the pupil discount, the fee is set as if it were tethered.",
        # The check mixes up the two numbers, so a pair on the costs never counted.
        "The fee is set as if clause 5 tethered it if the costs are more than $500.",
    ],
)
def test_clauses_with_no_condition_to_name_are_read_as_before(source):
    assert unpaired(source, *tethered("is_tethered")) == 0
    assert unpaired(source, *tethered("flyer_is_pupil")) == 1
    assert unpaired(source, *tethered("flyer_is_pupil", (40, 70))) == 1


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        (
            "If the outlays are more than $145, the flat deduction is allowed as if "
            "they were paid.",
            False,
        ),
        (
            "If staff agree, the flat deduction is allowed as if the outlays were more "
            "than $145.",
            True,
        ),
    ],
)
def test_a_number_counts_when_the_condition_states_it(monkeypatch, source, refused):
    """No part of the law names `monthly_costs`: the number that it crosses counts."""
    monkeypatch.setattr(comparison, "TOGGLE", "monthly_costs")
    cases = [
        comparison._net(name, {"monthly_costs": costs}, {comparison.TARGET: amount})
        for name, costs, amount in (("above", 145.01, 150), ("at", 145, 0))
    ]
    formula = "if monthly_costs > flat_minimum: flat_amount\n          else: 0"
    checks = comparison._net_variant_checks(source, formula, cases, minimum=145)
    assert (comparison.PAIR in checks) is refused


def test_a_number_before_the_as_if_changes_nothing():
    source = "A fee of $40 is set as if tethered if the costs are more than $500."
    citation = "us/regulation/99/9999/4"
    assert unpaired(source, *tethered("is_tethered"), citation) == 1
    rules = {"kite_fee": "if costs_total > 500: tethered_rate\nelse: usual_rate"}
    cases = [
        ({"costs_total": costs, **TETHERED}, {"kite_fee": fee})
        for costs, fee in ((500, 40), (501, 70))
    ]
    assert unpaired(source, rules, cases, citation) == 0


def test_the_number_must_be_the_one_that_the_pair_crosses():
    source = (
        "If the flyer has 2 kites, the fee is set as if the rent were more than $900."
    )
    rules = {"kite_fee": "if rent_due > 900: tethered_rate\nelse: usual_rate"}
    cases = [
        ({"rent_due": rent, **TETHERED}, {"kite_fee": fee})
        for rent, fee in ((900, 40), (901, 70))
    ]
    assert unpaired(source, rules, cases, "us/regulation/99/9999/4") == 1


def test_a_clause_without_an_as_if_is_left_alone():
    found = {"any pair"}
    context = dict(source_text=PLAIN, rules={}, asserted={}, numbers=None)
    assert aw.reread(clause(PLAIN), found, (), **context) is found
